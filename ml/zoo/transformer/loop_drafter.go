// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/draft"
	"github.com/gomlx/gomlx/support/exceptions"
	"github.com/pkg/errors"
)

// LoopDrafter implements self-speculative decoding ("loop_draft") for looped transformer models
// such as NVIDIA Dory2.0.
//
// It shares 100% of weights from the target model's [model.Store] (zero weight duplication) and
// runs the model at a smaller loop count (typically draftLoops=1) on its own lightweight cache set
// to autoregressively propose blockSize-1 speculative continuation tokens per verification round.
//
// All blockSize-1 draft steps are fused into a single compiled graph (`proposeExec` /
// `proposeCatchupExec`) with history-buffered linear-attention states and 100% in-place buffer
// donation, giving zero host roundtrips between draft tokens, batched S=2 catchup when all
// tokens in the previous round were accepted, and stable GPU buffer addresses for CUDA Graph replay.
type LoopDrafter struct {
	targetModel *Model
	draftModel  *Model
	kvCache     *kvcache.KVCache
	draftLoops  int
	blockSize   int
	donateStore bool
	initSeqLen  int

	// Compiled executors (created lazily on first use for a backend).
	backend            compute.Backend
	prefillExec        *model.Exec
	prefillDynamic     bool
	proposeExec        *model.Exec
	proposeCatchupExec *model.Exec

	// Sequence-local mutable state (cleared on Reset / Finalize).
	cache         kvcache.KVCacheTensors
	prevCommitIdx int32
	hasCatchup    bool
	catchupToken  int32
	lastTailToken int32
}

var (
	_ draft.Drafter      = (*LoopDrafter)(nil)
	_ draft.TokenDrafter = (*LoopDrafter)(nil)
)

// NewLoopDrafter creates a self-speculative drafter for a looped transformer model (e.g. Dory2.0).
//
// Parameters:
//   - targetModel: target looped model (must use ArchitectureDory2 with NumRecurrentLoops > draftLoops).
//   - draftLoops: loop count for drafting (if <= 0, defaults to 1).
//   - blockSize: total tokens verified per target pass, 1 anchor + (blockSize-1) speculated tokens
//     (if <= 0, defaults to 4, matching NVIDIA's num_speculative_tokens=3).
func NewLoopDrafter(targetModel *Model, draftLoops, blockSize int) *LoopDrafter {
	if targetModel == nil {
		exceptions.Panicf("NewLoopDrafter: targetModel must not be nil")
	}
	if targetModel.Architecture != ArchitectureDory2 {
		exceptions.Panicf("NewLoopDrafter: requires ArchitectureDory2, got %s", targetModel.Architecture)
	}
	if draftLoops <= 0 {
		draftLoops = 1
	}
	if blockSize <= 0 {
		blockSize = 4
	}
	if blockSize < 2 {
		exceptions.Panicf("NewLoopDrafter: blockSize must be >= 2, got %d", blockSize)
	}
	targetLoops := targetModel.dory2NumLoops()
	if draftLoops >= targetLoops {
		exceptions.Panicf("NewLoopDrafter: draftLoops (%d) must be < target NumRecurrentLoops (%d)", draftLoops, targetLoops)
	}

	// Shallow-copy targetModel config sharing the exact same Scope / Store weights,
	// with draftLoops and an independent draft KVCache whose linear layers hold
	// blockSize-1 history slots for lossless in-graph rollback and 100% buffer donation.
	dm := *targetModel
	dm.NumRecurrentLoops = draftLoops
	kvLayout := attention.LayoutBSHD
	var kvDType dtypes.DType
	if targetModel.KVCache != nil {
		kvLayout = targetModel.KVCache.Layout
		kvDType = targetModel.KVCache.DType
	}
	dm.KVCache = NewKVCache().
		WithLayout(kvLayout).
		WithSinkPositions(0).
		WithDType(kvDType)
	dm.PopulateKVCacheConfigs()
	if dm.KVCache.HasLinearLayers() && blockSize > 2 {
		dm.KVCache.LinearState.HistorySlots = blockSize - 1
	}

	return &LoopDrafter{
		targetModel: targetModel,
		draftModel:  &dm,
		kvCache:     dm.KVCache,
		draftLoops:  draftLoops,
		blockSize:   blockSize,
	}
}

// WithDonateStore enables Store weight donation on the drafter's executors (automatically setting
// Store.WithKeepUnusedOnDonate(true) so target-only re-entry seam weights remain live).
func (d *LoopDrafter) WithDonateStore(donate bool) *LoopDrafter {
	d.donateStore = donate
	if donate && d.draftModel != nil && d.draftModel.Scope != nil {
		d.draftModel.Scope.Store().WithKeepUnusedOnDonate(true)
	}
	return d
}

// WithInitSeqLen sets a minimum initial KV cache sequence capacity for the drafter's attention
// layers. Setting this to match the target's KV cache capacity avoids mid-generation KV reallocations
// and recompilations across examples in batched benchmarks.
func (d *LoopDrafter) WithInitSeqLen(seqLen int) *LoopDrafter {
	d.initSeqLen = seqLen
	return d
}

// BlockSize returns the total verification block size (1 anchor + blockSize-1 speculated tokens).
func (d *LoopDrafter) BlockSize() int {
	return d.blockSize
}

// DraftLoops returns the number of recurrent loops executed by the drafter.
func (d *LoopDrafter) DraftLoops() int {
	return d.draftLoops
}

// Reset clears sequence-specific KV and linear state caches while keeping compiled executors.
func (d *LoopDrafter) Reset() {
	d.finalizeCaches()
	d.prevCommitIdx = 0
	d.hasCatchup = false
	d.catchupToken = 0
	d.lastTailToken = 0
}

// Finalize releases all sequence caches and compiled executors (leaving shared Store weights intact).
func (d *LoopDrafter) Finalize() {
	d.Reset()
	if d.prefillExec != nil {
		d.prefillExec.SetStore(nil)
		d.prefillExec.Finalize()
		d.prefillExec = nil
	}
	if d.proposeExec != nil {
		d.proposeExec.SetStore(nil)
		d.proposeExec.Finalize()
		d.proposeExec = nil
	}
	if d.proposeCatchupExec != nil {
		d.proposeCatchupExec.SetStore(nil)
		d.proposeCatchupExec.Finalize()
		d.proposeCatchupExec = nil
	}
	d.backend = nil
}

func (d *LoopDrafter) finalizeCaches() {
	for _, t := range d.cache {
		if t != nil {
			t.FinalizeAll()
		}
	}
	d.cache = nil
}

// extractStepCache selects the active single-slot linear state at commitIdx from historyCache
// (returning historyCache directly when HistorySlots <= 1).
func (d *LoopDrafter) extractStepCache(g *Graph, historyCache kvcache.KVCacheNodes, commitIdx *Node) kvcache.KVCacheNodes {
	histSlots := 1
	if d.kvCache.LinearState != nil && d.kvCache.LinearState.HistorySlots > 1 {
		histSlots = d.kvCache.LinearState.HistorySlots
	}
	if histSlots <= 1 {
		return historyCache
	}
	commitIdxI32 := ConvertDType(commitIdx, dtypes.Int32)
	if commitIdxI32.Rank() > 0 {
		commitIdxI32 = Squeeze(commitIdxI32)
	}
	padLen := d.kvCache.LinearState.ConvKernelSize - 1
	var convIndices *Node
	if padLen > 0 {
		convIndices = Add(Iota(g, shapes.Make(dtypes.Int32, padLen), 0), commitIdxI32)
	}
	stepCache := make(kvcache.KVCacheNodes, len(historyCache))
	for _, scopePath := range d.kvCache.OrderedScopes {
		if d.kvCache.GetLayerType(scopePath) != attention.LinearLayer {
			kKey := scopePath + kvcache.KeySuffix
			vKey := scopePath + kvcache.ValueSuffix
			stepCache[kKey] = historyCache[kKey]
			stepCache[vKey] = historyCache[vKey]
			continue
		}
		convKey := scopePath + kvcache.ConvStateSuffix
		recKey := scopePath + kvcache.RecurrentStateSuffix
		stepCache[recKey] = Gather(historyCache[recKey], commitIdxI32)
		if padLen > 0 {
			stepCache[convKey] = GatherAxis(historyCache[convKey], convIndices, 1)
		} else {
			stepCache[convKey] = historyCache[convKey]
		}
	}
	return stepCache
}

// packHistoryCache packs the linear states from each draft step 0..H-1 back into history-buffered
// tensors matching d.kvCache.LinearState.HistorySlots, keeping the final attention KV cache.
func (d *LoopDrafter) packHistoryCache(stepCaches []kvcache.KVCacheNodes) kvcache.KVCacheNodes {
	histSlots := 1
	if d.kvCache.LinearState != nil && d.kvCache.LinearState.HistorySlots > 1 {
		histSlots = d.kvCache.LinearState.HistorySlots
	}
	lastCache := stepCaches[len(stepCaches)-1]
	if histSlots <= 1 {
		return lastCache
	}
	padLen := d.kvCache.LinearState.ConvKernelSize - 1
	out := make(kvcache.KVCacheNodes, len(lastCache))
	for _, scopePath := range d.kvCache.OrderedScopes {
		if d.kvCache.GetLayerType(scopePath) != attention.LinearLayer {
			kKey := scopePath + kvcache.KeySuffix
			vKey := scopePath + kvcache.ValueSuffix
			out[kKey] = lastCache[kKey]
			out[vKey] = lastCache[vKey]
			continue
		}
		convKey := scopePath + kvcache.ConvStateSuffix
		recKey := scopePath + kvcache.RecurrentStateSuffix
		recNodes := make([]*Node, len(stepCaches))
		for s, sc := range stepCaches {
			recNodes[s] = sc[recKey]
		}
		out[recKey] = Stack(recNodes, 0)
		if padLen > 0 {
			convParts := make([]*Node, len(stepCaches))
			convParts[0] = stepCaches[0][convKey]
			for s := 1; s < len(stepCaches); s++ {
				convParts[s] = Slice(stepCaches[s][convKey], AxisRange(), AxisRange(padLen-1, padLen), AxisRange())
			}
			out[convKey] = Concatenate(convParts, 1)
		} else {
			out[convKey] = lastCache[convKey]
		}
	}
	return out
}

func (d *LoopDrafter) buildProposeGraph(scope *model.Scope, inputs []*Node, withCatchup bool) []*Node {
	firstTokens := inputs[0] // [1, 1] (!withCatchup) or [1, 2] (withCatchup)
	startPos := inputs[1]    // scalar Int32
	commitIdx := inputs[2]   // scalar Int32
	historyCache := d.kvCache.DeserializeNodes(inputs[3:])
	g := firstTokens.Graph()

	numDraft := d.blockSize - 1
	stepCaches := make([]kvcache.KVCacheNodes, numDraft)
	preds := make([]*Node, numDraft)

	curCache := d.extractStepCache(g, historyCache, commitIdx)

	// Step 0: [anchorToken] at pos (!withCatchup), or batched [catchupToken, anchorToken] at pos-1 (withCatchup).
	d.draftModel.Scope = scope.ResetVisited()
	logits, updatedCache := d.draftModel.Forward(firstTokens, CallOptions{
		PositionIds:         startPos,
		Cache:               curCache,
		OnlyLastTokenLogits: true,
	})
	curCache = updatedCache
	stepCaches[0] = curCache
	pred := ArgMax(Squeeze(logits, 0, 1), -1, dtypes.Int32) // scalar Int32
	preds[0] = pred

	posStep := int32(1)
	if withCatchup {
		posStep = 2
	}
	curPos := AddScalar(startPos, posStep)

	// Steps 1..numDraft-1: single-token autoregressive continuation strictly on-device.
	for step := 1; step < numDraft; step++ {
		d.draftModel.Scope = scope.ResetVisited()
		tok2D := ExpandAxes(pred, 0, 1) // [1, 1]
		logits, updatedCache = d.draftModel.Forward(tok2D, CallOptions{
			PositionIds:         curPos,
			Cache:               curCache,
			OnlyLastTokenLogits: true,
		})
		curCache = updatedCache
		stepCaches[step] = curCache
		pred = ArgMax(Squeeze(logits, 0, 1), -1, dtypes.Int32)
		preds[step] = pred
		if step+1 < numDraft {
			curPos = AddScalar(curPos, int32(1))
		}
	}

	packedCache := d.packHistoryCache(stepCaches)
	ser, err := d.kvCache.SerializeNodes(packedCache)
	if err != nil {
		panic(err)
	}
	out := make([]*Node, 1+len(ser))
	out[0] = Stack(preds, 0) // [numDraft] Int32
	copy(out[1:], ser)
	return out
}

func (d *LoopDrafter) ensureExecs(backend compute.Backend) error {
	if d.backend != nil && d.backend != backend {
		d.Finalize()
	}
	d.backend = backend
	store := d.draftModel.Scope.Store()
	if d.donateStore {
		store.WithKeepUnusedOnDonate(true)
	}

	if d.prefillExec == nil {
		useDynamic := backend.Capabilities().HasDynamicShapes()
		exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			tokens := inputs[0] // [1, seqLen]
			cache := d.kvCache.DeserializeNodes(inputs[1:])
			g := tokens.Graph()
			pos0 := Const(g, int32(0))
			d.draftModel.Scope = scope.ResetVisited()
			_, _, updatedCache := d.draftModel.AllLayers(tokens, CallOptions{
				PositionIds: pos0,
				Cache:       cache,
			})
			ser, err := d.kvCache.SerializeNodes(updatedCache)
			if err != nil {
				panic(err)
			}
			return ser
		})
		if err != nil {
			return errors.WithMessagef(err, "LoopDrafter: failed to create prefill exec")
		}
		if d.donateStore {
			exec.DonateStore()
		}
		if useDynamic {
			exec.WithDynamicAxes([]string{"", "seq_len"})
		}
		d.prefillExec = exec
		d.prefillDynamic = useDynamic
	}

	if d.proposeExec == nil {
		exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			return d.buildProposeGraph(scope, inputs, false)
		})
		if err != nil {
			return errors.WithMessagef(err, "LoopDrafter: failed to create propose exec")
		}
		if d.donateStore {
			exec.DonateStore()
		}
		d.proposeExec = exec
	}

	if d.proposeCatchupExec == nil {
		exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			return d.buildProposeGraph(scope, inputs, true)
		})
		if err != nil {
			return errors.WithMessagef(err, "LoopDrafter: failed to create propose-catchup exec")
		}
		if d.donateStore {
			exec.DonateStore()
		}
		d.proposeCatchupExec = exec
	}
	return nil
}

// Prefill initializes the drafter's cache set with promptTokens [p_0..p_{L-1}].
func (d *LoopDrafter) Prefill(backend compute.Backend, promptTokens []int32) error {
	if len(promptTokens) == 0 {
		return errors.New("LoopDrafter.Prefill: promptTokens must not be empty")
	}
	d.Reset()
	if err := d.ensureExecs(backend); err != nil {
		return err
	}

	initSeqLen := max(len(promptTokens)+d.blockSize, 256)
	if d.initSeqLen >= initSeqLen {
		initSeqLen = d.initSeqLen
	} else {
		initSeqLen = support.TwoBitBucketLen(initSeqLen)
	}
	kvHeads := d.draftModel.NumKVHeads
	if kvHeads == 0 {
		kvHeads = d.draftModel.NumHeads
	}
	d.cache = d.kvCache.InitializeTensors(1, kvHeads, d.draftModel.HeadDim, d.draftModel.DType, initSeqLen)
	kvSer, err := d.kvCache.SerializeTensors(d.cache)
	if err != nil {
		d.Reset()
		return err
	}

	promptTensor := tensors.FromFlatDataAndDimensions(promptTokens, 1, len(promptTokens))
	inputs := make([]any, 1+len(kvSer))
	inputs[0] = promptTensor
	for i, ct := range kvSer {
		donated, err := DonateTensorBuffer(ct, backend, 0)
		if err != nil {
			promptTensor.FinalizeAll()
			d.Reset()
			return err
		}
		inputs[i+1] = donated
	}
	d.cache = nil

	outputs, err := d.prefillExec.Call(inputs...)
	promptTensor.FinalizeAll()
	if err != nil {
		return errors.WithMessagef(err, "LoopDrafter.Prefill failed")
	}
	d.cache = d.kvCache.DeserializeTensors(outputs)
	d.prevCommitIdx = 0
	return nil
}

// Propose autoregressively drafts BlockSize()-1 continuation tokens from anchorToken at position
// in a single fused graph execution with 100% cache buffer donation.
func (d *LoopDrafter) Propose(
	backend compute.Backend,
	anchorToken int32,
	position int,
	_ *tensors.Tensor,
) (candidateBlock []int32, draftProbs [][]float32, err error) {
	if d.cache == nil {
		return nil, nil, errors.New("LoopDrafter.Propose called before Prefill")
	}
	if err := d.ensureExecs(backend); err != nil {
		return nil, nil, err
	}

	// Ensure attention KV cache has capacity for all draft steps without reallocating mid-round.
	padded, err := d.kvCache.PadTensors(d.cache, position+d.blockSize)
	if err != nil {
		return nil, nil, err
	}
	for k, oldT := range d.cache {
		if newT, ok := padded[k]; ok && newT != oldT {
			oldT.FinalizeAll()
		}
	}
	d.cache = padded

	kvSer, err := d.kvCache.SerializeTensors(d.cache)
	if err != nil {
		return nil, nil, err
	}

	var exec *model.Exec
	var tokT, posT *tensors.Tensor
	if d.hasCatchup {
		exec = d.proposeCatchupExec
		tokT = tensors.FromFlatDataAndDimensions([]int32{d.catchupToken, anchorToken}, 1, 2)
		posT = tensors.FromValue(int32(position - 1))
		d.hasCatchup = false
	} else {
		exec = d.proposeExec
		tokT = tensors.FromFlatDataAndDimensions([]int32{anchorToken}, 1, 1)
		posT = tensors.FromValue(int32(position))
	}
	commitT := tensors.FromValue(d.prevCommitIdx)

	inputs := make([]any, 3+len(kvSer))
	inputs[0] = tokT
	inputs[1] = posT
	inputs[2] = commitT
	for i, ct := range kvSer {
		donated, err := DonateTensorBuffer(ct, backend, 0)
		if err != nil {
			tokT.FinalizeAll()
			posT.FinalizeAll()
			commitT.FinalizeAll()
			return nil, nil, err
		}
		inputs[3+i] = donated
	}
	d.cache = nil

	outputs, err := exec.Call(inputs...)
	tokT.FinalizeAll()
	posT.FinalizeAll()
	commitT.FinalizeAll()
	if err != nil {
		return nil, nil, errors.WithMessagef(err, "LoopDrafter.Propose failed at position %d", position)
	}

	draftTokT := outputs[0]
	draftToks, err := tensors.CopyFlatData[int32](draftTokT)
	draftTokT.FinalizeAll()
	if err != nil {
		for _, ct := range outputs[1:] {
			ct.FinalizeAll()
		}
		return nil, nil, err
	}
	d.cache = d.kvCache.DeserializeTensors(outputs[1:])

	candidateBlock = make([]int32, d.blockSize)
	candidateBlock[0] = anchorToken
	copy(candidateBlock[1:], draftToks)
	d.lastTailToken = candidateBlock[d.blockSize-1]
	return candidateBlock, nil, nil
}

// Commit records how many tokens from the last proposed block were accepted by the target
// (1 <= numCommitted <= BlockSize()), selecting the matching linear-state history slot for the
// next round (and scheduling batched S=2 catchup when all BlockSize() tokens were committed).
func (d *LoopDrafter) Commit(numCommitted int) {
	maxSlot := max(d.blockSize-2, 0)
	slot := min(max(numCommitted-1, 0), maxSlot)
	d.prevCommitIdx = int32(slot)
	if numCommitted >= d.blockSize {
		d.hasCatchup = true
		d.catchupToken = d.lastTailToken
	} else {
		d.hasCatchup = false
	}
}

// Compile pre-compiles the drafter's prefill and propose executors for the given prompt length
// and KV cache capacity so callers can separate JIT compile time from runtime.
func (d *LoopDrafter) Compile(backend compute.Backend, promptLen, kvSeqLen int) error {
	if err := d.CompilePrefill(backend, promptLen, kvSeqLen); err != nil {
		return err
	}
	return d.CompileStep(backend, kvSeqLen)
}

// CompilePrefill pre-compiles the drafter's prefill executor for the given promptLen and kvSeqLen.
func (d *LoopDrafter) CompilePrefill(backend compute.Backend, promptLen, kvSeqLen int) error {
	if err := d.ensureExecs(backend); err != nil {
		return err
	}
	if promptLen < 1 {
		promptLen = 1
	}
	kvHeads := d.draftModel.NumKVHeads
	if kvHeads == 0 {
		kvHeads = d.draftModel.NumHeads
	}
	dummy := d.kvCache.InitializeTensors(1, kvHeads, d.draftModel.HeadDim, d.draftModel.DType, kvSeqLen)
	defer func() {
		for _, ct := range dummy {
			ct.FinalizeAll()
		}
	}()
	ser, err := d.kvCache.SerializeTensors(dummy)
	if err != nil {
		return err
	}
	prefillShapes := make([]shapes.Shape, 1+len(ser))
	prefillShapes[0] = shapes.Make(dtypes.Int32, 1, promptLen)
	for i, ct := range ser {
		prefillShapes[1+i] = ct.Shape()
	}
	_, err = d.prefillExec.Compile(prefillShapes...)
	return err
}

// CompileStep pre-compiles both the regular and S=2 catchup propose executors for the given kvSeqLen.
func (d *LoopDrafter) CompileStep(backend compute.Backend, kvSeqLen int) error {
	if err := d.ensureExecs(backend); err != nil {
		return err
	}
	kvHeads := d.draftModel.NumKVHeads
	if kvHeads == 0 {
		kvHeads = d.draftModel.NumHeads
	}
	dummy := d.kvCache.InitializeTensors(1, kvHeads, d.draftModel.HeadDim, d.draftModel.DType, kvSeqLen)
	defer func() {
		for _, ct := range dummy {
			ct.FinalizeAll()
		}
	}()
	ser, err := d.kvCache.SerializeTensors(dummy)
	if err != nil {
		return err
	}
	propShapes := make([]shapes.Shape, 3+len(ser))
	propShapes[0] = shapes.Make(dtypes.Int32, 1, 1)
	propShapes[1] = shapes.Make(dtypes.Int32)
	propShapes[2] = shapes.Make(dtypes.Int32)
	for i, ct := range ser {
		propShapes[3+i] = ct.Shape()
	}
	if _, err := d.proposeExec.Compile(propShapes...); err != nil {
		return err
	}
	propShapes[0] = shapes.Make(dtypes.Int32, 1, 2)
	_, err = d.proposeCatchupExec.Compile(propShapes...)
	return err
}

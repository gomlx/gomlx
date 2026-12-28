// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"math"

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
	draftLoops          int
	blockSize           int
	confidenceThreshold float32
	donateStore         bool
	initSeqLen          int

	// Compiled executors (created lazily on first use for a backend).
	backend               compute.Backend
	prefillExec           *model.Exec
	prefillDynamic        bool
	prefillFromInputHExec *model.Exec
	proposeExec           *model.Exec
	proposeCatchupExec *model.Exec
	step0Exec          *model.Exec
	step0CatchupExec   *model.Exec
	stepNextExec       *model.Exec

	// Sequence-local mutable state (cleared on Reset / Finalize).
	cache          kvcache.KVCacheTensors
	prevCommitIdx  int32
	hasCatchup     bool
	catchupToken   int32
	lastTailToken  int32
	lastDraftedLen int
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

// WithConfidenceThreshold enables confidence-gated dynamic draft length when threshold > 0
// (in (0, 1]). At each draft step, the drafter multiplies the running cumulative confidence
// by the drafted token's top-1 softmax probability and stops drafting early once the cumulative
// confidence drops below threshold (returning between 2 and BlockSize() tokens per round).
// Setting threshold <= 0 restores fixed-length fused drafting of BlockSize() tokens.
func (d *LoopDrafter) WithConfidenceThreshold(threshold float32) *LoopDrafter {
	d.confidenceThreshold = threshold
	return d
}

// ConfidenceThreshold returns the configured cumulative confidence threshold (0 if fixed-length).
func (d *LoopDrafter) ConfidenceThreshold() float32 {
	return d.confidenceThreshold
}

func (d *LoopDrafter) useDynamicConfidence() bool {
	return d.confidenceThreshold > 0 && d.blockSize > 2
}

// BlockSize returns the total verification block size (1 anchor + blockSize-1 speculated tokens).
func (d *LoopDrafter) BlockSize() int {
	return d.blockSize
}

// DraftLoops returns the number of recurrent loops executed by the drafter.
func (d *LoopDrafter) DraftLoops() int {
	return d.draftLoops
}

// InputCaptureLayer returns the 0-based layer index of the last unconditioned input layer
// (NumInputLayers - 1) whose output hidden states can be captured during target prefill and
// passed to [LoopDrafter.PrefillFromInputH] to skip recomputing the input block (returns -1
// if NumInputLayers <= 0).
func (d *LoopDrafter) InputCaptureLayer() int {
	if d.draftModel == nil || d.draftModel.NumInputLayers <= 0 {
		return -1
	}
	return d.draftModel.NumInputLayers - 1
}

// Reset clears sequence-specific KV and linear state caches while keeping compiled executors.
func (d *LoopDrafter) Reset() {
	d.finalizeCaches()
	d.prevCommitIdx = 0
	d.hasCatchup = false
	d.catchupToken = 0
	d.lastTailToken = 0
	d.lastDraftedLen = 0
}

// Finalize releases all sequence caches and compiled executors (leaving shared Store weights intact).
func (d *LoopDrafter) Finalize() {
	d.Reset()
	finalizeExec := func(e **model.Exec) {
		if *e != nil {
			(*e).SetStore(nil)
			(*e).Finalize()
			*e = nil
		}
	}
	finalizeExec(&d.prefillExec)
	finalizeExec(&d.prefillFromInputHExec)
	finalizeExec(&d.proposeExec)
	finalizeExec(&d.proposeCatchupExec)
	finalizeExec(&d.step0Exec)
	finalizeExec(&d.step0CatchupExec)
	finalizeExec(&d.stepNextExec)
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

// updateHistoryCacheSlot writes a single step's linear states into writeSlot of historyCache
// via DynamicUpdateSlice (enabling zero-copy in-place buffer reuse on donated caches).
// When writeFullConv is true (step 0, writeSlot == 0), the full [B, padLen, convDim] state is
// written at axis-1 offset 0; otherwise only the newest frame [B, 1, convDim] is written at
// offset convWriteIdx (precomputed as writeSlot + padLen - 1 before Forward so backends can fuse
// the write directly into each layer's Conv1D step).
func (d *LoopDrafter) updateHistoryCacheSlot(
	g *Graph,
	historyCache kvcache.KVCacheNodes,
	stepCache kvcache.KVCacheNodes,
	writeSlot *Node,
	convWriteIdx *Node,
	writeFullConv bool,
) kvcache.KVCacheNodes {
	histSlots := 1
	if d.kvCache.LinearState != nil && d.kvCache.LinearState.HistorySlots > 1 {
		histSlots = d.kvCache.LinearState.HistorySlots
	}
	if histSlots <= 1 {
		return stepCache
	}
	zero := Const(g, int32(0))
	padLen := d.kvCache.LinearState.ConvKernelSize - 1
	if padLen > 0 && !writeFullConv && convWriteIdx == nil {
		convWriteIdx = AddScalar(ConvertDType(writeSlot, dtypes.Int32), int32(padLen-1))
	}
	out := make(kvcache.KVCacheNodes, len(stepCache))
	for _, scopePath := range d.kvCache.OrderedScopes {
		if d.kvCache.GetLayerType(scopePath) != attention.LinearLayer {
			kKey := scopePath + kvcache.KeySuffix
			vKey := scopePath + kvcache.ValueSuffix
			out[kKey] = stepCache[kKey]
			out[vKey] = stepCache[vKey]
			continue
		}
		convKey := scopePath + kvcache.ConvStateSuffix
		recKey := scopePath + kvcache.RecurrentStateSuffix
		recUpd := ExpandDims(stepCache[recKey], 0)
		out[recKey] = DynamicUpdateSlice(historyCache[recKey], recUpd, []*Node{writeSlot, zero, zero, zero, zero})
		if padLen > 0 {
			if writeFullConv {
				out[convKey] = DynamicUpdateSlice(historyCache[convKey], stepCache[convKey], []*Node{zero, zero, zero})
			} else {
				lastFrame := Slice(stepCache[convKey], AxisRange(), AxisRange(padLen-1, padLen), AxisRange())
				out[convKey] = DynamicUpdateSlice(historyCache[convKey], lastFrame, []*Node{zero, convWriteIdx, zero})
			}
		} else {
			out[convKey] = stepCache[convKey]
		}
	}
	return out
}

// argMaxAndConfidence computes greedy ArgMax token ID (scalar Int32) and exact top-1 softmax
// probability (scalar Float32) on-device from logits shaped [1, 1, vocabSize].
// Runs ArgMax directly on raw logits (avoiding a full-vocab FP32 cast before ArgMax), reads
// maxLogit via a single-element Gather(logits, pred) instead of a second ReduceMax pass, and
// lets backends fuse ConvertDType(BF16/F16->F32) + Sub + Exp + ReduceSum without materializing
// a full-vocab FP32 buffer.
func argMaxAndConfidence(logits *Node) (pred *Node, conf *Node) {
	logits1D := Squeeze(logits, 0, 1) // [vocabSize]
	pred = ArgMax(logits1D, -1, dtypes.Int32)
	maxLogit := ConvertDType(Gather(logits1D, pred), dtypes.Float32)
	logitsF32 := ConvertDType(logits1D, dtypes.Float32)
	sumExp := ReduceSum(Exp(Sub(logitsF32, maxLogit)))
	conf = Reciprocal(sumExp)
	return pred, conf
}

func (d *LoopDrafter) buildDynamicStepGraph(scope *model.Scope, inputs []*Node, isStep0 bool) []*Node {
	tokens := inputs[0]   // [1, 1] or [1, 2] (step0 catchup)
	posNode := inputs[1]  // scalar Int32
	readSlot := inputs[2] // scalar Int32
	var writeSlot *Node
	var convWriteIdx *Node
	var cacheInputs []*Node
	g := tokens.Graph()
	if isStep0 {
		writeSlot = Const(g, int32(0))
		cacheInputs = inputs[3:]
	} else {
		writeSlot = inputs[3]
		cacheInputs = inputs[4:]
		if d.kvCache.LinearState != nil && d.kvCache.LinearState.HistorySlots > 1 && d.kvCache.LinearState.ConvKernelSize > 1 {
			convWriteIdx = AddScalar(ConvertDType(writeSlot, dtypes.Int32), int32(d.kvCache.LinearState.ConvKernelSize-2))
		}
	}
	historyCache := d.kvCache.DeserializeNodes(cacheInputs)
	curCache := d.extractStepCache(g, historyCache, readSlot)

	d.draftModel.Scope = scope.ResetVisited()
	logits, updatedCache := d.draftModel.Forward(tokens, CallOptions{
		PositionIds:         posNode,
		Cache:               curCache,
		OnlyLastTokenLogits: true,
	})
	pred, conf := argMaxAndConfidence(logits)
	// Pack (pred, float32bits(conf)) into a single [2]Int32 output so host-side dynamic
	// drafting needs only one 8-byte D2H sync per step instead of two.
	predConf := Stack([]*Node{pred, Bitcast(conf, dtypes.Int32)}, 0)
	packedCache := d.updateHistoryCacheSlot(g, historyCache, updatedCache, writeSlot, convWriteIdx, isStep0)
	ser, err := d.kvCache.SerializeNodes(packedCache)
	if err != nil {
		panic(err)
	}
	out := make([]*Node, 1+len(ser))
	out[0] = predConf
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

	if d.useDynamicConfidence() {
		if d.step0Exec == nil {
			exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
				return d.buildDynamicStepGraph(scope, inputs, true)
			})
			if err != nil {
				return errors.WithMessagef(err, "LoopDrafter: failed to create dynamic step0 exec")
			}
			if d.donateStore {
				exec.DonateStore()
			}
			d.step0Exec = exec
		}
		if d.step0CatchupExec == nil {
			exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
				return d.buildDynamicStepGraph(scope, inputs, true)
			})
			if err != nil {
				return errors.WithMessagef(err, "LoopDrafter: failed to create dynamic step0-catchup exec")
			}
			if d.donateStore {
				exec.DonateStore()
			}
			d.step0CatchupExec = exec
		}
		if d.stepNextExec == nil {
			exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
				return d.buildDynamicStepGraph(scope, inputs, false)
			})
			if err != nil {
				return errors.WithMessagef(err, "LoopDrafter: failed to create dynamic stepNext exec")
			}
			if d.donateStore {
				exec.DonateStore()
			}
			d.stepNextExec = exec
		}
		return nil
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

func (d *LoopDrafter) ensurePrefillFromInputHExec(backend compute.Backend) error {
	if err := d.ensureExecs(backend); err != nil {
		return err
	}
	if d.prefillFromInputHExec != nil {
		return nil
	}
	store := d.draftModel.Scope.Store()
	inputScopes := d.draftModel.dory2InputCacheScopes()
	nInputPairs := 2 * len(inputScopes)
	useDynamic := backend.Capabilities().HasDynamicShapes()

	exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
		inputH := inputs[0] // [1, seqLen, embedDim]
		targetInputNodes := inputs[1 : 1+nInputPairs]
		draftCacheNodes := inputs[1+nInputPairs:]
		draftCache := d.kvCache.DeserializeNodes(draftCacheNodes)
		g := inputH.Graph()
		zero := Const(g, int32(0))
		pos0 := zero

		seqAxis := 2
		if d.kvCache.Layout == attention.LayoutBSHD {
			seqAxis = 1
		}
		padLen := 0
		if d.kvCache.LinearState != nil && d.kvCache.LinearState.ConvKernelSize > 1 {
			padLen = d.kvCache.LinearState.ConvKernelSize - 1
		}

		// Seed input-block caches (layers 0..nIn-1) on-device from target's post-prefill caches
		// into donated draftCache buffers (zero host copies, no aliasing with target caches).
		for i, scopePath := range inputScopes {
			tA := targetInputNodes[2*i]
			tB := targetInputNodes[2*i+1]
			if d.kvCache.GetLayerType(scopePath) == attention.LinearLayer {
				convKey := scopePath + kvcache.ConvStateSuffix
				recKey := scopePath + kvcache.RecurrentStateSuffix
				dConv := draftCache[convKey]
				dRec := draftCache[recKey]
				if padLen > 0 {
					srcConv := tA
					if srcConv.Shape().Dimensions[1] > padLen {
						srcConv = Slice(srcConv, AxisRange(), AxisRange(0, padLen), AxisRange())
					}
					draftCache[convKey] = DynamicUpdateSlice(dConv, srcConv, []*Node{zero, zero, zero})
				} else {
					draftCache[convKey] = DynamicUpdateSlice(dConv, tA, []*Node{zero, zero, zero})
				}
				if tB.Rank() == 5 && dRec.Rank() == 5 {
					slot0 := Slice(tB, AxisRange(0, 1), AxisRange(), AxisRange(), AxisRange(), AxisRange())
					draftCache[recKey] = DynamicUpdateSlice(dRec, slot0, []*Node{zero, zero, zero, zero, zero})
				} else if tB.Rank() == 5 && dRec.Rank() == 4 {
					slot0 := Squeeze(Slice(tB, AxisRange(0, 1), AxisRange(), AxisRange(), AxisRange(), AxisRange()), 0)
					draftCache[recKey] = DynamicUpdateSlice(dRec, slot0, []*Node{zero, zero, zero, zero})
				} else {
					draftCache[recKey] = DynamicUpdateSlice(dRec, tB, []*Node{zero, zero, zero, zero})
				}
				continue
			}
			kKey := scopePath + kvcache.KeySuffix
			vKey := scopePath + kvcache.ValueSuffix
			dK := draftCache[kKey]
			dV := draftCache[vKey]
			tSeq := tA.Shape().Dimensions[seqAxis]
			dSeq := dK.Shape().Dimensions[seqAxis]
			copyLen := min(tSeq, dSeq)
			srcK, srcV := tA, tB
			if copyLen < tSeq {
				if seqAxis == 1 {
					srcK = Slice(tA, AxisRange(), AxisRange(0, copyLen), AxisRange(), AxisRange())
					srcV = Slice(tB, AxisRange(), AxisRange(0, copyLen), AxisRange(), AxisRange())
				} else {
					srcK = Slice(tA, AxisRange(), AxisRange(), AxisRange(0, copyLen), AxisRange())
					srcV = Slice(tB, AxisRange(), AxisRange(), AxisRange(0, copyLen), AxisRange())
				}
			}
			draftCache[kKey] = DynamicUpdateSlice(dK, srcK, []*Node{zero, zero, zero, zero})
			draftCache[vKey] = DynamicUpdateSlice(dV, srcV, []*Node{zero, zero, zero, zero})
		}

		// Execute ONLY the recurrent block (draftLoops) + output block from inputH!
		d.draftModel.Scope = scope.ResetVisited()
		updatedCache := d.draftModel.forwardDory2FromInputHWithCache(inputH, CallOptions{
			PositionIds: pos0,
			Cache:       draftCache,
		})
		ser, sErr := d.kvCache.SerializeNodes(updatedCache)
		if sErr != nil {
			panic(sErr)
		}
		return ser
	})
	if err != nil {
		return errors.WithMessagef(err, "LoopDrafter: failed to create prefill-from-inputH exec")
	}
	if d.donateStore {
		exec.DonateStore()
	}
	if useDynamic {
		exec.WithDynamicAxes([]string{"", "seq_len", ""})
	}
	d.prefillFromInputHExec = exec
	return nil
}

func (d *LoopDrafter) serializeTargetInputCaches(targetCache kvcache.KVCacheTensors) ([]*tensors.Tensor, error) {
	inputScopes := d.draftModel.dory2InputCacheScopes()
	res := make([]*tensors.Tensor, 0, 2*len(inputScopes))
	for _, scopePath := range inputScopes {
		if d.kvCache.GetLayerType(scopePath) == attention.LinearLayer {
			cT := targetCache[scopePath+kvcache.ConvStateSuffix]
			rT := targetCache[scopePath+kvcache.RecurrentStateSuffix]
			if cT == nil || rT == nil {
				return nil, errors.Errorf("LoopDrafter.PrefillFromInputH: missing target linear cache for %q", scopePath)
			}
			res = append(res, cT, rT)
		} else {
			kT := targetCache[scopePath+kvcache.KeySuffix]
			vT := targetCache[scopePath+kvcache.ValueSuffix]
			if kT == nil || vT == nil {
				return nil, errors.Errorf("LoopDrafter.PrefillFromInputH: missing target KV cache for %q", scopePath)
			}
			res = append(res, kT, vT)
		}
	}
	return res, nil
}

// PrefillFromInputH initializes the drafter's caches by reusing the unconditioned input block
// (layers 0..NumInputLayers-1) already computed during target prefill: inputH holds the captured
// output of layer InputCaptureLayer() ([1, promptLen, EmbedDim]) and targetCache holds target's
// post-prefill caches (read-only, never mutated or donated). Only the recurrent and output blocks
// are executed, cutting draft prefill work by NumInputLayers / NumLayers (~27% on Dory2.0-4B).
func (d *LoopDrafter) PrefillFromInputH(
	backend compute.Backend,
	inputH *tensors.Tensor,
	targetCache kvcache.KVCacheTensors,
) error {
	if inputH == nil || inputH.Shape().Rank() != 3 || inputH.Shape().Dimensions[0] != 1 || inputH.Shape().Dimensions[1] <= 0 {
		return errors.Errorf("LoopDrafter.PrefillFromInputH: expected inputH [1, promptLen, embedDim], got %v", inputH)
	}
	promptLen := inputH.Shape().Dimensions[1]
	d.Reset()
	if err := d.ensurePrefillFromInputHExec(backend); err != nil {
		return err
	}
	targetInputSer, err := d.serializeTargetInputCaches(targetCache)
	if err != nil {
		return err
	}

	initSeqLen := max(promptLen+d.blockSize, 256)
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

	inputs := make([]any, 1+len(targetInputSer)+len(kvSer))
	inputs[0] = inputH
	for i, tt := range targetInputSer {
		inputs[1+i] = tt // non-donated: owned by targetCache
	}
	offset := 1 + len(targetInputSer)
	for i, ct := range kvSer {
		donated, dErr := DonateTensorBuffer(ct, backend, 0)
		if dErr != nil {
			d.Reset()
			return dErr
		}
		inputs[offset+i] = donated
	}
	d.cache = nil

	outputs, err := d.prefillFromInputHExec.Call(inputs...)
	if err != nil {
		return errors.WithMessagef(err, "LoopDrafter.PrefillFromInputH failed")
	}
	d.cache = d.kvCache.DeserializeTensors(outputs)
	d.prevCommitIdx = 0
	return nil
}

// CompilePrefillFromInputH pre-compiles the shared-input-block prefill executor using the exact
// targetCache tensor shapes so callers can separate JIT compile time from TTFT.
func (d *LoopDrafter) CompilePrefillFromInputH(
	backend compute.Backend,
	promptLen int,
	targetCache kvcache.KVCacheTensors,
	draftKVSeqLen int,
) error {
	if err := d.ensurePrefillFromInputHExec(backend); err != nil {
		return err
	}
	if promptLen < 1 {
		promptLen = 1
	}
	targetInputSer, err := d.serializeTargetInputCaches(targetCache)
	if err != nil {
		return err
	}
	kvHeads := d.draftModel.NumKVHeads
	if kvHeads == 0 {
		kvHeads = d.draftModel.NumHeads
	}
	dummy := d.kvCache.InitializeTensors(1, kvHeads, d.draftModel.HeadDim, d.draftModel.DType, draftKVSeqLen)
	defer func() {
		for _, ct := range dummy {
			ct.FinalizeAll()
		}
	}()
	ser, err := d.kvCache.SerializeTensors(dummy)
	if err != nil {
		return err
	}
	inShapes := make([]shapes.Shape, 1+len(targetInputSer)+len(ser))
	inShapes[0] = shapes.Make(d.draftModel.DType, 1, promptLen, d.draftModel.EmbedDim)
	for i, tt := range targetInputSer {
		inShapes[1+i] = tt.Shape()
	}
	offset := 1 + len(targetInputSer)
	for i, ct := range ser {
		inShapes[offset+i] = ct.Shape()
	}
	_, err = d.prefillFromInputHExec.Compile(inShapes...)
	return err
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

	if d.useDynamicConfidence() {
		return d.proposeDynamic(backend, anchorToken, position)
	}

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
	d.lastDraftedLen = d.blockSize
	d.lastTailToken = candidateBlock[d.blockSize-1]
	return candidateBlock, nil, nil
}

func (d *LoopDrafter) runDynamicStep(
	backend compute.Backend,
	exec *model.Exec,
	tokens []int32,
	position int,
	readSlot int32,
	writeSlot int32, // < 0 for step0 (writeSlot fixed to 0 in graph)
) (pred int32, conf float32, err error) {
	kvSer, err := d.kvCache.SerializeTensors(d.cache)
	if err != nil {
		return 0, 0, err
	}
	tokT := tensors.FromFlatDataAndDimensions(tokens, 1, len(tokens))
	posT := tensors.FromValue(int32(position))
	readT := tensors.FromValue(readSlot)
	var writeT *tensors.Tensor
	prefixLen := 3
	if writeSlot >= 0 {
		writeT = tensors.FromValue(writeSlot)
		prefixLen = 4
	}
	inputs := make([]any, prefixLen+len(kvSer))
	inputs[0] = tokT
	inputs[1] = posT
	inputs[2] = readT
	if writeT != nil {
		inputs[3] = writeT
	}
	for i, ct := range kvSer {
		donated, dErr := DonateTensorBuffer(ct, backend, 0)
		if dErr != nil {
			tokT.FinalizeAll()
			posT.FinalizeAll()
			readT.FinalizeAll()
			if writeT != nil {
				writeT.FinalizeAll()
			}
			return 0, 0, dErr
		}
		inputs[prefixLen+i] = donated
	}
	d.cache = nil

	outputs, err := exec.Call(inputs...)
	tokT.FinalizeAll()
	posT.FinalizeAll()
	readT.FinalizeAll()
	if writeT != nil {
		writeT.FinalizeAll()
	}
	if err != nil {
		return 0, 0, errors.WithMessagef(err, "LoopDrafter dynamic step failed at position %d", position)
	}

	predConfVals, err := tensors.CopyFlatData[int32](outputs[0])
	outputs[0].FinalizeAll()
	if err != nil {
		for _, ct := range outputs[1:] {
			ct.FinalizeAll()
		}
		return 0, 0, err
	}
	d.cache = d.kvCache.DeserializeTensors(outputs[1:])
	return predConfVals[0], math.Float32frombits(uint32(predConfVals[1])), nil
}

func (d *LoopDrafter) proposeDynamic(
	backend compute.Backend,
	anchorToken int32,
	position int,
) (candidateBlock []int32, draftProbs [][]float32, err error) {
	maxDraft := d.blockSize - 1
	candidateBlock = make([]int32, 1, d.blockSize)
	candidateBlock[0] = anchorToken

	var step0Pred int32
	var step0Conf float32
	if d.hasCatchup {
		d.hasCatchup = false
		step0Pred, step0Conf, err = d.runDynamicStep(
			backend, d.step0CatchupExec, []int32{d.catchupToken, anchorToken}, position-1, d.prevCommitIdx, -1,
		)
	} else {
		step0Pred, step0Conf, err = d.runDynamicStep(
			backend, d.step0Exec, []int32{anchorToken}, position, d.prevCommitIdx, -1,
		)
	}
	if err != nil {
		return nil, nil, err
	}
	candidateBlock = append(candidateBlock, step0Pred)
	cumConf := step0Conf
	curTok := step0Pred

	for step := 1; step < maxDraft && cumConf >= d.confidenceThreshold; step++ {
		nextPred, nextConf, sErr := d.runDynamicStep(
			backend, d.stepNextExec, []int32{curTok}, position+step, int32(step-1), int32(step),
		)
		if sErr != nil {
			return nil, nil, sErr
		}
		candidateBlock = append(candidateBlock, nextPred)
		cumConf *= nextConf
		curTok = nextPred
	}

	d.lastDraftedLen = len(candidateBlock)
	d.lastTailToken = candidateBlock[len(candidateBlock)-1]
	return candidateBlock, nil, nil
}

// Commit records how many tokens from the last proposed block were accepted by the target
// (1 <= numCommitted <= lastDraftedLen), selecting the matching linear-state history slot for the
// next round (and scheduling batched S=2 catchup when all drafted tokens were committed).
func (d *LoopDrafter) Commit(numCommitted int) {
	draftedLen := d.lastDraftedLen
	if draftedLen < 2 {
		draftedLen = d.blockSize
	}
	maxSlot := max(draftedLen-2, 0)
	slot := min(max(numCommitted-1, 0), maxSlot)
	d.prevCommitIdx = int32(slot)
	if numCommitted >= draftedLen {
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
	if d.useDynamicConfidence() {
		s0Shapes := make([]shapes.Shape, 3+len(ser))
		s0Shapes[0] = shapes.Make(dtypes.Int32, 1, 1)
		s0Shapes[1] = shapes.Make(dtypes.Int32)
		s0Shapes[2] = shapes.Make(dtypes.Int32)
		for i, ct := range ser {
			s0Shapes[3+i] = ct.Shape()
		}
		if _, err := d.step0Exec.Compile(s0Shapes...); err != nil {
			return err
		}
		s0Shapes[0] = shapes.Make(dtypes.Int32, 1, 2)
		if _, err := d.step0CatchupExec.Compile(s0Shapes...); err != nil {
			return err
		}
		nextShapes := make([]shapes.Shape, 4+len(ser))
		nextShapes[0] = shapes.Make(dtypes.Int32, 1, 1)
		nextShapes[1] = shapes.Make(dtypes.Int32)
		nextShapes[2] = shapes.Make(dtypes.Int32)
		nextShapes[3] = shapes.Make(dtypes.Int32)
		for i, ct := range ser {
			nextShapes[4+i] = ct.Shape()
		}
		_, err = d.stepNextExec.Compile(nextShapes...)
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

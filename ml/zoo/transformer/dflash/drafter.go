// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package dflash

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/draft"
	"github.com/pkg/errors"
)

// Compile-time checks that *Drafter implements draft.Drafter, draft.FixedContextHiddenDrafter,
// and draft.KVCacheDrafter.
var (
	_ draft.Drafter                   = (*Drafter)(nil)
	_ draft.FixedContextHiddenDrafter = (*Drafter)(nil)
	_ draft.KVCacheDrafter            = (*Drafter)(nil)
)

// Drafter wraps a [Model] as a stateful [draft.Drafter] for use with
// [github.com/gomlx/gomlx/ml/zoo/transformer/generate.Generator.WithDrafter].
//
// It manages the draft model's persistent target-context KV cache across speculative steps,
// caches compiled [model.Exec] graphs (with dynamic context-length support when the backend
// supports dynamic shapes), and exposes [Drafter.Reset] and [Drafter.Finalize].
type Drafter struct {
	model       *Model
	donateStore bool

	kvCacheTensors kvcache.KVCacheTensors
	contextLen     int

	// Cached compiled executors.
	execWithCtxDynamic     *model.Exec // Dynamic context_len fast path (contiguous non-wrapping write)
	execWithCtxDynamicWrap *model.Exec // Dynamic context_len wrapping path (circular ScatterUpdate)
	execWithCtxStatic      *model.Exec // Static context_len fast path (contiguous non-wrapping write)
	execWithCtxStaticWrap  *model.Exec // Static context_len wrapping path (circular ScatterUpdate)
	execNoCtx              *model.Exec // Path when contextHidden == nil
}

// NewDrafter creates a [draft.Drafter] backed by the given DFlash / DFlash2 [Model].
func NewDrafter(m *Model) *Drafter {
	m.PopulateKVCacheConfigs()
	return &Drafter{
		model: m,
	}
}

// WithDonateStore configures whether the Drafter donates its model.Store variables into shared
// backend constants on compilation (see [model.Exec.DonateStore]).
func (d *Drafter) WithDonateStore(donate bool) *Drafter {
	d.donateStore = donate
	return d
}

// BlockSize returns the draft block size (1 anchor token + BlockSize-1 speculated tokens).
func (d *Drafter) BlockSize() int {
	return d.model.BlockSize
}

// AcceptsUnslicedContextHidden reports true: Drafter accepts unsliced [1, BlockSize, D]
// target hidden states directly on-device, writes them in-place via DynamicUpdateSlice,
// and masks out trailing uncommitted slots beyond anchorPosition (avoiding host D2H+H2D slicing
// and allowing a single fixed-shape Draft graph / CUDA Graph across all verify steps).
func (d *Drafter) AcceptsUnslicedContextHidden() bool {
	return true
}

// Reset clears the draft model's persistent target-context KV cache for a new sequence.
func (d *Drafter) Reset() {
	for _, t := range d.kvCacheTensors {
		if t != nil {
			t.FinalizeAll()
		}
	}
	d.kvCacheTensors = nil
	d.contextLen = 0
}

// KVCacheConfig implements [draft.KVCacheDrafter], returning the draft model's KV cache
// configuration (ensuring OrderedScopes, LayerTypes, and sliding-window bounds are populated).
func (d *Drafter) KVCacheConfig() *kvcache.KVCache {
	d.model.PopulateKVCacheConfigs()
	return d.model.KVCache
}

// Model returns the underlying DFlash / DFlash2 [Model] configuration.
func (d *Drafter) Model() *Model {
	return d.model
}

// ContextLen implements [draft.KVCacheDrafter], returning the number of leading target tokens
// currently projected into the drafter's persistent KV cache.
func (d *Drafter) ContextLen() int {
	return d.contextLen
}

// IsSliceable implements [draft.KVCacheDrafter].
//
// For sliding-window drafters (SlidingWindow > 0), the persistent context ring buffer has
// capacity ctxCap = SlidingWindow + BlockSize and unsliced verify steps may write up to
// BlockSize-1 trailing slots ahead of contextLen. A snapshot is therefore losslessly sliceable
// back to any shorter prefix strictly while contextLen <= SlidingWindow (no wrap has occurred).
// Once contextLen > SlidingWindow, the snapshot can only be restored at its exact contextLen.
func (d *Drafter) IsSliceable(contextLen int) bool {
	if contextLen <= 0 {
		return false
	}
	if d.model.SlidingWindow > 0 {
		return contextLen <= d.model.SlidingWindow
	}
	d.model.PopulateKVCacheConfigs()
	return d.model.KVCache.IsSliceable(contextLen)
}

// CompactSeqLen implements [draft.KVCacheDrafter], returning the number of persistent context
// sequence slots to retain when compacting a draft KV snapshot (excluding the ephemeral
// BlockSize tail slots).
func (d *Drafter) CompactSeqLen(contextLen int) int {
	if contextLen <= 0 {
		return 0
	}
	if d.model.SlidingWindow > 0 {
		ctxCap := d.model.SlidingWindow + d.model.BlockSize
		return min(contextLen, ctxCap)
	}
	return contextLen
}

// TargetSeqLen implements [draft.KVCacheDrafter], returning the minimum KV tensor sequence
// length expected when restoring a cached draft KV for an upcoming generation.
func (d *Drafter) TargetSeqLen(targetSeqLen int) int {
	if d.model.SlidingWindow > 0 {
		return d.model.SlidingWindow + 2*d.model.BlockSize
	}
	return max(targetSeqLen, d.model.BlockSize) + d.model.BlockSize
}

// ExtractKVCache implements [draft.KVCacheDrafter], transferring ownership of the live draft
// KV cache tensors and resetting the drafter's internal state.
func (d *Drafter) ExtractKVCache() (kvcache.KVCacheTensors, int) {
	if len(d.kvCacheTensors) == 0 || d.contextLen <= 0 {
		d.Reset()
		return nil, 0
	}
	kv := d.kvCacheTensors
	n := d.contextLen
	d.kvCacheTensors = nil
	d.contextLen = 0
	return kv, n
}

// RestoreKVCache implements [draft.KVCacheDrafter], installing pre-populated draft KV cache
// tensors covering the first contextLen target tokens.
func (d *Drafter) RestoreKVCache(kv kvcache.KVCacheTensors, contextLen int) {
	d.Reset()
	if len(kv) == 0 || contextLen <= 0 {
		for _, t := range kv {
			if t != nil {
				t.FinalizeAll()
			}
		}
		return
	}
	d.kvCacheTensors = kv
	d.contextLen = contextLen
}

// Finalize releases the draft KV cache and all cached compiled executors.
func (d *Drafter) Finalize() {
	d.Reset()
	if d.execWithCtxDynamic != nil {
		d.execWithCtxDynamic.Finalize()
		d.execWithCtxDynamic = nil
	}
	if d.execWithCtxDynamicWrap != nil {
		d.execWithCtxDynamicWrap.Finalize()
		d.execWithCtxDynamicWrap = nil
	}
	if d.execWithCtxStatic != nil {
		d.execWithCtxStatic.Finalize()
		d.execWithCtxStatic = nil
	}
	if d.execWithCtxStaticWrap != nil {
		d.execWithCtxStaticWrap.Finalize()
		d.execWithCtxStaticWrap = nil
	}
	if d.execNoCtx != nil {
		d.execNoCtx.Finalize()
		d.execNoCtx = nil
	}
}

func (d *Drafter) getExecWithCtx(backend compute.Backend, useDynamic, wrapping bool) (*model.Exec, error) {
	if useDynamic && !wrapping && d.execWithCtxDynamic != nil {
		return d.execWithCtxDynamic, nil
	}
	if useDynamic && wrapping && d.execWithCtxDynamicWrap != nil {
		return d.execWithCtxDynamicWrap, nil
	}
	if !useDynamic && !wrapping && d.execWithCtxStatic != nil {
		return d.execWithCtxStatic, nil
	}
	if !useDynamic && wrapping && d.execWithCtxStaticWrap != nil {
		return d.execWithCtxStaticWrap, nil
	}

	exec, err := model.NewExec(backend, d.model.Scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		anchorTok := inputs[0]  // [1] Int32
		anchorPos := inputs[1]  // scalar Int32
		ctxHidden := inputs[2]  // [1, newCtxLen, targetFeatureDim]
		ctxPos := inputs[3]     // scalar Int32
		cacheNodes := inputs[4:]

		d.model.Scope = d.model.Scope.ResetVisited()
		prevWrap := d.model.useWrappingScatter
		d.model.useWrappingScatter = wrapping
		defer func() { d.model.useWrappingScatter = prevWrap }()
		cache := d.model.KVCache.DeserializeNodes(cacheNodes)
		candidateBlock, updatedCache := d.model.DraftBlock(anchorTok, anchorPos, ctxHidden, ctxPos, cache)
		serialized, err := d.model.KVCache.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}
		res := make([]*Node, 1+len(serialized))
		res[0] = candidateBlock
		copy(res[1:], serialized)
		return res
	})
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create dflash draft executor")
	}
	if d.donateStore {
		exec.DonateStore()
	}
	if useDynamic {
		// Make only ctxHidden's sequence axis dynamic (inputs[2]: [1, ctx_len, targetFeatureDim]).
		exec.WithDynamicAxes(nil, nil, []string{"", "ctx_len", ""})
		if wrapping {
			d.execWithCtxDynamicWrap = exec
			return d.execWithCtxDynamicWrap, nil
		}
		d.execWithCtxDynamic = exec
		return d.execWithCtxDynamic, nil
	}
	if wrapping {
		d.execWithCtxStaticWrap = exec
		return d.execWithCtxStaticWrap, nil
	}
	d.execWithCtxStatic = exec
	return d.execWithCtxStatic, nil
}

func (d *Drafter) getExecNoCtx(backend compute.Backend) (*model.Exec, error) {
	if d.execNoCtx != nil {
		return d.execNoCtx, nil
	}
	exec, err := model.NewExec(backend, d.model.Scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		anchorTok := inputs[0] // [1] Int32
		anchorPos := inputs[1] // scalar Int32
		cacheNodes := inputs[2:]

		d.model.Scope = d.model.Scope.ResetVisited()
		cache := d.model.KVCache.DeserializeNodes(cacheNodes)
		candidateBlock, updatedCache := d.model.DraftBlock(anchorTok, anchorPos, nil, nil, cache)
		serialized, err := d.model.KVCache.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}
		res := make([]*Node, 1+len(serialized))
		res[0] = candidateBlock
		copy(res[1:], serialized)
		return res
	})
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create dflash no-context draft executor")
	}
	if d.donateStore {
		exec.DonateStore()
	}
	d.execNoCtx = exec
	return d.execNoCtx, nil
}

// Propose implements [draft.Drafter].
//
// Under teacher-forced speculative decoding (configured via
// [github.com/gomlx/gomlx/ml/zoo/transformer/generate.Generator.WithTeacherTokens]),
// anchorToken and contextHidden come from the teacher-forced prefix while Propose remains
// strictly blind to future teacher tokens; the returned candidate block is then verified
// against the teacher token sequence by [draft.VerifyTeacherForced] / [draft.VerifyTeacherForcedPreds].
func (d *Drafter) Propose(
	backend compute.Backend,
	anchorToken int32,
	position int,
	contextHidden *tensors.Tensor,
) ([]int32, [][]float32, error) {
	newCtxLen := 0
	if contextHidden != nil && contextHidden.Rank() == 3 {
		newCtxLen = contextHidden.Shape().Dimensions[1]
	}

	// Determine where the new context hidden states start in the sequence.
	// On the initial prefill step (d.contextLen == 0), if the caller already trimmed a long prompt
	// to its trailing newCtxLen < position rows, anchor contextPos at position - newCtxLen.
	// On subsequent verify steps (d.contextLen > 0), contextHidden starts at d.contextLen whether
	// it was sliced to [1, position-d.contextLen, D] or passed unsliced as [1, BlockSize, D]
	// (trailing uncommitted rows beyond position are masked out by buildDraftAttentionMask and
	// overwritten on the next step).
	contextPos := d.contextLen
	if d.contextLen == 0 && newCtxLen > 0 && newCtxLen < position {
		contextPos = position - newCtxLen
	}

	// For sliding-window drafters, tokens older than position - SlidingWindow are strictly
	// outside the attention window and never attended to. Trim contextHidden to the last
	// SlidingWindow rows so long prefills (e.g. > 2048 tokens) never project discarded KVs.
	var trimmedCtx *tensors.Tensor
	if d.model.SlidingWindow > 0 && newCtxLen > d.model.SlidingWindow {
		keep := d.model.SlidingWindow
		drop := newCtxLen - keep
		sh := contextHidden.Shape()
		outShape := shapes.Make(sh.DType, sh.Dimensions[0], keep, sh.Dimensions[2])
		trimmedCtx = tensors.FromShape(outShape)
		rowBytes := int(outShape.ByteSize()) / keep
		startByte := drop * rowBytes
		copyBytes := keep * rowBytes
		var copyErr error
		if err := contextHidden.ConstBytes(func(src []byte) {
			copyErr = trimmedCtx.MutableBytes(func(dst []byte) {
				copy(dst[:copyBytes], src[startByte:startByte+copyBytes])
			})
		}); err != nil {
			trimmedCtx.FinalizeAll()
			return nil, nil, errors.WithMessagef(err, "failed slicing dflash context hidden tail")
		}
		if copyErr != nil {
			trimmedCtx.FinalizeAll()
			return nil, nil, errors.WithMessagef(copyErr, "failed copying dflash context hidden tail")
		}
		defer trimmedCtx.FinalizeAll()
		contextHidden = trimmedCtx
		contextPos += drop
		newCtxLen = keep
	}

	// Initialize or grow the persistent draft KV cache as needed.
	// Reserve BlockSize extra tail slots for ephemeral block KVs (written in-place via
	// DynamicUpdateSlice instead of Concatenate). For sliding-window drafters, the persistent
	// context prefix also reserves SlidingWindow + BlockSize slots so unsliced [1, BlockSize, D]
	// verify hidden writes never overwrite live sliding-window tokens.
	blockSize := d.model.BlockSize
	requiredCtx := max(position, contextPos+newCtxLen, blockSize)
	if d.model.SlidingWindow > 0 {
		// Keep a constant ctxCap = SlidingWindow + BlockSize (totalCap = SlidingWindow + 2*BlockSize)
		// whether initializing fresh or restoring from a compacted pre-wrap snapshot.
		requiredCtx = max(requiredCtx, d.model.SlidingWindow+blockSize)
	}
	if d.kvCacheTensors == nil {
		initCtx := requiredCtx
		if d.model.SlidingWindow > 0 {
			initCtx = d.model.SlidingWindow + blockSize
		} else if initCtx < 256 {
			initCtx = 256
		}
		d.kvCacheTensors = d.model.KVCache.InitializeTensors(
			1, d.model.numKVHeads(), d.model.headDim(), d.model.DType, initCtx+blockSize,
		)
	} else {
		padded, err := d.model.KVCache.PadTensors(d.kvCacheTensors, requiredCtx+blockSize)
		if err != nil {
			return nil, nil, err
		}
		for path, oldT := range d.kvCacheTensors {
			if newT, ok := padded[path]; ok && newT != oldT {
				oldT.FinalizeAll()
			}
		}
		d.kvCacheTensors = padded
	}

	serialized, err := d.model.KVCache.SerializeTensors(d.kvCacheTensors)
	if err != nil {
		return nil, nil, err
	}

	seqAxis := 2
	if d.model.KVCache.Layout == attention.LayoutBSHD {
		seqAxis = 1
	}
	cacheTotalCap := serialized[0].Shape().Dimensions[seqAxis]
	ctxCap := cacheTotalCap - blockSize

	anchorTokT := tensors.FromValue([]int32{anchorToken})
	anchorPosT := tensors.FromValue(int32(position))
	defer anchorTokT.FinalizeAll()
	defer anchorPosT.FinalizeAll()

	var outputs []*tensors.Tensor
	if newCtxLen > 0 {
		useDynamic := backend.Capabilities().HasDynamicShapes() && newCtxLen <= ctxCap
		startSlot := contextPos
		if d.model.SlidingWindow > 0 {
			startSlot = contextPos % ctxCap
		}
		wrapping := startSlot+newCtxLen > ctxCap
		exec, err := d.getExecWithCtx(backend, useDynamic, wrapping)
		if err != nil {
			return nil, nil, err
		}
		ctxPosT := tensors.FromValue(int32(contextPos))
		defer ctxPosT.FinalizeAll()

		inputs := make([]any, 4+len(serialized))
		inputs[0] = anchorTokT
		inputs[1] = anchorPosT
		inputs[2] = contextHidden
		inputs[3] = ctxPosT
		for i, t := range serialized {
			donated, err := DonateTensorBuffer(t, backend, 0)
			if err != nil {
				return nil, nil, err
			}
			inputs[4+i] = donated
		}
		outputs, err = exec.Call(inputs...)
		if err != nil {
			return nil, nil, errors.WithMessagef(err, "dflash draft step failed at position %d", position)
		}
	} else {
		exec, err := d.getExecNoCtx(backend)
		if err != nil {
			return nil, nil, err
		}
		inputs := make([]any, 2+len(serialized))
		inputs[0] = anchorTokT
		inputs[1] = anchorPosT
		for i, t := range serialized {
			donated, err := DonateTensorBuffer(t, backend, 0)
			if err != nil {
				return nil, nil, err
			}
			inputs[2+i] = donated
		}
		outputs, err = exec.Call(inputs...)
		if err != nil {
			return nil, nil, errors.WithMessagef(err, "dflash draft step (no context) failed at position %d", position)
		}
	}

	blockTensor := outputs[0]
	d.kvCacheTensors = d.model.KVCache.DeserializeTensors(outputs[1:])
	d.contextLen = position

	flat, err := tensors.CopyFlatData[int32](blockTensor)
	blockTensor.FinalizeAll()
	if err != nil {
		return nil, nil, errors.WithMessagef(err, "failed to copy dflash candidate block")
	}
	if len(flat) != d.model.BlockSize {
		return nil, nil, errors.Errorf("dflash candidate block has %d elements, expected %d", len(flat), d.model.BlockSize)
	}
	return flat, nil, nil
}

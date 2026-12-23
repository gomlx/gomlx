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

// Compile-time check that *Drafter implements draft.Drafter.
var _ draft.Drafter = (*Drafter)(nil)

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
	execWithCtxStatic      *model.Exec // Static context_len path (backends without dynamic shapes)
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
	if !useDynamic && d.execWithCtxStatic != nil {
		return d.execWithCtxStatic, nil
	}

	exec, err := model.NewExec(backend, d.model.Scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		anchorTok := inputs[0]  // [1] Int32
		anchorPos := inputs[1]  // scalar Int32
		ctxHidden := inputs[2]  // [1, newCtxLen, targetFeatureDim]
		ctxPos := inputs[3]     // scalar Int32
		cacheNodes := inputs[4:]

		d.model.Scope = d.model.Scope.ResetVisited()
		prevWrap := d.model.useWrappingScatter
		d.model.useWrappingScatter = useDynamic && wrapping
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
	contextPos := d.contextLen
	if newCtxLen > 0 && position >= newCtxLen {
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
	requiredSeq := max(position, contextPos+newCtxLen, d.model.BlockSize)
	if d.kvCacheTensors == nil {
		initLen := requiredSeq
		if d.model.SlidingWindow > 0 {
			initLen = d.model.SlidingWindow
		} else if initLen < 256 {
			initLen = 256
		}
		d.kvCacheTensors = d.model.KVCache.InitializeTensors(
			1, d.model.numKVHeads(), d.model.headDim(), d.model.DType, initLen,
		)
	} else {
		padded, err := d.model.KVCache.PadTensors(d.kvCacheTensors, requiredSeq)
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
	cacheCap := serialized[0].Shape().Dimensions[seqAxis]

	anchorTokT := tensors.FromValue([]int32{anchorToken})
	anchorPosT := tensors.FromValue(int32(position))
	defer anchorTokT.FinalizeAll()
	defer anchorPosT.FinalizeAll()

	var outputs []*tensors.Tensor
	if newCtxLen > 0 {
		useDynamic := backend.Capabilities().HasDynamicShapes() && newCtxLen <= cacheCap
		startSlot := contextPos
		if d.model.SlidingWindow > 0 {
			startSlot = contextPos % cacheCap
		}
		wrapping := startSlot+newCtxLen > cacheCap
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

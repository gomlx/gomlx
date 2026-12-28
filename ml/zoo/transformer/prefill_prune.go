// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
)

// PrefillPruneConfig controls automatic last-token pruning of trailing stateless layers during
// prefill when [CallOptions.OnlyLastTokenLogits] is true.
//
// Trailing layers that neither write to KV/linear caches nor require non-final tokens (such as
// KV-shared attention layers in Gemma 4, trailing [MLPLayer] sublayers in Dory 2.0, and
// FinalNormalization before lm_head) only need to execute on the final valid token.
//
// The zero value enables automatic detection via [Model.PrefillPruneLayer].
type PrefillPruneConfig struct {
	// Disabled turns off automatic prefill layer pruning (falling back to slicing right before
	// lm_head when OnlyLastTokenLogits is true).
	Disabled bool

	// StartLayer, when non-nil, overrides the automatically detected 0-based layer index at which
	// non-final prompt tokens may be pruned during prefill (clamped to [0, NumLayers]; NumLayers
	// prunes right before FinalNormalization).
	StartLayer *int
}

// WithPrefillPruning enables or disables automatic last-token pruning of trailing stateless layers
// during prefill when [CallOptions.OnlyLastTokenLogits] is true (enabled by default).
func (m *Model) WithPrefillPruning(enabled bool) *Model {
	m.PrefillPrune.Disabled = !enabled
	return m
}

// WithPrefillPruneLayer overrides the automatically detected 0-based layer index at which
// non-final prompt tokens are pruned during prefill when [CallOptions.OnlyLastTokenLogits] is true.
// Passing layerIdx == NumLayers prunes only FinalNormalization and lm_head; passing < 0 clears
// the override and restores automatic detection.
func (m *Model) WithPrefillPruneLayer(layerIdx int) *Model {
	if layerIdx < 0 {
		m.PrefillPrune.StartLayer = nil
		return m
	}
	v := layerIdx
	m.PrefillPrune.StartLayer = &v
	return m
}

// layerIsStatelessForPrefill reports whether layerNum writes nothing to KV/linear caches and
// can run on a single pruned final token during prefill (assuming all earlier layers ran on the
// full prompt sequence).
func (m *Model) layerIsStatelessForPrefill(layerNum int) bool {
	lt := m.getLayerType(layerNum)
	if lt == MLPLayer {
		return true
	}
	// KV-shared attention layers read K/V from earlier non-shared layers and never write to cache.
	if m.NumKVSharedLayers > 0 && layerNum >= m.NumLayers-m.NumKVSharedLayers && lt != LinearLayer {
		return true
	}
	return false
}

// PrefillPruneLayer returns the 0-based layer index at which non-final prompt tokens can be
// pruned during prefill when [CallOptions.OnlyLastTokenLogits] is true, based on the model's
// configuration:
//
//   - Returns -1 if prefill pruning is disabled ([PrefillPruneConfig.Disabled]) or NumLayers <= 0.
//   - Returns an index in [0, NumLayers) when trailing layers are stateless (e.g. 15 for Gemma 4
//     with 20 KV-shared layers, or 51 for Dory 2.0 whose final layer is an MLPLayer).
//   - Returns NumLayers when the last layer is stateful, indicating pruning happens right before
//     FinalNormalization (and lm_head).
func (m *Model) PrefillPruneLayer() int {
	if m.PrefillPrune.Disabled || m.NumLayers <= 0 {
		return -1
	}
	if m.PrefillPrune.StartLayer != nil {
		return min(max(*m.PrefillPrune.StartLayer, 0), m.NumLayers)
	}
	minLayer := 0
	if m.Architecture == ArchitectureDory2 {
		// Input and recurrent blocks loop/feed back into earlier stateful layers; only the output
		// block can have trailing stateless layers.
		minLayer = min(max(m.NumInputLayers+m.NumRecurrentLayers, 0), m.NumLayers)
	}
	pruneLayer := m.NumLayers
	for i := m.NumLayers - 1; i >= minLayer; i-- {
		if m.layerIsStatelessForPrefill(i) {
			pruneLayer = i
		} else {
			break
		}
	}
	return pruneLayer
}

// resolvePrefillPruneLayer computes the effective 0-based layer index (in [0, m.NumLayers]) at
// which x may be pruned to its final valid token for a specific forward call.
//
// In addition to [Model.PrefillPruneLayer], it accounts for:
//   - allowPrune and options.OnlyLastTokenLogits (AllLayers passes allowPrune=false),
//   - single-token decode (seqLen == 1 already; returns ok=false),
//   - options.CaptureHiddenLayers (delays pruning until after the highest captured layer), and
//   - attention-specific constraints when any pruned layer is a KV-shared attention layer rather
//     than a purely pointwise MLPLayer / FinalNormalization.
func (m *Model) resolvePrefillPruneLayer(x *Node, options CallOptions, allowPrune bool) (pruneLayer int, ok bool) {
	if !allowPrune || !options.OnlyLastTokenLogits {
		return -1, false
	}
	// Single-token decode already has seqLen == 1; nothing to prune.
	if x.Shape().Dimensions[1] == 1 {
		return -1, false
	}
	pruneLayer = m.PrefillPruneLayer()
	if pruneLayer < 0 {
		return -1, false
	}

	// Never prune before a layer whose full-sequence hidden state was requested (e.g. DFlash2).
	for _, layerIdx := range options.CaptureHiddenLayers {
		if layerIdx+1 > pruneLayer {
			pruneLayer = layerIdx + 1
		}
	}
	if pruneLayer > m.NumLayers {
		pruneLayer = m.NumLayers
	}

	// Dynamic Gather requires a static batch axis unless slicing static S without SeqLen.
	if x.Shape().Dimensions[0] == shapes.DynamicDim && (x.Shape().Dimensions[1] == shapes.DynamicDim || options.SeqLen != nil) {
		return -1, false
	}

	// Check whether any layer in [pruneLayer, NumLayers) performs cross-token attention (i.e.
	// KV-shared attention layers, which depend on scalar positionNode and cannot handle external
	// masks, padded Cache+SeqLen, or per-batch heterogeneous SeqLen).
	// Purely pointwise trailing layers (MLPLayer and FinalNormalization) have no such dependency.
	hasAttentionAfterPrune := false
	for i := pruneLayer; i < m.NumLayers; i++ {
		if m.getLayerType(i) != MLPLayer {
			hasAttentionAfterPrune = true
			break
		}
	}
	if hasAttentionAfterPrune || (m.HiddenSizePerLayerInput > 0 && pruneLayer < m.NumLayers) {
		attnBlocked := options.AttentionMask != nil ||
			(options.Cache != nil && options.SeqLen != nil) ||
			(options.SeqLen != nil && options.SeqLen.Rank() > 0 && x.Shape().Dimensions[0] != 1)
		if attnBlocked {
			// Advance pruneLayer past the last non-MLP layer (or to NumLayers if PLE is active)
			// so pointwise trailing MLPLayers and FinalNormalization can still be pruned safely.
			pointwiseStart := m.NumLayers
			if m.HiddenSizePerLayerInput == 0 {
				for i := m.NumLayers - 1; i >= pruneLayer; i-- {
					if m.getLayerType(i) == MLPLayer {
						pointwiseStart = i
					} else {
						break
					}
				}
			}
			pruneLayer = pointwiseStart
		}
	}

	return pruneLayer, true
}

// extractLastToken3D extracts the single sequence element at scalar int32 index lastIdx
// from a 3D tensor x of shape [B, S, D], returning shape [B, 1, D].
func extractLastToken3D(x, lastIdx *Node) *Node {
	if x.Shape().Dimensions[0] == 1 {
		// Fast zero-transpose path for batch=1: [1, S, D] -> [S, D] -> Gather -> [1, 1, D].
		flat := DynamicReshape(x, DimensionSpecFor(x, 1), StaticDim(x.Shape().Dimensions[2]))
		return ExpandAxes(Gather(flat, lastIdx), 0, 1)
	}
	// General batch path: [B, S, D] -> [S, B, D] -> Gather -> [B, 1, D].
	transposed := Transpose(x, 0, 1)
	return ExpandDims(Gather(transposed, lastIdx), 1)
}

// extractLastToken slices or gathers the final valid token per batch element from x ([B, S, D]),
// returning [B, 1, D] and (when the last index is uniform across the batch) the scalar int32
// lastIdx. For heterogeneous per-batch seqLen (B > 1, seqLen rank > 0), scalarLastIdx is nil.
func extractLastToken(x, seqLen *Node) (prunedX *Node, scalarLastIdx *Node) {
	g := x.Graph()
	if seqLen != nil {
		seqLenI32 := ConvertDType(seqLen, dtypes.Int32)
		lastIdx := SubScalar(seqLenI32, 1)
		if lastIdx.Rank() == 0 || x.Shape().Dimensions[0] == 1 {
			if lastIdx.Rank() == 1 {
				lastIdx = Squeeze(lastIdx, 0)
			}
			return extractLastToken3D(x, lastIdx), lastIdx
		}
		// Per-batch heterogeneous SeqLen: gather x[b, seqLen[b]-1, :] -> [B, 1, D].
		batchSpec := DimensionSpecFor(x, 0)
		batchIdx := DynamicIota(g, dtypes.Int32, 0, batchSpec)
		indices := Concatenate([]*Node{ExpandDims(batchIdx, -1), ExpandDims(lastIdx, -1)}, -1)
		return ExpandDims(Gather(x, indices), 1), nil
	}
	if x.Shape().Dimensions[1] != shapes.DynamicDim {
		lastIdx := Const(g, int32(x.Shape().Dimensions[1]-1))
		return Slice(x, AxisRange(), AxisRange(-1), AxisRange()), lastIdx
	}
	lastIdx := SubScalar(ConvertDType(DimensionSize(x, 1), dtypes.Int32), 1)
	return extractLastToken3D(x, lastIdx), lastIdx
}

// prunePrefillState prunes x, optional perLayerInputs, positionNode, and passCache down to the
// final valid token (seqLen = 1) at the prefill prune boundary.
func prunePrefillState(
	x, positionNode, perLayerInputs *Node,
	perLayerInputsTransposed bool,
	options CallOptions,
) (prunedX, prunedPos, prunedPLE *Node, prunedPassCache *forwardPassCache) {
	prunedX, lastIdx := extractLastToken(x, options.SeqLen)
	prunedPLE = perLayerInputs
	if perLayerInputs != nil && lastIdx != nil {
		if perLayerInputsTransposed {
			if options.SeqLen == nil && perLayerInputs.Shape().Dimensions[2] != shapes.DynamicDim {
				prunedPLE = Slice(perLayerInputs, AxisRange(), AxisRange(), AxisRange(-1), AxisRange())
			} else {
				prunedPLE = GatherAxis(perLayerInputs, ExpandAxes(lastIdx, 0), 2)
			}
		} else {
			if options.SeqLen == nil && perLayerInputs.Shape().Dimensions[1] != shapes.DynamicDim {
				prunedPLE = Slice(perLayerInputs, AxisRange(), AxisRange(-1), AxisRange(), AxisRange())
			} else {
				prunedPLE = GatherAxis(perLayerInputs, ExpandAxes(lastIdx, 0), 1)
			}
		}
	}
	prunedPos = positionNode
	if lastIdx != nil {
		if kvcache.IsConstZeroInt(positionNode) {
			prunedPos = lastIdx
		} else {
			prunedPos = Add(ConvertDType(positionNode, dtypes.Int32), lastIdx)
		}
	}
	prunedPassCache = &forwardPassCache{
		ropeTables:    make(map[ropeCacheKey]*pos.RoPEWithCosSin),
		prunedLastIdx: lastIdx,
	}
	return prunedX, prunedPos, prunedPLE, prunedPassCache
}

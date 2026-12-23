// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package dflash

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
	"github.com/gomlx/gomlx/ml/nn"
	"github.com/gomlx/gomlx/support/exceptions"
)

// selectCandidateBlock runs DFlash2's low-rank CandidateSelector over the top-K unary candidates
// at each masked block position sequentially, returning [B, blockSize] Int32 token IDs with
// anchorToken at position 0.
//
// For each position t in [0, numDraft):
//
//	ctx_t    = predecessor_codebook[prev_id] * hidden_projection(maskedHidden[:, t, :])
//	score(k) = topKValues[:, t, k] + dot(ctx_t, successor_codebook[topKIDs[:, t, k]])
//	chosen_t = topKIDs[:, t, argmax_k(score(k))]
//
// Parameters under selectorScope:
//   - predecessor_codebook: [vocabSize, rank] (Gaussian std=0.02 initialized)
//   - successor_codebook:   [vocabSize, rank] (zero-initialized -> exact unary no-op at init)
//   - hidden_projection/dense/weights: linear hiddenSize -> rank (no bias)
func selectCandidateBlock(
	selectorScope *model.Scope,
	anchorToken *Node,
	maskedHidden *Node,
	unaryLogits *Node,
	vocabSize, rank, topK int,
	dtype dtypes.DType,
	transposedWeights bool,
) *Node {
	if rank < 1 {
		exceptions.Panicf("dflash CandidateSelector: selector rank must be >= 1, got %d", rank)
	}
	if topK < 1 || topK > vocabSize {
		exceptions.Panicf("dflash CandidateSelector: selector topK=%d must be in [1, vocabSize=%d]", topK, vocabSize)
	}
	if maskedHidden.Rank() != 3 || unaryLogits.Rank() != 3 {
		exceptions.Panicf("dflash CandidateSelector: expected rank-3 maskedHidden (%s) and unaryLogits (%s)",
			maskedHidden.Shape(), unaryLogits.Shape())
	}

	g := unaryLogits.Graph()
	batchSize := maskedHidden.Shape().Dimensions[0]
	numDraft := maskedHidden.Shape().Dimensions[1]
	if batchSize == shapes.DynamicDim || numDraft == shapes.DynamicDim {
		exceptions.Panicf("dflash CandidateSelector: batchSize and blockSize must be static, got %s", maskedHidden.Shape())
	}

	predVar := selectorScope.WithInitializer(initializer.RandomNormalFn(selectorScope, 0.02)).
		VariableWithShape("predecessor_codebook", shapes.Make(dtype, vocabSize, rank))
	succVar := selectorScope.WithInitializer(initializer.Zero).
		VariableWithShape("successor_codebook", shapes.Make(dtype, vocabSize, rank))

	layout := compute.DenseLayoutInputOutputs
	if transposedWeights {
		layout = compute.DenseLayoutOutputsInput
	}
	projHidden := layers.NewDense(selectorScope.In("hidden_projection"), maskedHidden, rank).
		WithBias(false).
		WithLayout(layout).
		Done() // [B, numDraft, rank]

	// Extract top-K unary candidates per draft position in parallel.
	topKValues, topKIDs := TopK(unaryLogits, topK, -1) // [B, numDraft, K] float, [B, numDraft, K] int32

	// Gather all successor codebook embeddings in parallel: [B, numDraft, K, rank].
	succEmbeds := gatherCodebook(g, succVar, topKIDs)

	// Hoist Float32 casts and pre-multiply successor embeddings by projected hidden states once
	// in parallel outside the sequential loop:
	//   dot(prevEmbed * h_t, succEmbeds[t, k]) == dot(prevEmbed, h_t * succEmbeds[t, k])
	// This removes per-step projHidden slicing, casts, and context multiplies from the sequential
	// dependency chain.
	projHiddenF32 := projHidden
	if projHiddenF32.DType() != dtypes.Float32 {
		projHiddenF32 = ConvertDType(projHiddenF32, dtypes.Float32)
	}
	succEmbedsF32 := succEmbeds
	if succEmbedsF32.DType() != dtypes.Float32 {
		succEmbedsF32 = ConvertDType(succEmbedsF32, dtypes.Float32)
	}
	weightedSucc := Mul(succEmbedsF32, ExpandDims(projHiddenF32, 2)) // [B, numDraft, K, rank] Float32

	topKValuesF32 := topKValues
	if topKValuesF32.DType() != dtypes.Float32 {
		topKValuesF32 = ConvertDType(topKValuesF32, dtypes.Float32)
	}

	// Normalize anchorToken to [B] Int32.
	prevID := anchorToken
	if prevID.DType() != dtypes.Int32 {
		prevID = ConvertDType(prevID, dtypes.Int32)
	}
	if prevID.Rank() == 0 {
		prevID = ExpandDims(prevID, 0)
	} else if prevID.Rank() == 2 && prevID.Shape().Dimensions[1] == 1 {
		prevID = Squeeze(prevID, 1)
	}

	// Fast path for batchSize == 1 (standard inference): squeeze batch axis 0 once so all per-step
	// slices operate contiguously along axis 0 and 1D candidate gathers avoid batchIdx + Concatenate.
	if batchSize == 1 {
		weightedSucc3 := Squeeze(weightedSucc, 0) // [numDraft, K, rank]
		topKValues2 := Squeeze(topKValuesF32, 0)  // [numDraft, K]
		topKIDs2 := Squeeze(topKIDs, 0)           // [numDraft, K]

		chosenCols := make([]*Node, 0, numDraft+1)
		chosenCols = append(chosenCols, prevID) // [1] Int32

		for t := range numDraft {
			prevEmbed := gatherCodebook(g, predVar, prevID) // [1, rank]
			if prevEmbed.DType() != dtypes.Float32 {
				prevEmbed = ConvertDType(prevEmbed, dtypes.Float32)
			}
			wSuccT := Squeeze(Slice(weightedSucc3, AxisElem(t), AxisRange(), AxisRange()), 0) // [K, rank]
			transScores := ReduceSum(Mul(prevEmbed, wSuccT), -1)                              // [K]

			unaryT := Squeeze(Slice(topKValues2, AxisElem(t), AxisRange()), 0) // [K]
			totalScores := Add(unaryT, transScores)                            // [K]

			bestKIdx := Reshape(ArgMax(totalScores, -1, dtypes.Int32), 1, 1) // [1, 1] Int32
			candIDsT := Squeeze(Slice(topKIDs2, AxisElem(t), AxisRange()), 0)
			chosenT := Gather(candIDsT, bestKIdx) // [1] Int32

			chosenCols = append(chosenCols, chosenT)
			prevID = chosenT
		}
		return ExpandDims(Concatenate(chosenCols, 0), 0) // [1, blockSize] Int32
	}

	chosenCols := make([]*Node, 0, numDraft+1)
	chosenCols = append(chosenCols, ExpandDims(prevID, -1))
	batchIdx := Iota(g, shapes.Make(dtypes.Int32, batchSize), 0)

	for t := range numDraft {
		// Predecessor codebook lookup: [B, rank].
		prevEmbed := gatherCodebook(g, predVar, prevID)
		if prevEmbed.DType() != dtypes.Float32 {
			prevEmbed = ConvertDType(prevEmbed, dtypes.Float32)
		}

		wSuccT := Squeeze(Slice(weightedSucc, AxisRange(), AxisElem(t), AxisRange(), AxisRange()), 1) // [B, K, rank]
		transScores := ReduceSum(Mul(ExpandDims(prevEmbed, 1), wSuccT), -1)                           // [B, K]

		unaryT := Squeeze(Slice(topKValuesF32, AxisRange(), AxisElem(t), AxisRange()), 1) // [B, K]
		totalScores := Add(unaryT, transScores)                                           // [B, K]

		bestKIdx := ArgMax(totalScores, -1, dtypes.Int32)                                       // [B]
		candIDsT := Squeeze(Slice(topKIDs, AxisRange(), AxisElem(t), AxisRange()), 1)           // [B, K]
		gatherIdx := Concatenate([]*Node{ExpandDims(batchIdx, -1), ExpandDims(bestKIdx, -1)}, -1) // [B, 2]
		chosenT := Gather(candIDsT, gatherIdx)                                                  // [B] int32

		chosenCols = append(chosenCols, ExpandDims(chosenT, -1))
		prevID = chosenT
	}

	return Concatenate(chosenCols, 1) // [B, blockSize] Int32
}

// gatherCodebook looks up rows of a [vocabSize, rank] codebook variable (regular or quantized).
func gatherCodebook(g *Graph, v *model.Variable, indices *Node) *Node {
	if indices.DType() != dtypes.Int32 {
		indices = ConvertDType(indices, dtypes.Int32)
	}
	idxWithAxis := ExpandDims(indices, -1)
	if v.Quantization() != nil {
		return nn.QuantizedGather(v.NodeValue(g), idxWithAxis, v.Quantization().ToGraph(g))
	}
	return Gather(v.NodeValue(g), idxWithAxis)
}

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

	// Normalize anchorToken to [B] Int32.
	prevID := ConvertDType(anchorToken, dtypes.Int32)
	if prevID.Rank() == 0 {
		prevID = ExpandDims(prevID, 0)
	} else if prevID.Rank() == 2 && prevID.Shape().Dimensions[1] == 1 {
		prevID = Squeeze(prevID, 1)
	}

	chosenCols := make([]*Node, 0, numDraft+1)
	chosenCols = append(chosenCols, ExpandDims(prevID, -1))
	batchIdx := Iota(g, shapes.Make(dtypes.Int32, batchSize), 0)

	for t := range numDraft {
		// Predecessor codebook lookup: [B, rank].
		prevEmbed := gatherCodebook(g, predVar, prevID)
		hT := Squeeze(Slice(projHidden, AxisRange(), AxisElem(t), AxisRange()), 1) // [B, rank]

		// Bilinear context in Float32 for numerical accuracy across BF16/F16/F32 checkpoints.
		ctx := Mul(ConvertDType(prevEmbed, dtypes.Float32), ConvertDType(hT, dtypes.Float32)) // [B, rank]

		candEmbedsT := Squeeze(Slice(succEmbeds, AxisRange(), AxisElem(t), AxisRange(), AxisRange()), 1) // [B, K, rank]
		transScores := ReduceSum(Mul(ExpandDims(ctx, 1), ConvertDType(candEmbedsT, dtypes.Float32)), -1) // [B, K]

		unaryT := ConvertDType(Squeeze(Slice(topKValues, AxisRange(), AxisElem(t), AxisRange()), 1), dtypes.Float32) // [B, K]
		totalScores := Add(unaryT, transScores)                                                                      // [B, K]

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
	idxWithAxis := ExpandDims(ConvertDType(indices, dtypes.Int32), -1)
	if v.Quantization() != nil {
		return nn.QuantizedGather(v.NodeValue(g), idxWithAxis, v.Quantization().ToGraph(g))
	}
	return Gather(v.NodeValue(g), idxWithAxis)
}

// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package nn

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/internal/graphbridge"
)

// RoPEConfig configures Rotary Position Embeddings (RoPE) for nn.RoPE.
type RoPEConfig = compute.FusedRoPEConfig

// RoPE applies Rotary Position Embeddings to x using pre-computed cos and sin tables.
//
// If the backend supports OpTypeFusedRoPE, the fused kernel is used (with a single-kernel
// inverse-rotation VJP for dx); otherwise the operation seamlessly falls back to primitive
// graph ops via graphbridge.FusedOpCaller.
//
// Inputs:
//   - x: floating-point tensor shaped [..., seqLen, ..., headDim], where config.SeqAxis
//     identifies the sequence axis (negative values count from the end).
//   - cos, sin: pre-computed cosine and sine tables shaped [seqLen, rotaryHalfDim],
//     [b_0, ..., b_{seqAxis-1}, seqLen, rotaryHalfDim], or full-rank [d_0, ..., d_{rank-2}, rotaryHalfDim].
//     For Float16/BFloat16 x, cos/sin may be either x's dtype or Float32 (preferred for higher accuracy).
func RoPE(x, cos, sin *Node, config RoPEConfig) *Node {
	canonicalSeqAxis := MustAdjustAxis(config.SeqAxis, x)
	cfg := config
	cfg.SeqAxis = canonicalSeqAxis

	decomposed := func() *Node {
		return ropeDecomposed(x, cos, sin, cfg)
	}

	xDType := x.DType()
	cosDType := cos.DType()
	validDType := xDType == dtypes.Float32 || xDType == dtypes.Float64 || xDType == dtypes.Float16 || xDType == dtypes.BFloat16
	validTableDType := cosDType == xDType || (xDType.IsHalfPrecision() && cosDType == dtypes.Float32)
	cosRank := cos.Rank()
	validRank := cosRank == 2 || cosRank == canonicalSeqAxis+2 || cosRank == x.Rank()

	if validDType && validTableDType && cos.Shape().Equal(sin.Shape()) && validRank {
		res, _ := graphbridge.FusedOpCaller(
			func() *Node { return graphbridge.FusedRoPE(x, cos, sin, cfg) },
			decomposed,
			false,
		)
		return res
	}

	return decomposed()
}

// ropeDecomposed implements RoPE using primitive graph ops.
func ropeDecomposed(x, cos, sin *Node, cfg RoPEConfig) *Node {
	rank := x.Rank()
	headDim := x.Shape().Dimensions[rank-1]
	rotaryHalfDim := cos.Shape().Dimensions[cos.Rank()-1]
	rotaryDim := rotaryHalfDim * 2
	dimStart := cfg.DimStart
	dimEnd := dimStart + rotaryDim

	if cos.DType() != x.DType() {
		cos = ConvertDType(cos, x.DType())
		sin = ConvertDType(sin, x.DType())
	}
	if cfg.Inverse {
		sin = Neg(sin)
	}

	var xPre, xRotate, xPost *Node
	if dimStart > 0 || dimEnd < headDim {
		if dimStart > 0 {
			xPre = Slice(x, AxisRange().Spacer(), AxisRange(0, dimStart))
		}
		xRotate = Slice(x, AxisRange().Spacer(), AxisRange(dimStart, dimEnd))
		if dimEnd < headDim {
			xPost = Slice(x, AxisRange().Spacer(), AxisRange(dimEnd, headDim))
		}
	} else {
		xRotate = x
	}

	var x1, x2 *Node
	if cfg.Interleaved {
		x1 = Slice(xRotate, AxisRange().Spacer(), AxisRange(0, rotaryDim).Stride(2))
		x2 = Slice(xRotate, AxisRange().Spacer(), AxisRange(1, rotaryDim).Stride(2))
	} else {
		x1 = Slice(xRotate, AxisRange().Spacer(), AxisRange(0, rotaryHalfDim))
		x2 = Slice(xRotate, AxisRange().Spacer(), AxisRange(rotaryHalfDim, rotaryDim))
	}

	// Expand and broadcast cos/sin to match x1's shape.
	cosB, sinB := expandRoPETablesForBroadcast(cos, sin, x1, cfg.SeqAxis)

	rotatedX1 := Sub(Mul(x1, cosB), Mul(x2, sinB))
	rotatedX2 := Add(Mul(x1, sinB), Mul(x2, cosB))

	var xRotated *Node
	if cfg.Interleaved {
		stacked := Stack([]*Node{rotatedX1, rotatedX2}, -1)
		specs := DimensionSpecsFor(stacked)
		newSpecs := append(specs[:len(specs)-2], StaticDim(rotaryDim))
		xRotated = DynamicReshape(stacked, newSpecs...)
	} else {
		xRotated = Concatenate([]*Node{rotatedX1, rotatedX2}, -1)
	}

	if xPre == nil && xPost == nil {
		return xRotated
	}
	parts := make([]*Node, 0, 3)
	if xPre != nil {
		parts = append(parts, xPre)
	}
	parts = append(parts, xRotated)
	if xPost != nil {
		parts = append(parts, xPost)
	}
	return Concatenate(parts, -1)
}

func expandRoPETablesForBroadcast(cos, sin, target *Node, canonicalSeqAxis int) (*Node, *Node) {
	if cos.Rank() < canonicalSeqAxis+2 {
		cos = ExpandLeftToRank(cos, canonicalSeqAxis+2)
		sin = ExpandLeftToRank(sin, canonicalSeqAxis+2)
	}
	for cos.Rank() < target.Rank() {
		cos = ExpandAxes(cos, -2)
		sin = ExpandAxes(sin, -2)
	}
	return BroadcastLike(cos, target), BroadcastLike(sin, target)
}

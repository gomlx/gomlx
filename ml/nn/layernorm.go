// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package nn

import (
	"slices"
	"sort"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/internal/graphbridge"
)

// LayerNorm performs layer normalization on x over the given axes with the
// specified epsilon. gamma and beta are optional (nil means skip scale/shift).
// mask is optional (nil means no masking). When a mask is provided, the
// decomposed path is always used (fused ops don't support masking).
//
// If the backend supports fused LayerNorm, the optimized native implementation
// is used; otherwise the operation is decomposed into primitives. Fallback is
// handled automatically via graphbridge.FusedOpCaller.
func LayerNorm(x *Node, axes []int, epsilon float64, gamma, beta, mask *Node) *Node {
	decomposed := func() *Node {
		return layerNormDecomposed(x, axes, epsilon, gamma, beta, mask)
	}

	// Only try fused when there's no mask (fused ops don't support masking).
	if mask == nil {
		backend := x.Graph().Backend()
		hasFusedLayerNormVJP := backend != nil && backend.Capabilities().Operations[compute.OpTypeFusedLayerNormVJP]
		cfg := compute.FusedLayerNormConfig{
			Axes:    axes,
			Epsilon: epsilon,
		}
		res, _ := graphbridge.FusedOpCaller(
			func() *Node { return graphbridge.FusedLayerNorm(x, gamma, beta, cfg) },
			decomposed,
			!hasFusedLayerNormVJP,
		)
		return res
	}

	return decomposed()
}

// RMSNorm performs Root Mean Square (RMS) normalization on x over the given axes:
//
//	y = x / sqrt(mean(x^2) + epsilon) * (gamma + gammaOffset)
//
// gamma is optional (nil skips scaling). normDType specifies the dtype used for internal
// reduction/normalization statistics (InvalidDType defaults to Float32 for 16-bit floats
// and x's dtype otherwise).
//
// If the backend supports FusedLayerNorm with RMSNorm=true, the fused kernel is used;
// otherwise it falls back cleanly to decomposed primitives.
func RMSNorm(x, gamma *Node, axes []int, epsilon, gammaOffset float64, normDType dtypes.DType) *Node {
	origDType := x.DType()
	effectiveNormDType := normDType
	if effectiveNormDType == dtypes.InvalidDType {
		if origDType == dtypes.Float16 || origDType == dtypes.BFloat16 {
			effectiveNormDType = dtypes.Float32
		} else {
			effectiveNormDType = origDType
		}
	}

	decomposed := func() *Node {
		return rmsNormDecomposed(x, gamma, axes, epsilon, gammaOffset, effectiveNormDType)
	}

	// Only attempt fused when gamma (if present) matches x's dtype; mixed-dtype parameters
	// (e.g. Float32 gamma with Float16 activations) use the decomposed path directly.
	if gamma != nil && gamma.DType() != origDType {
		return decomposed()
	}

	backend := x.Graph().Backend()
	hasFusedVJP := backend != nil &&
		backend.Capabilities().Operations[compute.OpTypeFusedLayerNormVJP] &&
		(origDType == dtypes.Float32 || origDType == dtypes.Float64)
	cfg := compute.FusedLayerNormConfig{
		Axes:               axes,
		Epsilon:            epsilon,
		RMSNorm:            true,
		GammaOffset:        gammaOffset,
		NormalizationDType: effectiveNormDType,
	}
	res, _ := graphbridge.FusedOpCaller(
		func() *Node { return graphbridge.FusedLayerNorm(x, gamma, nil, cfg) },
		decomposed,
		!hasFusedVJP,
	)
	return res
}

func rmsNormDecomposed(x, gamma *Node, axes []int, epsilon, gammaOffset float64, normDType dtypes.DType) *Node {
	origDType := x.DType()
	xNorm := ConvertDType(x, normDType)
	shape := xNorm.Shape()
	rank := xNorm.Rank()

	x2 := Square(xNorm)
	rmsX := ReduceAndKeep(x2, ReduceMean, axes...)
	if epsilon != 0 {
		rmsX = AddScalar(rmsX, epsilon)
	}
	rmsX = Sqrt(rmsX)
	xNorm = Div(xNorm, rmsX)
	if gamma != nil {
		scale := ConvertDType(gamma, normDType)
		if gammaOffset != 0 {
			scale = AddScalar(scale, gammaOffset)
		}
		normAxes := make([]int, len(axes))
		for i, a := range axes {
			normAxes[i] = MustAdjustAxis(a, xNorm)
		}
		sort.Ints(normAxes)
		scaleToXShape := slices.Repeat([]int{1}, rank)
		for _, axis := range normAxes {
			scaleToXShape[axis] = shape.Dimensions[axis]
		}
		scale = Reshape(scale, scaleToXShape...)
		xNorm = Mul(xNorm, scale)
	}
	return ConvertDType(xNorm, origDType)
}

// layerNormDecomposed implements LayerNorm using primitive graph ops.
func layerNormDecomposed(x *Node, axes []int, epsilon float64, gamma, beta, mask *Node) *Node {
	var mean *Node
	if mask == nil {
		mean = ReduceAndKeep(x, ReduceMean, axes...)
	} else {
		mean = MaskedReduceAndKeep(x, mask, MaskedReduceMean, axes...)
	}
	xCentered := Sub(x, mean)
	if mask != nil {
		xCentered = Where(mask, xCentered, ZerosLike(xCentered))
	}
	var variance *Node
	if mask == nil {
		variance = ReduceAndKeep(Square(xCentered), ReduceMean, axes...)
	} else {
		variance = MaskedReduceAndKeep(Square(xCentered), mask, MaskedReduceMean, axes...)
	}
	eps := ConstAs(x, epsilon)
	normalized := Mul(xCentered, Rsqrt(Add(variance, eps)))
	if gamma != nil {
		if gamma.Rank() < normalized.Rank() {
			gamma = ExpandLeftToRank(gamma, normalized.Rank())
		}
		normalized = Mul(normalized, gamma)
	}
	if beta != nil {
		if beta.Rank() < normalized.Rank() {
			beta = ExpandLeftToRank(beta, normalized.Rank())
		}
		normalized = Add(normalized, beta)
	}
	return normalized
}

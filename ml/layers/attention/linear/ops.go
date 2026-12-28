// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package linear

import (
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/nn"
)

// CausalDepthwiseConv1D computes a causal depthwise 1D convolution on channels-last input x
// shaped [B, S, C] with kernel weightKC shaped [K, C] and an optional previous convolution state
// convState shaped [B, K-1, C].
//
// It supports both static and dynamic batch/sequence dimensions across all backends:
//   - For static S == 1 (autoregressive decode), it computes the K-tap dot product directly without slicing.
//   - For static S > 1 or dynamic S, it sums K shifted taps directly (avoiding generic grouped-conv overhead).
//
// Returns (out [B, S, C], newConvState [B, K-1, C] or nil when returnState is false or K <= 1).
func CausalDepthwiseConv1D(x, convState, weightKC *Node, kernelSize int, returnState bool) (out, newConvState *Node) {
	return causalDepthwiseConv1D(x, convState, weightKC, nil, kernelSize, returnState, false)
}

func causalDepthwiseConv1D(x, convState, weightKC, seqLen *Node, kernelSize int, returnState, implicitLeftPad bool) (out, newConvState *Node) {
	g := x.Graph()
	origDType := x.DType()
	batchDim := x.Shape().Dimensions[0]
	seqDim := x.Shape().Dimensions[1]
	convDim := x.Shape().Dimensions[2]
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	padLen := kernelSize - 1

	workDType := origDType
	if workDType.IsHalfPrecision() {
		workDType = dtypes.Float32
	}

	// Fast path for single-token decode (static S == 1): construct [B, K, C] and reduce directly.
	if seqDim == 1 {
		var padded *Node
		if convState != nil {
			padded = Concatenate([]*Node{convState, x}, 1)
		} else if padLen > 0 {
			zeros := DynamicBroadcastInDim(ScalarZero(g, origDType), nil, batchSpec, StaticDim(padLen), StaticDim(convDim))
			padded = Concatenate([]*Node{zeros, x}, 1)
		} else {
			padded = x
		}
		if returnState && padLen > 0 {
			newConvState = Slice(padded, AxisRange(), AxisRange(1, 1+padLen), AxisRange())
		}
		paddedW := ConvertDType(padded, workDType)
		wRow := ExpandDims(ConvertDType(weightKC, workDType), 0) // [1, K, C]
		acc := ReduceSum(Mul(paddedW, wRow), 1)                  // [B, C]
		return ExpandDims(ConvertDType(acc, origDType), 1), newConvState
	}

	// When convState == nil and implicitLeftPad is allowed (inference), avoid materializing a
	// full-sequence zero-padded copy [B, padLen+S, C]: pass left padding directly to ConvGeneral
	// and extract only the last padLen valid rows for newConvState.
	if convState == nil && implicitLeftPad {
		if returnState && padLen > 0 {
			if seqLen == nil && seqDim != shapes.DynamicDim && seqDim >= padLen {
				newConvState = Slice(x, AxisRange(), AxisRange(seqDim-padLen, seqDim), AxisRange())
			} else if seqLen == nil && seqDim != shapes.DynamicDim {
				// Static short sequence (S < padLen): left-pad only the tiny [B, padLen, C] state.
				zeros := DynamicBroadcastInDim(ScalarZero(g, origDType), nil, batchSpec, StaticDim(padLen-seqDim), StaticDim(convDim))
				newConvState = Concatenate([]*Node{zeros, x}, 1)
			} else {
				// Dynamic S or per-batch seqLen: gather only padLen rows at t = seqLen - padLen + [0..padLen-1],
				// clamping negative indices to 0 and zeroing out positions where t < 0.
				var seqLenI32 *Node
				if seqLen != nil {
					seqLenI32 = ConvertDType(seqLen, dtypes.Int32)
				} else {
					seqLenI32 = ConvertDType(DimensionSize(x, 1), dtypes.Int32)
				}
				offsets := Iota(g, shapes.Make(dtypes.Int32, padLen), 0) // [padLen]
				zeroI32 := ScalarZero(g, dtypes.Int32)
				if seqLenI32.Rank() == 0 || batchDim == 1 {
					seqLenScalar := seqLenI32
					if seqLenScalar.Rank() == 1 {
						seqLenScalar = Squeeze(seqLenScalar, 0)
					}
					rawPos := SubScalar(Add(offsets, seqLenScalar), padLen) // [padLen]
					valid := GreaterOrEqual(rawPos, zeroI32)                // [padLen]
					safeIdx := ExpandDims(Max(rawPos, zeroI32), -1)         // [padLen, 1]
					var gathered *Node
					if batchDim == 1 {
						flat := DynamicReshape(x, DimensionSpecFor(x, 1), StaticDim(convDim))
						gathered = ExpandDims(Gather(flat, safeIdx), 0) // [1, padLen, C]
					} else {
						xT := Transpose(x, 0, 1) // [S, B, C]
						gathered = Transpose(Gather(xT, safeIdx), 0, 1)
					}
					validMask := BroadcastLike(Reshape(valid, 1, padLen, 1), gathered)
					newConvState = Where(validMask, gathered, ZerosLike(gathered))
				} else {
					batchIdx := DynamicIota(g, dtypes.Int32, 0, batchSpec)
					rawPos := SubScalar(Add(ExpandDims(seqLenI32, 1), ExpandDims(offsets, 0)), padLen) // [B, padLen]
					valid := GreaterOrEqual(rawPos, zeroI32)                                           // [B, padLen]
					safePos := Max(rawPos, zeroI32)                                                    // [B, padLen]
					bIdx := DynamicBroadcastInDim(ExpandDims(batchIdx, 1), []int{0, 1}, batchSpec, StaticDim(padLen))
					indices := Concatenate([]*Node{ExpandDims(bIdx, -1), ExpandDims(safePos, -1)}, -1) // [B, padLen, 2]
					gathered := Gather(x, indices)                                                     // [B, padLen, C]
					validMask := BroadcastLike(ExpandDims(valid, -1), gathered)
					newConvState = Where(validMask, gathered, ZerosLike(gathered))
				}
			}
		}

		xW := ConvertDType(x, workDType)
		kernel := Reshape(ConvertDType(weightKC, workDType), kernelSize, 1, convDim)
		convBuilder := Convolve(xW, kernel).
			ChannelsAxis(images.ChannelsLast).
			ChannelGroupCount(convDim)
		if padLen > 0 {
			convBuilder = convBuilder.PaddingPerDim([][2]int{{padLen, 0}})
		}
		convOut := convBuilder.Done()
		if seqDim == shapes.DynamicDim {
			convOut = DynamicReshape(convOut, batchSpec, seqSpec, StaticDim(convDim))
		}
		return ConvertDType(convOut, origDType), newConvState
	}

	// Stateful / training path: left-prepend convState (or zeros when convState == nil) to x [B, S, C].
	var padded *Node
	if convState != nil {
		padded = Concatenate([]*Node{convState, x}, 1)
	} else if padLen > 0 {
		zeros := DynamicBroadcastInDim(ScalarZero(g, origDType), nil, batchSpec, StaticDim(padLen), StaticDim(convDim))
		padded = Concatenate([]*Node{zeros, x}, 1)
	} else {
		padded = x
	}

	// Extract updated conv state: the last padLen valid tokens of padded, shaped [B, padLen, C].
	if returnState && padLen > 0 {
		if seqLen != nil {
			seqLenI32 := ConvertDType(seqLen, dtypes.Int32)
			if seqLenI32.Rank() == 0 || batchDim == 1 {
				seqLenScalar := seqLenI32
				if seqLenScalar.Rank() == 1 {
					seqLenScalar = Squeeze(seqLenScalar, 0)
				}
				tailIdx := ExpandDims(Add(Iota(g, shapes.Make(dtypes.Int32, padLen), 0), seqLenScalar), -1) // [padLen, 1]
				if batchDim == 1 {
					flat := DynamicReshape(padded, DimensionSpecFor(padded, 1), StaticDim(convDim))
					newConvState = ExpandDims(Gather(flat, tailIdx), 0)
				} else {
					pT := Transpose(padded, 0, 1) // [padLen+S, B, C]
					newConvState = Transpose(Gather(pT, tailIdx), 0, 1)
				}
			} else {
				batchIdx := DynamicIota(g, dtypes.Int32, 0, batchSpec)
				offsets := Iota(g, shapes.Make(dtypes.Int32, padLen), 0)
				seqPos := Add(ExpandDims(seqLenI32, 1), ExpandDims(offsets, 0)) // [B, padLen]
				bIdx := DynamicBroadcastInDim(ExpandDims(batchIdx, 1), []int{0, 1}, batchSpec, StaticDim(padLen))
				indices := Concatenate([]*Node{ExpandDims(bIdx, -1), ExpandDims(seqPos, -1)}, -1) // [B, padLen, 2]
				newConvState = Gather(padded, indices)
			}
		} else if seqDim != shapes.DynamicDim {
			newConvState = Slice(padded, AxisRange(), AxisRange(seqDim, seqDim+padLen), AxisRange())
		} else {
			seqLenI32 := ConvertDType(DimensionSize(x, 1), dtypes.Int32)
			tailIdx := ExpandDims(Add(Iota(g, shapes.Make(dtypes.Int32, padLen), 0), seqLenI32), -1) // [padLen, 1]
			if batchDim == 1 {
				flat := DynamicReshape(padded, DimensionSpecFor(padded, 1), StaticDim(convDim))
				newConvState = ExpandDims(Gather(flat, tailIdx), 0)
			} else {
				pT := Transpose(padded, 0, 1) // [padLen+S, B, C]
				newConvState = Transpose(Gather(pT, tailIdx), 0, 1)
			}
		}
	}

	// General stateful path: execute as a single 1D depthwise ConvGeneral over padded [B, padLen+S, C].
	paddedW := ConvertDType(padded, workDType)
	kernel := Reshape(ConvertDType(weightKC, workDType), kernelSize, 1, convDim)
	convOut := Convolve(paddedW, kernel).
		ChannelsAxis(images.ChannelsLast).
		ChannelGroupCount(convDim).
		Done()
	if seqDim == shapes.DynamicDim {
		convOut = DynamicReshape(convOut, batchSpec, seqSpec, StaticDim(convDim))
	}
	return ConvertDType(convOut, origDType), newConvState
}

// RMSNormGated applies one-centered RMS normalization along the last axis of x followed by
// multiplicative SiLU gating with z (matching Qwen3_5RMSNormGated / FLA FusedRMSNormGated):
//
//	normed = x_f32 * rsqrt(mean(x_f32², -1) + eps)
//	out    = (weight_f32 * normed * silu(z_f32)).to(origDType)
//
// Weight has shape [D] (one-centered, i.e. NO +1.0 offset), and x and z have shape [..., D].
func RMSNormGated(x, z, weight *Node, eps float64) *Node {
	origDType := x.DType()
	gate := activation.Apply(activation.TypeSilu, ConvertDType(z, dtypes.Float32))
	if origDType == dtypes.Float32 {
		normedWeighted := nn.RMSNorm(x, ConvertDType(weight, dtypes.Float32), []int{-1}, eps, 0, dtypes.Float32)
		return Mul(normedWeighted, gate)
	}
	// Preserve half-precision HF Qwen3_5RMSNormGated rounding: normalize in Float32, round to origDType,
	// then multiply by weight_f32 and silu(z_f32) in Float32 before casting back to origDType.
	normed := ConvertDType(nn.RMSNorm(x, nil, []int{-1}, eps, 0, dtypes.Float32), dtypes.Float32)
	dim := x.Shape().Dim(-1)
	wDims := make([]int, x.Rank())
	for i := range x.Rank() - 1 {
		wDims[i] = 1
	}
	wDims[x.Rank()-1] = dim
	w := Reshape(ConvertDType(weight, dtypes.Float32), wDims...)
	return ConvertDType(Mul(Mul(normed, w), gate), origDType)
}

// RMSNormGatedGroup applies SiLU gating first and then grouped RMS normalization followed by
// per-channel scaling (matching Dory2.0 / FLA RMSNormGated with norm_before_gate=false):
//
//	y      = x_f32 * silu(z_f32)
//	normed = rms_norm_per_group(y, numGroups, eps)
//	out    = (normed * weight_f32).to(origDType)
//
// x and z have shape [..., D], weight has shape [D] (one-centered, NO +1.0 offset),
// and D must be divisible by numGroups.
func RMSNormGatedGroup(x, z, weight *Node, numGroups int, eps float64) *Node {
	origDType := x.DType()
	workDType := dtypes.Float32
	if origDType == dtypes.Float64 {
		workDType = dtypes.Float64
	}
	dim := x.Shape().Dim(-1)
	groupSize := dim / numGroups

	xW := ConvertDType(x, workDType)
	zW := ConvertDType(z, workDType)
	gated := Mul(xW, activation.Apply(activation.TypeSilu, zW))

	origSpecs := DimensionSpecsFor(gated)
	groupedSpecs := make([]DimensionSpec, len(origSpecs)+1)
	copy(groupedSpecs, origSpecs[:len(origSpecs)-1])
	groupedSpecs[len(origSpecs)-1] = StaticDim(numGroups)
	groupedSpecs[len(origSpecs)] = StaticDim(groupSize)

	grouped := DynamicReshape(gated, groupedSpecs...)
	normed := nn.RMSNorm(grouped, nil, []int{-1}, eps, 0, workDType)
	normed = DynamicReshape(normed, origSpecs...)

	wDims := make([]int, x.Rank())
	for i := range x.Rank() - 1 {
		wDims[i] = 1
	}
	wDims[x.Rank()-1] = dim
	w := Reshape(ConvertDType(weight, workDType), wDims...)
	return ConvertDType(Mul(normed, w), origDType)
}

// L2NormLastAxis normalizes x along its last axis: x * rsqrt(sum(x², -1) + eps).
func L2NormLastAxis(x *Node, eps float64) *Node {
	sqSum := ReduceAndKeep(Square(x), ReduceSum, -1)
	return Mul(x, Rsqrt(AddScalar(sqSum, eps)))
}

// RepeatInterleaveHeads repeats each head in x [B, S, numKHeads, headDim] consecutively
// `repeats` times along axis 2, returning [B, S, numKHeads*repeats, headDim].
func RepeatInterleaveHeads(x *Node, repeats int) *Node {
	if repeats == 1 {
		return x
	}
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	numKHeads := x.Shape().Dimensions[2]
	headDim := x.Shape().Dimensions[3]
	expanded := ExpandDims(x, 3) // [B, S, numKHeads, 1, headDim]
	broadcasted := DynamicBroadcastInDim(
		expanded,
		[]int{0, 1, 2, 3, 4},
		batchSpec, seqSpec, StaticDim(numKHeads), StaticDim(repeats), StaticDim(headDim),
	)
	return DynamicReshape(broadcasted, batchSpec, seqSpec, StaticDim(numKHeads*repeats), StaticDim(headDim))
}

// RepeatTileHeads tiles all heads of x [B, S, numKHeads, headDim] `repeats` times
// along axis 2, returning [B, S, repeats*numKHeads, headDim] with head layout
// [h_0, ..., h_{K-1}, h_0, ..., h_{K-1}, ...] (matching llama.cpp / GGUF Gated DeltaNet).
func RepeatTileHeads(x *Node, repeats int) *Node {
	if repeats == 1 {
		return x
	}
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	numKHeads := x.Shape().Dimensions[2]
	headDim := x.Shape().Dimensions[3]
	expanded := ExpandDims(x, 2) // [B, S, 1, numKHeads, headDim]
	broadcasted := DynamicBroadcastInDim(
		expanded,
		[]int{0, 1, 2, 3, 4},
		batchSpec, seqSpec, StaticDim(repeats), StaticDim(numKHeads), StaticDim(headDim),
	)
	return DynamicReshape(broadcasted, batchSpec, seqSpec, StaticDim(repeats*numKHeads), StaticDim(headDim))
}

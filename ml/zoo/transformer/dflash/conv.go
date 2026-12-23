// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package dflash

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
	"github.com/gomlx/gomlx/support/exceptions"
)

// convFinishState carries the side-1 (post-sublayer) base kernel and dynamic coefficients
// computed during groupedDynamicConvPrepare so groupedDynamicConvFinish avoids re-fetching variables.
type convFinishState struct {
	baseFinish *Node // [taps, hiddenSize]
	dynFinish  *Node // [B, S, taps, numGroups]
}

// baseKernelInitializer initializes base_kernel of shape [2, taps, hiddenSize] as an exact
// identity convolution: tap 0 is 1.0 for both prepare (side 0) and finish (side 1), and all
// other taps (k >= 1) are 0.0.
func baseKernelInitializer(g *Graph, shape shapes.Shape) *Node {
	taps := shape.Dimensions[1]
	hiddenSize := shape.Dimensions[2]
	if taps == 1 {
		return Ones(g, shape)
	}
	tap0 := Ones(g, shapes.Make(shape.DType, 2, 1, hiddenSize))
	rest := Zeros(g, shapes.Make(shape.DType, 2, taps-1, hiddenSize))
	return Concatenate([]*Node{tap0, rest}, 1)
}

// groupedDynamicConvPrepare runs the pre-sublayer (side 0) grouped dynamic causal convolution
// and returns (convolvedInput, dynFinishCoeffs).
//
// Parameters under convScope:
//   - base_kernel: [2, taps, hiddenSize] (side 0 = prepare, side 1 = finish; identity-initialized)
//   - kernel_projection/dense/{weights,biases}: linear projection hiddenSize -> 2*taps*numGroups
//     (zero-initialized so dynamic corrections start as exact no-ops).
func groupedDynamicConvPrepare(
	convScope *model.Scope,
	x *Node,
	taps, groupSize int,
	transposedWeights bool,
) (convolved *Node, state convFinishState) {
	if x.Rank() != 3 {
		exceptions.Panicf("dflash groupedDynamicConvPrepare: expected rank-3 [B, S, H] input, got %s", x.Shape())
	}
	hiddenSize := x.Shape().Dimensions[2]
	if taps < 1 {
		exceptions.Panicf("dflash groupedDynamicConvPrepare: taps must be >= 1, got %d", taps)
	}
	if groupSize < 1 || hiddenSize%groupSize != 0 {
		exceptions.Panicf("dflash groupedDynamicConvPrepare: hiddenSize=%d must be divisible by groupSize=%d", hiddenSize, groupSize)
	}
	numGroups := hiddenSize / groupSize

	baseKernelVar := convScope.WithInitializer(baseKernelInitializer).
		VariableWithShape("base_kernel", shapes.Make(x.DType(), 2, taps, hiddenSize))
	baseKernel := baseKernelVar.NodeValue(x.Graph())
	if baseKernel.DType() != x.DType() {
		baseKernel = ConvertDType(baseKernel, x.DType())
	}
	basePrep := Squeeze(Slice(baseKernel, AxisElem(0), AxisRange(), AxisRange()), 0)   // [taps, hiddenSize]
	baseFinish := Squeeze(Slice(baseKernel, AxisElem(1), AxisRange(), AxisRange()), 0) // [taps, hiddenSize]

	layout := compute.DenseLayoutInputOutputs
	if transposedWeights {
		layout = compute.DenseLayoutOutputsInput
	}
	projScope := convScope.In("kernel_projection").WithInitializer(initializer.Zero)
	// DFlash2 checkpoints typically omit conv projection biases; only attach bias when present
	// in the Store so inference stores with DonateStore do not create uninitialized bias variables.
	hasBias := projScope.At("dense").GetVariable("biases") != nil
	dynFlat := layers.NewDense(projScope, x, 2*taps*numGroups).
		WithBias(hasBias).
		WithLayout(layout).
		Done()

	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	dyn := DynamicReshape(dynFlat, batchSpec, seqSpec, StaticDim(2), StaticDim(taps), StaticDim(numGroups))
	dynPrep := Squeeze(Slice(dyn, AxisRange(), AxisRange(), AxisElem(0), AxisRange(), AxisRange()), 2)   // [B, S, taps, numGroups]
	dynFinish := Squeeze(Slice(dyn, AxisRange(), AxisRange(), AxisElem(1), AxisRange(), AxisRange()), 2) // [B, S, taps, numGroups]

	convolved = applyGroupedDynamicCausalConv(x, dynPrep, basePrep, taps, groupSize)
	return convolved, convFinishState{baseFinish: baseFinish, dynFinish: dynFinish}
}

// groupedDynamicConvFinish runs the post-sublayer (side 1) grouped dynamic causal convolution
// using the baseFinish kernel and dynFinish coefficients computed during groupedDynamicConvPrepare.
func groupedDynamicConvFinish(
	h *Node,
	state convFinishState,
	taps, groupSize int,
) *Node {
	return applyGroupedDynamicCausalConv(h, state.dynFinish, state.baseFinish, taps, groupSize)
}

// applyGroupedDynamicCausalConv computes the block-local causal depthwise convolution:
//
//	y[b, t, g*G + c] = sum_{k=0}^{taps-1} (baseKernel[k, g*G + c] + dynWeights[b, t, k, g]) * x[b, t-k, g*G + c]
//
// where x[b, t-k, :] = 0 for t-k < 0 (strictly respecting draft block boundaries).
func applyGroupedDynamicCausalConv(
	x *Node,
	dynWeights *Node,
	baseKernel *Node,
	taps, groupSize int,
) *Node {
	g := x.Graph()
	hiddenSize := x.Shape().Dimensions[2]
	numGroups := hiddenSize / groupSize
	seqLen := x.Shape().Dimensions[1]
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)

	if dynWeights.DType() != x.DType() {
		dynWeights = ConvertDType(dynWeights, x.DType())
	}
	if baseKernel.DType() != x.DType() {
		baseKernel = ConvertDType(baseKernel, x.DType())
	}

	// Combine static baseKernel [taps, numGroups, groupSize] with dynamic per-group
	// correction [B, S, taps, numGroups] -> [B, S, taps, hiddenSize].
	baseGrouped := Reshape(baseKernel, taps, numGroups, groupSize)
	effGrouped := Add(
		DynamicBroadcastInDim(baseGrouped, []int{2, 3, 4}, batchSpec, seqSpec, StaticDim(taps), StaticDim(numGroups), StaticDim(groupSize)),
		DynamicBroadcastInDim(dynWeights, []int{0, 1, 2, 3}, batchSpec, seqSpec, StaticDim(taps), StaticDim(numGroups), StaticDim(groupSize)),
	)
	effKernel := DynamicReshape(effGrouped, batchSpec, seqSpec, StaticDim(taps), StaticDim(hiddenSize))

	var acc *Node
	zero := ScalarZero(g, x.DType())
	for k := range taps {
		wK := Squeeze(Slice(effKernel, AxisRange(), AxisRange(), AxisElem(k), AxisRange()), 2) // [B, S, H]
		var xK *Node
		if k == 0 {
			xK = x
		} else {
			// Causal left shift by k within the block: pad k zeros on the left, drop last k positions.
			padded := Pad(x, zero, PadAxis{}, PadAxis{Start: k}, PadAxis{})
			xK = Slice(padded, AxisRange(), AxisRange(0, seqLen), AxisRange())
		}
		term := Mul(xK, wK)
		if acc == nil {
			acc = term
		} else {
			acc = Add(acc, term)
		}
	}
	return acc
}

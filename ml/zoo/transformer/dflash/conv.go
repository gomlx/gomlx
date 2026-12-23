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
	baseFinish *Node // [taps, numGroups, groupSize]
	dynFlat    *Node // [B, S, 2*taps*numGroups]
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
	baseGrouped := Reshape(baseKernel, 2, taps, numGroups, groupSize)
	basePrep := Squeeze(Slice(baseGrouped, AxisElem(0), AxisRange(), AxisRange(), AxisRange()), 0)   // [taps, G, C]
	baseFinish := Squeeze(Slice(baseGrouped, AxisElem(1), AxisRange(), AxisRange(), AxisRange()), 0) // [taps, G, C]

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

	convolved = applyGroupedDynamicCausalConv(x, dynFlat, basePrep, 0, taps, groupSize)
	return convolved, convFinishState{baseFinish: baseFinish, dynFlat: dynFlat}
}

// groupedDynamicConvFinish runs the post-sublayer (side 1) grouped dynamic causal convolution
// using the baseFinish kernel and dynFlat coefficients computed during groupedDynamicConvPrepare.
func groupedDynamicConvFinish(
	h *Node,
	state convFinishState,
	taps, groupSize int,
) *Node {
	return applyGroupedDynamicCausalConv(h, state.dynFlat, state.baseFinish, taps, taps, groupSize)
}

// applyGroupedDynamicCausalConv computes the block-local causal depthwise convolution:
//
//	y[b, t, g*G + c] = sum_{k=0}^{taps-1} (baseGrouped[k, g, c] + dynFlat[b, t, (sideTapOffset+k)*numGroups + g]) * x[b, t-k, g*G + c]
//
// where x[b, t-k, :] = 0 for t-k < 0 (strictly respecting draft block boundaries).
//
// Operates directly on the 4D [B, S, numGroups, groupSize] view of x with implicit broadcasting
// for each tap, avoiding materializing a 5D [B, S, taps, numGroups, groupSize] effective kernel
// so backends can fuse Add(baseK, dynK) * xK + acc into a single elementwise kernel.
func applyGroupedDynamicCausalConv(
	x *Node,
	dynFlat *Node,
	baseGrouped *Node,
	sideTapOffset int,
	taps, groupSize int,
) *Node {
	g := x.Graph()
	hiddenSize := x.Shape().Dimensions[2]
	numGroups := hiddenSize / groupSize
	seqLen := x.Shape().Dimensions[1]
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)

	if dynFlat.DType() != x.DType() {
		dynFlat = ConvertDType(dynFlat, x.DType())
	}
	if baseGrouped.DType() != x.DType() {
		baseGrouped = ConvertDType(baseGrouped, x.DType())
	}

	xGrouped := DynamicReshape(x, batchSpec, seqSpec, StaticDim(numGroups), StaticDim(groupSize))
	zero := ScalarZero(g, x.DType())

	var acc *Node
	for k := range taps {
		if seqLen != shapes.DynamicDim && k >= seqLen {
			continue
		}
		// baseK: [1, 1, numGroups, groupSize], dynK: [B, S, numGroups, 1] -> Add broadcasts to [B, S, G, C].
		baseK := Reshape(Slice(baseGrouped, AxisElem(k), AxisRange(), AxisRange()), 1, 1, numGroups, groupSize)
		dynStart := (sideTapOffset + k) * numGroups
		dynK := ExpandDims(Slice(dynFlat, AxisRange(), AxisRange(), AxisRange(dynStart, dynStart+numGroups)), -1)
		wK := Add(baseK, dynK)

		var xK *Node
		if k == 0 {
			xK = xGrouped
		} else if seqLen != shapes.DynamicDim {
			// Causal left shift by k within the block: take prefix [0, seqLen-k) and left-pad k zeros.
			xPrefix := Slice(xGrouped, AxisRange(), AxisRange(0, seqLen-k), AxisRange(), AxisRange())
			xK = Pad(xPrefix, zero, PadAxis{}, PadAxis{Start: k}, PadAxis{}, PadAxis{})
		} else {
			padded := Pad(xGrouped, zero, PadAxis{}, PadAxis{Start: k}, PadAxis{}, PadAxis{})
			xK = Slice(padded, AxisRange(), AxisRange(0, seqLen), AxisRange(), AxisRange())
		}
		term := Mul(xK, wK)
		if acc == nil {
			acc = term
		} else {
			acc = Add(acc, term)
		}
	}
	return DynamicReshape(acc, batchSpec, seqSpec, StaticDim(hiddenSize))
}

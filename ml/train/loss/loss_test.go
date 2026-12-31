// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package loss

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/gomlx/core/autodiff"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/graph/graphtest"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/require"

	_ "github.com/gomlx/gomlx/backends/default"
)

// gradTestFunc takes a graph and returns the output being tested, along the nodes that
// we want the gradients for.
type gradTestFunc func(g *Graph) (output *Node, nodesForGrad []*Node)

const deltaForTests = 1e-3

func testGradients[T interface{ float32 | float64 }](t *testing.T, name string, testFn gradTestFunc, wantForGrad [][]T) {
	testGradientsInDelta(t, name, testFn, wantForGrad, deltaForTests)
}

func testGradientsInDelta[T interface{ float32 | float64 }](t *testing.T, name string, testFn gradTestFunc, wantForGrad [][]T, delta float64) {
	manager := testutil.BuildTestBackend()
	g := NewGraph(manager, name)
	fmt.Printf("%s:\n", name)
	output, nodesForGrad := testFn(g)
	grads := autodiff.Gradient(ReduceAllSum(output), nodesForGrad...)
	all := make([]*Node, len(grads)+1)
	all[0] = output
	copy(all[1:], grads)
	err := g.Compile(all...)
	require.NoError(t, err)
	results := g.Run()
	fmt.Printf("\toutput=%v\n", results[0])
	for ii, want := range wantForGrad {
		got := results[ii+1]
		fmt.Printf("\tgrad(f)/grad(x_%d): got=%v\n", ii, got)
		require.InDeltaSlicef(t, want, got.Value(), delta, "grad f(x)/x_%d: want %v, got %v", ii, want, got)
	}
}

type fnToTest func(g *Graph) (input, output *Node)

func testSomeFunc[T interface{ float32 | float64 }](t *testing.T, name string, fn fnToTest, want any, inDelta bool) {
	fmt.Printf("%s\n", name)
	manager := testutil.BuildTestBackend()
	g := NewGraph(manager, name)
	input, output := fn(g)
	err := g.Compile(input, output)
	require.NoError(t, err)
	results := g.Run()
	fmt.Printf("\t%s(%s) = %s\n", name, results[0], results[1])
	if inDelta {
		if results[1].IsScalar() {
			require.InDeltaf(t, want, results[1].Value(), deltaForTests, "%s(%v): want=%v, got=%v", name, results[0], want, results[1])
		} else {
			require.InDeltaSlicef(t, want, results[1].Value(), deltaForTests, "%s(%v): want=%v, got=%v", name, results[0], want, results[1])
		}
	} else {
		require.Equal(t, want, results[1].Value(), deltaForTests, "%s(%v): want=%v, got=%v", name, results[0], want, results[1])
	}
}

func TestCheckExtraLabelsForWeightsAndMask(t *testing.T) {
	graphtest.RunTestGraphFn(t, t.Name(), func(g *Graph) (inputs, outputs []*Node) {
		inputs = []*Node{
			Const(g, []float32{6.0, 12.0, 3.0, 0.0}),  // Weights
			Const(g, []bool{true, false, true, true}), // Mask
		}
		weights, mask := CheckExtraLabelsForWeightsAndMask(inputs[0].Shape(), inputs)
		// Check that order doesn't matter.
		weights2, mask2 := CheckExtraLabelsForWeightsAndMask(inputs[0].Shape(), []*Node{inputs[1], inputs[0]})
		weights3, mask3 := CheckExtraLabelsForWeightsAndMask(inputs[0].Shape(), []*Node{inputs[0]})
		if mask3 != nil {
			fmt.Printf("%s: mask not passed so it should have returned nil", t.Name())
			t.Fail()
		}
		outputs = []*Node{
			weights, mask,
			weights2, mask2,
			weights3,
		}

		return
	}, []any{
		[]float32{6, 0, 3, 0},
		[]bool{true, false, true, true},
		[]float32{6, 0, 3, 0},
		[]bool{true, false, true, true},
		[]float32{6, 12, 3, 0},
	}, -1)
}

func TestMeanSquaredError(t *testing.T) {
	graphtest.RunTestGraphFn(t, t.Name(),
		func(g *Graph) (inputs, outputs []*Node) {
			labels := Const(g, []float32{1.0, 2.0, 7.0})
			mask := Const(g, []bool{true, true, false})
			weights := Const(g, []float32{5.0, 1.0, 3.2})
			predictions := Const(g, []float32{2.0, 4.0, 0})
			inputs = []*Node{predictions, labels, weights, mask}
			outputs = []*Node{MeanSquaredError([]*Node{labels, mask, weights}, []*Node{predictions})}
			return
		}, []any{
			float32(5*1+1*4.0) / 2,
		}, -1)
}

func TestMeanAbsoluteError(t *testing.T) {
	graphtest.RunTestGraphFn(t, t.Name(),
		func(g *Graph) (inputs, outputs []*Node) {
			labels := Const(g, []float32{1.0, 2.0, 7.0})
			mask := Const(g, []bool{true, true, false})
			weights := Const(g, []float32{5.0, 1.0, 3.2})
			predictions := Const(g, []float32{2.0, 4.0, 0})
			inputs = []*Node{predictions, labels, weights, mask}
			outputs = []*Node{MeanAbsoluteError([]*Node{labels, mask, weights}, []*Node{predictions})}
			return
		}, []any{
			float32(5*1+1*2.0) / 2,
		}, 1e-4)
}

func TestEuclideanLosses(t *testing.T) {
	// The mask and weights are shaped [batchSize], while labels and predictions are shaped [batchSize, 2].
	// The distances per example are {5, 10, 15}, and their squares {25, 100, 225}.
	maskValues := []bool{true, true, false}
	weightsValues := []float32{4, 1, 2}
	for _, tc := range []struct {
		name                string
		lossFn              LossFn
		useMask, useWeights bool
		wantLoss            float32
	}{
		{"EuclideanDistance", EuclideanDistance, false, false, float32(5+10+15) / 3},
		{"EuclideanDistanceWithMask", EuclideanDistance, true, false, float32(5+10) / 2},
		{"EuclideanDistanceWithWeights", EuclideanDistance, false, true, float32(4*5+1*10+2*15) / 3},
		{"EuclideanDistanceWithMaskAndWeights", EuclideanDistance, true, true, float32(4*5+1*10) / 2},
		{"EuclideanDistanceSquare", EuclideanDistanceSquare, false, false, float32(25+100+225) / 3},
		{"EuclideanDistanceSquareWithMask", EuclideanDistanceSquare, true, false, float32(25+100) / 2},
		{"EuclideanDistanceSquareWithWeights", EuclideanDistanceSquare, false, true, float32(4*25+1*100+2*225) / 3},
		{"EuclideanDistanceSquareWithMaskAndWeights", EuclideanDistanceSquare, true, true, float32(4*25+1*100) / 2},
	} {
		graphtest.RunTestGraphFn(t, tc.name,
			func(g *Graph) (inputs, outputs []*Node) {
				labels := []*Node{Const(g, [][]float32{{1, 1}, {1, 1}, {1, 1}})}
				predictions := Const(g, [][]float32{{4, 5}, {7, 9}, {10, 13}})
				if tc.useMask {
					labels = append(labels, Const(g, maskValues))
				}
				if tc.useWeights {
					labels = append(labels, Const(g, weightsValues))
				}
				inputs = []*Node{predictions}
				outputs = []*Node{tc.lossFn(labels, []*Node{predictions})}
				return
			}, []any{tc.wantLoss}, 1e-3)
	}
}

func TestGradientBinaryCrossentropy(t *testing.T) {
	const count = 6
	testGradients[float64](t, "Gradient BinaryCrossentropy",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			logits := Const(g, []float64{5, 1e-6, 0, 0, -1e-6, -5})
			predictions := Sigmoid(logits)
			labels := Const(g, []float64{1, 0, 1, 0, 0, 1})
			output = BinaryCrossentropy([]*Node{labels}, []*Node{predictions})
			return output, []*Node{logits}
		}, [][]float64{{-0.00669 / count, 0.5 / count, -0.5 / count, 0.5 / count, 0.5 / count, -0.9933 / count}})

	// Now we add one extra example at the end, that is masked out.
	// The gradient should remain the same (since the masked out element shouldn't count), and
	// the last element doesn't have any gradient (0).
	testGradients[float64](t, "Gradient BinaryCrossentropy with Mask",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			logits := Const(g, []float64{5, 1e-6, 0, 0, -1e-6, -5, 0})
			mask := Const(g, []bool{true, true, true, true, true, true, false})
			predictions := Sigmoid(logits)
			labels := Const(g, []float64{1, 0, 1, 0, 0, 1, 0})
			output = BinaryCrossentropy([]*Node{labels, mask}, []*Node{predictions})
			return output, []*Node{logits}
		}, [][]float64{{-0.00669 / count, 0.5 / count, -0.5 / count, 0.5 / count, 0.5 / count, -0.9933 / count, 0}})

}

func TestGradientBinaryCrossentropyLogits(t *testing.T) {
	const count = 6
	testGradients[float64](t, "Gradient BinaryCrossentropyLogits",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			logits := Const(g, []float64{5, 1e-6, 0, 0, -1e-6, -5})
			labels := Const(g, []float64{1, 0, 1, 0, 0, 1})
			output = ReduceAllSum(BinaryCrossentropyLogits([]*Node{labels}, []*Node{logits}))
			return output, []*Node{logits}
		}, [][]float64{{-0.00669285 / count, 0.50000025 / count, -0.5 / count, 0.5 / count, 0.5 / count, -0.99330715 / count}})

	// Now we add one extra example at the end, that is masked out.
	// The gradient should remain the same (since the masked out element shouldn't count), and
	// the last element doesn't have any gradient (0).
	testGradients[float64](t, "Gradient BinaryCrossentropyLogits With Mask",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			logits := Const(g, []float64{5, 1e-6, 0, 0, -1e-6, -5, 13})
			mask := Const(g, []bool{true, true, true, true, true, true, false})
			labels := Const(g, []float64{1, 0, 1, 0, 0, 1, 1})
			output = ReduceAllSum(BinaryCrossentropyLogits([]*Node{labels, mask}, []*Node{logits}))
			return output, []*Node{logits}
		}, [][]float64{{-0.00669285 / count, 0.50000025 / count, -0.5 / count, 0.5 / count, 0.5 / count, -0.99330715 / count, 0}})

}

func TestCategoricalCrossEntropy(t *testing.T) {
	testSomeFunc[float32](t, "CategoricalCrossEntropy",
		func(g *Graph) (input, output *Node) {
			labels := Const(g, [][]float32{{0, 1, 0}, {0, 0, 1}})
			predictions := Const(g, [][]float32{{0.05, 0.95, 0}, {0.1, 0.8, 0.1}})
			output = CategoricalCrossEntropy([]*Node{labels}, []*Node{predictions})
			return predictions, output
		}, float32((0.05129+2.3026)/2), true)

	testSomeFunc[float32](t, "CategoricalCrossEntropyWithMask",
		func(g *Graph) (input, output *Node) {
			labels := Const(g, [][]float32{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}})
			mask := Const(g, []bool{true, true, false})
			predictions := Const(g, [][]float32{{0.05, 0.95, 0}, {0.1, 0.8, 0.1}, {0, 0, 0}})
			output = CategoricalCrossEntropy([]*Node{labels, mask}, []*Node{predictions})
			return predictions, output
		}, float32((0.05129+2.3026)/2), true)

	testSomeFunc[float32](t, "CategoricalCrossEntropyWithMaskAndWeights",
		func(g *Graph) (input, output *Node) {
			labels := Const(g, [][]float32{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}})
			mask := Const(g, []bool{true, true, false})
			weights := Const(g, []float32{1.0, 3.0, 0.0})
			predictions := Const(g, [][]float32{{0.05, 0.95, 0}, {0.1, 0.8, 0.1}, {0, 0, 0}})
			output = CategoricalCrossEntropy([]*Node{labels, weights, mask}, []*Node{predictions})
			return predictions, output
		}, (float32(0.05129)*1+float32(2.30259)*3)/2, true)

	testSomeFunc[float32](t, "SparseCategoricalCrossEntropyLogits",
		func(g *Graph) (input, output *Node) {
			labels := Const(g, [][]int32{{1}, {2}, {0}})
			mask := Const(g, []bool{true, true, false})
			predictions := Const(g, [][]float32{{0, 10.0, 0}, {10.0, 0, 0}, {0, 0, 0}})
			output = SparseCategoricalCrossEntropyLogits([]*Node{labels, mask}, []*Node{predictions})
			return predictions, output
		}, float32(0+10)/2, true)
}

func TestHuberLoss(t *testing.T) {
	graphtest.RunTestGraphFn(t, "MakeHuberLoss", func(g *Graph) (inputs, outputs []*Node) {
		inputs = []*Node{
			Const(g, []float32{1.1, 0.9, 3.0, -1.0}), // Predictions
			Const(g, []float32{1, 1, 1, 1}),          // Labels
		}
		lossFn := MakeHuberLoss(1.0)
		predictions := []*Node{inputs[0]}
		labels := []*Node{inputs[1]}
		outputs = []*Node{lossFn(labels, predictions)}
		return
	}, []any{
		float32(0.005+0.005+1.5+1.5) / 4,
	}, 1e-4)

	testGradients[float64](t, "MakeHuberLoss: Gradient",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			predictions := Const(g, []float64{1.1, 0.9, 3.0, -1.0})
			labels := Const(g, []float64{1, 1, 1, 1})
			lossFn := MakeHuberLoss(1.0)
			output = lossFn([]*Node{labels}, []*Node{predictions})
			return output, []*Node{predictions}
		}, [][]float64{{
			0.1 / 4, -0.1 / 4, // L2 region: gradient is the absolute error +/- 0.1
			float64(1) / 4, float64(-1) / 4, // L1 region: gradient is constant +/- 1 (while absolute error is +/- 2).
		}})
}

func TestAdaptivePowerLoss(t *testing.T) {
	const numElements = 5
	graphtest.RunTestGraphFn(t, "MakeAdaptivePowerLoss", func(g *Graph) (inputs, outputs []*Node) {
		predictions := Const(g, []float32{0.0, 0.1, -0.1, 10.0, -1000.0})
		predictions = OnePlus(predictions) // Shifted from 0.
		labels := OnesLike(predictions)
		inputs = []*Node{predictions}
		lossFn := MakeAdaptivePowerLoss(3.0, 1, 10.0, 1.0)
		outputs = []*Node{lossFn([]*Node{labels}, []*Node{predictions})}
		return
	}, []any{
		float32(
			0+ // Zero when predictions==labels
				(0.1*0.1*0.1)+(0.1*0.1*0.1)+ // "Near": use powerNear == 3. Also, checks it is symmetric.
				10*10+ // Half-way, it should be ~10^((powerNear+powerFar)/2), so 10^2
				1001.38275) / numElements, // Far, it should be ~1000^1; Then take the mean (divide by numElements).
	}, 1e-3)

	testGradientsInDelta[float64](t, "MakeAdaptiveLoss: Gradient",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			predictions := Const(g, []float32{0.0, 0.1, -0.1, 10.0, -1000.0})
			predictions = OnePlus(predictions) // Shifted from 0.
			labels := OnesLike(predictions)
			lossFn := MakeAdaptivePowerLoss(3.0, 1, 10.0, 1.0)
			output = lossFn([]*Node{labels}, []*Node{predictions})
			return output, []*Node{predictions}
		}, [][]float64{{
			0.0 / numElements,                                 // Exactly 0, gradient is zero.
			3.0 * 0.01 / numElements, 3 * -0.01 / numElements, // L3 region: d(x^3)/dx = 3x^2 ->
			2.0 * 10 / numElements, // L2 region: gradient
			-1.0 / numElements,     // L1 region: gradient is constant +/- 1 (while absolute error is +/- 2).
		}}, 1e-2)
}

// TestMaskedLossesNoInvalidValues verifies that all loss functions produce finite
// forward losses and exact zero (finite, non-NaN, non-Inf) gradients for masked-out
// entries, even when those masked-out entries contain zero-padding, boundary values,
// NaN, or +/-Inf in labels, predictions, or weights.
func TestMaskedLossesNoInvalidValues(t *testing.T) {
	nan32 := float32(math.NaN())
	posInf32 := float32(math.Inf(1))
	negInf32 := float32(math.Inf(-1))

	type maskedCase struct {
		name           string
		lossFn         LossFn
		refLabels      any // unmasked subset labels[0]
		refPreds       any // unmasked subset predictions[0]
		refWeights     any // optional weights for unmasked subset
		maskedLabels   any // full batch labels[0] (unmasked prefix + adversarial masked suffix)
		maskedPreds    any // full batch predictions[0]
		mask           any // bool mask matching unmasked prefix = true, suffix = false
		allFalseMask   any // all-false bool mask of the same shape as mask
		maskedWeights  any // optional weights with NaN/Inf in masked suffix
		unmaskedElems  int // number of leading flattened prediction elements belonging to unmasked examples
	}

	cases := []maskedCase{
		{
			name:          "MeanSquaredError_1D",
			lossFn:        MeanSquaredError,
			refLabels:     []float32{1.0, 2.0},
			refPreds:      []float32{2.0, 4.0},
			refWeights:    []float32{3.0, 1.0},
			maskedLabels:  []float32{1.0, 2.0, 0.0, nan32, posInf32},
			maskedPreds:   []float32{2.0, 4.0, 0.0, posInf32, negInf32},
			mask:          []bool{true, true, false, false, false},
			allFalseMask:  []bool{false, false, false, false, false},
			maskedWeights: []float32{3.0, 1.0, 0.0, nan32, posInf32},
			unmaskedElems: 2,
		},
		{
			name:          "MeanSquaredError_2D",
			lossFn:        MeanSquaredError,
			refLabels:     [][]float32{{1.0, 2.0}, {3.0, 4.0}},
			refPreds:      [][]float32{{1.5, 1.0}, {2.0, 5.0}},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  [][]float32{{1.0, 2.0}, {3.0, 4.0}, {0.0, 0.0}, {nan32, posInf32}},
			maskedPreds:   [][]float32{{1.5, 1.0}, {2.0, 5.0}, {0.0, 0.0}, {negInf32, nan32}},
			mask:          []bool{true, true, false, false},
			allFalseMask:  []bool{false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, nan32, posInf32},
			unmaskedElems: 4,
		},
		{
			name:          "MeanAbsoluteError",
			lossFn:        MeanAbsoluteError,
			refLabels:     []float32{1.0, 2.0},
			refPreds:      []float32{2.5, 0.5},
			refWeights:    []float32{3.0, 1.0},
			maskedLabels:  []float32{1.0, 2.0, 0.0, nan32, posInf32},
			maskedPreds:   []float32{2.5, 0.5, 0.0, posInf32, negInf32},
			mask:          []bool{true, true, false, false, false},
			allFalseMask:  []bool{false, false, false, false, false},
			maskedWeights: []float32{3.0, 1.0, 0.0, nan32, posInf32},
			unmaskedElems: 2,
		},
		{
			name:          "BinaryCrossentropy",
			lossFn:        BinaryCrossentropy,
			refLabels:     []float32{1.0, 0.0},
			refPreds:      []float32{0.8, 0.25},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  []float32{1.0, 0.0, 0.0, 1.0, nan32},
			maskedPreds:   []float32{0.8, 0.25, 0.0, 1.0, nan32},
			mask:          []bool{true, true, false, false, false},
			allFalseMask:  []bool{false, false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, 0.0, posInf32, nan32},
			unmaskedElems: 2,
		},
		{
			name:          "BinaryCrossentropyLogits",
			lossFn:        BinaryCrossentropyLogits,
			refLabels:     []float32{1.0, 0.0},
			refPreds:      []float32{1.5, -0.5},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  []float32{1.0, 0.0, 0.0, nan32, posInf32},
			maskedPreds:   []float32{1.5, -0.5, 0.0, posInf32, negInf32},
			mask:          []bool{true, true, false, false, false},
			allFalseMask:  []bool{false, false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, 0.0, nan32, posInf32},
			unmaskedElems: 2,
		},
		{
			name:          "CategoricalCrossEntropy",
			lossFn:        CategoricalCrossEntropy,
			refLabels:     [][]float32{{0, 1, 0}, {0, 0, 1}},
			refPreds:      [][]float32{{0.1, 0.8, 0.1}, {0.2, 0.3, 0.5}},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  [][]float32{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}, {nan32, posInf32, 0}},
			maskedPreds:   [][]float32{{0.1, 0.8, 0.1}, {0.2, 0.3, 0.5}, {0, 0, 0}, {nan32, negInf32, 1.0}},
			mask:          []bool{true, true, false, false},
			allFalseMask:  []bool{false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, nan32, posInf32},
			unmaskedElems: 6,
		},
		{
			name:          "CategoricalCrossEntropyLogits",
			lossFn:        CategoricalCrossEntropyLogits,
			refLabels:     [][]float32{{0, 1, 0}, {0, 0, 1}},
			refPreds:      [][]float32{{0.2, 1.5, -0.3}, {-1.0, 0.4, 2.0}},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  [][]float32{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}, {nan32, posInf32, 0}},
			maskedPreds:   [][]float32{{0.2, 1.5, -0.3}, {-1.0, 0.4, 2.0}, {0, 0, 0}, {posInf32, negInf32, nan32}},
			mask:          []bool{true, true, false, false},
			allFalseMask:  []bool{false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, nan32, posInf32},
			unmaskedElems: 6,
		},
		{
			name:          "SparseCategoricalCrossEntropyLogits",
			lossFn:        SparseCategoricalCrossEntropyLogits,
			refLabels:     [][]int32{{1}, {2}},
			refPreds:      [][]float32{{0.2, 1.5, -0.3}, {-1.0, 0.4, 2.0}},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  [][]int32{{1}, {2}, {0}, {-1}},
			maskedPreds:   [][]float32{{0.2, 1.5, -0.3}, {-1.0, 0.4, 2.0}, {0, 0, 0}, {posInf32, negInf32, nan32}},
			mask:          []bool{true, true, false, false},
			allFalseMask:  []bool{false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, nan32, posInf32},
			unmaskedElems: 6,
		},
		{
			name:          "HuberLoss",
			lossFn:        MakeHuberLoss(1.0),
			refLabels:     []float32{1.0, 1.0},
			refPreds:      []float32{1.5, 3.0},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  []float32{1.0, 1.0, 0.0, nan32, posInf32},
			maskedPreds:   []float32{1.5, 3.0, 0.0, posInf32, negInf32},
			mask:          []bool{true, true, false, false, false},
			allFalseMask:  []bool{false, false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, 0.0, nan32, posInf32},
			unmaskedElems: 2,
		},
		{
			name:          "AdaptivePowerLoss_SubLinear",
			lossFn:        MakeAdaptivePowerLoss(0.5, 2.0, 1.0, 1.0),
			refLabels:     []float32{1.0, 1.0},
			refPreds:      []float32{1.5, 3.0},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  []float32{1.0, 1.0, 0.0, nan32, posInf32},
			maskedPreds:   []float32{1.5, 3.0, 0.0, posInf32, negInf32},
			mask:          []bool{true, true, false, false, false},
			allFalseMask:  []bool{false, false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, 0.0, nan32, posInf32},
			unmaskedElems: 2,
		},
		{
			name:          "AdaptivePowerLoss_EqualSubLinear",
			lossFn:        MakeAdaptivePowerLoss(0.5, 0.5, 1.0, 1.0),
			refLabels:     []float32{1.0, 1.0},
			refPreds:      []float32{1.5, 3.0},
			refWeights:    []float32{2.0, 1.0},
			maskedLabels:  []float32{1.0, 1.0, 0.0, nan32, posInf32},
			maskedPreds:   []float32{1.5, 3.0, 0.0, posInf32, negInf32},
			mask:          []bool{true, true, false, false, false},
			allFalseMask:  []bool{false, false, false, false, false},
			maskedWeights: []float32{2.0, 1.0, 0.0, nan32, posInf32},
			unmaskedElems: 2,
		},
		{
			name:          "EuclideanDistanceSquare",
			lossFn:        EuclideanDistanceSquare,
			refLabels:     [][]float32{{1, 1}, {1, 1}},
			refPreds:      [][]float32{{4, 5}, {7, 9}},
			refWeights:    []float32{4.0, 1.0},
			maskedLabels:  [][]float32{{1, 1}, {1, 1}, {0, 0}, {nan32, posInf32}},
			maskedPreds:   [][]float32{{4, 5}, {7, 9}, {0, 0}, {negInf32, nan32}},
			mask:          []bool{true, true, false, false},
			allFalseMask:  []bool{false, false, false, false},
			maskedWeights: []float32{4.0, 1.0, nan32, posInf32},
			unmaskedElems: 4,
		},
		{
			name:          "EuclideanDistance",
			lossFn:        EuclideanDistance,
			refLabels:     [][]float32{{1, 1}, {1, 1}},
			refPreds:      [][]float32{{4, 5}, {7, 9}},
			refWeights:    []float32{4.0, 1.0},
			maskedLabels:  [][]float32{{1, 1}, {1, 1}, {0, 0}, {nan32, posInf32}},
			maskedPreds:   [][]float32{{4, 5}, {7, 9}, {0, 0}, {negInf32, nan32}},
			mask:          []bool{true, true, false, false},
			allFalseMask:  []bool{false, false, false, false},
			maskedWeights: []float32{4.0, 1.0, nan32, posInf32},
			unmaskedElems: 4,
		},
	}

	// Add TripletLoss cases across mining strategies and distance metrics.
	for _, strategy := range []TripletMiningStrategy{
		TripletMiningStrategyAll,
		TripletMiningStrategyHard,
		TripletMiningStrategySemiHard,
	} {
		for _, metric := range []PairwiseDistanceMetric{
			PairwiseDistanceMetricL2,
			PairwiseDistanceMetricSquaredL2,
			PairwiseDistanceMetricCosine,
		} {
			s, m := strategy, metric
			cases = append(cases, maskedCase{
				name: fmt.Sprintf("TripletLoss_%s_%s", s, m),
				lossFn: func(labels, predictions []*Node) *Node {
					return TripletLoss(labels, predictions, s, 1.0, m)
				},
				refLabels:  [][]float32{{0}, {1}, {0}, {1}},
				refPreds:   [][]float32{{0.23, 0.75}, {0.89, 0.41}, {0.37, 0.62}, {0.78, 0.24}},
				refWeights: [][]float32{{1.0}, {2.0}, {1.5}, {0.5}},
				maskedLabels: [][]float32{
					{0}, {1}, {0}, {1},
					{0}, {nan32},
				},
				maskedPreds: [][]float32{
					{0.23, 0.75}, {0.89, 0.41}, {0.37, 0.62}, {0.78, 0.24},
					{0.0, 0.0}, {nan32, posInf32},
				},
				mask:          [][]bool{{true}, {true}, {true}, {true}, {false}, {false}},
				allFalseMask:  [][]bool{{false}, {false}, {false}, {false}, {false}, {false}},
				maskedWeights: [][]float32{{1.0}, {2.0}, {1.5}, {0.5}, {nan32}, {posInf32}},
				unmaskedElems: 8,
			})
		}
	}

	runLossAndGrad := func(t *testing.T, backend compute.Backend, lossFn LossFn, predsVal, labelsVal any, extraLabels ...any) (float32, []float32) {
		t.Helper()
		exec := MustNewExec(backend, func(args []*Node) []*Node {
			preds := args[0]
			labels := args[1:]
			lossVal := lossFn(labels, []*Node{preds})
			grad := autodiff.Gradient(lossVal, preds)[0]
			return []*Node{lossVal, grad}
		})
		callArgs := make([]any, 0, 2+len(extraLabels))
		callArgs = append(callArgs, predsVal, labelsVal)
		callArgs = append(callArgs, extraLabels...)
		results, err := exec.Call(callArgs...)
		require.NoError(t, err)
		lossFlat, err := tensors.CopyFlatData[float32](results[0])
		require.NoError(t, err)
		require.Len(t, lossFlat, 1)
		gradFlat, err := tensors.CopyFlatData[float32](results[1])
		require.NoError(t, err)
		return lossFlat[0], gradFlat
	}

	assertFinite := func(t *testing.T, label string, vals ...float32) {
		t.Helper()
		for i, v := range vals {
			require.Falsef(t, math.IsNaN(float64(v)), "%s[%d] is NaN", label, i)
			require.Falsef(t, math.IsInf(float64(v), 0), "%s[%d] is Inf (%v)", label, i, v)
		}
	}

	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Run("MaskOnly", func(t *testing.T) {
					refLoss, refGrad := runLossAndGrad(t, backend, tc.lossFn, tc.refPreds, tc.refLabels)
					gotLoss, gotGrad := runLossAndGrad(t, backend, tc.lossFn, tc.maskedPreds, tc.maskedLabels, tc.mask)

					assertFinite(t, "loss", gotLoss)
					assertFinite(t, "grad", gotGrad...)
					require.InDeltaf(t, refLoss, gotLoss, 1e-4, "masked loss mismatch")
					require.InDeltaSlicef(t, refGrad, gotGrad[:tc.unmaskedElems], 1e-4, "unmasked grad mismatch")
					for i := tc.unmaskedElems; i < len(gotGrad); i++ {
						require.Equalf(t, float32(0), gotGrad[i], "masked grad[%d] should be 0", i)
					}
				})

				t.Run("MaskAndWeights", func(t *testing.T) {
					refLoss, refGrad := runLossAndGrad(t, backend, tc.lossFn, tc.refPreds, tc.refLabels, tc.refWeights)
					gotLoss, gotGrad := runLossAndGrad(t, backend, tc.lossFn, tc.maskedPreds, tc.maskedLabels, tc.mask, tc.maskedWeights)

					assertFinite(t, "loss", gotLoss)
					assertFinite(t, "grad", gotGrad...)
					require.InDeltaf(t, refLoss, gotLoss, 1e-4, "masked+weighted loss mismatch")
					require.InDeltaSlicef(t, refGrad, gotGrad[:tc.unmaskedElems], 1e-4, "unmasked+weighted grad mismatch")
					for i := tc.unmaskedElems; i < len(gotGrad); i++ {
						require.Equalf(t, float32(0), gotGrad[i], "masked+weighted grad[%d] should be 0", i)
					}
				})

				t.Run("AllMasked", func(t *testing.T) {
					gotLoss, gotGrad := runLossAndGrad(t, backend, tc.lossFn, tc.maskedPreds, tc.maskedLabels, tc.allFalseMask)
					assertFinite(t, "all-masked loss", gotLoss)
					assertFinite(t, "all-masked grad", gotGrad...)
					require.Equal(t, float32(0), gotLoss, "all-masked loss should be 0")
					for i, g := range gotGrad {
						require.Equalf(t, float32(0), g, "all-masked grad[%d] should be 0", i)
					}
				})
			})
		}
	})
}

// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package lstm

import (
	"fmt"
	"maps"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/xslices"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/graph/graphtest"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/support/exceptions"
	"github.com/stretchr/testify/require"

	_ "github.com/gomlx/gomlx/backends/default"
)

func TestLSTM(t *testing.T) {
	batchSize := 2
	seqLen := 4
	featuresSize := 2
	hiddenSize := 3
	dtype := dtypes.Float32

	// The batch has 2 examples: the second example is the reverse of the first.
	// So when we reverse the direction of the LSTM we expect the results to just switch.
	hiddenForward := []float32{0.0369643, 0.09801698, 0.21440339}
	hiddenReverse := []float32{0.07546426, 0.1404648, 0.23588456}
	cellForward := []float32{0.16458873, 0.31134608, 0.53026175}
	cellReverse := []float32{0.23274383, 0.37023422, 0.5559477}
	want := [3][]any{
		{ // Forward
			// Last hidden state: (Float32)[numDirections=1, batchSize=2, featuresSize=3]
			[][][]float32{{hiddenForward, hiddenReverse}},
			// Last cell state: (Float32)[numDirections=1, batchSize=2, featuresSize=3]
			[][][]float32{{cellForward, cellReverse}},
		},
		{ // Reverse
			// Last hidden state: (Float32)[numDirections=1, batchSize=2, featuresSize=3]
			[][][]float32{{hiddenReverse, hiddenForward}},
			// Last cell state: (Float32)[numDirections=1, batchSize=2, featuresSize=3]
			[][][]float32{{cellReverse, cellForward}},
		},
		{ // Bidirectional: forward results and then results results.
			// Last hidden state: (Float32)[numDirections=2, batchSize=2, featuresSize=3]
			[][][]float32{{hiddenForward, hiddenReverse}, {hiddenReverse, hiddenForward}},
			[][][]float32{{cellForward, cellReverse}, {cellReverse, cellForward}},
		},
	}

	for dirIdx, dir := range []DirectionType{DirForward, DirReverse, DirBidirectional} {
		numDirections := 1
		if dir == DirBidirectional {
			numDirections = 2
		}
		graphtest.RunTestGraphFn(t, fmt.Sprintf("LSTM: %s", dir),
			func(g *Graph) (inputs, outputs []*Node) {
				// x shaped [batchSize, seqLen, featuresSize]
				// We create the first example first, and make the second example the reverse of the first, so
				// we can test that the directions work.
				x := IotaFull(g, shapes.Make(dtype, seqLen, featuresSize))
				x = MulScalar(OnePlus(x), 0.1)
				x = Stack([]*Node{x, Reverse(x, 0)}, 0) // Create batch axes, size = 2.

				// Create values from -1.0... to 1.0.
				initializeFn := func(dims ...int) *Node {
					v := IotaFull(g, shapes.Make(dtype, dims...))
					v = MulScalar(v, 2.0/float64(v.Shape().Size()-1))
					v = AddScalar(v, -1)
					if numDirections == 2 {
						// Same weights for both directions.
						v = Concatenate([]*Node{v, v}, 0)
					}
					return v
				}
				inputsW := initializeFn(1, 4, hiddenSize, featuresSize)
				recurrentW := initializeFn(1, 4, hiddenSize, hiddenSize)
				biasW := initializeFn(1, 8, hiddenSize)

				// Run LSTM:
				lstmLayer := NewWithWeights(x, inputsW, recurrentW, biasW, nil).Direction(dir)
				allHiddenStates, lastHiddenState, lastCellState := lstmLayer.Done()
				allHiddenStates.AssertDims(seqLen, numDirections, batchSize, hiddenSize)
				lastHiddenState.AssertDims(numDirections, batchSize, hiddenSize)
				lastCellState.AssertDims(numDirections, batchSize, hiddenSize)

				inputs = []*Node{x}
				outputs = []*Node{lastHiddenState, lastCellState}
				return
			}, want[dirIdx], 1e-4)
	}
}

type lstmTestCase struct {
	name             string
	ragged           bool
	usePeephole      bool
	useInitialStates bool
}

var lstmWhileTestCases = []lstmTestCase{
	{name: "Dense"},
	{name: "Ragged", ragged: true},
	{name: "PeepholeAndInitialStates", ragged: true, usePeephole: true, useInitialStates: true},
}

func buildLSTMTestGraph(
	direction DirectionType,
	tc lstmTestCase,
	featuresSize, hiddenSize int,
	useWhile *bool,
	checkDynamicAxisNames bool,
) func(g *Graph, inputs []*Node) []*Node {
	return func(g *Graph, inputs []*Node) []*Node {
		x := inputs[0]
		idx := 1
		var lengths, h0, c0 *Node
		if tc.ragged {
			lengths = inputs[idx]
			idx++
		}
		if tc.useInitialStates {
			h0 = inputs[idx]
			c0 = inputs[idx+1]
		}
		numDirections := 1
		if direction == DirBidirectional {
			numDirections = 2
		}
		makeWeights := func(dims ...int) *Node {
			v := IotaFull(g, shapes.Make(dtypes.Float32, dims...))
			return MulScalar(AddScalar(v, 1), 0.01)
		}
		inputsW := makeWeights(numDirections, 4, hiddenSize, featuresSize)
		recurrentW := makeWeights(numDirections, 4, hiddenSize, hiddenSize)
		biases := makeWeights(numDirections, 8, hiddenSize)
		var peepholeW *Node
		if tc.usePeephole {
			peepholeW = makeWeights(numDirections, 3, hiddenSize)
		}
		layer := NewWithWeights(x, inputsW, recurrentW, biases, peepholeW).
			Direction(direction)
		if tc.ragged {
			layer = layer.Ragged(lengths)
		}
		if tc.useInitialStates {
			layer = layer.InitialStates(h0, c0)
		}
		if useWhile != nil {
			layer = layer.UseWhileLoop(*useWhile)
		}
		all, hidden, cell := layer.Done()
		if checkDynamicAxisNames {
			// Verify dynamic axis names from x are preserved so downstream ops unify with x.
			if x.Shape().AxisName(1) != "" && all.Shape().AxisName(0) != x.Shape().AxisName(1) {
				exceptions.Panicf("expected allHiddenStates axis 0 name %q, got %q", x.Shape().AxisName(1), all.Shape().AxisName(0))
			}
			if x.Shape().AxisName(0) != "" && all.Shape().AxisName(2) != x.Shape().AxisName(0) {
				exceptions.Panicf("expected allHiddenStates axis 2 name %q, got %q", x.Shape().AxisName(0), all.Shape().AxisName(2))
			}
			// Exercise a downstream binary op combining allHiddenStates and x along sequence & batch axes.
			combined := Add(ReduceSum(all, 1, 3), ReduceSum(TransposeAllAxes(x, 1, 0, 2), 2))
			return []*Node{all, hidden, cell, combined}
		}
		return []*Node{all, hidden, cell}
	}
}

func makeLSTMTestInputs(tc lstmTestCase, direction DirectionType, batchSize, seqLen, featuresSize, hiddenSize int) []any {
	xValues := make([]float32, batchSize*seqLen*featuresSize)
	for i := range xValues {
		xValues[i] = float32((i%11)-5) * 0.1
	}
	inputs := []any{tensors.FromFlatDataAndDimensions(xValues, batchSize, seqLen, featuresSize)}
	if tc.ragged {
		lengths := make([]int32, batchSize)
		for b := range batchSize {
			lengths[b] = int32(max(1, seqLen-b))
		}
		inputs = append(inputs, tensors.FromValue(lengths))
	}
	if tc.useInitialStates {
		numDirections := 1
		if direction == DirBidirectional {
			numDirections = 2
		}
		stateSize := numDirections * batchSize * hiddenSize
		hValues := make([]float32, stateSize)
		cValues := make([]float32, stateSize)
		for i := range stateSize {
			hValues[i] = float32((i%7)-3) * 0.05
			cValues[i] = float32((i%5)-2) * 0.07
		}
		inputs = append(inputs,
			tensors.FromFlatDataAndDimensions(hValues, numDirections, batchSize, hiddenSize),
			tensors.FromFlatDataAndDimensions(cValues, numDirections, batchSize, hiddenSize),
		)
	}
	return inputs
}

func TestLSTMStaticWhileLoop(t *testing.T) {
	backend := graphtest.BuildTestBackend()
	caps := backend.Capabilities()
	if !caps.Functions || !caps.Operations[compute.OpTypeWhile] {
		t.Skipf("backend %q does not support OpTypeWhile", backend.Name())
	}

	const batchSize, featuresSize, hiddenSize = 2, 2, 3
	useWhileTrue := true
	useWhileFalse := false
	for _, tc := range lstmWhileTestCases {
		t.Run(tc.name, func(t *testing.T) {
			for _, direction := range []DirectionType{DirForward, DirReverse, DirBidirectional} {
				t.Run(direction.String(), func(t *testing.T) {
					unrolledExec := MustNewExec(backend, buildLSTMTestGraph(direction, tc, featuresSize, hiddenSize, &useWhileFalse, false))
					defer unrolledExec.Finalize()
					whileExec := MustNewExec(backend, buildLSTMTestGraph(direction, tc, featuresSize, hiddenSize, &useWhileTrue, false))
					defer whileExec.Finalize()

					for _, seqLen := range []int{1, 3, 5} {
						inputs := makeLSTMTestInputs(tc, direction, batchSize, seqLen, featuresSize, hiddenSize)
						wantOutputs := unrolledExec.MustCall(inputs...)
						gotOutputs := whileExec.MustCall(inputs...)
						for i := range wantOutputs {
							require.Equalf(t, wantOutputs[i].Shape().Dimensions, gotOutputs[i].Shape().Dimensions,
								"case %s, direction %s, seqLen %d, output %d", tc.name, direction, seqLen, i)
							require.Truef(t, xslices.SlicesInDelta(wantOutputs[i].Value(), gotOutputs[i].Value(), 1e-5),
								"unrolled and static While outputs differ for case %s, direction %s, seqLen %d, output %d",
								tc.name, direction, seqLen, i)
						}
					}
				})
			}
		})
	}
}

func TestLSTMDynamicSequence(t *testing.T) {
	backend := graphtest.BuildTestBackend()
	caps := backend.Capabilities()
	if !caps.HasDynamicShapes() {
		t.Skipf("backend %q does not support dynamic shapes", backend.Name())
	}
	if !caps.Functions || !caps.Operations[compute.OpTypeWhile] {
		t.Skipf("backend %q does not support OpTypeWhile", backend.Name())
	}

	const batchSize, featuresSize, hiddenSize = 2, 2, 3
	for _, tc := range lstmWhileTestCases {
		t.Run(tc.name, func(t *testing.T) {
			for _, direction := range []DirectionType{DirForward, DirReverse, DirBidirectional} {
				t.Run(direction.String(), func(t *testing.T) {
					staticExec := MustNewExec(backend, buildLSTMTestGraph(direction, tc, featuresSize, hiddenSize, nil, true))
					defer staticExec.Finalize()

					dynAxes := [][]string{{"", "sequence", ""}}
					if tc.ragged {
						dynAxes = append(dynAxes, []string{""})
					}
					if tc.useInitialStates {
						dynAxes = append(dynAxes, []string{"", "", ""}, []string{"", "", ""})
					}
					dynamicExec := MustNewExec(backend, buildLSTMTestGraph(direction, tc, featuresSize, hiddenSize, nil, true)).
						WithDynamicAxes(dynAxes...)
					defer dynamicExec.Finalize()

					// Reuse one dynamic executable across different runtime sequence lengths.
					for _, seqLen := range []int{1, 3, 5} {
						inputs := makeLSTMTestInputs(tc, direction, batchSize, seqLen, featuresSize, hiddenSize)
						staticOutputs := staticExec.MustCall(inputs...)
						dynamicOutputs := dynamicExec.MustCall(inputs...)
						for i := range staticOutputs {
							require.Equalf(t, staticOutputs[i].Shape().Dimensions, dynamicOutputs[i].Shape().Dimensions,
								"case %s, direction %s, sequence length %d, output %d", tc.name, direction, seqLen, i)
							require.Truef(t, xslices.SlicesInDelta(staticOutputs[i].Value(), dynamicOutputs[i].Value(), 1e-5),
								"static and dynamic outputs differ for case %s, direction %s, sequence length %d, output %d",
								tc.name, direction, seqLen, i)
						}
					}
				})
			}
		})
	}

	t.Run("DynamicBatchAndSequence", func(t *testing.T) {
		const featuresSize, hiddenSize = 2, 3
		tc := lstmTestCase{name: "PeepholeAndInitialStates", ragged: true, usePeephole: true, useInitialStates: true}
		for _, direction := range []DirectionType{DirForward, DirBidirectional} {
			t.Run(direction.String(), func(t *testing.T) {
				staticExec := MustNewExec(backend, buildLSTMTestGraph(direction, tc, featuresSize, hiddenSize, nil, true))
				defer staticExec.Finalize()
				dynamicExec := MustNewExec(backend, buildLSTMTestGraph(direction, tc, featuresSize, hiddenSize, nil, true)).
					WithDynamicAxes(
						[]string{"batch", "sequence", ""},
						[]string{"batch"},
						[]string{"", "batch", ""},
						[]string{"", "batch", ""},
					)
				defer dynamicExec.Finalize()

				for _, dims := range [][2]int{{2, 1}, {3, 4}, {1, 5}} {
					b, s := dims[0], dims[1]
					inputs := makeLSTMTestInputs(tc, direction, b, s, featuresSize, hiddenSize)
					staticOutputs := staticExec.MustCall(inputs...)
					dynamicOutputs := dynamicExec.MustCall(inputs...)
					for i := range staticOutputs {
						require.Equalf(t, staticOutputs[i].Shape().Dimensions, dynamicOutputs[i].Shape().Dimensions,
							"direction %s, batch %d, seqLen %d, output %d", direction, b, s, i)
						require.Truef(t, xslices.SlicesInDelta(staticOutputs[i].Value(), dynamicOutputs[i].Value(), 1e-5),
							"static and dynamic batch+seq outputs differ for direction %s, batch %d, seqLen %d, output %d",
							direction, b, s, i)
					}
				}
			})
		}
	})
}

type backendWithoutWhile struct {
	compute.Backend
}

func (b backendWithoutWhile) Capabilities() compute.Capabilities {
	caps := b.Backend.Capabilities()
	ops := maps.Clone(caps.Operations)
	delete(ops, compute.OpTypeWhile)
	caps.Operations = ops
	return caps
}

func TestLSTMWhileLoopErrors(t *testing.T) {
	backend := graphtest.BuildTestBackend()
	noWhileBackend := backendWithoutWhile{Backend: backend}

	t.Run("StaticUseWhileLoopWithoutWhileSupport", func(t *testing.T) {
		err := exceptions.TryCatch[error](func() {
			g := NewGraph(noWhileBackend, "lstm_no_while_static")
			defer g.Finalize()
			x := Parameter(g, "x", shapes.Make(dtypes.Float32, 2, 4, 2))
			inputsW := Zeros(g, shapes.Make(dtypes.Float32, 1, 4, 3, 2))
			recurrentW := Zeros(g, shapes.Make(dtypes.Float32, 1, 4, 3, 3))
			biases := Zeros(g, shapes.Make(dtypes.Float32, 1, 8, 3))
			NewWithWeights(x, inputsW, recurrentW, biases, nil).UseWhileLoop(true).Done()
		})
		require.Error(t, err)
		require.Contains(t, err.Error(), "UseWhileLoop(true)")
		require.Contains(t, err.Error(), "While")
	})

	t.Run("DynamicSequenceWithoutWhileSupport", func(t *testing.T) {
		if !backend.Capabilities().HasDynamicShapes() {
			t.Skipf("backend %q does not support dynamic shapes", backend.Name())
		}
		err := exceptions.TryCatch[error](func() {
			g := NewGraph(noWhileBackend, "lstm_no_while_dynamic")
			defer g.Finalize()
			x := Parameter(g, "x", shapes.MakeDynamic(dtypes.Float32, []int{2, shapes.DynamicDim, 2}, []string{"", "sequence", ""}))
			inputsW := Zeros(g, shapes.Make(dtypes.Float32, 1, 4, 3, 2))
			recurrentW := Zeros(g, shapes.Make(dtypes.Float32, 1, 4, 3, 3))
			biases := Zeros(g, shapes.Make(dtypes.Float32, 1, 8, 3))
			NewWithWeights(x, inputsW, recurrentW, biases, nil).Done()
		})
		require.Error(t, err)
		require.Contains(t, err.Error(), "dynamic sequence")
		require.Contains(t, err.Error(), "While")
	})

	t.Run("DynamicSequenceWithUseWhileLoopFalse", func(t *testing.T) {
		if !backend.Capabilities().HasDynamicShapes() {
			t.Skipf("backend %q does not support dynamic shapes", backend.Name())
		}
		err := exceptions.TryCatch[error](func() {
			g := NewGraph(backend, "lstm_dynamic_unroll_forbidden")
			defer g.Finalize()
			x := Parameter(g, "x", shapes.MakeDynamic(dtypes.Float32, []int{2, shapes.DynamicDim, 2}, []string{"", "sequence", ""}))
			inputsW := Zeros(g, shapes.Make(dtypes.Float32, 1, 4, 3, 2))
			recurrentW := Zeros(g, shapes.Make(dtypes.Float32, 1, 4, 3, 3))
			biases := Zeros(g, shapes.Make(dtypes.Float32, 1, 8, 3))
			NewWithWeights(x, inputsW, recurrentW, biases, nil).UseWhileLoop(false).Done()
		})
		require.Error(t, err)
		require.Contains(t, err.Error(), "UseWhileLoop(false)")
		require.Contains(t, err.Error(), "dynamic sequence")
	})
}

func TestPeepholeCellState(t *testing.T) {
	sigmoid := func(v float64) float64 {
		return 1 / (1 + math.Exp(-v))
	}

	t.Run("SingleStep", func(t *testing.T) {
		for _, c0 := range []float32{0, 1.5} {
			for _, p := range [][]float32{{2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {1.5, -0.75, 0.5}} {
				prevCell := float64(c0)
				iT := sigmoid(float64(p[0]) * prevCell)
				fT := sigmoid(float64(p[2]) * prevCell)
				cT := math.Tanh(1)
				cell := prevCell*fT + cT*iT
				oT := sigmoid(float64(p[1]) * cell)
				hidden := oT * math.Tanh(cell)

				graphtest.RunTestGraphFn(t, fmt.Sprintf("c0=%v peephole=%v", c0, p), func(g *Graph) (inputs, outputs []*Node) {
					x := Const(g, [][][]float32{{{1}}})
					w := Reshape(Const(g, []float32{0, 0, 0, 1}), 1, 4, 1, 1)
					r := Zeros(g, shapes.Make(x.DType(), 1, 4, 1, 1))
					b := Zeros(g, shapes.Make(x.DType(), 1, 8, 1))
					layer := NewWithWeights(x, w, r, b, Reshape(Const(g, p), 1, 3, 1))
					if c0 != 0 {
						layer = layer.InitialStates(nil, Const(g, [][][]float32{{{c0}}}))
					}
					_, h, c := layer.Done()
					return []*Node{x}, []*Node{h, c}
				}, []any{
					[][][]float32{{{float32(hidden)}}},
					[][][]float32{{{float32(cell)}}},
				}, 1e-6)
			}
		}
	})

	t.Run("MultiStepBatched", func(t *testing.T) {
		xData := [][][]float32{
			{{1, -0.5}, {0.5, 1.5}},
			{{-1, 0.25}, {0.75, -0.5}},
		}
		// Peephole weights shaped [numDirections=1, 3 (i, o, f), hiddenSize=2].
		peepData := [][][]float32{{
			{1.5, -0.5},   // p_i
			{-0.75, 1.25}, // p_o
			{0.5, -1.0},   // p_f
		}}

		// Independent scalar recurrence per (batch, hidden) with identity cell-input weights.
		wantH := [][][]float32{{make([]float32, 2), make([]float32, 2)}}
		wantC := [][][]float32{{make([]float32, 2), make([]float32, 2)}}
		for bi := range 2 {
			for hi := range 2 {
				c := 0.0
				h := 0.0
				for si := range 2 {
					iT := sigmoid(float64(peepData[0][0][hi]) * c)
					fT := sigmoid(float64(peepData[0][2][hi]) * c)
					cT := math.Tanh(float64(xData[bi][si][hi]))
					c = c*fT + cT*iT
					oT := sigmoid(float64(peepData[0][1][hi]) * c)
					h = oT * math.Tanh(c)
				}
				wantH[0][bi][hi] = float32(h)
				wantC[0][bi][hi] = float32(c)
			}
		}

		graphtest.RunTestGraphFn(t, "multi-step batched peephole", func(g *Graph) (inputs, outputs []*Node) {
			x := Const(g, xData)
			// w: [numDirections=1, 4, hiddenSize=2, featuresSize=2] with identity on gate 3 (cell).
			w := Const(g, [][][][]float32{{
				{{0, 0}, {0, 0}},
				{{0, 0}, {0, 0}},
				{{0, 0}, {0, 0}},
				{{1, 0}, {0, 1}},
			}})
			r := Zeros(g, shapes.Make(x.DType(), 1, 4, 2, 2))
			b := Zeros(g, shapes.Make(x.DType(), 1, 8, 2))
			p := Const(g, peepData)
			_, h, c := NewWithWeights(x, w, r, b, p).Done()
			return []*Node{x}, []*Node{h, c}
		}, []any{wantH, wantC}, 1e-6)
	})
}

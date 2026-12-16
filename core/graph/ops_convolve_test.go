// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package graph_test

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/dataset"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/gomlx/gomlx/ml/train/loss"
	"github.com/gomlx/gomlx/ml/train/optimizer"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/require"
)

func TestConvolve(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		testFuncOneInput(t, backend, "Convolve(...).ChannelsAxis(images.ChannelsFirst).NoPadding()",
			func(g *Graph) (input, output *Node) {
				channelA := Iota(g, MakeShape(dtypes.Float32, 1, 1, 3, 3), 2)
				channelB := Mul(channelA, Const(g, float32(0.1)))
				input = Concatenate([]*Node{channelA, channelB}, 1)
				kernel := Ones(g, MakeShape(dtypes.Float32, 1, 2, 3, 3))
				output = Convolve(input, kernel).ChannelsAxis(images.ChannelsFirst).NoPadding().Done()
				return
			}, [][][][]float32{{{{9.9}}}})

		testFuncOneInput(t, backend, "Convolve(...).ChannelsAxis(images.ChannelsLast).NoPadding()",
			func(g *Graph) (input, output *Node) {
				channelA := Iota(g, MakeShape(dtypes.Float64, 1, 3, 3, 1), 2)
				channelB := Mul(channelA, Const(g, 0.1))
				input = Concatenate([]*Node{channelA, channelB}, -1)
				kernel := Ones(g, MakeShape(dtypes.Float64, 3, 3, 2, 1))
				output = Convolve(input, kernel).ChannelsAxis(images.ChannelsLast).NoPadding().Done()
				return
			}, [][][][]float64{{{{9.9}}}})

		testFuncOneInput(t, backend, "Convolve(...).ChannelsAxis(images.ChannelsFirst).PadSame()",
			func(g *Graph) (input, output *Node) {
				channelA := Iota(g, MakeShape(dtypes.Float32, 1, 1, 3, 3), 2)
				channelB := Mul(channelA, Const(g, float32(0.1)))
				input = Concatenate([]*Node{channelA, channelB}, 1)
				kernel := Ones(g, MakeShape(dtypes.Float32, 1, 2, 3, 3))
				output = Convolve(input, kernel).ChannelsAxis(images.ChannelsFirst).PadSame().Done()
				return
			}, [][][][]float32{{{{2.2, 3.3, 2.2}, {6.6, 9.9, 6.6}, {6.6, 9.9, 6.6}}}})

		testFuncOneInput(t, backend, "Convolve(...kernel=[2,2])",
			func(g *Graph) (input, output *Node) {
				channelA := Iota(g, MakeShape(dtypes.Float64, 1, 3, 3, 1), 1)
				channelB := Mul(channelA, Const(g, 0.1))
				input = Concatenate([]*Node{channelA, channelB}, -1)
				kernel := Ones(g, MakeShape(dtypes.Float64, 2, 2, 2, 1))
				output = Convolve(input, kernel).PadSame().Done()
				return
			}, [][][][]float64{{{{2.2}, {2.2}, {1.1}}, {{6.6}, {6.6}, {3.3}}, {{4.4}, {4.4}, {2.2}}}})

		testFuncOneInput(t, backend, "Convolve(...).Strides(2)",
			func(g *Graph) (input, output *Node) {
				channelA := Iota(g, MakeShape(dtypes.Float64, 1, 3, 3, 1), 2)
				channelB := Mul(channelA, Const(g, 0.1))
				input = Concatenate([]*Node{channelA, channelB}, -1)
				kernel := Ones(g, MakeShape(dtypes.Float64, 3, 3, 2, 1))
				output = Convolve(input, kernel).Strides(2).PadSame().Done()
				return
			}, [][][][]float64{{{{2.2}, {6.6}}, {{2.2}, {6.6}}}})
		testFuncOneInput(t, backend, "Convolve().NoPadding().Dilations(2)",
			func(g *Graph) (input, output *Node) {
				channelA := Iota(g, MakeShape(dtypes.Float64, 1, 5, 5, 1), 1)
				channelB := Mul(channelA, Const(g, 0.01))
				input = Concatenate([]*Node{channelA, channelB}, -1)
				kernel := Ones(g, MakeShape(dtypes.Float64, 3, 3, 2, 1))
				output = Convolve(input, kernel).NoPadding().Dilations(2).Done()
				return
			}, [][][][]float64{{{{18.18}}}})

		testFuncOneInput(t, backend, "Convolve().Dilations(2)",
			func(g *Graph) (input, output *Node) {
				channelA := Iota(g, MakeShape(dtypes.Float64, 1, 5, 5, 1), 1)
				channelB := Mul(channelA, Const(g, 0.01))
				input = Concatenate([]*Node{channelA, channelB}, -1)
				kernel := Ones(g, MakeShape(dtypes.Float64, 3, 3, 2, 1))
				output = Convolve(input, kernel).Dilations(2).PadSame().Done()
				return
			}, [][][][]float64{
				{{{4.04}, {4.04}, {6.06}, {4.04}, {4.04}},
					{{8.08}, {8.08}, {12.12}, {8.08}, {8.08}},
					{{12.12}, {12.12}, {18.18}, {12.12}, {12.12}},
					{{8.08}, {8.08}, {12.12}, {8.08}, {8.08}},
					{{12.12}, {12.12}, {18.18}, {12.12}, {12.12}}}})

		testFuncOneInput(t, backend, "Convolve().InputDilations(2)",
			func(g *Graph) (input, output *Node) {
				input = Add(IotaFull(g, MakeShape(dtypes.Float64, 1, 2, 1)), Const(g, 1.0))
				kernel := Add(IotaFull(g, MakeShape(dtypes.Float64, 3, 1, 1)), Const(g, 1.0))
				output = Convolve(input, kernel).PaddingPerDim([][2]int{{2, 2}}).InputDilationPerAxis(2).Done()
				return
			}, [][][]float64{{{3}, {2}, {7}, {4}, {2}}})
	})
}

func TestGradientConvolve(t *testing.T) {
	testGradients(t, "1D.NoPadding()",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := Add(IotaFull(g, MakeShape(dtypes.Float64, 1, 5, 1)), Const(g, 1.0))
			kernel := Add(IotaFull(g, MakeShape(dtypes.Float64, 3, 1, 1)), Const(g, 1.0))
			output = Convolve(input, kernel).NoPadding().Done()
			scale := Add(IotaFull(g, output.Shape()), Const(g, 1.0))
			output.SetLogged("Output")
			output = Mul(output, scale)
			return output, []*Node{input, kernel}
		}, []any{
			[][][]float64{{{1}, {4}, {10}, {12}, {9}}},
			[][][]float64{{{14}}, {{20}}, {{26}}},
		})

	testGradients(t, "2D.NoPadding()",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			channelA := IotaFull(g, MakeShape(dtypes.Float64, 1, 5, 5, 1))
			channelB := Mul(channelA, Const(g, 0.001))
			input := Concatenate([]*Node{channelA, channelB}, -1)
			kernel := IotaFull(g, MakeShape(dtypes.Float64, 3, 3, 1))
			kernel = Concatenate([]*Node{kernel, kernel}, -1)
			kernel = Reshape(kernel, 3, 3, 2, 1)
			output = Convolve(input, kernel).NoPadding().Done()
			return output, []*Node{input, kernel}
		}, []any{
			[][][][]float64{{
				{{0, 0}, {1, 1}, {3, 3}, {3, 3}, {2, 2}},
				{{3, 3}, {8, 8}, {15, 15}, {12, 12}, {7, 7}},
				{{9, 9}, {21, 21}, {36, 36}, {27, 27}, {15, 15}},
				{{9, 9}, {20, 20}, {33, 33}, {24, 24}, {13, 13}},
				{{6, 6}, {13, 13}, {21, 21}, {15, 15}, {8, 8}},
			}},
			[][][][]float64{
				{{{54}, {0.054}}, {{63}, {0.063}}, {{72}, {0.072}}},
				{{{99}, {0.099}}, {{108}, {0.108}}, {{117}, {0.117}}},
				{{{144}, {0.144}}, {{153}, {0.153}}, {{162}, {0.162}}},
			},
		})

	testGradients(t, "2D.PadSame()",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			channelA := IotaFull(g, MakeShape(dtypes.Float64, 1, 3, 3, 1))
			channelB := Mul(channelA, Const(g, 0.1))
			input := Concatenate([]*Node{channelA, channelB}, -1)
			kernel := IotaFull(g, MakeShape(dtypes.Float64, 3, 3, 1, 2))
			kernel = Concatenate([]*Node{kernel, Mul(kernel, Const(g, 0.1))}, 2)
			output = Convolve(input, kernel).PadSame().Done()
			return output, []*Node{input, kernel}
		}, []any{
			[][][][]float64{{
				{{36, 3.6}, {66, 6.6}, {52, 5.2}},
				{{90, 9}, {153, 15.3}, {114, 11.4}},
				{{84, 8.4}, {138, 13.8}, {100, 10}},
			}},
			[][][][]float64{
				{{{8, 8}, {0.8, 0.8}}, {{15, 15}, {1.5, 1.5}}, {{12, 12}, {1.2, 1.2}}},
				{{{21, 21}, {2.1, 2.1}}, {{36, 36}, {3.6, 3.6}}, {{27, 27}, {2.7, 2.7}}},
				{{{20, 20}, {2, 2}}, {{33, 33}, {3.3, 3.3}}, {{24, 24}, {2.4, 2.4}}},
			},
		})

	testGradients(t, "2D.NoPadding().Dilations(2)",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			channelA := IotaFull(g, MakeShape(dtypes.Float64, 1, 5, 5, 1))
			channelB := Mul(channelA, Const(g, 0.001))
			input := Concatenate([]*Node{channelA, channelB}, -1)
			kernel := IotaFull(g, MakeShape(dtypes.Float64, 3, 3, 1, 2))
			kernel = Concatenate([]*Node{kernel, Mul(kernel, Const(g, 0.1))}, 2)
			output = Convolve(input, kernel).NoPadding().Dilations(2).Done()
			return output, []*Node{input, kernel}
		}, []any{
			[][][][]float64{{
				{{1, 0.1}, {0, 0}, {5, 0.5}, {0, 0}, {9, 0.9}},
				{{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}},
				{{13, 1.3}, {0, 0}, {17, 1.7}, {0, 0}, {21, 2.1}},
				{{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}},
				{{25, 2.5}, {0, 0}, {29, 2.9}, {0, 0}, {33, 3.3}},
			}},
			[][][][]float64{
				{{{0, 0}, {0, 0}}, {{2, 2}, {0.002, 0.002}}, {{4, 4}, {0.004, 0.004}}},
				{{{10, 10}, {0.01, 0.01}}, {{12, 12}, {0.012, 0.012}}, {{14, 14}, {0.014, 0.014}}},
				{{{20, 20}, {0.02, 0.02}}, {{22, 22}, {0.022, 0.022}}, {{24, 24}, {0.024, 0.024}}},
			},
		})

	testGradients(t, "2D.NoPadding().Strides(2)",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			channelA := IotaFull(g, MakeShape(dtypes.Float64, 1, 5, 5, 1))
			channelB := Mul(channelA, Const(g, 0.001))
			input := Concatenate([]*Node{channelA, channelB}, -1)
			kernel := IotaFull(g, MakeShape(dtypes.Float64, 3, 3, 1, 2))
			kernel = Concatenate([]*Node{kernel, Mul(kernel, Const(g, 0.1))}, 2)
			output = Convolve(input, kernel).NoPadding().Strides(2).Done()
			return output, []*Node{input, kernel}
		}, []any{
			[][][][]float64{{
				{{1, 0.1}, {5, 0.5}, {10, 1}, {5, 0.5}, {9, 0.9}},
				{{13, 1.3}, {17, 1.7}, {34, 3.4}, {17, 1.7}, {21, 2.1}},
				{{26, 2.6}, {34, 3.4}, {68, 6.8}, {34, 3.4}, {42, 4.2}},
				{{13, 1.3}, {17, 1.7}, {34, 3.4}, {17, 1.7}, {21, 2.1}},
				{{25, 2.5}, {29, 2.9}, {58, 5.8}, {29, 2.9}, {33, 3.3}},
			}},
			[][][][]float64{
				{{{24, 24}, {0.024, 0.024}}, {{28, 28}, {0.028, 0.028}}, {{32, 32}, {0.032, 0.032}}},
				{{{44, 44}, {0.044, 0.044}}, {{48, 48}, {0.048, 0.048}}, {{52, 52}, {0.052, 0.052}}},
				{{{64, 64}, {0.064, 0.064}}, {{68, 68}, {0.068, 0.068}}, {{72, 72}, {0.072, 0.072}}},
			},
		})

	testGradients(t, "2D.NoPadding().Strides(2): shape check",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := Zeros(g, MakeShape(dtypes.Float64, 2, 8, 7, 3))
			kernel := Zeros(g, MakeShape(dtypes.Float64, 1, 1, 3, 6))
			output = Convolve(input, kernel).NoPadding().Strides(2).Done()
			return output, []*Node{input, kernel}
		}, []any{
			shapes.Make(dtypes.Float64, 2, 8, 7, 3),
			shapes.Make(dtypes.Float64, 1, 1, 3, 6),
		})

	testGradients(t, "2D.NoPadding().Dilations(2): shape check",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := Zeros(g, MakeShape(dtypes.Float64, 2, 5, 5, 3))
			kernel := Zeros(g, MakeShape(dtypes.Float64, 2, 2, 3, 6))
			output = Convolve(input, kernel).NoPadding().Dilations(2).Done()
			return output, []*Node{input, kernel}
		}, []any{
			shapes.Make(dtypes.Float64, 2, 5, 5, 3),
			shapes.Make(dtypes.Float64, 2, 2, 3, 6),
		})
}

func TestConvolveWithGrouping(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		testFuncOneInput(t, backend, "ChannelGroupCount=2",
			func(g *Graph) (input, output *Node) {
				// Input with 2 channels (matches FeatureGroupCount)
				input = IotaFull(g, MakeShape(dtypes.Float32, 1, 2, 3, 3))

				// Create a kernel for grouped convolution (1 input channel per group)
				kernel := Const(g, [][][][]float32{{{{0, 0}, {0, 0}, {0, 0}}, {{0, 0}, {1, 2}, {0, 0}}, {{0, 0}, {0, 0}, {0, 0}}}})
				// Transposing from [in_channels, in_height, in_width, out_channels] to [out_channels, in_channels, height, width]
				kernel = TransposeAllAxes(kernel, 3, 0, 1, 2)

				output = Convolve(input, kernel).
					ChannelsAxis(images.ChannelsFirst).
					NoPadding().
					ChannelGroupCount(2).
					Done()
				return
			},
			[][][][]float32{{{{4.0}}, {{26.0}}}})

		testFuncOneInput(t, backend, "BatchGroupCount=2",
			func(g *Graph) (input, output *Node) {
				input = IotaFull(g, MakeShape(dtypes.Float32, 2, 1, 3, 3))

				// Create kernel for grouped convolution (1 input channel per group)
				kernel := Const(g, [][][][]float32{{{{0, 0}, {0, 0}, {0, 0}}, {{0, 0}, {1, 2}, {0, 0}}, {{0, 0}, {0, 0}, {0, 0}}}})
				// Transposing from [in_channels, in_height, in_width, out_channels] to [out_channels, in_channels, height, width]
				kernel = TransposeAllAxes(kernel, 3, 0, 1, 2)

				output = Convolve(input, kernel).
					ChannelsAxis(images.ChannelsFirst).
					NoPadding().
					BatchGroupCount(2).
					Done()
				return
			},
			[][][][]float32{{{{4.0}}, {{26.0}}}})
	})

	testGradients(t, "Gradient-Input:ChannelGroupCount(2)",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := Ones(g, MakeShape(F32, 1, 5, 2))
			kernel := IotaFull(g, MakeShape(F32, 3, 1, 4))
			convNode := Convolve(input, kernel).
				ChannelGroupCount(2).
				Strides(1).
				NoPadding().
				Done()
			output = ReduceAllSum(convNode)
			return output, []*Node{input}
		}, []any{
			[][][]float32{{
				{1., 5.},
				{10., 18.},
				{27., 39.},
				{26., 34.},
				{17., 21.},
			}},
		})

	testGradients(t, "Gradient-Kernel:ChannelGroupCount(2)",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := IotaFull(g, MakeShape(F32, 1, 5, 2))
			kernel := Ones(g, MakeShape(F32, 3, 1, 4))
			convNode := Convolve(input, kernel).
				ChannelGroupCount(2).
				Strides(1).
				NoPadding().
				Done()
			output = ReduceAllSum(convNode)
			return output, []*Node{kernel}
		}, []any{
			[][][]float32{
				{{6., 6., 9., 9.}},
				{{12., 12., 15., 15.}},
				{{18., 18., 21., 21.}},
			},
		})

	testGradients(t, "Gradient-Input:BatchGroupCount(2)",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := Ones(g, MakeShape(F32, 2, 5, 1))
			kernel := IotaFull(g, MakeShape(F32, 3, 1, 4))
			convNode := Convolve(input, kernel).
				BatchGroupCount(2).
				Strides(1).
				NoPadding().
				Done()
			output = ReduceAllSum(convNode)
			return output, []*Node{input}
		}, []any{
			[][][]float32{{
				{1.},
				{10.},
				{27.},
				{26.},
				{17.},
			}, {
				{5.},
				{18.},
				{39.},
				{34.},
				{21.},
			}},
		})

	testGradients(t, "Gradient-Kernel:BatchGroupCount(2)",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := IotaFull(g, MakeShape(F32, 2, 5, 1))
			kernel := Ones(g, MakeShape(F32, 3, 1, 4))
			convNode := Convolve(input, kernel).
				BatchGroupCount(2).
				Strides(1).
				NoPadding().
				Done()
			output = ReduceAllSum(convNode)
			return output, []*Node{kernel}
		}, []any{
			[][][]float32{
				{{3., 3., 18., 18.}},
				{{6., 6., 21., 21.}},
				{{9., 9., 24., 24.}},
			},
		})
}

// TestGradientConvolveInputDilation exercises the reverse autodiff path used by
// dilated temporal convolutions. Before input-dilation VJP support, Gradient
// panicked while building this graph.
func TestGradientConvolveInputDilation(t *testing.T) {
	testGradientsWithBackend(t, "1D TCN-like input dilation", gobackend.GetBackend(),
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := Const(g, [][][]float64{{{1}, {2}}})
			kernel := Const(g, [][][]float64{{{1}}, {{2}}, {{3}}})
			output = Convolve(input, kernel).
				PaddingPerDim([][2]int{{2, 2}}).
				InputDilationPerAxis(2).
				Done()
			return output, []*Node{input, kernel}
		}, []any{
			[][][]float64{{{6}, {6}}},
			[][][]float64{{{3}}, {{3}}, {{3}}},
		})
}

func TestGradientConvGeneralAllSpatialTransforms(t *testing.T) {
	testGradientsWithBackend(t, "1D stride, input dilation, and kernel dilation", gobackend.GetBackend(),
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := Ones(g, MakeShape(dtypes.Float64, 1, 7, 1))
			kernel := Ones(g, MakeShape(dtypes.Float64, 2, 1, 1))
			axes := ConvolveAxesConfig{
				InputBatch: 0, InputSpatial: []int{1}, InputChannels: 2,
				KernelSpatial: []int{0}, KernelInputChannels: 1, KernelOutputChannels: 2,
				OutputBatch: 0, OutputSpatial: []int{1}, OutputChannels: 2,
			}
			output = ConvGeneral(input, kernel, axes, []int{2}, nil, []int{2}, []int{2}, 1, 1)
			return output, []*Node{input, kernel}
		}, []any{
			[][][]float64{{{1}, {2}, {2}, {2}, {2}, {2}, {1}}},
			[][][]float64{{{6}}, {{6}}},
		})
}

func TestGradientConvGeneralGroupedSpatialTransforms(t *testing.T) {
	axes := ConvolveAxesConfig{
		InputBatch: 0, InputSpatial: []int{1}, InputChannels: 2,
		KernelSpatial: []int{0}, KernelInputChannels: 1, KernelOutputChannels: 2,
		OutputBatch: 0, OutputSpatial: []int{1}, OutputChannels: 2,
	}
	for _, test := range []struct {
		name                       string
		inputShape                 shapes.Shape
		xGradient                  any
		kGradient                  any
		channelGroups, batchGroups int
	}{
		{
			name:       "channel groups",
			inputShape: MakeShape(dtypes.Float64, 1, 5, 2),
			xGradient: [][][]float64{{
				{10, 18}, {10, 18}, {10, 18}, {10, 18}, {9, 13},
			}},
			kGradient: [][][]float64{
				{{12, 12, 16, 16}},
				{{20, 20, 25, 25}},
			},
			channelGroups: 2,
		},
		{
			name:       "batch groups",
			inputShape: MakeShape(dtypes.Float64, 2, 5, 1),
			xGradient: [][][]float64{
				{{10}, {10}, {10}, {10}, {9}},
				{{18}, {18}, {18}, {18}, {13}},
			},
			kGradient: [][][]float64{
				{{6, 6, 26, 26}},
				{{10, 10, 35, 35}},
			},
			batchGroups: 2,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			testGradientsWithBackend(t, "1D grouped input dilation, padding, and stride", gobackend.GetBackend(),
				func(g *Graph) (output *Node, nodesForGrad []*Node) {
					input := IotaFull(g, test.inputShape)
					kernel := IotaFull(g, MakeShape(dtypes.Float64, 2, 1, 4))
					output = ReduceAllSum(ConvGeneral(input, kernel, axes, []int{2}, [][2]int{{2, 1}}, []int{2}, []int{2},
						test.channelGroups, test.batchGroups))
					return output, []*Node{input, kernel}
				}, []any{test.xGradient, test.kGradient})
		})
	}
}

func TestConvolveInputDilationTrainingStep(t *testing.T) {
	backend := gobackend.GetBackend()
	store := model.NewStore()
	store.SetParam(optimizer.ParamLearningRate, 0.1)
	modelFn := func(scope *model.Scope, _ any, inputs []*Node) []*Node {
		kernel := scope.VariableWithValue("kernel", [][][]float32{{{0}}, {{0}}, {{0}}})
		return []*Node{Convolve(inputs[0], kernel.NodeValue(inputs[0].Graph())).
			PaddingPerDim([][2]int{{2, 2}}).
			InputDilationPerAxis(2).
			Done()}
	}
	ds, err := dataset.InMemoryFromData(backend, "tcn", []any{
		[][][]float32{{{1}, {2}}},
	}, []any{
		[][][]float32{{{3}, {2}, {7}, {4}, {2}}},
	})
	require.NoError(t, err)
	ds.BatchSize(1, false).Infinite(true)

	trainer := train.NewTrainer(backend, store, modelFn, loss.MeanSquaredError,
		optimizer.StochasticGradientDescent(), nil, nil)
	_, err = train.NewLoop(trainer).RunSteps(ds, 1)
	require.NoError(t, err)
	kernel := store.GetVariable("/kernel")
	require.NotNil(t, kernel)
	require.NotEqual(t, [][][]float32{{{0}}, {{0}}, {{0}}}, kernel.MustValue().Value())
}

func TestConvTranspose(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		// 1D ChannelsLast (default), stride=2, kernel=[1,2,3], input=[1,2]:
		// Scatter: 1*[1,2,3] at pos 0 + 2*[1,2,3] at pos 2 = [1, 2, 3+2, 4, 6] = [1, 2, 5, 4, 6].
		testFuncOneInput(t, backend, "ConvTranspose 1D ChannelsLast stride=2",
			func(g *Graph) (input, output *Node) {
				input = Const(g, [][][]float32{{{1}, {2}}})
				kernel := Const(g, [][][]float32{{{1}}, {{2}}, {{3}}})
				output = ConvTranspose(input, kernel).Strides(2).Done()
				return
			}, [][][]float32{{{1}, {2}, {5}, {4}, {6}}})

		// 1D ChannelsFirst (PyTorch/ONNX convention), stride=2, padding=1, output_padding=1:
		// Without padding: [1, 2, 5, 4, 6]; pad=[1,1] crops 1 on each side -> [2, 5, 4]; output_padding=1 appends 6 -> [2, 5, 4, 6].
		testFuncOneInput(t, backend, "ConvTranspose 1D ChannelsFirst stride=2 pad=1 outPad=1",
			func(g *Graph) (input, output *Node) {
				input = Const(g, [][][]float32{{{1, 2}}})
				kernel := Const(g, [][][]float32{{{1, 2, 3}}})
				output = ConvTranspose(input, kernel).
					ChannelsAxis(images.ChannelsFirst).
					Strides(2).
					PaddingPerDim([][2]int{{1, 1}}).
					OutputPadding(1).
					Done()
				return
			}, [][][]float32{{{2, 5, 4, 6}}})

		// 1D ChannelsFirst with dilation=2, stride=2:
		// kernel [1, 2] with dilation=2 -> effective kernel [1, 0, 2].
		// input [1, 3] at stride 2: 1*[1,0,2] at 0 + 3*[1,0,2] at 2 = [1, 0, 2+3, 0, 6] = [1, 0, 5, 0, 6].
		testFuncOneInput(t, backend, "ConvTranspose 1D ChannelsFirst stride=2 dilation=2",
			func(g *Graph) (input, output *Node) {
				input = Const(g, [][][]float32{{{1, 3}}})
				kernel := Const(g, [][][]float32{{{1, 2}}})
				output = ConvTranspose(input, kernel).
					ChannelsAxis(images.ChannelsFirst).
					Strides(2).
					Dilations(2).
					Done()
				return
			}, [][][]float32{{{1, 0, 5, 0, 6}}})

		// 2D ChannelsFirst, stride=2, 2x2 kernel (non-overlapping upsampling, as in PP-OCRv6):
		testFuncOneInput(t, backend, "ConvTranspose 2D ChannelsFirst stride=2 2x2",
			func(g *Graph) (input, output *Node) {
				input = Const(g, [][][][]float32{{{{1, 2}, {3, 4}}}})
				kernel := Const(g, [][][][]float32{{{{1, 2}, {3, 4}}}})
				output = ConvTranspose(input, kernel).
					ChannelsAxis(images.ChannelsFirst).
					Strides(2).
					Done()
				return
			}, [][][][]float32{{{{1, 2, 2, 4}, {3, 4, 6, 8}, {3, 6, 4, 8}, {9, 12, 12, 16}}}})

		// 1D grouped ConvTranspose (groups=2) in ChannelsFirst:
		// input [1, 2, 2]: group0=[1, 2], group1=[3, 4].
		// kernel [C_in=2, C_out/g=1, K=2]: group0=[1, 10], group1=[2, 20].
		// output [1, 2, 3]: group0=[1, 12, 20], group1=[6, 68, 80].
		testFuncOneInput(t, backend, "ConvTranspose 1D ChannelsFirst groups=2",
			func(g *Graph) (input, output *Node) {
				input = Const(g, [][][]float32{{{1, 2}, {3, 4}}})
				kernel := Const(g, [][][]float32{{{1, 10}}, {{2, 20}}})
				output = ConvTranspose(input, kernel).
					ChannelsAxis(images.ChannelsFirst).
					ChannelGroupCount(2).
					Done()
				return
			}, [][][]float32{{{1, 12, 20}, {6, 68, 80}}})

		// 1D grouped ConvTranspose (groups=2) in ChannelsLast:
		// Same values as above, transposed to [B, L, C] and [K, C_in, C_out/g].
		testFuncOneInput(t, backend, "ConvTranspose 1D ChannelsLast groups=2",
			func(g *Graph) (input, output *Node) {
				input = Const(g, [][][]float32{{{1, 3}, {2, 4}}})
				kernel := Const(g, [][][]float32{{{1}, {2}}, {{10}, {20}}})
				output = ConvTranspose(input, kernel).
					ChannelsAxis(images.ChannelsLast).
					ChannelGroupCount(2).
					Done()
				return
			}, [][][]float32{{{1, 6}, {12, 68}, {20, 80}}})

		// Adjoint (linear transpose) identity check: <Convolve(x, w), y> == <x, ConvTranspose(y, w)>.
		// For ChannelsFirst, Convolve uses w=[C_out, C_in, kH, kW] and ConvTranspose uses the exact
		// same w=[C_in_ct=C_out, C_out_ct=C_in, kH, kW] to map back from C_out -> C_in.
		// Small integer values ensure exact arithmetic across Float32, TF32, and Float64 backends.
		testFuncOneInput(t, backend, "ConvTranspose adjoint identity",
			func(g *Graph) (input, output *Node) {
				x := ConvertDType(Add(Mod(IotaFull(g, MakeShape(dtypes.Int32, 1, 2, 5, 5)), Const(g, int32(4))), Const(g, int32(1))), dtypes.Float32)
				y := ConvertDType(Add(Mod(IotaFull(g, MakeShape(dtypes.Int32, 1, 3, 2, 2)), Const(g, int32(3))), Const(g, int32(1))), dtypes.Float32)
				w := ConvertDType(Add(Mod(IotaFull(g, MakeShape(dtypes.Int32, 3, 2, 3, 3)), Const(g, int32(5))), Const(g, int32(1))), dtypes.Float32)
				convOut := Convolve(x, w).ChannelsAxis(images.ChannelsFirst).Strides(2).NoPadding().Done()
				ctOut := ConvTranspose(y, w).ChannelsAxis(images.ChannelsFirst).Strides(2).NoPadding().Done()
				lhs := ReduceAllSum(Mul(convOut, y))
				rhs := ReduceAllSum(Mul(x, ctOut))
				input = x
				output = Sub(lhs, rhs)
				return
			}, float32(0))
	})
}

func TestGradientConvTranspose(t *testing.T) {
	// y = ConvTranspose(x=[1,2], k=[1,2,3], stride=2) = [1, 2, 5, 4, 6].
	// Weighted loss = sum(y * [1, 2, 3, 4, 5]) = 1*1 + 2*2 + 5*3 + 4*4 + 6*5 = 66.
	// dL/dx[0] = 1*1 + 2*2 + 3*3 = 14
	// dL/dx[1] = 1*3 + 2*4 + 3*5 = 26
	// dL/dk[0] = x[0]*1 + x[1]*3 = 1 + 6 = 7
	// dL/dk[1] = x[0]*2 + x[1]*4 = 2 + 8 = 10
	// dL/dk[2] = x[0]*3 + x[1]*5 = 3 + 10 = 13
	testGradients(t, "ConvTranspose 1D ChannelsFirst stride=2",
		func(g *Graph) (output *Node, nodesForGrad []*Node) {
			input := Const(g, [][][]float64{{{1, 2}}})
			kernel := Const(g, [][][]float64{{{1, 2, 3}}})
			out := ConvTranspose(input, kernel).ChannelsAxis(images.ChannelsFirst).Strides(2).Done()
			scale := Add(IotaFull(g, out.Shape()), Const(g, 1.0))
			output = ReduceAllSum(Mul(out, scale))
			return output, []*Node{input, kernel}
		}, []any{
			[][][]float64{{{14, 26}}},
			[][][]float64{{{7, 10, 13}}},
		})
}

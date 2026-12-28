// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package activation_test

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/xslices"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/core/autodiff"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/graph/graphtest"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/assert"
)

func TestRelu(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		graphtest.RunTestGraphFnWithBackend(t, "Relu", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0, -1, 2, -3, 4, -5, 6})
				inputs = []*Node{x}
				outputs = []*Node{activation.Relu(x)}
				return
			}, []any{
				[]float32{0, 0, 2, 0, 4, 0, 6},
			}, xslices.Epsilon)
	})
}

func TestLeakyReluWithAlpha(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		graphtest.RunTestGraphFnWithBackend(t, "LeakyReluWithAlpha", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0, -1, 2, -3, 4, -5, 6})
				inputs = []*Node{x}
				outputs = []*Node{activation.LeakyReluWith(x, 0.1)}
				return
			}, []any{
				[]float32{0, -0.1, 2, -0.3, 4, -0.5, 6},
			}, xslices.Epsilon)
	})
}

func TestSwish(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		graphtest.RunTestGraphFnWithBackend(t, "Swish", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0, -1, 2, -3, 4, -5, 6})
				inputs = []*Node{x}
				outputs = []*Node{activation.Swish(x)}
				return
			}, []any{
				[]float32{0, -0.26894143, 1.7615942, -0.14227763, 3.928055, -0.03346425, 5.9851646},
			}, xslices.Epsilon)
	})
}

func TestSelu(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		graphtest.RunTestGraphFnWithBackend(t, "Selu", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0, -1, 2, -3, 4, -5, 6})
				inputs = []*Node{x}
				outputs = []*Node{activation.Selu(x)}
				return
			}, []any{
				[]float32{0., -1.1113307, 2.101402, -1.6705687, 4.202804, -1.7462534, 6.304206},
			}, xslices.Epsilon)
	})
}

func TestGelu(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		// Values generated using jax.nn.Gelu(approximate=False) on GPU (on cpus it varies a bit).
		graphtest.RunTestGraphFnWithBackend(t, "Gelu (Exact)", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0, -1, 2, -3, 4, -5, 6})
				inputs = []*Node{x}
				outputs = []*Node{activation.Gelu(x)}
				return
			}, []any{
				[]float32{0, -0.15865526, 1.9544997, -4.0496886e-03, 3.9998736, -1.3411045e-06, 6},
			}, 1e-5)

		// Values generated using jax.nn.Gelu(approximate=True) on GPU (on cpus it varies a bit).
		graphtest.RunTestGraphFnWithBackend(t, "GeluApproximate", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0, -1, 2, -3, 4, -5, 6})
				inputs = []*Node{x}
				outputs = []*Node{activation.GeluApproximate(x)}
				return
			}, []any{
				[]float32{0, -0.15880796, 1.9545977, -3.6375225e-03, 3.9999294, 0, 6},
			}, 0.01)
	})
}

func TestHardSwish(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		graphtest.RunTestGraphFnWithBackend(t, "HardSwish", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0, -1, 2, -3, 4, -5, 6})
				inputs = []*Node{x}
				outputs = []*Node{activation.HardSwish(x)}
				return
			}, []any{
				[]float32{0, -0.33333334, 1.6666666, 0, 4, 0, 6},
			}, xslices.Epsilon)
	})
}

func TestSwiGLU(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		graphtest.RunTestGraphFnWithBackend(t, "SwiGLU", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, [][]float32{
					{0, 1, 2, 3},
					{-1, -2, 4, 5},
				})
				inputs = []*Node{x}
				outputs = []*Node{activation.SwiGLU(x), activation.Apply(activation.TypeSwiGLU, x)}
				return
			}, []any{
				[][]float32{
					{0, 2.1931758},
					{-1.0757657, -1.1920292},
				},
				[][]float32{
					{0, 2.1931758},
					{-1.0757657, -1.1920292},
				},
			}, xslices.Epsilon)

		// Test that SwiGLU panics if the last dimension is not divisible by 2.
		assert.Panics(t, func() {
			g := NewGraph(backend, "test_panic")
			x := Const(g, []float32{1, 2, 3})
			activation.SwiGLU(x)
		})
	})
}

func TestSoftplus(t *testing.T) {
	softplusRef := func(x, beta float64) float32 {
		z := beta * x
		if z > 0 {
			return float32((z + math.Log1p(math.Exp(-z))) / beta)
		}
		return float32(math.Log1p(math.Exp(z)) / beta)
	}
	xs := []float32{-50, -3, -1, 0, 1, 3, 50}
	wantDefault := make([]float32, len(xs))
	wantBetaHalf := make([]float32, len(xs))
	wantBeta25 := make([]float32, len(xs))
	for i, v := range xs {
		wantDefault[i] = softplusRef(float64(v), 1.0)
		wantBetaHalf[i] = softplusRef(float64(v), 0.5)
		wantBeta25[i] = softplusRef(float64(v), 2.5)
	}

	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		graphtest.RunTestGraphFnWithBackend(t, "Softplus", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, xs)
				inputs = []*Node{x}
				outputs = []*Node{
					activation.Softplus(x),
					activation.Apply(activation.TypeSoftplus, x),
					activation.SoftplusWithBeta(x, 0.5),
					activation.SoftplusWithBeta(x, 2.5),
				}
				return
			}, []any{
				wantDefault,
				wantDefault,
				wantBetaHalf,
				wantBeta25,
			}, 1e-5)

		for _, badBeta := range []float64{0, -1.0, math.NaN(), math.Inf(1)} {
			assert.Panics(t, func() {
				g := NewGraph(backend, "softplus_bad_beta")
				x := Const(g, []float32{1, 2, 3})
				activation.SoftplusWithBeta(x, badBeta)
			})
		}
	})
}

func TestActivationGradients(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		// Test Relu gradient
		graphtest.RunTestGraphFnWithBackend(t, "ReluGradient", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{-2.0, 3.0})
				y := activation.Relu(x)
				loss := ReduceAllSum(y)
				grad := autodiff.Gradient(loss, x)[0]
				return []*Node{x}, []*Node{loss, grad}
			}, []any{
				float32(3.0),
				[]float32{0.0, 1.0},
			}, xslices.Epsilon)

		// Test Gelu gradient
		graphtest.RunTestGraphFnWithBackend(t, "GeluGradient", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0.0, 1.0})
				y := activation.Gelu(x)
				loss := ReduceAllSum(y)
				grad := autodiff.Gradient(loss, x)[0]
				return []*Node{x}, []*Node{loss, grad}
			}, []any{
				float32(0.8413447),
				[]float32{0.5, 1.0833155},
			}, 1e-4)

		// Test Swish gradient
		graphtest.RunTestGraphFnWithBackend(t, "SwishGradient", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{0.0})
				y := activation.Swish(x)
				loss := ReduceAllSum(y)
				grad := autodiff.Gradient(loss, x)[0]
				return []*Node{x}, []*Node{loss, grad}
			}, []any{
				float32(0.0),
				[]float32{0.5},
			}, xslices.Epsilon)

		// Test Relu2 (squared ReLU) forward and gradient
		assert.Equal(t, activation.TypeRelu2, activation.FromName("relu2"))
		assert.Equal(t, activation.TypeRelu2, activation.FromName("squared_relu"))
		graphtest.RunTestGraphFnWithBackend(t, "Relu2Gradient", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{-2.0, 0.0, 3.0})
				y := activation.Apply(activation.TypeRelu2, x)
				loss := ReduceAllSum(y)
				grad := autodiff.Gradient(loss, x)[0]
				return []*Node{x}, []*Node{y, grad}
			}, []any{
				[]float32{0.0, 0.0, 9.0},
				[]float32{0.0, 0.0, 6.0},
			}, xslices.Epsilon)

		// Test Softplus gradient (default beta=1.0 and custom beta=2.5)
		sigmoidF32 := func(z float64) float32 { return float32(1.0 / (1.0 + math.Exp(-z))) }
		graphtest.RunTestGraphFnWithBackend(t, "SoftplusGradient", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{-2.0, 0.0, 2.0})
				y := activation.Softplus(x)
				loss := ReduceAllSum(y)
				grad := autodiff.Gradient(loss, x)[0]
				return []*Node{x}, []*Node{grad}
			}, []any{
				[]float32{sigmoidF32(-2.0), 0.5, sigmoidF32(2.0)},
			}, 1e-5)

		graphtest.RunTestGraphFnWithBackend(t, "SoftplusWithBetaGradient", backend,
			func(g *Graph) (inputs, outputs []*Node) {
				x := Const(g, []float32{-2.0, 0.0, 2.0})
				y := activation.SoftplusWithBeta(x, 2.5)
				loss := ReduceAllSum(y)
				grad := autodiff.Gradient(loss, x)[0]
				return []*Node{x}, []*Node{grad}
			}, []any{
				[]float32{sigmoidF32(-5.0), 0.5, sigmoidF32(5.0)},
			}, 1e-5)
	})
}

func TestFloat32DefaultParamDispatch(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		if !backend.Capabilities().Operations[compute.OpTypeFusedActivation] {
			t.Skip("backend does not support OpTypeFusedActivation")
		}
		g := NewGraph(backend, t.Name())
		defer g.Finalize()
		x := Parameter(g, "x", shapes.Make(dtypes.Float32, 4))

		// float64(float32(0.2)) != 0.2 and float64(float32(0.3)) != 0.3; both must still dispatch to FusedActivation.
		hs := activation.HardSigmoidWith(x, float64(float32(0.2)), float64(float32(0.5)))
		assert.Equal(t, NodeTypeFusedActivation, hs.Type(), "HardSigmoidWith(float32(0.2), float32(0.5)) should emit FusedActivation")

		lr := activation.LeakyReluWith(x, float64(float32(0.3)))
		assert.Equal(t, NodeTypeFusedActivation, lr.Type(), "LeakyReluWith(float32(0.3)) should emit FusedActivation")

		// Custom HardSigmoid (e.g. PyTorch alpha=1/6, beta=0.5) should decompose using Clamp (not Min+Max).
		hsCustom := activation.HardSigmoidWith(x, float64(float32(1.0/6.0)), 0.5)
		assert.Equal(t, NodeTypeClamp, hsCustom.Type(), "HardSigmoidWith(1/6, 0.5) should decompose via Clamp")
	})
}


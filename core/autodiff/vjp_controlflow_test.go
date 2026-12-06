// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package autodiff_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/xslices"
	"github.com/gomlx/gomlx/core/autodiff"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/graph/graphtest"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/internal/graphbridge"
	"github.com/gomlx/gomlx/internal/graphimpl"
	"github.com/stretchr/testify/require"

	_ "github.com/gomlx/gomlx/backends/default"
)

func skipIfNoCall(t *testing.T, backend compute.Backend) {
	t.Helper()
	caps := backend.Capabilities()
	if !caps.Functions {
		t.Skipf("backend %q does not support functions", backend.Name())
	}
	// Note: XLA implements Call/If when Functions==true even if OpTypeCall/OpTypeIf
	// are not yet listed in Capabilities.Operations. Only skip if Functions is false
	// or if a backend explicitly declares Operations with OpTypeCall absent while not xla.
	if backend.Name() != "xla" && !caps.Operations[compute.OpTypeCall] {
		t.Skipf("backend %q does not support OpTypeCall", backend.Name())
	}
}

func skipIfNoIf(t *testing.T, backend compute.Backend) {
	t.Helper()
	caps := backend.Capabilities()
	if !caps.Functions || !caps.Operations[compute.OpTypeIf] {
		t.Skipf("backend %q does not support OpTypeIf", backend.Name())
	}
}

func TestCallGradient(t *testing.T) {
	backend := graphtest.BuildTestBackend()
	skipIfNoCall(t, backend)

	t.Run("Basic", func(t *testing.T) {
		// f(x, w) = sin(x * w) + 2.0
		// loss = sum(f(x, w))
		// dloss/dx = cos(x * w) * w, dloss/dw = cos(x * w) * x
		xVal := []float32{0.5, -1.0, 1.5}
		wVal := []float32{2.0, 0.5, -0.25}
		wantGradX := make([]float32, len(xVal))
		wantGradW := make([]float32, len(wVal))
		for i := range xVal {
			c := float32(math.Cos(float64(xVal[i] * wVal[i])))
			wantGradX[i] = c * wVal[i]
			wantGradW[i] = c * xVal[i]
		}

		exec := MustNewExec(backend, func(x, w *Node) (*Node, *Node) {
			g := x.Graph()
			fn := NewFunction(g, "sin_mul", func(g *Graph) []*Node {
				px := Parameter(g, "x", x.Shape())
				pw := Parameter(g, "w", w.Shape())
				return []*Node{Add(Sin(Mul(px, pw)), Scalar(g, dtypes.Float32, 2.0))}
			})
			y := fn.Call(x, w)[0]
			loss := ReduceAllSum(y)
			grads := autodiff.Gradient(loss, x, w)
			return grads[0], grads[1]
		})
		defer exec.Finalize()

		gotGradX, gotGradW := exec.MustCall2(xVal, wVal)
		require.True(t, xslices.SlicesInDelta(wantGradX, gotGradX.Value(), 1e-5), "gradX mismatch: got %v, want %v", gotGradX.Value(), wantGradX)
		require.True(t, xslices.SlicesInDelta(wantGradW, gotGradW.Value(), 1e-5), "gradW mismatch: got %v, want %v", gotGradW.Value(), wantGradW)
	})

	t.Run("MultiOutputAndUnusedIntOutput", func(t *testing.T) {
		// f(x, y) -> (x*y, x^2 + y, ArgMax(x))
		// Case 1: loss uses outputs 0 and 1 (output 2 is Int32 and unused).
		exec := MustNewExec(backend, func(x, y *Node) (*Node, *Node) {
			g := x.Graph()
			fn := NewFunction(g, "multi_out", func(g *Graph) []*Node {
				px := Parameter(g, "x", x.Shape())
				py := Parameter(g, "y", y.Shape())
				out0 := Mul(px, py)
				out1 := Add(Square(px), py)
				out2 := ArgMax(px, 0)
				return []*Node{out0, out1, out2}
			})
			outs := fn.Call(x, y)
			loss := Add(ReduceAllSum(outs[0]), MulScalar(ReduceAllSum(outs[1]), 2.0))
			grads := autodiff.Gradient(loss, x, y)
			return grads[0], grads[1]
		})
		defer exec.Finalize()

		xVal := []float32{1.0, 2.0, -3.0}
		yVal := []float32{4.0, -1.0, 0.5}
		// d(x*y + 2*(x^2 + y))/dx = y + 4x
		// d(x*y + 2*(x^2 + y))/dy = x + 2
		wantGradX := []float32{8.0, 7.0, -11.5}
		wantGradY := []float32{3.0, 4.0, -1.0}
		gotX, gotY := exec.MustCall2(xVal, yVal)
		require.True(t, xslices.SlicesInDelta(wantGradX, gotX.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta(wantGradY, gotY.Value(), 1e-5))
	})

	t.Run("MixedFloatAndIntInputs", func(t *testing.T) {
		// f(table, indices) = Gather(table, indices) * 3
		exec := MustNewExec(backend, func(table, indices *Node) *Node {
			g := table.Graph()
			fn := NewFunction(g, "gather_scale", func(g *Graph) []*Node {
				pt := Parameter(g, "table", table.Shape())
				pi := Parameter(g, "indices", indices.Shape())
				return []*Node{MulScalar(Gather(pt, pi), 3.0)}
			})
			y := fn.Call(table, indices)[0]
			loss := ReduceAllSum(y)
			return autodiff.Gradient(loss, table)[0]
		})
		defer exec.Finalize()

		table := [][]float32{{1, 2}, {3, 4}, {5, 6}}
		indices := [][]int32{{2}, {0}, {2}}
		// Row 0 gathered once -> 3, Row 1 -> 0, Row 2 gathered twice -> 6.
		want := [][]float32{{3, 3}, {0, 0}, {6, 6}}
		got := exec.MustCall1(table, indices)
		require.True(t, xslices.SlicesInDelta(want, got.Value(), 1e-5), "got %v, want %v", got.Value(), want)
	})

	t.Run("RepeatedCallsShareCachedVJPAndAccumulateWeightGrad", func(t *testing.T) {
		// Apply f(h, w) = h * w + w^2 three times:
		// h1 = x*w + w^2
		// h2 = h1*w + w^2 = x*w^2 + w^3 + w^2
		// h3 = h2*w + w^2 = x*w^3 + w^4 + w^3 + w^2
		// d(h3)/dx = w^3, d(h3)/dw = 3*x*w^2 + 4*w^3 + 3*w^2 + 2*w
		// Also verify all 3 backward calls share a single cached __vjp_step_block function.
		var builtGraph *Graph
		exec := MustNewExec(backend, func(x, w *Node) (*Node, *Node) {
			g := x.Graph()
			builtGraph = g
			block := NewFunction(g, "step_block", func(g *Graph) []*Node {
				ph := Parameter(g, "h", x.Shape())
				pw := Parameter(g, "w", w.Shape())
				return []*Node{Add(Mul(ph, pw), Square(pw))}
			})
			h := x
			for range 3 {
				h = block.Call(h, w)[0]
			}
			loss := ReduceAllSum(h)
			grads := autodiff.Gradient(loss, x, w)
			return grads[0], grads[1]
		})
		defer exec.Finalize()

		xVal := []float32{2.0, -1.5}
		wVal := []float32{1.5, 2.0}
		wantX := make([]float32, 2)
		wantW := make([]float32, 2)
		for i := range 2 {
			x, w := xVal[i], wVal[i]
			wantX[i] = w * w * w
			wantW[i] = 3*x*w*w + 4*w*w*w + 3*w*w + 2*w
		}
		gotX, gotW := exec.MustCall2(xVal, wVal)
		require.True(t, xslices.SlicesInDelta(wantX, gotX.Value(), 1e-4), "gradX got %v, want %v", gotX.Value(), wantX)
		require.True(t, xslices.SlicesInDelta(wantW, gotW.Value(), 1e-4), "gradW got %v, want %v", gotW.Value(), wantW)

		// Count distinct VJP functions invoked by Call nodes in the compiled graph.
		vjpFns := make(map[string]int)
		for _, n := range builtGraph.Nodes() {
			if n.Type() == NodeTypeCall {
				callInputs := graphbridge.NodeImpl(n).NodeInputs().(*graphimpl.NodeInputsCall)
				if callInputs.F.Name() != "step_block" {
					vjpFns[callInputs.F.Name()]++
				}
			}
		}
		require.Len(t, vjpFns, 1, "expected exactly 1 cached VJP function across 3 calls, got %v", vjpFns)
		for _, count := range vjpFns {
			require.Equal(t, 3, count, "expected cached VJP function to be called 3 times")
		}
	})

	t.Run("LargeConstantInsideFunction", func(t *testing.T) {
		// Exercises cross-scope cloning of a constant tensor larger than MinConstValueSizeToKeep (32).
		const n = 40
		scaleData := make([]float32, n)
		xData := make([]float32, n)
		wantGrad := make([]float32, n)
		for i := range n {
			scaleData[i] = float32(i+1) * 0.1
			xData[i] = float32(i-20) * 0.2
			wantGrad[i] = 2 * xData[i] * scaleData[i]
		}
		exec := MustNewExec(backend, func(x *Node) *Node {
			g := x.Graph()
			fn := NewFunction(g, "large_const_fn", func(g *Graph) []*Node {
				px := Parameter(g, "x", x.Shape())
				scale := Const(g, scaleData)
				return []*Node{Mul(Square(px), scale)}
			})
			loss := ReduceAllSum(fn.Call(x)[0])
			return autodiff.Gradient(loss, x)[0]
		})
		defer exec.Finalize()

		got := exec.MustCall1(xData)
		require.True(t, xslices.SlicesInDelta(wantGrad, got.Value(), 1e-4))
	})

	t.Run("IdentityAndStopGradient", func(t *testing.T) {
		exec := MustNewExec(backend, func(x, y *Node) (*Node, *Node) {
			g := x.Graph()
			fn := NewFunction(g, "id_and_stop", func(g *Graph) []*Node {
				px := Parameter(g, "x", x.Shape())
				py := Parameter(g, "y", y.Shape())
				return []*Node{px, Add(MulScalar(px, 3.0), StopGradient(Square(py)))}
			})
			outs := fn.Call(x, y)
			loss := Add(ReduceAllSum(outs[0]), ReduceAllSum(outs[1]))
			grads := autodiff.Gradient(loss, x, y)
			return grads[0], grads[1]
		})
		defer exec.Finalize()

		gotX, gotY := exec.MustCall2([]float32{2, 3}, []float32{4, 5})
		require.True(t, xslices.SlicesInDelta([]float32{4, 4}, gotX.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{0, 0}, gotY.Value(), 1e-5))
	})

	t.Run("NestedCalls", func(t *testing.T) {
		// inner(a, b) = a^2 * b
		// outer(x, w) = inner(inner(x, w), w) = (x^2 * w)^2 * w = x^4 * w^3
		// d/dx = 4 * x^3 * w^3, d/dw = 3 * x^4 * w^2
		exec := MustNewExec(backend, func(x, w *Node) (*Node, *Node) {
			g := x.Graph()
			inner := NewFunction(g, "inner", func(g *Graph) []*Node {
				a := Parameter(g, "a", x.Shape())
				b := Parameter(g, "b", w.Shape())
				return []*Node{Mul(Square(a), b)}
			})
			outer := NewFunction(g, "outer", func(g *Graph) []*Node {
				px := Parameter(g, "x", x.Shape())
				pw := Parameter(g, "w", w.Shape())
				t1 := inner.Call(px, pw)[0]
				return inner.Call(t1, pw)
			})
			loss := ReduceAllSum(outer.Call(x, w)[0])
			grads := autodiff.Gradient(loss, x, w)
			return grads[0], grads[1]
		})
		defer exec.Finalize()

		xVal := []float32{1.5, -2.0}
		wVal := []float32{2.0, 0.5}
		wantX := []float32{4 * 3.375 * 8, 4 * (-8) * 0.125}
		wantW := []float32{3 * 5.0625 * 4, 3 * 16 * 0.25}
		gotX, gotW := exec.MustCall2(xVal, wVal)
		require.True(t, xslices.SlicesInDelta(wantX, gotX.Value(), 1e-4))
		require.True(t, xslices.SlicesInDelta(wantW, gotW.Value(), 1e-4))
	})

	t.Run("SecondOrderGradient", func(t *testing.T) {
		// f(x) = x^3 -> f'(x) = 3*x^2 -> f''(x) = 6*x
		exec := MustNewExec(backend, func(x *Node) (*Node, *Node) {
			g := x.Graph()
			cube := NewFunction(g, "cube", func(g *Graph) []*Node {
				px := Parameter(g, "x", x.Shape())
				return []*Node{Mul(Mul(px, px), px)}
			})
			y := cube.Call(x)[0]
			d1 := autodiff.Gradient(ReduceAllSum(y), x)[0]
			d2 := autodiff.Gradient(ReduceAllSum(d1), x)[0]
			return d1, d2
		})
		defer exec.Finalize()

		xVal := []float32{-2.0, 0.5, 3.0}
		gotD1, gotD2 := exec.MustCall2(xVal)
		require.True(t, xslices.SlicesInDelta([]float32{12.0, 0.75, 27.0}, gotD1.Value(), 1e-4))
		require.True(t, xslices.SlicesInDelta([]float32{-12.0, 3.0, 18.0}, gotD2.Value(), 1e-4))
	})

	t.Run("DynamicShapes", func(t *testing.T) {
		if !backend.Capabilities().HasDynamicShapes() {
			t.Skipf("backend %q does not support dynamic shapes", backend.Name())
		}
		exec := MustNewExec(backend, func(x, w *Node) (*Node, *Node) {
			g := x.Graph()
			fn := NewFunction(g, "dyn_fn", func(g *Graph) []*Node {
				px := Parameter(g, "x", x.Shape())
				pw := Parameter(g, "w", w.Shape())
				return []*Node{Mul(Square(px), pw)}
			})
			loss := ReduceAllSum(fn.Call(x, w)[0])
			grads := autodiff.Gradient(loss, x, w)
			return grads[0], grads[1]
		}).WithDynamicAxes([]string{"batch", ""}, []string{"", ""})
		defer exec.Finalize()

		w := [][]float32{{2, 3, -1}}
		for _, batch := range []int{2, 5} {
			xData := make([]float32, batch*3)
			wantX := make([][]float32, batch)
			wantW := []float32{0, 0, 0}
			for b := range batch {
				wantX[b] = make([]float32, 3)
				for f := range 3 {
					v := float32(b*3+f-3) * 0.25
					xData[b*3+f] = v
					wantX[b][f] = 2 * v * w[0][f]
					wantW[f] += v * v
				}
			}
			xT := tensors.FromFlatDataAndDimensions(xData, batch, 3)
			gotX, gotW := exec.MustCall2(xT, w)
			require.Equal(t, []int{batch, 3}, gotX.Shape().Dimensions)
			require.True(t, xslices.SlicesInDelta(wantX, gotX.Value(), 1e-4))
			require.True(t, xslices.SlicesInDelta([][]float32{wantW}, gotW.Value(), 1e-4))
		}
	})
}

func TestIfGradient(t *testing.T) {
	backend := graphtest.BuildTestBackend()
	skipIfNoIf(t, backend)

	t.Run("SharedAndDisjointCaptures", func(t *testing.T) {
		// trueBranch:  x^2 * w1      -> d/dx = 2*x*w1, d/dw1 = x^2, d/dw2 = 0
		// falseBranch: 3*x + w2^2    -> d/dx = 3,      d/dw1 = 0,   d/dw2 = 2*w2
		exec := MustNewExec(backend, func(pred, x, w1, w2 *Node) (*Node, *Node, *Node) {
			g := x.Graph()
			trueBranch := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Mul(Square(x), w1)}
			})
			falseBranch := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Add(MulScalar(x, 3.0), Square(w2))}
			})
			y := If(pred, trueBranch, falseBranch)[0]
			loss := ReduceAllSum(y)
			grads := autodiff.Gradient(loss, x, w1, w2)
			return grads[0], grads[1], grads[2]
		})
		defer exec.Finalize()

		xVal := []float32{2.0, -3.0}
		w1Val := []float32{0.5, 4.0}
		w2Val := []float32{-1.5, 2.5}

		gx, gw1, gw2 := exec.MustCall3(true, xVal, w1Val, w2Val)
		require.True(t, xslices.SlicesInDelta([]float32{2.0, -24.0}, gx.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{4.0, 9.0}, gw1.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{0.0, 0.0}, gw2.Value(), 1e-5))

		gx, gw1, gw2 = exec.MustCall3(false, xVal, w1Val, w2Val)
		require.True(t, xslices.SlicesInDelta([]float32{3.0, 3.0}, gx.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{0.0, 0.0}, gw1.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{-3.0, 5.0}, gw2.Value(), 1e-5))
	})

	t.Run("MultiOutputWithUnusedIntOutput", func(t *testing.T) {
		exec := MustNewExec(backend, func(pred, x, y *Node) (*Node, *Node) {
			g := x.Graph()
			trueBranch := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Mul(x, y), ArgMax(x, 0)}
			})
			falseBranch := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Add(Square(x), MulScalar(y, 2.0)), ArgMin(x, 0)}
			})
			outs := If(pred, trueBranch, falseBranch)
			loss := ReduceAllSum(outs[0])
			grads := autodiff.Gradient(loss, x, y)
			return grads[0], grads[1]
		})
		defer exec.Finalize()

		xVal := []float32{1.5, -2.0}
		yVal := []float32{3.0, 4.0}

		gx, gy := exec.MustCall2(true, xVal, yVal)
		require.True(t, xslices.SlicesInDelta([]float32{3.0, 4.0}, gx.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{1.5, -2.0}, gy.Value(), 1e-5))

		gx, gy = exec.MustCall2(false, xVal, yVal)
		require.True(t, xslices.SlicesInDelta([]float32{3.0, -4.0}, gx.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{2.0, 2.0}, gy.Value(), 1e-5))
	})

	t.Run("PassthroughAndConstantBranch", func(t *testing.T) {
		// trueBranch returns captured x directly without any ops; falseBranch returns a constant.
		exec := MustNewExec(backend, func(pred, x *Node) *Node {
			g := x.Graph()
			trueBranch := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{x}
			})
			falseBranch := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Const(g, []float32{5.0, 6.0})}
			})
			y := If(pred, trueBranch, falseBranch)[0]
			return autodiff.Gradient(ReduceAllSum(y), x)[0]
		})
		defer exec.Finalize()

		gotTrue := exec.MustCall1(true, []float32{1.0, 2.0})
		require.True(t, xslices.SlicesInDelta([]float32{1.0, 1.0}, gotTrue.Value(), 1e-5))

		gotFalse := exec.MustCall1(false, []float32{1.0, 2.0})
		require.True(t, xslices.SlicesInDelta([]float32{0.0, 0.0}, gotFalse.Value(), 1e-5))
	})

	t.Run("StopGradientInsideBranch", func(t *testing.T) {
		exec := MustNewExec(backend, func(pred, x, y *Node) (*Node, *Node) {
			g := x.Graph()
			trueBranch := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Add(Square(x), StopGradient(Square(y)))}
			})
			falseBranch := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Add(StopGradient(x), Square(y))}
			})
			out := If(pred, trueBranch, falseBranch)[0]
			grads := autodiff.Gradient(ReduceAllSum(out), x, y)
			return grads[0], grads[1]
		})
		defer exec.Finalize()

		gx, gy := exec.MustCall2(true, []float32{3.0, -2.0}, []float32{5.0, 1.0})
		require.True(t, xslices.SlicesInDelta([]float32{6.0, -4.0}, gx.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{0.0, 0.0}, gy.Value(), 1e-5))

		gx, gy = exec.MustCall2(false, []float32{3.0, -2.0}, []float32{5.0, 1.0})
		require.True(t, xslices.SlicesInDelta([]float32{0.0, 0.0}, gx.Value(), 1e-5))
		require.True(t, xslices.SlicesInDelta([]float32{10.0, 2.0}, gy.Value(), 1e-5))
	})

	t.Run("NestedIf", func(t *testing.T) {
		exec := MustNewExec(backend, func(p1, p2, x, y *Node) (*Node, *Node) {
			g := x.Graph()
			outerTrue := NewClosure(g, func(g *Graph) []*Node {
				innerTrue := NewClosure(g, func(g *Graph) []*Node {
					return []*Node{Mul(x, y)}
				})
				innerFalse := NewClosure(g, func(g *Graph) []*Node {
					return []*Node{Square(x)}
				})
				return If(p2, innerTrue, innerFalse)
			})
			outerFalse := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{MulScalar(Square(y), 3.0)}
			})
			out := If(p1, outerTrue, outerFalse)[0]
			grads := autodiff.Gradient(ReduceAllSum(out), x, y)
			return grads[0], grads[1]
		})
		defer exec.Finalize()

		xVal := []float32{2.0, -1.5}
		yVal := []float32{3.0, 4.0}
		cases := []struct {
			p1, p2 bool
			wantX  []float32
			wantY  []float32
		}{
			{true, true, []float32{3.0, 4.0}, []float32{2.0, -1.5}},
			{true, false, []float32{4.0, -3.0}, []float32{0.0, 0.0}},
			{false, true, []float32{0.0, 0.0}, []float32{18.0, 24.0}},
			{false, false, []float32{0.0, 0.0}, []float32{18.0, 24.0}},
		}
		for _, tc := range cases {
			t.Run(fmt.Sprintf("p1=%v_p2=%v", tc.p1, tc.p2), func(t *testing.T) {
				gx, gy := exec.MustCall2(tc.p1, tc.p2, xVal, yVal)
				require.True(t, xslices.SlicesInDelta(tc.wantX, gx.Value(), 1e-5))
				require.True(t, xslices.SlicesInDelta(tc.wantY, gy.Value(), 1e-5))
			})
		}
	})

	t.Run("IfInsideCallAndCallInsideIf", func(t *testing.T) {
		skipIfNoCall(t, backend)

		// Helper function: sq(v) = v^2
		// Function containing If: condFn(pred, x) = If(pred, sq(x) * 2, x * 5)
		// Outer If calling condFn: If(outerPred, condFn(innerPred, x), x^3)
		exec := MustNewExec(backend, func(outerPred, innerPred, x *Node) *Node {
			g := x.Graph()
			sqFn := NewFunction(g, "sq", func(g *Graph) []*Node {
				pv := Parameter(g, "v", x.Shape())
				return []*Node{Square(pv)}
			})
			condFn := NewFunction(g, "cond_fn", func(g *Graph) []*Node {
				pp := Parameter(g, "pred", shapes.Make(dtypes.Bool))
				px := Parameter(g, "x", x.Shape())
				tb := NewClosure(g, func(g *Graph) []*Node {
					return []*Node{MulScalar(sqFn.Call(px)[0], 2.0)}
				})
				fb := NewClosure(g, func(g *Graph) []*Node {
					return []*Node{MulScalar(px, 5.0)}
				})
				return If(pp, tb, fb)
			})
			outerTrue := NewClosure(g, func(g *Graph) []*Node {
				return condFn.Call(innerPred, x)
			})
			outerFalse := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Mul(Square(x), x)}
			})
			out := If(outerPred, outerTrue, outerFalse)[0]
			return autodiff.Gradient(ReduceAllSum(out), x)[0]
		})
		defer exec.Finalize()

		xVal := []float32{2.0, -3.0}
		// outer=true, inner=true: 2*x^2 -> 4*x = [8, -12]
		require.True(t, xslices.SlicesInDelta([]float32{8.0, -12.0}, exec.MustCall1(true, true, xVal).Value(), 1e-4))
		// outer=true, inner=false: 5*x -> 5 = [5, 5]
		require.True(t, xslices.SlicesInDelta([]float32{5.0, 5.0}, exec.MustCall1(true, false, xVal).Value(), 1e-4))
		// outer=false: x^3 -> 3*x^2 = [12, 27]
		require.True(t, xslices.SlicesInDelta([]float32{12.0, 27.0}, exec.MustCall1(false, true, xVal).Value(), 1e-4))
	})

	t.Run("SecondOrderGradient", func(t *testing.T) {
		// trueBranch:  x^3    -> d1 = 3*x^2, d2 = 6*x
		// falseBranch: 2*x^2  -> d1 = 4*x,   d2 = 4
		exec := MustNewExec(backend, func(pred, x *Node) (*Node, *Node) {
			g := x.Graph()
			tb := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Mul(Square(x), x)}
			})
			fb := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{MulScalar(Square(x), 2.0)}
			})
			y := If(pred, tb, fb)[0]
			d1 := autodiff.Gradient(ReduceAllSum(y), x)[0]
			d2 := autodiff.Gradient(ReduceAllSum(d1), x)[0]
			return d1, d2
		})
		defer exec.Finalize()

		xVal := []float32{-2.0, 3.0}
		d1, d2 := exec.MustCall2(true, xVal)
		require.True(t, xslices.SlicesInDelta([]float32{12.0, 27.0}, d1.Value(), 1e-4))
		require.True(t, xslices.SlicesInDelta([]float32{-12.0, 18.0}, d2.Value(), 1e-4))

		d1, d2 = exec.MustCall2(false, xVal)
		require.True(t, xslices.SlicesInDelta([]float32{-8.0, 12.0}, d1.Value(), 1e-4))
		require.True(t, xslices.SlicesInDelta([]float32{4.0, 4.0}, d2.Value(), 1e-4))
	})

	t.Run("DynamicShapes", func(t *testing.T) {
		if !backend.Capabilities().HasDynamicShapes() {
			t.Skipf("backend %q does not support dynamic shapes", backend.Name())
		}
		exec := MustNewExec(backend, func(pred, x *Node) *Node {
			g := x.Graph()
			tb := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Square(x)}
			})
			fb := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{MulScalar(x, 3.0)}
			})
			out := If(pred, tb, fb)[0]
			return autodiff.Gradient(ReduceAllSum(out), x)[0]
		}).WithDynamicAxes([]string{}, []string{"batch", ""})
		defer exec.Finalize()

		for _, batch := range []int{2, 4} {
			xData := make([]float32, batch*3)
			wantTrue := make([][]float32, batch)
			wantFalse := make([][]float32, batch)
			for b := range batch {
				wantTrue[b] = make([]float32, 3)
				wantFalse[b] = make([]float32, 3)
				for f := range 3 {
					idx := b*3 + f
					xData[idx] = float32(idx-4) * 0.5
					wantTrue[b][f] = 2 * xData[idx]
					wantFalse[b][f] = 3.0
				}
			}
			xT := tensors.FromFlatDataAndDimensions(xData, batch, 3)
			gotTrue := exec.MustCall1(true, xT)
			require.Equal(t, []int{batch, 3}, gotTrue.Shape().Dimensions)
			require.True(t, xslices.SlicesInDelta(wantTrue, gotTrue.Value(), 1e-5))

			gotFalse := exec.MustCall1(false, xT)
			require.Equal(t, []int{batch, 3}, gotFalse.Shape().Dimensions)
			require.True(t, xslices.SlicesInDelta(wantFalse, gotFalse.Value(), 1e-5))
		}
	})

	t.Run("CheckpointedCallAndIf", func(t *testing.T) {
		skipIfNoCall(t, backend)

		exec := MustNewExec(backend, func(pred, x *Node) *Node {
			g := x.Graph()
			fn := NewFunction(g, "ckpt_fn", func(g *Graph) []*Node {
				pv := Parameter(g, "v", x.Shape())
				return []*Node{Square(pv)}
			})
			h := x.Checkpoint()
			h = fn.Call(h)[0]
			tb := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{MulScalar(h, 2.0)}
			})
			fb := NewClosure(g, func(g *Graph) []*Node {
				return []*Node{Add(h, x)}
			})
			out := If(pred, tb, fb)[0]
			return autodiff.Gradient(ReduceAllSum(out), x)[0]
		})
		defer exec.Finalize()

		xVal := []float32{2.0, -3.0}
		// true: 2 * x^2 -> 4 * x = [8, -12]
		require.True(t, xslices.SlicesInDelta([]float32{8.0, -12.0}, exec.MustCall1(true, xVal).Value(), 1e-4))
		// false: x^2 + x -> 2 * x + 1 = [5, -5]
		require.True(t, xslices.SlicesInDelta([]float32{5.0, -5.0}, exec.MustCall1(false, xVal).Value(), 1e-4))
	})
}

// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package nn_test

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/core/autodiff"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/nn"
	"github.com/gomlx/gomlx/support/testutil"
)

func makeRoPEInputTensors(xDims, cosDims []int) (xT, cosT, sinT, wT *tensors.Tensor) {
	xShape := shapes.Make(dtypes.Float32, xDims...)
	cosShape := shapes.Make(dtypes.Float32, cosDims...)
	xData := make([]float32, xShape.Size())
	wData := make([]float32, xShape.Size())
	for i := range xData {
		xData[i] = float32((i%13)-6) * 0.25
		wData[i] = float32(((i*7)%11)-5) * 0.3
	}
	cosData := make([]float32, cosShape.Size())
	sinData := make([]float32, cosShape.Size())
	for i := range cosData {
		ang := float64(i+1) * 0.19
		cosData[i] = float32(math.Cos(ang))
		sinData[i] = float32(math.Sin(ang))
	}
	return tensors.FromFlatDataAndDimensions(xData, xDims...),
		tensors.FromFlatDataAndDimensions(cosData, cosDims...),
		tensors.FromFlatDataAndDimensions(sinData, cosDims...),
		tensors.FromFlatDataAndDimensions(wData, xDims...)
}

func TestRoPEForwardAndVJP(t *testing.T) {
	cases := []struct {
		name    string
		xDims   []int
		cosDims []int
		cfg     nn.RoPEConfig
	}{
		{"SplitHalf_BSHD", []int{2, 4, 3, 8}, []int{4, 4}, nn.RoPEConfig{SeqAxis: 1}},
		{"SplitHalf_BHSD_NegAxis", []int{2, 3, 4, 8}, []int{4, 4}, nn.RoPEConfig{SeqAxis: -2}},
		{"Interleaved_BSHD", []int{2, 4, 3, 8}, []int{4, 4}, nn.RoPEConfig{SeqAxis: 1, Interleaved: true}},
		{"BatchedCosSin", []int{2, 4, 3, 8}, []int{2, 4, 4}, nn.RoPEConfig{SeqAxis: 1}},
		{"FullRankBroadcastCosSin", []int{2, 4, 3, 8}, []int{1, 4, 1, 4}, nn.RoPEConfig{SeqAxis: 1}},
		{"PartialRoPE_DimStart_SplitHalf", []int{2, 4, 2, 12}, []int{4, 3}, nn.RoPEConfig{SeqAxis: 1, DimStart: 2}},
		{"PartialRoPE_DimStart_Interleaved", []int{2, 4, 2, 12}, []int{4, 3}, nn.RoPEConfig{SeqAxis: 1, DimStart: 2, Interleaved: true}},
		{"Inverse_SplitHalf", []int{2, 4, 3, 8}, []int{4, 4}, nn.RoPEConfig{SeqAxis: 1, Inverse: true}},
		{"Inverse_Interleaved_Partial", []int{2, 4, 2, 12}, []int{4, 3}, nn.RoPEConfig{SeqAxis: 1, DimStart: 2, Interleaved: true, Inverse: true}},
	}

	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				xT, cosT, sinT, wT := makeRoPEInputTensors(tc.xDims, tc.cosDims)

				// Run with default (fused if supported).
				fusedExec := MustNewExec(backend, func(x, cos, sin, w *Node) []*Node {
					y := nn.RoPE(x, cos, sin, tc.cfg)
					loss := ReduceAllSum(Mul(y, w))
					grads := autodiff.Gradient(loss, x, cos, sin)
					return append([]*Node{y}, grads...)
				})
				fusedOuts := fusedExec.MustExec(xT, cosT, sinT, wT)

				// Run with GOMLX_FUSION=0 (decomposed reference).
				t.Setenv("GOMLX_FUSION", "0")
				decompExec := MustNewExec(backend, func(x, cos, sin, w *Node) []*Node {
					y := nn.RoPE(x, cos, sin, tc.cfg)
					loss := ReduceAllSum(Mul(y, w))
					grads := autodiff.Gradient(loss, x, cos, sin)
					return append([]*Node{y}, grads...)
				})
				decompOuts := decompExec.MustExec(xT, cosT, sinT, wT)

				names := []string{"y", "dx", "dCos", "dSin"}
				for i, name := range names {
					if !fusedOuts[i].InDelta(decompOuts[i], 1e-4) {
						t.Errorf("%s mismatch:\nfused=%v\ndecomposed=%v", name, fusedOuts[i], decompOuts[i])
					}
				}
			})
		}

		// Also test BFloat16 x with Float32 cos/sin tables (forward + VJP).
		t.Run("BFloat16_Float32Tables", func(t *testing.T) {
			if !backend.Capabilities().DTypes[dtypes.BFloat16] {
				t.Skipf("Backend %q does not support BFloat16", backend.Name())
			}
			xDims, cosDims := []int{2, 4, 2, 16}, []int{4, 8}
			cfg := nn.RoPEConfig{SeqAxis: 1}
			xT, cosT, sinT, wT := makeRoPEInputTensors(xDims, cosDims)

			fusedExec := MustNewExec(backend, func(xF32, cos, sin, wF32 *Node) []*Node {
				x := ConvertDType(xF32, dtypes.BFloat16)
				y := nn.RoPE(x, cos, sin, cfg)
				loss := ReduceAllSum(Mul(ConvertDType(y, dtypes.Float32), wF32))
				grads := autodiff.Gradient(loss, x, cos, sin)
				return []*Node{ConvertDType(y, dtypes.Float32), ConvertDType(grads[0], dtypes.Float32), grads[1], grads[2]}
			})
			fusedOuts := fusedExec.MustExec(xT, cosT, sinT, wT)

			t.Setenv("GOMLX_FUSION", "0")
			decompExec := MustNewExec(backend, func(xF32, cos, sin, wF32 *Node) []*Node {
				x := ConvertDType(xF32, dtypes.BFloat16)
				y := nn.RoPE(x, cos, sin, cfg)
				loss := ReduceAllSum(Mul(ConvertDType(y, dtypes.Float32), wF32))
				grads := autodiff.Gradient(loss, x, cos, sin)
				return []*Node{ConvertDType(y, dtypes.Float32), ConvertDType(grads[0], dtypes.Float32), grads[1], grads[2]}
			})
			decompOuts := decompExec.MustExec(xT, cosT, sinT, wT)

			names := []string{"y", "dx", "dCos", "dSin"}
			for i, name := range names {
				// Slightly looser tolerance because fused keeps cos/sin in FP32 while decomposed rounds them to BF16.
				if !fusedOuts[i].InDelta(decompOuts[i], 5e-2) {
					t.Errorf("%s mismatch:\nfused=%v\ndecomposed=%v", name, fusedOuts[i], decompOuts[i])
				}
			}
		})
	})
}

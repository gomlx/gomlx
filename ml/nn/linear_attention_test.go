// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package nn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/autodiff"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestInvertUnitLowerTriangular(t *testing.T) {
	backend := testutil.BuildTestBackend()
	rng := rand.New(rand.NewPCG(42, 7))
	tol := 1e-5
	if strings.Contains(strings.ToLower(backend.Description()), "cuda") {
		tol = 5e-4 // CUDA Tensor Cores use TF32 for Float32 matmuls
	}

	for _, c := range []int{2, 4, 8, 16, 32, 64} {
		t.Run(fmt.Sprintf("C=%d", c), func(t *testing.T) {
			lData := make([]float32, 2*c*c)
			for batch := range 2 {
				for i := range c {
					for j := range i {
						lData[batch*c*c+i*c+j] = float32((rng.Float64()*2-1)*0.15) * float32(math.Exp(-0.05*float64(i-j)))
					}
				}
			}
			lTensor := tensors.FromFlatDataAndDimensions(lData, 2, c, c)
			defer lTensor.FinalizeAll()

			exec, err := NewExec(backend, func(L *Node) *Node {
				inv := invertUnitLowerTriangular(L)
				eye := makeIdentityMatrix(L.Graph(), c, 3, dtypes.Float32)
				m := Add(L, BroadcastLike(eye, L))
				return DotGeneral(m, []int{2}, []int{0}, inv, []int{1}, []int{0})
			})
			require.NoError(t, err)
			defer exec.Finalize()

			res, err := exec.Call(lTensor)
			require.NoError(t, err)
			defer res[0].FinalizeAll()

			var prod []float32
			res[0].MustConstFlatData(func(flat any) { prod = flat.([]float32) })
			maxErr := 0.0
			for batch := range 2 {
				for i := range c {
					for j := range c {
						want := 0.0
						if i == j {
							want = 1.0
						}
						if diff := math.Abs(float64(prod[batch*c*c+i*c+j]) - want); diff > maxErr {
							maxErr = diff
						}
					}
				}
			}
			assert.Less(t, maxErr, tol, "C=%d max |(I+L)@inv - I|", c)
		})
	}
}

func TestLinearAttention(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		t.Run("GatedDeltaNet_BSHD_And_BHSD_Parity", func(t *testing.T) {
			const (
				B  = 1
				S  = 6
				Hk = 2
				Hv = 4
				Dk = 8
				Dv = 6
			)
			rng := rand.New(rand.NewPCG(7, 13))
			randSlice := func(n int, scale float64) []float32 {
				s := make([]float32, n)
				for i := range s {
					s[i] = float32((rng.Float64()*2 - 1) * scale)
				}
				return s
			}
			qData := randSlice(B*S*Hk*Dk, 0.5)
			kData := randSlice(B*S*Hk*Dk, 0.5)
			vData := randSlice(B*S*Hv*Dv, 0.5)
			gData := make([]float32, B*S*Hv)
			betaData := make([]float32, B*S*Hv)
			for i := range gData {
				gData[i] = -float32(rng.Float64() * 0.4)
				betaData[i] = float32(0.1 + rng.Float64()*0.8)
			}

			qT := tensors.FromFlatDataAndDimensions(qData, B, S, Hk, Dk)
			kT := tensors.FromFlatDataAndDimensions(kData, B, S, Hk, Dk)
			vT := tensors.FromFlatDataAndDimensions(vData, B, S, Hv, Dv)
			gT := tensors.FromFlatDataAndDimensions(gData, B, S, Hv)
			bT := tensors.FromFlatDataAndDimensions(betaData, B, S, Hv)
			defer func() {
				qT.FinalizeAll()
				kT.FinalizeAll()
				vT.FinalizeAll()
				gT.FinalizeAll()
				bT.FinalizeAll()
			}()

			// Compare BSHD fused/auto vs BHSD fused/auto vs explicit decomposed reference.
			execBSHD := MustNewExec(backend, func(q, k, v, gDecay, beta *Node) (*Node, *Node) {
				return LinearAttention(q, k, v, compute.AttentionAxesLayoutBSHD, &LinearAttentionConfig{
					LogDecay:         gDecay,
					Beta:             beta,
					UseQKL2Norm:      true,
					TiledKVHeads:     true,
					ReturnFinalState: true,
				})
			})
			defer execBSHD.Finalize()

			execBHSD := MustNewExec(backend, func(q, k, v, gDecay, beta *Node) (*Node, *Node) {
				qH := TransposeAllDims(q, 0, 2, 1, 3)
				kH := TransposeAllDims(k, 0, 2, 1, 3)
				vH := TransposeAllDims(v, 0, 2, 1, 3)
				gH := TransposeAllDims(gDecay, 0, 2, 1)
				bH := TransposeAllDims(beta, 0, 2, 1)
				outH, st := LinearAttention(qH, kH, vH, compute.AttentionAxesLayoutBHSD, &LinearAttentionConfig{
					LogDecay:         gH,
					Beta:             bH,
					UseQKL2Norm:      true,
					TiledKVHeads:     true,
					ReturnFinalState: true,
				})
				return TransposeAllDims(outH, 0, 2, 1, 3), st
			})
			defer execBHSD.Finalize()

			execDecomp := MustNewExec(backend, func(q, k, v, gDecay, beta *Node) (*Node, *Node) {
				return linearAttentionDecomposed(q, k, v, compute.AttentionAxesLayoutBSHD, LinearAttentionConfig{
					LogDecay:         gDecay,
					Beta:             beta,
					UseQKL2Norm:      true,
					TiledKVHeads:     true,
					ReturnFinalState: true,
					UnrollChunks:     true,
				})
			})
			defer execDecomp.Finalize()

			outBSHD, stBSHD := execBSHD.MustExec2(qT, kT, vT, gT, bT)
			outBHSD, stBHSD := execBHSD.MustExec2(qT, kT, vT, gT, bT)
			outRef, stRef := execDecomp.MustExec2(qT, kT, vT, gT, bT)
			defer func() {
				outBSHD.FinalizeAll()
				stBSHD.FinalizeAll()
				outBHSD.FinalizeAll()
				stBHSD.FinalizeAll()
				outRef.FinalizeAll()
				stRef.FinalizeAll()
			}()

			require.True(t, outBSHD.Shape().Equal(shapes.Make(dtypes.Float32, B, S, Hv, Dv)))
			require.True(t, stBSHD.Shape().Equal(shapes.Make(dtypes.Float32, B, Hv, Dk, Dv)))

			var o1, o2, oRef, s1, s2, sRef []float32
			outBSHD.MustConstFlatData(func(flat any) { o1 = flat.([]float32) })
			outBHSD.MustConstFlatData(func(flat any) { o2 = flat.([]float32) })
			outRef.MustConstFlatData(func(flat any) { oRef = flat.([]float32) })
			stBSHD.MustConstFlatData(func(flat any) { s1 = flat.([]float32) })
			stBHSD.MustConstFlatData(func(flat any) { s2 = flat.([]float32) })
			stRef.MustConstFlatData(func(flat any) { sRef = flat.([]float32) })

			for i := range oRef {
				assert.InDelta(t, oRef[i], o1[i], 1e-3, "BSHD out[%d]", i)
				assert.InDelta(t, oRef[i], o2[i], 1e-3, "BHSD out[%d]", i)
			}
			for i := range sRef {
				assert.InDelta(t, sRef[i], s1[i], 1e-3, "BSHD state[%d]", i)
				assert.InDelta(t, sRef[i], s2[i], 1e-3, "BHSD state[%d]", i)
			}
		})

		t.Run("NoFinalStateAndAutodiff", func(t *testing.T) {
			exec := MustNewExec(backend, func(q, k, v *Node) (*Node, *Node) {
				out, st := LinearAttention(q, k, v, compute.AttentionAxesLayoutBSHD, &LinearAttentionConfig{
					UnrollChunks:     true,
					ReturnFinalState: false,
				})
				require.Nil(t, st)
				loss := ReduceAllSum(Square(out))
				grads := autodiff.Gradient(loss, q)
				return out, grads[0]
			})
			defer exec.Finalize()

			q := [][][][]float32{{{{1, 0}}, {{0, 1}}}}
			k := [][][][]float32{{{{1, 0}}, {{0, 1}}}}
			v := [][][][]float32{{{{2, 3}}, {{4, 5}}}}
			out, dq := exec.MustExec2(q, k, v)
			defer out.FinalizeAll()
			defer dq.FinalizeAll()

			require.True(t, out.Shape().Equal(shapes.Make(dtypes.Float32, 1, 2, 1, 2)))
			require.True(t, dq.Shape().Equal(shapes.Make(dtypes.Float32, 1, 2, 1, 2)))
		})

		t.Run("ValidationPanics", func(t *testing.T) {
			g := NewGraph(backend, "linear_attention_validation")
			q := Parameter(g, "q", shapes.Make(dtypes.Float32, 1, 2, 2, 4))
			k := Parameter(g, "k", shapes.Make(dtypes.Float32, 1, 2, 2, 4))
			vBadHeads := Parameter(g, "v_bad", shapes.Make(dtypes.Float32, 1, 2, 3, 4))
			vGood := Parameter(g, "v_good", shapes.Make(dtypes.Float32, 1, 2, 2, 4))
			badBeta := Parameter(g, "beta_bad", shapes.Make(dtypes.Float32, 1, 2))

			require.Panics(t, func() {
				LinearAttention(q, k, vBadHeads, compute.AttentionAxesLayoutBSHD)
			})
			require.Panics(t, func() {
				LinearAttention(q, k, vGood, compute.AttentionAxesLayoutBSHD, &LinearAttentionConfig{}, &LinearAttentionConfig{})
			})
			require.Panics(t, func() {
				LinearAttention(q, k, vGood, compute.AttentionAxesLayoutBSHD, &LinearAttentionConfig{Beta: badBeta})
			})
		})
	})
}

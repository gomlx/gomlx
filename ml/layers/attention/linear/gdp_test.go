// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package linear_test

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention/linear"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRMSNormGatedGroup(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		const (
			batch     = 2
			seq       = 3
			numGroups = 2
			groupSize = 4
			dim       = numGroups * groupSize
			eps       = 1e-5
		)
		xData := make([]float32, batch*seq*dim)
		zData := make([]float32, batch*seq*dim)
		wData := make([]float32, dim)
		for i := range xData {
			xData[i] = float32(math.Sin(float64(i)*0.37+0.1)) * 1.5
			zData[i] = float32(math.Cos(float64(i)*0.29-0.4)) * 1.2
		}
		for i := range wData {
			wData[i] = 0.7 + 0.1*float32(i)
		}

		expected := make([]float32, len(xData))
		for row := range batch * seq {
			for grp := range numGroups {
				var sumSq float64
				gated := make([]float64, groupSize)
				for c := range groupSize {
					idx := row*dim + grp*groupSize + c
					z := float64(zData[idx])
					siluZ := z / (1.0 + math.Exp(-z))
					y := float64(xData[idx]) * siluZ
					gated[c] = y
					sumSq += y * y
				}
				invRMS := 1.0 / math.Sqrt(sumSq/float64(groupSize)+eps)
				for c := range groupSize {
					idx := row*dim + grp*groupSize + c
					expected[idx] = float32(gated[c] * invRMS * float64(wData[grp*groupSize+c]))
				}
			}
		}

		exec := MustNewExec(backend, func(x, z, w *Node) *Node {
			return linear.RMSNormGatedGroup(x, z, w, numGroups, eps)
		})
		res := exec.MustExec(
			tensors.FromFlatDataAndDimensions(xData, batch, seq, dim),
			tensors.FromFlatDataAndDimensions(zData, batch, seq, dim),
			tensors.FromFlatDataAndDimensions(wData, dim),
		)[0]
		defer res.FinalizeAll()
		got := tensors.MustCopyFlatData[float32](res)
		assert.InDeltaSlice(t, expected, got, 1e-4)
	})
}

func TestGatedDeltaProductPrefillDecodeParity(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		const (
			batch     = 2
			seqLen    = 7
			embedDim  = 16
			numKHeads = 2
			numVHeads = 6
			headKDim  = 8
			headVDim  = 4
			convK     = 4
			eps       = 1e-5
		)

		for _, numHouseholder := range []int{1, 3} {
			t.Run("m="+string(rune('0'+numHouseholder)), func(t *testing.T) {
				store := model.NewStore()
				store.SetRNGStateFromSeed(42 + int64(numHouseholder))

				xData := make([]float32, batch*seqLen*embedDim)
				for i := range xData {
					xData[i] = float32(math.Sin(float64(i)*0.23+0.5)) * 0.4
				}
				xTensor := tensors.FromFlatDataAndDimensions(xData, batch, seqLen, embedDim)

				// Full-sequence forward pass.
				fullExec, err := model.NewExec(backend, store, func(scope *model.Scope, x *Node) (*Node, *Node, *Node) {
					return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
						WithNumKeyHeads(numKHeads).
						WithKeyHeadDim(headKDim).
						WithOutputDim(embedDim).
						WithShortConv(convK).
						WithNormEpsilon(eps).
						UseTransposedWeights(true).
						WithReturnState(true).
						DoneWithState()
				})
				require.NoError(t, err)
				fullOuts, err := fullExec.Exec(xTensor)
				require.NoError(t, err)
				fullOut := tensors.MustCopyFlatData[float32](fullOuts[0])
				fullConvState := tensors.MustCopyFlatData[float32](fullOuts[1])
				fullRecState := tensors.MustCopyFlatData[float32](fullOuts[2])
				for _, o := range fullOuts {
					o.FinalizeAll()
				}

				// Incremental prefill (first 4 tokens) + step-by-step decode (last 3 tokens).
				convDim := numHouseholder*(numVHeads*headVDim) + (numHouseholder+1)*(numKHeads*headKDim)
				convState := tensors.FromShape(shapes.Make(dtypes.Float32, batch, convK-1, convDim))
				recState := tensors.FromShape(shapes.Make(dtypes.Float32, batch, numVHeads, headKDim, headVDim))
				defer func() {
					convState.FinalizeAll()
					recState.FinalizeAll()
				}()

				stepExec, err := model.NewExec(backend, store, func(scope *model.Scope, x, cs, rs *Node) (*Node, *Node, *Node) {
					return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
						WithNumKeyHeads(numKHeads).
						WithKeyHeadDim(headKDim).
						WithOutputDim(embedDim).
						WithShortConv(convK).
						WithNormEpsilon(eps).
						UseTransposedWeights(true).
						WithState(cs, rs).
						DoneWithState()
				})
				require.NoError(t, err)

				// Run prefill on [0:4], then decode tokens 4, 5, 6 one at a time.
				chunks := [][2]int{{0, 4}, {4, 5}, {5, 6}, {6, 7}}
				assembled := make([]float32, len(fullOut))
				for _, ch := range chunks {
					start, end := ch[0], ch[1]
					chunkLen := end - start
					chunkData := make([]float32, batch*chunkLen*embedDim)
					for b := range batch {
						for s := range chunkLen {
							copy(
								chunkData[(b*chunkLen+s)*embedDim:(b*chunkLen+s+1)*embedDim],
								xData[(b*seqLen+start+s)*embedDim:(b*seqLen+start+s+1)*embedDim],
							)
						}
					}
					chunkTensor := tensors.FromFlatDataAndDimensions(chunkData, batch, chunkLen, embedDim)
					outs, err := stepExec.Exec(chunkTensor, convState, recState)
					require.NoError(t, err)
					chunkTensor.FinalizeAll()

					outFlat := tensors.MustCopyFlatData[float32](outs[0])
					for b := range batch {
						for s := range chunkLen {
							copy(
								assembled[(b*seqLen+start+s)*embedDim:(b*seqLen+start+s+1)*embedDim],
								outFlat[(b*chunkLen+s)*embedDim:(b*chunkLen+s+1)*embedDim],
							)
						}
					}
					outs[0].FinalizeAll()
					convState.FinalizeAll()
					recState.FinalizeAll()
					convState = outs[1]
					recState = outs[2]
				}

				gotConvState := tensors.MustCopyFlatData[float32](convState)
				gotRecState := tensors.MustCopyFlatData[float32](recState)

				assert.InDeltaSlice(t, fullOut, assembled, 5e-4, "GDP prefill+decode output mismatch for m=%d", numHouseholder)
				assert.InDeltaSlice(t, fullConvState, gotConvState, 1e-4, "GDP conv state mismatch for m=%d", numHouseholder)
				assert.InDeltaSlice(t, fullRecState, gotRecState, 5e-4, "GDP recurrent state mismatch for m=%d", numHouseholder)
			})
		}
	})
}

func TestGatedDeltaProductDynamicSeqLen(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		if backend.Capabilities().DynamicShapes == compute.DynamicShapesNone {
			t.Skip("backend does not support dynamic shapes")
		}
		const (
			batch          = 1
			embedDim       = 16
			numKHeads      = 2
			numVHeads      = 6
			headKDim       = 8
			headVDim       = 4
			numHouseholder = 3
		)
		store := model.NewStore()
		store.SetRNGStateFromSeed(99)

		dynExec, err := model.NewExec(backend, store, func(scope *model.Scope, x *Node) *Node {
			return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
				WithNumKeyHeads(numKHeads).
				WithKeyHeadDim(headKDim).
				WithOutputDim(embedDim).
				UseTransposedWeights(true).
				Done()
		})
		require.NoError(t, err)
		dynExec.WithDynamicAxes([]string{"", "seq_len", ""})

		staticExec, err := model.NewExec(backend, store, func(scope *model.Scope, x *Node) *Node {
			return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
				WithNumKeyHeads(numKHeads).
				WithKeyHeadDim(headKDim).
				WithOutputDim(embedDim).
				UseTransposedWeights(true).
				Done()
		})
		require.NoError(t, err)

		for _, seqLen := range []int{1, 5, 11} {
			xData := make([]float32, batch*seqLen*embedDim)
			for i := range xData {
				xData[i] = float32(math.Cos(float64(i)*0.17)) * 0.3
			}
			xT := tensors.FromFlatDataAndDimensions(xData, batch, seqLen, embedDim)
			dynOut := dynExec.MustExec(xT)[0]
			statOut := staticExec.MustExec(xT)[0]
			assert.InDeltaSlice(t, tensors.MustCopyFlatData[float32](statOut), tensors.MustCopyFlatData[float32](dynOut), 1e-4, "seqLen=%d", seqLen)
			dynOut.FinalizeAll()
			statOut.FinalizeAll()
			xT.FinalizeAll()
		}
	})
}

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

func TestGatedDeltaProductSpeculativeRollback(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		const (
			batch          = 1
			promptLen      = 4
			blockSize      = 4
			embedDim       = 16
			numKHeads      = 2
			numVHeads      = 6
			headKDim       = 8
			headVDim       = 4
			convK          = 4
			numHouseholder = 3
		)
		store := model.NewStore()
		store.SetRNGStateFromSeed(314)

		// Build a sequence: prompt [0..3], round1 [4..7] with bogus rejected tails, round2 [commit..commit+3].
		// We test EVERY possible commit length k in {1, 2, 3, 4} after round1!
		totalLen := promptLen + blockSize + blockSize
		trueSeq := make([]float32, totalLen*embedDim)
		for i := range trueSeq {
			trueSeq[i] = float32(math.Sin(float64(i)*0.31+0.2)) * 0.4
		}

		// Reference full-sequence executor.
		fullExec, err := model.NewExec(backend, store, func(scope *model.Scope, x *Node) *Node {
			return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
				WithNumKeyHeads(numKHeads).
				WithKeyHeadDim(headKDim).
				WithOutputDim(embedDim).
				WithShortConv(convK).
				UseTransposedWeights(true).
				Done()
		})
		require.NoError(t, err)

		// History-buffered prefill executor (commitIdx == nil).
		prefillExec, err := model.NewExec(backend, store, func(scope *model.Scope, x, cs, rs *Node) (*Node, *Node, *Node) {
			return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
				WithNumKeyHeads(numKHeads).
				WithKeyHeadDim(headKDim).
				WithOutputDim(embedDim).
				WithShortConv(convK).
				UseTransposedWeights(true).
				WithState(cs, rs).
				DoneWithState()
		})
		require.NoError(t, err)

		// History-buffered speculative verify executor (commitIdx != nil).
		verifyExec, err := model.NewExec(backend, store, func(scope *model.Scope, x, commitIdx, cs, rs *Node) (*Node, *Node, *Node) {
			return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
				WithNumKeyHeads(numKHeads).
				WithKeyHeadDim(headKDim).
				WithOutputDim(embedDim).
				WithShortConv(convK).
				UseTransposedWeights(true).
				WithState(cs, rs).
				WithStateCommitIdx(commitIdx).
				DoneWithState()
		})
		require.NoError(t, err)

		convDim := numHouseholder*(numVHeads*headVDim) + (numHouseholder+1)*(numKHeads*headKDim)

		for numCommitted := 1; numCommitted <= blockSize; numCommitted++ {
			// True sequence up to promptLen + numCommitted + blockSize:
			// [0..promptLen-1] + [promptLen..promptLen+numCommitted-1] + [nextBlock(4)]
			// Round 1 feeds true tokens for [0..numCommitted-1] and GARBAGE for [numCommitted..blockSize-1].
			// Round 2 commits numCommitted (commitIdx = numCommitted-1) and feeds the next block.
			round1Data := make([]float32, blockSize*embedDim)
			for s := range blockSize {
				for d := range embedDim {
					if s < numCommitted {
						round1Data[s*embedDim+d] = trueSeq[(promptLen+s)*embedDim+d]
					} else {
						// Rejected draft tokens with large distinct values!
						round1Data[s*embedDim+d] = float32(10.0 + float64(s) + 0.1*float64(d))
					}
				}
			}
			round2Start := promptLen + numCommitted
			round2Data := trueSeq[round2Start*embedDim : (round2Start+blockSize)*embedDim]

			// Ground truth: uncached full forward on trueSeq[0 : round2Start+blockSize].
			gtLen := round2Start + blockSize
			gtT := tensors.FromFlatDataAndDimensions(trueSeq[:gtLen*embedDim], 1, gtLen, embedDim)
			gtOutT := fullExec.MustExec(gtT)[0]
			gtOut := tensors.MustCopyFlatData[float32](gtOutT)
			gtOutT.FinalizeAll()
			gtT.FinalizeAll()

			// Run prefill with zero history buffers.
			cs := tensors.FromShape(shapes.Make(dtypes.Float32, batch, convK-1+blockSize-1, convDim))
			rs := tensors.FromShape(shapes.Make(dtypes.Float32, blockSize, batch, numVHeads, headKDim, headVDim))
			pT := tensors.FromFlatDataAndDimensions(trueSeq[:promptLen*embedDim], 1, promptLen, embedDim)
			pOuts := prefillExec.MustExec(pT, cs, rs)
			pT.FinalizeAll()
			cs.FinalizeAll()
			rs.FinalizeAll()
			pOuts[0].FinalizeAll()
			cs, rs = pOuts[1], pOuts[2]

			// Round 1: commitIdx = 0 (post-prefill state at slot 0).
			r1T := tensors.FromFlatDataAndDimensions(round1Data, 1, blockSize, embedDim)
			c0 := tensors.FromScalar(int32(0))
			r1Outs := verifyExec.MustExec(r1T, c0, cs, rs)
			r1T.FinalizeAll()
			c0.FinalizeAll()
			cs.FinalizeAll()
			rs.FinalizeAll()
			r1Out := tensors.MustCopyFlatData[float32](r1Outs[0])
			r1Outs[0].FinalizeAll()
			cs, rs = r1Outs[1], r1Outs[2]

			// Round 1's accepted prefix [0..numCommitted-1] must match ground truth!
			assert.InDeltaSlice(t,
				gtOut[promptLen*embedDim:(promptLen+numCommitted)*embedDim],
				r1Out[:numCommitted*embedDim],
				5e-4, "round1 mismatch for numCommitted=%d", numCommitted)

			// Round 2: commitIdx = numCommitted - 1 (rolls back rejected draft tokens!).
			r2T := tensors.FromFlatDataAndDimensions(round2Data, 1, blockSize, embedDim)
			c1 := tensors.FromScalar(int32(numCommitted - 1))
			r2Outs := verifyExec.MustExec(r2T, c1, cs, rs)
			r2T.FinalizeAll()
			c1.FinalizeAll()
			cs.FinalizeAll()
			rs.FinalizeAll()
			r2Out := tensors.MustCopyFlatData[float32](r2Outs[0])
			r2Outs[0].FinalizeAll()
			r2Outs[1].FinalizeAll()
			r2Outs[2].FinalizeAll()

			// Round 2 outputs must match ground truth bit-for-bit (up to FP rounding),
			// proving rejected garbage tokens had ZERO effect after rollback!
			assert.InDeltaSlice(t,
				gtOut[round2Start*embedDim:(round2Start+blockSize)*embedDim],
				r2Out,
				5e-4, "round2 post-rollback mismatch for numCommitted=%d", numCommitted)
		}
	})
}

func TestGatedDeltaProductBucketedSpeculativeRollback(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		const (
			batch          = 1
			promptLen      = 4
			historySlots   = 8
			embedDim       = 16
			numKHeads      = 2
			numVHeads      = 6
			headKDim       = 8
			headVDim       = 4
			convK          = 4
			numHouseholder = 3
		)
		store := model.NewStore()
		store.SetRNGStateFromSeed(777)

		// Round 1 verifies 8 tokens (commits 7 -> commitIdx=6 >= next bucket len 4!),
		// Round 2 verifies 4 tokens (commits 3 -> commitIdx=2),
		// Round 3 verifies 2 tokens (commits 2).
		const (
			r1Len, r1Commit = 8, 7
			r2Len, r2Commit = 4, 3
			r3Len           = 2
		)
		totalLen := promptLen + r1Commit + r2Commit + r3Len
		trueSeq := make([]float32, totalLen*embedDim)
		for i := range trueSeq {
			trueSeq[i] = float32(math.Sin(float64(i)*0.27+0.3)) * 0.4
		}

		fullExec, err := model.NewExec(backend, store, func(scope *model.Scope, x *Node) *Node {
			return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
				WithNumKeyHeads(numKHeads).
				WithKeyHeadDim(headKDim).
				WithOutputDim(embedDim).
				WithShortConv(convK).
				UseTransposedWeights(true).
				Done()
		})
		require.NoError(t, err)

		prefillExec, err := model.NewExec(backend, store, func(scope *model.Scope, x, cs, rs *Node) (*Node, *Node, *Node) {
			return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
				WithNumKeyHeads(numKHeads).
				WithKeyHeadDim(headKDim).
				WithOutputDim(embedDim).
				WithShortConv(convK).
				UseTransposedWeights(true).
				WithState(cs, rs).
				DoneWithState()
		})
		require.NoError(t, err)

		verifyExec, err := model.NewExec(backend, store, func(scope *model.Scope, x, commitIdx, cs, rs *Node) (*Node, *Node, *Node) {
			return linear.GatedDeltaProduct(scope.In("gdp"), x, numVHeads, headVDim, numHouseholder).
				WithNumKeyHeads(numKHeads).
				WithKeyHeadDim(headKDim).
				WithOutputDim(embedDim).
				WithShortConv(convK).
				UseTransposedWeights(true).
				WithState(cs, rs).
				WithStateCommitIdx(commitIdx).
				DoneWithState()
		})
		require.NoError(t, err)

		gtT := tensors.FromFlatDataAndDimensions(trueSeq, 1, totalLen, embedDim)
		gtOutT := fullExec.MustExec(gtT)[0]
		gtOut := tensors.MustCopyFlatData[float32](gtOutT)
		gtOutT.FinalizeAll()
		gtT.FinalizeAll()

		convDim := numHouseholder*(numVHeads*headVDim) + (numHouseholder+1)*(numKHeads*headKDim)
		cs := tensors.FromShape(shapes.Make(dtypes.Float32, batch, convK-1+historySlots-1, convDim))
		rs := tensors.FromShape(shapes.Make(dtypes.Float32, historySlots, batch, numVHeads, headKDim, headVDim))
		pT := tensors.FromFlatDataAndDimensions(trueSeq[:promptLen*embedDim], 1, promptLen, embedDim)
		pOuts := prefillExec.MustExec(pT, cs, rs)
		pT.FinalizeAll()
		cs.FinalizeAll()
		rs.FinalizeAll()
		pOuts[0].FinalizeAll()
		cs, rs = pOuts[1], pOuts[2]

		makeRound := func(start, seqLen, commit int) []float32 {
			buf := make([]float32, seqLen*embedDim)
			for s := range seqLen {
				for d := range embedDim {
					if s < commit {
						buf[s*embedDim+d] = trueSeq[(start+s)*embedDim+d]
					} else {
						buf[s*embedDim+d] = float32(9.0 + float64(s) + 0.1*float64(d))
					}
				}
			}
			return buf
		}

		// Round 1 (seqLen=8, commit=7, commitIdx=0 -> next commitIdx=6).
		r1T := tensors.FromFlatDataAndDimensions(makeRound(promptLen, r1Len, r1Commit), 1, r1Len, embedDim)
		c0 := tensors.FromScalar(int32(0))
		r1Outs := verifyExec.MustExec(r1T, c0, cs, rs)
		r1T.FinalizeAll()
		c0.FinalizeAll()
		cs.FinalizeAll()
		rs.FinalizeAll()
		r1Out := tensors.MustCopyFlatData[float32](r1Outs[0])
		r1Outs[0].FinalizeAll()
		cs, rs = r1Outs[1], r1Outs[2]
		assert.InDeltaSlice(t, gtOut[promptLen*embedDim:(promptLen+r1Commit)*embedDim], r1Out[:r1Commit*embedDim], 5e-4, "round1 mismatch")

		// Round 2 (bucket seqLen=4 < historySlots=8, commitIdx=6 >= seqLen!).
		r2Start := promptLen + r1Commit
		r2T := tensors.FromFlatDataAndDimensions(makeRound(r2Start, r2Len, r2Commit), 1, r2Len, embedDim)
		c1 := tensors.FromScalar(int32(r1Commit - 1))
		r2Outs := verifyExec.MustExec(r2T, c1, cs, rs)
		r2T.FinalizeAll()
		c1.FinalizeAll()
		cs.FinalizeAll()
		rs.FinalizeAll()
		r2Out := tensors.MustCopyFlatData[float32](r2Outs[0])
		r2Outs[0].FinalizeAll()
		cs, rs = r2Outs[1], r2Outs[2]
		assert.InDeltaSlice(t, gtOut[r2Start*embedDim:(r2Start+r2Commit)*embedDim], r2Out[:r2Commit*embedDim], 5e-4, "round2 (bucket=4, commitIdx=6) mismatch")

		// Round 3 (bucket seqLen=2 < historySlots=8, commitIdx=2).
		r3Start := r2Start + r2Commit
		r3T := tensors.FromFlatDataAndDimensions(makeRound(r3Start, r3Len, r3Len), 1, r3Len, embedDim)
		c2 := tensors.FromScalar(int32(r2Commit - 1))
		r3Outs := verifyExec.MustExec(r3T, c2, cs, rs)
		r3T.FinalizeAll()
		c2.FinalizeAll()
		cs.FinalizeAll()
		rs.FinalizeAll()
		r3Out := tensors.MustCopyFlatData[float32](r3Outs[0])
		r3Outs[0].FinalizeAll()
		r3Outs[1].FinalizeAll()
		r3Outs[2].FinalizeAll()
		assert.InDeltaSlice(t, gtOut[r3Start*embedDim:(r3Start+r3Len)*embedDim], r3Out, 5e-4, "round3 (bucket=2, commitIdx=2) mismatch")
	})
}

// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"context"
	"testing"

	"github.com/gomlx/compute"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDory2LoopDrafterGreedyParity(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		store := model.NewStore()
		store.SetRNGStateFromSeed(2026)

		promptIDs := []int32{2, 7, 15, 3, 19}
		maxLen := 17 // generate 12 new tokens across multiple speculative rounds

		// 1. Standard autoregressive greedy decoding at K=4 loops (ground truth).
		targetStd := buildTestDory2Model(store.RootScope(), 4, RecurrentKVCachePerLoop)
		targetStd.KVCache.WithSinkPositions(0)
		targetStd.PopulateKVCacheConfigs()

		genStd := generate.New(MakeKVCacheModelFn(targetStd)).
			WithKVCache(targetStd.KVCache, targetStd.NumKVHeads, targetStd.HeadDim, targetStd.DType).
			WithStrategy(sample.StrategyGreedy).
			WithMaxLength(maxLen)

		promptT := tensors.FromFlatDataAndDimensions(promptIDs, 1, len(promptIDs))
		stdOut, err := genStd.Decode(backend, store.RootScope(), promptT)
		require.NoError(t, err)
		wantTokens := tensors.MustCopyFlatData[int32](stdOut)
		stdOut.FinalizeAll()
		require.Len(t, wantTokens, maxLen)

		// 2. Self-speculative decoding via Decode(): target K=4 loops, draft K=1 loop, blockSize=4.
		targetSpec := buildTestDory2Model(store.RootScope(), 4, RecurrentKVCachePerLoop)
		targetSpec.KVCache.WithSinkPositions(0)
		targetSpec.PopulateKVCacheConfigs()

		drafter := NewLoopDrafter(targetSpec, 1, 4)
		defer drafter.Finalize()

		genSpec := generate.New(MakeKVCacheLinearVerifyModelFn(targetSpec)).
			WithKVCache(targetSpec.KVCache, targetSpec.NumKVHeads, targetSpec.HeadDim, targetSpec.DType).
			WithDrafter(drafter).
			WithStrategy(sample.StrategyGreedy).
			WithMaxLength(maxLen)

		specOut, err := genSpec.Decode(backend, store.RootScope(), promptT)
		require.NoError(t, err)
		gotTokens := tensors.MustCopyFlatData[int32](specOut)
		specOut.FinalizeAll()
		promptT.FinalizeAll()

		assert.Equal(t, wantTokens, gotTokens, "LoopDrafter Decode() must match standard greedy K=4 decoding token-for-token")
		stats := genSpec.LastDraftStats()
		assert.Greater(t, stats.DraftSteps, 0)
		t.Logf("[%s] Decode() stats: steps=%d proposed=%d accepted=%d meanLen=%.2f",
			backend.Name(), stats.DraftSteps, stats.TokensProposed, stats.TokensAccepted, stats.MeanAcceptedLength())

		// 3. Also verify Generator.Generate() (DecodeOptions path) matches token-for-token!
		greedy := sample.StrategyGreedy
		res, err := genSpec.Generate(context.Background(), backend, store.RootScope(), promptIDs, &generate.DecodeOptions{
			MaxLength: maxLen,
			Strategy:  &greedy,
		})
		require.NoError(t, err)
		assert.Equal(t, wantTokens, res.Tokens, "LoopDrafter Generate() must match standard greedy K=4 decoding token-for-token")
		assert.Greater(t, res.DraftStats.DraftSteps, 0, "LoopDrafter Generate() must actually run speculative draft steps")

		// 4. Verify RecurrentKVCacheLastLoop + DonateStore(true) (ensures target-only loop seam weights
		// are preserved across draft compilations when Store donation is enabled).
		storeLastLoop := model.NewStore()
		storeLastLoop.SetRNGStateFromSeed(2027)
		targetLastStd := buildTestDory2Model(storeLastLoop.RootScope(), 3, RecurrentKVCacheLastLoop)
		targetLastStd.KVCache.WithSinkPositions(0)
		targetLastStd.PopulateKVCacheConfigs()

		promptT2 := tensors.FromFlatDataAndDimensions(promptIDs, 1, len(promptIDs))
		defer promptT2.FinalizeAll()
		stdLastOut, err := generate.New(MakeKVCacheModelFn(targetLastStd)).
			WithKVCache(targetLastStd.KVCache, targetLastStd.NumKVHeads, targetLastStd.HeadDim, targetLastStd.DType).
			WithStrategy(sample.StrategyGreedy).
			WithMaxLength(maxLen).
			Decode(backend, storeLastLoop.RootScope(), promptT2)
		require.NoError(t, err)
		wantLastTokens := tensors.MustCopyFlatData[int32](stdLastOut)
		stdLastOut.FinalizeAll()

		targetLastSpec := buildTestDory2Model(storeLastLoop.RootScope(), 3, RecurrentKVCacheLastLoop)
		targetLastSpec.KVCache.WithSinkPositions(0)
		targetLastSpec.PopulateKVCacheConfigs()
		drafterLast := NewLoopDrafter(targetLastSpec, 1, 4).WithDonateStore(true).WithInitSeqLen(64)
		defer drafterLast.Finalize()
		require.NoError(t, drafterLast.Compile(backend, len(promptIDs), 64))

		specLastOut, err := generate.New(MakeKVCacheLinearVerifyModelFn(targetLastSpec)).
			WithKVCache(targetLastSpec.KVCache, targetLastSpec.NumKVHeads, targetLastSpec.HeadDim, targetLastSpec.DType).
			WithDrafter(drafterLast).
			WithStrategy(sample.StrategyGreedy).
			WithMaxLength(maxLen).
			Decode(backend, storeLastLoop.RootScope(), promptT2)
		require.NoError(t, err)
		gotLastTokens := tensors.MustCopyFlatData[int32](specLastOut)
		specLastOut.FinalizeAll()
		assert.Equal(t, wantLastTokens, gotLastTokens, "LoopDrafter (last_loop + DonateStore) must match standard greedy K=3 decoding")

		// 5. Verify confidence-gated dynamic draft length (maxBlock=6, threshold=0.05 to trigger
		// multi-step dynamic proposals and threshold=0.99 to trigger early-stop at length 2)
		// matches standard greedy K=4 decoding token-for-token!
		for _, thresh := range []float32{0.05, 0.99} {
			targetDyn := buildTestDory2Model(store.RootScope(), 4, RecurrentKVCachePerLoop)
			targetDyn.KVCache.WithSinkPositions(0)
			targetDyn.PopulateKVCacheConfigs()

			drafterDyn := NewLoopDrafter(targetDyn, 1, 6).WithConfidenceThreshold(thresh)
			defer drafterDyn.Finalize()

			genDyn := generate.New(MakeKVCacheLinearVerifyModelFn(targetDyn)).
				WithKVCache(targetDyn.KVCache, targetDyn.NumKVHeads, targetDyn.HeadDim, targetDyn.DType).
				WithDrafter(drafterDyn).
				WithStrategy(sample.StrategyGreedy).
				WithMaxLength(maxLen)

			dynRes, err := genDyn.Generate(context.Background(), backend, store.RootScope(), promptIDs, &generate.DecodeOptions{
				MaxLength: maxLen,
				Strategy:  &greedy,
			})
			require.NoError(t, err)
			assert.Equal(t, wantTokens, dynRes.Tokens, "LoopDrafter dynamic confidence Generate() (thresh=%.2f) must match standard greedy K=4 decoding", thresh)
			assert.Greater(t, dynRes.DraftStats.DraftSteps, 0, "LoopDrafter dynamic confidence Generate() must run speculative draft steps")

			promptDynT := tensors.FromFlatDataAndDimensions(promptIDs, 1, len(promptIDs))
			dynDecodeOut, err := genDyn.Decode(backend, store.RootScope(), promptDynT)
			promptDynT.FinalizeAll()
			require.NoError(t, err)
			gotDynDecode := tensors.MustCopyFlatData[int32](dynDecodeOut)
			dynDecodeOut.FinalizeAll()
			assert.Equal(t, wantTokens, gotDynDecode, "LoopDrafter dynamic confidence Decode() (thresh=%.2f) must match standard greedy K=4 decoding", thresh)
		}

		// 6. Verify PrefillFromInputH (sharing the unconditioned input block 0..nIn-1 from Target Prefill)
		// produces identical Propose() candidate blocks to full Prefill().
		targetShared := buildTestDory2Model(store.RootScope(), 4, RecurrentKVCachePerLoop)
		targetShared.KVCache.WithSinkPositions(0)
		targetShared.PopulateKVCacheConfigs()
		targetShared.KVCache.LinearState.HistorySlots = 4

		drafterFull := NewLoopDrafter(targetShared, 1, 4)
		defer drafterFull.Finalize()
		drafterShared := NewLoopDrafter(targetShared, 1, 4)
		defer drafterShared.Finalize()
		captureLayer := drafterShared.InputCaptureLayer()
		require.GreaterOrEqual(t, captureLayer, 0)

		// Run target prefill capturing inputH at captureLayer.
		initKV := targetShared.KVCache.InitializeTensors(1, targetShared.NumKVHeads, targetShared.HeadDim, targetShared.DType, 64)
		initKVSer, err := targetShared.KVCache.SerializeTensors(initKV)
		require.NoError(t, err)
		prefillTargetExec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			tokens := inputs[0]
			cache := targetShared.KVCache.DeserializeNodes(inputs[1:])
			targetShared.Scope = scope.ResetVisited()
			_, inputH, updCache := targetShared.ForwardWithHiddenStates(tokens, CallOptions{
				PositionIds:         Const(tokens.Graph(), int32(0)),
				Cache:               cache,
				OnlyLastTokenLogits: true,
				CaptureHiddenLayers: []int{captureLayer},
			})
			ser, sErr := targetShared.KVCache.SerializeNodes(updCache)
			require.NoError(t, sErr)
			return append([]*Node{inputH}, ser...)
		})
		require.NoError(t, err)
		defer func() {
			prefillTargetExec.SetStore(nil)
			prefillTargetExec.Finalize()
		}()
		pT := tensors.FromFlatDataAndDimensions(promptIDs, 1, len(promptIDs))
		pIn := make([]any, 1+len(initKVSer))
		pIn[0] = pT
		for i, ct := range initKVSer {
			pIn[1+i] = ct
		}
		pOuts, err := prefillTargetExec.Call(pIn...)
		pT.FinalizeAll()
		for _, ct := range initKVSer {
			ct.FinalizeAll()
		}
		require.NoError(t, err)
		inputH := pOuts[0]
		targetPostKV := targetShared.KVCache.DeserializeTensors(pOuts[1:])
		defer func() {
			inputH.FinalizeAll()
			for _, ct := range targetPostKV {
				ct.FinalizeAll()
			}
		}()

		require.NoError(t, drafterFull.Prefill(backend, promptIDs))
		require.NoError(t, drafterShared.CompilePrefillFromInputH(backend, len(promptIDs), targetPostKV, 64))
		require.NoError(t, drafterShared.PrefillFromInputH(backend, inputH, targetPostKV))

		candFull, _, err := drafterFull.Propose(backend, wantTokens[len(promptIDs)], len(promptIDs), nil)
		require.NoError(t, err)
		candShared, _, err := drafterShared.Propose(backend, wantTokens[len(promptIDs)], len(promptIDs), nil)
		require.NoError(t, err)
		assert.Equal(t, candFull, candShared, "PrefillFromInputH must produce identical candidate block to full Prefill")
	})
}

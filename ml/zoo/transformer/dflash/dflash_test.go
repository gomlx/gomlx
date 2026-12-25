// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package dflash

import (
	"testing"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGroupedDynamicCausalConv(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		B          = 1
		S          = 4
		hiddenSize = 8
		taps       = 2
		groupSize  = 4
		numGroups  = hiddenSize / groupSize
	)

	xData := [][][]float32{{
		{1.0, 2.0, -1.0, 0.5, 0.25, -0.5, 3.0, 1.5},
		{0.5, -1.0, 2.0, 1.0, -0.75, 1.5, -0.5, 2.0},
		{-1.5, 0.5, 1.5, -0.5, 2.0, 0.25, 1.0, -1.0},
		{2.0, 1.0, -0.5, 1.5, -1.0, 0.75, 0.5, -2.0},
	}}

	t.Run("IdentityAtInitialization", func(t *testing.T) {
		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x *Node) (*Node, *Node) {
			convScope := scope.In("conv")
			prep, state := groupedDynamicConvPrepare(convScope, x, taps, groupSize, false)
			fin := groupedDynamicConvFinish(prep, state, taps, groupSize)
			return prep, fin
		})
		outs := exec.MustCall(xData)
		defer outs[0].FinalizeAll()
		defer outs[1].FinalizeAll()

		assert.InDeltaSlice(t, flatten3D(xData), flatten3D(outs[0].Value().([][][]float32)), 1e-6)
		assert.InDeltaSlice(t, flatten3D(xData), flatten3D(outs[1].Value().([][][]float32)), 1e-6)
	})

	t.Run("MatchesReferenceWithNonZeroWeights", func(t *testing.T) {
		store := model.NewStore()
		convScope := store.RootScope().In("conv")

		// base_kernel [2, taps=2, hiddenSize=8]
		baseK := make([][][]float32, 2)
		for side := range 2 {
			baseK[side] = make([][]float32, taps)
			for k := range taps {
				baseK[side][k] = make([]float32, hiddenSize)
				for h := range hiddenSize {
					baseK[side][k][h] = 0.25*float32(side+1) - 0.1*float32(k) + 0.05*float32(h)
				}
			}
		}
		convScope.VariableWithValue("base_kernel", baseK)

		// kernel_projection: [hiddenSize, 2*taps*numGroups] (InputOutputs layout) + bias [2*taps*numGroups]
		const projOut = 2 * taps * numGroups
		projW := make([][]float32, hiddenSize)
		for i := range hiddenSize {
			projW[i] = make([]float32, projOut)
			for j := range projOut {
				projW[i][j] = float32(((i*3+j*5)%7)-3) * 0.05
			}
		}
		projB := make([]float32, projOut)
		for j := range projOut {
			projB[j] = float32(j-3) * 0.02
		}
		denseScope := convScope.In("kernel_projection").In("dense")
		denseScope.VariableWithValue("weights", projW)
		denseScope.VariableWithValue("biases", projB)

		exec := model.MustNewExec(backend, store, func(scope *model.Scope, x *Node) (*Node, *Node) {
			cs := scope.In("conv")
			prep, state := groupedDynamicConvPrepare(cs, x, taps, groupSize, false)
			fin := groupedDynamicConvFinish(prep, state, taps, groupSize)
			return prep, fin
		})
		outs := exec.MustCall(xData)
		defer outs[0].FinalizeAll()
		defer outs[1].FinalizeAll()

		// Pure-Go reference calculation.
		dyn := make([][2][taps][numGroups]float32, S)
		for s := range S {
			for j := range projOut {
				acc := projB[j]
				for i := range hiddenSize {
					acc += xData[0][s][i] * projW[i][j]
				}
				side := j / (taps * numGroups)
				rem := j % (taps * numGroups)
				k := rem / numGroups
				grp := rem % numGroups
				dyn[s][side][k][grp] = acc
			}
		}
		runRefConv := func(in [][]float32, side int) [][]float32 {
			out := make([][]float32, S)
			for s := range S {
				out[s] = make([]float32, hiddenSize)
				for h := range hiddenSize {
					grp := h / groupSize
					var sum float32
					for k := range taps {
						if s-k < 0 {
							continue
						}
						w := baseK[side][k][h] + dyn[s][side][k][grp]
						sum += w * in[s-k][h]
					}
					out[s][h] = sum
				}
			}
			return out
		}
		wantPrep := runRefConv(xData[0], 0)
		wantFin := runRefConv(wantPrep, 1)

		assert.InDeltaSlice(t, flatten2D(wantPrep), flatten3D(outs[0].Value().([][][]float32)), 1e-5)
		assert.InDeltaSlice(t, flatten2D(wantFin), flatten3D(outs[1].Value().([][][]float32)), 1e-5)
	})
}

func TestCandidateSelector(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		vocabSize  = 8
		hiddenSize = 4
		rank       = 3
		topK       = 4
		blockSize  = 4 // anchor + 3 masked positions
	)

	// Unary logits for positions 1, 2, 3: argmax tokens are [2, 5, 1].
	unaryLogits := [][][]float32{{
		{0.1, 0.5, 2.0, 1.8, 0.2, 0.3, 0.4, 0.0}, // top-1 = 2, runner-up = 3 (delta 0.2)
		{0.0, 0.2, 0.1, 0.3, 1.9, 2.0, 0.4, 0.5}, // top-1 = 5, runner-up = 4 (delta 0.1)
		{0.2, 2.5, 2.3, 0.1, 0.0, 0.3, 0.4, 0.5}, // top-1 = 1, runner-up = 2 (delta 0.2)
	}}
	maskedHidden := [][][]float32{{
		{1.0, 0.5, -0.5, 1.0},
		{0.5, 1.0, 0.5, -0.5},
		{-0.5, 0.5, 1.0, 0.5},
	}}
	anchorToken := []int32{6}

	t.Run("ExactUnaryNoOpAtInit", func(t *testing.T) {
		store := model.NewStore()
		store.SetParam(model.ParamInitialSeed, int64(42))
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, anchor, hidden, logits *Node) *Node {
			return selectCandidateBlock(scope.In("candidate_selector"), anchor, hidden, logits, vocabSize, rank, topK, dtypes.Float32, false)
		})
		out := exec.MustCall(anchorToken, maskedHidden, unaryLogits)[0]
		defer out.FinalizeAll()
		assert.Equal(t, [][]int32{{6, 2, 5, 1}}, out.Value().([][]int32))
	})

	t.Run("SequentialTransitionReranking", func(t *testing.T) {
		store := model.NewStore()
		selScope := store.RootScope().In("candidate_selector")

		// Craft codebooks so that:
		//   - predecessor 6 -> strongly prefers successor 3 (+1.0) over 2 (0) => picks 3 at pos 1
		//   - predecessor 3 -> strongly prefers successor 4 (+1.0) over 5 (0) => picks 4 at pos 2
		//   - predecessor 4 -> strongly prefers successor 2 (+1.0) over 1 (0) => picks 2 at pos 3
		// hidden_projection maps all hidden states to [1, 1, 1].
		predCB := make([][]float32, vocabSize)
		succCB := make([][]float32, vocabSize)
		for v := range vocabSize {
			predCB[v] = []float32{0, 0, 0}
			succCB[v] = []float32{0, 0, 0}
		}
		predCB[6] = []float32{1, 0, 0}
		succCB[3] = []float32{1, 0, 0}

		predCB[3] = []float32{0, 1, 0}
		succCB[4] = []float32{0, 1, 0}

		predCB[4] = []float32{0, 0, 1}
		succCB[2] = []float32{0, 0, 1}

		selScope.VariableWithValue("predecessor_codebook", predCB)
		selScope.VariableWithValue("successor_codebook", succCB)

		// hidden_projection weights [hiddenSize=4, rank=3] where sum of maskedHidden[t] * W > 0 in all 3 coords.
		hProjW := [][]float32{
			{0.5, 0.5, 0.5},
			{0.5, 0.5, 0.5},
			{0.5, 0.5, 0.5},
			{0.5, 0.5, 0.5},
		}
		selScope.In("hidden_projection").In("dense").VariableWithValue("weights", hProjW)

		exec := model.MustNewExec(backend, store, func(scope *model.Scope, anchor, hidden, logits *Node) *Node {
			return selectCandidateBlock(scope.In("candidate_selector"), anchor, hidden, logits, vocabSize, rank, topK, dtypes.Float32, false)
		})
		out := exec.MustCall(anchorToken, maskedHidden, unaryLogits)[0]
		defer out.FinalizeAll()

		// Transition chain 6 -> 3 -> 4 -> 2 overrides unary argmax [2, 5, 1]!
		assert.Equal(t, [][]int32{{6, 3, 4, 2}}, out.Value().([][]int32))
	})
}

func TestDFlashModel_V1AndV2Forward(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		vocabSize    = 32
		hiddenSize   = 16
		numLayers    = 2
		numHeads     = 4
		numKVHeads   = 2
		headDim      = 4
		blockSize    = 4
		maskTokenID  = int32(31)
		slidingWin   = 6
		targetLayers = 2
	)

	for _, tc := range []struct {
		name     string
		convK    int
		convG    int
		selRank  int
		selTopK  int
		hasConv  bool
		hasSel   bool
	}{
		{"DFlash_v1", 0, 0, 0, 0, false, false},
		{"DFlash2", 2, 4, 8, 6, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := model.NewStore()
			store.SetParam(model.ParamInitialSeed, int64(7))

			dm := New(store.RootScope().In("dflash")).
				WithVocabSize(vocabSize).
				WithHiddenSize(hiddenSize).
				WithIntermediateSize(32).
				WithNumLayers(numLayers).
				WithNumHeads(numHeads).
				WithNumKVHeads(numKVHeads).
				WithHeadDim(headDim).
				WithSlidingWindow(slidingWin).
				WithRoPE(10000.0).
				WithQKNorm(true).
				WithTransposedWeights(true).
				WithBlockSize(blockSize).
				WithMaskTokenID(maskTokenID).
				WithTargetLayerIDs([]int{0, 2}).
				WithConv(tc.convK, tc.convG).
				WithCandidateSelector(tc.selRank, tc.selTopK)

			drafter := NewDrafter(dm)
			defer drafter.Finalize()

			// Step 1: initial prompt context of length 4 (fits inside sliding window 6).
			ctx1 := makeHiddenTensor(1, 4, targetLayers*hiddenSize, 0.1)
			defer ctx1.FinalizeAll()
			blk1, probs1, err := drafter.Propose(backend, 5, 4, ctx1)
			require.NoError(t, err)
			assert.Nil(t, probs1)
			require.Len(t, blk1, blockSize)
			assert.Equal(t, int32(5), blk1[0])

			// Step 2: advance by 3 tokens (total pos=7 > slidingWin=6 -> exercises ring-buffer wrap!).
			ctx2 := makeHiddenTensor(1, 3, targetLayers*hiddenSize, -0.2)
			defer ctx2.FinalizeAll()
			blk2, _, err := drafter.Propose(backend, 9, 7, ctx2)
			require.NoError(t, err)
			require.Len(t, blk2, blockSize)
			assert.Equal(t, int32(9), blk2[0])

			// Verify expected variable paths under /dflash.
			require.NotNil(t, store.GetVariable("/dflash/fc/dense/weights"))
			require.NotNil(t, store.GetVariable("/dflash/hidden_norm/rms_norm/scale"))
			require.NotNil(t, store.GetVariable("/dflash/layer_0/self_attn/MultiHeadAttention/query/rms_norm/scale"))
			require.NotNil(t, store.GetVariable("/dflash/layer_0/self_attn/MultiHeadAttention/key/rms_norm/scale"))
			if tc.hasConv {
				require.NotNil(t, store.GetVariable("/dflash/layer_0/attention_conv/base_kernel"))
				require.NotNil(t, store.GetVariable("/dflash/layer_0/attention_conv/kernel_projection/dense/weights"))
				require.NotNil(t, store.GetVariable("/dflash/layer_0/mlp_conv/base_kernel"))
			} else {
				assert.Nil(t, store.GetVariable("/dflash/layer_0/attention_conv/base_kernel"))
			}
			if tc.hasSel {
				require.NotNil(t, store.GetVariable("/dflash/candidate_selector/predecessor_codebook"))
				require.NotNil(t, store.GetVariable("/dflash/candidate_selector/successor_codebook"))
				require.NotNil(t, store.GetVariable("/dflash/candidate_selector/hidden_projection/dense/weights"))
			} else {
				assert.Nil(t, store.GetVariable("/dflash/candidate_selector/predecessor_codebook"))
			}

			// Reset and re-run step 1 must produce identical deterministic output.
			drafter.Reset()
			blk1Again, _, err := drafter.Propose(backend, 5, 4, ctx1)
			require.NoError(t, err)
			assert.Equal(t, blk1, blk1Again)
		})
	}
}

func TestEndToEnd_MuseGlimmerWithDFlash2Generator(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		vocabSize   = 48
		embedDim    = 24
		numLayers   = 4
		numHeads    = 4
		numKVHeads  = 2
		headDim     = 6
		ffnDim      = 48
		slidingWin  = 8
		blockSize   = 4
		maskTokenID = int32(47)
		maxLength   = 18 // Exceeds slidingWin=8 to verify sliding-window wrap rollback end-to-end!
	)
	targetLayerIDs := []int{0, 2}

	// Single shared Store: target Muse Glimmer model lives at root (/),
	// DFlash2 drafter lives under /dflash and shares target token embeddings & lm_head.
	store := model.NewStore()
	store.SetParam(model.ParamInitialSeed, int64(123))

	newTargetModel := func(scope *model.Scope) *transformer.Model {
		// Local sliding-window KV cache needs capacity >= slidingWin + blockSize - 1 so writing
		// a blockSize-token verification block does not clobber the oldest tokens in the anchor's
		// sliding window before attention reads them.
		localCap := slidingWin + blockSize
		kv := kvcache.NewKVCache().
			WithLayout(attention.LayoutBSHD).
			WithSinkPositions(0).
			WithMaxSeqLenPerLayerType([]int{64, localCap}).
			WithMinSeqLenPerLayerType([]int{32, localCap})
		tm := transformer.New(scope).
			WithArchitecture(transformer.ArchitectureMuseGlimmer).
			WithVocabSize(vocabSize).
			WithEmbedDim(embedDim).
			WithNumLayers(numLayers).
			WithNumHeads(numHeads).
			WithNumKVHeads(numKVHeads).
			WithHeadDim(headDim).
			WithFFNDim(ffnDim).
			WithNormalization(layers.NormalizationRMSNorm).
			WithEmbedNormalization(layers.NormalizationRMSNorm).
			WithEmbedNormScaleless(true).
			WithQKNormScaleless(true).
			WithNormEpsilon(1e-5).
			WithPostNormEpsilon(1e-8).
			WithRMSNormOffset(1.0).
			WithFinalNormalization(layers.NormalizationRMSNorm).
			WithFinalNormOffset(0.0).
			WithFinalLogitScale(0.25).
			WithFinalLogitSoftCap(15.0).
			WithBias(false).
			WithCausalMask(true).
			WithTransposedWeights(true).
			WithSlidingWindow(slidingWin).
			WithLayerTypes([]transformer.LayerType{
				transformer.LocalLayer, transformer.LocalLayer, transformer.LocalLayer, transformer.GlobalLayer,
			}).
			WithLayerPositionalEncoder(0, pos.NewRoPE(10000)).
			WithLayerPositionalEncoder(1, pos.NewRoPE(10000)).
			WithLayerPositionalEncoder(2, pos.NewRoPE(10000))
		tm.KVCache = kv
		tm.PopulateKVCacheConfigs()
		return tm
	}

	prompt := []int32{2, 5, 9, 13, 17}

	// 1. Standard autoregressive greedy decoding (no drafter).
	targetBase := newTargetModel(store.RootScope())
	baseGen := generate.New(transformer.MakeKVCacheModelFn(targetBase)).
		WithKVCache(targetBase.KVCache, numKVHeads, headDim, dtypes.Float32).
		WithMaxLength(maxLength).
		WithStrategy(sample.StrategyGreedy)
	wantTensor, err := baseGen.Decode(backend, store.RootScope(), prompt)
	require.NoError(t, err)
	defer wantTensor.FinalizeAll()
	wantTokens := wantTensor.Value().([][]int32)[0]
	require.Len(t, wantTokens, maxLength)

	// 2. Speculative decoding with DFlash2 drafter sharing target embeddings & lm_head.
	targetSpec := newTargetModel(store.RootScope())
	draftModel := New(store.RootScope().In("dflash")).
		WithVocabSize(vocabSize).
		WithHiddenSize(embedDim).
		WithIntermediateSize(ffnDim).
		WithNumLayers(2).
		WithNumHeads(numHeads).
		WithNumKVHeads(numKVHeads).
		WithHeadDim(headDim).
		WithSlidingWindow(slidingWin).
		WithRoPE(10000).
		WithQKNorm(true).
		WithTransposedWeights(true).
		WithBlockSize(blockSize).
		WithMaskTokenID(maskTokenID).
		WithTargetLayerIDs(targetLayerIDs).
		WithConv(2, 6).
		WithCandidateSelector(8, 6).
		WithSharedEmbedFn(func(s *model.Scope, tokens *Node) *Node {
			root := s.Store().RootScope()
			tm := newTargetModel(root)
			return tm.EmbedTokens(tokens)
		}).
		WithSharedLMHeadFn(func(s *model.Scope, hidden *Node) *Node {
			root := s.Store().RootScope()
			tm := newTargetModel(root)
			return tm.LogitsFromEmbeddings(hidden)
		})

	drafter := NewDrafter(draftModel)
	defer drafter.Finalize()

	specGen := generate.New(transformer.MakeKVCacheHiddenModelFn(targetSpec, targetLayerIDs)).
		WithKVCache(targetSpec.KVCache, numKVHeads, headDim, dtypes.Float32).
		WithMaxLength(maxLength).
		WithStrategy(sample.StrategyGreedy).
		WithDrafter(drafter)

	gotTensor, err := specGen.Decode(backend, store.RootScope(), prompt)
	require.NoError(t, err)
	defer gotTensor.FinalizeAll()
	gotTokens := gotTensor.Value().([][]int32)[0]

	// Exact bit-for-bit greedy parity with standard autoregressive decoding!
	assert.Equal(t, wantTokens, gotTokens)
	assert.Greater(t, specGen.LastDraftStats().DraftSteps, 0)
	// Shared embeddings/lm_head: no duplicate /dflash/token_embed or /dflash/output variables created.
	assert.Nil(t, store.GetVariable("/dflash/token_embed/embeddings"))
	assert.Nil(t, store.GetVariable("/dflash/output/dense/weights"))

	// 3. Streaming API also yields exact parity across a second sequence (exercises Drafter.Reset).
	var streamed []int32
	err = specGen.GenerateStreaming(backend, store.RootScope(), prompt, func(tok int) bool {
		streamed = append(streamed, int32(tok))
		return true
	})
	require.NoError(t, err)
	assert.Equal(t, wantTokens[len(prompt):], streamed)
}

func TestDrafter_LongPromptSlidingWindowWrap(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()
	store := model.NewStore()
	store.SetParam(model.ParamInitialSeed, int64(77))

	const (
		vocabSize  = 32
		hiddenSize = 24
		numLayers  = 1
		numHeads   = 4
		numKVHeads = 2
		headDim    = 6
		blockSize  = 4
		slidingWin = 8
	)
	targetLayers := []int{0, 1}
	featDim := len(targetLayers) * hiddenSize

	dm := New(store.RootScope().In("dflash")).
		WithVocabSize(vocabSize).
		WithHiddenSize(hiddenSize).
		WithIntermediateSize(48).
		WithNumLayers(numLayers).
		WithNumHeads(numHeads).
		WithNumKVHeads(numKVHeads).
		WithHeadDim(headDim).
		WithSlidingWindow(slidingWin).
		WithRoPE(10000).
		WithQKNorm(true).
		WithTransposedWeights(true).
		WithBlockSize(blockSize).
		WithMaskTokenID(31).
		WithTargetLayerIDs(targetLayers).
		WithConv(2, 6).
		WithCandidateSelector(8, 4)

	drafter := NewDrafter(dm)
	defer drafter.Finalize()

	// Step 1: Long prefill (13 > SlidingWindow=8) -> trims to last 8 rows, wraps around ring buffer.
	longHidden := makeHiddenTensor(1, 13, featDim, 0.05)
	defer longHidden.FinalizeAll()
	blk1, _, err := drafter.Propose(backend, 5, 13, longHidden)
	require.NoError(t, err)
	require.Len(t, blk1, blockSize)
	assert.Equal(t, int32(5), blk1[0])

	// Step 2: Incremental update at pos=16 (3 new tokens at [13..15], slots [5..7], non-wrapping modulo 8).
	inc1 := makeHiddenTensor(1, 3, featDim, 0.05)
	defer inc1.FinalizeAll()
	blk2, _, err := drafter.Propose(backend, 7, 16, inc1)
	require.NoError(t, err)
	require.Len(t, blk2, blockSize)
	assert.Equal(t, int32(7), blk2[0])

	// Step 3: Incremental update crossing the ring-buffer boundary (pos=18 -> 2 new tokens, then pos=25).
	inc2 := makeHiddenTensor(1, 3, featDim, 0.05)
	defer inc2.FinalizeAll()
	blk3, _, err := drafter.Propose(backend, 9, 19, inc2)
	require.NoError(t, err)
	require.Len(t, blk3, blockSize)
	assert.Equal(t, int32(9), blk3[0])
}

func TestDrafter_UnslicedHiddenMatchesSlicedExact(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		vocabSize  = 32
		hiddenSize = 24
		numLayers  = 2
		numHeads   = 4
		numKVHeads = 2
		headDim    = 6
		blockSize  = 4
	)
	targetLayers := []int{0, 1}
	featDim := len(targetLayers) * hiddenSize

	for _, tc := range []struct {
		name       string
		slidingWin int
		promptLen  int
	}{
		{"SlidingWindow_PreAndPostWrap", 8, 5},
		{"SlidingWindow_LongPromptWrap", 8, 13},
		{"GlobalCache_NoSlidingWindow", 0, 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := model.NewStore()
			store.SetParam(model.ParamInitialSeed, int64(99))

			newDM := func() *Model {
				return New(store.RootScope().In("dflash")).
					WithVocabSize(vocabSize).
					WithHiddenSize(hiddenSize).
					WithIntermediateSize(48).
					WithNumLayers(numLayers).
					WithNumHeads(numHeads).
					WithNumKVHeads(numKVHeads).
					WithHeadDim(headDim).
					WithSlidingWindow(tc.slidingWin).
					WithRoPE(10000).
					WithQKNorm(true).
					WithTransposedWeights(true).
					WithBlockSize(blockSize).
					WithMaskTokenID(31).
					WithTargetLayerIDs(targetLayers).
					WithConv(2, 6).
					WithCandidateSelector(8, 4)
			}

			drafterSliced := NewDrafter(newDM())
			defer drafterSliced.Finalize()
			drafterUnsliced := NewDrafter(newDM())
			defer drafterUnsliced.Finalize()
			assert.True(t, drafterUnsliced.AcceptsUnslicedContextHidden())

			// Step 0: identical initial prompt prefill hidden states.
			promptH := makeHiddenTensor(1, tc.promptLen, featDim, 0.05)
			defer promptH.FinalizeAll()
			wantBlk0, _, err := drafterSliced.Propose(backend, 3, tc.promptLen, promptH)
			require.NoError(t, err)
			gotBlk0, _, err := drafterUnsliced.Propose(backend, 3, tc.promptLen, promptH)
			require.NoError(t, err)
			assert.Equal(t, wantBlk0, gotBlk0)

			// Subsequent steps with varying numCommitted < blockSize (crossing ring-buffer wrap multiple times).
			// Unsliced input places adversarial large values (+1e4) in all uncommitted rows [numCommitted..blockSize).
			pos := tc.promptLen
			for step, numCommitted := range []int{1, 3, 2, 1, 4, 2, 3, 1} {
				validData := make([]float32, numCommitted*featDim)
				for i := range validData {
					validData[i] = float32((((step+1)*17+i*7)%19)-9) * 0.04
				}
				slicedT := tensors.FromFlatDataAndDimensions(validData, 1, numCommitted, featDim)

				unslicedData := make([]float32, blockSize*featDim)
				copy(unslicedData, validData)
				for i := numCommitted * featDim; i < len(unslicedData); i++ {
					unslicedData[i] = 1e4 // Adversarial garbage in uncommitted tail slots
				}
				unslicedT := tensors.FromFlatDataAndDimensions(unslicedData, 1, blockSize, featDim)

				pos += numCommitted
				anchor := int32((step + 5) % (vocabSize - 1))
				wantBlk, _, err := drafterSliced.Propose(backend, anchor, pos, slicedT)
				require.NoError(t, err)
				gotBlk, _, err := drafterUnsliced.Propose(backend, anchor, pos, unslicedT)
				require.NoError(t, err)
				slicedT.FinalizeAll()
				unslicedT.FinalizeAll()

				assert.Equal(t, wantBlk, gotBlk, "step %d (pos=%d, numCommitted=%d): unsliced hidden with garbage tail diverged from sliced", step, pos, numCommitted)
			}
		})
	}
}

func TestDrafter_HalfPrecisionKVCache(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		vocabSize  = 32
		hiddenSize = 24
		numLayers  = 2
		numHeads   = 4
		numKVHeads = 2
		headDim    = 6
		blockSize  = 4
		slidingWin = 8
	)
	targetLayers := []int{0, 1}
	featDim := len(targetLayers) * hiddenSize

	store := model.NewStore()
	store.SetParam(model.ParamInitialSeed, int64(123))

	newDM := func(kvDT dtypes.DType) *Model {
		m := New(store.RootScope().In("dflash")).
			WithVocabSize(vocabSize).
			WithHiddenSize(hiddenSize).
			WithIntermediateSize(48).
			WithNumLayers(numLayers).
			WithNumHeads(numHeads).
			WithNumKVHeads(numKVHeads).
			WithHeadDim(headDim).
			WithSlidingWindow(slidingWin).
			WithRoPE(10000).
			WithQKNorm(true).
			WithTransposedWeights(true).
			WithBlockSize(blockSize).
			WithMaskTokenID(31).
			WithTargetLayerIDs(targetLayers).
			WithConv(2, 6).
			WithCandidateSelector(8, 4)
		if kvDT != dtypes.InvalidDType {
			m.WithKVCacheDType(kvDT)
		}
		return m
	}

	drafterF32 := NewDrafter(newDM(dtypes.InvalidDType))
	defer drafterF32.Finalize()

	promptH := makeHiddenTensor(1, 5, featDim, 0.05)
	defer promptH.FinalizeAll()
	incH := makeHiddenTensor(1, blockSize, featDim, 0.05)
	defer incH.FinalizeAll()

	wantBlk0, _, err := drafterF32.Propose(backend, 3, 5, promptH)
	require.NoError(t, err)
	wantBlk1, _, err := drafterF32.Propose(backend, 7, 7, incH)
	require.NoError(t, err)

	for _, kvDT := range []dtypes.DType{dtypes.Float16, dtypes.BFloat16} {
		t.Run(kvDT.String(), func(t *testing.T) {
			drafterHalf := NewDrafter(newDM(kvDT))
			defer drafterHalf.Finalize()

			gotBlk0, _, err := drafterHalf.Propose(backend, 3, 5, promptH)
			require.NoError(t, err)
			require.Len(t, gotBlk0, blockSize)
			assert.Equal(t, int32(3), gotBlk0[0])

			// Verify KV cache tensors were actually allocated in half precision.
			for path, ct := range drafterHalf.kvCacheTensors {
				assert.Equalf(t, kvDT, ct.Shape().DType, "draft KV tensor %s dtype", path)
			}

			gotBlk1, _, err := drafterHalf.Propose(backend, 7, 7, incH)
			require.NoError(t, err)
			require.Len(t, gotBlk1, blockSize)
			assert.Equal(t, int32(7), gotBlk1[0])
			// With well-separated logits or small dims, half-precision KV cache matches F32 tokens.
			assert.Equal(t, wantBlk0, gotBlk0)
			assert.Equal(t, wantBlk1, gotBlk1)
		})
	}
}

func TestDrafter_ExtractRestoreKVCache(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		vocabSize  = 32
		hiddenSize = 24
		numLayers  = 2
		numHeads   = 4
		numKVHeads = 2
		headDim    = 6
		blockSize  = 4
	)
	targetLayers := []int{0, 1}
	featDim := len(targetLayers) * hiddenSize

	for _, slidingWin := range []int{0, 8} {
		name := "Global"
		if slidingWin > 0 {
			name = "SlidingWindow8"
		}
		t.Run(name, func(t *testing.T) {
			store := model.NewStore()
			store.SetParam(model.ParamInitialSeed, int64(777))

			newDM := func() *Model {
				return New(store.RootScope().In("dflash")).
					WithVocabSize(vocabSize).
					WithHiddenSize(hiddenSize).
					WithIntermediateSize(48).
					WithNumLayers(numLayers).
					WithNumHeads(numHeads).
					WithNumKVHeads(numKVHeads).
					WithHeadDim(headDim).
					WithSlidingWindow(slidingWin).
					WithRoPE(10000).
					WithQKNorm(true).
					WithTransposedWeights(true).
					WithBlockSize(blockSize).
					WithMaskTokenID(31).
					WithTargetLayerIDs(targetLayers).
					WithConv(2, 6).
					WithCandidateSelector(8, 4)
			}

			// Helper: slice [1, S, D] rows [start:end).
			sliceH := func(src []float32, start, end int) *tensors.Tensor {
				n := end - start
				sub := make([]float32, n*featDim)
				copy(sub, src[start*featDim:end*featDim])
				return tensors.FromFlatDataAndDimensions(sub, 1, n, featDim)
			}
			fullData := make([]float32, 24*featDim)
			for i := range fullData {
				fullData[i] = float32(((i*11 + 3) % 17) - 8) * 0.05
			}

			// 1. Pre-wrap check (pos=6 <= 8): extract, compact, restore exact AND restore rewound to 4.
			ref := NewDrafter(newDM())
			defer ref.Finalize()
			h06 := sliceH(fullData, 0, 6)
			defer h06.FinalizeAll()
			_, _, err := ref.Propose(backend, 3, 6, h06)
			require.NoError(t, err)
			assert.Equal(t, 6, ref.ContextLen())
			assert.True(t, ref.IsSliceable(6))
			assert.Equal(t, 6, ref.CompactSeqLen(6))

			// Snapshot at pos=6 via host CompactTensors before ref advances further.
			compacted6, err := ref.KVCacheConfig().CompactTensors(ref.kvCacheTensors, ref.CompactSeqLen(6))
			require.NoError(t, err)
			defer func() {
				for _, ct := range compacted6 {
					ct.FinalizeAll()
				}
			}()

			// Advance ref from 6 -> 8 and get reference candidate block.
			h68 := sliceH(fullData, 6, 8)
			defer h68.FinalizeAll()
			wantAt8, _, err := ref.Propose(backend, 5, 8, h68)
			require.NoError(t, err)

			// Restore compacted6 into a brand new Drafter and verify identical proposal at pos=8!
			restoredExact := NewDrafter(newDM())
			defer restoredExact.Finalize()
			cloned6, err := restoredExact.KVCacheConfig().CloneTensors(compacted6)
			require.NoError(t, err)
			restoredExact.RestoreKVCache(cloned6, 6)
			gotAt8, _, err := restoredExact.Propose(backend, 5, 8, h68)
			require.NoError(t, err)
			assert.Equal(t, wantAt8, gotAt8, "exact pre-wrap restore diverged")

			// Rewind compacted6 -> 4 tokens, restore into fresh Drafter, advance 4 -> 8, verify identical!
			sliced4, err := restoredExact.KVCacheConfig().SliceTensors(compacted6, 6, 4)
			require.NoError(t, err)
			restoredRewind := NewDrafter(newDM())
			defer restoredRewind.Finalize()
			restoredRewind.RestoreKVCache(sliced4, 4)
			h48 := sliceH(fullData, 4, 8)
			defer h48.FinalizeAll()
			gotRewindAt8, _, err := restoredRewind.Propose(backend, 5, 8, h48)
			require.NoError(t, err)
			assert.Equal(t, wantAt8, gotRewindAt8, "rewound pre-wrap restore diverged")

			// 2. Post-wrap check (advance ref across pos=8 -> 11 -> 14 > slidingWin=8).
			h811 := sliceH(fullData, 8, 11)
			defer h811.FinalizeAll()
			_, _, err = ref.Propose(backend, 7, 11, h811)
			require.NoError(t, err)
			h1114 := sliceH(fullData, 11, 14)
			defer h1114.FinalizeAll()
			_, _, err = ref.Propose(backend, 9, 14, h1114)
			require.NoError(t, err)
			assert.Equal(t, 14, ref.ContextLen())
			if slidingWin > 0 {
				assert.False(t, ref.IsSliceable(14), "wrapped sliding-window draft cache must not be sliceable")
				assert.Equal(t, slidingWin+blockSize, ref.CompactSeqLen(14))
				assert.Equal(t, slidingWin+2*blockSize, ref.TargetSeqLen(14))
			} else {
				assert.True(t, ref.IsSliceable(14))
				assert.Equal(t, 14, ref.CompactSeqLen(14))
			}

			// Extract live KV from ref, compact, restore into fresh Drafter, and compare against a
			// cloned ref advancing 14 -> 16!
			extractedKV, extractedLen := ref.ExtractKVCache()
			require.Equal(t, 14, extractedLen)
			assert.Equal(t, 0, ref.ContextLen())
			assert.Nil(t, ref.kvCacheTensors)

			compacted14, err := ref.KVCacheConfig().CompactTensors(extractedKV, ref.CompactSeqLen(extractedLen))
			require.NoError(t, err)
			// Restore extractedKV back into ref to generate reference at pos=16.
			ref.RestoreKVCache(extractedKV, extractedLen)
			h1416 := sliceH(fullData, 14, 16)
			defer h1416.FinalizeAll()
			wantAt16, _, err := ref.Propose(backend, 11, 16, h1416)
			require.NoError(t, err)

			// Pad compacted14 to TargetSeqLen and restore into a fresh Drafter.
			padded14, err := ref.KVCacheConfig().PadTensors(compacted14, ref.TargetSeqLen(16))
			require.NoError(t, err)
			for p, oldT := range compacted14 {
				if newT, ok := padded14[p]; ok && newT != oldT {
					oldT.FinalizeAll()
				}
			}
			restoredPostWrap := NewDrafter(newDM())
			defer restoredPostWrap.Finalize()
			restoredPostWrap.RestoreKVCache(padded14, 14)
			gotAt16, _, err := restoredPostWrap.Propose(backend, 11, 16, h1416)
			require.NoError(t, err)
			assert.Equal(t, wantAt16, gotAt16, "post-wrap exact restore diverged")
		})
	}
}

func makeHiddenTensor(batch, seqLen, hiddenDim int, scale float32) *tensors.Tensor {
	data := make([]float32, batch*seqLen*hiddenDim)
	for i := range data {
		data[i] = float32(((i*7)%13)-6) * scale
	}
	return tensors.FromFlatDataAndDimensions(data, batch, seqLen, hiddenDim)
}

func flatten2D(x [][]float32) []float32 {
	var out []float32
	for _, row := range x {
		out = append(out, row...)
	}
	return out
}

func flatten3D(x [][][]float32) []float32 {
	var out []float32
	for _, m := range x {
		for _, row := range m {
			out = append(out, row...)
		}
	}
	return out
}

// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package generate_test

import (
	"context"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/draft"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockDrafter is a simple deterministic Drafter for testing Generator speculative decoding.
type mockDrafter struct {
	blockSize       int
	proposeFn       func(anchorToken int32, position int, contextHidden *tensors.Tensor) []int32
	resetCount      int
	capturedLens    []int
	capturedPositions []int
}

func (m *mockDrafter) BlockSize() int { return m.blockSize }
func (m *mockDrafter) Reset()         { m.resetCount++ }
func (m *mockDrafter) Propose(
	_ compute.Backend,
	anchorToken int32,
	position int,
	contextHidden *tensors.Tensor,
) ([]int32, [][]float32, error) {
	m.capturedPositions = append(m.capturedPositions, position)
	if contextHidden != nil {
		m.capturedLens = append(m.capturedLens, contextHidden.Shape().Dimensions[1])
	}
	return m.proposeFn(anchorToken, position, contextHidden), nil, nil
}

// buildCyclicKVCacheTarget creates a deterministic KV-cached target model whose next-token
// prediction at position p (given token t) is always (t + 1) % vocabSize, while also updating
// a real KVCache and returning synthetic hidden states [1, newLen, hiddenDim].
func buildCyclicKVCacheTarget(vocabSize, hiddenDim int, kv *kvcache.KVCache) generate.KVCacheHiddenModelFn {
	return func(
		scope *model.Scope,
		newTokens *Node,
		position *Node,
		cache kvcache.KVCacheNodes,
		onlyLastTokenLogits bool,
	) (*Node, *Node, kvcache.KVCacheNodes) {
		batchSpec := DimensionSpecFor(newTokens, 0)
		seqSpec := DimensionSpecFor(newTokens, 1)

		// Write synthetic K/V into cache so KV cache update + rollback paths are exercised.
		kVal := DynamicBroadcastInDim(ConvertDType(newTokens, dtypes.Float32), []int{0, 1}, batchSpec, seqSpec, StaticDim(1), StaticDim(4))
		vVal := kVal
		kv.Update(scope.At("layer_0"), cache, kVal, vVal, position)

		// Build hidden states [B, S, hiddenDim] from token IDs.
		hidden := DynamicBroadcastInDim(ConvertDType(newTokens, dtypes.Float32), []int{0, 1}, batchSpec, seqSpec, StaticDim(hiddenDim))

		// Target next token is (token + 1) % vocabSize.
		tokensForLogits := newTokens
		if onlyLastTokenLogits {
			if newTokens.Shape().Dimensions[1] == 1 {
				tokensForLogits = newTokens
			} else {
				seqLen := DimensionSize(newTokens, 1)
				lastIdx := SubScalar(seqLen, 1)
				flat := DynamicReshape(newTokens, seqSpec)
				tokensForLogits = ExpandAxes(Gather(flat, lastIdx), 0, 1)
			}
		}
		targetTok := ModScalar(AddScalar(ConvertDType(tokensForLogits, dtypes.Int32), 1), vocabSize)
		logits := MulScalar(OneHot(targetTok, vocabSize, dtypes.Float32), 10.0)
		return logits, hidden, cache
	}
}

func TestGeneratorDraftDecoding_GreedyExactParity(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const vocabSize = 32
	const hiddenDim = 8
	prompt := []int32{1, 2, 3}
	const maxLength = 15

	makeKV := func() *kvcache.KVCache {
		kv := kvcache.NewKVCache().
			WithLayout(attention.LayoutBSHD).
			WithSinkPositions(0).
			WithMaxSeqLenPerLayerType([]int{64, 8}).
			WithMinSeqLenPerLayerType([]int{32, 8})
		kv.WithOrderedScopes([]string{"/layer_0"})
		kv.WithLayerTypes(map[string]attention.LayerType{"/layer_0": attention.LocalLayer})
		return kv
	}

	// 1. Baseline standard KV-cached autoregressive decoding (no drafter).
	storeBase := model.NewStore()
	kvBase := makeKV()
	baseGen := generate.New(buildCyclicKVCacheTarget(vocabSize, hiddenDim, kvBase)).
		WithKVCache(kvBase, 1, 4, dtypes.Float32).
		WithMaxLength(maxLength).
		WithStrategy(sample.StrategyGreedy)
	wantOut, err := baseGen.Decode(backend, storeBase.RootScope(), prompt)
	require.NoError(t, err)
	defer wantOut.FinalizeAll()
	wantTokens := wantOut.Value().([][]int32)[0]
	require.Equal(t, []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, wantTokens)

	// 2. Perfect drafter (all 3 proposed tokens accepted every step -> 4 tokens per verify pass).
	t.Run("PerfectDrafter_AllAccepted", func(t *testing.T) {
		store := model.NewStore()
		kv := makeKV()
		drafter := &mockDrafter{
			blockSize: 4,
			proposeFn: func(anchor int32, _ int, _ *tensors.Tensor) []int32 {
				return []int32{anchor, (anchor + 1) % vocabSize, (anchor + 2) % vocabSize, (anchor + 3) % vocabSize}
			},
		}
		gen := generate.New(buildCyclicKVCacheTarget(vocabSize, hiddenDim, kv)).
			WithKVCache(kv, 1, 4, dtypes.Float32).
			WithMaxLength(maxLength).
			WithStrategy(sample.StrategyGreedy).
			WithDrafter(drafter)

		gotOut, err := gen.Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer gotOut.FinalizeAll()

		assert.Equal(t, wantTokens, gotOut.Value().([][]int32)[0])
		assert.Equal(t, 1, drafter.resetCount)
		stats := gen.LastDraftStats()
		assert.Equal(t, 3, stats.DraftSteps) // prefill emits 1 token, then 3 steps * 4 tokens = 12 -> 15 total (capped)
		assert.InDelta(t, 1.0, stats.AcceptanceRate(), 1e-9)
		assert.InDelta(t, 4.0, stats.MeanAcceptedLength(), 1e-9)
		// First draft call gets prompt hidden states (len 3); subsequent calls get 4 committed hidden states.
		assert.Equal(t, []int{3, 4, 4}, drafter.capturedLens)
		assert.Equal(t, []int{3, 7, 11}, drafter.capturedPositions)
	})

	// 3. Partial drafter (only 1st draft token matches, 2nd mismatches -> 2 tokens per verify pass,
	// also exercises sliding-window ring-buffer wrap rollback because local cache cap is 8 < maxLength=15!).
	t.Run("PartialDrafter_WithSlidingWindowWrapRollback", func(t *testing.T) {
		store := model.NewStore()
		kv := makeKV()
		drafter := &mockDrafter{
			blockSize: 4,
			proposeFn: func(anchor int32, _ int, _ *tensors.Tensor) []int32 {
				return []int32{anchor, (anchor + 1) % vocabSize, 0, 0} // index 1 matches, index 2 mismatches
			},
		}
		gen := generate.New(buildCyclicKVCacheTarget(vocabSize, hiddenDim, kv)).
			WithKVCache(kv, 1, 4, dtypes.Float32).
			WithMaxLength(maxLength).
			WithStrategy(sample.StrategyGreedy).
			WithDrafter(drafter)

		var streamed []int
		err := gen.GenerateStreaming(backend, store.RootScope(), prompt, func(tok int) bool {
			streamed = append(streamed, tok)
			return true
		})
		require.NoError(t, err)

		gotStreamed := make([]int32, len(streamed))
		for i, v := range streamed {
			gotStreamed[i] = int32(v)
		}
		assert.Equal(t, wantTokens[len(prompt):], gotStreamed)
		stats := gen.LastDraftStats()
		assert.Equal(t, 6, stats.DraftSteps)
		assert.InDelta(t, 2.0, stats.MeanAcceptedLength(), 1e-9)
		// Hidden state lengths: 3 (prompt), then 2 per committed step (anchor + 1 accepted).
		assert.Equal(t, []int{3, 2, 2, 2, 2, 2}, drafter.capturedLens)
	})

	// 4. Always-wrong drafter (0 draft tokens accepted -> 1 correction token per verify pass).
	t.Run("ZeroAcceptanceDrafter_WithEOS", func(t *testing.T) {
		store := model.NewStore()
		kv := makeKV()
		drafter := &mockDrafter{
			blockSize: 4,
			proposeFn: func(anchor int32, _ int, _ *tensors.Tensor) []int32 {
				return []int32{anchor, 0, 0, 0}
			},
		}
		gen := generate.New(buildCyclicKVCacheTarget(vocabSize, hiddenDim, kv)).
			WithKVCache(kv, 1, 4, dtypes.Float32).
			WithMaxLength(maxLength).
			WithEOS(8).
			WithStrategy(sample.StrategyGreedy).
			WithDrafter(drafter)

		gotOut, err := gen.Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer gotOut.FinalizeAll()

		assert.Equal(t, []int32{1, 2, 3, 4, 5, 6, 7, 8}, gotOut.Value().([][]int32)[0])
		stats := gen.LastDraftStats()
		assert.Equal(t, 0, stats.TokensAccepted)
		assert.InDelta(t, 1.0, stats.MeanAcceptedLength(), 1e-9)
	})
}

// TestGeneratorDraftDecoding_KVCacheUpdatedMultiTokenPerStep verifies directly that when
// draft tokens are accepted, all accepted tokens' K/V entries persist in the KV cache without
// being recomputed on subsequent steps, and that rejected draft entries never corrupt future
// KV-cache reads.
//
// Unlike buildCyclicKVCacheTarget (which only inspects newTokens), this target computes every
// next-token logit strictly from the accumulated causal prefix in the KV cache (the sum of all
// cached K entries at positions [0..p] modulo vocabSize). Any missing, overwritten, or stale
// KV-cache entry immediately alters subsequent predictions.
// buildKVCacheDependentTarget writes each token's value into the KV cache, then reads back
// the entire causal KV prefix [0..pos+i] using kv.BuildAttentionMask and predicts
// next_token(p) = (1 + sum_{j=0..p} K[j]) % vocabSize.
func buildKVCacheDependentTarget(kv *kvcache.KVCache, vocabSize, hiddenDim int) (generate.KVCacheHiddenModelFn, *int) {
	graphBuildCount := 0
	fn := func(
		scope *model.Scope,
		newTokens *Node,
		position *Node,
		cache kvcache.KVCacheNodes,
		onlyLastTokenLogits bool,
	) (*Node, *Node, kvcache.KVCacheNodes) {
		graphBuildCount++
		batchSpec := DimensionSpecFor(newTokens, 0)
		seqSpec := DimensionSpecFor(newTokens, 1)

		// Store token IDs (as Float32) into the KV cache at [position .. position+S-1].
		tokF32 := ConvertDType(newTokens, dtypes.Float32)
		kVal := DynamicBroadcastInDim(tokF32, []int{0, 1}, batchSpec, seqSpec, StaticDim(1), StaticDim(4))
		kv.Update(scope.At("layer_0"), cache, kVal, kVal, position)

		// Read back the full K cache [1, cacheCap, 1, 4] and take channel 0 -> [1, cacheCap].
		fullK, _ := kv.Get(cache, "/layer_0")
		kScalar := Squeeze(Slice(fullK, AxisRange(), AxisRange(), AxisElem(0), AxisElem(0)), 2, 3) // [1, cacheCap]

		// Apply the exact causal attention mask [1, S, cacheCap] so query i sums K[0..pos+i].
		causalMask := kv.BuildAttentionMask(scope.At("layer_0"), cache, kVal, position, true, 0) // [1, S, cacheCap]
		maskF32 := ConvertDType(causalMask, dtypes.Float32)
		kExpanded := ExpandDims(kScalar, 1)                  // [1, 1, cacheCap]
		prefixSum := ReduceSum(Mul(kExpanded, maskF32), -1) // [1, S]

		if onlyLastTokenLogits {
			if newTokens.Shape().Dimensions[1] != 1 {
				seqLen := DimensionSize(newTokens, 1)
				lastIdx := SubScalar(seqLen, 1)
				flat := DynamicReshape(prefixSum, seqSpec)
				prefixSum = ExpandAxes(Gather(flat, lastIdx), 0, 1)
			}
		}

		nextTok := ModScalar(AddScalar(ConvertDType(Round(prefixSum), dtypes.Int32), 1), vocabSize)
		logits := MulScalar(OneHot(nextTok, vocabSize, dtypes.Float32), 10.0)
		hidden := DynamicBroadcastInDim(tokF32, []int{0, 1}, batchSpec, seqSpec, StaticDim(hiddenDim))
		return logits, hidden, cache
	}
	return fn, &graphBuildCount
}

func TestGeneratorDraftDecoding_KVCacheUpdatedMultiTokenPerStep(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		vocabSize = 32
		hiddenDim = 8
		maxLength = 15
	)
	prompt := []int32{1, 2, 3}

	makeGlobalKV := func() *kvcache.KVCache {
		kv := kvcache.NewKVCache().
			WithLayout(attention.LayoutBSHD).
			WithSinkPositions(0).
			WithMaxSeqLenPerLayerType([]int{32, 32}).
			WithMinSeqLenPerLayerType([]int{32, 32})
		kv.WithOrderedScopes([]string{"/layer_0"})
		kv.WithLayerTypes(map[string]attention.LayerType{"/layer_0": attention.GlobalLayer})
		return kv
	}

	// 1. Reference standard 1-token autoregressive decode (1 entry written to KV cache per step).
	storeBase := model.NewStore()
	kvBase := makeGlobalKV()
	baseFn, _ := buildKVCacheDependentTarget(kvBase, vocabSize, hiddenDim)
	baseGen := generate.New(baseFn).
		WithKVCache(kvBase, 1, 4, dtypes.Float32).
		WithMaxLength(maxLength).
		WithStrategy(sample.StrategyGreedy)
	wantOut, err := baseGen.Decode(backend, storeBase.RootScope(), prompt)
	require.NoError(t, err)
	defer wantOut.FinalizeAll()
	wantTokens := wantOut.Value().([][]int32)[0]
	require.Len(t, wantTokens, maxLength)

	// Verify the sequence really depends on cumulative KV-cache state:
	// prompt=[1,2,3], sum=6 -> tok[3]=7; sum=13 -> tok[4]=14; sum=27 -> tok[5]=28; ...
	require.Equal(t, int32(7), wantTokens[3])
	require.Equal(t, int32(14), wantTokens[4])
	require.Equal(t, int32(28), wantTokens[5])

	// 2. Oracle drafter predicts all 3 future tokens correctly every step (blockSize=4):
	// Each verify step MUST write and retain 4 KV-cache entries at once (positions 3..6, 7..10, 11..14)
	// in only 3 verify steps total, and subsequent KV-cache reads must see every committed entry.
	t.Run("OracleDrafter_Commits4KVEntriesPerStep", func(t *testing.T) {
		store := model.NewStore()
		kv := makeGlobalKV()
		specFn, _ := buildKVCacheDependentTarget(kv, vocabSize, hiddenDim)
		drafter := &mockDrafter{
			blockSize: 4,
			proposeFn: func(anchor int32, pos int, _ *tensors.Tensor) []int32 {
				block := []int32{anchor, 0, 0, 0}
				for i := 1; i < 4; i++ {
					if pos+i < len(wantTokens) {
						block[i] = wantTokens[pos+i]
					}
				}
				return block
			},
		}
		gen := generate.New(specFn).
			WithKVCache(kv, 1, 4, dtypes.Float32).
			WithMaxLength(maxLength).
			WithStrategy(sample.StrategyGreedy).
			WithDrafter(drafter)

		gotOut, err := gen.Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer gotOut.FinalizeAll()

		// Exact parity proves all 4 KV-cache entries from each step persisted for later steps'
		// cumulative KV prefix sums without ever re-running accepted tokens.
		assert.Equal(t, wantTokens, gotOut.Value().([][]int32)[0])
		stats := gen.LastDraftStats()
		assert.Equal(t, 3, stats.DraftSteps, "12 generated tokens (1 from prefill + 11 remaining) should take only 3 verify steps of 4 tokens each")
		assert.InDelta(t, 4.0, stats.MeanAcceptedLength(), 1e-9)
		// Position advances by +4 per step: 3 -> 7 -> 11 (never re-running positions 4, 5, 6, 8, 9, 10).
		assert.Equal(t, []int{3, 7, 11}, drafter.capturedPositions)
		assert.Equal(t, []int{3, 4, 4}, drafter.capturedLens)
	})

	// 3. Partial drafter predicts 2 of 3 future tokens correctly, and puts a bogus value (31)
	// in slot 3: verifies 3 KV entries persist per step AND the rejected slot 3 (31) is cleanly
	// overwritten by the next step without polluting future KV prefix sums.
	t.Run("PartialDrafter_Commits3KVEntriesAndOverwritesRejected", func(t *testing.T) {
		store := model.NewStore()
		kv := makeGlobalKV()
		specFn, _ := buildKVCacheDependentTarget(kv, vocabSize, hiddenDim)
		drafter := &mockDrafter{
			blockSize: 4,
			proposeFn: func(anchor int32, pos int, _ *tensors.Tensor) []int32 {
				block := []int32{anchor, 0, 0, 31} // slot 3 intentionally wrong
				for i := 1; i <= 2; i++ {
					if pos+i < len(wantTokens) {
						block[i] = wantTokens[pos+i]
					}
				}
				return block
			},
		}
		gen := generate.New(specFn).
			WithKVCache(kv, 1, 4, dtypes.Float32).
			WithMaxLength(maxLength).
			WithStrategy(sample.StrategyGreedy).
			WithDrafter(drafter)

		gotOut, err := gen.Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer gotOut.FinalizeAll()

		assert.Equal(t, wantTokens, gotOut.Value().([][]int32)[0])
		stats := gen.LastDraftStats()
		assert.Equal(t, 4, stats.DraftSteps)
		assert.InDelta(t, 3.0, stats.MeanAcceptedLength(), 1e-9)
		// Position advances by +3 per step: 3 -> 6 -> 9 -> 12.
		assert.Equal(t, []int{3, 6, 9, 12}, drafter.capturedPositions)
		assert.Equal(t, []int{3, 3, 3, 3}, drafter.capturedLens)
	})
}

func TestGeneratorWithTeacherTokens(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)

	prompt := [][]int32{{1, 2, 3}}
	const promptLen = 3
	// Teacher sequence deliberately differs from the target model's cumulative-sum predictions
	// (target predicts tok[3]=7, then differs whenever teacher diverges).
	teacherTokens := []int32{7, 2, 5, 1, 9, 4, 3, 8, 6, 2, 1, 4}
	maxLength := promptLen + len(teacherTokens)

	makeGlobalKV := func() *kvcache.KVCache {
		kv := kvcache.NewKVCache().WithLayout(attention.LayoutBSHD)
		kv.OrderedScopes = []string{"/layer_0"}
		kv.LayerTypes = map[string]attention.LayerType{"/layer_0": attention.GlobalLayer}
		return kv
	}

	// 1. Reference single-token teacher-forced decoding (no drafter).
	const vocabSize = 32
	const hiddenDim = 4
	refStore := model.NewStore()
	refKV := makeGlobalKV()
	refFn, _ := buildKVCacheDependentTarget(refKV, vocabSize, hiddenDim)
	refGen := generate.New(refFn).
		WithKVCache(refKV, 1, 4, dtypes.Float32).
		WithMaxLength(maxLength).
		WithStrategy(sample.StrategyGreedy).
		WithTeacherTokens(teacherTokens)

	refOut, err := refGen.Decode(backend, refStore.RootScope(), prompt)
	require.NoError(t, err)
	defer refOut.FinalizeAll()

	wantSeq := append([]int32{1, 2, 3}, teacherTokens...)
	assert.Equal(t, wantSeq, refOut.Value().([][]int32)[0])
	wantTargetPreds := refGen.LastTeacherPredictions()
	wantMatched, wantTotal := refGen.LastTeacherStats()
	require.Len(t, wantTargetPreds, len(teacherTokens))
	require.Equal(t, len(teacherTokens), wantTotal)
	// First token matches (sum(1,2,3)+1=7 == teacher[0]), later ones diverge.
	assert.Equal(t, int32(7), wantTargetPreds[0])
	assert.Less(t, wantMatched, wantTotal, "teacher sequence should deliberately disagree with target on some steps")

	// 2. Speculative draft decoding with teacher tokens:
	// Drafter predicts the teacher tokens (even where target disagrees!).
	// Must commit all 4 teacher tokens per step (only 3 verify steps total) AND produce
	// bit-for-bit identical target predictions and match stats as single-token teacher forcing.
	t.Run("DraftMatchesTeacherWithoutTruncation", func(t *testing.T) {
		store := model.NewStore()
		kv := makeGlobalKV()
		specFn, _ := buildKVCacheDependentTarget(kv, vocabSize, hiddenDim)
		drafter := &mockDrafter{
			blockSize: 4,
			proposeFn: func(anchor int32, pos int, _ *tensors.Tensor) []int32 {
				block := []int32{anchor, 0, 0, 0}
				for i := 1; i < 4; i++ {
					tIdx := pos + i - promptLen
					if tIdx >= 0 && tIdx < len(teacherTokens) {
						block[i] = teacherTokens[tIdx]
					}
				}
				return block
			},
		}
		gen := generate.New(specFn).
			WithKVCache(kv, 1, 4, dtypes.Float32).
			WithMaxLength(maxLength).
			WithStrategy(sample.StrategyGreedy).
			WithDrafter(drafter).
			WithTeacherTokens(teacherTokens)

		gotOut, err := gen.Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer gotOut.FinalizeAll()

		assert.Equal(t, wantSeq, gotOut.Value().([][]int32)[0])
		assert.Equal(t, wantTargetPreds, gen.LastTeacherPredictions())
		gotMatched, gotTotal := gen.LastTeacherStats()
		assert.Equal(t, wantMatched, gotMatched)
		assert.Equal(t, wantTotal, gotTotal)

		stats := gen.LastDraftStats()
		assert.Equal(t, 3, stats.DraftSteps, "12 teacher tokens (1 prefill + 11 verify) at block=4 should take 3 steps without target-mismatch truncation")
		assert.Equal(t, wantMatched, stats.TeacherTokensMatched)
		assert.Equal(t, wantTotal, stats.TeacherTokensTotal)
		assert.Equal(t, []int{3, 3, 3}, stats.AcceptedPerPos)

		// Reusing the same compiled Generator with a new teacher sequence and then clearing it must succeed.
		teacher2 := []int32{7, 14, 28, 1, 2, 3, 4, 5, 6, 7, 8, 9}
		out2, err := gen.WithTeacherTokens(teacher2).Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer out2.FinalizeAll()
		assert.Equal(t, append([]int32{1, 2, 3}, teacher2...), out2.Value().([][]int32)[0])

		// Clearing teacher tokens restores free-running greedy decoding.
		outFree, err := gen.WithTeacherTokens(nil).Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer outFree.FinalizeAll()
		assert.Nil(t, gen.LastTeacherPredictions())
		freeMatched, freeTotal := gen.LastTeacherStats()
		assert.Equal(t, 0, freeMatched)
		assert.Equal(t, 0, freeTotal)
	})

	// 3. Partial drafter gets 1 teacher token right and guesses wrong on position 2:
	// KV cache must stay exact for teacher prefix and target predictions must match single-token reference.
	t.Run("PartialDraftWithTeacherCorrection", func(t *testing.T) {
		store := model.NewStore()
		kv := makeGlobalKV()
		specFn, _ := buildKVCacheDependentTarget(kv, vocabSize, hiddenDim)
		drafter := &mockDrafter{
			blockSize: 4,
			proposeFn: func(anchor int32, pos int, _ *tensors.Tensor) []int32 {
				block := []int32{anchor, 0, 31, 31} // slot 2 intentionally wrong
				tIdx := pos + 1 - promptLen
				if tIdx >= 0 && tIdx < len(teacherTokens) {
					block[1] = teacherTokens[tIdx]
				}
				return block
			},
		}
		gen := generate.New(specFn).
			WithKVCache(kv, 1, 4, dtypes.Float32).
			WithMaxLength(maxLength).
			WithStrategy(sample.StrategyGreedy).
			WithDrafter(drafter).
			WithTeacherTokens(teacherTokens)

		gotOut, err := gen.Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer gotOut.FinalizeAll()

		assert.Equal(t, wantSeq, gotOut.Value().([][]int32)[0])
		assert.Equal(t, wantTargetPreds, gen.LastTeacherPredictions())
		gotMatched, gotTotal := gen.LastTeacherStats()
		assert.Equal(t, wantMatched, gotMatched)
		assert.Equal(t, wantTotal, gotTotal)
		stats := gen.LastDraftStats()
		assert.Equal(t, 6, stats.DraftSteps) // 11 remaining tokens at 2 committed/step = 6 steps
	})
}

type mockKVCacheDrafter struct {
	mockDrafter
	kvCfg      *kvcache.KVCache
	kv         kvcache.KVCacheTensors
	contextLen int
	restoredAt int
	extracted  int
}

var _ draft.KVCacheDrafter = (*mockKVCacheDrafter)(nil)

func (m *mockKVCacheDrafter) KVCacheConfig() *kvcache.KVCache { return m.kvCfg }
func (m *mockKVCacheDrafter) ContextLen() int                 { return m.contextLen }
func (m *mockKVCacheDrafter) IsSliceable(n int) bool          { return n > 0 }
func (m *mockKVCacheDrafter) CompactSeqLen(n int) int         { return n }
func (m *mockKVCacheDrafter) TargetSeqLen(n int) int          { return n + m.blockSize }

func (m *mockKVCacheDrafter) Reset() {
	m.mockDrafter.Reset()
	for _, t := range m.kv {
		if t != nil {
			t.FinalizeAll()
		}
	}
	m.kv = nil
	m.contextLen = 0
}

func (m *mockKVCacheDrafter) Propose(
	backend compute.Backend,
	anchorToken int32,
	position int,
	contextHidden *tensors.Tensor,
) ([]int32, [][]float32, error) {
	if m.kv == nil {
		m.kv = m.kvCfg.InitializeTensors(1, 1, 4, dtypes.Float32, max(position, 8))
	}
	m.contextLen = position
	return m.mockDrafter.Propose(backend, anchorToken, position, contextHidden)
}

func (m *mockKVCacheDrafter) ExtractKVCache() (kvcache.KVCacheTensors, int) {
	if len(m.kv) == 0 || m.contextLen <= 0 {
		return nil, 0
	}
	kv := m.kv
	n := m.contextLen
	m.kv = nil
	m.contextLen = 0
	m.extracted++
	return kv, n
}

func (m *mockKVCacheDrafter) RestoreKVCache(kv kvcache.KVCacheTensors, contextLen int) {
	m.Reset()
	m.kv = kv
	m.contextLen = contextLen
	m.restoredAt = contextLen
}

func TestGenerate_DraftKVCacheExtractRestore(t *testing.T) {
	backend, err := gobackend.New("")
	require.NoError(t, err)
	defer backend.Finalize()

	const (
		vocabSize = 32
		hiddenDim = 8
	)
	makeKV := func(scope string) *kvcache.KVCache {
		return kvcache.NewKVCache().
			WithOrderedScopes([]string{scope}).
			WithLayerTypes(map[string]attention.LayerType{scope: attention.GlobalLayer}).
			WithMaxSeqLenPerLayerType([]int{64, 64}).
			WithMinSeqLenPerLayerType([]int{8, 8}).
			WithSinkPositions(0)
	}

	store := model.NewStore()
	targetKV := makeKV("/layer_0")
	draftKV := makeKV("/dflash/layer_0/attn")
	specFn, _ := buildKVCacheDependentTarget(targetKV, vocabSize, hiddenDim)

	drafter := &mockKVCacheDrafter{
		mockDrafter: mockDrafter{
			blockSize: 4,
			proposeFn: func(anchor int32, _ int, _ *tensors.Tensor) []int32 {
				return []int32{anchor, (anchor + 1) % vocabSize, (anchor + 2) % vocabSize, (anchor + 3) % vocabSize}
			},
		},
		kvCfg: draftKV,
	}
	defer drafter.Reset()

	gen := generate.New(specFn).
		WithKVCache(targetKV, 1, 4, dtypes.Float32).
		WithMaxLength(20).
		WithStrategy(sample.StrategyGreedy).
		WithDrafter(drafter)
	defer gen.Finalize()

	// Turn 1: capture both target and draft final KV caches via callbacks.
	var (
		savedTargetKV  kvcache.KVCacheTensors
		savedTargetLen int
		savedDraftKV   kvcache.KVCacheTensors
		savedDraftLen  int
	)
	res1, err := gen.Generate(context.Background(), backend, store.RootScope(), []int32{1, 2, 3, 4}, &generate.DecodeOptions{
		MaxNewTokens: 8,
		OnFinalDraftKVCache: func(committed []int32, kv kvcache.KVCacheTensors) bool {
			savedDraftKV = kv
			savedDraftLen = len(committed)
			return true
		},
		OnFinalKVCache: func(committed []int32, kv kvcache.KVCacheTensors) bool {
			savedTargetKV = kv
			savedTargetLen = len(committed)
			return true
		},
	})
	require.NoError(t, err)
	require.NotNil(t, savedTargetKV)
	require.NotNil(t, savedDraftKV)
	assert.Greater(t, savedDraftLen, 0)
	assert.LessOrEqual(t, savedDraftLen, savedTargetLen)
	assert.Equal(t, 1, drafter.extracted)

	// Turn 2: restore target sliced to savedDraftLen + draft restored at exact savedDraftLen!
	initTarget, err := targetKV.SliceTensors(savedTargetKV, savedTargetLen, savedDraftLen)
	require.NoError(t, err)
	for _, ct := range savedTargetKV {
		ct.FinalizeAll()
	}

	turn2Prompt := append(append([]int32(nil), res1.Tokens[:savedDraftLen]...), 10, 11)
	res2, err := gen.Generate(context.Background(), backend, store.RootScope(), turn2Prompt, &generate.DecodeOptions{
		MaxNewTokens:         4,
		InitialKVCache:       initTarget,
		InitialPosition:      savedDraftLen,
		InitialDraftKVCache:  savedDraftKV,
		InitialDraftPosition: savedDraftLen,
	})
	require.NoError(t, err)
	assert.Equal(t, savedDraftLen, res2.CachedPromptTokens)
	assert.Equal(t, savedDraftLen, drafter.restoredAt)

	// Reference uncached run on the exact same Turn 2 prompt must produce identical tokens.
	refRes2, err := gen.Generate(context.Background(), backend, store.RootScope(), turn2Prompt, &generate.DecodeOptions{
		MaxNewTokens: 4,
	})
	require.NoError(t, err)
	assert.Equal(t, refRes2.Tokens, res2.Tokens)
}

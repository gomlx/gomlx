// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package generate_test

import (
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

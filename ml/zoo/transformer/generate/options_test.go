// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package generate_test

import (
	"context"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	_ "github.com/gomlx/gomlx/backends/default"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/stretchr/testify/require"
)

func TestGeneratePrefixReuseAndChunking(t *testing.T) {
	backend, err := compute.New()
	require.NoError(t, err)
	defer backend.Finalize()

	store := model.NewStore()
	kvCfg := kvcache.NewKVCache().
		WithLayout(attention.LayoutBSHD).
		WithSinkPositions(0).
		WithMaxSeqLenPerLayerType([]int{64, 12}).
		WithMinSeqLenPerLayerType([]int{8, 8})

	tm := transformer.New(store.RootScope()).
		WithVocabSize(32).
		WithEmbedDim(16).
		WithNumLayers(2).
		WithNumHeads(2).
		WithNumKVHeads(2).
		WithHeadDim(8).
		WithFFNDim(32).
		WithMaxPosEmbed(64).
		WithCausalMask(true).
		WithLayerTypes([]transformer.LayerType{transformer.GlobalLayer, transformer.LocalLayer}).
		WithSlidingWindow(12)
	tm.KVCache = kvCfg
	tm.PopulateKVCacheConfigs()

	modelFn := generate.KVCacheModelFn(func(scope *model.Scope, newTokens, position *Node, cache kvcache.KVCacheNodes) (*Node, kvcache.KVCacheNodes) {
		tm.Scope = scope.ResetVisited()
		return tm.Forward(newTokens, transformer.CallOptions{
			PositionIds: position,
			Cache:       cache,
		})
	})

	gen := generate.New(modelFn).
		WithKVCache(kvCfg, 2, 8, dtypes.Float32).
		WithMaxLength(48).
		WithStrategy(sample.StrategyGreedy)
	defer gen.Finalize()

	prompt := []int32{1, 5, 9, 2, 7, 11, 3, 8, 13, 4, 6, 10, 15, 14, 12, 16}

	// 1. Baseline: full single-shot prefill + decode (no prefix cache, no chunking).
	baseline, err := gen.Generate(t.Context(), backend, store.RootScope(), prompt, &generate.DecodeOptions{
		MaxNewTokens: 8,
	})
	require.NoError(t, err)
	require.Equal(t, len(prompt), baseline.PromptTokens)
	require.Equal(t, 0, baseline.CachedPromptTokens)
	require.Equal(t, 8, baseline.GeneratedTokens)

	// 2. Chunked prefill (chunk size 6) capturing checkpoints, including across the LocalLayer wrap (12).
	checkpoints := map[int]kvcache.KVCacheTensors{}
	defer func() {
		for _, kv := range checkpoints {
			for _, t := range kv {
				t.FinalizeAll()
			}
		}
	}()

	chunked, err := gen.Generate(t.Context(), backend, store.RootScope(), prompt, &generate.DecodeOptions{
		MaxNewTokens:     8,
		PrefillChunkSize: 6,
		OnKVCacheCheckpoint: func(committedTokens []int32, kv kvcache.KVCacheTensors) {
			n := len(committedTokens)
			compacted, cErr := kvCfg.CompactTensors(kv, n)
			require.NoError(t, cErr)
			if old, ok := checkpoints[n]; ok {
				for _, t := range old {
					t.FinalizeAll()
				}
			}
			checkpoints[n] = compacted
		},
	})
	require.NoError(t, err)
	require.Equal(t, baseline.Tokens, chunked.Tokens, "chunked prefill must be bit-for-bit identical to baseline")
	require.Contains(t, checkpoints, 6)
	require.Contains(t, checkpoints, 12)

	// 3. Prefix reuse from the 12-token checkpoint (exactly at LocalLayer capacity).
	clone12, err := kvCfg.CloneTensors(checkpoints[12])
	require.NoError(t, err)
	resumed12, err := gen.Generate(t.Context(), backend, store.RootScope(), prompt, &generate.DecodeOptions{
		MaxNewTokens:    8,
		InitialKVCache:  clone12,
		InitialPosition: 12,
	})
	require.NoError(t, err)
	require.Equal(t, 12, resumed12.CachedPromptTokens)
	require.Equal(t, baseline.Tokens, resumed12.Tokens, "prefix-reused decode must match baseline bit-for-bit")

	// 4. Slice the 12-token checkpoint down to 5 tokens and resume from 5!
	sliced5, err := kvCfg.SliceTensors(checkpoints[12], 12, 5)
	require.NoError(t, err)
	resumed5, err := gen.Generate(t.Context(), backend, store.RootScope(), prompt, &generate.DecodeOptions{
		MaxNewTokens:    8,
		InitialKVCache:  sliced5,
		InitialPosition: 5,
	})
	require.NoError(t, err)
	require.Equal(t, 5, resumed5.CachedPromptTokens)
	require.Equal(t, baseline.Tokens, resumed5.Tokens, "sliced prefix-reused decode must match baseline bit-for-bit")

	// 5. Per-call stochastic sampling + seed override without recompiling.
	temp := float32(0.8)
	topK := 8
	seed := uint64(12345)
	stoch1, err := gen.Generate(t.Context(), backend, store.RootScope(), prompt[:6], &generate.DecodeOptions{
		MaxNewTokens: 6,
		Temperature:  &temp,
		TopK:         &topK,
		Seed:         &seed,
	})
	require.NoError(t, err)
	stoch2, err := gen.Generate(t.Context(), backend, store.RootScope(), prompt[:6], &generate.DecodeOptions{
		MaxNewTokens: 6,
		Temperature:  &temp,
		TopK:         &topK,
		Seed:         &seed,
	})
	require.NoError(t, err)
	require.Equal(t, stoch1.Tokens, stoch2.Tokens, "same seed must produce identical sampled tokens")

	// 6. Context cancellation stops generation cleanly.
	ctx, cancel := context.WithCancel(t.Context())
	seen := 0
	cancelledRes, err := gen.Generate(ctx, backend, store.RootScope(), prompt[:6], &generate.DecodeOptions{
		MaxNewTokens: 20,
		OnToken: func(tok int) bool {
			seen++
			if seen == 3 {
				cancel()
			}
			return true
		},
	})
	require.NoError(t, err)
	require.True(t, cancelledRes.Cancelled)
	require.Equal(t, 3, cancelledRes.GeneratedTokens)
}

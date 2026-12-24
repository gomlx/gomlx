// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package kvcache

import (
	"testing"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/stretchr/testify/require"
)

func TestCompactAndSliceTensors(t *testing.T) {
	t.Run("BSHD_GlobalAndLocal", func(t *testing.T) {
		cfg := NewKVCache().
			WithLayout(attention.LayoutBSHD).
			WithSinkPositions(0).
			WithMaxSeqLenPerLayerType([]int{1024, 16}).
			WithMinSeqLenPerLayerType([]int{8, 8}).
			WithOrderedScopes([]string{"/layer_0/self_attn", "/layer_1/self_attn"}).
			WithLayerTypes(map[string]attention.LayerType{
				"/layer_0/self_attn": attention.GlobalLayer,
				"/layer_1/self_attn": attention.LocalLayer,
			})

		require.True(t, cfg.IsSliceable(10))
		require.True(t, cfg.IsSliceable(16))
		require.False(t, cfg.IsSliceable(17))
		require.False(t, cfg.HasLinearLayers())
		require.Equal(t, 16, cfg.LocalCacheCap(16))

		kv := cfg.InitializeTensors(1, 2, 4, dtypes.Float32, 32)
		defer finalizeKVTensors(kv)

		// Fill layer_0/key with distinguishable values per token slot s: s*100 + h*10 + d.
		k0 := kv["/layer_0/self_attn"+KeySuffix]
		require.NoError(t, k0.MutableFlatData(func(flatAny any) {
			flat := flatAny.([]float32)
			for s := range 32 {
				for h := range 2 {
					for d := range 4 {
						flat[(s*2+h)*4+d] = float32(s*100 + h*10 + d)
					}
				}
			}
		}))

		// Compact at activeSeqLen=10.
		compacted, err := cfg.CompactTensors(kv, 10)
		require.NoError(t, err)
		defer finalizeKVTensors(compacted)

		ck0 := compacted["/layer_0/self_attn"+KeySuffix]
		require.Equal(t, []int{1, 10, 2, 4}, ck0.Shape().Dimensions)
		vals, err := tensors.CopyFlatData[float32](ck0)
		require.NoError(t, err)
		for s := range 10 {
			for h := range 2 {
				for d := range 4 {
					require.Equal(t, float32(s*100+h*10+d), vals[(s*2+h)*4+d])
				}
			}
		}

		// Slice compacted (10 tokens) down to 6 tokens.
		sliced, err := cfg.SliceTensors(compacted, 10, 6)
		require.NoError(t, err)
		defer finalizeKVTensors(sliced)

		sk0 := sliced["/layer_0/self_attn"+KeySuffix]
		require.Equal(t, []int{1, 6, 2, 4}, sk0.Shape().Dimensions)
		svals, err := tensors.CopyFlatData[float32](sk0)
		require.NoError(t, err)
		for s := range 6 {
			for h := range 2 {
				for d := range 4 {
					require.Equal(t, float32(s*100+h*10+d), svals[(s*2+h)*4+d])
				}
			}
		}

		// Re-pad sliced (6 tokens) back to 32 slots and verify prefix is preserved.
		repadded, err := cfg.PadTensors(sliced, 32)
		require.NoError(t, err)
		defer func() {
			for path, pt := range repadded {
				if pt != sliced[path] {
					pt.FinalizeAll()
				}
			}
		}()
		pk0 := repadded["/layer_0/self_attn"+KeySuffix]
		require.Equal(t, []int{1, 32, 2, 4}, pk0.Shape().Dimensions)
		pvals, err := tensors.CopyFlatData[float32](pk0)
		require.NoError(t, err)
		for s := range 6 {
			for h := range 2 {
				for d := range 4 {
					require.Equal(t, float32(s*100+h*10+d), pvals[(s*2+h)*4+d])
				}
			}
		}
	})

	t.Run("LinearLayer_NotSliceable", func(t *testing.T) {
		cfg := NewKVCache().
			WithLayout(attention.LayoutBSHD).
			WithOrderedScopes([]string{"/layer_0/linear_attn", "/layer_1/self_attn"}).
			WithLayerTypes(map[string]attention.LayerType{
				"/layer_0/linear_attn": attention.LinearLayer,
				"/layer_1/self_attn":   attention.GlobalLayer,
			}).
			WithLinearStateConfig(LinearStateConfig{
				ConvDim:        8,
				ConvKernelSize: 4,
				NumVHeads:      2,
				KeyHeadDim:     4,
				ValueHeadDim:   4,
			})

		require.True(t, cfg.HasLinearLayers())
		require.False(t, cfg.IsSliceable(8))

		kv := cfg.InitializeTensors(1, 2, 4, dtypes.Float32, 32)
		defer finalizeKVTensors(kv)

		// Slicing to shorter prefix must fail for linear layers.
		_, err := cfg.SliceTensors(kv, 8, 4)
		require.Error(t, err)

		// Exact length compaction succeeds (linear state preserved verbatim, global layer compacted).
		compacted, err := cfg.SliceTensors(kv, 8, 8)
		require.NoError(t, err)
		defer finalizeKVTensors(compacted)
		require.Equal(t, []int{1, 3, 8}, compacted["/layer_0/linear_attn"+ConvStateSuffix].Shape().Dimensions)
		require.Equal(t, []int{1, 8, 2, 4}, compacted["/layer_1/self_attn"+KeySuffix].Shape().Dimensions)
	})
}

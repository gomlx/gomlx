// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package sample

import (
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestSampleLogits(t *testing.T) {
	logits := []float32{0.1, 2.5, 1.0, -0.5, 2.4}

	t.Run("Greedy", func(t *testing.T) {
		got := SampleLogits(logits, HostOptions{Strategy: StrategyGreedy})
		require.Equal(t, int32(1), got)
	})

	t.Run("RepeatPenalty", func(t *testing.T) {
		// Penalizing token 1 (2.5 / 2.0 = 1.25) makes token 4 (2.4) win under greedy.
		got := SampleLogits(logits, HostOptions{
			Strategy:      StrategyGreedy,
			RepeatPenalty: 2.0,
			RecentTokens:  []int32{1},
		})
		require.Equal(t, int32(4), got)
	})

	t.Run("TopK_DeterministicSeed", func(t *testing.T) {
		rng1 := rand.New(rand.NewPCG(42, 99))
		rng2 := rand.New(rand.NewPCG(42, 99))
		for range 20 {
			a := SampleLogits(logits, HostOptions{
				Strategy:    StrategyTopK,
				Temperature: 1.0,
				TopK:        2,
				RNG:         rng1,
			})
			b := SampleLogits(logits, HostOptions{
				Strategy:    StrategyTopK,
				Temperature: 1.0,
				TopK:        2,
				RNG:         rng2,
			})
			require.Equal(t, a, b)
			require.True(t, a == 1 || a == 4, "top-2 must only pick token 1 or 4, got %d", a)
		}
	})

	t.Run("TopP_MinP", func(t *testing.T) {
		sharp := []float32{10.0, 0.0, 0.0, 0.0}
		got := SampleLogits(sharp, HostOptions{
			Strategy:    StrategyTopP,
			Temperature: 1.0,
			TopP:        0.5,
			MinP:        0.2,
			RNG:         rand.New(rand.NewPCG(7, 8)),
		})
		require.Equal(t, int32(0), got)
	})
}

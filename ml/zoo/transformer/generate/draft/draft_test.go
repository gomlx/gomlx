// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package draft

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestVerifyGreedy(t *testing.T) {
	// Target argmax predictions at positions 0, 1, 2, 3 are tokens 10, 20, 30, 40.
	makeLogits := func(peaks ...int) [][]float32 {
		out := make([][]float32, len(peaks))
		for i, pk := range peaks {
			row := make([]float32, 50)
			row[pk] = 10.0
			out[i] = row
		}
		return out
	}

	targetLogits := makeLogits(10, 20, 30, 40)

	t.Run("AllAcceptedWithBonus", func(t *testing.T) {
		draftBlock := []int32{5, 10, 20, 30}
		res := VerifyGreedy(draftBlock, targetLogits)
		assert.Equal(t, 3, res.NumDraftAccepted)
		assert.Equal(t, []int32{10, 20, 30, 40}, res.AcceptedTokens)
	})

	t.Run("PartialPrefixAccepted", func(t *testing.T) {
		draftBlock := []int32{5, 10, 20, 99} // mismatches at draft index 3 (pos 2 predicts 30)
		res := VerifyGreedy(draftBlock, targetLogits)
		assert.Equal(t, 2, res.NumDraftAccepted)
		assert.Equal(t, []int32{10, 20, 30}, res.AcceptedTokens)
	})

	t.Run("NoneAcceptedCorrectionOnly", func(t *testing.T) {
		draftBlock := []int32{5, 99, 20, 30} // mismatches immediately (pos 0 predicts 10)
		res := VerifyGreedy(draftBlock, targetLogits)
		assert.Equal(t, 0, res.NumDraftAccepted)
		assert.Equal(t, []int32{10}, res.AcceptedTokens)
	})
}

func TestVerifyStochastic_LosslessDistribution(t *testing.T) {
	// Verify that speculative rejection sampling reproduces the exact target probability
	// distribution p for BOTH full draftProbs (Leviathan et al.) AND nil draftProbs (point-mass).
	logits := []float32{1.2, -0.3, 0.7, 2.0, -1.0}
	wantProbs := targetProbs(logits, sample.StrategyTemperature, 1.0, 0, 0)
	const numSamples = 60000

	t.Run("WithDraftProbs", func(t *testing.T) {
		// Deliberately skewed draft distribution q != p.
		q := []float32{0.50, 0.20, 0.15, 0.10, 0.05}
		rng := rand.New(rand.NewPCG(123, 456))
		counts := make([]int, len(logits))
		targetLogits := [][]float32{logits, logits}
		draftProbs := [][]float32{q}

		for range numSamples {
			// Draw a draft proposal x ~ q.
			x := sampleFromProbs(q, rng)
			res := VerifyStochastic(
				[]int32{0, x}, targetLogits, draftProbs,
				sample.StrategyTemperature, 1.0, 0, 0, rng,
			)
			require.GreaterOrEqual(t, len(res.AcceptedTokens), 1)
			counts[res.AcceptedTokens[0]]++
		}

		for tok, want := range wantProbs {
			got := float64(counts[tok]) / float64(numSamples)
			assert.InDelta(t, float64(want), got, 0.01, "token %d marginal mismatch (with draftProbs)", tok)
		}
	})

	t.Run("WithoutDraftProbs_PointMass", func(t *testing.T) {
		// Deterministic draft proposal (always guesses token 1, low target prob), nil draftProbs.
		// Point-mass rejection sampling must still reproduce exact target distribution p.
		rng := rand.New(rand.NewPCG(789, 1011))
		counts := make([]int, len(logits))
		targetLogits := [][]float32{logits, logits}

		for range numSamples {
			res := VerifyStochastic(
				[]int32{0, 1}, targetLogits, nil,
				sample.StrategyTemperature, 1.0, 0, 0, rng,
			)
			require.GreaterOrEqual(t, len(res.AcceptedTokens), 1)
			counts[res.AcceptedTokens[0]]++
		}

		for tok, want := range wantProbs {
			got := float64(counts[tok]) / float64(numSamples)
			assert.InDelta(t, float64(want), got, 0.01, "token %d marginal mismatch (nil draftProbs)", tok)
		}
	})

	t.Run("TopK_And_TopP", func(t *testing.T) {
		pTopK := targetProbs(logits, sample.StrategyTopK, 1.0, 2, 0)
		// Only top-2 tokens (indices 3 and 0) should have positive mass.
		assert.Greater(t, pTopK[3], float32(0))
		assert.Greater(t, pTopK[0], float32(0))
		assert.Equal(t, float32(0), pTopK[1])
		assert.Equal(t, float32(0), pTopK[2])
		assert.Equal(t, float32(0), pTopK[4])
		assert.InDelta(t, 1.0, float64(pTopK[0]+pTopK[3]), 1e-5)

		pTopP := targetProbs(logits, sample.StrategyTopP, 1.0, 0, 0.6)
		sumP := 0.0
		for _, v := range pTopP {
			sumP += float64(v)
		}
		assert.InDelta(t, 1.0, sumP, 1e-5)
		assert.Greater(t, pTopP[3], float32(0))
	})
}

func TestStats(t *testing.T) {
	var zero Stats
	assert.Equal(t, 0.0, zero.AcceptanceRate())
	assert.Equal(t, 0.0, zero.MeanAcceptedLength())

	s := Stats{
		DraftSteps:     4,
		TokensProposed: 60, // 4 * 15
		TokensAccepted: 18,
	}
	assert.InDelta(t, 0.3, s.AcceptanceRate(), 1e-9)
	assert.InDelta(t, 5.5, s.MeanAcceptedLength(), 1e-9)
	assert.False(t, math.IsNaN(s.AcceptanceRate()))
}

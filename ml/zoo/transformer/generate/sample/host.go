// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package sample

import (
	"math"
	"math/rand/v2"
	"slices"
)

// HostOptions configures host-side sampling from a 1D float32 logits vector.
//
// Host-side sampling allows changing temperature, top-k, top-p, min-p, repeat penalty,
// and random seed per request without recompiling the underlying model graph.
type HostOptions struct {
	Strategy      Strategy
	Temperature   float64
	TopK          int
	TopP          float64
	MinP          float64
	RepeatPenalty float64
	RepeatLastN   int
	RecentTokens  []int32
	RNG           *rand.Rand
}

// SampleLogits samples a single token ID from a vocab-sized float32 logits slice on the host.
//
// The input logits slice is not mutated.
func SampleLogits(logits []float32, opts HostOptions) int32 {
	if len(logits) == 0 {
		return 0
	}

	// Copy logits only when repeat penalty modifies them.
	work := logits
	if opts.RepeatPenalty > 0 && opts.RepeatPenalty != 1.0 && len(opts.RecentTokens) > 0 {
		work = slices.Clone(logits)
		applyRepeatPenalty(work, opts.RecentTokens, opts.RepeatLastN, opts.RepeatPenalty)
	}

	// Greedy fast path: StrategyGreedy or non-positive temperature.
	if opts.Strategy == StrategyGreedy || opts.Temperature <= 0 {
		return argmaxFloat32(work)
	}

	temp := opts.Temperature
	if temp <= 0 {
		temp = 1.0
	}

	// Compute temperature-scaled softmax probabilities.
	n := len(work)
	maxLogit := float64(work[0]) / temp
	for i := 1; i < n; i++ {
		if v := float64(work[i]) / temp; v > maxLogit {
			maxLogit = v
		}
	}

	type cand struct {
		idx  int32
		prob float64
	}

	probs := make([]float64, n)
	var sum float64
	for i := range n {
		p := math.Exp(float64(work[i])/temp - maxLogit)
		probs[i] = p
		sum += p
	}
	if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		return argmaxFloat32(work)
	}
	invSum := 1.0 / sum
	maxProb := 0.0
	for i := range n {
		probs[i] *= invSum
		if probs[i] > maxProb {
			maxProb = probs[i]
		}
	}

	// Filter candidates using min-p, top-k, and top-p when requested.
	minPThresh := 0.0
	if opts.MinP > 0 && opts.MinP < 1.0 {
		minPThresh = opts.MinP * maxProb
	}

	needTopK := (opts.Strategy == StrategyTopK || opts.TopK > 0) && opts.TopK > 0 && opts.TopK < n
	needTopP := (opts.Strategy == StrategyTopP || (opts.TopP > 0 && opts.TopP < 1.0)) && opts.TopP > 0 && opts.TopP < 1.0

	rng := opts.RNG
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	if !needTopK && !needTopP && minPThresh == 0 {
		return sampleCategorical64(probs, rng)
	}

	cands := make([]cand, 0, min(n, 256))
	for i, p := range probs {
		if p < minPThresh {
			continue
		}
		if p > 0 {
			cands = append(cands, cand{idx: int32(i), prob: p})
		}
	}
	if len(cands) == 0 {
		return argmaxFloat32(work)
	}

	// Sort descending by probability (tie-break by lower token ID for determinism).
	slices.SortFunc(cands, func(a, b cand) int {
		if a.prob > b.prob {
			return -1
		}
		if a.prob < b.prob {
			return 1
		}
		if a.idx < b.idx {
			return -1
		}
		if a.idx > b.idx {
			return 1
		}
		return 0
	})

	if needTopK && opts.TopK < len(cands) {
		cands = cands[:opts.TopK]
	}

	if needTopP {
		var cum float64
		cutoff := len(cands)
		for i, c := range cands {
			cum += c.prob
			if cum >= opts.TopP {
				cutoff = i + 1
				break
			}
		}
		cands = cands[:max(cutoff, 1)]
	}

	var keptSum float64
	for _, c := range cands {
		keptSum += c.prob
	}
	if keptSum <= 0 {
		return cands[0].idx
	}

	u := rng.Float64() * keptSum
	var acc float64
	for _, c := range cands {
		acc += c.prob
		if u < acc {
			return c.idx
		}
	}
	return cands[len(cands)-1].idx
}

func applyRepeatPenalty(logits []float32, recent []int32, lastN int, penalty float64) {
	start := 0
	if lastN > 0 && len(recent) > lastN {
		start = len(recent) - lastN
	}
	seen := make(map[int32]struct{}, len(recent)-start)
	for _, tok := range recent[start:] {
		if tok < 0 || int(tok) >= len(logits) {
			continue
		}
		if _, dup := seen[tok]; dup {
			continue
		}
		seen[tok] = struct{}{}
		v := float64(logits[tok])
		if v > 0 {
			logits[tok] = float32(v / penalty)
		} else {
			logits[tok] = float32(v * penalty)
		}
	}
}

func argmaxFloat32(vals []float32) int32 {
	bestIdx := 0
	bestVal := vals[0]
	for i := 1; i < len(vals); i++ {
		if vals[i] > bestVal {
			bestVal = vals[i]
			bestIdx = i
		}
	}
	return int32(bestIdx)
}

func sampleCategorical64(probs []float64, rng *rand.Rand) int32 {
	u := rng.Float64()
	var acc float64
	for i, p := range probs {
		acc += p
		if u < acc {
			return int32(i)
		}
	}
	return int32(len(probs) - 1)
}

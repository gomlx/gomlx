// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package draft

import (
	"math"
	"math/rand/v2"
	"slices"

	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
)

// VerifyResult holds the outcome of verifying a single proposed draft block against
// the target model's logits (or against a teacher token sequence during teacher-forced
// speculative decoding).
type VerifyResult struct {
	// AcceptedTokens contains the accepted continuation tokens AFTER the anchor token,
	// terminated by the correction or bonus token.
	//
	// Length is always in [1, len(draftBlock)] (when len(draftBlock) >= 1):
	//   - AcceptedTokens[:NumDraftAccepted] matches draftBlock[1 : 1+NumDraftAccepted]
	//   - AcceptedTokens[NumDraftAccepted] is the correction token (if a draft token was rejected)
	//     or the bonus token predicted from draftBlock[len(draftBlock)-1] (if all draft tokens matched).
	//
	// Under teacher-forced verification ([VerifyTeacherForced], [VerifyTeacherForcedPreds]),
	// AcceptedTokens contains the teacher tokens to commit into the sequence/KV-cache (falling
	// back to targetPreds at the post-teacher boundary if teacherNext is exhausted mid-block).
	AcceptedTokens []int32

	// NumDraftAccepted is the number of proposed tokens from draftBlock[1:] accepted (0..len(draftBlock)-1).
	NumDraftAccepted int

	// TargetPredictions holds the target model's greedy next-token predictions for the
	// len(AcceptedTokens) committed positions (each conditioned strictly on the verified or
	// teacher-forced prefix). Populated by [VerifyGreedy], [VerifyGreedyPreds],
	// [VerifyTeacherForced], and [VerifyTeacherForcedPreds].
	TargetPredictions []int32

	// NumTeacherMatched is the number of teacher-checked positions in this block where
	// TargetPredictions[i] == teacherNext[i].
	NumTeacherMatched int

	// NumTeacherChecked is the number of positions in this block that had a teacher token
	// available in teacherNext (0..len(AcceptedTokens)).
	NumTeacherChecked int
}

// VerifyGreedyPreds verifies draftBlock (length B >= 1) against precomputed greedy target
// predictions targetPreds (length >= B, where targetPreds[i] = argmax(targetLogits[i])).
//
// This avoids transferring full [B, vocabSize] float32 logits to the host when ArgMax is
// computed on-device during greedy speculative verification.
func VerifyGreedyPreds(draftBlock []int32, targetPreds []int32) VerifyResult {
	blockSize := len(draftBlock)
	if blockSize == 0 || len(targetPreds) < blockSize {
		return VerifyResult{}
	}

	accepted := make([]int32, 0, blockSize)
	numDraftAccepted := 0
	for i := range blockSize - 1 {
		pred := targetPreds[i]
		accepted = append(accepted, pred)
		if pred == draftBlock[i+1] {
			numDraftAccepted++
		} else {
			return VerifyResult{
				AcceptedTokens:    accepted,
				NumDraftAccepted:  numDraftAccepted,
				TargetPredictions: accepted,
			}
		}
	}

	// All blockSize-1 draft tokens matched: also emit the bonus token from the last position.
	bonus := targetPreds[blockSize-1]
	accepted = append(accepted, bonus)
	return VerifyResult{
		AcceptedTokens:    accepted,
		NumDraftAccepted:  numDraftAccepted,
		TargetPredictions: accepted,
	}
}

// VerifyGreedy verifies draftBlock (length B >= 1) against targetLogits (shape [B][vocabSize])
// under greedy decoding.
//
// targetLogits[i] are the target model's next-token logits after seeing draftBlock[0..i].
// The emitted tokens are guaranteed to be bit-for-bit identical to standard autoregressive
// greedy decoding.
func VerifyGreedy(draftBlock []int32, targetLogits [][]float32) VerifyResult {
	blockSize := len(draftBlock)
	if blockSize == 0 || len(targetLogits) < blockSize {
		return VerifyResult{}
	}
	preds := make([]int32, blockSize)
	for i := range blockSize {
		preds[i] = argmaxFloat32(targetLogits[i])
	}
	return VerifyGreedyPreds(draftBlock, preds)
}

// VerifyTeacherForcedPreds verifies draftBlock (length B >= 1) directly against a reference
// teacher token sequence teacherNext while recording exact target-model agreement against
// precomputed greedy predictions targetPreds (length >= B).
//
// Contract:
//   - draftBlock[0] is the teacher-forced anchor token sitting at sequence index s.
//   - teacherNext[i] is the expected teacher token at sequence index s + 1 + i.
//   - targetPreds[i] is the target model's greedy prediction conditioned on draftBlock[0..i].
//
// For each draft position i in [0, B-1) with a teacher token want = teacherNext[i]:
//   - targetPreds[i] is conditioned on draftBlock[0..i] == teacher[s..s+i], so comparing
//     targetPreds[i] == want measures exact single-token teacher-forced parity.
//   - If draftBlock[i+1] == want, the draft token is accepted (NumDraftAccepted++): the target
//     KV cache and captured hidden states at slot s+1+i already hold the exact teacher token,
//     even if targetPreds[i] differed from want due to a floating-point tie-break.
//   - Otherwise (draftBlock[i+1] != want), verification stops at i and emits want as the
//     correction/next-anchor token so the KV cache and hidden states remain exact for the
//     teacher prefix [s..s+i].
//
// If all available draft tokens match teacherNext:
//   - When len(teacherNext) >= B, position B-1 is also checked against teacherNext[B-1] and
//     teacherNext[B-1] is emitted as the next anchor.
//   - When len(teacherNext) < B (including len(teacherNext) == 0, e.g. checking a trailing EOS),
//     targetPreds[len(teacherNext)] is appended as the post-teacher bonus/EOS prediction.
//
// In all non-empty cases, len(AcceptedTokens) == len(TargetPredictions) == 1 + NumDraftAccepted.
func VerifyTeacherForcedPreds(draftBlock []int32, targetPreds []int32, teacherNext []int32) VerifyResult {
	blockSize := len(draftBlock)
	if blockSize == 0 || len(targetPreds) < blockSize {
		return VerifyResult{}
	}

	if len(teacherNext) == 0 {
		pred := targetPreds[0]
		return VerifyResult{
			AcceptedTokens:    []int32{pred},
			NumDraftAccepted:  0,
			TargetPredictions: []int32{pred},
		}
	}

	accepted := make([]int32, 0, blockSize)
	preds := make([]int32, 0, blockSize)
	numDraftAccepted := 0
	numTeacherMatched := 0
	numTeacherChecked := 0

	limit := min(blockSize-1, len(teacherNext))
	for i := range limit {
		want := teacherNext[i]
		pred := targetPreds[i]
		preds = append(preds, pred)
		numTeacherChecked++
		if pred == want {
			numTeacherMatched++
		}
		accepted = append(accepted, want)
		if draftBlock[i+1] == want {
			numDraftAccepted++
		} else {
			return VerifyResult{
				AcceptedTokens:    accepted,
				NumDraftAccepted:  numDraftAccepted,
				TargetPredictions: preds,
				NumTeacherMatched: numTeacherMatched,
				NumTeacherChecked: numTeacherChecked,
			}
		}
	}

	// All checked draft positions matched teacherNext.
	if len(teacherNext) >= blockSize {
		want := teacherNext[blockSize-1]
		pred := targetPreds[blockSize-1]
		preds = append(preds, pred)
		numTeacherChecked++
		if pred == want {
			numTeacherMatched++
		}
		accepted = append(accepted, want)
	} else {
		// Reached the end of teacherNext inside this block: emit the target model's
		// post-teacher prediction (e.g., for trailing EOS verification).
		bonusPred := targetPreds[len(teacherNext)]
		preds = append(preds, bonusPred)
		accepted = append(accepted, bonusPred)
	}

	return VerifyResult{
		AcceptedTokens:    accepted,
		NumDraftAccepted:  numDraftAccepted,
		TargetPredictions: preds,
		NumTeacherMatched: numTeacherMatched,
		NumTeacherChecked: numTeacherChecked,
	}
}

// VerifyTeacherForced verifies draftBlock (length B >= 1) against teacherNext while recording
// target model agreement from targetLogits (shape [B][vocabSize]).
// See [VerifyTeacherForcedPreds] for the exact verification contract.
func VerifyTeacherForced(draftBlock []int32, targetLogits [][]float32, teacherNext []int32) VerifyResult {
	blockSize := len(draftBlock)
	if blockSize == 0 || len(targetLogits) < blockSize {
		return VerifyResult{}
	}
	preds := make([]int32, blockSize)
	for i := range blockSize {
		preds[i] = argmaxFloat32(targetLogits[i])
	}
	return VerifyTeacherForcedPreds(draftBlock, preds, teacherNext)
}

// VerifyStochastic performs lossless speculative rejection sampling (Leviathan et al., 2023)
// for a draft block of length B against targetLogits (shape [B][vocabSize]).
//
// For StrategyGreedy (or temperature <= 0 with StrategyTemperature), this delegates to [VerifyGreedy].
//
// For stochastic strategies (Temperature, TopK, TopP):
//   - If draftProbs is non-nil (length B-1, each slice of length vocabSize), draft token x = draftBlock[i+1]
//     is accepted with probability min(1, p_i(x) / q_i(x)). On rejection, a replacement token is
//     sampled from the normalized residual distribution max(0, p_i - q_i).
//   - If draftProbs is nil (deterministic proposals, e.g., DFlash2), the proposal is treated as a
//     point-mass distribution q_i = delta_x: token x is accepted with probability p_i(x), and on
//     rejection a replacement token is sampled from p_i with x zeroed out and renormalized by
//     1 - p_i(x). This preserves the exact target marginal distribution p_i losslessly.
func VerifyStochastic(
	draftBlock []int32,
	targetLogits [][]float32,
	draftProbs [][]float32,
	strategy sample.Strategy,
	temperature float64,
	topK int,
	topP float64,
	rng *rand.Rand,
) VerifyResult {
	if strategy == sample.StrategyGreedy || (strategy == sample.StrategyTemperature && temperature <= 0) {
		return VerifyGreedy(draftBlock, targetLogits)
	}
	blockSize := len(draftBlock)
	if blockSize == 0 || len(targetLogits) < blockSize {
		return VerifyResult{}
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(0, 0))
	}

	accepted := make([]int32, 0, blockSize)
	numDraftAccepted := 0
	for i := range blockSize - 1 {
		p := targetProbs(targetLogits[i], strategy, temperature, topK, topP)
		x := int(draftBlock[i+1])
		px := float64(0)
		if x >= 0 && x < len(p) {
			px = float64(p[x])
		}

		var q []float32
		if draftProbs != nil && i < len(draftProbs) {
			q = draftProbs[i]
		}

		if q != nil {
			qx := float64(0)
			if x >= 0 && x < len(q) {
				qx = float64(q[x])
			}
			var acceptProb float64
			if qx <= 0 {
				if px > 0 {
					acceptProb = 1.0
				}
			} else {
				acceptProb = math.Min(1.0, px/qx)
			}
			if rng.Float64() < acceptProb {
				accepted = append(accepted, draftBlock[i+1])
				numDraftAccepted++
				continue
			}
			// Sample from normalized residual max(0, p - q).
			correction := sampleResidual(p, q, rng)
			accepted = append(accepted, correction)
			return VerifyResult{
				AcceptedTokens:   accepted,
				NumDraftAccepted: numDraftAccepted,
			}
		}

		// Point-mass proposal (draftProbs == nil): accept with prob p(x), else sample from p \ {x}.
		if rng.Float64() < px {
			accepted = append(accepted, draftBlock[i+1])
			numDraftAccepted++
			continue
		}
		correction := sampleExcluding(p, x, rng)
		accepted = append(accepted, correction)
		return VerifyResult{
			AcceptedTokens:   accepted,
			NumDraftAccepted: numDraftAccepted,
		}
	}

	// All draft tokens accepted: sample bonus token from target distribution at last position.
	pLast := targetProbs(targetLogits[blockSize-1], strategy, temperature, topK, topP)
	bonus := sampleFromProbs(pLast, rng)
	accepted = append(accepted, bonus)
	return VerifyResult{
		AcceptedTokens:   accepted,
		NumDraftAccepted: numDraftAccepted,
	}
}

func argmaxFloat32(logits []float32) int32 {
	if len(logits) == 0 {
		return 0
	}
	bestIdx := 0
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestIdx = i
		}
	}
	return int32(bestIdx)
}

// targetProbs converts raw logits into a normalized probability distribution according to the
// configured sampling strategy, temperature, top-k, and top-p.
func targetProbs(logits []float32, strategy sample.Strategy, temperature float64, topK int, topP float64) []float32 {
	n := len(logits)
	probs := make([]float32, n)
	if n == 0 {
		return probs
	}

	invTemp := 1.0
	if temperature > 0 {
		invTemp = 1.0 / temperature
	}

	// Apply temperature scaling and softmax in float64 for numerical stability.
	scaled := make([]float64, n)
	maxVal := math.Inf(-1)
	for i, v := range logits {
		sv := float64(v) * invTemp
		scaled[i] = sv
		if sv > maxVal {
			maxVal = sv
		}
	}

	// Optional Top-K filtering (before softmax, matching sample.TopK).
	if strategy == sample.StrategyTopK && topK > 0 && topK < n {
		type idxVal struct {
			idx int
			val float64
		}
		items := make([]idxVal, n)
		for i, v := range scaled {
			items[i] = idxVal{idx: i, val: v}
		}
		slices.SortFunc(items, func(a, b idxVal) int {
			if a.val > b.val {
				return -1
			}
			if a.val < b.val {
				return 1
			}
			return 0
		})
		for i := topK; i < n; i++ {
			scaled[items[i].idx] = math.Inf(-1)
		}
	}

	sumExp := 0.0
	expVals := make([]float64, n)
	for i, v := range scaled {
		if math.IsInf(v, -1) {
			continue
		}
		e := math.Exp(v - maxVal)
		expVals[i] = e
		sumExp += e
	}
	if sumExp <= 0 {
		probs[argmaxFloat32(logits)] = 1.0
		return probs
	}

	// Optional Top-P (nucleus) filtering.
	if strategy == sample.StrategyTopP && topP > 0 && topP < 1.0 {
		type idxProb struct {
			idx  int
			prob float64
		}
		items := make([]idxProb, n)
		for i, e := range expVals {
			items[i] = idxProb{idx: i, prob: e / sumExp}
		}
		slices.SortFunc(items, func(a, b idxProb) int {
			if a.prob > b.prob {
				return -1
			}
			if a.prob < b.prob {
				return 1
			}
			return 0
		})
		cum := 0.0
		keptSum := 0.0
		for i, it := range items {
			if i > 0 && cum >= topP {
				break
			}
			probs[it.idx] = float32(it.prob)
			cum += it.prob
			keptSum += it.prob
		}
		if keptSum > 0 {
			inv := float32(1.0 / keptSum)
			for i := range probs {
				probs[i] *= inv
			}
		}
		return probs
	}

	invSum := 1.0 / sumExp
	for i, e := range expVals {
		probs[i] = float32(e * invSum)
	}
	return probs
}

func sampleFromProbs(probs []float32, rng *rand.Rand) int32 {
	if len(probs) == 0 {
		return 0
	}
	u := rng.Float64()
	cum := 0.0
	lastPositive := 0
	for i, p := range probs {
		if p > 0 {
			lastPositive = i
			cum += float64(p)
			if u < cum {
				return int32(i)
			}
		}
	}
	return int32(lastPositive)
}

func sampleResidual(p, q []float32, rng *rand.Rand) int32 {
	n := len(p)
	res := make([]float64, n)
	sum := 0.0
	for i := range n {
		qi := float64(0)
		if i < len(q) {
			qi = float64(q[i])
		}
		diff := float64(p[i]) - qi
		if diff > 0 {
			res[i] = diff
			sum += diff
		}
	}
	if sum <= 0 {
		return sampleFromProbs(p, rng)
	}
	u := rng.Float64() * sum
	cum := 0.0
	lastPositive := 0
	for i, r := range res {
		if r > 0 {
			lastPositive = i
			cum += r
			if u < cum {
				return int32(i)
			}
		}
	}
	return int32(lastPositive)
}

func sampleExcluding(p []float32, exclude int, rng *rand.Rand) int32 {
	sum := 0.0
	for i, v := range p {
		if i != exclude && v > 0 {
			sum += float64(v)
		}
	}
	if sum <= 0 {
		// Degenerate case: p put ~100% mass on exclude.
		return int32(exclude)
	}
	u := rng.Float64() * sum
	cum := 0.0
	lastPositive := 0
	for i, v := range p {
		if i == exclude || v <= 0 {
			continue
		}
		lastPositive = i
		cum += float64(v)
		if u < cum {
			return int32(i)
		}
	}
	return int32(lastPositive)
}

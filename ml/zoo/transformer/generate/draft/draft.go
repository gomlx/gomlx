// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package draft defines the model-agnostic speculative (draft) decoding interface,
// lossless block verification / rejection sampling, and telemetry statistics used by
// [github.com/gomlx/gomlx/ml/zoo/transformer/generate.Generator].
//
// Concrete drafter architectures — such as DFlash / DFlash2 block-diffusion drafters in
// [github.com/gomlx/gomlx/ml/zoo/transformer/dflash] — implement [Drafter] and plug into
// [github.com/gomlx/gomlx/ml/zoo/transformer/generate.Generator.WithDrafter].
package draft

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
)

// Drafter proposes multi-token continuation blocks for speculative decoding.
//
// Implementations may be standalone small autoregressive models, hidden-state-conditioned
// block-diffusion models (such as DFlash / DFlash2), or prompt-lookup / n-gram drafters.
//
// Contract with the verification loop:
//   - On each speculative step, the target model has already committed tokens at positions
//     [0, position) in its KV cache, and anchorToken is the last verified token sitting at
//     0-based sequence index position (not yet fed into the target model).
//   - contextHidden (if non-nil) contains the target model's captured intermediate hidden states
//     for the newly committed tokens strictly preceding position (shape [1, newContextLen, hiddenDim]):
//     on the first call after prefill it holds the prompt hidden states; on subsequent calls it
//     holds the hidden states of the newly accepted tokens from the immediately preceding
//     verification pass.
//   - Propose returns a candidateBlock of length BlockSize() where candidateBlock[0] == anchorToken
//     and candidateBlock[1:] are the BlockSize()-1 speculated continuation tokens.
type Drafter interface {
	// BlockSize returns the total number of tokens verified in each target forward pass:
	// 1 anchor token followed by BlockSize()-1 speculated tokens. Must be >= 2.
	BlockSize() int

	// Reset clears any sequence-specific state (such as draft KV caches) before starting
	// a new generation sequence.
	Reset()

	// Propose produces a candidate block of length BlockSize() starting with anchorToken at index 0.
	//
	// Parameters:
	//   - backend: compute backend used to execute any draft model graphs.
	//   - anchorToken: the last verified token ID (batch size 1).
	//   - position: 0-based sequence position of anchorToken (number of preceding verified tokens).
	//   - contextHidden: newly committed target-model hidden states strictly preceding position
	//     (shape [1, newContextLen, hiddenDim]), or nil if the target model does not capture hidden
	//     states. The caller retains ownership of contextHidden and may finalize it after Propose returns.
	//
	// Returns:
	//   - candidateBlock: slice of length BlockSize() with candidateBlock[0] == anchorToken.
	//   - draftProbs: optional per-position draft probability distributions of length BlockSize()-1
	//     (each slice of length vocabSize) for stochastic rejection sampling. May be nil (for greedy
	//     verification or deterministic block proposals such as DFlash2, which still preserve the exact
	//     target distribution under point-mass rejection sampling).
	Propose(
		backend compute.Backend,
		anchorToken int32,
		position int,
		contextHidden *tensors.Tensor,
	) (candidateBlock []int32, draftProbs [][]float32, err error)
}

// FixedContextHiddenDrafter is an optional interface implemented by [Drafter]s (such as
// [github.com/gomlx/gomlx/ml/zoo/transformer/dflash.Drafter]) that can consume unsliced
// fixed-shape [1, BlockSize, hiddenDim] verify hidden states directly on-device and mask out
// any trailing uncommitted slots beyond anchorPosition.
//
// When a Drafter implements this interface and returns true, the speculative decode loop skips
// host-side hidden-state slicing (eliminating D2H+H2D copies and enabling a single fixed-shape
// draft graph / CUDA Graph across all verify steps regardless of numCommitted).
type FixedContextHiddenDrafter interface {
	AcceptsUnslicedContextHidden() bool
}

// TokenDrafter is an optional interface implemented by autoregressive [Drafter]s (such as
// Dory2.0 self-speculative loop_draft or small draft LLMs) that consume verified token IDs
// directly rather than target-model intermediate hidden states.
type TokenDrafter interface {
	// Prefill initializes the drafter's internal caches with the prompt token IDs [p_0..p_{L-1}].
	Prefill(backend compute.Backend, promptTokens []int32) error

	// Commit informs the drafter how many tokens of the immediately preceding Propose
	// candidateBlock were accepted/committed by the target model (1 <= numCommitted <= BlockSize(),
	// where candidateBlock[0] is always committed). Called after verification, before the next Propose.
	Commit(numCommitted int)
}

// KVCacheDrafter is an optional interface implemented by stateful [Drafter]s (such as
// [github.com/gomlx/gomlx/ml/zoo/transformer/dflash.Drafter]) that maintain a persistent
// KV cache which can be extracted for prefix caching and restored before generation.
type KVCacheDrafter interface {
	// KVCacheConfig returns the drafter's KV cache configuration (scopes, layer types, layout).
	KVCacheConfig() *kvcache.KVCache

	// ContextLen returns the number of leading target-model tokens currently reflected
	// in the drafter's persistent KV cache (0 if empty).
	ContextLen() int

	// IsSliceable reports whether a draft KV cache snapshot captured at contextLen tokens
	// can be losslessly rewound (sliced) to any shorter prefix 0 < prefixLen <= contextLen.
	// For sliding-window drafters, this returns false once the draft ring buffer may have
	// wrapped (contextLen > SlidingWindow).
	IsSliceable(contextLen int) bool

	// CompactSeqLen returns the number of persistent sequence slots to retain when compacting
	// a draft KV cache snapshot captured at contextLen tokens (excluding any ephemeral draft
	// block tail slots).
	CompactSeqLen(contextLen int) int

	// TargetSeqLen returns the minimum sequence tensor length expected by the drafter when
	// restoring a cached draft KV for an upcoming generation of total length targetSeqLen.
	TargetSeqLen(targetSeqLen int) int

	// ExtractKVCache detaches and returns ownership of the drafter's live KV cache tensors
	// along with their contextLen, resetting the drafter's internal state.
	// Returns (nil, 0) if the drafter has no cached KV tensors.
	ExtractKVCache() (kv kvcache.KVCacheTensors, contextLen int)

	// RestoreKVCache installs pre-populated KV cache tensors covering the first contextLen
	// target tokens (taking ownership of kv and finalizing any previously held draft KV).
	RestoreKVCache(kv kvcache.KVCacheTensors, contextLen int)
}

// Stats records speculative decoding efficiency metrics for the most recent generation call.
type Stats struct {
	// DraftSteps is the number of draft+verify iterations executed.
	DraftSteps int
	// TokensProposed is the total number of speculated tokens proposed (excluding anchor tokens).
	TokensProposed int
	// TokensAccepted is the total number of speculated tokens accepted by the target model
	// (or by the teacher sequence during teacher-forced speculative verification),
	// excluding the mandatory correction/bonus token emitted at every verification step.
	TokensAccepted int
	// AcceptedPerPos records how many times draft position i (0-based, length BlockSize()-1)
	// was accepted across all steps in the most recent generation call.
	AcceptedPerPos []int
	// TeacherTokensMatched is the number of teacher-forced positions where the target model's
	// greedy prediction matched the teacher token (0 when teacher forcing is disabled).
	TeacherTokensMatched int
	// TeacherTokensTotal is the total number of teacher-forced positions checked against
	// the teacher token sequence (0 when teacher forcing is disabled).
	TeacherTokensTotal int
}

// AcceptanceRate returns the fraction of proposed draft tokens accepted (in [0, 1]),
// or 0 if no draft tokens were proposed.
func (s Stats) AcceptanceRate() float64 {
	if s.TokensProposed <= 0 {
		return 0
	}
	return float64(s.TokensAccepted) / float64(s.TokensProposed)
}

// MeanAcceptedLength returns the average number of tokens committed per target verify step
// (including the mandatory correction/bonus token, so always >= 1.0 when DraftSteps > 0).
func (s Stats) MeanAcceptedLength() float64 {
	if s.DraftSteps <= 0 {
		return 0
	}
	return float64(s.TokensAccepted+s.DraftSteps) / float64(s.DraftSteps)
}

// TeacherMatchRate returns the fraction of teacher-checked positions where the target model's
// prediction matched the teacher token (in [0, 1]), or 0 if teacher forcing was not used.
func (s Stats) TeacherMatchRate() float64 {
	if s.TeacherTokensTotal <= 0 {
		return 0
	}
	return float64(s.TeacherTokensMatched) / float64(s.TeacherTokensTotal)
}

// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package linear

import (
	"github.com/gomlx/compute"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/nn"
)

const (
	// DefaultChunkSize is the default chunk size for scalar-decay and non-decay recurrences
	// (Simple Linear Attention, Mamba-2/SSD, DeltaNet, Gated DeltaNet).
	DefaultChunkSize = nn.DefaultLinearAttentionChunkSize

	// DefaultChannelDecayChunkSize is the default chunk size for channel-wise decay recurrences
	// (GLA, KDA), keeping the exact overflow-free [C, C, Dk] intra-chunk factor compact.
	DefaultChannelDecayChunkSize = nn.DefaultLinearAttentionChannelDecayChunkSize

	// DefaultMaxUnrollChunks is the default maximum static chunk count automatically unrolled by
	// [Builder] when [Builder.WithUnrollChunks] is not explicitly set. Unrolling small static chunk
	// counts (e.g., seqLen <= 256 for DefaultChunkSize = 64) eliminates the axis-0 Transpose copies
	// required by graph.While, lets dead-code elimination prune chunk-0 zero-state matmuls and
	// unused final-state updates, and enables full CUDA Graph capture on static shapes.
	DefaultMaxUnrollChunks = 4
)

// CoreOptions configures the stateless [Core] linear attention / gated delta rule computation.
type CoreOptions struct {
	// LogDecay (g) is the optional log-space decay factor (values must be <= 0; state is scaled by exp(g)).
	// Supported shapes:
	//   - nil: no decay (Simple Linear Attention or un-gated DeltaNet).
	//   - [B, S, H]: scalar decay per head (Mamba-2 / SSD or Gated DeltaNet).
	//   - [B, S, H, Dk]: channel-wise decay per key dimension (GLA or KDA).
	LogDecay *Node

	// Beta is the optional delta-rule update gate shaped [B, S, H] (typically in (0, 1)).
	//   - nil: disables the delta erasure rule (Simple Linear Attention, Mamba-2/SSD, GLA),
	//     skipping the WY/UT triangular matrix solve for ~2x lower FLOPs.
	//   - non-nil: enables the surgical delta rule S_t = decay(S_{t-1})(I - beta_t k_t k_t^T) + beta_t k_t v_t^T
	//     (DeltaNet, Gated DeltaNet, KDA).
	Beta *Node

	// InitialState is the optional initial recurrent state shaped [B, H, Dk, Dv].
	// If nil, starts from a zero state.
	InitialState *Node

	// UseQKL2Norm applies L2 normalization along head_k_dim (with eps=1e-6 in Float32) to query and key.
	UseQKL2Norm bool

	// QueryScale scales queries by this factor. If 0, defaults to 1 / sqrt(Dk).
	// Set to a negative value (e.g. -1) to disable query scaling (scale = 1.0).
	QueryScale float64

	// ChunkSize sets the chunk length along the sequence axis for chunkwise execution.
	// Must be a power of 2 >= 2 (e.g., 16, 32, 64).
	// If <= 0, defaults to DefaultChunkSize (64) for scalar/no decay and DefaultChannelDecayChunkSize (16)
	// for channel-wise decay.
	ChunkSize int

	// UnrollChunks, when true (and sequence length is static), unrolls the inter-chunk scan at
	// graph-build time instead of emitting a graph.While loop. This enables reverse-mode autodiff
	// (core/autodiff.Gradient) through Core during training.
	// Ignored when sequence length is dynamic (which always uses graph.While).
	UnrollChunks bool

	// TiledKVHeads controls how Q and K heads are expanded when numVHeads > numKHeads:
	//   - false (default, HuggingFace / FLA): interleaved [k0, k0, ..., k1, k1, ...] via RepeatInterleaveHeads.
	//   - true (llama.cpp / GGUF): tiled [k0, k1, ..., k0, k1, ...] via RepeatTileHeads.
	TiledKVHeads bool

	// SkipFinalState, when true, allows fused backends to omit computing/writing finalState
	// (returning nil for finalState). Used by [Builder] when state output is not requested.
	SkipFinalState bool

	// SkipDecomposedVJP, when true, skips building the decomposed alternate graph for VJP
	// when the backend supports FusedLinearAttention (used during inference to avoid dead
	// subgraph construction overhead).
	SkipDecomposedVJP bool

	// QuantizedMatmuls is an optional optimization hint passed to FusedLinearAttention
	// allowing backends to use dynamic quantized matmuls where beneficial.
	QuantizedMatmuls bool
}

// Core computes linear attention or the (gated) delta rule over pre-projected tensors by
// delegating to [nn.LinearAttention] with BSHD layout.
//
// Inputs (BSHD layout):
//   - query: [B, S, numKHeads, Dk]
//   - key:   [B, S, numKHeads, Dk]
//   - value: [B, S, numVHeads, Dv] (numVHeads must be a positive multiple of numKHeads)
//
// All recurrence math runs in Float32 (or Float64 for Float64 inputs) for numerical stability;
// the output is cast back to query's original dtype while finalState is returned with shape
// [B, numVHeads, Dk, Dv] (or nil when opts.SkipFinalState is true).
func Core(query, key, value *Node, opts CoreOptions) (output, finalState *Node) {
	return nn.LinearAttention(query, key, value, compute.AttentionAxesLayoutBSHD, &nn.LinearAttentionConfig{
		LogDecay:          opts.LogDecay,
		Beta:              opts.Beta,
		InitialState:      opts.InitialState,
		UseQKL2Norm:       opts.UseQKL2Norm,
		QueryScale:        opts.QueryScale,
		TiledKVHeads:      opts.TiledKVHeads,
		ReturnFinalState:  !opts.SkipFinalState,
		QuantizedMatmuls:  opts.QuantizedMatmuls,
		ChunkSize:         opts.ChunkSize,
		UnrollChunks:      opts.UnrollChunks,
		SkipDecomposedVJP: opts.SkipDecomposedVJP,
	})
}

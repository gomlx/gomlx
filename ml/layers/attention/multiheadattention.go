// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package attention implements multi-head attention and related utilities.
//
// The multi-head attention implements one attention layer, as described in the paper
// "Attention Is All You Need" (https://arxiv.org/abs/1706.03762), with some of the
// modern extensions.
//
// See MultiHeadAttention to create a builder for the the attention layer.
package attention

import (
	"math"
	"reflect"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
	"github.com/gomlx/gomlx/ml/layers/norm"
	"github.com/gomlx/gomlx/ml/layers/regularizer"
	"github.com/gomlx/gomlx/ml/model"
	. "github.com/gomlx/gomlx/support/exceptions"
)

// This file contains all parts of the layers.MultiHeadAttention implementation.

// MultiHeadAttentionBuilder is a helper to build a multi-head-attention computation.
// Create it with MultiHeadAttention, set the desired parameters, and when all is set, call Done.
type MultiHeadAttentionBuilder struct {
	scope             *model.Scope
	g                 *Graph
	query, key, value *Node
	numHeads          int
	numKVHeads        int // 0 means same as numHeads (standard MHA).
	keyQueryDim       int
	valueDim          int
	outputDim         int

	innerKeyAxes, innerQueryAxes int
	attentionShape               shapes.Shape

	useProjectionBias bool
	dropoutRate       *Node

	// layout records the internal layout used for the attention core.
	// Defaults to LayoutBSHD (Dense projections produce [batch, seq, heads, dim]).
	layout AxesLayout

	// Mask related attributes.
	keyMask, queryMask *Node
	queryKeyMatrixMask *Node
	useCausalMask      bool

	position *Node // Position as a graph node (scalar int32) for graph caching

	// Positional Encoder to be used, e.g: RoPE.
	positionalEncoder pos.Encoder

	// useQKVProjection replaces separate Dense Q/K/V projections with a single fused
	// QKVProjection (one large matmul + split). Only valid for self-attention.
	useQKVProjection bool

	useTransposedWeights bool
	slidingWindow        int

	withQKRMSNorm bool
	qkNormEpsilon float64

	preProjected bool

	scoreSoftCap  float64
	queryKeyScale float64

	// useFusion gates the fused SDPA path in Core; default true (set in constructor).
	useFusion bool

	// querySeqLen and keyValueSeqLen are optional per-batch actual sequence lengths (int32 [B])
	// threaded into the fused SDPA config for padding masking. Mutually exclusive with queryKeyMatrixMask.
	querySeqLen    *Node
	keyValueSeqLen *Node

	// attentionBias is an optional additive attention-score bias [B,H,Sq,Skv] (ALiBi /
	// relative-position). Distinct from UseProjectionBias. Threaded to CoreOptions.AttentionBias.
	attentionBias *Node

	// outputGate is an optional pre-sigmoid gate tensor shaped [batch, <query_elements>, numHeads*valueDim].
	// When set, the flattened attention output is multiplied by Sigmoid(outputGate) before the final output projection
	// (used by Qwen3.5 gated attention).
	outputGate *Node
}

// MultiHeadAttention defines a multi-head attention layers, as described in [1], plus some modern extensions.
//
// It takes query, key, and value and project them numHead times, to a headDim sized embeddings.
// Then it uses the dot-product of query and key as weights, and returns a softmax sum
// of value, for each head.
//
// Typical shapes:
//
// - query: `[batch_size, <query_elements>, inputQueryDim]`.
// - key: `[batch_size, <num_key/value_elements>, inputKeyDim]`.
// - value: `[batch_size, <num_key/value_elements>, inputValueDim]`.
//
// It returns a builder object that can be further configured.
// When finished configuring, call [MultiHeadAttentionBuilder.Done] to get the output, a node of shape
// `[batch_size, <num_queries>, inputValueDim]`.
//
// Notice it's common to use key=values, and even query=keys=values. For instance for
// encoding text, one may use the input sequence as all 3 (query, key and value).
//
// The function returns a MultiHeadAttentionBuilder that can be further configured,
// and the resulting Node is returned when MultiHeadAttentionBuilder.Done is called.
// Alternatively one can call MultiHeadAttentionBuilder.DoneWithCoefficients, in which
// case it returns both the updated state and the attention coefficients.
//
// Example:
//
//	positionEncoder := pos.NewRoPE(10000.0)
//	for layer := range numLayers {
//		scope := scope.In("layer_%d", layer)
//		// Use x for the source of query/key/values (self-attention).
//		x := attention.MultiHeadAttention(scope, x, x, x, numHeads, headDim).
//		    WithPositionalEncoder(positionEncoder)
//		logits := attention.Done()
//		...  // normalization, residual connection, etc.
//	}
//
// [1] "Attention Is All You Need", https://arxiv.org/abs/1706.03762, by Ashish Vaswani, Noam Shazeer,
// Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin.
func MultiHeadAttention(scope *model.Scope, query, key, value *Node, numHeads int, headDim int) *MultiHeadAttentionBuilder {
	g := query.Graph()

	queryShape := query.Shape()
	keyShape := key.Shape()
	valueShape := value.Shape()
	if queryShape.Rank() < 3 {
		Panicf("query rank is %d (shape=%s), but MultiHeadAttention requires at least rank 3",
			queryShape.Rank(), queryShape)
	}
	if keyShape.Rank() < 3 {
		Panicf("key rank is %d (shape=%s), but MultiHeadAttention requires at least rank 3",
			keyShape.Rank(), keyShape)
	}
	if valueShape.Rank() < 3 {
		Panicf("value rank is %d (shape=%s), but MultiHeadAttention requires at least rank 3",
			valueShape.Rank(), valueShape)
	}
	if keyShape.DType != valueShape.DType || !keyShape.DType.IsFloat() || !queryShape.DType.IsFloat() {
		Panicf("key and value must have the same float dtype and query must be float, instead got shapes key=%s, query=%s, value=%s",
			keyShape, queryShape, valueShape)
	}
	if !reflect.DeepEqual(keyShape.Dimensions[:keyShape.Rank()-1], valueShape.Dimensions[:valueShape.Rank()-1]) {
		Panicf("key and value shapes must be the same up to the one-before-last axis, instead got shapes key=%s, value=%s",
			keyShape, valueShape)
	}
	b := &MultiHeadAttentionBuilder{
		scope:             scope.In("MultiHeadAttention"),
		g:                 g,
		query:             query,
		key:               key,
		value:             value,
		outputDim:         valueShape.Dimensions[valueShape.Rank()-1],
		numHeads:          numHeads,
		valueDim:          headDim,
		keyQueryDim:       headDim,
		innerKeyAxes:      keyShape.Rank() - 2,
		innerQueryAxes:    queryShape.Rank() - 2,
		useProjectionBias: true,
		layout:            LayoutBSHD,
		useFusion:         true,
	}
	b.buildAttentionShape()
	return b
}

// effectiveNumKVHeads returns numKVHeads if set, or numHeads for standard MHA.
func (b *MultiHeadAttentionBuilder) effectiveNumKVHeads() int {
	if b.numKVHeads > 0 {
		return b.numKVHeads
	}
	return b.numHeads
}

// WithNumKVHeads sets the number of key/value heads for Grouped Query Attention (GQA).
//
// When numKVHeads < numHeads, each group of numHeads/numKVHeads query heads shares the
// same key/value head. This reduces the KV projection and KV cache size while retaining
// most of the quality of full multi-head attention.
//
// Special cases:
//   - numKVHeads == numHeads: standard multi-head attention (MHA), the default.
//   - numKVHeads == 1: multi-query attention (MQA), all query heads share one KV head.
//
// numHeads must be divisible by numKVHeads. This method is incompatible with
// UseQKVProjection when query == key == value and numKVHeads != numHeads,
// since the fused QKV path assumes equal head counts for Q and KV.
func (b *MultiHeadAttentionBuilder) WithNumKVHeads(numKVHeads int) *MultiHeadAttentionBuilder {
	if numKVHeads <= 0 {
		Panicf("MultiHeadAttention: numKVHeads (%d) must be positive", numKVHeads)
	}
	if b.numHeads%numKVHeads != 0 {
		Panicf("MultiHeadAttention: numHeads (%d) must be divisible by numKVHeads (%d)", b.numHeads, numKVHeads)
	}
	if b.useQKVProjection && numKVHeads != b.numHeads {
		Panicf("MultiHeadAttention: SetNumKVHeads(%d) is incompatible with UseQKVProjection (numHeads=%d); "+
			"use separate projections instead", numKVHeads, b.numHeads)
	}
	b.numKVHeads = numKVHeads
	return b
}

// WithKeyQueryDim allows finer configuration on the dimension of the projection used for the
// query/key pairs for each head. It defaults to the value given by `headDim`.
func (b *MultiHeadAttentionBuilder) WithKeyQueryDim(keyQueryDim int) *MultiHeadAttentionBuilder {
	b.keyQueryDim = keyQueryDim
	return b
}

// WithValueHeadDim allows finer configuration on the dimension of the projection used for the
// value for each head. It defaults to the value given by `headDim`.
func (b *MultiHeadAttentionBuilder) WithValueHeadDim(valueDim int) *MultiHeadAttentionBuilder {
	b.valueDim = valueDim
	return b
}

// WithOutputDim defines the output dimension of the final projection, from the flattened
// attention heads.
//
// It defaults to the value of the last dimension of `values` passed as input
// (`inputValueDim`).
func (b *MultiHeadAttentionBuilder) WithOutputDim(outputDim int) *MultiHeadAttentionBuilder {
	b.outputDim = outputDim
	return b
}

// UseProjectionBias defines whether to use a bias term on the final output projection.
// Default is true.
func (b *MultiHeadAttentionBuilder) UseProjectionBias(useProjectionBias bool) *MultiHeadAttentionBuilder {
	b.useProjectionBias = useProjectionBias
	return b
}

// WithDropout defines how much dropout to use in the attention coefficients calculation.
//
// If set to nil to disable it (the default). Values <= 0 are a no-op, and values > 1 are invalid.
//
// The dropout rate is a *Node, since it can be set dynamically if needed.
//
// Notice: Dropout is rarely used in modern transformer models, and it prevents fusion (flash attention).
// See discussion:
// https://www.reddit.com/r/LocalLLaMA/comments/1pntkme/day_8_21_days_of_building_a_small_language_model/
func (b *MultiHeadAttentionBuilder) WithDropout(rate *Node) *MultiHeadAttentionBuilder {
	b.dropoutRate = rate
	return b
}

// WithPosition sets the position of the input sequence in the generated sequence.
// This is used by positional encoders (like RoPE) to compute the correct positional indices.
func (b *MultiHeadAttentionBuilder) WithPosition(position *Node) *MultiHeadAttentionBuilder {
	b.position = position
	return b
}

// WithRoPE enables Rotary Position Embeddings on query and key projections.
// baseFreq is typically 10000.0 (default from RoFormer paper).
// RoPE is applied after projections and works with both training and generation modes.
//
// Deprecated: Use WithPositionalEncoder, passing a pos.RoPE instead.
func (b *MultiHeadAttentionBuilder) WithRoPE(baseFreq float64) *MultiHeadAttentionBuilder {
	b.positionalEncoder = pos.NewRoPE(baseFreq)
	return b
}

// WithPositionalEncoder sets a positional encoder to use.
//
// Note: Only pos.QKEncoder is actually called. A pos.PreEncoder is ignored, since they should be applied
// before the first MultiHeadAttention layer.
func (b *MultiHeadAttentionBuilder) WithPositionalEncoder(encoder pos.Encoder) *MultiHeadAttentionBuilder {
	b.positionalEncoder = encoder
	return b
}

// UseQKVProjection replaces the three separate Dense projections for query, key, and value
// with a single fused QKVProjection (one large matmul followed by split).
//
// This is only valid for self-attention where query, key, and value are the same node.
// Use SelfAttention() or pass the same node for all three to MultiHeadAttention().
//
// The fused weight is stored under the "qkv" scope scope. This uses different variable
// names than the default separate projections (query/dense, key/dense, value/dense), so
// existing checkpoints using separate projections are not compatible.
func (b *MultiHeadAttentionBuilder) UseQKVProjection() *MultiHeadAttentionBuilder {
	if b.query != b.key || b.key != b.value {
		Panicf("MultiHeadAttention: UseQKVProjection requires self-attention (query, key, and value must be the same node)")
	}
	if b.keyQueryDim != b.valueDim {
		Panicf("MultiHeadAttention: UseQKVProjection requires keyQueryDim == valueDim (got %d != %d); "+
			"QKVProjection uses a single keyValueDim for both key and value projections",
			b.keyQueryDim, b.valueDim)
	}
	if b.numKVHeads > 0 && b.numKVHeads != b.numHeads {
		Panicf("MultiHeadAttention: UseQKVProjection is not supported with GQA (numKVHeads=%d != numHeads=%d); "+
			"use separate projections instead", b.numKVHeads, b.numHeads)
	}
	b.useQKVProjection = true
	return b
}

// UseTransposedWeights configures the builder to assume the query, key, value, and output projection weights
// are stored transposed (as [out_features, in_features]).
func (b *MultiHeadAttentionBuilder) UseTransposedWeights(transposed bool) *MultiHeadAttentionBuilder {
	b.useTransposedWeights = transposed
	return b
}

// WithPreProjected configures the builder to assume the query, key, and value inputs are already projected,
// so they don't need to be projected again internally.
func (b *MultiHeadAttentionBuilder) WithPreProjected(preProjected bool) *MultiHeadAttentionBuilder {
	b.preProjected = preProjected
	return b
}

// WithQKRMSNorm applies RMSNorm to the query and key projections before attention (used by models like Gemma 2 and Gemma 3).
func (b *MultiHeadAttentionBuilder) WithQKRMSNorm(epsilon float64) *MultiHeadAttentionBuilder {
	b.withQKRMSNorm = true
	b.qkNormEpsilon = epsilon
	return b
}

// WithSlidingWindow sets the sliding window size for local attention.
// When > 0, it restricts the maximum distance between query and key tokens that can be attended to.
// This is used for sliding window attention architectures (like Gemma 3 sliding layers).
func (b *MultiHeadAttentionBuilder) WithSlidingWindow(window int) *MultiHeadAttentionBuilder {
	b.slidingWindow = window
	return b
}

// WithScoreSoftCap sets the soft cap for the attention score computation.
// When set to > 0, the attention scores are capped using tanh: cap * tanh(scores / cap) (see [nn.SoftCap]).
func (b *MultiHeadAttentionBuilder) WithScoreSoftCap(cap float64) *MultiHeadAttentionBuilder {
	b.scoreSoftCap = cap
	return b
}

// WithQueryKeyScale overrides the default scaling factor (1 / sqrt(keyQueryDim)) for the attention scores.
func (b *MultiHeadAttentionBuilder) WithQueryKeyScale(scale float64) *MultiHeadAttentionBuilder {
	b.queryKeyScale = scale
	return b
}

// WithFusion controls whether the backend fused scaled-dot-product-attention path may be used.
// Default is true. When false, Core always takes the decomposed path (useful for debugging or
// for configs the fused kernel does not support). GOMLX_FUSION is a separate global override.
func (b *MultiHeadAttentionBuilder) WithFusion(enabled bool) *MultiHeadAttentionBuilder {
	b.useFusion = enabled
	return b
}

// WithSeqLens supplies per-batch actual sequence lengths (int32 [B] nodes) for padding masking.
// Both querySeqLen and keyValueSeqLen must be set together, or both nil; passing exactly one
// non-nil argument panics. Mutually exclusive with an explicit query/key matrix mask.
func (b *MultiHeadAttentionBuilder) WithSeqLens(querySeqLen, keyValueSeqLen *Node) *MultiHeadAttentionBuilder {
	if b.queryKeyMatrixMask != nil || b.keyMask != nil || b.queryMask != nil {
		Panicf("MultiHeadAttention: WithSeqLens is mutually exclusive with an explicit mask " +
			"(WithMask/WithKeyMask/WithQueryMask/WithQueryKeyMatrixMask); pass padding via seqlens only")
	}
	if (querySeqLen == nil) != (keyValueSeqLen == nil) {
		Panicf("MultiHeadAttention: WithSeqLens requires both querySeqLen and keyValueSeqLen, or neither")
	}
	b.querySeqLen = querySeqLen
	b.keyValueSeqLen = keyValueSeqLen
	return b
}

// WithAttentionBias supplies an additive attention-score bias [B,H,Sq,Skv] (ALiBi /
// relative-position), threaded to CoreOptions.AttentionBias.
// It is DISTINCT from UseProjectionBias (the Q/K/V dense bias).
// The default is nil, which disables it.
func (b *MultiHeadAttentionBuilder) WithAttentionBias(bias *Node) *MultiHeadAttentionBuilder {
	b.attentionBias = bias
	return b
}

// WithOutputGate configures an optional gating tensor applied via Sigmoid(gate) element-wise to the
// flattened attention output right before the final output linear projection (used by Qwen3.5).
// Expected shape matches the flattened attention output: [batch, <query_elements>, numHeads*valueDim].
func (b *MultiHeadAttentionBuilder) WithOutputGate(gate *Node) *MultiHeadAttentionBuilder {
	b.outputGate = gate
	return b
}

// DoneWithCoefficients or Done should be called after all optional settings are configured.
// It returns both the attention output and the attention coefficients (matrix) used.
//
// Because coefficients are requested, the decomposed attention path is used (no fused
// SDPA op) so that the coefficient matrix is available. This may make the graph run
// significantly slower in some cases.
// Use Done instead when coefficients are not needed to allow the fused path.
//
// `output` will be shaped `[batch_size, <query_elements>, output_dim]`, where `output_dim`
// can be configured by `SetOutputDim`.
//
// `coefficients` is shaped `[batch_size, <query_elements>, <num_heads>, <key_elements>]`
// with the attention weights (from 0 to 1).
func (b *MultiHeadAttentionBuilder) DoneWithCoefficients() (attentionOutput, attentionCoefficients *Node) {
	return b.doneInternal(true)
}

// Done should be called after all optional settings are configured.
// It returns the attention output shaped `[batch_size, <query_elements>, output_dim]`,
// where `output_dim` can be configured by `SetOutputDim`.
// Use DoneWithCoefficients if the attention coefficients are also needed.
func (b *MultiHeadAttentionBuilder) Done() (output *Node) {
	output, _ = b.doneInternal(false)
	return output
}

// doneInternal contains the shared implementation for Done and DoneWithCoefficients.
// When wantCoefficients is true the decomposed path is used so that coefficients are
// available; when false the fused SDPA op is attempted and coefficients is nil.
func (b *MultiHeadAttentionBuilder) doneInternal(wantCoefficients bool) (attentionOutput, attentionCoefficients *Node) {
	if g := b.query.Graph(); g.AnnotationsEnabled() && b.scope != nil {
		defer b.scope.PushProfileScope(g, "attention")()
	}
	if b.layout != LayoutBSHD {
		Panicf("MultiHeadAttention only supports LayoutBSHD, got %s", b.layout)
	}
	seqAxis := b.layout.SeqAxis()

	// Flatten inner axes to a single sequence axis before projection.
	// This turns [batch, q1, q2, ..., inputDim] into [batch, q_flat, inputDim].
	flatQuery, flatKey, flatValue := b.query, b.key, b.value
	needsUnflatten := b.innerKeyAxes > 1 || b.innerQueryAxes > 1
	if needsUnflatten {
		flatQuery = DynamicReshape(b.query, DimensionSpecFor(b.query, 0), InferredDim(), StaticDim(b.query.Shape().Dim(-1)))
		flatKey = DynamicReshape(b.key, DimensionSpecFor(b.key, 0), InferredDim(), StaticDim(b.key.Shape().Dim(-1)))
		flatValue = DynamicReshape(b.value, DimensionSpecFor(b.value, 0), InferredDim(), StaticDim(b.value.Shape().Dim(-1)))
	}

	kvHeads := b.effectiveNumKVHeads()
	var projectedQuery, projectedKey, projectedValue *Node

	if b.preProjected {
		batchSpecQ := DimensionSpecFor(flatQuery, 0)
		seqSpecQ := DimensionSpecFor(flatQuery, 1)
		batchSpecKV := DimensionSpecFor(flatKey, 0)
		seqSpecKV := DimensionSpecFor(flatKey, 1)
		projectedQuery = DynamicReshape(flatQuery, batchSpecQ, seqSpecQ, StaticDim(b.numHeads), StaticDim(b.keyQueryDim))
		projectedKey = DynamicReshape(flatKey, batchSpecKV, seqSpecKV, StaticDim(kvHeads), StaticDim(b.keyQueryDim))
		projectedValue = DynamicReshape(flatValue, batchSpecKV, seqSpecKV, StaticDim(kvHeads), StaticDim(b.valueDim))
	} else {
		if b.useQKVProjection {
			projectedQuery, projectedKey, projectedValue = b.qkvProject(flatQuery)
		} else {
			projectedKey = b.dense(b.scope.In("key"), flatKey, b.useProjectionBias, kvHeads, b.keyQueryDim)
			projectedQuery = b.dense(b.scope.In("query"), flatQuery, b.useProjectionBias, b.numHeads, b.keyQueryDim)
			projectedValue = b.dense(b.scope.In("value"), flatValue, b.useProjectionBias, kvHeads, b.valueDim)
		}
	}

	if b.withQKRMSNorm {
		projectedQuery = norm.RMSNorm(b.scope.Shared("query"), projectedQuery).WithEpsilon(b.qkNormEpsilon).WithNormalizationAxes(-1).WithScaleOffset(1.0).Done()
		projectedKey = norm.RMSNorm(b.scope.Shared("key"), projectedKey).WithEpsilon(b.qkNormEpsilon).WithNormalizationAxes(-1).WithScaleOffset(1.0).Done()
	}

	// Apply positional encoding (e.g. RoPE) if enabled.
	// Applied before KV cache so that rotated embeddings are cached.
	// projectedQuery/Key shape: [batch, seq, heads, dim] (BSHD layout).
	if b.positionalEncoder != nil {
		qkEncoder, ok := b.positionalEncoder.(pos.QKEncoder)
		if ok {
			seqDimSpec := DimensionSpecFor(projectedQuery, seqAxis)
			var posIndices *Node
			if b.position != nil {
				posIndices = pos.DynamicSequentialPositions(b.g, b.position, seqDimSpec)
			} else {
				posIndices = pos.DynamicSequentialPositions(b.g, ScalarZero(b.g, dtypes.Int32), seqDimSpec)
			}
			projectedQuery, projectedKey = qkEncoder.EncodeQK(projectedQuery, projectedKey, posIndices, seqAxis)
		}
	}

	// Build the mask before any flattening, since buildMask uses the original attentionShape.
	// Mask shape: [batch, <query_elements>, num_heads, <key_elements>] (or broadcastable to it)
	mask := b.buildAttentionMask()

	// Flatten the mask to match the now-flat Q/K/V when inner axes > 1.
	if needsUnflatten && mask != nil {
		mask = DynamicReshape(mask,
			DimensionSpecFor(mask, 0),
			DimensionSpecFor(projectedQuery, seqAxis),
			DimensionSpecFor(mask, 1+b.innerQueryAxes),
			DimensionSpecFor(projectedKey, seqAxis))
	}

	scale := 1.0 / math.Sqrt(float64(b.keyQueryDim))
	if b.queryKeyScale != 0 {
		scale = b.queryKeyScale
	}

	// Pass causal to Core only when no mask was constructed above.
	// When sliding window or KV cache is active, causal masking is already folded into mask.
	useCausalMask := b.useCausalMask && mask == nil
	querySeqLen, kvSeqLen := b.querySeqLen, b.keyValueSeqLen
	if mask != nil && (querySeqLen != nil || kvSeqLen != nil) {
		// Core requires AttentionMask and QuerySeqLen/KVSeqLen to be mutually exclusive;
		// fold padding seqlens into the internal mask (e.g. from WithSlidingWindow).
		padMask := buildSeqLenPaddingMask(projectedQuery, projectedKey, b.layout, querySeqLen, kvSeqLen)
		mask = LogicalAnd(mask, padMask)
		querySeqLen, kvSeqLen = nil, nil
	}
	// Support mixed-precision KV caches (e.g., Float32 model activations with Float16/BFloat16
	// pre-projected KV cache tensors): cast query (and float mask/bias) to the KV cache dtype
	// so fused SDPA runs natively in the cache dtype, then cast attentionOutput back to the
	// query's original dtype before output gating and the output projection.
	origDType := projectedQuery.DType()
	kvDType := projectedKey.DType()
	sdpaQuery := projectedQuery
	sdpaValue := projectedValue
	sdpaMask := mask
	sdpaBias := b.attentionBias
	if sdpaValue.DType() != kvDType {
		sdpaValue = ConvertDType(sdpaValue, kvDType)
	}
	if sdpaQuery.DType() != kvDType {
		sdpaQuery = ConvertDType(sdpaQuery, kvDType)
		if sdpaMask != nil && sdpaMask.DType() != dtypes.Bool && sdpaMask.DType() != kvDType {
			sdpaMask = ConvertDType(sdpaMask, kvDType)
		}
		if sdpaBias != nil && sdpaBias.DType() != kvDType {
			sdpaBias = ConvertDType(sdpaBias, kvDType)
		}
	}

	attentionOutput, attentionCoefficients = Core(sdpaQuery, projectedKey, sdpaValue, b.layout, CoreOptions{
		DisableFusion: !b.useFusion,

		Scale:            scale,
		WantCoefficients: wantCoefficients,
		ScoreSoftCap:     b.scoreSoftCap,

		AttentionMask: sdpaMask,
		UseCausalMask: useCausalMask,
		QuerySeqLen:   querySeqLen,
		KVSeqLen:      kvSeqLen,
		AttentionBias: sdpaBias,

		Scope:       b.scope,
		DropoutRate: b.dropoutRate,
	})

	if attentionOutput.DType() != origDType {
		attentionOutput = ConvertDType(attentionOutput, origDType)
	}

	// Merge [numHeads, valueDim] into one axis and unflatten query inner dims if needed.
	// attentionOutput: [batch, q_flat, heads, value_dim] -> [batch, <query_elements>, numHeads*valueDim]
	// This is a no-op reshape when there are no extra inner axes to unflatten.
	specs := make([]DimensionSpec, b.query.Rank())
	for i := 0; i < b.query.Rank()-1; i++ {
		specs[i] = DimensionSpecFor(b.query, i)
	}
	specs[b.query.Rank()-1] = StaticDim(b.numHeads * b.valueDim)
	attentionOutput = DynamicReshape(attentionOutput, specs...)

	// Unflatten coefficients back to original inner axis structure when needed.
	if wantCoefficients && needsUnflatten {
		// attentionCoefficients: [batch, q_flat, heads, k_flat] -> [batch, <query_inner>, heads, <key_inner>]
		attentionCoefficients = DynamicReshape(attentionCoefficients, b.attentionDimensionSpecs()...)
	}

	// Apply optional output gate before the final projection (e.g. Qwen3.5 attn_output_gate).
	if b.outputGate != nil {
		attentionOutput = Mul(attentionOutput, Sigmoid(b.outputGate))
	}

	// Final shape: `[batch, <query_elements>, outputDim]`
	attentionOutput = b.dense(b.scope.In("output"), attentionOutput, b.useProjectionBias, b.outputDim)
	return attentionOutput, attentionCoefficients
}

// dense executes a Dense projection layer.
// If UseTransposedWeights() has been called, it uses DenseWithLayout with DenseLayoutOutputsInput
// for PyTorch's default transposed weight schema ([outDim, inDim]).
func (b *MultiHeadAttentionBuilder) dense(scope *model.Scope, x *Node, useBias bool, outputDims ...int) *Node {
	if !b.useTransposedWeights {
		return layers.Dense(scope, x, useBias, outputDims...)
	}
	return layers.DenseWithLayout(scope, x, compute.DenseLayoutOutputsInput, useBias, outputDims...)
}

// qkvProject performs a fused QKV projection using a single weight matrix.
// x has shape [batch, seq, inFeatures]. Returns projectedQuery, projectedKey, projectedValue
// each shaped [batch, seq, numHeads, headDim] matching the BSHD layout.
func (b *MultiHeadAttentionBuilder) qkvProject(x *Node) (projectedQuery, projectedKey, projectedValue *Node) {
	g := x.Graph()
	qkvScope := b.scope.In("qkv")
	dtype := x.DType()
	inFeatures := x.Shape().Dim(-1)
	queryDim := b.numHeads * b.keyQueryDim
	keyValueDim := b.numHeads * b.valueDim

	// Single fused weight: [inFeatures, queryDim + 2*keyValueDim].
	wQKVVar := qkvScope.VariableWithShape("weights_qkv", shapes.Make(dtype, inFeatures, queryDim+2*keyValueDim))
	if regularizer := regularizer.FromScope(qkvScope); regularizer != nil {
		regularizer(g, wQKVVar)
	}
	wQKV := wQKVVar.NodeValue(g)

	// Separate biases for Q, K, V (always enabled, matching the separate Dense path
	// which hardcodes useBias=true for Q/K/V projections).
	biasQ := qkvScope.VariableWithShape("biases_q", shapes.Make(dtype, queryDim)).NodeValue(g)
	biasK := qkvScope.VariableWithShape("biases_k", shapes.Make(dtype, keyValueDim)).NodeValue(g)
	biasV := qkvScope.VariableWithShape("biases_v", shapes.Make(dtype, keyValueDim)).NodeValue(g)

	// QKVProjection expects [..., inFeatures] and returns [..., dim] flat outputs.
	// With x=[batch, seq, inFeatures], outputs are [batch, seq, queryDim] etc.
	q, k, v := QKVProjection(x, wQKV, biasQ, biasK, biasV, queryDim, keyValueDim)

	// Reshape from [batch, seq, numHeads*headDim] to [batch, seq, numHeads, headDim].
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	projectedQuery = DynamicReshape(q, batchSpec, seqSpec, StaticDim(b.numHeads), StaticDim(b.keyQueryDim))
	projectedKey = DynamicReshape(k, batchSpec, seqSpec, StaticDim(b.numHeads), StaticDim(b.keyQueryDim))
	projectedValue = DynamicReshape(v, batchSpec, seqSpec, StaticDim(b.numHeads), StaticDim(b.valueDim))
	return
}

// buildAttentionShape returns the shape of the attention coefficients and mask, and sets it to b.attentionShape.
// attentionShape is `[batch, <query_elements>, num_heads, <key_elements>]`.
func (b *MultiHeadAttentionBuilder) buildAttentionShape() {
	// Determine effective key length
	keyLen := b.key.Shape().Dimensions[1]

	finalDims := make([]int, 2+b.innerQueryAxes+b.innerKeyAxes)
	pos := 0
	finalDims[pos] = b.key.Shape().Dimensions[0] // batch
	pos += 1
	copy(finalDims[pos:], b.query.Shape().Dimensions[1:1+b.innerQueryAxes]) // <query_elements>
	pos += b.innerQueryAxes
	finalDims[pos] = b.numHeads
	pos += 1
	// Use effective key length
	finalDims[pos] = keyLen
	// Copy remaining inner key axes if any (though typically innerKeyAxes == 1)
	if b.innerKeyAxes > 1 {
		copy(finalDims[pos+1:], b.key.Shape().Dimensions[2:1+b.innerKeyAxes])
	}

	isDynamic := false
	for _, d := range finalDims {
		if d == shapes.DynamicDim {
			isDynamic = true
			break
		}
	}
	if isDynamic {
		axisNames := make([]string, len(finalDims))
		axisNames[0] = b.key.Shape().AxisName(0)
		for i := range b.innerQueryAxes {
			axisNames[1+i] = b.query.Shape().AxisName(1 + i)
		}
		// heads axis is static / anonymous ("")
		axisNames[1+b.innerQueryAxes+1] = b.key.Shape().AxisName(1)
		for i := 2; i < 1+b.innerKeyAxes; i++ {
			axisNames[1+b.innerQueryAxes+i] = b.key.Shape().AxisName(i)
		}
		b.attentionShape = shapes.MakeDynamic(b.key.DType(), finalDims, axisNames)
	} else {
		b.attentionShape = shapes.Make(b.key.DType(), finalDims...)
	}
}

// attentionDimensionSpecs returns the DimensionSpec list for `[batch, <query_elements>, num_heads, <key_elements>]`,
// supporting both static and dynamic dimensions.
func (b *MultiHeadAttentionBuilder) attentionDimensionSpecs() []DimensionSpec {
	specs := make([]DimensionSpec, 0, 2+b.innerQueryAxes+b.innerKeyAxes)
	specs = append(specs, DimensionSpecFor(b.key, 0))
	for i := range b.innerQueryAxes {
		specs = append(specs, DimensionSpecFor(b.query, 1+i))
	}
	specs = append(specs, StaticDim(b.numHeads))
	for i := range b.innerKeyAxes {
		specs = append(specs, DimensionSpecFor(b.key, 1+i))
	}
	return specs
}

// SelfAttention is a convenience wrapper for MultiHeadAttention where query, key, and value
// are all the same tensor (self-attention).
//
// This is equivalent to calling MultiHeadAttention(scope, x, x, x, numHeads, headDim).
// Returns a builder that can be further configured with methods like WithKVCache, WithRoPE,
// UseCausalMask, etc.
//
// Example usage for training:
//
//	output := attention.SelfAttention(scope, x, numHeads, headDim).
//	    UseCausalMask().
//	    Dropout(0.1).
//	    Done()
func SelfAttention(scope *model.Scope, x *Node, numHeads int, headDim int) *MultiHeadAttentionBuilder {
	return MultiHeadAttention(scope, x, x, x, numHeads, headDim)
}

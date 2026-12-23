// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package dflash implements the DFlash and DFlash2 block-diffusion speculative decoding
// draft model architectures (such as Meta's Muse-Glimmer-1.5-30B-NVFP4-assistant /
// DFlash2DraftModel) in GoMLX.
//
// Unlike autoregressive draft models that predict tokens sequentially one-by-one, DFlash
// denoises an entire block of [anchor, MASK, ..., MASK] tokens in a single parallel
// non-causal forward pass conditioned on fused intermediate hidden states from the target
// model (injected directly into each draft layer's KV cache).
//
// DFlash2 extends DFlash with two optional components configured on [Model]:
//   - Grouped dynamic causal convolutions ([Model.WithConv]) wrapping each attention and MLP
//     sublayer to exchange local context within the draft block without losing block parallelism.
//   - A low-rank bilinear candidate selector ([Model.WithCandidateSelector]) that re-ranks the
//     top-K unary candidates sequentially using predecessor/successor codebooks to eliminate
//     suffix decay across the proposed block.
//
// Use [NewDrafter] to wrap a [Model] as a [draft.Drafter] for use with
// [github.com/gomlx/gomlx/ml/zoo/transformer/generate.Generator.WithDrafter].
package dflash

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
	"github.com/gomlx/gomlx/ml/layers/norm"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/exceptions"
)

// Model configures and builds the computation graph for a DFlash or DFlash2 block-diffusion
// draft model.
//
// Variable scope layout (under Model.Scope):
//   - fc/dense/weights:                              target hidden-state fusion projection (no bias)
//   - hidden_norm/rms_norm/scale:                    RMSNorm applied after fc
//   - token_embed/embeddings:                        token embeddings (when SharedEmbedFn is nil)
//   - layer_<i>/input_norm/rms_norm/scale:           pre-attention RMSNorm
//   - layer_<i>/attention_conv/{base_kernel,kernel_projection/dense/{weights,biases}}: DFlash2 conv (when ConvKernelSize > 0)
//   - layer_<i>/self_attn/MultiHeadAttention/{query,key,value,output}/dense/weights (+ query/key rms_norm/scale when UseQKNorm)
//   - layer_<i>/post_attention_norm/rms_norm/scale:  pre-MLP RMSNorm
//   - layer_<i>/mlp_conv/{base_kernel,kernel_projection/dense/{weights,biases}}:       DFlash2 conv (when ConvKernelSize > 0)
//   - layer_<i>/mlp/{gate_proj,up_proj,down_proj}/dense/weights:                     SwiGLU FFN
//   - final_norm/rms_norm/scale:                     final RMSNorm
//   - output/dense/weights:                          LM head projection (when SharedLMHeadFn is nil)
//   - candidate_selector/{predecessor_codebook,successor_codebook,hidden_projection/dense/weights}: DFlash2 selector (when SelectorRank > 0)
type Model struct {
	Scope *model.Scope

	// Core transformer dimensions (mirroring DFlash2DraftModel config.json).
	VocabSize        int
	HiddenSize       int
	TargetHiddenSize int // Defaults to HiddenSize when 0.
	IntermediateSize int
	NumLayers        int
	NumHeads         int
	NumKVHeads       int // Defaults to NumHeads when 0.
	HeadDim          int // Defaults to HiddenSize/NumHeads when 0.
	SlidingWindow    int // 0 disables sliding-window masking.
	RMSNormEps       float64
	RMSNormOffset    float64
	Activation       activation.Type
	UseBias          bool
	UseQKNorm        bool
	TransposedWeights bool
	DType            dtypes.DType
	NormDType        dtypes.DType

	posEncoder pos.Encoder

	// DFlash / DFlash2 configuration (mirroring dflash_config).
	BlockSize      int
	MaskTokenID    int32
	TargetLayerIDs []int
	ConvKernelSize int // 0 disables grouped dynamic causal conv (DFlash v1).
	ConvGroupSize  int
	SelectorRank   int // 0 disables low-rank candidate selector (DFlash v1 / greedy unary).
	SelectorTopK   int

	// Optional shared target embeddings and LM head callbacks.
	// When set, these reuse the target model's token embedding / vocabulary head instead of
	// creating standalone tables under Model.Scope.
	SharedEmbedFn  func(scope *model.Scope, tokens *Node) *Node
	SharedLMHeadFn func(scope *model.Scope, hidden *Node) *Node

	// useWrappingScatter switches updateDraftKVCache's dynamic path to circular ScatterUpdate.
	useWrappingScatter bool

	// KVCache stores the draft model's persistent projected target-context KVs.
	KVCache *kvcache.KVCache
}

// New creates a DFlash / DFlash2 draft model builder with sensible defaults matching
// Qwen3-style DFlash2 checkpoints (SiLU, RMSNorm eps=1e-5, QK-norm enabled, no bias, BSHD KV cache).
func New(scope *model.Scope) *Model {
	return &Model{
		Scope:         scope,
		RMSNormEps:    1e-5,
		RMSNormOffset: 0.0,
		Activation:    activation.TypeSilu,
		UseBias:       false,
		UseQKNorm:     true,
		DType:         dtypes.Float32,
		NormDType:     dtypes.InvalidDType,
		BlockSize:     16,
		KVCache:       kvcache.NewKVCache().WithLayout(attention.LayoutBSHD).WithSinkPositions(0),
	}
}

// WithVocabSize sets the vocabulary size.
func (m *Model) WithVocabSize(size int) *Model {
	m.VocabSize = size
	return m
}

// WithHiddenSize sets the draft model hidden dimension.
func (m *Model) WithHiddenSize(dim int) *Model {
	m.HiddenSize = dim
	return m
}

// WithTargetHiddenSize sets the per-layer hidden dimension of the target model.
// If unset (0), defaults to HiddenSize.
func (m *Model) WithTargetHiddenSize(dim int) *Model {
	m.TargetHiddenSize = dim
	return m
}

// WithIntermediateSize sets the SwiGLU FFN intermediate dimension.
func (m *Model) WithIntermediateSize(dim int) *Model {
	m.IntermediateSize = dim
	return m
}

// WithNumLayers sets the number of draft transformer layers (e.g. 5 for Muse Glimmer 1.5 DFlash2).
func (m *Model) WithNumLayers(n int) *Model {
	m.NumLayers = n
	return m
}

// WithNumHeads sets the number of query attention heads per draft layer.
func (m *Model) WithNumHeads(n int) *Model {
	m.NumHeads = n
	return m
}

// WithNumKVHeads sets the number of key/value heads for GQA (0 defaults to NumHeads).
func (m *Model) WithNumKVHeads(n int) *Model {
	m.NumKVHeads = n
	return m
}

// WithHeadDim sets the attention head dimension (0 defaults to HiddenSize/NumHeads).
func (m *Model) WithHeadDim(dim int) *Model {
	m.HeadDim = dim
	return m
}

// WithSlidingWindow sets the sliding attention window size (e.g. 2048; 0 disables sliding window).
func (m *Model) WithSlidingWindow(window int) *Model {
	m.SlidingWindow = window
	return m
}

// WithRMSNormEps sets the epsilon for all RMSNorm layers (default 1e-5).
func (m *Model) WithRMSNormEps(eps float64) *Model {
	m.RMSNormEps = eps
	return m
}

// WithRMSNormOffset sets the offset added to RMSNorm scale weights (default 0.0).
func (m *Model) WithRMSNormOffset(offset float64) *Model {
	m.RMSNormOffset = offset
	return m
}

// WithRoPE configures Rotary Position Embedding with the given base frequency (e.g. 500000.0).
func (m *Model) WithRoPE(baseFreq float64) *Model {
	m.posEncoder = pos.NewRoPE(baseFreq)
	return m
}

// WithPositionalEncoder sets a custom positional encoder (e.g. RoPE with scaling).
func (m *Model) WithPositionalEncoder(enc pos.Encoder) *Model {
	m.posEncoder = enc
	return m
}

// WithActivation sets the SwiGLU gate activation function (default SiLU).
func (m *Model) WithActivation(act activation.Type) *Model {
	m.Activation = act
	return m
}

// WithBias toggles linear projection bias (default false).
func (m *Model) WithBias(useBias bool) *Model {
	m.UseBias = useBias
	return m
}

// WithQKNorm toggles QK RMSNorm on attention queries and keys (default true).
func (m *Model) WithQKNorm(useQKNorm bool) *Model {
	m.UseQKNorm = useQKNorm
	return m
}

// WithTransposedWeights configures linear weights to use PyTorch/HF [out, in] layout.
func (m *Model) WithTransposedWeights(transposed bool) *Model {
	m.TransposedWeights = transposed
	return m
}

// WithDType sets the primary model compute and weight dtype.
func (m *Model) WithDType(dt dtypes.DType) *Model {
	m.DType = dt
	return m
}

// WithNormDType sets an explicit dtype for RMSNorm scale variables (e.g. Float32 with BF16 weights).
func (m *Model) WithNormDType(dt dtypes.DType) *Model {
	m.NormDType = dt
	return m
}

// WithBlockSize sets the draft block size (1 anchor + BlockSize-1 masked tokens; e.g. 16).
func (m *Model) WithBlockSize(blockSize int) *Model {
	m.BlockSize = blockSize
	return m
}

// WithMaskTokenID sets the vocabulary ID used to fill masked draft positions [1..BlockSize-1].
func (m *Model) WithMaskTokenID(maskTokenID int32) *Model {
	m.MaskTokenID = maskTokenID
	return m
}

// WithTargetLayerIDs sets the 0-based target model layer indices tapped for feature fusion
// (e.g. [1, 13, 25, 37, 49]).
func (m *Model) WithTargetLayerIDs(layerIDs []int) *Model {
	m.TargetLayerIDs = append([]int(nil), layerIDs...)
	return m
}

// WithConv enables DFlash2 grouped dynamic causal convolutions around each attention and MLP
// sublayer (e.g. kernelSize=2, groupSize=16). Passing kernelSize=0 disables dynamic convolutions.
func (m *Model) WithConv(kernelSize, groupSize int) *Model {
	m.ConvKernelSize = kernelSize
	m.ConvGroupSize = groupSize
	return m
}

// WithCandidateSelector enables DFlash2's low-rank candidate selector (e.g. rank=256, topK=16).
// Passing rank=0 disables the selector and falls back to independent unary argmax per position.
func (m *Model) WithCandidateSelector(rank, topK int) *Model {
	m.SelectorRank = rank
	m.SelectorTopK = topK
	return m
}

// WithSharedEmbedFn configures a callback that produces token embeddings [B, S, HiddenSize]
// from the target model's embedding table instead of allocating a separate embedding table.
func (m *Model) WithSharedEmbedFn(fn func(scope *model.Scope, tokens *Node) *Node) *Model {
	m.SharedEmbedFn = fn
	return m
}

// WithSharedLMHeadFn configures a callback that projects final hidden states [B, S, HiddenSize]
// into vocabulary logits [B, S, VocabSize] using the target model's LM head.
func (m *Model) WithSharedLMHeadFn(fn func(scope *model.Scope, hidden *Node) *Node) *Model {
	m.SharedLMHeadFn = fn
	return m
}

// WithKVCache overrides the draft KV cache configuration.
func (m *Model) WithKVCache(kv *kvcache.KVCache) *Model {
	m.KVCache = kv
	return m
}

func (m *Model) numKVHeads() int {
	if m.NumKVHeads > 0 {
		return m.NumKVHeads
	}
	return m.NumHeads
}

func (m *Model) headDim() int {
	if m.HeadDim > 0 {
		return m.HeadDim
	}
	return m.HiddenSize / m.NumHeads
}

func (m *Model) intermediateSize() int {
	if m.IntermediateSize > 0 {
		return m.IntermediateSize
	}
	return m.HiddenSize * 3
}

func (m *Model) layerCacheScope(layerNum int) string {
	return m.Scope.At("layer_%d", layerNum).At("self_attn").Scope()
}

// PopulateKVCacheConfigs initializes the draft KVCache's OrderedScopes, LayerTypes, and
// sliding-window sequence bounds based on the model configuration.
func (m *Model) PopulateKVCacheConfigs() {
	if m.KVCache == nil {
		m.KVCache = kvcache.NewKVCache().WithLayout(attention.LayoutBSHD).WithSinkPositions(0)
	}
	if len(m.KVCache.OrderedScopes) == 0 {
		scopes := make([]string, m.NumLayers)
		for i := range m.NumLayers {
			scopes[i] = m.layerCacheScope(i)
		}
		m.KVCache.OrderedScopes = scopes
	}
	if len(m.KVCache.LayerTypes) == 0 {
		lt := attention.GlobalLayer
		if m.SlidingWindow > 0 {
			lt = attention.LocalLayer
		}
		layerTypes := make(map[string]attention.LayerType, m.NumLayers)
		for i := range m.NumLayers {
			layerTypes[m.layerCacheScope(i)] = lt
		}
		m.KVCache.LayerTypes = layerTypes
	}
	if m.SlidingWindow > 0 {
		if int(attention.LocalLayer) < len(m.KVCache.MaxSeqLenPerLayerType) {
			m.KVCache.MaxSeqLenPerLayerType[int(attention.LocalLayer)] = m.SlidingWindow
		}
		if int(attention.LocalLayer) < len(m.KVCache.MinSeqLenPerLayerType) &&
			m.KVCache.MinSeqLenPerLayerType[int(attention.LocalLayer)] > m.SlidingWindow {
			m.KVCache.MinSeqLenPerLayerType[int(attention.LocalLayer)] = m.SlidingWindow
		}
	}
}

func (m *Model) validate() {
	if m.VocabSize <= 0 {
		exceptions.Panicf("dflash.Model: VocabSize must be > 0")
	}
	if m.HiddenSize <= 0 {
		exceptions.Panicf("dflash.Model: HiddenSize must be > 0")
	}
	if m.NumLayers <= 0 {
		exceptions.Panicf("dflash.Model: NumLayers must be > 0")
	}
	if m.NumHeads <= 0 {
		exceptions.Panicf("dflash.Model: NumHeads must be > 0")
	}
	if m.headDim() <= 0 {
		exceptions.Panicf("dflash.Model: HeadDim must be > 0")
	}
	if m.BlockSize < 2 {
		exceptions.Panicf("dflash.Model: BlockSize must be >= 2, got %d", m.BlockSize)
	}
	if m.ConvKernelSize > 0 {
		if m.ConvGroupSize <= 0 || m.HiddenSize%m.ConvGroupSize != 0 {
			exceptions.Panicf("dflash.Model: ConvGroupSize=%d must divide HiddenSize=%d when ConvKernelSize=%d",
				m.ConvGroupSize, m.HiddenSize, m.ConvKernelSize)
		}
	}
	if m.SelectorRank > 0 && (m.SelectorTopK < 1 || m.SelectorTopK > m.VocabSize) {
		exceptions.Panicf("dflash.Model: SelectorTopK=%d must be in [1, VocabSize=%d]", m.SelectorTopK, m.VocabSize)
	}
}

func (m *Model) dense(scope *model.Scope, x *Node, useBias bool, outputDims ...int) *Node {
	layout := compute.DenseLayoutInputOutputs
	if m.TransposedWeights {
		layout = compute.DenseLayoutOutputsInput
	}
	return layers.NewDense(scope, x, outputDims...).
		WithBias(useBias).
		WithLayout(layout).
		Done()
}

func (m *Model) rmsNorm(scope *model.Scope, x *Node) *Node {
	b := norm.RMSNorm(scope, x).WithEpsilon(m.RMSNormEps).WithDType(m.NormDType)
	if m.RMSNormOffset != 0 {
		b = b.WithScaleOffset(m.RMSNormOffset)
	}
	return b.Done()
}

// ProjectTargetHidden fuses concatenated target-model layer hidden states
// [B, contextLen, len(TargetLayerIDs)*TargetHiddenSize] into [B, contextLen, HiddenSize]
// via the `fc` linear projection followed by `hidden_norm` RMSNorm.
func (m *Model) ProjectTargetHidden(targetHidden *Node) *Node {
	if targetHidden.DType() != m.DType {
		targetHidden = ConvertDType(targetHidden, m.DType)
	}
	projected := m.dense(m.Scope.In("fc"), targetHidden, false, m.HiddenSize)
	return m.rmsNorm(m.Scope.In("hidden_norm"), projected)
}

// EmbedTokens embeds draft block tokens [B, blockSize] into [B, blockSize, HiddenSize].
func (m *Model) EmbedTokens(tokens *Node) *Node {
	if m.SharedEmbedFn != nil {
		emb := m.SharedEmbedFn(m.Scope, tokens)
		if emb.DType() != m.DType {
			emb = ConvertDType(emb, m.DType)
		}
		return emb
	}
	return layers.Embedding(m.Scope.In("token_embed"), tokens, m.DType, m.VocabSize, m.HiddenSize)
}

// LogitsFromHidden projects final-normed draft hidden states [B, S, HiddenSize] into
// vocabulary logits [B, S, VocabSize].
func (m *Model) LogitsFromHidden(hidden *Node) *Node {
	if m.SharedLMHeadFn != nil {
		return m.SharedLMHeadFn(m.Scope, hidden)
	}
	return m.dense(m.Scope.In("output"), hidden, false, m.VocabSize)
}

// Forward runs the DFlash / DFlash2 draft transformer layers over blockTokens [B, BlockSize]
// at starting sequence index anchorPosition (scalar Int32).
//
// If targetHidden is non-nil (shape [B, newContextLen, targetFeatureDim]), it is fused via
// [Model.ProjectTargetHidden] and injected into each draft layer's persistent KV cache starting
// at contextPosition (scalar Int32, typically anchorPosition - newContextLen).
//
// Only the injected target context KVs are persisted in updatedCache; the draft block's own
// keys and values are ephemeral to this call so rejected draft tokens never require draft KV rollback.
//
// Returns the final-normed hidden states [B, BlockSize, HiddenSize] and updatedCache.
func (m *Model) Forward(
	blockTokens *Node,
	anchorPosition *Node,
	targetHidden *Node,
	contextPosition *Node,
	draftCache kvcache.KVCacheNodes,
) (hiddenStates *Node, updatedCache kvcache.KVCacheNodes) {
	m.validate()
	m.PopulateKVCacheConfigs()

	if blockTokens.Rank() == 1 {
		blockTokens = ExpandAxes(blockTokens, 0)
	}
	g := blockTokens.Graph()
	if g.AnnotationsEnabled() {
		defer m.Scope.PushProfileScope(g, "dflash")()
	}

	var contextFeatures *Node
	if targetHidden != nil {
		contextFeatures = m.ProjectTargetHidden(targetHidden)
	}

	if draftCache != nil {
		updatedCache = make(kvcache.KVCacheNodes, len(draftCache))
		for k, v := range draftCache {
			updatedCache[k] = v
		}
	}

	x := m.EmbedTokens(blockTokens) // [B, blockSize, HiddenSize]

	// Precompute sequential position indices for block [anchorPosition, anchorPosition+blockSize)
	// and (if provided) context [contextPosition, contextPosition+newContextLen).
	blockPosIDs := DynamicIota(g, dtypes.Int32, 0, DimensionSpecFor(x, 1))
	if anchorPosition != nil {
		blockPosIDs = Add(blockPosIDs, ConvertDType(anchorPosition, dtypes.Int32))
	}
	var ctxPosIDs *Node
	if contextFeatures != nil {
		ctxPosIDs = DynamicIota(g, dtypes.Int32, 0, DimensionSpecFor(contextFeatures, 1))
		if contextPosition != nil {
			ctxPosIDs = Add(ctxPosIDs, ConvertDType(contextPosition, dtypes.Int32))
		}
	}

	// Precompute RoPE cos/sin tables once and share across all draft layers when posEncoder is *pos.RoPE.
	var blockRoPE, ctxRoPE *pos.RoPEWithCosSin
	if ropeEnc, ok := m.posEncoder.(*pos.RoPE); ok {
		blockRoPE = ropeEnc.Precompute(g, m.DType, m.headDim(), x.Shape().Dimensions[1], blockPosIDs)
		if ctxPosIDs != nil {
			ctxRoPE = ropeEnc.Precompute(g, m.DType, m.headDim(), contextFeatures.Shape().Dimensions[1], ctxPosIDs)
		}
	}

	for layerNum := range m.NumLayers {
		layerScope := m.Scope.In("layer_%d", layerNum)
		x = m.forwardLayer(layerScope, x, contextFeatures, anchorPosition, contextPosition, blockPosIDs, ctxPosIDs, blockRoPE, ctxRoPE, updatedCache)
	}

	x = m.rmsNorm(m.Scope.In("final_norm"), x)
	return x, updatedCache
}

// DraftBlock builds the complete speculative drafting step: constructs [anchorToken, MASK, ..., MASK],
// runs [Model.Forward], projects the BlockSize-1 masked positions through the LM head, and selects
// the candidate token sequence via [CandidateSelector] (DFlash2) or unary ArgMax (DFlash v1).
//
// Returns candidateBlock of shape [B, BlockSize] Int32 (with anchorToken at index 0) and updatedCache.
func (m *Model) DraftBlock(
	anchorToken *Node,
	anchorPosition *Node,
	targetHidden *Node,
	contextPosition *Node,
	draftCache kvcache.KVCacheNodes,
) (candidateBlock *Node, updatedCache kvcache.KVCacheNodes) {
	m.validate()
	g := anchorToken.Graph()

	anchorI32 := ConvertDType(anchorToken, dtypes.Int32)
	if anchorI32.Rank() == 0 {
		anchorI32 = ExpandDims(anchorI32, 0) // [1]
	} else if anchorI32.Rank() == 2 && anchorI32.Shape().Dimensions[1] == 1 {
		anchorI32 = Squeeze(anchorI32, 1) // [B]
	}
	batchSize := anchorI32.Shape().Dimensions[0]

	anchorCol := ExpandDims(anchorI32, -1) // [B, 1]
	maskFill := BroadcastToDims(Const(g, m.MaskTokenID), batchSize, m.BlockSize-1)
	blockTokens := Concatenate([]*Node{anchorCol, maskFill}, 1) // [B, BlockSize]

	hiddenStates, updatedCache := m.Forward(blockTokens, anchorPosition, targetHidden, contextPosition, draftCache)

	// Predict tokens for the BlockSize-1 masked positions [1 .. BlockSize-1].
	maskedHidden := Slice(hiddenStates, AxisRange(), AxisRange(1, m.BlockSize), AxisRange())
	unaryLogits := m.LogitsFromHidden(maskedHidden) // [B, BlockSize-1, VocabSize]

	if m.SelectorRank > 0 && m.SelectorTopK > 0 {
		candidateBlock = selectCandidateBlock(
			m.Scope.In("candidate_selector"),
			anchorI32,
			maskedHidden,
			unaryLogits,
			m.VocabSize,
			m.SelectorRank,
			m.SelectorTopK,
			m.DType,
			m.TransposedWeights,
		)
		return candidateBlock, updatedCache
	}

	// DFlash v1 / greedy unary fallback: independent ArgMax per masked slot.
	draftIDs := ArgMax(unaryLogits, -1, dtypes.Int32) // [B, BlockSize-1]
	candidateBlock = Concatenate([]*Node{anchorCol, draftIDs}, 1)
	return candidateBlock, updatedCache
}

func (m *Model) forwardLayer(
	layerScope *model.Scope,
	x *Node,
	contextFeatures *Node,
	anchorPosition *Node,
	contextPosition *Node,
	blockPosIDs *Node,
	ctxPosIDs *Node,
	blockRoPE *pos.RoPEWithCosSin,
	ctxRoPE *pos.RoPEWithCosSin,
	draftCache kvcache.KVCacheNodes,
) *Node {
	g := x.Graph()
	if g.AnnotationsEnabled() {
		defer layerScope.PushProfileScope(g)()
	}

	residual := x
	normed := m.rmsNorm(layerScope.In("input_norm"), x)

	// Optional DFlash2 pre-attention grouped dynamic causal convolution.
	attnIn := normed
	var attnConvState convFinishState
	if m.ConvKernelSize > 0 {
		attnIn, attnConvState = groupedDynamicConvPrepare(layerScope.In("attention_conv"), normed, m.ConvKernelSize, m.ConvGroupSize, m.TransposedWeights)
	}

	attnOut := m.forwardAttention(layerScope.In("self_attn"), attnIn, contextFeatures, anchorPosition, contextPosition, blockPosIDs, ctxPosIDs, blockRoPE, ctxRoPE, draftCache)

	if m.ConvKernelSize > 0 {
		attnOut = groupedDynamicConvFinish(attnOut, attnConvState, m.ConvKernelSize, m.ConvGroupSize)
	}
	x = Add(residual, attnOut)

	// MLP sublayer.
	residual = x
	normedMLP := m.rmsNorm(layerScope.In("post_attention_norm"), x)
	mlpIn := normedMLP
	var mlpConvState convFinishState
	if m.ConvKernelSize > 0 {
		mlpIn, mlpConvState = groupedDynamicConvPrepare(layerScope.In("mlp_conv"), normedMLP, m.ConvKernelSize, m.ConvGroupSize, m.TransposedWeights)
	}

	ffScope := layerScope.In("mlp")
	ffnDim := m.intermediateSize()
	gate := m.dense(ffScope.In("gate_proj"), mlpIn, m.UseBias, ffnDim)
	up := m.dense(ffScope.In("up_proj"), mlpIn, m.UseBias, ffnDim)
	ff := Mul(activation.Apply(m.Activation, gate), up)
	ff = m.dense(ffScope.In("down_proj"), ff, m.UseBias, m.HiddenSize)

	if m.ConvKernelSize > 0 {
		ff = groupedDynamicConvFinish(ff, mlpConvState, m.ConvKernelSize, m.ConvGroupSize)
	}
	return Add(residual, ff)
}

func (m *Model) forwardAttention(
	selfAttnScope *model.Scope,
	x *Node,
	contextFeatures *Node,
	anchorPosition *Node,
	contextPosition *Node,
	blockPosIDs *Node,
	ctxPosIDs *Node,
	blockRoPE *pos.RoPEWithCosSin,
	ctxRoPE *pos.RoPEWithCosSin,
	draftCache kvcache.KVCacheNodes,
) *Node {
	kvHeads := m.numKVHeads()
	headDim := m.headDim()
	mhaScope := selfAttnScope.At("MultiHeadAttention")

	// Project Q, K, V for the draft block [B, blockSize, heads, headDim].
	qProj := m.dense(mhaScope.In("query"), x, m.UseBias, m.NumHeads, headDim)
	kScope := mhaScope.In("key")
	vScope := mhaScope.In("value")
	blkK := m.dense(kScope, x, m.UseBias, kvHeads, headDim)
	blkV := m.dense(vScope, x, m.UseBias, kvHeads, headDim)

	if m.UseQKNorm {
		qNorm := norm.RMSNorm(mhaScope.Shared("query"), qProj).WithEpsilon(m.RMSNormEps).WithNormalizationAxes(-1).WithDType(m.NormDType)
		if m.RMSNormOffset != 0 {
			qNorm = qNorm.WithScaleOffset(m.RMSNormOffset)
		}
		qProj = qNorm.Done()

		kNorm := norm.RMSNorm(mhaScope.Shared("key"), blkK).WithEpsilon(m.RMSNormEps).WithNormalizationAxes(-1).WithDType(m.NormDType)
		if m.RMSNormOffset != 0 {
			kNorm = kNorm.WithScaleOffset(m.RMSNormOffset)
		}
		blkK = kNorm.Done()
	}

	if blockRoPE != nil {
		qProj = blockRoPE.Encode(qProj, 1)
		blkK = blockRoPE.Encode(blkK, 1)
	} else if m.posEncoder != nil {
		if qkEnc, ok := m.posEncoder.(pos.QKEncoder); ok {
			qProj, blkK = qkEnc.EncodeQK(qProj, blkK, blockPosIDs, 1)
		}
	}

	// Project and inject newly committed target context KVs (if any) using the same K/V projections.
	var ctxK, ctxV *Node
	if contextFeatures != nil {
		ctxK = m.dense(mhaScope.Shared("key"), contextFeatures, m.UseBias, kvHeads, headDim)
		ctxV = m.dense(mhaScope.Shared("value"), contextFeatures, m.UseBias, kvHeads, headDim)
		if m.UseQKNorm {
			kNorm := norm.RMSNorm(mhaScope.Shared("key"), ctxK).WithEpsilon(m.RMSNormEps).WithNormalizationAxes(-1).WithDType(m.NormDType)
			if m.RMSNormOffset != 0 {
				kNorm = kNorm.WithScaleOffset(m.RMSNormOffset)
			}
			ctxK = kNorm.Done()
		}
		if ctxRoPE != nil {
			ctxK = ctxRoPE.Encode(ctxK, 1)
		} else if m.posEncoder != nil {
			if qkEnc, ok := m.posEncoder.(pos.QKEncoder); ok {
				_, ctxK = qkEnc.EncodeQK(ctxK, ctxK, ctxPosIDs, 1)
			}
		}
	}

	batchSpec := DimensionSpecFor(x, 0)
	blockSeqSpec := DimensionSpecFor(x, 1)

	var fullK, fullV, attnMask *Node
	if draftCache != nil {
		if ctxK != nil {
			m.updateDraftKVCache(selfAttnScope, draftCache, ctxK, ctxV, contextPosition, m.useWrappingScatter)
		}
		cachedK, cachedV := m.KVCache.Get(draftCache, selfAttnScope.Scope())
		if m.KVCache.Layout != attention.LayoutBSHD {
			cachedK = TransposeAllDims(cachedK, 0, 2, 1, 3)
			cachedV = TransposeAllDims(cachedV, 0, 2, 1, 3)
		}
		// Concatenate persistent cached context KVs with ephemeral block KVs:
		// [B, cacheSeqLen + blockSize, kvHeads, headDim].
		fullK = Concatenate([]*Node{cachedK, blkK}, 1)
		fullV = Concatenate([]*Node{cachedV, blkV}, 1)
		attnMask = m.buildDraftAttentionMask(cachedK, x, anchorPosition)
	} else if ctxK != nil {
		// Uncached mode (useful for unit tests): attend to [ctxK, blkK] directly.
		fullK = Concatenate([]*Node{ctxK, blkK}, 1)
		fullV = Concatenate([]*Node{ctxV, blkV}, 1)
	} else {
		fullK = blkK
		fullV = blkV
	}

	fullSeqSpec := DimensionSpecFor(fullK, 1)
	qReshaped := DynamicReshape(qProj, batchSpec, blockSeqSpec, StaticDim(m.NumHeads*headDim))
	kReshaped := DynamicReshape(fullK, batchSpec, fullSeqSpec, StaticDim(kvHeads*headDim))
	vReshaped := DynamicReshape(fullV, batchSpec, fullSeqSpec, StaticDim(kvHeads*headDim))

	attnBuilder := attention.MultiHeadAttention(selfAttnScope, qReshaped, kReshaped, vReshaped, m.NumHeads, headDim).
		UseTransposedWeights(m.TransposedWeights).
		WithNumKVHeads(kvHeads).
		WithPreProjected(true).
		WithOutputDim(m.HiddenSize)
	if attnMask != nil {
		attnBuilder.WithQueryKeyMatrixMask(attnMask)
	}
	if !m.UseBias {
		attnBuilder.UseProjectionBias(false)
	}
	return attnBuilder.Done()
}

// updateDraftKVCache inserts newly projected target context KVs into the draft layer's persistent
// KV cache at contextPosition.
//
// When dynamic shapes are active (ctxK seq dim is dynamic):
//   - If the layer is a sliding-window ring buffer and the write wraps around cacheCap, it uses
//     a single ScatterUpdate along the sequence axis (O(1) graph ops, handles any dynamic ctx_len).
//   - Otherwise (contiguous write starting at contextPosition % cacheCap), it uses a single
//     DynamicUpdateSlice.
//
// For static shapes, it falls back to KVCache.Update.
func (m *Model) updateDraftKVCache(
	selfAttnScope *model.Scope,
	draftCache kvcache.KVCacheNodes,
	ctxK, ctxV *Node,
	contextPosition *Node,
	wrapping bool,
) {
	if ctxK.Shape().Dimensions[1] == shapes.DynamicDim {
		path := selfAttnScope.Scope()
		kKey := path + kvcache.KeySuffix
		vKey := path + kvcache.ValueSuffix
		prevK := draftCache[kKey]
		prevV := draftCache[vKey]
		g := ctxK.Graph()
		isBSHD := m.KVCache.Layout == attention.LayoutBSHD
		seqAxis := 2
		if isBSHD {
			seqAxis = 1
		}
		cacheCap := prevK.Shape().Dimensions[seqAxis]
		posI32 := ConvertDType(contextPosition, dtypes.Int32)

		if wrapping && prevK.Shape().Dimensions[0] == 1 {
			// Circular ring-buffer write via ScatterUpdate along the sequence axis (O(1) graph ops
			// for any dynamic context length <= cacheCap).
			seqSpec := DimensionSpecFor(ctxK, 1)
			slots := ModScalar(Add(DynamicIota(g, dtypes.Int32, 0, seqSpec), posI32), cacheCap)
			indices := ExpandDims(slots, -1) // [S, 1]
			if isBSHD {
				prevK3 := Squeeze(prevK, 0) // [cacheCap, H, D]
				prevV3 := Squeeze(prevV, 0)
				ctxK3 := Squeeze(ctxK, 0) // [S, H, D]
				ctxV3 := Squeeze(ctxV, 0)
				draftCache[kKey] = ExpandDims(ScatterUpdate(prevK3, indices, ctxK3, false, true), 0)
				draftCache[vKey] = ExpandDims(ScatterUpdate(prevV3, indices, ctxV3, false, true), 0)
			} else {
				// BHSD: [1, H, cacheCap, D] -> transpose to [cacheCap, H, D] for axis-0 scatter.
				prevK3 := Transpose(Squeeze(prevK, 0), 0, 1)
				prevV3 := Transpose(Squeeze(prevV, 0), 0, 1)
				ctxK3 := Squeeze(ctxK, 0) // [S, H, D] (ctxK is BSHD)
				ctxV3 := Squeeze(ctxV, 0)
				updK := Transpose(ScatterUpdate(prevK3, indices, ctxK3, false, true), 0, 1)
				updV := Transpose(ScatterUpdate(prevV3, indices, ctxV3, false, true), 0, 1)
				draftCache[kKey] = ExpandDims(updK, 0)
				draftCache[vKey] = ExpandDims(updV, 0)
			}
			return
		}

		// Contiguous write fast path (non-wrapping). Take modulo cacheCap for sliding-window caches
		// so positions >= cacheCap that don't cross the boundary still write in-place cleanly.
		zeroIdx := Const(g, int32(0))
		writePos := posI32
		if m.SlidingWindow > 0 {
			writePos = ModScalar(posI32, cacheCap)
		}
		if isBSHD {
			idx := []*Node{zeroIdx, writePos, zeroIdx, zeroIdx}
			draftCache[kKey] = DynamicUpdateSlice(prevK, ctxK, idx)
			draftCache[vKey] = DynamicUpdateSlice(prevV, ctxV, idx)
		} else {
			ctxKBHSD := TransposeAllDims(ctxK, 0, 2, 1, 3)
			ctxVBHSD := TransposeAllDims(ctxV, 0, 2, 1, 3)
			idx := []*Node{zeroIdx, zeroIdx, writePos, zeroIdx}
			draftCache[kKey] = DynamicUpdateSlice(prevK, ctxKBHSD, idx)
			draftCache[vKey] = DynamicUpdateSlice(prevV, ctxVBHSD, idx)
		}
		return
	}
	m.KVCache.Update(selfAttnScope, draftCache, ctxK, ctxV, contextPosition)
}

// buildDraftAttentionMask builds the [B, blockSize, cacheSeqLen + blockSize] boolean attention
// mask for DFlash / DFlash2:
//   - Cached context prefix [0 .. cacheSeqLen): valid slots (< min(anchorPosition, cacheSeqLen))
//     that are within SlidingWindow of each query position (when SlidingWindow > 0).
//   - Ephemeral block suffix [cacheSeqLen .. cacheSeqLen + blockSize): all true (non-causal
//     bidirectional attention across all positions of the draft block).
func (m *Model) buildDraftAttentionMask(cachedK, blockX, anchorPosition *Node) *Node {
	g := blockX.Graph()
	cacheSeqLen := cachedK.Shape().Dimensions[1]
	batchSpec := DimensionSpecFor(blockX, 0)
	blockSeqSpec := DimensionSpecFor(blockX, 1)
	cacheSeqSpec := DimensionSpecFor(cachedK, 1)

	anchorPosI32 := ConvertDType(anchorPosition, dtypes.Int32)
	validCount := MinScalar(anchorPosI32, cacheSeqLen)

	linearSlots := Iota(g, shapes.Make(dtypes.Int32, cacheSeqLen), 0) // [cacheSeqLen]
	validSlots := LessThan(linearSlots, validCount)                   // [cacheSeqLen]
	cachedMask := DynamicBroadcastInDim(validSlots, []int{2}, batchSpec, blockSeqSpec, cacheSeqSpec)

	if m.SlidingWindow > 0 {
		// Compute absolute sequence position stored in each cache slot (handles ring-buffer wrap).
		isWrapped := GreaterThan(anchorPosI32, Const(g, int32(cacheSeqLen)))
		lastWriteIdx := ModScalar(SubScalar(anchorPosI32, 1), cacheSeqLen)
		lastWriteExp := BroadcastToShape(lastWriteIdx, linearSlots.Shape())
		anchorExp := BroadcastToShape(anchorPosI32, linearSlots.Shape())

		diff := Sub(lastWriteExp, linearSlots)
		valIfBelow := Sub(SubScalar(anchorExp, 1), diff)
		valIfAbove := Sub(SubScalar(anchorExp, 1), AddScalar(diff, cacheSeqLen))
		wrappedPos := Where(LessOrEqual(linearSlots, lastWriteExp), valIfBelow, valIfAbove)
		absKPos := Where(isWrapped, wrappedPos, linearSlots) // [cacheSeqLen]

		qPos := Add(DynamicIota(g, dtypes.Int32, 0, blockSeqSpec), anchorPosI32) // [blockSize]
		dist := Sub(ExpandDims(qPos, -1), ExpandDims(absKPos, 0))                // [blockSize, cacheSeqLen]
		withinWindow := LessThan(dist, Const(g, int32(m.SlidingWindow)))
		withinWindow3D := DynamicBroadcastInDim(withinWindow, []int{1, 2}, batchSpec, blockSeqSpec, cacheSeqSpec)
		cachedMask = LogicalAnd(cachedMask, withinWindow3D)
	}

	blockMask := DynamicBroadcastInDim(Const(g, true), nil, batchSpec, blockSeqSpec, blockSeqSpec)
	return Concatenate([]*Node{cachedMask, blockMask}, 2)
}

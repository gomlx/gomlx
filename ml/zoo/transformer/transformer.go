// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"fmt"
	"math"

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
	"github.com/gomlx/gomlx/ml/nn"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate"
	"github.com/gomlx/gomlx/support/exceptions"
)

// Hyperparameter keys for scope configuration
const (
	ParamVocabSize   = "transformer_vocab_size"
	ParamEmbedDim    = "transformer_embed_dim"
	ParamNumLayers   = "transformer_num_layers"
	ParamNumHeads    = "transformer_num_heads"
	ParamHeadDim     = "transformer_head_dim"
	ParamFFNDim      = "transformer_ffn_dim"
	ParamMaxPosEmbed = "transformer_max_pos_embed"
	ParamDType       = "transformer_dtype"
	ParamNormDType   = "transformer_norm_dtype"
	ParamDropout     = "transformer_dropout"

	// ParamUseLayerNorm
	// Deprecated: use ParamNormalization instead.
	ParamUseLayerNorm = "transformer_use_layer_norm"

	ParamUseBias               = "transformer_use_bias"
	ParamArchitecture          = "transformer_architecture"
	ParamNormalization         = "transformer_normalization"
	ParamNormEpsilon           = "transformer_norm_epsilon"
	ParamDyTAlpha              = "transformer_dyt_alpha"
	ParamActivation            = "transformer_activation"
	ParamGeluApproximate       = "transformer_gelu_approximate"
	ParamNumKVHeads            = "transformer_num_kv_heads"
	ParamGlobalHeadDim         = "transformer_global_head_dim"
	ParamNumKVSharedLayers     = "transformer_num_kv_shared_layers"
	ParamUseDoubleWideMLP      = "transformer_use_double_wide_mlp"
	ParamAttentionScoreSoftCap = "transformer_attention_score_soft_cap"
	ParamFinalLogitSoftCap     = "transformer_final_logit_soft_cap"

	// Legacy RoPE parameters, used to configure PosEmbed if set.
	ParamUseRoPE       = "transformer_use_rope"
	ParamRoPEBaseFreq  = "transformer_rope_base_freq"
	ParamUseCausalMask = "transformer_use_causal_mask"
)

// Model holds configuration for building a cached transformer model.
// Architecture is an enum for the supported transformer architectures.
//
// It is converted to and from string by using the generated ArchitectureString function.
type Architecture int

const (
	ArchitectureStandard Architecture = iota
	ArchitectureGemma
	ArchitectureGemma3
	ArchitectureGemma4
	ArchitectureQwen35
	ArchitectureMuseGlimmer
	ArchitectureDory2
)

//go:generate go tool enumer -type Architecture -trimprefix=Architecture -output=gen_architecture_enumer.go transformer.go

type LayerType = attention.LayerType

const (
	GlobalLayer = attention.GlobalLayer
	LocalLayer  = attention.LocalLayer
	LinearLayer = attention.LinearLayer
	MLPLayer    = attention.MLPLayer
)

type KVCacheNodes = kvcache.KVCacheNodes

type KVCache = kvcache.KVCache

// NewKVCache creates a new kvcache.KVCache.
func NewKVCache() *kvcache.KVCache {
	return kvcache.NewKVCache()
}

// CallOptions holds transient execution/graph building options for a forward pass or layer generation.
type CallOptions struct {
	// SeqLen is an optional 1D tensor of shape [batchSize] containing the non-padded sequence lengths.
	// Cannot be set if AttentionMask is set.
	SeqLen *Node

	// AttentionMask is an optional 2D tensor of shape [batchSize, paddedSeqLen] containing 1s for valid tokens and 0s for padding.
	// Cannot be set if SeqLen is set.
	AttentionMask *Node

	// PositionIds is shaped [batchSize, seqLen]. If nil, defaults to sequential positions (0, 1, 2...).
	PositionIds *Node

	// Cache is the optional KVCacheNodes map containing cached key/value nodes from past steps.
	// If it is nil, no KV cache is used and the model computes attention across the entire sequence.
	// If it is non-nil, the model uses/updates the cache, which is typical for fast autoregressive generation.
	Cache KVCacheNodes

	// OnlyLastTokenLogits, when true, slices the final hidden states to only the last sequence
	// position [batchSize, 1, hiddenSize] before projecting through the vocabulary head (lm_head).
	// This avoids projecting all prompt tokens during autoregressive prefill when only the next-token
	// logits are needed.
	OnlyLastTokenLogits bool

	// CaptureHiddenLayers optionally lists 0-based transformer layer indices (0 <= idx < NumLayers)
	// whose pre-FinalNormalization outputs should be captured and concatenated along the feature axis
	// (axis -1) by [Model.ForwardWithHiddenStates]. Used by hidden-state-conditioned speculative
	// drafters such as DFlash / DFlash2 (e.g., [1, 13, 25, 37, 49] for Muse Glimmer 1.5).
	CaptureHiddenLayers []int

	// LinearStateCommitIdx, when non-nil (scalar Int32 in [0, H-1]), enables speculative multi-token
	// verification with lossless linear-state rollback for hybrid linear-attention layers (such as
	// Dory2.0 Gated Delta Product). Each linear layer reads its starting conv/recurrent state from
	// slot LinearStateCommitIdx of its history buffer and writes all H per-token post-update states.
	LinearStateCommitIdx *Node
}

// Model configures a cached transformer model.
type Model struct {
	Scope                *model.Scope    // Scope for variables and hyperparameters configuration
	VocabSize            int             // Vocabulary size
	EmbedDim             int             // Embedding dimension
	NumLayers            int             // Transformer layers
	NumHeads             int             // Attention heads per layer
	HeadDim              int             // Head dimension
	FFNDim               int             // Feed-forward hidden dimension
	MaxPosEmbed          int             // Max positional embedding length
	DType                dtypes.DType    // Data type
	NormDType            dtypes.DType    // Expected dtype for normalization parameters; InvalidDType defaults to DType
	Dropout              float64         // Dropout rate (0.0 = none)
	UseBias              bool            // Use bias in dense layers
	UseCausalMask        bool            // Use causal masking in attention layers
	ScaleTokenEmbeddings bool            // Whether to scale token embeddings by sqrt(m.EmbedDim).
	FinalNormalization   string          // e.g. "layer", "rms", "batch", "none" or "" (see layers.Normalization*)
	Architecture         Architecture    // e.g. ArchitectureStandard, ArchitectureGemma
	EmbedNormalization   string          // e.g. "layer", "rms", "none" or ""
	TokenTypeEmbedSize   int             // e.g. Number of token types, 2 for BERT. See WithTokenTypeEmbedding.
	Normalization        string          // e.g. "layer", "rms", "batch", "dyt", "none" or "" (see layers.Normalization*)
	NormEpsilon          float64         // Epsilon for normalization
	DyTAlpha             float64         // Initial alpha for Dynamic Tanh
	Activation           activation.Type // e.g. "gelu", "silu", "gelu_approximate"
	NumKVHeads           int             // For Grouped Query Attention (GQA), 0 means equal to NumHeads

	posEncoder       pos.Encoder         // Positional encoder (e.g. RoPE). If nil, standard absolute positional embeddings are used.
	layerPosEncoders map[int]pos.Encoder // Custom positional encoders per layer

	LayerTypes    []LayerType // Defines the type per layer (e.g. GlobalLayer, LocalLayer)
	SlidingWindow int         // Size of the sliding window for LocalLayer layers

	// TransposedProjections indicates whether to assume linear weights are transposed (as [out_features, in_features]),
	// which is standard for PyTorch nn.Linear. This enables dropping in PyTorch models directly.
	TransposedProjections bool

	// TieWordEmbeddings shares the token embedding table (`/token_embed/embeddings`, shaped [vocabSize, embedDim])
	// directly as the LM head output projection (with DenseLayoutOutputsInput) whenever `/output/dense/weights`
	// is not explicitly present in the store, avoiding duplicating and transposing the vocabulary table.
	TieWordEmbeddings bool

	KVCache *kvcache.KVCache

	NumKVSharedLayers int  // Number of KV shared layers at the end of the model
	UseDoubleWideMLP  bool // If true, KV-shared layers use 2*FFNDim for their MLP intermediate size (Gemma 4 E2B)

	AttentionScoreSoftCap float64 // Softcap for attention scores
	FinalLogitSoftCap     float64 // Logit softcap for vocabulary prediction
	FinalLogitScale       float64 // Optional multiplicative scale applied to logits before FinalLogitSoftCap (e.g. Muse Glimmer output_multiplier)

	// Per-Layer Embeddings (PLE) configuration for Gemma 4
	VocabSizePerLayerInput       int
	HiddenSizePerLayerInput      int
	PerLayerInputScale           float64
	PerLayerModelProjectionScale float64
	RMSNormOffset                float64  // Offset added to RMSNorm weights, default is 1.0 (Gemma 1/2/3). Set to 0.0 for Gemma 4.
	FinalNormOffset              *float64 // Optional override of RMSNormOffset for FinalNormalization (nil uses RMSNormOffset).
	PostNormEpsilon              float64  // Optional distinct epsilon for post_attention_norm & post_feedforward_norm (0 uses NormEpsilon).
	EmbedNormScaleless           bool     // If true, EmbedNormalization RMSNorm omits learned scale weights (Muse Glimmer).
	QKNormScaleless              bool     // If true, QK RMSNorm omits learned scale weights (Muse Glimmer HF checkpoints).
	GlobalHeadDim                int
	QueryKeyScale                float64
	ApproximateGelu              bool // If true, TypeGelu is mapped to TypeGeluApprox for faster execution

	// Qwen3.5 hybrid attention & Gated DeltaNet configuration.
	AttnOutputGate      bool         // If true, full-attention q_proj outputs [Q, gate] and gates attention output via sigmoid(gate) before o_proj.
	LinearConvKernelDim int          // Causal depthwise 1D convolution kernel size for linear_attention layers (default 4).
	LinearKeyHeadDim    int          // Key/query head dimension for linear_attention layers (e.g., 128).
	LinearValueHeadDim  int          // Value head dimension for linear_attention layers (e.g., 128).
	LinearNumKeyHeads   int          // Number of key/query heads for linear_attention layers (e.g., 16).
	LinearNumValueHeads int          // Number of value heads for linear_attention layers (e.g., 32).
	LinearStateDType     dtypes.DType // Recurrent state dtype for linear_attention layers (defaults to Float32).
	LinearTiledKVHeads   bool         // If true, repeat Q/K heads in tiled order [k0..k_{K-1}, k0..k_{K-1}] (GGUF/llama.cpp) instead of interleaved (HuggingFace).
	LinearNumHouseholder int          // Number of Householder delta-rule steps per token for Gated Delta Product layers (default 1; 3 for Dory2.0).

	// Looped / latent-recurrent transformer configuration (Dory2.0).
	NumInputLayers             int    // Number of input-block layers run once before the recurrent block.
	NumRecurrentLayers         int    // Number of shared recurrent-block layers looped NumRecurrentLoops times.
	NumOutputLayers            int    // Number of output-block layers run once after the recurrent block.
	NumRecurrentLoops          int    // Number of loops to execute over the recurrent block (e.g., 1..4).
	RecurrentKVCacheMode       string // "per_loop" (default) or "last_loop" (share one KV cache across loops for recurrent attention layers).
	LoopConditioningHiddenSize int    // Conditioning vector dimension for AdaLN / loop seam (e.g., 256).
	LoopConditioningMaxLoops   int    // Normalization denominator for the loop budget embedding (e.g., 4).
	LoopAdapterRank            int    // Low-rank adapter dimension inside loop-conditioned sublayers (0 disables adapter).
	LoopInputMixing            bool   // Whether re-entry seam adds a conditioned mix of the input block output h_in.
}

// New creates a default transformer configuration.
func New(scope *model.Scope) *Model {
	m := &Model{
		Scope:                        scope,
		VocabSize:                    0,
		EmbedDim:                     0,
		NumLayers:                    0,
		NumHeads:                     0,
		HeadDim:                      0,
		FFNDim:                       0,
		MaxPosEmbed:                  512,
		DType:                        dtypes.Float32,
		NormDType:                    dtypes.InvalidDType,
		Dropout:                      0.0,
		UseBias:                      true,
		UseCausalMask:                true,
		ScaleTokenEmbeddings:         false,
		EmbedNormalization:           layers.NormalizationNone,
		FinalNormalization:           layers.NormalizationNone,
		Architecture:                 ArchitectureStandard,
		Normalization:                layers.NormalizationLayerNorm,
		NormEpsilon:                  1e-5,
		DyTAlpha:                     0.5,
		Activation:                   activation.TypeGeluApprox,
		ApproximateGelu:              true,
		NumKVHeads:                   0,
		posEncoder:                   nil,
		KVCache:                      NewKVCache().WithLayout(attention.LayoutBSHD),
		PerLayerInputScale:           1,
		PerLayerModelProjectionScale: 1,
		RMSNormOffset:                1,
	}

	if scope != nil {
		m.VocabSize = model.GetParamOr(scope, ParamVocabSize, m.VocabSize)
		m.EmbedDim = model.GetParamOr(scope, ParamEmbedDim, m.EmbedDim)
		m.NumLayers = model.GetParamOr(scope, ParamNumLayers, m.NumLayers)
		m.NumHeads = model.GetParamOr(scope, ParamNumHeads, m.NumHeads)
		m.HeadDim = model.GetParamOr(scope, ParamHeadDim, m.HeadDim)

		m.FFNDim = model.GetParamOr(scope, ParamFFNDim, m.FFNDim)
		if m.FFNDim == 0 && m.EmbedDim > 0 {
			m.FFNDim = m.EmbedDim * 4
		}
		m.MaxPosEmbed = model.GetParamOr(scope, ParamMaxPosEmbed, m.MaxPosEmbed)
		m.Dropout = model.GetParamOr(scope, ParamDropout, m.Dropout)

		// Deprecated way to specify LayerNorm:
		useLayerNorm := model.GetParamOr(scope, ParamUseLayerNorm, true)
		if useLayerNorm {
			m.WithNormalization(layers.NormalizationLayerNorm)
		} else {
			m.WithNormalization(layers.NormalizationNone)
		}
		m.Normalization = model.GetParamOr(scope, ParamNormalization, m.Normalization)
		m.UseBias = model.GetParamOr(scope, ParamUseBias, m.UseBias)
		m.UseCausalMask = model.GetParamOr(scope, ParamUseCausalMask, m.UseCausalMask)
		archStr := model.GetParamOr(scope, ParamArchitecture, m.Architecture.String())
		if arch, err := ArchitectureString(archStr); err == nil {
			m.Architecture = arch
		} else {
			exceptions.Panicf("invalid architecture name %q: options are %v", archStr, ArchitectureValues())
		}
		m.NormEpsilon = model.GetParamOr(scope, ParamNormEpsilon, m.NormEpsilon)
		m.DyTAlpha = model.GetParamOr(scope, ParamDyTAlpha, m.DyTAlpha)
		m.ApproximateGelu = model.GetParamOr(scope, ParamGeluApproximate, m.ApproximateGelu)
		m.Activation = activation.FromName(model.GetParamOr(scope, ParamActivation, m.Activation.String()))
		if m.ApproximateGelu && m.Activation == activation.TypeGelu {
			m.Activation = activation.TypeGeluApprox
		}
		m.NumKVHeads = model.GetParamOr(scope, ParamNumKVHeads, m.NumKVHeads)
		m.GlobalHeadDim = model.GetParamOr(scope, ParamGlobalHeadDim, m.GlobalHeadDim)
		m.NumKVSharedLayers = model.GetParamOr(scope, ParamNumKVSharedLayers, m.NumKVSharedLayers)
		m.UseDoubleWideMLP = model.GetParamOr(scope, ParamUseDoubleWideMLP, m.UseDoubleWideMLP)
		m.AttentionScoreSoftCap = model.GetParamOr(scope, ParamAttentionScoreSoftCap, m.AttentionScoreSoftCap)
		m.FinalLogitSoftCap = model.GetParamOr(scope, ParamFinalLogitSoftCap, m.FinalLogitSoftCap)

		// Legacy RoPE configuration from scope
		useRoPE := model.GetParamOr(scope, ParamUseRoPE, false)
		if useRoPE {
			baseFreq := model.GetParamOr(scope, ParamRoPEBaseFreq, 10000.0)
			m.posEncoder = pos.NewRoPE(baseFreq)
		}

		// Handle dtype separately since it's a string
		dtypeStr := model.GetParamOr(scope, ParamDType, "")
		if dtypeStr != "" {
			dtype, err := dtypes.DTypeString(dtypeStr)
			if err != nil || !dtype.IsFloat() {
				panic(fmt.Sprintf("Invalid hyperparameter value %s=%q", ParamDType, dtypeStr))
			}
			m.DType = dtype
		}
		normDTypeStr := model.GetParamOr(scope, ParamNormDType, "")
		if normDTypeStr != "" {
			normDType, err := dtypes.DTypeString(normDTypeStr)
			if err != nil || !normDType.IsFloat() {
				panic(fmt.Sprintf("Invalid hyperparameter value %s=%q", ParamNormDType, normDTypeStr))
			}
			m.NormDType = normDType
		}
	}

	return m
}

func (m *Model) layerCacheScope(i int) string {
	if m.getLayerType(i) == LinearLayer {
		return m.Scope.At("layer_%d", i).At("linear_attn").Scope()
	}
	if m.Architecture == ArchitectureGemma || m.Architecture == ArchitectureGemma3 || m.Architecture == ArchitectureGemma4 || m.Architecture == ArchitectureQwen35 || m.Architecture == ArchitectureMuseGlimmer || m.Architecture == ArchitectureDory2 {
		return m.Scope.At("layer_%d", i).At("self_attn").Scope()
	}
	return m.Scope.At("layer_%d", i).At("attn").Scope()
}

func (m *Model) populateOrderedScopes() {
	if len(m.KVCache.OrderedScopes) > 0 {
		return
	}
	if m.Architecture == ArchitectureDory2 {
		m.populateDory2OrderedScopes()
		return
	}
	scopes := make([]string, 0, m.NumLayers)
	for i := range m.NumLayers {
		if m.getLayerType(i) == MLPLayer {
			continue
		}
		scopes = append(scopes, m.layerCacheScope(i))
	}
	m.KVCache.OrderedScopes = scopes
}

func (m *Model) populateLayerTypes() {
	hasLinear := false
	if len(m.KVCache.LayerTypes) == 0 {
		if m.Architecture == ArchitectureDory2 {
			hasLinear = m.populateDory2LayerTypes()
		} else {
			for i := range m.NumLayers {
				lt := m.getLayerType(i)
				if lt == MLPLayer {
					continue
				}
				path := m.layerCacheScope(i)
				if lt == LinearLayer {
					hasLinear = true
				}
				m.KVCache.LayerTypes[path] = lt
			}
		}
	} else {
		for _, lt := range m.KVCache.LayerTypes {
			if lt == LinearLayer {
				hasLinear = true
				break
			}
		}
	}
	if hasLinear && m.KVCache.LinearState == nil {
		keyDim := m.LinearNumKeyHeads * m.LinearKeyHeadDim
		valueDim := m.LinearNumValueHeads * m.LinearValueHeadDim
		householder := max(1, m.LinearNumHouseholder)
		convDim := householder*valueDim + (householder+1)*keyDim
		convKernel := m.LinearConvKernelDim
		if convKernel <= 0 {
			convKernel = 4
		}
		stateDType := m.LinearStateDType
		if stateDType == dtypes.InvalidDType {
			stateDType = dtypes.Float32
		}
		m.KVCache.WithLinearStateConfig(kvcache.LinearStateConfig{
			ConvDim:        convDim,
			ConvKernelSize: convKernel,
			NumVHeads:      m.LinearNumValueHeads,
			KeyHeadDim:     m.LinearKeyHeadDim,
			ValueHeadDim:   m.LinearValueHeadDim,
			StateDType:     stateDType,
		})
	}
}

// PopulateKVCacheConfigs initializes the internal KVCache configuration's OrderedScopes
// and LayerTypes based on the model's architecture.
func (m *Model) PopulateKVCacheConfigs() {
	m.populateOrderedScopes()
	m.populateLayerTypes()
}

func (m *Model) validate(options CallOptions) {
	if m.VocabSize <= 0 {
		exceptions.Panicf("VocabSize must be configured (> 0)")
	}
	if m.EmbedDim <= 0 {
		exceptions.Panicf("EmbedDim must be configured (> 0)")
	}
	if m.NumLayers <= 0 {
		exceptions.Panicf("NumLayers must be configured (> 0)")
	}
	if m.NumHeads <= 0 {
		exceptions.Panicf("NumHeads must be configured (> 0)")
	}
	if m.HeadDim <= 0 {
		exceptions.Panicf("HeadDim must be configured (> 0)")
	}
	if m.FFNDim <= 0 {
		m.FFNDim = m.EmbedDim * 4
	}
	if options.AttentionMask != nil && options.SeqLen != nil {
		exceptions.Panicf("AttentionMask and SeqLen cannot both be configured")
	}
}

// WithVocabSize sets vocabulary size.
func (m *Model) WithVocabSize(size int) *Model {
	m.VocabSize = size
	return m
}

// WithEmbedDim sets embedding dimension.
func (m *Model) WithEmbedDim(dim int) *Model {
	m.EmbedDim = dim
	if m.FFNDim == 0 {
		m.FFNDim = dim * 4
	}
	return m
}

// WithNumLayers sets the number of transformer layers.
func (m *Model) WithNumLayers(num int) *Model {
	m.NumLayers = num
	return m
}

// WithNumHeads sets the number of attention heads per layer.
func (m *Model) WithNumHeads(num int) *Model {
	m.NumHeads = num
	return m
}

// WithHeadDim sets the head dimension.
func (m *Model) WithHeadDim(dim int) *Model {
	m.HeadDim = dim
	return m
}

// WithFFNDim sets FFN dimension.
func (m *Model) WithFFNDim(dim int) *Model {
	m.FFNDim = dim
	return m
}

// WithMaxPosEmbed sets max positional embedding length.
func (m *Model) WithMaxPosEmbed(maxLen int) *Model {
	m.MaxPosEmbed = maxLen
	return m
}

// WithDType sets data type.
func (m *Model) WithDType(dtype dtypes.DType) *Model {
	m.DType = dtype
	return m
}

// WithNormDType sets the expected dtype for normalization variables (LayerNorm gain/offset and
// RMSNorm scale). By default (dtypes.InvalidDType), normalization variables must match m.DType.
// Setting an explicit float dtype (e.g., dtypes.Float32 for a half-precision transformer whose
// checkpoint stores Float32 normalization parameters) enforces that dtype and converts it to the
// normalization computation dtype inside the graph.
func (m *Model) WithNormDType(dtype dtypes.DType) *Model {
	if dtype != dtypes.InvalidDType && !dtype.IsFloat() {
		exceptions.Panicf("WithNormDType requires a float dtype or InvalidDType, got %s", dtype)
	}
	m.NormDType = dtype
	return m
}

// WithKVCacheDType overrides the tensor dtype used for attention KV cache buffers
// (e.g., dtypes.Float16 or dtypes.BFloat16 while keeping Float32 model activations).
// Passing dtypes.InvalidDType restores the default of matching m.DType.
func (m *Model) WithKVCacheDType(dtype dtypes.DType) *Model {
	if dtype != dtypes.InvalidDType && !dtype.IsFloat() {
		exceptions.Panicf("WithKVCacheDType requires a float dtype or InvalidDType, got %s", dtype)
	}
	if m.KVCache == nil {
		m.KVCache = NewKVCache().WithLayout(attention.LayoutBSHD)
	}
	m.KVCache.WithDType(dtype)
	return m
}

// WithDropout sets dropout rate.
func (m *Model) WithDropout(rate float64) *Model {
	m.Dropout = rate
	return m
}

// WithRoPE enables RoPE with base frequency.
func (m *Model) WithRoPE(baseFreq float64) *Model {
	m.posEncoder = pos.NewRoPE(baseFreq)
	return m
}

// WithPositionalEncoder sets the default positional encoder.
func (m *Model) WithPositionalEncoder(encoder pos.Encoder) *Model {
	m.posEncoder = encoder
	return m
}

// WithLayerPositionalEncoder sets the positional encoder for a specific layer.
func (m *Model) WithLayerPositionalEncoder(layerNum int, encoder pos.Encoder) *Model {
	if m.layerPosEncoders == nil {
		m.layerPosEncoders = make(map[int]pos.Encoder)
	}
	m.layerPosEncoders[layerNum] = encoder
	return m
}

// WithLayerTypes sets the layer types (GlobalLayer, LocalLayer) for each layer.
func (m *Model) WithLayerTypes(layerTypes []LayerType) *Model {
	m.LayerTypes = layerTypes
	return m
}

// WithSlidingWindow sets the sliding window size for local attention layers.
// This is applied for all layers of type LocalLayer.
func (m *Model) WithSlidingWindow(window int) *Model {
	m.SlidingWindow = window
	return m
}

// WithGlobalHeadDim sets the global head dimension for full attention layers.
func (m *Model) WithGlobalHeadDim(dim int) *Model {
	m.GlobalHeadDim = dim
	return m
}

// WithLayerNorm toggles layer normalization.
//
// Deprecated: use WithNormalization("layer"), WithNormalization("none") or some other value instead.
func (m *Model) WithLayerNorm(use bool) *Model {
	if use {
		m.Normalization = layers.NormalizationLayerNorm
	} else {
		m.Normalization = layers.NormalizationNone
	}
	return m
}

// WithBias toggles dense bias.
func (m *Model) WithBias(use bool) *Model {
	m.UseBias = use
	return m
}

// WithCausalMask toggles causal masking.
func (m *Model) WithCausalMask(use bool) *Model {
	m.UseCausalMask = use
	return m
}

// WithFinalNormalization toggles the final normalization after all attention layers.
// The values "none" or "" mean no final normalization.
func (m *Model) WithFinalNormalization(norm string) *Model {
	if norm == "" {
		norm = layers.NormalizationNone
	}
	m.FinalNormalization = norm
	return m
}

// WithScalingOfTokenEmbeddings configuration method configures whether to scale token
// embeddings by the square root of the embedding dimension. If true, it multiplies
// the token embeddings by math.Sqrt(m.EmbedDim). Some models (like Gemma and Llama)
// use this scaling factor.
func (m *Model) WithScalingOfTokenEmbeddings(useScaling bool) *Model {
	m.ScaleTokenEmbeddings = useScaling
	return m
}

// WithArchitecture sets the architectural style.
func (m *Model) WithArchitecture(arch Architecture) *Model {
	m.Architecture = arch
	if arch == ArchitectureGemma || arch == ArchitectureGemma3 || arch == ArchitectureGemma4 {
		m.WithScalingOfTokenEmbeddings(true)
	}
	return m
}

// WithNormalization sets the normalization type used inside transformer layers.
//
// Valid values are "layer", "rms", "dyt", "batch", "none" or "".
// The values "none" or "" mean no normalization.
//
// See constants layers.NormalizationLayerNorm ("layer"), layers.NormalizationRMSNorm ("rms"),
// layers.NormalizationDyT ("dyt"), layers.NormalizationBatchNorm ("batch")
// and layers.NormalizationNone ("none").
func (m *Model) WithNormalization(norm string) *Model {
	if norm == "" {
		norm = layers.NormalizationNone
	}
	m.Normalization = norm
	return m
}

// WithNormEpsilon sets the epsilon value used for normalization layers.
func (m *Model) WithNormEpsilon(eps float64) *Model {
	m.NormEpsilon = eps
	return m
}

// WithDyTAlpha sets the initial value for the learnable alpha parameter when using Dynamic Tanh.
func (m *Model) WithDyTAlpha(alpha float64) *Model {
	m.DyTAlpha = alpha
	return m
}

// WithActivation sets the activation function type.
// If approximate GELU is enabled (the default) and activation is [activation.TypeGelu], it is converted to [activation.TypeGeluApprox].
func (m *Model) WithActivation(act activation.Type) *Model {
	m.Activation = act
	if m.ApproximateGelu && m.Activation == activation.TypeGelu {
		m.Activation = activation.TypeGeluApprox
	}
	return m
}

// WithApproximateGelu configures whether to use the approximate version of GELU (default is true).
// If enabled and the activation is [activation.TypeGelu], it is converted to [activation.TypeGeluApprox].
func (m *Model) WithApproximateGelu(enable bool) *Model {
	m.ApproximateGelu = enable
	if enable && m.Activation == activation.TypeGelu {
		m.Activation = activation.TypeGeluApprox
	} else if !enable && m.Activation == activation.TypeGeluApprox {
		m.Activation = activation.TypeGelu
	}
	return m
}

// WithNumKVHeads enables Grouped Query Attention (GQA) if different from NumHeads.
func (m *Model) WithNumKVHeads(num int) *Model {
	m.NumKVHeads = num
	return m
}

// WithQueryKeyScale sets the query-key scaling factor. If 0, uses the default 1/sqrt(headDim).
func (m *Model) WithQueryKeyScale(scale float64) *Model {
	m.QueryKeyScale = scale
	return m
}

// WithVocabSizePerLayerInput sets the vocab size for per-layer inputs.
//
// See detailed explanation of per-layer embedding (PLE) in [Model.WithHiddenSizePerLayerInput].
func (m *Model) WithVocabSizePerLayerInput(v int) *Model {
	m.VocabSizePerLayerInput = v
	return m
}

// WithHiddenSizePerLayerInput sets the hidden size for per-layer inputs.
// Setting this to a value > 0 triggers the usage of Per-Layer Embedding (PLE), commonly used in Gemma 4.
//
// When active, PLE provides a dynamic, layer-specific token representation which is combined with a gate
// and added to the residual stream at each layer. It operates as follows:
//
//  1. A layer-specific embedding token representation is looked up from `token_embed_per_layer`.
//  2. The initial model representation (token embeddings + positional encodings) is projected, scaled by
//     PerLayerModelProjectionScale, and normalized via RMSNorm.
//  3. These two representations are added, and if PerLayerInputScale != 1, scaled by PerLayerInputScale.
//  4. In each layer, the current layer's state is projected to compute a gate (`pleGate`), which is multiplied
//     by the layer's specific input segment. The result is projected to the main model embedding dimension,
//     normalized, and added to the residual stream.
func (m *Model) WithHiddenSizePerLayerInput(v int) *Model {
	m.HiddenSizePerLayerInput = v
	return m
}

// WithPerLayerInputScale sets the scale factor for combining context aware per-layer-embedding and token identity.
//
// See detailed explanation of per-layer embedding (PLE) in [Model.WithHiddenSizePerLayerInput].
func (m *Model) WithPerLayerInputScale(v float64) *Model {
	m.PerLayerInputScale = v
	return m
}

// WithPerLayerModelProjectionScale sets the scale factor for per-layer-embedding projection.
//
// See detailed explanation of per-layer embedding (PLE) in [Model.WithHiddenSizePerLayerInput].
func (m *Model) WithPerLayerModelProjectionScale(v float64) *Model {
	m.PerLayerModelProjectionScale = v
	return m
}

// WithTransposedWeights configures the model to assume linear weights are transposed (as [out_features, in_features]),
// which is the format used by PyTorch nn.Linear. This enables loading PyTorch models directly.
func (m *Model) WithTransposedWeights(transposed bool) *Model {
	m.TransposedProjections = transposed
	return m
}

// WithTieWordEmbeddings configures LogitsFromEmbeddings to reuse the token embedding weights
// (`/token_embed/embeddings`) directly as a transposed LM head projection when `/output/dense/weights`
// is not present in the variable store.
func (m *Model) WithTieWordEmbeddings(tie bool) *Model {
	m.TieWordEmbeddings = tie
	return m
}

// WithNumKVSharedLayers sets the number of layers (from the top/last layers) that share KV projection states.
func (m *Model) WithNumKVSharedLayers(num int) *Model {
	m.NumKVSharedLayers = num
	return m
}

// WithUseDoubleWideMLP configures whether KV-shared layers double their MLP intermediate dimension (2*FFNDim),
// as used in Gemma 4 E2B.
func (m *Model) WithUseDoubleWideMLP(use bool) *Model {
	m.UseDoubleWideMLP = use
	return m
}

// WithScoreSoftCap sets the soft cap for the attention score computation (see [nn.SoftCap]).
func (m *Model) WithScoreSoftCap(cap float64) *Model {
	m.AttentionScoreSoftCap = cap
	return m
}

// WithFinalLogitSoftCap sets the logit softcap for the final output logits.
func (m *Model) WithFinalLogitSoftCap(cap float64) *Model {
	m.FinalLogitSoftCap = cap
	return m
}

// WithFinalLogitScale sets an optional multiplicative scale applied to logits before FinalLogitSoftCap.
func (m *Model) WithFinalLogitScale(scale float64) *Model {
	m.FinalLogitScale = scale
	return m
}

// WithRMSNormOffset sets the offset added to the RMSNorm scale weight.
// The default is 1.0 (used in Gemma 1/2/3 and Qwen3.5). Set to 0.0 for Gemma 4.
func (m *Model) WithRMSNormOffset(offset float64) *Model {
	m.RMSNormOffset = offset
	return m
}

// WithFinalNormOffset overrides RMSNormOffset specifically for the final output RMSNorm.
func (m *Model) WithFinalNormOffset(offset float64) *Model {
	m.FinalNormOffset = &offset
	return m
}

// WithPostNormEpsilon sets a distinct epsilon for post-attention and post-feedforward RMSNorms
// (used by Muse Glimmer, which uses rms_norm_eps=1e-5 for pre-norms and post_norm_eps=1e-8 for post-norms).
func (m *Model) WithPostNormEpsilon(eps float64) *Model {
	m.PostNormEpsilon = eps
	return m
}

// WithEmbedNormScaleless configures EmbedNormalization RMSNorm to be weightless (no learned scale parameter).
func (m *Model) WithEmbedNormScaleless(scaleless bool) *Model {
	m.EmbedNormScaleless = scaleless
	return m
}

// WithQKNormScaleless configures QK RMSNorm to be weightless (no learned scale parameter).
func (m *Model) WithQKNormScaleless(scaleless bool) *Model {
	m.QKNormScaleless = scaleless
	return m
}

// WithAttnOutputGate configures whether full-attention layers fuse an output gate into q_proj
// (2*NumHeads*HeadDim outputs) and multiply attention output by sigmoid(gate) before o_proj (Qwen3.5).
func (m *Model) WithAttnOutputGate(enabled bool) *Model {
	m.AttnOutputGate = enabled
	return m
}

// WithLinearConvKernelDim sets the causal depthwise 1D convolution kernel width for LinearLayer blocks.
func (m *Model) WithLinearConvKernelDim(dim int) *Model {
	m.LinearConvKernelDim = dim
	return m
}

// WithLinearKeyHeadDim sets the key/query head dimension for LinearLayer blocks.
func (m *Model) WithLinearKeyHeadDim(dim int) *Model {
	m.LinearKeyHeadDim = dim
	return m
}

// WithLinearValueHeadDim sets the value head dimension for LinearLayer blocks.
func (m *Model) WithLinearValueHeadDim(dim int) *Model {
	m.LinearValueHeadDim = dim
	return m
}

// WithLinearNumKeyHeads sets the number of key/query heads for LinearLayer blocks.
func (m *Model) WithLinearNumKeyHeads(num int) *Model {
	m.LinearNumKeyHeads = num
	return m
}

// WithLinearNumValueHeads sets the number of value heads for LinearLayer blocks.
func (m *Model) WithLinearNumValueHeads(num int) *Model {
	m.LinearNumValueHeads = num
	return m
}

// WithLinearStateDType sets the dtype used for the recurrent state matrix in LinearLayer blocks (default Float32).
func (m *Model) WithLinearStateDType(dtype dtypes.DType) *Model {
	m.LinearStateDType = dtype
	return m
}

// WithLinearTiledKVHeads sets whether Q/K heads in LinearLayer blocks are tiled ([k0..k_{K-1}, k0..k_{K-1}],
// matching llama.cpp / GGUF) rather than interleaved ([k0, k0, k1, k1, ...], matching HuggingFace).
func (m *Model) WithLinearTiledKVHeads(tiled bool) *Model {
	m.LinearTiledKVHeads = tiled
	return m
}

// WithLinearNumHouseholder sets the number of Householder delta-rule updates per token for
// Gated Delta Product (GDP) linear attention layers (e.g., 3 for Dory2.0).
func (m *Model) WithLinearNumHouseholder(num int) *Model {
	m.LinearNumHouseholder = num
	return m
}

// WithNumInputLayers sets the number of input-block layers run once before the recurrent block in looped models.
func (m *Model) WithNumInputLayers(n int) *Model {
	m.NumInputLayers = n
	return m
}

// WithNumRecurrentLayers sets the number of shared layers in the recurrent block of looped models.
func (m *Model) WithNumRecurrentLayers(n int) *Model {
	m.NumRecurrentLayers = n
	return m
}

// WithNumOutputLayers sets the number of output-block layers run once after the recurrent block in looped models.
func (m *Model) WithNumOutputLayers(n int) *Model {
	m.NumOutputLayers = n
	return m
}

// WithNumRecurrentLoops sets the number of times the shared recurrent block runs per forward pass.
func (m *Model) WithNumRecurrentLoops(loops int) *Model {
	m.NumRecurrentLoops = loops
	return m
}

// WithRecurrentKVCacheMode sets how recurrent attention layers cache KV entries across loops:
// "per_loop" (default, independent cache per loop) or "last_loop" (single shared cache holding the last loop's KV).
func (m *Model) WithRecurrentKVCacheMode(mode string) *Model {
	m.RecurrentKVCacheMode = mode
	return m
}

// WithLoopConditioningHiddenSize sets the hidden dimension of the loop conditioning vector (e.g., 256).
func (m *Model) WithLoopConditioningHiddenSize(dim int) *Model {
	m.LoopConditioningHiddenSize = dim
	return m
}

// WithLoopConditioningMaxLoops sets the budget normalization denominator for loop conditioning (e.g., 4).
func (m *Model) WithLoopConditioningMaxLoops(maxLoops int) *Model {
	m.LoopConditioningMaxLoops = maxLoops
	return m
}

// WithLoopAdapterRank sets the low-rank adapter bottleneck dimension inside loop-conditioned sublayers (0 disables it).
func (m *Model) WithLoopAdapterRank(rank int) *Model {
	m.LoopAdapterRank = rank
	return m
}

// WithLoopInputMixing controls whether the re-entry seam mixes the input-block output h_in back into the loop input.
func (m *Model) WithLoopInputMixing(enabled bool) *Model {
	m.LoopInputMixing = enabled
	return m
}

func (m *Model) getLayerType(layerNum int) LayerType {
	if layerNum < len(m.LayerTypes) {
		return m.LayerTypes[layerNum]
	}
	return GlobalLayer
}

func (m *Model) sourceLayerForShared(layerNum int) int {
	firstSharedLayer := m.NumLayers - m.NumKVSharedLayers
	targetType := m.getLayerType(layerNum)
	for i := firstSharedLayer - 1; i >= 0; i-- {
		if m.getLayerType(i) == targetType {
			return i
		}
	}
	panic(fmt.Sprintf("No matching non-shared layer of type %v found for shared layer %d", targetType, layerNum))
}

// Logits builds the model including the last logits projection to predict the next token,
// for each element of the sequence.
//
// This form can be used to embed full sentences or for training.
//
// It returns the logits of the last layer, typically shaped [batchSize, seqLen, vocabSize]
func (m *Model) Logits(tokens *Node, options CallOptions) *Node {
	embeddings, _, _ := m.AllLayers(tokens, options)
	return m.LogitsFromEmbeddings(embeddings)
}

// MakeNaiveModelFn returns a "naive" model function for iterative (increasing sequence length, no KVCache)
// generation, using the decode package.
//
// It returns a generate.NaiveModelFn interface.
func MakeNaiveModelFn(m *Model) generate.NaiveModelFn {
	return func(scope *model.Scope, tokens *Node, seqLen *Node) *Node {
		if scope.Store() != m.Scope.Store() {
			exceptions.Panicf("NaiveModelFn called with a scope from a different Store")
		}
		m.Scope = m.Scope.ResetVisited()
		return m.Logits(tokens, CallOptions{SeqLen: seqLen})
	}
}

// Forward returns the forward path for the model.
//
// It returns the logits of the last layer, typically shaped [batchSize, seqLen, vocabSize],
// and the updated KV cache.
func (m *Model) Forward(
	tokens *Node,
	options CallOptions,
) (logits *Node, updatedCache KVCacheNodes) {
	logits, _, updatedCache = m.ForwardWithHiddenStates(tokens, options)
	return logits, updatedCache
}

// ForwardWithHiddenStates is like [Model.Forward], additionally returning the concatenated
// intermediate hidden states of the 0-based transformer layers listed in
// options.CaptureHiddenLayers (shaped [batchSize, seqLen, len(CaptureHiddenLayers)*EmbedDim],
// captured prior to FinalNormalization).
//
// If options.CaptureHiddenLayers is empty, capturedHidden is nil.
// Note that options.OnlyLastTokenLogits only slices the final hidden states fed into lm_head;
// capturedHidden always spans the full input sequence length so prefill hidden states can be
// passed directly to speculative drafters such as DFlash / DFlash2.
func (m *Model) ForwardWithHiddenStates(
	tokens *Node,
	options CallOptions,
) (logits *Node, capturedHidden *Node, updatedCache KVCacheNodes) {
	embeddings, layerOutputs, updatedCache, prunedShared := m.allLayersWithRawOutputs(tokens, options, true)

	if len(options.CaptureHiddenLayers) > 0 {
		captured := make([]*Node, len(options.CaptureHiddenLayers))
		for i, layerIdx := range options.CaptureHiddenLayers {
			if layerIdx < 0 || layerIdx >= m.NumLayers {
				exceptions.Panicf("CaptureHiddenLayers[%d]=%d out of range [0, %d)", i, layerIdx, m.NumLayers)
			}
			// layerOutputs[0] is the post-embed input; layerOutputs[layerIdx+1] is the pre-final-norm output of layer layerIdx.
			captured[i] = layerOutputs[layerIdx+1]
		}
		if len(captured) == 1 {
			capturedHidden = captured[0]
		} else {
			capturedHidden = Concatenate(captured, -1)
		}
	}

	if options.OnlyLastTokenLogits && !prunedShared {
		if options.SeqLen != nil {
			// Extract the last valid token per sequence: index seqLen - 1.
			seqLenI32 := ConvertDType(options.SeqLen, dtypes.Int32)
			lastIdx := SubScalar(seqLenI32, 1)
			if lastIdx.Rank() == 0 || embeddings.Shape().Dimensions[0] == 1 {
				lastIdxScalar := lastIdx
				if lastIdxScalar.Rank() == 1 {
					lastIdxScalar = Squeeze(lastIdxScalar, 0)
				}
				if embeddings.Shape().Dimensions[0] == 1 {
					flat := DynamicReshape(embeddings, DimensionSpecFor(embeddings, 1), StaticDim(embeddings.Shape().Dimensions[2]))
					embeddings = ExpandAxes(Gather(flat, lastIdxScalar), 0, 1)
				} else {
					transposed := Transpose(embeddings, 0, 1)
					embeddings = ExpandDims(Gather(transposed, lastIdxScalar), 1)
				}
			} else {
				batchSpec := DimensionSpecFor(embeddings, 0)
				batchIdx := DynamicIota(embeddings.Graph(), dtypes.Int32, 0, batchSpec)
				indices := Concatenate([]*Node{ExpandDims(batchIdx, -1), ExpandDims(lastIdx, -1)}, -1)
				embeddings = ExpandDims(Gather(embeddings, indices), 1)
			}
		} else if embeddings.Shape().Dimensions[1] == shapes.DynamicDim {
			seqLen := DimensionSize(embeddings, 1)
			lastIdx := SubScalar(seqLen, 1)
			if embeddings.Shape().Dimensions[0] == 1 {
				// Fast zero-transpose path for batch=1: [1, seqLen, D] -> [seqLen, D] -> Gather -> [1, 1, D].
				flat := DynamicReshape(embeddings, DimensionSpecFor(embeddings, 1), StaticDim(embeddings.Shape().Dimensions[2]))
				embeddings = ExpandAxes(Gather(flat, lastIdx), 0, 1)
			} else {
				// General batch path: [B, seqLen, D] -> [seqLen, B, D] -> Gather -> [B, 1, D].
				transposed := Transpose(embeddings, 0, 1)
				embeddings = ExpandDims(Gather(transposed, lastIdx), 1)
			}
		} else {
			embeddings = Slice(embeddings, AxisRange(), AxisRange(-1), AxisRange())
		}
	}
	return m.LogitsFromEmbeddings(embeddings), capturedHidden, updatedCache
}

// LogitsWithKVCache returns the forward path for the newTokens sequence, using the KV cache.
func (m *Model) LogitsWithKVCache(newTokens *Node, positionIds *Node, cache KVCacheNodes) (*Node, KVCacheNodes) {
	return m.Forward(newTokens, CallOptions{
		PositionIds: positionIds,
		Cache:       cache,
	})
}

// MakeKVCacheModelFn returns a model function used by the decoder for incremental generation with KVCache,
// using the decode package.
//
// Note that the returned function marks the Model.Scope to be reused (see [Scope.ResetVisited])
func MakeKVCacheModelFn(m *Model) generate.KVCacheModelFn {
	return func(scope *model.Scope, newTokens *Node, position *Node, cache KVCacheNodes) (*Node, KVCacheNodes) {
		if scope.Store() != m.Scope.Store() {
			exceptions.Panicf("KVCacheModelFn called with a scope from a different Store")
		}
		m.Scope = m.Scope.ResetVisited()
		return m.Forward(newTokens, CallOptions{
			PositionIds:         position,
			Cache:               cache,
			OnlyLastTokenLogits: true,
		})
	}
}

// MakeKVCacheHiddenModelFn returns a [generate.KVCacheHiddenModelFn] for KV-cached generation
// that also captures and concatenates the pre-FinalNormalization hidden states of captureLayers
// (0-based transformer layer indices) for speculative drafters such as DFlash / DFlash2.
//
// The onlyLastTokenLogits flag is honored so prompt prefill projects only the final token through
// lm_head while multi-token draft verification projects all block positions.
func MakeKVCacheHiddenModelFn(m *Model, captureLayers []int) generate.KVCacheHiddenModelFn {
	layersCopy := append([]int(nil), captureLayers...)
	return func(scope *model.Scope, newTokens *Node, position *Node, cache KVCacheNodes, onlyLastTokenLogits bool) (*Node, *Node, KVCacheNodes) {
		if scope.Store() != m.Scope.Store() {
			exceptions.Panicf("KVCacheHiddenModelFn called with a scope from a different Store")
		}
		m.Scope = m.Scope.ResetVisited()
		return m.ForwardWithHiddenStates(newTokens, CallOptions{
			PositionIds:         position,
			Cache:               cache,
			OnlyLastTokenLogits: onlyLastTokenLogits,
			CaptureHiddenLayers: layersCopy,
		})
	}
}

// MakeKVCacheLinearVerifyModelFn returns a [generate.KVCacheLinearVerifyModelFn] for KV-cached
// speculative decoding on hybrid linear-attention models (such as Dory2.0 with self-speculative
// [LoopDrafter]), propagating commitIdx into [CallOptions.LinearStateCommitIdx].
func MakeKVCacheLinearVerifyModelFn(m *Model) generate.KVCacheLinearVerifyModelFn {
	return func(scope *model.Scope, newTokens *Node, position *Node, cache KVCacheNodes, commitIdx *Node, onlyLastTokenLogits bool) (*Node, KVCacheNodes) {
		if scope.Store() != m.Scope.Store() {
			exceptions.Panicf("KVCacheLinearVerifyModelFn called with a scope from a different Store")
		}
		m.Scope = m.Scope.ResetVisited()
		return m.Forward(newTokens, CallOptions{
			PositionIds:          position,
			Cache:                cache,
			OnlyLastTokenLogits:  onlyLastTokenLogits,
			LinearStateCommitIdx: commitIdx,
		})
	}
}

// AllLayers takes the input tokens and creates the forward graph for the transformer model,
// returning the last layer and all the intermediate layers.
//
//   - positionIds: shaped [batchSize, seqLen], or nil
//   - cache: the KVCacheNodes map containing cached key/value nodes.
//
// It returns:
//
//   - lastLayer: the final hidden state of the last layer, shaped [batchSize, seqLen,hiddenSize].
//   - allLayers: the input to the first layer and the output of each layer.
//   - updatedCache: the updated KVCacheNodes map.
func (m *Model) AllLayers(tokens *Node, options CallOptions) (lastLayer *Node, allLayers []*Node, updatedCache KVCacheNodes) {
	lastLayer, allLayers, updatedCache, _ = m.allLayersWithRawOutputs(tokens, options, false)
	if m.FinalNormalization != layers.NormalizationNone && len(allLayers) > 0 {
		allLayers[len(allLayers)-1] = lastLayer
	}
	return lastLayer, allLayers, updatedCache
}

// canPruneSharedLayers reports whether non-output prompt tokens can be pruned right before the
// first KV-shared layer (m.NumLayers - m.NumKVSharedLayers).
//
// KV-shared layers read K/V exclusively from earlier non-shared layers and never write to the KV
// cache, so when only the final token's logits are requested (and no hidden states from the
// shared layers are captured), all preceding tokens in the shared layers are dead computation.
func (m *Model) canPruneSharedLayers(x *Node, options CallOptions, allowPruneShared bool) bool {
	if !allowPruneShared || !options.OnlyLastTokenLogits {
		return false
	}
	if m.NumKVSharedLayers <= 0 || m.NumKVSharedLayers >= m.NumLayers {
		return false
	}
	// Single-token decode already has seqLen == 1; nothing to prune.
	if x.Shape().Dimensions[1] == 1 {
		return false
	}
	// External masks or padded SeqLen with a KV cache (where KVCache.Update writes all tokens.Dim(1)
	// entries into the cache) fall back to post-loop slicing.
	if options.AttentionMask != nil {
		return false
	}
	if options.Cache != nil && options.SeqLen != nil {
		return false
	}
	// Per-batch heterogeneous SeqLen requires distinct per-batch RoPE positions, which cannot be
	// represented by a single scalar positionNode.
	if options.SeqLen != nil && options.SeqLen.Rank() > 0 && x.Shape().Dimensions[0] != 1 {
		return false
	}
	// Dynamic Gather requires static non-gathered axes (batch axis).
	if x.Shape().Dimensions[0] == shapes.DynamicDim && (x.Shape().Dimensions[1] == shapes.DynamicDim || options.SeqLen != nil) {
		return false
	}
	firstSharedLayer := m.NumLayers - m.NumKVSharedLayers
	for _, layerIdx := range options.CaptureHiddenLayers {
		if layerIdx >= firstSharedLayer {
			return false
		}
	}
	for i := firstSharedLayer; i < m.NumLayers; i++ {
		if m.getLayerType(i) == LinearLayer {
			return false
		}
	}
	return true
}

// extractLastToken3D extracts the single sequence element at scalar int32 index lastIdx
// from a 3D tensor x of shape [B, S, D], returning shape [B, 1, D].
func extractLastToken3D(x, lastIdx *Node) *Node {
	if x.Shape().Dimensions[0] == 1 {
		// Fast zero-transpose path for batch=1: [1, S, D] -> [S, D] -> Gather -> [1, 1, D].
		flat := DynamicReshape(x, DimensionSpecFor(x, 1), StaticDim(x.Shape().Dimensions[2]))
		return ExpandAxes(Gather(flat, lastIdx), 0, 1)
	}
	// General batch path: [B, S, D] -> [S, B, D] -> Gather -> [B, 1, D].
	transposed := Transpose(x, 0, 1)
	return ExpandDims(Gather(transposed, lastIdx), 1)
}

// allLayersWithRawOutputs runs all transformer layers and FinalNormalization, returning
// the final normalized hidden state alongside rawLayers where rawLayers[0] is the post-embed
// input and rawLayers[i+1] is the pre-FinalNormalization output of layer i, plus whether
// tokens were pruned to the last token before the KV-shared layers.
func (m *Model) allLayersWithRawOutputs(tokens *Node, options CallOptions, allowPruneShared bool) (lastLayer *Node, rawLayers []*Node, updatedCache KVCacheNodes, prunedShared bool) {
	m.validate(options)

	if tokens == nil {
		exceptions.Panicf("tokens must be set")
	}
	if tokens.Rank() == 1 {
		tokens = ExpandAxes(tokens, 0)
	}
	g := tokens.Graph()

	positionIds := options.PositionIds
	if positionIds == nil {
		positionIds = ConvertDType(IotaLike(tokens, 1), dtypes.Int32)
	}

	m.populateOrderedScopes()
	m.populateLayerTypes()
	cache := options.Cache
	if cache != nil {
		updatedCache = make(KVCacheNodes)
		for k, v := range cache {
			updatedCache[k] = v
		}
	}

	allLayers := make([]*Node, 0, m.NumLayers+1)
	x := m.EmbedTokens(tokens)

	if m.posEncoder != nil {
		if preEnc, ok := m.posEncoder.(pos.PreEncoder); ok {
			x = preEnc.PreEncode(x, positionIds, 1)
		}
	}

	if m.EmbedNormalization != layers.NormalizationNone {
		if m.EmbedNormScaleless && m.EmbedNormalization == layers.NormalizationRMSNorm {
			x = norm.RMSNorm(m.Scope.In("embed_norm"), x).WithEpsilon(m.NormEpsilon).WithScale(false).Done()
		} else {
			x = m.normalize(m.Scope.In("embed_norm"), x, m.EmbedNormalization)
		}
	}
	allLayers = append(allLayers, x)

	var positionNode *Node
	if positionIds != nil {
		if positionIds.Rank() == 2 {
			positionNode = Squeeze(Slice(positionIds, AxisElem(0), AxisElem(0)))
		} else if positionIds.Rank() == 1 {
			positionNode = Squeeze(Slice(positionIds, AxisElem(0)))
		} else if positionIds.Rank() == 0 {
			positionNode = positionIds
		} else {
			panic(fmt.Sprintf("positionIds must be rank 0, 1 or 2, got rank %d", positionIds.Rank()))
		}
	} else {
		positionNode = ScalarZero(g, dtypes.Int32)
	}

	var perLayerInputs *Node
	perLayerInputsTransposed := false
	if m.HiddenSizePerLayerInput > 0 {
		// Per-layer Embedding (PLE): see explanation in [Model.WithHiddenSizePerLayerInput].
		embeddedPLE := layers.Embedding(m.Scope.In("token_embed_per_layer"), tokens, m.DType, m.VocabSizePerLayerInput, m.NumLayers*m.HiddenSizePerLayerInput)
		pleScale := Scalar(embeddedPLE.Graph(), m.DType, math.Sqrt(float64(m.HiddenSizePerLayerInput)))
		embeddedPLE = Mul(embeddedPLE, pleScale)
		batchSpec := DimensionSpecFor(tokens, 0)
		seqSpec := DimensionSpecFor(tokens, 1)
		embeddedPLE = DynamicReshape(embeddedPLE, batchSpec, seqSpec, StaticDim(m.NumLayers), StaticDim(m.HiddenSizePerLayerInput))

		perLayerProjection := m.dense(m.Scope.In("per_layer_model_projection"), x, false, m.NumLayers*m.HiddenSizePerLayerInput)
		perLayerProjectionScale := Scalar(perLayerProjection.Graph(), m.DType, m.PerLayerModelProjectionScale)
		perLayerProjection = Mul(perLayerProjection, perLayerProjectionScale)
		perLayerProjection = DynamicReshape(perLayerProjection, batchSpec, seqSpec, StaticDim(m.NumLayers), StaticDim(m.HiddenSizePerLayerInput))
		perLayerProjection = m.normalize(m.Scope.In("per_layer_projection_norm"), perLayerProjection, layers.NormalizationRMSNorm)

		perLayerInputs = Add(perLayerProjection, embeddedPLE)
		if m.PerLayerInputScale != 1 {
			perLayerInputs = MulScalar(perLayerInputs, m.PerLayerInputScale)
		}
		// For prefill (seqLen != 1), transpose [B, S, NumLayers, D] -> [NumLayers, B, S, D] once
		// so each layer extracts a contiguous axis-0 slice instead of NumLayers strided slices.
		if perLayerInputs.Shape().Dimensions[1] != 1 {
			perLayerInputs = TransposeAllDims(perLayerInputs, 2, 0, 1, 3)
			perLayerInputsTransposed = true
		}
	}

	var sharedKVs KVCacheNodes
	if m.NumKVSharedLayers > 0 {
		sharedKVs = make(KVCacheNodes)
	}

	passCache := &forwardPassCache{
		ropeTables: make(map[ropeCacheKey]*pos.RoPEWithCosSin),
	}

	pruneShared := m.canPruneSharedLayers(x, options, allowPruneShared)
	firstSharedLayer := m.NumLayers - m.NumKVSharedLayers

	if m.Architecture == ArchitectureDory2 {
		x, allLayers = m.forwardDory2Layers(x, positionNode, updatedCache, passCache, options, allLayers)
	} else {
		// Apply all layers.
		for layerNum := range m.NumLayers {
			if pruneShared && layerNum == firstSharedLayer {
				var lastIdx *Node
				if options.SeqLen != nil {
					lastIdx = SubScalar(ConvertDType(options.SeqLen, dtypes.Int32), 1)
					if lastIdx.Rank() == 1 {
						lastIdx = Squeeze(lastIdx, 0)
					}
				} else if x.Shape().Dimensions[1] != shapes.DynamicDim {
					lastIdx = Const(g, int32(x.Shape().Dimensions[1]-1))
				} else {
					lastIdx = SubScalar(ConvertDType(DimensionSize(x, 1), dtypes.Int32), 1)
				}

				if options.SeqLen == nil && x.Shape().Dimensions[1] != shapes.DynamicDim {
					x = Slice(x, AxisRange(), AxisRange(-1), AxisRange())
				} else {
					x = extractLastToken3D(x, lastIdx)
				}

				if perLayerInputs != nil {
					if perLayerInputsTransposed {
						if options.SeqLen == nil && perLayerInputs.Shape().Dimensions[2] != shapes.DynamicDim {
							perLayerInputs = Slice(perLayerInputs, AxisRange(), AxisRange(), AxisRange(-1), AxisRange())
						} else {
							perLayerInputs = GatherAxis(perLayerInputs, ExpandAxes(lastIdx, 0), 2)
						}
					} else {
						if options.SeqLen == nil && perLayerInputs.Shape().Dimensions[1] != shapes.DynamicDim {
							perLayerInputs = Slice(perLayerInputs, AxisRange(), AxisRange(-1), AxisRange(), AxisRange())
						} else {
							perLayerInputs = GatherAxis(perLayerInputs, ExpandAxes(lastIdx, 0), 1)
						}
					}
				}

				if kvcache.IsConstZeroInt(positionNode) {
					positionNode = lastIdx
				} else {
					positionNode = Add(ConvertDType(positionNode, dtypes.Int32), lastIdx)
				}

				// Reset cached RoPE tables/masks since sequence length changed from S to 1.
				passCache = &forwardPassCache{
					ropeTables:    make(map[ropeCacheKey]*pos.RoPEWithCosSin),
					prunedLastIdx: lastIdx,
				}
				prunedShared = true
			}

			layerScope := m.Scope.In("layer_%d", layerNum)
			var perLayerInput *Node
			if perLayerInputs != nil {
				if perLayerInputsTransposed {
					perLayerInput = Squeeze(Slice(perLayerInputs, AxisElem(layerNum), AxisRange(), AxisRange(), AxisRange()), 0)
				} else {
					perLayerInput = Squeeze(Slice(perLayerInputs, AxisRange(), AxisRange(), AxisElem(layerNum), AxisRange()), 2)
				}
			}
			x = m.forwardLayer(layerScope, layerNum, x, positionNode, updatedCache, perLayerInput, sharedKVs, passCache, options)
			allLayers = append(allLayers, x)
		}
	}
	if m.FinalNormalization != layers.NormalizationNone {
		finalOffset := m.RMSNormOffset
		if m.FinalNormOffset != nil {
			finalOffset = *m.FinalNormOffset
		}
		x = m.normalizeWithParams(m.Scope.In("final_norm"), x, m.FinalNormalization, m.NormEpsilon, finalOffset)
	}
	return x, allLayers, updatedCache, prunedShared
}

// EmbedTokens returns the token embeddings for the given tokens using a lookup table.
// This is the very first step of the transformer model.
//
// If you want the model embeddings after of the full model, take the last layer of AllLayers.
//
// This step is done automatically by AllLayers or Logits, but if needed, it can
// be used separately by calling this method.
//
// - tokens: shaped [batchSize, seqLen] or [seqLen]
//
// Returns: [batchSize, seqLen, EmbedDim]. Notice if no batchSize was given, a batch axis with size of 1 is created.
// EmbedTokens returns the token embeddings for the given tokens using a lookup table.
// This is the very first step of the transformer model.
//
// It defaults to TokenType 0 for all tokens if TokenTypeEmbedSize > 0.
// Use EmbedTokensWithType to select a different index.
func (m *Model) EmbedTokens(tokens *Node) *Node {
	return m.EmbedTokensWithType(tokens, nil)
}

// EmbedTokensWithType returns the token embeddings for the given tokens and tokenTypes using lookup tables.
//
// It requires WithTokenTypeEmbedding configuration.
//
// The tokenTypes define an extra constant embedding added to all tokens based on the "token type".
// For BERT models, there are two different sentences, which gets a different "token type".
//
// tokenTypes must be a scalar int (limited to the vocabSize set in WithTokenTypeEmbedding).
// Or it can be nil, in which case it defaults to TokenType 0 for all tokens if TokenTypeEmbedSize > 0.
func (m *Model) EmbedTokensWithType(tokens, tokenTypes *Node) *Node {
	g := tokens.Graph()
	if g.AnnotationsEnabled() {
		defer m.Scope.PushProfileScope(g, "embeddings")()
	}
	// Tokens embedding table lookup.
	embedded := layers.Embedding(m.Scope.In("token_embed"), tokens, m.DType, m.VocabSize, m.EmbedDim)
	if embedded.Rank() == 2 {
		embedded = ExpandDims(embedded, 1)
	}
	if m.ScaleTokenEmbeddings {
		scale := Scalar(embedded.Graph(), m.DType, math.Sqrt(float64(m.EmbedDim)))
		embedded = Mul(embedded, scale)
	}
	if m.TokenTypeEmbedSize > 0 {
		if tokenTypes == nil {
			tokenTypes = ScalarZero(g, dtypes.Int32)
		}
		tokenTypeEmbed := layers.Embedding(m.Scope.In("token_type_embed"), tokenTypes, m.DType, m.TokenTypeEmbedSize, m.EmbedDim)
		embedded = Add(embedded, broadcastPrefixToMatch(tokenTypeEmbed, embedded))
	}
	return embedded
}

// PrePositionalEncoder applies the positional encoder to the given embeddings before
// the first transformer layer.
//
// This only applies if the positional encoder implements
// the pos.PreEncoder interface (some positional encoders run later).
// Otherwise, or if the encoder is nil, it simply returns x.
//
// This step is done automatically by AllLayers or Logits, but if needed, it can
// be used separately by calling this method.
func (m *Model) PrePositionalEncoder(x *Node, position int, useKVCache bool) *Node {
	if m.posEncoder == nil {
		return x
	}
	preEnc, ok := m.posEncoder.(pos.PreEncoder)
	if !ok {
		// Positional encoder is not a pre-enconder.
		return x
	}

	g := x.Graph()
	seqAxis := 1 // Sequence is always the axis 1 for now.
	posIndices := pos.DynamicSequentialPositions(g, Scalar(g, dtypes.Int32, position), DimensionSpecFor(x, seqAxis))
	return preEnc.PreEncode(x, posIndices, seqAxis)
}

// LogitsFromEmbeddings takes the embeddings of the last attention layer (returned by AllLayers) and computes
// the logits over the vocabulary size. This is the last step of the model.
//
// This step is done automatically by Logits (which builds the full forward path from the tokens), but if needed, it can
// be used separately by calling this method.
func (m *Model) LogitsFromEmbeddings(embeddings *Node) *Node {
	g := embeddings.Graph()
	if g.AnnotationsEnabled() {
		defer m.Scope.PushProfileScope(g, "lm_head")()
	}
	var logits *Node
	outVar := m.Scope.At("output").At("dense").GetVariable("weights")
	if outVar == nil && m.TieWordEmbeddings {
		if embedVar := m.Scope.At("token_embed").GetVariable("embeddings"); embedVar != nil {
			outDenseScope := m.Scope.In("output").In("dense")
			if g.AnnotationsEnabled() {
				defer outDenseScope.PushProfileScope(g)()
			}
			weights := embedVar.NodeValue(g)
			if embedVar.Quantization() != nil {
				qCfg := QuantizedDenseConfig{
					WeightQuantization: embedVar.Quantization().ToGraph(g),
					WeightLayout:       compute.DenseLayoutOutputsInput,
					QuantizedMatmul:    model.GetParamOr(outDenseScope, layers.ParamQuantizedMatmul, true),
				}
				logits = nn.QuantizedDense(embeddings, weights, nil, qCfg)
			} else {
				if weights.DType().IsFloat() && weights.DType() != embeddings.DType() {
					weights = ConvertDType(weights, embeddings.DType())
				}
				logits = nn.Dense(embeddings, weights, nil, compute.DenseLayoutOutputsInput)
			}
		}
	}
	if logits == nil {
		layout := compute.DenseLayoutInputOutputs
		if outVar != nil &&
			(outVar.Quantization() != nil ||
				(m.TransposedProjections && outVar.Shape().Rank() == 2 && outVar.Shape().Dimensions[0] == m.VocabSize && outVar.Shape().Dimensions[1] != m.VocabSize)) {
			layout = compute.DenseLayoutOutputsInput
		}
		logits = layers.NewDense(m.Scope.In("output"), embeddings, m.VocabSize).
			WithLayout(layout).
			Done()
	}
	if m.FinalLogitScale != 0 && m.FinalLogitScale != 1 {
		logits = MulScalar(logits, m.FinalLogitScale)
	}
	if m.FinalLogitSoftCap > 0 {
		logits = nn.SoftCap(logits, m.FinalLogitSoftCap)
	}
	return logits
}

type ropeCacheKey struct {
	enc     *pos.RoPE
	headDim int
	dtype   dtypes.DType
}

// forwardPassCache holds graph nodes shared across layers within a single AllLayers call
// (such as position indices and precomputed RoPE cos/sin tables) to avoid redundant ops per layer.
type forwardPassCache struct {
	posIndices              *Node
	ropeTables              map[ropeCacheKey]*pos.RoPEWithCosSin
	localPrefillMask        *Node // shared [B, S, S] causal+sliding mask for position==0 unwrapped local prefill
	localConcatMask         *Node // shared [B, S, C+S] mask for position>0 concat local prefill
	localConcatCapLen       int
	prunedLastIdx           *Node // scalar int32 index of the single surviving token after KV-shared pruning
	prunedLocalUncachedMask *Node // shared [B, 1, S] mask for uncached local KV-shared layers after pruning
}

func (m *Model) applyQKEncoder(
	layerNum int,
	x, queryProjected, keyProjected, position *Node,
	isShared bool,
	passCache *forwardPassCache,
) (*Node, *Node) {
	posEncoder := m.posEncoder
	if enc := m.layerPosEncoders[layerNum]; enc != nil {
		posEncoder = enc
	}
	if posEncoder == nil {
		return queryProjected, keyProjected
	}

	var posIndices *Node
	if passCache != nil && passCache.posIndices != nil {
		posIndices = passCache.posIndices
	} else {
		g := x.Graph()
		posIndices = DynamicIota(g, dtypes.Int32, 0, DimensionSpecFor(x, 1))
		if position != nil {
			posIndices = Add(posIndices, ConvertDType(position, dtypes.Int32))
		}
		if passCache != nil {
			passCache.posIndices = posIndices
		}
	}

	if ropeEnc, ok := posEncoder.(*pos.RoPE); ok {
		headDim := queryProjected.Shape().Dimensions[queryProjected.Rank()-1]
		var precomputed *pos.RoPEWithCosSin
		if passCache != nil {
			key := ropeCacheKey{enc: ropeEnc, headDim: headDim, dtype: queryProjected.DType()}
			precomputed = passCache.ropeTables[key]
			if precomputed == nil {
				precomputed = ropeEnc.Precompute(x.Graph(), queryProjected.DType(), headDim, queryProjected.Shape().Dimensions[1], posIndices)
				passCache.ropeTables[key] = precomputed
			}
		} else {
			precomputed = ropeEnc.Precompute(x.Graph(), queryProjected.DType(), headDim, queryProjected.Shape().Dimensions[1], posIndices)
		}
		queryProjected = precomputed.Encode(queryProjected, 1)
		if !isShared {
			keyProjected = precomputed.Encode(keyProjected, 1)
		}
		return queryProjected, keyProjected
	}

	if qkEncoder, ok := posEncoder.(pos.QKEncoder); ok {
		if isShared {
			queryProjected, _ = qkEncoder.EncodeQK(queryProjected, queryProjected, posIndices, 1)
		} else {
			queryProjected, keyProjected = qkEncoder.EncodeQK(queryProjected, keyProjected, posIndices, 1)
		}
	}
	return queryProjected, keyProjected
}

// ForwardLayer executes a single transformer layer block depending on the configured architecture.
//
// - layerScope: scope must be already scoped for the layer, e.g. scope.In("layer_0")
// - x: features coming from the previous layer (or token embedding table), shape [batchSize, seqLen, embedDim]
// - position: position node (scalar int32) indicating the current absolute position
// - cache: updated KVCacheNodes map
// - sharedKVs: optional, map of shared key/values for layers that don't project their own KVs
//
// It returns the output of the layer, shape [batchSize, seqLen, embedDim].
func (m *Model) ForwardLayer(layerScope *model.Scope, layerNum int, x *Node, position *Node, cache KVCacheNodes, perLayerInput *Node, sharedKVs KVCacheNodes, options CallOptions) *Node {
	return m.forwardLayer(layerScope, layerNum, x, position, cache, perLayerInput, sharedKVs, nil, options)
}

func (m *Model) forwardLayer(layerScope *model.Scope, layerNum int, x *Node, position *Node, cache KVCacheNodes, perLayerInput *Node, sharedKVs KVCacheNodes, passCache *forwardPassCache, options CallOptions) *Node {
	if g := x.Graph(); g.AnnotationsEnabled() {
		defer layerScope.PushProfileScope(g)()
	}
	if m.Architecture == ArchitectureQwen35 {
		return m.forwardLayerQwen35(layerScope, layerNum, x, position, cache, passCache, options)
	}
	if m.Architecture == ArchitectureGemma || m.Architecture == ArchitectureGemma3 || m.Architecture == ArchitectureGemma4 || m.Architecture == ArchitectureMuseGlimmer {
		return m.forwardLayerGemma(layerScope, layerNum, x, position, cache, perLayerInput, sharedKVs, passCache, options)
	}
	return m.forwardLayerStandard(layerScope, layerNum, x, position, cache, perLayerInput, sharedKVs, passCache, options)
}

func (m *Model) forwardLayerStandard(layerScope *model.Scope, layerNum int, x *Node, position *Node, cache KVCacheNodes, perLayerInput *Node, sharedKVs KVCacheNodes, passCache *forwardPassCache, options CallOptions) *Node {
	residual := x
	var attn *Node

	// Projections
	kvHeads := m.NumKVHeads
	if kvHeads == 0 {
		kvHeads = m.NumHeads
	}

	layerType := GlobalLayer
	if layerNum < len(m.LayerTypes) {
		layerType = m.LayerTypes[layerNum]
	}
	headDim := m.HeadDim
	if layerType == GlobalLayer && m.GlobalHeadDim > 0 {
		headDim = m.GlobalHeadDim
	}

	attnScope := layerScope.In("attn")
	mhaScope := attnScope.At("MultiHeadAttention")
	queryProjected := m.dense(mhaScope.In("query"), x, m.UseBias, m.NumHeads, headDim)

	firstSharedLayer := m.NumLayers - m.NumKVSharedLayers
	isShared := m.NumKVSharedLayers > 0 && layerNum >= firstSharedLayer

	var keyProjected, valueProjected *Node
	var sourceLayerNum int
	var sourceLayerScopePath string
	if isShared {
		sourceLayerNum = m.sourceLayerForShared(layerNum)
		sourceLayerScopePath = m.KVCache.OrderedScopes[sourceLayerNum]
	}

	if !isShared {
		keyProjected = m.dense(mhaScope.In("key"), x, m.UseBias, kvHeads, headDim)
		valueProjected = m.dense(mhaScope.In("value"), x, m.UseBias, kvHeads, headDim)
	} else if cache == nil {
		var ok bool
		keyProjected, ok = sharedKVs[fmt.Sprintf("%d_k", sourceLayerNum)]
		if !ok {
			panic(fmt.Sprintf("Shared key projection not found for source layer %d in layer %d", sourceLayerNum, layerNum))
		}
		valueProjected, ok = sharedKVs[fmt.Sprintf("%d_v", sourceLayerNum)]
		if !ok {
			panic(fmt.Sprintf("Shared value projection not found for source layer %d in layer %d", sourceLayerNum, layerNum))
		}
	}

	// Apply RoPE positional encoding if configured (sharing precomputed cos/sin across layers).
	queryProjected, keyProjected = m.applyQKEncoder(layerNum, x, queryProjected, keyProjected, position, isShared, passCache)

	if cache == nil && !isShared && sharedKVs != nil {
		sharedKVs[fmt.Sprintf("%d_k", layerNum)] = keyProjected
		sharedKVs[fmt.Sprintf("%d_v", layerNum)] = valueProjected
	}

	if cache != nil {
		attn = m.buildCachedAttention(attnScope, layerNum, x, queryProjected, keyProjected, valueProjected, nil, position, cache, sharedKVs, passCache, isShared, sourceLayerNum, sourceLayerScopePath, layerType, kvHeads, headDim, options)
	} else {
		attn = m.buildUncachedAttention(attnScope, x, queryProjected, keyProjected, valueProjected, nil, layerType, kvHeads, headDim, isShared, passCache, options)
	}

	x = Add(residual, attn)
	x = m.normalize(layerScope.In("norm1"), x, m.Normalization)

	residual = x
	ff := m.denseWithActivation(layerScope.In("ff1"), x, m.UseBias, m.Activation, m.FFNDim*m.Activation.HiddenDimMultiplier())
	if m.Dropout > 0 {
		ff = layers.Dropout(layerScope.In("ff_dropout"), ff, Scalar(ff.Graph(), ff.DType(), m.Dropout))
	}
	ff = m.dense(layerScope.In("ff2"), ff, m.UseBias, m.EmbedDim)
	x = Add(residual, ff)
	x = m.normalize(layerScope.In("norm2"), x, m.Normalization)
	return x
}

// normalize according to configuration.
// dense behaves like layers.Dense but checks whether the model is configured to use transposed projections.
// If it is, it computes the dense layer using DenseWithLayout with DenseLayoutOutputsInput, expecting weights in the format [outDim, inDim].
// PyTorch nn.Linear stores its matrix in this transposed format.
func (m *Model) dense(scope *model.Scope, op *Node, useBias bool, outputDims ...int) *Node {
	return m.denseWithActivation(scope, op, useBias, activation.TypeNone, outputDims...)
}

func (m *Model) denseWithActivation(scope *model.Scope, op *Node, useBias bool, act activation.Type, outputDims ...int) *Node {
	layout := compute.DenseLayoutInputOutputs
	if m.TransposedProjections {
		layout = compute.DenseLayoutOutputsInput
	}
	return layers.NewDense(scope, op, outputDims...).
		WithBias(useBias).
		WithLayout(layout).
		WithActivation(act).
		Done()
}

func (m *Model) normalize(scope *model.Scope, operand *Node, normType string) *Node {
	return m.normalizeWithParams(scope, operand, normType, m.NormEpsilon, m.RMSNormOffset)
}

func (m *Model) normalizeWithParams(scope *model.Scope, operand *Node, normType string, eps, rmsOffset float64) *Node {
	if normType == layers.NormalizationNone {
		return operand
	}
	switch normType {
	case layers.NormalizationRMSNorm:
		builder := norm.RMSNorm(scope, operand).WithEpsilon(eps).WithDType(m.NormDType)
		if m.Architecture == ArchitectureGemma || m.Architecture == ArchitectureGemma3 || m.Architecture == ArchitectureGemma4 || m.Architecture == ArchitectureQwen35 || m.Architecture == ArchitectureMuseGlimmer {
			if rmsOffset != 0 {
				builder = builder.WithScaleOffset(rmsOffset)
			}
		}
		return builder.Done()
	case layers.NormalizationLayerNorm:
		return norm.LayerNorm(scope, operand, -1).Epsilon(eps).WithDType(m.NormDType).Done()
	case layers.NormalizationDyT:
		if m.NormDType != dtypes.InvalidDType && m.NormDType != operand.DType() {
			exceptions.Panicf("NormDType=%s is not supported with DynamicTanh (expected %s)", m.NormDType, operand.DType())
		}
		return norm.DynamicTanh(scope, operand).WithAlpha(m.DyTAlpha).Done()
	default:
		exceptions.Panicf("unsupported normalization type: %q", normType)
		return nil
	}
}

func (m *Model) forwardLayerGemma(layerScope *model.Scope, layerNum int, x *Node, position *Node, cache KVCacheNodes, perLayerInput *Node, sharedKVs KVCacheNodes, passCache *forwardPassCache, options CallOptions) *Node {
	residual := x

	// Pre-attention normalization.
	x = m.normalize(layerScope.In("input_norm"), x, m.Normalization)

	// Projections
	kvHeads := m.NumKVHeads
	if kvHeads == 0 {
		kvHeads = m.NumHeads
	}

	layerType := GlobalLayer
	if layerNum < len(m.LayerTypes) {
		layerType = m.LayerTypes[layerNum]
	}
	headDim := m.HeadDim
	if layerType == GlobalLayer && m.GlobalHeadDim > 0 {
		headDim = m.GlobalHeadDim
	}

	selfAttnScope := layerScope.In("self_attn")
	mhaScope := selfAttnScope.At("MultiHeadAttention")
	queryProjected := m.dense(mhaScope.In("query"), x, m.UseBias, m.NumHeads, headDim)

	firstSharedLayer := m.NumLayers - m.NumKVSharedLayers
	isShared := m.NumKVSharedLayers > 0 && layerNum >= firstSharedLayer

	var keyProjected, valueProjected *Node
	var sourceLayerNum int
	var sourceLayerScopePath string
	if isShared {
		sourceLayerNum = m.sourceLayerForShared(layerNum)
		sourceLayerScopePath = m.KVCache.OrderedScopes[sourceLayerNum]
	}

	if !isShared {
		keyProjected = m.dense(mhaScope.In("key"), x, m.UseBias, kvHeads, headDim)
		valueProjected = m.dense(mhaScope.In("value"), x, m.UseBias, kvHeads, headDim)
	} else if cache == nil {
		var ok bool
		keyProjected, ok = sharedKVs[fmt.Sprintf("%d_k", sourceLayerNum)]
		if !ok {
			panic(fmt.Sprintf("Shared key projection not found for source layer %d in layer %d", sourceLayerNum, layerNum))
		}
		valueProjected, ok = sharedKVs[fmt.Sprintf("%d_v", sourceLayerNum)]
		if !ok {
			panic(fmt.Sprintf("Shared value projection not found for source layer %d in layer %d", sourceLayerNum, layerNum))
		}
	}

	var outputGate *Node
	if m.Architecture == ArchitectureMuseGlimmer {
		outputGate = m.dense(mhaScope.In("gate"), x, m.UseBias, m.NumHeads*headDim)
	}

	// Apply QK RMSNorm if Gemma 3, Gemma 4, or Muse Glimmer
	if m.Architecture == ArchitectureGemma3 || m.Architecture == ArchitectureGemma4 || m.Architecture == ArchitectureMuseGlimmer {
		queryBuilder := norm.RMSNorm(mhaScope.Shared("query"), queryProjected).WithEpsilon(m.NormEpsilon).WithNormalizationAxes(-1).WithDType(m.NormDType)
		if m.QKNormScaleless {
			queryBuilder = queryBuilder.WithScale(false)
		} else if m.RMSNormOffset != 0 {
			queryBuilder = queryBuilder.WithScaleOffset(m.RMSNormOffset)
		}
		queryProjected = queryBuilder.Done()
		if !isShared {
			keyBuilder := norm.RMSNorm(mhaScope.Shared("key"), keyProjected).WithEpsilon(m.NormEpsilon).WithNormalizationAxes(-1).WithDType(m.NormDType)
			if m.QKNormScaleless {
				keyBuilder = keyBuilder.WithScale(false)
			} else if m.RMSNormOffset != 0 {
				keyBuilder = keyBuilder.WithScaleOffset(m.RMSNormOffset)
			}
			keyProjected = keyBuilder.Done()

			if m.Architecture == ArchitectureGemma4 {
				valueProjected = norm.RMSNorm(mhaScope.Shared("value"), valueProjected).WithEpsilon(m.NormEpsilon).WithNormalizationAxes(-1).WithScale(false).Done()
			}
		}
	}

	// Apply RoPE positional encoding if configured (sharing precomputed cos/sin across layers).
	queryProjected, keyProjected = m.applyQKEncoder(layerNum, x, queryProjected, keyProjected, position, isShared, passCache)

	if cache == nil && !isShared && sharedKVs != nil {
		sharedKVs[fmt.Sprintf("%d_k", layerNum)] = keyProjected
		sharedKVs[fmt.Sprintf("%d_v", layerNum)] = valueProjected
	}

	var attn *Node
	if cache != nil {
		attn = m.buildCachedAttention(selfAttnScope, layerNum, x, queryProjected, keyProjected, valueProjected, outputGate, position, cache, sharedKVs, passCache, isShared, sourceLayerNum, sourceLayerScopePath, layerType, kvHeads, headDim, options)
	} else {
		attn = m.buildUncachedAttention(selfAttnScope, x, queryProjected, keyProjected, valueProjected, outputGate, layerType, kvHeads, headDim, isShared, passCache, options)
	}

	postNormEps := m.PostNormEpsilon
	if postNormEps == 0 {
		postNormEps = m.NormEpsilon
	}

	// Post-attention normalization.
	attn = m.normalizeWithParams(layerScope.In("post_attention_norm"), attn, m.Normalization, postNormEps, m.RMSNormOffset)
	x = Add(residual, attn)
	residual = x

	// Pre-feedforward normalization
	x = m.normalize(layerScope.In("pre_feedforward_norm"), x, m.Normalization)

	// Gemma uses SwiGLU: gate_proj, up_proj, down_proj
	// Notice: it is not using activation.SwiGLU and instead doing the projections separately.
	ffnDim := m.FFNDim
	if m.UseDoubleWideMLP && isShared {
		ffnDim *= 2
	}
	ffScope := layerScope.In("mlp")
	gate := m.dense(ffScope.In("gate_proj"), x, m.UseBias, ffnDim)
	up := m.dense(ffScope.In("up_proj"), x, m.UseBias, ffnDim)
	switchedNode := activation.Apply(m.Activation, gate)
	ff := Mul(switchedNode, up)

	if m.Dropout > 0 {
		ff = layers.Dropout(ffScope.In("ff_dropout"), ff, Scalar(ff.Graph(), ff.DType(), m.Dropout))
	}
	ff = m.dense(ffScope.In("down_proj"), ff, m.UseBias, m.EmbedDim)

	// Post-feedforward normalization
	ff = m.normalizeWithParams(layerScope.In("post_feedforward_norm"), ff, m.Normalization, postNormEps, m.RMSNormOffset)
	x = Add(residual, ff)

	if perLayerInput != nil {
		residualLayer := x
		pleGate := m.dense(layerScope.In("per_layer_input_gate"), x, false, m.HiddenSizePerLayerInput)
		pleGate = activation.Apply(m.Activation, pleGate) // act_fn (GELU)
		pleGated := Mul(pleGate, perLayerInput)
		pleProj := m.dense(layerScope.In("per_layer_projection"), pleGated, false, m.EmbedDim)
		pleBuilder := norm.RMSNorm(layerScope.In("post_per_layer_input_norm"), pleProj).WithEpsilon(m.NormEpsilon).WithDType(m.NormDType)
		if m.RMSNormOffset != 0 {
			pleBuilder = pleBuilder.WithScaleOffset(m.RMSNormOffset)
		}
		pleProj = pleBuilder.Done()
		x = Add(residualLayer, pleProj)
	}

	if m.HiddenSizePerLayerInput > 0 {
		layerScalarVar := layerScope.VariableWithShape("layer_scalar", shapes.Make(m.DType, 1))
		x = Mul(x, Squeeze(layerScalarVar.NodeValue(x.Graph())))
	}

	return x
}

// buildUncachedAttention computes multi-head attention without a KV cache, handling both
// full-sequence layers and pruned KV-shared layers (where query has length 1 at logical index
// passCache.prunedLastIdx while key/value retain the full prefill sequence length).
func (m *Model) buildUncachedAttention(
	attnScope *model.Scope,
	x, queryProjected, keyProjected, valueProjected, outputGate *Node,
	layerType LayerType,
	kvHeads, headDim int,
	isShared bool,
	passCache *forwardPassCache,
	options CallOptions,
) *Node {
	batchSpec := DimensionSpecFor(x, 0)
	qSeqSpec := DimensionSpecFor(x, 1)
	kSeqSpec := DimensionSpecFor(keyProjected, 1)
	qReshaped := DynamicReshape(queryProjected, batchSpec, qSeqSpec, StaticDim(m.NumHeads*headDim))
	kReshaped := DynamicReshape(keyProjected, batchSpec, kSeqSpec, StaticDim(kvHeads*headDim))
	vReshaped := DynamicReshape(valueProjected, batchSpec, kSeqSpec, StaticDim(kvHeads*headDim))

	attnBuilder := attention.MultiHeadAttention(attnScope, qReshaped, kReshaped, vReshaped, m.NumHeads, headDim).
		UseTransposedWeights(m.TransposedProjections).
		WithNumKVHeads(kvHeads).
		WithPreProjected(true).
		WithOutputDim(m.EmbedDim).
		WithScoreSoftCap(m.AttentionScoreSoftCap).
		WithQueryKeyScale(m.QueryKeyScale)
	if outputGate != nil {
		attnBuilder.WithOutputGate(outputGate)
	}

	slidingWindow := 0
	if layerType == LocalLayer {
		slidingWindow = m.SlidingWindow
	}

	if isShared && passCache != nil && passCache.prunedLastIdx != nil {
		g := x.Graph()
		lastIdx := passCache.prunedLastIdx
		if slidingWindow > 0 {
			mask := passCache.prunedLocalUncachedMask
			if mask == nil {
				kIdx := DynamicIota(g, dtypes.Int32, 0, kSeqSpec)
				var valid *Node
				if m.UseCausalMask {
					valid = LogicalAnd(LessOrEqual(kIdx, lastIdx), LessThan(Sub(lastIdx, kIdx), Const(g, int32(slidingWindow))))
				} else {
					valid = LessThan(Abs(Sub(lastIdx, kIdx)), Const(g, int32(slidingWindow)))
					if options.SeqLen != nil {
						valid = LogicalAnd(valid, LessOrEqual(kIdx, lastIdx))
					}
				}
				mask = DynamicBroadcastInDim(valid, []int{2}, batchSpec, qSeqSpec, kSeqSpec)
				passCache.prunedLocalUncachedMask = mask
			}
			attnBuilder.WithQueryKeyMatrixMask(mask)
		} else if m.UseCausalMask || options.SeqLen != nil {
			qLenNode := DynamicBroadcastInDim(Const(g, int32(1)), nil, batchSpec)
			kvLenNode := DynamicBroadcastInDim(AddScalar(lastIdx, 1), nil, batchSpec)
			attnBuilder.WithSeqLens(qLenNode, kvLenNode)
		}
	} else {
		if options.AttentionMask != nil {
			attnBuilder.WithMask(options.AttentionMask)
		}
		if options.SeqLen != nil {
			attnBuilder.WithSeqLens(options.SeqLen, options.SeqLen)
		}
		if m.UseCausalMask {
			attnBuilder.WithCausalMask(true)
		}
		if slidingWindow > 0 {
			attnBuilder.WithSlidingWindow(slidingWindow)
		}
	}

	if !m.UseBias {
		attnBuilder.UseProjectionBias(false)
	}
	if m.Dropout > 0 {
		dropoutRate := Scalar(x.Graph(), x.DType(), m.Dropout)
		attnBuilder.WithDropout(dropoutRate)
	}
	return attnBuilder.Done()
}

// buildCachedAttention computes multi-head attention against the KV cache.
//
// For single-token autoregressive decoding (qSeqLen == 1) without attention sinks or an external
// attention mask, it passes the active KV sequence length (min(position+1, cacheSeqLen)) directly
// via MultiHeadAttention.WithSeqLens instead of building a dense boolean mask. Backends that
// implement FusedScaledDotProductAttention (such as the Go backend and cuDNN) stop their inner
// attention loop at activeKVLen directly on the padded KV cache buffer (zero copy, zero mask),
// while backends without fused SDPA fall back to masking automatically.
func (m *Model) buildCachedAttention(
	attnScope *model.Scope,
	layerNum int,
	x, queryProjected, keyProjected, valueProjected, outputGate, position *Node,
	cache KVCacheNodes,
	sharedKVs KVCacheNodes,
	passCache *forwardPassCache,
	isShared bool,
	sourceLayerNum int,
	sourceLayerScopePath string,
	layerType LayerType,
	kvHeads, headDim int,
	options CallOptions,
) *Node {
	return m.buildCachedAttentionWithCacheScope(
		attnScope, attnScope, layerNum,
		x, queryProjected, keyProjected, valueProjected, outputGate, position,
		cache, sharedKVs, passCache, isShared, sourceLayerNum, sourceLayerScopePath,
		layerType, kvHeads, headDim, options,
	)
}

func (m *Model) buildCachedAttentionWithCacheScope(
	attnScope *model.Scope,
	cacheScope *model.Scope,
	layerNum int,
	x, queryProjected, keyProjected, valueProjected, outputGate, position *Node,
	cache KVCacheNodes,
	sharedKVs KVCacheNodes,
	passCache *forwardPassCache,
	isShared bool,
	sourceLayerNum int,
	sourceLayerScopePath string,
	layerType LayerType,
	kvHeads, headDim int,
	options CallOptions,
) *Node {
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	qSeqLen := x.Shape().Dimensions[1]

	slidingWindow := 0
	if layerType == LocalLayer {
		slidingWindow = m.SlidingWindow
	}

	// For multi-token or dynamic-length updates on a sliding-window LocalLayer, writing into
	// the fixed-size ring buffer BEFORE attending would overwrite earlier keys that queries in
	// the same chunk still need (e.g. a 1024-token prompt with a 512-token sliding window, or
	// chunked/suffix prefill crossing the ring-buffer wrap boundary).
	// Instead:
	//   - At constant position 0: attend directly on the unwrapped keyProjected/valueProjected
	//     with causal + slidingWindow masking (sharing them via sharedKVs for KV-shared layers),
	//     and store the tail in the ring buffer via KVCache.Update.
	//   - At runtime position > 0: attend on Concatenate([prevK, nextK], seqAxis) with exact
	//     pre-update ring-buffer positions + new positions (also shared via sharedKVs), then
	//     update the ring buffer via KVCache.Update.
	if slidingWindow > 0 && qSeqLen != 1 {
		if kvcache.IsConstZeroInt(position) {
			var attnK, attnV *Node
			if isShared {
				attnK = sharedKVs[fmt.Sprintf("%d_k", sourceLayerNum)]
				attnV = sharedKVs[fmt.Sprintf("%d_v", sourceLayerNum)]
			} else {
				attnK, attnV = keyProjected, valueProjected
				if sharedKVs != nil {
					sharedKVs[fmt.Sprintf("%d_k", layerNum)] = attnK
					sharedKVs[fmt.Sprintf("%d_v", layerNum)] = attnV
				}
				m.KVCache.Update(attnScope, cache, keyProjected, valueProjected, position)
			}

			qReshaped := DynamicReshape(queryProjected, batchSpec, seqSpec, StaticDim(m.NumHeads*headDim))
			kReshaped := DynamicReshape(attnK, batchSpec, seqSpec, StaticDim(kvHeads*headDim))
			vReshaped := DynamicReshape(attnV, batchSpec, seqSpec, StaticDim(kvHeads*headDim))

			attnBuilder := attention.MultiHeadAttention(attnScope, qReshaped, kReshaped, vReshaped, m.NumHeads, headDim).
				UseTransposedWeights(m.TransposedProjections).
				WithNumKVHeads(kvHeads).
				WithPreProjected(true).
				WithOutputDim(m.EmbedDim).
				WithScoreSoftCap(m.AttentionScoreSoftCap).
				WithQueryKeyScale(m.QueryKeyScale)

			// Share the [B, S, S] causal+sliding mask across all local layers in this forward pass.
			var localMask *Node
			if passCache != nil && options.AttentionMask == nil && options.SeqLen == nil {
				localMask = passCache.localPrefillMask
			}
			if localMask == nil {
				g := x.Graph()
				qIdx := ExpandDims(DynamicIota(g, dtypes.Int32, 0, seqSpec), -1) // [S, 1]
				kIdx := ExpandDims(DynamicIota(g, dtypes.Int32, 0, seqSpec), 0)  // [1, S]
				var mask2D *Node
				if m.UseCausalMask {
					mask2D = LogicalAnd(GreaterOrEqual(qIdx, kIdx), LessThan(Sub(qIdx, kIdx), Const(g, int32(slidingWindow))))
				} else {
					mask2D = LessThan(Abs(Sub(qIdx, kIdx)), Const(g, int32(slidingWindow)))
				}
				localMask = DynamicBroadcastInDim(mask2D, []int{1, 2}, batchSpec, seqSpec, seqSpec)
				if passCache != nil && options.AttentionMask == nil && options.SeqLen == nil {
					passCache.localPrefillMask = localMask
				}
			}
			if options.SeqLen != nil {
				seqLenI32 := ConvertDType(options.SeqLen, dtypes.Int32)
				if seqLenI32.Rank() == 0 {
					seqLenI32 = DynamicBroadcastInDim(seqLenI32, nil, batchSpec)
				}
				seqLenBC := ExpandDims(seqLenI32, 1, 2) // [B, 1, 1]
				kValid := LessThan(ExpandAxes(DynamicIota(x.Graph(), dtypes.Int32, 0, seqSpec), 0, 1), seqLenBC)
				localMask = LogicalAnd(localMask, BroadcastLike(kValid, localMask))
			}
			if options.AttentionMask != nil {
				expandedMask := ExpandDims(options.AttentionMask, 1)
				expandedMask = BroadcastLike(expandedMask, localMask)
				localMask = LogicalAnd(localMask, expandedMask)
			}
			attnBuilder.WithQueryKeyMatrixMask(localMask)
			if outputGate != nil {
				attnBuilder.WithOutputGate(outputGate)
			}
			if !m.UseBias {
				attnBuilder.UseProjectionBias(false)
			}
			if m.Dropout > 0 {
				attnBuilder.WithDropout(Scalar(x.Graph(), x.DType(), m.Dropout))
			}
			return attnBuilder.Done()
		}

		// Multi-token update at runtime position > 0: attend against [prevK, nextK] before overwriting cache.
		seqAxis := 2
		if m.KVCache.Layout == attention.LayoutBSHD {
			seqAxis = 1
		}
		var prevKeyForMask, concatK, concatV *Node
		if isShared {
			prevKeyForMask, _ = m.KVCache.Get(cache, sourceLayerScopePath)
			concatK = sharedKVs[fmt.Sprintf("%d_k", sourceLayerNum)]
			concatV = sharedKVs[fmt.Sprintf("%d_v", sourceLayerNum)]
		} else {
			prevK, prevV := m.KVCache.Get(cache, attnScope.Scope())
			prevKeyForMask = prevK
			nextKLayout, nextVLayout := m.KVCache.ConvertToCacheLayout(attnScope, cache, keyProjected, valueProjected)
			concatK = Concatenate([]*Node{prevK, nextKLayout}, seqAxis)
			concatV = Concatenate([]*Node{prevV, nextVLayout}, seqAxis)
			if sharedKVs != nil {
				sharedKVs[fmt.Sprintf("%d_k", layerNum)] = concatK
				sharedKVs[fmt.Sprintf("%d_v", layerNum)] = concatV
			}
			m.KVCache.Update(attnScope, cache, keyProjected, valueProjected, position)
		}

		var concatSeqSpec DimensionSpec
		if m.KVCache.Layout == attention.LayoutBSHD {
			concatSeqSpec = DimensionSpecFor(concatK, 1)
		} else if kvHeads == 1 {
			concatSeqSpec = DimensionSpecFor(concatK, 2)
		} else {
			concatK = TransposeAllDims(concatK, 0, 2, 1, 3)
			concatV = TransposeAllDims(concatV, 0, 2, 1, 3)
			concatSeqSpec = DimensionSpecFor(concatK, 1)
		}

		qReshaped := DynamicReshape(queryProjected, batchSpec, seqSpec, StaticDim(m.NumHeads*headDim))
		kReshaped := DynamicReshape(concatK, batchSpec, concatSeqSpec, StaticDim(kvHeads*headDim))
		vReshaped := DynamicReshape(concatV, batchSpec, concatSeqSpec, StaticDim(kvHeads*headDim))

		attnBuilder := attention.MultiHeadAttention(attnScope, qReshaped, kReshaped, vReshaped, m.NumHeads, headDim).
			UseTransposedWeights(m.TransposedProjections).
			WithNumKVHeads(kvHeads).
			WithPreProjected(true).
			WithOutputDim(m.EmbedDim).
			WithScoreSoftCap(m.AttentionScoreSoftCap).
			WithQueryKeyScale(m.QueryKeyScale)

		cacheCapLen := prevKeyForMask.Shape().Dimensions[seqAxis]
		var customMask *Node
		if passCache != nil && options.AttentionMask == nil && passCache.localConcatMask != nil && passCache.localConcatCapLen == cacheCapLen {
			customMask = passCache.localConcatMask
		} else {
			customMask = m.KVCache.BuildConcatAttentionMask(prevKeyForMask, x, position, m.UseCausalMask, slidingWindow)
			if passCache != nil && options.AttentionMask == nil {
				passCache.localConcatMask = customMask
				passCache.localConcatCapLen = cacheCapLen
			}
		}
		if options.AttentionMask != nil {
			expandedMask := ExpandDims(options.AttentionMask, 1)
			expandedMask = BroadcastLike(expandedMask, customMask)
			customMask = LogicalAnd(customMask, expandedMask)
		}
		attnBuilder.WithQueryKeyMatrixMask(customMask)
		if outputGate != nil {
			attnBuilder.WithOutputGate(outputGate)
		}
		if !m.UseBias {
			attnBuilder.UseProjectionBias(false)
		}
		if m.Dropout > 0 {
			attnBuilder.WithDropout(Scalar(x.Graph(), x.DType(), m.Dropout))
		}
		return attnBuilder.Done()
	}

	var fullKey, fullValue *Node
	if isShared {
		fullKey, fullValue = m.KVCache.Get(cache, sourceLayerScopePath)
	} else {
		m.KVCache.Update(cacheScope, cache, keyProjected, valueProjected, position)
		fullKey, fullValue = m.KVCache.Get(cache, cacheScope.Scope())
	}

	// KVCache stores tensors in either BSHD [B, cacheSeqLen, kvHeads, headDim] (zero-transpose)
	// or BHSD [B, kvHeads, cacheSeqLen, headDim]. When BHSD is used with kvHeads == 1, BHSD and
	// BSHD have identical flat memory layout, so skip TransposeAllDims.
	var cacheSeqSpec DimensionSpec
	var cacheSeqLen int
	if m.KVCache.Layout == attention.LayoutBSHD {
		cacheSeqSpec = DimensionSpecFor(fullKey, 1)
		cacheSeqLen = fullKey.Shape().Dimensions[1]
	} else if kvHeads == 1 {
		cacheSeqSpec = DimensionSpecFor(fullKey, 2)
		cacheSeqLen = fullKey.Shape().Dimensions[2]
	} else {
		fullKey = TransposeAllDims(fullKey, 0, 2, 1, 3)
		fullValue = TransposeAllDims(fullValue, 0, 2, 1, 3)
		cacheSeqSpec = DimensionSpecFor(fullKey, 1)
		cacheSeqLen = fullKey.Shape().Dimensions[1]
	}

	qReshaped := DynamicReshape(queryProjected, batchSpec, seqSpec, StaticDim(m.NumHeads*headDim))
	kReshaped := DynamicReshape(fullKey, batchSpec, cacheSeqSpec, StaticDim(kvHeads*headDim))
	vReshaped := DynamicReshape(fullValue, batchSpec, cacheSeqSpec, StaticDim(kvHeads*headDim))

	attnBuilder := attention.MultiHeadAttention(attnScope, qReshaped, kReshaped, vReshaped, m.NumHeads, headDim).
		UseTransposedWeights(m.TransposedProjections).
		WithNumKVHeads(kvHeads).
		WithPreProjected(true).
		WithOutputDim(m.EmbedDim).
		WithScoreSoftCap(m.AttentionScoreSoftCap).
		WithQueryKeyScale(m.QueryKeyScale)

	// Zero-copy active-length path for single-token decode (qSeqLen == 1):
	// All positions [0, min(position+1, cacheSeqLen)) are valid, causal, and within slidingWindow
	// whenever SinkPositions == 0 and either slidingWindow == 0 (global) or cacheSeqLen <= slidingWindow (local ring buffer).
	useZeroCopyDecode := options.AttentionMask == nil &&
		m.KVCache.SinkPositions == 0 &&
		qSeqLen == 1 &&
		(slidingWindow == 0 || (cacheSeqLen != shapes.DynamicDim && cacheSeqLen <= slidingWindow))

	// Zero-copy active-length + causal path for contiguous prefill starting at position 0:
	// All valid KV positions are [0, qSeqLen) without wrapping (so SinkPositions never triggers),
	// and when qSeqLen <= slidingWindow (or slidingWindow == 0), every causal pair (q >= k) is
	// already within the sliding window. Using WithSeqLens + WithCausalMask avoids materializing
	// a dense [B, Sq, Skv] boolean mask and lets fused SDPA stop each row at min(qSeqLen, qIdx+1).
	useZeroCopyPrefill := !useZeroCopyDecode &&
		options.AttentionMask == nil &&
		kvcache.IsConstZeroInt(position) &&
		((qSeqLen > 1 &&
			(cacheSeqLen == shapes.DynamicDim || qSeqLen <= cacheSeqLen) &&
			(slidingWindow == 0 || qSeqLen <= slidingWindow)) ||
			(qSeqLen == shapes.DynamicDim &&
				(slidingWindow == 0 || (cacheSeqLen != shapes.DynamicDim && cacheSeqLen <= slidingWindow))))

	if useZeroCopyDecode {
		g := x.Graph()
		qSeqLenNode := DynamicBroadcastInDim(Const(g, int32(1)), nil, batchSpec)
		kvSeqLenScalar := AddScalar(ConvertDType(position, dtypes.Int32), 1)
		if cacheSeqLen != shapes.DynamicDim {
			kvSeqLenScalar = MinScalar(kvSeqLenScalar, cacheSeqLen)
		}
		kvSeqLenNode := DynamicBroadcastInDim(kvSeqLenScalar, nil, batchSpec)
		attnBuilder.WithSeqLens(qSeqLenNode, kvSeqLenNode)
	} else if useZeroCopyPrefill {
		var qSeqLenNode *Node
		if options.SeqLen != nil {
			qSeqLenNode = ConvertDType(options.SeqLen, dtypes.Int32)
			if qSeqLenNode.Rank() == 0 {
				qSeqLenNode = DynamicBroadcastInDim(qSeqLenNode, nil, batchSpec)
			}
		} else {
			qSeqLenScalar := ConvertDType(DimensionSize(x, 1), dtypes.Int32)
			qSeqLenNode = DynamicBroadcastInDim(qSeqLenScalar, nil, batchSpec)
		}
		attnBuilder.WithSeqLens(qSeqLenNode, qSeqLenNode)
		if m.UseCausalMask {
			attnBuilder.WithCausalMask(true)
		}
	} else {
		maskScope := cacheScope
		if isShared {
			maskScope = attnScope.Store().Scope(sourceLayerScopePath)
		}
		customMask := m.KVCache.BuildAttentionMask(maskScope, cache, x, position, m.UseCausalMask, slidingWindow)
		if options.AttentionMask != nil {
			expandedMask := ExpandDims(options.AttentionMask, 1)
			expandedMask = BroadcastLike(expandedMask, customMask)
			customMask = LogicalAnd(customMask, expandedMask)
		}
		attnBuilder.WithQueryKeyMatrixMask(customMask)
	}

	if outputGate != nil {
		attnBuilder.WithOutputGate(outputGate)
	}
	if !m.UseBias {
		attnBuilder.UseProjectionBias(false)
	}
	if m.Dropout > 0 {
		dropoutRate := Scalar(x.Graph(), x.DType(), m.Dropout)
		attnBuilder.WithDropout(dropoutRate)
	}
	return attnBuilder.Done()
}

// WithEmbedNormalization sets the normalization type ("layer", "rms", "none" or "")
// to be applied only once after the token embeddings and before the first transformer layer.
func (m *Model) WithEmbedNormalization(norm string) *Model {
	if norm == "" {
		norm = layers.NormalizationNone
	}
	m.EmbedNormalization = norm
	return m
}

func broadcastPrefixToMatch(x, target *Node) *Node {
	for x.Rank() < target.Rank() {
		x = ExpandAxes(x, 0)
	}
	return BroadcastLike(x, target)
}

// WithTokenTypeEmbedding an extra constant embedding based on the "token type".
//
// In BERT models it is the sentence id, when classifying two sentences, and the vocabSize defaults to 2.
//
// The EmbedTokens will default to use the TokenType 0 (the default), but you can use EmbedTokensWithType to
// select a different index.
func (m *Model) WithTokenTypeEmbedding(vocabSize int) *Model {
	m.TokenTypeEmbedSize = vocabSize
	return m
}

// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	_ "github.com/gomlx/gomlx/backends/default"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/layers/attention/pos"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestModel groups transformer model tests.
func TestModel(t *testing.T) {
	t.Run("Defaults", func(t *testing.T) {
		cfg := New(nil).
			WithVocabSize(1000).
			WithEmbedDim(128).
			WithNumLayers(4).
			WithNumHeads(8).
			WithHeadDim(16)
		assert.Equal(t, 1000, cfg.VocabSize)
		assert.Equal(t, 128, cfg.EmbedDim)
		assert.Equal(t, 4, cfg.NumLayers)
		assert.Equal(t, 8, cfg.NumHeads)
		assert.Equal(t, 16, cfg.HeadDim)
		assert.Equal(t, 512, cfg.FFNDim)
		assert.Equal(t, 512, cfg.MaxPosEmbed)
		assert.Equal(t, dtypes.Float32, cfg.DType)
		assert.Equal(t, 0.0, cfg.Dropout)
		assert.Nil(t, cfg.posEncoder)
		assert.Equal(t, cfg.Normalization, layers.NormalizationLayerNorm)
		assert.True(t, cfg.UseBias)
	})

	t.Run("Builders", func(t *testing.T) {
		cfg := New(nil).
			WithVocabSize(1000).
			WithEmbedDim(128).
			WithNumLayers(4).
			WithNumHeads(8).
			WithHeadDim(16).
			WithFFNDim(256).
			WithMaxPosEmbed(1024).
			WithDType(dtypes.Float16).
			WithDropout(0.1).
			WithRoPE(5000.0).
			WithNormalization("").
			WithBias(false)
		assert.Equal(t, 256, cfg.FFNDim)
		assert.Equal(t, 1024, cfg.MaxPosEmbed)
		assert.Equal(t, dtypes.Float16, cfg.DType)
		assert.Equal(t, 0.1, cfg.Dropout)
		require.NotNil(t, cfg.posEncoder)
		rope, ok := cfg.posEncoder.(*pos.RoPE)
		require.True(t, ok)
		assert.Equal(t, 5000.0, rope.BaseFreq)
		assert.Equal(t, cfg.Normalization, layers.NormalizationNone)
		assert.False(t, cfg.UseBias)
	})

	t.Run("NewFromScope", func(t *testing.T) {
		store := model.NewStore()
		scope := store.RootScope()
		scope.SetParams(map[string]any{
			ParamVocabSize:     1000,
			ParamEmbedDim:      128,
			ParamNumLayers:     4,
			ParamNumHeads:      8,
			ParamHeadDim:       16,
			ParamFFNDim:        256,
			ParamMaxPosEmbed:   1024,
			ParamDType:         "float16",
			ParamDropout:       0.1,
			ParamUseRoPE:       true,
			ParamRoPEBaseFreq:  5000.0,
			ParamUseBias:       false,
			ParamNormalization: "none", // layers.NormalizationNone or "".
		})

		cfg := New(scope)
		assert.Equal(t, 1000, cfg.VocabSize)
		assert.Equal(t, 128, cfg.EmbedDim)
		assert.Equal(t, 4, cfg.NumLayers)
		assert.Equal(t, 8, cfg.NumHeads)
		assert.Equal(t, 16, cfg.HeadDim)
		assert.Equal(t, 256, cfg.FFNDim)
		assert.Equal(t, 1024, cfg.MaxPosEmbed)
		assert.Equal(t, dtypes.Float16, cfg.DType)
		assert.Equal(t, 0.1, cfg.Dropout)
		require.NotNil(t, cfg.posEncoder)
		rope, ok := cfg.posEncoder.(*pos.RoPE)
		require.True(t, ok)
		assert.Equal(t, 5000.0, rope.BaseFreq)
		assert.Equal(t, cfg.Normalization, layers.NormalizationNone)
		assert.False(t, cfg.UseBias)
	})

	t.Run("ValidationRejectsMissingConfig", func(t *testing.T) {
		assert.Panics(t, func() {
			New(nil).validate(CallOptions{})
		})
	})

	t.Run("ValidationRejectsBothMaskAndSeqLen", func(t *testing.T) {
		assert.Panics(t, func() {
			backend := testutil.BuildTestBackend()
			g := NewGraph(backend, "test")
			mask := ScalarZero(g, dtypes.Int32)
			seqLen := ScalarZero(g, dtypes.Int32)
			m := New(nil).WithVocabSize(10).WithEmbedDim(16).WithNumLayers(1).WithNumHeads(1).WithHeadDim(16)
			m.validate(CallOptions{AttentionMask: mask, SeqLen: seqLen})
		})
	})
}

// TestTransformerBuilder groups transformer builder/exposed functions tests.
func TestTransformerBuilder(t *testing.T) {
	t.Run("BuildGraph", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		g := NewGraph(backend, "BuildGraph")
		tokens := IotaFull(g, shapes.Make(dtypes.Int32, 2, 8))
		cfg := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128)
		tokens = Mod(tokens, Const(g, int32(cfg.VocabSize)))
		logits := cfg.Logits(tokens, CallOptions{})
		require.NotNil(t, logits)
		assert.Equal(t, []int{2, 8, 100}, logits.Shape().Dimensions)
		assert.Equal(t, dtypes.Float32, logits.DType())
	})

	t.Run("BuildGraphWithKVCache", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		g := NewGraph(backend, "BuildGraphWithKVCache")
		prompt := IotaFull(g, shapes.Make(dtypes.Int32, 2, 5))
		m := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128)
		prompt = Mod(prompt, Const(g, int32(m.VocabSize)))
		logits, _ := m.LogitsWithKVCache(prompt, nil, nil)
		require.NotNil(t, logits)
		assert.Equal(t, []int{2, 5, 100}, logits.Shape().Dimensions)
	})
}

// TestTransformerVariants groups variant configurations.
func TestTransformerVariants(t *testing.T) {
	t.Run("WithRoPE", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		g := NewGraph(backend, "WithRoPE")
		tokens := IotaFull(g, shapes.Make(dtypes.Int32, 1, 4))
		m := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128).
			WithRoPE(10000.0)
		tokens = Mod(tokens, Const(g, int32(m.VocabSize)))
		logits, _ := m.LogitsWithKVCache(tokens, nil, nil)
		require.NotNil(t, logits)
		assert.Equal(t, []int{1, 4, 100}, logits.Shape().Dimensions)
	})

	t.Run("WithSeqLen", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		g := NewGraph(backend, "WithSeqLen")
		tokens := IotaFull(g, shapes.Make(dtypes.Int32, 2, 8))
		seqLen := Const(g, []int32{5, 3}) // non-padded sequence lengths
		m := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128)
		tokens = Mod(tokens, Const(g, int32(m.VocabSize)))
		logits := m.Logits(tokens, CallOptions{SeqLen: seqLen})
		require.NotNil(t, logits)
		assert.Equal(t, []int{2, 8, 100}, logits.Shape().Dimensions)
	})

	t.Run("ExplicitKVCacheExecution", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		m := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128)

		// 1. Initialize Cache
		m.populateOrderedScopes()
		m.populateLayerTypes()
		cacheTensors := m.KVCache.InitializeTensors(2, 4, 16, dtypes.Float32, 5) // batch=2, numKVHeads=4, headDim=16, seqLen=5

		// 2. Build graph for prompt execution
		exec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			tokens := inputs[0]
			cacheNodes := inputs[1:]
			cache := m.KVCache.DeserializeNodes(cacheNodes)
			logits, updatedCache := m.Forward(tokens, CallOptions{Cache: cache})
			serializedCache, err := m.KVCache.SerializeNodes(updatedCache)
			if err != nil {
				panic(err)
			}
			res := make([]*Node, 1+len(serializedCache))
			res[0] = logits
			copy(res[1:], serializedCache)
			return res
		})
		require.NoError(t, err)
		defer exec.Finalize()

		// 3. Prepare inputs
		promptTensor := tensors.FromValue([][]int32{
			{1, 2, 3, 4, 5},
			{5, 4, 3, 2, 1},
		})

		serializedCacheTensors, err := m.KVCache.SerializeTensors(cacheTensors)
		require.NoError(t, err)

		args := make([]any, 0, 1+len(serializedCacheTensors))
		args = append(args, promptTensor)
		for _, tensor := range serializedCacheTensors {
			args = append(args, tensor)
		}

		// 4. Run Execution
		results, err := exec.Call(args...)
		require.NoError(t, err)

		logits := results[0]
		assert.Equal(t, []int{2, 5, 100}, logits.Shape().Dimensions)

		updatedCacheTensors := m.KVCache.DeserializeTensors(results[1:])
		assert.Equal(t, 2*len(m.KVCache.OrderedScopes), len(results)-1)

		// Verify shapes of updated cache (BSHD: [batch, cacheSeqLen, numKVHeads, headDim])
		for _, scopePath := range m.KVCache.OrderedScopes {
			kTensor := updatedCacheTensors[scopePath+kvcache.KeySuffix]
			assert.Equal(t, []int{2, 32, 4, 16}, kTensor.Shape().Dimensions) // padded from 5 to 32
		}
	})

	t.Run("WithoutLayerNorm", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		m := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128).
			WithNormalization("none")
		g := NewGraph(backend, "WithoutLayerNorm")
		tokens := IotaFull(g, shapes.Make(dtypes.Int32, 2, 8))
		tokens = Mod(tokens, Const(g, int32(m.VocabSize)))
		logits := m.Logits(tokens, CallOptions{})
		require.NotNil(t, logits)
		assert.Equal(t, []int{2, 8, 100}, logits.Shape().Dimensions)
	})

	t.Run("WithDyTNormalization", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		m := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128).
			WithNormalization(layers.NormalizationDyT).
			WithDyTAlpha(0.75)
		g := NewGraph(backend, "WithDyTNormalization")
		tokens := IotaFull(g, shapes.Make(dtypes.Int32, 2, 8))
		tokens = Mod(tokens, Const(g, int32(m.VocabSize)))
		logits := m.Logits(tokens, CallOptions{})
		require.NotNil(t, logits)
		assert.Equal(t, []int{2, 8, 100}, logits.Shape().Dimensions)
	})

	t.Run("WithoutBias", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		m := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128).
			WithBias(false)
		g := NewGraph(backend, "WithoutBias")
		tokens := IotaFull(g, shapes.Make(dtypes.Int32, 2, 8))
		tokens = Mod(tokens, Const(g, int32(m.VocabSize)))
		logits := m.Logits(tokens, CallOptions{})
		require.NotNil(t, logits)
		assert.Equal(t, []int{2, 8, 100}, logits.Shape().Dimensions)
	})

	t.Run("WithDropout", func(t *testing.T) {
		backend := testutil.BuildTestBackend()
		store := model.NewStore()
		scope := store.RootScope()
		m := New(scope).
			WithVocabSize(100).
			WithEmbedDim(64).
			WithNumLayers(2).
			WithNumHeads(4).
			WithHeadDim(16).
			WithFFNDim(128).
			WithMaxPosEmbed(128).
			WithDropout(0.1)
		g := NewGraph(backend, "WithDropout")
		tokens := IotaFull(g, shapes.Make(dtypes.Int32, 2, 8))
		tokens = Mod(tokens, Const(g, int32(m.VocabSize)))
		logits := m.Logits(tokens, CallOptions{})
		require.NotNil(t, logits)
		assert.Equal(t, []int{2, 8, 100}, logits.Shape().Dimensions)
	})
}

// TestTransformerBatchSizes groups batch size variations.
func TestTransformerBatchSizes(t *testing.T) {
	batchSizes := []int{1, 2, 4}
	backend := testutil.BuildTestBackend()

	for _, batchSize := range batchSizes {
		t.Run(fmt.Sprintf("BatchSize%d", batchSize), func(t *testing.T) {
			store := model.NewStore()
			scope := store.RootScope()

			m := New(scope).
				WithVocabSize(100).
				WithEmbedDim(64).
				WithNumLayers(2).
				WithNumHeads(4).
				WithHeadDim(16).
				WithFFNDim(128).
				WithMaxPosEmbed(128)

			seqLen := 8

			manager := backend
			g := NewGraph(manager, "TestTransformerBatchSize")

			tokens := IotaFull(g, shapes.Make(dtypes.Int32, batchSize, seqLen))
			tokens = Mod(tokens, Const(g, int32(m.VocabSize)))

			logits := m.Logits(tokens, CallOptions{})
			require.NotNil(t, logits)
			assert.Equal(t, []int{batchSize, seqLen, 100}, logits.Shape().Dimensions)
		})
	}
}

func TestHalfPrecisionMixedVariables(t *testing.T) {
	backend := testutil.BuildTestBackend()

	t.Run("UnexpectedNormDTypeMismatchPanics", func(t *testing.T) {
		store := model.NewStore()
		// Pre-populate final LayerNorm variables in Float32 while model expects Float16 norms by default.
		finalLNScope := store.RootScope().In("final_norm").In("layer_normalization")
		finalLNScope.VariableWithShape("gain", shapes.Make(dtypes.Float32, 32))
		finalLNScope.VariableWithShape("offset", shapes.Make(dtypes.Float32, 32))

		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := New(scope).
				WithVocabSize(64).
				WithEmbedDim(32).
				WithNumLayers(1).
				WithNumHeads(2).
				WithHeadDim(16).
				WithFFNDim(64).
				WithMaxPosEmbed(16).
				WithDType(dtypes.Float16).
				WithNormalization(layers.NormalizationLayerNorm).
				WithFinalNormalization(layers.NormalizationLayerNorm)
			return m.Logits(tokens, CallOptions{})
		})
		require.Panics(t, func() { exec.MustCall([][]int32{{1, 2, 3, 4}}) })
	})

	t.Run("UnexpectedLayerScalarDTypeMismatchPanics", func(t *testing.T) {
		store := model.NewStore()
		store.RootScope().In("layer_0").VariableWithShape("layer_scalar", shapes.Make(dtypes.Float32, 1))

		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := New(scope).
				WithArchitecture(ArchitectureGemma4).
				WithVocabSize(64).
				WithEmbedDim(32).
				WithNumLayers(1).
				WithNumHeads(2).
				WithHeadDim(16).
				WithFFNDim(64).
				WithRoPE(10000).
				WithDType(dtypes.Float16).
				WithNormDType(dtypes.Float32).
				WithHiddenSizePerLayerInput(16).
				WithVocabSizePerLayerInput(64)
			return m.Logits(tokens, CallOptions{})
		})
		require.Panics(t, func() { exec.MustCall([][]int32{{1, 2, 3, 4}}) })
	})

	t.Run("Float16WithExplicitNormDTypeFloat32LayerNorm", func(t *testing.T) {
		store := model.NewStore()
		finalLNScope := store.RootScope().In("final_norm").In("layer_normalization")
		finalLNScope.VariableWithShape("gain", shapes.Make(dtypes.Float32, 32))
		finalLNScope.VariableWithShape("offset", shapes.Make(dtypes.Float32, 32))

		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := New(scope).
				WithVocabSize(64).
				WithEmbedDim(32).
				WithNumLayers(1).
				WithNumHeads(2).
				WithHeadDim(16).
				WithFFNDim(64).
				WithMaxPosEmbed(16).
				WithDType(dtypes.Float16).
				WithNormDType(dtypes.Float32).
				WithNormalization(layers.NormalizationLayerNorm).
				WithFinalNormalization(layers.NormalizationLayerNorm)
			return m.Logits(tokens, CallOptions{})
		})
		out := exec.MustCall([][]int32{{1, 2, 3, 4}})[0]
		require.Equal(t, dtypes.Float16, out.DType())
		require.Equal(t, []int{1, 4, 64}, out.Shape().Dimensions)
		require.Equal(t, dtypes.Float32, store.GetVariable("/final_norm/layer_normalization/gain").DType())
		require.Equal(t, dtypes.Float32, store.GetVariable("/layer_0/norm1/layer_normalization/gain").DType())
	})

	t.Run("Float16WithExplicitNormDTypeParamRMSNorm", func(t *testing.T) {
		store := model.NewStore()
		store.SetParam(model.ScopeSeparator+ParamNormDType, "float32")
		store.RootScope().In("final_norm").In("rms_norm").VariableWithShape("scale", shapes.Make(dtypes.Float32, 32))

		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := New(scope).
				WithVocabSize(64).
				WithEmbedDim(32).
				WithNumLayers(1).
				WithNumHeads(2).
				WithHeadDim(16).
				WithFFNDim(64).
				WithRoPE(10000).
				WithDType(dtypes.Float16).
				WithNormalization(layers.NormalizationRMSNorm).
				WithFinalNormalization(layers.NormalizationRMSNorm)
			return m.Logits(tokens, CallOptions{})
		})
		out := exec.MustCall([][]int32{{1, 2, 3, 4}})[0]
		require.Equal(t, dtypes.Float16, out.DType())
		require.Equal(t, []int{1, 4, 64}, out.Shape().Dimensions)
		require.Equal(t, dtypes.Float32, store.GetVariable("/final_norm/rms_norm/scale").DType())
		require.Equal(t, dtypes.Float32, store.GetVariable("/layer_0/norm1/rms_norm/scale").DType())
	})
}

func TestGemma4DoubleWideMLP(t *testing.T) {
	backend := testutil.BuildTestBackend()
	store := model.NewStore()
	exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
		m := New(scope).
			WithArchitecture(ArchitectureGemma4).
			WithVocabSize(64).
			WithEmbedDim(32).
			WithNumLayers(3).
			WithNumHeads(2).
			WithNumKVHeads(1).
			WithHeadDim(16).
			WithFFNDim(64).
			WithRoPE(10000).
			WithNumKVSharedLayers(1).
			WithUseDoubleWideMLP(true).
			WithTransposedWeights(true)
		return m.Logits(tokens, CallOptions{})
	})
	out := exec.MustCall([][]int32{{1, 2, 3, 4}})[0]
	require.Equal(t, []int{1, 4, 64}, out.Shape().Dimensions)

	// Layers 0 and 1 are non-shared: gate_proj/up_proj have FFNDim (64).
	require.Equal(t, []int{64, 32}, store.GetVariable("/layer_0/mlp/gate_proj/dense/weights").Shape().Dimensions)
	require.Equal(t, []int{64, 32}, store.GetVariable("/layer_1/mlp/gate_proj/dense/weights").Shape().Dimensions)
	// Layer 2 is KV-shared: gate_proj/up_proj have 2*FFNDim (128), down_proj maps 128 -> 32.
	require.Equal(t, []int{128, 32}, store.GetVariable("/layer_2/mlp/gate_proj/dense/weights").Shape().Dimensions)
	require.Equal(t, []int{128, 32}, store.GetVariable("/layer_2/mlp/up_proj/dense/weights").Shape().Dimensions)
	require.Equal(t, []int{32, 128}, store.GetVariable("/layer_2/mlp/down_proj/dense/weights").Shape().Dimensions)
}

// cudaTF32Tolerance returns cudaTol when running on a CUDA backend (xla:cuda or cuda),
// where NVIDIA Tensor Cores use TF32 (10-bit mantissa) by default for Float32 matmuls,
// and defaultTol otherwise.
func cudaTF32Tolerance(backend compute.Backend, defaultTol, cudaTol float64) float64 {
	if strings.Contains(strings.ToLower(backend.Name()), "cuda") ||
		strings.Contains(strings.ToLower(backend.Description()), "cuda") {
		return cudaTol
	}
	return defaultTol
}

func TestOnlyLastTokenLogits(t *testing.T) {
	backend := testutil.BuildTestBackend()
	store := model.NewStore()

	exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) (*Node, *Node) {
		m := New(scope).
			WithVocabSize(64).
			WithEmbedDim(32).
			WithNumLayers(2).
			WithNumHeads(2).
			WithHeadDim(16).
			WithFFNDim(64).
			WithRoPE(10000).
			WithCausalMask(true)
		fullLogits, _ := m.Forward(tokens, CallOptions{})
		m.Scope = m.Scope.ResetVisited()
		lastOnlyLogits, _ := m.Forward(tokens, CallOptions{OnlyLastTokenLogits: true})
		return fullLogits, lastOnlyLogits
	})

	outs := exec.MustCall([][]int32{{1, 2, 3, 4, 5}})
	full := outs[0].Value().([][][]float32)
	lastOnly := outs[1].Value().([][][]float32)

	require.Equal(t, []int{1, 5, 64}, outs[0].Shape().Dimensions)
	require.Equal(t, []int{1, 1, 64}, outs[1].Shape().Dimensions)
	tol := cudaTF32Tolerance(backend, 1e-5, 5e-3)
	assert.InDeltaSlice(t, full[0][4], lastOnly[0][0], tol)
}

func TestZeroCopyKVCacheDecode(t *testing.T) {
	backend := testutil.BuildTestBackend()
	store := model.NewStore()

	buildModel := func(scope *model.Scope, kv *kvcache.KVCache) *Model {
		m := New(scope).
			WithArchitecture(ArchitectureGemma4).
			WithVocabSize(64).
			WithEmbedDim(32).
			WithNumLayers(2).
			WithNumHeads(2).
			WithNumKVHeads(1).
			WithHeadDim(16).
			WithFFNDim(64).
			WithRoPE(10000).
			WithCausalMask(true).
			WithSlidingWindow(8).
			WithLayerTypes([]LayerType{LocalLayer, GlobalLayer})
		if kv != nil {
			m.KVCache = kv
		}
		return m
	}

	// 1. Full-sequence non-cached reference for tokens [1, 2, 3, 4, 5].
	refExec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
		m := buildModel(scope, nil)
		logits, _ := m.Forward(tokens, CallOptions{})
		return logits
	})
	refLogits := refExec.MustCall([][]int32{{1, 2, 3, 4, 5}})[0].Value().([][][]float32)

	// 2. Cached prefill (tokens [1, 2, 3, 4]) into a larger padded cache (size 32), then single-token decode (token [5]).
	kv := kvcache.NewKVCache().
		WithLayerTypes(map[string]attention.LayerType{
			"/layer_0/self_attn": attention.LocalLayer,
			"/layer_1/self_attn": attention.GlobalLayer,
		}).
		WithMaxSeqLenPerLayerType([]int{32, 8}).
		WithMinSeqLenPerLayerType([]int{32, 8})
	kv.WithOrderedScopes([]string{"/layer_0/self_attn", "/layer_1/self_attn"})
	kvTensors := kv.InitializeTensors(1, 1, 16, dtypes.Float32, 32)
	kvSerialized, err := kv.SerializeTensors(kvTensors)
	require.NoError(t, err)

	prefillExec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
		tokens := inputs[0]
		cache := kv.DeserializeNodes(inputs[1:])
		m := buildModel(scope, kv)
		logits, updated := m.Forward(tokens, CallOptions{
			PositionIds:         Const(tokens.Graph(), int32(0)),
			Cache:               cache,
			OnlyLastTokenLogits: true,
		})
		ser, err := kv.SerializeNodes(updated)
		require.NoError(t, err)
		return append([]*Node{logits}, ser...)
	})
	prefillInputs := append([]any{[][]int32{{1, 2, 3, 4}}}, func() []any {
		res := make([]any, len(kvSerialized))
		for i, t := range kvSerialized {
			res[i] = t
		}
		return res
	}()...)
	tol := cudaTF32Tolerance(backend, 1e-4, 1e-2)
	prefillOuts := prefillExec.MustCall(prefillInputs...)
	assert.InDeltaSlice(t, refLogits[0][3], prefillOuts[0].Value().([][][]float32)[0][0], tol)

	decodeExec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
		token := inputs[0]
		posNode := inputs[1]
		cache := kv.DeserializeNodes(inputs[2:])
		m := buildModel(scope, kv)
		logits, updated := m.Forward(token, CallOptions{
			PositionIds:         posNode,
			Cache:               cache,
			OnlyLastTokenLogits: true,
		})
		ser, err := kv.SerializeNodes(updated)
		require.NoError(t, err)
		return append([]*Node{logits}, ser...)
	})
	decodeInputs := append([]any{[][]int32{{5}}, int32(4)}, func() []any {
		res := make([]any, len(prefillOuts)-1)
		for i := range res {
			res[i] = prefillOuts[i+1]
		}
		return res
	}()...)
	decodeOuts := decodeExec.MustCall(decodeInputs...)
	assert.InDeltaSlice(t, refLogits[0][4], decodeOuts[0].Value().([][][]float32)[0][0], tol)
}

func TestZeroCopyDynamicPrefill(t *testing.T) {
	backend := testutil.BuildTestBackend()
	if !backend.Capabilities().HasDynamicShapes() {
		t.Skip("backend does not support dynamic shapes")
	}
	store := model.NewStore()

	buildModel := func(scope *model.Scope, kv *kvcache.KVCache) *Model {
		m := New(scope).
			WithArchitecture(ArchitectureGemma4).
			WithVocabSize(64).
			WithEmbedDim(32).
			WithNumLayers(2).
			WithNumHeads(2).
			WithNumKVHeads(1).
			WithHeadDim(16).
			WithFFNDim(64).
			WithRoPE(10000).
			WithCausalMask(true).
			WithSlidingWindow(8).
			WithLayerTypes([]LayerType{LocalLayer, GlobalLayer})
		if kv != nil {
			m.KVCache = kv
		}
		return m
	}

	// Non-cached reference logits for a 6-token sequence [1, 2, 3, 4, 5, 6].
	refExec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
		m := buildModel(scope, nil)
		logits, _ := m.Forward(tokens, CallOptions{})
		return logits
	})
	refLogits := refExec.MustCall([][]int32{{1, 2, 3, 4, 5, 6}})[0].Value().([][][]float32)

	// Zero-copy dynamic-seq_len prefill with SinkPositions=0 across both Local (window=8) and Global layers.
	kv := kvcache.NewKVCache().
		WithSinkPositions(0).
		WithLayerTypes(map[string]attention.LayerType{
			"/layer_0/self_attn": attention.LocalLayer,
			"/layer_1/self_attn": attention.GlobalLayer,
		}).
		WithMaxSeqLenPerLayerType([]int{32, 8}).
		WithMinSeqLenPerLayerType([]int{32, 8})
	kv.WithOrderedScopes([]string{"/layer_0/self_attn", "/layer_1/self_attn"})

	prefillExec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
		tokens := inputs[0]
		cache := kv.DeserializeNodes(inputs[1:])
		m := buildModel(scope, kv)
		logits, updated := m.Forward(tokens, CallOptions{
			PositionIds:         Const(tokens.Graph(), int32(0)),
			Cache:               cache,
			OnlyLastTokenLogits: true,
		})
		ser, err := kv.SerializeNodes(updated)
		require.NoError(t, err)
		return append([]*Node{logits}, ser...)
	}).WithDynamicAxes([]string{"", "seq_len"})

	// Run two different prompt lengths (3 and 6) through the exact same dynamic prefillExec.
	for _, prompt := range [][]int32{{1, 2, 3}, {1, 2, 3, 4, 5, 6}} {
		kvTensors := kv.InitializeTensors(1, 1, 16, dtypes.Float32, 32)
		kvSerialized, err := kv.SerializeTensors(kvTensors)
		require.NoError(t, err)

		prefillInputs := make([]any, 1+len(kvSerialized))
		prefillInputs[0] = [][]int32{prompt}
		for i, kt := range kvSerialized {
			prefillInputs[i+1] = kt
		}
		prefillOuts := prefillExec.MustCall(prefillInputs...)
		wantPos := len(prompt) - 1
		tol := cudaTF32Tolerance(backend, 1e-4, 2e-2)
		assert.InDeltaSlice(t, refLogits[0][wantPos], prefillOuts[0].Value().([][][]float32)[0][0], tol,
			"dynamic prefill mismatch for prompt length %d", len(prompt))
	}
}

func TestArchitectureMuseGlimmer(t *testing.T) {
	backend := testutil.BuildTestBackend()

	t.Run("ArchitectureEnumRoundTrip", func(t *testing.T) {
		arch, err := ArchitectureString("MuseGlimmer")
		require.NoError(t, err)
		assert.Equal(t, ArchitectureMuseGlimmer, arch)
		archLower, err := ArchitectureString("museglimmer")
		require.NoError(t, err)
		assert.Equal(t, ArchitectureMuseGlimmer, archLower)

		store := model.NewStore()
		store.SetParam(model.ScopeSeparator+ParamArchitecture, "MuseGlimmer")
		m := New(store.RootScope())
		assert.Equal(t, ArchitectureMuseGlimmer, m.Architecture)
		assert.False(t, m.ScaleTokenEmbeddings)
	})

	t.Run("ScalelessNorms_OutputGate_iRoPE_KVCacheParity", func(t *testing.T) {
		store := model.NewStore()
		store.SetParam(model.ParamInitialSeed, int64(42))
		tol := cudaTF32Tolerance(backend, 1e-4, 5e-3)
		buildModel := func(scope *model.Scope, kv *kvcache.KVCache, qkScaleless bool) *Model {
			m := New(scope).
				WithArchitecture(ArchitectureMuseGlimmer).
				WithVocabSize(64).
				WithEmbedDim(32).
				WithNumLayers(2).
				WithNumHeads(4).
				WithNumKVHeads(2).
				WithHeadDim(8).
				WithFFNDim(64).
				WithNormalization(layers.NormalizationRMSNorm).
				WithEmbedNormalization(layers.NormalizationRMSNorm).
				WithEmbedNormScaleless(true).
				WithQKNormScaleless(qkScaleless).
				WithNormEpsilon(1e-5).
				WithPostNormEpsilon(1e-8).
				WithRMSNormOffset(1.0).
				WithFinalNormalization(layers.NormalizationRMSNorm).
				WithFinalNormOffset(0.0).
				WithFinalLogitScale(0.25).
				WithFinalLogitSoftCap(15.0).
				WithBias(false).
				WithCausalMask(true).
				WithTransposedWeights(true).
				WithSlidingWindow(8).
				WithLayerTypes([]LayerType{LocalLayer, GlobalLayer}).
				WithLayerPositionalEncoder(0, pos.NewRoPE(10000)) // iRoPE: layer 0 RoPE, layer 1 NoPE
			if kv != nil {
				m.KVCache = kv
			}
			return m
		}

		// 1. Uncached full-sequence reference.
		refExec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := buildModel(scope, nil, true)
			logits, _ := m.Forward(tokens, CallOptions{})
			return logits
		})
		refLogits := refExec.MustCall([][]int32{{1, 2, 3, 4, 5}})[0].Value().([][][]float32)
		require.Len(t, refLogits, 1)
		require.Len(t, refLogits[0], 5)
		require.Len(t, refLogits[0][0], 64)

		// Verify Muse Glimmer variable structure:
		// - Scaleless embed_norm and QK-norm omit learned scale variables.
		// - Separate attention output gate projection is created per layer.
		assert.Nil(t, store.GetVariable("/embed_norm/rms_norm/scale"))
		assert.Nil(t, store.GetVariable("/layer_0/self_attn/MultiHeadAttention/query/rms_norm/scale"))
		assert.Nil(t, store.GetVariable("/layer_0/self_attn/MultiHeadAttention/key/rms_norm/scale"))
		require.NotNil(t, store.GetVariable("/layer_0/self_attn/MultiHeadAttention/gate/dense/weights"))
		require.NotNil(t, store.GetVariable("/layer_1/self_attn/MultiHeadAttention/gate/dense/weights"))
		assert.Equal(t, []int{32, 32}, store.GetVariable("/layer_0/self_attn/MultiHeadAttention/gate/dense/weights").Shape().Dimensions)
		require.NotNil(t, store.GetVariable("/final_norm/rms_norm/scale"))

		// 2. Cached prefill [1, 2, 3, 4] + single-token decode [5] matches uncached reference.
		kv := kvcache.NewKVCache().
			WithSinkPositions(0).
			WithLayerTypes(map[string]attention.LayerType{
				"/layer_0/self_attn": attention.LocalLayer,
				"/layer_1/self_attn": attention.GlobalLayer,
			}).
			WithMaxSeqLenPerLayerType([]int{32, 8}).
			WithMinSeqLenPerLayerType([]int{32, 8})
		kv.WithOrderedScopes([]string{"/layer_0/self_attn", "/layer_1/self_attn"})
		kvTensors := kv.InitializeTensors(1, 2, 8, dtypes.Float32, 32)
		kvSerialized, err := kv.SerializeTensors(kvTensors)
		require.NoError(t, err)

		prefillExec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			tokens := inputs[0]
			cache := kv.DeserializeNodes(inputs[1:])
			m := buildModel(scope, kv, true)
			logits, updated := m.Forward(tokens, CallOptions{
				PositionIds:         Const(tokens.Graph(), int32(0)),
				Cache:               cache,
				OnlyLastTokenLogits: true,
			})
			ser, err := kv.SerializeNodes(updated)
			require.NoError(t, err)
			return append([]*Node{logits}, ser...)
		})
		prefillInputs := make([]any, 1+len(kvSerialized))
		prefillInputs[0] = [][]int32{{1, 2, 3, 4}}
		for i, kt := range kvSerialized {
			prefillInputs[i+1] = kt
		}
		prefillOuts := prefillExec.MustCall(prefillInputs...)
		assert.InDeltaSlice(t, refLogits[0][3], prefillOuts[0].Value().([][][]float32)[0][0], tol)

		decodeExec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			token := inputs[0]
			posNode := inputs[1]
			cache := kv.DeserializeNodes(inputs[2:])
			m := buildModel(scope, kv, true)
			logits, updated := m.Forward(token, CallOptions{
				PositionIds:         posNode,
				Cache:               cache,
				OnlyLastTokenLogits: true,
			})
			ser, err := kv.SerializeNodes(updated)
			require.NoError(t, err)
			return append([]*Node{logits}, ser...)
		})
		decodeInputs := make([]any, 2+len(prefillOuts)-1)
		decodeInputs[0] = [][]int32{{5}}
		decodeInputs[1] = int32(4)
		for i := range len(prefillOuts) - 1 {
			decodeInputs[i+2] = prefillOuts[i+1]
		}
		decodeOuts := decodeExec.MustCall(decodeInputs...)
		assert.InDeltaSlice(t, refLogits[0][4], decodeOuts[0].Value().([][][]float32)[0][0], tol)

		// 3. Scaled QK-norm mode (used for GGUF checkpoints) creates query/key scale variables.
		scaledStore := model.NewStore()
		scaledExec := model.MustNewExec(backend, scaledStore, func(scope *model.Scope, tokens *Node) *Node {
			m := buildModel(scope, nil, false)
			logits, _ := m.Forward(tokens, CallOptions{})
			return logits
		})
		_ = scaledExec.MustCall([][]int32{{1, 2, 3}})
		require.NotNil(t, scaledStore.GetVariable("/layer_0/self_attn/MultiHeadAttention/query/rms_norm/scale"))
		require.NotNil(t, scaledStore.GetVariable("/layer_0/self_attn/MultiHeadAttention/key/rms_norm/scale"))
	})

	t.Run("FinalNormOffset_And_FinalLogitScaleBeforeSoftCap", func(t *testing.T) {
		store := model.NewStore()
		store.SetParam(model.ParamInitialSeed, int64(42))
		const scale = 0.25
		const softCap = 12.0

		newBase := func(scope *model.Scope) *Model {
			return New(scope).
				WithArchitecture(ArchitectureMuseGlimmer).
				WithVocabSize(32).
				WithEmbedDim(16).
				WithNumLayers(1).
				WithNumHeads(2).
				WithHeadDim(8).
				WithFFNDim(32).
				WithNormalization(layers.NormalizationRMSNorm).
				WithFinalNormalization(layers.NormalizationRMSNorm).
				WithRMSNormOffset(1.0).
				WithEmbedNormalization(layers.NormalizationRMSNorm).
				WithEmbedNormScaleless(true).
				WithQKNormScaleless(true).
				WithBias(false)
		}

		// Run raw logits (FinalNormOffset=0, no scale, no softcap), scaled+softcapped logits (FinalNormOffset=0),
		// and default-offset logits (FinalNormOffset inherited from RMSNormOffset=1.0) on the same weights.
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) (*Node, *Node, *Node) {
			mRaw := newBase(scope).WithFinalNormOffset(0.0)
			rawLogits, _ := mRaw.Forward(tokens, CallOptions{})

			mCapped := newBase(scope.ResetVisited()).
				WithFinalNormOffset(0.0).
				WithFinalLogitScale(scale).
				WithFinalLogitSoftCap(softCap)
			cappedLogits, _ := mCapped.Forward(tokens, CallOptions{})

			mOffset1 := newBase(scope.ResetVisited()) // inherits RMSNormOffset=1.0 for final_norm
			offset1Logits, _ := mOffset1.Forward(tokens, CallOptions{})

			return rawLogits, cappedLogits, offset1Logits
		})

		outs := exec.MustCall([][]int32{{1, 2, 3}})
		raw := outs[0].Value().([][][]float32)[0][2]
		capped := outs[1].Value().([][][]float32)[0][2]
		offset1 := outs[2].Value().([][][]float32)[0][2]

		// Verify FinalLogitScale is applied before FinalLogitSoftCap: softCap * tanh((scale * x) / softCap).
		wantCapped := make([]float32, len(raw))
		for i, v := range raw {
			wantCapped[i] = float32(softCap * math.Tanh((scale*float64(v))/softCap))
		}
		assert.InDeltaSlice(t, wantCapped, capped, 1e-4)

		// Verify FinalNormOffset=0.0 produces half the magnitude of RMSNormOffset=1.0 (since scale init is 1.0: 1+0=1 vs 1+1=2).
		wantOffset1 := make([]float32, len(raw))
		for i, v := range raw {
			wantOffset1[i] = 2 * v
		}
		assert.InDeltaSlice(t, wantOffset1, offset1, 1e-4)
	})
}

func TestForwardWithHiddenStates(t *testing.T) {
	backend := testutil.BuildTestBackend()
	store := model.NewStore()
	store.SetParam(model.ParamInitialSeed, int64(42))

	buildModel := func(scope *model.Scope) *Model {
		return New(scope).
			WithArchitecture(ArchitectureMuseGlimmer).
			WithVocabSize(32).
			WithEmbedDim(16).
			WithNumLayers(3).
			WithNumHeads(2).
			WithHeadDim(8).
			WithFFNDim(32).
			WithNormalization(layers.NormalizationRMSNorm).
			WithFinalNormalization(layers.NormalizationRMSNorm).
			WithFinalNormOffset(0.0).
			WithRMSNormOffset(1.0).
			WithBias(false)
	}

	exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) []*Node {
		m := buildModel(scope)
		_, allLayers, _ := m.AllLayers(tokens, CallOptions{})

		m2 := buildModel(scope.ResetVisited())
		logits, captured, _ := m2.ForwardWithHiddenStates(tokens, CallOptions{
			OnlyLastTokenLogits: true,
			CaptureHiddenLayers: []int{0, 2},
		})
		// allLayers[1] is layer 0 output; allLayers[3] was overwritten by FinalNormalization so compare layer 0 directly
		// and verify captured shape spans full sequence length even with OnlyLastTokenLogits=true.
		return []*Node{logits, captured, allLayers[1], allLayers[3]}
	})

	outs := exec.MustCall([][]int32{{1, 2, 3, 4}})
	logits, captured, layer0Out, finalNormOut := outs[0], outs[1], outs[2], outs[3]

	require.Equal(t, []int{1, 1, 32}, logits.Shape().Dimensions)
	require.Equal(t, []int{1, 4, 32}, captured.Shape().Dimensions) // full seqLen=4, 2*embedDim=32

	// First 16 channels of captured must equal layer 0 output exactly.
	capVals := captured.Value().([][][]float32)[0]
	l0Vals := layer0Out.Value().([][][]float32)[0]
	fnVals := finalNormOut.Value().([][][]float32)[0]
	for posIdx := range 4 {
		assert.InDeltaSlice(t, l0Vals[posIdx], capVals[posIdx][:16], 1e-5)
		// Last 16 channels are pre-FinalNormalization layer 2 output, distinct from post-FinalNormalization.
		assert.NotEqual(t, fnVals[posIdx], capVals[posIdx][16:])
	}

	// Out-of-range layer index must panic.
	badExec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
		m := buildModel(scope)
		_, captured, _ := m.ForwardWithHiddenStates(tokens, CallOptions{CaptureHiddenLayers: []int{3}})
		return captured
	})
	require.Panics(t, func() { badExec.MustCall([][]int32{{1, 2}}) })
}

func TestTieWordEmbeddingsAndLongSlidingWindowPrefill(t *testing.T) {
	backend := testutil.BuildTestBackend()

	// 1. TieWordEmbeddings shares /token_embed/embeddings directly with zero /output/dense/weights
	//    variable and produces identical logits to an explicit transposed output projection.
	t.Run("TieWordEmbeddings", func(t *testing.T) {
		store := model.NewStore()
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) []*Node {
			m := New(scope).
				WithVocabSize(24).
				WithEmbedDim(16).
				WithNumLayers(1).
				WithNumHeads(2).
				WithHeadDim(8).
				WithFFNDim(32).
				WithBias(false).
				WithTieWordEmbeddings(true)
			emb, _, _ := m.AllLayers(tokens, CallOptions{})
			tiedLogits := m.LogitsFromEmbeddings(emb)
			// Reference: manual matmul with transposed /token_embed/embeddings.
			wEmb := scope.At("token_embed").GetVariable("embeddings").NodeValue(tokens.Graph())
			refLogits := Einsum("bse,ve->bsv", emb, wEmb)
			return []*Node{tiedLogits, refLogits}
		})
		outs := exec.MustCall([][]int32{{1, 5, 11}})
		require.Nil(t, store.GetVariable("/output/dense/weights"), "tied embeddings must not create /output/dense/weights")
		got := outs[0].Value().([][][]float32)
		want := outs[1].Value().([][][]float32)
		tol := cudaTF32Tolerance(backend, 1e-4, 5e-3)
		for s := range 3 {
			assert.InDeltaSlice(t, want[0][s], got[0][s], tol)
		}
	})

	// 2. Multi-token prefill with promptLen (6) > SlidingWindow (4) on a Gemma4-style model
	//    with LocalLayer + KV sharing matches token-by-token autoregressive decoding.
	t.Run("SlidingWindowPrefillWithKVSharing", func(t *testing.T) {
		store := model.NewStore()
		const (
			slidingWin = 4
			promptLen  = 6
		)
		buildModel := func(scope *model.Scope) *Model {
			m := New(scope).
				WithArchitecture(ArchitectureGemma4).
				WithVocabSize(24).
				WithEmbedDim(16).
				WithNumLayers(2).
				WithNumHeads(2).
				WithNumKVHeads(1).
				WithHeadDim(8).
				WithFFNDim(32).
				WithLayerTypes([]LayerType{LocalLayer, LocalLayer}).
				WithSlidingWindow(slidingWin).
				WithNumKVSharedLayers(1).
				WithNormalization(layers.NormalizationRMSNorm).
				WithFinalNormalization(layers.NormalizationRMSNorm).
				WithBias(false).
				WithTieWordEmbeddings(true)
			kv := kvcache.NewKVCache().
				WithLayout(attention.LayoutBSHD).
				WithSinkPositions(0).
				WithMaxSeqLenPerLayerType([]int{16, slidingWin}).
				WithMinSeqLenPerLayerType([]int{4, slidingWin})
			m.KVCache = kv
			m.PopulateKVCacheConfigs()
			return m
		}

		// Initialize store + KV cache config.
		initM := buildModel(store.RootScope())
		kvCfg := initM.KVCache
		kvScope := kvCfg.OrderedScopes[0]

		// Bulk prefill of 6 tokens (> slidingWin=4) followed by 1 decode token at pos=6.
		execStep := model.MustNewExec(backend, store, func(scope *model.Scope, tokens, pos, k0, v0 *Node) []*Node {
			m := buildModel(scope)
			cache := KVCacheNodes{
				kvScope + kvcache.KeySuffix:   k0,
				kvScope + kvcache.ValueSuffix: v0,
			}
			logits, updated := m.LogitsWithKVCache(tokens, pos, cache)
			return []*Node{logits, updated[kvScope+kvcache.KeySuffix], updated[kvScope+kvcache.ValueSuffix]}
		})

		newEmptyKV := func() (*tensors.Tensor, *tensors.Tensor) {
			init := kvCfg.InitializeTensors(1, 1, 8, dtypes.Float32, slidingWin)
			return init[kvScope+kvcache.KeySuffix], init[kvScope+kvcache.ValueSuffix]
		}

		seq := []int32{2, 4, 7, 1, 9, 3, 5}
		// Bulk prefill seq[:6], then decode seq[6:7].
		kBulk, vBulk := newEmptyKV()
		resBulkPre := execStep.MustCall([][]int32{seq[:promptLen]}, int32(0), kBulk, vBulk)
		resBulkDec := execStep.MustCall([][]int32{seq[promptLen : promptLen+1]}, int32(promptLen), resBulkPre[1], resBulkPre[2])

		// Token-by-token reference for all 7 tokens.
		kRef, vRef := newEmptyKV()
		var lastRefLogits *tensors.Tensor
		for pos := range len(seq) {
			res := execStep.MustCall([][]int32{{seq[pos]}}, int32(pos), kRef, vRef)
			lastRefLogits = res[0]
			kRef, vRef = res[1], res[2]
		}

		gotBulk := resBulkDec[0].Value().([][][]float32)[0][0]
		wantRef := lastRefLogits.Value().([][][]float32)[0][0]
		tol := cudaTF32Tolerance(backend, 1e-4, 5e-3)
		assert.InDeltaSlice(t, wantRef, gotBulk, tol)
	})
}

func TestKVSharedLayerPruning(t *testing.T) {
	backend := testutil.BuildTestBackend()
	tol := cudaTF32Tolerance(backend, 1e-4, 5e-3)

	const (
		vocabSize  = 32
		embedDim   = 16
		ffnDim     = 32
		pleDim     = 8
		slidingWin = 4
	)

	newGemma4Model := func(scope *model.Scope, kv *kvcache.KVCache) *Model {
		m := New(scope).
			WithArchitecture(ArchitectureGemma4).
			WithVocabSize(vocabSize).
			WithEmbedDim(embedDim).
			WithNumLayers(4).
			WithNumHeads(2).
			WithNumKVHeads(1).
			WithHeadDim(8).
			WithGlobalHeadDim(8).
			WithFFNDim(ffnDim).
			WithRoPE(10000).
			WithCausalMask(true).
			WithLayerTypes([]LayerType{LocalLayer, GlobalLayer, LocalLayer, GlobalLayer}).
			WithSlidingWindow(slidingWin).
			WithNumKVSharedLayers(2).
			WithUseDoubleWideMLP(true).
			WithHiddenSizePerLayerInput(pleDim).
			WithVocabSizePerLayerInput(vocabSize).
			WithNormalization(layers.NormalizationRMSNorm).
			WithFinalNormalization(layers.NormalizationRMSNorm).
			WithBias(false).
			WithTieWordEmbeddings(true)
		if kv != nil {
			m.KVCache = kv
			m.PopulateKVCacheConfigs()
		}
		return m
	}

	t.Run("UncachedStaticAndBatched", func(t *testing.T) {
		store := model.NewStore()
		store.SetParam(model.ParamInitialSeed, int64(123))

		// Verify pruning actually shrinks shared-layer hidden states to seqLen=1 and matches full logits.
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) []*Node {
			m := newGemma4Model(scope, nil)
			fullLogits, _ := m.Forward(tokens, CallOptions{})

			m2 := newGemma4Model(scope.ResetVisited(), nil)
			_, rawLayers, _, pruned := m2.allLayersWithRawOutputs(tokens, CallOptions{OnlyLastTokenLogits: true}, true)
			require.True(t, pruned, "expected KV-shared layer pruning to be enabled")
			require.Equal(t, 7, rawLayers[1].Shape().Dimensions[1], "layer 0 (non-shared) must keep full seqLen")
			require.Equal(t, 7, rawLayers[2].Shape().Dimensions[1], "layer 1 (non-shared) must keep full seqLen")
			require.Equal(t, 1, rawLayers[3].Shape().Dimensions[1], "layer 2 (shared) must be pruned to seqLen=1")
			require.Equal(t, 1, rawLayers[4].Shape().Dimensions[1], "layer 3 (shared) must be pruned to seqLen=1")

			m3 := newGemma4Model(scope.ResetVisited(), nil)
			prunedLogits, _ := m3.Forward(tokens, CallOptions{OnlyLastTokenLogits: true})
			return []*Node{fullLogits, prunedLogits}
		})

		// Batch=1, promptLen=7 (> slidingWindow=4).
		outs1 := exec.MustCall([][]int32{{2, 4, 7, 1, 9, 3, 5}})
		full1 := outs1[0].Value().([][][]float32)
		pruned1 := outs1[1].Value().([][][]float32)
		require.Equal(t, []int{1, 1, vocabSize}, outs1[1].Shape().Dimensions)
		assert.InDeltaSlice(t, full1[0][6], pruned1[0][0], tol)

		// Batch=2, promptLen=7 (> slidingWindow=4).
		outs2 := exec.MustCall([][]int32{
			{2, 4, 7, 1, 9, 3, 5},
			{8, 1, 6, 3, 2, 10, 4},
		})
		full2 := outs2[0].Value().([][][]float32)
		pruned2 := outs2[1].Value().([][][]float32)
		require.Equal(t, []int{2, 1, vocabSize}, outs2[1].Shape().Dimensions)
		assert.InDeltaSlice(t, full2[0][6], pruned2[0][0], tol)
		assert.InDeltaSlice(t, full2[1][6], pruned2[1][0], tol)

		// Scalar SeqLen=5 inside padded length-7 input.
		execSeqLen := model.MustNewExec(backend, store, func(scope *model.Scope, tokens, seqLen *Node) []*Node {
			m := newGemma4Model(scope, nil)
			fullLogits, _ := m.Forward(tokens, CallOptions{SeqLen: seqLen})
			m2 := newGemma4Model(scope.ResetVisited(), nil)
			prunedLogits, _ := m2.Forward(tokens, CallOptions{SeqLen: seqLen, OnlyLastTokenLogits: true})
			return []*Node{fullLogits, prunedLogits}
		})
		outsSL := execSeqLen.MustCall([][]int32{{2, 4, 7, 1, 9, 0, 0}}, []int32{5})
		fullSL := outsSL[0].Value().([][][]float32)
		prunedSL := outsSL[1].Value().([][][]float32)
		require.Equal(t, []int{1, 1, vocabSize}, outsSL[1].Shape().Dimensions)
		assert.InDeltaSlice(t, fullSL[0][4], prunedSL[0][0], tol)
	})

	t.Run("CachedPrefillSuffixAndDecode", func(t *testing.T) {
		store := model.NewStore()
		store.SetParam(model.ParamInitialSeed, int64(456))

		seq := []int32{2, 4, 7, 1, 9, 3, 5, 6}

		// Reference: uncached full-sequence logits over all 8 tokens.
		refExec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := newGemma4Model(scope, nil)
			logits, _ := m.Forward(tokens, CallOptions{})
			return logits
		})
		refLogits := refExec.MustCall([][]int32{seq})[0].Value().([][][]float32)[0]

		kv := kvcache.NewKVCache().
			WithLayout(attention.LayoutBSHD).
			WithSinkPositions(0).
			WithMaxSeqLenPerLayerType([]int{16, slidingWin}).
			WithMinSeqLenPerLayerType([]int{16, slidingWin})
		initM := newGemma4Model(store.RootScope(), kv)
		kvCfg := initM.KVCache

		stepExec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			tokens := inputs[0]
			posNode := inputs[1]
			cache := kvCfg.DeserializeNodes(inputs[2:])
			m := newGemma4Model(scope, kvCfg)
			logits, updated := m.Forward(tokens, CallOptions{
				PositionIds:         posNode,
				Cache:               cache,
				OnlyLastTokenLogits: true,
			})
			ser, err := kvCfg.SerializeNodes(updated)
			require.NoError(t, err)
			return append([]*Node{logits}, ser...)
		})

		toAny := func(ts []*tensors.Tensor) []any {
			out := make([]any, len(ts))
			for i, x := range ts {
				out[i] = x
			}
			return out
		}
		newInitKV := func() []*tensors.Tensor {
			initT := kvCfg.InitializeTensors(1, 1, 8, dtypes.Float32, 16)
			ser, err := kvCfg.SerializeTensors(initT)
			require.NoError(t, err)
			return ser
		}

		// 1. Single-shot prefill of 7 tokens (> slidingWin=4), then decode token 7.
		pre1 := stepExec.MustCall(append([]any{[][]int32{seq[:7]}, int32(0)}, toAny(newInitKV())...)...)
		assert.InDeltaSlice(t, refLogits[6], pre1[0].Value().([][][]float32)[0][0], tol)

		dec1 := stepExec.MustCall(append([]any{[][]int32{seq[7:8]}, int32(7)}, toAny(pre1[1:])...)...)
		assert.InDeltaSlice(t, refLogits[7], dec1[0].Value().([][][]float32)[0][0], tol)

		// 2. Prefix (3 tokens) + suffix (4 tokens, crossing slidingWin=4 wrap boundary) + decode token 7.
		chunk1 := stepExec.MustCall(append([]any{[][]int32{seq[:3]}, int32(0)}, toAny(newInitKV())...)...)
		assert.InDeltaSlice(t, refLogits[2], chunk1[0].Value().([][][]float32)[0][0], tol)

		chunk2 := stepExec.MustCall(append([]any{[][]int32{seq[3:7]}, int32(3)}, toAny(chunk1[1:])...)...)
		assert.InDeltaSlice(t, refLogits[6], chunk2[0].Value().([][][]float32)[0][0], tol)

		dec2 := stepExec.MustCall(append([]any{[][]int32{seq[7:8]}, int32(7)}, toAny(chunk2[1:])...)...)
		assert.InDeltaSlice(t, refLogits[7], dec2[0].Value().([][][]float32)[0][0], tol)
	})

	t.Run("CachedWithLargerLocalCache", func(t *testing.T) {
		// Local cache capacity (8) > slidingWindow (4) disables useZeroCopyDecode on shared local
		// layers and exercises KVCache.BuildAttentionMask via sourceLayerScopePath.
		store := model.NewStore()
		store.SetParam(model.ParamInitialSeed, int64(789))

		seq := []int32{3, 1, 5, 2, 8, 4, 7}
		refExec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := newGemma4Model(scope, nil)
			logits, _ := m.Forward(tokens, CallOptions{})
			return logits
		})
		refLogits := refExec.MustCall([][]int32{seq})[0].Value().([][][]float32)[0]

		kv := kvcache.NewKVCache().
			WithLayout(attention.LayoutBSHD).
			WithSinkPositions(0).
			WithMaxSeqLenPerLayerType([]int{16, 8}).
			WithMinSeqLenPerLayerType([]int{16, 8})
		initM := newGemma4Model(store.RootScope(), kv)
		kvCfg := initM.KVCache

		initT := kvCfg.InitializeTensors(1, 1, 8, dtypes.Float32, 16)
		serInit, err := kvCfg.SerializeTensors(initT)
		require.NoError(t, err)

		exec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) *Node {
			tokens := inputs[0]
			cache := kvCfg.DeserializeNodes(inputs[1:])
			m := newGemma4Model(scope, kvCfg)
			logits, _ := m.Forward(tokens, CallOptions{
				PositionIds:         Const(tokens.Graph(), int32(0)),
				Cache:               cache,
				OnlyLastTokenLogits: true,
			})
			return logits
		})
		args := make([]any, 0, 1+len(serInit))
		args = append(args, [][]int32{seq})
		for _, x := range serInit {
			args = append(args, x)
		}
		got := exec.MustCall(args...)[0].Value().([][][]float32)[0][0]
		assert.InDeltaSlice(t, refLogits[len(seq)-1], got, tol)
	})

	t.Run("DynamicShapeCachedAndUncached", func(t *testing.T) {
		if !backend.Capabilities().HasDynamicShapes() {
			t.Skipf("backend %q does not support dynamic shapes", backend.Name())
		}
		store := model.NewStore()
		store.SetParam(model.ParamInitialSeed, int64(321))

		refExec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := newGemma4Model(scope, nil)
			logits, _ := m.Forward(tokens, CallOptions{})
			return logits
		})

		kv := kvcache.NewKVCache().
			WithLayout(attention.LayoutBSHD).
			WithSinkPositions(0).
			WithMaxSeqLenPerLayerType([]int{16, slidingWin}).
			WithMinSeqLenPerLayerType([]int{16, slidingWin})
		initM := newGemma4Model(store.RootScope(), kv)
		kvCfg := initM.KVCache

		dynUncached := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
			m := newGemma4Model(scope, nil)
			logits, _ := m.Forward(tokens, CallOptions{OnlyLastTokenLogits: true})
			return logits
		}).WithDynamicAxes([]string{"", "seq"})

		dynCached := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
			tokens := inputs[0]
			posNode := inputs[1]
			cache := kvCfg.DeserializeNodes(inputs[2:])
			m := newGemma4Model(scope, kvCfg)
			logits, updated := m.Forward(tokens, CallOptions{
				PositionIds:         posNode,
				Cache:               cache,
				OnlyLastTokenLogits: true,
			})
			ser, err := kvCfg.SerializeNodes(updated)
			require.NoError(t, err)
			return append([]*Node{logits}, ser...)
		}).WithDynamicAxes([]string{"", "seq"})

		for _, seq := range [][]int32{
			{2, 4, 7},
			{2, 4, 7, 1, 9, 3, 5},
		} {
			ref := refExec.MustCall([][]int32{seq})[0].Value().([][][]float32)[0]
			gotUncached := dynUncached.MustCall([][]int32{seq})[0].Value().([][][]float32)[0][0]
			assert.InDeltaSlice(t, ref[len(seq)-1], gotUncached, tol)

			initT := kvCfg.InitializeTensors(1, 1, 8, dtypes.Float32, 16)
			serInit, err := kvCfg.SerializeTensors(initT)
			require.NoError(t, err)
			args := make([]any, 0, 2+len(serInit))
			args = append(args, [][]int32{seq}, int32(0))
			for _, x := range serInit {
				args = append(args, x)
			}
			gotCached := dynCached.MustCall(args...)[0].Value().([][][]float32)[0][0]
			assert.InDeltaSlice(t, ref[len(seq)-1], gotCached, tol)
		}
	})

	t.Run("CaptureHiddenLayers", func(t *testing.T) {
		store := model.NewStore()
		store.SetParam(model.ParamInitialSeed, int64(654))
		seq := [][]int32{{2, 4, 7, 1, 9, 3, 5}}

		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) []*Node {
			mRef := newGemma4Model(scope, nil)
			fullLogits, _ := mRef.Forward(tokens, CallOptions{})

			// Capturing only non-shared layers (< 2) still prunes shared layers while keeping full captured seqLen.
			mPre := newGemma4Model(scope.ResetVisited(), nil)
			logitsPre, capPre, _ := mPre.ForwardWithHiddenStates(tokens, CallOptions{
				OnlyLastTokenLogits: true,
				CaptureHiddenLayers: []int{0, 1},
			})

			// Capturing a shared layer (>= 2) disables pruning so captured hidden states span full seqLen.
			mPost := newGemma4Model(scope.ResetVisited(), nil)
			logitsPost, capPost, _ := mPost.ForwardWithHiddenStates(tokens, CallOptions{
				OnlyLastTokenLogits: true,
				CaptureHiddenLayers: []int{1, 3},
			})
			return []*Node{fullLogits, logitsPre, capPre, logitsPost, capPost}
		})

		outs := exec.MustCall(seq)
		fullLogits := outs[0].Value().([][][]float32)[0][6]
		require.Equal(t, []int{1, 1, vocabSize}, outs[1].Shape().Dimensions)
		require.Equal(t, []int{1, 7, 2 * embedDim}, outs[2].Shape().Dimensions)
		require.Equal(t, []int{1, 1, vocabSize}, outs[3].Shape().Dimensions)
		require.Equal(t, []int{1, 7, 2 * embedDim}, outs[4].Shape().Dimensions)
		assert.InDeltaSlice(t, fullLogits, outs[1].Value().([][][]float32)[0][0], tol)
		assert.InDeltaSlice(t, fullLogits, outs[3].Value().([][][]float32)[0][0], tol)
	})
}

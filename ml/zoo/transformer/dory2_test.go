// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func buildTestDory2Model(scope *model.Scope, numLoops int, kvCacheMode string) *Model {
	scope = scope.WithInitializer(initializer.RandomNormalFn(scope, 0.05))
	// 3 input layers (M, -, *), 3 recurrent layers (M, -, *), 3 output layers (M, -, *) = 9 physical layers.
	layerTypes := []LayerType{
		LinearLayer, MLPLayer, GlobalLayer,
		LinearLayer, MLPLayer, GlobalLayer,
		LinearLayer, MLPLayer, GlobalLayer,
	}
	return New(scope).
		WithArchitecture(ArchitectureDory2).
		WithVocabSize(64).
		WithEmbedDim(32).
		WithNumLayers(len(layerTypes)).
		WithLayerTypes(layerTypes).
		WithNumInputLayers(3).
		WithNumRecurrentLayers(3).
		WithNumOutputLayers(3).
		WithNumRecurrentLoops(numLoops).
		WithRecurrentKVCacheMode(kvCacheMode).
		WithLoopConditioningHiddenSize(16).
		WithLoopConditioningMaxLoops(4).
		WithLoopAdapterRank(8).
		WithLoopInputMixing(true).
		WithNumHeads(4).
		WithNumKVHeads(2).
		WithHeadDim(8).
		WithFFNDim(64).
		WithLinearNumKeyHeads(2).
		WithLinearKeyHeadDim(8).
		WithLinearNumValueHeads(6).
		WithLinearValueHeadDim(4).
		WithLinearConvKernelDim(4).
		WithLinearNumHouseholder(3).
		WithNormalization(layers.NormalizationRMSNorm).
		WithFinalNormalization(layers.NormalizationRMSNorm).
		WithRMSNormOffset(0.0).
		WithNormEpsilon(1e-5).
		WithActivation(activation.TypeRelu2).
		WithBias(false).
		WithTransposedWeights(true).
		WithCausalMask(true).
		WithDType(dtypes.Float32)
}

func TestDory2UncachedVsKVCacheParity(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		for _, numLoops := range []int{1, 2, 4} {
			t.Run("loops="+string(rune('0'+numLoops)), func(t *testing.T) {
				store := model.NewStore()
				store.SetRNGStateFromSeed(123 + int64(numLoops))

				prompt := []int32{3, 7, 11, 2, 19, 5, 13}
				seqLen := len(prompt)

				// 1. Uncached full forward pass.
				uncachedExec, err := model.NewExec(backend, store, func(scope *model.Scope, tokens *Node) *Node {
					m := buildTestDory2Model(scope, numLoops, RecurrentKVCachePerLoop)
					return m.Logits(tokens, CallOptions{})
				})
				require.NoError(t, err)
				fullTokens := tensors.FromFlatDataAndDimensions(prompt, 1, seqLen)
				uncachedLogitsT, err := uncachedExec.Exec(fullTokens)
				require.NoError(t, err)
				uncachedLogits := tensors.MustCopyFlatData[float32](uncachedLogitsT[0])
				uncachedLogitsT[0].FinalizeAll()
				fullTokens.FinalizeAll()

				// Verify OrderedScopes count:
				// Input: 2 (M, *), Recurrent: numLoops * 2 (M, *), Output: 2 (M, *) -> 4 + 2*numLoops.
				probe := buildTestDory2Model(store.RootScope(), numLoops, RecurrentKVCachePerLoop)
				probe.PopulateKVCacheConfigs()
				require.Len(t, probe.KVCache.OrderedScopes, 4+2*numLoops)

				// 2. Cached prefill (first 4 tokens) + decode (last 3 tokens).
				kvCfg := probe.KVCache
				kvCfg.WithSinkPositions(0)
				cache := kvCfg.InitializeTensors(1, 2, 8, dtypes.Float32, 16)
				defer func() {
					for _, ct := range cache {
						ct.FinalizeAll()
					}
				}()

				cachedExec, err := model.NewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
					toks := inputs[0]
					posNode := inputs[1]
					cacheNodes := kvCfg.DeserializeNodes(inputs[2:])
					m := buildTestDory2Model(scope, numLoops, RecurrentKVCachePerLoop)
					m.KVCache = kvCfg
					logits, updated := m.Forward(toks, CallOptions{
						PositionIds: posNode,
						Cache:       cacheNodes,
					})
					ser, err := kvCfg.SerializeNodes(updated)
					if err != nil {
						panic(err)
					}
					return append([]*Node{logits}, ser...)
				})
				require.NoError(t, err)

				vocabSize := 64
				assembled := make([]float32, seqLen*vocabSize)
				steps := [][2]int{{0, 4}, {4, 5}, {5, 6}, {6, 7}}
				for _, st := range steps {
					start, end := st[0], st[1]
					chunk := prompt[start:end]
					tokT := tensors.FromFlatDataAndDimensions(chunk, 1, len(chunk))
					posT := tensors.FromScalar(int32(start))
					serCache, err := kvCfg.SerializeTensors(cache)
					require.NoError(t, err)
					args := make([]any, 0, 2+len(serCache))
					args = append(args, tokT, posT)
					for _, ct := range serCache {
						args = append(args, ct)
					}
					outs, err := cachedExec.Exec(args...)
					require.NoError(t, err)
					tokT.FinalizeAll()
					posT.FinalizeAll()

					chunkLogits := tensors.MustCopyFlatData[float32](outs[0])
					copy(assembled[start*vocabSize:end*vocabSize], chunkLogits)
					outs[0].FinalizeAll()

					for _, oldT := range cache {
						oldT.FinalizeAll()
					}
					cache = kvCfg.DeserializeTensors(outs[1:])
				}

				tol := 5e-4
				if backend.Name() == "xla" {
					// xla:cuda uses TF32 tensor-core matmuls (~1e-3 rounding over deep looped stacks).
					tol = 2e-3
				}
				assert.InDeltaSlice(t, uncachedLogits, assembled, tol, "Dory2 uncached vs KV-cached mismatch for loops=%d", numLoops)
			})
		}
	})
}

func TestDory2LastLoopKVCacheAndGenerate(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		store := model.NewStore()
		store.SetRNGStateFromSeed(77)

		// With last_loop mode and 3 loops:
		// Input: 2 (M, *), Recurrent: 3 Linear + 1 shared Global = 4, Output: 2 (M, *) -> 8 scopes total.
		m := buildTestDory2Model(store.RootScope(), 3, RecurrentKVCacheLastLoop)
		m.KVCache.WithSinkPositions(0)
		m.PopulateKVCacheConfigs()
		require.Len(t, m.KVCache.OrderedScopes, 8)

		gen := generate.New(MakeKVCacheModelFn(m)).
			WithKVCache(m.KVCache, m.NumKVHeads, m.HeadDim, m.DType).
			WithMaxLength(10)

		prompt := tensors.FromFlatDataAndDimensions([]int32{1, 5, 9, 12}, 1, 4)
		defer prompt.FinalizeAll()
		output, err := gen.Decode(backend, store.RootScope(), prompt)
		require.NoError(t, err)
		defer output.FinalizeAll()
		ids := tensors.MustCopyFlatData[int32](output)
		require.Len(t, ids, 10)
		assert.Equal(t, []int32{1, 5, 9, 12}, ids[:4])
	})
}

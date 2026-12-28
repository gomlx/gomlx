// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPrefillPruneLayerConfig(t *testing.T) {
	// 1. Standard model with all attention layers prunes right before FinalNormalization (NumLayers).
	std := New(nil).WithNumLayers(12)
	assert.Equal(t, 12, std.PrefillPruneLayer())

	// 2. Gemma 4 with 20 KV-shared layers out of 35 prunes at layer 15.
	g4Types := make([]LayerType, 35)
	for i := range g4Types {
		g4Types[i] = LocalLayer
	}
	g4 := New(nil).
		WithArchitecture(ArchitectureGemma4).
		WithNumLayers(35).
		WithLayerTypes(g4Types).
		WithNumKVSharedLayers(20)
	assert.Equal(t, 15, g4.PrefillPruneLayer())

	// 3. Dory 2.0 with trailing MLPLayer(s) in output block prunes right before the trailing MLPs,
	//    never crossing back into the recurrent block.
	dory1 := New(nil).
		WithArchitecture(ArchitectureDory2).
		WithNumLayers(6).
		WithNumInputLayers(1).
		WithNumRecurrentLayers(2).
		WithNumOutputLayers(3).
		WithLayerTypes([]LayerType{
			LinearLayer,              // input 0
			LinearLayer, MLPLayer,    // recurrent 1..2 (ends in MLP, must NOT be pruned)
			LinearLayer, MLPLayer, MLPLayer, // output 3..5 (2 trailing MLPs)
		})
	assert.Equal(t, 4, dory1.PrefillPruneLayer())

	// Even if the entire output block is MLPLayers, pruning stops at nIn + nRec (3).
	doryAllMLPOut := New(nil).
		WithArchitecture(ArchitectureDory2).
		WithNumLayers(5).
		WithNumInputLayers(1).
		WithNumRecurrentLayers(2).
		WithNumOutputLayers(2).
		WithLayerTypes([]LayerType{
			LinearLayer,
			LinearLayer, MLPLayer,
			MLPLayer, MLPLayer,
		})
	assert.Equal(t, 3, doryAllMLPOut.PrefillPruneLayer())

	// 4. Explicit disable & override.
	dory1.WithPrefillPruning(false)
	assert.Equal(t, -1, dory1.PrefillPruneLayer())
	dory1.WithPrefillPruning(true).WithPrefillPruneLayer(5)
	assert.Equal(t, 5, dory1.PrefillPruneLayer())
	dory1.WithPrefillPruneLayer(-1)
	assert.Equal(t, 4, dory1.PrefillPruneLayer())
}

func TestDory2TrailingMLPPrefillPruning(t *testing.T) {
	testutil.TestOfficialBackends(t, func(t *testing.T, backend compute.Backend) {
		tol := cudaTF32Tolerance(backend, 1e-4, 5e-3)
		store := model.NewStore()
		store.SetRNGStateFromSeed(20261228)

		// Output block [6, 7, 8] becomes [LinearLayer, MLPLayer, MLPLayer] -> two trailing MLPLayers
		// so PrefillPruneLayer() must automatically prune starting at layer 7 (NumLayers-2).
		buildTrailingMLP := func(scope *model.Scope) *Model {
			m := buildTestDory2Model(scope, 2, RecurrentKVCachePerLoop)
			lt := append([]LayerType(nil), m.LayerTypes...)
			lt[len(lt)-1] = MLPLayer
			m.WithLayerTypes(lt)
			return m
		}

		probe := buildTrailingMLP(store.RootScope())
		require.Equal(t, probe.NumLayers-2, probe.PrefillPruneLayer())
		inputCaptureLayer := probe.NumInputLayers - 1

		// 1. Verify shape pruning on rawLayers + exact logits match (uncached, and with
		//    CaptureHiddenLayers targeting the input-block output layer).
		exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) []*Node {
			mFull := buildTrailingMLP(scope).WithPrefillPruning(false)
			fullLogits, _ := mFull.Forward(tokens, CallOptions{})

			mCheck := buildTrailingMLP(scope.ResetVisited())
			lastOut, rawLayers, _, pruned := mCheck.allLayersWithRawOutputs(tokens, CallOptions{
				OnlyLastTokenLogits: true,
				CaptureHiddenLayers: []int{inputCaptureLayer},
			}, true)
			require.True(t, pruned, "expected trailing MLPLayer pruning on Dory2")
			require.Equal(t, 1, lastOut.Shape().Dimensions[1], "final output must be pruned to seqLen=1")
			// rawLayers ends with layer 6 (LinearLayer -> full seqLen) and layers 7 & 8 (MLPLayers -> seqLen=1).
			nRaw := len(rawLayers)
			require.Equal(t, tokens.Shape().Dimensions[1], rawLayers[nRaw-3].Shape().Dimensions[1], "layer 6 (LinearLayer) must keep full seqLen")
			require.Equal(t, 1, rawLayers[nRaw-2].Shape().Dimensions[1], "layer 7 (trailing MLPLayer) must be pruned to seqLen=1")
			require.Equal(t, 1, rawLayers[nRaw-1].Shape().Dimensions[1], "layer 8 (trailing MLPLayer) must be pruned to seqLen=1")

			mPruned := buildTrailingMLP(scope.ResetVisited())
			prunedLogits, capHidden, _ := mPruned.ForwardWithHiddenStates(tokens, CallOptions{
				OnlyLastTokenLogits: true,
				CaptureHiddenLayers: []int{inputCaptureLayer},
			})
			require.Equal(t, tokens.Shape().Dimensions[1], capHidden.Shape().Dimensions[1], "captured input-block hidden state must keep full seqLen")
			return []*Node{fullLogits, prunedLogits}
		})

		seq1 := [][]int32{{2, 7, 15, 3, 19, 4, 11}}
		outs1 := exec.MustCall(seq1)
		full1 := outs1[0].Value().([][][]float32)
		pruned1 := outs1[1].Value().([][][]float32)
		require.Equal(t, []int{1, 1, probe.VocabSize}, outs1[1].Shape().Dimensions)
		assert.InDeltaSlice(t, full1[0][6], pruned1[0][0], tol)

		// 2. Verify cached prefill (including padded SeqLen!) produces identical logits AND identical
		//    KV/linear caches (verified by running a subsequent decode step).
		kvCfg := probe.KVCache
		kvCfg.WithSinkPositions(0)
		probe.PopulateKVCacheConfigs()

		runCachedPrefillAndDecode := func(enablePrune bool) ([]float32, []float32) {
			initT := kvCfg.InitializeTensors(1, probe.NumKVHeads, probe.HeadDim, dtypes.Float32, 16)
			serInit, err := kvCfg.SerializeTensors(initT)
			require.NoError(t, err)
			defer func() {
				for _, x := range serInit {
					x.FinalizeAll()
				}
			}()

			preExec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
				tokens := inputs[0]
				seqLen := inputs[1]
				cache := kvCfg.DeserializeNodes(inputs[2:])
				m := buildTrailingMLP(scope).WithPrefillPruning(enablePrune)
				m.KVCache = kvCfg
				logits, updated := m.Forward(tokens, CallOptions{
					PositionIds:         Const(tokens.Graph(), int32(0)),
					SeqLen:              seqLen,
					Cache:               cache,
					OnlyLastTokenLogits: true,
				})
				ser, err := kvCfg.SerializeNodes(updated)
				require.NoError(t, err)
				return append([]*Node{logits}, ser...)
			})
			defer preExec.Finalize()

			args := make([]any, 0, 2+len(serInit))
			args = append(args, [][]int32{{2, 7, 15, 3, 19, 0, 0}}, []int32{5})
			for _, x := range serInit {
				args = append(args, x)
			}
			preOuts := preExec.MustCall(args...)
			preLogits := preOuts[0].Value().([][][]float32)[0][0]
			preOuts[0].FinalizeAll()

			decExec := model.MustNewExec(backend, store, func(scope *model.Scope, inputs []*Node) []*Node {
				tok := inputs[0]
				cache := kvCfg.DeserializeNodes(inputs[1:])
				m := buildTrailingMLP(scope).WithPrefillPruning(enablePrune)
				m.KVCache = kvCfg
				logits, _ := m.Forward(tok, CallOptions{
					PositionIds:         Const(tok.Graph(), int32(5)),
					Cache:               cache,
					OnlyLastTokenLogits: true,
				})
				return []*Node{logits}
			})
			defer decExec.Finalize()

			decArgs := make([]any, 0, 1+len(preOuts)-1)
			decArgs = append(decArgs, [][]int32{{4}})
			for _, x := range preOuts[1:] {
				decArgs = append(decArgs, x)
			}
			decOuts := decExec.MustCall(decArgs...)
			decLogits := decOuts[0].Value().([][][]float32)[0][0]
			decOuts[0].FinalizeAll()
			for _, x := range preOuts[1:] {
				x.FinalizeAll()
			}
			return preLogits, decLogits
		}

		refPre, refDec := runCachedPrefillAndDecode(false)
		gotPre, gotDec := runCachedPrefillAndDecode(true)
		assert.InDeltaSlice(t, refPre, gotPre, tol, "Dory2 pruned cached prefill logits must match unpruned")
		assert.InDeltaSlice(t, refDec, gotDec, tol, "Dory2 post-prefill decode logits must match unpruned (caches intact)")
	})
}

func TestFinalNormPrefillPruning(t *testing.T) {
	backend := testutil.BuildTestBackend()
	tol := cudaTF32Tolerance(backend, 1e-4, 5e-3)
	store := model.NewStore()
	store.SetRNGStateFromSeed(77)

	buildStd := func(scope *model.Scope) *Model {
		return New(scope).
			WithArchitecture(ArchitectureGemma3).
			WithVocabSize(32).
			WithEmbedDim(16).
			WithNumLayers(2).
			WithNumHeads(2).
			WithNumKVHeads(1).
			WithHeadDim(8).
			WithFFNDim(32).
			WithRoPE(10000).
			WithCausalMask(true).
			WithNormalization(layers.NormalizationRMSNorm).
			WithFinalNormalization(layers.NormalizationRMSNorm).
			WithBias(false).
			WithTieWordEmbeddings(true)
	}

	exec := model.MustNewExec(backend, store, func(scope *model.Scope, tokens *Node) []*Node {
		mRef := buildStd(scope).WithPrefillPruning(false)
		refLogits, _ := mRef.Forward(tokens, CallOptions{})

		mPruned := buildStd(scope.ResetVisited())
		require.Equal(t, 2, mPruned.PrefillPruneLayer())
		lastOut, rawLayers, _, pruned := mPruned.allLayersWithRawOutputs(tokens, CallOptions{
			OnlyLastTokenLogits: true,
			CaptureHiddenLayers: []int{0, 1},
		}, true)
		require.True(t, pruned, "expected FinalNormalization prefill pruning")
		require.Equal(t, 1, lastOut.Shape().Dimensions[1], "FinalNormalization output must be pruned to seqLen=1")
		require.Equal(t, tokens.Shape().Dimensions[1], rawLayers[2].Shape().Dimensions[1], "rawLayers must preserve full seqLen for CaptureHiddenLayers")

		mFwd := buildStd(scope.ResetVisited())
		gotLogits, capH, _ := mFwd.ForwardWithHiddenStates(tokens, CallOptions{
			OnlyLastTokenLogits: true,
			CaptureHiddenLayers: []int{0, 1},
		})
		require.Equal(t, tokens.Shape().Dimensions[1], capH.Shape().Dimensions[1])
		return []*Node{refLogits, gotLogits}
	})

	outs := exec.MustCall([][]int32{{3, 8, 1, 9, 4}})
	ref := outs[0].Value().([][][]float32)[0][4]
	got := outs[1].Value().([][][]float32)[0][0]
	assert.InDeltaSlice(t, ref, got, tol)
}

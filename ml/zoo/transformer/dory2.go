// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package transformer

import (
	"fmt"
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/layers/attention/linear"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
	"github.com/gomlx/gomlx/support/exceptions"
)

const (
	// RecurrentKVCachePerLoop keeps an independent KV cache per loop for recurrent full-attention layers (exact).
	RecurrentKVCachePerLoop = "per_loop"

	// RecurrentKVCacheLastLoop shares a single KV cache across loops for recurrent full-attention layers,
	// overwriting each token's slot on successive loops so the cache holds the final loop's KV entries.
	RecurrentKVCacheLastLoop = "last_loop"
)

func (m *Model) dory2NumLoops() int {
	if m.NumRecurrentLoops > 0 {
		return m.NumRecurrentLoops
	}
	return 1
}

func (m *Model) dory2LoopSharedKVCache(layerNum int) bool {
	return m.RecurrentKVCacheMode == RecurrentKVCacheLastLoop &&
		layerNum >= m.NumInputLayers &&
		layerNum < m.NumInputLayers+m.NumRecurrentLayers &&
		m.getLayerType(layerNum) == GlobalLayer
}

func (m *Model) dory2CacheScope(layerNum, loop int) *model.Scope {
	lt := m.getLayerType(layerNum)
	if lt == MLPLayer {
		return nil
	}
	sub := "self_attn"
	if lt == LinearLayer {
		sub = "linear_attn"
	}
	if loop >= 0 && !m.dory2LoopSharedKVCache(layerNum) {
		return m.Scope.At("layer_%d", layerNum).At("loop_%d", loop).At("%s", sub)
	}
	return m.Scope.At("layer_%d", layerNum).At("%s", sub)
}

func (m *Model) dory2InputCacheScopes() []string {
	nIn := m.NumInputLayers
	scopes := make([]string, 0, nIn)
	for i := range nIn {
		if sc := m.dory2CacheScope(i, -1); sc != nil {
			scopes = append(scopes, sc.Scope())
		}
	}
	return scopes
}

func (m *Model) populateDory2OrderedScopes() {
	nIn := m.NumInputLayers
	nRec := m.NumRecurrentLayers
	numLoops := m.dory2NumLoops()

	scopes := make([]string, 0, m.NumLayers+(numLoops-1)*nRec)
	// Input block.
	for i := range nIn {
		if sc := m.dory2CacheScope(i, -1); sc != nil {
			scopes = append(scopes, sc.Scope())
		}
	}
	// Recurrent block: per-loop scopes (except last_loop full-attention layers, added once).
	for loop := range numLoops {
		for i := nIn; i < nIn+nRec; i++ {
			if m.dory2LoopSharedKVCache(i) && loop > 0 {
				continue
			}
			if sc := m.dory2CacheScope(i, loop); sc != nil {
				scopes = append(scopes, sc.Scope())
			}
		}
	}
	// Output block.
	for i := nIn + nRec; i < m.NumLayers; i++ {
		if sc := m.dory2CacheScope(i, -1); sc != nil {
			scopes = append(scopes, sc.Scope())
		}
	}
	m.KVCache.OrderedScopes = scopes
}

func (m *Model) populateDory2LayerTypes() (hasLinear bool) {
	nIn := m.NumInputLayers
	nRec := m.NumRecurrentLayers
	numLoops := m.dory2NumLoops()

	add := func(layerNum, loop int) {
		lt := m.getLayerType(layerNum)
		if lt == MLPLayer {
			return
		}
		sc := m.dory2CacheScope(layerNum, loop)
		if sc == nil {
			return
		}
		if lt == LinearLayer {
			hasLinear = true
		}
		m.KVCache.LayerTypes[sc.Scope()] = lt
	}

	for i := range nIn {
		add(i, -1)
	}
	for loop := range numLoops {
		for i := nIn; i < nIn+nRec; i++ {
			if m.dory2LoopSharedKVCache(i) && loop > 0 {
				continue
			}
			add(i, loop)
		}
	}
	for i := nIn + nRec; i < m.NumLayers; i++ {
		add(i, -1)
	}
	return hasLinear
}

// sinusoidalLoopEmbedding computes Dory2.0's sinusoidal embedding for a scalar value (progress or budget):
//
//	half = dim / 2
//	freqs[i] = exp(-log(100.0) * i / half), i = 0..half-1
//	args[i] = value * freqs[i] * 100.0
//	out = concat(cos(args), sin(args))
//
// Computed in float32 (matching PyTorch/vLLM) and cast to dtype.
func sinusoidalLoopEmbedding(g *Graph, value float64, dim int, dtype dtypes.DType) *Node {
	half := dim / 2
	vals := make([]float32, dim)
	log100 := math.Log(100.0)
	for i := range half {
		freq := math.Exp(-log100 * float64(i) / float64(half))
		arg := value * freq * 100.0
		vals[i] = float32(math.Cos(arg))
		vals[half+i] = float32(math.Sin(arg))
	}
	n := Const(g, vals)
	if dtype != dtypes.Float32 {
		n = ConvertDType(n, dtype)
	}
	return n
}

// computeDory2Condition computes the loop conditioning vector c of shape [1, condDim]:
//
//	c = mlp_2(silu(mlp_0(concat(sin_emb(progress), sin_emb(budget)))))
func (m *Model) computeDory2Condition(g *Graph, progress, budget float64) *Node {
	condDim := m.LoopConditioningHiddenSize
	embProg := sinusoidalLoopEmbedding(g, progress, condDim, m.DType)
	embBudget := sinusoidalLoopEmbedding(g, budget, condDim, m.DType)
	inp := Reshape(Concatenate([]*Node{embProg, embBudget}, 0), 1, 2*condDim)

	condScope := m.Scope.At("loop_conditioner")
	c := m.dense(condScope.At("mlp_0"), inp, true, condDim)
	c = activation.Swish(c)
	c = m.dense(condScope.At("mlp_2"), c, true, condDim)
	return c // [1, condDim]
}

// forwardDory2Layers executes the full Dory2.0 looped hybrid transformer stack:
//  1. Input block (0 .. nIn-1), unconditioned.
//  2. Recurrent block (nIn .. nIn+nRec-1), repeated numLoops times with loop seam entry/exit,
//     state update gate, and per-loop AdaLN + low-rank adapter conditioning.
//  3. Output block (nIn+nRec .. NumLayers-1), conditioned on progress=1.0 and budget.
func (m *Model) forwardDory2Layers(
	x *Node,
	position *Node,
	cache KVCacheNodes,
	passCache *forwardPassCache,
	options CallOptions,
	allLayers []*Node,
	pruneAt int,
) (*Node, []*Node, bool) {
	nIn := m.NumInputLayers
	nRec := m.NumRecurrentLayers
	nOut := m.NumOutputLayers
	if nIn < 0 || nRec <= 0 || nOut < 0 || nIn+nRec+nOut != m.NumLayers {
		exceptions.Panicf("ArchitectureDory2 requires n_input_layers (%d) + n_recurrent_layers (%d) + n_output_layers (%d) == NumLayers (%d) with n_recurrent_layers > 0",
			nIn, nRec, nOut, m.NumLayers)
	}
	if m.LoopConditioningHiddenSize <= 0 || m.LoopConditioningHiddenSize%2 != 0 {
		exceptions.Panicf("ArchitectureDory2 requires positive even LoopConditioningHiddenSize, got %d", m.LoopConditioningHiddenSize)
	}

	// 1. Input block (unconditioned).
	for i := range nIn {
		x = m.forwardLayerDory2(i, -1, x, position, nil, cache, passCache, options)
		allLayers = append(allLayers, x)
	}

	return m.forwardDory2FromInputH(x, position, cache, passCache, options, allLayers, pruneAt, m.NumLayers)
}

// forwardDory2FromInputH executes Dory2.0's recurrent block (numLoops iterations) and output
// block layers [nIn+nRec .. stopAtLayer-1] starting from precomputed input-block hidden states
// inputH ([B, S, EmbedDim]). When pruneAt >= nIn+nRec, x is pruned to its final valid token
// right before layer pruneAt (skipping non-final tokens in trailing stateless MLPLayers).
// Used both by forwardDory2Layers and by LoopDrafter.PrefillFromInputH to skip recomputing
// the unconditioned input layers (0..nIn-1) during draft prefill.
func (m *Model) forwardDory2FromInputH(
	inputH *Node,
	position *Node,
	cache KVCacheNodes,
	passCache *forwardPassCache,
	options CallOptions,
	allLayers []*Node,
	pruneAt int,
	stopAtLayer int,
) (*Node, []*Node, bool) {
	nIn := m.NumInputLayers
	nRec := m.NumRecurrentLayers
	nOut := m.NumOutputLayers
	if nIn < 0 || nRec <= 0 || nOut < 0 || nIn+nRec+nOut != m.NumLayers {
		exceptions.Panicf("ArchitectureDory2 requires n_input_layers (%d) + n_recurrent_layers (%d) + n_output_layers (%d) == NumLayers (%d) with n_recurrent_layers > 0",
			nIn, nRec, nOut, m.NumLayers)
	}
	if m.LoopConditioningHiddenSize <= 0 || m.LoopConditioningHiddenSize%2 != 0 {
		exceptions.Panicf("ArchitectureDory2 requires positive even LoopConditioningHiddenSize, got %d", m.LoopConditioningHiddenSize)
	}

	g := inputH.Graph()
	numLoops := m.dory2NumLoops()
	maxLoops := m.LoopConditioningMaxLoops
	if maxLoops <= 0 {
		maxLoops = numLoops
	}
	budget := float64(min(numLoops, maxLoops)) / float64(maxLoops)

	// Precompute conditioning vectors c[loop] of shape [1, condDim] for each loop 0..numLoops-1.
	// Note: for the output block, progress = 1.0 == float64(numLoops)/float64(numLoops), matching conds[numLoops-1].
	conds := make([]*Node, numLoops)
	for loop := range numLoops {
		progress := float64(loop+1) / float64(numLoops)
		conds[loop] = m.computeDory2Condition(g, progress, budget)
	}

	// 2. Recurrent block (looped numLoops times).
	state := inputH
	seamScope := m.Scope.At("loop_seam")
	suScope := m.Scope.At("state_update")
	alphaVar := reuseOrCreateDory2FloatVar(suScope, "base_alpha_raw", m.DType, initializer.Zero, m.EmbedDim)
	alpha := Reshape(activation.Softplus(ConvertDType(alphaVar.NodeValue(g), m.DType)), 1, 1, m.EmbedDim)

	for loop := range numLoops {
		c := conds[loop]
		loopInput := Add(state, inputH)
		cur := loopInput
		if loop > 0 {
			// Re-entry seam: (1 + entry_gamma(c)) * RMSNorm(loopInput) + entry_beta(c) [+ input_mix(c) * inputH]
			entryNormed := m.normalize(seamScope.At("entry_norm"), loopInput, layers.NormalizationRMSNorm)
			entryScale := ExpandDims(AddScalar(m.dense(seamScope.At("entry_gamma"), c, true, m.EmbedDim), 1.0), 0)
			entryShift := ExpandDims(m.dense(seamScope.At("entry_beta"), c, true, m.EmbedDim), 0)
			cur = Add(Mul(entryScale, entryNormed), entryShift)
			if m.LoopInputMixing {
				inputMix := ExpandDims(m.dense(seamScope.At("input_mix"), c, true, m.EmbedDim), 0)
				cur = Add(cur, Mul(inputMix, inputH))
			}
		}

		for i := nIn; i < nIn+nRec; i++ {
			cur = m.forwardLayerDory2(i, loop, cur, position, c, cache, passCache, options)
			if allLayers != nil {
				allLayers = append(allLayers, cur)
			}
		}

		// State update: state + sigmoid(proj(loopInput)) * softplus(base_alpha_raw) * (cur - state)
		logits := m.dense(suScope.At("proj"), loopInput, true, m.EmbedDim)
		beta := Mul(Sigmoid(logits), alpha)
		newState := Add(state, Mul(beta, Sub(cur, state)))

		// Loop exit seam: state + (prior + exit_gate(c)) * (newState - state)
		exitGate := m.dense(seamScope.At("exit_gate"), c, true, m.EmbedDim)
		if loop == 0 {
			exitGate = AddScalar(exitGate, 1.0)
		}
		exitGate = ExpandDims(exitGate, 0)
		state = Add(state, Mul(exitGate, Sub(newState, state)))
	}

	// 3. Output block (conditioned on progress=1.0, budget).
	x := state
	cOut := conds[numLoops-1]
	pruned := false
	endLayer := min(stopAtLayer, m.NumLayers)
	for i := nIn + nRec; i < endLayer; i++ {
		if !pruned && pruneAt >= 0 && i == pruneAt {
			x, position, _, passCache = prunePrefillState(x, position, nil, false, options)
			pruned = true
		}
		x = m.forwardLayerDory2(i, -1, x, position, cOut, cache, passCache, options)
		if allLayers != nil {
			allLayers = append(allLayers, x)
		}
	}

	return x, allLayers, pruned
}

// forwardDory2FromInputHWithCache runs Dory2.0's recurrent and output blocks from precomputed
// input-block hidden states inputH, updating options.Cache for layers [nIn..NumLayers-1] while
// leaving input-block cache entries (layers [0..nIn-1]) untouched. Trailing stateless layers
// (e.g. final MLPLayer) are skipped completely since final hidden states are discarded.
func (m *Model) forwardDory2FromInputHWithCache(inputH *Node, options CallOptions) KVCacheNodes {
	var updatedCache KVCacheNodes
	if options.Cache != nil {
		updatedCache = make(KVCacheNodes, len(options.Cache))
		for k, v := range options.Cache {
			updatedCache[k] = v
		}
	}
	posNode := options.PositionIds
	if posNode == nil {
		posNode = Const(inputH.Graph(), int32(0))
	}
	stopAt := m.NumLayers
	if pruneLayer := m.PrefillPruneLayer(); pruneLayer >= m.NumInputLayers+m.NumRecurrentLayers {
		stopAt = pruneLayer
	}
	m.forwardDory2FromInputH(inputH, posNode, updatedCache, &forwardPassCache{}, options, nil, -1, stopAt)
	return updatedCache
}

// forwardLayerDory2 executes a single Dory2.0 residual sublayer (linear_attention GDP,
// full_attention NoPE GQA, or relu2 MLP) with optional AdaLN + low-rank adapter loop conditioning.
func (m *Model) forwardLayerDory2(
	layerNum int,
	loop int,
	x *Node,
	position *Node,
	cond *Node,
	cache KVCacheNodes,
	passCache *forwardPassCache,
	options CallOptions,
) *Node {
	layerScope := m.Scope.At("layer_%d", layerNum)
	if g := x.Graph(); g.AnnotationsEnabled() {
		if loop >= 0 {
			defer layerScope.PushProfileScope(g, fmt.Sprintf("loop_%d", loop))()
		} else {
			defer layerScope.PushProfileScope(g)()
		}
	}

	residual := x
	h := m.normalize(layerScope.At("input_norm"), x, layers.NormalizationRMSNorm)

	var branchGate *Node
	if cond != nil {
		lcScope := layerScope.At("loop_conditioning")
		scale := ExpandDims(AddScalar(m.dense(lcScope.At("gamma_head"), cond, true, m.EmbedDim), 1.0), 0)
		shift := ExpandDims(m.dense(lcScope.At("beta_head"), cond, true, m.EmbedDim), 0)
		branchGate = ExpandDims(AddScalar(m.dense(lcScope.At("gate_head"), cond, true, m.EmbedDim), 1.0), 0)
		h = Add(Mul(scale, h), shift)
		if m.LoopAdapterRank > 0 {
			adapterGate := ExpandDims(m.dense(lcScope.At("adapter_gate"), cond, true, m.LoopAdapterRank), 0)
			down := m.dense(lcScope.At("down_proj"), h, false, m.LoopAdapterRank)
			up := m.dense(lcScope.At("up_proj"), Mul(adapterGate, down), false, m.EmbedDim)
			h = Add(h, up)
		}
	}

	var mixed *Node
	switch m.getLayerType(layerNum) {
	case MLPLayer:
		ffScope := layerScope.At("mlp")
		up := m.dense(ffScope.At("up_proj"), h, false, m.FFNDim)
		act := activation.Apply(m.Activation, up)
		if m.Dropout > 0 {
			act = layers.Dropout(ffScope.At("ff_dropout"), act, Scalar(act.Graph(), act.DType(), m.Dropout))
		}
		mixed = m.dense(ffScope.At("down_proj"), act, false, m.EmbedDim)

	case LinearLayer:
		cacheScope := m.dory2CacheScope(layerNum, loop)
		mixed = m.forwardGatedDeltaProduct(layerScope.At("linear_attn"), cacheScope, h, cache, options)

	default: // GlobalLayer (full_attention without positional embedding)
		cacheScope := m.dory2CacheScope(layerNum, loop)
		mixed = m.forwardDory2Attention(layerScope.At("self_attn"), cacheScope, layerNum, h, position, cache, passCache, options)
	}

	if branchGate != nil {
		mixed = Mul(mixed, branchGate)
	}
	return Add(residual, mixed)
}

func (m *Model) forwardDory2Attention(
	selfAttnScope *model.Scope,
	cacheScope *model.Scope,
	layerNum int,
	x *Node,
	position *Node,
	cache KVCacheNodes,
	passCache *forwardPassCache,
	options CallOptions,
) *Node {
	kvHeads := m.NumKVHeads
	if kvHeads == 0 {
		kvHeads = m.NumHeads
	}
	headDim := m.HeadDim
	mhaScope := selfAttnScope.At("MultiHeadAttention")
	queryProjected := m.dense(mhaScope.At("query"), x, false, m.NumHeads, headDim)
	keyProjected := m.dense(mhaScope.At("key"), x, false, kvHeads, headDim)
	valueProjected := m.dense(mhaScope.At("value"), x, false, kvHeads, headDim)

	if cache != nil {
		return m.buildCachedAttentionWithCacheScope(
			selfAttnScope, cacheScope, layerNum,
			x, queryProjected, keyProjected, valueProjected, nil, position,
			cache, nil, passCache, false, 0, "", GlobalLayer, kvHeads, headDim, options,
		)
	}
	return m.buildUncachedAttention(
		selfAttnScope, x, queryProjected, keyProjected, valueProjected, nil,
		GlobalLayer, kvHeads, headDim, false, passCache, options,
	)
}

func (m *Model) forwardGatedDeltaProduct(
	attnScope *model.Scope,
	cacheScope *model.Scope,
	x *Node,
	cache KVCacheNodes,
	options CallOptions,
) *Node {
	kernelSize := m.LinearConvKernelDim
	if kernelSize <= 0 {
		kernelSize = 4
	}
	householder := max(1, m.LinearNumHouseholder)
	stateDType := m.LinearStateDType
	if stateDType == dtypes.InvalidDType {
		stateDType = dtypes.Float32
	}

	b := linear.GatedDeltaProduct(attnScope, x, m.LinearNumValueHeads, m.LinearValueHeadDim, householder).
		WithNumKeyHeads(m.LinearNumKeyHeads).
		WithKeyHeadDim(m.LinearKeyHeadDim).
		WithOutputDim(m.EmbedDim).
		WithShortConv(kernelSize).
		WithActivation(activation.TypeSilu).
		WithNormEpsilon(m.NormEpsilon).
		WithStateDType(stateDType).
		WithBias(false).
		UseTransposedWeights(m.TransposedProjections).
		WithTiledKVHeads(m.LinearTiledKVHeads)

	if options.AttentionMask != nil {
		b.WithAttentionMask(options.AttentionMask)
	}
	if options.SeqLen != nil {
		b.WithSeqLen(options.SeqLen)
	}
	if cache != nil {
		convState, recurrentState := m.KVCache.GetLinearState(cache, cacheScope.Scope())
		b.WithState(convState, recurrentState).WithReturnState(true)
	}
	if options.LinearStateCommitIdx != nil {
		b.WithStateCommitIdx(options.LinearStateCommitIdx)
	}

	out, newConvState, newRecurrentState := b.DoneWithState()
	if cache != nil {
		m.KVCache.SetLinearState(cache, cacheScope.Scope(), newConvState, newRecurrentState)
	}
	return out
}

func reuseOrCreateDory2FloatVar(scope *model.Scope, name string, defaultDType dtypes.DType, initFn model.VariableInitializer, dims ...int) *model.Variable {
	if existing := scope.GetVariable(name); existing != nil && existing.DType().IsFloat() {
		expected := shapes.Make(existing.DType(), dims...)
		if existing.Shape().Equal(expected) {
			return existing
		}
	}
	if initFn != nil {
		scope = scope.WithInitializer(initFn)
	}
	return scope.VariableWithShape(name, shapes.Make(defaultDType, dims...))
}

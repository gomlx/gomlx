// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package generate

import (
	"math/rand/v2"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/draft"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/gomlx/gomlx/support/exceptions"
	"github.com/pkg/errors"
)

// WithDrafter attaches a speculative [draft.Drafter] (such as a DFlash / DFlash2 drafter)
// to the Generator.
//
// When a drafter is configured, [Generator.Decode] and [Generator.GenerateStreaming] run
// speculative block drafting and parallel target verification while preserving the exact
// target output distribution (bit-for-bit identical under greedy decoding, and exact
// lossless rejection sampling under stochastic sampling).
//
// Sliding-window KV cache note: during a multi-token verification pass of BlockSize tokens,
// KVCache.Update writes all BlockSize tokens before attention runs, while the anchor token
// still attends to the full SlidingWindow preceding it. Therefore, any LocalLayer target KV
// cache must be configured with MaxSeqLenPerLayerType[LocalLayer] >= SlidingWindow + BlockSize - 1
// (e.g. SlidingWindow + BlockSize) so writing the speculative block does not overwrite valid
// tokens inside the anchor's sliding window.
func (gen *Generator) WithDrafter(drafter draft.Drafter) *Generator {
	gen.mu.Lock()
	defer gen.mu.Unlock()
	if gen.wasUsed() {
		gen.err = errors.Errorf("cannot change configuration of generate.Generator, once it was used for generation -- create a new Generator if you need a different configuration.")
		return gen
	}
	gen.Drafter = drafter
	return gen
}

// WithDraftSeed sets a deterministic PRNG seed for stochastic speculative verification
// (used when Strategy is Temperature, TopK, or TopP with a Drafter attached).
func (gen *Generator) WithDraftSeed(seed uint64) *Generator {
	gen.mu.Lock()
	defer gen.mu.Unlock()
	if gen.wasUsed() {
		gen.err = errors.Errorf("cannot change configuration of generate.Generator, once it was used for generation -- create a new Generator if you need a different configuration.")
		return gen
	}
	gen.draftSeed = seed
	gen.draftSeedSet = true
	return gen
}

// LastDraftStats returns speculative decoding statistics from the most recent generation call.
func (gen *Generator) LastDraftStats() draft.Stats {
	gen.mu.Lock()
	defer gen.mu.Unlock()
	stats := gen.lastDraftStats
	if len(stats.AcceptedPerPos) > 0 {
		stats.AcceptedPerPos = slices.Clone(stats.AcceptedPerPos)
	}
	return stats
}

func (gen *Generator) getDraftPromptExec(backend compute.Backend, scope *model.Scope, useDynamic bool) (*model.Exec, error) {
	if useDynamic && gen.draftPromptExecDynamic != nil {
		return gen.draftPromptExecDynamic, nil
	}
	if !useDynamic && gen.draftPromptExec != nil {
		return gen.draftPromptExec, nil
	}

	exec, err := model.NewExec(backend, scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		tokens := inputs[0]
		cacheNodes := inputs[1:]
		cache := gen.KVCache.DeserializeNodes(cacheNodes)
		g := tokens.Graph()
		positionNode := Const(g, int32(0))

		var logits, hiddenStates *Node
		var updatedCache kvcache.KVCacheNodes
		if gen.cacheHiddenModelFn != nil {
			logits, hiddenStates, updatedCache = gen.cacheHiddenModelFn(scope, tokens, positionNode, cache, true)
		} else if gen.cacheLinearVerifyModelFn != nil {
			logits, updatedCache = gen.cacheLinearVerifyModelFn(scope, tokens, positionNode, cache, nil, true)
		} else {
			logits, updatedCache = gen.cacheModelFn(scope, tokens, positionNode, cache)
		}

		serializedUpdatedCache, err := gen.KVCache.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}

		var lastLogits *Node
		if logits.Shape().Dimensions[1] == shapes.DynamicDim {
			seqLen := DimensionSize(logits, 1)
			lastIdx := SubScalar(seqLen, 1)
			flat := DynamicReshape(logits, DimensionSpecFor(logits, 1), StaticDim(logits.Shape().Dimensions[2]))
			lastLogits = ExpandDims(Gather(flat, lastIdx), 0)
		} else {
			lastLogits = Slice(logits, AxisRange(), AxisElem(-1), AxisRange())
			lastLogits = Squeeze(lastLogits, 1)
		}
		nextToken := sample.SampleWithStrategy(scope, lastLogits, gen.Strategy, float64(gen.Temperature), gen.TopK, float64(gen.TopP))

		if hiddenStates != nil {
			gen.draftPromptHasHidden = true
			res := make([]*Node, 2+len(serializedUpdatedCache))
			res[0] = nextToken
			res[1] = hiddenStates
			copy(res[2:], serializedUpdatedCache)
			return res
		}
		gen.draftPromptHasHidden = false
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = nextToken
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create draft prompt exec")
	}
	if gen.DonateStore {
		exec.DonateStore()
	}
	if useDynamic {
		exec.WithDynamicAxes([]string{"", "seq_len"})
		gen.draftPromptExecDynamic = exec
		return gen.draftPromptExecDynamic, nil
	}
	gen.draftPromptExec = exec
	return gen.draftPromptExec, nil
}

// verifyBlockBucket rounds a variable-length speculative candidate block up to an even
// bucket size (2, 4, 6, ..., maxBlock) so dynamic-confidence rounds avoid padding short
// blocks to maxBlock while keeping the compiled Verify executable cache small.
func verifyBlockBucket(actualBlock, maxBlock int) int {
	if actualBlock >= maxBlock || maxBlock <= 2 {
		return maxBlock
	}
	bucket := (actualBlock + 1) &^ 1
	if bucket < 2 {
		bucket = 2
	}
	if bucket > maxBlock {
		bucket = maxBlock
	}
	return bucket
}

func (gen *Generator) getDraftVerifyExec(backend compute.Backend, scope *model.Scope) (*model.Exec, error) {
	if gen.draftVerifyExec != nil {
		return gen.draftVerifyExec, nil
	}

	hasLinear := gen.KVCache.HasLinearLayers()
	exec, err := model.NewExec(backend, scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		blockTokens := inputs[0] // [1, blockSize]
		positionNode := inputs[1]
		var commitIdx *Node
		var cacheNodes []*Node
		if hasLinear {
			commitIdx = inputs[2]
			cacheNodes = inputs[3:]
		} else {
			cacheNodes = inputs[2:]
		}
		cache := gen.KVCache.DeserializeNodes(cacheNodes)

		var logits, hiddenStates *Node
		var updatedCache kvcache.KVCacheNodes
		if gen.cacheHiddenModelFn != nil {
			logits, hiddenStates, updatedCache = gen.cacheHiddenModelFn(scope, blockTokens, positionNode, cache, false)
		} else if gen.cacheLinearVerifyModelFn != nil {
			logits, updatedCache = gen.cacheLinearVerifyModelFn(scope, blockTokens, positionNode, cache, commitIdx, false)
		} else {
			logits, updatedCache = gen.cacheModelFn(scope, blockTokens, positionNode, cache)
		}

		expectedBlock := blockTokens.Shape().Dimensions[1]
		if logits.Shape().Rank() != 3 || logits.Shape().Dimensions[1] != expectedBlock {
			exceptions.Panicf("draft verification requires full-block logits [1, %d, vocabSize], got %s (ensure OnlyLastTokenLogits is false during verification)",
				expectedBlock, logits.Shape())
		}
		if logits.DType() != dtypes.Float32 {
			logits = ConvertDType(logits, dtypes.Float32)
		}

		serializedUpdatedCache, err := gen.KVCache.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}

		if hiddenStates != nil {
			gen.draftVerifyHasHidden = true
			res := make([]*Node, 2+len(serializedUpdatedCache))
			res[0] = logits
			res[1] = hiddenStates
			copy(res[2:], serializedUpdatedCache)
			return res
		}
		gen.draftVerifyHasHidden = false
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = logits
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create draft verify exec")
	}
	if gen.DonateStore {
		exec.DonateStore()
	}
	gen.draftVerifyExec = exec
	return gen.draftVerifyExec, nil
}

// getDraftVerifyGreedyExec returns a cached block verification executor that computes greedy
// ArgMax(logits, -1, Int32) on-device, transferring only [1, verifyLen] Int32 (8-32 bytes)
// instead of [1, verifyLen, vocabSize] Float32 (2-4 MB per round).
func (gen *Generator) getDraftVerifyGreedyExec(backend compute.Backend, scope *model.Scope) (*model.Exec, error) {
	if gen.draftVerifyGreedyExec != nil {
		return gen.draftVerifyGreedyExec, nil
	}

	hasLinear := gen.KVCache.HasLinearLayers()
	exec, err := model.NewExec(backend, scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		blockTokens := inputs[0] // [1, verifyLen]
		positionNode := inputs[1]
		var commitIdx *Node
		var cacheNodes []*Node
		if hasLinear {
			commitIdx = inputs[2]
			cacheNodes = inputs[3:]
		} else {
			cacheNodes = inputs[2:]
		}
		cache := gen.KVCache.DeserializeNodes(cacheNodes)

		var logits, hiddenStates *Node
		var updatedCache kvcache.KVCacheNodes
		if gen.cacheHiddenModelFn != nil {
			logits, hiddenStates, updatedCache = gen.cacheHiddenModelFn(scope, blockTokens, positionNode, cache, false)
		} else if gen.cacheLinearVerifyModelFn != nil {
			logits, updatedCache = gen.cacheLinearVerifyModelFn(scope, blockTokens, positionNode, cache, commitIdx, false)
		} else {
			logits, updatedCache = gen.cacheModelFn(scope, blockTokens, positionNode, cache)
		}

		expectedBlock := blockTokens.Shape().Dimensions[1]
		if logits.Shape().Rank() != 3 || logits.Shape().Dimensions[1] != expectedBlock {
			exceptions.Panicf("draft verification requires full-block logits [1, %d, vocabSize], got %s (ensure OnlyLastTokenLogits is false during verification)",
				expectedBlock, logits.Shape())
		}
		predTokens := ArgMax(logits, -1, dtypes.Int32) // [1, verifyLen]

		serializedUpdatedCache, err := gen.KVCache.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}

		if hiddenStates != nil {
			gen.draftVerifyGreedyHasHidden = true
			res := make([]*Node, 2+len(serializedUpdatedCache))
			res[0] = predTokens
			res[1] = hiddenStates
			copy(res[2:], serializedUpdatedCache)
			return res
		}
		gen.draftVerifyGreedyHasHidden = false
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = predTokens
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create greedy draft verify exec")
	}
	if gen.DonateStore {
		exec.DonateStore()
	}
	gen.draftVerifyGreedyExec = exec
	return gen.draftVerifyGreedyExec, nil
}

func (gen *Generator) generateSamplingWithDraft(
	backend compute.Backend,
	scope *model.Scope,
	prompt *tensors.Tensor,
	batchSize, promptLen int,
	callback func(token int) bool,
) (*tensors.Tensor, error) {
	if batchSize != 1 {
		return nil, errors.Errorf("speculative draft decoding currently supports batchSize=1, got %d", batchSize)
	}
	hasLinear := gen.KVCache.HasLinearLayers()
	if hasLinear && gen.cacheLinearVerifyModelFn == nil {
		return nil, errors.Errorf("speculative draft decoding on hybrid linear-attention models requires KVCacheLinearVerifyModelFn (e.g. transformer.MakeKVCacheLinearVerifyModelFn)")
	}

	blockSize := gen.Drafter.BlockSize()
	if hasLinear && gen.KVCache.LinearState != nil {
		prevHistorySlots := gen.KVCache.LinearState.HistorySlots
		gen.KVCache.LinearState.HistorySlots = blockSize
		defer func() {
			gen.KVCache.LinearState.HistorySlots = prevHistorySlots
		}()
	}
	gen.lastDraftStats = draft.Stats{
		AcceptedPerPos: make([]int, max(0, blockSize-1)),
	}
	gen.lastTeacherPreds = nil
	gen.lastTeacherMatched = 0
	gen.lastTeacherTotal = 0
	useTeacher := len(gen.teacherTokens) > 0
	gen.Drafter.Reset()

	// Pre-allocate KV cache up to MaxLength (capped at 4096) with at least promptLen+blockSize slots.
	initSeqLen := promptLen + blockSize
	if gen.MaxLength > initSeqLen && gen.MaxLength <= 4096 {
		initSeqLen = gen.MaxLength
	}

	kvCacheTensors := gen.KVCache.InitializeTensors(batchSize, gen.numKVHeads, gen.headDim, gen.dtype, initSeqLen)
	kvCacheTensorsSerialized, err := gen.KVCache.SerializeTensors(kvCacheTensors)
	if err != nil {
		finalizeKVCache(kvCacheTensors)
		return nil, err
	}

	minCacheCap := initSeqLen
	for _, scopePath := range gen.KVCache.OrderedScopes {
		lt := gen.KVCache.GetLayerType(scopePath)
		if lt == attention.LinearLayer {
			continue
		}
		if capLen := gen.KVCache.CacheSeqLen(lt, initSeqLen); capLen < minCacheCap {
			minCacheCap = capLen
		}
	}
	useDynamicPrompt := backend.Capabilities().HasDynamicShapes() && promptLen <= minCacheCap

	promptExec, err := gen.getDraftPromptExec(backend, scope, useDynamicPrompt)
	if err != nil {
		finalizeKVCache(kvCacheTensors)
		return nil, err
	}

	promptInputs := make([]any, 1+len(kvCacheTensorsSerialized))
	promptInputs[0] = prompt
	for i, t := range kvCacheTensorsSerialized {
		donated, err := DonateTensorBuffer(t, backend, 0)
		if err != nil {
			finalizeKVCache(kvCacheTensors)
			return nil, err
		}
		promptInputs[i+1] = donated
	}

	promptOutputs, err := promptExec.Call(promptInputs...)
	if err != nil {
		finalizeKVCache(kvCacheTensors)
		return nil, errors.WithMessagef(err, "failed to process prompt for draft decoding")
	}

	firstToken := promptOutputs[0]
	var pendingHidden *tensors.Tensor
	cacheOffset := 1
	if gen.draftPromptHasHidden {
		pendingHidden = promptOutputs[1]
		cacheOffset = 2
	}
	kvCacheTensors = gen.KVCache.DeserializeTensors(promptOutputs[cacheOffset:])

	defer func() {
		if pendingHidden != nil {
			pendingHidden.FinalizeAll()
		}
		finalizeKVCache(kvCacheTensors)
	}()

	promptValues, err := getPromptValues(prompt.Value())
	if err != nil {
		firstToken.FinalizeAll()
		return nil, err
	}
	firstTokenValues, err := get1DTokenValues(firstToken.Value())
	firstToken.FinalizeAll()
	if err != nil {
		return nil, err
	}

	outputTokens := make([][]int32, 1)
	outputTokens[0] = make([]int32, 0, gen.MaxLength)
	outputTokens[0] = append(outputTokens[0], promptValues[0]...)

	firstEmit := firstTokenValues[0]
	if useTeacher {
		want0 := gen.teacherTokens[0]
		gen.lastTeacherPreds = append(gen.lastTeacherPreds, firstTokenValues[0])
		gen.lastTeacherTotal++
		if firstTokenValues[0] == want0 {
			gen.lastTeacherMatched++
		}
		gen.lastDraftStats.TeacherTokensMatched = gen.lastTeacherMatched
		gen.lastDraftStats.TeacherTokensTotal = gen.lastTeacherTotal
		firstEmit = want0
	}
	outputTokens[0] = append(outputTokens[0], firstEmit)

	if callback != nil {
		if !callback(int(firstEmit)) {
			return tensors.FromValue(outputTokens), nil
		}
	}
	if (!useTeacher && gen.StopOnEOS && gen.isEOSToken(int(firstEmit))) || len(outputTokens[0]) >= gen.MaxLength {
		return tensors.FromValue(outputTokens), nil
	}

	tokenDrafter, isTokenDrafter := gen.Drafter.(draft.TokenDrafter)
	if isTokenDrafter {
		if err := tokenDrafter.Prefill(backend, promptValues[0]); err != nil {
			return nil, errors.WithMessagef(err, "drafter Prefill failed")
		}
	}

	useGreedyVerify := gen.Strategy == sample.StrategyGreedy
	var verifyExec *model.Exec
	if useGreedyVerify {
		verifyExec, err = gen.getDraftVerifyGreedyExec(backend, scope)
	} else {
		verifyExec, err = gen.getDraftVerifyExec(backend, scope)
	}
	if err != nil {
		return nil, err
	}

	var rng *rand.Rand
	if gen.draftSeedSet {
		rng = rand.New(rand.NewPCG(gen.draftSeed, gen.draftSeed^0x9e3779b97f4a7c15))
	} else {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	anchorToken := firstEmit
	anchorPos := promptLen
	prevCommitIdx := int32(0)
	seqAxis := 2
	if gen.KVCache.Layout == attention.LayoutBSHD {
		seqAxis = 1
	}
	acceptsUnslicedHidden := false
	if fch, ok := gen.Drafter.(draft.FixedContextHiddenDrafter); ok && fch.AcceptsUnslicedContextHidden() {
		acceptsUnslicedHidden = true
	}

	for len(outputTokens[0]) < gen.MaxLength {
		// 1. Propose candidate block [anchorToken, d_1, ..., d_{B-1}] using drafter.
		candidateBlock, draftProbs, err := gen.Drafter.Propose(backend, anchorToken, anchorPos, pendingHidden)
		if pendingHidden != nil {
			pendingHidden.FinalizeAll()
			pendingHidden = nil
		}
		if err != nil {
			return nil, errors.WithMessagef(err, "drafter Propose failed at position %d", anchorPos)
		}
		actualBlock := len(candidateBlock)
		if actualBlock < 2 || actualBlock > blockSize {
			return nil, errors.Errorf("drafter returned block length %d, expected [2, %d]", actualBlock, blockSize)
		}
		if candidateBlock[0] != anchorToken {
			return nil, errors.Errorf("drafter candidateBlock[0]=%d does not match anchorToken=%d", candidateBlock[0], anchorToken)
		}

		// 2. Ensure target KV cache has capacity for [anchorPos, anchorPos+blockSize).
		paddedKVCache, err := gen.KVCache.PadTensors(kvCacheTensors, anchorPos+blockSize)
		if err != nil {
			return nil, err
		}
		for path, oldT := range kvCacheTensors {
			if newT, ok := paddedKVCache[path]; ok && newT != oldT {
				oldT.FinalizeAll()
			}
		}
		kvCacheTensors = paddedKVCache

		kvSerialized, err := gen.KVCache.SerializeTensors(kvCacheTensors)
		if err != nil {
			return nil, err
		}

		// 3. Prepare verify inputs (pad variable-length dynamic candidateBlock to even bucket
		// verifyLen when no fixed-shape hidden states are captured; skip donation for layers whose
		// sliding-window ring buffer will wrap so rejected wrapped slots can be restored losslessly).
		verifyLen := blockSize
		if gen.cacheHiddenModelFn == nil && !acceptsUnslicedHidden {
			verifyLen = verifyBlockBucket(actualBlock, blockSize)
		}
		verifyTokens := make([]int32, verifyLen)
		copy(verifyTokens, candidateBlock)
		blockTensor := tensors.FromFlatDataAndDimensions(verifyTokens, 1, verifyLen)
		posTensor := tensors.FromValue(int32(anchorPos))
		var commitTensor *tensors.Tensor
		cacheInputOffset := 2
		if hasLinear {
			commitTensor = tensors.FromValue(prevCommitIdx)
			cacheInputOffset = 3
		}
		verifyInputs := make([]any, cacheInputOffset+len(kvSerialized))
		verifyInputs[0] = blockTensor
		verifyInputs[1] = posTensor
		if hasLinear {
			verifyInputs[2] = commitTensor
		}

		var wrappedBackups map[string]*tensors.Tensor
		for i, scopePath := range gen.KVCache.OrderedScopes {
			lt := gen.KVCache.GetLayerType(scopePath)
			kT := kvSerialized[2*i]
			vT := kvSerialized[2*i+1]
			willWrap := false
			if lt != attention.LinearLayer {
				cacheSeqLen := kT.Shape().Dimensions[seqAxis]
				willWrap = anchorPos+verifyLen > cacheSeqLen
			}
			if willWrap {
				if wrappedBackups == nil {
					wrappedBackups = make(map[string]*tensors.Tensor)
				}
				wrappedBackups[scopePath+kvcache.KeySuffix] = kT
				wrappedBackups[scopePath+kvcache.ValueSuffix] = vT
				verifyInputs[cacheInputOffset+2*i] = kT
				verifyInputs[cacheInputOffset+2*i+1] = vT
			} else {
				donatedK, err := DonateTensorBuffer(kT, backend, 0)
				if err != nil {
					blockTensor.FinalizeAll()
					posTensor.FinalizeAll()
					if commitTensor != nil {
						commitTensor.FinalizeAll()
					}
					return nil, err
				}
				donatedV, err := DonateTensorBuffer(vT, backend, 0)
				if err != nil {
					blockTensor.FinalizeAll()
					posTensor.FinalizeAll()
					if commitTensor != nil {
						commitTensor.FinalizeAll()
					}
					return nil, err
				}
				verifyInputs[cacheInputOffset+2*i] = donatedK
				verifyInputs[cacheInputOffset+2*i+1] = donatedV
			}
		}

		// 4. Target parallel verification pass.
		verifyOutputs, err := verifyExec.Call(verifyInputs...)
		blockTensor.FinalizeAll()
		posTensor.FinalizeAll()
		if commitTensor != nil {
			commitTensor.FinalizeAll()
		}
		if err != nil {
			return nil, errors.WithMessagef(err, "target verification pass failed at position %d", anchorPos)
		}

		out0Tensor := verifyOutputs[0]
		var verifyHidden *tensors.Tensor
		verifyCacheOffset := 1
		verifyHasHidden := gen.draftVerifyHasHidden
		if useGreedyVerify {
			verifyHasHidden = gen.draftVerifyGreedyHasHidden
		}
		if verifyHasHidden {
			verifyHidden = verifyOutputs[1]
			verifyCacheOffset = 2
		}
		kvCacheTensors = gen.KVCache.DeserializeTensors(verifyOutputs[verifyCacheOffset:])

		// 5. Verify proposed tokens against teacher sequence (if configured) or target predictions/logits.
		genIdx := len(outputTokens[0]) - promptLen
		inTeacher := useTeacher && genIdx < len(gen.teacherTokens)
		var verifyRes draft.VerifyResult
		if useGreedyVerify {
			predIDs, pErr := tensors.CopyFlatData[int32](out0Tensor)
			out0Tensor.FinalizeAll()
			if pErr != nil {
				if verifyHidden != nil {
					verifyHidden.FinalizeAll()
				}
				finalizeKVCache(wrappedBackups)
				return nil, pErr
			}
			activePreds := predIDs[:actualBlock]
			if inTeacher {
				verifyRes = draft.VerifyTeacherForcedPreds(candidateBlock, activePreds, gen.teacherTokens[genIdx:])
			} else {
				verifyRes = draft.VerifyGreedyPreds(candidateBlock, activePreds)
			}
		} else {
			logits2D, lErr := extractBlockLogitsFloat32(out0Tensor, verifyLen)
			out0Tensor.FinalizeAll()
			if lErr != nil {
				if verifyHidden != nil {
					verifyHidden.FinalizeAll()
				}
				finalizeKVCache(wrappedBackups)
				return nil, lErr
			}
			activeLogits := logits2D[:actualBlock]
			if inTeacher {
				verifyRes = draft.VerifyTeacherForced(candidateBlock, activeLogits, gen.teacherTokens[genIdx:])
			} else {
				verifyRes = draft.VerifyStochastic(
					candidateBlock, activeLogits, draftProbs,
					gen.Strategy, float64(gen.Temperature), gen.TopK, float64(gen.TopP), rng,
				)
			}
		}

		gen.lastDraftStats.DraftSteps++
		gen.lastDraftStats.TokensProposed += actualBlock - 1
		gen.lastDraftStats.TokensAccepted += verifyRes.NumDraftAccepted
		for i := 0; i < verifyRes.NumDraftAccepted && i < len(gen.lastDraftStats.AcceptedPerPos); i++ {
			gen.lastDraftStats.AcceptedPerPos[i]++
		}

		// Number of tokens from candidateBlock now committed in target KV cache:
		// candidateBlock[0] (anchor) + candidateBlock[1..NumDraftAccepted].
		numCommitted := 1 + verifyRes.NumDraftAccepted
		prevCommitIdx = int32(numCommitted - 1)
		if isTokenDrafter {
			tokenDrafter.Commit(numCommitted)
		}

		// Restore any ring-buffer slots overwritten by rejected draft tokens.
		if len(wrappedBackups) > 0 {
			if numCommitted < verifyLen {
				if err := restoreWrappedKVSlots(kvCacheTensors, wrappedBackups, gen.KVCache.Layout, gen.KVCache.SinkPositions, anchorPos+numCommitted, anchorPos+verifyLen); err != nil {
					if verifyHidden != nil {
						verifyHidden.FinalizeAll()
					}
					finalizeKVCache(wrappedBackups)
					return nil, err
				}
			}
			finalizeKVCache(wrappedBackups)
		}

		// 6. Emit accepted tokens (up to MaxLength or EOS/callback stop).
		stopped := false
		for k, tok := range verifyRes.AcceptedTokens {
			if len(outputTokens[0]) >= gen.MaxLength {
				stopped = true
				break
			}
			isTeacherPos := inTeacher && k < verifyRes.NumTeacherChecked
			if isTeacherPos {
				pred := verifyRes.TargetPredictions[k]
				gen.lastTeacherPreds = append(gen.lastTeacherPreds, pred)
				gen.lastTeacherTotal++
				if pred == tok {
					gen.lastTeacherMatched++
				}
				gen.lastDraftStats.TeacherTokensMatched = gen.lastTeacherMatched
				gen.lastDraftStats.TeacherTokensTotal = gen.lastTeacherTotal
			}
			outputTokens[0] = append(outputTokens[0], tok)
			if callback != nil && !callback(int(tok)) {
				stopped = true
				break
			}
			if gen.StopOnEOS && !isTeacherPos && gen.isEOSToken(int(tok)) {
				stopped = true
				break
			}
		}

		if stopped || len(outputTokens[0]) >= gen.MaxLength {
			if verifyHidden != nil {
				verifyHidden.FinalizeAll()
			}
			break
		}

		// 7. Pass target hidden states for the next draft step and advance anchor to the
		// bonus/correction token (not yet in target KV cache).
		// Drafters implementing FixedContextHiddenDrafter consume the unsliced [1, blockSize, D]
		// device tensor directly and mask out uncommitted slots beyond anchorPos, avoiding host
		// D2H+H2D slicing and keeping a single fixed-shape draft graph across all verify steps.
		if verifyHidden != nil {
			if numCommitted == blockSize || acceptsUnslicedHidden {
				pendingHidden = verifyHidden
			} else {
				sliced, err := sliceSeqPrefix(verifyHidden, numCommitted)
				verifyHidden.FinalizeAll()
				if err != nil {
					return nil, err
				}
				pendingHidden = sliced
			}
		}
		anchorToken = verifyRes.AcceptedTokens[len(verifyRes.AcceptedTokens)-1]
		anchorPos += numCommitted
	}

	return tensors.FromValue(outputTokens), nil
}

// extractBlockLogitsFloat32 converts a [1, blockSize, vocabSize] Float32 tensor into
// a [blockSize][vocabSize] slice for host-side verification.
func extractBlockLogitsFloat32(t *tensors.Tensor, blockSize int) ([][]float32, error) {
	shape := t.Shape()
	if shape.Rank() != 3 || shape.Dimensions[0] != 1 || shape.Dimensions[1] != blockSize {
		return nil, errors.Errorf("expected verify logits shape [1, %d, vocabSize], got %s", blockSize, shape)
	}
	vocabSize := shape.Dimensions[2]
	flat, err := tensors.CopyFlatData[float32](t)
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to copy verify logits")
	}
	res := make([][]float32, blockSize)
	for i := range blockSize {
		res[i] = flat[i*vocabSize : (i+1)*vocabSize]
	}
	return res, nil
}

// sliceSeqPrefix slices a [1, seqLen, hiddenDim] tensor along axis 1 to [1, numTokens, hiddenDim]
// in raw byte representation (works for Float32, Float16, BFloat16 without graph compilation).
func sliceSeqPrefix(t *tensors.Tensor, numTokens int) (*tensors.Tensor, error) {
	shape := t.Shape()
	if shape.Rank() != 3 || shape.Dimensions[0] != 1 {
		return nil, errors.Errorf("expected hidden states shape [1, seqLen, hiddenDim], got %s", shape)
	}
	if numTokens <= 0 || numTokens > shape.Dimensions[1] {
		return nil, errors.Errorf("invalid slice prefix length %d for shape %s", numTokens, shape)
	}
	hiddenDim := shape.Dimensions[2]
	outShape := shapes.Make(shape.DType, 1, numTokens, hiddenDim)
	out := tensors.FromShape(outShape)
	copyBytes := int(outShape.ByteSize())

	var copyErr error
	err := t.ConstBytes(func(src []byte) {
		copyErr = out.MutableBytes(func(dst []byte) {
			copy(dst[:copyBytes], src[:copyBytes])
		})
	})
	if err != nil {
		out.FinalizeAll()
		return nil, err
	}
	if copyErr != nil {
		out.FinalizeAll()
		return nil, copyErr
	}
	return out, nil
}

// restoreWrappedKVSlots copies back ring-buffer slots for rejected absolute positions
// [rejectStart, rejectEnd) from backups into updated KV cache tensors.
func restoreWrappedKVSlots(
	updated kvcache.KVCacheTensors,
	backups kvcache.KVCacheTensors,
	layout attention.AxesLayout,
	sinkPositions int,
	rejectStart, rejectEnd int,
) error {
	for key, backupT := range backups {
		updT, ok := updated[key]
		if !ok || updT == nil {
			continue
		}
		shape := updT.Shape()
		if shape.Rank() != 4 {
			continue
		}
		B := shape.Dimensions[0]
		elemBytes := int(shape.ByteSize() / int64(shape.Size()))

		var cacheSeqLen int
		if layout == attention.LayoutBSHD {
			cacheSeqLen = shape.Dimensions[1]
		} else {
			cacheSeqLen = shape.Dimensions[2]
		}

		slotForPos := func(p int) int {
			if p < cacheSeqLen {
				return p
			}
			if sinkPositions > 0 && cacheSeqLen > sinkPositions {
				rollingSize := cacheSeqLen - sinkPositions
				return ((p - sinkPositions) % rollingSize) + sinkPositions
			}
			return p % cacheSeqLen
		}

		var copyErr error
		err := backupT.ConstBytes(func(src []byte) {
			copyErr = updT.MutableBytes(func(dst []byte) {
				if layout == attention.LayoutBSHD {
					// [B, S, H, D]
					H, D := shape.Dimensions[2], shape.Dimensions[3]
					slotBytes := H * D * elemBytes
					batchBytes := cacheSeqLen * slotBytes
					for p := rejectStart; p < rejectEnd; p++ {
						slot := slotForPos(p)
						for b := range B {
							off := b*batchBytes + slot*slotBytes
							copy(dst[off:off+slotBytes], src[off:off+slotBytes])
						}
					}
				} else {
					// [B, H, S, D]
					H, D := shape.Dimensions[1], shape.Dimensions[3]
					slotBytes := D * elemBytes
					headBytes := cacheSeqLen * slotBytes
					for p := rejectStart; p < rejectEnd; p++ {
						slot := slotForPos(p)
						for b := range B {
							for h := range H {
								off := (b*H+h)*headBytes + slot*slotBytes
								copy(dst[off:off+slotBytes], src[off:off+slotBytes])
							}
						}
					}
				}
			})
		})
		if err != nil {
			return err
		}
		if copyErr != nil {
			return copyErr
		}
	}
	return nil
}

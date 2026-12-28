// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package generate

import (
	"context"
	"math/rand/v2"
	"slices"
	"time"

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
	"github.com/pkg/errors"
)

// DecodeOptions configures a single [Generator.Generate] call.
//
// Unlike the builder methods on [Generator] (which cannot be mutated after the first call),
// every field in DecodeOptions may vary freely from request to request on the same
// compiled Generator without triggering graph recompilation.
type DecodeOptions struct {
	// MaxNewTokens limits the number of newly generated tokens (excluding prompt).
	// If <= 0, generation runs up to MaxLength (or gen.MaxLength).
	MaxNewTokens int

	// MaxLength caps the total sequence length (prompt + generated tokens).
	// If <= 0, falls back to gen.MaxLength (or promptLen + MaxNewTokens if MaxNewTokens > 0).
	MaxLength int

	// Per-request sampling overrides. Any nil field falls back to the Generator's default.
	Strategy    *sample.Strategy
	Temperature *float32
	TopK        *int
	TopP        *float32

	// Optional host-side sampling modifiers (applied whenever non-default).
	MinP          float32
	RepeatPenalty float32
	RepeatLastN   int

	// Seed sets a deterministic PRNG seed for stochastic sampling.
	Seed *uint64

	// StopTokens specifies additional token IDs that terminate generation for this call
	// (in addition to gen.EosTokenId and gen.EosTokenIds).
	StopTokens []int

	// OnToken is invoked for each newly generated token ID. Returning false stops generation early.
	OnToken func(token int) bool

	// InitialKVCache optionally provides a pre-populated KV cache covering the first
	// InitialPosition tokens of prompt (0 <= InitialPosition < len(prompt)).
	//
	// Ownership of the tensors in InitialKVCache is transferred to Generate, which will
	// pad/donate/finalize them automatically. Callers retaining a cached copy should pass
	// a cloned or compacted copy (see kvcache.KVCache.CloneTensors / SliceTensors).
	InitialKVCache  kvcache.KVCacheTensors
	InitialPosition int

	// InitialDraftKVCache optionally provides a pre-populated speculative drafter KV cache
	// (for drafters implementing [draft.KVCacheDrafter], such as DFlash / DFlash2) covering
	// the first InitialDraftPosition tokens of prompt (must equal InitialPosition when set).
	// Ownership transfers to Generate, which restores it into the drafter or finalizes it
	// if unused or on error.
	InitialDraftKVCache  kvcache.KVCacheTensors
	InitialDraftPosition int

	// PrefillChunkSize optionally splits prompt prefill into chunks aligned to multiples
	// of PrefillChunkSize (e.g. 512). Chunking bounds peak prefill activation memory and
	// emits intermediate KV-cache checkpoints at every aligned multiple of PrefillChunkSize.
	PrefillChunkSize int

	// OnKVCacheCheckpoint is invoked during chunked prefill/decode at multiples of
	// PrefillChunkSize and once at the end of generation with the final committed tokens.
	//
	// committedTokens is the exact sequence of tokens whose states are stored in kv.
	// The kv map is borrowed for the duration of the callback; callers that want to persist
	// it must copy or compact it (e.g. via kvCache.CompactTensors(kv, len(committedTokens)))
	// before returning.
	OnKVCacheCheckpoint func(committedTokens []int32, kv kvcache.KVCacheTensors)

	// OnFinalKVCache, if non-nil, is invoked once when generation finishes with the live
	// (typically on-device) KV-cache tensors and their committed token prefix.
	// If it returns true, ownership of kv transfers to the caller (zero-copy) and Generate
	// will not finalize its tensors or invoke OnKVCacheCheckpoint for the final state.
	// If it returns false, Generate retains ownership and falls back to OnKVCacheCheckpoint
	// (if set) before finalizing kv.
	OnFinalKVCache func(committedTokens []int32, kv kvcache.KVCacheTensors) bool

	// OnFinalDraftKVCache, if non-nil, is invoked once when speculative generation finishes
	// (immediately before OnFinalKVCache) with the drafter's live KV-cache tensors and the
	// exact committed token prefix they cover (length draftContextLen <= len(targetCommitted)).
	// Returning true transfers ownership of draftKV to the caller (zero-copy); returning
	// false causes Generate to finalize draftKV.
	OnFinalDraftKVCache func(committedTokens []int32, draftKV kvcache.KVCacheTensors) bool
}

// DecodeResult reports generated tokens and execution metrics from [Generator.Generate].
type DecodeResult struct {
	// Tokens contains the full sequence (prompt followed by newly generated tokens).
	Tokens []int32
	// PromptTokens is the total length of the input prompt.
	PromptTokens int
	// CachedPromptTokens is the number of leading prompt tokens reused from InitialKVCache.
	CachedPromptTokens int
	// GeneratedTokens is the number of newly generated tokens (len(Tokens) - PromptTokens).
	GeneratedTokens int
	// StoppedOnEOS reports whether generation stopped because an EOS/stop token was emitted.
	StoppedOnEOS bool
	// Cancelled reports whether generation stopped due to ctx cancellation or OnToken returning false.
	Cancelled bool
	// PrefillDuration is the wall-clock time spent prefilling the uncached prompt suffix.
	PrefillDuration time.Duration
	// DecodeDuration is the wall-clock time spent in the autoregressive / draft decode loop.
	DecodeDuration time.Duration
	// DraftStats holds speculative decoding metrics (zero when no Drafter is attached).
	DraftStats draft.Stats
}

// Finalize releases all cached compiled executors and internal resources held by the Generator.
// Safe to call multiple times.
func (gen *Generator) Finalize() {
	gen.mu.Lock()
	defer gen.mu.Unlock()

	finalizeExec := func(e **model.Exec) {
		if *e != nil {
			(*e).Finalize()
			*e = nil
		}
	}
	finalizeExec(&gen.promptExec)
	finalizeExec(&gen.promptExecDynamic)
	finalizeExec(&gen.promptAtPosExecDynamic)
	finalizeExec(&gen.promptAtPosExecStatic)
	finalizeExec(&gen.promptAtPosLogitsDynamic)
	finalizeExec(&gen.promptAtPosLogitsStatic)
	finalizeExec(&gen.genExec)
	finalizeExec(&gen.genLogitsExec)
	finalizeExec(&gen.draftPromptExec)
	finalizeExec(&gen.draftPromptExecDynamic)
	finalizeExec(&gen.draftPromptAtPosDynamic)
	finalizeExec(&gen.draftPromptAtPosStatic)
	finalizeExec(&gen.draftVerifyExec)
	finalizeExec(&gen.draftVerifyGreedyExec)
	finalizeExec(&gen.naiveExec)
	finalizeExec(&gen.beamExec)
	finalizeExec(&gen.beamKVCacheExec)
	finalizeExec(&gen.updateCurrentSeqExec)
	finalizeExec(&gen.growCurrentSeqExec)
	finalizeExec(&gen.growCurrentSeqDynamicExec)

	if gen.simpleBackend != nil {
		gen.simpleBackend.Finalize()
		gen.simpleBackend = nil
	}
}

// Generate performs KV-cached autoregressive (or speculative draft) generation with per-request
// options, context cancellation, prefix KV-cache reuse, and chunked prefill checkpointing.
//
// Currently supports batch size 1 and requires a KV-cached model function (KVCacheModelFn or
// KVCacheHiddenModelFn).
func (gen *Generator) Generate(
	ctx context.Context,
	backend compute.Backend,
	scope *model.Scope,
	prompt any,
	opts *DecodeOptions,
) (*DecodeResult, error) {
	gen.mu.Lock()
	defer gen.mu.Unlock()

	if opts == nil {
		opts = &DecodeOptions{}
	}
	if ctx == nil {
		ctx = context.Background()
	}

	cleanupInitial := func() {
		if opts.InitialKVCache != nil {
			finalizeKVCache(opts.InitialKVCache)
			opts.InitialKVCache = nil
		}
		if opts.InitialDraftKVCache != nil {
			finalizeKVCache(opts.InitialDraftKVCache)
			opts.InitialDraftKVCache = nil
		}
	}

	if err := gen.validate(); err != nil {
		cleanupInitial()
		return nil, errors.WithMessagef(err, "invalid Generator config")
	}
	if !gen.isCached() {
		cleanupInitial()
		return nil, errors.Errorf("Generator.Generate requires a KV-cached model function")
	}

	promptTensor, owned, err := normalizePromptTensor(prompt)
	if err != nil {
		cleanupInitial()
		return nil, err
	}
	if owned {
		defer promptTensor.FinalizeAll()
	}

	promptIDs, err := extract1DPromptTokens(promptTensor)
	if err != nil {
		cleanupInitial()
		return nil, err
	}
	promptLen := len(promptIDs)
	if promptLen == 0 {
		cleanupInitial()
		return nil, errors.Errorf("prompt must contain at least 1 token")
	}

	initPos := opts.InitialPosition
	if opts.InitialKVCache == nil {
		initPos = 0
	} else if initPos < 0 || initPos >= promptLen {
		cleanupInitial()
		return nil, errors.Errorf("InitialPosition=%d must be in [0, %d) when InitialKVCache is provided", initPos, promptLen)
	}

	// Resolve effective maximum sequence length and generation budget.
	maxLen := opts.MaxLength
	if maxLen <= 0 {
		if opts.MaxNewTokens > 0 {
			maxLen = promptLen + opts.MaxNewTokens
		} else {
			maxLen = gen.MaxLength
		}
	}
	if opts.MaxNewTokens > 0 && promptLen+opts.MaxNewTokens < maxLen {
		maxLen = promptLen + opts.MaxNewTokens
	}
	if promptLen >= maxLen {
		cleanupInitial()
		return nil, errors.Errorf("prompt length %d >= max length %d", promptLen, maxLen)
	}

	// Resolve effective sampling settings.
	effStrategy := gen.Strategy
	if opts.Strategy != nil {
		effStrategy = *opts.Strategy
	}
	if effStrategy == sample.StrategyBeamSearch {
		cleanupInitial()
		return nil, errors.Errorf("Generator.Generate does not support beam search; use Decode instead")
	}
	effTemp := gen.Temperature
	if opts.Temperature != nil {
		effTemp = *opts.Temperature
		if opts.Strategy == nil {
			if effTemp <= 0 {
				effStrategy = sample.StrategyGreedy
			} else if effStrategy == sample.StrategyGreedy {
				effStrategy = sample.StrategyTemperature
			}
		}
	}
	effTopK := gen.TopK
	if opts.TopK != nil {
		effTopK = *opts.TopK
		if opts.Strategy == nil && effTopK > 0 && effTemp > 0 && effStrategy == sample.StrategyGreedy {
			effStrategy = sample.StrategyTopK
		}
	}
	effTopP := gen.TopP
	if opts.TopP != nil {
		effTopP = *opts.TopP
		if opts.Strategy == nil && effTopP > 0 && effTopP < 1.0 && effTemp > 0 && effStrategy == sample.StrategyGreedy {
			effStrategy = sample.StrategyTopP
		}
	}
	if effTemp <= 0 {
		effStrategy = sample.StrategyGreedy
	}

	var rng *rand.Rand
	switch {
	case opts.Seed != nil:
		s := *opts.Seed
		rng = rand.New(rand.NewPCG(s, s^0x9e3779b97f4a7c15))
	case gen.draftSeedSet:
		rng = rand.New(rand.NewPCG(gen.draftSeed, gen.draftSeed^0x9e3779b97f4a7c15))
	default:
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	stopSet := make(map[int]bool, len(gen.EosTokenIds)+len(opts.StopTokens)+1)
	if gen.StopOnEOS {
		if gen.EosTokenId >= 0 {
			stopSet[gen.EosTokenId] = true
		}
		for _, id := range gen.EosTokenIds {
			if id >= 0 {
				stopSet[id] = true
			}
		}
	}
	for _, id := range opts.StopTokens {
		if id >= 0 {
			stopSet[id] = true
		}
	}

	hostOpts := sample.HostOptions{
		Strategy:      effStrategy,
		Temperature:   float64(effTemp),
		TopK:          effTopK,
		TopP:          float64(effTopP),
		MinP:          float64(opts.MinP),
		RepeatPenalty: float64(opts.RepeatPenalty),
		RepeatLastN:   opts.RepeatLastN,
		RNG:           rng,
	}

	if gen.Drafter != nil && (!gen.KVCache.HasLinearLayers() || gen.cacheLinearVerifyModelFn != nil) {
		return gen.generateOptionsWithDraft(ctx, backend, scope, promptIDs, initPos, maxLen, hostOpts, stopSet, opts)
	}
	if opts.InitialDraftKVCache != nil {
		finalizeKVCache(opts.InitialDraftKVCache)
		opts.InitialDraftKVCache = nil
	}
	return gen.generateOptionsStandard(ctx, backend, scope, promptIDs, initPos, maxLen, hostOpts, stopSet, opts)
}

func extract1DPromptTokens(promptTensor *tensors.Tensor) ([]int32, error) {
	sh := promptTensor.Shape()
	switch promptTensor.Rank() {
	case 1:
		return tensors.CopyFlatData[int32](promptTensor)
	case 2:
		if sh.Dimensions[0] != 1 {
			return nil, errors.Errorf("Generator.Generate currently supports batchSize=1, got %d", sh.Dimensions[0])
		}
		return tensors.CopyFlatData[int32](promptTensor)
	default:
		return nil, errors.Errorf("prompt must be 1D or 2D, got rank %d", promptTensor.Rank())
	}
}

func (gen *Generator) getPromptAtPosExec(backend compute.Backend, scope *model.Scope, useDynamic, returnLogits bool) (*model.Exec, error) {
	switch {
	case useDynamic && !returnLogits && gen.promptAtPosExecDynamic != nil:
		return gen.promptAtPosExecDynamic, nil
	case !useDynamic && !returnLogits && gen.promptAtPosExecStatic != nil:
		return gen.promptAtPosExecStatic, nil
	case useDynamic && returnLogits && gen.promptAtPosLogitsDynamic != nil:
		return gen.promptAtPosLogitsDynamic, nil
	case !useDynamic && returnLogits && gen.promptAtPosLogitsStatic != nil:
		return gen.promptAtPosLogitsStatic, nil
	}

	exec, err := model.NewExec(backend, scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		tokens := inputs[0]       // [1, seqLen]
		positionNode := inputs[1] // scalar int32
		cacheNodes := inputs[2:]
		cache := gen.KVCache.DeserializeNodes(cacheNodes)
		logits, updatedCache := gen.callCacheModel(scope, tokens, positionNode, cache, true)
		serializedUpdatedCache, err := gen.KVCache.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}
		lastLogits := extractLastLogitsNode(logits)
		var out0 *Node
		if returnLogits {
			if lastLogits.DType() != dtypes.Float32 {
				lastLogits = ConvertDType(lastLogits, dtypes.Float32)
			}
			out0 = lastLogits
		} else {
			out0 = sample.Greedy(lastLogits)
		}
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = out0
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create prompt-at-pos exec")
	}
	if gen.DonateStore {
		exec.DonateStore()
	}
	if useDynamic {
		exec.WithDynamicAxes([]string{"", "seq_len"}, []string{})
		if returnLogits {
			gen.promptAtPosLogitsDynamic = exec
		} else {
			gen.promptAtPosExecDynamic = exec
		}
	} else {
		if returnLogits {
			gen.promptAtPosLogitsStatic = exec
		} else {
			gen.promptAtPosExecStatic = exec
		}
	}
	return exec, nil
}

func (gen *Generator) getGenLogitsExec(backend compute.Backend, scope *model.Scope) (*model.Exec, error) {
	if gen.genLogitsExec != nil {
		return gen.genLogitsExec, nil
	}
	exec, err := model.NewExec(backend, scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		token := inputs[0]
		positionNode := inputs[1]
		cacheNodes := inputs[2:]
		tokenReshaped := ExpandDims(token, -1)
		cache := gen.KVCache.DeserializeNodes(cacheNodes)
		logits, updatedCache := gen.callCacheModel(scope, tokenReshaped, positionNode, cache, true)
		serializedUpdatedCache, err := gen.KVCache.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}
		lastLogits := Squeeze(logits, 1)
		if lastLogits.DType() != dtypes.Float32 {
			lastLogits = ConvertDType(lastLogits, dtypes.Float32)
		}
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = lastLogits
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create gen logits exec")
	}
	if gen.DonateStore {
		exec.DonateStore()
	}
	gen.genLogitsExec = exec
	return gen.genLogitsExec, nil
}

func (gen *Generator) getDraftPromptAtPosExec(backend compute.Backend, scope *model.Scope, useDynamic bool) (*model.Exec, error) {
	if useDynamic && gen.draftPromptAtPosDynamic != nil {
		return gen.draftPromptAtPosDynamic, nil
	}
	if !useDynamic && gen.draftPromptAtPosStatic != nil {
		return gen.draftPromptAtPosStatic, nil
	}

	exec, err := model.NewExec(backend, scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
		tokens := inputs[0]       // [1, seqLen]
		positionNode := inputs[1] // scalar int32
		cacheNodes := inputs[2:]
		cache := gen.KVCache.DeserializeNodes(cacheNodes)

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

		lastLogits := extractLastLogitsNode(logits)
		if lastLogits.DType() != dtypes.Float32 {
			lastLogits = ConvertDType(lastLogits, dtypes.Float32)
		}

		if hiddenStates != nil {
			gen.draftPromptAtPosHasHidden = true
			res := make([]*Node, 2+len(serializedUpdatedCache))
			res[0] = lastLogits
			res[1] = hiddenStates
			copy(res[2:], serializedUpdatedCache)
			return res
		}
		gen.draftPromptAtPosHasHidden = false
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = lastLogits
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create draft prompt-at-pos exec")
	}
	if gen.DonateStore {
		exec.DonateStore()
	}
	if useDynamic {
		exec.WithDynamicAxes([]string{"", "seq_len"}, []string{})
		gen.draftPromptAtPosDynamic = exec
	} else {
		gen.draftPromptAtPosStatic = exec
	}
	return exec, nil
}

func extractLastLogitsNode(logits *Node) *Node {
	if logits.Shape().Dimensions[1] == shapes.DynamicDim {
		seqLen := DimensionSize(logits, 1)
		lastIdx := SubScalar(seqLen, 1)
		if logits.Shape().Dimensions[0] == 1 {
			flat := DynamicReshape(logits, DimensionSpecFor(logits, 1), StaticDim(logits.Shape().Dimensions[2]))
			return ExpandDims(Gather(flat, lastIdx), 0)
		}
		transposed := Transpose(logits, 0, 1)
		return Gather(transposed, lastIdx)
	}
	lastLogits := Slice(logits, AxisRange(), AxisElem(-1), AxisRange())
	return Squeeze(lastLogits, 1)
}

// nextPrefillChunkEnd computes the end index (exclusive) for the next prefill chunk starting at curPos,
// respecting promptLen, PrefillChunkSize alignment, and LocalLayer ring-buffer wrap boundaries.
func (gen *Generator) nextPrefillChunkEnd(curPos, promptLen, chunkSize, localCap int) int {
	nextPos := promptLen
	if chunkSize > 0 {
		boundary := ((curPos / chunkSize) + 1) * chunkSize
		if boundary < nextPos {
			nextPos = boundary
		}
	}
	if localCap > 0 {
		untilWrap := localCap - (curPos % localCap)
		if curPos+untilWrap < nextPos {
			nextPos = curPos + untilWrap
		}
	}
	if nextPos <= curPos {
		nextPos = curPos + 1
	}
	return nextPos
}

func (gen *Generator) ensureKVCachePadded(kv kvcache.KVCacheTensors, requiredLen int) (kvcache.KVCacheTensors, error) {
	padded, err := gen.KVCache.PadTensors(kv, requiredLen)
	if err != nil {
		return kv, err
	}
	for path, oldT := range kv {
		if newT, ok := padded[path]; ok && newT != oldT {
			oldT.FinalizeAll()
		}
	}
	return padded, nil
}

func (gen *Generator) generateOptionsStandard(
	ctx context.Context,
	backend compute.Backend,
	scope *model.Scope,
	promptIDs []int32,
	initPos, maxLen int,
	hostOpts sample.HostOptions,
	stopSet map[int]bool,
	opts *DecodeOptions,
) (*DecodeResult, error) {
	promptLen := len(promptIDs)
	needHostSampling := hostOpts.Strategy != sample.StrategyGreedy ||
		(hostOpts.RepeatPenalty > 0 && hostOpts.RepeatPenalty != 1.0)

	initSeqLen := promptLen
	if maxLen > initSeqLen && maxLen <= 4096 {
		initSeqLen = maxLen
	}

	var kvCacheTensors kvcache.KVCacheTensors
	var err error
	if opts.InitialKVCache != nil {
		kvCacheTensors = opts.InitialKVCache
		opts.InitialKVCache = nil
		kvCacheTensors, err = gen.ensureKVCachePadded(kvCacheTensors, initSeqLen)
		if err != nil {
			finalizeKVCache(kvCacheTensors)
			return nil, err
		}
	} else {
		kvCacheTensors = gen.KVCache.InitializeTensors(1, gen.numKVHeads, gen.headDim, gen.dtype, initSeqLen)
	}

	committedLen := initPos
	var committedTokens []int32
	checkpointedFinal := false
	defer func() {
		if !checkpointedFinal && kvCacheTensors != nil && committedLen > initPos && len(committedTokens) >= committedLen {
			if opts.OnFinalKVCache != nil && opts.OnFinalKVCache(committedTokens[:committedLen], kvCacheTensors) {
				kvCacheTensors = nil
			} else if opts.OnKVCacheCheckpoint != nil {
				opts.OnKVCacheCheckpoint(committedTokens[:committedLen], kvCacheTensors)
			}
		}
		finalizeKVCache(kvCacheTensors)
	}()

	// Prefill uncached prompt suffix promptIDs[initPos:promptLen] in chunks.
	prefillStart := time.Now()
	var prefillCheckpointDur time.Duration
	curPos := initPos
	var firstToken int32
	hasDynamic := backend.Capabilities().HasDynamicShapes()
	chunkSize := opts.PrefillChunkSize

	for curPos < promptLen {
		if err := ctx.Err(); err != nil {
			return &DecodeResult{
				Tokens:             slices.Clone(promptIDs),
				PromptTokens:       promptLen,
				CachedPromptTokens: initPos,
				Cancelled:          true,
				PrefillDuration:    time.Since(prefillStart),
			}, nil
		}

		localCap := 0
		if gen.KVCache.SinkPositions > 0 {
			localCap = gen.KVCache.LocalCacheCap(max(initSeqLen, promptLen))
		}
		nextPos := gen.nextPrefillChunkEnd(curPos, promptLen, chunkSize, localCap)
		chunkLen := nextPos - curPos
		isFinalChunk := nextPos == promptLen

		kvCacheTensors, err = gen.ensureKVCachePadded(kvCacheTensors, nextPos)
		if err != nil {
			return nil, err
		}
		kvSerialized, err := gen.KVCache.SerializeTensors(kvCacheTensors)
		if err != nil {
			return nil, err
		}

		chunkTensor := tensors.FromFlatDataAndDimensions(slices.Clone(promptIDs[curPos:nextPos]), 1, chunkLen)

		// Choose between the fast const-0 prompt executor (zero-copy SDPA) and the
		// general position-aware prefill executor.
		useConstZeroFast := curPos == 0 && !needHostSampling && gen.Strategy == sample.StrategyGreedy &&
			(localCap == 0 || chunkLen <= localCap)
		useDynamic := hasDynamic && (localCap == 0 || chunkLen <= localCap)

		var outputs []*tensors.Tensor
		if useConstZeroFast {
			exec, execErr := gen.getPromptExec(backend, scope, useDynamic)
			if execErr != nil {
				chunkTensor.FinalizeAll()
				return nil, execErr
			}
			inputs := make([]any, 1+len(kvSerialized))
			inputs[0] = chunkTensor
			for i, t := range kvSerialized {
				donated, dErr := DonateTensorBuffer(t, backend, 0)
				if dErr != nil {
					chunkTensor.FinalizeAll()
					return nil, dErr
				}
				inputs[i+1] = donated
			}
			kvCacheTensors = nil // buffers donated
			outputs, err = exec.Call(inputs...)
			chunkTensor.FinalizeAll()
			if err != nil {
				return nil, errors.WithMessagef(err, "failed to prefill prompt chunk [%d:%d]", curPos, nextPos)
			}
		} else {
			returnLogits := isFinalChunk && needHostSampling
			exec, execErr := gen.getPromptAtPosExec(backend, scope, useDynamic, returnLogits)
			if execErr != nil {
				chunkTensor.FinalizeAll()
				return nil, execErr
			}
			posTensor := tensors.FromValue(int32(curPos))
			inputs := make([]any, 2+len(kvSerialized))
			inputs[0] = chunkTensor
			inputs[1] = posTensor
			for i, t := range kvSerialized {
				donated, dErr := DonateTensorBuffer(t, backend, 0)
				if dErr != nil {
					chunkTensor.FinalizeAll()
					posTensor.FinalizeAll()
					return nil, dErr
				}
				inputs[i+2] = donated
			}
			kvCacheTensors = nil // buffers donated
			outputs, err = exec.Call(inputs...)
			chunkTensor.FinalizeAll()
			posTensor.FinalizeAll()
			if err != nil {
				return nil, errors.WithMessagef(err, "failed to prefill prompt chunk [%d:%d]", curPos, nextPos)
			}
		}

		out0 := outputs[0]
		kvCacheTensors = gen.KVCache.DeserializeTensors(outputs[1:])
		committedLen = nextPos
		committedTokens = promptIDs[:nextPos]

		if isFinalChunk {
			if needHostSampling {
				logitsFlat, lErr := tensors.CopyFlatData[float32](out0)
				out0.FinalizeAll()
				if lErr != nil {
					return nil, errors.WithMessagef(lErr, "failed reading prefill logits")
				}
				stepOpts := hostOpts
				stepOpts.RecentTokens = promptIDs
				firstToken = sample.SampleLogits(logitsFlat, stepOpts)
			} else {
				vals, vErr := get1DTokenValues(out0.Value())
				out0.FinalizeAll()
				if vErr != nil {
					return nil, vErr
				}
				firstToken = vals[0]
			}
		} else {
			out0.FinalizeAll()
		}

		if opts.OnKVCacheCheckpoint != nil && chunkSize > 0 && nextPos%chunkSize == 0 {
			cpStart := time.Now()
			opts.OnKVCacheCheckpoint(promptIDs[:nextPos], kvCacheTensors)
			prefillCheckpointDur += time.Since(cpStart)
		}
		curPos = nextPos
	}
	prefillDur := max(time.Since(prefillStart)-prefillCheckpointDur, 0)

	outputTokens := make([]int32, 0, maxLen)
	outputTokens = append(outputTokens, promptIDs...)
	outputTokens = append(outputTokens, firstToken)
	committedTokens = outputTokens

	decodeStart := time.Now()
	var decodeCheckpointDur time.Duration
	stoppedOnEOS := stopSet[int(firstToken)]
	cancelled := false

	if !stoppedOnEOS && opts.OnToken != nil && !opts.OnToken(int(firstToken)) {
		cancelled = true
	}

	numRemaining := maxLen - promptLen - 1
	if !stoppedOnEOS && !cancelled && numRemaining > 0 {
		for step := 0; step < numRemaining; step++ {
			if ctx.Err() != nil {
				cancelled = true
				break
			}
			position := promptLen + step

			kvCacheTensors, err = gen.ensureKVCachePadded(kvCacheTensors, position+1)
			if err != nil {
				return nil, err
			}
			kvSerialized, err := gen.KVCache.SerializeTensors(kvCacheTensors)
			if err != nil {
				return nil, err
			}

			var stepExec *model.Exec
			if needHostSampling || gen.Strategy != sample.StrategyGreedy {
				stepExec, err = gen.getGenLogitsExec(backend, scope)
			} else {
				if gen.genExec == nil {
					gen.genExec, err = model.NewExec(backend, scope.Store(), func(scope *model.Scope, inputs []*Node) []*Node {
						token := inputs[0]
						positionNode := inputs[1]
						cacheNodes := inputs[2:]
						tokenReshaped := ExpandDims(token, -1)
						cache := gen.KVCache.DeserializeNodes(cacheNodes)
						logits, updatedCache := gen.callCacheModel(scope, tokenReshaped, positionNode, cache, true)
						serializedUpdatedCache, err := gen.KVCache.SerializeNodes(updatedCache)
						if err != nil {
							panic(err)
						}
						lastLogits := Squeeze(logits, 1)
						nextToken := sample.Greedy(lastLogits)
						res := make([]*Node, 1+len(serializedUpdatedCache))
						res[0] = nextToken
						copy(res[1:], serializedUpdatedCache)
						return res
					})
					if err == nil && gen.DonateStore {
						gen.genExec.DonateStore()
					}
				}
				stepExec = gen.genExec
			}
			if err != nil {
				return nil, err
			}

			prevToken := outputTokens[len(outputTokens)-1]
			prevTensor := tensors.FromValue([]int32{prevToken})
			posTensor := tensors.FromValue(int32(position))

			stepInputs := make([]any, 2+len(kvSerialized))
			stepInputs[0] = prevTensor
			stepInputs[1] = posTensor
			for i, t := range kvSerialized {
				donated, dErr := DonateTensorBuffer(t, backend, 0)
				if dErr != nil {
					prevTensor.FinalizeAll()
					posTensor.FinalizeAll()
					return nil, dErr
				}
				stepInputs[i+2] = donated
			}
			kvCacheTensors = nil // buffers donated

			outputs, callErr := stepExec.Call(stepInputs...)
			prevTensor.FinalizeAll()
			posTensor.FinalizeAll()
			if callErr != nil {
				return nil, errors.WithMessagef(callErr, "decode step %d (position %d) failed", step, position)
			}

			out0 := outputs[0]
			kvCacheTensors = gen.KVCache.DeserializeTensors(outputs[1:])
			committedLen = position + 1

			var nextTok int32
			if needHostSampling || gen.Strategy != sample.StrategyGreedy {
				logitsFlat, lErr := tensors.CopyFlatData[float32](out0)
				out0.FinalizeAll()
				if lErr != nil {
					return nil, errors.WithMessagef(lErr, "failed reading decode logits at position %d", position)
				}
				stepOpts := hostOpts
				stepOpts.RecentTokens = outputTokens
				nextTok = sample.SampleLogits(logitsFlat, stepOpts)
			} else {
				vals, vErr := get1DTokenValues(out0.Value())
				out0.FinalizeAll()
				if vErr != nil {
					return nil, vErr
				}
				nextTok = vals[0]
			}

			if opts.OnKVCacheCheckpoint != nil && chunkSize > 0 && committedLen%chunkSize == 0 {
				cpStart := time.Now()
				opts.OnKVCacheCheckpoint(outputTokens[:committedLen], kvCacheTensors)
				decodeCheckpointDur += time.Since(cpStart)
			}

			outputTokens = append(outputTokens, nextTok)
			committedTokens = outputTokens
			if stopSet[int(nextTok)] {
				stoppedOnEOS = true
				break
			}
			if opts.OnToken != nil && !opts.OnToken(int(nextTok)) {
				cancelled = true
				break
			}
		}
	}
	decodeDur := max(time.Since(decodeStart)-decodeCheckpointDur, 0)

	if kvCacheTensors != nil && committedLen > initPos && len(outputTokens) >= committedLen {
		if opts.OnFinalKVCache != nil && opts.OnFinalKVCache(outputTokens[:committedLen], kvCacheTensors) {
			kvCacheTensors = nil
			checkpointedFinal = true
		} else if opts.OnKVCacheCheckpoint != nil {
			opts.OnKVCacheCheckpoint(outputTokens[:committedLen], kvCacheTensors)
			checkpointedFinal = true
		}
	}

	return &DecodeResult{
		Tokens:             outputTokens,
		PromptTokens:       promptLen,
		CachedPromptTokens: initPos,
		GeneratedTokens:    len(outputTokens) - promptLen,
		StoppedOnEOS:       stoppedOnEOS,
		Cancelled:          cancelled,
		PrefillDuration:    prefillDur,
		DecodeDuration:     decodeDur,
	}, nil
}

func (gen *Generator) generateOptionsWithDraft(
	ctx context.Context,
	backend compute.Backend,
	scope *model.Scope,
	promptIDs []int32,
	initPos, maxLen int,
	hostOpts sample.HostOptions,
	stopSet map[int]bool,
	opts *DecodeOptions,
) (*DecodeResult, error) {
	promptLen := len(promptIDs)
	blockSize := gen.Drafter.BlockSize()
	hasLinear := gen.KVCache.HasLinearLayers()
	if hasLinear && gen.cacheLinearVerifyModelFn == nil {
		return nil, errors.Errorf("speculative draft decoding on hybrid linear-attention models requires KVCacheLinearVerifyModelFn")
	}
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
	if opts.InitialDraftKVCache != nil {
		if kvd, ok := gen.Drafter.(draft.KVCacheDrafter); ok && opts.InitialDraftPosition > 0 && opts.InitialDraftPosition == initPos {
			kvd.RestoreKVCache(opts.InitialDraftKVCache, opts.InitialDraftPosition)
			opts.InitialDraftKVCache = nil
		} else {
			finalizeKVCache(opts.InitialDraftKVCache)
			opts.InitialDraftKVCache = nil
			gen.Drafter.Reset()
		}
	} else {
		gen.Drafter.Reset()
	}

	initSeqLen := promptLen + blockSize
	if maxLen > initSeqLen && maxLen <= 4096 {
		initSeqLen = maxLen
	}

	var kvCacheTensors kvcache.KVCacheTensors
	var err error
	if opts.InitialKVCache != nil {
		kvCacheTensors = opts.InitialKVCache
		opts.InitialKVCache = nil
		kvCacheTensors, err = gen.ensureKVCachePadded(kvCacheTensors, initSeqLen)
		if err != nil {
			finalizeKVCache(kvCacheTensors)
			return nil, err
		}
	} else {
		kvCacheTensors = gen.KVCache.InitializeTensors(1, gen.numKVHeads, gen.headDim, gen.dtype, initSeqLen)
	}

	var pendingHidden *tensors.Tensor
	committedLen := initPos
	var committedTokens []int32
	checkpointedFinal := false
	draftCheckpointedFinal := false
	emitFinalDraft := func(tokens []int32, maxCommitted int) {
		if draftCheckpointedFinal || opts.OnFinalDraftKVCache == nil {
			return
		}
		kvd, ok := gen.Drafter.(draft.KVCacheDrafter)
		if !ok {
			return
		}
		draftKV, draftCtxLen := kvd.ExtractKVCache()
		if len(draftKV) == 0 || draftCtxLen <= 0 {
			return
		}
		if draftCtxLen <= maxCommitted && len(tokens) >= draftCtxLen {
			draftCheckpointedFinal = true
			if !opts.OnFinalDraftKVCache(tokens[:draftCtxLen], draftKV) {
				finalizeKVCache(draftKV)
			}
			return
		}
		finalizeKVCache(draftKV)
	}
	defer func() {
		if pendingHidden != nil {
			pendingHidden.FinalizeAll()
		}
		if !checkpointedFinal && kvCacheTensors != nil && committedLen > initPos && len(committedTokens) >= committedLen {
			emitFinalDraft(committedTokens, committedLen)
			if opts.OnFinalKVCache != nil && opts.OnFinalKVCache(committedTokens[:committedLen], kvCacheTensors) {
				kvCacheTensors = nil
			} else if opts.OnKVCacheCheckpoint != nil {
				opts.OnKVCacheCheckpoint(committedTokens[:committedLen], kvCacheTensors)
			}
		}
		finalizeKVCache(kvCacheTensors)
	}()

	needHostSampling := hostOpts.Strategy != sample.StrategyGreedy ||
		(hostOpts.RepeatPenalty > 0 && hostOpts.RepeatPenalty != 1.0)

	prefillStart := time.Now()
	var prefillCheckpointDur time.Duration
	curPos := initPos
	var firstToken int32
	hasDynamic := backend.Capabilities().HasDynamicShapes()
	chunkSize := opts.PrefillChunkSize

	for curPos < promptLen {
		if ctx.Err() != nil {
			return &DecodeResult{
				Tokens:             slices.Clone(promptIDs),
				PromptTokens:       promptLen,
				CachedPromptTokens: initPos,
				Cancelled:          true,
				PrefillDuration:    max(time.Since(prefillStart)-prefillCheckpointDur, 0),
			}, nil
		}

		localCap := gen.KVCache.LocalCacheCap(max(initSeqLen, promptLen+blockSize))
		nextPos := gen.nextPrefillChunkEnd(curPos, promptLen, chunkSize, localCap)
		chunkLen := nextPos - curPos
		isFinalChunk := nextPos == promptLen

		kvCacheTensors, err = gen.ensureKVCachePadded(kvCacheTensors, nextPos+blockSize)
		if err != nil {
			return nil, err
		}
		kvSerialized, err := gen.KVCache.SerializeTensors(kvCacheTensors)
		if err != nil {
			return nil, err
		}

		chunkTensor := tensors.FromFlatDataAndDimensions(slices.Clone(promptIDs[curPos:nextPos]), 1, chunkLen)
		useConstZeroFast := curPos == 0 && !needHostSampling && gen.Strategy == sample.StrategyGreedy &&
			(localCap == 0 || chunkLen <= localCap)
		useDynamic := hasDynamic && (localCap == 0 || chunkLen <= localCap)

		var outputs []*tensors.Tensor
		var hasHidden bool
		if useConstZeroFast {
			exec, execErr := gen.getDraftPromptExec(backend, scope, useDynamic)
			if execErr != nil {
				chunkTensor.FinalizeAll()
				return nil, execErr
			}
			inputs := make([]any, 1+len(kvSerialized))
			inputs[0] = chunkTensor
			for i, t := range kvSerialized {
				donated, dErr := DonateTensorBuffer(t, backend, 0)
				if dErr != nil {
					chunkTensor.FinalizeAll()
					return nil, dErr
				}
				inputs[i+1] = donated
			}
			kvCacheTensors = nil

			var callErr error
			outputs, callErr = exec.Call(inputs...)
			chunkTensor.FinalizeAll()
			if callErr != nil {
				return nil, errors.WithMessagef(callErr, "failed to prefill draft prompt chunk [%d:%d]", curPos, nextPos)
			}
			hasHidden = gen.draftPromptHasHidden
		} else {
			posTensor := tensors.FromValue(int32(curPos))
			exec, execErr := gen.getDraftPromptAtPosExec(backend, scope, useDynamic)
			if execErr != nil {
				chunkTensor.FinalizeAll()
				posTensor.FinalizeAll()
				return nil, execErr
			}
			inputs := make([]any, 2+len(kvSerialized))
			inputs[0] = chunkTensor
			inputs[1] = posTensor
			for i, t := range kvSerialized {
				donated, dErr := DonateTensorBuffer(t, backend, 0)
				if dErr != nil {
					chunkTensor.FinalizeAll()
					posTensor.FinalizeAll()
					return nil, dErr
				}
				inputs[i+2] = donated
			}
			kvCacheTensors = nil

			var callErr error
			outputs, callErr = exec.Call(inputs...)
			chunkTensor.FinalizeAll()
			posTensor.FinalizeAll()
			if callErr != nil {
				return nil, errors.WithMessagef(callErr, "failed to prefill draft prompt chunk [%d:%d]", curPos, nextPos)
			}
			hasHidden = gen.draftPromptAtPosHasHidden
		}

		out0 := outputs[0]
		cacheOffset := 1
		var chunkHidden *tensors.Tensor
		if hasHidden {
			chunkHidden = outputs[1]
			cacheOffset = 2
		}
		kvCacheTensors = gen.KVCache.DeserializeTensors(outputs[cacheOffset:])
		committedLen = nextPos
		committedTokens = promptIDs[:nextPos]

		if isFinalChunk {
			if useConstZeroFast {
				vals, vErr := get1DTokenValues(out0.Value())
				out0.FinalizeAll()
				if vErr != nil {
					if chunkHidden != nil {
						chunkHidden.FinalizeAll()
					}
					return nil, vErr
				}
				firstToken = vals[0]
			} else {
				logitsFlat, lErr := tensors.CopyFlatData[float32](out0)
				out0.FinalizeAll()
				if lErr != nil {
					if chunkHidden != nil {
						chunkHidden.FinalizeAll()
					}
					return nil, errors.WithMessagef(lErr, "failed reading draft prefill logits")
				}
				stepOpts := hostOpts
				stepOpts.RecentTokens = promptIDs
				firstToken = sample.SampleLogits(logitsFlat, stepOpts)
			}
			if pendingHidden != nil {
				pendingHidden.FinalizeAll()
			}
			pendingHidden = chunkHidden
		} else {
			out0.FinalizeAll()
			if chunkHidden != nil {
				chunkHidden.FinalizeAll()
			}
			// Non-final prefill chunks discard their intermediate hidden states, so any restored
			// draft KV cache from initPos would have a gap across [curPos, nextPos). Reset the
			// drafter so Propose anchors the final chunk's hidden states at promptLen - finalChunkLen.
			gen.Drafter.Reset()
		}

		if opts.OnKVCacheCheckpoint != nil && chunkSize > 0 && nextPos%chunkSize == 0 {
			cpStart := time.Now()
			opts.OnKVCacheCheckpoint(promptIDs[:nextPos], kvCacheTensors)
			prefillCheckpointDur += time.Since(cpStart)
		}
		curPos = nextPos
	}
	prefillDur := max(time.Since(prefillStart)-prefillCheckpointDur, 0)

	outputTokens := make([]int32, 0, maxLen)
	outputTokens = append(outputTokens, promptIDs...)
	outputTokens = append(outputTokens, firstToken)
	committedTokens = outputTokens

	stoppedOnEOS := stopSet[int(firstToken)]
	cancelled := false
	if !stoppedOnEOS && opts.OnToken != nil && !opts.OnToken(int(firstToken)) {
		cancelled = true
	}

	tokenDrafter, isTokenDrafter := gen.Drafter.(draft.TokenDrafter)
	if !stoppedOnEOS && !cancelled && len(outputTokens) < maxLen && isTokenDrafter {
		draftPrefillStart := time.Now()
		if pErr := tokenDrafter.Prefill(backend, promptIDs); pErr != nil {
			return nil, errors.WithMessagef(pErr, "drafter Prefill failed")
		}
		prefillDur += time.Since(draftPrefillStart)
	}

	decodeStart := time.Now()
	var decodeCheckpointDur time.Duration

	if !stoppedOnEOS && !cancelled && len(outputTokens) < maxLen {

		useGreedyVerify := hostOpts.Strategy == sample.StrategyGreedy
		var verifyExec *model.Exec
		var vErr error
		if useGreedyVerify {
			verifyExec, vErr = gen.getDraftVerifyGreedyExec(backend, scope)
		} else {
			verifyExec, vErr = gen.getDraftVerifyExec(backend, scope)
		}
		if vErr != nil {
			return nil, vErr
		}

		anchorToken := firstToken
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

		for len(outputTokens) < maxLen {
			if ctx.Err() != nil {
				cancelled = true
				break
			}

			candidateBlock, draftProbs, pErr := gen.Drafter.Propose(backend, anchorToken, anchorPos, pendingHidden)
			if pendingHidden != nil {
				pendingHidden.FinalizeAll()
				pendingHidden = nil
			}
			if pErr != nil {
				return nil, errors.WithMessagef(pErr, "drafter Propose failed at position %d", anchorPos)
			}

			kvCacheTensors, err = gen.ensureKVCachePadded(kvCacheTensors, anchorPos+blockSize)
			if err != nil {
				return nil, err
			}
			kvSerialized, err := gen.KVCache.SerializeTensors(kvCacheTensors)
			if err != nil {
				return nil, err
			}

			actualBlock := len(candidateBlock)
			if actualBlock < 2 || actualBlock > blockSize {
				return nil, errors.Errorf("drafter returned block length %d, expected [2, %d]", actualBlock, blockSize)
			}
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
					donatedK, dErr := DonateTensorBuffer(kT, backend, 0)
					if dErr != nil {
						blockTensor.FinalizeAll()
						posTensor.FinalizeAll()
						if commitTensor != nil {
							commitTensor.FinalizeAll()
						}
						return nil, dErr
					}
					donatedV, dErr := DonateTensorBuffer(vT, backend, 0)
					if dErr != nil {
						blockTensor.FinalizeAll()
						posTensor.FinalizeAll()
						if commitTensor != nil {
							commitTensor.FinalizeAll()
						}
						return nil, dErr
					}
					verifyInputs[cacheInputOffset+2*i] = donatedK
					verifyInputs[cacheInputOffset+2*i+1] = donatedV
				}
			}
			kvCacheTensors = nil

			verifyOutputs, callErr := verifyExec.Call(verifyInputs...)
			blockTensor.FinalizeAll()
			posTensor.FinalizeAll()
			if commitTensor != nil {
				commitTensor.FinalizeAll()
			}
			if callErr != nil {
				finalizeKVCache(wrappedBackups)
				return nil, errors.WithMessagef(callErr, "target verification pass failed at position %d", anchorPos)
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
				verifyRes = draft.VerifyGreedyPreds(candidateBlock, predIDs[:actualBlock])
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
				verifyRes = draft.VerifyStochastic(
					candidateBlock, logits2D[:actualBlock], draftProbs,
					hostOpts.Strategy, hostOpts.Temperature, hostOpts.TopK, hostOpts.TopP, hostOpts.RNG,
				)
			}

			gen.lastDraftStats.DraftSteps++
			gen.lastDraftStats.TokensProposed += actualBlock - 1
			gen.lastDraftStats.TokensAccepted += verifyRes.NumDraftAccepted
			for i := 0; i < verifyRes.NumDraftAccepted && i < len(gen.lastDraftStats.AcceptedPerPos); i++ {
				gen.lastDraftStats.AcceptedPerPos[i]++
			}

			numCommitted := 1 + verifyRes.NumDraftAccepted
			prevCommitIdx = int32(numCommitted - 1)
			if isTokenDrafter {
				tokenDrafter.Commit(numCommitted)
			}
			if len(wrappedBackups) > 0 {
				if numCommitted < verifyLen {
					if rErr := restoreWrappedKVSlots(kvCacheTensors, wrappedBackups, gen.KVCache.Layout, gen.KVCache.SinkPositions, anchorPos+numCommitted, anchorPos+verifyLen); rErr != nil {
						if verifyHidden != nil {
							verifyHidden.FinalizeAll()
						}
						finalizeKVCache(wrappedBackups)
						return nil, rErr
					}
				}
				finalizeKVCache(wrappedBackups)
			}

			prevCommitted := committedLen
			stopped := false
			for _, tok := range verifyRes.AcceptedTokens {
				if len(outputTokens) >= maxLen {
					stopped = true
					break
				}
				outputTokens = append(outputTokens, tok)
				if stopSet[int(tok)] {
					stoppedOnEOS = true
					stopped = true
					break
				}
				if opts.OnToken != nil && !opts.OnToken(int(tok)) {
					cancelled = true
					stopped = true
					break
				}
			}
			committedTokens = outputTokens
			// Cap committedLen to len(outputTokens) when generation stopped mid-block (only valid
			// for sliceable caches; if non-sliceable and stopped mid-block, skip final checkpoint).
			rawCommitted := anchorPos + numCommitted
			if rawCommitted <= len(outputTokens) {
				committedLen = rawCommitted
			} else if gen.KVCache.IsSliceable(rawCommitted) {
				committedLen = len(outputTokens)
			} else {
				committedLen = initPos // skip inconsistent mid-block non-sliceable checkpoint
			}

			// Emit checkpoint if we crossed an exact PrefillChunkSize boundary and cache is sliceable
			// or landed directly on the boundary.
			if opts.OnKVCacheCheckpoint != nil && chunkSize > 0 && committedLen > prevCommitted {
				if boundary := ((prevCommitted / chunkSize) + 1) * chunkSize; boundary <= committedLen {
					if boundary == rawCommitted || gen.KVCache.IsSliceable(rawCommitted) {
						cpStart := time.Now()
						opts.OnKVCacheCheckpoint(outputTokens[:boundary], kvCacheTensors)
						decodeCheckpointDur += time.Since(cpStart)
					}
				}
			}

			if stopped || len(outputTokens) >= maxLen {
				if verifyHidden != nil {
					verifyHidden.FinalizeAll()
				}
				break
			}

			if verifyHidden != nil {
				if numCommitted == blockSize || acceptsUnslicedHidden {
					pendingHidden = verifyHidden
				} else {
					sliced, sErr := sliceSeqPrefix(verifyHidden, numCommitted)
					verifyHidden.FinalizeAll()
					if sErr != nil {
						return nil, sErr
					}
					pendingHidden = sliced
				}
			}
			anchorToken = verifyRes.AcceptedTokens[len(verifyRes.AcceptedTokens)-1]
			anchorPos += numCommitted
		}
	}
	decodeDur := max(time.Since(decodeStart)-decodeCheckpointDur, 0)

	if kvCacheTensors != nil && committedLen > initPos && len(outputTokens) >= committedLen {
		emitFinalDraft(outputTokens, committedLen)
		if opts.OnFinalKVCache != nil && opts.OnFinalKVCache(outputTokens[:committedLen], kvCacheTensors) {
			kvCacheTensors = nil
			checkpointedFinal = true
		} else if opts.OnKVCacheCheckpoint != nil {
			opts.OnKVCacheCheckpoint(outputTokens[:committedLen], kvCacheTensors)
			checkpointedFinal = true
		}
	}

	stats := gen.lastDraftStats
	if len(stats.AcceptedPerPos) > 0 {
		stats.AcceptedPerPos = slices.Clone(stats.AcceptedPerPos)
	}

	return &DecodeResult{
		Tokens:             outputTokens,
		PromptTokens:       promptLen,
		CachedPromptTokens: initPos,
		GeneratedTokens:    len(outputTokens) - promptLen,
		StoppedOnEOS:       stoppedOnEOS,
		Cancelled:          cancelled,
		PrefillDuration:    prefillDur,
		DecodeDuration:     decodeDur,
		DraftStats:         stats,
	}, nil
}

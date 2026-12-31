## v0.28.57 - 2026-12-31

## v0.28.56 - 2026-12-30

## v0.28.55 - 2026-12-29

## v0.28.54 - 2026-12-28

## v0.28.53 - 2026-12-26

## v0.28.52 - 2026-12-17

## Unreleased

- 2026-12-31:
  - `ml/train/loss`:
    - Consistently extract weights and masks before computing the loss across all loss functions (`loss.go`, `triplet.go`), and sanitize masked-out inputs (and singular-op inputs such as `Sqrt` in `EuclideanDistance`, `Log` in `BinaryCrossentropy`/`CategoricalCrossEntropy`, `Pow` in `MakeAdaptivePowerLoss`, and pairwise distances/embeddings in `TripletLoss`) so masked-out zero-padded or invalid (`NaN`/`Inf`) entries never leak `NaN`/`Inf` into forward losses or backward gradients.
    - Fixed `MeanSquaredError` 1D `[batchSize]` mask/weight broadcasting for rank > 1 inputs (and scalar guard), and fixed `TripletLoss` masking/weighting across all mining strategies (`All`, `Hard`, `SemiHard`) and distance metrics.
    - Added `TestMaskedLossesNoInvalidValues` covering forward values and gradients for all losses across all official backends (`loss_test.go`).
  - `core/autodiff`:
    - Added VJP registration `clampVJP` for `NodeTypeClamp` (`rev_autodiff.go`, `rev_autodiff_test.go`), enabling differentiation through `graph.Clamp` / `graph.Clip` (e.g., `loss.CategoricalCrossEntropy`).

- 2026-12-28:
  - `ml/layers/attention/linear`, `ml/zoo/transformer`:
    - Relaxed `GatedDeltaProductBuilder.WithStateCommitIdx` (`gdp.go`, `gdp_test.go`) from `seqDim == historySlots` to `2 <= seqDim <= historySlots`, updating the leading prefix of fixed-size conv/recurrent history buffers via zero-offset `DynamicUpdateSlice` when `seqDim < historySlots` to enable bucketed speculative verification (`M = 2, 4, 6, 8`) with invariant history buffer shapes.
    - Optimized `LoopDrafter.argMaxAndConfidence` (`loop_drafter.go`) to run `ArgMax` directly on raw logits, replace `ReduceMax` with a single-element `Gather`, and pack `(pred, Bitcast(conf, Int32))` into a single `[2]Int32` output tensor for 1 D2H host sync per dynamic draft step instead of 2; precomputed `convWriteIdx` before `Forward` in `buildDynamicStepGraph` so backends can fuse trailing history `DynamicUpdateSlice` updates directly into `FusedConv1DStep` / `FusedLinearAttention`.
    - Fixed `generate.Generator.Decode` (`ml/zoo/transformer/generate/draft_decode.go`) rejecting variable-length blocks from confidence-gated drafters, added an on-device greedy `ArgMax` verify executor (`draftVerifyGreedyExec`, transferring `[1, verifyLen]` `Int32` instead of `[1, verifyLen, vocabSize]` `Float32` — eliminating `2–4 MB` D2H logits copies per verify round in both `Decode` and `Generate`), and wired even bucketed verify lengths (`2, 4, 6, ..., blockSize`) into both `draft_decode.go` and `options.go`. Expanded `TestDory2LoopDrafterGreedyParity` to verify dynamic-confidence `Decode()` alongside `Generate()`.
    - Added shared unconditioned input-block draft prefill (`dory2.go`, `LoopDrafter.{InputCaptureLayer,CompilePrefillFromInputH,PrefillFromInputH}` in `loop_drafter.go`): captures layer `NumInputLayers-1`'s output `inputH` during Target Prefill, seeds layers `0..NumInputLayers-1`'s attention/linear caches on-device from read-only target caches into donated draft cache buffers, and runs only the recurrent + output blocks during draft prefill (cutting Dory2.0-4B `loop_draft` TTFT by `5–17%` with bit-exact parity, verified in `loop_drafter_test.go`).

- 2026-12-27:
  - `ml/layers/activation`, `ml/nn`, `core/autodiff`:
    - Added `TypeRelu2` (`Relu2(x) = max(x, 0)^2`, aliased as `"squared_relu"`), dispatching to `compute.ActivationRelu2` (`FusedActivation` / `FusedDense` / `FusedQuantizedDense`) with automatic decomposed `Square(Relu(x))` fallback, plus forward and autodiff VJP tests (`activation_test.go`, `rev_autodiff_test.go`).
  - `ml/layers/attention`, `ml/layers/attention/linear`:
    - Added `attention.MLPLayer` to `LayerType` for standalone feed-forward sublayers with no attention KV cache or linear recurrent state.
    - Added `linear.RMSNormGatedGroup` (`norm_before_gate=false` grouped gated RMSNorm) in `ops.go` and `linear.GatedDeltaProduct` (`gdp.go`) implementing Gated Delta Product (GDP) linear attention with `m` Householder delta-rule steps per token via virtual-sequence execution over `linear.Core` / `FusedLinearAttention`, separate per-role input projections (`q_proj`, `k_proj`, `v_proj`, `z_proj`, `b_proj`, `a_proj`), causal depthwise Conv1d + SiLU (running channel-independent per-stream convs on `v`, `k`, `q` during prefill / dynamic `S` to avoid `[B, S, 11264]` concat+slice copies, and using implicit left-padding via `PaddingPerDim` for uncached inference when `!IsTraining`), and gated grouped RMSNorm. Added unit tests in `gdp_test.go`.
  - `ml/layers/attention/kvcache`, `ml/layers/attention/linear`, `ml/zoo/transformer`, `ml/zoo/transformer/generate`, `ml/zoo/transformer/generate/draft`:
    - Added self-speculative loop drafting (`loop_draft`) for looped transformers (NVIDIA Dory2.0) with lossless linear-state rollback:
      - Added `kvcache.LinearStateConfig.HistorySlots` (`conv_state [B, K-1+H-1, convDim]`, `recurrent_state [H, B, HV, Dk, Dv]`) and `linear.GatedDeltaProductBuilder.WithStateCommitIdx(commitIdx)` (`gdp.go`, `gdp_test.go`), selecting the committed starting state in-graph via `Gather`/`GatherAxis` and recording all `H` per-token post-update states per verify pass.
      - Added optional `draft.TokenDrafter` (`Prefill`, `Commit`), `generate.KVCacheLinearVerifyModelFn`, `transformer.CallOptions.LinearStateCommitIdx`, and `transformer.MakeKVCacheLinearVerifyModelFn`, enabling speculative decoding on hybrid `LinearLayer` models in `generate` (`draft_decode.go`, `options.go`).
      - Added `transformer.LoopDrafter` (`loop_drafter.go`, `loop_drafter_test.go`) sharing 100% of weights from the target `model.Store` (0 extra weights), fusing all `blockSize-1` draft steps into a single 100%-donated history-buffered graph (`proposeExec` / `proposeCatchupExec` with batched `S=2` catchup when all tokens commit) for stable CUDA Graph replay, plus optional cumulative confidence-gated dynamic draft length (`WithConfidenceThreshold`, with variable-length block padding in `generate` `draft_decode.go` / `options.go`). Verified token-for-token greedy parity with standard `K`-loop decoding across `xla:cuda`, `xla:cpu`, and `go` backends (including `last_loop` KV cache mode, `DonateStore(true)`, and confidence-gated dynamic drafting).
  - `ml/zoo/transformer`:
    - Refactored prefill last-token pruning into a unified, architecture-agnostic `PrefillPruneConfig` (`prefill_prune.go`, `prefill_prune_test.go`) on `transformer.Model` (`WithPrefillPruning`, `WithPrefillPruneLayer`, `PrefillPruneLayer()`): automatically prunes non-final prompt tokens right after the last stateful layer when `OnlyLastTokenLogits` is true — covering KV-shared attention layers (Gemma 4), trailing stateless `MLPLayer`s (Dory 2.0 layer 51), `FinalNormalization` across all models, and skipping trailing stateless layers completely in cache-only `forwardDory2FromInputHWithCache` (`LoopDrafter.PrefillFromInputH`).
    - Added looped / latent-recurrent transformer support via `ArchitectureDory2` (`dory2.go`, `dory2_test.go`) for NVIDIA Dory2.0: input/recurrent/output layer partitioning (`WithNumInputLayers`, `WithNumRecurrentLayers`, `WithNumOutputLayers`), configurable loop count (`WithNumRecurrentLoops`), `RecurrentKVCachePerLoop` (`"per_loop"`) and `RecurrentKVCacheLastLoop` (`"last_loop"`) KV cache modes (`WithRecurrentKVCacheMode`), sinusoidal loop conditioning network (`WithLoopConditioningHiddenSize`, `WithLoopConditioningMaxLoops`), AdaLN + gated low-rank sublayer adapters (`WithLoopAdapterRank`), re-entry/exit loop seam with optional input mixing (`WithLoopInputMixing`), learned state-update gate, NoPE GQA, `MLPLayer` squared-ReLU sublayers, and `WithLinearNumHouseholder` for Gated Delta Product layers. Added `buildCachedAttentionWithCacheScope` to decouple shared weight scopes from per-loop cache scopes.

- 2026-12-26:
  - `ml/zoo/transformer`:
    - Added KV-shared layer token pruning (`canPruneSharedLayers`, `extractLastToken3D`, `buildUncachedAttention`) in `transformer.go`: when `OnlyLastTokenLogits` is enabled on any model with `NumKVSharedLayers > 0` (e.g. Gemma 4 E2B / E4B) and no `CaptureHiddenLayers` targets a shared layer, non-output prompt tokens are pruned down to the final valid token right before `firstSharedLayer = NumLayers - NumKVSharedLayers`, updating `positionNode`, `perLayerInputs`, and resetting `forwardPassCache` for the length-1 shared layers. This eliminates 69.1% of prefill FLOPs on Gemma 4 E2B (41.7% on E4B) across all backends with mathematically identical logits.
    - Fixed `buildCachedAttention` fallback to `KVCache.BuildAttentionMask` on KV-shared layers to look up `sourceLayerScopePath` instead of the shared layer's own scope. Added `TestKVSharedLayerPruning` covering static/dynamic shapes, batched/SeqLen, cached prefill/suffix/decode, larger local caches, and `CaptureHiddenLayers`.

- 2026-12-25:
  - `ml/zoo/transformer/generate`, `ml/zoo/transformer/generate/draft`, `ml/zoo/transformer/dflash`:
    - Added optional `draft.KVCacheDrafter` interface (`KVCacheConfig`, `ContextLen`, `IsSliceable`, `CompactSeqLen`, `TargetSeqLen`, `ExtractKVCache`, `RestoreKVCache`) and implemented it on `*dflash.Drafter` (including sliding-window wrap sliceability bounds `contextLen <= SlidingWindow` and constant `SlidingWindow + 2*BlockSize` padding).
    - Added `DecodeOptions.InitialDraftKVCache`, `InitialDraftPosition`, and `OnFinalDraftKVCache` in `generate.Generator.Generate` for zero-copy extraction and prefix restoration of speculative drafter KV caches (resetting the drafter automatically if multi-chunk prefill drops intermediate hidden states). Added unit tests in `dflash_test.go` and `draft_decode_test.go`.
  - `core/graph`:
    - Added `Eye`, `DynamicEye`, `EyeLike`, and `EyeOptions` in `core/graph/ops_util.go` for constructing 2D (and batched via `EyeLike`) rectangular or square identity/diagonal matrices with optional `DiagonalOffset` (and optional `DType` override in `EyeLike`), supporting both static and dynamic shapes, and refactored `Diagonal` to delegate to `Eye`. Added unit tests in `core/graph/ops_util_test.go`.
  - `ml/layers/attention/kvcache`, `ml/zoo/transformer`, `ml/zoo/transformer/generate`:
    - Added `KVCache.updateRingBufferGather` (single exact `GatherAxis` update for sink-free sliding-window ring buffers across any `position >= 0` and static/dynamic `S >= 1`, eliminating per-token `DynamicUpdateSlice` loops), `ConvertToCacheLayout`, and `BuildConcatAttentionMask`.
    - Fixed sliding-window ring-buffer corruption during multi-token prefill when `promptLen > slidingWindow` (and KV-shared layers such as Gemma 4 layers `15..34`): `buildCachedAttention` now attends on unwrapped `keyProjected/valueProjected` at `position == 0` (sharing the `[B, S, S]` causal+sliding mask in `forwardPassCache` and folding `options.SeqLen`) or on `Concatenate([prevK, nextK])` at `position > 0` before updating the ring buffer, populates `sharedKVs` when `cache != nil`, and lifts `localCap` prefill chunking/dynamic-shape restrictions when `SinkPositions == 0`.
    - Added `transformer.Model.WithTieWordEmbeddings(bool)` so `LogitsFromEmbeddings` reuses `/token_embed/embeddings` directly (`DenseLayoutOutputsInput`) when `/output/dense/weights` is absent, avoiding duplicating and transposing the vocabulary table in VRAM. Added unit tests in `kvcache_test.go` and `transformer_test.go`.

- 2026-12-24:
  - `ml/layers/attention/kvcache`:
    - Extended `KVCache.Update` to support dynamic-sequence contiguous writes at non-zero runtime scalar positions when `SinkPositions == 0` (using `position` for global layers and `ModScalar(position, cacheSeqLen)` for local sliding-window layers), enabling chunked prefill and prefix KV-cache resumption with a single dynamic prefill graph.
    - Added KV-cache snapshot utilities: `HasLinearLayers`, `IsSliceable`, `LocalCacheCap`, `ByteSize`, `CloneTensors`, `CompactTensors`, and `SliceTensors`, with unit tests in `kvcache_snapshot_test.go`.
    - Added `OnDeviceOps` (`ondevice.go`, `ondevice_test.go`): compiled dynamic-shape GoMLX graph operations (`Compact`, `Slice`, `Clone`, `PrepareForInference`, `SliceAndPadForInference`) using `DynamicPad` and non-aliasing `Add(x, 0)` to compact, slice, clone, and pad KV caches entirely on-device without GPU↔host transfers.
  - `ml/zoo/transformer/generate`, `ml/zoo/transformer/generate/sample`:
    - Added host-side logit sampling (`sample.HostOptions`, `sample.SampleLogits` supporting greedy, temperature, top-k, top-p, min-p, repeat penalty, and deterministic seeding without graph recompilation) with tests in `sample/host_test.go`.
    - Added `DecodeOptions`, `DecodeResult`, `Generator.Generate` (per-request sampling overrides, context cancellation, prefix KV-cache reuse via `InitialKVCache`/`InitialPosition`, chunked prefill via `PrefillChunkSize`, `OnKVCacheCheckpoint` excluded from `PrefillDuration`/`DecodeDuration`, zero-copy `OnFinalKVCache` ownership transfer, and `Const(0)` FlashAttention + on-device greedy `ArgMax` prefill fast path for both standard and speculative draft decoding), and `Generator.Finalize`, with unit tests in `options_test.go`.

- 2026-12-23:
  - `ml/model`:
    - Added `Store.WithKeepUnusedOnDonate(bool)` so multi-`Exec` inference workflows sharing a donated `Store` across disjoint sub-models (e.g., target transformer + DFlash speculative draft model) can donate weights into shared pre-packed backend constants without deleting variables owned by another `Exec`.
  - `ml/layers/attention`, `ml/layers/attention/kvcache`, `ml/zoo/transformer`, `ml/zoo/transformer/dflash`:
    - Added mixed-precision KV cache support (`kvcache.KVCache.DType` / `WithDType` / `EffectiveDType`, `transformer.Model.WithKVCacheDType`, `dflash.Model.WithKVCacheDType`): `KVCache.InitializeTensors` allocates attention K/V buffers in the configured dtype (e.g., `Float16`/`BFloat16`), `KVCache.Update` and `dflash.Model.forwardAttention` cast incoming K/V projections on write, and `attention.MultiHeadAttention` casts `query` (and float masks/biases) into the KV cache dtype so fused SDPA runs natively in half precision before casting attention output back to the model's activation dtype.
    - Optimized DFlash2 graph construction in `ml/zoo/transformer/dflash`:
      - `selectCandidateBlock` (`selector.go`): hoisted all `Float32` casts and pre-multiplied `weightedSucc = succEmbeds * projHidden` once in parallel outside the sequential per-position loop, and added a `batchSize == 1` fast path squeezing batch dim 0 once to slice contiguously along axis 0 and gather 1D candidates without `batchIdx`/`Concatenate`.
      - `groupedDynamicConvPrepare`/`applyGroupedDynamicCausalConv` (`conv.go`): eliminated the materialized 5D `[B, S, taps, G, C]` effective kernel and intermediate 5D `dyn` reshape/slice ops by operating directly on `[B, S, G, C]` with implicit per-tap broadcasting (`Add(baseK, dynK) * xK + acc`) and slicing tap coefficients directly from `dynFlat`.
  - `ml/zoo/transformer`, `ml/zoo/transformer/generate`, `ml/zoo/transformer/generate/draft`, `ml/zoo/transformer/dflash`:
    - Added intermediate hidden-state capture (`CallOptions.CaptureHiddenLayers`, `Model.ForwardWithHiddenStates`, `MakeKVCacheHiddenModelFn`) to `ml/zoo/transformer` so target models can emit concatenated pre-`FinalNormalization` layer features alongside KV-cached logits.
    - Added model-agnostic speculative (draft) decoding package `ml/zoo/transformer/generate/draft` defining the `Drafter` interface, `VerifyGreedy`, `VerifyGreedyPreds` (for on-device `ArgMax`), lossless `VerifyStochastic` (both Leviathan et al. with `draftProbs` and exact point-mass rejection sampling when `draftProbs == nil`), teacher-forced verification (`VerifyTeacherForced`, `VerifyTeacherForcedPreds`, checking speculative proposals directly against teacher tokens while recording exact target-model predictions and agreement counts), and `Stats` telemetry (`AcceptedPerPos`, `TeacherTokensMatched`, `TeacherTokensTotal`, `TeacherMatchRate()`), wired into `generate.Generator` via `KVCacheHiddenModelFn`, `WithDrafter`, `WithDraftSeed`, `LastDraftStats`, and side-input teacher forcing (`WithTeacherTokens`, `LastTeacherPredictions`, `LastTeacherStats` for both speculative draft and standard KV-cache decoding, including sliding-window ring-buffer rollback on partial rejections).
    - Added `ml/zoo/transformer/dflash` implementing DFlash and DFlash2 block-diffusion draft models (`Model`, target hidden-state `fc` + `hidden_norm` fusion and persistent target-context KV injection with dynamic-shape contiguous and wrapping `ScatterUpdate` ring-buffer updates plus sliding-window tail trimming for prompts longer than `SlidingWindow`, reserved tail slots written in-place via `DynamicUpdateSlice` instead of per-step full-cache `Concatenate` copies, `draft.FixedContextHiddenDrafter` allowing unsliced `[1, BlockSize, D]` verify hidden states to stay on-device with trailing uncommitted slots masked out via a unified ring-buffer mask, DFlash2 `GroupedDynamicCausalConv` around attention/MLP, DFlash2 low-rank `CandidateSelector`, optional shared target embeddings/LM head, and stateful `dflash.Drafter` adapter).

- 2026-12-22:
  - `ml/nn`, `ml/model`, `ml/zoo/transformer`:
    - Added `compute.QuantFP4` (FP4 E2M1 / NVFP4) support to decomposed `nn.QuantizedDense` and `nn.QuantizedGather` (including low-nibble masking for `Uint8` inputs in decomposed `nn.QuantizedGather`), updated `model.Quantization` docstrings, and added unit tests covering fused vs. decomposed forward, gather, and VJP paths.
    - Added `ArchitectureMuseGlimmer` to `ml/zoo/transformer` supporting Meta's Muse Glimmer architecture: scaleless embedding RMSNorm (`WithEmbedNormScaleless`), distinct post-norm epsilon (`WithPostNormEpsilon`), weightless or scaled QK-norm (`WithQKNormScaleless`), separate per-head sigmoid attention output gate projection (`self_attn/MultiHeadAttention/gate`), iRoPE (per-layer sliding RoPE / global NoPE), configurable final norm offset (`WithFinalNormOffset`), and final logit pre-scaling (`WithFinalLogitScale`) before `FinalLogitSoftCap`, with unit tests in `transformer_test.go`.

- 2026-12-17:
  - `ml/nn`:
    - Added `WeightQuantization.PackedDType` (`Int2`/`Uint2`/`Int4`/`Uint4` packed in `Uint8`) unpacking support in `quantizedDenseDecomposedWeightOnly` and `quantizedDenseDecomposedPreQuantizedLinear` (`quantized_dense.go`, `unpackPackedUint8Matrix`) so `nn.QuantizedDense` falls back cleanly on backends that do not implement `PackedDType`. Added `TestQuantizedDense_PackedDType_FusedVsDecomposed` in `quantized_dense_test.go`.

- 2026-12-16:
  - `ml/nn`:
    - Updated `quantizedDenseDecomposedPreQuantizedLinear` (`quantized_dense.go`) so integer zero points (`Int8`/`Uint8`/etc.) convert directly to `Int32` instead of casting through `Float32` and emitting a 10-op `roundToEvenNode` subgraph. Verified in `TestQuantizedDense_PreQuantizedLinear_And_OutputQuantization`.
  - `ml/layers/activation`:
    - Fixed `HardSigmoidWith` and `LeakyReluWith` default-parameter dispatch (`activation.go`) to use a float32-safe tolerance (`1e-6`) when comparing against the ONNX/fused defaults (`alpha=0.2, beta=0.5` and `alpha=0.3`), so `float64(float32(0.2))` / `float64(float32(0.3))` attributes parsed from ONNX models dispatch to `FusedActivation` instead of decomposing.
    - Updated `hardSigmoidDecomposed` (`activation.go`) to use `graph.Clamp(ScalarZero, ..., ScalarOne)` instead of `Min(Max(...))` so backends with native `Clamp`/`Clip` kernels emit a single op for non-default `HardSigmoid` parameters (e.g. `alpha=1/6, beta=0.5`). Added `TestFloat32DefaultParamDispatch` in `activation_test.go`.
  - `core/graph`, `core/autodiff`:
    - Added `GatherAxis(params, indices *Node, axis int, indicesAreSorted ...bool) *Node` in `core/graph/ops_sparse.go` to gather slices along an arbitrary single axis (replacing that axis with `indices`'s shape, matching `np.take` / `tf.gather(axis=...)` / ONNX `Gather(axis=...)`) without transposing `params`, and generalized `gatherVJP` in `core/autodiff/rev_autodiff.go` so arbitrary `BackendGather` configurations (including `GatherAxis` and dynamic shapes) have reverse-mode autodiff. Added `TestGatherAxis` forward and gradient tests in `ops_sparse_test.go`.
  - `core/graph`:
    - Added `ConvTranspose(x, kernel *Node) *ConvolutionBuilder` (and `ConvolutionBuilder.OutputPadding` / `OutputPaddingPerAxis`) in `ops_convolve.go` as a PyTorch/ONNX-style transposed convolution alias for `Convolve` / `ConvGeneral` with `inputDilations = strides`, spatial kernel reversal, channel-axis adaptation (including grouped convolutions and both `ChannelsLast` and `ChannelsFirst` layouts), and transposed-conv padding conversion. Added forward, grouped, adjoint-identity, and autodiff gradient tests in `ops_convolve_test.go`.

## v0.28.51 - 2026-12-15

## v0.28.50 - 2026-12-14

## Unreleased

- 2026-12-14:
  - `internal/graphimpl`, `internal/graphbridge`, `internal/cmd/graph_generator`, `core/graph`, `core/autodiff`, `ml/model`, `ml/layers`, `ml/train`, `ml/zoo/transformer`:
    - Implemented experimental opt-in build-time profiling annotations (`OpContext`, `graph.SetDefaultAnnotations`, `GOMLX_ANNOTATIONS=1`, `Graph.WithAnnotations`, `Exec.WithAnnotations`, `model.Exec.WithAnnotations`, `Graph.PushAnnotationScope`, `model.Scope.PushProfileScope`), automatically capturing Go source `file:line` on every backend op and hierarchical scopes across `train.Trainer`, `autodiff.Gradient` (`vjp/<forward_scope>`), `ml/layers`, and `ml/zoo/transformer`.
  - `ui/commandline`, `examples/{adult,mnist,FlowMatching}/demo`:
    - Added standard CLI profiling flags (`commandline.CreateProfileFlags()`: `-profile`, `-profile_output`, `-profile_format`, `-profile_view`, `-profile_warmup`, `-profile_steps`, `-profile_serve`) supporting Type A deterministic single-step op/timeline profiling (auto-forcing `train_steps = global_step + warmup + steps`) and Type B Go 100 Hz CPU sampling with GoMLX stack rewriting, plus zero-dependency `https://ui.perfetto.dev/` trace link & optional local CORS server (`-profile_serve`).
    - Wired standard profiling flags into `examples/adult/demo`, `examples/mnist/demo`, and `examples/FlowMatching/demo`, and documented profiling in `.agents/skills/golang-gomlx/references/profiling.md`.

## v0.28.49 - 2026-12-13

## v0.28.48 - 2026-12-08

## v0.28.47 - 2026-12-07

## v0.28.46 - 2026-12-06

## v0.28.45 - 2026-12-05

## Unreleased

- 2026-12-06:
  - `ml/nn`, `ml/layers/attention`:
    - Enabled `QuerySeqLen`/`KVSeqLen` support for `LayoutBHSD` (in addition to `LayoutBSHD`) in `nn.FusedScaledDotProductAttention` (`sdpa.go`) and `attention.Core` (`attention.go`, `masks.go`, `multiheadattention.go`), making `sdpaSeqLenPaddingMask`/`buildSeqLenPaddingMask` layout-aware via `layout.SeqAxis()` and adding `BHSDSeqLens` / `TestCoreSeqLensWithBHSD` coverage.
  - `core/autodiff`, `internal/graphimpl`, `internal/graphbridge`:
    - Added reverse-mode automatic differentiation (VJP) support for `Call` (`Function.Call`) and `If` (`graph.If`) operations (`core/autodiff/vjp_controlflow.go`, `core/autodiff/rev_autodiff.go`), including multi-output functions/branches, unused/non-differentiable outputs and inputs, `StopGradient`, nested `Call`/`If`, higher-order gradients, activation checkpointing, and dynamic shapes.
    - For `Call`, `autodiff` generates and caches a top-level VJP function `vjpOfF(x..., activeYVJPs...) -> activeXVJPs...` (reused across repeated call sites with matching active masks) that rematerializes `f`'s body inside `vjpOfF`.
    - For `If`, `autodiff` emits a backward `If(pred, trueVJPBranch, falseVJPBranch)` that rematerializes and differentiates only the branch selected at runtime for all useful captured outer-scope inputs.
    - Tracked function/closure body nodes, output nodes, and captured outer-scope nodes on `graphimpl.FunctionImpl` (`function.go`, `graph.go`, `ops_base.go`), added `CloneFunctionBody` with cross-scope constant/closure cloning, fixed `NewClosureWithSharding` to create closures on `g.currentFunc` rather than `Main`, and fixed `NodeImpl.scope` tracking for closure ops and `Call`.
    - Added comprehensive `TestCallGradient` and `TestIfGradient` suites in `core/autodiff/vjp_controlflow_test.go`.

- 2026-12-05:
  - `ml/layers/lstm`:
    - Added optional graph `While`-loop execution via `LSTM.UseWhileLoop(bool)` (defaulting to unrolled for static sequence lengths to preserve reverse-mode autodiff, and automatically enabled for dynamically sized sequence axes).
    - Refactored the per-step LSTM cell into a shared helper used by both unrolled and `While` paths, hoisting loop-invariant slices and using contiguous axis-0 `Gather`, preserving input dynamic axis names on `allHiddenStates`, supporting dynamic batch sizes alongside dynamic sequences, and failing immediately with an informative error if `OpTypeWhile` is unsupported by the backend.
  - `ml/layers/activation`, `ml/nn`, `core/autodiff`:
    - Added `TypeSoftplus`, `Softplus(x)`, and `SoftplusWithBeta(x, beta)` in `ml/layers/activation` (`activation.go`, `gen_type_enumer.go`, `activation_test.go`), dispatching to `FusedActivation(compute.ActivationConfig{Type: compute.ActivationSoftplus, Beta: beta})` with automatic decomposed `graph.Softplus` fallback (including graceful `ErrNotImplemented` fallback on backends advertising `OpTypeFusedActivationVJP` that do not yet support a specific `ActivationConfig`).
    - Wired `compute.ActivationSoftplus` in `ml/nn/quantized_dense.go` (`applyBackendActivationConfig`) and added forward and autodiff VJP tests across official backends in `ml/layers/activation/activation_test.go` and `core/autodiff/rev_autodiff_test.go`.
  - `ml/layers/attention/linear`:
    - Switched `RMSNormGated` (`ops.go`) to use `nn.RMSNorm` (`FusedLayerNorm` with `RMSNorm: true`), collapsing 7 decomposed ops per Gated DeltaNet layer while preserving half-precision rounding parity.
    - Switched `Builder` (`builder.go`) to use `activation.Apply(activation.TypeSigmoid, ...)` for `in_proj_b` and `activation.Softplus(...)` for `in_proj_a + dt_bias`, enabling compile-time activation fusion into `in_proj_b` and collapsing 8 decomposed Softplus ops per layer into a single `FusedActivation(ActivationSoftplus)` node.

- 2026-12-04:
  - `ml/layers/attention/linear`, `ml/zoo/transformer`:
    - Fixed right-padded `SeqLen` / `AttentionMask` handling with state caching (`DoneWithState`) in `linear.Builder` (`builder.go`, `ops.go`): zeroed `logDecay`, `beta`, and post-conv `mixedQKV` at padded positions so padded steps leave the recurrent state unchanged, and extracted `newConvState` at `seqLen : seqLen+kernelSize-1` instead of the end of the padded buffer.
    - Updated `transformer.Model.Forward` (`OnlyLastTokenLogits`) and `buildCachedAttention` (`useZeroCopyPrefill`) to honor `CallOptions.SeqLen` when right-padding prompts during KV-cached prefill (e.g., for bucketed prefill on static-shape backends like `xla:cuda`), extracting logits at `seqLen - 1` and passing active lengths to `MultiHeadAttention.WithSeqLens`.
    - Added unit tests `TestBuilderRightPaddingPreservesStates` and `TestQwen35HybridModelPaddedPrefillAndDecodeParity`.

## v0.28.44 - 2026-12-04

## Unreleased

- 2026-12-03:
  - `core/graph`, `internal/graphimpl`, `internal/graphbridge`, `ml/nn`, `ml/layers/attention/linear`:
    - Added `NodeTypeFusedLinearAttention` / `BackendFusedLinearAttention` (`internal/cmd/graph_generator`, `internal/graphimpl/fused_ops.go`, `internal/graphbridge/bridge.go`) supporting `compute.FusedLinearAttentionConfig` (optional `LogDecay`, `Beta`, `InitialState`, `ReturnFinalState`, `QuantizedMatmuls`, GVA interleaved/tiled, and dynamic shapes).
    - Added stateless `nn.LinearAttention(query, key, value, axesLayout, configs ...*nn.LinearAttentionConfig)` (`ml/nn/linear_attention.go`, `ml/nn/linear_attention_test.go`) supporting both `BSHD` and `BHSD` layouts, dispatching to `graphbridge.FusedLinearAttention` via `FusedOpCallerMulti` when the backend supports `OpTypeFusedLinearAttention` and falling back seamlessly to the decomposed chunkwise parallel scan otherwise.
    - Updated `linear.Core` and `linear.Builder` (`ml/layers/attention/linear/{core,builder}.go`) to delegate to `nn.LinearAttention`, adding `CoreOptions.{SkipFinalState,SkipDecomposedVJP,QuantizedMatmuls}` (populated automatically from `!b.returnState`, `!b.scope.IsTraining(g)`, and `layers.ParamQuantizedMatmul`), while preserving automatic decomposed fallback for training/autodiff and backends without `OpTypeFusedLinearAttention`.
  - `ml/layers/attention/linear`, `ml/zoo/transformer`:
    - Added tiled Grouped Value Attention (GVA) head repetition (`linear.RepeatTileHeads`, `CoreOptions.TiledKVHeads`, `Builder.WithTiledKVHeads`, and `transformer.Model.WithLinearTiledKVHeads`) to match llama.cpp / GGUF Qwen3.5 Gated DeltaNet's `[repeat, numKHeads]` V-head layout without dequantizing compressed weights.
    - Updated `linear.Builder` to reuse preloaded float SSM parameters (`A_log`, `dt_bias`, `conv1d_weight`, `norm/weight`) across float dtypes (e.g., `Float32` parameters in `Float16`/`BFloat16` GGUF checkpoints).
    - Optimized `linear.Core` and `linear.Builder` for short static sequences and zero initial states: automatically shrinks default `ChunkSize` to the smallest power of 2 >= `seqLen` (avoiding `O(C^2)` padding overhead), skips materializing/multiplying the zero initial recurrent state on the first unrolled chunk (allowing dead-code elimination of unused `finalState` and avoiding large-batch VRAM OOMs), and automatically unrolls static sequences requiring at most `DefaultMaxUnrollChunks` (4) chunks in `linear.Builder` when `WithUnrollChunks` is not explicitly set (eliminating `While` axis-0 transposes and enabling full CUDA Graph capture; ~9–13% speedup on Qwen3.5-4B across both `cuda` and `xla:cuda`).

## v0.28.43 - 2026-12-01

- 2026-12-01:
  - `core/graph`, `core/autodiff`, `ml/nn`, `ml/layers/attention/pos`:
    - Added `NodeTypeFusedRoPE` / `BackendFusedRoPE` (`internal/cmd/graph_generator`, `internal/graphimpl`, `internal/graphbridge`) and reverse-mode autodiff VJP (`fusedRoPEVJP` in `core/autodiff`, computing `dx` via a single inverse `FusedRoPE` kernel and `dCos`/`dSin` via broadcast reduction).
    - Added stateless `nn.RoPE(x, cos, sin, nn.RoPEConfig)` (`ml/nn/rope.go`) using `graphbridge.FusedOpCaller` with automatic decomposed fallback, and wired `pos.RoPE` (`EncodeQK` sharing `cos`/`sin` tables across Q/K and handling `DimStart` ranges without slicing/concatenating) and `pos.RoPEWithCosSin` (`ml/layers/attention/pos/rope.go`) to use `nn.RoPE` (passing `Float32` `cos`/`sin` tables directly for `Float16`/`BFloat16` inputs).
    - Added forward + VJP gradient tests across official backends in `ml/nn/rope_test.go`.
  - `core/graph`, `core/autodiff`, `ml/nn`, `ml/layers/norm`:
    - Updated `FusedLayerNorm` and `FusedLayerNormVJP` across `internal/cmd/graph_generator`, `internal/graphimpl`, `internal/graphbridge`, `core/autodiff`, and `ml/nn` to use `compute.FusedLayerNormConfig`.
    - Added `nn.RMSNorm` and wired `norm.RMSNorm` (`ml/layers/norm/rmsnorm.go`) to invoke `FusedLayerNorm` with `RMSNorm: true` (via `FusedOpCaller` with automatic decomposed fallback for backends that do not yet implement RMSNorm).
    - Updated `compute`, `compute-cuda`, `compute-onnx`, `go-xla`, and `go-darwinml` dependencies.

## v0.28.42 - 2026-11-30

- 2026-11-30:
  - `backends/default`:
    - Linked the experimental Pure-Go (`CGO_ENABLED=0`) direct CUDA backend (`github.com/gomlx/compute-cuda`, registered as `"cuda"`) by default on Linux (`amd64`/`arm64`) and Windows (`amd64`), with `-tags=nocuda` to exclude it at build time.
    - Updated `README.md`, `.agents/AGENTS.md`, and `.agents/skills/golang-gomlx/references/backends.md` to document `"cuda"`.
  - `ml/zoo/transformer/generate`:
    - Normalized integer prompt inputs (`[]int`, `[][]int`, `[]int64`, non-`Int32` integer `*tensors.Tensor`, etc.) to `dtypes.Int32` in `Generator.Decode` and `Generator.GenerateStreaming` (`normalizePromptTensor`), preventing `Concatenate`/`DynamicUpdateSlice` `Int64` vs `Int32` dtype mismatch panics on dynamic-shape backends (`go`), bucket-boundary prompts, KV-cache early-EOS, and beam search.
  - `ml/layers/lstm`:
    - Fixed LSTM peephole connections (`lstm.go`) to multiply input (`p_i`) and forget (`p_f`) peephole weights by the previous cell state (`c_{t-1}`) and output (`p_o`) peephole weights by the newly computed cell state (`c_t`), instead of adding the peephole weights as constant gate offsets (#504).

## v0.28.41 - 2026-11-29

- 2026-11-25:
  - `ml/layers/attention/linear`:
    - Added new reusable linear-attention / SSM / DeltaNet package with a two-tier API: stateless `linear.Core(query, key, value, CoreOptions)` and fluent stateful `linear.Builder` (`New`, `GatedDeltaNet`, `DeltaNet`, `GLA`, `Simple`), plus shared building blocks (`CausalDepthwiseConv1D`, `RMSNormGated`, `L2NormLastAxis`, `RepeatInterleaveHeads`) and comprehensive package documentation (`doc.go`).
    - Supports all 6 combinations of decay (`DecayNone`, `DecayScalar`, `DecayChannelWise`) and update rule (associative write vs. surgical delta rule via exact power-of-2 block-recursive WY/UT triangular matrix inversion), Grouped Value Attention (GVA), static and dynamic sequence lengths, incremental prefill+decode state caching (`DoneWithState`), and automatic static-chunk unrolling during training for reverse-mode autodiff (`core/autodiff.Gradient`).
    - Added comprehensive tests (`core_test.go`, `linear_test.go`) covering triangular inversion (`C=2..64`), float64 token-by-token parity across all 6 modes (static `While`, static unrolled, dynamic `While`), prefill+decode state parity across presets, padding mask equivalence, and finite-difference gradient verification.
  - `ml/layers/attention`, `ml/layers/attention/kvcache`, `ml/zoo/transformer`, `ml/zoo/transformer/generate`:
    - Added Qwen3.5 hybrid architecture support (`ArchitectureQwen35`, `attention.LinearLayer`) combining Gated DeltaNet linear attention blocks (delegating to `ml/layers/attention/linear`) with gated full attention layers (`MultiHeadAttentionBuilder.WithOutputGate`), zero-centered RMSNorm (`1.0 + weight`), and partial RoPE.
    - Extended `kvcache.KVCache` with `LinearStateConfig`, `ConvStateSuffix`, `RecurrentStateSuffix`, `GetLinearState`, and `SetLinearState` to carry fixed-size `conv_state` and `recurrent_state` tensors alongside standard attention KV caches (skipped in `PadTensors` and `generate`'s `minCacheCap` checks).
    - Added end-to-end tests in `ml/zoo/transformer/gated_deltanet_test.go` verifying full-sequence vs. incremental prefill+decode parity and `generate.Generator` decoding for Qwen3.5 hybrid models.

## v0.28.40 - 2026/11/24

## v0.28.39 - 2026/11/21

## v0.28.38 - 2026/11/19

- 2026-11-18:
  - `core/graph`, `core/autodiff`, `internal/graphimpl`, `internal/graphbridge`:
    - Reworked `core/graph` to hide low-level engine internals (`Internal*`, `Backend*` ops, `NodeInputs*`, `ParamsMap`, `RunWithMap`, `NodeXlaHandle`, `CloneWithInputs`, `AttachState`/`State`, `Executable`, `MinConstValueSizeToKeep`) from the public `core/graph` API while adding `Graph.GetParam(name string) *Node`.
    - Extracted the underlying engine types (`GraphImpl`, `NodeImpl`, `FunctionImpl`, `ExecImpl`), `gen_compute_ops.go`, and `fused_ops.go` into `internal/graphimpl`, updated `internal/cmd/graph_generator` to generate `gen_public_ops.go` in `core/graph` (`-public`) alongside `gen_compute_ops.go` in `internal/graphimpl`, and added `internal/graphbridge` for typed internal conversions and fused/internal ops used by `ml/*` and `core/autodiff`.
    - Extracted reverse-mode automatic differentiation (`Gradient`, `VJPRegistration`, `SingleOutputVJP`, all operation VJPs, and checkpoint rematerialization) into `github.com/gomlx/gomlx/core/autodiff`; updated `ml/model` (`Scope.BuildTrainableVariablesGradientsGraph`), `ml/train` (blank import), examples, and tests accordingly, while keeping a temporary deprecated `graph.Gradient` stop-gap wired via `graphimpl.GradientHook`.
  - `ml/nn`, `ml/layers/attention`:
    - Added stateless `nn.FusedScaledDotProductAttention` (`FusedSDPAConfig`) in `ml/nn/sdpa.go`, delegating fused-eligible attention in `ml/layers/attention` and external callers (such as `onnx-gomlx`) through it.

## v0.28.37 - 2026/11/17

- 2026-11-17:
  - `core/graph`, `ml/model`:
    - Redesigned `RNGBitGenerator` and `Random*` APIs for portable `compute.RNGAlgorithm` support (`core/graph/{ops_random,ops_random_fallback,rng_seed_*}.go`, `internal/cmd/graph_generator`):
      - Exported `RNGAlgorithm` aliases (`RNGDefault`, `RNGPhilox`, `RNGThreeFry`, `RNGSplitMix64`, `RNGPCG`, `RNGChaCha8`), `RNGStateForBackend`, and `RNGStateFromSeedForBackend`.
      - Updated `core/graph` RNG functions (`RNGState`, `RNGStateFromSeed`, `RNGStateForBackend`, `RNGStateFromSeedForBackend`, `RNGStateForGraph`, `RNGStateFromSeedForGraph`, `RNGBitGenerator`, `RNGStateSplit`, `RandomUniform`, `RandomNormal`, `RandomIntN`) to take a required `algo RNGAlgorithm` parameter (placed before `seed`/`rngState`); `RNGState`/`RNGStateFromSeed` reject `RNGDefault` with an error, while backend/graph helpers accept `RNGDefault`.
      - Added automatic pure-graph decomposed fallbacks (`ops_random_fallback.go`) for counter-based algorithms (`RNGPhilox`, `RNGThreeFry`, `RNGSplitMix64`, `RNGChaCha8`) whenever a backend returns `compute.ErrNotImplemented`.
      - Updated `RandomUniform` to use exact IEEE-754 significand-width bit shifts (`>> 11` for `Float64`, `>> 8` for `Float32`) instead of `Abs`/`MinScalar` workarounds.
    - Updated `ml/model.Store` (`ml/model/{random,store}.go`) to maintain per-algorithm internal state variables (`#rngState_<algo>` or `#rngState_default_<backend>`), configured via `ParamRNGAlgorithm` / `SetRNGAlgorithm` / `WithRNGAlgorithm`, with lazy seeding before any backend exists and automatic `.ToLocal()` migration when switching backends on a shared algorithm.
  - `go.mod`:
    - Updated `github.com/gomlx/compute`, `github.com/gomlx/go-xla`, `github.com/gomlx/compute-onnx`, and `github.com/gomlx/go-darwinml` to the latest `main` commits with `compute.RNGAlgorithm` support.
  - `core/graph`:
    - Fixed `genericScatter` (`ops_sparse.go`) shape compatibility checks for `ScatterSum`/`ScatterMax`/`ScatterMin`/`ScatterUpdate` with dynamic shapes: allow `shapes.DynamicDim` dimensions to match static or compatible dynamic dimensions (`shapes.AxisNamesCompatible`) on both `updates`/`indices` prefix axes and `operand`/`updates` slice axes, and validate that the last dimension of `indices` (`indexedRank`) is static; added dynamic scatter tests (`dynamic_shapes_test.go`).
  - `core/graph`, `ml/model`, `ml/nn`, `ml/layers`:
    - Added `Quantization.PackedDType` (`core/graph/fused_ops.go`, `ml/model/variable.go`, `ml/nn/quantized_dense.go`) and explicit `compute.QuantNone` scheme support (`core/graph/fused_ops.go`, `ml/nn/quantized_gather.go`) so packed `Uint8` tables with sub-byte semantics (`Int2`, `Uint2`, `Int4`, `Uint4`) work across all backends in `nn.QuantizedGather` (gathering packed `Uint8` rows before unpacking in the decomposed path) for `QuantNone`, `QuantLinear`, and `QuantNF4`.
    - Updated `layers.Embedding` (`ml/layers/layers.go`) to store newly created sub-byte embedding tables packed in `Uint8` with `&model.Quantization{Scheme: compute.QuantNone, PackedDType: dtype}` when the backend lacks native sub-byte dtype support.
  - `go.mod`:
    - Updated `github.com/gomlx/compute`, `github.com/gomlx/go-xla`, `github.com/gomlx/compute-onnx`, and `github.com/gomlx/go-darwinml` to the latest `main` commits with `FusedOps.QuantizedGather`.
  - `core/graph`, `ml/nn`, `ml/ggml`, `ml/layers`:
    - Renamed `BackendQuantizedEmbeddingLookup` / `NodeTypeQuantizedEmbeddingLookup` (`core/graph/fused_ops.go`, `internal/cmd/graph_generator`) to `BackendQuantizedGather` / `NodeTypeQuantizedGather`, allowing `tq == nil` and tracking `Scale`/`ZeroPoint` graph node dependencies via `appendNodes`/`cloneFromInputs`.
    - Renamed `ggml.EmbeddingLookupDecomposed` (`ml/ggml/gather.go`) to `ggml.GatherDecomposed`.
    - Documented on `graph.Gather` (`core/graph/ops_sparse.go`) and `graph.Slice` (`core/graph/ops.go`) that packed sub-byte dtypes are not supported directly (use `nn.QuantizedGather` or `Bitcast` to `Uint8` / `ConvertDType` first).
    - Extended `nn.QuantizedGather` (`ml/nn/quantized_gather.go`) to support `quant == nil` (sub-byte / 8-bit lossless row gather unpacking to `Int8` / `Uint8`), `QuantLinear` (`Int2`, `Uint2`, `Int4`, `Uint4`, `Int8`, `Uint8` with optional `ZeroPoint`, `Float32`/`Float16`/`BFloat16` scales, and dynamic `indices`), and `QuantNF4`, with decomposed fallbacks that bitcast byte-aligned sub-byte tables to `Uint8` before `Gather` so only gathered rows are unpacked.
    - Updated `layers.Embedding` (`ml/layers/layers.go`) to dispatch sub-byte embedding variables (without quantization metadata) to `nn.QuantizedGather`, producing `Int8`/`Uint8` output (converting further only when a non-sub-byte `dtype` is requested).

- 2026-11-16:
  - `core/graph`:
    - Updated `ExpandAndBroadcast` (`ops.go`), `BroadcastToShape` / `DynamicBroadcastToShape` (`ops.go`, `ops_dynamic.go`), and `internal/cmd/graph_generator` (excluding `ConstantFromBuffer`) to align with `compute`'s `1 -> 0` broadcasting, strict compile-time binary broadcasting rules, and `DynamicBroadcastInDim` static narrowing + runtime `1`-or-match broadcasting.
    - Fixed `dynamicBroadcastInDimVJP` (`rev_autodiff.go`) when a dynamic operand axis maps to a static or differently named dynamic output axis (handling both runtime `1` reduction and runtime match pass-through via `If` or closure-free `ScatterSum` fallback, including `1 -> 0` empty broadcasts).

## v0.28.36 - 2026/11/15

- 2026-11-15:
  - `ml/layers/norm`:
    - Added `WithDType(dtypes.DType)` and `WithNormalizationDType(dtypes.DType)` to `LayerNormBuilder` (`layernorm.go`) and `RMSNormBuilder` (`rmsnorm.go`), along with `ParamRMSNormNormalizationDType` (`"rms_norm_dtype"`). By default variables require the input's dtype (panicking on mismatch), while setting `WithDType(d)` explicitly enforces variables of dtype `d` (e.g., `Float32` parameters in `Float16`/`BFloat16` models) and casts them to `normalizationDType` inside the graph.
    - Updated `RMSNorm` to default `normalizationDType` to `Float32` for `Float16` and `BFloat16` operands (preventing `Float16` overflow in `Square` and precision loss in reductions/scaling) and convert the final normalized output back to the operand's dtype.
  - `ml/zoo/transformer`:
    - Added `Model.NormDType` / `Model.WithNormDType(dtypes.DType)` and `ParamNormDType` (`"transformer_norm_dtype"`) (`transformer.go`). Normalization parameters (`LayerNorm` and `RMSNorm`) continue to require `m.DType` by default (catching unexpected store dtype mismatches), unless `WithNormDType` explicitly requests another dtype (e.g., `Float32`).
  - `ml/layers`:
    - Documented on `NewDense` and `Embedding` (`layers.go`) why preloaded floating-point variables with differing dtypes are currently auto-converted (compatibility with existing checkpoints/GGUFs containing heterogeneous dtypes).

## v0.28.35 - 2026/11/14

- 2026-11-14:
  - `core/graph`, `core/tensors`, `ml/model`:
    - Made `ConstTensor` (`core/graph/ops.go`) cache constant nodes per `Function` automatically using `weak.Pointer[tensors.Tensor]` + `runtime.AddCleanup` and a monotonic `Tensor.Version()` counter (`core/tensors/tensor.go`, bumped on `MutableFlatData`, `CopyFrom`, and `FinalizeAll`), so tensors are still garbage collected and mutations/finalization automatically invalidate stale cache entries; deprecated `ConstCachedTensor` as a forwarding alias to `ConstTensor` and updated internal GoMLX call sites.
    - Added `graph.ConstDonatedTensor(g *Graph, t *tensors.Tensor) *Node` for user-facing zero-copy tensor donation into a constant node (finalizing/invalidating `t`), and `graph.InternalConstBuffer(g *Graph, buf compute.Buffer, donate bool) *Node` (`core/graph/ops.go`) wrapping `compute.Function.ConstantFromBuffer` with an automatic `ToFlatData` + `Constant` fallback for backends returning `compute.ErrNotImplemented`, and renamed `SharedConstant` / `FinalizeConstantValue` to `InternalSharedConstant` / `InternalFinalizeConstantValue` (removing `(*Node).BackendValue()` in favor of `InternalBackendOutputs`).
    - Updated `model.Variable.paramNode` (`ml/model/variable.go`) to donate/share existing variable device buffers via `DonateBuffer` / `Buffer` + `graph.InternalConstBuffer` (avoiding redundant host copies, preserving 64-byte alignment on `"go"`, and avoiding redundant `.local` host allocation on device backends when `DonateStore()` is enabled).
  - `core/graph`:
    - Replaced `shapes.AnonymousAxis` (`"?"`) in `DimensionSpec` (`DynamicDim`, `InferredDim`, `DynamicReshape`, `DynamicBroadcastInDim`, `DynamicIota`) with `#`-prefixed generated axis names (`#dim_g<id>_n<id>` / `shapes.UniqueAxisName`), and removed manual anonymous-axis renaming workarounds in `ScatterUpdate` and `TopK`/`BottomK` VJPs (`ops_dynamic.go`, `ops_sparse.go`, `ops_order.go`).
    - Added `NonZero` (`NonZeroConfig`) for extracting indices of non-zero elements on backends supporting dynamic shapes (`"go"`, `"onnx"`), with `zeroVJP` registered for reverse-mode autodiff.
    - Added `BackendFusedTopK` (`FusedTopKConfig`), updated `TopK` and `BottomK` to dispatch via `InternalFusedOpCallerMulti` (honoring `GOMLX_FUSION` and avoiding eager `SortFunc` closure construction when fused execution succeeds), and implemented reverse-mode autodiff (VJP) for `TopK` and `BottomK` across both fused and decomposed paths.
    - Moved `Scalar` and `ConstCachedTensor` caches from `Graph` onto `Function` so nested closures (`If`, `While`, `SortFunc`) maintain isolated per-function constant caches without leaking nodes across function scopes.
    - Updated `ScatterUpdate` (preserving named dynamic axes while naming anonymous ones), `Convolve` (`PadSame` with strides > 1), `OneHot` (clearing dynamic axis names on unit broadcast dimensions), `vjpForDefaultBroadcast`, and multi-output VJP zero-filling to support dynamic dimensions, added `PoolBuilder.WindowDilations` / `PoolBuilder.WindowDilationPerAxis` (`ops_pool.go`), and fixed `StaticDim(0)` handling in `DimensionSpec` (`IsStatic`, `IsInferred`, `InferredDim`, `NamedInferredDim`) for zero-length static dimensions.

- 2026-11-13:
  - `ml/ggml`, `ml/nn`:
    - Added graph-level decomposed dequantization (`ggml.CanDecompose` and `ggml.Dequantize`) for all remaining GGML K-quant formats (`GGMLQ2_K`, `GGMLQ3_K`, `GGMLQ4_K`, `GGMLQ5_K`, and `GGMLQ6_K`), enabling GGUF K-quant models (`nn.QuantizedDense` and static-shape `nn.QuantizedGather`) to execute out-of-the-box on XLA (CPU/CUDA) and any other backend without native `OpTypeFusedQuantizedDense` support.

- 2026-11-12:
  - `ml/model`, `ml/layers`, `ml/layers/fnn`, `ml/layers/attention/pos`, `ml/zoo/transformer`, `ml/nn`, `ml/ggml`:
    - Added `model.Quantization` metadata (`Variable.WithQuantization`, `Variable.Quantization`, preserved across `CloneToStore`) to represent pre-quantized model variables (`QuantLinear`, `QuantNF4`, `QuantGGML`).
    - Added `layers.NewDense` (`*layers.DenseBuilder` with `WithBias`, `WithLayout`, `WithActivation`, `WithRegularizer`, `WithQuantizedMatmul`, `CurrentScope`, `Done`) and `layers.ParamQuantizedMatmul` (plus renamed `QuantizedDenseConfig.QuantizedMatmul` to singular), unifying `layers.Dense`, `layers.DenseWithBias`, `layers.DenseWithLayout`, and non-ensemble `fnn.New` projections. Pre-quantized variables dispatch directly to `nn.QuantizedDense` (and `nn.QuantizedGather` in `layers.Embedding`), and preloaded float variables whose dtype differs from the layer compute dtype are automatically cast (`layers.NewDense`, `layers.Embedding`, `pos.Learned.PreEncode`, `transformer.Model`).
    - Fixed `nn.QuantizedGather` when dynamic batch/sequence axes are enabled (`-dynamic=true`) by skipping `useDecomposedAlternateVJP` (since gather indices are non-differentiable) and checking `FusionEnv` and `OpTypeQuantizedEmbeddingLookup` backend capabilities.
    - Added `GGMLQ4_1`, `GGMLQ5_0`, and `GGMLQ5_1` support to `ggml.CanDecompose`, `ggml.Dequantize`, and `ggml.ActivationQuantTypeFor`.
  - `core/graph`, `ml/nn`, `ml/ggml`, `ml/layers/peft`:
    - Reworked quantized linear projection (`Quantization`, `QuantizedDenseConfig`, `BackendFusedQuantizedDense`, and `nn.QuantizedDense`) to align with standard `(q - zp) * scale` zero-point subtraction semantics, arbitrary scale/zero-point granularities (per-tensor scalar/`[1]`, 1D `[N]`, 2D `BlockAxis=0` & `1`), `DenseLayoutInputOutputs` (`[K, N]`) and `DenseLayoutOutputsInput` (`[N, K]`), pre-quantized input activations (`XQuantization` for `QuantLinear` exact `Int32` accumulation and `QuantGGML` `Q8_0`/`Q8_K`), and optional `OutputQuantization`.
    - Added `BackendFusedQuantizedDenseVJP` (`NodeTypeFusedQuantizedDenseVJP` and `fusedQuantizedDenseVJP`), enabling memory-efficient backpropagation (`dx` and `dBias`) through frozen quantized weights (such as QLoRA `NF4` or `QuantGGML` K-quants) without materializing dequantized `[K, N]` float weight matrices or building dual forward graphs when supported by the backend.
    - Added `ggml.Quantize`, `ggml.ActivationQuantTypeFor`, and `compute.GGMLQ8_K` support in `ml/ggml` so GGML activations can be quantized once in the graph (`Q8_0` or `Q8_K`) and shared across sibling `nn.QuantizedDense` projections (e.g., Q/K/V or Gate/Up).
    - Updated `peft.NF4` to `QuantizedDenseConfig`.

## v0.28.34, v0.28.33 - 2026/11/11

- 2026-11-11:
  - `ml/model`, `ml/model/checkpoint`:
    - Updated `model.Exec.buildGraphFn` to delete unused variables from a donated `Store` via `Store.DeleteVariable` (cascading to `Loader.DeleteVariable`) while still marking any detached `*Variable` handle as donated, preventing `Store.InitializeVariables` from panicking or re-initializing unused imported variables when new layers are constructed on top of a donated `Store`.
    - Clarified docstrings on `model.Loader.DeleteVariable` and `checkpoint.Handler.DeleteVariable` that deletion only removes the in-memory reference in the loader (not files on disk).
  - `ml/layers/attention`, `ml/layers/attention/pos`, `ml/zoo/transformer`:
    - Added `pos.DynamicSequentialPositions` and updated `attention.Core`, `attention.MultiHeadAttention`, mask builders, and `transformer.Model.PrePositionalEncoder` to support dynamic batch and sequence dimensions (`DynamicIota`, `DynamicReshape`, `DynamicBroadcastInDim`).
    - Fixed `MultiHeadAttention.WithSlidingWindow` when used without KV cache, and folded `WithSeqLens` padding masks into internal sliding-window masks before calling `attention.Core`.

## v0.28.32, v0.28.31, v0.28.30 - 2026/11/10

## v0.28.29 - 2026/11/08

- 2026-11-08:
  - Added `FusedLayerNormVJP` (`BackendFusedLayerNormVJP`, `fusedLayerNormVJP`, and `rsqrtVJP`) in `core/graph` and `ml/nn/layernorm.go`, eliminating dual forward execution of `layerNormDecomposed` and replacing `Div(..., Sqrt(...))` with `Mul(..., Rsqrt(...))`.

## v0.28.28 - 2026/11/06

## v0.28.27 - 2026/11/05

- 2026-11-05:
  - Automatically registered the Apple Silicon MPSGraph (`"mps"`) backend (`github.com/gomlx/go-darwinml/compute/mps`) in `backends/default` on `darwin` (can be excluded with the `nomps` build tag).

## v0.28.26 - 2026/11/04

## v0.28.25, v0.28.24 - 2026/11/02

## v0.28.23 - 2026/11/01

- 2026-11-01:
  - Optimized memory usage for inference by allowing variables to be embedded and shared as backend constants:
    - Added `model.Exec.DonateStore()` to donate a `Store` to an `Exec` for inference: variables used by the computation graph are converted into backend constants (when supported by `Capabilities.SharedConstants`) and their host/device `Tensor` values in the `Store` (as well as unused variables) are immediately finalized to minimize memory usage.
    - Added support for backend `Capabilities.SharedConstants` (`graph.SharedConstant`, `Node.BackendValue`, `graph.FinalizeConstantValue`), allowing cached backend constants (and any derived packed weight caches) in `model.Variable` to be shared and reused across dynamic graph recompilations (e.g., for different input shapes) within the same backend.

## v0.28.22, v0.28.21 - 2026/10/31

- 2026-10-31:
  - Added `CumMax` in `core/graph` (reusing `CumSumOptions` for `Exclusive` and `Reverse`), with `MaxPool`-based fallback (`cumMaxDecomposed`) for backends without native `OpTypeCumMax` support and reverse-mode autodiff support (`cumMaxVJP`).

## v0.28.20 - 2026/10/30

## v0.28.19 - 2026/10/29

## v0.28.18 - 2026/10/25

- 2026-10-23:
  - Added hyperbolic trigonometric functions `Sinh`, `Cosh`, `Atanh`, `Asinh`, and `Acosh` in `core/graph` (complementing `Tanh`), with automatic `Float32` intermediate promotion for half-precision types (`Float16`, `BFloat16`).
  - Made `Sinh`, `Cosh`, `Asinh` and `Acosh` numerically stable: no cancellation in `Sinh` for |x| close to 0 (`Expm1`), no premature overflow of `Sinh`/`Cosh` for large |x| (`exp(|x| - ln 2)`), and `ln(|x|) + ln 2` in `Asinh`/`Acosh` above 1/sqrt(epsilon), where `x²` loses precision or overflows (`Asinh(±Inf)` is now `±Inf` instead of `NaN`). `Acosh` uses `Log1p` for x close to 1.
  - Added the gradient of `Expm1`.

- 2026-10-14:
  - Documented `graph.Graph.Finalize()` lifecycle contract regarding in-flight executions.
  - Implemented safe in-flight call draining on `graph.Exec.Finalize()` and `model.Exec.Finalize()` (fixes #470):
    - Added `finalized atomic.Bool` and `muInFlight sync.RWMutex` to `graph.Exec` and `model.Exec`.
    - Added `graph.ErrExecFinalized` (and `model.ErrExecFinalized`), returned when calls or compilations are attempted on finalized executors.
    - Synchronized `Finalize()` to wait for active executions and compilations to finish before releasing cached graphs, while causing new calls/compilations to fail fast with `ErrExecFinalized`.
    - Added comprehensive unit tests in `core/graph` and `ml/model` for graceful draining, rejection of new calls, and race conditions.

## v0.28.17 - 2026/10/10

## v0.28.16, v0.28.15 - 2026/09/13

## v0.28.14 - 2026/09/12

- 2026-09-12:
  - Updated `QKVProjectionDecomposed` in `ml/layers/attention` to support dynamic shapes using `graph.MatMul` and `SliceAxisSpec` without requiring fixed static batch/sequence dimensions.

## v0.28.13, v0.28.12 - 2026/09/10

## v0.28.11 - 2026/09/08

- 2026-09-08:
  - Improved support for `FusedDense` and added `FusedActivation`, `FusedDenseVJP` and `FusedActivationVJP` to the Go backend.
  - Incorporated major optimizations for the "go" backend.

## v0.28.10 - 2026/09/06

## v0.28.9 - 2026/09/03

## v0.28.8 - 2026/09/01

## v0.28.7 - 2026/08/31

## v0.28.6 - 2026/08/30

## v0.28.5 - 2026/08/29

- 2026-08-28:
  - Added `DimensionSize(x, axis)` in `graph` to retrieve dimension sizes as `*Node` (returning a constant scalar if static, or extracting the dynamic dimension from the backend if dynamic).
  - Added `DimensionSpecFor(x, axis)` and `DimensionSpecsFor(x)` in `graph` for tensor-relative dimension abstraction.
  - Added query methods and accessors to `DimensionSpec`: `IsStatic()`, `IsDynamic()`, `IsInferred()`, `Static()`, `Dynamic()`, `AxisName()`, `WithName()`, `Clone()`, and `String()`.
  - Added `graph.IotaLike` and `graph.ReshapeLike` helpers.
  - Updated RoPE positional encoding (`ml/layers/attention/pos`) to work transparently with dynamic shapes using `BroadcastLike` and `DynamicReshape`.
  - Unified structural ops (`ExpandAxes`, `InsertAxes`, `ExpandLeftToRank`, `Squeeze`, `BroadcastPrefix`, `ExpandAndBroadcast`, `TopK`, `TopKMask`) to seamlessly work with both static and dynamic shapes.

- 2026-08-27:
  - Added backend `DynamicIota` and `DynamicPad` operations (in `compute` package) and corresponding `graph` operations:
    - `graph.DynamicIota`: creates dynamic dimension tensors with increasing values along `iotaAxis`.
    - `graph.DynamicPad`: pads tensors with static or dynamic padding amounts along specified axes.
    - Added reverse-mode autodiff VJP for `NodeTypeDynamicPad` and `NodeTypeDynamicIota`.
  - Added backend `DynamicBroadcastInDim` operation (in `compute` package) and corresponding `graph` operations:
    - `graph.DynamicBroadcastInDim`: low-level dynamic broadcast specifying broadcast axes and target `DimensionSpec`s.
    - `graph.DynamicBroadcastLike`: broadcasts to the dynamic or static shape of a reference node.
    - `graph.DynamicBroadcastToShape`: broadcasts to a target static or dynamic `Shape` (interchangeable with `graph.BroadcastToShape`).
    - `graph.DynamicBroadcastToDims`: broadcasts using prefix axis alignment to target `DimensionSpec`s.
    - Added reverse-mode autodiff VJP for `NodeTypeDynamicBroadcastInDim` and `NodeTypeDynamicReshape`.
    - Integrated automatic dynamic delegation and static fallback between `BroadcastToShape` and `DynamicBroadcastToShape`.
  - Added backend `CumSum` operator (with decomposed fallback) supporting `Exclusive` and `Reverse` options.

## v0.28.4 - 2026/08/16

- 2026-08-16:
  - Updated `gomlx_checkpoints -plot` to use VizB (https://github.com/goptics/vizb) to plot metrics. With the removal
    of Go dependencies, now it is no longer in its own sub-module (removed the corresponding `go.mod` file).
    (Thx @mayura-andrew!)

## v0.28.3 - 2026/08/14

## v0.28.2 - 2026/08/04

- 2026-08-02:
  - Added graph.DynamicReshape and graph.DynamicReshapeLike -- they fallback to Reshape if the shapes (input and target) are static.
  - Added graph.Graph.UniqueName, to allow easy creation of unique axes names.
  - Fixed some ops to handle dynamic shapes (using DynamicReshape)
  - Added -save_onnx flag to `./examples/adult/demo` using dynamic batch size.

- 2026-07-30:
  - Added experimental "onnx" backend procted by `-tags=onnx` tag.
  - New `ml/model/onnx` package:
    - `Save(backend, exec, w, inputShapes, inputNames, outputNames)`: saves to a `.onnnx` model. Only works with "onnx" backend.
    - `SaveToFile(backend, exec, filePath, inputShapes, inputNames, outputNames)`: version to save to file.
    - `Load(backend, r) & LoadFromFile(backend, filePath)`: Loads an ONNX model from a reader/filepath into an onnx.Executable.
    - `(*Executable).Call(inputs...)`: Converts input arguments to `*tensors.Tensor` / `compute.Buffer`, executes the loaded ONNX graph, and converts output buffers back into `[]*tensors.Tensor`.

- 2026-07-29:
  - Added another test for `Exec` with dynamic shapes.
  - Added `Exec.Compile(shapes)` to build and compile graphs for the given shape.
  - Removed `Exec.PreCompile` -- no longer needed.
  - Added `Store.WithVariableAsConst(enabled bool)`.
  - Added `Store.CreateVariable` (and corresponding `Scope.CreateVariable`).

## v0.28.1 - 2026/07/28

- 2026-07-28:
  - Updated `Backend.FusedDense` to take a `compute.DenseConfig` options parameter, which now includes layout information of the weights.
  - Renamed `compute.AxesLayout` -> `compute.AttentionAxesLayout` (since it's for attention only).
  - `nn.Dense`: update to use `compute.DenseConfig` options parameter, and accept `compute.DenseLayout` for weights layout.
  - Exposed `DenseLayout` configuration in `layers.DenseWithLayout` and `fnn.Config.WithWeightsLayout()`.
  - Updated `transformer` and `attention` packages to make use of the `DenseLayout` configuration when requested.
  - Added `Graph.Executable()` to return the corresponding backend `Executable` object.

---

# (In progress) v0.28.0: Large API and Packages Improvements, Cleanups and Reorganization:

To faciliate conversion to this updated API, we added the CLI tool `cmd/convert_v0.28`.
It won't fully fix the code (mostly because of the `context.Context` to `model.Store`/`model.Scope` redesign),
but it will change the import package paths and names.

Remember to save your code before running the conversion -- allow yourself to revert to files where the fix
make things worse.

```
go run <path_to_gomlx>/cmd/convert_v0.28/main.go [-dir <directory>]
```

## API Changes: `backends` and related packages moved to `github.com/gomlx/compute`

**Highlights**:
- Experimental SIMD support for amd64 for the Go backend.
- Gradiend Checkpointing: needed when training large models, to trade-off memory usage for recomputation.
- Transformers library that support many more classes of LLMs.
- LLM generator (that works this time), with KVCache support.
- The "xla" backend now supports many more options, including `preallocate=false` to prevent preallocating 75% of the 
  GPU memory (for `xla:cuda`) upfront. Use `GOMLX_BACKEND=xla:help` and it will printout help on all options. 
- Added _FlashAttention_ for `xla:cuda` backends -- mimicking what Jax does, using `cuDNN` implementation.
  Including backward propagation version, for faster training.

**API Changes**:
- Packages `backends`, `dtypes`, `shapes` and `distributed` moved to `github.com/gomlx/compute`
- New `github.com/gomlx/compute` repo will host what was in package `backends`.
  - `backends/simplego` backend now moved to `github.com/gomlx/compute/gobackend` (no longer "simple").
  - `backends/xla` backend now moved to `github.com/gomlx/go-xla/compute/xla`.
  - `backends/default` still imports both by default the "go" and the "xla" backends.
- XLA backends used for test in `support/testutil` only where the platform is supported (and if the tag `noxla` is NOT selected).
- New `tensors/dtensor` to hold distributed tensors (previously in `pkg/core/distributed`).
- Packages in `pkg/support` moved to `github.com/gomlx/compute/support`:
  - The following packages were moved: `xslices`, `xsync`, `sets` and `humanize`.

## Reoganization of packages -- removed the `pkg` top-level directory

In Go making the exported packages under `pkg` was a reasonable convention before
the special meaning `internal` came about, but it stayed in use (and was adopted by
GoMLX even thought it was no longer needed).

We are taking the opportunity of the large API upgrade to remove the `pkg` top-level
directory, and move the packages to the root:

- `github.com/gomlx/gomlx/core/...` -> `github.com/gomlx/gomlx/core/...
- `github.com/gomlx/gomlx/ml/...` -> `github.com/gomlx/gomlx/ml/...
- `github.com/gomlx/gomlx/support/...` -> `github.com/gomlx/gomlx/support/...

And a few small renaming:

- `ml/datasets` -> `ml/dataset`
- `ml/layers/regularizers` -> `ml/layers/regularizer`
- `ml/model/initializers` -> `ml/model/initializer`
- `ml/model/checkpoints` -> `ml/model/checkpoint`
- `ml/train/optimizers` -> `ml/train/optimizer`
- `ml/train/losses` -> `ml/train/loss`


## **Scope Redesign**
- Package `context` -> `model`
- `Scope` -> `Store` and `Scope`
- `NewScope` -> `NewStore` (the only "global" one)
- `Exec.*Exec*` -> `Exec.*Call*`; the methods with `*Exec*` still exist but are deprecated.
  - New `Exec` wrappers for fixed number of outputs: `NewExec1()`, `NewExec2()` and `NewExec3()` for graphs with one,
    two or three outputs.
- Using mostly `fullPath` instead of the split scope/key pairs.
- Variables:
  - `Scope.VariableWithValueGraph` -> `Scope.VariableWithNodeValue`
  - `InspectVariable` -> `Store.GetVariable`
  - `InspectVariableInScope` -> `Scope.GetVariable`
  - `SetValueGraph` -> `SetNodeValue`; `ValueGraph` -> `NodeValue`
  - `Variable.ParameterName` because a private function in `checkpoint` package.
- Added `model.GetStore()`: it returns the `model.Store` attached to the current graph (it accepts a node also),
  so many functions in `train` and other packages can drop the `s *model.Scope` (or `s *model.Store`) parameter.
- (internal) Graph parameters as well as variable nodes associated to a graph are now stored in the `graphStore`,
  which is attached to the Graph. This makes the separation cleaner, and they all get automatically GC'ed if
  the Graph is destroyed (preventing some leaks).

## Package `ml/train`: 
- `NewTrainer` now accepts generic functions matching the `ModelFnCompatible` constraint. This allows `modelFn`
  signatures to omit the `spec` parameter if not used, use named `*graph.Node` input parameters, and return a single
  `*graph.Node` (or up to 3 nodes) directly instead of a slice. The passed functions are automatically converted to the
  canonical signature.
  - All standard examples (`adult`, `cifar`, `mnist`, `dogsvscats`) and their corresponding Jupyter Notebooks have been
    updated to use these simplified/cleaner signatures.
- `Dataset` API change: updated to use iterators, and now yields a `Batch` struct -- more convenient if we need
  future extensions, and easier to ignore non-used fields (like `Spec`).
- Clarification of main loss vs regularization loss in `ml/train`, added: 
  - `AddMainLoss`/`GetMainLoss` to accumulate the main model losses; 
  - `AddRegularizationLoss`/`GetRegularizationLoss` to accumulate regularization losses;
  - `TotalLoss` to return their sum.
  - Older API marked as deprecated.
  - Changed default loss metrics behavior to only return the total loss by default (named "Loss" / "~loss"). Added
    `WithMainLossMetric()` method to include the "no-reg" metrics when requested.

## Package `ml/dataset`:
  - Updated `Dataset` and `Batch` types, and adjusted various datasets implementations accordingly.
  - Added `dataset.Buffered`, that pre-calculates the dataset.
  - Added `dataset.Map`, `dataset.ParallelMap`, `dataset.MapOnHost` and `dataset.ParallelMapOnHost` to transform datasets.

## Graph (github.com/gomlx/gomlx/core/graph):
- `Exec.*Exec*` -> `Exec.*Call*`; the methods with `*Exec*` still exist but are deprecated.
  - New `Exec` wrappers for fixed number of outputs: `NewExec1`, `NewExec2` and `NewExec3` for graphs with one, two or
    three outputs.
- New ops:
  - `SchedulingBarrier` and `OptimizationBarrier`: they are implemented in the Go and XLA backends. 
- Gradient Checkpointing: Added `Node.Checkpoint()` and `Node.StopCheckpoint()`.
- Updates to `FusedScaledDotProductAttention`, including adding support to the corresponding VJP: enabling the **flash attention** in XLA+CUDA.
 
## Tensors (github.com/gomlx/gomlx/core/tensors):
- Renamed `FromAnyValue` to `MustFromAnyValue` and added `FromAnyValue` returning `(tensor, error)`.

## Other improvements

- Redesigned KVCache implementation (previous was broken) in `ml/layers/attention/kvcache`: it is used by packages `attention`, `transformer` and `decode`.
- Many improvements to `ml/zoo/transformer`: it nows support Gemma4 class of transformer models.
- Added `nn.SoftCap` and in the `ml/layers/attention` added support for attention scores soft-cap (used by Gemma models).
- Added `activation.SwiGLU` for Swish Gated Linear activation, and updated corresponding support in the `fnn` package.
- Added Dynamic Tanh (DyT) "pseudo" normalizer (https://arxiv.org/abs/2503.10622).

---

# v0.27.3: Improves sub-byte support, optimized raw-byte data transfers, FNN ensembles, and major transformer updates including BERT and Gemma models.

### Core:
- Package `tensors`
  - Improving support for sub-byte data types (`Int4`, `Int2`, `Uint4`, `Uint2`)
  - Added `FromShapeForBackend()` to create new tensors with shared memory
    if possible.
  - Added `ToDevice()` and improved performance of MaterializeOnDevice when copying to shared buffers.
  - Improved `MutableBytes()`, should improve the performance in some cases.
  - Added `FromRaw()` to upload a tensor to a backend with the given raw data -- this is the most performant
    way to upload raw data to the backend accelerator.
- Package `dtypes`
  - Added several slice creation/copying/casting functions for dtypes, using switch on types as opposed to
    the slower `reflect` package. Incorporated that into the `tensors` implementations, as well as exposed
    it publicly (`go-huggingface` project uses it).
  - Deprecated `dtypes.Memory()`.
- Package `shapes`
  - Added `ByteSize()` method, with proper support for packed dtypes.
  - Deprecated `shapes.Memory()`.
- Package `graph`
  - Added `CrossCosineSimilarity()` operation.
  - `Graph.Compile()` now returns an error instead of panicking -- **API change**: it's not a common way to compile
    graphs (in GoMLX it's only used in tests), but it requires change for anyone using it directly.

### Packages in `pkg/ml`

- Package `activations`
  - Added `HardSigmoid` activation.
  - Modified the parametrized activations to be suffixed with `With`: `LeakyReluWith`, `HardSigmoidWith`, `HardSwishWith`.
- Package `attention`:
  - API clean up.
  - Added `WithMask`, a simplified mask input for when only using padding.
  - Dropout now takes a `*Node` instead of a float64, allowing dynamic dropout control.
  - Fixed mask and causal mask handling.
- Package `attention/pos`:
  - Split `Encoder` API into `QKEncoder` and `PreEncoder`, to support different types of positional encoders.
  - Added `WithSlidingWindow` to support "sliding attention" (the slow way).
- Package `layers/fnn`:
  - Added `WithEnsembleSize` and `WithEnsembleAxis` methods for configuring parallel independent executions via ensembles.
- Package `transfromers`:
  - Updates and fixes to the API; Added methods to build partial models: `AllLayers`, `ForwardLayer`, `LogitsFromEmbeddings`, `EmbedTokesn`, etc.
  - Updated positional-encoder support.
  - Added options `WithFinalNormalization`, `WithScalingOfTokenEmbeddings`, `WithArchitecture`, `WithSlidingWindow`
    and `WithLayerTypes`, `WithEmbedNormalization`, `WithTokenTypeEmbedding`.
  - Added BERT and Gemma types of models.

### Packages in `pkg/support`

- Added `humanize` package:
  - It includes `Bytes()`, `Count()`, `Speed()`, `Underscores()` and `Duration()`.
  - Replaces `fsutil.BytesETC` and `dustin/go-humanize`.

### Backends:

- Package `xla`:
  - `BufferToFlatData` and `BufferFromFlatData` now transfer using raw-bytes, for a slight gain in performance.

# 0.27.2: DotGeneral with AccumulatorDType; Transformer architecture parameter; 

### Core:
- Package `graph`:
  - `DotGeneral` passing `AccumulatorDType` and `OutputDType` to the backend (instead of assuming it doesn't implement and
    converting it). Also, by default, half-precision floats use float32 as accumulator.
    - For the `xla` backend: added an "hacky" dependency from the variable (weights) to the lhs operand of the `DotGeneral`
      operation: because XLA CPU creates a temporary re-layout of the weights, this dependency ensures that only one temporary
      buffer is allocated at a time, along the layers of a model (in a 22Gb model with 48 layers, it saved 48Gb! in temporary memory)
      
- Package `ml/model/transformer`: 
  - Added architecture parameter ("standard" or "gemma" values).
  - Activation passed an `activations.Type` values (instead of string) -- but conversion from string as a context hyperparameters still works.
  - Added `WithTransposedWeights()` and `WithCausalMask()` options.
  - Simplified code.
- Package `ml/layers`
  - Added constants to normalization types.

### Backends:
- Backend "xla":
  - Updated dependency to `github.com/gomlx/go-xla` to v0.2.2: with a fix to NVIDIA CUDA drivers path.
  - DotGeneral with unsupported accumulation dtypes (only float32 is supported): it automatically converts the
   input dtype to the accumulation dtype first.
  - Added executable memory consumption logging if passing `-vmodule=executable=1`.
  - Added `OptimizationBarrier` operation. Not exposed in `graph` though.
  - Added "hack" dependency on the weights of a DotGeneral operation to the lhs operand of the DotGeneral operation,
    to hugely decrease temporary memory usage. See issue in https://github.com/openxla/stablehlo/issues/2923
    
- Backend "go":
  - DotGeneral with accumulation dtypes: it automatically converts the input dtype to the accumulation dtype first.
    (With the exception of half-precision types, which use float32 as accumulator by default).

# v0.27.1: Minor fixes and updates; ONNX-GoMLX examples now use v0.4.1.

- Package `backends`:
  - Added `QuantGGML` quantization scheme with `GGMLQuantType` enum for native GGML block formats
    (Q4_0, Q8_0, IQ4_NL, Q4_K, Q6_K).
  - Added `IQ4NLLookupTable` for IQ4_NL non-linear dequantization.
  - Added `QuantizedEmbeddingLookup` to `FusedOps` interface for quantized embedding lookups.
  - Added `ShiftLeft`, `ShiftRightArithmetic`, `ShiftRightLogical` operations.

- Package `examples/...`:
  - Updated `gemma3`, `mxbai-rerank` and `bert-base-ner` to use the new `onnx-gomlx` v0.4.1 API, bumped dependency.

- Package `graph`:
  - `Floor` and `Ceil` operations now are identity for integer dtypes.
  - Added `BackendQuantizedEmbeddingLookup` graph-level op.
  - Added `LogicalShiftLeft`, `LogicalShiftRight` ops for sub-byte unpacking.

- Package `nn`:
  - Added `QuantizedGather` layer for quantized embedding lookups with automatic fallback.

- Package `simplego`:
  - Removed panics during execution: return errors instead.
  - Fixed missing annotation/stacktrace on not-implemented errors.
  - Implemented `Pad()` operation (and add some more tests in `graph.TestPad`).
  - Added `FusedQuantizedDense` support for GGML-quantized weights (Q4_0, Q8_0, IQ4_NL, Q4_K, Q6_K).
  - Added `QuantizedEmbeddingLookup` for quantized embedding lookups with on-the-fly dequantization.
  - Added shift operation executors.
  - Fixed `execBitcast` buffer reuse for cross-bit-width types (e.g. Uint8 → Float16). See #374.

- Package `ggml`:
  - Added `dense.go`, `dequant.go`, `gather.go` for GGML model weight handling.

- Package `xla`:
  - Changed `TF_CPP_MIN_LOG_LEVEL` to default to 3. See https://github.com/openxla/xla/issues/26466

# v0.27.0: Graph functions; Improved Go backend (fusion ops); Quantization dtypes; more ML layers & fixes

- Package `backends`: major refactoring to add support for functions/closures.
  - Added `backends.Function`, which now holds all the "ops" methods.
  - Added `NewFunction`, `Closure` and `Call`.
  - Renamed `backends.Op` -> `backends.Value`.
  - Added `FusedOps`, allowing backends to expose fused (more efficient) operations -- with proper/automatic
    fallback to decomposed operations when not supported or for gradients.
  - Added `ErrNotImplemented` error and `IsNotImplemented(err)` function.
  - Added `Quantization` struct, `QuantizationScheme` (Linear, NF4), and `NF4LookupTable`.
  - Removed `Dot()` operation (redundant with `DotGeneral`).
  - `DotGeneral()` now takes a `DotGeneralConfig` struct, with options for setting the accumulator and output dtypes.
- Package `simplego`:
  - Added `Float16` support (thx @timkaye11) 
  - Added dedup of computation nodes (aka. "common subexpression elimination" CSE) (thx @timkaye11, @janpfeifer)
    - ~6% speedup for CSI-Adult demo training. 
  - DotGeneral: Pre-blocking of the blocked path, which may lead to deduplication of blocking nodes (@timekaye11).
  - DotGeneral: Added smallMatMul execution path, optimized for small matrix multiplications (thx @timkaye11)
  - Experimental `packgemm` support leveraging simd operations (@ajroetker, @janpfeifer)
  - Funtions/closures support (thx @ajroetker)
  - Added `Reverse` operation.
  - Added fused operations: `FusedGelu`, `FusedDense`, `FusedSoftmax`, `FusedLayerNorm`,
    `FusedScaledDotProductAttention`, `FusedAttentionQKVProjection`.
  - Added `FusedQuantizedDense`: fused dequantization + matmul + bias + activation for Int4/Int8 weights
    with Linear and NF4 quantization schemes, block-wise scales, and optional zero points.
  - `FusedScaledDotProductAttention`: added `ScaledDotProductAttentionConfig` options struct with
    `QuantizedMatmuls` flag for optional uint8 quantized Q@K/attn@V matmuls (awaiting go-highway
    release for actual acceleration).
  - `Bitcast` refactored to pure bit reinterpretation; sub-byte unpacking moved to `ConvertDType`.
- New package `bucketing`:
  - Tools to manage bucketing of tensors (or anything else) -- thx @ajroetker
- Package `dtypes`:
  - Added 'Uint2', 'Uint4', 'Int2', 'Int4'. 
- Package `graph`:
  - Added `Function` concept (and support for closures) and the `Function.Call` operation.
  - Control Flow: Added `While` and `If` operations.
  - Order operations: Added `Sort`, `SortFunc`, `TopK`, `BottomK`.
  - Fixed `Bitcast` for packed sub-byte types: `Int4`, `Int2`, `Uint4` and `Uint2`, so they can be "bitcast"
    back and forth from/to `uint8` (bytes), to ease quantization.
  - Added `Atan2` function.
  - Added test helper functions to test various backends at once.
  - Fixed `Gather` validation of `indexVectorAxis` to check against `startIndices` rank instead of `operand` rank.
  - `Exec` graph compilation is now concurrent, avoiding redundant compilations for the same graph shape.
- Package `ml/layers/attention`: Improved `MultiHeadAttention`; Added `KVCache` support.
  - Added Grouped Query Attention (GQA) support.
  - Added `UseQKVProjection()` option for fused Q/K/V Dense projection.
  - `FusedScaledDotProductAttention` now supports boolean masks.
- Package `ml/layers/attention/pos`: Added `PositionalEncoder` interface, and "RoPE" (Rotary Positional Encoding) implementation.
- Package `ml/models/transformers`: 
  - Added a `Transformer` "model": a collection of transformer layers are setup based on given configuration.
- Package `ml/decode`: 
  Added a `Decoder` object to generate text given a sequential model.
- Package `ml/decode/sample`: 
  - Added implementation of various sampling strategies (greedy, temperature, beam-search, top-k, top-p, etc.), used by the `decode` package.
- Package `ml/layers/activations`: 
  - Added `HardSwish`.
- Package `examples`:
  - Separated in its own sub-module, to separate its dependencies.
  - Added `gpt2`: A simple GPT-2 implementation using the new transformers and decode packages. It downloads the model from HuggingFace.
  - Added `textgen`: a minimal transformer text generation model that can be trained.
  - Added `gemma3`: A simple Gemma 3 implementation using the `onnx-gomlx` package to convert the model, and `go-huggingface` to download the model and run the tokenizer.
  - Added `mxbai-rerank`: A cross-encoder reranking example using the [MixedBread Reranker v1](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v1). It uses the `onnx-gomlx` package to convert the model, and `go-huggingface` to download the model and run the tokenizer.
  - Added `BERT-base-NER`: A BERT-base model fine-tuned for Named Entity Recognition.
- Bumped github actions versions to the new "Node24" ones.

---

# v0.26.0: Using the new github.com/gomlx/go-xla library. Added linux/arm64 and windows/amd64 support for XLA CPU.

API Change: `dtypes` package moved from `github.com/gomlx/gopjrt/dtypes` to `github.com/gomlx/gomlx/core/dtypes`.
It should be a simple change in import.

XLA:
- go-xla (replacing the now deprecated stablehlo and gopjrt libraries)
  - Added auto-installation of standard (CPU and GPU/TPU when available) plugins.
    (Can be disabled by setting the environment variable `GOMLX_NO_AUTO_INSTALL` to anything)
  - Fixed some memory leaks on plugin destruction; 
  - Improved performance in some low-latency scenarios (using GenPool as opposed to sync.Pool):
- Removed old `gomlx/backends/xla` (the one that used the retired `xlabuilder` API for XLA).
- Renamed `gomlx/backends/stablehlo` --> `gomlx/backends/xla`, using the new `go-xla` library.
- Added `xla.EnableAutoInstall(enabled bool)` to enable/disable auto-installation of standard plugins.
  And added `xla.AutoInstall()` to immediately auto-install standard plugins.
- Conversion from/to new `gomlx/gomlx/pkg/core/dtypes` (and `bfloat16`) to/from `gomlx/gomlx/pkg/core/dtypes` (and corresponding `bfloat16`)
- Added linux/arm64 and windows/amd64 support for XLA CPU.

Other updates:
- Package `tensors`:
  - Added `CopyFlatData()` that returns an error (it was previously renamed to `MustCopyFlatData`)
- Package `graph`:
  - Added 'RNGStateFromSeedForGraph' function to create a RNG state from a seed for a graph.
- Package `pkg/core/dtypes`
  - New, copied from now deprecated Gopjrt. 
- Package `simplego`:
  - Registration of executors with priority.

---

# v0.25.0: Distributed execution; API cleanup (more Go idiomatic)

Hightlights:

- Distributed (cross-devices) execution: with AutoSharding and SPMD strategies; 
  Also added support for "portable device" execution.

- API changes: (will require simple fixes)
  - Most not graph building APIs now return errors (as opposed to panicking). Graph building functions
    still use panic to return error -- otherwise it's too painful to express math.
  - All "Rng" renamed to "RNG" -- acronyms in Go are usually capitalized.

Distributed computation improvements and refactorings:

- Package `graph`:
  - Fixed/improved documentation.
  - Added `IsNegative`, `IsPositive`, `IsNonNegative`, `IsNonPositive`.
  - Added `SubScalar` and tests for the '*Scalar' functions.
  - Added `Graph.WithDistributedStrategy`, `Graph.WithDeviceMesh`. `Graph.DeviceMesh` and `Graph.NumDevices`
  - Added `Graph.Distributed()` with "collective" (across devices) operations (like `AllReduce`).
  - Renamed: s/`Exec.InDevice`/`Exec.WithDevice`; s/`Exec.SetName`/`Exec.WithName`
  - Added `RunOnDevice`.
  - Added `Exec.AutoSharding` and `Exec.SPMD`.
- Package `context`:
  - Added `model.MustGetParam[T](scope, key)` and `model.MustGetGraphParam[T](scope, graph, key)`.
  - Added `Exec.AutoSharding` and `Exec.SPMD`.
  - Added `Variable.DistributedValue` and `Variable.SetDistributedValue`.
- Package `train`:
  - Added `train.DistributedDataset` and `train.BaseDataset`.
  - `Dataset.Reset` now returns an error.
  - `Trainer.TrainStep`, `Trainer.EvalStep` and `Trainer.Eval` now return errors as opposed to panicking.
  - Added `Trainer.WithDeviceAssignment`.
  - Added `Trainer.DistributedTrainStep`, `Trainer.DistributedEvalStep` and `Trainer.DistributedEval`.
- Package `datasets`:
  - Added `datasets.DistributedAccumulator`: converts a normal `Dataset` into a `DistributedDataset`.
  - Added `datasets.OnDevice`: pre-uploads data to devices.
- Package `backend`:
  - Added `Backend.CopyToDevice`
  - `Builder.Parameter()` now takes an optional `ShardingSpec` for sharded inputs.
  - Added ops: `AllReduce`
  - `Backend.NumDevices()` returns an int now.
  - Package `backends/notimplemented`:
    - Added dummy `Backend` that can be used to easily mock backends.
- Package `pkg/core/distributed`:
  -Added `DeviceMesh`, `ShardSpec` and `dtensor.Tensor` objects.
- Package `pkg/core/tensors`:
  - Added `Tensor.CheckValid()`, `Tensor.Device()`, `Tensor.Backend()`
  - Changing it to return an error (as opposed to panic) where possible.

Other improvements:

- Package `simplego`:
  - Cleanups and improvements: thanks to @wunderbarb!
  - Fixed the issue with not handling the default value for the donate parameter in the Execute method.
- Package `cosineschedule`:
  - Added `WarmUpSteps` and `NumCycles` hyperparameters -- removed overloading of `periodSteps`.
- Added sponsorship badge and section to README.md. Also added the `FUNDING.yml` pointing to sponsorship.
- Added `.golangci.yml` and fixed many (still a long way to go) lint-warnings.
  - Based on https://gist.github.com/maratori/47a4d00457a92aa426dbd48a18776322
- GitHub actions (workflows):
  - Renamed tests to "Linux" and "Darwin."
  - Updated badges in README.md.
- Updated dependency to Gopjrt v0.8.5, fixing xlabuilder for new C compilers.
- Removed `ui/fyneui`:
  - It was incomplete, and it would be better offered as a separate package to avoid the dependencies.
- Package `graph`:
  - Added a negative and out-of-bounds indices test for `Gather`.
- Package `simplego`:
  - Partially fixed a race condition where the executable is finalized during the execution, causing crashes -- 
    Thanks @ajroetker!

# v0.24.1: 2025/10/23 Adding Darwin (Mac) support for CPU PJRT plugin

* Updated dependency to Gopjrt v0.8.4: added macOS (darwin/arm64) support and cpu PJRT plugin.
* Include `stablehlo` (== `xla`) by default for macOS in Darwin. 
* GitHub actions:
  * Added macOS tests.
  * Removed unnecessary `apt install` of packages.

# v0.24.0: 2025/10/21 **API change**: package tree restructured under `pkg`, `Exec` normalization; Backend `xla` now provided by `stablehlo`

* **Highlights** of this release:
  * Deprecating old "xla" backend (now called "oldxla") in favor of "stablehlo" (aliased to "xla" as well):
    in most cases nothing needs to be done (the `github.com/gomlx/gomlx/backends/default` will replace one by the other automatically),
    but in special cases there may require small changes.
  * Large refactoring: exported GoMLX packages moved under `/pkg`. The following changes: 
    * **This requires changes to the import paths**: core packages (`tensors`, `shapes` and `graph`) are under `pkg/core`;
      machine learning packages (`context`, `layers`, `train`, `datasets`, ...) are under `pkg/ml`;
      supporting packages (`fsutil`, `sets`, `xslices`, `xsync`) are under `pkg/support`.
    * Normalized `graph.Exec` and `model.Exec` slightly changed the API: 
      the `Exec.Exec...` methods now return an error, and the `Exec.MustExec...` methods panic (instead of the old `Exec.Call` format);
      The `graph.NewExec` and `model.NewExec` return errors, and the `graph.MustNewExec` and `model.MustNewExec` panic.
    * File utilities under the old `ml/data` now are under `pkg/support/fsutil`, and the package `ml/data` itself was 
      renamed `pkg/ml/datasets` and now only holds the various datasets types.
    * Packages that were not moved:
      * The `backends` package: it will move to its own repository later in the year (or early 2026)
      * The `ui` and `example` packages: since they are just extras, we keep them where they are for now. 
        The core `GoMLX` doesn't depend on them, so we are more lax with their external dependencies. 

<hr/>

* Copied external trivial `must` and `exceptions` packages to `/internal/...`, to remove external dependencies.
* Package `xla` (the old one): now **DEPRECATED** and called `oldxla`. The package `stablehlo` replaces it, including aliasing the `xla` backend name.
  * The old version is now registered as backend "oldxla".
  * Only included in `github.com/gomlx/gomlx/backends/default` if compiled with the tag `oldxla`.
* Package `stablehlo`:
  * Now completely replacing `xla` by default. Using `GOMLX_BACKEND=xla` will actually use the `stablehlo` backend.
  * Added `github.com/gomlx/gomlx/backends/stablehlo/cpu/dynamic` and `github.com/gomlx/gomlx/backends/stablehlo/cpu/static`
    to optionally force dynamic/static linking of the CPU PJRT plugin.
  * Disabled XLA logs by default by setting TF_CPP_MIN_LOG_LEVEL to 2 (errors level), if it is not already set.
* Package `graph`:
  * `NewExec`, `NewExecAny` `Exec`, `ExecOnce` and `ExecOnceN` now return an error on failure.
  * `MustNewExec`, `MustNewExecAny`, `MustExec`, `MustExecOnce` and `MustExecOnceN` panic on failure.
  * Introduced `Exec[1-4]` and `MustExec[1-4]` to execute the graph and return exactly 1-4 values.
  * If no seeds are given, initialize new random number generators with a cryptographically secure seed—on OSes that provide that.
  * Improved `Exec` tests.
* Package `context`:
  * `NewExec`, `NewExecAny` `Exec`, `ExecOnce` and `ExecOnceN` now return an error on failure.
  * `MustNewExec`, `MustNewExecAny`, `MustExec`, `MustExecOnce` and `MustExecOnceN` panic on failure.
  * Introduced `Exec[1-4]` and `MustExec[1-4]` to execute the graph and return exactly 1-4 values.
  * Improved documentation.
* Packages `pkg/support/...`:
  * Generic supporting functionality that is not core to GoMLX, but that users may also find useful to interact with it
    are now better (and hopefully more definitively) organized in packages under `pkg/support/`. The following packages were moved/created:
    * `xslices`, `xmaps`, `xsync`: extensions to the corresponding standard packages.
    * `set`: previously known as package `types/`
    * `fsutil`: file system handling utilities, previously in `data`.
* Package `inceptionv3` moved to `examples`
* Package `ui/commandline`: fixed progressbar in GoNB notebooks.
* Package `kan`: fixed `PiecewiseConstant*` layers for inputs of rank 1.
* Packages `downloader` and `huggingface`: had been already deprecated for a while, now removed. 
  See https://github.com/gomlx/go-huggingface for a replacement.
* Package `hdf5` moved to under `examples/inceptionv3`, for now the only example that uses it.
  If you need this, please let us know, maybe we move it to under support, or move it to https://github.com/gomlx/go-huggingface.
* Package `data` renamed to `datasets`; Split downloading functionality under `examples/downloader`.
* Package `commandline`:
  * Progressbar now shows the median step duration.
* Updated and refreshed all notebooks, including the tutorial.

# v0.23.2: 2025/10/01: Updated dependencies on `github.com/gomlx/go-xla/stablehlo@v0.0.5` and `github.com/gomlx/gopjrt@v0.8.2`.

- Updated dependency to new Gopjrt v0.8.2 because of CUDA PJRT (lack of) backward compatibility issues.
- Package `stablehlo`:
  - Added support for comparison of bool values, and added corresponding tests.
  - Fixed wrong checking for during shapeinference.Gather

# v0.23.1: 2025/09/25: Small bug fixes.

* Package `backends`:
  * Removed op `Broadcast`: it was unnecessary, since `BroadcastInDim` is a superset.
* Package `graph`:
  * Backprop of `BroadcastPrefix` was not defined. Now that is uses `BroadcastInDim` instead, it works.
* Package `simplego`:
  * Only log ConvGeneral statistics on error.

# v0.23.0: 2025/09/21: beta `stablehlo` backend release

* Package `shapes`:
  * Added `FromAnyValue`: extract shape from a Go type.
* New backend: `stablehlo` (or simply _"hlo"_ for short) using https://github.com/gomlx/go-xla/stablehlo.
  * All standard binary and unary ops implemented.
  * A handful of the standard ops also implemented.
  * If `backends/default` is compiled with `-tags=stablehlo` it will include the `stablehlo` backend.
  * Large cleanup of generators: most no longer depending on `gopjrt/xlabuilder`.
* Package `graph`:
  * `ArgMin`, `ArgMax`:
    * Fix of `ArgMin` now accepting negative axes.
    * For `stablehlo` and `go` backends NaNs will be deliberately selected (inline with Jax/TensorFlow/PyTorch)
  * `Clip` now uses the backend operation `Clamp`.
  * `Inverse` renamed to `Reciprocal` -- `Inverse` is now a deprecated alias to `Reciprocal`.
  * Added tests to various reduce operations.
  * Added `IsNaN`
  * Fixed `MaskedReduceMean`, when the mask provided is only a prefix rank to the input.
  * Package `nanlogger`:
    * `NanLogger.WithStopAtFirst` now can be used to control the default behavior of NanLogger.Trace.
* Package `backends`:
  * Ops are no longer auto-generated: now it is its own source of truth (as opposite to being generated from XLA code)
  * Added `IsNaN`
  * Many comments improvements.
  * Removed `SelectAndScatterSum`, which was wrong, and now is deprecated in `gopjrt`.
* Package `train`:
  * `Loop.EveryNSteps` takes into account the current global step (as opposed to always start the counting from 0).
  * Datasets implementing `train.Dataset` can now also implement `ShortName() string` to provide a short name to be
    used in metrics.
* Package `losses`:
  * `MeanSquaredError`: fixed weights/mask expected mask.
* Package `commandline`:
  * Exposed `RefreshPeriod` with frequency of command-line updates.
  * Fixed flickering of the progress bar / table of metrics.
  * Improved colors, "humanize" steps printing.
* `gomlx_checkpoints` CLI tool:
  * Added `-plot` to generate plots for all metrics. It accepts various models, so one can use it to compare models.

# v0.22.1: 2025/08/22 🌀 Convolutions 🌀 

(release v0.22.0 was skipped due to a bug notice slightly after release)

* Package `backends`:
  * `ConvGeneralDilated` renamed to `ConvGeneral`
* Package `backends/shapeinference`:
  * Added `ConvGeneralOp` to infer the output shape of a convolution.
* Package `backends/simplego`:
  * Implemented `ConvGeneral` operation: supporting strides, padding, dilations (input and kernel),
    and grouping (channels or batch), as well as transposing (arbitrary axes) convolutions.
* Package `types/shapes`: 
  * `Shape.Iter()` and `Shape.IterOn()` also yields the flat index being iterated.
  * Added `Shape.Strides()` and `Shape.IterOnAxes()`.
* Package `graph`:
  * Names of parameters for `ConvGeneral` were standardized to "input," "kernel" and "channels."
  * `ConvGeneralDilated` is being aliased to `ConvGeneral` and the former will be deprecated on
    a future version.
  * `ConvGeneral`: added gradient for grouped (by channels or by batch) convolutions.
  * Fixed shape of the kernel for `images.ChannelFirst` configuration.
  * Added `Split`.
  * `TransposeAllDims` -> `TransposeAllAxes`.
* Package `layers`:
  * Updated the configuration names for `Convolution`, to match the standards in the `graph` package.
  * Added `ChannelGroupCount()` and `BatchGroupCount()` to `Convolution` configuration.
* Updated to gopjrt v0.8.0, with the changes to the convolution API.

# v0.21.1: 2025/08/16 Added Zero-dim tensors support and other small improvements. 

* Package `tensors` and `graph`:
  * Added support for zero-dim tensors.
* Package `backends`:
  * Method **`New()` will return an error (as opposed to panic)**.
    The temporarily `NewOrErr` was marked as deprecated, use `New` instead.
* Package `optimizer`:
  * New `AdamConfig.WithBackoffSteps()` (or the hyperparameter `adam_backoff`) that prevents gradient steps
    from being taken until the given number of steps has executed. This allows a better estimate (moving average) of
    the gradients ("momentum") and their variances to be calculated before applying them.
  * New `optimizer.ParamAdamBeta1` and `optimizer.ParamAdamBeta2` hyperparameters to control Adam beta1 and beta2
    hyperparameters.
* Package `context`:
  * Added `Variable.DType()`.
  * Variable `#rngstate` marked as non-trainable during creation.
* `gomlx_checkpoints`:
  * Added `-perturb`.
  * Now it has its own `go.mod`, so it separated the dependencies.
* Docker:
  * Included `openssh-client` (ssh) and `dlv` (Go debugger) by default.
* `SimpleGo` ("go") backend:
  * Fixed mishandling of multi-output operations and race condition on parallel execution (#197)
  * Refactoring and clean up of execution loops.
  * Separated `TestDotGeneral_PerformanceTable` behind the build tag `perf`.

# v0.21.0: 2025/07/01 🌞 Summer Edition 🌞

* Package `simplego`:
  * Added `GetBackend` that returns a singleton backend, created with the default configuration at the first request.
* Package `ui/commandline`:
  * Added optional extra arbitrary metrics to print in the command-line with `AttachProgressBar`.
  * Added `FormatDuration` to pretty-print duration.
* Package `graph`
  * Added gradients of `Cos` and `Sin` that were missing.
  * Fixed (removed) the extra empty line in auto-generate functions comments that was preventing the documentation
     from being assigned to the functions.
  * Added parameters `sorted` and `unique` to `Scatter` (like the other functions `Scatter*`) -- **Small API change**.
  * Added `ScatterUpdate`, for now only for `unique=true`.
  * Package `nanlogger`:
    * Allow traces that only report also.
    * Created context parameter `optimizer.ParamNanLogger`: if set to NanLogger, it will trace all occurrences of
      of NaN values in gradient: great to debug where are the NaN appearing in the model first.
* Package `ml/train`:
  * Improved support for accumulated gradients. Fixed evaluation (context reuse) for when using accumulated gradients.
  * Added `Trainer.WithMaxExecutors`.
* Package `ml/train/metrics`:
  * `MeanMetric` allows for disabling dynamic batch weighting.  API slightly changed: `NewMeanMetric` now
    returns a `MeanMetric` struct, not an interface.
  * Added `StreamingMedianMetric`.
* Package `ml/train/optimizer`:
  * Added `RMSProp()` optimizer.
* Package `ml/layers`
  * Added normalizing 1/sqrt(d_k) factor to attention logits in the MultiHeadAttention layer: this will break current
    models using it.
  * Added `RMSNorm` normalizer.
* `gomlx_checkpoints` command-line tool:
  * Added support for multiple models to allow comparing models.
  * Fixed the printing of metrics with tiny values.
* Package `context`:
  * Allow VariableInitializers to use the `model.Scope` itself, with its own random initializer.
  * `DefaultInitializer` now creates an initializer. The new default uses He initializer, the same used in PyTorch.
  * Package `initializer`:
    * They now use the `context` random number generator state, which simplifies things.
    * `ParamInitialSeed` removed, since the RNG is initialized by `Scope.RngStateWithSeed()`.
* Fixed some flaky tests.

# v0.20.1: 2025/06/12 Trainer.AccumulateGradients (when the batch doesn't fit memory); VNN fixes; Numpy improvements.

* Package `train`:
  * Better handling of loss (without regularization) in metrics. Added `SetLossNoRegularization` and `GetLossNoRegularization`.
  * Added `Trainer.AccumulateGradients(n)` to accumulate n steps of gradients before applying them. This is useful if
    the desired batch size doesn't fit in memory, so it accumulates the gradients until the virtual batch size gradient
    is calculated.
* Package `optimizer`:
  * Added support for the new `train.OptimizeWithGradients` interface, to support gradient accumulators.
  * Cleaned up `StochasticGradientDescent` API. Added option to disable decay for testing.
* Pacakge `vnn`:
  * Added `Config.Scaler` to add a scaler operator just after the linear projection of a layer. It allows the VNN
    to operate on magnitude independent vectors.
  * Fixed the `LayerNormalization`, to make it more stable in backprop.
  * Fixed `Relu`: added support for non-shared non-linearities and a "leak" parameter ("vnn_relu_negative_slope").
  * Added `VNN().ActivationFn()` to allow setting arbitrary activation functions.
* Package `types/tensors/numpy`:
  * Added support for "Fortran order" files.
* Package `tensors`:
  * Attempting to finalize an "on-device" tensor whose backend has already been finalized is now a no-op -- as opposed to an panic.
  * Access to a on-device or shared buffer now checks that the backend hasn't been finalized.
    And if it has, it panics with a meaningful error message.
  * Added integration tests.

# v.0.20.0: Small API change: `backends.NewWithConfig()` changed to return an error.

* Package `backends`:
  * **API CHANGE**: Method `NewWithConfig()` changed
  * Method **`New()` will be changed to return an error (as opposed to panic) at next version**.
    Temporarily the methods `MustNew()` (which panics on errors, like today) and `NewOrErr` (which returns
    an error) were created to have a clear API, and `New()` was marked as deprecated. At the next version
    `New()` will change the API.
  * Added `IsFinalized()` to the Backend API, to better handle attempts to access finalized backends.
  * Fixed bug in `xla` backend where an error was not being sent when Backend was already finalized.
* Package `types/tensors/numpy` with methods to read and write tensors from/to `.npy` and `.npz` files.
* Package `simplego`:
  * Fixed bug introduced in parallelize version of Erf(x).
* Package `tensors`:
  * Added `Tensor.ToLocal()` to detach a tensor from its backend.
* Package `ui/gonb/plotly`:
  * Update dependencies to new go-plotly v0.7.0 (many changes to the API), while preserving as much as possible
    the GoMLX api offered.
* Updated example notebooks to use `github.com/gomlx/gomlx/backends/default` (instead of only `/xla`) and to
  use the new `backends.MustNew()`.

# v0.19.5: 2024/05/30 SimpleGo (go) backend optimizations

* Package `simplego`, the pure Go backend:
  * Added several benchmarks for SimpleGo DotGeneral. Run with:
    `go test ./backends/simplego/ -test.v -test.run PerformanceTable -perf`
  * DotGeneral reimplemented in 2 different versions:
    * Version for small inner matrices, with block iteration and loop unrolling.
    * Version for larger inner matrices: re-package inputs in ~4K blocks, and recursively partition matrices.
    * Added parallelization: at batch level and in the partitioning in the larger matrices.
  * Parallel execution of the Ops: that helps a lot during training (cut the training time almost in half for the adult
    dataset), but it may hurt inference if you are running many batches in parallel.
    So it dynamically decides to run sequentially or in parallel depending on the number of computations
    being executed concurrently.
    Added also configurations `GOMLX_BACKEND=go:ops_sequential` and `GOMLX_BACKEND=go:ops_parallel`
    to force one type of execution or another.
  * Parallelized Erf(x): this will become a model on how to parallelize other unary functions — probably
    when SIMD is available.

# v0.19.4: 2024/05/24 added Vector Neural Networks (VNNs)

* Vector Neural Networks (VNN): allows one to build 3D rotation (SO(3)) equivariant and/or invariant networks. See package `ml/layers/vnn`.
* Package `xla`
  * Remove dependencies to `gopjrt` internal protos: requires updated `Gopjrt`.
* Package `tensors`
  * Fixed pretty-print of booleans.

# v0.19.3: 2024/05/20 Many SimpleGo improvements.

* v0.19.2 skipped ... issues with the release.
* Package `simplego`:
  * Fixed `Gather` of scalar values.
  * Fixed `Where` checking of shape.
  * New ops: `NotEqual`, `Erf`, `ArgMinMax`, `ReduceWindow`, `ReduceBitwise{And,Or,Xor}` and
    `ReduceLogical{And,Or,Xor}`
  * Fixed initialization of re-used buffers where needed.
* Package `backends/default`:
  * Only include XLA by default on linux/amd64 platforms.
* Package `shapeinference`:
  * Changed to return errors instead of exceptions.
* Package `types/tensors`:
  * Removed dependency to `gopjrt/pjrt` -- otherwise we'll always need to install the C/C++ library.
* Package `types/shape`:
  * Added `Shape.Iter()` and `Shape.IterOn()`.
* Package `backend`:
  * `Backend` interface now returns errors instead of panicking.
* Package `graph`:
  * Added `NewExecOrError` and `Exec.CallOrError` as error-returning alternatives.
* gofmt cleanups by @zjtv

# v0.19.1: 2025/04/30 SimpleGo fixes and new ops; New XLA, requires Gopjrt v0.7.0 update.

* `go mod tidy`
* Package `simplego`:
  * "not implemented" error now includes the name of the corresponding method that was not implemented.
  * Several memory fixes.
  * Added `Slice` and `RngBitsGenerator` ops.
* Updated to Gopjrt v0.7.0, with more memory fixes. **Requires an update of the C++ libraries**.

# v0.19.0: 2025/04/29 Added SimpleGo, a pure Go backend

* Package `backends`:
  * Added `simplego`, a portable, simple albeit slow backend.
    * Implemented ~50 most common ops, see `backends/simplego/capabilities`, and most common numeric types (including BFloat16).
  * Added sub-package `notimplemented`: helper to implement new backends.
  * Added sub-package `shapeinference`: helper to implement new backends.
  * Added sub-package `default` which includes the default packages.
  * Added `List()` function that returns the currently registered (compiled-in) backends.
* Package `checkpoint`
  * Added `Config.FromEmbed` that allows loading a checkpoint from an embedded variable.
* Package `graph`:
  * `Gather` and `GatherSlices` now have and extra argument called `indicesAreSorted` that tells whether
    the start indices are guaranteed to be sorted, which allows some optimizations in some platforms.
  * Exposed `BackendGather`, `BackendScatterMax`, `BackendScatterMin` and `BackendScatterSum` for test and debugging
    purposes.
* Moved code generation tools from `cmd` to `internal/cmd` directory.

# v0.18.1: 2025/04/13 Many fixes, XLA update, Tensor clone.

* XLA Backend:
  * Updated gopjrt dependency: fix to Scatter flags.
* Package `graph`:
  * Removed spurious logging.
  * Added gradient for ScatterSum, ScatterMax, ScatterMin. Only for simple shapes for now.
  * Fixed ExecOnceN to return many outputs.
* Package `tensors`:
  * Added `Tensor.Clone` and `Tensor.OnDeviceClone`.
* Package `context`:
  * Removed deprecated `NewScope`
  * Added `Variable.CloneToScope`
  * Added `Scope.Clone`
  * Variable graphToNodeId is now a `xsync.SyncMap`, solving issues for concurrency of multiple graphs being
    created/executed at the same time for the same Scope.Exec object (with different shapes).
  * Added `Variable.Finalize` and `Scope.Finalize`.
* Updated all dependencies and re-tested.

# v0.18.0: Ragged2D; XLA update; Fixed Scatter functions; Fixed memory leaks.

* XLA Backend:
  * Updated dependency to newest Gopjrt 0.6.3: small memory leak fixes
  * Updated CPU PJRT and XlaBuilder
  * Fixed Scatter* functions.
* Package `graph`:
  * Fixed `ScatterSum` (renamed from the now deprecated `ScatterAdd`), `ScatterMax` and `ScatterMin`. No gradients for `ScatterMax` and `ScatterMin` yet.
  * Added `Ragged2D` with some utilities, in particular `Ragged2D.Softmax`.
  * `DefaultNodeLogger` now accepts the `#full ` prefix that forces printing the full value of a tensor,
    in Go-code format.

# v0.17.1: 2025/02/26 CosineSimilarity, Bitcast and many fixes and improvements.

* Added MNIST example (thanks to @TuSKan).
* `gomlx_checkpoints` now displays the value of scalar variables.
* Package `checkpoint`:
  * Loading a checkpoint overwrites the values of variables already present in the context.
  * Fixes when saving, in particular if using `Immediate()` loading.
* Package `tensors`:
  * Allow shared tensors to be donated.
* Package `graph`:
  * Fixed when using axes != -1 for `L1Norm`.
  * Added `IsZero` shortcut.
  * Fixed `L2Normalize` to handle 0s without NaN, both in the forward evaluation, and in the gradient.
  * Renamed indicator functions to `PositiveIndicator`, `NonNegativeIndicator`, `NegativeIndicator` and `NonPositiveIndicator`.
  * Added backprop for `ReduceMin` that was missing (thx @TuSKan)
  * Added `CosineSimilarity`, numerically safe for 0 vectors.
  * Added `BitcastConvert`.
* Package `ml/model`:
  * Added support for string derived types for `model.GetParamsOr[T]`.
* Package `ml/train`:
  * Created `ExecPerStepUpdateGraphFn` for those creating custom "TrainStep" functions.
* Package `ml/train/losses`:
  * Triplet losses now work with context.
  * `CheckExtraLabelsForWeightsAndMask` now (1) accepts weights and mask in any order; (2) normalize weights such that the sum is (non-masked) bathSize,
    preserving the ratio. This way the mean will be 1.
  * Losses with masks and weights fixed so weights/mask can be given in any order.
    Also, now using MaskedReduceMean if there is a mask, and all losses return a scalar.
* Package `xla`:
  * Removed suppression of logging: new PJRTs are not outputting random debug messages anymore.
* Updated dependency to `gopjrt` v0.6.2.
* Replaced `stringer` by `enumer` everywhere.

# v0.17.0: bitwise ops, triplet losses, new layers, fixes, and more.

* Backend API change: separating Logical and Bitwise versions of various ops derived from And, Or, Xor and Not.
* Updated dependency to gopjrt v0.6.0.
* Added "Flow Matching" examples/demo.
* Package `layers`:
  * Added `layers.DropBlock`, a type of dropout for images.
  * Added `layers.DropPath` and `layers.DropPathFromScope`, a type of dropout used in Residual connections, to drop full paths.
  * `layers.LayerNormalization`:
    * up-scale precision by default if input is a Float16 or BFloat16. Low-precision
      lead to NaNs when reducing values for normalization. Added also a hyperparameter to configure normalization DType.
* Added `Scope.RandomBenoulli` to sample from a Bernoulli (binary) distribution.
* Correctly pretty-print Float16 and BFloat16 tensors.
* Several fixes and small improvements to command-line tool `gomlx_checkpoints`.
* Package `nanlogger`:
  * Store only the stack-trace, and trim the stack into the nanlogger package.
  * Does not exit, simply report the NanLogger. User can define a handler, if they want the training to exit.
  * Use `IsFinite` to check for NaN and Infs: but we loose the type of NaN that happened.
  * Fixed nanlogger for Float16 and BFloat16; Also, it first prints other logged tensors, before failing with a NaN.
* Package `losses`:
  * Added `ParamLoss`: hyperparameter to define the loss, and many constant values.
  * Added `LossFromScope`, using `ParamLoss` hyperparameter.
  * Added `MakeHuberLossFromScope`
  * Added experimental `MakeAdaptivePowerLoss` and `MakeAdaptivePowerLossFromScope`
  * Added TripletLoss: various negative sampling strategies and distance metrics.
* Package `graph`:
  * More unit tests.
  * Aliases nodes: allow setting aliases to nodes, and to retrieve them by those aliases. Useful for layers
    or models to export intermediary nodes by their aliases. They are prefixed by scope. New methods are:
    `Node.WithAlias`, `Node.GetAlias`, `Graph.GetNodeByAlias`, `Graph.PushAliasScope`, `Graph.PopAliasScope`
    and `Graph.IterAliasedNodes`.
  * Added optional aliases nodes for `inceptionv3` model.
  * Added `ReduceSkewness` and the alias `Skewness`.
  * Added bitwise ops:
    * `BitwiseShiftLeft`, `BitwiseShiftRightLogical`, `BitwiseShiftRightArithmetic`, `BitwiseAnd`, `BitwiseOr`,
      `BitwiseXor`, `BitwiseNot`.
  * Kept an alias from `And`, `Or` and `Not` to the `LogicalAnd`, `LogicalOr`, `LogicalXor` and `LogicalNot`.

# v0.16.1 - 🎄 2024/12/19 🎄 MatMul fixes
* MatMul fixed for some edge shape configuration and greatly accelerated in some cases.

# v0.16.0 - 🎄 2024/12/19 🎄 Benchmarks, Speed improvements with gopjrt v0.5.0, Shared buffers.

* XLA backend now accepts the absolute path to the PJRT plugin (`GOMLX_BACKEND="xla:<pjrt_path>"`)
* Updated GitHub action (`go.yaml`) to only change the README.md with the result of the change, if pushing to the
  `main` branch.
* Added `Pow()` gradient.
* Package `tensors`:
  * Added `Tensor` transfer to/from device benchmarks.
  * Added `Tensor.CopyFrom()` to transfer from one tensor (potentially on device) directly to another
    tensor -- handy for pre-allocated tensors.
  * Added the convenience `Tensor.AssignFromFlat[T](toTensor, fromFlat)`
  * Added "shared" tensors: `Tensor.IsShared()` to check if using it. This saves one copy when using a tensor
    as input, when it is changed by the host in-between executions of a graph.
  * `Tensor.ConstFlatData` now avoids a copy, if `Backend.BufferData` is available.
* Updated dependency to gopjrt v0.5.0, with support for shared buffers.
* Package `backends` and `backends/xla`:
  * Added `Backend.HasSharedBuffer`, `Backend.NewSharedBuffer` and `Backend.BufferData`.

# v0.15.3 - 2024/11/25

* Added pre-linking of CPU PJRT packages, both statically and dynamically.
* Re-enabling Mac version: currently only statically linked.

# v0.15.2 - 2024/11/17

* Fixed printing of `uint` tensors.
* Fixed Dockerfile.
* Example CIFAR -- changes will break previous checkpoint:
  * Added inference example for Cifar models.
  * Fixed model scope issue.
  * Fixed KAN model issue.
* Added `checkpoint.Load()`: just like `checkpoint.Build`, but it complains if a checkpoint doesn't exist.
* Package `graph`:
  * Added `ReduceVariance` and an alias `Variance`. Fixed `ReduceAndKeep` if no axes are given.
  * Added `Stack`: similar to `Concatenate` but it creates a new axis.
* BSpline(Standard)-KAN:
  - Better initialization -- constant variance across layers.
  - Extrapolate constant.
  - Knots from -1.0 to 1.0.
* PiecewiseLinear-KAN: better initialization (constant variance across layers)
* Added `layers/lstm` to create LSTM layers (experimental), in use by ONNX conversion to GoMLX.
* Updated dependencies; gopjrt v0.4.7.

# v0.15.1 - 2024/11/11 Updated downloader, in support for

* Updated dependency to **gopjrt** 0.4.5
* Moving package `huggingface` and `downloader` to "github.com/gomlx/go-huggingface": marked as deprecated.
* Added checks and better error report for misuse of rngState in random functions.
* Added graph.RandomIntN and model.Scope.RandomIntN.

# v0.15.0 - 2024/11/01 Some API clean up; Added support for ONNX model conversion.

* Package `graph`:
  * Added `MatMul`, with semantics similar to `numpy.matmul`
  * Renamed `ExpandDims` to `InsertAxes` and added `ExpandAxes`: the old `ExpandDims` had a slightly different
    semantics than the usual (numpy) `expand_dims` that I hadn't realized. The name change reflect that difference,
    and the new `ExpandAxes` match the more common semantics of `expand_dims`. Added proper documentation.
    **BREAKING CHANGE**: easy to convert, but breaking anyway: it requires attention.
    We defined a deprecated 'ExpandedDims' that maps to `InsertAxes`, but it will be removed on the next release.
  * Graph/Node introspection: added `node.ConstantValue`, `node.IsConstantExpression`.
* Package `context`:
  * Fixed `ExecOnce`: it was missing the variadic args for the computation graph.
  * `InspectVariableInScope` and `InspectVariable` renamed to `GetVariable` and `GetVariableByScopeAndName`
    respectively. Alias to the older names left for compatibility (and marked as deprecated), but they
    will be removed in future versions.
* Package `tensors`:
  * Added `Tensor.Summary(precision int)` to pretty-print a summary of the values of a tensor, numpy-like.

## v0.14.0 - 2024/10/24

* Package `context`
  * New `VariableWithValueGraph` to create/get a variable with value set to the graph value (Node).
  * New `IterVariables` and `IterVariablesInScope` that use the new go 1.23 iterators.
* New directory `ui` with various front-ends for displaying training progress, plots, etc.
  * **BREAKING CHANGE**: Refactored all UI tools under `ui` directory. It only requires changing the import, the APIs are not changed.
  * New package `fyneui`, a window based training UI built using Fyne.io (EXPERIMENTAL)
* Package `commandline`:
  * `ParseScopeSettings` now allows parsing settings from a text file.
  *  Fixed `SprintScopeSettings` for scoped hyperparameters.
  *  Added `SprintModifiedScopeSettings` to enumerate only hyperparameters set on the command line.
* New package `cosineschedule`, refactored from `optimizer` package.
  * Added handling negative values for the hyperparameter `cosine_schedule_steps`: they set the period of the cosine schedule
    as fractions of the total number of steps being trained.
* Package `train`:
  * Extensions to `Dataset` interface through additional interfaces.
  * Added optional `IsOnwershipTransfer() bool` that allows a Dataset to specify it should maintain ownership of the
    yielded tensors.
* Updated `gopjrt` v0.4.4 with the static XlaBuilder library, and experimental support for Apple/Metal.

## v0.13.0 - 2024/10/07

* Package `initializer`
  * All random initializer (`RandomUniformFn`, `RandomUniformFn`, `RandomNormalFn`, `GlorotUniformFn`, `XavierUniformFn`)
    changed to take the context as a parameter, instead of `initialSeed`.
  * The `initialSeed` is instead read from the hyperparameter `initializer.ParamInitialSeed` ("initializer_seed")
    and default to `initializer.NoSeed` (0), which means the seed is randomly started.
* Added learnable rational functions (ml/layers/rational): can be used for activations or as univariate learnable
  functions for KAN.
  * Added rational notebook to generate initial values with approximations to arbitrary univariate functions.
* Package `graph`:
  * Added `ConstCachedTensor` to allow caching of constant tensors.
  * Fixed gradient of `Where` when operands are broadcast.
  * Added `ConsecutiveDifference`, `SliceAxis`, `BitsCount`, `IsFinite`.
* Package `context`:
  * Added `model.ExecOnce` and `model.ExecOnceN`.
  * `model.GetParamOr` now returns the default value for a hyperparameter, if it is set to nil.
* Package `train`:
  * Added `GetTrainLastStepVar` with information about last step of training: used for setting up various schedules.
  * Added `ResetComputationGraphs` to allow the trainer to recreate computation graphs, if hyperparameters change in the middle
    of training -- for training with very different schedules, for instance with freezing variables.
* Added `initializer.BroadcastTensorToShape`: to allow variables to be initialized with a base value that is broadcast
  to each variable shape requested.
* Package `optimizer`
  * Added `MonotonicProjection` to project values (usually variables) to a monotonically increasing values, with a margin.
  * Added `ParamClipNaN` to prevent NaNs going into gradient updates.
* Added `regularizers.ConstantL1`
* Added `data.NewConstantDataset` with a dummy dataset that can be used when training a model that generates
  its own input and labels.
* Package `kan`:
  * Discrete-KAN:
    * Added separate (per input) split points.
    * Added support for hyperparameter configured split points.
    * Added monotonic projection of split points.
    * Added ConstantL1 regularizer for control points.
    * Added various types of schedules for smoothness: cosine, linear, exponential.
    * Added normal distribution based perturbation.
    * Added input grouping.
  * Added GR-KAN (Rational Functions)
  * Added PWL-KAN (Piecewise-Linear) with `kan.New().PiecewiseLinear()`.
* Fixed OGBN-MAG GNN tests and demo.

## v0.12.0 - 2024/09/23

* Updated dependency to gopjrt v0.4.0
* Added package `ml/data/downloader` for parallel downloads, with support for authentication tokens.
* Added package `ml/data/huggingface` to download and load HuggingFace models into tensors.
* Removed dependency to gonb/common. Added package `types/xsync` with the required synchronization constructs.
* Added `Shape.Dim(axis)` as a shortcut, where `axis` can use negative values.
* Package `graph`:
  * `Scalar()`, `AddScalar()`, `MulScalar()`, `DivScalar()`, ... are now generic, and take as input any non-complex
    number type, for improved convenience.
  * Added `ShapedLowerTriangular()`, `TakeLowerTriangular()` and `TakeUpperTriangular()`
* Added `activations.Gelu` and `activations.GeluApproximate`
* Added `Erf`, the "error function", used when integrating the normal distribution, and its gradient.
* Better Discrete-KAN support: configurable by hyperparameters.

## v0.11.3 - 2024/08/29

* Immediately free accelerator (GPU) memory, where possible -- as opposed to waiting for the garbage collector.
  * This impacts the train.Loop and train.Trainer: they both immediately finalize the inputs and labels after use.
* Fixed nil point exception, where initializer was not properly set if value of a variable was loaded from a checkpointHandler.
  * This impacted when restarting training with batch normalization.
* Fixes to the notebooks: some small things were broken on the v0.11.0 transition; large speed-up with v0.11.1 fixes.

## v0.11.2 (was v0.11.1) - 2024/08/28

* Added support for `dtypes.BFloat16`.
* Added `tensors.FromScalar`
* Updated to gopjrt v0.3.0
* Package `graph`:
  * Added `ExecOnce` and `ExecOnceN`
  * Added `CumSum`
  * `ConvertDType` to the same dtype is now a no-op.
  * Added `LogicalAll` and `LogicalAny`
  * Added `DynamicSlice` and `DynamicUpdateSlice`
* Package `backend`:
  * Added `DynamicUpdateSlice`, `DynamicSlice`, `ReduceAnd` and `ReduceOr`.
* Package `tensors`:
  * Fixed race condition `Tensor.DonateBuffer`.
  * Fixed unnecessary copying of tensor data in `Tensor.MaterializeOnDevices`
* Small fixes to documentation.

## 0.11.0 BREAKING CHANGE: Multi-Backend support; Added XLA/PJRT support (with gopjrt); meaningful speed ups; No more C code (all goes through gopjrt)

* MAJOR REFACTORING. Many breaking compatibility changes -- it would be a major release number change, if it were > v1 already.
* New package `backends`: no GoMLX can support different backends -- but for now only xla is implemented.
  * Sub-package `xla` implements the XLA/PJRT version, based on [`github.com/gomlx/gopjrt`](github.com/gomlx/gopjrt) project.
* Package `tensors':
  * `tensor` -> `tensors`, more inline with other package names, and allow one to use `tensor` as a variable name.
  * Now there is only one `Tensor` type (not an interface), that manages local and on-device storage.
  * Local storage using Go
  * On-device storage now using generic `backends.Backend` api.
  * Improved testing using xla, greatly simplified.
* Package `graph`:
  * Added support for donated tensors for execution.
  * Added Nodes to introspect nodes of the graph -- e.g.: investigate the largest nodes if one is running out of memory.
  * Updated `OneHot` to use `Where`.
  * Added `GrowLeft`, `GrowRigth`, `Infinity`, `LogSoftmax`, `MaskedLogSoftmax`
  * `BroadcastToDims` and `BroadcastToShape` will automatically expand x to match.
  * `AdjustAxisToOperandRank` made public.
* Package `layers`:
  * Added sub-package `fnn` for a simplified Feedforward Neural Networks implementation.
  * Added sub-package `kan` for Kolmogorov–Arnold Networks, and Discrete-KAN.
    * Included bspline GoMLX implementation.
  * Added sub-package `regularizers` with automatic regularizer configuration. Layers `Dense`, `DenseWithBias` and `kan` use it by default.
  * Added sub-package `activations` -- just a refactor of the code already in layers.
  * Added sub-package `batchnorm`: refactored out batch normalization code.
    * Added `batchnorm.AveragesUpdate` to update the average of the means and variances used for normalization.
      Also connected it to evaluation in plots libraries.
* Package `initializer`:
  * Added `XavierFn` initializer.
* Package `losses`:
  * Fixed `CategoricalCrossEntropyLogits` and `SparseCategoricalCrossEntropyLogits`.
  * Added `MakeHuberLoss`
* Package `metrics`:
  * Fixed
* Package `exceptions` moved to a separate repository in [`github.com/gomlx/exceptions`](github.com/gomlx/exceptions).
* Package `slices` renamed to `xslices`, not to mix up with the new standard pacakge `slices`.
* Package `tensors/image` renamed `tensors/images`.
  * Added all numeric dtypes support; Added conversion tests to all types.
  * Added support to `dtypes.Float16`.
* Package `context`
  * Renamed `model.NewScope` to `model.New`.
  * Added `Variable.Reset`: reset a variable, to be reinitialialized.
* Package `checkpoint`: added `ExcludeParams` and `ExcludeAllParams`.
* Package `plots`
  * Added `Point.Short` for short-name of metrics in saved metrics.
* C/C++ code:
  * Completely removed, all C/C++ dependencies are in `gopjrt` project now.
  * Removed reference to AOT compilation, see #52.
* Added command-line tool `gomlx_checkpoints` to introspect checkpoint.
* Added `cmd/run_coverage.sh`.

## 0.10.0 - 2024/06/12

* `types.shapes` package:
  * **Added support for `Float16` training -- tested with GNNs.**
    * Up-precision metrics dtypes if they are `Float16`.
    * Allow arbitrary dtype for `Adam` optimizer -- it requires at least `float32`, even if the model runs on `float16`.
    * DType dependent `epsilon` values for `Softmax` and `Adam` -- current values would lead to `NaN` with `float16`.
    * Added `DType.IsFloat16` to check for `Float16` or `BFloat16` (not yet well-supported).
  * Added support for `Int8`, `Int16`, `Uint8` and `Uint16`.
  * Renamed `UInt{X}` to `Uint{X}` and added a deprecated alias to the old form (so it still compiles).
* Added logging of time to build and compile graph. Last version improved a lot the execution time, but slowed the compilation.
* Scope.Variable:
  * Fixed `Variable.SetValueGraph` when the shape changes. Improved some documentation.
  * Fixed `Variable.SetValuePreservingOld` when shapes change.
  * Fixed checking of loaded variables -- that they are not newly created.
* Package `optimizer`:
  * Fixed optimizer constructor `FromScope` to allow further configuration of the optimizer by setting other hyperparameters into context.
  * Added hyperparameter `clip_step_by_value`, a clip by value applied to gradient updates.
  * `Adam` optimizer: `"clip_step_by_value", "adam_epsilon", "adam_dtype"` hyperparameters support.
  * **`MustOptimizerByName` now takes also the context for the optimizer hyperparameters.** -- this breaks the API.
* Package `checkpoint`:
  * Allow adding variables to exclude from saving after checkpoint is created -- for newly created variables
* Added `slices.CloseToEpsilon` to easily customize tests.
* `Scatter` doesn't assume indices are sorted or unique.
* Plotly training plots: added `WithCustomMetricFn` for custom metrics and `ScheduleEveryNSteps`.
* Added OGBN_MAG GNN example:
  * Including Layer-Wise Inference.
* Package graph:
  * Added `Shift`, `ShiftLeft`, `ShiftRight`, `ShiftWithScalar`, `ShiftWithValue`.
* Dummy package for xla.AOT and xla.StableHLO APIs enabled when using "google3" build tag: this allows the dependency
  to the corresponding C++ code to be dropped. (Thanks @tdegris).
* Removed xla.AOTExecute: see issue #52

## 0.9.1 - 2024/04/19

* XLA integration:
  * Added "SKIP_ABSL_INITIALIZE_LOG", for conflict cases, while https://github.com/abseil/abseil-cpp/issues/1656 is
    not solved.

## 0.9.0 - 2024/04/18

* Binary GOMLX+XLA distribution:
  * Now requires package `libnccl > 2.21` to be installed.
  * Updated to CUDA version `12.3` and Cudnn `8.9`.
  * Newer version GPU performance measured on a GNN model improved significantly (In one model the median train step went from 160ms to 110ms).
    On CPUs measured on the "CSI Adult" dataset remained the same.
* Open Graph Benchmark OGBN-MAG dataset support and example models (FNN and GNN).
  * Added sampler library.
* Package `graph`:
  * added `MirroredLog1P`.
  * Functions that take masked inputs are being renamed to use a "Masked" prefix (e.g.: `MaskedReduceSum`,
    `MaskedReduceMean`, `MaskedReduceMax`, `MaskedReduceAndKeep`).
  * Added `MaskedReduceMean`.
  * Added `IdentityWithCustomGradient`, to allow for manual tweaks to the gradient.
  * Fixed for special case of gradient on `broadcastInDimVJP`.
* Package `context`:
  * added `Manager()` accessor method.
  * added `SetParams` to set various parameters at once.
  * renaming name of parameters to be prefixed with "Param".
* Package `context/initializer`:
  * added `GlorotUniformFn`
  * random initializer use zeros for non-float variables by default (as opposed to crash)
  * default initializer now matches Keras (random uniform from `[-0.05, 0.05]`).
* Package `context/checkpoint`:
  * added `ExcludeVarsFromSaving` to allow preventing saving large static variables.
  * fixed issue with lazy-loading of variables.
* Package `shapes`:
  * Added `Check()` and `Assert()` to check for both, dtype and dimensions.
  * Added `EqDimensions()` to compare dimensions.
  * `Make(dtype, dimensions...)` now makes a copy of the `dimensions` slice given.
* `exceptions`: refactoring to use separate package `github.com/gomlx/exceptions`.
* Package `layers`:
  * Added `...FromScope` family of functions, that apply layers according to parameters set in the context:
    `ActivationFromScope`, `DropoutFromScope`, `NormalizeFromScope` and `MaskedNormalizeFromScope`.
  * `LayerNormalization`: fixed shaping bug, and renamed `scale` to `gain`, more aligned with [original paper](https://arxiv.org/pdf/1607.06450v1.pdf)
    * **This will break previous models using LayerNormalization!**: this is not taken lightly, but as it is, it
      is wrong and depending on the shape it may be adversely affecting some models.
  * `LayerNormalization`: added `Mask` support; added defaults from context parameters.
  * `DropoutStatic`: Dropout api where one can pass a static dropout rate as a Go float.
  * `AddL2RegularizationStatic`: Add L2 regularization on values, where the amount of regularization is static.
* Package `optimizer`:
  * Added `CosineAnnealingSchedule.FromScope`. New `MinLearningRate` is 0.0 (same used in Keras).
* Package `losses`:
  * Added support for `weights` and `mask`.
* Package `ml/data`:
  * Renamed `Map` -> `MapWithGraphFn`: to make it explicit that the transformation happens in accelerator.
  * Added `Map`: a map function to a dataset that runs in host (as opposed to in accelerator/XLA).
  * Added `Freeing`: a dataset wrapper that frees inputs and labels in between each call to `Yield`: to control GPU
    memory usage. It replaces `loop.FreeInput()`
* Package `commandline`:
  * `AttachProgressBar` now displays a continuously updated table with metrics generated during training.
    This only works in the commandline (not in notebooks).
  * Asynchronous display of updates: it works better with very fast training loops or if running
    over a slow terminal connection (network).
  * Added `CreateScopeSettingsFlag` and `ParseScopeSettings`.
* Package `plots`, `margaid` and `plotly`:
  * Added `margaid.Plots.PlotEveryNSteps`.
  * Remove `margaid.Plots.Done`, no longer needed, as closing of writing file is done automatically at the end of the
    training loop.
  * Added Plotly plots.
* Ahead-Of-Time compilation:
  * Not yet working, and actually broken. This still requires some XLA hacking to get right (if at all possible).

## 0.8.0 - 2023/11/28

* DType and Tensors:
  * Added support to Go's `int64` -- breaks compatibility because DType Int64 when converted back to Go becomes `int64`
    and not `int`.
  * Renamed Local.Flat -> Local.FlatCopy : not to be mixed with LocalRef.Flat (which is not a copy).
* C++ code integrating with XLA:
  * Enable copy elision -- which makes `std::move` not necessary.
  * Temporarily copied `xla/mlir/utils` library to `deps/xla_mlir`, since it is not available in all XLA distributions.
* Package `context`:
  * Added `model.GetParamOr` and `model.GetGraphParamOr`: it uses generics to cast to the desired type, and allowing a default value to be returned.
  * Added `Scope.DeleteVariable` and `Scope.DeleteVariablesInScope`.
* Package `checkpoint`:
  * Added recovery of some basic types (numeric and slices) when loading params from Json.
  * Added unique incrementing id to checkpoint file names.
* Package `exceptions`: special case runtime panics to preserve its stack-trace.
* Package `train`:
  * `Loop` automatically sets LoopStep to context's "global_step" parameter.
  * Models (e.g.: unsupervised) can return `nil` for predictions.
* Package `optimizer`:
  * Added `GetGlobalStep`.
  * Interface now include `Clear(scope)` to clear all variables used by an optimizer --> this also breaks
    compatibility for any custom optimizer, unfortunately.
    But if it broke you, it should be a very easy fix, since most optimizer use a fixed scope for its variables, and
    `Scope.DeleteVariablesInScope` will do the job.
  * Added `DeleteGlobalStep`.
* Package `context`: Added `Scope.EnumerateVariablesInScope()` method.
* Package `graph`:
  * Added optional `reduceAxes` parameter to `L2Norm` and `L1Norm`.
  * Added `L2NormSquare`, `L2Normalize` and `L2NormalizeWithEpsilon`.
* Package `nanlogger`: added `AttachToTrainer`; improved docs.
* Package `margaid`:
  * automatic ending plot when loop finishes.
  * option to plot evaluation losses separately from training losses -- for when they include different terms.
* Example "Dogs vs Cats":
  * Added Byol (Bootstrap Your Own Latent) regularized models.
  * Added support for generating pairs of images for BYOL model.

## v0.7.2 - 2023/10/27

* Fixed C/C++ mismatching malloc/new/new[] and free/delete/delete[].
  * Formatted C/C++ code using clang-format.
* Increased static size threshold for string memory leak test.
* Small StableHLO support improvements.
* Fixed and updated devel docker ('janpfeifer/gomlx_devel:latest').

## v0.7.1 - 2023/10/26

* Fixed search of CUDA paths under /usr/local.
* Fixed(?) XLA ShapedBuffers issue causing spurious crashes after update.
* JupyterLab docker image uses gomlx_xla C library from local disk (as opposed to downloading it).

## v0.7.0 - 2023/10/25

* Update OpenXLA/XLA dependencies:
  * Updated `devel/Dockerfile` with fixed dependencies, and better instructions to work around Bazel cache.
  * Fixed several build breaking issues intersecting XLA and CUDA.
  * Added automatic finding of CUDA directory (for `libdevice.10.bc` file).
* Oxford Flowers 102:  Added support for GoNB widgets; Improved image `Generator`.
* Fixed rare race-condition with GC and CGO.
* Minor typos and reformatting (no execution code change).
* Added various badges to README.md.

## v0.6.0 - 2023/08/07

* FFT, RealFFT, InverseFFT and InverseRealFFT operations.
  * Added a small notebook demo for FFT.
* Added Complex/Imag/Real/Conj operations to manipulate complex numbers (and their gradients).
* Added support for complex numbers for ConvertType. Defined gradient for ConvertType.
* Added Complex128 and Complex64 dtypes support.
* Added "spacers" (like "*" for axis ranges) and `AxisElem()` for `Slice()`.
* Package `examples/notebook/gonb/margaid`: Added `Plots.AddValues` and `Plots.PlotToHTML`;
  Fixed `Plots` returned by `New()` to be linear scale by default.
* Included build of tcmalloc (`gperftools`) from the `c/` directory, when building `libgomlx_xla.so`.
  Still the `libtcmalloc.so` is needed in runtime.
  A copy is included in the `gomlx_xla.tar.gz` package (under `lib/gomlx`) and can be copied from there if needed.
  This enables build for Macs — see #23.

## v0.5.0 - 2023/07/10

* Error handling revamp: using `panic` to report errors — it works as exceptions. This is a very large change
  affecting most of the code.
* Added `NewManager`, a simpler interface to create a `Manager` object with defaults.
* Added `margaid.NewDeafult`, simplifying adding of plots for the default cases.
* Examples:
  * UCI-Adult: replaced `adult.Dataset` to the much simpler and powerful `data.InMemoryDataset`.
* Remove `tensor.Local.Data()`: now all access is done throw the `tensor.Local.AcquireData()` and release, to
  prevent a race condition with the garbage collector.
* Update of XLA C++ library.

## v0.4.1

* Diffusion example: Added conditioning on flower type; Improved documentation; several other small improvements.
* NanLogger: added tool to report back (with stack trace and scope) on the occurrences of NaN/Inf in the computation
  graph.
* Checkpoints: added `Handler.LoadedVariables()` method for inspection of loaded checkpointHandler.
* Bug fixes:
  * RandomNormal: fixed rare numerical issues in RandomNormal, that would generate -Inf.
  * Scope: some rare condition on feeding variable values to executor.
  * InMemory dataset: handling cases where dataset returns the same tensor as input and label.
* Slices: refactored `IotaSlice()` to `Iota[T number]()`.

## v0.4.0

* Models: Diffusion example model (working draft); added Kernel Inception Distance (KID) metric implementation.
* Scopes: added `model.NumParameters()`, `model.Memory()`, `model.RandomUniform`, `model.RandomNormal`,
  `model.RngStateWithSeed` and `model.RngStateReset`.
* Random numbers revamped, making graph purely functional. Also, 'model.Scope' provides
  the facilities to carry around random number generator state.
* Added ops: `ArgMax`, `ArgMin`, `ExpandLeftToRank`, `RandomUniform` and `RandomNormal`.
* Datasets: `InMemoryFromData` (for testing); `Normalization()` returns mean and standard deviation for dataset;
  `Map()` creates new dataset that maps a function to wrapped dataset; `Take(n)` to take n elements from a dataset.
* Layers: Added `layers.Activation` that takes the activation type as a string (easy to plug to a flag).
* Metrics: added context as the first parameter to `metrics.BaseMetricGraph`.
* Plots (margaid): added support for saving and restoring points (when continue training); optional log-scale plots;
  allow for arbitrary rate of updates; added support for loading data from multiple models.
* Losses: added `losses.MeanAbsoluteError`.
* Optimizers: added `optimizer.GetGlobalStepVar`.
* Training loop (`train.Loop`): added `MeanTrainingStepDuration()`; check for infinity and "nan" losses -- training
  is immediately interrupted with an error.
* Added to slices package: `Flag()`, `At()`, `Last()`, `Copy`.
* Force download of the correct version of the C++ library in the Jupyter docker -- this
  prevents Docker cache using an older version.
* Improved error messages in some cases.
* Tensors: added new dtypes `UInt32` and `UInt64`; changed return type of `tensor.FromAnyValue()` to `tensor.Tensor`.

## v0.3.1

* DogsVsCats: added inception model type; fix of metrics types for plotting.
* BatchNormalization: differentiable inference code; added Trainable() support.
* Fixed notebooks broken with v0.3.0 changes.
* Skip plotting batch loss (we keep the moving average of the batch loss though).

## v0.3.0, 2023-06-01

* Inception V3 model: including downloading pre-trained weights and various configurations.
* Tensors: added Load, Save for Local tensors.
* Added HDF5 format support for loading values.
* Skip evaluation during test of demos.
* Fixed dogsvscat demo's inconsistent mixed datasets issue, by yielding a correct spec.
* Added SumPool and MeanPool
* Changed API for defining images channels axis configuration (in pooling and convolution operations).

## v0.2.1, 2023-05-20

* Tensors: clean up, fixed memory race (with Go's GC not knowing about and C++ pointers), improved
  docs and test.
* Created tests from the Adult, Cifar, "Dog vs Cats" and Imdb demos.

## v0.2.0, 2023-05-18

* Added Oxford Flowers 102 Dataset example (no model yet).
* Added Datasets tools: Parallel (improved), Batch, InMemory.
* Added ops: GatherSlices (and its gradient), EinsumAxes, MaxScalar, MinScalar, ExpandAndBroadcast.
* Added Interpolate operation -- for series/image/videos resizing.
* Added support for int32 (`shapes.I32`) and uint8 (`shapes.UInt8` or `shapes.U8` for short).
* Added Set[] to `types` package.
* Added `types/tensor/image` with image conversion tools to/from tensors.
* Added Serialize and Deserialize for `tensor.Local` and `Shape`.
* Fixed issue with `tensor.Device` not using the correct clientId.

## v0.1.1, 2023-04-29

* Small fixes to example notebooks.
* Added documentation to the various dataset libraries.
* Renamed release asset not to include the version name to simplify downloading the latest one.
* Updated `docker/jupyterlab` for the new release.

## v0.1.0, 2023-04-28

* Updated OpenXLA/XLA dependency to the current at 2023-04-28.
* Added `docker/devel` for development and building the Go/C++ bridge library.
* Changed `Exec.Call` method to return an error directly.
* Added `docker/` subdirectory.
* Added `docker/jupyterlab`: docker that includes JupyterLab and GoNB for quick getting started. Available in [janpfeifer/gomlx_jupyterlab](https://hub.docker.com/repository/docker/janpfeifer/gomlx_jupyterlab/general) for now.
* Fixed various documentations.
* Tutorial clean up and added links.
* Fixed cache issue in `ParallelDataset`.

## v0.0.1

* Initial upload of experimental but functional GoMLX including examples.

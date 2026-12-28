# GoMLX `layers` Package Reference

This table maps common machine learning layers and functions from `ml/layers` and its sub-packages to their PyTorch equivalents.

| GoMLX Function/Object | Description | PyTorch Equivalent |
|---|---|---|
| **Feed-Forward, Linear & Embedding Layers** (`ml/layers`, `ml/layers/fnn`) | | |
| `fnn.New(scope, x, hiddenSizes...)` | Creates a multi-layer perceptron (feed-forward neural network) with the given hidden sizes. Often includes optional normalization, dropout, etc. depending on the scope settings. | `torch.nn.Sequential(torch.nn.Linear(...), ...)` |
| `layers.NewDense(scope, x, outputDims...)` | Builder for a single dense (linear) layer (`WithBias`, `WithLayout`, `WithActivation`, `WithRegularizer`, `WithQuantizedMatmul`, `CurrentScope`, `Done`). Automatically dispatches pre-quantized weights (`model.Quantization`) to `nn.QuantizedDense`. *(Replaces deprecated `layers.Dense`, `DenseWithBias`, `DenseWithLayout`.)* | `torch.nn.Linear(in_features, out_features, bias=...)` |
| `layers.Embedding(scope, indices, dtype, vocabSize, dim)` | Embedding lookup table. Automatically dispatches quantized or packed sub-byte tables to `nn.QuantizedGather`. | `torch.nn.Embedding(vocabSize, dim)` |
| **Activations** (`ml/layers/activation`) | | |
| `activation.Apply(type, x)` | Applies an activation function specified by an `activation.Type`. | `torch.nn.functional.<activation>(x)` |
| `activation.Relu(x)` | Applies Rectified Linear Unit activation. | `torch.nn.ReLU()` or `torch.nn.functional.relu(x)` |
| `activation.Relu2(x)` | Applies Squared ReLU activation (`max(x, 0)^2`, aliased as `"squared_relu"`), dispatching to `compute.ActivationRelu2` with decomposed fallback. | `torch.nn.functional.relu(x).square()` |
| `activation.Sigmoid(x)` | Applies Sigmoid activation. | `torch.nn.Sigmoid()` or `torch.nn.functional.sigmoid(x)` |
| `activation.Tanh(x)` | Applies Hyperbolic Tangent activation. | `torch.nn.Tanh()` or `torch.nn.functional.tanh(x)` |
| `activation.Swish(x)` | Applies Swish activation (`x * sigmoid(x)`). | `torch.nn.SiLU()` or `torch.nn.functional.silu(x)` |
| `activation.Gelu(x)` | Applies Gaussian Error Linear Unit activation. | `torch.nn.GELU()` or `torch.nn.functional.gelu(x)` |
| `activation.Softmax(x, axis)` | Applies Softmax activation along the specified axis. | `torch.nn.Softmax(dim=axis)` |
| **Convolutional Layers** (`ml/layers`) | | |
| `layers.Convolution(scope, x)` | Builder for a convolutional layer (1D, 2D, or 3D inferred from input shape). Use chained methods (e.g., `Filters(n)`, `KernelSize(k)`) and call `Done()` to build. | `torch.nn.Conv1d`, `torch.nn.Conv2d`, `torch.nn.Conv3d` |
| `layers.Conv2D(scope, x, filters, kernelSize, strides, padding)` | Shorthand for a 2D convolution. | `torch.nn.Conv2d` |
| **Normalization Layers** (`ml/layers/norm`) | | |
| `norm.BatchNorm(scope, x, axis)` | Batch Normalization. Use chained methods and `Done()`. The `axis` specifies the feature dimension. | `torch.nn.BatchNorm1d`, `torch.nn.BatchNorm2d`, `torch.nn.BatchNorm3d` |
| `norm.LayerNorm(scope, x, axes...)` | Layer Normalization applied over `axes`. Supports `WithDType(dtype)` (explicit variable dtype) and `WithNormalizationDType(dtype)` (defaults to `Float32` for `Float16`/`BFloat16` inputs). Finish with `Done()`. | `torch.nn.LayerNorm` |
| `norm.RMSNorm(scope, x)` | Root Mean Square Normalization (default axis `-1`, override with `WithNormalizationAxes(axes...)`). Supports `WithScale`, `WithScaleOffset`, `WithEpsilon`, `WithDType`, and `WithNormalizationDType` (defaults to `Float32` for `Float16`/`BFloat16` inputs). Finish with `Done()`. | `torch.nn.RMSNorm` |
| **Regularization / Dropout** (`ml/layers/regularizer`) | | |
| `layers.Dropout(scope, x, rate)` | Applies dropout to the input with the given rate (probability of dropping an element). Behavior depends on the scope's phase (training vs inference). | `torch.nn.Dropout(p=rate)` |
| `regularizer.L2(amount)` | Returns an L2 regularizer penalty constructor. | `weight_decay` parameter in `torch.optim` |
| **Other Advanced Layers & Models** (`ml/layers/kan`, `ml/layers/lstm`, `ml/layers/attention`, `ml/zoo/transformer`) | | |
| `kan.New(scope, x, hiddenSizes...)` | Kolmogorov-Arnold Network block. Uses spline-based learned activation functions instead of fixed ones. | (No direct equivalent, custom implementation required) |
| `lstm.New(scope, x, hiddenSize)` (`ml/layers/lstm`) | Long Short-Term Memory recurrent layer (supports peephole connections, bidirectional, ragged sequences, dynamic sequence/batch shapes, and optional `UseWhileLoop(bool)` for O(1) graph size on inference). | `torch.nn.LSTM` |
| `attention.MultiHeadAttention(scope, query, key, value)` | Multi-Head Attention layer (supports GQA, RoPE, KV-cache, sliding window, output gating, dynamic shapes). Builder pattern, finish with `Done()`. | `torch.nn.MultiheadAttention` |
| `linear.GatedDeltaNet` / `linear.GatedDeltaProduct` / `linear.DeltaNet` / `linear.GLA` / `linear.Simple` / `linear.Core` (`ml/layers/attention/linear`) | Linear attention & SSM family (Simple, Mamba-2/SSD scalar decay, GLA channel-wise decay, DeltaNet, Gated DeltaNet, Gated Delta Product with `m` Householder updates per token and `RMSNormGatedGroup`, KDA). Builder pattern (`Done()` / `DoneWithState()`) and stateless `Core`. | Flash Linear Attention (`fla`) |
| `transformer.New(...)` (`ml/zoo/transformer`) | Configurable transformer model supporting `ArchitectureStandard`, `ArchitectureGemma`, `ArchitectureGemma3`, `ArchitectureGemma4`, `ArchitectureQwen35` (hybrid Gated DeltaNet + gated attention), `ArchitectureMuseGlimmer` (iRoPE, gated attention, scaleless embed/QK RMSNorm, logit pre-scaling), and `ArchitectureDory2` (looped / elastic-depth hybrid Gated Delta Product + NoPE attention + `MLPLayer` squared-ReLU with AdaLN/adapter loop conditioning, `per_loop`/`last_loop` KV caching, and self-speculative `LoopDrafter` with `LinearStateConfig.HistorySlots` / `CallOptions.LinearStateCommitIdx` lossless rollback and optional `WithConfidenceThreshold` dynamic draft length), with `WithNormDType`, `kvcache.KVCache` (including linear recurrent/conv states), `OnlyLastTokenLogits`, `PrefillPruneConfig` (`WithPrefillPruning`, `WithPrefillPruneLayer`, `PrefillPruneLayer()`), and `ForwardWithHiddenStates` / `CaptureHiddenLayers` for speculative drafters. | HuggingFace `PreTrainedModel` |
| `generate.New(modelFn)` (`ml/zoo/transformer/generate`) | Autoregressive text generator (`WithKVCache`, `WithDonateStore`, `WithDrafter` / `generate/draft` speculative decoding with lossless verification, `draft.TokenDrafter` + `KVCacheLinearVerifyModelFn` hybrid linear-state rollback, & `LastDraftStats`, per-request `Generate` + `DecodeOptions` with target & speculative drafter KV-cache prefix caching via `InitialKVCache`/`InitialPosition`/`OnFinalKVCache`/`OnKVCacheCheckpoint` and `InitialDraftKVCache`/`InitialDraftPosition`/`OnFinalDraftKVCache` for `draft.KVCacheDrafter` — `InitialDraftPosition` must match `InitialPosition` and multi-chunk prefill resets the drafter if non-final chunks discard hidden states — optional side-input `WithTeacherTokens` / `VerifyTeacherForced*` + `LastTeacherPredictions` / `LastTeacherStats`, greedy / temperature / top-k / top-p / beam search, `Decode`, `GenerateStreaming`). | `model.generate(...)` |
| `dflash.New(scope)` / `dflash.NewDrafter(m)` (`ml/zoo/transformer/dflash`) | DFlash & DFlash2 block-diffusion speculative draft model (target hidden-state fusion + persistent KV injection, DFlash2 grouped dynamic causal convolutions, low-rank candidate selector, optional shared embeddings/LM head) implementing `draft.Drafter`, `draft.FixedContextHiddenDrafter`, and `draft.KVCacheDrafter` (`KVCacheConfig`, `ContextLen`, `IsSliceable` with `contextLen <= SlidingWindow` bound before ring-buffer wrap, `CompactSeqLen`, `TargetSeqLen` with `SlidingWindow + 2*BlockSize` padding, `ExtractKVCache`, `RestoreKVCache`). | `DFlash2DraftModel` |
| **Stateless Fused Primitives** (`ml/nn`) | | |
| `nn.Dense(x, weight, bias, layout, act...)` | Stateless linear projection with optional fused activation, auto-falling back to decomposed graph ops. | `torch.nn.functional.linear` |
| `nn.LayerNorm(x, axes, eps, gamma, beta, mask)` | Stateless LayerNorm using `FusedLayerNorm` / `FusedLayerNormVJP` when unmasked and supported. | `torch.nn.functional.layer_norm` |
| `nn.RMSNorm(x, gamma, axes, eps, gammaOffset, normDType)` | Stateless RMSNorm using `FusedLayerNorm` with `RMSNorm: true` when supported. | `torch.nn.functional.rms_norm` |
| `nn.RoPE(x, cos, sin, config)` | Stateless Rotary Position Embedding using `FusedRoPE` (with single-kernel inverse VJP) when supported. | — |
| `nn.QuantizedDense(x, weight, bias, cfg, act...)` | Quantized linear projection (`QuantLinear`, `QuantNF4`, `QuantFP4` E2M1/NVFP4, `QuantGGML`, optional pre-quantized `XQuantization` & `OutputQuantization`), with streaming `FusedQuantizedDenseVJP` for QLoRA fine-tuning and decomposed GGML K-quant fallback. | `bitsandbytes` / `ggml` quantized linear |
| `nn.QuantizedGather(table, indices, quant)` | Quantized/sub-byte row lookup (`QuantNone`/nil, `QuantLinear`, `QuantNF4`, `QuantFP4`, `QuantGGML`, `PackedDType` for `Int2`/`Uint2`/`Int4`/`Uint4` packed in `Uint8`). | `ggml_get_rows` |
| `nn.FusedScaledDotProductAttention(q, k, v, layout, configs...)` | Stateless scaled dot-product attention (`FusedSDPAConfig`) using fused backend SDPA when available, with decomposed fallback. | `torch.nn.functional.scaled_dot_product_attention` |
| `nn.LinearAttention(q, k, v, layout, configs...)` | Stateless causal linear attention & (gated) delta rule (`LinearAttentionConfig`, `BSHD`/`BHSD`, all 6 variants incl. Gated DeltaNet) using `FusedLinearAttention` when supported, with chunkwise decomposed fallback. | — |
| **Parameter-Efficient Fine-Tuning** (`ml/layers/peft`) | | |
| `import _ "github.com/gomlx/gomlx/ml/layers/peft"` | LoRA fine-tuning meta-layer via post-linear hooks. Configure via scope/store parameters (`peft_adapter`, `peft_rank`, `peft_target_modules`). Freezes base weights automatically. | HuggingFace PEFT / `peft.LoraConfig` |
| `peft.New(scope, x, weight, bias)` | Low-level / manual construction of a LoRA projection around existing weights. Finish with `Done()`. | `peft.tuners.lora.Linear` |
| `layers.RegisterPostLinearHook(priority, hook)` | Registers a lifecycle hook executed after linear projections in `fnn`, `layers.Dense`, and `attention`. | PyTorch forward hooks |
| **Losses** (`ml/train/loss`) | | |
| `loss.MeanSquaredError(labels, predictions)` | Computes the mean squared error loss. | `torch.nn.MSELoss()` |
| `loss.MeanAbsoluteError(labels, predictions)` | Computes the mean absolute error (L1) loss. | `torch.nn.L1Loss()` |
| `loss.BinaryCrossentropyLogits(labels, logits)` | Computes binary cross-entropy loss from logits. | `torch.nn.BCEWithLogitsLoss()` |
| `loss.SparseCategoricalCrossEntropyLogits(labels, logits)` | Computes categorical cross-entropy where labels are sparse integers. | `torch.nn.CrossEntropyLoss()` |
| `loss.CategoricalCrossEntropyLogits(labels, logits)` | Computes categorical cross-entropy where labels are one-hot encoded. | `torch.nn.CrossEntropyLoss()` |
| **Optimizers** (`ml/train/optimizer`) | | |
| `optimizer.StochasticGradientDescent(scope)` | Simple SGD optimizer. Configured via scope hyperparameters. | `torch.optim.SGD` |
| `optimizer.Adam(scope)` | Adam optimizer. Configured via scope hyperparameters. | `torch.optim.Adam` |
| `optimizer.AdamW(scope)` | Adam optimizer with weight decay. | `torch.optim.AdamW` |

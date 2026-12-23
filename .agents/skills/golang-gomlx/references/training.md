# GoMLX Training Loop, Checkpointing & PEFT/LoRA Reference

This reference covers model training with `ml/train`, checkpoint persistence with `ml/model/checkpoint`, and Parameter-Efficient Fine-Tuning (PEFT / LoRA) with `ml/layers/peft`.

---

## 1. Training Loop (`github.com/gomlx/gomlx/ml/train`)

- **`train.Trainer`**: Orchestrates the model function, loss function (`ml/train/loss`, e.g., `loss.BinaryCrossentropyLogits`, `loss.SparseCategoricalCrossEntropyLogits`, `loss.MeanSquaredError`), and optimizer (`ml/train/optimizer`, e.g., `optimizer.Adam`, `optimizer.AdamW`, `optimizer.StochasticGradientDescent`, or `optimizer.FromStore(store)`).
- **Metrics (`ml/train/metric`)**: Passed as two slices to `train.NewTrainer` — one for training metrics and one for evaluation metrics (e.g., `metric.NewMeanBinaryLogitsAccuracy`, `metric.NewMovingAverageBinaryLogitsAccuracy`, `metric.NewSparseCategoricalAccuracy`).
- **`train.Loop`**: Drives iteration over `train.Dataset`s, invokes the `Trainer`, and runs lifecycle hooks:
  - `loop.OnStart(name, priority, fn)`
  - `loop.OnFirstStep(name, priority, fn)` (auto-deregisters after the first step)
  - `loop.OnStep(name, priority, fn)`
  - `loop.OnEnd(name, priority, fn)`

### Example Training Pipeline

See `examples/adult/demo` for a full end-to-end example.

```go
// Create an empty store for variables and hyperparameters.
store := model.NewStore()
store.SetParam("learning_rate", *flagLearningRate)

// Optional: attach a checkpoint handler to save/restore weights and hyperparameters.
checkpointHandler, err := checkpoint.Build(store).
	Dir(*flagCheckpointDir).
	Keep(3).
	Done()
if err != nil {
	return err
}

// Create dataset.
trainDS := CreateDataset(...)

// Define training and evaluation metrics.
meanAccuracyMetric := metric.NewMeanBinaryLogitsAccuracy("Mean Accuracy", "#acc")
movingAccuracyMetric := metric.NewMovingAverageBinaryLogitsAccuracy("Moving Average Accuracy", "~acc", 0.01)

// Create a train.Trainer: orchestrates running the model, computing gradients, applying the optimizer, and tracking metrics.
trainer := train.NewTrainer(
	backend, store, Model, loss.BinaryCrossentropyLogits,
	optimizer.FromStore(store),
	[]metric.Interface{movingAccuracyMetric}, // trainMetrics
	[]metric.Interface{meanAccuracyMetric},   // evalMetrics
)

// Create a standard training loop and attach callbacks.
loop := train.NewLoop(trainer)
commandline.AttachProgressBar(loop)
loophelpers.PeriodicallyCall(loop, 100, func() error {
	return checkpointHandler.Save()
})

// Run training up to the target global step.
trainSteps := model.GetRootParamOr(store, "train_steps", 1000)
_, err = loop.RunToGlobalStep(trainDS, trainSteps)
if err != nil {
	return err
}
```

### Checkpointing, Reproducible RNG & Inference Export
- **Checkpointing (`github.com/gomlx/gomlx/ml/model/checkpoint`)**: Save and restore all variables and hyperparameters in a `model.Store` with `checkpoint.Build(store).Dir(dir).Done()`. Also supports loading from embedded files (`FromEmbed(jsonStr, binBytes)`) for single-binary inference deployments, and CLI inspection/plotting via `cmd/gomlx_checkpoints`.
- **Portable Reproducible RNG**: Configure a specific counter-based PRNG algorithm on `model.Store` via `store.WithRNGAlgorithm(compute.RNGPhilox)` (or hyperparameter `rng_algorithm`: `"default"`, `"philox"`, `"three_fry"`, `"split_mix64"`, `"pcg"`, `"cha_cha8"`) and `store.SetParam(model.ParamInitialSeed, int64(42))`. `Store` maintains per-algorithm state variables automatically and migrates them across backends.
- **Low-memory Inference**: After loading a checkpoint for inference-only execution, call `exec.DonateStore()` on `model.Exec` to convert weights into shared backend constants and release store tensors immediately.
- **Exporting to `.onnx`**: Build with `-tags=onnx` and run with `GOMLX_BACKEND=onnx` to export a trained `model.Exec` via `github.com/gomlx/gomlx/ml/model/onnx.SaveToFile` (see [`backends` reference](./backends.md#exporting--loading-onnx-models-githubcomgomlxgomlxmlmodelonnx)).

---

## 2. Parameter-Efficient Fine-Tuning — PEFT / LoRA (`github.com/gomlx/gomlx/ml/layers/peft`)

GoMLX supports zero-code-change LoRA fine-tuning via post-linear hooks:

1. **Enable via blank import**:
   ```go
   import _ "github.com/gomlx/gomlx/ml/layers/peft"
   ```
   Importing `peft` auto-registers a post-linear hook (`layers.RegisterPostLinearHook`) that intercepts linear projections in `layers.NewDense` / `layers.Dense`, `fnn.Done()`, and `attention.MultiHeadAttention`.
2. **Configure via `store.SetParams` or CLI `-set` hyperparameters**:
   - `peft_adapter`: adapter sub-scope name (e.g., `"my_lora"`). Automatically freezes base weights and creates trainable low-rank `A` and `B` adapter variables under `<scope>/<adapter>/`. Setting `"off"` freezes base weights without adding adapters.
   - `peft_rank`: LoRA rank $r$.
   - `peft_alpha`: scaling factor ($\alpha / r$).
   - `peft_target_modules`: comma-separated string or slice of target module substrings (e.g., `"query,value"`). Unmatched modules are frozen without adapters.
3. **Multi-adapter & QLoRA support**:
   - Multiple named adapters can coexist in the same `model.Store` and checkpoint; switching adapters only requires changing `peft_adapter`.
   - Frozen quantized base weights (`QuantLinear`, `QuantNF4`, `QuantFP4`, `QuantGGML`) backpropagate through `nn.QuantizedDense` using streaming `FusedQuantizedDenseVJP` when supported by the backend, avoiding materializing full dequantized float weight matrices.
4. **Manual / low-level construction**:
   - Use `peft.New(scope, x, weight, bias).Done()` to wrap custom linear weights directly.

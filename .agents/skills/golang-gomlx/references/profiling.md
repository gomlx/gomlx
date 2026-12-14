# Profiling GoMLX Models and Backends (EXPERIMENTAL)

GoMLX provides a zero-external-dependency profiling architecture across `github.com/gomlx/compute/profile`, `github.com/gomlx/gomlx`, `onnx-gomlx`, and `go-huggingface`.

## 1. Two Collection Modes & Three Output Formats

### Collection Modes
1. **Type A — Deterministic Per-Operation Timing & Timeline (`CollectOps` / `CollectTimeline`, CLI `-profile=ops` or `-profile=intra_op`)**:
   - Measures exact per-op call counts, self wall time (subtracting nested control-flow closure children), worker-summed CPU time, and output bytes.
   - Works for **1 single execution/step after warm-up** on both CPU (`"go"`) and GPU (`"cuda"`, which dynamically bypasses CUDA Graph replay while active to record GPU stream `cuEventRecord` / `cuEventElapsedTime`, resuming CUDA Graph replay on `Pause()`/`Stop()`).
   - `TimelineOps` records op spans, parallel branch tracks, and live temporary buffer RAM; `TimelineIntraOp` adds per-worker intra-op chunk spans.
2. **Type B — Go 100 Hz CPU Sampling with Annotation Stack Rewriting (`CollectGoCPU`, CLI `-profile=cpu`)**:
   - Runs Go's `runtime/pprof` CPU sampler while `"go"` backend executors and `scheduler.Scheduler` workers propagate pre-allocated `"gomlx_id"` goroutine labels (~12 ns).
   - At export time, `GoCPUPProf()` resolves `"gomlx_id"` to GoMLX scopes and Go `file:line`, strips worker boilerplate, and splices model hierarchy frames **above** sampled Go and SIMD assembly (AVX2/AVX-512/NEON/SME) microkernels.
   - Best for multi-second CPU training or inference loops.

### Output Formats
- **`pprof` (`.pb.gz`)**: `report.OpsPProf()` and `report.GoCPUPProf()` (view with `go tool pprof -http=:8080 file.pb.gz`). Re-accumulable into multiple `HierarchyOrder`s (`ScopesThenSource`, `SourceThenScopes`, `ScopesOnly`, `SourceOnly`) and `FusionAttribution` policies (`FusionWeighted`, `FusionCommonScope`, `FusionFirstOnly`) from the same run.
- **Perfetto / Chrome Trace (`.json.gz`)**: `report.ChromeTrace()` — open in [https://ui.perfetto.dev/](https://ui.perfetto.dev/) (or pass `-profile_serve` for a zero-dependency localhost CORS server and one-click deep link).
- **Markdown Summary Table**: `report.Summary().GroupBy(profile.GroupByScope | GroupBySource | GroupByOpType)`.

---

## 2. Build-Time Annotations (Disabled by Default)

Annotations are disabled by default so production workloads incur zero memory/build overhead. Enable them **before** compilation/warm-up:
- `exec.WithAnnotations(true)` (on `*graph.Exec` or `*model.Exec`)
- `g.WithAnnotations(true)` (on `*graph.Graph`)
- `graph.SetDefaultAnnotations(true)` or environment variable `GOMLX_ANNOTATIONS=1`

When enabled, GoMLX automatically captures:
- **Source lines (`file:line`)** on every graph op (skipping internal `graphimpl`/`core/graph` frames).
- **Hierarchical scopes** across `train.Trainer` (`train_step/{forward,loss,optimizer,metrics}`), `autodiff.Gradient` (`vjp/<forward_scope>`, label `phase=vjp`), `ml/layers` (`Dense`, `Convolution`, `Embedding`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `MultiHeadAttention`), `ml/zoo/transformer`, `onnx-gomlx` (ONNX node names & fusion names), and `go-huggingface/models`.
- Custom user scopes via `defer g.PushAnnotationScope("my_scope", labels...)()` or `defer scope.PushProfileScope(g)()` (zero-alloc no-op when annotations are disabled).

---

## 3. Standard CLI Flags (`github.com/gomlx/gomlx/ui/commandline`)

Expose standard profiling flags in any GoMLX program with `commandline.CreateProfileFlags()` (the same pattern used in `examples/{adult,mnist,FlowMatching}/demo` and `go-huggingface/benchmarks/{embed,generate,tts}`):

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `-profile` | `""` | `""` (off), `"ops"` (Type A: 1 step after warm-up; forces `train_steps = global_step + warmup + steps`), `"intra_op"` (Type A + intra-op worker spans), `"cpu"` (Type B: Go CPU sampling during normal run), `"all"` (both). |
| `-profile_output` | `""` | Output path or prefix (defaults to `"gomlx_profile"` when `-profile` is set). |
| `-profile_format` | `"auto"` | Comma-separated: `"auto"`, `"summary"`, `"pprof"`, `"trace"` (`"perfetto"`, `"chrome"`). |
| `-profile_view` | `"scopes_source"` | `"scopes_source"`, `"source_scopes"`, `"scopes"`, `"source"`, or `"ops"`. |
| `-profile_warmup` | `1` | Warm-up steps/executions skipped before recording. |
| `-profile_steps` | `0` | Recorded steps/executions (`0` = `1` for `"ops"`/`"intra_op"`, unlimited for `"cpu"`/`"all"`). |
| `-profile_serve` | `false` | Serves a local stdlib HTTP launcher (`http://127.0.0.1:9001/`) that opens `https://ui.perfetto.dev/` and transfers the trace via Perfetto's `postMessage` API (no CORS/Private Network setup needed). |

### Pattern 1: Training Loop (`train.Loop`)

```go
store := createModelStore()
settings := commandline.CreateSettingsFlag(store, "")
profFlags := commandline.CreateProfileFlags()
flag.Parse()

paramsSet, err := commandline.ParseSettings(store, *settings)
if err != nil {
    log.Fatal(err)
}
if err := profFlags.ApplyToStore(store); err != nil {
    log.Fatal(err)
}
// ... build backend, trainer, loop ...
if err := profFlags.AttachToLoop(loop, backend); err != nil { // or commandline.AttachDefaultProfiler(loop, backend)
    log.Fatal(err)
}
```

### Pattern 2: Inference / Benchmark Program

```go
profFlags := commandline.CreateProfileFlags()
flag.Parse()
if err := profFlags.Setup(); err != nil {
    log.Fatal(err)
}

backend := compute.MustNew()
profSession, err := profFlags.Start(backend)
if err != nil {
    log.Fatal(err)
}
defer func() {
    if err := profSession.Finish(); err != nil {
        log.Fatal(err)
    }
}()
```

### Programmatic Usage (`compute/profile`)

```go
exec.WithAnnotations(true)
_ = exec.MustExec(input) // Warmup

prof := profile.New(backend).
    CollectOps(true).
    CollectTimeline(profile.TimelineOps).
    MaxExecutions(1)
if err := prof.Start(); err != nil {
    log.Fatal(err)
}
_ = exec.MustExec(input)
report, err := prof.Stop()
if err != nil {
    log.Fatal(err)
}
fmt.Println(report.Summary().GroupBy(profile.GroupByScope).String())
_ = report.OpsPProf().Hierarchy(profile.ScopesThenSource).Save("/tmp/ops.pb.gz")
_ = report.ChromeTrace().Save("/tmp/trace.json.gz")
```

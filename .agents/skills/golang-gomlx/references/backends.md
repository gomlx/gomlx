# GoMLX Compute Backends Reference (`compute`, `go-xla`, `compute-cuda`, `compute-onnx`, `go-darwinml`)

GoMLX separates graph construction from execution via the [`github.com/gomlx/compute`](https://github.com/gomlx/compute) `Backend` interface. Every backend repository depends **only** on `github.com/gomlx/compute` (never on `github.com/gomlx/gomlx`) and registers itself via Go `init()` blank imports.

---

## 1. Backend Comparison

| Backend (`GOMLX_BACKEND`) | Repository & Import Path | Hardware / Target | Dynamic Shapes | Included in `backends/default` |
|---|---|---|---|---|
| **`go`** | [`github.com/gomlx/compute`](https://github.com/gomlx/compute)<br>`_ "github.com/gomlx/compute/gobackend"` | Pure Go CPU (all OS/arch + WASM); optional SIMD/asm (AVX2, AVX-512, AVX512\_BF16, VNNI, ARM64 NEON/SME2) | `DynamicShapesNative` | Always |
| **`cuda`** *(Experimental)* | [`github.com/gomlx/compute-cuda`](https://github.com/gomlx/compute-cuda)<br>`_ "github.com/gomlx/compute-cuda"` | Pure Go (`CGO_ENABLED=0`) direct NVIDIA CUDA (`sm_75`+ Turing–Blackwell) via Driver API, cuBLAS & embedded PTX | `DynamicShapesNative` | Linux (amd64/arm64), Windows (amd64); disable with `-tags=nocuda` |
| **`xla`** (`stablehlo`, `hlo`, `shlo`) | [`github.com/gomlx/go-xla`](https://github.com/gomlx/go-xla)<br>`_ "github.com/gomlx/go-xla/compute/xla/autoinstall"` | OpenXLA/PJRT: CPU, NVIDIA CUDA, AMD ROCm, Google TPU | `DynamicShapesNone` | Linux (amd64/arm64), Darwin (arm64), Windows (amd64); disable with `-tags=noxla` |
| **`onnx`** (`onnxruntime`) | [`github.com/gomlx/compute-onnx`](https://github.com/gomlx/compute-onnx)<br>`_ "github.com/gomlx/compute-onnx"` | ONNX Runtime: CPU, CUDA, AMD MIGraphX (ROCm), Browser WASM / WebGPU / WebNN / WebGL | `DynamicShapesNative` | Linux/amd64 only when built with `-tags=onnx` (or import directly on any platform) |
| **`mps`** | [`github.com/gomlx/go-darwinml`](https://github.com/gomlx/go-darwinml)<br>`_ "github.com/gomlx/go-darwinml/compute/mps"` | Apple Silicon GPU via Metal Performance Shaders Graph (`MPSGraph`) | `DynamicShapesNone` | Darwin (macOS); disable with `-tags=nomps` |
| **`mlx`** / **`mlx:dynamic`** | [`github.com/gomlx/go-darwinml`](https://github.com/gomlx/go-darwinml)<br>`_ "github.com/gomlx/go-darwinml/compute/mlx"` | Apple Silicon GPU via Apple MLX (`mlx::core`; requires `brew install mlx`) | `DynamicShapesNone` (`mlx`) / `DynamicShapesNative` (`mlx:dynamic`) | Darwin (macOS); disable with `-tags=nomlx` |

---

## 2. Registering and Selecting a Backend

The standard entry point imports the default platform backends and lets `GOMLX_BACKEND` override the selection at runtime:

```go
import (
	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"
)

func main() {
	// Resolution order:
	// 1. $GOMLX_BACKEND (format: "<name>" or "<name>:<config>")
	// 2. compute.DefaultConfig ("xla", if registered)
	// 3. First registered backend
	backend := compute.MustNew()
	defer backend.Finalize()

	// Or request a specific backend explicitly:
	// backend, err := compute.NewWithConfig("go:parallelism=8")
}
```

- **Excluding default backends via build tags**:
  - `-tags=noxla`: excludes `go-xla` (useful for pure-Go builds or when PJRT plugins are not desired).
  - `-tags=nocuda`: excludes `compute-cuda` on Linux/Windows (saves ~4.5 MiB of embedded PTX kernels when unused).
  - `-tags=nomps` / `-tags=nomlx`: excludes `"mps"` or `"mlx"` on macOS.
  - `-tags=onnx`: enables `compute-onnx` inside `backends/default` on `linux/amd64` and enables the `github.com/gomlx/gomlx/ml/model/onnx` export/load package.
- **Direct imports**: Instead of `backends/default`, you can blank-import only the exact backend package(s) you need (e.g., `_ "github.com/gomlx/compute/gobackend"` for a 100% pure-Go binary with zero CGo, or `_ "github.com/gomlx/compute-onnx"` on macOS/Windows/WASM).
- Inspect compiled-in backends at runtime with `compute.List()`, and inspect capabilities with `backend.Capabilities()` (supported `Operations`, `DTypes`, `DynamicShapes`, `SharedConstants`, `RNGAlgorithms`, `DynamicDimDType`).

---

## 3. Go Backend (`github.com/gomlx/compute/gobackend`, `"go"`)

Pure Go implementation with zero CGo dependencies (compiles everywhere, including `GOOS=js GOARCH=wasm`). On Go 1.27+ with `GOEXPERIMENT=simd`, it uses AVX2, AVX-512 (including `AVX512_BF16` and `VNNI`), and ARM64 NEON / Apple SME2 kernels, plus fused ops (`FusedDense`, `FusedQuantizedDense` for `QuantLinear`/`QuantNF4`/`QuantFP4`/`QuantGGML`, `FusedScaledDotProductAttention`, `FusedLinearAttention`, `FusedLayerNorm`, `FusedRoPE`, `QuantizedGather`, `FusedTopK`) and `SharedConstants`.

### Configuration Options (`GOMLX_BACKEND="go:<opt1>,<opt2>"`)

Pass `GOMLX_BACKEND="go:help"` to print all supported options at runtime. Key options:

- `parallelism=<N>`: Max intra-op worker goroutines and concurrent `Execute()` calls (default: physical CPU cores when AVX-512 is active, `GOMAXPROCS` otherwise).
- `intra_call_parallelism=<N>`: Optional cap on workers inside a single `Execute()` call without limiting inter-call concurrency (useful on 64–192+ core servers, e.g. `go:parallelism=192,intra_call_parallelism=32`).
- `num_executors=<N>`: Max concurrent node executors in parallel inter-op mode (default: `8`).
- `ops_sequential` / `ops_parallel`: Force sequential or parallel inter-op execution (default: dynamic).
- `dependency_order` / `creation_order`: Topological scheduling strategy (default: `dependency_order`).
- `quantized_cache=<always|balanced|never>`: Constant weight/scale/zero-point/bias caching policy for `FusedQuantizedDense` (default: `balanced`, caching weights $\le 4\text{ MiB}$ with $\le 2\times$ extra memory; aliases `true`/`1` for `always`, `false`/`none`/`0` for `never`).
- `constant_arena=<true|false>`: Allocate cached/pre-packed constants in 2 MiB-aligned off-heap `mmap` chunks (`MADV_HUGEPAGE` on Linux), reference-counted per `Builder`/`Executable` and unmapped on finalization (default: `true`; also configurable via `GOMLX_GO_CONSTANT_ARENA`).
- `activation_arena=<true|false>`: Allocate transient execution activations and op scratch buffers (`>= 64 KiB`) from a dynamic coalescing 2 MiB-aligned off-heap `mmap` (`MADV_HUGEPAGE`) arena instead of per-size-bucket Go-heap pools (default: `true`; also configurable via `GOMLX_GO_ACTIVATION_ARENA`).
- `no_ops`: Skip kernel math for scheduling/framework overhead benchmarking.

---

## 4. OpenXLA / PJRT Backend (`github.com/gomlx/go-xla`, `"xla"`)

Compiles GoMLX graphs to OpenXLA StableHLO and executes them via dynamically loaded PJRT plugins for **CPU**, **NVIDIA CUDA**, **AMD ROCm**, and **Google TPU**. Static shapes only (`DynamicShapesNone`) — use bucketing/padding for variable sequence lengths or batch sizes.

```bash
go get -u github.com/gomlx/go-xla
```

- **Selection & options (`GOMLX_BACKEND="xla:<plugin>[,<opts>]"`)**:
  - Examples: `GOMLX_BACKEND=xla:cpu`, `GOMLX_BACKEND=xla:cuda`, `GOMLX_BACKEND=xla:rocm`, `GOMLX_BACKEND=xla:tpu`, or `GOMLX_BACKEND=xla:/path/to/pjrt_plugin.so`.
  - Options: `tf32` / `notf32` (default `tf32` on GPUs), `shared_buffers` / `noshared_buffers` (zero-copy CPU device buffers; default enabled for `"cpu"`).
- **Auto-installation**:
  - Importing `_ "github.com/gomlx/go-xla/compute/xla/autoinstall"` (done by `backends/default`) downloads prebuilt PJRT plugins automatically when missing.
  - Disable auto-install with `GOMLX_NO_AUTO_INSTALL=1` or `xla.EnableAutoInstall(false)`.
  - Manual interactive installer CLI: `go run github.com/gomlx/go-xla/cmd/pjrt_installer@latest`.
  - Static/dynamic pre-linked CPU builds: `-tags=pjrt_cpu_static` or `-tags=pjrt_cpu_dynamic`.
- **Standalone lower-level packages**: `github.com/gomlx/go-xla/stablehlo` (StableHLO IR builder) and `github.com/gomlx/go-xla/pjrt` (PJRT runtime bindings) can also be used directly without GoMLX.

---

## 5. ONNX Runtime Backend (`github.com/gomlx/compute-onnx`, `"onnx"`)

Translates GoMLX computation graphs into ONNX ModelProto (Opset 21) and executes them using **ONNX Runtime** — both natively (CGo) and in browsers via **WebAssembly (ORT Web)**. Supports native dynamic shapes (`DynamicShapesNative`) and exporting GoMLX models to `.onnx` files.

> **Distinction**: `compute-onnx` *executes* GoMLX graphs using ONNX Runtime (and exports `.onnx`), whereas [`onnx-gomlx`](./onnx-gomlx.md) *imports* existing `.onnx` files into GoMLX computation graphs to run or fine-tune on any backend.

```bash
go get -u github.com/gomlx/compute-onnx
```

Import `_ "github.com/gomlx/compute-onnx"` directly (or build with `-tags=onnx` on `linux/amd64` when using `backends/default`).

### Native Accelerators & Session Options (`GOMLX_BACKEND="onnx:<opts>"`)

- **Accelerators**:
  - `onnx`: Auto-detects NVIDIA CUDA (`nvidia-smi`), then AMD ROCm/MIGraphX, falling back to CPU.
  - `onnx:cpu`, `onnx:cuda` (or `onnx:gpu`, uses zero-copy `OrtIoBinding`), `onnx:migraphx` / `onnx:rocm` (experimental AMD GPU), or `onnx:/path/to/libonnxruntime.so`.
- **Threading & memory options** (comma-separated):
  - `intra_op_num_threads=<N>` (`intra_threads`), `inter_op_num_threads=<N>` (`inter_threads`), `execution_mode=<parallel|sequential>`, `cpu_mem_arena=<bool>`, `mem_pattern=<bool>`, `graph_optimization_level=<none|basic|extended|layout|all>`, `session_clones=<N>` (default `8` CPU / `1` GPU for lock-free concurrent inference), `migraphx_cache_dir=<path>` (`GOMLX_MIGRAPHX_CACHE_DIR`).
  - High-throughput multi-worker CPU example:
    ```bash
    GOMLX_BACKEND="onnx:cpu,intra_op_num_threads=1,inter_op_num_threads=1,cpu_mem_arena=false,execution_mode=parallel"
    ```
- **Library path & auto-install**:
  - Point to an existing ORT shared library via `ONNXRUNTIME_SHARED_LIBRARY_PATH` or `GOMLX_BACKEND=onnx:/path/to/libonnxruntime.so`.
  - Disable auto-download with `GOMLX_NO_AUTO_INSTALL=1` or `onnxbackend.EnableAutoInstall(false)`.
  - Manual installer CLI: `go run github.com/gomlx/compute-onnx/cmd/onnxruntime_installer@latest` (pass `-migraphx` for ROCm).
- **Debugging**:
  - `GOMLX_ONNX_SAVE_ON_FAILURE=/tmp/failed.onnx`: saves serialized `.onnx` if ORT compilation/session creation fails.
  - Inspect any `.onnx` file: `go run github.com/gomlx/compute-onnx/cmd/onnx_printer@latest path/to/model.onnx`.

### Browser / WebAssembly Execution (`GOOS=js GOARCH=wasm`)

- Providers: `onnx` (auto-detects WebGPU -> WASM), `onnx:webgpu` / `onnx:gpu`, `onnx:wasm` / `onnx:cpu`, `onnx:webnn`, `onnx:webgl`.
- Options: `log=<0..3>`, `web_version=<ver>` (CDN version of `onnxruntime-web`), `graph_capture=true` (WebGPU static command-buffer replay).
- If `window.ort` is not loaded on the page, `compute-onnx` can auto-inject `onnxruntime-web` from jsDelivr CDN; for offline/PWA apps, load `ort.min.js` / `ort.webgpu.min.js` before `main.wasm`.

### Exporting & Loading `.onnx` Models (`github.com/gomlx/gomlx/ml/model/onnx`)

Build with `-tags=onnx` and use an `"onnx"` backend to export any GoMLX `model.Exec` (embedding initialized store variables as ONNX constants via `CompileStandalone`):

```go
// Requires: go run -tags=onnx ... with GOMLX_BACKEND=onnx
import modelonnx "github.com/gomlx/gomlx/ml/model/onnx"

err := modelonnx.SaveToFile(
	backend, exec, "model.onnx",
	[]shapes.Shape{shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 128}, []string{"batch", ""})},
	[]string{"input"},
	[]string{"logits"},
)

// Load and run an exported .onnx directly through compute-onnx:
loaded, err := modelonnx.LoadFromFile(backend, "model.onnx")
outputs, err := loaded.Call(inputTensor)
```

---

## 6. Apple Silicon Backends (`github.com/gomlx/go-darwinml`, `"mps"` & `"mlx"`)

Provides two native Apple Silicon GPU backends on macOS (macOS 13.3+, macOS 14.0+ Sonoma recommended for `BFloat16`, native SDPA, and MLX; requires Xcode Command Line Tools and CGo). Both are auto-registered by `backends/default` on `darwin` unless excluded with `-tags=nomps` or `-tags=nomlx`.

```bash
go get -u github.com/gomlx/go-darwinml
```

### `"mps"` Backend (Metal Performance Shaders Graph)
- **Import**: `_ "github.com/gomlx/go-darwinml/compute/mps"` (or `backends/default` on Darwin).
- **Dependencies**: macOS system frameworks only (Metal / MPSGraph — no Homebrew packages required).
- **Characteristics**:
  - Zero-copy unified-memory `MTLBuffer`s (`MTLResourceStorageModeShared`) with ping-pong buffer pooling.
  - Static shapes (`DynamicShapesNone`); supports control flow (`If`, `While`, `Sort`, `Call`) via subgraph orchestration.
  - **Limitations**: No `Float64`, `Complex64`, `Complex128`, or sub-byte integer dtypes (`Int2`/`Uint2`/`Int4`/`Uint4`); no `FFT`, `Bitcast`, `BitCount`, `Clz`, bitwise reductions, `AllReduce`, `FusedQuantizedDense`, or `QuantizedGather` (GoMLX falls back automatically for ops with graph decompositions).

### `"mlx"` Backend (Apple MLX)
- **Import**: `_ "github.com/gomlx/go-darwinml/compute/mlx"` (or `backends/default` on Darwin).
- **Dependencies**: Requires Apple's MLX library installed (`brew install mlx`; checked dynamically via `dlopen` for `libmlx.dylib`).
- **Configuration options**:
  - `GOMLX_BACKEND=mlx` *(default)*: Compiled static-shape execution via `mlx::core::compile` for kernel fusion (`DynamicShapesNone`).
  - `GOMLX_BACKEND=mlx:dynamic`: Native dynamic-shape execution replaying the lazy MLX op tape directly without recompilation (`DynamicShapesNative`).
  - `GOMLX_BACKEND="mlx:dynamic,lazy_contiguous"`: Defers row-major contiguity materialization on view outputs (`Transpose`, `BroadcastInDim`, `Slice`) until CPU access.
- **Limitations**:
  - No `Float64`, `Complex128`, or sub-byte integer dtypes (`Complex64` *is* supported).
  - No `If` or `While` control flow (`Call` is supported via tape inlining, and `Sort` is supported for standard ascending/descending comparators); no `SelectAndScatterSum`, `FFT`, `AllReduce`, `FusedQuantizedDense`, or `QuantizedGather`.

---

## 7. Pure-Go Direct CUDA Backend (`github.com/gomlx/compute-cuda`, `"cuda"`) *(Experimental)*

Direct NVIDIA GPU backend compiled with **`CGO_ENABLED=0`** (no CGo, no build-time CUDA Toolkit / `nvcc`). Dynamically loads NVIDIA's Driver API (`libcuda.so.1` / `nvcuda.dll`) and cuBLAS (`libcublas.so.*` / `cublas64_*.dll`) at runtime and executes embedded `compute_75` PTX kernels (Turing RTX 2080 Ti through Blackwell RTX 5090, with native BF16/FP16 Tensor Cores on `cc >= 80` and transparent software BF16 adaptation on `cc < 80`). Included by default in `backends/default` on Linux (`amd64`/`arm64`) and Windows (`amd64`); exclude with `-tags=nocuda`.

```bash
go get -u github.com/gomlx/compute-cuda
```

- **Selection & options (`GOMLX_BACKEND="cuda[:<opts>]"`)**:
  - `GOMLX_BACKEND=cuda` (default GPU ordinal `0`) or `GOMLX_BACKEND=cuda:device=<N>`.
- **Library search & environment variables**:
  - Searches `GOMLX_CUDA_LIB_DIR` (explicit override, checked first), OS dynamic linker (`LD_LIBRARY_PATH` / `/etc/ld.so.cache` on Linux, `PATH` / `System32` on Windows), `CUDA_PATH` / `CUDA_HOME` / `CUDA_ROOT` (plus `CONDA_PREFIX` / `VIRTUAL_ENV` for cuBLAS), and standard/versioned CUDA dirs (`/usr/local/cuda/lib64`, `/usr/local/cuda-*/lib64` newest-first, `/usr/lib/wsl/lib`, `/usr/lib/x86_64-linux-gnu`).
  - Respects `CUDA_VISIBLE_DEVICES` and surfaces all searched variables/directories and visible devices on error.
- **Capabilities & characteristics**:
  - `DynamicShapesNative` (`DynamicDimDType: Int64`), full `StandardOps`, functions/closures (`Call`/`If`/`While`/`Sort`), full `FusedOps` (all 12 activations/VJP incl. `SwiGLU`, `FusedSoftmax`, `FusedLayerNorm`/VJP, `FusedRoPE`, `FusedDense`/VJP, `FusedAttentionQKVProjection`, FlashAttention-style online-softmax `FusedScaledDotProductAttention`, register-resident `FusedLinearAttention` (all 6 variants incl. Gated DeltaNet), `FusedTopK`, `QuantizedGather`, and `FusedQuantizedDense`/VJP across `QuantLinear`/`QuantNF4`/`QuantFP4`/all 12 `QuantGGML` formats with GPU dequant + cuBLAS Tensor Core prefill for `M >= 16`).
  - Uses CUDA 11.2+ stream-ordered VRAM pools (`cuMemAllocAsync`/`cuMemFreeAsync`), ref-counted zero-copy views (`Reshape`, `Bitcast`, `Identity`, contiguous `Transpose`/`BroadcastInDim`/`Slice`), and in-place donated-buffer reuse.
- **Limitations**: `FFT` returns `compute.ErrNotImplemented`; `HasSharedBuffers()` is `false`; native sub-byte dtypes (`Int2`/`Uint2`/`Int4`/`Uint4`) are supported via `Quantization.PackedDType` on `Uint8` tensors rather than standalone `DTypes`.

---

## 8. Backend & Executor Lifecycle

- **Safe finalization**: `backend.Finalize()` is goroutine-safe and idempotent. It waits for in-flight operations to finish, releases tracked executables/builders, and causes any subsequent operations on the `Backend` or its derived `Builder`, `Executable`, or `Buffer` objects to return an error wrapping `compute.ErrBackendFinalized` (check via `compute.IsBackendFinalized(err)`).
- **Executor draining**: `graph.Exec.Finalize()` and `model.Exec.Finalize()` wait for active calls/compilations to finish before freeing cached graphs, while rejecting new calls immediately with `graph.ErrExecFinalized` / `model.ErrExecFinalized`.
- **Low-memory inference (`DonateStore`)**: Calling `exec.DonateStore()` on a `model.Exec` converts used store variables into shared backend constants (when `Capabilities.SharedConstants` is supported, e.g., `"go"`), reuses packed/cached constants across dynamic recompilations, and immediately finalizes variable tensors in the `Store` (including unused ones) to minimize peak RAM.

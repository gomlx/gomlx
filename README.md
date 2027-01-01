# **_GoMLX_**, an Accelerated ML and Math Framework


[![Documentation](https://img.shields.io/badge/docs-gomlx.github.io-blue.svg)](https://gomlx.github.io/)
[![GoDev](https://img.shields.io/badge/go.dev-reference-007d9c?logo=go&logoColor=white)](https://pkg.go.dev/github.com/gomlx/gomlx?tab=doc)
[![DockerHub](https://img.shields.io/docker/pulls/janpfeifer/gomlx_jupyterlab?logo=docker&label=Docker)](https://hub.docker.com/r/janpfeifer/gomlx_jupyterlab)
[![Apache 2.0 License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/gomlx/gomlx/blob/main/LICENSE)
[![Slack](https://img.shields.io/badge/Slack-GoMLX-purple.svg?logo=slack)](https://gophers.slack.com/archives/gomlx)
[![Mentioned in Awesome Go](https://awesome.re/badge.svg)](https://github.com/avelino/awesome-go#machine-learning)
[![Sponsor GoMLX](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=github)](https://github.com/sponsors/gomlx)
<br/>
[![Linux/amd64 Tests](https://github.com/gomlx/gomlx/actions/workflows/linux_amd64_tests.yaml/badge.svg)](https://github.com/gomlx/gomlx/actions/workflows/linux_amd64_tests.yaml)
[![Linux/arm64 Tests](https://github.com/gomlx/gomlx/actions/workflows/linux_arm64_tests.yaml/badge.svg)](https://github.com/gomlx/gomlx/actions/workflows/linux_arm64_tests.yaml)
[![Darwin/arm64 Tests](https://github.com/gomlx/gomlx/actions/workflows/darwin_tests.yaml/badge.svg)](https://github.com/gomlx/gomlx/actions/workflows/darwin_tests.yaml)
[![Windows/amd64 Tests](https://github.com/gomlx/gomlx/actions/workflows/windows_amd64_tests.yaml/badge.svg)](https://github.com/gomlx/gomlx/actions/workflows/windows_amd64_tests.yaml)
![Coverage](https://img.shields.io/badge/Coverage-67.0%25-yellow)


## 📖 About **_GoMLX_** - [gomlx.github.io](https://gomlx.github.io/)
<img align="right" src="docs/gomlx_gopher2.png" alt="GoMLX Gopher" width="220px"/>

**GoMLX** is an easy-to-use set of Machine Learning and generic math libraries and tools. 
It can be seen as a **PyTorch/Jax/TensorFlow for Go**.

It can be used to train, fine-tune, modify, and combine machine learning models (it reads models from HuggingFace,
with a growing list of model support). 
It provides all the tools to make that work easy: from a complete set of differentiable operators, 
all the way to UI tools to plot metrics while training in a notebook.

It defines a common "backend" API to run models. It includes a pure Go backend that is portable and also runs in WASM (in a browser), [see demo created with GoMLX](https://janpfeifer.github.io/hiveGo/www/hive/). 

The _"xla"_ backend is an optimized engine based on [OpenXLA](https://github.com/openxla/xla) 
that uses just-in-time compilation to CPU, GPUs (Nvidia, and likely AMD ROCm, Intel, Macs) and Google's TPUs.
It also supports modern distributed execution (**new, still being actively improved**) for multi-TPU or multi-GPU
using XLA Shardy, an evolution of the [GSPMD distribution](https://arxiv.org/abs/2105.04663)).
It's the same engine that powers Google's [Jax](https://github.com/google/jax), 
[TensorFlow](https://tensorflow.org/) and [Pytorch/XLA](https://docs.pytorch.org/xla/master/learn/xla-overview.html),
and it has the same speed in many cases (*). 

More recently, it added the _"onnx"_ backend, which uses [ONNX Runtime](https://onnxruntime.ai/) to run GoMLX computations (and can save models to `.onnx` file format), and the pure-Go (no CGo) _"cuda"_ backend ([`github.com/gomlx/compute-cuda`](https://github.com/gomlx/compute-cuda)), which runs precompiled CUDA PTX kernels and cuBLAS directly on NVIDIA GPUs with native dynamic shapes.

> [!Tip]
> * **Documentation at [gomlx.github.io](https://gomlx.github.io/)**.
> * See our 🎓 [**tutorial**](https://gomlx.github.io/gomlx/notebooks/tutorial.html) 🎓
> * A [guided example for Kaggle Dogs Vs Cats](https://gomlx.github.io/gomlx/notebooks/dogsvscats.html).

<div>
<p>It was developed to be a full-featured ML platform for Go, productionizable and easy to experiment with ML ideas
—see Long-Term Goals below.</p>

It strives to be **simple to read and reason about**, leading the user to a correct and transparent mental model 
of what is going on (no surprises)—aligned with Go philosophy.
At the cost of more typing (more verbose) at times.

It is also incredibly flexible and easy to extend and try non-conventional ideas: use it to experiment with new
optimizer ideas, complex regularizers, funky multitasking, etc.

Documentation is kept up to date (if it is not well-documented, it is as if the code is not there), 
and error messages are useful (always with a stack-trace) and try to make it easy to solve issues.
</div>

## News

- **🚀 NEW 🚀** **[Ollame](https://github.com/gomlx/ollame)** — a pure-Go (`CGO_ENABLED=0`), Ollama-compatible local LLM server and CLI powered by GoMLX (pulls GGUF/SafeTensors directly from Hugging Face and ModelScope, supports DFlash2 speculative drafting and a 3-tier prefix KV-cache). Runs on CPU (`go`), NVIDIA GPUs (`cuda`), and Apple Silicon (`mlx:dynamic`), matching or beating Ollama (`llama.cpp`) on GSM8K throughput on both CUDA and CPU.
- **🚀 NEW 🚀** **Built-in Profiling & Perfetto / `pprof` Visualization *(Experimental)*** ([Profiling Guide](https://gomlx.github.io/docs/profiling/)):
  - **Deterministic & sampling modes**: Capture exact per-operation timing and chronological timelines for a single post-warmup step (`-profile=ops` / `-profile=intra_op`) or run 100 Hz Go CPU sampling during normal training (`-profile=cpu`) with model-scope and Go source `file:line` stack rewriting.
  - **Zero-dependency reports & Perfetto UI integration**: Exports Markdown summaries, standard `go tool pprof` profiles (organized by model scope, source line, or op), and Perfetto / Chrome Trace `.json.gz` timelines—pass `-profile_serve` to open traces directly in [ui.perfetto.dev](https://ui.perfetto.dev/).
  - **Multi-backend & end-to-end instrumentation**: Full per-op, parallel worker, and GoMLX host/runtime spans on `"go"`, per-op GPU stream timing on `"cuda"`, execution-level profiling on `"onnx"`, `"xla"`, `"mps"`, and `"mlx"`, plus opt-in annotations across GoMLX layers, `autodiff`, `onnx-gomlx`, and `go-huggingface`. See [gomlx.github.io/docs/profiling/](https://gomlx.github.io/docs/profiling/) for details and CLI flags.
- **🚀 NEW 🚀** **Pure-Go (`CGO_ENABLED=0`) Direct `"cuda"` GPU Backend** ([`github.com/gomlx/compute-cuda`](https://github.com/gomlx/compute-cuda)):
  - **Zero CGo & zero build-time CUDA Toolkit**: Dynamically loads NVIDIA's Driver API (`libcuda.so.1` / `nvcuda.dll`) and cuBLAS (`libcublas.so.*` / `cublas64_*.dll`) at runtime in Pure Go, launching embedded `compute_75` PTX kernels (Turing RTX 2080 Ti through Blackwell RTX 5090).
  - **Native dynamic shapes (`DynamicShapesNative`) & full `FusedOps`**: Runs variable-length batches with zero JIT recompilation stalls, including FlashAttention-style online-softmax SDPA, fused LayerNorm/Softmax/Activations/Dense, and all 12 GGML/GGUF quantized formats (`Q4_0`–`Q8_0`, `IQ4_NL`, `Q2_K`–`Q8_K`, with GPU dequantization + cuBLAS Tensor Core prefill).
  - **Included by default**: Automatically linked by `github.com/gomlx/gomlx/backends/default` on Linux (`amd64`/`arm64`) and Windows (`amd64`) — select with `GOMLX_BACKEND=cuda` (or `cuda:device=<N>`), or exclude at build time with `-tags=nocuda`.
- **🚀 NEW 🚀** **Apple Silicon `"mps"` & `"mlx"` GPU Backends** ([`github.com/gomlx/go-darwinml`](https://github.com/gomlx/go-darwinml)):
  - **`"mps"`**: Native macOS GPU acceleration using Apple's Metal Performance Shaders Graph (`MPSGraph`), with zero-copy unified memory shared buffers (`MTLBuffer`) and mixed-scope ping-pong buffer pooling for training.
  - **`"mlx"`**: Native macOS GPU acceleration using Apple's [MLX](https://github.com/ml-explore/mlx) framework (`mlx::core`), supporting both compiled static execution (`GOMLX_BACKEND=mlx`) and native dynamic-shape execution without recompilation (`GOMLX_BACKEND=mlx:dynamic`), zero-copy unified memory `mlx::core::array` buffers, and native in-place buffer donation (requires `brew install mlx`).
  - Automatically included in `github.com/gomlx/gomlx/backends/default` on Darwin builds (select with `GOMLX_BACKEND=mps` or `GOMLX_BACKEND=mlx`, or exclude at build time with `-tags=nomps` / `-tags=nomlx`).
  - *Note*: With the new ARM64 NEON and Apple `SME` SIMD microkernels in the `"go"` backend, `"go"` is often faster than `"mps"`/`"mlx"` on Apple Silicon for many small-to-medium workloads.
- **🚀 NEW 🚀** **Parameter-Efficient Fine-Tuning (PEFT / LoRA)** ([`ml/layers/peft`](ml/layers/peft)):
  - **Zero code changes**: Simply `import _ "github.com/gomlx/gomlx/ml/layers/peft"` and set the hyperparameter (e.g. `-set=peft_adapter=my_lora;peft_rank=16`).
  - **Automatic adapter injection**: Hooks into `FNN`, `Dense`, and `MultiHeadAttention` linear layers, automatically freezing base weights and training only low-rank adapters.
  - **Selective targeting & multi-adapter**: Target specific projections (`-set=peft_target_modules=query,value`), freeze layers (`peft_adapter=off`), and store or switch multiple named adapters in the same checkpoint. See the [PEFT guide](docs/peft.md).
- **🚀 NEW 🚀** New `onnx` backend, based on ONNX Runtime. It has support for "onnx:cpu", "onnx:cuda" (CUDA) and "onnx:rocm" versions support. For WebAssembly (WASM) it supports "onnx:wasm" (CPU), "webgpu" (GPU) and "webnn" (experimental).
  - Includes saving a model to a `.onnx` file, that can be served with other inference systems that support ONNX (e.g. [KnightAnalytics Hugot](https://github.com/knights-analytics/hugot)).
- **🚀 NEW 🚀** The "go" backend has been greatly optimized, **matching or exceeding "xla:cpu" speeds on many FNN and Transformer workloads** (try out the [UCI-Adult/Census model](https://gomlx.github.io/gomlx/notebooks/uci-adult.html)):
  - **Hierarchical 3-Level Parallel Scheduler**: Replaced `workerspool` with a persistent, deadlock-free scheduler prioritizing `Inter-Call` > `Intra-Op` > `Inter-Op` parallelism with dynamic graph execution, Guided Self-Scheduling (GSS), and $2 \times W$ proportional chunking to minimize synchronization overhead and maximize cache locality.
  - **Improved Buffer & Constant Memory Management**: Shared constants across compilations, exact-sized non-pooled constant allocations, and one-time GEMM weight panel pre-packing with automatic raw buffer eviction.
  - **Broadened SIMD Support (AMD64 & ARM64)**: Uses Go 1.27 portable `simd` across platforms alongside handwritten assembly microkernels for **AMD64** (`AVX2` and `AVX-512`) and **ARM64** (`NEON` and Apple `SME` on Darwin and Linux)—reaching up to **2.51 TFlops/s** on Apple M6 (**20×–25× faster** than `nosimd`) and outperforming `xla:cpu` by **1.38×** on `all-MiniLM-L6-v2` sentence encoding. Also added SIMD convolution implementations.

## 🗺️ Overview

**GoMLX** is a full-featured ML framework, supporting various well-known ML components  
from the bottom to the top of the stack. But it is still only a slice of what a major ML library/framework should provide 
(like TensorFlow, Jax, or PyTorch).

### GoMLX Examples

**Training examples:**
  * [UCI-Adult/Census model](https://gomlx.github.io/gomlx/notebooks/uci-adult.html);
  * [How do KANs learn ?](https://gomlx.github.io/gomlx/notebooks/kan_shapes.html); 
  * [Cifar-10 demo](https://gomlx.github.io/gomlx/notebooks/cifar.html); 
  * [MNIST demo (library and command-line only)](https://github.com/gomlx/gomlx/tree/main/examples/mnist)
  * [Dogs & Cats classifier demo](https://gomlx.github.io/gomlx/notebooks/dogsvscats.html); 
  * [IMDB Movie Review demo](https://gomlx.github.io/gomlx/notebooks/imdb.html); 
  * [Diffusion model for Oxford Flowers 102 dataset (generates random flowers)](examples/oxfordflowers102/OxfordFlowers102_Diffusion.ipynb);
    * [Flow Matching Study Notebook](https://gomlx.github.io/gomlx/notebooks/flow_matching.html) based on Meta's ["Flow Matching Guide and Code"](https://ai.meta.com/research/publications/flow-matching-guide-and-code/).
  * [GNN model for OGBN-MAG (experimental)](examples/ogbnmag/ogbn-mag.ipynb).
  * Last, a trivial [synthetic linear model](https://github.com/gomlx/gomlx/blob/main/examples/linear/linear.go), for those curious to see a barebones simple model.
  * Neural Style Transfer 10-year Celebration: [see a demo written using GoMLX](https://github.com/janpfeifer/styletransfer/blob/main/demo.ipynb) of the [original paper](https://arxiv.org/abs/1508.06576).
  * [Triplet Losses](https://github.com/gomlx/gomlx/blob/main/ml/train/losses/triplet.go): various negative sampling strategies as well as various distance metrics.
  * [AlphaZero AI for the game of Hive](https://github.com/janpfeifer/hiveGo/): it uses a trivial GNN to evaluate
    positions on the board. It includes a [WASM demo (runs GoMLX in the browser!)](https://janpfeifer.github.io/hiveGo/www/hive/) and a command-line UI to test your skills!

**Inference Examples:**

  * **🚀 NEW 🚀** [SAM2: Segment Anything Model (Facebook)](https://github.com/gomlx/go-huggingface/blob/main/models/sam2/README.md): model to segment images (videos version not ported yet).
  * **🚀 NEW 🚀** [Gemma4-4B-it library and demo](https://github.com/gomlx/go-huggingface/tree/main/examples/gemma4-e4bit): 
    Google's new free generative LLM, instruction tuned. See also [HuggingFace's "google/gemma-4-E4B-it" model page](https://huggingface.co/google/gemma-4-E4B-it).
  * [KaLM-Gema3 12B parameters](https://github.com/gomlx/go-huggingface/tree/main/examples/kalmgemma3): 
    Tencent's top-ranked sentence encoder for RAGs, using [go-huggingface](https://github.com/gomlx/go-huggingface/) to 
    load the model and tokenizer, and **GoMLX** to execute it. 
  * [Gemma 3 270M](https://github.com/gomlx/gomlx/tree/main/examples/gemma3): Demonstrates ONNX-converted
    text generation (LLM) using the [onnx-community/gemma-3-270m-it-ONNX](https://huggingface.co/onnx-community/gemma-3-270m-it-ONNX) 
    model with GoMLX. 
    It uses the [`gomlx/onnx-gomlx`](https://github.com/gomlx/onnx-gomlx) package to convert the model, and [`gomlx/go-huggingface`](https://github.com/gomlx/go-huggingface) to download the model and run the tokenizer.
  * **🚀 NEW 🚀** [GPT-2](https://github.com/gomlx/gomlx/tree/main/examples/gpt2): Demonstrates text generation using
    the new (experimental) transformer and generator packages.
  * [BERT-base-NER](https://github.com/gomlx/gomlx/tree/main/examples/BERT-base-NER): A BERT-base model fine-tuned
    for Named Entity Recognition. It's also an ONNX-converted model from [dslim/bert-base-NER model](https://huggingface.co/dslim/bert-base-NER) from HuggingFace.
  * [MixedBread Reranker v1](https://github.com/gomlx/gomlx/tree/main/examples/mxbai-rerank): A cross-encoder reranking 
    example, see [HuggingFace MixedBread Reranker v1 page](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v1).
    It uses the [`gomlx/onnx-gomlx`](https://github.com/gomlx/onnx-gomlx) package to convert the model, and [`gomlx/go-huggingface`](https://github.com/gomlx/go-huggingface) to download the model and run the tokenizer.


### Backends

GoMLX is a friendly "intermediary ML API", that hosts a common API and a library
of ML layers and such. But per-se it doesn't execute any computation: it relies
on different backends to compile and execute the computation on very different
hardware.

The supporting backend package must always be included in a GoMLX program, and the
default backends (`xla`, `go`, `cuda` on Linux/Windows, `mps` and `mlx` on Darwin, and optionally `onnx`, see below) are included if you import:

```
import _ "github.com/gomlx/gomlx/backends/default"
```

At runtime, it will pick the fastest backend available to you, but you can specify which backend to use by setting the `GOMLX_BACKEND` environment variable (e.g. `export GOMLX_BACKEND=xla:cuda`, `export GOMLX_BACKEND=cuda`, `export GOMLX_BACKEND=xla:cpu`, `export GOMLX_BACKEND=mlx`, `export GOMLX_BACKEND=mps`, or `export GOMLX_BACKEND=go`).

There is a common `compute.Backend` interface defined in
[`github.com/gomlx/compute`](https://github.com/gomlx/compute). And there are 6
different implementations (more planned in the future):

   1. **`xla`**: [OpenXLA](https://github.com/openxla/xla) backend for CPUs, GPUs, and TPUs. State-of-the-art as these things go, but only static-shape.
      For linux/amd64, linux/arm64 (CPU) and darwin/arm64 (CPU) for now. The Go API is defined under the [go-xla](https://github.com/gomlx/go-xla) project,
      in `github.com/gomlx/go-xla/compute/xla/autoinstall`. It is included by default.
   2. **`go`**: a pure Go backend (no C/C++ dependencies), implemented in `github.com/gomlx/compute/gobackend`, but included by default.
      It is slower than XLA for large training workloads, but very portable (compiles to WASM/Windows/etc.) and fast on CPU.
      * **SIMD support**: portable Go 1.27 `simd` vectorization plus handwritten assembly microkernels for **AMD64** (`AVX2`, `AVX-512`) and **ARM64** (`NEON`, Apple `SME` on Darwin and Linux) across `DotGeneral`/`FusedDense`, `FusedScaledDotProductAttention`, reductions, binary broadcasts, and half-precision (`Float16`/`BFloat16`).
      * **🚀 NEW 🚀**: hierarchical 3-level parallel scheduler (`Inter-Call` > `Intra-Op` > `Inter-Op`) with asymmetric CPU cluster awareness (Super, Performance, and Efficiency cores), **fused operations**, constant weight panel caching, and quantization support.
      * See also [GoMLX compiled to WASM to power the AI for a game of Hive](https://janpfeifer.github.io/hiveGo/www/hive/)
      * Supports dynamic shapes.
   3. **[onnx](https://github.com/gomlx/compute-onnx)**: A backend that uses ONNX Runtime to execute GoMLX graphs: for Linux/Windows AMD64 only. Build with tag `--tags=onnx` to get it imported by `github.com/gomlx/gomlx/backends/default`, or import it directly from `github.com/gomlx/compute-onnx`. It supports CPU (`GOMLX_BACKEND="onnx:cpu"`), GPU (`"onnx:cuda"` or `"onnx:gpu"`), WASM CPU (`"onnx:wasm"`), WASM GPU (`"onnx:webgpu"`) and the exeperimental WASM WebNN (`"onnx:webnn"`).
   4. **🚀 NEW 🚀** **[`mps`](https://github.com/gomlx/go-darwinml)** and **[`mlx`](https://github.com/gomlx/go-darwinml)**: Apple Silicon GPU backends for Darwin (macOS) in [`github.com/gomlx/go-darwinml`](https://github.com/gomlx/go-darwinml), both included by default on Darwin builds (can be excluded with `-tags=nomps` or `-tags=nomlx`):
      * **`mps`** (`github.com/gomlx/go-darwinml/compute/mps`): Uses Apple's system Metal Performance Shaders Graph (`MPSGraph`) framework (no external libraries required).
      * **`mlx`** (`github.com/gomlx/go-darwinml/compute/mlx`): Uses Apple's [MLX](https://github.com/ml-explore/mlx) framework (`brew install mlx`), supporting both compiled static execution (`GOMLX_BACKEND=mlx`) and native dynamic shapes (`GOMLX_BACKEND=mlx:dynamic`).
      * Note that with the ARM64 `NEON` and Apple `SME` SIMD acceleration in the `"go"` backend, `"go"` is often faster than `"mps"`/`"mlx"` on Macs for small-to-medium workloads.
   5. **🚀 NEW 🚀** **[`cuda`](https://github.com/gomlx/compute-cuda)**: A **Pure-Go (`CGO_ENABLED=0`) direct CUDA backend** in [`github.com/gomlx/compute-cuda`](https://github.com/gomlx/compute-cuda) that dynamically loads NVIDIA's Driver API (`libcuda.so.1`/`nvcuda.dll`) and cuBLAS at runtime and executes embedded `compute_75` PTX kernels directly on NVIDIA GPUs (Turing RTX 2080 Ti through Blackwell RTX 5090). Included by default in `backends/default` on Linux (`amd64`/`arm64`) and Windows (`amd64`) — select with `GOMLX_BACKEND=cuda` (or `cuda:device=<N>`), or exclude with `-tags=nocuda`. Supports native dynamic shapes (`DynamicShapesNative`), full `FusedOps` (including FlashAttention-style SDPA), and all 12 GGML quantized formats.

### Highlights

Some selected highlights:

* **🚀 NEW 🚀**: **ARM64 NEON & Apple SME SIMD Support + Improved Parallel Scheduler** in the pure Go backend (`gobackend`): handwritten NEON and `FEAT_SME` microkernels for Darwin and Linux ARM64 (reaching up to **2.51 TFlops/s** on Apple Silicon), asymmetric CPU cluster scheduling, and a hierarchical 3-level parallel scheduler (`Inter-Call` > `Intra-Op` > `Inter-Op`) with constant weight panel caching.
* **🚀 NEW 🚀**: **Gradient checkpointing**: trade-off memory usage for recomputation when training large models, with a very simple API.
* **🚀 NEW 🚀**: Save models to a `.onnx` file, that can be used with ONNX Runtime. See example in [UCI-Adult demo](https://github.com/gomlx/gomlx/blob/main/examples/adult/demo/save_onnx.go).
* **Parameter-efficient fine-tuning (PEFT / LoRA)**: Zero-code-change fine-tuning via post-linear hooks across `FNN`, `Dense`, and `MultiHeadAttention`. Configure via hyperparameters (`peft_adapter`, `peft_rank`, `peft_target_modules`), with automatic base-weight freezing and multi-adapter support. See the [PEFT guide](docs/peft.md).

* HuggingFace Go compatibility with [go-huggingface](https://github.com/gomlx/go-huggingface):
  - Download files from models/datasets sharing the same cache framework as the python version.
  - Tokenizers for various classes in pure Go, downloaded directly from HuggingFace.
  - Datasets iterators (using Apache's Parquet format), to experiment with standard datasets.
  - Model parameters reading from GGUF or `safetensors` format.
  - Model conversion to GoMLX (some models at least) with a compatible `transformer` library. Includes support to
    sentence embedding (equivalent to `sentence_transformer` Python library). 
* Convert ONNX models to GoMLX with [onnx-gomlx](https://github.com/gomlx/onnx-gomlx): both as an alternative for 
  `onnxruntime` (leveraging XLA), but also to further fine-tune models. 
* [Docker "gomlx_jupyterlab"](https://hub.docker.com/r/janpfeifer/gomlx_jupyterlab) with integrated JupyterLab 
  and [GoNB](https://github.com/janpfeifer/gonb) (a Go kernel for Jupyter notebooks)
* Autodiff: automatic differentiation—only gradients for now, no jacobian.
* `Store` and `Scope`: simple variable management for ML models.
* ML layers library with the most popular machine learning "layers": FFN layers,  
  various activation functions, layer and batch normalization, DyT (Dynamic Tanh normalizer, https://arxiv.org/abs/2503.10622), convolutions, pooling, dropout, Multi-Head-Attention
  (for transformer layers), LSTM, KAN (B-Splines, [GR-KAN/KAT networks](https://arxiv.org/abs/2409.10594), 
  Discrete-KAN, PiecewiseLinear KAN), PiecewiseLinear (for calibration and normalization), various regularizations,
  FFT (reverse/differentiable), learnable rational functions (both for activations and [GR-KAN/KAT networks](https://arxiv.org/abs/2409.10594)),
  VNN (Vector Neural Networks) for SO(3)-Equivariant/Invariant layers, etc.
* Training library, with some pretty-printing: 
  * Plots for Jupyter notebook, using [GoNB, a Go Kernel](https://github.com/janpfeifer/gonb).
  * Various debugging tools: collecting values for particular nodes for plotting, simply logging the value
    of nodes during training, stack-trace of the code where nodes are created.
* `gomlx_checkpoints`, the command line tool to inspect checkpoint of train(-ing) models, **generate plots**
  with loss and arbitrary evaluation metrics using [Vizb](https://vizb.goptics.org/) (a separate CLI tool --
  `--plot` is the only flag that needs it installed; everything else works without it).
  See [`cmd/gomlx_checkpoints/README.md`](cmd/gomlx_checkpoints/README.md) for usage details.
  It also allows plotting different models together, to compare their evolution, and `-loop` gives you a
  live, auto-refreshing view while a model is still training.
* Various optimizers: SGD, Adam (AdamW and Adamax).
* Various losses and metrics.
* Read Numpy arrays into GoMLX tensors -- see package `github.com/gomlx/gomlx/core/tensors/numpy`.
* **Distributed Execution** (**experimental**) across multiple GPUs or TPUs with little hints from the user.
  One only needs to configure a distributed dataset, and the trainer picks up from there.
  See code change in [UCI-Adult demo](https://github.com/gomlx/gomlx/blob/main/examples/adult/demo/main.go#L222). **Experimental**, 
  please report any issues and help us improve it.

## 🚀 v0.28.0 Release 🚀

<img align="right" src="docs/gomlx_gopher_hiking.jpeg" alt="GoMLX Gopher" width="220px"/>

**Large API and package re-organization:**

- `backends` moved to `github.com/gomlx/compute` repository!
  - Packages `backends`, `dtypes`, `shapes` and `distributed` moved to `github.com/gomlx/compute`.
  - The _"go"_ backend is now implemented in `github.com/gomlx/compute/gobackend` (it's been greatly improved as well).
  - The _"xla"_ backend is now implemented in `github.com/gomlx/go-xla/compute/xla` (or to include the auto-installation
    feature, import `github.com/gomlx/go-xla/compute/xla/autoinstall`).
- Removed `pkg/` prefix from the top-level packages (no need with `internal/` special handling).
- The `context.Context` variable container was redesigned (and simplified) into `model.Store` (the container) and `model.Scope` (a pointer to a `Store` with the current scope).
- The `train.Dataset` (package `ml/train`) interface was modernized (and simplified) to use Go's standard iterators. Also now with clearer ownership rules.
- The `train.NewTrainer` now uses a generic `modelFn` type, with a friendlier more flexible signature, using generics and the `ModelFnCompatible` constraint.

**New GoMLX Documentation: [gomlx.github.io](https://gomlx.github.io/)**

**New features:**

* Dynamic shapes support for GoMLX: **alpha**/**experimental**, only for the Go backend (XLA only supports static shapes).
  But it will allow more efficient and padding-free (sometimes) models with Go. It also opens up better support
  for ONNXRuntime backend (a goal for after the v0.28 release).  
* Improvements and some SIMD support for the Go backend (now in repo `github.com/gomlx/compute/gobackend`).
* Gradient checkpointing.
* DyT normalizer.
* New `SchedulingBarrier` and `OptimizationBarrier` primitives.
* Proper KV-Cache implementation.
* Package `transformer` improvements, supporting newer models (Gemma4, etc.)
* Updates to `FusedScaledDotProductAttention`, including adding support to the corresponding VJP: enabling the **flash attention** in XLA+CUDA.

> [!Tip]
> See more details in our [CHANGELOG](docs/CHANGELOG.md), including how to use `cmd/convert_v0.28`, 
> a tool that facilitates the changes needed to move to the new API.

## 👥 Support

* Discussion in the [Slack channel #gomlx](https://gophers.slack.com/archives/CHANNEL_ID) (you can [join the slack server here](https://invite.slack.golangbridge.org/)).
* [Q&A and discussions](https://github.com/gomlx/gomlx/discussions/categories/q-a)
* [Issues](https://github.com/gomlx/gomlx/issues)
* Random brainstorming on projects: just start a Q&A, and I'm happy to meet in discord somewhere or VC.
* [Google Groups: groups.google.com/g/gomlx-discuss](https://groups.google.com/g/gomlx-discuss)

## <a id="installation"></a>🛠️ + ⚙️ Installation 

**For most users, no installation is needed.**

**For XLA**, it will by default auto-install the required XLA PJRT plugins (for CPU, GPU and TPUs; Linux and Macs)
in the user's local lib directory (`$HOME/.local/lib/go-xla` in Linux; `$HOME/Library/Application Support/go-xla` in Mac;
`$HOME\AppData\Local\go-xla` in Windows).
It can be disabled by setting `GOMLX_NO_AUTO_INSTALL` or programmatically by calling `xla.EnableAutoInstall(false)`).

If you want to manually pre-install for building production dockers, a specific version, or such custom setups,
see [github.com/gomlx/go-xla](https://github.com/gomlx/go-xla) for details, 
there is a self-explanatory simple installer program.

If you want to use only a pure **Go backend**, simply do `import _ "github.com/gomlx/compute/gobackend"` and 
there is no need to install anything.

## 🐳  [Pre-built Docker](https://hub.docker.com/r/janpfeifer/gomlx_jupyterlab)

The easiest to start playing with it, it's just [pulling the docker image](https://hub.docker.com/r/janpfeifer/gomlx_jupyterlab)
that includes **GoMLX** + [JupyterLab](https://jupyterlab.readthedocs.io/) + [GoNB](https://github.com/janpfeifer/gonb) (a Go kernel for Jupyter) and 
Nvidia's CUDA runtime (for optional support of GPU) pre-installed -- it is ~5Gb to download.

From a directory you want to make visible in Jupyter, do:
> For GPU support add the flag `--gpus all` to the `docker run` command below.

```bash
docker pull janpfeifer/gomlx_jupyterlab:latest
docker run -it --rm -p 8888:8888 -v "${PWD}":/home/jupyter/work janpfeifer/gomlx_jupyterlab:latest
```

It will display a URL starting with `127.0.0.1:8888` in the terminal (it will include a secret token needed) that you can open in your browser.

You can open and interact with the tutorial from there, it is included in the docker under the directory `Projects/gomlx/examples/tutorial`.

More details on the [docker here](docker/jupyterlab/README.md).

It runs on Windows as well: _Docker Desktop_ uses WSL2 under the hood.

## 🧭 Documentation & Tutorial

* **[gomlx.github.io](https://gomlx.github.io/)** - Most up-to-date documentation with an easy _get started_ section, along with the more comprehensive details of each aspect.
* **[Tutorial notebook](examples/tutorial/tutorial.ipynb)** - It covers a bit of everything in a nice to use/read Jupyter notebook.

After that, look at the demos in the [examples/](https://github.com/gomlx/gomlx/tree/main/examples) directory.

The library itself is well-documented (pls open issues if something is missing), and the code is
not too hard to read. 
_Godoc_ is available in [pkg.go.dev](https://pkg.go.dev/github.com/gomlx/gomlx).

Finally, feel free to ask questions: time allowing (when not at work), I'm always happy to help: 
I'm often connected to [Slack channel #gomlx](https://app.slack.com/client/T029RQSE6/C08TX33BX6U);
alternatively the [groups.google.com/g/gomlx-discuss](https://groups.google.com/g/gomlx-discuss).

### 🤖 AI Coding Agent Skill

GoMLX ships an [Agent Skill](https://agentskills.io/) under [`.agents/skills/golang-gomlx/`](.agents/skills/golang-gomlx/SKILL.md) (with references for `core/graph`, `ml/layers`, dynamic shapes, training/PEFT, `go-huggingface`, and `onnx-gomlx`) that helps AI coding agents (Claude Code, Antigravity, Cursor, Codex, Copilot, OpenCode, etc.) write accurate GoMLX code.

Install it into your Go project (or globally with `-g`) using the open `skills` CLI:

```bash
npx skills add gomlx/gomlx
# Or install globally across all your projects:
npx skills add gomlx/gomlx@golang-gomlx -g
```

You can also manually copy or symlink `.agents/skills/golang-gomlx/` into your agent's skills directory (e.g. `.agents/skills/`, `~/.claude/skills/`, or `~/.gemini/skills/`).

### Inference & Productionization

Inference or serving a model is done currently by using the Go code used to create the model along with the checkpoint
with the trained weights and hyperparameters used to train the model. 
In other words, it uses the same tools used for training.

It's straightforward for instance, to create a Docker with a pretrained model and serve it from there.
Or include it in your own application.

For a simple example of how to do this and export a model inference as a library, see 
[`.../examples/cifar/classifer`](https://github.com/gomlx/gomlx/blob/main/examples/cifar/classifier/classifier.go), 
and its use in the last cells of the [Cifar-10 demo](https://gomlx.github.io/gomlx/notebooks/cifar.html).

In the future we plan to also export models to ONNX or XLA's StableHLO, and one could use tools that serve those directly,
without linking GoMLX -- it will save a little executable size.

## 🎯 Long-term Goals

<img align="right" src="docs/gomlx_animation.apng" alt="GoMLX Machine Learning Animation" width="220px"/>

1. Building and training models in Go -- as opposed to Python (or some other language) -- with focus on:
   - Being easy(ier) to read and reason about, leading the user to a correct and transparent mental
     model of what is going on. Even if that means being more verbose when writing.
   - Clean, separable APIs: individual APIs should be self-contained and decoupled where possible.
   - Composability: Any component should be replaceable, so they can be customized and experimented with.
     That means sometimes more coding (there is not one magic train object that does everything),
     but it makes it clear what is happening, and to replace parts with custom versions.
   - Up-to-date documentation: if the documentation is not there or if it's badly written, it's as 
     if the code was not there either.
   - Clear and actionable error reporting
2. To be a productive research and educational platform to experiment with new ML ideas and learn.
   - Support mirrored training on multiple devices and various forms of distributed training (model and/or data
     parallelism), in particular to support for large language models and similarly large model training.
3. To be a robust and reliable platform for production. Some subgoals:
   - Support modern accelerator hardware like TPUs and GPUs.
   - Multiple backends beyond XLA, e.g:  llamacpp, WebNN (with Wasm), pure Go version, etc.
   - Import pre-trained models from [Hugging Face Hub](https://huggingface.co/models) and allow fine-tuning.
     Already working for many models, including ONNX support in [onnx-gomlx](https://github.com/gomlx/onnx-gomlx).  
   - Compile models to binary as in C-libraries and/or WebAssembly, to be linked and consumed (inference) anywhere
     (any language).

## 🤔 FAQ

- **What are the environment variables used by GoMLX?** 
  - `GOMLX_BACKEND`: defines the backend engine to use (if using `backends.New()`). The value is formatted as "<backend_name>[:<backend_config>]",
    with the config part being optional. Examples:
    - `GOMLX_BACKEND=go`: Use the Go backend, the pure Go implementation that is very portable and SIMD-accelerated.
    - `GOMLX_BACKEND=mps`: Use the Apple Silicon Metal Performance Shaders Graph (`MPSGraph`) GPU backend on Darwin (macOS).
    - `GOMLX_BACKEND="xla"`: Use XLA for whatever the default plugin is (it uses `cuda` if available).
    - `GOMLX_BACKEND="xla:help"`: It will print out documentation on all options for the `"xla"` backend, and return
      an error.
    - `GOMLX_BACKEND="xla:cpu"`: Use XLA (the faster backend, only runs on Linux now) for CPU
    - `GOMLX_BACKEND="xla:cuda"`: Use XLA for Nvidia CUDA; Or set it to `xla:cuda,preallocate=false` to prevent it
      from preallocating 75% of the GPU memory.
    - `GOMLX_BACKEND="xla:/path/to/my/pjrt_plugin.so"`: Use XLA with an arbitrary PJRT. PJRT is a plugin system for XLA to support different hardware.
      One can install PJRTs built for NVIDIA GPUs (there is an installation script for that), there is also one for ROCm (not tested by the author),
      for TPU (Google Cloud) and reports of PJRTs being built to even new accelerators (e.g.: [TensTorrent XLA](https://github.com/tenstorrent/tt-xla))
  - For the native Go backend:
    - `GOMLX_GO_SIMD_AVX512`: set to `0` or `false` to disable AVX512 SIMD implementation in the native Go backend. The default is enabled if AVX512 is present.
    - `GOMLX_GO_SIMD_AVX2`: set to `0` or `false` to disable AVX2 SIMD implementation in the native Go backend. The default is enabled if AVX2 is present.
    - `GOMLX_GO_SIMD_NEON`: set to `0` or `false` to disable ARM64 NEON SIMD implementation in the native Go backend. The default is enabled if NEON is present.
    - `GOMLX_GO_SIMD_SVE`: set to `0` or `false` to disable ARM64 SVE SIMD implementation in the native Go backend. The default is enabled if SVE is present.
    - `GOMLX_GO_SIMD_SME`: set to `0` or `false` to disable ARM64 Scalable Matrix Extension (`FEAT_SME`) implementation in the native Go backend. The default is enabled if SME is present.
    - `GOMLX_GO_FUSION`: if set to `0`, `false` to disable fused operations in the native Go backend. The default is enabled.
  - For the [XLA backend](https://github.com/gomlx/go-xla/tree/main/compute/xla)
    - `PJRT_PLUGIN_LIBRARY_PATH`: the underlying XLA backend uses this variable as an extra directory to search for plugin locations.
      It searches for the systems library paths (`$LD_LIBRARY_PATH`, `/etc/ld.so.conf`), the default `/usr/local/lib/gomlx/pjrt` and `$PJRT_PLUGIN_LIBRARY_PATH` if set.
    - `GOMLX_NO_AUTO_INSTALL`: if set to `1`, GoMLX will not automatically install PJRTs when running on a system without them.
    - `XLA_FLAGS`: optional controls for XLA backend. It should be set to a semicolon (";") separated list of options. If you set to `--help` 
      the backend will print out some help for all options. There is also a description on the page [XLA Flags Guidance](https://openxla.org/xla/flags_guidance).
  - `GOMLX_TENSOR_SUMMARY_SIZE`: when a tensor is printed, it only displays by default the first and last 3 elements of each row. 
    Set this to a number to change this default.
- **What backends to include when using GoMLX?**
  - The recommendation is to use `import _ "github.com/gomlx/gomlx/backends/default"` which will import `xla` (or the alias `stablehlo`), `mps` (on Darwin), and
    `go` backends. If you add `-tags=noxla` to the compiler it won't include the XLA backend (and `-tags=nomps` on Darwin will exclude the MPS backend).
  - `import _ "github.com/gomlx/compute/gobackend"` to include only `go` (no C++ dependencies)
  - `import _ "github.com/gomlx/go-xla/compute/xla/autoinstall"` to import only XLA (with the auto-installer).
  - `import _ "github.com/gomlx/go-darwinml/compute/mps"` to import only the Apple Silicon MPSGraph backend on macOS.
- **Where are AI context files for (Gemini, Claude, SKILLS.md, etc.)**
  - To prevent cluttering the root folder of the project, they are all moved to the `.agents/` directory and also included in the `.gitignore`. This way
    one can simply symbolic link whichever AI configuration file they use to the root directory of their local copy to use them.

## 🤝 Collaborating

The project is looking forward to contributions from anyone interested. 
Many parts are not yet set in stone, so there is plenty of space for improvements and re-designs for those interested
and with good experience in Go, Machine Learning, and APIs in general. See the [TODO file](docs/TODO.md)
for inspiration.

No governance guidelines have been established yet.

See the section Support above to get in touch (Slack channel or Google Groups)!

## 💖 Support the Project

If you find this project helpful, please consider [supporting our work through GitHub Sponsors](https://github.com/sponsors/gomlx).

Your contribution helps us (currently mostly [me](https://github.com/janpfeifer)) dedicate more time to maintenance
and add new features for the entire GoMLX ecosystem.

It also helps us acquire access (buying or cloud) to hardware for more portability: e.g.: ROCm, Apple Metal (GPU), 
Multi-GPU/TPU, NVidia DGX Spark, Tenstorrent, etc.

And we are happy to prioritize features for donations.

## 🚀 Advanced Topics

* [CHANGELOG](docs/CHANGELOG.md)
* [Debugging](https://gomlx.github.io/docs/debugging/)
* [Error Handling](https://gomlx.github.io/docs/error-handling/)
* [Developing in GoMLX](https://gomlx.github.io/docs/developing/)
* [TODO](docs/TODO.md)

##  💖 Thanks

* [Go](golang.org)
* [OpenXLA](https://github.com/openxla/xla)
* [TensorFlow](https://www.tensorflow.org/)
* [Jax](https://github.com/jax-ml/jax)
* [PyTorch](https://pytorch.org/)
* [ONNX](https://onnx.ai/)
* [ONNX Runtime](https://onnxruntime.ai/)
* [HuggingFace](https://huggingface.co/)

## ⚖️ License 

> Copyright 2026 Jan Pfeifer & other GoMLX authors

**GoMLX** is distributed under the terms of the [Apache License Version 2.0](https://github.com/gomlx/gomlx/blob/main/LICENSE).
Unless it is explicitly stated otherwise, any contribution intentionally submitted for inclusion in this project shall be licensed under [Apache License Version 2.0](https://github.com/gomlx/gomlx/blob/main/LICENSE)
without any additional terms or conditions.

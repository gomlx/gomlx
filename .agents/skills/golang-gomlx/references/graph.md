# GoMLX `graph` Package Reference

This table maps common functions from the `core/graph` package to their PyTorch equivalents, to help AI agents understand their purpose.

**Note**: It is assumed that the `graph` package is dot-imported (`import . "github.com/gomlx/gomlx/core/graph"`), so these functions can be called directly without the `graph.` prefix.

| GoMLX `graph` Function | Description | PyTorch Equivalent |
|---|---|---|
| **Element-wise Math** | | |
| `Add(a, b)` | Adds two nodes element-wise. Supports broadcasting. | `a + b` |
| `Sub(a, b)` | Subtracts `b` from `a` element-wise. | `a - b` |
| `Mul(a, b)` | Multiplies two nodes element-wise. | `a * b` |
| `Div(a, b)` | Divides `a` by `b` element-wise. | `a / b` |
| `Abs(x)` | Element-wise absolute value. | `torch.abs(x)` |
| `Exp(x)` / `Expm1(x)` | Element-wise exponential `e^x` and `e^x - 1` (accurate near 0). | `torch.exp(x)` / `torch.expm1(x)` |
| `Log(x)` | Element-wise natural logarithm. | `torch.log(x)` |
| `Log1p(x)` | Element-wise `log(1 + x)`. | `torch.log1p(x)` |
| `Sqrt(x)` / `Rsqrt(x)` | Element-wise square root and reciprocal square root `1 / sqrt(x)`. | `torch.sqrt(x)` / `torch.rsqrt(x)` |
| `Square(x)` | Element-wise square. | `torch.square(x)` |
| `Pow(x, y)` | Element-wise power `x^y`. | `torch.pow(x, y)` |
| `Max(a, b)` | Element-wise maximum of two nodes. | `torch.maximum(a, b)` |
| `Min(a, b)` | Element-wise minimum of two nodes. | `torch.minimum(a, b)` |
| `Sigmoid(x)` / `Logistic(x)` | Element-wise sigmoid activation function. | `torch.sigmoid(x)` |
| `Sin(x)`, `Cos(x)`, `Tanh(x)` | Element-wise trigonometric functions. | `torch.sin(x)`, `torch.cos(x)`, `torch.tanh(x)` |
| `Sinh(x)`, `Cosh(x)`, `Asinh(x)`, `Acosh(x)`, `Atanh(x)` | Element-wise hyperbolic and inverse hyperbolic trigonometric functions. | `torch.sinh(x)`, `torch.cosh(x)`, `torch.asinh(x)`, `torch.acosh(x)`, `torch.atanh(x)` |
| **Shape & Tensor Manipulation** | | |
| `Reshape(x, dims...)` | Reshapes a node to the given dimensions. | `torch.reshape(x, dims)` or `x.view(dims)` |
| `TransposeAllDims(x)` | Reverses the order of all dimensions (similar to `.T` in 2D). | `x.T` (for 2D) |
| `Transpose(x, axes...)` | Permutes the dimensions according to the given axes. | `torch.permute(x, axes)` |
| `ExpandAxes(x, axes...)` | Inserts dimensions of size 1 at the specified axes. | `torch.unsqueeze(x, axis)` |
| `Squeeze(x, axes...)` | Removes dimensions of size 1 at the specified axes. | `torch.squeeze(x, axis)` |
| `Slice(x, axisSpecs...)` | Slices a tensor. Uses `AxisElem(i)`, `AxisRange(start, end)`, or `AxisRangeFromStart()` for specs. *(Does not support packed sub-byte dtypes directly; use `nn.QuantizedGather` or `Bitcast`/`ConvertDType` first.)* | `x[start:end]` |
| `Gather(x, indices)` | Gathers slices from `x` at `indices`. *(For packed sub-byte or quantized embedding tables, use `nn.QuantizedGather`.)* | `torch.gather` / indexing |
| `GatherAxis(x, indices, axis)` | Gathers slices from `x` along a single `axis` (negative axes supported), replacing `axis` with `indices`'s shape without transposing `x`. | `torch.index_select` / `np.take` |
| `Concatenate(nodes, axis)` | Concatenates a list of nodes along the specified axis. | `torch.cat(nodes, dim=axis)` |
| `Stack(axis, nodes...)` | Stacks a list of nodes along a new axis. | `torch.stack(nodes, dim=axis)` |
| `BroadcastToShape(x, shape)` | Broadcasts a node to a target shape. | `x.expand(shape)` |
| `BroadcastToDims(x, dims...)` | Broadcasts a node to target dimensions. | `x.expand(dims...)` |
| `BroadcastPrefix(x, prefixDims...)` | Broadcasts a node by adding the prefix dimensions. | `x.expand(prefixDims + x.shape)` |
| `Pad(x, padding...)` | Pads a tensor. | `torch.nn.functional.pad(x, ...)` |
| **Reduction** | | |
| `ReduceAllSum(x)` | Computes the sum of all elements. | `torch.sum(x)` |
| `ReduceSum(x, axes...)` | Computes the sum along the specified axes. | `torch.sum(x, dim=axes)` |
| `ReduceAllMean(x)` | Computes the mean of all elements. | `torch.mean(x)` |
| `ReduceMean(x, axes...)` | Computes the mean along the specified axes. | `torch.mean(x, dim=axes)` |
| `ReduceAllMax(x)` | Computes the maximum of all elements. | `torch.max(x)` |
| `ReduceMax(x, axes...)` | Computes the maximum along the specified axes. | `torch.amax(x, dim=axes)` |
| `ReduceAllMin(x)` | Computes the minimum of all elements. | `torch.min(x)` |
| `ReduceMin(x, axes...)` | Computes the minimum along the specified axes. | `torch.amin(x, dim=axes)` |
| `ArgMax(x, axis)` | Returns the index of the maximum value along an axis. | `torch.argmax(x, dim=axis)` |
| `TopK(x, k, axis)` / `BottomK(x, k, axis)` | Returns `(values, indices)` of the largest / smallest `k` elements along `axis` (differentiable w.r.t. `values`). | `torch.topk(x, k, dim=axis, largest=True/False)` |
| `CumSum(x, axis, opts...)` / `CumMax(x, axis, opts...)` | Cumulative sum / maximum along `axis` (`&CumSumOptions{Exclusive, Reverse}`). | `torch.cumsum` / `torch.cummax` |
| `ReduceAndKeep(x, reduceFn, axes...)` | Reduces along axes but keeps the reduced dimensions (with size 1). | `torch.sum(x, dim=axes, keepdim=True)` (if reduceFn is sum) |
| **Linear Algebra & NN Ops** | | |
| `Dot(a, b).Product()` | Matrix multiplication (or dot product for 1D). Uses the `Dot` builder pattern. | `torch.matmul(a, b)` or `a @ b` |
| `Dot(a, b).General(aContAxes, aBatchAxes, bContAxes, bBatchAxes)` | Generalized dot product / tensor contraction. Uses the `Dot` builder pattern. | `torch.tensordot(a, b, dims)` |
| `Einsum(equation, operands...)` | Einstein summation convention. | `torch.einsum(equation, operands)` |
| `Convolve(x, kernel).Done()` | General convolution operation using a builder API. Chain methods like `Strides`, `PadSame`, then `Done()`. | `torch.nn.functional.conv1d`, `conv2d`, `conv3d` |
| `ConvTranspose(x, kernel).Done()` | Transposed convolution (deconvolution) builder alias for `Convolve` with `InputDilationPerAxis`, spatial kernel reversal, and transposed padding. Chain `Strides`, `PaddingPerDim`, `OutputPadding`, `Dilations`, `ChannelGroupCount`, `ChannelsAxis`, then `Done()`. | `torch.nn.functional.conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d` |
| `MaxPool(x).Done()` | Max pooling operation using a builder API. Chain methods like `Window`, `Strides`, then `Done()`. | `torch.nn.functional.max_pool1d`, `max_pool2d`, `max_pool3d` |
| `MeanPool(x).Done()` | Average pooling operation using a builder API. Chain methods like `Window`, `Strides`, then `Done()`. | `torch.nn.functional.avg_pool1d`, `avg_pool2d`, `avg_pool3d` |
| `Softmax(logits, axes...)` | Computes Softmax over the specified axes (dimensions). | `torch.softmax(logits, dim=axes)` |
| **Constants & Generation** | | |
| `Const(g, value)` / `ConstTensor(g, t)` | Creates a constant node in graph `g` from a Go value or `*tensors.Tensor` (`ConstTensor` automatically weak-caches per `Function` and invalidates on tensor mutation/finalization; `ConstCachedTensor` is deprecated). | `torch.tensor(value)` |
| `ConstDonatedTensor(g, t)` | Creates a constant node donating `t`'s buffer (zero-copy when already on `g.Backend()` and supported) and invalidating `t`. | N/A |
| `Scalar(g, dtype, value)` | Creates a scalar node in the graph `g`. | `torch.tensor(value, dtype=dtype)` |
| `Zeros(g, shape)` | Creates a tensor of zeros. | `torch.zeros(shape)` |
| `Ones(g, shape)` | Creates a tensor of ones. | `torch.ones(shape)` |
| `ZerosLike(x)` | Creates a tensor of zeros with the same shape and dtype as `x`. | `torch.zeros_like(x)` |
| `OnesLike(x)` | Creates a tensor of ones with the same shape and dtype as `x`. | `torch.ones_like(x)` |
| `Iota(g, shape, axis)` | Creates a sequence along `axis`. | `torch.arange(...)` or `torch.linspace(...)` |
| `IotaFull(g, shape)` | Creates a sequence taking the full flat length of the shape. | `torch.arange(np.prod(shape)).reshape(shape)` |
| **Control Flow & Selection** | | |
| `Where(condition, x, y)` | Selects elements from `x` or `y` based on `condition`. | `torch.where(condition, x, y)` |
| `Equal(a, b)` | Element-wise equality check. | `a == b` |
| `NotEqual(a, b)` | Element-wise inequality check. | `a != b` |
| `GreaterThan(a, b)` | Element-wise greater than check. | `a > b` |
| `LessThan(a, b)` | Element-wise less than check. | `a < b` |
| `IsNaN(x)` / `IsFinite(x)` | Element-wise NaN / finite-value checks (returns `Bool`). | `torch.isnan(x)` / `torch.isfinite(x)` |
| `LogicalAnd(a, b)` | Element-wise logical AND. | `torch.logical_and(a, b)` |
| `LogicalOr(a, b)` | Element-wise logical OR. | `torch.logical_or(a, b)` |
| `LogicalNot(x)` | Element-wise logical NOT. | `torch.logical_not(x)` |
| `ReduceLogicalAnd(x, axes...)` | Logical AND reduction along the specified axes. | `torch.all(x, dim=axes)` |
| `ReduceLogicalOr(x, axes...)` | Logical OR reduction along the specified axes. | `torch.any(x, dim=axes)` |
| `ReduceLogicalXor(x, axes...)` | Logical XOR reduction along the specified axes. | `torch.bitwise_xor.reduce(x, dim=axes)` (custom) |
| `ReduceBitwiseAnd(x, axes...)` | Bitwise AND reduction along the specified axes. | `torch.bitwise_and.reduce(x, dim=axes)` (custom) |
| `ReduceBitwiseOr(x, axes...)` | Bitwise OR reduction along the specified axes. | `torch.bitwise_or.reduce(x, dim=axes)` (custom) |
| `ReduceBitwiseXor(x, axes...)` | Bitwise XOR reduction along the specified axes. | `torch.bitwise_xor.reduce(x, dim=axes)` (custom) |
| `If(pred, trueBranch, falseBranch)` | Conditional execution inside the graph. `trueBranch` and `falseBranch` are `*Function` instances (e.g. from `NewClosure`). | `torch.cond(pred, trueBranch, falseBranch)` |
| `While(cond, body, initialState...)` | Loop execution inside the graph. `cond` and `body` are `*Function` instances. | `torch.while_loop` equivalent / native Python `while` |
| `NewClosure(g, func)` | Creates a `*Function` representing a sub-graph computation, used for `If` and `While`. | N/A (Tracing/JIT captures Python functions directly in PyTorch) |
| **Random Number Generation (RNG)** | | |
| `RNGState(algo)` / `RNGStateFromSeed(algo, seed)` | Creates an RNG state `*tensors.Tensor` for an explicit `RNGAlgorithm` (`RNGPhilox`, `RNGThreeFry`, `RNGSplitMix64`, `RNGPCG`, `RNGChaCha8`). Rejects `RNGDefault`. | `torch.Generator` |
| `RNGStateForBackend(b, algo)` / `RNGStateFromSeedForBackend(b, algo, seed)` | Creates an RNG state tensor tailored to `backend` (accepts `RNGDefault`). | N/A |
| `RNGStateForGraph(g, algo)` / `RNGStateFromSeedForGraph(g, algo, seed)` | Creates an RNG state constant `*Node` inside `g` (accepts `RNGDefault`). | N/A |
| `RNGBitGenerator(algo, rngState, shape)` | Generates uniform unsigned integer bits (`Uint8`/`Uint16`/`Uint32`/`Uint64`) and returns `(newRNGState, bits)`. Counter-based algos fall back to decomposed graphs if unsupported natively. | N/A |
| `RNGStateSplit(algo, rngState)` | Splits `rngState` into two independent RNG states `(state1, state2)`. | `jax.random.split` |
| `RandomUniform(algo, rngState, shape)` | Samples float/complex values in `[0.0, 1.0)` and returns `(newRNGState, values)`. | `torch.rand(shape)` |
| `RandomNormal(algo, rngState, shape)` | Samples standard normal `N(0, 1)` float values and returns `(newRNGState, values)`. | `torch.randn(shape)` |
| `RandomIntN(algo, rngState, N, shape)` | Samples integers uniformly in `[0, N)` and returns `(newRNGState, values)`. | `torch.randint(0, N, shape)` |
| **Autograd / Differentiation** (`core/autodiff`, `core/graph`) | | |
| `autodiff.Gradient(output, gradientNodes...)` | Computes the gradients of `output` with respect to the given `gradientNodes` (`github.com/gomlx/gomlx/core/autodiff`). | `torch.autograd.grad(output, gradientNodes)` |
| `StopGradient(x)` | Prevents gradients from flowing through `x` during backpropagation. | `x.detach()` |
| **Dynamic Shapes Operations** | | |
| `DimensionSize(x, axis)` | Returns scalar node with the dimension size (typically `Int64`, or backend's `DynamicDimDType`). | `x.size(dim)` (as tensor/symbol) |
| `DimensionSpecFor(x, axis)` | Extracts `DimensionSpec` for the specified axis (static or dynamic with name). | N/A |
| `DimensionSpecsFor(x)` | Extracts `DimensionSpec`s for all axes of `x`. | N/A |
| `DynamicReshape(x, specs...)` | Reshapes according to `DimensionSpec`s (falls back to `Reshape` if all static). | `torch.reshape(x, dims)` |
| `DynamicReshapeLike(x, ref)` / `ReshapeLike(x, ref)` | Reshapes `x` to match `ref` shape (static or dynamic). | `x.reshape_as(ref)` |
| `DynamicBroadcastInDim(x, axes, specs...)` | Broadcasts `x` to target `DimensionSpec`s with axis alignment. | N/A |
| `DynamicBroadcastLike(x, ref)` / `BroadcastLike(x, ref)` | Broadcasts `x` to match `ref` shape (static or dynamic). | `x.expand_as(ref)` |
| `DynamicBroadcastToShape(x, shape)` | Broadcasts `x` to target static or dynamic `Shape`. | `x.expand(shape)` |
| `DynamicBroadcastToDims(x, specs...)` | Broadcasts `x` to target `DimensionSpec`s with prefix alignment. | `x.expand(...)` |
| `DynamicIota(g, dtype, axis, specs...)` | Generates a sequence tensor with dynamic target dimensions. | `torch.arange(...)` |
| `IotaLike(ref, axis)` | Generates a sequence tensor matching `ref` shape. | N/A |
| `Eye(g, dtype, height, width, options...)` / `DynamicEye(g, dtype, hSpec, wSpec, options...)` | Creates a 2D identity/diagonal matrix (`1`/`true` on the diagonal shifted by `EyeOptions.DiagonalOffset`). | `torch.eye(h, w)` |
| `EyeLike(ref, options...)` | Creates an identity/diagonal tensor matching `ref` shape (`rank >= 2`, diagonal on last two axes, static or dynamic). | ONNX `EyeLike` |
| `DynamicPad(x, fillVal, padSpecs...)` | Dynamic padding with runtime padding amounts. | `torch.nn.functional.pad(x, ...)` |
| `NonZero(x, config...)` | Returns coordinates of non-zero elements (requires dynamic-shape backend; use boolean masking on static-shape backends). | `torch.nonzero(x)` |

## Standalone Compilation & Lifecycle

`graph.Exec.CompileStandalone(inputShapes...)` builds a fresh graph using the executor's configuration.
The caller owns the graph and must call `Graph.Finalize` when finished, for example after model export.

`model.Exec.CompileStandalone` also uses the current Store settings. When the executor owns the
Store through `DonateStore()`, finalize the returned graph before the executor, whose finalization
releases the model's variable tensors.

`graph.Exec.Finalize()` and `model.Exec.Finalize()` wait for in-flight calls and compilations to
complete before releasing resources; any subsequent call returns an error wrapping
`graph.ErrExecFinalized` / `model.ErrExecFinalized`.

For stateful random number generation without threading `rngState` manually, use `model.Store` /
`model.Scope` random helpers (`store.WithRNGAlgorithm(compute.RNGPhilox)` or `ParamRNGAlgorithm`).

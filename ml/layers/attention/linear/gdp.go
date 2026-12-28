// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package linear

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/activation"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
	"github.com/gomlx/gomlx/support/exceptions"
)

// GatedDeltaProductBuilder configures a stateful Gated Delta Product (GDP) linear attention layer
// (Siems et al., 2025; NVIDIA Dory2.0).
//
// A Gated Delta Product layer applies m = numHouseholder sequential delta-rule (Householder) state
// updates per token:
//   - Separate input projections produce q [keyDim], k [m*keyDim], v [m*valueDim], z [valueDim],
//     b [m*numVHeads], and a [numVHeads].
//   - [v, k, q] are concatenated (in that exact order) and passed through a causal depthwise 1D
//     convolution followed by SiLU activation.
//   - The recurrent state decays once per real token on the first Householder sub-step
//     (g = -exp(A_log) * softplus(a + dt_bias)), undergoes m rank-1 delta-rule updates with
//     L2-normalized keys and beta_s = sigmoid(b_s), and is read once after the last sub-step by
//     the L2-normalized, 1/sqrt(headKDim)-scaled query.
//   - The output passes through gated grouped RMSNorm (rms_norm(out * silu(z)) * weight, grouped
//     by numKHeads with per-channel weight [valueDim]) and out_proj.
//
// Internally this executes via [Core] (and therefore benefits from FusedLinearAttention on all
// supporting backends) over a virtual sequence of length S * m.
type GatedDeltaProductBuilder struct {
	scope *model.Scope
	x     *Node

	numKHeads      int
	numVHeads      int
	headKDim       int
	headVDim       int
	numHouseholder int
	outputDim      int

	convKernelSize int
	act            activation.Type
	normEpsilon    float64
	useBias        bool
	transposed     bool
	stateDType     dtypes.DType
	chunkSize      int
	unrollChunks   *bool
	convState      *Node
	recurrentState *Node
	stateCommitIdx *Node
	returnState    bool
	attentionMask  *Node
	seqLen         *Node
	tiledKVHeads   bool
}

// GatedDeltaProduct creates a [GatedDeltaProductBuilder] for a Gated Delta Product layer.
// Input x must have shape [batchSize, seqLen, embedDim].
func GatedDeltaProduct(scope *model.Scope, x *Node, numVHeads, headVDim, numHouseholder int) *GatedDeltaProductBuilder {
	if x.Rank() != 3 {
		exceptions.Panicf("linear.GatedDeltaProduct expects rank-3 input [batch, seq, embedDim], got %s", x.Shape())
	}
	if numHouseholder <= 0 {
		numHouseholder = 1
	}
	return &GatedDeltaProductBuilder{
		scope:          scope,
		x:              x,
		numKHeads:      numVHeads,
		numVHeads:      numVHeads,
		headKDim:       headVDim,
		headVDim:       headVDim,
		numHouseholder: numHouseholder,
		outputDim:      x.Shape().Dimensions[2],
		convKernelSize: 4,
		act:            activation.TypeSilu,
		normEpsilon:    1e-5,
		stateDType:     dtypes.Float32,
	}
}

// WithNumKeyHeads configures Grouped Value Attention (GVA), where numVHeads is a multiple of numKHeads.
func (b *GatedDeltaProductBuilder) WithNumKeyHeads(numKHeads int) *GatedDeltaProductBuilder {
	b.numKHeads = numKHeads
	return b
}

// WithKeyHeadDim sets the key/query head dimension separately from the value head dimension.
func (b *GatedDeltaProductBuilder) WithKeyHeadDim(dim int) *GatedDeltaProductBuilder {
	b.headKDim = dim
	return b
}

// WithOutputDim sets the output embedding dimension of out_proj (defaults to input embedDim).
func (b *GatedDeltaProductBuilder) WithOutputDim(dim int) *GatedDeltaProductBuilder {
	b.outputDim = dim
	return b
}

// WithShortConv sets the causal depthwise 1D convolution kernel size (default 4). Set <= 0 to disable.
func (b *GatedDeltaProductBuilder) WithShortConv(kernelSize int) *GatedDeltaProductBuilder {
	b.convKernelSize = kernelSize
	return b
}

// WithActivation sets the activation applied after the short convolution (default SiLU).
func (b *GatedDeltaProductBuilder) WithActivation(act activation.Type) *GatedDeltaProductBuilder {
	b.act = act
	return b
}

// WithNormEpsilon sets the epsilon for gated grouped RMSNorm (default 1e-5).
func (b *GatedDeltaProductBuilder) WithNormEpsilon(eps float64) *GatedDeltaProductBuilder {
	b.normEpsilon = eps
	return b
}

// WithBias enables or disables biases in the linear projection layers (default false).
func (b *GatedDeltaProductBuilder) WithBias(useBias bool) *GatedDeltaProductBuilder {
	b.useBias = useBias
	return b
}

// UseTransposedWeights configures linear layers to expect PyTorch-style [outDim, inDim] weight layout.
func (b *GatedDeltaProductBuilder) UseTransposedWeights(transposed bool) *GatedDeltaProductBuilder {
	b.transposed = transposed
	return b
}

// WithStateDType sets the dtype of the returned recurrent state tensor (default Float32).
func (b *GatedDeltaProductBuilder) WithStateDType(dtype dtypes.DType) *GatedDeltaProductBuilder {
	b.stateDType = dtype
	return b
}

// WithChunkSize sets the chunk length for chunkwise scan (must be a power of 2 >= 2; 0 uses default).
func (b *GatedDeltaProductBuilder) WithChunkSize(chunkSize int) *GatedDeltaProductBuilder {
	b.chunkSize = chunkSize
	return b
}

// WithUnrollChunks forces unrolled inter-chunk scanning (true) or graph.While scanning (false) for
// static sequence lengths.
func (b *GatedDeltaProductBuilder) WithUnrollChunks(unroll bool) *GatedDeltaProductBuilder {
	b.unrollChunks = &unroll
	return b
}

// WithState supplies the previous causal convolution state ([B, K-1, convDim], or history
// [B, K-1+H-1, convDim]) and recurrent state ([B, numVHeads, headKDim, headVDim], or history
// [H, B, numVHeads, headKDim, headVDim]) for incremental cached decoding.
func (b *GatedDeltaProductBuilder) WithState(convState, recurrentState *Node) *GatedDeltaProductBuilder {
	b.convState = convState
	b.recurrentState = recurrentState
	if convState != nil || recurrentState != nil {
		b.returnState = true
	}
	return b
}

// WithStateCommitIdx enables speculative multi-token verification with lossless linear-state
// rollback. When non-nil (scalar Int32 in [0, H-1]), convState must have shape
// [B, K-1+H-1, convDim] and recurrentState must have shape [H, B, numVHeads, headKDim, headVDim],
// where H == seqLen (static). The layer extracts its starting state from slot commitIdx and
// returns updated history buffers containing all H per-token post-update states.
func (b *GatedDeltaProductBuilder) WithStateCommitIdx(commitIdx *Node) *GatedDeltaProductBuilder {
	b.stateCommitIdx = commitIdx
	if commitIdx != nil {
		b.returnState = true
	}
	return b
}

// WithReturnState explicitly requests updated (convState, recurrentState) outputs from [DoneWithState].
func (b *GatedDeltaProductBuilder) WithReturnState(ret bool) *GatedDeltaProductBuilder {
	b.returnState = ret
	return b
}

// WithAttentionMask zeros out padded token positions in the input before projections.
func (b *GatedDeltaProductBuilder) WithAttentionMask(mask *Node) *GatedDeltaProductBuilder {
	b.attentionMask = mask
	return b
}

// WithSeqLen zeros out padded token positions past per-batch lengths [B] (or scalar).
func (b *GatedDeltaProductBuilder) WithSeqLen(seqLen *Node) *GatedDeltaProductBuilder {
	b.seqLen = seqLen
	return b
}

// WithTiledKVHeads configures tiled vs interleaved Q/K head expansion when numVHeads > numKHeads.
func (b *GatedDeltaProductBuilder) WithTiledKVHeads(tiled bool) *GatedDeltaProductBuilder {
	b.tiledKVHeads = tiled
	return b
}

// Done builds the layer graph and returns the output tensor shaped [B, S, outputDim].
func (b *GatedDeltaProductBuilder) Done() *Node {
	out, _, _ := b.DoneWithState()
	return out
}

// DoneWithState builds the layer graph and returns (output [B, S, outputDim], newConvState, newRecurrentState).
func (b *GatedDeltaProductBuilder) DoneWithState() (output, newConvState, newRecurrentState *Node) {
	if b.numKHeads <= 0 || b.numVHeads <= 0 || b.headKDim <= 0 || b.headVDim <= 0 || b.numHouseholder <= 0 {
		exceptions.Panicf("linear.GatedDeltaProduct requires positive numKHeads (%d), numVHeads (%d), headKDim (%d), headVDim (%d), numHouseholder (%d)",
			b.numKHeads, b.numVHeads, b.headKDim, b.headVDim, b.numHouseholder)
	}
	if b.numVHeads%b.numKHeads != 0 {
		exceptions.Panicf("linear.GatedDeltaProduct requires numVHeads (%d) divisible by numKHeads (%d)", b.numVHeads, b.numKHeads)
	}
	if b.attentionMask != nil && b.seqLen != nil {
		exceptions.Panicf("linear.GatedDeltaProduct: AttentionMask and SeqLen cannot both be set")
	}

	g := b.x.Graph()
	validMask := buildPaddingMask(b.x, b.attentionMask, b.seqLen)
	x := b.x
	if validMask != nil {
		x = Where(BroadcastLike(ExpandDims(validMask, -1), x), x, ZerosLike(x))
	}
	origDType := x.DType()
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	seqDim := x.Shape().Dimensions[1]

	m := b.numHouseholder
	keyDim := b.numKHeads * b.headKDim
	valueDim := b.numVHeads * b.headVDim
	convDim := m*valueDim + (m+1)*keyDim

	// Detect speculative history-buffered states ([B, K-1+H-1, convDim] and [H, B, HV, Dk, Dv]).
	padLen := max(b.convKernelSize-1, 0)
	historySlots := 0
	if b.recurrentState != nil && b.recurrentState.Rank() == 5 {
		historySlots = b.recurrentState.Shape().Dimensions[0]
	}
	specVerify := b.stateCommitIdx != nil
	if specVerify {
		if historySlots <= 1 {
			exceptions.Panicf("linear.GatedDeltaProduct: WithStateCommitIdx requires rank-5 recurrentState history [H, B, HV, Dk, Dv] with H > 1, got %v", b.recurrentState)
		}
		if seqDim == shapes.DynamicDim || seqDim < 2 || seqDim > historySlots {
			exceptions.Panicf("linear.GatedDeltaProduct: WithStateCommitIdx requires static seqLen in [2, historySlots(%d)], got %d", historySlots, seqDim)
		}
		if b.convKernelSize > 0 && (b.convState == nil || b.convState.Rank() != 3 || b.convState.Shape().Dimensions[1] != padLen+historySlots-1) {
			exceptions.Panicf("linear.GatedDeltaProduct: WithStateCommitIdx requires convState [B, %d, %d], got %v", padLen+historySlots-1, convDim, b.convState)
		}
	}

	// Extract active starting (convState, recurrentState) from history buffers when historySlots > 1.
	activeConvState := b.convState
	activeRecState := b.recurrentState
	if historySlots > 1 {
		if specVerify {
			commitIdx := ConvertDType(b.stateCommitIdx, dtypes.Int32)
			if commitIdx.Rank() > 0 {
				commitIdx = Squeeze(commitIdx)
			}
			activeRecState = Gather(b.recurrentState, commitIdx) // [B, HV, Dk, Dv]
			if activeConvState != nil && padLen > 0 {
				convIndices := Add(Iota(g, shapes.Make(dtypes.Int32, padLen), 0), commitIdx) // [padLen]
				activeConvState = GatherAxis(b.convState, convIndices, 1)                   // [B, padLen, convDim]
			}
		} else {
			// History-buffered prefill (position == 0): slot 0 holds initial state (zeros).
			activeRecState = Squeeze(Slice(b.recurrentState, AxisElem(0), AxisRange(), AxisRange(), AxisRange(), AxisRange()), 0)
			if activeConvState != nil && padLen > 0 {
				activeConvState = Slice(b.convState, AxisRange(), AxisRange(0, padLen), AxisRange())
			}
		}
	}

	// Separate input projections (matches Dory2.0 BF16, GGUF, and per-matrix NVFP4/MXFP8 checkpoints).
	vProj := b.dense(b.scope.In("v_proj"), x, m*valueDim)
	kProj := b.dense(b.scope.In("k_proj"), x, m*keyDim)
	qProj := b.dense(b.scope.In("q_proj"), x, keyDim)
	zProj := b.dense(b.scope.In("z_proj"), x, valueDim)
	bProj := b.dense(b.scope.In("b_proj"), x, m*b.numVHeads)
	aProj := b.dense(b.scope.In("a_proj"), x, b.numVHeads)

	// Virtual sequence length: S * m.
	var virtualSeqSpec DimensionSpec
	if seqDim != shapes.DynamicDim {
		virtualSeqSpec = StaticDim(seqDim * m)
	} else {
		virtualSeqSpec = DynamicDim(MulScalar(DimensionSize(x, 1), m))
	}

	var vConv, kConv, qReal *Node
	if specVerify {
		// Speculative verify path (small static S in [2, historySlots]): single depthwise Conv1d
		// preserving all S per-token conv states in padded[:, 1:padLen+S, :].
		mixed := Concatenate([]*Node{vProj, kProj, qProj}, -1) // [B, S, convDim]
		if validMask != nil && b.useBias {
			mixed = Where(BroadcastLike(ExpandDims(validMask, -1), mixed), mixed, ZerosLike(mixed))
		}
		if b.convKernelSize > 0 {
			convWeightVar := reuseOrCreateFloatVar(b.scope, "conv1d_weight", origDType, nil, convDim, 1, b.convKernelSize)
			convWeightKC := Transpose(Squeeze(convWeightVar.NodeValue(g), 1), 0, 1) // [K, convDim]
			var padded *Node
			if activeConvState != nil {
				padded = Concatenate([]*Node{activeConvState, mixed}, 1)
			} else if padLen > 0 {
				zeros := DynamicBroadcastInDim(ScalarZero(g, origDType), nil, batchSpec, StaticDim(padLen), StaticDim(convDim))
				padded = Concatenate([]*Node{zeros, mixed}, 1)
			} else {
				padded = mixed
			}
			if padLen > 0 {
				convUpd := Slice(padded, AxisRange(), AxisRange(1, padLen+seqDim), AxisRange())
				if seqDim < historySlots {
					zero := ScalarZero(g, dtypes.Int32)
					newConvState = DynamicUpdateSlice(b.convState, convUpd, []*Node{zero, zero, zero})
				} else {
					newConvState = convUpd
				}
			}
			workDType := origDType
			if workDType.IsHalfPrecision() {
				workDType = dtypes.Float32
			}
			kernel := Reshape(ConvertDType(convWeightKC, workDType), b.convKernelSize, 1, convDim)
			convOut := Convolve(ConvertDType(padded, workDType), kernel).
				ChannelsAxis(images.ChannelsLast).
				ChannelGroupCount(convDim).
				Done()
			mixed = ConvertDType(convOut, origDType)
			if b.act != activation.TypeNone {
				mixed = activation.Apply(b.act, mixed)
			}
		}
		if validMask != nil {
			mixed = Where(BroadcastLike(ExpandDims(validMask, -1), mixed), mixed, ZerosLike(mixed))
		}
		vConv = Slice(mixed, AxisRange().Spacer(), AxisRange(0, m*valueDim))
		kConv = Slice(mixed, AxisRange().Spacer(), AxisRange(m*valueDim, m*valueDim+m*keyDim))
		qReal = Slice(mixed, AxisRange().Spacer(), AxisRange(m*valueDim+m*keyDim, convDim))
	} else if seqDim != 1 {
		// Prefill / dynamic-S path: depthwise Conv1d + activation are channel-independent, so apply
		// them directly to vProj, kProj, qProj without materializing a concatenated [B, S, convDim]
		// buffer and immediately slicing it back into v, k, q.
		vConv, kConv, qReal = vProj, kProj, qProj
		if validMask != nil && b.useBias {
			mask3D := ExpandDims(validMask, -1)
			vConv = Where(BroadcastLike(mask3D, vConv), vConv, ZerosLike(vConv))
			kConv = Where(BroadcastLike(mask3D, kConv), kConv, ZerosLike(kConv))
			qReal = Where(BroadcastLike(mask3D, qReal), qReal, ZerosLike(qReal))
		}
		if b.convKernelSize > 0 {
			convWeightVar := reuseOrCreateFloatVar(b.scope, "conv1d_weight", origDType, nil, convDim, 1, b.convKernelSize)
			convWeightKC := Transpose(Squeeze(convWeightVar.NodeValue(g), 1), 0, 1) // [K, convDim]
			wV := Slice(convWeightKC, AxisRange(), AxisRange(0, m*valueDim))
			wK := Slice(convWeightKC, AxisRange(), AxisRange(m*valueDim, m*valueDim+m*keyDim))
			wQ := Slice(convWeightKC, AxisRange(), AxisRange(m*valueDim+m*keyDim, convDim))

			var csV, csK, csQ *Node
			if activeConvState != nil {
				csV = Slice(activeConvState, AxisRange().Spacer(), AxisRange(0, m*valueDim))
				csK = Slice(activeConvState, AxisRange().Spacer(), AxisRange(m*valueDim, m*valueDim+m*keyDim))
				csQ = Slice(activeConvState, AxisRange().Spacer(), AxisRange(m*valueDim+m*keyDim, convDim))
			}

			convSeqLen := b.seqLen
			if convSeqLen == nil && validMask != nil {
				convSeqLen = ReduceSum(ConvertDType(validMask, dtypes.Int32), 1)
			}

			var nsV, nsK, nsQ *Node
			implicitPad := !b.scope.IsTraining(g)
			vConv, nsV = causalDepthwiseConv1D(vConv, csV, wV, convSeqLen, b.convKernelSize, b.returnState, implicitPad)
			kConv, nsK = causalDepthwiseConv1D(kConv, csK, wK, convSeqLen, b.convKernelSize, b.returnState, implicitPad)
			qReal, nsQ = causalDepthwiseConv1D(qReal, csQ, wQ, convSeqLen, b.convKernelSize, b.returnState, implicitPad)
			if b.returnState && nsV != nil {
				newConvState = Concatenate([]*Node{nsV, nsK, nsQ}, -1)
				if historySlots > 1 {
					padZeros := DynamicBroadcastInDim(ScalarZero(g, newConvState.DType()), nil, batchSpec, StaticDim(historySlots-1), StaticDim(convDim))
					newConvState = Concatenate([]*Node{newConvState, padZeros}, 1)
				}
			}
			if b.act != activation.TypeNone {
				vConv = activation.Apply(b.act, vConv)
				kConv = activation.Apply(b.act, kConv)
				qReal = activation.Apply(b.act, qReal)
			}
		}
		if validMask != nil {
			mask3D := ExpandDims(validMask, -1)
			vConv = Where(BroadcastLike(mask3D, vConv), vConv, ZerosLike(vConv))
			kConv = Where(BroadcastLike(mask3D, kConv), kConv, ZerosLike(kConv))
			qReal = Where(BroadcastLike(mask3D, qReal), qReal, ZerosLike(qReal))
		}
	} else {
		// Decode (S == 1) path: concatenate [v_0..v_{m-1}, k_0..k_{m-1}, q] for a single tiny conv step.
		mixed := Concatenate([]*Node{vProj, kProj, qProj}, -1) // [B, 1, convDim]
		if validMask != nil && b.useBias {
			mixed = Where(BroadcastLike(ExpandDims(validMask, -1), mixed), mixed, ZerosLike(mixed))
		}
		if b.convKernelSize > 0 {
			convWeightVar := reuseOrCreateFloatVar(b.scope, "conv1d_weight", origDType, nil, convDim, 1, b.convKernelSize)
			convWeightKC := Transpose(Squeeze(convWeightVar.NodeValue(g), 1), 0, 1) // [K, convDim]
			convSeqLen := b.seqLen
			if convSeqLen == nil && validMask != nil {
				convSeqLen = ReduceSum(ConvertDType(validMask, dtypes.Int32), 1)
			}
			mixed, newConvState = causalDepthwiseConv1D(mixed, activeConvState, convWeightKC, convSeqLen, b.convKernelSize, b.returnState, false)
			if historySlots > 1 && newConvState != nil {
				padZeros := DynamicBroadcastInDim(ScalarZero(g, newConvState.DType()), nil, batchSpec, StaticDim(historySlots-1), StaticDim(convDim))
				newConvState = Concatenate([]*Node{newConvState, padZeros}, 1)
			}
			if b.act != activation.TypeNone {
				mixed = activation.Apply(b.act, mixed)
			}
		}
		if validMask != nil {
			mixed = Where(BroadcastLike(ExpandDims(validMask, -1), mixed), mixed, ZerosLike(mixed))
		}
		vConv = Slice(mixed, AxisRange().Spacer(), AxisRange(0, m*valueDim))
		kConv = Slice(mixed, AxisRange().Spacer(), AxisRange(m*valueDim, m*valueDim+m*keyDim))
		qReal = Slice(mixed, AxisRange().Spacer(), AxisRange(m*valueDim+m*keyDim, convDim))
	}

	// Reshape [v_0..v_{m-1}, k_0..k_{m-1}, q] into virtual [B, S*m, H, D] layout.
	vVirtual := DynamicReshape(vConv, batchSpec, virtualSeqSpec, StaticDim(b.numVHeads), StaticDim(b.headVDim))
	kVirtual := DynamicReshape(kConv, batchSpec, virtualSeqSpec, StaticDim(b.numKHeads), StaticDim(b.headKDim))
	var qVirtual *Node
	if m == 1 {
		qVirtual = DynamicReshape(qReal, batchSpec, seqSpec, StaticDim(b.numKHeads), StaticDim(b.headKDim))
	} else {
		qReal5D := DynamicReshape(qReal, batchSpec, seqSpec, StaticDim(1), StaticDim(b.numKHeads), StaticDim(b.headKDim))
		qZeros := DynamicBroadcastInDim(
			ScalarZero(g, origDType), nil,
			batchSpec, seqSpec, StaticDim(m-1), StaticDim(b.numKHeads), StaticDim(b.headKDim),
		)
		qVirtual = DynamicReshape(
			Concatenate([]*Node{qZeros, qReal5D}, 2),
			batchSpec, virtualSeqSpec, StaticDim(b.numKHeads), StaticDim(b.headKDim),
		)
	}

	// Write strengths beta = sigmoid(b), step-major [B, S, m, HV] -> [B, S*m, HV].
	betaF32 := activation.Apply(activation.TypeSigmoid, ConvertDType(bProj, dtypes.Float32))
	if validMask != nil {
		betaF32 = Where(BroadcastLike(ExpandDims(validMask, -1), betaF32), betaF32, ZerosLike(betaF32))
	}
	betaVirtual := DynamicReshape(betaF32, batchSpec, virtualSeqSpec, StaticDim(b.numVHeads))

	// Decay gate g = -exp(A_log) * softplus(a + dt_bias), applied only on sub-step 0 of each token.
	aLogVar := reuseOrCreateFloatVar(b.scope, "A_log", dtypes.Float32, nil, b.numVHeads)
	dtBiasVar := reuseOrCreateFloatVar(b.scope, "dt_bias", origDType, initializer.One, b.numVHeads)
	aF32 := ConvertDType(aProj, dtypes.Float32)
	dtBiasF32 := Reshape(ConvertDType(dtBiasVar.NodeValue(g), dtypes.Float32), 1, 1, b.numVHeads)
	negExpA := Reshape(Neg(Exp(ConvertDType(aLogVar.NodeValue(g), dtypes.Float32))), 1, 1, b.numVHeads)
	gReal := Mul(negExpA, activation.Softplus(Add(aF32, dtBiasF32))) // [B, S, HV]
	if validMask != nil {
		gReal = Where(BroadcastLike(ExpandDims(validMask, -1), gReal), gReal, ZerosLike(gReal))
	}
	var logDecayVirtual *Node
	if m == 1 {
		logDecayVirtual = gReal
	} else {
		gExp := ExpandDims(gReal, 2) // [B, S, 1, HV]
		gZeros := DynamicBroadcastInDim(
			ScalarZero(g, dtypes.Float32), nil,
			batchSpec, seqSpec, StaticDim(m-1), StaticDim(b.numVHeads),
		)
		logDecayVirtual = DynamicReshape(
			Concatenate([]*Node{gExp, gZeros}, 2),
			batchSpec, virtualSeqSpec, StaticDim(b.numVHeads),
		)
	}

	unroll := b.scope.IsTraining(g)
	if b.unrollChunks != nil {
		unroll = *b.unrollChunks
	} else if seqDim != shapes.DynamicDim && !unroll {
		chunkSize := b.chunkSize
		if chunkSize <= 0 {
			chunkSize = DefaultChunkSize
		}
		if (seqDim*m+chunkSize-1)/chunkSize <= DefaultMaxUnrollChunks {
			unroll = true
		}
	}

	quantMatmuls := model.GetParamOr(b.scope, layers.ParamQuantizedMatmul, false)
	stateDType := b.stateDType
	if stateDType == dtypes.InvalidDType {
		stateDType = dtypes.Float32
	}
	if activeRecState != nil {
		stateDType = activeRecState.DType()
	}

	var coreOut *Node
	if specVerify {
		// Step through each of the seqDim real tokens (each m virtual steps) so every token's
		// post-update recurrent state is captured in newRecurrentState [historySlots, B, HV, Dk, Dv].
		// When seqDim < historySlots (bucketed dynamic-confidence verify), update slots [0..seqDim-1]
		// via DynamicUpdateSlice so the history buffer shape stays invariant across verify buckets.
		outs := make([]*Node, seqDim)
		recStates := make([]*Node, seqDim)
		curState := activeRecState
		for tokIdx := range seqDim {
			vStart := tokIdx * m
			vEnd := (tokIdx + 1) * m
			qTok := Slice(qVirtual, AxisRange(), AxisRange(vStart, vEnd), AxisRange(), AxisRange())
			kTok := Slice(kVirtual, AxisRange(), AxisRange(vStart, vEnd), AxisRange(), AxisRange())
			vTok := Slice(vVirtual, AxisRange(), AxisRange(vStart, vEnd), AxisRange(), AxisRange())
			gTok := Slice(logDecayVirtual, AxisRange(), AxisRange(vStart, vEnd), AxisRange())
			bTok := Slice(betaVirtual, AxisRange(), AxisRange(vStart, vEnd), AxisRange())
			tokOut, nextState := Core(qTok, kTok, vTok, CoreOptions{
				LogDecay:          gTok,
				Beta:              bTok,
				InitialState:      curState,
				UseQKL2Norm:       true,
				QueryScale:        0,
				ChunkSize:         b.chunkSize,
				UnrollChunks:      unroll,
				TiledKVHeads:      b.tiledKVHeads,
				SkipFinalState:    false,
				SkipDecomposedVJP: !b.scope.IsTraining(g),
				QuantizedMatmuls:  quantMatmuls,
			})
			nextStateTyped := ConvertDType(nextState, stateDType)
			curState = nextStateTyped
			recStates[tokIdx] = nextStateTyped
			if m > 1 {
				tokOut = Slice(tokOut, AxisRange(), AxisRange(m-1, m), AxisRange(), AxisRange())
			}
			outs[tokIdx] = tokOut // [B, 1, HV, V]
		}
		coreOut = Concatenate(outs, 1) // [B, seqDim, HV, V]
		stacked := Stack(recStates, 0) // [seqDim, B, HV, Dk, Dv]
		if seqDim < historySlots {
			zero := ScalarZero(g, dtypes.Int32)
			newRecurrentState = DynamicUpdateSlice(b.recurrentState, stacked, []*Node{zero, zero, zero, zero, zero})
		} else {
			newRecurrentState = stacked
		}
	} else {
		var finalState *Node
		coreOut, finalState = Core(qVirtual, kVirtual, vVirtual, CoreOptions{
			LogDecay:          logDecayVirtual,
			Beta:              betaVirtual,
			InitialState:      activeRecState,
			UseQKL2Norm:       true,
			QueryScale:        0, // default 1 / sqrt(headKDim)
			ChunkSize:         b.chunkSize,
			UnrollChunks:      unroll,
			TiledKVHeads:      b.tiledKVHeads,
			SkipFinalState:    !b.returnState,
			SkipDecomposedVJP: !b.scope.IsTraining(g),
			QuantizedMatmuls:  quantMatmuls,
		})

		if b.returnState {
			newRecurrentState = ConvertDType(finalState, stateDType)
			if historySlots > 1 {
				// Place post-prefill state in slot 0 of [H, B, HV, Dk, Dv].
				slot0 := ExpandDims(newRecurrentState, 0)
				padZeros := DynamicBroadcastInDim(
					ScalarZero(g, stateDType), nil,
					StaticDim(historySlots-1), batchSpec, StaticDim(b.numVHeads), StaticDim(b.headKDim), StaticDim(b.headVDim),
				)
				newRecurrentState = Concatenate([]*Node{slot0, padZeros}, 0)
			}
		}

		// Keep only the output from the last Householder sub-step (step m-1) of each real token.
		if m > 1 {
			coreOut = DynamicReshape(coreOut, batchSpec, seqSpec, StaticDim(m), StaticDim(b.numVHeads), StaticDim(b.headVDim))
			coreOut = Squeeze(Slice(coreOut, AxisRange(), AxisRange(), AxisElem(m-1), AxisRange(), AxisRange()), 2)
		}
	}
	coreOutFlat := DynamicReshape(coreOut, batchSpec, seqSpec, StaticDim(valueDim))

	// Gated grouped RMSNorm (norm_before_gate=false, group_size = valueDim / numKHeads).
	normWeightVar := reuseOrCreateFloatVar(b.scope.In("norm"), "weight", origDType, initializer.One, valueDim)
	normed := RMSNormGatedGroup(coreOutFlat, zProj, normWeightVar.NodeValue(g), b.numKHeads, b.normEpsilon)

	output = b.dense(b.scope.In("out_proj"), normed, b.outputDim)
	return output, newConvState, newRecurrentState
}

func (b *GatedDeltaProductBuilder) dense(scope *model.Scope, x *Node, outputDims ...int) *Node {
	layout := compute.DenseLayoutInputOutputs
	if b.transposed {
		layout = compute.DenseLayoutOutputsInput
	}
	return layers.NewDense(scope, x, outputDims...).
		WithBias(b.useBias).
		WithLayout(layout).
		Done()
}

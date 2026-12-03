// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package nn

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/internal/graphbridge"
	"github.com/gomlx/gomlx/support/exceptions"
)

const (
	// DefaultLinearAttentionChunkSize is the default chunk size used by the decomposed
	// fallback for scalar-decay and non-decay linear attention recurrences
	// (Simple Linear Attention, Mamba-2/SSD, DeltaNet, Gated DeltaNet).
	DefaultLinearAttentionChunkSize = 64

	// DefaultLinearAttentionChannelDecayChunkSize is the default chunk size used by the
	// decomposed fallback for channel-wise decay recurrences (GLA, KDA), keeping the
	// exact overflow-free [C, C, Dk] intra-chunk factor compact.
	DefaultLinearAttentionChannelDecayChunkSize = 16
)

// LinearAttentionConfig configures [LinearAttention].
// Zero values provide sensible defaults (Simple Linear Attention without decay or delta rule,
// QueryScale = 1/sqrt(Dk), interleaved GVA heads, ReturnFinalState = false).
type LinearAttentionConfig struct {
	// LogDecay (g) is the optional log-space decay factor (values should be <= 0; state is scaled by exp(g)).
	// Supported shapes depend on axesLayout:
	//   - nil: no decay (Simple Linear Attention or un-gated DeltaNet).
	//   - rank 3: scalar decay per head ([B, S, H] for BSHD, [B, H, S] for BHSD; Mamba-2/SSD or Gated DeltaNet).
	//   - rank 4: channel-wise decay per key dim ([B, S, H, Dk] for BSHD, [B, H, S, Dk] for BHSD; GLA or KDA).
	LogDecay *Node

	// Beta is the optional delta-rule update gate (typically in (0, 1)), shaped [B, S, H] for BSHD
	// or [B, H, S] for BHSD.
	//   - nil: disables the delta erasure rule (Simple Linear Attention, Mamba-2/SSD, GLA).
	//   - non-nil: enables the surgical delta rule S_t = decay(S_{t-1})(I - beta_t k_t k_t^T) + beta_t k_t v_t^T
	//     (DeltaNet, Gated DeltaNet, KDA).
	Beta *Node

	// InitialState is the optional initial recurrent state shaped [B, H, Dk, Dv].
	// If nil, starts from a zero state.
	InitialState *Node

	// UseQKL2Norm applies L2 normalization along head_k_dim (with eps=1e-6) to query and key.
	UseQKL2Norm bool

	// QueryScale scales queries by this factor. If 0, defaults to 1 / sqrt(Dk).
	// Set to a negative value (e.g. -1) to disable query scaling (scale = 1.0).
	QueryScale float64

	// TiledKVHeads controls how Q and K heads map to V heads when numVHeads > numKHeads:
	//   - false (default, HuggingFace / FLA): interleaved [k0, k0, ..., k1, k1, ...].
	//   - true (llama.cpp / GGUF): tiled [k0, k1, ..., k0, k1, ...].
	TiledKVHeads bool

	// ReturnFinalState, when true, returns the final recurrent state [B, numVHeads, Dk, Dv] as the
	// second return value. When false, finalState is returned as nil, allowing fused backends to
	// omit materializing/writing the final state.
	ReturnFinalState bool

	// QuantizedMatmuls is an optional optimization hint passed to FusedLinearAttention
	// allowing backends to use dynamic quantized matmuls where beneficial.
	QuantizedMatmuls bool

	// ChunkSize sets the chunk length along the sequence axis for the decomposed chunkwise fallback.
	// Must be a power of 2 >= 2 (e.g., 16, 32, 64).
	// If <= 0, defaults to DefaultLinearAttentionChunkSize (64) for scalar/no decay and
	// DefaultLinearAttentionChannelDecayChunkSize (16) for channel-wise decay.
	ChunkSize int

	// UnrollChunks, when true (and sequence length is static), unrolls the inter-chunk scan in
	// the decomposed fallback instead of emitting a graph.While loop. This enables reverse-mode
	// autodiff (core/autodiff.Gradient) through LinearAttention during training.
	// Ignored when sequence length is dynamic (which always uses graph.While).
	UnrollChunks bool

	// SkipDecomposedVJP, when true, skips constructing the decomposed alternate graph for VJP
	// when the backend supports OpTypeFusedLinearAttention (useful during inference to avoid
	// dead subgraph construction overhead).
	SkipDecomposedVJP bool
}

// LinearAttention computes causal linear attention or the (gated) delta rule over pre-projected
// query, key, and value tensors.
//
// If the backend supports OpTypeFusedLinearAttention, the fused kernel is invoked via
// graphbridge.FusedOpCallerMulti; otherwise it seamlessly falls back to a decomposed
// chunkwise parallel scan (using exact block-recursive WY/UT triangular inversion for delta
// rules). It does not depend on model.Store; for a full stateful layer with projections,
// short convolution, and output gating, use package ml/layers/attention/linear.
//
// Inputs:
//   - query: [B, S, numKHeads, Dk] (BSHD) or [B, numKHeads, S, Dk] (BHSD)
//   - key:   same shape as query
//   - value: [B, S, numVHeads, Dv] (BSHD) or [B, numVHeads, S, Dv] (BHSD),
//     where numVHeads must be a positive multiple of numKHeads.
//
// Returns:
//   - output: same layout and dtype as query/value, with shape [B, S, numVHeads, Dv] (BSHD)
//     or [B, numVHeads, S, Dv] (BHSD).
//   - finalState: [B, numVHeads, Dk, Dv] (Float64 if inputs are Float64, Float32 otherwise)
//     when config.ReturnFinalState is true, or nil when config.ReturnFinalState is false.
func LinearAttention(
	query, key, value *Node,
	axesLayout compute.AttentionAxesLayout,
	configs ...*LinearAttentionConfig,
) (output, finalState *Node) {
	if len(configs) > 1 {
		exceptions.Panicf("nn.LinearAttention: expected at most one LinearAttentionConfig, got %d", len(configs))
	}
	var cfg LinearAttentionConfig
	if len(configs) == 1 && configs[0] != nil {
		cfg = *configs[0]
	}

	if axesLayout != compute.AttentionAxesLayoutBSHD && axesLayout != compute.AttentionAxesLayoutBHSD {
		exceptions.Panicf("nn.LinearAttention: unsupported axesLayout %v (expected BSHD or BHSD)", axesLayout)
	}
	if query.Rank() != 4 || key.Rank() != 4 || value.Rank() != 4 {
		exceptions.Panicf("nn.LinearAttention expects rank-4 tensors for query (%s), key (%s), and value (%s)",
			query.Shape(), key.Shape(), value.Shape())
	}
	headsAxis := axesLayout.HeadsAxis()
	seqAxis := axesLayout.SeqAxis()
	numKHeads := key.Shape().Dimensions[headsAxis]
	numVHeads := value.Shape().Dimensions[headsAxis]
	if numKHeads <= 0 || numVHeads <= 0 || numVHeads%numKHeads != 0 {
		exceptions.Panicf("nn.LinearAttention requires numVHeads (%d) to be a positive multiple of numKHeads (%d)",
			numVHeads, numKHeads)
	}
	if cfg.LogDecay != nil && cfg.LogDecay.Rank() != 3 && cfg.LogDecay.Rank() != 4 {
		exceptions.Panicf("nn.LinearAttention: LogDecay must be rank 3 or rank 4, got %s", cfg.LogDecay.Shape())
	}
	if cfg.Beta != nil && cfg.Beta.Rank() != 3 {
		exceptions.Panicf("nn.LinearAttention: Beta must be rank 3, got %s", cfg.Beta.Shape())
	}
	if cfg.InitialState != nil && cfg.InitialState.Rank() != 4 {
		exceptions.Panicf("nn.LinearAttention: InitialState must be rank 4 [B, H, Dk, Dv], got %s", cfg.InitialState.Shape())
	}

	decomposed := func() (out, st *Node) {
		return linearAttentionDecomposed(query, key, value, axesLayout, cfg)
	}

	capabilities := query.Graph().Backend().Capabilities()
	if capabilities.Operations[compute.OpTypeFusedLinearAttention] {
		seqDim := query.Shape().Dimensions[seqAxis]
		useAlternateVJP := !cfg.SkipDecomposedVJP && seqDim != shapes.DynamicDim && (cfg.UnrollChunks || seqDim == 1)
		outs, _ := graphbridge.FusedOpCallerMulti(
			func() []*Node {
				out, st := graphbridge.FusedLinearAttention(query, key, value, axesLayout, &graphbridge.LinearAttentionConfig{
					LogDecay:         cfg.LogDecay,
					Beta:             cfg.Beta,
					InitialState:     cfg.InitialState,
					UseQKL2Norm:      cfg.UseQKL2Norm,
					QueryScale:       cfg.QueryScale,
					TiledKVHeads:     cfg.TiledKVHeads,
					ReturnFinalState: cfg.ReturnFinalState,
					QuantizedMatmuls: cfg.QuantizedMatmuls,
				})
				if !cfg.ReturnFinalState {
					return []*Node{out}
				}
				return []*Node{out, st}
			},
			func() []*Node {
				out, st := decomposed()
				if !cfg.ReturnFinalState {
					return []*Node{out}
				}
				return []*Node{out, st}
			},
			useAlternateVJP,
		)
		if !cfg.ReturnFinalState {
			return outs[0], nil
		}
		return outs[0], outs[1]
	}

	out, st := decomposed()
	if !cfg.ReturnFinalState {
		return out, nil
	}
	return out, st
}

func linearAttentionDecomposed(
	query, key, value *Node,
	axesLayout compute.AttentionAxesLayout,
	cfg LinearAttentionConfig,
) (output, finalState *Node) {
	q, k, v := query, key, value
	gDecay, beta := cfg.LogDecay, cfg.Beta

	// Normalize BHSD inputs to BSHD for the decomposed recurrence.
	isBHSD := axesLayout == compute.AttentionAxesLayoutBHSD
	if isBHSD {
		q = TransposeAllDims(q, 0, 2, 1, 3)
		k = TransposeAllDims(k, 0, 2, 1, 3)
		v = TransposeAllDims(v, 0, 2, 1, 3)
		if gDecay != nil {
			if gDecay.Rank() == 3 {
				gDecay = TransposeAllDims(gDecay, 0, 2, 1)
			} else {
				gDecay = TransposeAllDims(gDecay, 0, 2, 1, 3)
			}
		}
		if beta != nil {
			beta = TransposeAllDims(beta, 0, 2, 1)
		}
	}

	numKHeads := k.Shape().Dimensions[2]
	headKDim := k.Shape().Dimensions[3]
	numVHeads := v.Shape().Dimensions[2]
	origDType := q.DType()

	// Use Float64 recurrence for Float64 inputs and Float32 for 16/32-bit floats.
	recDType := dtypes.Float32
	if origDType == dtypes.Float64 {
		recDType = dtypes.Float64
	}

	// Grouped value attention: expand Q and K heads to match numVHeads.
	if numKHeads != numVHeads {
		rep := numVHeads / numKHeads
		if cfg.TiledKVHeads {
			q = repeatTileHeadsBSHD(q, rep)
			k = repeatTileHeadsBSHD(k, rep)
		} else {
			q = repeatInterleaveHeadsBSHD(q, rep)
			k = repeatInterleaveHeadsBSHD(k, rep)
		}
	}

	// Promote Q, K, V, LogDecay, Beta to recDType for numerical stability.
	qRec := ConvertDType(q, recDType)
	kRec := ConvertDType(k, recDType)
	vRec := ConvertDType(v, recDType)
	if cfg.UseQKL2Norm {
		qRec = l2NormLastAxis(qRec, 1e-6)
		kRec = l2NormLastAxis(kRec, 1e-6)
	}
	scale := cfg.QueryScale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headKDim))
	}
	if scale > 0 && scale != 1.0 {
		qRec = MulScalar(qRec, scale)
	}

	if gDecay != nil {
		gDecay = ConvertDType(gDecay, recDType)
	}
	if beta != nil {
		beta = ConvertDType(beta, recDType)
	}

	var outRec *Node
	if q.Shape().Dimensions[1] == 1 {
		outRec, finalState = linearAttentionSingleStep(qRec, kRec, vRec, gDecay, beta, cfg.InitialState, recDType)
	} else {
		chunkSize := cfg.ChunkSize
		if chunkSize <= 0 {
			if gDecay != nil && gDecay.Rank() == 4 {
				chunkSize = DefaultLinearAttentionChannelDecayChunkSize
			} else {
				chunkSize = DefaultLinearAttentionChunkSize
			}
			// For short static sequences, shrink chunkSize to the smallest power of 2 >= seqLen
			// (at least 2) to avoid wasting O(C^2) memory and compute on padded positions.
			if seqDim := q.Shape().Dimensions[1]; seqDim != shapes.DynamicDim && seqDim < chunkSize {
				c := 2
				for c < seqDim {
					c *= 2
				}
				chunkSize = c
			}
		}
		if chunkSize < 2 || (chunkSize&(chunkSize-1)) != 0 {
			exceptions.Panicf("nn.LinearAttention: ChunkSize must be a power of 2 >= 2, got %d", chunkSize)
		}
		outRec, finalState = linearAttentionChunked(qRec, kRec, vRec, gDecay, beta, cfg.InitialState, chunkSize, cfg.UnrollChunks, recDType)
	}
	output = ConvertDType(outRec, origDType)
	if isBHSD {
		output = TransposeAllDims(output, 0, 2, 1, 3)
	}
	return output, finalState
}

func l2NormLastAxis(x *Node, eps float64) *Node {
	sqSum := ReduceAndKeep(Square(x), ReduceSum, -1)
	return Mul(x, Rsqrt(AddScalar(sqSum, eps)))
}

func repeatInterleaveHeadsBSHD(x *Node, repeats int) *Node {
	if repeats == 1 {
		return x
	}
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	numKHeads := x.Shape().Dimensions[2]
	headDim := x.Shape().Dimensions[3]
	expanded := ExpandDims(x, 3) // [B, S, numKHeads, 1, headDim]
	broadcasted := DynamicBroadcastInDim(
		expanded,
		[]int{0, 1, 2, 3, 4},
		batchSpec, seqSpec, StaticDim(numKHeads), StaticDim(repeats), StaticDim(headDim),
	)
	return DynamicReshape(broadcasted, batchSpec, seqSpec, StaticDim(numKHeads*repeats), StaticDim(headDim))
}

func repeatTileHeadsBSHD(x *Node, repeats int) *Node {
	if repeats == 1 {
		return x
	}
	batchSpec := DimensionSpecFor(x, 0)
	seqSpec := DimensionSpecFor(x, 1)
	numKHeads := x.Shape().Dimensions[2]
	headDim := x.Shape().Dimensions[3]
	expanded := ExpandDims(x, 2) // [B, S, 1, numKHeads, headDim]
	broadcasted := DynamicBroadcastInDim(
		expanded,
		[]int{0, 1, 2, 3, 4},
		batchSpec, seqSpec, StaticDim(repeats), StaticDim(numKHeads), StaticDim(headDim),
	)
	return DynamicReshape(broadcasted, batchSpec, seqSpec, StaticDim(repeats*numKHeads), StaticDim(headDim))
}

// linearAttentionSingleStep executes a single recurrent step for static seqLen == 1.
// All inputs are in recDType:
//   - q, k: [B, 1, H, Dk], v: [B, 1, H, Dv]
//   - gDecay: nil, [B, 1, H], or [B, 1, H, Dk]
//   - beta: nil or [B, 1, H]
//   - initialState: nil or [B, H, Dk, Dv]
func linearAttentionSingleStep(q, k, v, gDecay, beta, initialState *Node, recDType dtypes.DType) (out, newState *Node) {
	g := q.Graph()
	batchSpec := DimensionSpecFor(q, 0)
	numHeads := q.Shape().Dimensions[2]
	headKDim := q.Shape().Dimensions[3]
	headVDim := v.Shape().Dimensions[3]

	var state *Node
	if initialState == nil {
		state = DynamicBroadcastInDim(ScalarZero(g, recDType), nil,
			batchSpec, StaticDim(numHeads), StaticDim(headKDim), StaticDim(headVDim))
	} else {
		state = ConvertDType(initialState, recDType)
	}

	q0 := Squeeze(q, 1) // [B, H, Dk]
	k0 := Squeeze(k, 1) // [B, H, Dk]
	v0 := Squeeze(v, 1) // [B, H, Dv]

	// 1. Apply decay if configured.
	if gDecay != nil {
		var decay0 *Node
		if gDecay.Rank() == 3 {
			decay0 = ExpandAxes(Exp(Squeeze(gDecay, 1)), -2, -1) // [B, H, 1, 1]
		} else {
			decay0 = ExpandDims(Exp(Squeeze(gDecay, 1)), -1) // [B, H, Dk, 1]
		}
		state = Mul(state, decay0)
	}

	// 2. Apply delta update (if beta != nil) or pure associative write (if beta == nil).
	if beta != nil {
		beta0 := ExpandDims(Squeeze(beta, 1), -1)                                    // [B, H, 1]
		kvMem := DotGeneral(k0, []int{2}, []int{0, 1}, state, []int{2}, []int{0, 1}) // [B, H, Dv]
		delta := Mul(Sub(v0, kvMem), beta0)                                          // [B, H, Dv]
		state = Add(state, Mul(ExpandDims(k0, -1), ExpandDims(delta, -2)))           // [B, H, Dk, Dv]
	} else {
		state = Add(state, Mul(ExpandDims(k0, -1), ExpandDims(v0, -2))) // [B, H, Dk, Dv]
	}

	// 3. Read output along q.
	out0 := DotGeneral(q0, []int{2}, []int{0, 1}, state, []int{2}, []int{0, 1}) // [B, H, Dv]
	return ExpandDims(out0, 1), state
}

// linearAttentionChunked implements the unified chunkwise parallel scan for all 6 linear-attention variants:
//   - gDecay == nil / [B,S,H] (scalar) / [B,S,H,Dk] (channel-wise)
//   - beta == nil (no delta erasure, skips triangular solve) / [B,S,H] (delta rule via WY/UT transform)
func linearAttentionChunked(query, key, value, gDecay, beta, initialState *Node, chunkSize int, unrollChunks bool, recDType dtypes.DType) (out, finalState *Node) {
	g := query.Graph()
	batchSpec := DimensionSpecFor(query, 0)
	seqDim := query.Shape().Dimensions[1]
	seqAxisName := query.Shape().AxisName(1)
	numHeads := query.Shape().Dimensions[2]
	headKDim := query.Shape().Dimensions[3]
	headVDim := value.Shape().Dimensions[3]

	hasDecay := gDecay != nil
	channelDecay := hasDecay && gDecay.Rank() == 4
	useDelta := beta != nil

	// Transpose to [B, H, S, ...] layout.
	q := TransposeAllDims(query, 0, 2, 1, 3)
	k := TransposeAllDims(key, 0, 2, 1, 3)
	v := TransposeAllDims(value, 0, 2, 1, 3)
	var bT, dT *Node
	if useDelta {
		bT = TransposeAllDims(beta, 0, 2, 1) // [B, H, S]
	}
	if hasDecay {
		if channelDecay {
			dT = TransposeAllDims(gDecay, 0, 2, 1, 3) // [B, H, S, Dk]
		} else {
			dT = TransposeAllDims(gDecay, 0, 2, 1) // [B, H, S]
		}
	}

	// Pad sequence axis (axis 2) to a multiple of chunkSize with zeros.
	// Zero-padded tokens have k=0, v=0, beta=0, decay=0 (exp(0)=1), leaving finalState unchanged.
	zeroRec := ScalarZero(g, recDType)
	var padSizeNode *Node
	var staticPadSize int
	if seqDim != shapes.DynamicDim {
		staticPadSize = (chunkSize - seqDim%chunkSize) % chunkSize
		if staticPadSize > 0 {
			pad4 := []PadAxis{{}, {}, {End: staticPadSize}, {}}
			pad3 := []PadAxis{{}, {}, {End: staticPadSize}}
			q = Pad(q, zeroRec, pad4...)
			k = Pad(k, zeroRec, pad4...)
			v = Pad(v, zeroRec, pad4...)
			if useDelta {
				bT = Pad(bT, zeroRec, pad3...)
			}
			if hasDecay {
				if channelDecay {
					dT = Pad(dT, zeroRec, pad4...)
				} else {
					dT = Pad(dT, zeroRec, pad3...)
				}
			}
		}
	} else {
		seqLenDyn := DimensionSize(q, 2)
		cNode := Scalar(g, seqLenDyn.DType(), chunkSize)
		padSizeNode = Rem(Sub(cNode, Rem(seqLenDyn, cNode)), cNode)
		paddedAxisName := shapes.UniqueAxisName("linattn_padded_seq")
		pad4D := []DynamicPadAxisSpec{
			DynamicPadAxis(0, 0, 0),
			DynamicPadAxis(0, 0, 0),
			{EndNode: padSizeNode, TargetAxisName: paddedAxisName},
			DynamicPadAxis(0, 0, 0),
		}
		pad3D := []DynamicPadAxisSpec{
			DynamicPadAxis(0, 0, 0),
			DynamicPadAxis(0, 0, 0),
			{EndNode: padSizeNode, TargetAxisName: paddedAxisName},
		}
		q = DynamicPad(q, zeroRec, pad4D...)
		k = DynamicPad(k, zeroRec, pad4D...)
		v = DynamicPad(v, zeroRec, pad4D...)
		if useDelta {
			bT = DynamicPad(bT, zeroRec, pad3D...)
		}
		if hasDecay {
			if channelDecay {
				dT = DynamicPad(dT, zeroRec, pad4D...)
			} else {
				dT = DynamicPad(dT, zeroRec, pad3D...)
			}
		}
	}

	// Reshape into chunks: [B, H, numChunks, C, ...].
	// Share one numChunksSpec across all tensors so dynamic axis names unify identically.
	q = DynamicReshape(q, batchSpec, StaticDim(numHeads), InferredDim(), StaticDim(chunkSize), StaticDim(headKDim))
	numChunksSpec := DimensionSpecFor(q, 2)
	k = DynamicReshape(k, batchSpec, StaticDim(numHeads), numChunksSpec, StaticDim(chunkSize), StaticDim(headKDim))
	v = DynamicReshape(v, batchSpec, StaticDim(numHeads), numChunksSpec, StaticDim(chunkSize), StaticDim(headVDim))

	var kBeta, vBeta *Node
	if useDelta {
		bT = DynamicReshape(bT, batchSpec, StaticDim(numHeads), numChunksSpec, StaticDim(chunkSize))
		bExp := ExpandDims(bT, -1) // [B, H, N, C, 1]
		kBeta = Mul(k, bExp)
		vBeta = Mul(v, bExp)
	} else {
		vBeta = v
	}

	// Cumulative decay and intra-chunk attention / UT matrices.
	causalMask := makeLowerTriangularMask(g, chunkSize, 0)         // j <= i, [1, 1, 1, C, C]
	strictlyUpperMask := makeUpperTriangularMask(g, chunkSize, 1)  // j > i,  [1, 1, 1, C, C]
	strictlyLowerMask := makeLowerTriangularMask(g, chunkSize, -1) // j < i,  [1, 1, 1, C, C]
	negInf := Infinity(g, recDType, -1)

	var (
		intraChunkAttn *Node // [B, H, N, C, C]
		newValues      *Node // [B, H, N, C, Dv]
		kCumDecay      *Node // [B, H, N, C, Dk] (only non-nil when useDelta)
		qDecayed       *Node // [B, H, N, C, Dk]
		kDecayed       *Node // [B, H, N, C, Dk]
		chunkDecay     *Node // nil (no decay), [B, H, N, 1, 1] (scalar), or [B, H, N, Dk, 1] (channel-wise)
	)

	if !hasDecay {
		// No decay (Simple Linear Attention or un-gated DeltaNet).
		rawQK := DotGeneral(q, []int{4}, []int{0, 1, 2}, k, []int{4}, []int{0, 1, 2})
		intraChunkAttn = Where(BroadcastLike(causalMask, rawQK), rawQK, ZerosLike(rawQK))
		qDecayed = q
		kDecayed = k
		if useDelta {
			rawKK := DotGeneral(kBeta, []int{4}, []int{0, 1, 2}, k, []int{4}, []int{0, 1, 2})
			utLower := Where(BroadcastLike(strictlyLowerMask, rawKK), rawKK, ZerosLike(rawKK))
			utInv := invertUnitLowerTriangular(utLower)
			newValues = DotGeneral(utInv, []int{4}, []int{0, 1, 2}, vBeta, []int{3}, []int{0, 1, 2})
			kCumDecay = DotGeneral(utInv, []int{4}, []int{0, 1, 2}, kBeta, []int{3}, []int{0, 1, 2})
		} else {
			newValues = vBeta
		}
	} else if !channelDecay {
		// Scalar per-head log-decay (Mamba-2 / SSD or Gated DeltaNet).
		dT = DynamicReshape(dT, batchSpec, StaticDim(numHeads), numChunksSpec, StaticDim(chunkSize))
		cumDecay := CumSum(dT, 3) // [B, H, N, C]

		pairwiseDiff := Sub(ExpandDims(cumDecay, 4), ExpandDims(cumDecay, 3)) // [B, H, N, C, C]
		pairwiseDiff = Where(BroadcastLike(strictlyUpperMask, pairwiseDiff), BroadcastLike(negInf, pairwiseDiff), pairwiseDiff)
		pairwiseDecay := Exp(pairwiseDiff)

		intraChunkAttn = Mul(DotGeneral(q, []int{4}, []int{0, 1, 2}, k, []int{4}, []int{0, 1, 2}), pairwiseDecay)

		expCumDecay := Exp(cumDecay)                                                             // [B, H, N, C]
		cumDecayLast := Slice(cumDecay, AxisRange().Spacer(), AxisRange(chunkSize-1, chunkSize)) // [B, H, N, 1]
		qDecayed = Mul(q, ExpandDims(expCumDecay, -1))
		kDecayed = Mul(k, ExpandDims(Exp(Sub(cumDecayLast, cumDecay)), -1))
		chunkDecay = ExpandDims(Exp(cumDecayLast), -1) // [B, H, N, 1, 1]

		if useDelta {
			utSystem := Mul(DotGeneral(kBeta, []int{4}, []int{0, 1, 2}, k, []int{4}, []int{0, 1, 2}), pairwiseDecay)
			utLower := Where(BroadcastLike(strictlyLowerMask, utSystem), utSystem, ZerosLike(utSystem))
			utInv := invertUnitLowerTriangular(utLower)
			decayedKBeta := Mul(kBeta, ExpandDims(expCumDecay, -1))
			newValues = DotGeneral(utInv, []int{4}, []int{0, 1, 2}, vBeta, []int{3}, []int{0, 1, 2})
			kCumDecay = DotGeneral(utInv, []int{4}, []int{0, 1, 2}, decayedKBeta, []int{3}, []int{0, 1, 2})
		} else {
			newValues = vBeta
		}
	} else {
		// Channel-wise log-decay per key dim (GLA or KDA): dT is [B, H, N, C, Dk].
		// Compute exact overflow-free pairwise decay exp(G_i - G_j) for j <= i (guaranteed <= 0).
		dT = DynamicReshape(dT, batchSpec, StaticDim(numHeads), numChunksSpec, StaticDim(chunkSize), StaticDim(headKDim))
		cumDecay := CumSum(dT, 3) // [B, H, N, C, Dk]

		// pairwiseDiff: [B, H, N, C_i, C_j, Dk]
		pairwiseDiff := Sub(ExpandDims(cumDecay, 4), ExpandDims(cumDecay, 3))
		upper6D := ExpandDims(strictlyUpperMask, -1) // [1, 1, 1, C, C, 1]
		pairwiseDiff = Where(BroadcastLike(upper6D, pairwiseDiff), BroadcastLike(negInf, pairwiseDiff), pairwiseDiff)
		pairwiseDecay := Exp(pairwiseDiff) // [B, H, N, C, C, Dk], values in [0, 1]

		// intraChunkAttn[i, j] = sum_d q[i, d] * k[j, d] * exp(G[i, d] - G[j, d])
		qkPair := Mul(ExpandDims(q, 4), ExpandDims(k, 3)) // [B, H, N, C, C, Dk]
		intraChunkAttn = ReduceSum(Mul(qkPair, pairwiseDecay), 5)

		expCumDecay := Exp(cumDecay)                                                                           // [B, H, N, C, Dk]
		cumDecayLast := Slice(cumDecay, AxisRange(), AxisRange(), AxisRange(), AxisRange(chunkSize-1, chunkSize), AxisRange()) // [B, H, N, 1, Dk]
		qDecayed = Mul(q, expCumDecay)
		kDecayed = Mul(k, Exp(Sub(cumDecayLast, cumDecay)))
		// chunkDecay: [B, H, N, Dk, 1] to broadcast against state [B, H, Dk, Dv].
		chunkDecay = TransposeAllDims(Exp(cumDecayLast), 0, 1, 2, 4, 3)

		if useDelta {
			kkPair := Mul(ExpandDims(kBeta, 4), ExpandDims(k, 3)) // [B, H, N, C, C, Dk]
			utSystem := ReduceSum(Mul(kkPair, pairwiseDecay), 5)  // [B, H, N, C, C]
			utLower := Where(BroadcastLike(strictlyLowerMask, utSystem), utSystem, ZerosLike(utSystem))
			utInv := invertUnitLowerTriangular(utLower)
			decayedKBeta := Mul(kBeta, expCumDecay)
			newValues = DotGeneral(utInv, []int{4}, []int{0, 1, 2}, vBeta, []int{3}, []int{0, 1, 2})
			kCumDecay = DotGeneral(utInv, []int{4}, []int{0, 1, 2}, decayedKBeta, []int{3}, []int{0, 1, 2})
		} else {
			newValues = vBeta
		}
	}

	// chunkStep advances one chunk given per-chunk tensors [B, H, ...] and current state [B, H, Dk, Dv].
	// A nil st represents an all-zero initial state, skipping redundant state matmuls and allocations
	// (and allowing dead-code elimination of finalState on single-chunk passes that don't return state).
	chunkStep := func(st, nv, kc, qc, kd, ia, cd *Node) (chunkOut, newSt *Node) {
		if st == nil {
			chunkOut = DotGeneral(ia, []int{3}, []int{0, 1}, nv, []int{2}, []int{0, 1})
			newSt = DotGeneral(kd, []int{2}, []int{0, 1}, nv, []int{2}, []int{0, 1})
			return chunkOut, newSt
		}
		vNew := nv
		if kc != nil {
			vNew = Sub(nv, DotGeneral(kc, []int{3}, []int{0, 1}, st, []int{2}, []int{0, 1}))
		}
		interAttn := DotGeneral(qc, []int{3}, []int{0, 1}, st, []int{2}, []int{0, 1})
		chunkOut = Add(interAttn, DotGeneral(ia, []int{3}, []int{0, 1}, vNew, []int{2}, []int{0, 1}))
		decayedSt := st
		if cd != nil {
			decayedSt = Mul(st, cd)
		}
		newSt = Add(decayedSt, DotGeneral(kd, []int{2}, []int{0, 1}, vNew, []int{2}, []int{0, 1}))
		return chunkOut, newSt
	}

	// Inter-chunk sequential scan: unroll when static & (numChunks == 1 or unrollChunks), else While loop.
	var coreOutChunks *Node // [B, H, numChunks, C, Dv]
	numChunksStatic := q.Shape().Dimensions[2]
	if numChunksStatic != shapes.DynamicDim && (numChunksStatic == 1 || unrollChunks) {
		var st *Node
		if initialState != nil {
			st = ConvertDType(initialState, recDType)
		}
		outChunks := make([]*Node, numChunksStatic)
		for i := range numChunksStatic {
			nv := Squeeze(Slice(newValues, AxisRange(), AxisRange(), AxisElem(i), AxisRange(), AxisRange()), 2)
			var kc *Node
			if kCumDecay != nil {
				kc = Squeeze(Slice(kCumDecay, AxisRange(), AxisRange(), AxisElem(i), AxisRange(), AxisRange()), 2)
			}
			qc := Squeeze(Slice(qDecayed, AxisRange(), AxisRange(), AxisElem(i), AxisRange(), AxisRange()), 2)
			kd := Squeeze(Slice(kDecayed, AxisRange(), AxisRange(), AxisElem(i), AxisRange(), AxisRange()), 2)
			ia := Squeeze(Slice(intraChunkAttn, AxisRange(), AxisRange(), AxisElem(i), AxisRange(), AxisRange()), 2)
			var cd *Node
			if chunkDecay != nil {
				cd = Squeeze(Slice(chunkDecay, AxisRange(), AxisRange(), AxisElem(i), AxisRange(), AxisRange()), 2)
			}
			outChunks[i], st = chunkStep(st, nv, kc, qc, kd, ia, cd)
		}
		finalState = st
		coreOutChunks = Stack(outChunks, 2) // [B, H, numChunks, C, Dv]
	} else {
		var initState *Node
		if initialState == nil {
			initState = DynamicBroadcastInDim(zeroRec, nil,
				batchSpec, StaticDim(numHeads), StaticDim(headKDim), StaticDim(headVDim))
		} else {
			initState = ConvertDType(initialState, recDType)
		}
		// Move numChunks to axis 0 so each While iteration performs contiguous Gather & DynamicUpdateSlice.
		nv0 := TransposeAllDims(newValues, 2, 0, 1, 3, 4)
		var kc0 *Node
		if kCumDecay != nil {
			kc0 = TransposeAllDims(kCumDecay, 2, 0, 1, 3, 4)
		}
		qc0 := TransposeAllDims(qDecayed, 2, 0, 1, 3, 4)
		kd0 := TransposeAllDims(kDecayed, 2, 0, 1, 3, 4)
		ia0 := TransposeAllDims(intraChunkAttn, 2, 0, 1, 3, 4)
		var cd0 *Node
		if chunkDecay != nil {
			cd0 = TransposeAllDims(chunkDecay, 2, 0, 1, 3, 4)
		}

		outInit := ZerosLike(nv0) // [numChunks, B, H, C, Dv]
		numChunksNode := ConvertDType(DimensionSize(nv0, 0), dtypes.Int32)

		condFn := NewClosure(g, func(g *Graph) []*Node {
			idx := Parameter(g, "idx", shapes.Scalar[int32]())
			_ = Parameter(g, "state", initState.Shape())
			_ = Parameter(g, "out", outInit.Shape())
			return []*Node{LessThan(idx, numChunksNode)}
		})

		bodyFn := NewClosure(g, func(g *Graph) []*Node {
			idx := Parameter(g, "idx", shapes.Scalar[int32]())
			st := Parameter(g, "state", initState.Shape())
			outBuf := Parameter(g, "out", outInit.Shape())

			nv := Gather(nv0, idx)
			var kc *Node
			if kc0 != nil {
				kc = Gather(kc0, idx)
			}
			qc := Gather(qc0, idx)
			kd := Gather(kd0, idx)
			ia := Gather(ia0, idx)
			var cd *Node
			if cd0 != nil {
				cd = Gather(cd0, idx)
			}
			chunkOut, newSt := chunkStep(st, nv, kc, qc, kd, ia, cd)

			zero := Const(g, int32(0))
			newOut := DynamicUpdateSlice(outBuf, ExpandDims(chunkOut, 0), []*Node{idx, zero, zero, zero, zero})
			return []*Node{Add(idx, Const(g, int32(1))), newSt, newOut}
		})

		results := While(condFn, bodyFn, Const(g, int32(0)), initState, outInit)
		finalState = results[1]
		coreOutChunks = TransposeAllDims(results[2], 1, 2, 0, 3, 4) // [B, H, numChunks, C, Dv]
	}

	// Flatten chunk dimension back to [B, H, totalSeq, Dv], drop padding to [B, H, S, Dv], and transpose to [B, S, H, Dv].
	coreOutFlat := DynamicReshape(coreOutChunks, batchSpec, StaticDim(numHeads), InferredDim(), StaticDim(headVDim))
	if seqDim != shapes.DynamicDim {
		if staticPadSize > 0 {
			coreOutFlat = Slice(coreOutFlat, AxisRange(), AxisRange(), AxisRange(0, seqDim), AxisRange())
		}
	} else {
		coreOutFlat = DynamicPad(coreOutFlat, zeroRec,
			DynamicPadAxis(0, 0, 0),
			DynamicPadAxis(0, 0, 0),
			DynamicPadAxisSpec{EndNode: Neg(padSizeNode), TargetAxisName: seqAxisName},
			DynamicPadAxis(0, 0, 0),
		)
	}
	return TransposeAllDims(coreOutFlat, 0, 2, 1, 3), finalState
}

// invertUnitLowerTriangular computes the exact inverse of (I + L) where L is a strictly
// lower-triangular matrix of shape [..., C, C] (with C a power of 2 >= 2) using a numerically
// stable block-recursive Schur complement decomposition:
//   - For base blocks up to size 16, applies dyadic block-doubling D_{k+1} = D_k - D_k @ L_k @ D_k.
//   - For C > 16 (e.g., 32, 64, 128), inverts all C/16 diagonal 16x16 blocks in parallel and merges
//     adjacent blocks bottom-up via LL = -B_inv @ C_blk @ A_inv.
func invertUnitLowerTriangular(L *Node) *Node {
	g := L.Graph()
	rank := L.Rank()
	dt := L.DType()
	c := L.Shape().Dimensions[rank-1]
	if c < 2 || (c&(c-1)) != 0 || L.Shape().Dimensions[rank-2] != c {
		exceptions.Panicf("invertUnitLowerTriangular expects square power-of-2 last two dims (>= 2), got %s", L.Shape())
	}

	// Helper: invert all blocks of shape [..., base, base] via dyadic block-doubling (1 -> 2 -> ... -> base).
	invertDyadic := func(LBlk *Node, base int) *Node {
		r := LBlk.Rank()
		eye := makeIdentityMatrix(g, base, r, dt)
		D := Sub(BroadcastLike(eye, LBlk), Mul(LBlk, makeDyadicLowerBlockMask(g, base, 1, r, dt)))
		batchAxes := make([]int, r-2)
		for i := range batchAxes {
			batchAxes[i] = i
		}
		for m := 2; m < base; m *= 2 {
			Lm := Mul(LBlk, makeDyadicLowerBlockMask(g, base, m, r, dt))
			DL := DotGeneral(D, []int{r - 1}, batchAxes, Lm, []int{r - 2}, batchAxes)
			DLD := DotGeneral(DL, []int{r - 1}, batchAxes, D, []int{r - 2}, batchAxes)
			D = Sub(D, DLD)
		}
		return D
	}

	if c <= 16 {
		return invertDyadic(L, c)
	}

	// Step 1: Extract numBlocks = c/16 diagonal 16x16 blocks and invert them in parallel.
	const base = 16
	numBlocks := c / base
	diagBlocks := make([]*Node, numBlocks)
	for b := range numBlocks {
		s, e := b*base, (b+1)*base
		diagBlocks[b] = Slice(L, AxisRange().Spacer(), AxisRange(s, e), AxisRange(s, e))
	}
	invBlocks := invertDyadic(Stack(diagBlocks, rank-2), base) // [..., numBlocks, base, base]

	// Step 2: Bottom-up Schur complement merge: size m -> 2*m until a single c x c block remains.
	blockAxis := rank - 2
	for m := base; m < c; m *= 2 {
		pairs := c / (2 * m)
		aList := make([]*Node, pairs)
		bList := make([]*Node, pairs)
		cList := make([]*Node, pairs)
		for p := range pairs {
			aList[p] = Slice(invBlocks, AxisRange().Spacer(), AxisElem(2*p), AxisRange(), AxisRange())
			bList[p] = Slice(invBlocks, AxisRange().Spacer(), AxisElem(2*p+1), AxisRange(), AxisRange())
			rStart := (2*p + 1) * m
			cStart := (2 * p) * m
			cList[p] = Slice(L, AxisRange().Spacer(), AxisRange(rStart, rStart+m), AxisRange(cStart, cStart+m))
		}
		if pairs == 1 {
			A := Squeeze(aList[0], blockAxis)
			B := Squeeze(bList[0], blockAxis)
			C := cList[0]
			batchAxes := make([]int, rank-2)
			for i := range batchAxes {
				batchAxes[i] = i
			}
			BC := DotGeneral(B, []int{rank - 1}, batchAxes, C, []int{rank - 2}, batchAxes)
			LL := Neg(DotGeneral(BC, []int{rank - 1}, batchAxes, A, []int{rank - 2}, batchAxes))
			top := Concatenate([]*Node{A, ZerosLike(A)}, rank-1)
			bot := Concatenate([]*Node{LL, B}, rank-1)
			return Concatenate([]*Node{top, bot}, rank-2)
		}
		A := Concatenate(aList, blockAxis) // [..., pairs, m, m]
		B := Concatenate(bList, blockAxis) // [..., pairs, m, m]
		C := Stack(cList, blockAxis)       // [..., pairs, m, m]
		batchAxes := make([]int, rank-1)
		for i := range batchAxes {
			batchAxes[i] = i
		}
		BC := DotGeneral(B, []int{rank}, batchAxes, C, []int{rank - 1}, batchAxes)
		LL := Neg(DotGeneral(BC, []int{rank}, batchAxes, A, []int{rank - 1}, batchAxes))
		top := Concatenate([]*Node{A, ZerosLike(A)}, rank)
		bot := Concatenate([]*Node{LL, B}, rank)
		invBlocks = Concatenate([]*Node{top, bot}, rank-1) // [..., pairs, 2*m, 2*m]
	}
	return Squeeze(invBlocks, blockAxis)
}

func makeUpperTriangularMask(g *Graph, n, diagonalOffset int) *Node {
	data := make([]bool, n*n)
	for i := range n {
		for j := range n {
			if j >= i+diagonalOffset {
				data[i*n+j] = true
			}
		}
	}
	return Reshape(Const(g, data), 1, 1, 1, n, n)
}

func makeLowerTriangularMask(g *Graph, n, diagonalOffset int) *Node {
	data := make([]bool, n*n)
	for i := range n {
		for j := range n {
			if j <= i+diagonalOffset {
				data[i*n+j] = true
			}
		}
	}
	return Reshape(Const(g, data), 1, 1, 1, n, n)
}

func makeIdentityMatrix(g *Graph, n, targetRank int, dt dtypes.DType) *Node {
	data := make([]float32, n*n)
	for i := range n {
		data[i*n+i] = 1.0
	}
	dims := make([]int, targetRank)
	for i := range targetRank - 2 {
		dims[i] = 1
	}
	dims[targetRank-2] = n
	dims[targetRank-1] = n
	res := Reshape(Const(g, data), dims...)
	if dt != dtypes.Float32 {
		res = ConvertDType(res, dt)
	}
	return res
}

// makeDyadicLowerBlockMask creates a [1,...,1, n, n] mask with 1.0 at the lower-left
// m x m sub-blocks of each (2m) x (2m) diagonal block, and 0.0 elsewhere.
func makeDyadicLowerBlockMask(g *Graph, n, m, targetRank int, dt dtypes.DType) *Node {
	data := make([]float32, n*n)
	blockSize := 2 * m
	for b := 0; b < n; b += blockSize {
		for r := b + m; r < b+blockSize; r++ {
			for c := b; c < b+m; c++ {
				data[r*n+c] = 1.0
			}
		}
	}
	dims := make([]int, targetRank)
	for i := range targetRank - 2 {
		dims[i] = 1
	}
	dims[targetRank-2] = n
	dims[targetRank-1] = n
	res := Reshape(Const(g, data), dims...)
	if dt != dtypes.Float32 {
		res = ConvertDType(res, dt)
	}
	return res
}

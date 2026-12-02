/*
 *	Copyright 2024 Jan Pfeifer
 *
 *	Licensed under the Apache License, Version 2.0 (the "License");
 *	you may not use this file except in compliance with the License.
 *	You may obtain a copy of the License at
 *
 *	http://www.apache.org/licenses/LICENSE-2.0
 *
 *	Unless required by applicable law or agreed to in writing, software
 *	distributed under the License is distributed on an "AS IS" BASIS,
 *	WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *	See the License for the specific language governing permissions and
 *	limitations under the License.
 */

package pos

import (
	"fmt"
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/graph"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/nn"
	. "github.com/gomlx/gomlx/support/exceptions"
)

// RoPE implements rotary position embeddings ("RoFormer", see [1]).
// It splits the embedding (aka. features) axis into pairs, and rotates
// them at different frequencies, according to position.
//
// RoPE implements the Encoder interface and can be used with MultiHeadAttention.WithPositionEncoder().
//
// [1] "RoFormer: Enhanced Transformer with Rotary Position Embedding", https://arxiv.org/abs/2104.09864
type RoPE struct {
	BaseFreq            float64
	DimStart            int
	DimEnd              int
	Interleaved         bool    // If true, rotation pairs are at even/odd indices; if false, split first-half/second-half
	LinearScalingFactor float64 // If > 0 and != 1.0, positions are divided by this factor before RoPE.
	FrequencyDivisor    int     // Optional: if > 0, specifies the divisor (typically the full head dimension) to use in frequency calculations.
	PartialRotaryFactor float64 // Optional: if in (0, 1), only the first partial_rotary_factor of half-dim frequency pairs are rotated (proportional RoPE, e.g. Gemma 4); remaining pairs get angle 0 (identity).
}

// WithPartialRotaryFactor configures proportional partial RoPE (used by Gemma 4 full-attention layers).
// When factor is in (0, 1), only the first floor(factor * headDim/2) frequency pairs are rotated
// (paired across the full headDim halves: (i, i + headDim/2)), while the remaining pairs receive
// angle 0 (cos=1, sin=0, identity).
func (r *RoPE) WithPartialRotaryFactor(factor float64) *RoPE {
	r.PartialRotaryFactor = factor
	return r
}

// WithFrequencyDivisor sets the divisor to be used in the frequency calculations.
// This is useful for proportional/partial RoPE where RoPE is applied to a partial dimension range,
// but the frequency base is still computed using the full head dimension.
func (r *RoPE) WithFrequencyDivisor(frequencyDivisor int) *RoPE {
	r.FrequencyDivisor = frequencyDivisor
	return r
}

// NewRoPE creates a RoPE positional embedding that applies to the entire embedding axis.
//
// Parameters:
//   - baseFreq: Base frequency for rotary embeddings, typically 10000.0
//
// Returns:
//   - A RoPE instance configured to apply to the full embedding dimension
//
// Example:
//
//	rope := NewRoPE(10000.0)
//	embedded := rope.Apply(x, positionIndices)
func NewRoPE(baseFreq float64) *RoPE {
	return &RoPE{
		BaseFreq: baseFreq,
		DimStart: 0,
		DimEnd:   -1, // -1 means use full dimension
	}
}

// NewRoPEWithDimRange creates a RoPE that applies only to [dimStart:dimEnd].
// This is useful for applying RoPE to only a slice of the embedding (or feature) axis.
//
// Parameters:
//   - baseFreq: Base frequency for rotary embeddings, typically 10000.0
//   - dimStart: Start index of the dimension range (inclusive), must be >= 0
//   - dimEnd: End index of the dimension range (exclusive), or -1 for end of axis
//
// Returns:
//   - A RoPE instance configured to apply to the specified dimension range
//
// Example:
//
//	// Apply RoPE only to dimensions 0-64 of a 128-dim embedding
//	rope := NewRoPEWithDimRange(10000.0, 0, 64)
//	embedded := rope.Apply(x, positionIndices)
func NewRoPEWithDimRange(baseFreq float64, dimStart, dimEnd int) *RoPE {
	return &RoPE{
		BaseFreq: baseFreq,
		DimStart: dimStart,
		DimEnd:   dimEnd,
	}
}

// Name returns the name of the encoder.
func (r *RoPE) Name() string {
	return fmt.Sprintf("RoPE(baseFreq=%.1f, dimStart=%d, dimEnd=%d, interleaved=%t)", r.BaseFreq, r.DimStart, r.DimEnd, r.Interleaved)
}

// WithInterleaved sets whether rotation pairs are at interleaved indices.
// If true, pairs are at even/odd indices (x[..., 0], x[..., 1]).
// If false (default), pairs are split first-half/second-half (x[..., :dim/2], x[..., dim/2:]).
//
// Returns the modified RoPE for method chaining.
func (r *RoPE) WithInterleaved(interleaved bool) *RoPE {
	r.Interleaved = interleaved
	return r
}

// WithLinearScaling sets the linear scaling factor for the positional indices.
// This is used by models that use linear RoPE scaling (e.g. Gemma 3 full-attention layers).
// The positional indices are divided by this factor before applying the rotary embedding.
//
// Returns the modified RoPE for method chaining.
func (r *RoPE) WithLinearScaling(factor float64) *RoPE {
	r.LinearScalingFactor = factor
	return r
}

// EncodeQK implements the QKEncoder interface.
// It applies rotary position embeddings to query and key tensors using the provided position indices.
// The rotation is applied on a range of frequencies multiplied by the position
// of each element, as specified by positionIndices.
//
// Parameters:
//   - q, k: Input tensors, shaped [batchSize..., sequenceLength, ...].
//   - positionIndices: Position indices tensor shaped [[batchSize...,] seqLen] where each element
//     contains the position value for that token. The batchSize dimension
//     is broadcast to match q's batch dimensions if not set. Examples:
//   - Sequential positions: [0, 1, 2, 3]
//   - Rotating cache with wrap: [1022, 1023, 0, 1, 2]
//   - Batched multi-client: [[5,6,7], [127,128,129]]
//   - seqAxis: The axis index in q and k that represents the sequence dimension.
//     For standard [..., seq_len, head_dim] tensors this is q.Rank()-2.
//     For BSHD layout [batch, seq, heads, dim] this is 1.
//     This makes the encoder layout-proof: callers specify which axis is seq.
//     Negative values are ok, they are counted from the end.
//
// Returns:
//   - Tensors with positional information applied, same shape as q and k.
//
// Example:
//
//	rope := NewRoPE(10000.0)
//	// q, k have shape [batch, seq_len, embed_dim]
//	// positions has shape [batch, seq_len] with values like [0, 1, 2, ...]
//	q_rot, k_rot := rope.EncodeQK(q, k, positions, q.Rank()-2)
func (r *RoPE) EncodeQK(q, k *Node, positionIndices *Node, seqAxis int) (*Node, *Node) {
	if r.LinearScalingFactor > 0 && r.LinearScalingFactor != 1.0 {
		positionIndices = DivScalar(positionIndices, r.LinearScalingFactor)
	}
	qSeqAxis := graph.MustAdjustAxis(seqAxis, q)
	kSeqAxis := graph.MustAdjustAxis(seqAxis, k)

	qHeadDim := q.Shape().Dimensions[q.Rank()-1]
	kHeadDim := k.Shape().Dimensions[k.Rank()-1]
	qDimEnd := r.DimEnd
	kDimEnd := r.DimEnd
	if qDimEnd == -1 {
		qDimEnd = qHeadDim
	}
	if kDimEnd == -1 {
		kDimEnd = kHeadDim
	}
	qRotaryDim := qDimEnd - r.DimStart
	kRotaryDim := kDimEnd - r.DimStart

	partialFactor := 0.0
	if r.DimStart == 0 && r.DimEnd == -1 {
		partialFactor = r.PartialRotaryFactor
	}

	qSeqLen := q.Shape().Dimensions[qSeqAxis]
	kSeqLen := k.Shape().Dimensions[kSeqAxis]

	cosQ, sinQ := computeRoPECosSin(q.Graph(), q.DType(), qRotaryDim, qSeqLen, positionIndices, r.BaseFreq, r.FrequencyDivisor, partialFactor)
	cosK, sinK := cosQ, sinQ
	if kRotaryDim != qRotaryDim || k.DType() != q.DType() || kSeqLen != qSeqLen {
		cosK, sinK = computeRoPECosSin(k.Graph(), k.DType(), kRotaryDim, kSeqLen, positionIndices, r.BaseFreq, r.FrequencyDivisor, partialFactor)
	}

	qRot := nn.RoPE(q, cosQ, sinQ, nn.RoPEConfig{
		SeqAxis:     qSeqAxis,
		Interleaved: r.Interleaved,
		DimStart:    r.DimStart,
	})
	kRot := nn.RoPE(k, cosK, sinK, nn.RoPEConfig{
		SeqAxis:     kSeqAxis,
		Interleaved: r.Interleaved,
		DimStart:    r.DimStart,
	})
	return qRot, kRot
}

// Precompute computes the rotary cos and sin tables once for the given sequence of positions
// and returns a RoPEWithCosSin encoder that can be reused across all layers sharing the same
// RoPE configuration, dtype, and head dimension (avoiding redundant Cos/Sin graph ops per layer).
func (r *RoPE) Precompute(g *Graph, dtype dtypes.DType, headDim, seqLen int, positionIndices *Node) *RoPEWithCosSin {
	if r.LinearScalingFactor > 0 && r.LinearScalingFactor != 1.0 {
		positionIndices = DivScalar(positionIndices, r.LinearScalingFactor)
	}
	dimEnd := r.DimEnd
	if dimEnd == -1 {
		dimEnd = headDim
	}
	rotaryDim := dimEnd - r.DimStart
	partialFactor := 0.0
	if r.DimStart == 0 && r.DimEnd == -1 {
		partialFactor = r.PartialRotaryFactor
	}
	cosTable, sinTable := computeRoPECosSin(g, dtype, rotaryDim, seqLen, positionIndices, r.BaseFreq, r.FrequencyDivisor, partialFactor)
	return NewRoPEWithCosSin(cosTable, sinTable).
		WithInterleaved(r.Interleaved).
		WithDimStart(r.DimStart)
}

// RoPEWithCosSin implements the Encoder interface using pre-computed cos and sin tensors.
// This is useful for ONNX inference where cos/sin are provided as cached inputs rather than
// being computed from a base frequency and position indices, and for sharing precomputed
// cos/sin tables across transformer layers.
//
// Use NewRoPEWithCosSin or [RoPE.Precompute] to create an instance.
type RoPEWithCosSin struct {
	cos, sin    *Node
	interleaved bool
	dimStart    int
}

// NewRoPEWithCosSin creates a RoPE encoder using pre-computed cos and sin tensors.
// This is useful for ONNX inference where cos/sin are provided as cached inputs.
//
// This **does not implement any of the Encoder interfaces**, it's just a direct RoPE implementation.
//
// Parameters:
//   - cos: Pre-computed cosine values, broadcastable to [..., seq_len, rotary_dim/2]
//   - sin: Pre-computed sine values, same shape as cos
//
// Returns:
//   - A RoPEWithCosSin instance that implements the Encoder interface
//
// Example:
//
//	// For ONNX inference with pre-computed cos/sin:
//	rope := NewRoPEWithCosSin(cosTensor, sinTensor).WithInterleaved(true)
//	embedded := rope.Apply(x, nil, x.Rank()-2) // positionIndices not used
func NewRoPEWithCosSin(cos, sin *Node) *RoPEWithCosSin {
	return &RoPEWithCosSin{
		cos:         cos,
		sin:         sin,
		interleaved: false,
	}
}

// Name implements the Encoder interface.
func (r *RoPEWithCosSin) Name() string {
	return fmt.Sprintf("RoPEWithCosSin(interleaved=%t, dimStart=%d)", r.interleaved, r.dimStart)
}

// WithInterleaved sets whether rotation pairs are at interleaved indices.
// If true, pairs are at even/odd indices (x[..., 0], x[..., 1]).
// If false (default), pairs are split first-half/second-half (x[..., :dim/2], x[..., dim/2:]).
//
// Returns the modified RoPEWithCosSin for method chaining.
func (r *RoPEWithCosSin) WithInterleaved(interleaved bool) *RoPEWithCosSin {
	r.interleaved = interleaved
	return r
}

// WithDimStart sets the starting feature index for partial RoPE (default 0).
func (r *RoPEWithCosSin) WithDimStart(dimStart int) *RoPEWithCosSin {
	r.dimStart = dimStart
	return r
}

// Encode applies rotary position embeddings to a single tensor (as opposed to the usual EncodeQK).
//
// It's not part of the Encoder interface, but it's provided to direct RoPE implementation.
func (r *RoPEWithCosSin) Encode(x *Node, seqAxis int) *Node {
	return applyWithCosSin(x, r.cos, r.sin, seqAxis, r.interleaved, r.dimStart)
}

// applyWithCosSin applies rotary position embeddings using pre-computed cos and sin tensors.
// This is the internal implementation used by both RoPE and RoPEWithCosSin.
//
// Parameters:
//   - x: Input tensor shaped [..., seqLen, ..., headDim], where seqAxis identifies the sequence axis.
//   - cos: Pre-computed cosine values, shaped [seqLen, rotary_dim/2].
//   - sin: Pre-computed sine values, same shape as cos.
//   - seqAxis: The axis in x that represents the sequence dimension.
//   - interleaved: If true, rotation pairs are at even/odd indices (x[..., 0], x[..., 1]).
//     If false, pairs are split first-half/second-half (x[..., :dim/2], x[..., dim/2:]).
//
// Returns:
//   - Tensor with rotary embeddings applied, same shape as x.
//     If cos/sin cover fewer dimensions than x's last axis (partial rotation),
//     the remaining dimensions are passed through unchanged.
func applyWithCosSin(x, cos, sin *Node, seqAxis int, interleaved bool, dimStart int) *Node {
	canonicalSeqAxis := graph.MustAdjustAxis(seqAxis, x)
	if cos.Rank() != 2 && cos.Rank() != canonicalSeqAxis+2 && cos.Rank() != x.Rank() {
		if cos.Rank() < canonicalSeqAxis+2 {
			cos = ExpandLeftToRank(cos, canonicalSeqAxis+2)
			sin = ExpandLeftToRank(sin, canonicalSeqAxis+2)
		}
		for cos.Rank() < x.Rank() {
			cos = ExpandAxes(cos, -2)
			sin = ExpandAxes(sin, -2)
		}
	}
	return nn.RoPE(x, cos, sin, nn.RoPEConfig{
		SeqAxis:     canonicalSeqAxis,
		Interleaved: interleaved,
		DimStart:    dimStart,
	})
}

// computeRoPECosSin computes rotary cos and sin tables of shape [..., seqLen, rotaryDim/2].
// For half-precision dtypes (Float16/BFloat16), tables are returned in Float32 to avoid angle
// quantization errors; nn.RoPE consumes Float32 tables directly when fused, or converts them
// in its decomposed fallback.
func computeRoPECosSin(g *Graph, dtype dtypes.DType, rotaryDim, seqLen int, positionIndices *Node, baseFreq float64, frequencyDivisor int, partialRotaryFactor float64) (cosAngles, sinAngles *Node) {
	if rotaryDim%2 != 0 {
		Panicf("RoPE requires even embedding dimension, got %d", rotaryDim)
	}

	calcDType := dtype
	if calcDType.IsHalfPrecision() {
		calcDType = dtypes.Float32
	}

	positions := ConvertDType(positionIndices, calcDType)
	posRank := positions.Rank()
	posSeqLen := positions.Shape().Dimensions[posRank-1]
	if posRank == 0 || (seqLen != shapes.DynamicDim && posSeqLen != shapes.DynamicDim && posSeqLen != seqLen) {
		Panicf("RoPE positionIndices last dimension must match seq_len=%d, got shape %s", seqLen, positions.Shape())
	}

	// Precompute freq_i = 1 / (baseFreq^(2i/denomDim)) for i in [0, rotaryPairs) as a constant
	// tensor [1, halfDim], avoiding per-step Iota/Pow/Reciprocal/Pad graph ops.
	// For proportional partial RoPE (partialRotaryFactor in (0, 1)), remaining pairs [rotaryPairs, halfDim)
	// get frequency 0 so cos=1, sin=0 (identity) while preserving full-headDim split-half pairing.
	halfDim := rotaryDim / 2
	rotaryPairs := halfDim
	if partialRotaryFactor > 0 && partialRotaryFactor < 1.0 {
		rotaryPairs = max(1, int(float64(halfDim)*partialRotaryFactor))
	}
	denomDim := rotaryDim
	if frequencyDivisor > 0 {
		denomDim = frequencyDivisor
	}

	var freqs *Node
	if calcDType == dtypes.Float64 {
		invFreq := make([]float64, halfDim)
		for i := range rotaryPairs {
			invFreq[i] = 1.0 / math.Pow(baseFreq, 2.0*float64(i)/float64(denomDim))
		}
		freqs = Const(g, [][]float64{invFreq})
	} else {
		invFreq := make([]float32, halfDim)
		for i := range rotaryPairs {
			invFreq[i] = float32(1.0 / math.Pow(baseFreq, 2.0*float64(i)/float64(denomDim)))
		}
		freqs = Const(g, [][]float32{invFreq})
		if calcDType != dtypes.Float32 {
			freqs = ConvertDType(freqs, calcDType)
		}
	}

	positions = ExpandDims(positions, -1) // [..., seqLen, 1]
	angles := Mul(positions, freqs)       // [..., seqLen, rotaryDim/2]

	return Cos(angles), Sin(angles)
}

// applyRoPE applies rotary position embeddings to the last dimension (even length).
// Reference: RoFormer (https://arxiv.org/abs/2104.09864).
func applyRoPE(x *Node, positionIndices *Node, baseFreq float64, seqAxis int, interleaved bool, frequencyDivisor int, partialRotaryFactor float64) *Node {
	canonicalSeqAxis := graph.MustAdjustAxis(seqAxis, x)
	seqLen := x.Shape().Dimensions[canonicalSeqAxis]
	embedDim := x.Shape().Dimensions[x.Rank()-1]
	cosAngles, sinAngles := computeRoPECosSin(x.Graph(), x.DType(), embedDim, seqLen, positionIndices, baseFreq, frequencyDivisor, partialRotaryFactor)
	return nn.RoPE(x, cosAngles, sinAngles, nn.RoPEConfig{
		SeqAxis:     canonicalSeqAxis,
		Interleaved: interleaved,
	})
}

// applyRoPEWithCustomDim applies RoPE to x[..., dimStart:dimEnd] (even length).
// Unchanged dimensions outside [dimStart:dimEnd] are preserved.
func applyRoPEWithCustomDim(x *Node, positionIndices *Node, baseFreq float64, dimStart, dimEnd, seqAxis int, interleaved bool, frequencyDivisor int) *Node {
	canonicalSeqAxis := graph.MustAdjustAxis(seqAxis, x)
	seqLen := x.Shape().Dimensions[canonicalSeqAxis]
	rotaryDim := dimEnd - dimStart
	cosAngles, sinAngles := computeRoPECosSin(x.Graph(), x.DType(), rotaryDim, seqLen, positionIndices, baseFreq, frequencyDivisor, 0)
	return nn.RoPE(x, cosAngles, sinAngles, nn.RoPEConfig{
		SeqAxis:     canonicalSeqAxis,
		Interleaved: interleaved,
		DimStart:    dimStart,
	})
}

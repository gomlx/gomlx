// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package kvcache implements a flexible key-value (KV) cache for transformer models.
// It supports rolling (circular) cache, attention sinks (keeping the first N tokens
// always in the cache), dynamic shape handling (allocating cache with powers-of-two
// sequence lengths to minimize JIT compilations), and serialization/deserialization
// of cache nodes and tensors.
package kvcache

import (
	"fmt"
	"strings"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/pkg/errors"
)

// KVCacheNodes maps a scope-specific cache key/value path to its corresponding graph *Node.
// Keys are formatted as "<scope_path>/key" and "<scope_path>/value".
type KVCacheNodes map[string]*Node

// KVCacheTensors maps a scope-specific cache key/value path to its corresponding concrete *tensors.Tensor.
// Keys are formatted as "<scope_path>/key" and "<scope_path>/value".
type KVCacheTensors map[string]*tensors.Tensor

const (
	// KeySuffix is appended to a layer's scope path to identify its key cache.
	KeySuffix = "/key"
	// ValueSuffix is appended to a layer's scope path to identify its value cache.
	ValueSuffix = "/value"
	// ConvStateSuffix is appended to a linear attention layer's scope path to identify its causal conv1d state.
	ConvStateSuffix = "/conv_state"
	// RecurrentStateSuffix is appended to a linear attention layer's scope path to identify its recurrent state.
	RecurrentStateSuffix = "/recurrent_state"
)

// LinearStateConfig holds the fixed-size state dimensions for linear attention layers
// (such as Gated DeltaNet in Qwen3.5).
type LinearStateConfig struct {
	// ConvDim is the channel dimension of the causal 1D convolution (2*key_dim + value_dim).
	ConvDim int
	// ConvKernelSize is the kernel width of the causal 1D convolution; conv_state stores ConvKernelSize-1 steps.
	ConvKernelSize int
	// NumVHeads is the number of value heads in the recurrent state.
	NumVHeads int
	// KeyHeadDim is the key head dimension in the recurrent state.
	KeyHeadDim int
	// ValueHeadDim is the value head dimension in the recurrent state.
	ValueHeadDim int
	// StateDType is the dtype for the recurrent state matrix (defaults to Float32 if InvalidDType).
	StateDType dtypes.DType
	// HistorySlots, when > 1, allocates speculative rollback history buffers for multi-token
	// verification: conv_state has shape [batchSize, ConvKernelSize-1+HistorySlots-1, ConvDim]
	// and recurrent_state has shape [HistorySlots, batchSize, NumVHeads, KeyHeadDim, ValueHeadDim].
	// Values <= 1 use standard single-slot states.
	HistorySlots int
}

// KVCache configures and manages the attention Key-Value cache for transformer layers.
// It supports attention sinks, bucketing sequence lengths (powers-of-two padding) to avoid
// recompiling graphs for each new sequence length, sliding-window layouts, and fixed-size
// recurrent/convolutional states for hybrid linear attention layers.
type KVCache struct {
	// SinkPositions is the number of initial tokens to keep fixed at the start of the cache
	// (also known as attention sinks, e.g. for streaming LLMs).
	SinkPositions int
	// MaxSeqLenPerLayerType defines the maximum sequence length per LayerType.
	// Indexed by attention.LayerType (GlobalLayer=0, LocalLayer=1).
	MaxSeqLenPerLayerType []int
	// MinSeqLenPerLayerType defines the minimum sequence length per LayerType.
	// Indexed by attention.LayerType (GlobalLayer=0, LocalLayer=1).
	MinSeqLenPerLayerType []int
	// OrderedScopes defines the execution order of attention layer scopes.
	// This is required to serialize and deserialize the cache tensors/nodes deterministically.
	OrderedScopes []string
	// LayerTypes maps scope paths (or prefixes) to their attention.LayerType (Global, Local, or Linear).
	LayerTypes map[string]attention.LayerType
	// GlobalHeadDim specifies a custom key/value head dimension for global layers if different.
	GlobalHeadDim int
	// Layout specifies the memory layout for cached key/value tensors:
	//   - attention.LayoutBHSD (default): [batchSize, numKVHeads, cacheSeqLen, headDim]
	//   - attention.LayoutBSHD:           [batchSize, cacheSeqLen, numKVHeads, headDim]
	//
	// LayoutBSHD matches MultiHeadAttention's native layout and avoids transposing the full
	// KV cache on every layer and decode step when numKVHeads > 1.
	Layout attention.AxesLayout
	// DType optionally overrides the tensor dtype used to store attention key/value cache buffers
	// (e.g., dtypes.Float16 or dtypes.BFloat16 to halve KV cache VRAM and memory bandwidth when
	// running a Float32 model such as a quantized GGUF checkpoint). When InvalidDType (the default),
	// InitializeTensors uses the fallback dtype passed by the caller.
	DType dtypes.DType
	// LinearState specifies fixed-size state shapes for attention.LinearLayer scopes (optional).
	LinearState *LinearStateConfig
}

// NewKVCache creates a new KVCache configuration builder with default settings:
//   - SinkPositions: 4
//   - MaxSeqLenPerLayerType: [64k, 1k] (Global/Local)
//   - MinSeqLenPerLayerType: [32, 32]
//   - Layout: attention.LayoutBHSD
func NewKVCache() *KVCache {
	return &KVCache{
		SinkPositions:         4,
		MaxSeqLenPerLayerType: []int{64 * 1024, 1024},
		MinSeqLenPerLayerType: []int{32, 32},
		LayerTypes:            make(map[string]attention.LayerType),
	}
}

// WithLayout configures the tensor axis layout used to store key/value cache tensors
// (attention.LayoutBHSD or attention.LayoutBSHD).
func (k *KVCache) WithLayout(layout attention.AxesLayout) *KVCache {
	k.Layout = layout
	return k
}

// WithDType overrides the tensor dtype used for attention key/value cache tensors
// (e.g., dtypes.Float16 or dtypes.BFloat16). Passing dtypes.InvalidDType restores the
// default behavior of using the model's activation dtype passed to InitializeTensors.
func (k *KVCache) WithDType(dtype dtypes.DType) *KVCache {
	k.DType = dtype
	return k
}

// EffectiveDType returns k.DType if explicitly configured, or fallback otherwise.
func (k *KVCache) EffectiveDType(fallback dtypes.DType) dtypes.DType {
	if k.DType != dtypes.InvalidDType {
		return k.DType
	}
	return fallback
}

// seqAxis returns the sequence axis index in 4D KV cache tensors (1 for BSHD, 2 for BHSD).
func (k *KVCache) seqAxis() int {
	if k.Layout == attention.LayoutBSHD {
		return 1
	}
	return 2
}

// WithGlobalHeadDim configures the key/value head dimension for global layers if different from the default.
func (k *KVCache) WithGlobalHeadDim(dim int) *KVCache {
	k.GlobalHeadDim = dim
	return k
}

// WithLinearStateConfig configures the fixed-size state shapes for linear attention layers.
func (k *KVCache) WithLinearStateConfig(cfg LinearStateConfig) *KVCache {
	c := cfg
	k.LinearState = &c
	return k
}

func (k *KVCache) suffixesForScope(scope string) (string, string) {
	if k.GetLayerType(scope) == attention.LinearLayer {
		return ConvStateSuffix, RecurrentStateSuffix
	}
	return KeySuffix, ValueSuffix
}

// WithSinkPositions configures the number of initial tokens to keep in the cache (attention sinks).
func (k *KVCache) WithSinkPositions(n int) *KVCache {
	k.SinkPositions = n
	return k
}

// WithMaxSeqLenPerLayerType sets the maximum sequence lengths per layer type.
func (k *KVCache) WithMaxSeqLenPerLayerType(maxLens []int) *KVCache {
	k.MaxSeqLenPerLayerType = maxLens
	return k
}

// WithMinSeqLenPerLayerType sets the minimum sequence lengths per layer type.
// The KVCache sequence length grows in powers of two (16, 32, 64, 128, etc.) to minimize JIT
// compilation costs, from MinSeqLen up to the configured maximum.
func (k *KVCache) WithMinSeqLenPerLayerType(minLens []int) *KVCache {
	k.MinSeqLenPerLayerType = minLens
	return k
}

// WithOrderedScopes configures the ordered list of scope paths for all layers.
// This is required for serialization/deserialization to guarantee deterministic ordering.
func (k *KVCache) WithOrderedScopes(scopes []string) *KVCache {
	k.OrderedScopes = scopes
	return k
}

// WithLayerTypes configures the mapping from scope prefixes to their attention layer type (Local/Global).
func (k *KVCache) WithLayerTypes(layerTypes map[string]attention.LayerType) *KVCache {
	k.LayerTypes = layerTypes
	return k
}

// GetLayerType returns the layer type for the given scope path by finding an exact match or
// the longest matching prefix in the configured LayerTypes map. Defaults to attention.GlobalLayer
// if no prefix matches.
func (k *KVCache) GetLayerType(scopePath string) attention.LayerType {
	if lt, ok := k.LayerTypes[scopePath]; ok {
		return lt
	}
	var bestPrefix string
	var bestType attention.LayerType = attention.GlobalLayer
	for prefix, lt := range k.LayerTypes {
		if strings.HasPrefix(scopePath, prefix) && len(prefix) > len(bestPrefix) {
			bestPrefix = prefix
			bestType = lt
		}
	}
	return bestType
}

// CacheSeqLen calculates the rounded-up cache sequence length for a given layer type.
// It rounds the sequence length up to the next power of 2 (between min and max limits)
// to reduce JIT graph recompilations.
func (k *KVCache) CacheSeqLen(lt attention.LayerType, currentSeqLen int) int {
	if lt == attention.LinearLayer {
		return currentSeqLen
	}
	maxLen := 4096
	if int(lt) < len(k.MaxSeqLenPerLayerType) {
		maxLen = k.MaxSeqLenPerLayerType[int(lt)]
	}
	if currentSeqLen >= maxLen {
		return maxLen
	}
	minLen := 32
	if int(lt) < len(k.MinSeqLenPerLayerType) {
		minLen = k.MinSeqLenPerLayerType[int(lt)]
	}
	if currentSeqLen <= minLen {
		return minLen
	}
	size := minLen
	for size < currentSeqLen && size < maxLen {
		size *= 2
	}
	if size > maxLen {
		size = maxLen
	}
	return size
}

// SerializeTensors packs the map of KV cache tensors into a slice in a deterministic order
// defined by OrderedScopes. Returns an error if any scope's key/value or linear state tensor is missing.
func (k *KVCache) SerializeTensors(kv KVCacheTensors) ([]*tensors.Tensor, error) {
	result := make([]*tensors.Tensor, 0, 2*len(k.OrderedScopes))
	for _, scope := range k.OrderedScopes {
		s1, s2 := k.suffixesForScope(scope)
		kKey := scope + s1
		vKey := scope + s2

		kTensor, ok := kv[kKey]
		if !ok {
			return nil, errors.Errorf("missing cache tensor %q for scope %q", kKey, scope)
		}
		vTensor, ok := kv[vKey]
		if !ok {
			return nil, errors.Errorf("missing cache tensor %q for scope %q", vKey, scope)
		}

		result = append(result, kTensor, vTensor)
	}
	return result, nil
}

// DeserializeTensors unpacks a slice of KV cache tensors back into a KVCacheTensors map
// using the ordering defined by OrderedScopes. Panics if the number of tensors is incorrect.
func (k *KVCache) DeserializeTensors(tensors []*tensors.Tensor) KVCacheTensors {
	expectedLen := 2 * len(k.OrderedScopes)
	if len(tensors) != expectedLen {
		panic(fmt.Sprintf("DeserializeTensors: expected %d tensors, got %d", expectedLen, len(tensors)))
	}

	kv := make(KVCacheTensors)
	for i, scope := range k.OrderedScopes {
		s1, s2 := k.suffixesForScope(scope)
		kv[scope+s1] = tensors[2*i]
		kv[scope+s2] = tensors[2*i+1]
	}
	return kv
}

// DeserializeNodes unpacks a slice of KV cache graph nodes back into a KVCacheNodes map
// using the ordering defined by OrderedScopes. Panics if the number of nodes is incorrect.
func (k *KVCache) DeserializeNodes(nodes []*Node) KVCacheNodes {
	expectedLen := 2 * len(k.OrderedScopes)
	if len(nodes) != expectedLen {
		panic(fmt.Sprintf("DeserializeNodes: expected %d nodes, got %d", expectedLen, len(nodes)))
	}

	cache := make(KVCacheNodes)
	for i, scope := range k.OrderedScopes {
		s1, s2 := k.suffixesForScope(scope)
		cache[scope+s1] = nodes[2*i]
		cache[scope+s2] = nodes[2*i+1]
	}
	return cache
}

// SerializeNodes packs the map of KV cache nodes into a slice in a deterministic order
// defined by OrderedScopes. Returns an error if any scope's key/value or linear state node is missing.
func (k *KVCache) SerializeNodes(kv KVCacheNodes) ([]*Node, error) {
	result := make([]*Node, 0, 2*len(k.OrderedScopes))
	for _, scope := range k.OrderedScopes {
		s1, s2 := k.suffixesForScope(scope)
		kKey := scope + s1
		vKey := scope + s2

		kNode, ok := kv[kKey]
		if !ok {
			return nil, errors.Errorf("missing cache Node %q for scope %q", kKey, scope)
		}
		vNode, ok := kv[vKey]
		if !ok {
			return nil, errors.Errorf("missing cache Node %q for scope %q", vKey, scope)
		}

		result = append(result, kNode, vNode)
	}
	return result, nil
}

// InitializeTensors allocates and returns a new zero-initialized KVCacheTensors map
// based on the configuration and current sequence length.
// For attention layers, tensors are allocated with shape [batchSize, numKVHeads, cacheSeqLen, headDim]
// (LayoutBHSD) or [batchSize, cacheSeqLen, numKVHeads, headDim] (LayoutBSHD).
// For linear attention layers, conv_state has shape [batchSize, convKernelSize-1, convDim] and
// recurrent_state has shape [batchSize, numVHeads, keyHeadDim, valueHeadDim].
func (k *KVCache) InitializeTensors(batchSize, numKVHeads, headDim int, dtype dtypes.DType, currentSeqLen int) KVCacheTensors {
	kv := make(KVCacheTensors, 2*len(k.OrderedScopes))
	for _, scope := range k.OrderedScopes {
		lt := k.GetLayerType(scope)
		if lt == attention.LinearLayer {
			if k.LinearState == nil {
				panic(fmt.Sprintf("KVCache.InitializeTensors: LinearState config is nil for linear layer scope %q", scope))
			}
			stateDType := k.LinearState.StateDType
			if stateDType == dtypes.InvalidDType {
				stateDType = dtypes.Float32
			}
			convStateLen := max(k.LinearState.ConvKernelSize-1, 0)
			var convShape, recShape shapes.Shape
			if k.LinearState.HistorySlots > 1 {
				convShape = shapes.Make(dtype, batchSize, convStateLen+k.LinearState.HistorySlots-1, k.LinearState.ConvDim)
				recShape = shapes.Make(stateDType, k.LinearState.HistorySlots, batchSize, k.LinearState.NumVHeads, k.LinearState.KeyHeadDim, k.LinearState.ValueHeadDim)
			} else {
				convShape = shapes.Make(dtype, batchSize, convStateLen, k.LinearState.ConvDim)
				recShape = shapes.Make(stateDType, batchSize, k.LinearState.NumVHeads, k.LinearState.KeyHeadDim, k.LinearState.ValueHeadDim)
			}
			kv[scope+ConvStateSuffix] = tensors.FromShape(convShape)
			kv[scope+RecurrentStateSuffix] = tensors.FromShape(recShape)
			continue
		}
		layerHeadDim := headDim
		if lt == attention.GlobalLayer && k.GlobalHeadDim > 0 {
			layerHeadDim = k.GlobalHeadDim
		}
		seqLen := k.CacheSeqLen(lt, currentSeqLen)
		kvDType := k.EffectiveDType(dtype)
		var shape shapes.Shape
		if k.Layout == attention.LayoutBSHD {
			shape = shapes.Make(kvDType, batchSize, seqLen, numKVHeads, layerHeadDim)
		} else {
			shape = shapes.Make(kvDType, batchSize, numKVHeads, seqLen, layerHeadDim)
		}

		kv[scope+KeySuffix] = tensors.FromShape(shape)
		kv[scope+ValueSuffix] = tensors.FromShape(shape)
	}
	return kv
}

// PadTensors pads the sequence length dimension of the KV cache tensors to match the target
// sequence length calculated by CacheSeqLen. This is used when the sequence length grows
// past the current bucket size during generation.
// Linear attention layer states have fixed size and are passed through unchanged.
func (k *KVCache) PadTensors(kv KVCacheTensors, currentSeqLen int) (KVCacheTensors, error) {
	seqAxis := k.seqAxis()

	// Fast path: check whether any tensor actually needs padding before allocating a new map.
	needsPad := false
	for _, scope := range k.OrderedScopes {
		lt := k.GetLayerType(scope)
		if lt == attention.LinearLayer {
			continue
		}
		targetSeqLen := k.CacheSeqLen(lt, currentSeqLen)
		for _, suffix := range [2]string{KeySuffix, ValueSuffix} {
			tensor, ok := kv[scope+suffix]
			if !ok {
				continue
			}
			shape := tensor.Shape()
			if shape.Rank() != 4 {
				return nil, errors.Errorf("invalid KV cache tensor rank: %d (expected 4)", shape.Rank())
			}
			if shape.Dimensions[seqAxis] < targetSeqLen {
				needsPad = true
				break
			}
		}
		if needsPad {
			break
		}
	}
	if !needsPad {
		return kv, nil
	}

	padded := make(KVCacheTensors, len(kv))
	for _, scope := range k.OrderedScopes {
		lt := k.GetLayerType(scope)
		if lt == attention.LinearLayer {
			for _, suffix := range [2]string{ConvStateSuffix, RecurrentStateSuffix} {
				path := scope + suffix
				if tensor, ok := kv[path]; ok {
					padded[path] = tensor
				}
			}
			continue
		}
		targetSeqLen := k.CacheSeqLen(lt, currentSeqLen)

		for _, suffix := range [2]string{KeySuffix, ValueSuffix} {
			path := scope + suffix
			tensor, ok := kv[path]
			if !ok {
				continue
			}

			shape := tensor.Shape()
			if shape.Rank() != 4 {
				return nil, errors.Errorf("invalid KV cache tensor rank: %d (expected 4)", shape.Rank())
			}

			currentLen := shape.Dimensions[seqAxis]
			if currentLen >= targetSeqLen {
				padded[path] = tensor
				continue
			}

			var paddedTensor *tensors.Tensor
			var err error
			if k.Layout == attention.LayoutBSHD {
				paddedTensor, err = padTensor4DBSHD(tensor, targetSeqLen)
			} else {
				paddedTensor, err = padTensor4D(tensor, targetSeqLen)
			}
			if err != nil {
				return nil, errors.Wrapf(err, "failed to pad KV cache tensor %q", path)
			}
			padded[path] = paddedTensor
		}
	}
	return padded, nil
}

// padTensor4DBSHD pads a 4D BSHD tensor [B, S, H, D] along the sequence dimension (axis 1).
func padTensor4DBSHD(tensor *tensors.Tensor, targetSeqLen int) (*tensors.Tensor, error) {
	shape := tensor.Shape()
	B := shape.Dimensions[0]
	S := shape.Dimensions[1]
	H := shape.Dimensions[2]
	D := shape.Dimensions[3]

	if S == targetSeqLen {
		return tensor, nil
	}

	newShape := shapes.Make(shape.DType, B, targetSeqLen, H, D)
	paddedTensor := tensors.FromShape(newShape)

	elemSize := int(shape.ByteSize() / int64(shape.Size()))
	chunkSizeBytes := S * H * D * elemSize
	dstChunkSizeBytes := targetSeqLen * H * D * elemSize

	var copyErr error
	err := tensor.ConstBytes(func(srcBytes []byte) {
		copyErr = paddedTensor.MutableBytes(func(dstBytes []byte) {
			for b := range B {
				srcStart := b * chunkSizeBytes
				dstStart := b * dstChunkSizeBytes
				copy(dstBytes[dstStart:dstStart+chunkSizeBytes], srcBytes[srcStart:srcStart+chunkSizeBytes])
			}
		})
	})
	if err != nil {
		return nil, err
	}
	if copyErr != nil {
		return nil, copyErr
	}
	return paddedTensor, nil
}

// padTensor4D is a helper that performs 4D tensor padding along the sequence dimension (axis 2).
func padTensor4D(tensor *tensors.Tensor, targetSeqLen int) (*tensors.Tensor, error) {
	shape := tensor.Shape()
	B := shape.Dimensions[0]
	H := shape.Dimensions[1]
	S := shape.Dimensions[2]
	D := shape.Dimensions[3]

	if S == targetSeqLen {
		return tensor, nil
	}

	newShape := shapes.Make(shape.DType, B, H, targetSeqLen, D)
	paddedTensor := tensors.FromShape(newShape)

	elemSize := int(shape.ByteSize() / int64(shape.Size()))
	chunkSizeBytes := S * D * elemSize
	dstChunkSizeBytes := targetSeqLen * D * elemSize

	var copyErr error
	err := tensor.ConstBytes(func(srcBytes []byte) {
		copyErr = paddedTensor.MutableBytes(func(dstBytes []byte) {
			for b := 0; b < B; b++ {
				for h := 0; h < H; h++ {
					srcStart := (b*H + h) * chunkSizeBytes
					srcEnd := srcStart + chunkSizeBytes

					dstStart := (b*H + h) * dstChunkSizeBytes
					dstEnd := dstStart + chunkSizeBytes

					copy(dstBytes[dstStart:dstEnd], srcBytes[srcStart:srcEnd])
				}
			}
		})
	})
	if err != nil {
		return nil, err
	}
	if copyErr != nil {
		return nil, copyErr
	}
	return paddedTensor, nil
}

// Update inserts the new key/value nodes (nextK, nextV) into the cache at the specified position.
// It handles transpose if the layout is different (e.g. BSHD vs BHSD) and implements the rolling
// cache mechanism with attention sink preservation (SinkPositions) when sequence length exceeds maxSeqLen.
func (k *KVCache) Update(scope *model.Scope, cache KVCacheNodes, nextK, nextV *Node, position *Node) {
	path := scope.Scope()
	kKey := path + KeySuffix
	vKey := path + ValueSuffix

	prevK, ok1 := cache[kKey]
	prevV, ok2 := cache[vKey]
	if !ok1 || !ok2 {
		panic(fmt.Sprintf("KVCache.Update: cache nodes not found for path %q", path))
	}

	if nextK.DType() != prevK.DType() {
		nextK = ConvertDType(nextK, prevK.DType())
	}
	if nextV.DType() != prevV.DType() {
		nextV = ConvertDType(nextV, prevV.DType())
	}

	g := nextK.Graph()
	lt := k.GetLayerType(path)
	maxSeqLen := k.MaxSeqLenPerLayerType[int(lt)]

	isBSHD := k.Layout == attention.LayoutBSHD
	var updateSeqLen int
	if isBSHD {
		// Cache layout is [B, cacheSeqLen, kvHeads, headDim].
		// If caller passed BHSD [B, kvHeads, updateSeqLen, headDim], convert to BSHD.
		if nextK.Shape().Dimensions[2] != prevK.Shape().Dimensions[2] {
			if prevK.Shape().Dimensions[2] == 1 {
				batchSpec := DimensionSpecFor(nextK, 0)
				seqSpec := DimensionSpecFor(nextK, 2)
				dimSpec := DimensionSpecFor(nextK, 3)
				nextK = DynamicReshape(nextK, batchSpec, seqSpec, StaticDim(1), dimSpec)
				nextV = DynamicReshape(nextV, batchSpec, seqSpec, StaticDim(1), dimSpec)
			} else {
				nextK = TransposeAllDims(nextK, 0, 2, 1, 3)
				nextV = TransposeAllDims(nextV, 0, 2, 1, 3)
			}
		}
		updateSeqLen = nextK.Shape().Dimensions[1]
	} else {
		// Cache layout is [B, kvHeads, cacheSeqLen, headDim].
		// If caller passed BSHD [B, updateSeqLen, kvHeads, headDim], convert to BHSD.
		if nextK.Shape().Dimensions[1] != prevK.Shape().Dimensions[1] {
			if prevK.Shape().Dimensions[1] == 1 {
				batchSpec := DimensionSpecFor(nextK, 0)
				seqSpec := DimensionSpecFor(nextK, 1)
				dimSpec := DimensionSpecFor(nextK, 3)
				nextK = DynamicReshape(nextK, batchSpec, StaticDim(1), seqSpec, dimSpec)
				nextV = DynamicReshape(nextV, batchSpec, StaticDim(1), seqSpec, dimSpec)
			} else {
				nextK = TransposeAllDims(nextK, 0, 2, 1, 3)
				nextV = TransposeAllDims(nextV, 0, 2, 1, 3)
			}
		}
		updateSeqLen = nextK.Shape().Dimensions[2]
	}

	zeroIdx := Const(g, int32(0))
	makeUpdateIndices := func(seqPos *Node) []*Node {
		if isBSHD {
			return []*Node{zeroIdx, seqPos, zeroIdx, zeroIdx}
		}
		return []*Node{zeroIdx, zeroIdx, seqPos, zeroIdx}
	}

	updatedK := prevK
	updatedV := prevV

	// Fast path: bulk contiguous write (standard prefill or prefix-cached suffix prefill) when
	// the update does not wrap around a sink-preserving ring buffer:
	//   - GlobalLayer: contiguous DynamicUpdateSlice at position when updateSeqLen is dynamic or fits.
	//   - LocalLayer (sliding-window ring buffer, SinkPositions == 0):
	//       * Static single-token decode (updateSeqLen == 1) uses the in-place scalar-modulo
	//         DynamicUpdateSlice below (fusable into FusedQKVPrep).
	//       * Static position-0 prefill fitting in cacheSeqLen uses a single in-place DynamicUpdateSlice.
	//       * Any other multi-token or dynamic update (including prompts > cacheSeqLen and suffix
	//         prefills crossing a wrap boundary) computes exact ring-buffer slot assignments in a
	//         single GatherAxis without per-token loops or chunk-boundary constraints.
	cacheSeqLen := prevK.Shape().Dimensions[k.seqAxis()]
	seqAxis := k.seqAxis()
	isLocalRingMulti := lt == attention.LocalLayer && k.SinkPositions == 0 && cacheSeqLen > 0 &&
		(updateSeqLen == shapes.DynamicDim || updateSeqLen > 1)
	if isLocalRingMulti {
		if IsConstZeroInt(position) && updateSeqLen != shapes.DynamicDim && updateSeqLen <= cacheSeqLen {
			idx := makeUpdateIndices(position)
			updatedK = DynamicUpdateSlice(updatedK, nextK, idx)
			updatedV = DynamicUpdateSlice(updatedV, nextV, idx)
		} else {
			updatedK, updatedV = k.updateRingBufferGather(prevK, prevV, nextK, nextV, position, seqAxis, cacheSeqLen)
		}
	} else if (updateSeqLen == shapes.DynamicDim || (updateSeqLen > 1 && updateSeqLen <= maxSeqLen)) &&
		(IsConstZeroInt(position) || k.SinkPositions == 0) {
		writeStart := position
		if !IsConstZeroInt(position) && lt == attention.LocalLayer && cacheSeqLen > 0 {
			writeStart = ModScalar(position, cacheSeqLen)
		}
		idx := makeUpdateIndices(writeStart)
		updatedK = DynamicUpdateSlice(updatedK, nextK, idx)
		updatedV = DynamicUpdateSlice(updatedV, nextV, idx)
	} else {
		if updateSeqLen == shapes.DynamicDim {
			panic("KVCache.Update: dynamic sequence length with non-zero position requires SinkPositions == 0")
		}
		for i := 0; i < updateSeqLen; i++ {
			pVal := position
			if i > 0 {
				pVal = AddScalar(position, i)
			}

			var writeIdx *Node
			if k.SinkPositions > 0 && maxSeqLen > k.SinkPositions {
				rollingSize := maxSeqLen - k.SinkPositions
				wrappedVal := AddScalar(ModScalar(SubScalar(pVal, k.SinkPositions), rollingSize), k.SinkPositions)
				isBelowMax := LessThan(pVal, Const(g, int32(maxSeqLen)))
				writeIdx = Where(isBelowMax, pVal, wrappedVal)
			} else {
				writeIdx = ModScalar(pVal, maxSeqLen)
			}

			var tokenK, tokenV *Node
			if updateSeqLen == 1 {
				tokenK = nextK
				tokenV = nextV
			} else if isBSHD {
				tokenK = Slice(nextK, AxisRange(), AxisElem(i), AxisRange(), AxisRange())
				tokenV = Slice(nextV, AxisRange(), AxisElem(i), AxisRange(), AxisRange())
			} else {
				tokenK = Slice(nextK, AxisRange(), AxisRange(), AxisElem(i), AxisRange())
				tokenV = Slice(nextV, AxisRange(), AxisRange(), AxisElem(i), AxisRange())
			}

			idx := makeUpdateIndices(writeIdx)
			updatedK = DynamicUpdateSlice(updatedK, tokenK, idx)
			updatedV = DynamicUpdateSlice(updatedV, tokenV, idx)
		}
	}

	cache[kKey] = updatedK
	cache[vKey] = updatedV
}

// updateRingBufferGather updates a sink-free ring-buffer KV cache (capacity C = cacheSeqLen)
// for any multi-token or dynamic-length update starting at position >= 0 using a single GatherAxis.
//
// For each cache slot j in [0, C), the latest token position congruent to j (mod C) within
// [0, position+S-1] is:
//
//	lastPos = position + S - 1
//	lastIdx = lastPos % C
//	dist    = (lastIdx - j + C) % C   // guaranteed in [0, C-1]
//	tokPos  = lastPos - dist
//
// If tokPos >= position, slot j receives next[tokPos - position]; otherwise slot j retains prev[j].
// When position is constant 0, prev is empty (unused for slots j >= S), so we gather directly from next.
func (k *KVCache) updateRingBufferGather(prevK, prevV, nextK, nextV, position *Node, seqAxis, cacheSeqLen int) (*Node, *Node) {
	g := nextK.Graph()
	slots := Iota(g, shapes.Make(dtypes.Int32, cacheSeqLen), 0) // [C]
	posI32 := ConvertDType(position, dtypes.Int32)
	seqLenI32 := ConvertDType(DimensionSize(nextK, seqAxis), dtypes.Int32)
	lastPos := SubScalar(Add(posI32, seqLenI32), 1) // >= 0
	lastIdx := ModScalar(lastPos, cacheSeqLen)      // [0, C-1]

	lastPosBC := BroadcastToShape(lastPos, slots.Shape())
	lastIdxBC := BroadcastToShape(lastIdx, slots.Shape())
	dist := ModScalar(AddScalar(Sub(lastIdxBC, slots), cacheSeqLen), cacheSeqLen) // [0, C-1]
	tokPos := Sub(lastPosBC, dist)

	if IsConstZeroInt(position) {
		clamped := MaxScalar(tokPos, 0)
		return GatherAxis(nextK, clamped, seqAxis), GatherAxis(nextV, clamped, seqAxis)
	}

	posBC := BroadcastToShape(posI32, slots.Shape())
	fromNew := GreaterOrEqual(tokPos, posBC)
	newIdx := AddScalar(Sub(tokPos, posBC), cacheSeqLen)
	gatherIdx := Where(fromNew, newIdx, slots)
	concatK := Concatenate([]*Node{prevK, nextK}, seqAxis)
	concatV := Concatenate([]*Node{prevV, nextV}, seqAxis)
	return GatherAxis(concatK, gatherIdx, seqAxis), GatherAxis(concatV, gatherIdx, seqAxis)
}

// ConvertToCacheLayout converts a 4D key/value tensor (in either BSHD or BHSD layout) to match
// the cache's dtype and layout for the given scope path.
func (k *KVCache) ConvertToCacheLayout(scope *model.Scope, cache KVCacheNodes, nextK, nextV *Node) (*Node, *Node) {
	path := scope.Scope()
	prevK := cache[path+KeySuffix]
	if nextK.DType() != prevK.DType() {
		nextK = ConvertDType(nextK, prevK.DType())
	}
	if nextV.DType() != prevK.DType() {
		nextV = ConvertDType(nextV, prevK.DType())
	}
	if k.Layout == attention.LayoutBSHD {
		if nextK.Shape().Dimensions[2] != prevK.Shape().Dimensions[2] {
			if prevK.Shape().Dimensions[2] == 1 {
				batchSpec := DimensionSpecFor(nextK, 0)
				seqSpec := DimensionSpecFor(nextK, 2)
				dimSpec := DimensionSpecFor(nextK, 3)
				nextK = DynamicReshape(nextK, batchSpec, seqSpec, StaticDim(1), dimSpec)
				nextV = DynamicReshape(nextV, batchSpec, seqSpec, StaticDim(1), dimSpec)
			} else {
				nextK = TransposeAllDims(nextK, 0, 2, 1, 3)
				nextV = TransposeAllDims(nextV, 0, 2, 1, 3)
			}
		}
	} else {
		if nextK.Shape().Dimensions[1] != prevK.Shape().Dimensions[1] {
			if prevK.Shape().Dimensions[1] == 1 {
				batchSpec := DimensionSpecFor(nextK, 0)
				seqSpec := DimensionSpecFor(nextK, 1)
				dimSpec := DimensionSpecFor(nextK, 3)
				nextK = DynamicReshape(nextK, batchSpec, StaticDim(1), seqSpec, dimSpec)
				nextV = DynamicReshape(nextV, batchSpec, StaticDim(1), seqSpec, dimSpec)
			} else {
				nextK = TransposeAllDims(nextK, 0, 2, 1, 3)
				nextV = TransposeAllDims(nextV, 0, 2, 1, 3)
			}
		}
	}
	return nextK, nextV
}

// BuildConcatAttentionMask builds the exact boolean attention mask of shape [B, qSeqLen, cacheSeqLen+qSeqLen]
// for attending queries at [position .. position+qSeqLen-1] against the concatenation of the
// pre-update cache [prevK] (length cacheSeqLen, holding tokens prior to position) and [nextK] (length qSeqLen).
// This avoids ring-buffer overwrites corrupting earlier queries in multi-token updates.
func (k *KVCache) BuildConcatAttentionMask(prevKey *Node, query *Node, position *Node, useCausalMask bool, slidingWindow int) *Node {
	g := query.Graph()
	seqAxis := k.seqAxis()
	cacheSeqLen := prevKey.Shape().Dimensions[seqAxis]

	batchSpec := DimensionSpecFor(prevKey, 0)
	qSeqSpec := DimensionSpecFor(query, 1)

	posI32 := ConvertDType(position, dtypes.Int32)
	linearSlots := Iota(g, shapes.Make(dtypes.Int32, cacheSeqLen), 0) // [C]

	// Pre-update cache holds tokens [0, min(position, C)) before wrapping, or the most recent C tokens ending at position-1.
	prevValid := LessThan(linearSlots, MinScalar(posI32, cacheSeqLen))
	prevIsWrapped := GreaterThan(posI32, Const(g, int32(cacheSeqLen)))

	var prevWrappedAbs *Node
	if k.SinkPositions > 0 && cacheSeqLen > k.SinkPositions {
		rollingSize := cacheSeqLen - k.SinkPositions
		lastPos := MaxScalar(SubScalar(posI32, 1), k.SinkPositions)
		lastWriteIdx := AddScalar(ModScalar(SubScalar(lastPos, k.SinkPositions), rollingSize), k.SinkPositions)
		isSink := LessThan(linearSlots, Const(g, int32(k.SinkPositions)))
		lastIdxBC := BroadcastToShape(lastWriteIdx, linearSlots.Shape())
		lastPosBC := BroadcastToShape(lastPos, linearSlots.Shape())
		dist := ModScalar(AddScalar(Sub(lastIdxBC, linearSlots), rollingSize), rollingSize)
		rollingAbs := Sub(lastPosBC, dist)
		prevWrappedAbs = Where(isSink, linearSlots, rollingAbs)
	} else {
		lastPos := MaxScalar(SubScalar(posI32, 1), 0)
		lastWriteIdx := ModScalar(lastPos, cacheSeqLen)
		lastIdxBC := BroadcastToShape(lastWriteIdx, linearSlots.Shape())
		lastPosBC := BroadcastToShape(lastPos, linearSlots.Shape())
		dist := ModScalar(AddScalar(Sub(lastIdxBC, linearSlots), cacheSeqLen), cacheSeqLen)
		prevWrappedAbs = Sub(lastPosBC, dist)
	}
	prevAbs := Where(prevIsWrapped, prevWrappedAbs, linearSlots)

	nextValid := DynamicBroadcastInDim(Const(g, true), nil, qSeqSpec)
	nextAbs := Add(DynamicIota(g, dtypes.Int32, 0, qSeqSpec), posI32)

	allValid := Concatenate([]*Node{prevValid, nextValid}, 0) // [C + S]
	allAbsK := Concatenate([]*Node{prevAbs, nextAbs}, 0)     // [C + S]
	concatSpec := DimensionSpecFor(allValid, 0)

	absQ := ExpandDims(nextAbs, -1)   // [S, 1]
	absK := ExpandDims(allAbsK, 0)    // [1, C + S]
	mask2D := DynamicBroadcastInDim(allValid, []int{1}, qSeqSpec, concatSpec)

	if useCausalMask {
		mask2D = LogicalAnd(mask2D, GreaterOrEqual(absQ, absK))
	}
	if slidingWindow > 0 {
		var withinWindow *Node
		if useCausalMask {
			withinWindow = LessThan(Sub(absQ, absK), Const(g, int32(slidingWindow)))
		} else {
			withinWindow = LessThan(Abs(Sub(absQ, absK)), Const(g, int32(slidingWindow)))
		}
		if k.SinkPositions > 0 {
			withinWindow = LogicalOr(LessThan(absK, Const(g, int32(k.SinkPositions))), withinWindow)
		}
		mask2D = LogicalAnd(mask2D, withinWindow)
	}

	return DynamicBroadcastInDim(mask2D, []int{1, 2}, batchSpec, qSeqSpec, concatSpec)
}

// Get retrieves the key and value nodes for the specified scope path from the cache map.
func (k *KVCache) Get(cache KVCacheNodes, path string) (key, value *Node) {
	return cache[path+KeySuffix], cache[path+ValueSuffix]
}

// GetLinearState retrieves the causal conv1d and recurrent state nodes for a linear attention layer.
func (k *KVCache) GetLinearState(cache KVCacheNodes, path string) (convState, recurrentState *Node) {
	return cache[path+ConvStateSuffix], cache[path+RecurrentStateSuffix]
}

// SetLinearState stores the updated causal conv1d and recurrent state nodes for a linear attention layer.
func (k *KVCache) SetLinearState(cache KVCacheNodes, path string, convState, recurrentState *Node) {
	cache[path+ConvStateSuffix] = convState
	cache[path+RecurrentStateSuffix] = recurrentState
}

// BuildAttentionMask constructs the attention mask for the query at the current sequence position.
// It properly handles causal masking, sliding windows, and rolling cache/attention sinks, returning
// a boolean mask of shape [batchSize, qSeqLen, cacheSeqLen] where true means attend, false means ignore.
func (k *KVCache) BuildAttentionMask(scope *model.Scope, cache KVCacheNodes, query *Node, position *Node, useCausalMask bool, slidingWindow int) *Node {
	path := scope.Scope()
	keyCache := cache[path+KeySuffix]

	g := query.Graph()
	shape := keyCache.Shape()
	seqAxis := k.seqAxis()
	cacheSeqLen := shape.Dimensions[seqAxis]

	batchSpec := DimensionSpecFor(keyCache, 0)
	qSeqSpec := DimensionSpecFor(query, 1)
	cacheSeqSpec := DimensionSpecFor(keyCache, seqAxis)

	qSeqLenNode := ConvertDType(DimensionSize(query, 1), position.DType())
	currentSeqLen := Add(position, qSeqLenNode)
	effectivePosition := MinScalar(currentSeqLen, cacheSeqLen)

	linearPositions := Iota(g, shapes.Make(dtypes.Int32, cacheSeqLen), 0)
	validMask := LessThan(linearPositions, effectivePosition)

	validMask3D := DynamicBroadcastInDim(validMask, []int{2}, batchSpec, qSeqSpec, cacheSeqSpec)

	var mask *Node = validMask3D

	if useCausalMask {
		isWrapped := GreaterThan(currentSeqLen, Const(g, int32(cacheSeqLen)))

		var wrappedPositions *Node
		if k.SinkPositions > 0 && cacheSeqLen > k.SinkPositions {
			rollingSize := cacheSeqLen - k.SinkPositions
			lastWriteIdx := AddScalar(ModScalar(SubScalar(SubScalar(currentSeqLen, 1), k.SinkPositions), rollingSize), k.SinkPositions)

			isSink := LessThan(linearPositions, Const(g, int32(k.SinkPositions)))

			lastWriteIdxExpanded := BroadcastToShape(lastWriteIdx, linearPositions.Shape())
			currentSeqLenExpanded := BroadcastToShape(currentSeqLen, linearPositions.Shape())

			diff := Sub(lastWriteIdxExpanded, linearPositions)
			valIfBelow := Sub(SubScalar(currentSeqLenExpanded, 1), diff)
			valIfAbove := Sub(SubScalar(currentSeqLenExpanded, 1), AddScalar(diff, rollingSize))

			isBelowOrEqual := LessOrEqual(linearPositions, lastWriteIdxExpanded)
			rollingPositions := Where(isBelowOrEqual, valIfBelow, valIfAbove)

			wrappedPositions = Where(isSink, linearPositions, rollingPositions)
		} else {
			lastWriteIdx := ModScalar(SubScalar(currentSeqLen, 1), cacheSeqLen)
			lastWriteIdxExpanded := BroadcastToShape(lastWriteIdx, linearPositions.Shape())
			currentSeqLenExpanded := BroadcastToShape(currentSeqLen, linearPositions.Shape())

			diff := Sub(lastWriteIdxExpanded, linearPositions)
			valIfBelow := Sub(SubScalar(currentSeqLenExpanded, 1), diff)
			valIfAbove := Sub(SubScalar(currentSeqLenExpanded, 1), AddScalar(diff, cacheSeqLen))

			isBelowOrEqual := LessOrEqual(linearPositions, lastWriteIdxExpanded)
			wrappedPositions = Where(isBelowOrEqual, valIfBelow, valIfAbove)
		}

		absPositions := Where(isWrapped, wrappedPositions, linearPositions)

		queryPositions := DynamicIota(g, dtypes.Int32, 0, qSeqSpec)
		queryPositions = Add(queryPositions, ConvertDType(position, dtypes.Int32))

		absQ := ExpandDims(queryPositions, -1)
		absK := ExpandDims(absPositions, 0)

		causalCheck := GreaterOrEqual(absQ, absK)
		causalCheck3D := DynamicBroadcastInDim(causalCheck, []int{1, 2}, batchSpec, qSeqSpec, cacheSeqSpec)

		mask = LogicalAnd(mask, causalCheck3D)

		if slidingWindow > 0 {
			isSink := LessThan(absK, Const(g, int32(k.SinkPositions)))
			dist := Sub(absQ, absK)
			withinWindow := LessThan(dist, Const(g, int32(slidingWindow)))
			slidingCheck := LogicalOr(isSink, withinWindow)

			slidingCheck3D := DynamicBroadcastInDim(slidingCheck, []int{1, 2}, batchSpec, qSeqSpec, cacheSeqSpec)

			mask = LogicalAnd(mask, slidingCheck3D)
		}
	}

	return mask
}

// IsConstZeroInt returns true if n is a scalar integer constant equal to 0.
func IsConstZeroInt(n *Node) bool {
	if n == nil || n.Type() != NodeTypeConstant || n.Rank() != 0 {
		return false
	}
	t := n.ConstantValue()
	if t == nil {
		return false
	}
	switch v := t.Value().(type) {
	case int32:
		return v == 0
	case int64:
		return v == 0
	case int:
		return v == 0
	default:
		return false
	}
}

// HasLinearLayers reports whether any configured cache scope uses a fixed-size linear-attention
// recurrent state (such as Gated DeltaNet).
func (k *KVCache) HasLinearLayers() bool {
	for _, scope := range k.OrderedScopes {
		if k.GetLayerType(scope) == attention.LinearLayer {
			return true
		}
	}
	return false
}

// IsSliceable reports whether a KV cache snapshot taken at seqLen tokens can be losslessly
// truncated (sliced) back to any shorter prefix 0 < prefixLen <= seqLen.
//
// It returns false if any layer is a LinearLayer (recurrent state cannot be reversed) or if
// any LocalLayer sliding-window ring buffer has wrapped (seqLen > maxSeqLen).
func (k *KVCache) IsSliceable(seqLen int) bool {
	for _, scope := range k.OrderedScopes {
		lt := k.GetLayerType(scope)
		if lt == attention.LinearLayer {
			return false
		}
		if lt == attention.LocalLayer {
			maxLen := 4096
			if int(lt) < len(k.MaxSeqLenPerLayerType) {
				maxLen = k.MaxSeqLenPerLayerType[int(lt)]
			}
			if seqLen > maxLen {
				return false
			}
		}
	}
	return true
}

// LocalCacheCap returns the minimum cache sequence capacity among all LocalLayer scopes
// for the given target sequence length, or 0 if there are no LocalLayer scopes.
func (k *KVCache) LocalCacheCap(targetSeqLen int) int {
	minCap := 0
	for _, scope := range k.OrderedScopes {
		if k.GetLayerType(scope) != attention.LocalLayer {
			continue
		}
		capLen := k.CacheSeqLen(attention.LocalLayer, targetSeqLen)
		if minCap == 0 || capLen < minCap {
			minCap = capLen
		}
	}
	return minCap
}

// ByteSize returns the sum of tensor byte sizes in kv.
func (k *KVCache) ByteSize(kv KVCacheTensors) int64 {
	var total int64
	for _, t := range kv {
		if t != nil {
			total += t.Shape().ByteSize()
		}
	}
	return total
}

// CloneTensors deep-copies all tensors in kv into fresh host-backed tensors.
// Useful when retaining a snapshot outside a graph execution that donates its cache inputs.
func (k *KVCache) CloneTensors(kv KVCacheTensors) (KVCacheTensors, error) {
	cloned := make(KVCacheTensors, len(kv))
	for key, src := range kv {
		if src == nil {
			continue
		}
		dst, err := cloneHostTensor(src)
		if err != nil {
			finalizeKVTensors(cloned)
			return nil, errors.Wrapf(err, "failed cloning KV cache tensor %q", key)
		}
		cloned[key] = dst
	}
	return cloned, nil
}

// CompactTensors creates a host-backed snapshot of kv containing only the active tokens
// up to activeSeqLen.
//
// For attention layers that have not wrapped (activeSeqLen < tensor seqLen), only the
// [0, activeSeqLen) slice along the sequence axis is copied, avoiding storing unused padding.
// For wrapped LocalLayers (activeSeqLen >= tensor seqLen) and LinearLayers, the full tensor
// is cloned verbatim. Restoring a compacted cache for inference simply requires calling
// PadTensors(kv, targetSeqLen).
func (k *KVCache) CompactTensors(kv KVCacheTensors, activeSeqLen int) (KVCacheTensors, error) {
	if activeSeqLen <= 0 {
		return nil, errors.Errorf("CompactTensors: activeSeqLen must be > 0, got %d", activeSeqLen)
	}
	seqAxis := k.seqAxis()
	out := make(KVCacheTensors, len(kv))
	for _, scope := range k.OrderedScopes {
		lt := k.GetLayerType(scope)
		s1, s2 := k.suffixesForScope(scope)
		for _, suffix := range [2]string{s1, s2} {
			key := scope + suffix
			src, ok := kv[key]
			if !ok || src == nil {
				continue
			}
			var (
				dst *tensors.Tensor
				err error
			)
			if lt == attention.LinearLayer || src.Rank() != 4 || activeSeqLen >= src.Shape().Dimensions[seqAxis] {
				dst, err = cloneHostTensor(src)
			} else if k.Layout == attention.LayoutBSHD {
				dst, err = sliceTensor4DBSHD(src, activeSeqLen)
			} else {
				dst, err = sliceTensor4DBHSD(src, activeSeqLen)
			}
			if err != nil {
				finalizeKVTensors(out)
				return nil, errors.Wrapf(err, "failed compacting KV cache tensor %q", key)
			}
			out[key] = dst
		}
	}
	return out, nil
}

// SliceTensors truncates a KV cache snapshot taken at currentSeqLen down to prefixLen tokens
// (0 < prefixLen <= currentSeqLen), returning fresh host-backed tensors.
//
// If prefixLen == currentSeqLen, this behaves identically to CompactTensors(kv, currentSeqLen).
// If prefixLen < currentSeqLen, the cache must be sliceable (IsSliceable(currentSeqLen) == true),
// meaning no LinearLayers and no wrapped LocalLayers.
func (k *KVCache) SliceTensors(kv KVCacheTensors, currentSeqLen, prefixLen int) (KVCacheTensors, error) {
	if prefixLen <= 0 || prefixLen > currentSeqLen {
		return nil, errors.Errorf("SliceTensors: prefixLen=%d out of range (0, %d]", prefixLen, currentSeqLen)
	}
	if prefixLen == currentSeqLen {
		return k.CompactTensors(kv, currentSeqLen)
	}
	if !k.IsSliceable(currentSeqLen) {
		return nil, errors.Errorf("SliceTensors: cache at length %d is not sliceable (has linear layers or wrapped sliding window)", currentSeqLen)
	}
	return k.CompactTensors(kv, prefixLen)
}

func finalizeKVTensors(kv KVCacheTensors) {
	for _, t := range kv {
		if t != nil {
			t.FinalizeAll()
		}
	}
}

func cloneHostTensor(src *tensors.Tensor) (*tensors.Tensor, error) {
	dst := tensors.FromShape(src.Shape())
	var copyErr error
	err := src.ConstBytes(func(srcBytes []byte) {
		copyErr = dst.MutableBytes(func(dstBytes []byte) {
			copy(dstBytes, srcBytes)
		})
	})
	if err != nil {
		dst.FinalizeAll()
		return nil, err
	}
	if copyErr != nil {
		dst.FinalizeAll()
		return nil, copyErr
	}
	return dst, nil
}

func sliceTensor4DBSHD(src *tensors.Tensor, targetSeqLen int) (*tensors.Tensor, error) {
	shape := src.Shape()
	B, S, H, D := shape.Dimensions[0], shape.Dimensions[1], shape.Dimensions[2], shape.Dimensions[3]
	if targetSeqLen >= S {
		return cloneHostTensor(src)
	}
	newShape := shapes.Make(shape.DType, B, targetSeqLen, H, D)
	dst := tensors.FromShape(newShape)
	elemSize := int(shape.ByteSize() / int64(shape.Size()))
	srcStride := S * H * D * elemSize
	dstStride := targetSeqLen * H * D * elemSize
	var copyErr error
	err := src.ConstBytes(func(srcBytes []byte) {
		copyErr = dst.MutableBytes(func(dstBytes []byte) {
			for b := range B {
				copy(dstBytes[b*dstStride:(b+1)*dstStride], srcBytes[b*srcStride:b*srcStride+dstStride])
			}
		})
	})
	if err != nil {
		dst.FinalizeAll()
		return nil, err
	}
	if copyErr != nil {
		dst.FinalizeAll()
		return nil, copyErr
	}
	return dst, nil
}

func sliceTensor4DBHSD(src *tensors.Tensor, targetSeqLen int) (*tensors.Tensor, error) {
	shape := src.Shape()
	B, H, S, D := shape.Dimensions[0], shape.Dimensions[1], shape.Dimensions[2], shape.Dimensions[3]
	if targetSeqLen >= S {
		return cloneHostTensor(src)
	}
	newShape := shapes.Make(shape.DType, B, H, targetSeqLen, D)
	dst := tensors.FromShape(newShape)
	elemSize := int(shape.ByteSize() / int64(shape.Size()))
	srcStride := S * D * elemSize
	dstStride := targetSeqLen * D * elemSize
	var copyErr error
	err := src.ConstBytes(func(srcBytes []byte) {
		copyErr = dst.MutableBytes(func(dstBytes []byte) {
			for b := range B {
				for h := range H {
					bh := b*H + h
					copy(dstBytes[bh*dstStride:(bh+1)*dstStride], srcBytes[bh*srcStride:bh*srcStride+dstStride])
				}
			}
		})
	})
	if err != nil {
		dst.FinalizeAll()
		return nil, err
	}
	if copyErr != nil {
		dst.FinalizeAll()
		return nil, copyErr
	}
	return dst, nil
}

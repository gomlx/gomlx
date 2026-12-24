// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package kvcache

import (
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/pkg/errors"
)

type onDeviceExecKey struct {
	globalResize bool
	localResize  bool
}

// OnDeviceOps executes KV-cache compacting (slicing), cloning, and padding entirely
// on-device via small compiled GoMLX graphs, avoiding GPU↔host memory transfers.
//
// All methods return freshly allocated, unaliased on-device tensors that can be safely
// donated into subsequent inference executions without mutating or freeing the source
// cached tensors.
//
// Requires a backend with dynamic shape support (such as "cuda", "mlx:dynamic", or "go").
// Callers on static-shape backends (such as XLA) receive nil from [NewOnDeviceOps] and
// should fall back to host methods ([KVCache.CompactTensors], [KVCache.SliceTensors],
// [KVCache.PadTensors]).
type OnDeviceOps struct {
	mu      sync.Mutex
	backend compute.Backend
	kvCfg   *KVCache
	execs   map[onDeviceExecKey]*Exec
}

// NewOnDeviceOps creates an on-device KV-cache operator bound to backend and kvCfg.
// Returns nil if backend or kvCfg is nil, or if backend does not support dynamic shapes.
func NewOnDeviceOps(backend compute.Backend, kvCfg *KVCache) *OnDeviceOps {
	if backend == nil || kvCfg == nil || !backend.Capabilities().HasDynamicShapes() {
		return nil
	}
	return &OnDeviceOps{
		backend: backend,
		kvCfg:   kvCfg,
		execs:   make(map[onDeviceExecKey]*Exec),
	}
}

// Finalize releases all compiled graph executables held by OnDeviceOps.
func (o *OnDeviceOps) Finalize() {
	if o == nil {
		return
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	for k, ex := range o.execs {
		if ex != nil {
			ex.Finalize()
		}
		delete(o.execs, k)
	}
}

// Clone creates an unaliased on-device copy of all tensors in kv.
func (o *OnDeviceOps) Clone(kv KVCacheTensors) (KVCacheTensors, error) {
	return o.runResize(kv, 0, 0)
}

// Compact trims unused trailing sequence padding from attention layers down to activeSeqLen
// on-device, returning freshly allocated unaliased on-device tensors.
// LinearLayer states and attention layers with current seqLen <= activeSeqLen are cloned verbatim.
func (o *OnDeviceOps) Compact(kv KVCacheTensors, activeSeqLen int) (KVCacheTensors, error) {
	if activeSeqLen <= 0 {
		return nil, errors.Errorf("OnDeviceOps.Compact: activeSeqLen must be > 0, got %d", activeSeqLen)
	}
	globalSrc, localSrc, err := o.inspectSeqLens(kv)
	if err != nil {
		return nil, err
	}
	var globalPadEnd, localPadEnd int64
	if globalSrc > 0 && activeSeqLen < globalSrc {
		globalPadEnd = int64(activeSeqLen - globalSrc)
	}
	if localSrc > 0 && activeSeqLen < localSrc {
		localPadEnd = int64(activeSeqLen - localSrc)
	}
	return o.runResize(kv, globalPadEnd, localPadEnd)
}

// Slice truncates an on-device KV-cache snapshot taken at currentSeqLen down to prefixLen
// tokens (0 < prefixLen <= currentSeqLen), returning freshly allocated unaliased on-device tensors.
func (o *OnDeviceOps) Slice(kv KVCacheTensors, currentSeqLen, prefixLen int) (KVCacheTensors, error) {
	if prefixLen <= 0 || prefixLen > currentSeqLen {
		return nil, errors.Errorf("OnDeviceOps.Slice: prefixLen=%d out of range (0, %d]", prefixLen, currentSeqLen)
	}
	if prefixLen < currentSeqLen && !o.kvCfg.IsSliceable(currentSeqLen) {
		return nil, errors.Errorf("OnDeviceOps.Slice: cache at length %d is not sliceable", currentSeqLen)
	}
	return o.Compact(kv, prefixLen)
}

// PrepareForInference produces an unaliased on-device working copy of kv whose sequence
// lengths are at least CacheSeqLen(layerType, targetSeqLen) (padding with zeros on-device
// where needed, and cloning unchanged tensors on-device so the source cache stays immutable).
func (o *OnDeviceOps) PrepareForInference(kv KVCacheTensors, targetSeqLen int) (KVCacheTensors, error) {
	if targetSeqLen <= 0 {
		return nil, errors.Errorf("OnDeviceOps.PrepareForInference: targetSeqLen must be > 0, got %d", targetSeqLen)
	}
	globalSrc, localSrc, err := o.inspectSeqLens(kv)
	if err != nil {
		return nil, err
	}
	var globalPadEnd, localPadEnd int64
	if globalSrc > 0 {
		target := o.kvCfg.CacheSeqLen(attention.GlobalLayer, targetSeqLen)
		if globalSrc < target {
			globalPadEnd = int64(target - globalSrc)
		}
	}
	if localSrc > 0 {
		target := o.kvCfg.CacheSeqLen(attention.LocalLayer, targetSeqLen)
		if localSrc < target {
			localPadEnd = int64(target - localSrc)
		}
	}
	return o.runResize(kv, globalPadEnd, localPadEnd)
}

// SliceAndPadForInference slices an on-device snapshot at currentSeqLen to prefixLen
// and pads it to targetSeqLen in a single on-device graph call (or clones/pads directly
// when prefixLen <= srcLen <= targetLen, since attention masks exclude positions >= prefixLen).
func (o *OnDeviceOps) SliceAndPadForInference(kv KVCacheTensors, currentSeqLen, prefixLen, targetSeqLen int) (KVCacheTensors, error) {
	if prefixLen <= 0 || prefixLen > currentSeqLen {
		return nil, errors.Errorf("OnDeviceOps.SliceAndPadForInference: prefixLen=%d out of range (0, %d]", prefixLen, currentSeqLen)
	}
	if prefixLen < currentSeqLen && !o.kvCfg.IsSliceable(currentSeqLen) {
		return nil, errors.Errorf("OnDeviceOps.SliceAndPadForInference: cache at length %d is not sliceable", currentSeqLen)
	}
	if targetSeqLen < prefixLen {
		targetSeqLen = prefixLen
	}
	// Because KVCache.BuildAttentionMask strictly masks positions >= position + qSeqLen
	// and KVCache.Update overwrites from position via DynamicUpdateSlice, trailing slots
	// >= prefixLen never affect attention output. We therefore only need a single on-device
	// resize/clone to targetSeqLen.
	return o.PrepareForInference(kv, targetSeqLen)
}

func (o *OnDeviceOps) inspectSeqLens(kv KVCacheTensors) (globalSeqLen, localSeqLen int, err error) {
	seqAxis := o.kvCfg.seqAxis()
	for _, scope := range o.kvCfg.OrderedScopes {
		lt := o.kvCfg.GetLayerType(scope)
		if lt == attention.LinearLayer {
			continue
		}
		kKey := scope + KeySuffix
		t, ok := kv[kKey]
		if !ok || t == nil {
			return 0, 0, errors.Errorf("missing KV cache tensor %q", kKey)
		}
		if t.Rank() != 4 {
			return 0, 0, errors.Errorf("KV cache tensor %q has rank %d, expected 4", kKey, t.Rank())
		}
		s := t.Shape().Dimensions[seqAxis]
		switch lt {
		case attention.GlobalLayer:
			if globalSeqLen == 0 {
				globalSeqLen = s
			} else if globalSeqLen != s {
				return 0, 0, errors.Errorf("inconsistent GlobalLayer seqLen: %d vs %d", globalSeqLen, s)
			}
		case attention.LocalLayer:
			if localSeqLen == 0 {
				localSeqLen = s
			} else if localSeqLen != s {
				return 0, 0, errors.Errorf("inconsistent LocalLayer seqLen: %d vs %d", localSeqLen, s)
			}
		}
	}
	return globalSeqLen, localSeqLen, nil
}

func (o *OnDeviceOps) runResize(kv KVCacheTensors, globalPadEnd, localPadEnd int64) (KVCacheTensors, error) {
	if o == nil {
		return nil, errors.New("OnDeviceOps is nil")
	}
	serialized, err := o.kvCfg.SerializeTensors(kv)
	if err != nil {
		return nil, err
	}
	if len(serialized) == 0 {
		return make(KVCacheTensors), nil
	}

	key := onDeviceExecKey{
		globalResize: globalPadEnd != 0,
		localResize:  localPadEnd != 0,
	}

	o.mu.Lock()
	exec, err := o.getExecLocked(key)
	o.mu.Unlock()
	if err != nil {
		return nil, err
	}

	numTensors := len(serialized)
	extra := 1
	if key.globalResize {
		extra++
	}
	if key.localResize {
		extra++
	}
	inputs := make([]any, 0, numTensors+extra)
	for _, t := range serialized {
		inputs = append(inputs, t)
	}
	zeroT := tensors.FromValue(float32(0))
	defer zeroT.FinalizeAll()
	inputs = append(inputs, zeroT)

	var gPadT, lPadT *tensors.Tensor
	if key.globalResize {
		gPadT = tensors.FromValue(globalPadEnd)
		defer gPadT.FinalizeAll()
		inputs = append(inputs, gPadT)
	}
	if key.localResize {
		lPadT = tensors.FromValue(localPadEnd)
		defer lPadT.FinalizeAll()
		inputs = append(inputs, lPadT)
	}

	outs, err := exec.Call(inputs...)
	if err != nil {
		return nil, errors.Wrapf(err, "OnDeviceOps resize (globalPad=%d, localPad=%d) failed", globalPadEnd, localPadEnd)
	}
	return o.kvCfg.DeserializeTensors(outs), nil
}

func (o *OnDeviceOps) getExecLocked(key onDeviceExecKey) (*Exec, error) {
	if ex, ok := o.execs[key]; ok {
		return ex, nil
	}

	kvCfg := o.kvCfg
	seqAxis := kvCfg.seqAxis()
	numScopes := len(kvCfg.OrderedScopes)
	numTensors := 2 * numScopes

	layerTypes := make([]attention.LayerType, numScopes)
	for i, scope := range kvCfg.OrderedScopes {
		layerTypes[i] = kvCfg.GetLayerType(scope)
	}

	exec, err := NewExec(o.backend, func(inputs []*Node) []*Node {
		zeroParam := inputs[numTensors]
		idx := numTensors + 1
		var globalPadNode, localPadNode *Node
		if key.globalResize {
			globalPadNode = inputs[idx]
			idx++
		}
		if key.localResize {
			localPadNode = inputs[idx]
		}

		zeroByDType := make(map[dtypes.DType]*Node, 4)
		getZero := func(dt dtypes.DType) *Node {
			if z, ok := zeroByDType[dt]; ok {
				return z
			}
			z := zeroParam
			if dt != zeroParam.DType() {
				z = ConvertDType(zeroParam, dt)
			}
			zeroByDType[dt] = z
			return z
		}

		outs := make([]*Node, numTensors)
		for sIdx, lt := range layerTypes {
			for j := range 2 {
				ti := 2*sIdx + j
				in := inputs[ti]
				z := getZero(in.DType())
				switch {
				case lt == attention.GlobalLayer && key.globalResize:
					cfg := make([]DynamicPadAxisSpec, 4)
					cfg[seqAxis] = DynamicPadAxisSpec{
						EndNode:        globalPadNode,
						TargetAxisName: "g_out",
					}
					outs[ti] = DynamicPad(in, z, cfg...)
				case lt == attention.LocalLayer && key.localResize:
					cfg := make([]DynamicPadAxisSpec, 4)
					cfg[seqAxis] = DynamicPadAxisSpec{
						EndNode:        localPadNode,
						TargetAxisName: "l_out",
					}
					outs[ti] = DynamicPad(in, z, cfg...)
				default:
					// Runtime Add with scalar 0 guarantees a fresh, unaliased on-device buffer.
					outs[ti] = Add(in, z)
				}
			}
		}
		return outs
	})
	if err != nil {
		return nil, errors.Wrap(err, "OnDeviceOps: failed creating graph.Exec")
	}

	// Mark sequence axes dynamic so one compiled graph handles any (srcSeq, dstSeq).
	extra := 1
	if key.globalResize {
		extra++
	}
	if key.localResize {
		extra++
	}
	dynAxes := make([][]string, numTensors+extra)
	for sIdx, lt := range layerTypes {
		var axes []string
		switch lt {
		case attention.GlobalLayer:
			axes = make([]string, 4)
			axes[seqAxis] = "g_seq"
		case attention.LocalLayer:
			axes = make([]string, 4)
			axes[seqAxis] = "l_seq"
		}
		dynAxes[2*sIdx] = axes
		dynAxes[2*sIdx+1] = axes
	}
	exec.WithDynamicAxes(dynAxes...)

	o.execs[key] = exec
	return exec, nil
}

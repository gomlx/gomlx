// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package kvcache

import (
	"testing"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/stretchr/testify/require"
)

func TestOnDeviceOps(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	require.NoError(t, err)
	defer backend.Finalize()

	for _, layout := range []attention.AxesLayout{attention.LayoutBSHD, attention.LayoutBHSD} {
		t.Run(layout.String(), func(t *testing.T) {
			cfg := NewKVCache().
				WithLayout(layout).
				WithSinkPositions(0).
				WithMaxSeqLenPerLayerType([]int{128, 32}).
				WithMinSeqLenPerLayerType([]int{8, 8}).
				WithOrderedScopes([]string{"/layer_0/attn", "/layer_1/attn"}).
				WithLayerTypes(map[string]attention.LayerType{
					"/layer_0/attn": attention.GlobalLayer,
					"/layer_1/attn": attention.LocalLayer,
				})

			ops := NewOnDeviceOps(backend, cfg)
			require.NotNil(t, ops)
			defer ops.Finalize()

			// Allocate initial KV tensors at seqLen=32 (both global and local = 32).
			kv := cfg.InitializeTensors(1, 2, 4, dtypes.Float32, 32)
			defer finalizeKVTensors(kv)

			fillTensor := func(ten *tensors.Tensor) {
				require.NoError(t, ten.MutableFlatData(func(flatAny any) {
					flat := flatAny.([]float32)
					for i := range flat {
						flat[i] = float32(i + 1)
					}
				}))
			}
			fillTensor(kv["/layer_0/attn"+KeySuffix])
			fillTensor(kv["/layer_0/attn"+ValueSuffix])
			fillTensor(kv["/layer_1/attn"+KeySuffix])
			fillTensor(kv["/layer_1/attn"+ValueSuffix])

			// Move to device via Clone first so all inputs are purely on-device.
			devKV, err := ops.Clone(kv)
			require.NoError(t, err)
			defer finalizeKVTensors(devKV)

			// 1. Compact down to activeSeqLen=10 on-device.
			compacted, err := ops.Compact(devKV, 10)
			require.NoError(t, err)
			defer finalizeKVTensors(compacted)

			hostCompacted, err := cfg.CompactTensors(kv, 10)
			require.NoError(t, err)
			defer finalizeKVTensors(hostCompacted)

			for k, wantT := range hostCompacted {
				gotT := compacted[k]
				require.NotNil(t, gotT)
				require.True(t, wantT.Shape().Equal(gotT.Shape()), "key %s: got %s, want %s", k, gotT.Shape(), wantT.Shape())
				gotData, err := tensors.CopyFlatData[float32](gotT)
				require.NoError(t, err)
				wantData, err := tensors.CopyFlatData[float32](wantT)
				require.NoError(t, err)
				require.Equal(t, wantData, gotData, "key %s mismatch after Compact", k)
			}

			// 2. Slice down to prefixLen=6 on-device (reusing same compiled dynamic Exec!).
			sliced, err := ops.Slice(compacted, 10, 6)
			require.NoError(t, err)
			defer finalizeKVTensors(sliced)

			hostSliced, err := cfg.SliceTensors(hostCompacted, 10, 6)
			require.NoError(t, err)
			defer finalizeKVTensors(hostSliced)

			for k, wantT := range hostSliced {
				gotT := sliced[k]
				require.True(t, wantT.Shape().Equal(gotT.Shape()), "key %s: got %s, want %s", k, gotT.Shape(), wantT.Shape())
				gotData, err := tensors.CopyFlatData[float32](gotT)
				require.NoError(t, err)
				wantData, err := tensors.CopyFlatData[float32](wantT)
				require.NoError(t, err)
				require.Equal(t, wantData, gotData, "key %s mismatch after Slice", k)
			}

			// 3. PrepareForInference pads back up to targetSeqLen=40 (Global->64, Local->32).
			prepared, err := ops.PrepareForInference(sliced, 40)
			require.NoError(t, err)
			defer finalizeKVTensors(prepared)

			hostPadded, err := cfg.PadTensors(hostSliced, 40)
			require.NoError(t, err)
			defer finalizeKVTensors(hostPadded)

			for k, wantT := range hostPadded {
				gotT := prepared[k]
				require.True(t, wantT.Shape().Equal(gotT.Shape()), "key %s: got %s, want %s", k, gotT.Shape(), wantT.Shape())
				gotData, err := tensors.CopyFlatData[float32](gotT)
				require.NoError(t, err)
				wantData, err := tensors.CopyFlatData[float32](wantT)
				require.NoError(t, err)
				require.Equal(t, wantData, gotData, "key %s mismatch after PrepareForInference", k)
			}

			// 4. Verify unaliased buffer independence: finalizing cloned copy must not corrupt source.
			cloned, err := ops.Clone(prepared)
			require.NoError(t, err)
			finalizeKVTensors(cloned)

			afterData, err := tensors.CopyFlatData[float32](prepared["/layer_0/attn"+KeySuffix])
			require.NoError(t, err)
			require.Equal(t, float32(1), afterData[0])
		})
	}
}

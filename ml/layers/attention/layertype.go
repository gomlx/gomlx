// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package attention

// LayerType defines whether a layer is local (sliding window) or global.
type LayerType int

//go:generate go tool enumer -type LayerType -output=gen_layertype_enumer.go layertype.go

const (
	// GlobalLayer uses full sequence attention.
	GlobalLayer LayerType = iota
	// LocalLayer uses sliding window attention.
	LocalLayer
	// LinearLayer uses recurrent linear attention (e.g., Gated DeltaNet in Qwen3.5, Gated Delta Product in Dory2.0).
	LinearLayer
	// MLPLayer is a pure feed-forward sublayer without attention or recurrent state (e.g., Dory2.0).
	MLPLayer
)

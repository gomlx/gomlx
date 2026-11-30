// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package _default includes the default backends, namely XLA, CUDA (on Linux/Windows), MPS and MLX (on Darwin), and SimpleGo.
//
// To use it simply include:
//
//	import _ "github.com/gomlx/gomlx/backends/default"
//
// If you add the tag `noxla` it will not include xla -- useful if you don't have the corresponding libraries installed.
// Adding `nocuda` excludes the pure-Go CUDA backend (`github.com/gomlx/compute-cuda`).
// Similarly, adding the tags `nomps` or `nomlx` on Darwin will exclude the MPSGraph or MLX backends respectively.
package _default

import (
	_ "github.com/gomlx/compute/gobackend"
)

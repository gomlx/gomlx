// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package graphimpl

import (
	"maps"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/gomlx/compute/profile"
)

// AnnotationsEnv is the environment variable that enables GoMLX build-time profiling
// annotations by default across all newly constructed Graphs and Execs.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
const AnnotationsEnv = "GOMLX_ANNOTATIONS"

var defaultAnnotations atomic.Bool

func init() {
	val := strings.TrimSpace(os.Getenv(AnnotationsEnv))
	if val == "" {
		return
	}
	if b, err := strconv.ParseBool(val); err == nil {
		defaultAnnotations.Store(b)
	}
}

// SetDefaultAnnotations enables or disables build-time profiling annotations by default
// for subsequently built Graphs and Execs.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func SetDefaultAnnotations(enabled bool) {
	defaultAnnotations.Store(enabled)
}

// DefaultAnnotations reports whether build-time profiling annotations are enabled by default.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func DefaultAnnotations() bool {
	return defaultAnnotations.Load()
}

// OpContext is an immutable growing annotation node pushed onto compute.Builder
// during graph construction when annotations are enabled.
// It implements fmt.Stringer, profile.ScopedAnnotation, profile.SourceAnnotation,
// and profile.LabeledAnnotation.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type OpContext struct {
	parent *OpContext
	scope  string
	pcs    [4]uintptr
	numPCs int
	labels map[string]string

	once        sync.Once
	cachedScope []string
	cachedSrc   []profile.SourceFrame
}

var (
	_ profile.ScopedAnnotation  = (*OpContext)(nil)
	_ profile.SourceAnnotation  = (*OpContext)(nil)
	_ profile.LabeledAnnotation = (*OpContext)(nil)
)

// Scopes returns the logical scope hierarchy from outermost to innermost.
func (c *OpContext) Scopes() []string {
	if c == nil {
		return nil
	}
	c.initCaches()
	return c.cachedScope
}

// SourceFrames returns lazily symbolized Go source frames (innermost to outermost).
func (c *OpContext) SourceFrames() []profile.SourceFrame {
	if c == nil {
		return nil
	}
	c.initCaches()
	return c.cachedSrc
}

// ProfileLabels returns merged key-value labels along the context chain (innermost wins).
func (c *OpContext) ProfileLabels() map[string]string {
	if c == nil {
		return nil
	}
	var chain []*OpContext
	hasLabels := false
	for cur := c; cur != nil; cur = cur.parent {
		if len(cur.labels) > 0 {
			hasLabels = true
		}
		chain = append(chain, cur)
	}
	if !hasLabels {
		return nil
	}
	out := make(map[string]string, 4)
	for i := len(chain) - 1; i >= 0; i-- {
		maps.Copy(out, chain[i].labels)
	}
	return out
}

// String returns the slash-joined scope path, or the primary source frame if un-scoped.
func (c *OpContext) String() string {
	if c == nil {
		return ""
	}
	if scopes := c.Scopes(); len(scopes) > 0 {
		return strings.Join(scopes, "/")
	}
	if src := c.SourceFrames(); len(src) > 0 {
		return src[0].String()
	}
	return ""
}

func (c *OpContext) initCaches() {
	c.once.Do(func() {
		// Build scope slice from root to leaf.
		var revScopes []string
		for cur := c; cur != nil; cur = cur.parent {
			if cur.scope != "" {
				revScopes = append(revScopes, cur.scope)
			}
		}
		if len(revScopes) > 0 {
			slices.Reverse(revScopes)
			c.cachedScope = revScopes
		}

		// Symbolize PCs from this node, or fall back to nearest ancestor carrying PCs.
		var pcs []uintptr
		for cur := c; cur != nil; cur = cur.parent {
			if cur.numPCs > 0 {
				pcs = cur.pcs[:cur.numPCs]
				break
			}
		}
		if len(pcs) > 0 {
			frames := runtime.CallersFrames(pcs)
			c.cachedSrc = make([]profile.SourceFrame, 0, len(pcs))
			for {
				fr, more := frames.Next()
				if fr.Function != "" || fr.File != "" {
					if !isInternalGraphFrame(fr.Function) {
						c.cachedSrc = append(c.cachedSrc, profile.SourceFrame{
							Function: fr.Function,
							File:     fr.File,
							Line:     fr.Line,
						})
					}
				}
				if !more {
					break
				}
			}
		}
	})
}

func isInternalGraphFrame(fn string) bool {
	return strings.HasPrefix(fn, "github.com/gomlx/gomlx/internal/graphimpl.") ||
		strings.HasPrefix(fn, "github.com/gomlx/gomlx/internal/graphbridge.") ||
		strings.HasPrefix(fn, "github.com/gomlx/gomlx/core/graph.") ||
		strings.HasPrefix(fn, "github.com/gomlx/gomlx/support/exceptions.") ||
		strings.HasPrefix(fn, "runtime.")
}

// captureCallerPCs captures up to 4 non-internal caller PCs starting past skip.
func captureCallerPCs(skip int) (pcs [4]uintptr, n int) {
	var raw [16]uintptr
	count := runtime.Callers(skip, raw[:])
	if count == 0 {
		return pcs, 0
	}
	// Quick pass: pick up to 4 PCs skipping internal graphimpl/graphbridge/core/graph frames.
	frames := runtime.CallersFrames(raw[:count])
	for n < len(pcs) {
		fr, more := frames.Next()
		if fr.PC != 0 && !isInternalGraphFrame(fr.Function) {
			pcs[n] = fr.PC
			n++
		}
		if !more {
			break
		}
	}
	return pcs, n
}

// WithAnnotations enables or disables build-time profiling annotations on this GraphImpl.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (g *GraphImpl) WithAnnotations(enabled bool) *GraphImpl {
	if g == nil {
		return nil
	}
	g.annotationsEnabled = enabled
	return g
}

// AnnotationsEnabled reports whether build-time profiling annotations are active on g.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (g *GraphImpl) AnnotationsEnabled() bool {
	return g != nil && g.annotationsEnabled
}

// PushAnnotationScope pushes a logical scope (and optional labels) onto g's annotation stack
// and its underlying compute.Builder. Returns a pop function (no-op if annotations are disabled).
// Slash-separated scope paths (e.g. "/layer_0/dense") are automatically split into nested scopes.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (g *GraphImpl) PushAnnotationScope(scopePath string, labels map[string]string) func() {
	if g == nil || !g.annotationsEnabled {
		return noopPop
	}
	g.setBuilding()
	parts := splitScopePath(scopePath)
	if len(parts) == 0 && len(labels) == 0 {
		return noopPop
	}
	pcs, numPCs := captureCallerPCs(3)
	prev := g.opCtx
	cur := prev
	if len(parts) == 0 {
		cur = &OpContext{
			parent: cur,
			pcs:    pcs,
			numPCs: numPCs,
			labels: labels,
		}
	} else {
		for i, part := range parts {
			var framePCs [4]uintptr
			var frameN int
			var frameLabels map[string]string
			if i == len(parts)-1 {
				framePCs = pcs
				frameN = numPCs
				frameLabels = labels
			}
			cur = &OpContext{
				parent: cur,
				scope:  part,
				pcs:    framePCs,
				numPCs: frameN,
				labels: frameLabels,
			}
		}
	}
	g.opCtx = cur
	if g.builder != nil {
		_ = g.builder.PushAnnotation(cur)
	}
	return func() {
		g.opCtx = prev
		if g.builder != nil {
			_ = g.builder.PopAnnotation()
		}
	}
}

// PushOpSource captures the caller's Go source file:line and pushes a child OpContext onto
// g.builder before emitting a backend operation. Pair with defer g.PopOpSource().
// Callers should check g.AnnotationsEnabled() first for zero overhead when disabled.
func (g *GraphImpl) PushOpSource() {
	if g == nil || !g.annotationsEnabled || g.builder == nil {
		return
	}
	pcs, numPCs := captureCallerPCs(3)
	child := &OpContext{
		parent: g.opCtx,
		pcs:    pcs,
		numPCs: numPCs,
	}
	g.opCtx = child
	_ = g.builder.PushAnnotation(child)
}

// PopOpSource pops the annotation pushed by PushOpSource.
func (g *GraphImpl) PopOpSource() {
	if g == nil || !g.annotationsEnabled || g.builder == nil {
		return
	}
	if g.opCtx != nil {
		g.opCtx = g.opCtx.parent
	}
	_ = g.builder.PopAnnotation()
}

func noopPop() {}

func splitScopePath(path string) []string {
	if path == "" || path == "/" {
		return nil
	}
	raw := strings.Split(path, "/")
	out := make([]string, 0, len(raw))
	for _, p := range raw {
		p = strings.TrimSpace(p)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

// OpContext returns the annotation context active when this node was created (or nil).
func (n *NodeImpl) OpContext() *OpContext {
	if n == nil {
		return nil
	}
	return n.opCtx
}

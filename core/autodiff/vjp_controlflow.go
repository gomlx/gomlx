// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package autodiff

import (
	"fmt"
	"slices"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/internal/graphbridge"
	"github.com/gomlx/gomlx/internal/graphimpl"
)

// vjpCallCacheEntry caches a generated VJP function (`__vjp_<name>`) for a specific
// forward `*graphimpl.FunctionImpl` and active output/input pattern, so repeated Call sites
// to the same function with matching patterns reuse one VJP function instead of emitting
// duplicate function bodies.
//
// Different call sites to the same forward function can require different VJP signatures —
// for instance, one call site might use both outputs while another discards output 1, or one
// call site might pass a constant/non-trainable tensor for input 0 while another needs its
// gradient. Matching `outputHasAdjoint` and `inputNeedsAdjoint` ensures a cached VJP function
// is only reused when its parameter list `(all forward inputs..., active output adjoints...)`
// and return list `(active input adjoints...)` match identically.
type vjpCallCacheEntry struct {
	// outputHasAdjoint has length == len(fn.OutputNodes()); outputHasAdjoint[j] is true iff
	// output j received a non-nil adjoint and is passed as a vjp_out_j parameter to vjpFn.
	outputHasAdjoint []bool

	// inputNeedsAdjoint has length == len(fn.Parameters()); inputNeedsAdjoint[i] is true iff
	// the call site needs a differentiable adjoint for input i (returned as an output of vjpFn).
	inputNeedsAdjoint []bool

	// vjpFn is the generated top-level VJP function for this signature.
	vjpFn *graph.Function
}

func isDifferentiableDType(dt dtypes.DType) bool {
	return dt.IsFloat() || dt.IsComplex()
}

// runScopedReverseSweep executes reverse-mode autodiff within allowedScope (a newly created VJP
// function or backward If closure) on the forward subgraph cloned into allowedScope.
//
// Nodes belonging to strict ancestor scopes act as leaves so gradients flow into targetNodes
// without re-traversing outer-scope graphs.
func runScopedReverseSweep(
	g *graph.Graph,
	allowedScope *graph.Function,
	outputs []*graph.Node,
	vjpOutputs []*graph.Node,
	targetNodes []*graph.Node,
	outputShape shapes.Shape,
	vjpFnCache map[*graphimpl.FunctionImpl][]vjpCallCacheEntry,
) []*graph.Node {
	// Snapshot the forward nodes currently present in allowedScope before any backward nodes are added.
	scopeNodesImpl := graphbridge.FunctionImpl(allowedScope).Nodes()
	orderedNodes := make([]*graph.Node, len(scopeNodesImpl))
	for i, impl := range scopeNodesImpl {
		orderedNodes[i] = graphbridge.Node(impl)
	}

	rg := &reverseGraph{
		Graph:        g,
		AllowedScope: allowedScope,
		VJPFnCache:   vjpFnCache,
		ByNode:       make(map[*graph.Node]*reverseNode, len(orderedNodes)+len(targetNodes)),
	}

	// Mark nodes reachable from active outputs (stopping at outer-scope captures) and build consumer links.
	var visit func(node *graph.Node)
	visit = func(node *graph.Node) {
		rNode := rg.getOrCreateReverseNode(node)
		if rNode.Included {
			return
		}
		rNode.Included = true
		if node.Function() != allowedScope {
			// Outer-scope captured leaf: stop walking inputs.
			return
		}
		for _, in := range node.Inputs() {
			visit(in)
			rIn := rg.getOrCreateReverseNode(in)
			rIn.Consumers = append(rIn.Consumers, rNode)
		}
	}

	for i, out := range outputs {
		if i >= len(vjpOutputs) || vjpOutputs[i] == nil {
			continue
		}
		visit(out)
		rOut := rg.getOrCreateReverseNode(out)
		if rOut.AccumulatedVJP == nil {
			rOut.AccumulatedVJP = vjpOutputs[i]
		} else {
			rOut.AccumulatedVJP = graph.Add(rOut.AccumulatedVJP, vjpOutputs[i])
		}
	}

	// Mark targetNodes and all paths from them to active outputs as Useful.
	for _, target := range targetNodes {
		rTarget := rg.getReverseNode(target)
		if rTarget == nil {
			continue
		}
		rTarget.Selected = true
		recursiveMarkAsUseful(rg, rTarget)
	}

	rg.runReverseSweep(orderedNodes, outputShape)

	gradients := make([]*graph.Node, len(targetNodes))
	for i, target := range targetNodes {
		if rTarget := rg.getReverseNode(target); rTarget != nil {
			gradients[i] = rTarget.AccumulatedVJP
		}
	}
	return gradients
}

// callVJP builds (or reuses from cache) a top-level VJP function `vjpOfF(x..., activeYVJPs...) -> activeXVJPs...`
// that rematerializes f's forward body inside vjpOfF and backpropagates through it, then calls vjpOfF.
func (rg *reverseGraph) callVJP(origNode, nodeToUse *graph.Node, vjpOutputs []*graph.Node, outputShape shapes.Shape) []*graph.Node {
	origInputs := origNode.Inputs()
	callInputs := nodeToUse.Inputs()
	results := make([]*graph.Node, len(origInputs))

	params := graphbridge.NodeImpl(nodeToUse).NodeInputs().(*graphimpl.NodeInputsCall)
	fn := params.F

	var activeOutputs []int
	outputHasAdjoint := make([]bool, len(vjpOutputs))
	for j, v := range vjpOutputs {
		if v != nil {
			activeOutputs = append(activeOutputs, j)
			outputHasAdjoint[j] = true
		}
	}
	if len(activeOutputs) == 0 {
		return results
	}

	var activeInputs []int
	inputNeedsAdjoint := make([]bool, len(origInputs))
	for i, in := range origInputs {
		if rg.needGradientForNode(in) && isDifferentiableDType(in.DType()) {
			activeInputs = append(activeInputs, i)
			inputNeedsAdjoint[i] = true
		}
	}
	if len(activeInputs) == 0 {
		return results
	}

	var vjpFn *graph.Function
	for _, entry := range rg.VJPFnCache[fn] {
		if slices.Equal(entry.outputHasAdjoint, outputHasAdjoint) &&
			slices.Equal(entry.inputNeedsAdjoint, inputNeedsAdjoint) {
			vjpFn = entry.vjpFn
			break
		}
	}
	if vjpFn == nil {
		g := nodeToUse.Graph()
		vjpFnName := graphbridge.UniqueFunctionName(g, fmt.Sprintf("__vjp_%s", fn.Name()))
		vjpFn = graph.NewFunction(g, vjpFnName, func(g *graph.Graph) []*graph.Node {
			fnParams := fn.Parameters()
			clonedParams := make([]*graph.Node, len(fnParams))
			initialMap := make(map[*graph.Node]*graph.Node, len(fnParams))
			for i, p := range fnParams {
				cp := graph.Parameter(g, fmt.Sprintf("x_%d", i), p.Shape())
				clonedParams[i] = cp
				initialMap[graphbridge.Node(p)] = cp
			}

			fnOutShapes := fn.OutputShapes()
			clonedVJPOutputs := make([]*graph.Node, len(fnOutShapes))
			for _, outIdx := range activeOutputs {
				adjShape := combineOutputShape(outputShape, fnOutShapes[outIdx])
				clonedVJPOutputs[outIdx] = graph.Parameter(g, fmt.Sprintf("vjp_out_%d", outIdx), adjShape)
			}

			clonedOutputs := graphbridge.CloneFunctionBody(g, graphbridge.Function(fn), initialMap)

			targets := make([]*graph.Node, len(activeInputs))
			for k, inIdx := range activeInputs {
				targets[k] = clonedParams[inIdx]
			}
			innerGrads := runScopedReverseSweep(
				g, graphbridge.CurrentFunc(g), clonedOutputs, clonedVJPOutputs, targets, outputShape, rg.VJPFnCache,
			)
			for k, grad := range innerGrads {
				if grad == nil {
					innerGrads[k] = graph.ZerosLike(targets[k])
				}
			}
			return innerGrads
		})
		rg.VJPFnCache[fn] = append(rg.VJPFnCache[fn], vjpCallCacheEntry{
			outputHasAdjoint:  outputHasAdjoint,
			inputNeedsAdjoint: inputNeedsAdjoint,
			vjpFn:             vjpFn,
		})
	}

	vjpCallArgs := make([]*graph.Node, 0, len(callInputs)+len(activeOutputs))
	vjpCallArgs = append(vjpCallArgs, callInputs...)
	for _, outIdx := range activeOutputs {
		vjpCallArgs = append(vjpCallArgs, vjpOutputs[outIdx])
	}
	activeGrads := vjpFn.Call(vjpCallArgs...)
	for k, inIdx := range activeInputs {
		results[inIdx] = activeGrads[k]
	}
	return results
}

// ifVJP differentiates an If(pred, trueBranch, falseBranch) node by emitting a backward
// If(pred, trueVJPBranch, falseVJPBranch) that rematerializes and differentiates only the
// branch selected by pred, returning gradients for all useful captured outer-scope inputs.
func (rg *reverseGraph) ifVJP(origNode, nodeToUse *graph.Node, vjpOutputs []*graph.Node, outputShape shapes.Shape) []*graph.Node {
	origInputs := origNode.Inputs()
	useInputs := nodeToUse.Inputs()
	results := make([]*graph.Node, len(origInputs))

	hasActiveOutput := false
	for _, v := range vjpOutputs {
		if v != nil {
			hasActiveOutput = true
			break
		}
	}
	if !hasActiveOutput {
		return results
	}

	// Input 0 is the boolean predicate (non-differentiable); inputs 1.. are captured outer nodes.
	var activeInputIndices []int
	for i := 1; i < len(origInputs); i++ {
		if rg.needGradientForNode(origInputs[i]) && isDifferentiableDType(origInputs[i].DType()) {
			activeInputIndices = append(activeInputIndices, i)
		}
	}
	if len(activeInputIndices) == 0 {
		return results
	}

	targets := make([]*graph.Node, len(activeInputIndices))
	for k, inIdx := range activeInputIndices {
		targets[k] = useInputs[inIdx]
	}

	params := graphbridge.NodeImpl(nodeToUse).NodeInputs().(*graphimpl.NodeInputsIf)
	g := nodeToUse.Graph()

	buildBranchVJP := func(branch *graphimpl.FunctionImpl) *graph.Function {
		return graph.NewClosure(g, func(g *graph.Graph) []*graph.Node {
			clonedOutputs := graphbridge.CloneFunctionBody(g, graphbridge.Function(branch), nil)
			innerGrads := runScopedReverseSweep(
				g, graphbridge.CurrentFunc(g), clonedOutputs, vjpOutputs, targets, outputShape, rg.VJPFnCache,
			)
			for k, grad := range innerGrads {
				if grad == nil {
					innerGrads[k] = graph.ZerosLike(targets[k])
				}
			}
			return innerGrads
		})
	}

	trueVJPBranch := buildBranchVJP(params.TrueBranch)
	falseVJPBranch := buildBranchVJP(params.FalseBranch)
	vjpCaptured := graph.If(useInputs[0], trueVJPBranch, falseVJPBranch)

	for k, inIdx := range activeInputIndices {
		results[inIdx] = vjpCaptured[k]
	}
	return results
}

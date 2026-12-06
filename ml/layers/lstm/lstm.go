// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package lstm provides a minimal "Long Short-Term Memory RNN" (LSTM) [1] implementation.
//
// An LSTM is a type of recurrent neural network that addresses the vanishing gradient problem in vanilla RNNs through
// additional cells, input and output gates. Intuitively, vanishing gradients are solved through additional additive
// components, and forget gate activations, that allow the gradients to flow through the network without vanishing
// as quickly.
//
// For statically sized sequences, by default each step is unrolled as its own graph nodes, so the graph size is O(N)
// in the sequence length and the layer is fully differentiable via reverse-mode autodiff.
//
// Alternatively, [LSTM.UseWhileLoop] can execute the recurrence in a graph [graph.While] loop (O(1) graph size in the
// sequence length). A graph While loop is enabled automatically when the sequence axis is dynamic, and is optional for
// static sequences. Note that [graph.While] is not yet differentiable via core/autodiff and requires backend support
// for OpTypeWhile.
//
// In any case, if not for educational or historical reasons, consider using transformer or (dilated) convolution layers
// instead.
//
// It was created to allow conversion of ONNX models, and (when unrolled) is fully differentiable and can be used to
// train models.
//
// See discussions in [2], and specification of ONNX LSTM which this was created to support in [3].
//
// [1] https://www.bioinf.jku.at/publications/older/2604.pdf, Hochreiter & Schmidhuber, 1997
// [2] https://colah.github.io/posts/2015-08-Understanding-LSTMs/
// [3] https://onnx.ai/onnx/operators/onnx__LSTM.html
package lstm

import (
	"fmt"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/support/exceptions"
)

// LSTM holds an LSTM configuration. It can be created with New (or NewWithWeights),
// and once finished to be configured, can be applied to x with Done.
type LSTM struct {
	scope                                *model.Scope
	x                                    *Node
	xLengths                             *Node
	initialHiddenState, initialCellState *Node
	direction                            DirectionType
	batchSize, featuresSize, hiddenSize  int
	usePeephole                          bool
	useWhileLoop                         bool

	// Model weights: see NewWithWeights for specification.
	inputsW, recurrentW, biasesW, peepholeW *Node

	// Activation functions: default to Sigmoid, Tanh and Tanh.
	// One for each combination of (forward, backward) x (forget (f), cellStateUpdate (g), hiddenStateUpdate (h)).
	// Defaults to 2 x [sigmoid, tanh, tanh].
	activations [2][3]ActivationFn
}

// ActivationFn defines an activation function used by the LSTM.
type ActivationFn func(x *Node) *Node

// New creates a new LSTM layer to be configured and then applied to x.
// x should be shaped [batchSize, sequenceSize, featuresSize].
//
// See LSTM.Ragged if x is not densely used: a more compact version to padding or masking.
//
// Once finished configuring, call LSTM.Done and it will return the final state of the LSTM.
func New(scope *model.Scope, x *Node, hiddenSize int) *LSTM {
	return &LSTM{
		scope:        scope,
		x:            x,
		direction:    DirForward,
		batchSize:    x.Shape().Dim(0),
		featuresSize: x.Shape().Dim(2),
		hiddenSize:   hiddenSize,
		useWhileLoop: x.Shape().Dim(1) == shapes.DynamicDim,
		activations: [2][3]ActivationFn{
			{Sigmoid, Tanh, Tanh},
			{Sigmoid, Tanh, Tanh},
		},
	}
}

// NewWithWeights creates a new LSTM layer using the given weights -- as opposed to creating them
// on-the-fly.
//
// Args:
//   - x: shaped [batchSize, sequenceSize, featuresSize]
//   - inputsW: shaped [numDirections, 4, hiddenSize, featuresSize]
//   - recurrentW: shaped [numDirections, 4, hiddenSize, hiddenSize]
//   - biases: for both gates and cell updates, shaped [numDirections, 8, hiddenSize].
//   - peepholeW: optional (can be nil), shaped [numDirections, 3, hiddenSize].
//
// See details in [3]
func NewWithWeights(x *Node, inputsW, recurrentW, biases, peepholeW *Node) *LSTM {
	l := New(nil, x, inputsW.Shape().Dim(2))
	l.inputsW = inputsW
	l.recurrentW = recurrentW
	l.biasesW = biases
	l.peepholeW = peepholeW
	if inputsW.Shape().Dim(0) == 2 {
		l.direction = DirBidirectional
	}
	inputsW.AssertDims(l.NumDirections(), 4, l.hiddenSize, l.featuresSize)
	recurrentW.AssertDims(l.NumDirections(), 4, l.hiddenSize, l.hiddenSize)
	biases.AssertDims(l.NumDirections(), 8, l.hiddenSize)
	if peepholeW != nil {
		l.usePeephole = true
		peepholeW.AssertDims(l.NumDirections(), 3, l.hiddenSize)
	}

	return l
}

// DirectionType defines the direction to run the LSTM.
type DirectionType int

const (
	DirForward DirectionType = iota
	DirReverse
	DirBidirectional
)

//go:generate go tool enumer -trimprefix Dir -type=DirectionType -transform=snake -values -text -json -yaml lstm.go

// Direction configures in which direction to run the LSTM: DirForward, DirReverse or both.
func (l *LSTM) Direction(dir DirectionType) *LSTM {
	l.direction = dir
	return l
}

// Ragged indicates that x is "ragged" (the sequences are not used to the end), and its lengths are
// given by sequenceLengths, which must be shaped [batchSize].
// It is a more compact version of padding.
//
// The default is to assume all sequences are dense -- used to the end.
func (l *LSTM) Ragged(sequencesLengths *Node) *LSTM {
	l.xLengths = sequencesLengths
	return l
}

// UsePeephole configures whether to use a "peephole" to the "cell state" (c_i) when calculating
// values that usually only depend on the hidden state (h_i).
//
// Default to false.
func (l *LSTM) UsePeephole(usePeephole bool) *LSTM {
	l.usePeephole = usePeephole
	return l
}

// UseWhileLoop configures whether to execute the recurrent loop using a graph [graph.While]
// operation instead of unrolling each step into the computation graph.
//
// A While loop keeps the graph size O(1) in the sequence length (helpful for long sequences
// during inference) and is required when the sequence length is dynamic. However, reverse-mode
// automatic differentiation (core/autodiff.Gradient) does not yet differentiate through While
// loops, and the backend must support OpTypeWhile.
//
// By default (when not explicitly configured):
//   - Static sequence lengths are unrolled (so training with autodiff works out of the box).
//   - Dynamic sequence lengths automatically use a While loop.
//
// Calling UseWhileLoop(false) with a dynamic sequence length panics in Done.
func (l *LSTM) UseWhileLoop(useWhileLoop bool) *LSTM {
	l.useWhileLoop = useWhileLoop
	return l
}

// InitialStates configures the LSTM initial hidden state and cell state (h_0 and c_0 in the literature).
// If not set it defaults to 0.
//
// Both must be shaped [numDirections, batchSize, hiddenSize].
//
// This is useful if concatenating the output of the LSTM to another instance of the (same?) LSTM.
// That is, you can feed here the output values from LSTM.Done of a previous call.
func (l *LSTM) InitialStates(initialHiddenState, initialCellState *Node) *LSTM {
	l.initialHiddenState = initialHiddenState
	l.initialCellState = initialCellState
	return l
}

// NumDirections based on the direction information selected.
// See LSTM.Direction to configure the direction.
func (l *LSTM) NumDirections() int {
	if l.direction == DirBidirectional {
		return 2
	}
	return 1
}

// lstmDirParams holds per-direction loop-invariant tensors precomputed before the recurrence loop.
type lstmDirParams struct {
	projX      *Node    // [sequenceSize, 4, batchSize, hiddenSize]
	recurrentW *Node    // [4, hiddenSize, hiddenSize]
	biasState  *Node    // [4, 1, hiddenSize]
	peephole   [3]*Node // each [1, hiddenSize], populated when usePeephole is true
}

// Done should be called once the LSTM is configured.
// It will apply the LSTM layer to the sequence in X.
//   - allHiddenStates: [sequenceSize, numDirections, batchSize, hiddenSize]
//   - lastHiddenState and lastCellState: [numDirections, batchSize, hiddenSize]
//
// If the sequence dimension of X is dynamic (or [LSTM.UseWhileLoop](true) was set), the recurrence
// runs inside a graph While loop, which requires backend support for OpTypeWhile and is not currently
// differentiable via core/autodiff.
func (l *LSTM) Done() (allHiddenStates, lastHiddenState, lastCellState *Node) {
	// "Mis en place": everything we need in local variables.
	scope := l.scope
	x := l.x
	g := l.x.Graph()
	dtype := x.DType()
	numDirections := l.NumDirections()
	batchSize := l.batchSize
	sequenceSize := x.Shape().Dim(1)
	featuresSize := l.featuresSize
	hiddenSize := l.hiddenSize
	inputsW := l.inputsW
	recurrentW := l.recurrentW
	biasesW := l.biasesW
	peepholeW := l.peepholeW

	isDynamicSequence := sequenceSize == shapes.DynamicDim
	if !l.useWhileLoop && isDynamicSequence {
		exceptions.Panicf("lstm.LSTM: UseWhileLoop(false) cannot be used with a dynamic sequence length (input shape %s)", x.Shape())
	}
	if l.useWhileLoop {
		caps := g.Backend().Capabilities()
		if !caps.Functions || !caps.Operations[compute.OpTypeWhile] {
			if isDynamicSequence {
				exceptions.Panicf("lstm.LSTM: dynamic sequence lengths (input shape %s) require the While op, which is not supported by backend %q", x.Shape(), g.Backend().Name())
			}
			exceptions.Panicf("lstm.LSTM: UseWhileLoop(true) requires the While op, which is not supported by backend %q", g.Backend().Name())
		}
	}

	// If model weights were not given, create them here.
	if inputsW == nil {
		//   - inputsW: shaped [numDirections, 4, hiddenSize, featuresSize]
		//   - recurrentW: shaped [numDirections, 4, hiddenSize, hiddenSize]
		//   - biases: for both gates and cell updates, shaped [numDirections, 8, hiddenSize].
		//   - peepholeW: optional (can be nil), shaped [numDirections, 3, hiddenSize].
		inputsW = scope.VariableWithShape("inputsW", shapes.Make(dtype, numDirections, 4, hiddenSize, featuresSize)).NodeValue(g)
		recurrentW = scope.VariableWithShape("recurrentW", shapes.Make(dtype, numDirections, 4, hiddenSize, hiddenSize)).NodeValue(g)
		biasesW = scope.VariableWithShape("biasesW", shapes.Make(dtype, numDirections, 8, hiddenSize)).NodeValue(g)
		if l.usePeephole {
			peepholeW = scope.VariableWithShape("peepholeW", shapes.Make(dtype, numDirections, 3, hiddenSize)).NodeValue(g)
		}
	}

	// Calculate all linear projections of x.
	// b->batchSize, s->sequenceSize, f->featuresSize, d->numDirections, n=4, h->hiddenSize.
	// Place sequence ahead of (n, b, h) so each direction's per-step slice is contiguous along axis 0.
	projX := Einsum("bsf,dnhf->dsnbh", x, inputsW)
	{
		biasX := Slice(biasesW, AxisRange(), AxisRangeFromStart(4)) // [numDirections, 4, hiddenSize]
		biasX = ExpandAxes(biasX, 1, 3)                             // [numDirections, 1, 4, 1, hiddenSize]
		projX = Add(projX, biasX)
	}

	// Precompute per-direction loop-invariant tensors outside the recurrence loop.
	dirParams := make([]lstmDirParams, numDirections)
	for dirIdx := range numDirections {
		dirRecurrentW := Squeeze(Slice(recurrentW, AxisElem(dirIdx)), 0)    // [4, hiddenSize, hiddenSize]
		dirBiasState := Slice(biasesW, AxisElem(dirIdx), AxisRangeToEnd(4)) // [1, 4, hiddenSize]
		dirBiasState = Reshape(dirBiasState, 4, 1, hiddenSize)              // [4, 1, hiddenSize]
		dirProjX := Squeeze(Slice(projX, AxisElem(dirIdx)), 0)              // [sequenceSize, 4, batchSize, hiddenSize]
		var dirPeephole [3]*Node
		if l.usePeephole {
			for gate := range 3 {
				dirPeephole[gate] = Reshape(Slice(peepholeW, AxisElem(dirIdx), AxisElem(gate)), 1, hiddenSize)
			}
		}
		dirParams[dirIdx] = lstmDirParams{
			projX:      dirProjX,
			recurrentW: dirRecurrentW,
			biasState:  dirBiasState,
			peephole:   dirPeephole,
		}
	}

	// Starting states: h_{i-1} and c_{i-1} so to say.
	batchSpec := DimensionSpecFor(x, 0)
	prevHidden, prevCell := make([]*Node, numDirections), make([]*Node, numDirections) // One for each direction.
	for dirIdx := range numDirections {
		if l.initialHiddenState == nil {
			prevHidden[dirIdx] = DynamicBroadcastToDims(ScalarZero(g, dtype), batchSpec, StaticDim(hiddenSize))
		} else {
			// Notice we can't check it earlier, in LSTM.InitialStates, because the user could change the
			// number of directions after setting the LSTM.InitialStates.
			l.initialHiddenState.AssertDims(numDirections, batchSize, hiddenSize)
			prevHidden[dirIdx] = Squeeze(Slice(l.initialHiddenState, AxisElem(dirIdx)), 0)
		}
		if l.initialCellState == nil {
			prevCell[dirIdx] = DynamicBroadcastToDims(ScalarZero(g, dtype), batchSpec, StaticDim(hiddenSize))
		} else {
			l.initialCellState.AssertDims(numDirections, batchSize, hiddenSize)
			prevCell[dirIdx] = Squeeze(Slice(l.initialCellState, AxisElem(dirIdx)), 0)
		}
	}

	if l.useWhileLoop {
		return l.doneWithWhile(dirParams, prevHidden, prevCell)
	}
	return l.doneUnrolled(dirParams, prevHidden, prevCell, sequenceSize)
}

// stepDirection computes a single LSTM step for one direction, shared by both the unrolled
// and graph-While execution paths.
//   - hidden, cell: previous states shaped [batchSize, hiddenSize]
//   - stepProjX: precomputed input projection (+ input bias) at this step, shaped [4, batchSize, hiddenSize]
//   - seqPosMaskNode: scalar position with dtype matching l.xLengths.DType() (only used when l.xLengths != nil)
func (l *LSTM) stepDirection(dirIdx int, params lstmDirParams, hidden, cell, stepProjX, seqPosMaskNode *Node) (newHidden, newCell *Node) {
	// Recurrent projection. recurrentW: [4, hiddenSize (j), hiddenSize (h)].
	projState := Einsum("bh,njh->nbj", hidden, params.recurrentW) // [4, batchSize, hiddenSize]
	projState = Add(projState, params.biasState)
	totalProj := Add(stepProjX, projState) // [4, batchSize, hiddenSize]

	// See [3] for details on the inner values of the LSTM cell:
	// gate: 0 input; 1 output; 2 forget; 3 cell, where 3 (cell) doesn't take peephole.
	gateSlice := func(gate int) *Node {
		return Squeeze(Slice(totalProj, AxisElem(gate)), 0) // [batchSize, hiddenSize]
	}
	gateProjection := func(gate int, gateCell *Node) *Node {
		proj := gateSlice(gate)
		if l.usePeephole {
			proj = Add(proj, Mul(gateCell, params.peephole[gate]))
		}
		return proj
	}

	// Calculate new states (hidden and cell) for this direction.
	iT := l.activations[dirIdx][0](gateProjection(0, cell)) // Shape [batchSize, hiddenSize]
	fT := l.activations[dirIdx][0](gateProjection(2, cell))
	cT := l.activations[dirIdx][1](gateSlice(3))
	newCell = Add(
		Mul(cell, fT),
		Mul(cT, iT))
	oT := l.activations[dirIdx][0](gateProjection(1, newCell))
	newHidden = Mul(oT, l.activations[dirIdx][2](newCell))

	// Mask results after the sentence end: if position is after the end of the sentence, just
	// use the prevHidden/prevCell unchanged -- notice it works in both directions.
	if l.xLengths != nil {
		masked := GreaterOrEqual(seqPosMaskNode, l.xLengths)
		masked = ExpandAxes(masked, -1)
		newHidden = Where(masked, hidden, newHidden)
		newCell = Where(masked, cell, newCell)
	}
	return newHidden, newCell
}

// doneUnrolled executes the LSTM by unrolling each time step into the graph.
func (l *LSTM) doneUnrolled(dirParams []lstmDirParams, prevHidden, prevCell []*Node, sequenceSize int) (allHiddenStates, lastHiddenState, lastCellState *Node) {
	g := l.x.Graph()
	numDirections := len(dirParams)

	// Collect hidden states of each step, to be returned later.
	seqHiddenStates := make([][]*Node, numDirections)
	for ii := range numDirections {
		seqHiddenStates[ii] = make([]*Node, sequenceSize)
	}

	// Loop over each position of the sequence.
	for seqIdx := range sequenceSize {
		for dirIdx := range numDirections {
			seqPos := seqIdx
			if dirIdx == 1 || l.direction == DirReverse {
				seqPos = sequenceSize - 1 - seqIdx
			}
			stepProjX := Squeeze(Slice(dirParams[dirIdx].projX, AxisElem(seqPos)), 0) // [4, batchSize, hiddenSize]
			var seqPosMask *Node
			if l.xLengths != nil {
				seqPosMask = Scalar(g, l.xLengths.DType(), seqPos)
			}
			hiddenState, cellState := l.stepDirection(dirIdx, dirParams[dirIdx], prevHidden[dirIdx], prevCell[dirIdx], stepProjX, seqPosMask)

			// Save hidden state and move to next.
			seqHiddenStates[dirIdx][seqPos] = hiddenState
			prevHidden[dirIdx] = hiddenState
			prevCell[dirIdx] = cellState
		}
	}

	lastCellState = Stack(prevCell, 0)
	lastHiddenState = Stack(prevHidden, 0)
	if numDirections == 2 {
		allHiddenStates = Stack([]*Node{
			Stack(seqHiddenStates[0], 0),
			Stack(seqHiddenStates[1], 0)}, 1)
	} else {
		allHiddenStates = ExpandAxes(Stack(seqHiddenStates[0], 0), 1)
	}
	return allHiddenStates, lastHiddenState, lastCellState
}

// doneWithWhile runs the recurrent steps inside a graph While loop.
// It supports both static and dynamic sequence (and batch) dimensions, reusing the input's
// dynamic axis names so allHiddenStates remains shape-compatible with downstream ops on x.
func (l *LSTM) doneWithWhile(dirParams []lstmDirParams, prevHidden, prevCell []*Node) (allHiddenStates, lastHiddenState, lastCellState *Node) {
	g := l.x.Graph()
	dtype := l.x.DType()
	indexType := g.DynamicDimDType()
	sequenceSizeNode := DimensionSize(l.x, 1)
	batchSpec := DimensionSpecFor(l.x, 0)
	seqSpec := DimensionSpecFor(l.x, 1)
	numDirections := len(dirParams)

	// State tuple layout:
	//   [0]: iteration counter (indexType scalar)
	//   [1 .. 1+numDirections): hidden states per direction ([batchSize, hiddenSize])
	//   [1+numDirections .. 1+2*numDirections): cell states per direction ([batchSize, hiddenSize])
	//   [1+2*numDirections .. 1+3*numDirections): output accumulators per direction ([sequenceSize, batchSize, hiddenSize])
	initialState := make([]*Node, 0, 1+numDirections*3)
	initialState = append(initialState, Scalar(g, indexType, 0))
	initialState = append(initialState, prevHidden...)
	initialState = append(initialState, prevCell...)
	for range numDirections {
		// Allocate a distinct zero buffer per direction so backends (e.g. CUDA) can donate each
		// buffer in-place for DynamicUpdateSlice without aliasing.
		initialState = append(initialState, DynamicBroadcastToDims(
			ScalarZero(g, dtype), seqSpec, batchSpec, StaticDim(l.hiddenSize),
		))
	}

	cond := NewClosure(g, func(g *Graph) []*Node {
		var iteration *Node
		for i, initNode := range initialState {
			stateValue := Parameter(g, fmt.Sprintf("state_%d", i), initNode.Shape())
			if i == 0 {
				iteration = stateValue
			}
		}
		return []*Node{LessThan(iteration, sequenceSizeNode)}
	})
	body := NewClosure(g, func(g *Graph) []*Node {
		state := make([]*Node, len(initialState))
		for i, initNode := range initialState {
			state[i] = Parameter(g, fmt.Sprintf("state_%d", i), initNode.Shape())
		}
		iteration := state[0]
		zero := Scalar(g, indexType, 0)
		one := Scalar(g, indexType, 1)
		next := make([]*Node, len(state))
		next[0] = Add(iteration, one)
		for dirIdx := range numDirections {
			hidden := state[1+dirIdx]
			cell := state[1+numDirections+dirIdx]
			seqPos := iteration
			if dirIdx == 1 || l.direction == DirReverse {
				seqPos = Sub(Sub(sequenceSizeNode, one), iteration)
			}
			// Single contiguous axis-0 Gather: [sequenceSize, 4, batchSize, hiddenSize] -> [4, batchSize, hiddenSize].
			stepProjX := Gather(dirParams[dirIdx].projX, seqPos)
			var seqPosMask *Node
			if l.xLengths != nil {
				seqPosMask = ConvertDType(seqPos, l.xLengths.DType())
			}
			newHidden, newCell := l.stepDirection(dirIdx, dirParams[dirIdx], hidden, cell, stepProjX, seqPosMask)
			next[1+dirIdx] = newHidden
			next[1+numDirections+dirIdx] = newCell

			output := state[1+numDirections*2+dirIdx]
			update := ExpandAxes(newHidden, 0)
			next[1+numDirections*2+dirIdx] = DynamicUpdateSlice(output, update, []*Node{seqPos, zero, zero})
		}
		return next
	})

	state := While(cond, body, initialState...)
	lastHiddenState = Stack(state[1:1+numDirections], 0)
	lastCellState = Stack(state[1+numDirections:1+numDirections*2], 0)
	outputs := state[1+numDirections*2:]
	if numDirections == 1 {
		allHiddenStates = ExpandAxes(outputs[0], 1)
	} else {
		allHiddenStates = Stack(outputs, 1)
	}
	return allHiddenStates, lastHiddenState, lastCellState
}

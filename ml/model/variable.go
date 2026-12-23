// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package model

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/distributed"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/core/tensors/dtensor"
	"github.com/gomlx/gomlx/internal/graphbridge"
	"github.com/gomlx/gomlx/support/exceptions"
	"github.com/pkg/errors"
	"k8s.io/klog/v2"
)

// Variable is a value shared among computation graphs, or across multiple executions of the same graph.
// It's commonly used to store the weights (aka. parameters) of an ML model. It's defined in a scope in
// a Store.
//
// The materialized value can be accessed in between graph executions by Value and SetValue methods.
//
// During the computation graph building, for a particular graph, one can access the graph value (Node)
// of a variable with the methods.
//
// They are only initialized when Store.InitializeVariables.
// That is, they are created and used in graph building, possibly before they are actually initialized.
// When building a graph, they are passed as parameters (the corresponding graph node is called ParameterNode)
// and have their values passed only during the execution of the compiled computation graph.
type Variable struct {
	store          *Store
	name, fullPath string

	// Trainable indicates whether the variable is trainable.
	// If set to false, it won't be touched by trainers.
	Trainable bool

	// shape holds the "logical shape" of the variable.
	// On a distributed strategy, this may be different from the individual shards shape.
	shape shapes.Shape

	initializer VariableInitializer // Set if the variable is not yet initialized.

	// It works in two modes:
	//
	// 1. Single-device: using Variable.SetValue and Variable.Value.
	// 2. Multi-device: using Variable.SetDistributedValue and Variable.DistributedValue.

	// value is a local tensor.
	value *tensors.Tensor

	// distValue holds the distributed view: A tensor sharded across a mesh.
	distValue *dtensor.Tensor

	// shardingSpec defines how the variable is split in a distributed model.
	// If nil, the variable is considered replicated (or local).
	shardingSpec *distributed.ShardingSpec

	// sharedConstValue holds the cached backend constant compute.Value for backends
	// that support Capabilities.SharedConstants across graphs.
	sharedConstValue   compute.Value
	sharedConstBackend compute.Backend

	// donatedAsConst is set to true once the variable's value has been donated as a
	// backend constant (via Exec.DonateStore) and its Tensor value has been finalized.
	donatedAsConst bool

	// quantization holds optional quantization metadata when this variable stores
	// pre-quantized weights or embedding tables (e.g. GGML block formats from GGUF).
	quantization *Quantization
}

// Quantization describes how a pre-quantized Variable's raw tensor values are interpreted
// when building computation graphs (for example, GGML block-quantized weights from GGUF
// or linear/NF4/FP4 quantized weights with companion scale/zero-point variables).
type Quantization struct {
	// Scheme selects the quantization family (QuantNone, QuantLinear, QuantNF4, QuantFP4, QuantGGML).
	Scheme compute.QuantizationScheme

	// GGMLType specifies the block format when Scheme == compute.QuantGGML.
	GGMLType compute.GGMLQuantType

	// Scale holds the optional scale variable for QuantLinear / QuantNF4 / QuantFP4.
	Scale *Variable

	// ZeroPoint holds the optional zero-point variable for QuantLinear.
	ZeroPoint *Variable

	// BlockAxis and BlockSize describe sub-channel blocking for QuantLinear / QuantNF4 / QuantFP4.
	BlockAxis int
	BlockSize int

	// QuantizedDType optionally specifies the target quantized output dtype (Int8 or Uint8)
	// when used as OutputQuantization.
	QuantizedDType dtypes.DType

	// PackedDType optionally specifies the logical sub-byte dtype (Int2, Uint2, Int4, or Uint4)
	// when the variable is stored bit-packed in Uint8.
	PackedDType dtypes.DType
}

// ToGraph converts the variable-level Quantization metadata into a graph.Quantization
// bound to graph g (materializing any companion Scale/ZeroPoint variables as graph nodes).
func (q *Quantization) ToGraph(g *Graph) *graph.Quantization {
	if q == nil {
		return nil
	}
	gq := &graph.Quantization{
		Scheme:         q.Scheme,
		GGMLType:       q.GGMLType,
		BlockAxis:      q.BlockAxis,
		BlockSize:      q.BlockSize,
		QuantizedDType: q.QuantizedDType,
		PackedDType:    q.PackedDType,
	}
	if q.Scale != nil {
		gq.Scale = q.Scale.NodeValue(g)
	}
	if q.ZeroPoint != nil {
		gq.ZeroPoint = q.ZeroPoint.NodeValue(g)
	}
	return gq
}

// WithQuantization attaches quantization metadata to the variable and returns the variable
// itself for method chaining.
func (v *Variable) WithQuantization(q *Quantization) *Variable {
	v.AssertValid()
	v.quantization = q
	return v
}

// Quantization returns the variable's quantization metadata, or nil if the variable is unquantized.
func (v *Variable) Quantization() *Quantization {
	if v == nil {
		return nil
	}
	return v.quantization
}

// CloneToStore Variable.
//
// Value, name, scopePath, trainable state, shardingSpec spec, quantization metadata, and initializer are cloned.
// But the new clone starts with no graph node mapping -- so it's assumed it's not in use by any Graph.
//
// The variable is then inserted into the given store.
func (v *Variable) CloneToStore(toStore *Store) (*Variable, error) {
	var clonedQuant *Quantization
	if v.quantization != nil {
		cp := *v.quantization
		clonedQuant = &cp
	}
	newV := &Variable{
		name:         v.name,
		fullPath:     v.fullPath,
		shape:        v.shape,
		Trainable:    v.Trainable,
		shardingSpec: v.shardingSpec,
		quantization: clonedQuant,
	}

	// Copy the value if it exists.
	// If both v.value and v.distValue are set, we only clone v.distValue -- one can be created from the other if
	// needed later.
	var err error
	if v.distValue != nil {
		newV.distValue, err = v.distValue.Clone()
	} else if v.value != nil {
		newV.value, err = v.value.Clone()
	}
	if err != nil {
		return nil, err
	}
	toStore.setVariable(newV)
	return newV, nil
}

func valueToTensor(value any) (*tensors.Tensor, error) {
	if tensorValue, ok := value.(*tensors.Tensor); ok {
		return tensorValue, nil
	}
	if node, ok := value.(*Node); ok {
		return nil, errors.Errorf(
			"trying to feed a computation graph node (`*graph.Node`) as a concrete value will not work, "+
				"you have to provide a Go value or a tensor here -- *Node provided: %s", node)
	}
	return tensors.MustFromAnyValue(value), nil
}

// variableNodes is used to store the variable parameter node (fed to the graph) and current value Node for a given graph.
// They can be different if the variable value is changed during the graph building with [Variable.SetNodeValue].
type variableNodes struct {
	variable             *Variable
	paramNode, valueNode *Node
}

// Name of the variable within the scope.
func (v *Variable) Name() string {
	if v == nil {
		return "<nil>"
	}
	return v.name
}

// String implements stringer.
func (v *Variable) String() string {
	if v == nil || !v.Shape().Ok() {
		return "INVALID (NIL) VARIABLE"
	}
	return v.fullPath
}

// IsValid returns whether the variable is holding a valid value.
func (v *Variable) IsValid() bool {
	if v == nil {
		return false
	}
	return v.shape.Ok()
}

// CheckValid returns an error if the variable is in an invalid state: if it's nil, or if its shape is not yet set.
func (v *Variable) CheckValid() error {
	if v == nil {
		return errors.New("model.Variable is nil")
	}
	if !v.Shape().Ok() {
		return errors.New("model.Variable has no shape")
	}
	return nil
}

// AssertValid panics if the variable is in an invalid state: if it's nil, or if it's shape is not yet set.
func (v *Variable) AssertValid() {
	err := v.CheckValid()
	if err != nil {
		panic(err)
	}
}

// clearSharedConst drops the Variable's reference to any cached shared backend constant
// without destroying the underlying ConstantData (which may still be referenced by a live compiled Executable).
func (v *Variable) clearSharedConst() {
	if v == nil {
		return
	}
	v.sharedConstValue = nil
	v.sharedConstBackend = nil
}

// finalizeSharedConst releases any cached shared backend constant associated with v.
func (v *Variable) finalizeSharedConst() {
	if v == nil {
		return
	}
	if v.sharedConstValue != nil {
		graphbridge.FinalizeConstantValue(v.sharedConstValue)
		v.sharedConstValue = nil
		v.sharedConstBackend = nil
	}
	v.donatedAsConst = false
}

// Reset sets the variable value to nil while preserving the shape.
//
// If you intend to reuse the variable, remember to mark the scope as needing initialization.
//
// This will force to be variable to be reinitialized the next time a graph using the variable is executed.
func (v *Variable) Reset() error {
	v.clearSharedConst()
	v.donatedAsConst = false
	if v.value != nil {
		// Don't wait for the GC to free the memory from the accelerator.
		err := v.value.FinalizeAll()
		if err != nil {
			return err
		}
		v.value = nil
	}

	if v.distValue != nil {
		err := v.distValue.FinalizeAll()
		if err != nil {
			return err
		}
		v.distValue = nil
	}
	return nil
}

// Scope where the variable was created.
func (v *Variable) Scope() string {
	if v == nil {
		return "<nil>"
	}
	scope, _ := SplitPath(v.fullPath)
	return scope
}

// Shape returns the variable shape.
func (v *Variable) Shape() shapes.Shape {
	if v == nil {
		return shapes.Shape{}
	}
	return v.shape
}

// ShardShape returns the sharded shape of the variable.
// It is the same as Shape() in single-device mode, but may differ in distributed mode.
//
// If the shardingSpec is not set, it returns the same as Shape().
// If the shardingSpec is invalid for the variable shape, it returns an invalid shape.
func (v *Variable) ShardShape() shapes.Shape {
	if v.distValue != nil {
		return v.distValue.ShardShape()
	}
	if v.shardingSpec != nil {
		return v.shardingSpec.ShardShape(v.Shape())
	}
	return v.Shape()
}

// DType returns the variable DType.
func (v *Variable) DType() dtypes.DType {
	if v == nil {
		return dtypes.InvalidDType
	}
	return v.shape.DType
}

// WithShardingSpec configures the shardingSpec specification for this variable, used for distributed execution.
// Don't use this is running on a single device.
//
// Once a variable is set with SetDistributedValue the shardingSpec specification cannot be changed.
// Setting a variable with SetValue, if the shardingSpec is set, will automatically shard the value, and
// the shardingSpec can no longer be changed.
//
// WithShardingSpec returns the variable itself to allow chaining.
//
// The default is to inherit from the default shardingSpec spec configured in the Store.
//
// On error, it panics. It's assumed to be used within the model (graph) function, but it can also be
// used during setup -- pre-model building. See SetShardingSpec for a version that returns an error.
func (v *Variable) WithShardingSpec(spec *distributed.ShardingSpec) *Variable {
	err := v.SetShardingSpec(spec)
	if err != nil {
		panic(err)
	}
	return v
}

// SetShardingSpec configures the shardingSpec specification for this variable, used for distributed execution.
// Don't use this is running on a single device.
//
// Once a variable is set with SetDistributedValue the shardingSpec specification cannot be changed.
// Setting a variable with SetValue, if the shardingSpec is set, will automatically shard the value, and
// the shardingSpec can no longer be changed.
//
// See also WithShardingSpec for a version that panics on error -- more commonly used inside a model building (graph)
// function.
func (v *Variable) SetShardingSpec(spec *distributed.ShardingSpec) error {
	if v.distValue != nil {
		if v.distValue.ShardingSpec() != nil {
			return errors.Errorf(
				"variable %q cannot change shardingSpec to %s, it already has a shardingSpec spec set to %q",
				v.Path(),
				spec,
				v.distValue.ShardingSpec(),
			)
		}
		v.shardingSpec = spec
		// This is not changing anything.
		return nil
	}
	v.shardingSpec = spec
	return nil
}

// ShardingSpec returns the current shardingSpec specification.
func (v *Variable) ShardingSpec() *distributed.ShardingSpec {
	return v.shardingSpec
}

// Path returns the absolute path to a variable (the <scope>/<name>).
func (v *Variable) Path() string {
	return v.fullPath
}

// MustValue returns the tensor holding the variable value. Use this to manipulate the value in Go.
func (v *Variable) MustValue() *tensors.Tensor {
	value, err := v.Value()
	if err != nil {
		panic(err)
	}
	return value
}

// Value returns the tensor holding the variable value. Use this to manipulate the value in Go.
// If building a computation graph, use Variable.NodeValue().
//
// On a distributed setup, the Variable will be sharded (see Variable.WithShardingSpec() or Variable.SetShardingSpec).
// In these cases you can get the sharded values with Variable.DistributedValue(), or set it with
// Variable.SetDistributedValue().
// If you use Variable.Value() on a distributed value, it will merge the shards and return a tensor with the full value:
// this is useful, for instance, to save the variable (or print it).
//
// WARNING: memory management here is tricky: a call to SetValue triggers the current value to be deallocated,
// and what is returned by a previous call to Value to become invalid.
// The recommendation is not to use this in a concurrent setup -- or to create proper locking mechanisms.
func (v *Variable) Value() (*tensors.Tensor, error) {
	if err := v.CheckValid(); err != nil {
		return nil, err
	}
	if v.donatedAsConst {
		return nil, errors.Errorf(
			"variable %q was donated as a backend constant for inference and its value can no longer be read",
			v.Path())
	}

	if v.value != nil {
		// Value is already there.
		return v.value, nil
	}
	if v.distValue == nil {
		return nil, errors.Errorf("variable %q has no value", v.Path())
	}
	var err error
	v.value, err = v.distValue.Merge()
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to merge distributed variable %q", v.Path())
	}
	return v.value, nil
}

// HasValue returns true if the variable has a value set: if the variable has not yet
// been initialized or if it has been finalized, this returns false.
func (v *Variable) HasValue() bool {
	return v.value != nil || v.distValue != nil || v.sharedConstValue != nil
}

// SetValue updates the tensor holding the variable value and marks it as no longer needing initialization.
//
// On a distributed setup, the Variable will be sharded (see Variable.WithShardingSpec() or Variable.SetShardingSpec).
// In these cases you can get the sharded values with Variable.DistributedValue(), or set it with
// Variable.SetDistributedValue().
// If you use SetValue() on a distributed variable, the current distributed value (if any) is immediately freed.
// And later, upon request of the distributed value, the value will be sharded.
// This is useful, for instance, when loading the variable: it is loaded and set with SetValue(), but used as
// a dtensor.Tensor later. The shardingSpec happens automatically.
//
// NOTE: Because often variables are large, the previous value is immediately freed (as opposed to
// waiting for garbage collection). If the previous value is used somewhere else, use SetValuePreservingOld.
//
// This also invalidates any distributed or on-device copies of the variable.
//
// The shape of the variable is set to the new value set. If the value is nil, the shape is left unchanged.
func (v *Variable) SetValue(value *tensors.Tensor) error {
	err := v.Reset()
	if err != nil {
		return err
	}
	return v.SetValuePreservingOld(value)
}

// MustSetValue updates the tensor holding the variable's value.
// See detail in Variable.SetValue().
//
// This version panics on error.
//
// Deprecated: use Variable.SetValue() instead.
func (v *Variable) MustSetValue(value *tensors.Tensor) {
	err := v.SetValue(value)
	if err != nil {
		panic(err)
	}
}

// SetValuePreservingOld updates the tensor holding the variable value and doesn't free the old value.
// If the previous value is not used, use Variable.SetValue() instead that will free it immediately.
//
// This affects also the distributed value: it is reset upon SetValuePreservingOld, but not immediately
// finalized.
//
// If the variable is set to nil, the store is automatically marked as needing initialization, just in case.
//
// The shape of the variable is set to the new value set. If the value is nil, the shape is left unchanged.
func (v *Variable) SetValuePreservingOld(value *tensors.Tensor) error {
	if err := v.CheckValid(); err != nil {
		return err
	}
	v.clearSharedConst()
	v.donatedAsConst = false
	v.value = value
	v.distValue = nil
	if value != nil {
		v.shape = value.Shape()
	} else {
		v.store.needsInitialization = true
	}
	return nil
}

// SetDistributedValue is like Variable.SetValue(), but uses a dtensor.Tensor instead.
//
// If the variable is set to nil, the store is automatically marked as needing initialization, just in case.
//
// WARNING: memory management here is tricky: a call to SetValue triggers the current value to be deallocated,
// and what is returned by a previous call to Value to become invalid.
// The recommendation is not to use this in a concurrent setup -- or to create proper locking mechanisms.
func (v *Variable) SetDistributedValue(distValue *dtensor.Tensor) error {
	err := v.Reset()
	if err != nil {
		return errors.WithMessagef(err, "while finalizing previous value of variable %q", v.Path())
	}
	v.distValue = distValue
	if distValue != nil {
		v.shape = distValue.Shape()
		v.shardingSpec = distValue.ShardingSpec()
	} else {
		// If setting to nil, marks the scope as needing initialization.
		v.store.needsInitialization = true
	}
	return nil
}

// DistributedValue returns the distributed value of the variable.
// It uses the backend in case the value is still local (on host) and needs to be distributed.
//
// It returns an error if the variable value needs to be distributed and the splitting of the
// variable's value into shards fails.
func (v *Variable) DistributedValue() (*dtensor.Tensor, error) {
	if err := v.CheckValid(); err != nil {
		return nil, err
	}
	if v.distValue != nil {
		return v.distValue, nil
	}
	if v.value == nil {
		return nil, errors.Errorf("variable %q has no distributed (or local) value", v.Path())
	}
	shardingSpec := v.shardingSpec
	if shardingSpec == nil {
		shardingSpec = v.store.defaultShardingSpec
	}
	if shardingSpec == nil {
		return nil, errors.Errorf("variable %q has no shardingSpec spec", v.Path())
	}
	var err error
	v.distValue, err = dtensor.ShardTensor(shardingSpec, v.value)
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to distribute variable %q", v.Path())
	}
	return v.distValue, nil
}

// InUseByGraph returns whether the variable is currently in use by the given graph.
func (v *Variable) InUseByGraph(g *Graph) bool {
	v.AssertValid()
	gs := getGraphStore(g)
	if gs == nil {
		return false
	}
	_, found := gs.getVariableNodes(v)
	return found
}

// ChangedInGraph returns whether the variable is in use and was changed in the computation graph g.
func (v *Variable) ChangedInGraph(g *Graph) bool {
	v.AssertValid()
	gs := getGraphStore(g)
	if gs == nil {
		return false
	}
	nodes, found := gs.getVariableNodes(v)
	if !found {
		return false
	}
	return nodes.paramNode != nodes.valueNode
}

// NodeValue returns the Node of the Graph that holds the current value of the variable. It can be changed
// for the graph (for instance, when applying a gradient descent) by [SetNodeValue].
//
// It's a computation graph building function, and panics on errors.
func (v *Variable) NodeValue(nodeOrGraph graph.GraphProvider) *Node {
	v.AssertValid()
	g := nodeOrGraph.Graph()
	gs := getGraphStore(g)
	nodes, found := gs.getVariableNodes(v)
	if found {
		return nodes.valueNode
	}
	// Use a newly created parameter node as the initial graph value Node.
	node, err := v.paramNode(g)
	if err != nil {
		panic(err)
	}
	return node
}

// ValueGraph is a deprecated alias to NodeValue.
//
// Deprecated: use [NodeValue] instead.
func (v *Variable) ValueGraph(nodeOrGraph graph.GraphProvider) *Node {
	return v.NodeValue(nodeOrGraph)
}

// SetNodeValue sets the value (a graph [*Node]) of the variable for the current graph.
//
// This is used to "communicate" among different parts of the graph building that this value Node should
// be used as the new variable value.
//
// [model.Exec] will also use the last value set with [SetNodeValue] and include it as the output of the graph
// execution and then update the variables (with [SetValue]) accordingly after each graph execution.
//
// So a graph building function can update variable values, for instance, to update weights during gradient
// descent.
//
// It's a computation graph building function, and panics on errors.
func (v *Variable) SetNodeValue(value *Node) {
	v.AssertValid()
	if v.store != nil && (v.store.variablesAsConst || v.store.donated) {
		exceptions.Panicf("cannot call SetNodeValue on variable %q when Store.WithVariableAsConst or Exec.DonateStore is enabled (variables are embedded as constant graph nodes and cannot be mutated in the graph)", v.Path())
	}
	g := value.Graph()
	g.AssertValid()
	gs := getGraphStore(g)
	nodes, found := gs.getVariableNodes(v)
	if !found {
		// Creates a parameter node, as this includes the variable as in use for the graph.
		_, err := v.paramNode(g)
		if err != nil {
			panic(err)
		}
		nodes, _ = gs.getVariableNodes(v)
	}
	nodes.valueNode = value
}

// SetValueGraph is a deprecated alias to SetNodeValue.
//
// Deprecated: use [SetNodeValue] instead.
func (v *Variable) SetValueGraph(value *Node) {
	v.SetNodeValue(value)
}

// paramNode creates a Node in g that corresponds to the parameter (or constant) that will be fed with
// the current variable value when the graph is executed.
// It's the initial value of the variable in the computation Graph.
func (v *Variable) paramNode(g *Graph) (*Node, error) {
	if err := v.CheckValid(); err != nil {
		return nil, err
	}
	if err := g.CheckValid(); err != nil {
		return nil, err
	}
	gs := getGraphStore(g)
	nodes, found := gs.getVariableNodes(v)
	if found {
		return nodes.paramNode, nil
	}

	backend := g.Backend()
	canShareConst := backend != nil && backend.Capabilities().SharedConstants
	useConst := false
	if v.store != nil {
		if v.store.variablesAsConst {
			useConst = true
		} else if v.store.donated && backend != nil && (backend.Capabilities().PreferConstantsForVariables || canShareConst) {
			// When Store is donated to Exec for inference, embed as constant if NOT in training mode
			// and the variable already has a value initialized.
			if !v.store.IsTraining(g) && v.HasValue() {
				useConst = true
			}
		}
	}

	if useConst {
		if !v.HasValue() {
			return nil, errors.Errorf("variable %q has no value initialized when embedding as constant graph node", v.Path())
		}
		var constNode *Node
		if canShareConst && v.sharedConstValue != nil && v.sharedConstBackend == backend {
			constNode = graphbridge.SharedConstant(g, v.sharedConstValue)
		} else {
			val, err := v.Value()
			if err != nil {
				return nil, errors.WithMessagef(err, "failed to get value of variable %q for graph Constant node", v.Path())
			}
			var constCreatedViaDonate bool
			if canShareConst && v.store != nil && v.store.donated {
				// Transfer an existing on-device/shared buffer zero-copy, or upload local storage into
				// an aligned backend buffer once before finalizing the Tensor container.
				if buf, bufErr := val.DonateBuffer(backend, 0); bufErr == nil {
					constNode = graphbridge.ConstBuffer(g, buf, true)
					constCreatedViaDonate = true
				}
			}
			if !constCreatedViaDonate {
				if v.store != nil && v.store.donated && val.IsOnAnyDevice() {
					if valBackend, bErr := val.Backend(); bErr == nil && valBackend == backend {
						if buf, bufErr := val.Buffer(backend, 0); bufErr == nil {
							constNode = graphbridge.ConstBuffer(g, buf, false)
						}
					}
				}
				if constNode == nil {
					constNode = graph.ConstTensor(g, val)
				}
			}
			if canShareConst {
				if outs := graphbridge.BackendOutputs(constNode); len(outs) == 1 {
					v.sharedConstValue = outs[0]
				}
				v.sharedConstBackend = backend
				if v.store != nil && v.store.donated {
					// Immediately release any remaining Tensor storage on host/device; only the shared backend
					// constant (or its packed cache) will be kept.
					if v.value != nil {
						_ = v.value.FinalizeAll()
						v.value = nil
					}
					if v.distValue != nil {
						_ = v.distValue.FinalizeAll()
						v.distValue = nil
					}
					v.donatedAsConst = true
				}
			}
		}
		nodes = &variableNodes{variable: v, valueNode: constNode, paramNode: constNode}
		gs.setVariableNodes(v, nodes)
		return constNode, nil
	}

	// If the Store was donated on a backend that does not support SharedConstants, still mark
	// the variable as donated once used by the graph so Value() cannot be mutated/read externally.
	if v.store != nil && v.store.donated && !v.store.IsTraining(g) && v.HasValue() {
		paramName := v.Path()
		var paramNode *Node
		strategy := g.DistributedStrategy()
		switch strategy {
		case distributed.SPMD:
			if v.shardingSpec == nil {
				v.shardingSpec = v.store.defaultShardingSpec
			}
			paramNode = graph.ShardedParameter(g, paramName, v.ShardShape(), v.shardingSpec)
		case distributed.AutoSharding:
			if v.shardingSpec == nil {
				v.shardingSpec = v.store.defaultShardingSpec
			}
			paramNode = graph.ShardedParameter(g, paramName, v.shape, v.shardingSpec)
		default:
			paramNode = graph.Parameter(g, paramName, v.shape)
		}
		nodes = &variableNodes{variable: v, valueNode: paramNode, paramNode: paramNode}
		gs.setVariableNodes(v, nodes)
		return paramNode, nil
	}

	paramName := v.Path()
	var paramNode *Node

	// Determine shape and shardingSpec based on strategy.
	strategy := g.DistributedStrategy()
	switch strategy {
	case distributed.SPMD:
		// In SPMD, the graph runs on each device with local data.
		// If a shardingSpec spec is present, we need to calculate the shard shape.
		// If no shardingSpec spec is present, it is assumed replicated, so we use the full shape.
		if v.shardingSpec == nil {
			v.shardingSpec = v.store.defaultShardingSpec
		}
		// SPMD uses the shard shape.
		paramNode = graph.ShardedParameter(g, paramName, v.ShardShape(), v.shardingSpec)

	case distributed.AutoSharding:
		// In AutoSharding, the graph sees the global logical shape.
		// We attach the shardingSpec spec to the node if available.
		if v.shardingSpec == nil {
			v.shardingSpec = v.store.defaultShardingSpec
		}
		// AutoSharding uses the full logical shape as shape.
		paramNode = graph.ShardedParameter(g, paramName, v.shape, v.shardingSpec)

	default:
		// Default (None) strategy: standard parameter.
		paramNode = graph.Parameter(g, paramName, v.shape)
	}
	nodes = &variableNodes{variable: v, valueNode: paramNode, paramNode: paramNode}
	gs.setVariableNodes(v, nodes)
	return paramNode, nil
}

// SetTrainable sets the variable trainable status. Returns itself, so calls can be cascaded.
func (v *Variable) SetTrainable(trainable bool) *Variable {
	v.AssertValid()
	v.Trainable = trainable
	return v
}

// Finalize variable and associate value(s).
// Variable is left in an unusable state, only do this if you are sure this variable is no longer in use.
//
// Usually, one calls Store.Finalize, which in turn finalizes all variables.
func (v *Variable) Finalize() error {
	if v.CheckValid() != nil {
		// Already finalized.
		return nil
	}
	v.clearSharedConst()
	v.donatedAsConst = false
	var firstErr error
	if v.value != nil {
		firstErr = v.value.FinalizeAll()
		v.value = nil
	}
	if v.distValue != nil {
		err := v.distValue.FinalizeAll()
		if err != nil {
			if firstErr == nil {
				firstErr = err
			} else {
				// We keep the firstErr but log this error.
				klog.Errorf("Error finalizing variable %q: %+v", v.Path(), err)
			}
		}
	}
	v.shape = shapes.Invalid()
	v.store = nil
	return firstErr
}

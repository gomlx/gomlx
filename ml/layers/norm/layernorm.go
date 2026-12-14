// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package norm

import (
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/xslices"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers/regularizer"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/initializer"
	"github.com/gomlx/gomlx/ml/nn"
	"github.com/gomlx/gomlx/support/exceptions"
)

// LayerNormBuilder is a helper to build a layer normalization computation. Create it with LayerNorm,
// set the desired parameters and when all is set, call Done.
// See LayerNorm for details.
type LayerNormBuilder struct {
	scope              *model.Scope
	x, mask            *Node
	normalizingAxes    []int
	epsilon            float64
	center, gain       bool
	scaleNormalization bool
	regularizer        regularizer.Regularizer
	varDType           dtypes.DType
	normalizationDType dtypes.DType
}

var (
	// ParamLayerNormEpsilon is the scope parameter that defines the default layer normalization epsilon value.
	// The default is 1e-3.
	ParamLayerNormEpsilon = "layer_norm_epsilon"

	// ParamLayerNormCenter is the scope parameter that defines whether to center the norm by default.
	// The default is true.
	ParamLayerNormCenter = "layer_norm_center"

	// ParamLayerNormLearnedGain is the scope parameter that defines whether to learn a gain for the
	// layer norm, that multiplies its output.
	// The default is true.
	ParamLayerNormLearnedGain = "layer_norm_learned_gain"

	// ParamLayerNormLearnedScale is an alias to ParamLayerNormLearnedGain.
	// Deprecated: renamed to follow original papers nomenclature.
	ParamLayerNormLearnedScale = ParamLayerNormLearnedGain

	// ParamLayerNormRescale is the scope parameter that defines whether to rescale the layer
	// by dividing it by the square root of the variance.
	// The default is true.
	ParamLayerNormRescale = "layer_norm_rescale"

	// ParamLayerNormL2Regularization is the scope parameter that defines the amount of L2 regularization
	// to apply to the learned gain, if one is defined.
	// The default is 0.0.
	ParamLayerNormL2Regularization = "layer_norm_l2_regularization"

	// ParamLayerNormNormalizationDType is the dtype to use when doing the normalization.
	//
	// Low precision dtypes (Float16, BFloat16) usually lead to NaN when doing ReduceSum/ReduceMean,
	// which layer normalization does.
	//
	// If this value is different than the dtype of the input, the normalization will convert the values
	// to this dtype first.
	//
	// The default value (and empty string) means to use Float32 if the input dtype is 16 bits only, otherwise
	// use the same dtype as the input.
	ParamLayerNormNormalizationDType = "layer_norm_dtype"
)

// LayerNorm performs a layer normalization on the input. It includes a scaling and offset factor,
// and normalization over the feature entries.
//
// This is an alternative to BatchNorm, that doesn't suffer from the problem of variance
// on small batch sizes, nor does it need to keep a moving average of the normalization parameters.
// Commonly used with transformer layers (see MultiHeadAttention).
//
// normalizingAxes are the axes over which to normalize: mean and variance are calculated over these
// axes and the values are then normalized. E.g: if your input is `[batch_size, features]` you should
// use `normalizingAxes=[1]` (same as -1) to normalize over the `features` axis; if your input is an image
// of shape [batch_size, height, width, channels] one common approach is to normalize over the image, so
// `normalizingAxes=[1 2]`, but not over the channels.
//
// Notice the difference between BatchNorm, that normalizes over the batch dimension, as opposed
// to the feature dimensions.
//
// The layer norm may have a learned gain and offset, controlled by LayerNormBuilder.LearnedGain
// and LayerNormBuilder.LearnedOffset settings, enabled by default.
//
// To ease setting its parameters it returns a LayerNormBuilder object for configuration. Once it is
// set up call `LayerNormBuilder.Done` and it will return the normalized x. Browse through LayerNormBuilder to
// check for its capabilities, and the defaults.
//
// Layer normalization behaves the same during training and inference -- as opposed to batch normalization.
//
// Based on paper "Layer Normalization" (Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton),
// https://arxiv.org/abs/1607.06450
//
// FutureWork: support padding by not normalizing parts that weren't touched ...
func LayerNorm(scope *model.Scope, x *Node, normalizingAxes ...int) *LayerNormBuilder {
	builder := &LayerNormBuilder{
		scope:              scope.In("layer_normalization"),
		x:                  x,
		normalizingAxes:    normalizingAxes,
		epsilon:            model.GetParamOr(scope, ParamLayerNormEpsilon, 1e-3),
		center:             model.GetParamOr(scope, ParamLayerNormCenter, true),
		gain:               model.GetParamOr(scope, ParamLayerNormLearnedGain, true),
		scaleNormalization: model.GetParamOr(scope, ParamLayerNormRescale, true),
		varDType:           dtypes.InvalidDType,
		normalizationDType: resolveNormalizationDType(scope, ParamLayerNormNormalizationDType, x.DType()),
	}

	// Create default regularizer.
	if l2 := model.GetParamOr(scope, ParamLayerNormL2Regularization, 0.0); l2 > 0 {
		builder.regularizer = regularizer.Combine(builder.regularizer, regularizer.L2(l2))
	}

	// Convert negative axes to their actual value.
	for ii := range builder.normalizingAxes {
		builder.normalizingAxes[ii] = MustAdjustAxis(builder.normalizingAxes[ii], x)
	}
	return builder
}

// Epsilon is a small float added to variance to avoid dividing by zero.
// It defaults to the value given by [ParamLayerNormEpsilon].
//
// It is not used if ScaleNormalization is set to false.
func (builder *LayerNormBuilder) Epsilon(value float64) *LayerNormBuilder {
	builder.epsilon = value
	return builder
}

// LearnedOffset defines whether the layer normalization tries to center the input by adding a learned
// offset. It defaults to true.
//
// The offset will be learned separately for each axis that is not the batch (assumed to be axis 0 only)
// and not any of the normalizingAxes.
func (builder *LayerNormBuilder) LearnedOffset(value bool) *LayerNormBuilder {
	builder.center = value
	return builder
}

// LearnedGain defines whether the layer normalization tries to apply a multiplying gain the input, a tensor
// with the shape of the combined normalizing axes -- so it changes the direction of the inputs, it's not
// simply a gain.
//
// Default is true.
func (builder *LayerNormBuilder) LearnedGain(value bool) *LayerNormBuilder {
	builder.gain = value
	return builder
}

// ScaleNormalization defines whether the input's scale is normalized by the square root of the
// variance. The default is true, and this is the original paper specification, but in some cases
// it works best without it.
func (builder *LayerNormBuilder) ScaleNormalization(value bool) *LayerNormBuilder {
	builder.scaleNormalization = value
	return builder
}

// Mask sets the mask for the input values. False values in the mask should be ignored for
// the normalization.
func (builder *LayerNormBuilder) Mask(mask *Node) *LayerNormBuilder {
	builder.mask = mask
	return builder
}

// WithDType sets the dtype expected for the learned variables ("gain" and "offset").
//
// By default (or when set to dtypes.InvalidDType), variables use the input's dtype and any
// pre-existing variable in the store must match it (panicking on dtype mismatch).
// Setting a float dtype here explicitly allows variables with that dtype (e.g., Float32 parameters
// with Float16 activations), converting them to the normalization dtype inside the graph while still
// panicking if a pre-existing variable in the store does not match the requested dtype.
func (builder *LayerNormBuilder) WithDType(dtype dtypes.DType) *LayerNormBuilder {
	if dtype != dtypes.InvalidDType && !dtype.IsFloat() {
		exceptions.Panicf("LayerNorm.WithDType requires a float dtype or InvalidDType, got %s", dtype)
	}
	builder.varDType = dtype
	return builder
}

// WithNormalizationDType sets the dtype used for computing mean, variance, and scaling.
//
// By default, 16-bit floats (Float16, BFloat16) are promoted to Float32 for numerical stability,
// and other dtypes normalize in the input's dtype. This can also be configured via
// [ParamLayerNormNormalizationDType].
func (builder *LayerNormBuilder) WithNormalizationDType(dtype dtypes.DType) *LayerNormBuilder {
	if !dtype.IsFloat() {
		exceptions.Panicf("LayerNorm.WithNormalizationDType requires a float dtype, got %s", dtype)
	}
	builder.normalizationDType = dtype
	return builder
}

// Done finishes configuring the LayerNorm and generates the graph computation to normalize the input.
func (builder *LayerNormBuilder) Done() *Node {
	x := builder.x
	if g := x.Graph(); g.AnnotationsEnabled() && builder.scope != nil {
		defer builder.scope.PushProfileScope(g, "layer_norm")()
	}
	gamma, beta := builder.createVariables()

	// Convert to normalization dtype if needed (ConvertDType is a no-op if same dtype).
	convertedX := ConvertDType(x, builder.normalizationDType)
	var convertedGamma, convertedBeta *Node
	if gamma != nil {
		convertedGamma = ConvertDType(gamma, builder.normalizationDType)
	}
	if beta != nil {
		convertedBeta = ConvertDType(beta, builder.normalizationDType)
	}

	var result *Node
	if builder.scaleNormalization {
		result = nn.LayerNorm(convertedX, builder.normalizingAxes, builder.epsilon, convertedGamma, convertedBeta, builder.mask)
	} else {
		result = centerOnly(convertedX, builder.normalizingAxes, convertedGamma, convertedBeta, builder.mask)
	}
	return ConvertDType(result, x.DType())
}

// createVariables creates the gamma (gain) and beta (offset) trainable variables,
// broadcast-shaped to match the normalizing axes.
func (builder *LayerNormBuilder) createVariables() (gamma, beta *Node) {
	scope := builder.scope
	x := builder.x
	g := x.Graph()

	normShape := shapes.Make(
		resolveVariableDType(builder.varDType, x.DType()),
		xslices.Map(builder.normalizingAxes, func(axis int) int {
			return x.Shape().Dimensions[axis]
		})...,
	)
	broadcastNormShape := x.Shape().Clone()
	for ii := range broadcastNormShape.Dimensions {
		broadcastNormShape.Dimensions[ii] = 1
	}
	for _, axis := range builder.normalizingAxes {
		broadcastNormShape.Dimensions[axis] = x.Shape().Dimensions[axis]
	}

	if builder.gain {
		gainVar := scope.WithInitializer(initializer.One).VariableWithShape("gain", normShape).SetTrainable(true)
		if builder.regularizer != nil {
			builder.regularizer(g, gainVar)
		}
		gamma = Reshape(gainVar.NodeValue(g), broadcastNormShape.Dimensions...)
	}
	if builder.center {
		offsetVar := scope.WithInitializer(initializer.Zero).VariableWithShape("offset", normShape).SetTrainable(true)
		beta = Reshape(offsetVar.NodeValue(g), broadcastNormShape.Dimensions...)
	}
	return
}

// centerOnly subtracts the mean without variance normalization.
func centerOnly(x *Node, axes []int, gamma, beta, mask *Node) *Node {
	var mean *Node
	if mask == nil {
		mean = ReduceAndKeep(x, ReduceMean, axes...)
	} else {
		mean = MaskedReduceAndKeep(x, mask, MaskedReduceMean, axes...)
	}
	normalized := Sub(x, mean)
	if mask != nil {
		normalized = Where(mask, normalized, ZerosLike(normalized))
	}
	if gamma != nil {
		normalized = Mul(normalized, gamma)
	}
	if beta != nil {
		normalized = Add(normalized, beta)
	}
	return normalized
}

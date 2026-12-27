// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package activations implements several common activations, and includes a generic Apply method to apply an
// activation by its type.
//
// There is also FromName to convert an activation name (string) to its type, and ApplyFromScope that applies
// an activation based on the hyperparameter ParamActivation defined in a model.
package activation

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/support/envutil"

	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/internal/graphbridge"
	"github.com/gomlx/gomlx/ml/model"
	. "github.com/gomlx/gomlx/support/exceptions"
)

const (
	// ParamActivation scope hyperparameter defines the activation to use, for models using ApplyFromScope.
	// Available values are: `none`, `relu`, `leaky_relu`, `sigmoid`, `tanh`, `swish` (same as `silu`), `hard_swish`,
	// `selu`, `gelu`, `gelu_approx`, `swiglu`, or `softplus`.
	// The default is `relu`.
	// See activations.TypeValues for complete list.
	ParamActivation = "activation"
)

// Type is an enum for the supported activation functions.
//
// It is converted to snake-format strings (e.g.: TypeLeakyRelu -> "leaky_relu"), and can be converted
// from string by using
type Type int

const (
	TypeNone Type = iota
	TypeRelu
	TypeSigmoid
	TypeHardSigmoid
	TypeLeakyRelu
	TypeSelu
	TypeSwish
	TypeHardSwish

	// TypeSilu is an alias to TypeSwish
	TypeSilu

	TypeTanh

	TypeGelu
	TypeGeluApprox

	TypeSwiGLU

	TypeSoftplus

	// TypeRelu2 is squared ReLU: max(0, x)^2.
	TypeRelu2
)

// ToBackend converts an activations.Type to the corresponding compute.ActivationConfig.
// Unsupported activation types map to compute.ActivationNone.
func (t Type) ToBackend() compute.ActivationConfig {
	switch t {
	case TypeNone:
		return compute.ActivationConfig{Type: compute.ActivationNone}
	case TypeRelu:
		return compute.ActivationConfig{Type: compute.ActivationRelu}
	case TypeSigmoid:
		return compute.ActivationConfig{Type: compute.ActivationSigmoid}
	case TypeHardSigmoid:
		return compute.ActivationConfig{Type: compute.ActivationHardSigmoid}
	case TypeLeakyRelu:
		return compute.ActivationConfig{Type: compute.ActivationLeakyRelu}
	case TypeSelu:
		return compute.ActivationConfig{Type: compute.ActivationSelu}
	case TypeSwish, TypeSilu:
		return compute.ActivationConfig{Type: compute.ActivationSilu}
	case TypeHardSwish:
		return compute.ActivationConfig{Type: compute.ActivationHardSwish}
	case TypeTanh:
		return compute.ActivationConfig{Type: compute.ActivationTanh}
	case TypeGelu:
		return compute.ActivationConfig{Type: compute.ActivationGelu}
	case TypeGeluApprox:
		return compute.ActivationConfig{Type: compute.ActivationGeluApproximate}
	case TypeSwiGLU:
		return compute.ActivationConfig{Type: compute.ActivationSwiGLU}
	case TypeSoftplus:
		return compute.ActivationConfig{Type: compute.ActivationSoftplus}
	case TypeRelu2:
		return compute.ActivationConfig{Type: compute.ActivationRelu2}
	default:
		return compute.ActivationConfig{Type: compute.ActivationNone}
	}
}

// applyActivation executes the activation function for act on x.
func applyActivation(x *graph.Node, act Type, decomposed func() *graph.Node) *graph.Node {
	return applyActivationConfig(x, act.ToBackend(), decomposed)
}

// applyActivationConfig executes the activation configured by cfg on x.
// If the backend advertises FusedActivationVJP and fusion is enabled, it uses graphbridge.FusedActivation directly
// without constructing the decomposed fallback graph (falling back only if the backend returns ErrNotImplemented for cfg).
// Otherwise, it attempts graphbridge.FusedActivation via graphbridge.FusedOpCaller with the decomposed fallback.
func applyActivationConfig(x *graph.Node, cfg compute.ActivationConfig, decomposed func() *graph.Node) *graph.Node {
	if cfg.Type == compute.ActivationNone {
		return decomposed()
	}
	if enabled, err := envutil.ReadBool(graph.FusionEnv, true); err != nil {
		panic(err)
	} else if enabled {
		backend := x.Graph().Backend()
		if backend != nil && backend.Capabilities().Operations[compute.OpTypeFusedActivationVJP] {
			var res *graph.Node
			err := TryCatch[error](func() {
				res = graphbridge.FusedActivation(x, cfg)
			})
			if err == nil {
				return res
			}
			if !compute.IsNotImplemented(err) {
				panic(err)
			}
			return decomposed()
		}
	}
	res, _ := graphbridge.FusedOpCaller(
		func() *graph.Node { return graphbridge.FusedActivation(x, cfg) },
		decomposed,
		true,
	)
	return res
}

//go:generate go tool enumer -type Type -trimprefix=Type -output=gen_type_enumer.go activation.go

// ApplyFromScope picks an activation function from the scope using [ParamActivation] parameter,
// and applies it to x.
//
// It defaults to "relu".
func ApplyFromScope(scope *model.Scope, x *graph.Node) *graph.Node {
	activationName := model.GetParamOr(scope, ParamActivation, "relu")
	return Apply(FromName(activationName), x)
}

// Apply the given activation type.
// The TypeNone activation is a no-op.
//
// See TypeValues for valid values.
func Apply(activation Type, x *graph.Node) *graph.Node {
	switch activation {
	case TypeNone:
		return x
	case TypeRelu:
		return Relu(x)
	case TypeLeakyRelu:
		return LeakyRelu(x)
	case TypeSigmoid:
		return applyActivation(x, TypeSigmoid, func() *graph.Node { return graph.Sigmoid(x) })
	case TypeHardSigmoid:
		return HardSigmoid(x)
	case TypeTanh:
		return applyActivation(x, TypeTanh, func() *graph.Node { return graph.Tanh(x) })
	case TypeSwish, TypeSilu:
		return Swish(x)
	case TypeHardSwish:
		return HardSwish(x)
	case TypeSelu:
		return Selu(x)
	case TypeGelu:
		return Gelu(x)
	case TypeGeluApprox:
		return GeluApproximate(x)
	case TypeSwiGLU:
		return SwiGLU(x)
	case TypeSoftplus:
		return Softplus(x)
	case TypeRelu2:
		return Relu2(x)
	default:
		Panicf("Apply got invalid activation value %q: options are %v", activation, TypeValues())
	}
	return nil
}

// HiddenDimMultiplier returns the multiplier of the hidden dimension for the given activation.
// This is 2 for SwiGLU, and 1 for all other activations.
func (act Type) HiddenDimMultiplier() int {
	switch act {
	case TypeSwiGLU:
		return 2
	default:
		return 1
	}
}

var (
	// Aliases are alternative names to activations.
	Aliases = map[string]Type{
		"gelu_pytorch_tanh": TypeGeluApprox,
		"squared_relu":      TypeRelu2,
	}
)

// FromName converts the name of an activation to its type.
// It panics with a helpful message if name is invalid.
//
// And empty string is converted to TypeNone.
func FromName(activationName string) Type {
	if activationName == "" {
		return TypeNone
	}
	if act, ok := Aliases[activationName]; ok {
		return act
	}
	activation, err := TypeString(activationName)
	if err != nil {
		Panicf("invalid activation name %q: options are %v", activationName, TypeValues())
	}
	return activation
}

// Relu activation function. It returns Max(x, 0), and is commonly used as an activation function in neural networks.
func Relu(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeRelu, func() *graph.Node {
		return graph.Max(x, graph.ZerosLike(x))
	})
}

// Relu2 (squared ReLU) activation function. It returns Max(x, 0)^2.
func Relu2(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeRelu2, func() *graph.Node {
		return graph.Square(Relu(x))
	})
}

// LeakyRelu activation function. It allows a small gradient when the unit is not active (x < 0).
// The `alpha` parameter is fixed at 0.3.
//
// It returns `x if x >= 0; alpha*x if x < 0`.
func LeakyRelu(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeLeakyRelu, func() *graph.Node {
		return leakyReluDecomposed(x, 0.3)
	})
}

// LeakyReluWith activation function. It allows a small gradient when the unit is not active (x < 0).
//
// It returns `x if x >= 0; alpha*x if x < 0`.
func LeakyReluWith(x *graph.Node, alpha float64) *graph.Node {
	if math.Abs(alpha-0.3) < 1e-6 {
		return LeakyRelu(x)
	}
	return leakyReluDecomposed(x, alpha)
}

func leakyReluDecomposed(x *graph.Node, alpha float64) *graph.Node {
	g := x.Graph()
	return graph.Where(
		graph.GreaterOrEqual(x, graph.ScalarZero(g, x.DType())),
		x,
		graph.MulScalar(x, alpha))
}

// Swish activation (or SiLU) returns `x * Sigmoid(x)`.
//
// The SiLU activation function was introduced in "Gaussian Error Linear Units
// (GELUs)" [Hendrycks et al. 2016](https://arxiv.org/abs/1606.08415) and
// "Sigmoid-Weighted Linear Units for Neural Network Function Approximation in
// Reinforcement Learning"
// [Elfwing et al. 2017](https://arxiv.org/abs/1702.03118) and was independently
// discovered (and called swish) in "Searching for Apply Functions"
// [Ramachandran et al. 2017](https://arxiv.org/abs/1710.05941)
//
// Here the beta parameter is fixed at 1.0.
func Swish(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeSwish, func() *graph.Node {
		return graph.Mul(x, graph.Sigmoid(x))
	})
}

// HardSigmoid activation function.
//
// It returns max(0, min(1, alpha*x + beta)) with default alpha=0.2, beta=0.5.
func HardSigmoid(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeHardSigmoid, func() *graph.Node {
		return hardSigmoidDecomposed(x, 0.2, 0.5)
	})
}

// HardSigmoidWith activation function with configurable alpha and beta.
//
// It returns max(0, min(1, alpha*x + beta)).
func HardSigmoidWith(x *graph.Node, alpha, beta float64) *graph.Node {
	if math.Abs(alpha-0.2) < 1e-6 && math.Abs(beta-0.5) < 1e-6 {
		return HardSigmoid(x)
	}
	return hardSigmoidDecomposed(x, alpha, beta)
}

func hardSigmoidDecomposed(x *graph.Node, alpha, beta float64) *graph.Node {
	g := x.Graph()
	result := graph.AddScalar(graph.MulScalar(x, alpha), beta)
	return graph.Clamp(graph.ScalarZero(g, x.DType()), result, graph.ScalarOne(g, x.DType()))
}

// HardSwish activation function.
//
// It returns x·ReLU6(x+3)/6.
//
// See [1] for details and analysis.
//
// [1]: "Evaluating Model Performance with Hard-Swish Activation Function Adjustments", https://arxiv.org/abs/2410.06879
func HardSwish(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeHardSwish, func() *graph.Node {
		g := x.Graph()
		scale := graph.Scalar(g, x.DType(), 1.0/6.0)
		bias := graph.Scalar(g, x.DType(), 0.5)
		return HardSwishWith(x, scale, bias)
	})
}

// HardSwishWith activation function, it allows more flexibility in setting the HardSwish bias
// and scale parameters.
//
// It returns x·Clip((x·scale+bias), 0, 1).
//
// - x: operand to be "activated"
// - scale: scale parameter, scalar.
// - bias: bias parameter, scalar.
//
// See HardSwish for the default parameters and [1] for details and analysis.
//
// [1]: "Evaluating Model Performance with Hard-Swish Activation Function Adjustments", https://arxiv.org/abs/2410.06879
func HardSwishWith(x, scale, bias *graph.Node) *graph.Node {
	return graph.Mul(x,
		graph.ClipScalar(graph.Add(graph.Mul(x, scale), bias), 0, 1)) // (x·scale+bias) cliped to [0, 1].
}

const (
	SeluAlpha = 1.67326324
	SeluScale = 1.05070098
)

// Selu stands for Scaled Exponential Linear Unit (SELU) activation function is defined as:
// . $SeluScale * x$ if $x > 0$
// . $SeluScale * SeluAlpha * (e^x - 1)$ if $x < 0$
//
// Ideally, it should be matched with a "LecunNormal initializer" and the dropout variant called "AlphaDropout"
// -- TODO, neither are implemented yet.
func Selu(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeSelu, func() *graph.Node {
		xWhere := graph.Where(graph.GreaterThan(x, graph.ScalarZero(x.Graph(), x.DType())),
			x,
			graph.MulScalar(graph.MinusOne(graph.Exp(x)), SeluAlpha),
		)
		return graph.MulScalar(xWhere, SeluScale)
	})
}

// Gelu activation function, the original Gelu function.
//
// It is defined as Gelu(x) = x * 0.5 * (1 + Erf(x / √2)).
//
// The GELU activation function was introduced in "Gaussian Error Linear Units
// (GELUs)" [Hendrycks et al. 2016](https://arxiv.org/abs/1606.08415).
//
// The exact version is slower in TPUs due to the "Erf" function, but some argue it is more stable. See discussion in:
// https://github.com/jax-ml/jax/issues/4428
func Gelu(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeGelu, func() *graph.Node {
		// Φ(x) = 0.5 * (1 + Erf(x / √2))
		cdf := graph.MulScalar(graph.AddScalar(graph.Erf(graph.DivScalar(x, math.Sqrt2)), 1), 0.5)
		return graph.Mul(x, cdf)
	})
}

// GeluApproximate is a close approximation to the original Gelu function.
//
// It is defined as Gelu(x) = x * 0.5 * (1 + Tanh(Sqrt(2/Pi) * (x+0.044715*x^3))).
//
// The GELU activation function was introduced in "Gaussian Error Linear Units
// (GELUs)" [Hendrycks et al. 2016](https://arxiv.org/abs/1606.08415).
//
// The exact version is slower in TPUs, some argue it is more stable. See discussion in:
// https://github.com/jax-ml/jax/issues/4428
func GeluApproximate(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeGeluApprox, func() *graph.Node {
		cdfApprox := graph.Add(x, graph.MulScalar(graph.PowScalar(x, 3), 0.044715))
		sqrt2ByPi := math.Sqrt(2.0 / math.Pi)
		cdfApprox = graph.Tanh(graph.MulScalar(cdfApprox, sqrt2ByPi))
		cdfApprox = graph.MulScalar(graph.OnePlus(cdfApprox), 0.5)
		return graph.Mul(x, cdfApprox)
	})
}

// SwiGLU activation takes a pre-projected tensor of size [..., 2 * hiddenDim] and
// applies the Swish-Gated Linear Unit activation.
//
// It uses half for the "gate" (x_gate), and the second for the "value" (x_value).
// The result is the product of the two:
//
// SwiGLU(x) = Swish(x_gate) * x_value
//
// Where Swish(x) = x * sigmoid(x).
func SwiGLU(x *graph.Node) *graph.Node {
	shape := x.Shape()
	lastDim := shape.Dim(-1)
	if lastDim%2 != 0 {
		Panicf("SwiGLU expects the last dimension to be divisible by 2, got shape %s", x.Shape())
	}
	return applyActivation(x, TypeSwiGLU, func() *graph.Node {
		halfDim := lastDim / 2
		// Split into gate and value.
		gate := graph.SliceAxis(x, -1, graph.AxisRangeFromStart(halfDim))
		value := graph.SliceAxis(x, -1, graph.AxisRangeToEnd(halfDim))
		return graph.Mul(Swish(gate), value)
	})
}

// Softplus activation function: Softplus(x) = log(1 + exp(x)).
//
// It is a smooth approximation to ReLU with default beta = 1.0.
// See SoftplusWithBeta for a custom beta scaling parameter.
func Softplus(x *graph.Node) *graph.Node {
	return applyActivation(x, TypeSoftplus, func() *graph.Node {
		return graph.Softplus(x)
	})
}

// SoftplusWithBeta computes the parameterized Softplus activation:
//
//	Softplus(x; beta) = (1 / beta) * log(1 + exp(beta * x))
//
// beta must be finite and strictly positive (> 0). For beta == 1.0, this is equivalent to Softplus(x).
func SoftplusWithBeta(x *graph.Node, beta float64) *graph.Node {
	if beta <= 0 || math.IsNaN(beta) || math.IsInf(beta, 0) {
		Panicf("SoftplusWithBeta requires finite beta > 0, got %v", beta)
	}
	if beta == 1.0 {
		return Softplus(x)
	}
	return applyActivationConfig(x, compute.ActivationConfig{
		Type: compute.ActivationSoftplus,
		Beta: beta,
	}, func() *graph.Node {
		return graph.DivScalar(graph.Softplus(graph.MulScalar(x, beta)), beta)
	})
}

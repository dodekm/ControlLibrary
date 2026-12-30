#pragma once

#include <control_library/differentiable_models.hpp>

#include <cmath>
#include <stdexcept>

namespace control_library::detail {

// The declared difference settings still have their full physical [x,u,p]
// shape even when a private caller does not need any numerical probes.
inline void validate_numeric_model_difference_options(Eigen::Index total,
                                                      const DifferentiationOptions& options) {
    if (!std::isfinite(options.relative_step) || options.relative_step <= 0 ||
        (options.scales.size() &&
         (options.scales.size() != total || !options.scales.allFinite() ||
          (options.scales.array() <= 0).any()))) {
        throw std::invalid_argument("Invalid finite-difference argument or scaling");
    }
}


struct StateInputJacobian {
    Matrix state;
    Matrix input;
};

// Evaluate the requested blocks at an already validated map value.
// The model parameters are prescribed and held fixed.
StateInputJacobian state_input_jacobian_at_known_value(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point,
    const Eigen::Ref<const Vector>& value);

struct StateJacobianEvaluation {
    Vector value;
    Matrix state_jacobian;
};

// Numerical differentiation holds inputs and parameters fixed.
StateJacobianEvaluation evaluate_model_state_jacobian(const DifferentiableModelMap& function,
                                                     const TimedOperatingPoint& point);

// State-only numeric derivative at an already evaluated finite value of a
// value-only map. The input and parameters remain unchanged.
Matrix evaluate_numeric_model_state_jacobian_at_known_value(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point, const Vector& value);

// Full or state/input numeric partials at the already evaluated endpoint
// value of a value-only map. Omitted parameter block has zero columns.
ModelJacobian evaluate_numeric_model_jacobian_at_known_value(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point, const Vector& value,
    bool include_parameters);

struct StateParameterEvaluation {
    Vector value;
    Matrix state_jacobian;
    Matrix parameter_jacobian;
};

// The input is prescribed independently of p: finite differences must not perturb it.
StateParameterEvaluation evaluate_model_state_parameter_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point,
    const DifferentiationOptions& options);

struct ParameterEvaluation {
    Vector value;
    Matrix parameter_jacobian;
};

// For a value-only map with state and input prescribed independently of p.
ParameterEvaluation evaluate_numeric_model_parameter_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point,
    const DifferentiationOptions& options);

// Numeric state/input partials with parameters prescribed independently of
// the decision coordinates. The returned parameter block has zero columns;
// this is not a full public ModelEvaluation Jacobian contract.
ModelEvaluation evaluate_numeric_model_state_input_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point);

// Numerical input partials at a fixed state and parameter point. Only the
// input block has columns; this is not a full public Jacobian evaluation.
ModelEvaluation evaluate_numeric_model_input_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point);

} // namespace control_library::detail

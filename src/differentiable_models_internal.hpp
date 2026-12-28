#pragma once

#include <control_library/differentiable_models.hpp>

namespace control_library::detail {

// Evaluate derivative blocks at an already validated map value.
ModelJacobian jacobian_at_known_value(const DifferentiableModelMap& function,
                                      const TimedOperatingPoint& point, Eigen::Index rows);

struct StateJacobianEvaluation {
    Vector value;
    Matrix state_jacobian;
};

// Numerical differentiation holds inputs and parameters fixed.
StateJacobianEvaluation evaluate_model_state_jacobian(const DifferentiableModelMap& function,
                                                     const TimedOperatingPoint& point);

} // namespace control_library::detail

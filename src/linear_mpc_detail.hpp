#pragma once

#include <control_library/modeling.hpp>
#include <control_library/parametric_quadratic_program.hpp>

#include <functional>

namespace control_library::detail {

struct LinearCostRoundoff;

struct CondensedLinearCost {
    Matrix hessian;
    Matrix gradient_map;
};

using PredictionObserver =
    std::function<void(Eigen::Index k, const Matrix& state_map, const Matrix& input_map)>;

void check_mpc_weight(const Matrix& weight, Eigen::Index n, bool positive_definite);
Matrix symmetric_mpc_weight(const Matrix& value);

CondensedLinearCost condense_linear_cost(const DiscreteStateSpace& model, const Matrix& Q,
                                         const Matrix& R, const Matrix& Qf, Eigen::Index horizon,
                                         const PredictionObserver& observe = {});

ParametricQuadraticProgram condense_bounded_linear_mpc(
    const DiscreteStateSpace& model, const Matrix& Q, const Matrix& R, const Matrix& Qf,
    Eigen::Index horizon, const Vector& input_lower, const Vector& input_upper,
    const Vector& state_lower, const Vector& state_upper);

void rollout_linear_states(const DiscreteStateSpace& model, const Matrix& inputs, Matrix& states);

LinearCostRoundoff prepare_linear_cost_roundoff(const Matrix& Q, const Matrix& R, const Matrix& Qf,
                                               Eigen::Index horizon);
double rollout_linear_cost(const DiscreteStateSpace& model, const Matrix& Q, const Matrix& R,
                           const Matrix& Qf, const LinearCostRoundoff& roundoff,
                           const Matrix& inputs, Matrix& states);

} // namespace control_library::detail

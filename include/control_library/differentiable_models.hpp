#pragma once

/** @file
 *  @brief Time-dependent nonlinear models with parameter sensitivities.
 *  @ingroup cl_modeling
 */

#include <control_library/differentiation.hpp>
#include <control_library/modeling.hpp>

namespace control_library {

/// Map evaluated with arguments (time, state, input, parameters).
using TimedModelMap = std::function<Vector(double, const Vector&, const Vector&, const Vector&)>;

/// Partial derivatives with time held fixed. Each row corresponds to one output of the map.
struct ModelJacobian {
    /// Derivatives with respect to the state coordinates.
    Matrix state;
    /// Derivatives with respect to the input coordinates.
    Matrix input;
    /// Derivatives with respect to the model parameters.
    Matrix parameters;
};

/// Value and separated derivative blocks for the same evaluation point.
struct ModelEvaluation {
    /// Map value.
    Vector value;
    /// State, input, and parameter Jacobian blocks.
    ModelJacobian jacobian;
};

/// Value callback and optional derivative routines for a time-dependent vector map.
struct DifferentiableModelMap {
    /// Required value callback.
    TimedModelMap value;
    /// Optional analytic derivative called with the same arguments as value.
    std::function<ModelJacobian(double, const Vector&, const Vector&, const Vector&)> jacobian;
    /// Optional joint evaluator, selected if the separate Jacobian callback is empty.
    std::function<ModelEvaluation(double, const Vector&, const Vector&, const Vector&)> joint;
};

/// Nominal arguments used for a timed map evaluation.
struct TimedOperatingPoint {
    /// Evaluation time.
    double time;
    /// Nominal plant state.
    Vector state;
    /// Nominal plant input.
    Vector input;
    /// Nominal model parameters.
    Vector parameters;
};

/// Continuous plant with time-dependent maps for state derivative and output.
struct TimedContinuousSystem {
    /// Positive dimension of the state vector.
    Eigen::Index state_dimension{0};
    /// Number of plant inputs, possibly zero.
    Eigen::Index input_dimension{0};
    /// Number of model parameters, possibly zero.
    Eigen::Index parameter_dimension{0};
    /// Number of measured outputs, possibly zero.
    Eigen::Index output_dimension{0};
    /// State derivative map, returning state_dimension entries.
    DifferentiableModelMap dynamics;
    /// Output map, returning output_dimension entries. May be empty for zero outputs.
    DifferentiableModelMap output;
    /// Validate dimensions and callback presence. Throws std::invalid_argument on failure.
    void validate() const;
};

/// Discrete plant with time-dependent maps for next state and output.
struct TimedDiscreteSystem {
    /// Positive dimension of the state vector.
    Eigen::Index state_dimension{0};
    /// Number of plant inputs, possibly zero.
    Eigen::Index input_dimension{0};
    /// Number of model parameters, possibly zero.
    Eigen::Index parameter_dimension{0};
    /// Number of measured outputs, possibly zero.
    Eigen::Index output_dimension{0};
    /// Finite positive sample period in seconds.
    double sample_time{0};
    /// Next-state map, evaluated at the current sample time.
    DifferentiableModelMap transition;
    /// Output map, returning output_dimension entries. May be empty for zero outputs.
    DifferentiableModelMap output;
    /// Validate dimensions, sample period, and callbacks. Throws std::invalid_argument on failure.
    void validate() const;
};

/// Continuous time derivative and output approximations at one operating point.
struct TimedContinuousLinearization {
    /// Jacobian blocks associated with perturbations in state and input.
    ContinuousStateSpace model;
    /// Derivative of the state derivative with respect to parameters.
    Matrix dynamics_parameters;
    /// Derivative of the output with respect to parameters.
    Matrix output_parameters;
    /// State derivative at the operating point.
    Vector state_drift;
    /// Output at the operating point.
    Vector output_offset;
};

/// Discrete transition and output approximations at one operating point.
struct TimedDiscreteLinearization {
    /// Jacobian blocks associated with perturbations in state and input.
    DiscreteStateSpace model;
    /// Derivative of the next state with respect to parameters.
    Matrix dynamics_parameters;
    /// Derivative of the output with respect to parameters.
    Matrix output_parameters;
    /// Absolute next state at the operating point.
    Vector next_state;
    /// Output at the operating point.
    Vector output_offset;
};

/** @brief Evaluate a timed map and its partial derivatives with time held fixed.
 *  @param function Timed map. Uses the analytic Jacobian if present, then the
 *                  joint evaluator, and finally central finite differences.
 *  @param point Finite time, state, input, and parameter values.
 *  @param options Difference settings for coordinates in the order state, input, parameters.
 *  @return Function value and derivative blocks for state, input, and parameters.
 *  @throws NonfiniteEvaluation If the value or Jacobian contains nonfinite entries.
 *  @throws std::invalid_argument If the point, callbacks, probe endpoints,
 *          or block dimensions are invalid.
 */
ModelEvaluation evaluate_model_jacobian(const DifferentiableModelMap& function,
                                        const TimedOperatingPoint& point,
                                        const DifferentiationOptions& options = {});
/** @brief Linearize a timed continuous model at a fixed time.
 *  @param model Nonlinear continuous model.
 *  @param point Nominal arguments with the declared model dimensions.
 *  @param options Settings for fallback finite differencing.
 *  @return Local derivative and output models with parameter blocks and nominal values.
 */
TimedContinuousLinearization linearize(const TimedContinuousSystem& model,
                                       const TimedOperatingPoint& point,
                                       const DifferentiationOptions& options = {});
/** @brief Linearize a timed discrete model about a sample.
 *  @param model Nonlinear discrete model.
 *  @param point Nominal arguments with the declared model dimensions.
 *  @param options Settings for fallback finite differencing.
 *  @return Local transition and output models with parameter blocks and nominal values.
 */
TimedDiscreteLinearization linearize(const TimedDiscreteSystem& model,
                                     const TimedOperatingPoint& point,
                                     const DifferentiationOptions& options = {});

/** @brief Wrap a timed callable with forward-mode derivatives for state, input, and parameters.
 *  @tparam Function Const-callable with double time and three arguments of either Vector
 *                   or ActiveVector type. Return an owning column vector.
 *  @param function Callable stored by value and shared by the generated callbacks.
 *  @return Timed map with a value callback and joint evaluator. Time remains a double.
 */
template <typename Function> DifferentiableModelMap make_automatic_model_map(Function function) {
    const auto callable = std::make_shared<const std::decay_t<Function>>(std::move(function));
    return {[callable](double time, const Vector& x, const Vector& u, const Vector& p) -> Vector {
                return (*callable)(time, x, u, p);
            },
            {},
            [callable](double time, const Vector& x, const Vector& u,
                       const Vector& p) -> ModelEvaluation {
                const Eigen::Index n = x.size();
                const Eigen::Index m = u.size();
                const Eigen::Index q = p.size();
                const Eigen::Index width = n + m + q;
                const ActiveVector state = detail::seed_automatic_vector(x, width, 0);
                const ActiveVector input = detail::seed_automatic_vector(u, width, n);
                const ActiveVector parameters = detail::seed_automatic_vector(p, width, n + m);
                auto evaluation = detail::collect_automatic_jacobian(
                    ActiveVector((*callable)(time, state, input, parameters)), width);
                return {std::move(evaluation.value),
                        {evaluation.jacobian.leftCols(n), evaluation.jacobian.middleCols(n, m),
                         evaluation.jacobian.rightCols(q)}};
            }};
}

} // namespace control_library

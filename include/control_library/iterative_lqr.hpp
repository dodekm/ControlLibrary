/// @file
/// @brief Iterative LQR for unconstrained nonlinear sampled trajectories.
/// @ingroup cl_control

#pragma once

#include <control_library/differentiable_models.hpp>

#include <limits>
#include <optional>
#include <vector>

namespace control_library {

/// @brief Scalar stage cost, gradients and Hessian blocks at one state and input.
/// @ingroup cl_control
struct IterativeLqrStageEvaluation {
    /// Scalar stage cost.
    double value;
    /// Gradient with respect to the state.
    Vector state_gradient;
    /// Gradient with respect to the input.
    Vector input_gradient;
    /// Symmetric Hessian with respect to the state.
    Matrix state_hessian;
    /// Symmetric Hessian with respect to the input.
    Matrix input_hessian;
    /// Mixed Hessian with input rows and state columns.
    Matrix input_state_hessian;
};

/// @brief Terminal cost, state gradient and symmetric state Hessian.
/// @ingroup cl_control
struct IterativeLqrTerminalEvaluation {
    /// Scalar terminal cost.
    double value;
    /// Terminal cost gradient in state coordinates.
    Vector gradient;
    /// Terminal cost Hessian in state coordinates.
    Matrix hessian;
};

/// @brief Unconstrained finite-horizon problem with a fixed initial state.
/// @details The method linearizes the sampled nonlinear transition and uses the supplied quadratic
/// cost terms for its backward pass.
/// @ingroup cl_control
struct IterativeLqrProblem {
    /// Sampled model defining the transition, dimensions and sample interval.
    TimedDiscreteSystem system;
    /// Positive number of control intervals.
    Eigen::Index horizon{0};
    /// Time of the first state and input, in model time units.
    double initial_time{0.0};
    /// Fixed initial state.
    Vector initial_state;
    /// Model parameters held constant over the horizon.
    Vector parameters;
    /// Stage cost callback given interval start time, state, and input.
    std::function<IterativeLqrStageEvaluation(double, const Vector&, const Vector&)> stage_cost;
    /// Terminal cost callback given terminal time and state.
    std::function<IterativeLqrTerminalEvaluation(double, const Vector&)> terminal_cost;
};

/// @brief Regularization, line search and stopping settings.
/// @ingroup cl_control
struct IterativeLqrOptions {
    /// Maximum number of attempted iterations, including regularization retries.
    Eigen::Index maximum_iterations{100};
    /// Maximum number of step sizes tried per regularized direction.
    Eigen::Index maximum_backtracking_steps{20};
    /// Maximum absolute component of the rolled-out control gradient at convergence.
    double gradient_tolerance{1e-7};
    /// Initial diagonal regularization of the backward pass.
    double initial_regularization{1e-8};
    /// Largest regularization allowed before reporting tolerance failure.
    double maximum_regularization{1e8};
    /// Sufficient-decrease fraction for the line search.
    double armijo_constant{1e-4};
};

/// @brief Last accepted trajectory and local optimality diagnostics.
/// @ingroup cl_control
struct IterativeLqrResult {
    /// Control trajectory with one column per interval.
    Matrix controls;
    /// States from a nonlinear rollout, with one column per node.
    Matrix states;
    /// Gradient of the cost with respect to the control sequence, including its effect on the
    /// states.
    Matrix control_gradient;
    /// Initial objective followed by each accepted lower objective, rounded to binary64.
    /// Adjacent entries may be equal when an actual stage-wise decrease is smaller
    /// than the resolution of the reported total.
    std::vector<double> objective_history;
    /// Convergence, budget exhaustion, stalling, or numerical failure.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Stage and terminal objective sum at the returned trajectory.
    double objective{std::numeric_limits<double>::infinity()};
    /// Infinity norm of the control gradient when available.
    double gradient_norm{std::numeric_limits<double>::infinity()};
    /// Number of attempted iterations, including those that increased regularization.
    Eigen::Index iterations{0};

    /// @brief Check convergence.
    /// @return True if the rolled-out control gradient met the tolerance.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
    /// @brief Retrieve a usable command from the optimized plan.
    /// @return A copy of the first input after convergence, or an empty optional.
    std::optional<Vector> first_input() const;
};

/// @brief Optimize a nonlinear trajectory by repeated Riccati sweeps and nonlinear feedback
/// rollouts.
/// @details The solver uses local dynamics derivatives, cost Hessians, and a sufficient-decrease
/// line search. It has no state or input constraints.
/// A provisional rollout throwing NonfiniteEvaluation is rejected like a
/// nonfinite returned value. Initial-rollout and other callback exception
/// behavior is unchanged.
/// @param problem Model, timing, initial state, and differentiable costs.
/// @param initial_controls Initial input sequence with one column per interval. Empty selects zero
/// inputs.
/// @param options Regularization, line search, and convergence settings.
/// @return Last accepted trajectory, convergence status, and objective history.
/// @throws std::invalid_argument If problem data, options, or callback dimensions are invalid.
/// @ingroup cl_control
IterativeLqrResult solve_iterative_lqr(const IterativeLqrProblem& problem,
                                       const Matrix& initial_controls = {},
                                       const IterativeLqrOptions& options = {});

} // namespace control_library

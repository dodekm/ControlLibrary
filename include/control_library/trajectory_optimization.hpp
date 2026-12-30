/// @file
/// @brief Box-constrained nonlinear trajectory optimization by direct shooting.
/// @ingroup cl_control

#pragma once

#include <control_library/modeling.hpp>

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace control_library {

/// @brief Fixed-initial-state trajectory problem with exact cost and dynamics derivatives.
/// @details Minimize the sum of stage costs plus the terminal cost. The nonlinear discrete model
/// propagates the state. Finite input bounds apply at every interval.
/// @ingroup cl_control
struct DirectShootingProblem {
    /// Discrete-time transition model used for each rollout.
    NonlinearDiscreteSystem system;
    /// Fixed initial state in model coordinates.
    Vector initial_state;
    /// Positive number of control intervals.
    Eigen::Index horizon{0};
    /// Scalar cost given the state and input at the start of an interval.
    std::function<double(const Vector&, const Vector&)> stage_cost;
    /// Stage cost gradient with respect to the state.
    std::function<Vector(const Vector&, const Vector&)> stage_state_gradient;
    /// Stage cost gradient with respect to the input.
    std::function<Vector(const Vector&, const Vector&)> stage_input_gradient;
    /// Scalar cost at the last state in the rollout.
    std::function<double(const Vector&)> terminal_cost;
    /// Gradient of the terminal cost in state coordinates.
    std::function<Vector(const Vector&)> terminal_gradient;
    /// State Jacobian of the discrete transition, evaluated at state and input.
    std::function<Matrix(const Vector&, const Vector&)> dynamics_state_jacobian;
    /// Input Jacobian of the discrete transition, evaluated at state and input.
    std::function<Matrix(const Vector&, const Vector&)> dynamics_input_jacobian;
    /// Finite lower input limits, applied to all intervals.
    Vector lower_input;
    /// Finite upper input limits, applied to all intervals.
    Vector upper_input;
};

/// @brief Budget and line search settings for projected-gradient direct shooting.
/// @ingroup cl_control
struct DirectShootingOptions {
    /// Maximum number of accepted projected updates.
    Eigen::Index maximum_iterations{500};
    /// Maximum number of trials per projected update.
    Eigen::Index maximum_backtracking_steps{30};
    /// Tolerance on the Euclidean norm of the unit-step projected gradient mapping.
    double gradient_tolerance{1e-7};
    /// Positive initial gradient step size.
    double initial_step_size{1.0};
    /// Sufficient-decrease fraction between zero and one.
    double armijo_constant{1e-4};
    /// Smallest step size eligible for a trial.
    double minimum_step_size{1e-12};
};

/// @brief Last accepted rollout and projected first-order diagnostics.
/// @ingroup cl_control
struct DirectShootingResult {
    /// Input sequence with one column per interval.
    Matrix controls;
    /// Objective gradient with respect to the returned sequence, including the propagated state
    /// dependence.
    Matrix control_gradient;
    /// Accepted trajectory in time order, including initial and terminal states.
    std::vector<Vector> states;
    /// Convergence, budget exhaustion, or numerical failure.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Human-readable termination reason.
    std::string message;
    /// Cost sum at the last valid rollout.
    double objective{0.0};
    /// Euclidean norm of the unit-step projected gradient at the last evaluated iterate.
    double projected_gradient_norm{0.0};
    /// Number of accepted projected updates.
    Eigen::Index iterations{0};
    /// Number of completed objective rollouts, including rejected trials.
    Eigen::Index objective_evaluations{0};
    /// @brief Check convergence.
    /// @return True if the projected gradient met its tolerance.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
    /// @brief Retrieve a usable command from the optimized plan.
    /// @return A copy of the first command after convergence, or an empty optional.
    std::optional<Vector> first_input() const;
};

/// @brief Rollout, objective, and sensitivity to the control sequence.
/// @ingroup cl_control
struct DirectShootingEvaluation {
    /// States in time order, including initial and terminal states.
    std::vector<Vector> states;
    /// Sum of the stage and terminal costs.
    double objective{0.0};
    /// Gradient of the rolled-out objective, with one column per input interval.
    Matrix control_gradient;
};

/// @brief Roll out a given input sequence and evaluate the exact discrete adjoint gradient.
/// @details This diagnostic operation evaluates the sequence as supplied, without applying input
/// bounds.
/// @param problem Dynamics, costs and their derivatives.
/// @param controls Finite input matrix with the input dimension as its row count and one column per
/// interval.
/// @return Rollout, objective sum, and control-sequence gradient.
/// @throws std::invalid_argument If model data or callback values and shapes are invalid.
/// @throws std::runtime_error If a cost or adjoint gradient is nonfinite.
/// @ingroup cl_control
DirectShootingEvaluation evaluate_direct_shooting(const DirectShootingProblem& problem,
                                                  const Matrix& controls);

/// @brief Find a locally stationary control sequence within finite input limits.
/// @details Uses projected gradients with monotone backtracking and a safeguarded spectral trial
/// step from accepted iterates. Returned nonfinite costs or correctly sized states can be retried
/// at a shorter step. A cost-decreasing trial with a correctly shaped nonfinite
/// derivative, typed NonfiniteEvaluation or domain_error from its adjoint, or
/// unrepresentable adjoint gradient is also retried. Malformed derivatives and
/// unexpected exceptions terminate without committing that trial.
/// The caller should only apply commands exposed on successful termination.
/// @param problem Finite-horizon model, initial state and derivatives, and finite ordered input
/// bounds.
/// @param initial_controls Finite initial matrix with one column per interval, projected onto the
/// bounds.
/// @param options Projected-gradient tolerance and line search and iteration settings.
/// @return Candidate trajectory and diagnostic status.
/// @throws std::invalid_argument If the problem, initial sequence, bounds, or options are
/// malformed.
/// @ingroup cl_control
DirectShootingResult solve_direct_shooting(const DirectShootingProblem& problem,
                                           const Matrix& initial_controls,
                                           const DirectShootingOptions& options = {});

} // namespace control_library

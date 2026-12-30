/// @file
/// @brief Nonlinear Gaussian moving-horizon state estimation.
/// @ingroup cl_estimation
#pragma once

#include <control_library/differentiable_models.hpp>
#include <control_library/nonlinear_program.hpp>

#include <optional>
#include <vector>

namespace control_library {

/// @brief Gaussian maximum a posteriori estimation problem on a finite sample window.
struct MovingHorizonEstimationProblem {
    /// @brief Discrete dynamics and measurement model.
    TimedDiscreteSystem system;
    /// @brief Timestamp of the first window node.
    double initial_time{0.0};
    /// @brief Prior state estimate at the start of the window.
    Vector arrival_mean;
    /// @brief Symmetric positive definite arrival covariance in state coordinates.
    Matrix arrival_covariance;
    /// @brief Symmetric positive definite covariance of each transition residual.
    Matrix process_covariance;
    /// @brief Symmetric positive definite covariance of each observed sample.
    Matrix measurement_covariance;
    /// @brief Held inputs with column k driving the transition to node k+1 and its measurement.
    Matrix inputs;
    /// @brief Input present at the first node, required only when that node has a measurement.
    Vector initial_measurement_input;
    /// @brief One optional measurement per node. An empty vector omits all measurements.
    std::vector<std::optional<Vector>> measurements;
    /// @brief Fixed parameter vector in model coordinates.
    Vector parameters;
    /// @brief Optional lower state bounds, with one column per node and negative infinity permitted.
    Matrix lower_state;
    /// @brief Optional upper state bounds, with one column per node and positive infinity permitted.
    Matrix upper_state;
};

/// @brief Estimated window trajectory and local optimization diagnostics.
struct MovingHorizonEstimationResult {
    /// @brief States in time order, including both endpoints. Check complete() before accepting the estimate.
    Matrix states;
    /// @brief Termination status and diagnostics from the local nonlinear optimizer.
    NonlinearProgramResult optimization;
    /// @brief Report the optimizer’s success status.
    /// @return True when this operation has success status.
    bool complete() const noexcept {
        return optimization.complete();
    }
};

/// @brief Minimize half the sum of squared whitened arrival, transition and measurement residuals.
/// The arrival distribution summarizes earlier information. Missing measurement samples
/// omit the corresponding residuals. The optimizer returns a local result.
/// Exactly symmetric coupled two- and three-coordinate covariance blocks
/// additionally require positive exact represented Sylvester minors before any
/// model evaluation, including blocks whose residuals are omitted.
/// @param problem Model, data, covariances and optional state bounds for the window.
/// @param initial_states Optional state guess at each node. Empty repeats the arrival mean before projection.
/// @param options Local nonlinear programming options.
/// @return Node estimates and optimizer diagnostics.
/// @throws std::invalid_argument If the problem data or dimensions are invalid.
MovingHorizonEstimationResult
solve_moving_horizon_estimation(const MovingHorizonEstimationProblem& problem,
                                const Matrix& initial_states = {},
                                const NonlinearProgramOptions& options = {});

} // namespace control_library

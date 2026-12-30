#pragma once

/** @file
 *  @brief Two-point boundary-value problems solved by damped single shooting.
 *  @ingroup cl_simulation
 */

#include <control_library/ode.hpp>

namespace control_library {

/// First-order ODE with a residual that couples its two endpoints.
struct BoundaryValueProblem {
    /// State derivative on the integration interval.
    TimedRhs dynamics;
    /// Residual evaluated with the initial and final states, returning one entry per state.
    std::function<Vector(const Vector&, const Vector&)> boundary_residual;
    /// Finite start of the interval in seconds.
    double initial_time{0};
    /// Finite end of the interval in seconds, strictly greater than initial_time.
    /// A width outside binary64 range may be covered by finite integration steps.
    double final_time{1};
};

/// Integration and damped Newton settings for the shooting solve.
struct BoundaryValueOptions {
    /// Dormand-Prince options, with no events and requested times within the closed interval.
    TimedOdeOptions integration;
    /// Absolute tolerance on the infinity norm of the boundary residual.
    double residual_tolerance{1e-8};
    /// Relative perturbation for the central-difference shooting Jacobian.
    /// If rounding collapses a probe onto the center, use the next representable neighbor.
    /// Unequal valid probes reuse the accepted boundary residual in the guarded
    /// nonuniform three-point correction; no additional shot is required.
    double difference_step{1e-5};
    /// Maximum number of shooting iterations.
    int maximum_iterations{30};
    /// Maximum line-search backtracks in one shooting iteration.
    int maximum_backtracks{20};
};

/// Best retained shot and termination diagnostics.
struct BoundaryValueResult {
    /// Integrated trajectory of the retained shot.
    TimedOdeResult trajectory;
    /// Boundary residual for the retained shot, when available.
    Vector boundary_residual;
    /// Shooting termination status, separate from the trajectory integration status.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic message for unsuccessful termination.
    std::string message;
    /// Number of shooting iterations recorded.
    int iterations{0};
    /// @return True if the boundary residual met the requested tolerance.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/** @brief Solve `g(y(a), y(b)) = 0` for n first-order equations and n boundary constraints.
 *  @param problem Dynamics, boundary residual, and forward integration interval.
 *  @param initial_state_guess Finite nonempty guess for the initial value.
 *  @param options Integration, residual, and damping settings.
 *  @return Trajectory and shooting diagnostics. Check complete() before using the solution.
 *  @note The result depends on the initial guess. Long intervals and trajectories
 *        sensitive to the initial condition can make single shooting ill-conditioned.
 */
BoundaryValueResult solve_boundary_value(const BoundaryValueProblem& problem,
                                         const Vector& initial_state_guess,
                                         const BoundaryValueOptions& options = {});

} // namespace control_library

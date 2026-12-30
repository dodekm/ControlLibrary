#pragma once

/** @file
 *  @brief Adaptive explicit and implicit ODE solvers with time grids and events.
 *  @ingroup cl_simulation
 */

#include <control_library/types.hpp>

#include <functional>
#include <string>
#include <vector>

namespace control_library {

/// Right-hand side `f(t,x)`, returning a finite derivative of the same size as x.
/// Integrators may reuse a previous evaluation at identical time and state.
using TimedRhs = std::function<Vector(double, const Vector&)>;
/// State derivative of the right-hand side, a square matrix evaluated at (t,x).
using TimedJacobian = std::function<Matrix(double, const Vector&)>;

/// Direction of the change in event value in increasing physical time.
enum class ODEEventDirection {
    any,     ///< Accept a crossing in either direction.
    rising,  ///< Accept a change from negative to positive.
    falling  ///< Accept a change from positive to negative.
};
/// Scalar event surface checked at the ends of each accepted integration step.
struct ODEEvent {
    /// Continuous finite event function, with a zero at the desired event.
    /// A bracketed crossing may require up to 60 arithmetic and 64 further
    /// binary64-rank midpoint evaluations inside one accepted step.
    std::function<double(double, const Vector&)> value;
    /// Select which crossing direction to localize.
    ODEEventDirection direction{ODEEventDirection::any};
    /// Stop at this event when true, keeping its localized state.
    bool terminal{false};
};
/// One localized crossing.
struct ODEEventRecord {
    /// Zero-based index into TimedOdeOptions::events.
    Eigen::Index event_index{0};
    /// Localized time in seconds.
    double time{0.0};
    /// State obtained from the step's local interpolant.
    Vector state;
};
/// Error, step, event, and nonlinear iteration settings for a timed ODE solve.
struct TimedOdeOptions {
    /// Positive absolute component of the per-state error scale.
    double absolute_tolerance{1e-9};
    /// Nonnegative relative component of the per-state error scale.
    double relative_tolerance{1e-7};
    /// Initial step magnitude in seconds. Zero selects an interval-based step.
    double initial_step{0.0};
    /// Nonnegative minimum step magnitude in seconds.
    double minimum_step{1e-12};
    /// Maximum step magnitude in seconds. Zero removes the upper cap.
    double maximum_step{0.0};
    /// Maximum number of attempts, including rejected trial steps.
    Eigen::Index maximum_steps{100000};
    /// Additional step endpoints. Nonfinite times and times outside the open interval are ignored.
    std::vector<double> requested_times;
    /// Event surfaces in priority order for simultaneous crossings.
    std::vector<ODEEvent> events;
    /// Positive Newton iteration limit per implicit substep.
    Eigen::Index maximum_newton_iterations{12};
};
/// Accepted trajectory prefix, localized events, and termination diagnostics.
struct TimedOdeResult {
    /// Last accepted state, or initial state if no step was accepted.
    Vector state;
    /// Termination status. Success includes stopping at a terminal event.
    NumericalStatus status{NumericalStatus::success};
    /// Diagnostic text accompanying termination.
    std::string message;
    Eigen::Index accepted_steps{0};     ///< Accepted step count.
    Eigen::Index rejected_steps{0};     ///< Rejected trial step count.
    Eigen::Index newton_iterations{0}; ///< Total Newton iterations for implicit integration.
    /// Time reached in seconds, possibly earlier along the trajectory than the requested endpoint.
    double reached_time{0.0};
    /// Initial time and times of accepted endpoints, in integration order.
    std::vector<double> times;
    /// State at each entry in times.
    std::vector<Vector> states;
    /// Localized events in integration order.
    std::vector<ODEEventRecord> events;
    /// @return True when integration reached its endpoint or stopped at a terminal event.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/** @brief Integrate using the explicit Dormand-Prince 5(4) Runge-Kutta pair.
 *  @param rhs Time-dependent state derivative.
 *  @param initial_state Finite nonempty state at initial_time.
 *  @param initial_time Starting time in seconds.
 *  @param final_time Destination time in seconds. Earlier times run the integration backwards.
 *  @param options Error tolerances, step limits, requested times, and events.
 *  @return Accepted trajectory prefix and status. Event localization uses cubic Hermite interpolation.
 *  @note Use a step cap when crossings can occur close together. Events with no
 *        endpoint sign change can be missed.
 */
TimedOdeResult integrate_dormand_prince(const TimedRhs& rhs, const Vector& initial_state,
                                        double initial_time, double final_time,
                                        const TimedOdeOptions& options = {});

/** @brief Integrate using L-stable backward Euler with adaptive step doubling.
 *  @param rhs Time-dependent state derivative.
 *  @param jacobian Analytic state Jacobian for Newton solves. Empty selects scaled central
 *         differences, using the inward probe if a perturbation exceeds the floating-point range.
 *  @param initial_state Finite nonempty state at initial_time.
 *  @param initial_time Starting time in seconds.
 *  @param final_time Destination time in seconds. Earlier times run the integration backwards.
 *  @param options Error, step, Newton, output, and event settings.
 *  @return Accepted trajectory prefix, events, and termination diagnostics.
 *  @note Unequal representable substeps use the corresponding quadratic
 *        scaling of the full/half difference in the local error estimate.
 *        If no interior clock tick is representable, a forward/backward Euler
 *        companion discrepancy estimates local error without step doubling.
 *        A failed finite Newton stage retries a strictly smaller legal time
 *        interval without committing its provisional state. Invalid Jacobians
 *        or callback errors remain failures.
 */
TimedOdeResult integrate_implicit_euler(const TimedRhs& rhs, const TimedJacobian& jacobian,
                                        const Vector& initial_state, double initial_time,
                                        double final_time, const TimedOdeOptions& options = {});


/** @brief Integrate using a two-stage, second-order L-stable SDIRK method.
 *  @param rhs Time-dependent state derivative.
 *  @param jacobian Analytic state Jacobian; empty selects the finite-difference fallback.
 *  @param initial_state Finite nonempty state at initial_time.
 *  @param initial_time Starting time, in seconds.
 *  @param final_time Destination time; earlier values integrate backwards.
 *  @param options Error, step, Newton, output, and event settings.
 *  @return Accepted trajectory prefix, events and termination diagnostics.
 *  @note Step doubling estimates local error and retains the two-half-step result.
 *        If the clock cannot represent a midpoint, a first-order companion
 *        provides a lower-order estimate instead. Finite Newton failures
 *        are retried with a smaller step; invalid Jacobians and throwing
 *        callbacks terminate with the last accepted trajectory. L-stability
 *        is not a guarantee of nonnegative concentrations or states.
 */
TimedOdeResult integrate_sdirk2(const TimedRhs& rhs, const TimedJacobian& jacobian,
                                const Vector& initial_state, double initial_time,
                                double final_time, const TimedOdeOptions& options = {});

} // namespace control_library

#pragma once

/** @file
 *  @brief Finite-mode ODE simulation with guard surfaces and state resets.
 *  @ingroup cl_simulation
 */

#include <control_library/ode.hpp>

#include <cstddef>
#include <functional>

namespace control_library {

/// Transition from a source mode to a target mode at a guard surface.
struct HybridGuard {
    /// Finite scalar guard function whose zero defines the surface.
    std::function<double(double, const Vector&)> value;
    /// Crossing direction in increasing physical time.
    ODEEventDirection direction{ODEEventDirection::any};
    /// Zero-based index of the mode entered after the reset.
    std::size_t target_mode{};
    /// Map from time and pre-reset state to a finite post-reset state of the same dimension.
    std::function<Vector(double, const Vector&)> reset;
};

/// Continuous dynamics and outgoing transitions for one mode.
struct HybridMode {
    /// ODE followed while the mode is active.
    TimedRhs dynamics;
    /// Outgoing guards, ordered by priority when event times tie exactly.
    std::vector<HybridGuard> guards;
};

/// Collection of modes sharing a continuous state dimension.
struct TimedHybridSystem {
    /// Modes indexed by the initial mode and guard targets.
    std::vector<HybridMode> modes;
};

/// Policy for a trajectory starting on a guard surface.
enum class HybridInitialGuardPolicy {
    ignore, ///< Start by following the initial mode dynamics.
    fire    ///< Apply the first guard within the initial value tolerance, irrespective of direction.
};

/// ODE integration and initial guard settings for hybrid simulation.
struct HybridSimulationOptions {
    /// Options for each continuous segment. Mode guards replace the event list.
    TimedOdeOptions ode;
    /// Total reset budget, including multiple resets at the same time.
    Eigen::Index maximum_resets{1000};
    /// Nonnegative value tolerance for testing an initial guard under the fire policy.
    double guard_value_tolerance{1e-10};
    /// Policy for testing guards at the starting state.
    HybridInitialGuardPolicy initial_guard_policy{HybridInitialGuardPolicy::ignore};
};

/// One discrete reset at a guard crossing or surface.
struct HybridResetRecord {
    /// Reset time in seconds.
    double time{};
    /// Zero-based guard index in from_mode.
    std::size_t guard_index{};
    std::size_t from_mode{}; ///< Mode before the reset.
    std::size_t to_mode{};   ///< Mode after the reset.
    /// State immediately before the reset.
    Vector left_state;
    /// State immediately after the reset.
    Vector right_state;
};

/// Continuous trajectory prefix and discrete transition records.
struct HybridSimulationResult {
    /// Most recently accepted continuous state, including any completed reset.
    Vector state;
    /// Active mode at termination.
    std::size_t mode{};
    /// Time of the last retained state in seconds.
    double reached_time{};
    /// Simulation termination status.
    NumericalStatus status{NumericalStatus::success};
    /// Diagnostic message if the trajectory could not be completed.
    std::string message;
    Eigen::Index resets{};         ///< Total number of completed resets.
    Eigen::Index accepted_steps{}; ///< Accepted ODE steps across the continuous segments.
    Eigen::Index rejected_steps{}; ///< Rejected ODE steps across the continuous segments.
    /// Sample times, with repeated times at discontinuous resets.
    std::vector<double> times;
    /// Continuous state at each entry in times.
    std::vector<Vector> states;
    /// Active mode for each retained time and state pair.
    std::vector<std::size_t> modes;
    /// Discrete transitions in simulation order.
    std::vector<HybridResetRecord> events;
    /// @return True when the requested simulation terminated successfully.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/** @brief Simulate piecewise continuous dynamics with instantaneous guard resets.
 *  @param system Modes and guards with compatible state dimensions.
 *  @param initial_mode Zero-based index of the active mode at the start.
 *  @param initial_state Finite nonempty starting state.
 *  @param initial_time Starting time in seconds.
 *  @param final_time Destination time in seconds.
 *  @param options Integration and reset settings.
 *  @return Accepted trajectory prefix and status, including a failure when the reset budget is exhausted.
 *  @note Immediately after a reset, a directed zero guard needs a strictly signed
 *        local flow probe. A flat probe is not a directed crossing. An any-direction
 *        zero guard can still fire immediately. Guard directions are defined in
 *        physical time. Reset callbacks encode
 *        the transition to apply when encountered. Reversing the time interval
 *        does not compute inverse resets or reverse the mode graph.
 */
HybridSimulationResult simulate_hybrid_system(const TimedHybridSystem& system,
                                              std::size_t initial_mode, const Vector& initial_state,
                                              double initial_time, double final_time,
                                              const HybridSimulationOptions& options = {});

} // namespace control_library

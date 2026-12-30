#include <control_library/hybrid_simulation.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace control_library {
namespace {

void append_state(HybridSimulationResult& r, double t, const Vector& x, std::size_t mode) {
    r.times.push_back(t);
    r.states.push_back(x);
    r.modes.push_back(mode);
    r.state = x;
    r.mode = mode;
    r.reached_time = t;
}

bool valid_state(const Vector& x, Eigen::Index dimension) {
    return x.size() == dimension && x.allFinite();
}

std::optional<std::size_t> zero_guard(const HybridMode& mode, double t, const Vector& x,
                                      double tolerance, double integration_direction,
                                      bool respect_direction) {
    std::optional<Vector> probe_state;
    double probe_time = t;
    for (std::size_t i = 0; i < mode.guards.size(); ++i) {
        const auto& guard = mode.guards[i];
        const double value = guard.value(t, x);
        if (!std::isfinite(value))
            throw std::runtime_error("Guard returned a nonfinite value");
        if (std::abs(value) > tolerance)
            continue;
        if (respect_direction && guard.direction != ODEEventDirection::any) {
            if (!probe_state) {
                const Vector flow = mode.dynamics(t, x);
                if (!valid_state(flow, x.size()))
                    throw std::runtime_error("Mode dynamics returned an invalid state derivative");
                // The probe is local in elapsed time, not proportional to the
                // absolute clock origin. Epoch-valued times otherwise produce
                // probes seconds or years away and can reverse a curved guard's
                // local crossing sign. If the nominal step is absorbed, advance
                // by one representable time in the requested direction.
                const double nominal = std::sqrt(std::numeric_limits<double>::epsilon());
                probe_time = t + integration_direction * nominal;
                if (probe_time == t)
                    probe_time = std::nextafter(t, std::copysign(
                        std::numeric_limits<double>::infinity(), integration_direction));
                if (!std::isfinite(probe_time))
                    throw std::runtime_error("Directed guard probe is outside the finite range");
                const double elapsed = probe_time - t;
                // Every directed guard at this same surface observes the same
                // flow probe. Compute and allocate the perturbation only once.
                probe_state.emplace(x + elapsed * flow);
                if (!probe_state->allFinite()) {
                    // A product can overflow before cancellation with x even
                    // if the exact linearized probe state is representable.
                    for (Eigen::Index k = 0; k < x.size(); ++k)
                        (*probe_state)(k) = std::fma(elapsed, flow(k), x(k));
                    if (!probe_state->allFinite())
                        throw std::runtime_error("Directed guard probe is outside the finite range");
                }
            }
            const double probe_value = guard.value(probe_time, *probe_state);
            if (!std::isfinite(probe_value))
                throw std::runtime_error("Guard returned a nonfinite probe value");
            const double oriented_change = integration_direction * (probe_value - value);
            // A flat or unresolved probe is not evidence of a directed crossing.
            // Otherwise a stationary surface can trigger an artificial reset chain.
            if (guard.direction == ODEEventDirection::rising && oriented_change <= 0.0)
                continue;
            if (guard.direction == ODEEventDirection::falling && oriented_change >= 0.0)
                continue;
        }
        return i; // stable lowest-index tie break
    }
    return std::nullopt;
}

void count(const TimedOdeResult& ode, HybridSimulationResult& result) {
    result.accepted_steps += ode.accepted_steps;
    result.rejected_steps += ode.rejected_steps;
}

} // namespace

HybridSimulationResult simulate_hybrid_system(const TimedHybridSystem& system,
                                              std::size_t initial_mode, const Vector& initial_state,
                                              double initial_time, double final_time,
                                              const HybridSimulationOptions& options) {
    HybridSimulationResult result;
    result.state = initial_state;
    result.mode = initial_mode;
    result.reached_time = initial_time;
    if (system.modes.empty() || initial_mode >= system.modes.size() || initial_state.size() == 0 ||
        !initial_state.allFinite() || !std::isfinite(initial_time) || !std::isfinite(final_time) ||
        options.maximum_resets < 0 || !std::isfinite(options.guard_value_tolerance) ||
        options.guard_value_tolerance < 0) {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Invalid hybrid simulation inputs or options";
        return result;
    }
    const Eigen::Index dimension = initial_state.size();
    for (const auto& mode : system.modes) {
        if (!mode.dynamics) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Every hybrid mode requires a dynamics callback";
            return result;
        }
        for (const auto& guard : mode.guards) {
            if (!guard.value || !guard.reset || guard.target_mode >= system.modes.size()) {
                result.status = NumericalStatus::numerical_failure;
                result.message = "Hybrid guard callback or target mode is invalid";
                return result;
            }
        }
    }
    append_state(result, initial_time, initial_state, initial_mode);
    const double direction = final_time >= initial_time ? 1.0 : -1.0;

    auto apply_reset = [&](std::size_t guard_index) -> bool {
        const HybridGuard& guard = system.modes[result.mode].guards[guard_index];
        if (result.resets >= options.maximum_resets) {
            result.status = NumericalStatus::max_iterations;
            result.message = "Maximum reset count reached; hybrid progression is unresolved";
            return false;
        }
        const std::size_t from = result.mode;
        const Vector left = result.state;
        Vector right;
        try {
            right = guard.reset(result.reached_time, left);
        } catch (...) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Hybrid reset callback failed";
            return false;
        }
        if (!valid_state(right, dimension)) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Hybrid reset returned an invalid state";
            return false;
        }
        const std::size_t to = guard.target_mode;
        result.events.push_back({result.reached_time, guard_index, from, to, left, right});
        ++result.resets;
        result.mode = to;
        append_state(result, result.reached_time, right, to);
        return true;
    };

    try {
        TimedOdeOptions ode_options = options.ode;
        ode_options.events.clear();
        bool apply_initial = options.initial_guard_policy == HybridInitialGuardPolicy::fire;
        bool first_iteration = true;
        bool force_surface_check = false;
        while (direction * (final_time - result.reached_time) > 0 || first_iteration ||
               force_surface_check) {
            first_iteration = false;
            force_surface_check = false;
            const auto& mode = system.modes[result.mode];
            const bool at_initial_time =
                result.events.empty() && result.reached_time == initial_time;
            if (apply_initial || !at_initial_time) {
                const auto active = zero_guard(mode, result.reached_time, result.state,
                                               apply_initial ? options.guard_value_tolerance : 0.0,
                                               direction, !apply_initial);
                if (active) {
                    if (!apply_reset(*active))
                        return result;
                    apply_initial = false;
                    force_surface_check = true;
                    continue;
                }
            }
            apply_initial = false;
            if (direction * (final_time - result.reached_time) <= 0)
                break;

            const auto& active_mode = system.modes[result.mode];
            ode_options.events.clear();
            for (const auto& guard : active_mode.guards)
                ode_options.events.push_back({guard.value, guard.direction, true});
            const auto path = integrate_dormand_prince(
                active_mode.dynamics, result.state, result.reached_time, final_time, ode_options);
            count(path, result);
            // Retain every accepted state even if the next step exhausted the budget.
            for (std::size_t k = 1; k < path.times.size(); ++k)
                append_state(result, path.times[k], path.states[k], result.mode);
            if (!path.complete()) {
                result.status = path.status;
                result.message = path.message.empty()
                                     ? "ODE progression failed while resolving hybrid guards"
                                     : path.message;
                return result;
            }
            if (path.events.empty())
                return result;
            const std::size_t index = static_cast<std::size_t>(path.events.front().event_index);
            if (index >= active_mode.guards.size()) {
                result.status = NumericalStatus::numerical_failure;
                result.message = "ODE solver returned an invalid guard index";
                return result;
            }
            const double event_time = path.events.front().time;
            const Vector left = path.events.front().state;
            // The chosen path already ends at the left-limit state at its localized root.
            result.state = left;
            result.reached_time = event_time;
            if (!apply_reset(index))
                return result;
            force_surface_check = true;
        }
    } catch (const std::exception& e) {
        result.status = NumericalStatus::numerical_failure;
        result.message = e.what();
    } catch (...) {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Hybrid simulation callback failed";
    }
    return result;
}

} // namespace control_library

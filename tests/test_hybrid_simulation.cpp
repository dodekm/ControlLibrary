#include <control_library/hybrid_simulation.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
constexpr double gravity = 9.81, restitution = 0.8;

void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void near(double value, double expected, double tolerance, const char* message) {
    check(std::isfinite(value) && std::abs(value - expected) <= tolerance, message);
}
Vector state2(double a, double b) {
    Vector x(2);
    x << a, b;
    return x;
}
Vector state1(double a) {
    Vector x(1);
    x << a;
    return x;
}
} // namespace

int main() {
    // Distinct early guards on a wide accepted step must not become an
    // artificial tie and invoke the reset of the later declared transition.
    for (double dir : {1.0, -1.0}) {
        HybridMode start, late, early;
        start.dynamics = late.dynamics = early.dynamics = [](double, const Vector&) {
            return state1(0.0);
        };
        const double first = dir*0x1p-100, second = dir*0x1p-99;
        start.guards = {
            {[=](double t, const Vector&) { return t - second; }, ODEEventDirection::rising, 1,
             [](double, const Vector&) { return state1(1.0); }},
            {[=](double t, const Vector&) { return t - first; }, ODEEventDirection::rising, 2,
             [](double, const Vector&) { return state1(2.0); }}};
        HybridSimulationOptions wide;
        wide.ode.initial_step = wide.ode.maximum_step = 1.0;
        wide.ode.minimum_step = 0.0;
        const auto hit = simulate_hybrid_system({{start, late, early}}, 0, state1(0.0), 0.0, dir, wide);
        check(hit.complete() && hit.events.size() == 1 && hit.events[0].guard_index == 1 &&
                  hit.events[0].time == first && hit.mode == 2 && hit.state(0) == 2.0 &&
                  hit.reached_time == dir, "Distinct early guards preserve time ordering");
    }

    HybridGuard impact;
    impact.value = [](double, const Vector& x) { return x(0); };
    impact.direction = ODEEventDirection::falling;
    impact.target_mode = 0;
    impact.reset = [](double, const Vector& x) {
        Vector y = x;
        y(0) = 0;
        y(1) = -restitution * x(1);
        return y;
    };
    HybridMode ball;
    ball.dynamics = [](double, const Vector& x) { return state2(x(1), -gravity); };
    ball.guards = {impact};
    HybridSimulationOptions options;
    options.ode.absolute_tolerance = 1e-11;
    options.ode.relative_tolerance = 1e-10;
    const auto bounce = simulate_hybrid_system({{ball}}, 0, state2(1, 0), 0, 1.0, options);
    const double first_impact = std::sqrt(2.0 / gravity);
    check(bounce.complete() && bounce.events.size() == 1,
          "Bouncing-ball simulation has one impact");
    near(bounce.events[0].time, first_impact, 2e-8, "Closed-form first impact time");
    near(bounce.events[0].left_state(0), 0, 2e-9, "Ball left-limit height at impact");
    near(bounce.events[0].right_state(1), restitution * std::sqrt(2.0 * gravity), 2e-7,
         "Reset applies restitution");
    bool duplicate_reset_time = false;
    for (std::size_t i = 1; i < bounce.times.size(); ++i)
        duplicate_reset_time = duplicate_reset_time || (bounce.times[i] == bounce.times[i - 1] &&
                                                        std::abs(bounce.states[i](0)) < 1e-10 &&
                                                        std::abs(bounce.states[i - 1](0)) < 1e-10);
    check(duplicate_reset_time, "Trajectory records both sides of reset at identical time");

    // Thermostat: heat from 20 to 22, cool to 18, then heat again.
    HybridMode heating, cooling;
    heating.dynamics = [](double, const Vector&) { return state1(1.0); };
    cooling.dynamics = [](double, const Vector&) { return state1(-1.0); };
    HybridGuard hot, cold;
    hot.value = [](double, const Vector& x) { return x(0) - 22.0; };
    hot.direction = ODEEventDirection::rising;
    hot.target_mode = 1;
    hot.reset = [](double, const Vector& x) { return x; };
    cold.value = [](double, const Vector& x) { return x(0) - 18.0; };
    cold.direction = ODEEventDirection::falling;
    cold.target_mode = 0;
    cold.reset = [](double, const Vector& x) { return x; };
    heating.guards = {hot};
    cooling.guards = {cold};
    const auto thermostat =
        simulate_hybrid_system({{heating, cooling}}, 0, state1(20), 0, 7, options);
    check(thermostat.complete() && thermostat.events.size() == 2,
          "Thermostat switches modes twice");
    near(thermostat.events[0].time, 2, 1e-8, "Heating threshold time");
    near(thermostat.events[1].time, 6, 1e-8, "Cooling threshold time");
    check(thermostat.events[0].from_mode == 0 && thermostat.events[0].to_mode == 1 &&
              thermostat.events[1].from_mode == 1 && thermostat.events[1].to_mode == 0,
          "Thermostat mode sequence");

    // Exactly simultaneous guards resolve in declaration order.
    HybridMode tie_source, tie_a, tie_b;
    tie_source.dynamics = [](double, const Vector&) { return state1(1.0); };
    tie_a.dynamics = tie_b.dynamics = [](double, const Vector&) { return state1(0.0); };
    HybridGuard ga, gb;
    ga.value = gb.value = [](double, const Vector& x) { return x(0) - 1.0; };
    ga.direction = gb.direction = ODEEventDirection::rising;
    ga.target_mode = 1;
    gb.target_mode = 2;
    ga.reset = gb.reset = [](double, const Vector& x) { return x; };
    tie_source.guards = {ga, gb};
    const auto tied =
        simulate_hybrid_system({{tie_source, tie_a, tie_b}}, 0, state1(0), 0, 2, options);
    check(tied.complete() && tied.events.size() == 1 && tied.events[0].guard_index == 0 &&
              tied.events[0].to_mode == 1,
          "Simultaneous guard priority is deterministic");

    // A small tie can hide an unstable sort that reorders larger groups.
    tie_source.guards.assign(32, gb);
    tie_source.guards[0] = ga;
    const auto many =
        simulate_hybrid_system({{tie_source, tie_a, tie_b}}, 0, state1(0), 0, 2, options);
    check(many.complete() && many.events.size() == 1 && many.events[0].guard_index == 0 &&
              many.mode == 1,
          "The first of 32 simultaneous guards has priority");

    HybridSimulationOptions limited;
    limited.ode.initial_step = 0.125;
    limited.ode.maximum_steps = 1;
    const auto partial = simulate_hybrid_system({{tie_source, tie_a, tie_b}}, 0, state1(0), 0, 2,
                                                limited);
    check(partial.status == NumericalStatus::max_iterations && partial.accepted_steps == 1 &&
              partial.times.size() == 2 && partial.reached_time == 0.125 &&
              partial.times.back() == partial.reached_time && partial.modes.back() == 0,
          "Work limit preserves the last accepted mode sample");
    near(partial.state[0], 0.125, 1e-14, "Work limit preserves the last accepted state");

    // Explicit initial firing can cycle forever; reset budget stops without pretending to finish.
    HybridGuard cycle;
    cycle.value = [](double, const Vector& x) { return x(0); };
    cycle.target_mode = 0;
    cycle.reset = [](double, const Vector& x) { return x; };
    HybridMode stuck;
    stuck.dynamics = [](double, const Vector&) { return state1(0); };
    stuck.guards = {cycle};
    options.initial_guard_policy = HybridInitialGuardPolicy::fire;
    options.maximum_resets = 3;
    const auto chatter = simulate_hybrid_system({{stuck}}, 0, state1(0), 0, 1, options);
    check(chatter.status == NumericalStatus::max_iterations && chatter.resets == 3 &&
              chatter.reached_time == 0,
          "Immediate self-cycle ends at explicit reset limit");
    // After reset, a directed zero guard requires strictly signed motion.
    // In particular a clamp/hold state must not create artificial chatter.
    HybridMode timer, hold, done;
    timer.dynamics = [](double, const Vector&) { return state1(1.0); };
    timer.guards = {{[](double t, const Vector&) { return t - 0.5; },
                     ODEEventDirection::rising, 1,
                     [](double, const Vector&) { return state1(0.0); }}};
    done.dynamics = [](double, const Vector&) { return state1(0.0); };
    HybridSimulationOptions directed;
    directed.ode.initial_step = 0.5;
    directed.maximum_resets = 4;
    for (bool reverse : {false, true}) {
        for (auto sense : {ODEEventDirection::rising, ODEEventDirection::falling,
                           ODEEventDirection::any}) {
            for (double velocity : {-1.0, 0.0, 1.0}) {
                hold.dynamics = [velocity](double, const Vector&) { return state1(velocity); };
                hold.guards = {{[](double, const Vector& x) { return x[0]; }, sense, 2,
                                [](double, const Vector&) { return state1(2.0); }}};
                const double t0 = reverse ? 1.0 : 0.0, tf = reverse ? 0.0 : 1.0;
                const auto resolved = simulate_hybrid_system({{timer, hold, done}}, 0, state1(0.0),
                                                               t0, tf, directed);
                const bool fire = sense == ODEEventDirection::any ||
                                  (sense == ODEEventDirection::rising && velocity > 0.0) ||
                                  (sense == ODEEventDirection::falling && velocity < 0.0);
                check(resolved.complete() && resolved.reached_time == tf &&
                          resolved.resets == (fire ? 2 : 1) &&
                          resolved.mode == (fire ? 2u : 1u),
                      "Post-reset directional guard uses strict physical-time sign");
                near(resolved.state[0], fire ? 2.0 : (tf - 0.5) * velocity, 2e-14,
                     "Post-reset directional guard preserves the expected trajectory");
                if (fire)
                    near(resolved.events[1].time, 0.5, 1e-14, "Second reset is immediate");
            }
        }
    }

    // A stationary directed self-reset previously consumed the entire budget.
    hold.dynamics = [](double, const Vector&) { return state1(0.0); };
    for (auto sense : {ODEEventDirection::rising, ODEEventDirection::falling}) {
        hold.guards = {{[](double, const Vector& x) { return x[0]; }, sense, 1,
                        [](double, const Vector& x) { return x; }}};
        const auto stationary = simulate_hybrid_system({{timer, hold}}, 0, state1(0.0),
                                                        0.0, 1.0, directed);
        check(stationary.complete() && stationary.resets == 1 && stationary.reached_time == 1.0,
              "Stationary directed self-guard must not exhaust the reset budget");
    }

    // An explicitly fired initial guard is independent of flow direction.
    timer.dynamics = [](double, const Vector&) { return state1(-1.0); };
    timer.guards = {{[](double, const Vector& x) { return x[0]; },
                     ODEEventDirection::rising, 1,
                     [](double, const Vector&) { return state1(0.0); }}};
    directed.initial_guard_policy = HybridInitialGuardPolicy::fire;
    hold.guards.clear();
    const auto explicit_initial = simulate_hybrid_system({{timer, hold}}, 0, state1(0.0),
                                                          0.0, 0.0, directed);
    check(explicit_initial.complete() && explicit_initial.resets == 1 &&
              explicit_initial.mode == 1,
          "Explicit initial firing remains independent of direction");

    // Guard callback arguments must stay finite, even in a local flow probe.
    const double limit = std::numeric_limits<double>::max();
    timer.guards[0].reset = [limit](double, const Vector&) { return state1(limit); };
    hold.dynamics = [limit](double, const Vector&) { return state1(limit); };
    bool invalid_probe = false;
    hold.guards = {{[&](double t, const Vector& x) {
                        invalid_probe = invalid_probe || !std::isfinite(t) || !x.allFinite();
                        return 0.0;
                    },
                    ODEEventDirection::rising, 1,
                    [](double, const Vector& x) { return x; }}};
    const auto unrepresentable =
        simulate_hybrid_system({{timer, hold}}, 0, state1(0.0), 0.0, 0.0, directed);
    check(unrepresentable.status == NumericalStatus::numerical_failure && !invalid_probe &&
              unrepresentable.resets == 1 && unrepresentable.state[0] == limit,
          "An out-of-range directional probe retains the last valid reset state");

    // The local directional time probe can also overflow independently.
    timer.guards[0].reset = [](double, const Vector&) { return state1(0.0); };
    hold.dynamics = [](double, const Vector&) { return state1(0.0); };
    const auto time_range =
        simulate_hybrid_system({{timer, hold}}, 0, state1(0.0), limit, limit, directed);
    check(time_range.status == NumericalStatus::numerical_failure && !invalid_probe &&
              time_range.resets == 1 && time_range.reached_time == limit,
          "An out-of-range time probe must not call the guard with infinity");

    // Translating the time origin must not turn a genuinely rising local
    // guard into a falling one. At an epoch of 1e9 the previous probe jumped
    // about 14.9 seconds, beyond the next zero of x(1-x^2).
    for (double origin : {0.0, 1.0e9, -1.0e9}) {
        for (bool reverse : {false,true}) {
            for (int kind = 0; kind < 3; ++kind) {
                HybridMode initial, local, finished;
                initial.dynamics = [](double, const Vector&) { return state1(0.0); };
                initial.guards = {{[](double, const Vector&) { return 0.0; },
                                   ODEEventDirection::any, 1,
                                   [](double, const Vector&) { return state1(0.0); }}};
                local.dynamics = [](double, const Vector&) { return state1(1.0); };
                bool finite_probe = true;
                local.guards = {{[&, origin, kind](double t, const Vector& x) {
                    finite_probe = finite_probe && std::isfinite(t) && x.allFinite();
                    const double elapsed = t - origin;
                    if (kind == 0) return x(0) * (1.0 - x(0)*x(0));
                    if (kind == 1) return elapsed * (1.0 - elapsed*elapsed);
                    // The Euler state increment must use the *actual*
                    // elapsed time, not the nominal pre-rounding step.
                    return x(0) - 0.75 * elapsed;
                }, ODEEventDirection::rising, 2,
                [](double, const Vector&) { return state1(7.0); }}};
                finished.dynamics = [](double, const Vector&) { return state1(0.0); };
                auto local_options = directed;
                local_options.ode.initial_step = 0.125;
                const double destination = origin + (reverse ? -0.125 : 0.125);
                const auto shifted = simulate_hybrid_system({{initial,local,finished}}, 0,
                                                            state1(0.0), origin, destination,
                                                            local_options);
                check(shifted.complete() && shifted.reached_time == destination && finite_probe &&
                          shifted.mode == 2 && shifted.resets == 2 && shifted.events.size() == 2 &&
                          shifted.events[1].time == origin && shifted.state[0] == 7.0,
                      "Post-reset directed guard must classify local flow independently of clock origin");
            }
        }
    }

    // Multiple simultaneous zero guards still reuse one flow evaluation and
    // preserve guard declaration priority. Every probe callback sees the
    // same state and time, while direction rejects the earlier guards.
    {
        std::size_t flow_calls = 0, guard_calls = 0;
        HybridMode initial, local, finished;
        initial.dynamics = [](double, const Vector&) { return state1(0.0); };
        initial.guards = {{[](double, const Vector&) { return 0.0; }, ODEEventDirection::any, 1,
                           [](double, const Vector&) { return state1(0.0); }}};
        local.dynamics = [&](double, const Vector&) { ++flow_calls; return state1(1.0); };
        const HybridGuard falling{[&](double, const Vector& x) { ++guard_calls; return x(0); },
                                  ODEEventDirection::falling, 2,
                                  [](double, const Vector&) { return state1(7.0); }};
        local.guards.assign(128, falling);
        local.guards.push_back(falling);
        local.guards.back().direction = ODEEventDirection::rising;
        finished.dynamics = [](double, const Vector&) { return state1(0.0); };
        const auto shifted = simulate_hybrid_system({{initial,local,finished}}, 0,
                                                     state1(0.0), 0.0, 0.0, directed);
        check(shifted.complete() && shifted.resets == 2 && shifted.mode == 2 &&
                  shifted.events[1].guard_index == 128 && shifted.state[0] == 7.0 &&
                  flow_calls == 1 && guard_calls == 258,
              "All simultaneous directed guards share one flow and keep stable priority");
    }

    // The representable neighbor of max is legal even though a probe scaled
    // by abs(time) would overflow. The local state probe is finite: the guard
    // compares only the sign of a very small flow in a bounded coordinate.
    {
        const double origin = std::nextafter(limit, 0.0);
        const double duration = limit - origin;
        HybridMode initial, local, finished;
        initial.dynamics = [](double, const Vector&) { return state1(0.0); };
        initial.guards = {{[](double, const Vector&) { return 0.0; }, ODEEventDirection::any, 1,
                           [](double, const Vector&) { return state1(0.0); }}};
        local.dynamics = [duration](double, const Vector&) { return state1(1.0 / duration); };
        local.guards = {{[](double, const Vector& x) { return x(0); }, ODEEventDirection::rising, 2,
                         [](double, const Vector&) { return state1(7.0); }}};
        finished.dynamics = [](double, const Vector&) { return state1(0.0); };
        // Zero remaining duration isolates the immediate surface resolution.
        const auto shifted = simulate_hybrid_system({{initial,local,finished}},0,state1(0.0),
                                                     origin,origin,directed);
        check(shifted.complete() && shifted.mode == 2 && shifted.resets == 2 &&
                  shifted.reached_time == origin && shifted.state[0] == 7.0,
              "Finite representable neighbor resolves a local directed guard");

        // The intermediate product (2^971 * 2^53) is 2^1024, but
        // the fused linearized probe from -2^1023 reaches +2^1023.
        initial.guards[0].reset = [](double, const Vector&) { return state1(-0x1p1023); };
        local.dynamics = [](double, const Vector&) { return state1(0x1p53); };
        bool finite_state = true;
        local.guards[0].value = [&](double, const Vector& x) {
            finite_state = finite_state && x.allFinite();
            return x(0) / 0x1p1023 + 1.0;
        };
        const auto cancelled = simulate_hybrid_system({{initial,local,finished}}, 0,
                                                         state1(0.0), origin, origin, directed);
        check(cancelled.complete() && cancelled.resets == 2 && cancelled.mode == 2 &&
                  cancelled.reached_time == origin && cancelled.state[0] == 7.0 && finite_state,
              "Finite directed probe despite unrepresentable intermediate product");
    }

}

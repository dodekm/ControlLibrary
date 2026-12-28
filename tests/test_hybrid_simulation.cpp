#include <control_library/hybrid_simulation.hpp>

#include <cmath>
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
}

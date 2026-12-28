#include <control_library/continuous_nmpc.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

Vector scalar(double value) { return Vector::Constant(1, value); }
Matrix coefficient(double value) { return Matrix::Constant(1, 1, value); }

void check(bool valid, const char* message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

StageObjectiveEvaluation quadratic(double, const Vector& state, const Vector& input) {
    return {0.5 * (state.squaredNorm() + input.squaredNorm()), state, input};
}

void test_held_interval() {
    TimedContinuousSystem system;
    system.state_dimension = system.input_dimension = system.parameter_dimension = 1;
    system.dynamics.value = [](double, const Vector& x, const Vector& u, const Vector& p) -> Vector {
        return x + u + p;
    };
    system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{coefficient(1), coefficient(1), coefficient(1)};
    };
    const TimedOperatingPoint initial{2.25, scalar(1), scalar(0.25), scalar(-0.125)};
    const double h = 0.8, a = 1.125, b = 0.125;
    const double i1 = std::expm1(h), i2 = 0.5 * std::expm1(2.0 * h);
    const double expected_state = a * std::exp(h) - b;
    const double expected_cost = 0.5 * (a*a*i2 - 2*a*b*i1 + (b*b + 0.25*0.25)*h);
    const double expected_cx = a * i2 - b * i1;
    const double expected_cu = a * i2 - (a+b)*i1 + (b+0.25)*h;
    const auto coarse = integrate_held_interval(system, initial, h, 4, quadratic);
    const auto fine = integrate_held_interval(system, initial, h, 16, quadratic);
    const auto error = [&](const ContinuousIntervalEvaluation& result) {
        return std::abs(result.transition.value(0) - expected_state) +
               std::abs(result.integrated_cost.value - expected_cost);
    };
    check(error(fine) < error(coarse) / 100, "State and quadrature converge as the RK4 grid is refined");
    near(fine.transition.value(0), expected_state, 4e-7, "Held-input flow");
    near(fine.transition.jacobian.state(0, 0), std::exp(h), 4e-7, "Held-input state derivative");
    near(fine.transition.jacobian.input(0, 0), i1, 4e-7, "Held-input control derivative");
    near(fine.transition.jacobian.parameters(0, 0), i1, 4e-7, "Held-input parameter derivative");
    near(fine.integrated_cost.value, expected_cost, 2e-6, "Integrated running cost");
    near(fine.integrated_cost.state_gradient(0), expected_cx, 3e-6, "Integrated state gradient");
    near(fine.integrated_cost.input_gradient(0), expected_cu, 3e-6, "Integrated input gradient");

    system.dynamics.value = [](double t, const Vector&, const Vector& u, const Vector&) -> Vector {
        return t * u;
    };
    system.dynamics.jacobian = [](double t, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{coefficient(0), coefficient(t), coefficient(0)};
    };
    const auto timed = integrate_held_interval(system, initial, 0.5, 2);
    near(timed.transition.value(0), 1.3125, 1e-14, "RK4 uses the physical stage times");
    near(timed.transition.jacobian.input(0, 0), 1.25, 1e-14, "Time-dependent control derivative");
}

void test_stiff_held_interval() {
    TimedContinuousSystem system;
    system.state_dimension = system.input_dimension = 1;
    system.dynamics.value = [](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return 500.0 * (u - x);
    };
    system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{coefficient(-500), coefficient(500), Matrix(1, 0)};
    };
    const TimedOperatingPoint initial{0.75, scalar(0.25), scalar(1), {}};
    const double duration = 0.2;
    constexpr Eigen::Index steps = 4;
    const auto implicit = integrate_held_interval(system, initial, duration, steps, quadratic,
                                                  {HeldInputIntegrator::backward_euler});
    double weight = 1.0, cost = 0.0, state_cost_gradient = 0.0, input_cost_gradient = 0.0;
    for (Eigen::Index k = 0; k < steps; ++k) {
        weight /= 26.0;
        const double state = 1.0 - 0.75 * weight;
        cost += 0.025 * (state * state + 1.0);
        state_cost_gradient += 0.05 * state * weight;
        input_cost_gradient += 0.05 * (state * (1.0 - weight) + 1.0);
    }
    near(implicit.transition.value(0), 1.0 - 0.75 * weight, 5e-14, "Backward Euler stiff state");
    near(implicit.transition.jacobian.state(0, 0), weight, 5e-14, "Backward Euler state derivative");
    near(implicit.transition.jacobian.input(0, 0), 1.0 - weight, 5e-14, "Backward Euler input derivative");
    near(implicit.integrated_cost.value, cost, 5e-14, "Backward Euler cost quadrature");
    near(implicit.integrated_cost.state_gradient(0), state_cost_gradient, 5e-14, "Backward Euler cost state derivative");
    near(implicit.integrated_cost.input_gradient(0), input_cost_gradient, 5e-14, "Backward Euler cost input derivative");
    const auto explicit_step = integrate_held_interval(system, initial, duration, steps);
    const double exact = 1.0 - 0.75 * std::exp(-100.0);
    check(std::abs(implicit.transition.value(0) - exact) < 2e-6 &&
              std::abs(explicit_step.transition.value(0) - exact) > 1e4,
          "Backward Euler is stable on the stiff grid where RK4 lies outside its stability region");
}

ContinuousShootingProblem integrator() {
    ContinuousShootingProblem p;
    p.system.state_dimension = p.system.input_dimension = 1;
    p.system.dynamics.value = [](double, const Vector&, const Vector& u, const Vector&) { return u; };
    p.system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{coefficient(0), coefficient(1), Matrix(1, 0)};
    };
    p.sample_time = 0.5;
    p.horizon = 2;
    p.initial_state = scalar(0);
    p.running_cost = [](double, const Vector&, const Vector& u) {
        return StageObjectiveEvaluation{0.5 * u.squaredNorm(), scalar(0), u};
    };
    p.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0.0, scalar(0)}; };
    p.terminal_constraint.evaluate = [](double, const Vector& x) {
        return ValueJacobian{x, coefficient(1)};
    };
    p.terminal_constraint.lower = p.terminal_constraint.upper = scalar(1);
    p.input_rate.lower = scalar(-0.75);
    p.input_rate.upper = scalar(0.75);
    p.input_rate.previous_input = scalar(0);
    return p;
}

void test_constrained_solve_and_receding_horizon() {
    const auto problem = integrator();
    const auto solution = solve_multiple_shooting(problem);
    check(solution.complete() && solution.sampled_feasible && solution.first_input(),
          "Constrained continuous solve converges and supplies a command");
    near(solution.plan.controls(0, 0), 0.75, 2e-6, "First move is constrained by previous input");
    near(solution.plan.controls(0, 1), 1.25, 2e-6, "Second move reaches the terminal equality");
    near(solution.plan.states(0, 2), 1.0, 2e-6, "Terminal equality in continuous transcription");
    near(solution.plan.optimization.objective, 0.53125, 2e-6, "Quadrature scales the objective once");

    ContinuousNonlinearMpc controller(problem);
    const auto first = controller.solve(2.0, scalar(0), scalar(0));
    check(first.complete(), "Prepared continuous controller accepts its first plan");
    const auto impossible = controller.solve(2.5, scalar(0), scalar(-10));
    check(!impossible.complete() && !impossible.first_input(), "Failed rate-limited plan withholds the command");
    const auto recovered = controller.solve(2.5, scalar(0), scalar(1));
    check(recovered.complete(), "Continuous controller recovers after a failed plan");
    near(recovered.plan.controls(0, 0), 1.0, 2e-5, "Actual applied input overrides the problem seed");
}

void test_intersample_observation() {
    ContinuousShootingProblem p;
    p.system.state_dimension = 2;
    p.system.input_dimension = 1;
    p.system.dynamics.value = [](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return (Vector(2) << x(1), u(0)).finished();
    };
    p.system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{(Matrix(2, 2) << 0, 1, 0, 0).finished(),
                             (Matrix(2, 1) << 0, 1).finished(), Matrix(2, 0)};
    };
    p.sample_time = 1.0;
    p.horizon = 1;
    p.initial_state = Eigen::Vector2d(0, 1);
    p.running_cost = quadratic;
    p.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0.0, Vector::Zero(2)}; };
    p.lower_input = p.upper_input = scalar(-2);
    p.path_constraint.evaluate = [](double, const Vector& x, const Vector&) {
        return ValueJacobian{scalar(x(0)), (Matrix(1, 3) << 1, 0, 0).finished()};
    };
    p.path_constraint.upper = scalar(0.2);

    const auto sampled_only = solve_multiple_shooting(p);
    check(sampled_only.complete() && sampled_only.intersample.status == IntersampleStatus::not_checked,
          "Every shooting node satisfies the nodal problem");
    const auto checked = solve_multiple_shooting(p, {}, {}, {4, 2});
    check(checked.plan.complete() && checked.sampled_feasible && !checked.first_input() &&
              checked.intersample.status == IntersampleStatus::violation &&
              checked.intersample.evaluations == 1,
          "Observed intersample violation withholds the command from a sampled-feasible plan");
    near(checked.intersample.maximum_violation, 0.05, 2e-12, "Exact midpoint path violation");

    ContinuousNonlinearMpc controller(p, {}, {4, 2});
    check(controller.solve(0.0, Vector::Zero(2)).complete(), "First sampled and probed plan succeeds");
    check(!controller.solve(1.0, p.initial_state).first_input(), "Controller rejects an interior violation");
    check(controller.solve(1.0, Vector::Zero(2)).complete(), "Controller recovers at the scheduled sample");
    const auto probe_gated = controller.solve_iteration(2.0, p.initial_state,
        MpcIterationAcceptance::feasible_on_iteration_limit);
    check(probe_gated.result.sampled_feasible && !probe_gated.command &&
              probe_gated.result.intersample.status == IntersampleStatus::violation,
          "One-step policy also gates sampled-feasible controls on requested intersample probes");

    p.initial_state = Eigen::Vector2d(0.2, 0.25);
    p.path_constraint.upper = scalar(0.1);
    p.path_constraint.slack.linear = scalar(1);
    const auto softened = solve_multiple_shooting(p, {}, {}, {4, 4});
    check(softened.complete() && softened.first_input() &&
              softened.intersample.maximum_violation > 0.09 &&
              softened.intersample.maximum_relaxed_violation <= 1e-6,
          "Intersample verification reports physical deviation and uses the planned slack");
}

void test_one_iteration_policy() {
    auto p = integrator();
    p.horizon = 1;
    p.sample_time = 1.0;
    p.terminal_constraint = {};
    p.input_rate = {};
    p.lower_input = scalar(-2);
    p.upper_input = scalar(2);
    p.running_cost = [](double, const Vector&, const Vector& u) {
        const double exponential = std::exp(u(0));
        return StageObjectiveEvaluation{exponential + 0.5 * u.squaredNorm(), scalar(0),
                                        scalar(exponential + u(0))};
    };
    ContinuousNonlinearMpc controller(p);
    const auto strict = controller.solve_iteration(0.0, p.initial_state);
    const auto accepted = controller.solve_iteration(0.0, p.initial_state,
                                                       MpcIterationAcceptance::feasible_on_iteration_limit);
    check(!strict.command && accepted.command && accepted.result.sampled_feasible &&
              accepted.result.plan.optimization.iterations == 1 &&
              accepted.result.plan.optimization.status == NumericalStatus::max_iterations,
          "One-update continuous MPC retains the raw status and gates a feasible command on explicit policy");
}

} // namespace

int main() {
    test_held_interval();
    test_stiff_held_interval();
    test_constrained_solve_and_receding_horizon();
    test_intersample_observation();
    test_one_iteration_policy();
}

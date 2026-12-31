#include <control_library/multiple_shooting.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace control_library;

namespace {

Vector scalar(double value) {
    return Vector::Constant(1, value);
}

MultipleShootingProblem integrator() {
    MultipleShootingProblem problem;
    problem.initial_time = 2.;
    problem.initial_state = scalar(0.);
    problem.horizon = 2;
    problem.system = {1, 1, 0, 0, 1.0, {}, {}};
    problem.system.transition.value = [](double, const Vector& x, const Vector& u,
                                         const Vector&) -> Vector { return x + u; };
    problem.system.transition.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Ones(1, 1), Matrix::Ones(1, 1), Matrix(1, 0)};
    };
    problem.stage_cost = [](double, const Vector&,
                            const Vector& input) -> StageObjectiveEvaluation {
        return {0.5 * input.squaredNorm(), scalar(0.), input};
    };
    problem.terminal_cost = [](double time, const Vector& state) -> ObjectiveEvaluation {
        if (time != 4.) {
            throw std::runtime_error("Optimization evaluated a wrong terminal timestamp");
        }
        const Vector difference = state - scalar(3.);
        return {0.5 * difference.squaredNorm(), difference};
    };
    problem.path_constraint.evaluate = [](double, const Vector& x,
                                          const Vector& u) -> ValueJacobian {
        return {x + u, Matrix::Ones(1, 2)};
    };
    problem.path_constraint.upper = scalar(1.5);
    problem.lower_input = scalar(-0.9);
    problem.upper_input = scalar(0.9);
    return problem;
}

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void domain_backtracking() {
    MultipleShootingProblem problem;
    problem.initial_state = scalar(1.);
    problem.horizon = 1;
    problem.system = {1, 1, 0, 0, 1.0, {}, {}};
    problem.system.transition.value = [](double, const Vector&, const Vector& u, const Vector&) {
        return scalar(std::sqrt(1. - u(0)));
    };
    problem.system.transition.jacobian = [](double, const Vector&, const Vector& u, const Vector&) {
        return ModelJacobian{Matrix::Zero(1, 1),
                             Matrix::Constant(1, 1, -0.5 / std::sqrt(1. - u(0))), Matrix(1, 0)};
    };
    problem.stage_cost = [](double, const Vector&,
                            const Vector& input) -> StageObjectiveEvaluation {
        const double error = input(0) - 0.6;
        return {50. * error * error, scalar(0.), scalar(100. * error)};
    };
    problem.terminal_cost = [](double, const Vector&) -> ObjectiveEvaluation {
        return {0., scalar(0.)};
    };
    problem.lower_input = scalar(-3.);
    problem.upper_input = scalar(3.);
    const auto plan = solve_multiple_shooting(problem);
    if (!plan.complete()) {
        throw std::runtime_error(plan.optimization.message);
    }
    check(std::abs((*plan.first_input())(0) - 0.6) < 1e-6,
          "A nonfinite full step must be rejected before taking a smaller feasible step");
}

void callback_workspace_values() {
    MultipleShootingProblem problem;
    problem.initial_time = 4.0;
    problem.initial_state = scalar(0.25);
    problem.horizon = 2;
    problem.parameters = Vector::Zero(0);
    problem.system = {1, 1, 0, 0, 1.0, {}, {}};
    std::vector<std::tuple<double, double, double>> transition_points;
    std::vector<std::tuple<double, double, double>> stage_points;
    std::vector<double> terminal_states;
    problem.system.transition.value = [&](double time, const Vector& state, const Vector& input,
                                          const Vector&) {
        transition_points.emplace_back(time, state(0), input(0));
        return state + input;
    };
    problem.system.transition.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Ones(1, 1), Matrix::Ones(1, 1), Matrix(1, 0)};
    };
    problem.stage_cost = [&](double time, const Vector& state, const Vector& input) {
        stage_points.emplace_back(time, state(0), input(0));
        return StageObjectiveEvaluation{0.5 * input.squaredNorm(), scalar(0.0), input};
    };
    problem.terminal_cost = [&](double, const Vector& state) {
        terminal_states.push_back(state(0));
        return ObjectiveEvaluation{0.5 * state.squaredNorm(), state};
    };

    MultipleShootingGuess guess;
    guess.controls = (Matrix(1, 2) << 0.2, 0.3).finished();
    guess.states = (Matrix(1, 3) << 99.0, 1.25, -0.5).finished();
    NonlinearProgramOptions options;
    options.maximum_iterations = 0;
    const auto result = solve_multiple_shooting(problem, guess, options);
    check(result.optimization.status == NumericalStatus::max_iterations &&
              stage_points.size() == 2 && transition_points.size() == 2 &&
              terminal_states.size() == 1,
          "Zero-iteration shooting evaluates each callback once at the supplied guess");
    const std::tuple<double, double, double> expected[] = {{4.0, 0.25, 0.2}, {5.0, 1.25, 0.3}};
    for (std::size_t k = 0; k < stage_points.size(); ++k) {
        check(stage_points[k] == expected[k] && transition_points[k] == expected[k],
              "Reused shooting callback vectors carry each stage's time, state, and input");
    }
    check(terminal_states.front() == -0.5,
          "Terminal callback receives the terminal node from the decision vector");
}

void mpc_warm_start_survives_infeasible_call() {
    auto problem = integrator();
    problem.lower_state = Matrix::Constant(1, 3, 0.0);
    NonlinearMpc controller(problem);
    const auto first = controller.solve(2.0, scalar(0.0));
    check(first.complete() && first.first_input().has_value(),
          "A valid initial MPC call must establish a warm start");

    const auto failed = controller.solve(2.0, scalar(-0.1));
    check(failed.optimization.status == NumericalStatus::infeasible && !failed.first_input(),
          "An initial state outside its bound must fail without a command");

    const auto retry = controller.solve(2.0, scalar(0.0));
    const auto cold_retry = NonlinearMpc(problem).solve(2.0, scalar(0.0));
    check(retry.complete() && cold_retry.complete() && retry.first_input().has_value() &&
              cold_retry.first_input().has_value(),
          "The MPC object remains usable after an infeasible call");
    check((retry.controls - cold_retry.controls).norm() < 1e-8 &&
              (retry.states - cold_retry.states).norm() < 1e-8 &&
              std::abs(retry.optimization.objective - cold_retry.optimization.objective) < 1e-8,
          "Warm-start retry preserves the same converged plan");
    check(retry.optimization.iterations < cold_retry.optimization.iterations,
          "An infeasible call preserves the prior successful warm start");
}

void mpc_warm_start_with_changing_path_activity(Eigen::Index horizon) {
    constexpr double limit = 0.35;
    constexpr double pole = 0.7;
    constexpr double coupling = 0.15;
    const auto request = [](double time) {
        const auto step = std::llround(time);
        if (step % 3 == 0) {
            return 0.53;
        }
        return step % 3 == 1 ? -0.51 : 0.12;
    };
    const auto effective_input = [coupling](double state, double input) {
        return input + coupling * state * state;
    };
    MultipleShootingProblem problem;
    problem.initial_state = scalar(0.2);
    problem.horizon = horizon;
    problem.system = {1, 1, 0, 0, 1.0, {}, {}};
    problem.system.transition.value = [effective_input, pole](
        double, const Vector& state, const Vector& input, const Vector&) {
        return scalar(pole * state(0) + effective_input(state(0), input(0)));
    };
    problem.system.transition.jacobian = [pole, coupling](
        double, const Vector& state, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Constant(1, 1, pole + 2.0 * coupling * state(0)),
                             Matrix::Ones(1, 1), Matrix(1, 0)};
    };
    problem.stage_cost = [effective_input, request, coupling](
        double time, const Vector& state, const Vector& input) {
        const double error = effective_input(state(0), input(0)) - request(time);
        return StageObjectiveEvaluation{0.5 * error * error,
                                        scalar(2.0 * coupling * state(0) * error), scalar(error)};
    };
    problem.terminal_cost = [](double, const Vector&) {
        return ObjectiveEvaluation{0.0, scalar(0.0)};
    };
    problem.path_constraint.lower = scalar(-limit);
    problem.path_constraint.upper = scalar(limit);
    problem.path_constraint.evaluate = [effective_input, coupling](
        double, const Vector& state, const Vector& input) {
        Matrix jacobian(1, 2);
        jacobian << 2.0 * coupling * state(0), 1.0;
        return ValueJacobian{scalar(effective_input(state(0), input(0))), jacobian};
    };
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-7;
    NonlinearMpc warm(problem, options);
    double measured_state = problem.initial_state(0);
    for (double time = 0.0; time < 5.0; ++time) {
        const auto plan = warm.solve(time, scalar(measured_state));
        const auto cold = NonlinearMpc(problem, options).solve(time, scalar(measured_state));
        if (!plan.complete() || !cold.complete()) {
            throw std::runtime_error("MPC active-side sequence: warm " + plan.optimization.message +
                                     ", cold " + cold.optimization.message);
        }
        check((plan.controls - cold.controls).cwiseAbs().maxCoeff() < 5e-7,
              "Changing path activity preserves the warm/cold control agreement");

        // Each effective input can be chosen independently since the dynamics
        // determine all states and raw inputs from that sequence.
        double expected_state = measured_state;
        double expected_cost = 0.0;
        for (Eigen::Index k = 0; k < problem.horizon; ++k) {
            const double target = request(time + static_cast<double>(k));
            const double projected = std::clamp(target, -limit, limit);
            const double expected_input = projected - coupling * expected_state * expected_state;
            const double multiplier = target - projected;
            check(std::abs(plan.states(0, k) - expected_state) < 5e-7 &&
                      std::abs(plan.controls(0, k) - expected_input) < 5e-7 &&
                      std::abs(plan.optimization.constraint_multipliers(problem.horizon + k) -
                               multiplier) < 5e-7,
                  "MPC matches the independent trajectory and signed path multiplier");
            expected_cost += 0.5 * multiplier * multiplier;
            expected_state = pole * expected_state + projected;
        }
        check(std::abs(plan.states(0, problem.horizon) - expected_state) < 5e-7 &&
                  std::abs(plan.optimization.objective - expected_cost) < 1e-8 &&
                  plan.optimization.feasibility_residual <= options.feasibility_tolerance &&
                  plan.optimization.stationarity_residual <= options.optimality_tolerance,
              "MPC satisfies the terminal, objective, feasibility, and stationarity checks");
        measured_state = pole * measured_state + std::clamp(request(time), -limit, limit);
    }
}

void mpc_shifted_activity_with_one_qp_iteration() {
    constexpr double pole = 0.8;
    const auto offset = [](double state) { return -0.3 * state - 0.02 * state * state; };
    const auto slope = [](double state) { return -0.3 - 0.04 * state; };
    bool terminal_active = false;
    const auto target = [&](double time) { return time < 8.0 || terminal_active ? 0.4 : -0.02; };
    MultipleShootingProblem problem;
    problem.initial_state = scalar(0.0);
    problem.horizon = 8;
    problem.system = {1, 1, 0, 0, 1.0, {}, {}};
    problem.system.transition.value = [offset, pole](double, const Vector& state, const Vector& input,
                                                       const Vector&) {
        return scalar(pole * state(0) + input(0) + offset(state(0)));
    };
    problem.system.transition.jacobian = [slope, pole](double, const Vector& state, const Vector&,
                                                        const Vector&) {
        return ModelJacobian{Matrix::Constant(1, 1, pole + slope(state(0))),
                             Matrix::Ones(1, 1), Matrix(1, 0)};
    };
    problem.stage_cost = [offset, slope, target](double t, const Vector& state, const Vector& input) {
        const double residual = input(0) + offset(state(0)) - target(t);
        return StageObjectiveEvaluation{0.5 * residual * residual,
                                        scalar(slope(state(0)) * residual), scalar(residual)};
    };
    problem.terminal_cost = [](double, const Vector&) {
        return ObjectiveEvaluation{0.0, scalar(0.0)};
    };
    problem.path_constraint.lower = scalar(-0.3);
    problem.path_constraint.upper = scalar(0.0);
    problem.path_constraint.evaluate = [offset, slope](double, const Vector& state, const Vector& input) {
        return ValueJacobian{scalar(input(0) + offset(state(0))),
                             (Matrix(1, 2) << slope(state(0)), 1.0).finished()};
    };
    problem.upper_state = Matrix::Constant(1, 9, std::numeric_limits<double>::infinity());
    problem.upper_state(0, 0) = 0.3;
    NonlinearProgramOptions options;
    options.quadratic_program.max_iterations = 1;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-7;
    for (const bool active : {false, true}) {
        terminal_active = active;
        NonlinearMpc controller(problem, options);
        const auto first = controller.solve(0.0, scalar(0.0));
        check(first.complete() && first.controls.norm() < 1e-10,
              "Current path contacts establish the first optimal working set");
        const auto failed = controller.solve(1.0, scalar(1.0));
        check(failed.optimization.status == NumericalStatus::infeasible && !failed.first_input(),
              "Out-of-bounds initial state rejects the attempted sample");
        const auto skipped = controller.solve(2.0, scalar(0.1));
        check(!skipped.complete() && !skipped.first_input(),
              "A skipped sample does not reuse the previous working set");
        const auto second = controller.solve(1.0, scalar(0.1));
        check(second.complete() && second.optimization.feasibility_residual <= options.feasibility_tolerance,
              "The overlapping working set and new terminal side meet the next sample budget");
        double state = 0.1;
        for (Eigen::Index k = 0; k < problem.horizon; ++k) {
            const double effective = std::min(target(1.0 + k), 0.0);
            check(std::abs(second.states(0, k) - state) < 1e-7 &&
                      std::abs(second.controls(0, k) - (effective - offset(state))) < 1e-7,
                  "Shifted working set meets the independently clipped optimum");
            state = pole * state + effective;
        }
        controller.reset();
        const auto reset = controller.solve(1.0, scalar(0.1));
        check(!reset.complete() && !reset.first_input(),
              "Reset removes the working set needed to converge under the one-iteration QP budget");
    }
}

void terminal_and_input_rate_constraints() {
    auto problem = integrator();
    problem.path_constraint = {};
    problem.stage_cost = [](double, const Vector&, const Vector& input) {
        const Vector difference = input - scalar(1);
        return StageObjectiveEvaluation{.5 * difference.squaredNorm(), scalar(0), difference};
    };
    problem.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0, scalar(0)}; };
    problem.terminal_constraint.evaluate = [](double t, const Vector& x) {
        if (t != 4.) throw std::runtime_error("Wrong terminal constraint timestamp");
        return ValueJacobian{x, Matrix::Ones(1,1)};
    };
    problem.terminal_constraint.lower = scalar(.5);
    problem.terminal_constraint.upper = scalar(.5);
    problem.input_rate.lower = scalar(-.2);
    problem.input_rate.upper = scalar(.2);
    problem.input_rate.previous_input = scalar(0);
    const auto fixed_previous = solve_multiple_shooting(problem);
    check(fixed_previous.complete() && fixed_previous.first_input() &&
              std::abs(fixed_previous.controls(0,0)-.2)<2e-5 &&
              std::abs(fixed_previous.controls(0,1)-.3)<2e-5 &&
              std::abs(fixed_previous.states(0,2)-.5)<2e-6 &&
              std::abs(fixed_previous.optimization.objective-.565)<2e-5 &&
              fixed_previous.optimization.constraint_multipliers.size()==5,
          "Terminal and first/adjacent input move constraints have the analytic solution");
    problem.input_rate.previous_input.resize(0);
    const auto adjacent_only = solve_multiple_shooting(problem);
    check(adjacent_only.complete() && std::abs(adjacent_only.controls(0,0)-.25)<2e-5 &&
              std::abs(adjacent_only.controls(0,1)-.25)<2e-5 &&
              adjacent_only.optimization.constraint_multipliers.size()==4,
          "Empty previous input excludes the first move constraint");
    NonlinearMpc controller(problem);
    const auto supplied = controller.solve(2., scalar(0), scalar(0));
    check(supplied.complete() && std::abs(supplied.controls(0,0)-.2)<2e-5,
          "Explicit previous applied input constrains the first move");
    bool rejected = false;
    try { (void)controller.solve(2., scalar(0), Vector::Zero(2)); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Malformed previous applied input is rejected");
    const auto recovered = controller.solve(2., scalar(0));
    check(recovered.complete() && std::abs(recovered.controls(0,0)-.25)<2e-5,
          "An invalid previous input does not persist in the controller");
    auto impossible = problem;
    impossible.input_rate.lower = scalar(0);
    impossible.input_rate.upper = scalar(0);
    impossible.input_rate.previous_input = scalar(0);
    const auto failure = solve_multiple_shooting(impossible);
    check(!failure.complete() && !failure.first_input(),
          "An impossible terminal/move combination must not provide a command");
    auto bad = problem;
    bad.terminal_constraint.evaluate = [](double, const Vector& x) {
        return ValueJacobian{x, Matrix::Zero(1,2)};
    };
    rejected = false;
    try { (void)solve_multiple_shooting(bad); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Malformed terminal constraint Jacobian is rejected");
}
void soft_path_and_terminal_constraints() {
    auto problem = integrator();
    problem.initial_time = 0;
    problem.horizon = 1;
    problem.lower_input = scalar(0);
    problem.upper_input = scalar(0);
    problem.stage_cost = [](double, const Vector&, const Vector&) {
        return StageObjectiveEvaluation{0, scalar(0), scalar(0)};
    };
    problem.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0, scalar(0)}; };
    problem.path_constraint.evaluate = [](double, const Vector& x, const Vector&) {
        Matrix J(1,2); J << 1,0;
        return ValueJacobian{x,J};
    };
    problem.path_constraint.lower = scalar(1);
    problem.path_constraint.upper = scalar(2);
    problem.terminal_constraint.evaluate = [](double, const Vector& x) {
        return ValueJacobian{x,Matrix::Ones(1,1)};
    };
    problem.terminal_constraint.lower = scalar(2);
    problem.terminal_constraint.upper = scalar(3);
    const auto hard = solve_multiple_shooting(problem);
    check(!hard.complete() && !hard.first_input(), "Hard incompatible path and terminal constraints reject command");
    problem.path_constraint.slack.linear = scalar(2);
    problem.path_constraint.slack.quadratic = scalar(4);
    problem.terminal_constraint.slack.quadratic = scalar(2);
    const auto soft = solve_multiple_shooting(problem);
    check(soft.complete() && soft.first_input() && (*soft.first_input())(0) == 0 &&
              std::abs(soft.path_slack(0,0)-1)<2e-5 && std::abs(soft.terminal_slack(0)-2)<2e-5 &&
              std::abs(soft.optimization.objective-8)<2e-4 &&
              soft.optimization.constraint_multipliers.size()==5,
          "Shared nonnegative path and terminal slacks match analytical penalty");
    auto bad = problem;
    bad.path_constraint.slack.linear = scalar(-1);
    bool rejected = false;
    try { (void)solve_multiple_shooting(bad); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Negative slack penalties are rejected");
}
void joint_interval_evaluation() {
    auto problem = integrator();
    const auto reference = solve_multiple_shooting(problem);
    check(reference.complete(), "Independent separate-callback reference converged");
    int calls = 0;
    problem.stage_cost = [](double, const Vector&, const Vector&) -> StageObjectiveEvaluation {
        throw std::runtime_error("Separate stage cost must not run with a joint callback");
    };
    problem.interval_evaluation = [&](double, const Vector& x, const Vector& u, const Vector&) {
        ++calls;
        return ShootingIntervalEvaluation{
            ModelEvaluation{x+u, ModelJacobian{Matrix::Ones(1,1), Matrix::Ones(1,1), Matrix(1,0)}},
            StageObjectiveEvaluation{.5*u.squaredNorm(), scalar(0), u}};
    };
    const auto joint = solve_multiple_shooting(problem);
    check(joint.complete() && (joint.states-reference.states).norm()<1e-8 &&
              (joint.controls-reference.controls).norm()<1e-8 &&
              std::abs(joint.optimization.objective-reference.optimization.objective)<1e-10,
          "Joint interval evaluation matches separate callbacks");
    check(calls > 0 && calls <= problem.horizon*joint.optimization.function_evaluations,
          "A joint interval is not repeated between objective and constraints at the same decision");
    problem.interval_evaluation = [](double, const Vector& x, const Vector& u, const Vector&) {
        return ShootingIntervalEvaluation{
            ModelEvaluation{x+u, ModelJacobian{Matrix::Zero(1,2), Matrix::Ones(1,1), Matrix(1,0)}},
            StageObjectiveEvaluation{0, scalar(0), scalar(0)}};
    };
    bool rejected = false;
    try { (void)solve_multiple_shooting(problem); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Joint interval callback shape is validated");
}
void one_iteration_command_policy() {
    MultipleShootingProblem problem;
    problem.initial_state = scalar(0);
    problem.horizon = 1;
    problem.system = {1,1,0,0,1.0,{}, {}};
    problem.system.transition.value = [](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return x+u;
    };
    problem.system.transition.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Ones(1,1),Matrix::Ones(1,1),Matrix(1,0)};
    };
    problem.stage_cost = [](double, const Vector&, const Vector& u) {
        return StageObjectiveEvaluation{std::exp(u(0))+.5*u(0)*u(0), scalar(0),
                                         scalar(std::exp(u(0))+u(0))};
    };
    problem.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0,scalar(0)}; };
    problem.lower_input = scalar(-2);
    problem.upper_input = scalar(2);
    problem.lower_state = Matrix::Constant(1,2,-2);
    problem.upper_state = Matrix::Constant(1,2,2);
    problem.path_constraint.upper = scalar(4);
    problem.path_constraint.evaluate = [](double, const Vector&, const Vector& u) {
        Matrix J(1,2); J << 0,2*u(0);
        return ValueJacobian{scalar(u(0)*u(0)),J};
    };
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-8;
    const auto full = solve_multiple_shooting(problem,{},options);
    check(full.complete() && full.optimization.iterations>1,
          "Nonlinear fixture requires more than one SQP update");
    NonlinearMpc strict(problem,options), permissive(problem,options), control(problem,options);
    const auto rejected = strict.solve_iteration(0,scalar(0));
    check(rejected.plan.optimization.status==NumericalStatus::max_iterations &&
              rejected.plan.optimization.iterations==1 && rejected.sampled_feasible && !rejected.command,
          "Default one-iteration policy withholds a feasible nonconverged command");
    const auto accepted = permissive.solve_iteration(0,scalar(0),MpcIterationAcceptance::feasible_on_iteration_limit);
    const auto expected = control.solve_iteration(0,scalar(0),MpcIterationAcceptance::feasible_on_iteration_limit);
    check(accepted.plan.optimization.status==NumericalStatus::max_iterations &&
              accepted.plan.optimization.iterations==1 && accepted.sampled_feasible && accepted.command &&
              expected.command && std::abs((*accepted.command)(0)-(*expected.command)(0))<1e-12 &&
              std::abs(accepted.plan.states(0,1)-(*accepted.command)(0))<1e-8 &&
              (*accepted.command)(0)*(*accepted.command)(0)<=4+1e-8 &&
              accepted.plan.optimization.objective<1,
          "Explicit feasible-on-limit policy accepts only the sampled feasible candidate");
    const auto invalid = permissive.solve_iteration(1,scalar(3),MpcIterationAcceptance::feasible_on_iteration_limit);
    check(!invalid.sampled_feasible && !invalid.command,
          "An infeasible fixed state cannot issue a one-iteration command");
    const auto after_failure = permissive.solve_iteration(1,scalar(0),MpcIterationAcceptance::feasible_on_iteration_limit);
    const auto without_failure = control.solve_iteration(1,scalar(0),MpcIterationAcceptance::feasible_on_iteration_limit);
    check(after_failure.plan.optimization.status==without_failure.plan.optimization.status &&
              after_failure.plan.states.isApprox(without_failure.plan.states,1e-12) &&
              after_failure.plan.controls.isApprox(without_failure.plan.controls,1e-12) &&
              static_cast<bool>(after_failure.command)==static_cast<bool>(without_failure.command),
          "Rejected one-iteration calls preserve the accepted warm start");
}
void long_horizon_terminal_and_move_constraints() {
    auto problem = integrator();
    problem.initial_time = 0;
    problem.horizon = 32;
    problem.path_constraint = {};
    problem.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0, scalar(0)}; };
    problem.terminal_constraint.evaluate = [](double t, const Vector& x) {
        if (t != 32) throw std::runtime_error("Wrong long-horizon terminal time");
        return ValueJacobian{x, Matrix::Ones(1,1)};
    };
    problem.terminal_constraint.lower = scalar(.5);
    problem.terminal_constraint.upper = scalar(.5);
    problem.input_rate.lower = scalar(-.2);
    problem.input_rate.upper = scalar(.2);
    problem.input_rate.previous_input = scalar(0);
    const auto plan = solve_multiple_shooting(problem);
    check(plan.complete() && plan.first_input() &&
              (plan.controls.array() - .5/32).abs().maxCoeff() < 3e-5 &&
              std::abs(plan.states(0,32)-.5) < 2e-6 &&
              std::abs(plan.optimization.objective - .5*.5*.5/32) < 2e-7 &&
              plan.optimization.constraint_multipliers.size() == 65,
          "Long structured shooting honors terminal and move rows against the constant-input optimum");
    for (Eigen::Index k=0; k<32; ++k)
        check(std::abs(plan.states(0,k+1)-plan.states(0,k)-plan.controls(0,k)) < 2e-6,
              "Long structured shooting maintains every dynamics defect");
}
void representable_affine_time_grid() {
    constexpr double big = 0x1.8p1023, ulp = 0x1p-52;
    constexpr double fractional_step = 0x1.ccccccccccccdp-53;
    const double maximum = std::numeric_limits<double>::max();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    struct GridCase {
        double initial, step;
        Eigen::Index horizon;
        std::vector<double> expected;
        bool rollout{false};
    };
    // Independent two-round binary64 reference for the accepted legacy
    // grid. In particular k=3 is 2^-54, not the fused result 2^-55.
    const std::vector<double> decimal_grid{
        -0x1.3333333333333p-2, -0x1.9999999999999p-3,
        -0x1.9999999999998p-4, 0x1p-54, 0x1.999999999999cp-4};
    const std::vector<GridCase> cases{
        {-big, big, 2, {-big, 0.0, big}, true},
        {-maximum, maximum, 2, {-maximum, 0.0, maximum}},
        {1.0, fractional_step, 5,
         {1.0, 1.0 + ulp, 1.0 + 2.0 * ulp, 1.0 + 3.0 * ulp,
          1.0 + 4.0 * ulp, 1.0 + 5.0 * ulp}},
        {1.0, fractional_step, 4,
         {1.0, 1.0 + ulp, 1.0 + 2.0 * ulp, 1.0 + 3.0 * ulp, 1.0 + 4.0 * ulp}},
        {1.0, fractional_step, 6, {}},
        {-big, big, 3, {}},
        {1.0, ulp / 4.0, 1, {}},
        {nan, 0.1, 4, {}},
        {-0.3, 0.1, 4, decimal_grid},
        {-0.25, 0.125, 2, {-0.25, -0.125, 0.0}, true}};
    enum class Evaluation { numerical, analytical, joint };
    for (auto method : {Evaluation::numerical, Evaluation::analytical, Evaluation::joint}) {
        for (const auto& fixture : cases) {
            std::vector<double> transitions, jacobians, stages, terminals, paths,
                terminal_constraints, joint_intervals;
            const auto time_index = [&](double t) {
                const auto it = std::find(fixture.expected.begin(), fixture.expected.end(), t);
                check(it != fixture.expected.end(), "Shooting callback received an unexpected clock");
                return static_cast<double>(it - fixture.expected.begin());
            };
            const auto jacobian = [] {
                return ModelJacobian{Matrix::Ones(1, 1), Matrix::Ones(1, 1), Matrix(1, 0)};
            };
            const auto cost = [&](double t, const Vector& x, const Vector& u) {
                const Vector dx = x - scalar(time_index(t));
                const Vector du = u - Vector::Ones(1);
                return StageObjectiveEvaluation{0.5 * (dx.squaredNorm() + du.squaredNorm()), dx, du};
            };
            MultipleShootingProblem problem;
            problem.initial_time = fixture.initial;
            problem.initial_state = Vector::Zero(1);
            problem.horizon = fixture.horizon;
            problem.system = {1, 1, 0, 0, fixture.step, {}, {}};
            problem.system.transition.value = [&](double t, const Vector& x, const Vector& u,
                                                    const Vector&) -> Vector {
                transitions.push_back(t);
                (void)time_index(t);
                return x + u;
            };
            if (method == Evaluation::analytical) {
                problem.system.transition.jacobian =
                    [&](double t, const Vector&, const Vector&, const Vector&) {
                        jacobians.push_back(t);
                        (void)time_index(t);
                        return jacobian();
                    };
            }
            if (method == Evaluation::joint) {
                problem.interval_evaluation =
                    [&](double t, const Vector& x, const Vector& u, const Vector&) {
                        joint_intervals.push_back(t);
                        return ShootingIntervalEvaluation{ModelEvaluation{(x + u).eval(), jacobian()},
                                                          cost(t, x, u)};
                    };
            } else {
                problem.stage_cost = [&](double t, const Vector& x, const Vector& u) {
                    stages.push_back(t);
                    return cost(t, x, u);
                };
            }
            problem.terminal_cost = [&](double t, const Vector& x) {
                terminals.push_back(t);
                const Vector dx = x - scalar(time_index(t));
                return ObjectiveEvaluation{0.5 * dx.squaredNorm(), dx};
            };
            problem.path_constraint.evaluate = [&](double t, const Vector& x, const Vector&) {
                paths.push_back(t);
                return ValueJacobian{x - scalar(time_index(t)), (Matrix(1, 2) << 1.0, 0.0).finished()};
            };
            problem.path_constraint.upper = Vector::Ones(1);
            problem.terminal_constraint.evaluate = [&](double t, const Vector& x) {
                terminal_constraints.push_back(t);
                return ValueJacobian{x - scalar(time_index(t)), Matrix::Ones(1, 1)};
            };
            problem.terminal_constraint.upper = Vector::Ones(1);

            MultipleShootingGuess guess;
            guess.controls = Matrix::Ones(1, fixture.horizon);
            Matrix expected_states(1, fixture.horizon + 1);
            for (Eigen::Index k = 0; k <= fixture.horizon; ++k)
                expected_states(0, k) = static_cast<double>(k);
            if (!fixture.rollout)
                guess.states = expected_states;
            NonlinearProgramOptions opts;
            opts.maximum_iterations = 1;
            if (fixture.expected.empty()) {
                bool rejected = false;
                try {
                    (void)solve_multiple_shooting(problem, guess, opts);
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                check(rejected && transitions.empty() && jacobians.empty() && stages.empty() &&
                          terminals.empty() && paths.empty() && terminal_constraints.empty() &&
                          joint_intervals.empty(),
                      "Invalid shooting clock is rejected before any callback");
                continue;
            }

            // Cold rollout evaluates the transition once per interval before
            // the NLP. Constraint shape discovery evaluates the first path
            // and final terminal constraint once, followed by one NLP pass.
            std::vector<double> expected_transitions, expected_jacobians, expected_stages,
                expected_intervals, expected_paths{fixture.expected.front()};
            if (fixture.rollout)
                expected_transitions.assign(fixture.expected.begin(), fixture.expected.end() - 1);
            for (Eigen::Index k = 0; k < fixture.horizon; ++k) {
                const double t = fixture.expected[k];
                if (method == Evaluation::joint) {
                    expected_intervals.push_back(t);
                } else {
                    expected_stages.push_back(t);
                    // First numerical node: nominal and two input probes;
                    // later nodes add two state probes at the same clock.
                    for (int j = 0; j < (method == Evaluation::numerical ? (k ? 5 : 3) : 1); ++j)
                        expected_transitions.push_back(t);
                    if (method == Evaluation::analytical)
                        expected_jacobians.push_back(t);
                }
                expected_paths.push_back(t);
            }
            const auto result = solve_multiple_shooting(problem, guess, opts);
            check(result.complete() && result.states == expected_states &&
                      result.controls == guess.controls &&
                      result.optimization.objective == 0.0 &&
                      result.optimization.feasibility_residual == 0.0 &&
                      result.optimization.stationarity_residual == 0.0 &&
                      result.optimization.iterations == 0 &&
                      result.optimization.function_evaluations == 1,
                  "Representable shooting grid retains exact feasible zero-cost optimum");
            check(transitions == expected_transitions && jacobians == expected_jacobians &&
                      stages == expected_stages && joint_intervals == expected_intervals &&
                      paths == expected_paths &&
                      terminals == std::vector<double>{fixture.expected.back()} &&
                      terminal_constraints == std::vector<double>(2, fixture.expected.back()),
                  "Shooting rollout, costs, derivatives and constraints use the same validated clock");
        }
    }
}

void prescribed_numeric_shooting_parameters() {
    // A prescribed p=0 makes the derivative of sqrt(p) singular, but it
    // is not a decision coordinate. The abstract scalar defects x+u and
    // their x/u derivatives have a feasible, exact zero-cost optimum.
    for (Eigen::Index q : {0,1,16}) {
        for (bool cold : {false,true}) {
            MultipleShootingProblem problem;
            problem.initial_time=2.;problem.initial_state=scalar(1.);problem.horizon=3;
            problem.parameters=Vector::Zero(q);
            problem.system={1,1,q,0,1.,{}, {}};
            struct Call {double time; Vector state,input,parameters;};
            std::vector<Call> calls;
            problem.system.transition.value=[&](double t,const Vector& x,const Vector& u,const Vector& p) {
                calls.push_back({t,x,u,p});
                return scalar(x(0)+u(0)+(p.size()?std::sqrt(p(0)):0.));
            };
            problem.stage_cost=[](double,const Vector&,const Vector& u) {
                const double error=u(0)-.25;
                return StageObjectiveEvaluation{.5*error*error,scalar(0.),scalar(error)};
            };
            problem.terminal_cost=[](double,const Vector& x) {
                const double error=x(0)-1.75;
                return ObjectiveEvaluation{.5*error*error,scalar(error)};
            };
            MultipleShootingGuess guess;
            guess.controls=Matrix::Constant(1,3,.25);
            const Matrix desired=(Matrix(1,4)<<1.,1.25,1.5,1.75).finished();
            if(!cold)guess.states=desired;
            NonlinearProgramOptions opts;opts.maximum_iterations=1;
            const auto result=solve_multiple_shooting(problem,guess,opts);
            check(result.complete() && result.controls==guess.controls && result.states==desired &&
                      result.optimization.objective==0. && result.optimization.iterations==0 &&
                      result.optimization.function_evaluations==1 &&
                      result.optimization.feasibility_residual==0. && result.optimization.stationarity_residual==0.,
                  "A singular derivative in a held parameter does not block the feasible scalar optimum");
            const int offset=cold?3:0;
            check(calls.size()==static_cast<std::size_t>(13+offset),
                  "Nominal plus input probes initially, full state/input probes later, independent of q");
            for(const auto& call:calls)
                check(call.parameters==problem.parameters,"Numerical defect probes never change prescribed model parameters");
            if(cold)for(int k=0;k<3;++k)
                check(calls[k].time==2.+k && calls[k].state(0)==desired(0,k) && calls[k].input==scalar(.25),
                      "The optional cold rollout retains its original nominal callback order");
            for(int k=0;k<3;++k) {
                const int start=k?offset+3+5*(k-1):offset;
                const int input_index=start+(k?3:1);
                check(calls[start].state(0)==desired(0,k) && calls[start].input==scalar(.25) &&
                          calls[input_index].input(0)<.25 && calls[input_index+1].input(0)>.25 &&
                          calls[input_index].state(0)==desired(0,k) && calls[input_index+1].state(0)==desired(0,k),
                      "Requested input probes retain their exact state point and sequence");
                if(k)check(calls[start+1].state(0)<desired(0,k) && calls[start+2].state(0)>desired(0,k),
                           "Later requested state probes keep their original sequence");
                for(int j=0;j<(k?5:3);++j)check(calls[start+j].time==2.+k,"Exact defect callback time unchanged");
            }
        }
    }
    // Exercise the stage-local sparse Jacobian emitter as well: h=16,
    // n=3, m=1 meets its dimension threshold, with an exact feasible
    // zero-cost plan that has the same held-parameter mathematical defects.
    {
        constexpr Eigen::Index n=3,h=16,q=3;
        MultipleShootingProblem sparse;
        sparse.horizon=h;sparse.initial_state=Vector::Ones(n);sparse.parameters=Vector::Zero(q);
        sparse.system={n,1,q,0,1.,{}, {}};
        int calls=0;bool held=true;
        sparse.system.transition.value=[&](double,const Vector& x,const Vector& u,const Vector& p)->Vector {
            ++calls;held=held&&p==sparse.parameters;
            return (x.array()+u(0)+std::sqrt(p(0))).matrix();
        };
        sparse.stage_cost=[](double,const Vector&,const Vector& u) {
            const double error=u(0)-.25;return StageObjectiveEvaluation{.5*error*error,Vector::Zero(n),scalar(error)};
        };
        sparse.terminal_cost=[](double,const Vector& x) {
            const Vector r=x-Vector::Constant(n,5.);return ObjectiveEvaluation{.5*r.squaredNorm(),r};
        };
        MultipleShootingGuess guess;guess.controls=Matrix::Constant(1,h,.25);guess.states.resize(n,h+1);
        for(Eigen::Index k=0;k<=h;++k)guess.states.col(k).setConstant(1.+.25*k);
        NonlinearProgramOptions opts;opts.maximum_iterations=1;
        const auto result=solve_multiple_shooting(sparse,guess,opts);
        check(result.complete() && result.controls==guess.controls && result.states==guess.states &&
                  result.optimization.function_evaluations==1 && result.optimization.objective==0. &&
                  held && calls==h*(1+2*(n+1))-2*n,
              "Stage-local sparse defects also hold the model parameters fixed");
    }

    // A genuinely nonoptimal starting trajectory exercises the SQP, not
    // only a zero-gradient certificate. The independent minimizer of
    // .5(u0²+u1²)+.5(1+u0+u1-3)² is u0=u1=2/3.
    MultipleShootingProblem problem;
    problem.initial_state=scalar(1.);problem.horizon=2;problem.parameters=scalar(0.);
    problem.system={1,1,1,0,1.,{}, {}};
    bool held=true;
    problem.system.transition.value=[&](double,const Vector& x,const Vector& u,const Vector& p) {
        held=held&&p==problem.parameters;return scalar(x(0)+u(0)+std::sqrt(p(0)));
    };
    problem.stage_cost=[](double,const Vector&,const Vector& u){return StageObjectiveEvaluation{.5*u.squaredNorm(),scalar(0.),u};};
    problem.terminal_cost=[](double,const Vector& x){const Vector r=x-scalar(3.);return ObjectiveEvaluation{.5*r.squaredNorm(),r};};
    NonlinearProgramOptions opts;opts.feasibility_tolerance=1e-8;opts.optimality_tolerance=1e-7;
    const auto optimum=solve_multiple_shooting(problem,{},opts);
    check(optimum.complete() && held && optimum.optimization.iterations>0 &&
              (optimum.controls.array()-2./3.).abs().maxCoeff()<1e-6 &&
              std::abs(optimum.states(0,2)-7./3.)<1e-6 &&
              std::abs(optimum.optimization.objective-2./3.)<1e-10,
          "Held parameter numerical defects retain the independent constrained quadratic optimum");

    // Public full derivatives and existing supplied transition derivative
    // contracts remain strict even though the parameter is not optimized.
    bool rejected=false;
    try {(void)evaluate_model_jacobian(problem.system.transition,{0.,scalar(1.),scalar(0.),scalar(0.)});}
    catch(const NonfiniteEvaluation&){rejected=true;}
    check(rejected,"Public full Jacobians still evaluate and validate parameter partials");
    for(bool joint:{false,true}) {
        const auto invalid=[](double,const Vector&,const Vector&,const Vector&){
            return ModelJacobian{Matrix::Ones(1,1),Matrix::Ones(1,1),
                                 Matrix::Constant(1,1,std::numeric_limits<double>::infinity())};
        };
        if(joint)problem.system.transition.joint=[&](double t,const Vector& x,const Vector& u,const Vector& p){
            return ModelEvaluation{problem.system.transition.value(t,x,u,p),invalid(t,x,u,p)};
        };
        else problem.system.transition.jacobian=invalid;
        const auto failure=solve_multiple_shooting(problem,{},opts);
        check(failure.optimization.status==NumericalStatus::numerical_failure,
              "Supplied analytic or joint parameter derivative validation remains unchanged");
        problem.system.transition.jacobian={};problem.system.transition.joint={};
    }
}

// Separate finite differences must differentiate only actual decision
// coordinates at the independently prescribed first node. The transition
// can be continuous in the state there without having a two-sided derivative.
void prescribed_initial_shooting_state() {
    for (Eigen::Index q : {0,1,16}) {
        for (bool cold : {false,true}) {
            MultipleShootingProblem problem;
            problem.initial_state=scalar(0.);problem.initial_time=2.;problem.horizon=2;
            problem.parameters=Vector::Zero(q);problem.system={1,1,q,0,1.,{}, {}};
            struct Call {double t;Vector x,u,p;};
            std::vector<Call> calls;
            problem.system.transition.value=[&](double t,const Vector& x,const Vector& u,const Vector& p) {
                calls.push_back({t,x,u,p});
                return scalar(std::sqrt(x(0))+u(0)+(q?std::sqrt(p(0)):0.));
            };
            problem.stage_cost=[](double,const Vector&,const Vector& u) {
                const double r=u(0)-1.;return StageObjectiveEvaluation{.5*r*r,scalar(0.),scalar(r)};
            };
            problem.terminal_cost=[](double,const Vector& x) {
                const double r=x(0)-2.;return ObjectiveEvaluation{.5*r*r,scalar(r)};
            };
            MultipleShootingGuess guess;
            guess.controls=Matrix::Ones(1,2);
            const Matrix desired=(Matrix(1,3)<<0.,1.,2.).finished();
            if(!cold)guess.states=desired;
            NonlinearProgramOptions opts;opts.maximum_iterations=1;
            const auto optimum=solve_multiple_shooting(problem,guess,opts);
            check(optimum.complete() && optimum.states==desired && optimum.controls==guess.controls &&
                      optimum.optimization.objective==0. && optimum.optimization.iterations==0 &&
                      optimum.optimization.function_evaluations==1,
                  "Prescribed zero state at a two-sided derivative boundary permits the exact feasible optimum");
            const int offset=cold?2:0;
            check(calls.size()==static_cast<std::size_t>(offset+8),
                  "Exactly three first-node numerical calls and five later calls, plus optional rollout");
            for(const auto& call:calls)
                check(call.p==problem.parameters && (call.t!=2. || call.x==problem.initial_state),
                      "Numerical defects never perturb prescribed parameters or prescribed initial state");
            if(cold)check(calls[0].t==2. && calls[1].t==3. && calls[0].x==scalar(0.) && calls[1].x==scalar(1.),
                          "Cold rollout preserves its nominal map order");
            check(calls[offset].u==scalar(1.) && calls[offset+1].u(0)<1. && calls[offset+2].u(0)>1. &&
                      calls[offset+3].x==scalar(1.) && calls[offset+4].x(0)<1. && calls[offset+5].x(0)>1. &&
                      calls[offset+6].u(0)<1. && calls[offset+7].u(0)>1.,
                  "First input probes and later state/input probes follow the original requested order");
            for(int j=offset;j<offset+8;++j)
                check(calls[j].t==(j<offset+3?2.:3.),"Each numerical probe retains its interval time");

            // Now a later free node is itself at the boundary. Its state
            // derivative is required, unlike the derivative at the first node.
            guess.controls.setZero();guess.states=Matrix::Zero(1,3);calls.clear();
            const auto failed=solve_multiple_shooting(problem,guess,opts);
            check(failed.optimization.status==NumericalStatus::numerical_failure &&
                      calls.size()==6 && calls[3].x==scalar(0.) && calls[4].x(0)<0.,
                  "A later free-node invalid state derivative remains a numerical failure");
        }
    }
    // Nonoptimal one-interval initial guess; independent reduction minimizes
    // .5*u^2+.5*(u-3)^2, with unique u=1.5 and x1=u.
    MultipleShootingProblem p;
    p.initial_state=scalar(0.);p.horizon=1;p.system={1,1,0,0,1.,{}, {}};
    bool held=true;
    p.system.transition.value=[&](double,const Vector& x,const Vector& u,const Vector&){
        held=held&&x==p.initial_state;return scalar(std::sqrt(x(0))+u(0));};
    p.stage_cost=[](double,const Vector&,const Vector& u){return StageObjectiveEvaluation{.5*u.squaredNorm(),scalar(0.),u};};
    p.terminal_cost=[](double,const Vector& x){const Vector r=x-scalar(3.);return ObjectiveEvaluation{.5*r.squaredNorm(),r};};
    NonlinearProgramOptions opts;opts.feasibility_tolerance=1e-8;opts.optimality_tolerance=1e-7;
    const auto optimum=solve_multiple_shooting(p,{},opts);
    check(optimum.complete() && optimum.optimization.iterations>0 && held &&
              std::abs(optimum.controls(0)-1.5)<1e-6 && std::abs(optimum.states(0,1)-1.5)<1e-6 &&
              std::abs(optimum.optimization.objective-2.25)<1e-10,
          "Numerical first-node input-only defects retain the independent nonoptimal-start solution");
    bool rejected=false;
    try {(void)evaluate_model_jacobian(p.system.transition,{0.,scalar(0.),scalar(1.),Vector{}});}
    catch(const NonfiniteEvaluation&){rejected=true;}
    check(rejected,"Public full Jacobians still validate the state derivative at the prescribed point");
    for(bool joint:{false,true}) {
        const auto invalid=[](double,const Vector&,const Vector&,const Vector&){
            return ModelJacobian{Matrix::Constant(1,1,std::numeric_limits<double>::infinity()),
                                 Matrix::Ones(1,1),Matrix(1,0)};};
        if(joint)p.system.transition.joint=[&](double t,const Vector& x,const Vector& u,const Vector& q){
            return ModelEvaluation{p.system.transition.value(t,x,u,q),invalid(t,x,u,q)};};
        else p.system.transition.jacobian=invalid;
        const auto failed=solve_multiple_shooting(p,{},opts);
        check(failed.optimization.status==NumericalStatus::numerical_failure,
              "Supplied analytic or joint state derivative validation remains strict at the prescribed node");
        p.system.transition.jacobian={};p.system.transition.joint={};
    }
    // A genuinely requested invalid input derivative cannot be discarded.
    p.system.transition.value=[](double,const Vector&,const Vector& u,const Vector&){return scalar(std::sqrt(u(0)));};
    const auto failed=solve_multiple_shooting(p,{},opts);
    check(failed.optimization.status==NumericalStatus::numerical_failure,
          "Required first-node input derivative remains strictly validated");
}

} // namespace

int main() {
    long_horizon_terminal_and_move_constraints();
    one_iteration_command_policy();
    joint_interval_evaluation();
    soft_path_and_terminal_constraints();
    terminal_and_input_rate_constraints();
    domain_backtracking();
    callback_workspace_values();
    mpc_warm_start_survives_infeasible_call();
    mpc_warm_start_with_changing_path_activity(16);
    mpc_warm_start_with_changing_path_activity(32);
    mpc_shifted_activity_with_one_qp_iteration();
    auto problem = integrator();
    NonlinearMpc controller(problem);
    const auto plan = controller.solve(2., scalar(0.));
    if (!plan.complete()) {
        throw std::runtime_error(plan.optimization.message);
    }
    check(plan.first_input().has_value(), "A valid control must be available");
    check(plan.controls.isApprox(Matrix::Constant(1, 2, 0.75), 2e-5),
          "Independent constrained solution");
    check(std::abs(plan.states(0, 2) - 1.5) < 2e-6, "Active path constraint at the final interval");
    check(std::abs(plan.optimization.objective - 1.6875) < 1e-5,
          "Shooting scales the stage objective");
    check((plan.states.rightCols(2) - plan.states.leftCols(2) - plan.controls).norm() < 2e-6,
          "Shooting intervals meet their equality defects");

    problem.lower_state = Matrix::Constant(1, 3, 0.0);
    const auto failed = NonlinearMpc(problem).solve(2., scalar(-0.1));
    check(failed.optimization.status == NumericalStatus::infeasible && !failed.first_input(),
          "A fixed initial state outside its node bounds cannot issue a command");
    representable_affine_time_grid();
    prescribed_numeric_shooting_parameters();
    prescribed_initial_shooting_state();
}

#include <control_library/multiple_shooting.hpp>
#include <control_library/optimal.hpp>

#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
#include "nonlinear_program_profile.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Matrix make_matrix(Eigen::Index rows, Eigen::Index columns, const std::vector<double>& values) {
    Matrix result(rows, columns);
    for (Eigen::Index i = 0; i < rows; ++i) {
        for (Eigen::Index j = 0; j < columns; ++j) {
            result(i, j) = values[static_cast<std::size_t>(i * columns + j)];
        }
    }
    return result;
}

void benchmark_horizon(Eigen::Index horizon) {
    const Matrix A = make_matrix(4, 4,
                                 {0.82, 0.04, 0.00, 0.00, -0.02, 0.79, 0.03, 0.00, 0.00, -0.01,
                                  0.76, 0.02, 0.02, 0.00, -0.03, 0.73});
    const Matrix B = make_matrix(4, 2, {0.08, 0.01, 0.02, 0.07, 0.01, -0.03, 0.00, 0.05});
    const Matrix Q = Matrix::Identity(4, 4);
    const Matrix R = 0.4 * Matrix::Identity(2, 2);
    const Matrix terminal = 2.0 * Q;
    const Vector initial = (Vector(4) << 0.8, -0.5, 0.4, -0.2).finished();
    DifferentiableModelMap transition;
    transition.value = [A, B](double, const Vector& state, const Vector& input, const Vector&) {
        return Vector(A * state + B * input);
    };
    transition.jacobian = [A, B](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{A, B, Matrix(4, 0)};
    };

    MultipleShootingProblem problem;
    problem.system = {4, 2, 0, 0, 0.05, transition, {}};
    problem.horizon = horizon;
    problem.initial_state = initial;
    problem.parameters = Vector(0);
    problem.stage_cost = [Q, R](double, const Vector& state, const Vector& input) {
        return StageObjectiveEvaluation{0.5 * state.dot(Q * state) + 0.5 * input.dot(R * input),
                                        Q * state, R * input};
    };
    problem.terminal_cost = [terminal](double, const Vector& state) {
        return ObjectiveEvaluation{0.5 * state.dot(terminal * state), terminal * state};
    };

    const DiscreteStateSpace reference_model{A, B, Matrix(0, 4), Matrix(0, 2), 0.05};
    const auto reference_gain = finite_horizon_dlqr(reference_model, Q, R, terminal, horizon);
    Matrix reference_controls(2, horizon);
    Matrix reference_states(4, horizon + 1);
    reference_states.col(0) = initial;
    double reference_objective = 0.0;
    for (Eigen::Index stage = 0; stage < horizon; ++stage) {
        const Vector input =
            -reference_gain.K[static_cast<std::size_t>(stage)] * reference_states.col(stage);
        reference_controls.col(stage) = input;
        const Vector state = reference_states.col(stage);
        reference_objective += 0.5 * state.dot(Q * state) + 0.5 * input.dot(R * input);
        reference_states.col(stage + 1) = A * state + B * input;
    }
    reference_objective +=
        0.5 * reference_states.col(horizon).dot(terminal * reference_states.col(horizon));

    const auto solve = [&] { return solve_multiple_shooting(problem); };
    const auto validate = [&](const MultipleShootingResult& result) {
        if (!result.complete()) {
            throw std::runtime_error("Multiple-shooting benchmark failed to converge");
        }
        const double control_error = (result.controls - reference_controls).norm();
        const double objective_error =
            std::abs(result.optimization.objective - reference_objective);
        double maximum_defect = 0.0;
        for (Eigen::Index stage = 0; stage < horizon; ++stage) {
            const Vector defect = result.states.col(stage + 1) - A * result.states.col(stage) -
                                  B * result.controls.col(stage);
            maximum_defect = std::max(maximum_defect, defect.stableNorm());
        }
        if (control_error > 2e-4 || objective_error > 1e-5 || maximum_defect > 2e-7) {
            throw std::runtime_error(
                "Multiple-shooting result differs from the condensed LQR oracle");
        }
        return std::pair<double, double>(control_error, maximum_defect);
    };

    const auto reference_result = solve();
    const auto [reference_control_error, reference_defect] = validate(reference_result);
    constexpr int repetitions = 9;
    std::vector<double> timings;
    double checksum = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        const auto warmup_result = solve();
        checksum += validate(warmup_result).first;
    }
    double maximum_control_error = reference_control_error;
    double maximum_defect = reference_defect;
    Eigen::Index iterations = 0;
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    detail::reset_nonlinear_program_profile();
#endif
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const auto [control_error, defect] = validate(result);
        maximum_control_error = std::max(maximum_control_error, control_error);
        maximum_defect = std::max(maximum_defect, defect);
        iterations = result.optimization.iterations;
        checksum += result.optimization.objective;
    }

    std::cout << "Linear quadratic multiple shooting, n=4, m=2, horizon " << horizon
              << ", median of 9 solves\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Iterations " << iterations << ", control error " << maximum_control_error
              << ", maximum defect " << maximum_defect << ", objective error "
              << std::abs(reference_result.optimization.objective - reference_objective)
              << ", checksum " << checksum << '\n';
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    const auto profile = detail::nonlinear_program_profile();
    std::cout << "Direct equality QP attempts/successes over " << repetitions << " solves "
              << profile.direct_equality_qp_attempts << "/" << profile.direct_equality_qp_successes
              << ", splitting iterations " << profile.exact_qp_iterations << '\n';
#endif
}

struct NonlinearShootingFixture {
    MultipleShootingProblem problem;
    MultipleShootingGuess guess;
    Matrix reference_states;
    Matrix reference_controls;
    double reference_objective{0.0};
};

NonlinearShootingFixture make_nonlinear_shooting_fixture(Eigen::Index horizon) {
    constexpr Eigen::Index n = 4;
    constexpr Eigen::Index m = 2;
    DifferentiableModelMap transition;
    transition.value = [](double, const Vector& x, const Vector& u, const Vector&) {
        Vector next(4);
        next(0) = 0.82 * x(0) + 0.05 * std::sin(x(1)) + 0.12 * u(0);
        next(1) = 0.78 * x(1) + 0.04 * x(0) * x(0) + 0.08 * (u(1) - 0.15);
        next(2) = 0.74 * x(2) + 0.03 * std::sin(x(3)) - 0.05 * x(0) * x(1);
        next(3) = 0.70 * x(3) + 0.02 * x(2) * x(2) + 0.06 * (u(1) - 0.15);
        return next;
    };
    transition.jacobian = [](double, const Vector& x, const Vector&, const Vector&) {
        Matrix state(4, 4), input = Matrix::Zero(4, 2);
        state << 0.82, 0.05 * std::cos(x(1)), 0.0, 0.0,
            0.08 * x(0), 0.78, 0.0, 0.0,
            -0.05 * x(1), -0.05 * x(0), 0.74, 0.03 * std::cos(x(3)),
            0.0, 0.0, 0.04 * x(2), 0.70;
        input(0, 0) = 0.12;
        input(1, 1) = 0.08;
        input(3, 1) = 0.06;
        return ModelJacobian{std::move(state), std::move(input), Matrix(4, 0)};
    };

    NonlinearShootingFixture fixture;
    auto& problem = fixture.problem;
    problem.system = {n, m, 0, 0, 0.08, transition, {}};
    problem.initial_time = 0.3;
    problem.horizon = horizon;
    problem.initial_state = Vector::Zero(n);
    problem.parameters = Vector(0);
    const Matrix state_weight = (Vector(n) << 2.0, 1.5, 1.1, 0.8).finished().asDiagonal();
    const Matrix terminal_weight = 3.0 * state_weight;
    const Matrix input_weight = (Vector(m) << 0.4, 0.6).finished().asDiagonal();

    fixture.reference_controls.resize(m, horizon);
    fixture.reference_states.resize(n, horizon + 1);
    fixture.reference_states.col(0) = problem.initial_state;
    Matrix cost_controls(m, horizon);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        fixture.reference_controls(0, k) = 0.0;
        fixture.reference_controls(1, k) = 0.15;
        cost_controls.col(k) << fixture.reference_controls(0, k), 0.22;
        fixture.reference_states.col(k + 1) = transition.value(
            problem.initial_time + k * problem.system.sample_time, fixture.reference_states.col(k),
            fixture.reference_controls.col(k), problem.parameters);
    }
    const double initial_time = problem.initial_time;
    const double sample_time = problem.system.sample_time;
    const Matrix reference_states = fixture.reference_states;
    problem.stage_cost = [state_weight, input_weight, cost_controls, reference_states, initial_time,
                          sample_time](double time, const Vector& state, const Vector& input) {
        const Eigen::Index k =
            static_cast<Eigen::Index>(std::llround((time - initial_time) / sample_time));
        const Vector state_error = state - reference_states.col(k);
        const Vector input_error = input - cost_controls.col(k);
        return StageObjectiveEvaluation{0.5 * state_error.dot(state_weight * state_error) +
                                            0.5 * input_error.dot(input_weight * input_error),
                                        state_weight * state_error,
                                        input_weight * input_error};
    };
    const Vector terminal_state = fixture.reference_states.col(horizon);
    problem.terminal_cost = [terminal_weight, terminal_state](double, const Vector& state) {
        const Vector error = state - terminal_state;
        return ObjectiveEvaluation{0.5 * error.dot(terminal_weight * error),
                                   terminal_weight * error};
    };
    problem.lower_input = (Vector(m) << -0.25, -0.2).finished();
    problem.upper_input = (Vector(m) << 0.25, 0.25).finished();
    problem.path_constraint.evaluate = [](double, const Vector& state,
                                          const Vector& input) -> ValueJacobian {
        Matrix jacobian = Matrix::Zero(1, state.size() + input.size());
        jacobian.leftCols(state.size()) = (0.04 * state).transpose();
        jacobian(0, state.size() + 1) = 1.0;
        return {Vector::Constant(1, input(1) + 0.02 * state.squaredNorm()),
                std::move(jacobian)};
    };
    problem.path_constraint.upper = Vector::Constant(1, 0.15);

    const Vector check_state = (Vector(n) << 0.2, -0.1, 0.07, 0.03).finished();
    const Vector check_input = (Vector(m) << -0.04, 0.08).finished();
    const auto path_value =
        problem.path_constraint.evaluate(problem.initial_time, check_state, check_input);
    double path_jacobian_error = 0.0;
    constexpr double path_perturbation = 1e-6;
    for (Eigen::Index column = 0; column < n + m; ++column) {
        Vector state_plus = check_state, state_minus = check_state;
        Vector input_plus = check_input, input_minus = check_input;
        if (column < n) {
            state_plus[column] += path_perturbation;
            state_minus[column] -= path_perturbation;
        } else {
            input_plus[column - n] += path_perturbation;
            input_minus[column - n] -= path_perturbation;
        }
        const double upper =
            problem.path_constraint.evaluate(problem.initial_time, state_plus, input_plus).value[0];
        const double lower =
            problem.path_constraint.evaluate(problem.initial_time, state_minus, input_minus).value[0];
        const double finite_difference = (upper - lower) / (2.0 * path_perturbation);
        path_jacobian_error =
            std::max(path_jacobian_error,
                     std::abs(finite_difference - path_value.jacobian(0, column)));
    }
    if (path_jacobian_error > 2e-10)
        throw std::runtime_error("Nonlinear shooting path Jacobian failed finite differences");

    fixture.guess.controls = fixture.reference_controls;
    fixture.guess.states.resize(n, horizon + 1);
    fixture.guess.states.col(0) = problem.initial_state;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        fixture.guess.controls(0, k) += 0.025 * std::cos(0.17 * static_cast<double>(k + 1));
        fixture.guess.controls(1, k) = 0.04;
        fixture.guess.states.col(k + 1) = transition.value(
            problem.initial_time + k * problem.system.sample_time, fixture.guess.states.col(k),
            fixture.guess.controls.col(k), problem.parameters);
    }
    fixture.reference_objective = 0.5 * input_weight(1, 1) * (0.15 - 0.22) * (0.15 - 0.22) *
                                  static_cast<double>(horizon);
    return fixture;
}

double validate_nonlinear_shooting_result(const NonlinearShootingFixture& fixture,
                                          const MultipleShootingResult& result) {
    const Eigen::Index horizon = fixture.problem.horizon;
    if (!result.complete()) {
        std::cerr << "Nonlinear multiple shooting horizon " << horizon << " stopped with "
                  << static_cast<int>(result.optimization.status) << " after "
                  << result.optimization.iterations << " iterations, feasibility "
                  << result.optimization.feasibility_residual << ", stationarity "
                  << result.optimization.stationarity_residual << ": "
                  << result.optimization.message << '\n';
        throw std::runtime_error("Nonlinear multiple-shooting benchmark did not converge");
    }
    const double state_error = (result.states - fixture.reference_states).stableNorm();
    const double control_error = (result.controls - fixture.reference_controls).stableNorm();
    double maximum_defect = 0.0;
    double maximum_bound_violation = 0.0;
    double maximum_path_violation = 0.0;
    double maximum_path_multiplier_error = 0.0;
    if (result.optimization.constraint_multipliers.size() != 5 * horizon)
        throw std::runtime_error("Nonlinear shooting returned an invalid multiplier vector");
    for (Eigen::Index k = 0; k < horizon; ++k) {
        const double time = fixture.problem.initial_time + k * fixture.problem.system.sample_time;
        const Vector next = fixture.problem.system.transition.value(
            time, result.states.col(k), result.controls.col(k), fixture.problem.parameters);
        maximum_defect = std::max(maximum_defect,
                                  (result.states.col(k + 1) - next).stableNorm());
        maximum_bound_violation = std::max(
            maximum_bound_violation,
            (result.controls.col(k) - fixture.problem.upper_input).cwiseMax(0.0).maxCoeff());
        maximum_bound_violation = std::max(
            maximum_bound_violation,
            (fixture.problem.lower_input - result.controls.col(k)).cwiseMax(0.0).maxCoeff());
        const double path_value =
            result.controls(1, k) + 0.02 * result.states.col(k).squaredNorm();
        maximum_path_violation =
            std::max(maximum_path_violation, std::max(0.0, path_value - 0.15));
        const double path_multiplier = result.optimization.constraint_multipliers[4 * horizon + k];
        if (path_multiplier < 0.0)
            throw std::runtime_error("Active path upper bound has an invalid multiplier sign");
        maximum_path_multiplier_error =
            std::max(maximum_path_multiplier_error, std::abs(path_multiplier - 0.042));
    }
    if (state_error > 2e-4 || control_error > 2e-4 || maximum_defect > 1e-7 ||
        maximum_bound_violation > 1e-7 || maximum_path_violation > 1e-7 ||
        maximum_path_multiplier_error > 1e-4 ||
        std::abs(result.optimization.objective - fixture.reference_objective) > 1e-5 ||
        std::abs(result.controls.row(1).maxCoeff() - 0.15) > 1e-5) {
        throw std::runtime_error("Nonlinear multiple shooting missed its planted path-constrained optimum");
    }
    return state_error + control_error + maximum_defect;
}

void benchmark_nonlinear_horizon(Eigen::Index horizon) {
    const auto fixture = make_nonlinear_shooting_fixture(horizon);
    NonlinearProgramOptions options;
    options.maximum_iterations = 300;
    options.feasibility_tolerance = 1e-7;
    options.optimality_tolerance = 1e-6;
    const auto solve = [&] {
        return solve_multiple_shooting(fixture.problem, fixture.guess, options);
    };
    const double first_error = validate_nonlinear_shooting_result(fixture, solve());
    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    double maximum_error = first_error;
    double objective_checksum = 0.0;
    Eigen::Index iterations = 0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        const auto result = solve();
        maximum_error = std::max(maximum_error,
                                 validate_nonlinear_shooting_result(fixture, result));
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        maximum_error = std::max(maximum_error,
                                 validate_nonlinear_shooting_result(fixture, result));
        objective_checksum += result.optimization.objective;
        iterations += result.optimization.iterations;
    }
    std::cout << "Constrained nonlinear multiple shooting, n=4, m=2, nodes " << horizon + 1
              << ", active path constraint, median of 9 cold solves\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Mean iterations " << static_cast<double>(iterations) / repetitions
              << ", maximum state/control/defect error " << maximum_error
              << ", objective error "
              << std::abs(objective_checksum / repetitions - fixture.reference_objective) << '\n';
}

#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
void benchmark_nonlinear_horizon_profile(Eigen::Index horizon) {
    const auto fixture = make_nonlinear_shooting_fixture(horizon);
    NonlinearProgramOptions options;
    options.maximum_iterations = 300;
    options.feasibility_tolerance = 1e-7;
    options.optimality_tolerance = 1e-6;
    const auto solve = [&] {
        return solve_multiple_shooting(fixture.problem, fixture.guess, options);
    };
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate_nonlinear_shooting_result(fixture, solve());
    }

    constexpr int repetitions = 9;
    std::vector<double> total_timings;
    total_timings.reserve(repetitions);
    detail::NonlinearProgramProfile sums;
    Eigen::Index outer_iterations = 0;
    Eigen::Index function_evaluations = 0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        detail::reset_nonlinear_program_profile();
        const auto start = Clock::now();
        const auto result = solve();
        total_timings.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const auto profile = detail::nonlinear_program_profile();
        sums.multiple_shooting_constraint_callback_ms +=
            profile.multiple_shooting_constraint_callback_ms;
        sums.multiple_shooting_constraint_buffer_init_ms +=
            profile.multiple_shooting_constraint_buffer_init_ms;
        sums.multiple_shooting_constraint_callback_calls +=
            profile.multiple_shooting_constraint_callback_calls;
        sums.exact_qp_assembly_ms += profile.exact_qp_assembly_ms;
        sums.exact_qp_setup_ms += profile.exact_qp_setup_ms;
        sums.exact_qp_solve_ms += profile.exact_qp_solve_ms;
        sums.exact_qp_calls += profile.exact_qp_calls;
        sums.exact_qp_solve_attempts += profile.exact_qp_solve_attempts;
        sums.exact_qp_warm_started_calls += profile.exact_qp_warm_started_calls;
        sums.exact_qp_cold_retries += profile.exact_qp_cold_retries;
        sums.exact_qp_iterations += profile.exact_qp_iterations;
        sums.exact_qp_budget_exhaustions += profile.exact_qp_budget_exhaustions;
        sums.direct_equality_qp_ms += profile.direct_equality_qp_ms;
        sums.direct_equality_qp_attempts += profile.direct_equality_qp_attempts;
        sums.direct_equality_qp_successes += profile.direct_equality_qp_successes;
        sums.relaxed_qp_assembly_ms += profile.relaxed_qp_assembly_ms;
        sums.relaxed_qp_setup_ms += profile.relaxed_qp_setup_ms;
        sums.relaxed_qp_solve_ms += profile.relaxed_qp_solve_ms;
        sums.relaxed_qp_calls += profile.relaxed_qp_calls;
        sums.relaxed_qp_iterations += profile.relaxed_qp_iterations;
        sums.relaxed_qp_budget_exhaustions += profile.relaxed_qp_budget_exhaustions;
        outer_iterations += result.optimization.iterations;
        function_evaluations += result.optimization.function_evaluations;
        (void)validate_nonlinear_shooting_result(fixture, result);
    }

    constexpr Eigen::Index n = 4;
    constexpr Eigen::Index m = 2;
    constexpr Eigen::Index path_rows = 1;
    const Eigen::Index decision_dimension = horizon * (n + m);
    const Eigen::Index constraint_rows = horizon * (n + path_rows);
    const auto matrix_bytes = [](Eigen::Index rows, Eigen::Index columns) {
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns) * sizeof(double);
    };
    const double scale = 1.0 / repetitions;
    std::cout << "Multiple-shooting phase profile, state=4, input=2, nodes " << horizon + 1
              << ", median of 9 cold solves\n"
              << std::setprecision(10) << "End-to-end median " << median(total_timings)
              << " ms, range " << *std::min_element(total_timings.begin(), total_timings.end())
              << " to " << *std::max_element(total_timings.begin(), total_timings.end()) << " ms\n"
              << "Decision/constraint dimensions " << decision_dimension << "/" << constraint_rows
              << "; dense shooting Jacobian bytes " << matrix_bytes(constraint_rows, decision_dimension)
              << "; dense QP row-matrix bytes " << matrix_bytes(decision_dimension + constraint_rows,
                                                                 decision_dimension)
              << '\n'
              << "Constraint callback mean count "
              << static_cast<double>(sums.multiple_shooting_constraint_callback_calls) * scale
              << ", total/buffer-init ms per solve "
              << sums.multiple_shooting_constraint_callback_ms * scale << "/"
              << sums.multiple_shooting_constraint_buffer_init_ms * scale << '\n'
              << "Outer iterations/function evaluations mean per solve "
              << static_cast<double>(outer_iterations) * scale << "/"
              << static_cast<double>(function_evaluations) * scale << '\n'
              << "Exact QP mean calls " << static_cast<double>(sums.exact_qp_calls) * scale
              << ", assembly/setup/solve ms per solve " << sums.exact_qp_assembly_ms * scale << "/"
              << sums.exact_qp_setup_ms * scale << "/" << sums.exact_qp_solve_ms * scale << '\n'
              << "Exact QP mean ADMM iterations per solve "
              << static_cast<double>(sums.exact_qp_iterations) * scale
              << ", mean iterations per exact call "
              << (sums.exact_qp_calls == 0
                      ? 0.0
                      : static_cast<double>(sums.exact_qp_iterations) / sums.exact_qp_calls)
              << ", budget exhaustions " << sums.exact_qp_budget_exhaustions << '\n'
              << "Exact QP solve attempts/warm-started/cold-retry means per solve "
              << static_cast<double>(sums.exact_qp_solve_attempts) * scale << "/"
              << static_cast<double>(sums.exact_qp_warm_started_calls) * scale << "/"
              << static_cast<double>(sums.exact_qp_cold_retries) * scale << '\n'
              << "Direct equality QP mean attempts/successes/ms per solve "
              << static_cast<double>(sums.direct_equality_qp_attempts) * scale << "/"
              << static_cast<double>(sums.direct_equality_qp_successes) * scale << "/"
              << sums.direct_equality_qp_ms * scale << '\n'
              << "Relaxed QP mean calls " << static_cast<double>(sums.relaxed_qp_calls) * scale
              << ", assembly/setup/solve ms per solve " << sums.relaxed_qp_assembly_ms * scale << "/"
              << sums.relaxed_qp_setup_ms * scale << "/" << sums.relaxed_qp_solve_ms * scale << '\n'
              << "Relaxed QP mean ADMM iterations per solve "
              << static_cast<double>(sums.relaxed_qp_iterations) * scale
              << ", budget exhaustions " << sums.relaxed_qp_budget_exhaustions << '\n';
}
#endif

void benchmark_nonlinear_mpc_warm_start(Eigen::Index horizon) {
    const auto fixture = make_nonlinear_shooting_fixture(horizon);
    NonlinearProgramOptions options;
    options.maximum_iterations = 300;
    options.feasibility_tolerance = 1e-7;
    options.optimality_tolerance = 1e-6;

    std::vector<Vector> initial_states;
    initial_states.reserve(5);
    for (Eigen::Index sample = 0; sample < 5; ++sample) {
        const double index = static_cast<double>(sample);
        Vector state(4);
        state << 0.003 * index, -0.002 * index, 0.001 * std::sin(0.4 * index),
            -0.0015 * index;
        initial_states.push_back(std::move(state));
    }

    std::vector<MultipleShootingProblem> sequence_problems;
    sequence_problems.reserve(initial_states.size());
    for (const auto& state : initial_states) {
        sequence_problems.push_back(fixture.problem);
        sequence_problems.back().initial_state = state;
    }

    const auto validate = [&](const MultipleShootingResult& result,
                              const Vector& initial_state) {
        if (!result.complete() || result.controls.cols() != horizon ||
            result.states.cols() != horizon + 1 || !result.controls.allFinite() ||
            !result.states.allFinite()) {
            throw std::runtime_error("Nonlinear MPC warm-start profile did not converge");
        }
        if ((result.states.col(0) - initial_state).stableNorm() > 1e-12) {
            throw std::runtime_error("Nonlinear MPC returned the wrong initial state");
        }

        double maximum_defect = 0.0;
        double maximum_bound_violation = 0.0;
        double maximum_path_violation = 0.0;
        for (Eigen::Index k = 0; k < horizon; ++k) {
            const double time = fixture.problem.initial_time +
                                k * fixture.problem.system.sample_time;
            const Vector next = fixture.problem.system.transition.value(
                time, result.states.col(k), result.controls.col(k), fixture.problem.parameters);
            maximum_defect = std::max(
                maximum_defect, (result.states.col(k + 1) - next).stableNorm());
            maximum_bound_violation = std::max(
                maximum_bound_violation,
                (result.controls.col(k) - fixture.problem.upper_input).cwiseMax(0.0).maxCoeff());
            maximum_bound_violation = std::max(
                maximum_bound_violation,
                (fixture.problem.lower_input - result.controls.col(k)).cwiseMax(0.0).maxCoeff());
            const double path_value = result.controls(1, k) +
                                      0.02 * result.states.col(k).squaredNorm();
            maximum_path_violation =
                std::max(maximum_path_violation, std::max(0.0, path_value - 0.15));
        }
        if (maximum_defect > 1e-7 || maximum_bound_violation > 1e-7 ||
            maximum_path_violation > 1e-7 ||
            result.optimization.stationarity_residual > 1e-4 ||
            result.optimization.feasibility_residual > 1e-7) {
            throw std::runtime_error("Nonlinear MPC warm-start profile violated its KKT checks");
        }
    };

    constexpr int repetitions = 9;
    std::vector<double> warm_timings;
    std::vector<double> controls_only_timings;
    std::vector<double> cold_timings;
    warm_timings.reserve(repetitions);
    controls_only_timings.reserve(repetitions);
    cold_timings.reserve(repetitions);
    Eigen::Index warm_iterations = 0;
    Eigen::Index controls_only_iterations = 0;
    Eigen::Index cold_iterations = 0;
    Eigen::Index warm_function_evaluations = 0;
    Eigen::Index controls_only_function_evaluations = 0;
    Eigen::Index cold_function_evaluations = 0;
    double warm_transition_calls = 0.0;
    double controls_only_transition_calls = 0.0;
    double cold_transition_calls = 0.0;
    double maximum_control_difference = 0.0;
    double maximum_state_difference = 0.0;

    for (int repetition = 0; repetition < repetitions; ++repetition) {
        NonlinearMpc controller(fixture.problem, options);
        std::vector<MultipleShootingResult> warm_results;
        std::vector<MultipleShootingResult> controls_only_results;
        std::vector<MultipleShootingResult> cold_results;
        warm_results.reserve(initial_states.size());
        controls_only_results.reserve(initial_states.size());
        cold_results.reserve(initial_states.size());

        const auto solve_warm_sequence = [&] {
            const auto start = Clock::now();
            for (const auto& state : initial_states) {
                warm_results.push_back(controller.solve(fixture.problem.initial_time, state));
            }
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        const auto solve_controls_only_sequence = [&] {
            Matrix control_guess;
            const auto start = Clock::now();
            for (const auto& problem : sequence_problems) {
                auto result = solve_multiple_shooting(problem, {control_guess, {}}, options);
                if (!result.complete()) {
                    throw std::runtime_error("Controls-only nonlinear MPC profile did not converge");
                }
                control_guess.resize(result.controls.rows(), result.controls.cols());
                control_guess.leftCols(control_guess.cols() - 1) =
                    result.controls.rightCols(control_guess.cols() - 1);
                control_guess.col(control_guess.cols() - 1) =
                    result.controls.col(result.controls.cols() - 1);
                controls_only_results.push_back(std::move(result));
            }
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        const auto solve_cold_sequence = [&] {
            const auto start = Clock::now();
            for (const auto& problem : sequence_problems) {
                cold_results.push_back(solve_multiple_shooting(problem, {}, options));
            }
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };

        double warm_time = 0.0;
        double controls_only_time = 0.0;
        double cold_time = 0.0;
        if (repetition % 3 == 0) {
            warm_time = solve_warm_sequence();
            controls_only_time = solve_controls_only_sequence();
            cold_time = solve_cold_sequence();
        } else if (repetition % 3 == 1) {
            controls_only_time = solve_controls_only_sequence();
            cold_time = solve_cold_sequence();
            warm_time = solve_warm_sequence();
        } else {
            cold_time = solve_cold_sequence();
            warm_time = solve_warm_sequence();
            controls_only_time = solve_controls_only_sequence();
        }
        warm_timings.push_back(warm_time);
        controls_only_timings.push_back(controls_only_time);
        cold_timings.push_back(cold_time);

        for (std::size_t sample = 0; sample < initial_states.size(); ++sample) {
            const auto& warm = warm_results[sample];
            const auto& controls_only = controls_only_results[sample];
            const auto& cold = cold_results[sample];
            validate(warm, initial_states[sample]);
            validate(controls_only, initial_states[sample]);
            validate(cold, initial_states[sample]);
            const double control_difference = std::max(
                (warm.controls - cold.controls).stableNorm(),
                (controls_only.controls - cold.controls).stableNorm());
            const double state_difference = std::max(
                (warm.states - cold.states).stableNorm(),
                (controls_only.states - cold.states).stableNorm());
            maximum_control_difference = std::max(maximum_control_difference, control_difference);
            maximum_state_difference = std::max(maximum_state_difference, state_difference);
            if (control_difference > 2e-4 || state_difference > 2e-4 ||
                std::abs(warm.optimization.objective - cold.optimization.objective) > 1e-5 ||
                std::abs(controls_only.optimization.objective - cold.optimization.objective) >
                    1e-5) {
                throw std::runtime_error("Warm and cold nonlinear MPC solves disagree");
            }
            warm_iterations += warm.optimization.iterations;
            controls_only_iterations += controls_only.optimization.iterations;
            cold_iterations += cold.optimization.iterations;
            warm_function_evaluations += warm.optimization.function_evaluations;
            controls_only_function_evaluations += controls_only.optimization.function_evaluations;
            cold_function_evaluations += cold.optimization.function_evaluations;
            const double horizon_size = static_cast<double>(horizon);
            warm_transition_calls += horizon_size *
                                     static_cast<double>(warm.optimization.function_evaluations + 1);
            controls_only_transition_calls +=
                horizon_size * static_cast<double>(controls_only.optimization.function_evaluations + 1);
            cold_transition_calls +=
                horizon_size * static_cast<double>(cold.optimization.function_evaluations + 1);
        }
    }

    const double warm_median = median(warm_timings);
    const double controls_only_median = median(controls_only_timings);
    const double cold_median = median(cold_timings);
    std::cout << "Nonlinear MPC repeated solves, n=4, m=2, nodes " << horizon + 1
              << ", five slowly varying initial states, median of 9 sequences\n"
              << std::setprecision(10) << "NonlinearMpc warm median " << warm_median << " ms, range "
              << *std::min_element(warm_timings.begin(), warm_timings.end()) << " to "
              << *std::max_element(warm_timings.begin(), warm_timings.end())
              << " ms; manual control warm median " << controls_only_median << " ms, range "
              << *std::min_element(controls_only_timings.begin(), controls_only_timings.end())
              << " to "
              << *std::max_element(controls_only_timings.begin(), controls_only_timings.end())
              << " ms; cold median " << cold_median << " ms, range "
              << *std::min_element(cold_timings.begin(), cold_timings.end()) << " to "
              << *std::max_element(cold_timings.begin(), cold_timings.end()) << " ms; speed ratios "
              << "cold/MPC-warm " << cold_median / warm_median << ", cold/manual-warm "
              << cold_median / controls_only_median << ", manual-warm/MPC-warm "
              << controls_only_median / warm_median << '\n'
              << "Mean iterations per solve, NonlinearMpc "
              << static_cast<double>(warm_iterations) /
                     static_cast<double>(repetitions * initial_states.size())
              << ", manual warm "
              << static_cast<double>(controls_only_iterations) /
                     static_cast<double>(repetitions * initial_states.size())
              << ", cold "
              << static_cast<double>(cold_iterations) /
                     static_cast<double>(repetitions * initial_states.size())
              << "; mean callback evaluations per solve, NonlinearMpc "
              << static_cast<double>(warm_function_evaluations) /
                     static_cast<double>(repetitions * initial_states.size())
              << ", manual warm "
              << static_cast<double>(controls_only_function_evaluations) /
                     static_cast<double>(repetitions * initial_states.size())
              << ", cold "
              << static_cast<double>(cold_function_evaluations) /
                     static_cast<double>(repetitions * initial_states.size())
              << "; mean transition callback evaluations per five-solve sequence, NonlinearMpc "
              << warm_transition_calls / repetitions << ", manual warm "
              << controls_only_transition_calls / repetitions << ", cold "
              << cold_transition_calls / repetitions
              << "; maximum solution differences versus cold, controls and states "
              << maximum_control_difference << " and " << maximum_state_difference << '\n';
}

void benchmark_coupled_path_mpc(Eigen::Index horizon) {
    static constexpr Eigen::Index n = 4;
    static constexpr Eigen::Index m = 2;
    const Matrix A = (Matrix(n, n) << 0.76, 0.08, -0.02, 0.03,
                      -0.03, 0.74, 0.06, 0.04, 0.05, 0.02, 0.7, -0.07,
                      0.04, -0.03, 0.09, 0.65).finished();
    const Matrix B = (Matrix(n, m) << 0.22, -0.04, 0.08, 0.21, 0.12, 0.07, -0.05, 0.17).finished();
    const Vector target = (Vector(m) << 0.23, -0.16).finished();
    const auto path = [target](double, const Vector& state, const Vector& input) {
        const Vector delta = input - target;
        ValueJacobian value{Vector(3), Matrix::Zero(3, n + m)};
        value.value << delta(0) + 0.15 * state(1) + 0.08 * delta(1) * delta(1),
                       delta(1) + 0.18 * state(2) - 0.09 * delta(0) * delta(0),
                       state(0) + state(2) + delta(0) - delta(1);
        value.jacobian(0, 1) = 0.15;
        value.jacobian(0, 4) = 1.0;
        value.jacobian(0, 5) = 0.16 * delta(1);
        value.jacobian(1, 2) = 0.18;
        value.jacobian(1, 4) = -0.18 * delta(0);
        value.jacobian(1, 5) = 1.0;
        value.jacobian(2, 0) = value.jacobian(2, 2) = value.jacobian(2, 4) = 1.0;
        value.jacobian(2, 5) = -1.0;
        return value;
    };
    MultipleShootingProblem problem;
    problem.initial_state = Vector::Zero(n);
    problem.horizon = horizon;
    problem.system.state_dimension = n;
    problem.system.input_dimension = m;
    problem.system.sample_time = 0.05;
    problem.system.transition.value = [A, B, target](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        const Vector delta = u - target;
        Vector next = A * x + B * delta;
        next(0) += 0.2 * x(1) * delta(0);
        next(1) += 0.16 * delta(0) * delta(1);
        next(2) += 0.12 * std::sin(x(3));
        next(3) += 0.1 * x(0) * x(2);
        return next;
    };
    problem.system.transition.jacobian = [A, B, target](double, const Vector& x, const Vector& u, const Vector&) {
        const Vector delta = u - target;
        ModelJacobian jacobian{A, B, Matrix(n, 0)};
        jacobian.state(0, 1) += 0.2 * delta(0);
        jacobian.input(0, 0) += 0.2 * x(1);
        jacobian.input(1, 0) += 0.16 * delta(1);
        jacobian.input(1, 1) += 0.16 * delta(0);
        jacobian.state(2, 3) += 0.12 * std::cos(x(3));
        jacobian.state(3, 0) += 0.1 * x(2);
        jacobian.state(3, 2) += 0.1 * x(0);
        return jacobian;
    };
    problem.lower_input = Vector::Constant(m, -0.75);
    problem.upper_input = Vector::Constant(m, 0.75);
    const double inf = std::numeric_limits<double>::infinity();
    problem.path_constraint.lower = (Vector(3) << -inf, 0.0, -0.5).finished();
    problem.path_constraint.upper = (Vector(3) << 0.0, inf, 0.5).finished();
    problem.path_constraint.evaluate = path;
    const Eigen::Vector3d slope(0.44, -0.37, 0.0);
    problem.stage_cost = [target, path, slope](double t, const Vector& state, const Vector& input) {
        const Vector delta = input - target;
        const auto side = path(t, state, input);
        return StageObjectiveEvaluation{0.5 * (state.squaredNorm() + delta.squaredNorm()) - slope.dot(side.value),
                                        state - side.jacobian.leftCols(n).transpose() * slope,
                                        delta - side.jacobian.rightCols(m).transpose() * slope};
    };
    problem.terminal_cost = [](double, const Vector& state) {
        return ObjectiveEvaluation{0.5 * state.squaredNorm(), state};
    };

    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-7;
    std::vector<double> timings;
    Eigen::Index iterations = 0, evaluations = 0;
    double worst_error = 0.0;
    for (int repeat = -2; repeat < 7; ++repeat) {
        NonlinearMpc controller(problem, options);
        const auto start = Clock::now();
        const auto result = controller.solve(0.0, problem.initial_state);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (!result.complete()) {
            std::cerr << "Coupled path MPC: " << result.optimization.message << " after "
                      << result.optimization.iterations << " SQP steps\n";
            throw std::runtime_error("Coupled path MPC did not converge");
        }
        double dual_error = 0.0;
        for (Eigen::Index k = 0; k < horizon; ++k) {
            const auto estimated = result.optimization.constraint_multipliers.segment<3>(n * horizon + 3 * k);
            dual_error = std::max(dual_error, (estimated - slope).norm());
        }
        const double error = std::max(result.states.stableNorm(),
                                      (result.controls.colwise() - target).stableNorm());
        if (error > 2e-6 || dual_error > 2e-6 || std::abs(result.optimization.objective) > 2e-7 ||
            result.optimization.feasibility_residual > 1e-8 ||
            result.optimization.stationarity_residual > 1e-7) {
            throw std::runtime_error("Coupled path MPC differs from its zero-cost optimum or signed multipliers");
        }
        if (repeat == 0) {
            iterations = result.optimization.iterations;
            evaluations = result.optimization.function_evaluations;
        }
        if (repeat >= 0) {
            if (iterations != result.optimization.iterations || evaluations != result.optimization.function_evaluations)
                throw std::runtime_error("Coupled path MPC work counts changed across repeats");
            timings.push_back(elapsed);
            worst_error = std::max(worst_error, std::max(error, dual_error));
        }
    }
    std::cout << "Coupled path MPC, horizon=" << horizon << ", 4 states and 2 inputs, median of 7 solves\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "SQP iterations " << iterations << ", evaluations " << evaluations
              << ", maximum reference error " << std::scientific << worst_error << std::fixed << '\n';
}

void benchmark_changing_activity(Eigen::Index horizon, bool warm, int sample_count = 12,
                                 int batch_count = 7, int warmup_count = 2) {
    static constexpr double dt = 0.125, side = 0.35, state_cap = 0.26;
    static constexpr Eigen::Index n = 4, m = 2;
    const Matrix a = (Matrix(n, n) << 0.62, 0.09, 0.01, 0.03, -0.07, 0.65, 0.12, -0.05,
                       0.02, -0.09, 0.72, 0.04, 0.0, 0.0, 0.0, 0.0).finished();
    const Matrix b = (Matrix(n, m) << 0.25, 0.03, 0.05, 0.28, 0.15, -0.18, 0.0, 1.0).finished();
    const Eigen::Matrix2d mixing = (Eigen::Matrix2d() << 1.0, 0.25, -0.125, 1.0).finished();
    const Eigen::Matrix2d inverse_mixing =
        (Eigen::Matrix2d() << 1.0, -0.25, 0.125, 1.0).finished() / 1.03125;
    const auto offset = [](const Vector& x) -> Eigen::Vector2d {
        return Eigen::Vector2d(0.25 * x(0) * x(0) + 0.15 * std::sin(x(2)),
                               0.20 * x(1) * x(2) - 0.12 * std::sin(x(0)));
    };
    const auto derivative = [](const Vector& x) -> Matrix {
        return (Matrix(m, n) << 0.50 * x(0), 0.0, 0.15 * std::cos(x(2)), 0.0,
                                -0.12 * std::cos(x(0)), 0.20 * x(2), 0.20 * x(1), 0.0).finished();
    };
    const auto request = [](double t) -> Eigen::Vector2d {
        const auto k = std::llround(t / dt);
        constexpr double first[] = {0.53, 0.46, 0.12, -0.54, -0.48, 0.05};
        constexpr double second[] = {0.47, 0.43, -0.49, -0.16, 0.12, 0.51};
        return Eigen::Vector2d(first[k % 6], second[k % 6]);
    };
    const auto clipped = [&request](double t) -> Eigen::Vector2d {
        const auto desired = request(t);
        return Eigen::Vector2d(std::clamp(desired(0), -side, side),
                               std::clamp(desired(1), -side, state_cap));
    };
    MultipleShootingProblem problem;
    problem.initial_state = (Vector(n) << 0.22, -0.16, 0.08, 0.0).finished();
    problem.horizon = horizon;
    problem.system = {n, m, 0, 0, dt, {}, {}};
    problem.system.transition.value = [&](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return a * x + b * (mixing * u + offset(x));
    };
    problem.system.transition.jacobian = [&](double, const Vector& x, const Vector&, const Vector&) {
        return ModelJacobian{a + b * derivative(x), b * mixing, Matrix(n, 0)};
    };
    problem.stage_cost = [&](double t, const Vector& x, const Vector& u) {
        const Eigen::Vector2d residual = mixing * u + offset(x) - request(t);
        return StageObjectiveEvaluation{0.5 * residual.squaredNorm(),
                                        derivative(x).transpose() * residual, mixing.transpose() * residual};
    };
    problem.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0.0, Vector::Zero(n)}; };
    problem.path_constraint.lower = Vector::Constant(m, -side);
    problem.path_constraint.upper = Vector::Constant(m, side);
    problem.path_constraint.evaluate = [&](double, const Vector& x, const Vector& u) {
        Matrix jacobian(m, n + m);
        jacobian << derivative(x), mixing;
        return ValueJacobian{mixing * u + offset(x), std::move(jacobian)};
    };
    problem.upper_state = Matrix::Constant(n, horizon + 1, std::numeric_limits<double>::infinity());
    problem.upper_state.row(3).setConstant(state_cap);
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-7;
    std::vector<Vector> measured{problem.initial_state};
    for (int k = 1; k < sample_count; ++k) {
        Vector state = a * measured.back() + b * clipped((k - 1) * dt);
        state(0) += 0.04 * std::sin(k);
        state(2) -= 0.03 * std::cos(2 * k);
        measured.push_back(std::move(state));
    }

    std::vector<double> batches, latencies;
    Eigen::Index iterations = 0, evaluations = 0;
    double worst_error = 0.0;
    for (int repeat = -warmup_count; repeat < batch_count; ++repeat) {
        NonlinearMpc controller(problem, options);
        Eigen::Index batch_iterations = 0, batch_evaluations = 0;
        double batch_ms = 0.0;
        for (std::size_t sample = 0; sample < measured.size(); ++sample) {
            if (!warm) {
                controller.reset();
            }
            const double time = sample * dt;
            const auto start = Clock::now();
            const auto plan = controller.solve(time, measured[sample]);
            const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            if (!plan.complete()) {
                throw std::runtime_error("Changing-activity MPC did not converge: " + plan.optimization.message);
            }
            Vector state = measured[sample];
            double objective = 0.0, error = 0.0;
            for (Eigen::Index k = 0; k < horizon; ++k) {
                const auto desired = request(time + k * dt);
                const auto effective = clipped(time + k * dt);
                const Eigen::Vector2d input = inverse_mixing * (effective - offset(state));
                const Eigen::Vector2d signed_dual = desired - effective;
                const bool at_state_cap = desired(1) > state_cap;
                const Eigen::Vector2d path_dual(signed_dual(0), at_state_cap ? 0.0 : signed_dual(1));
                error = std::max({error, (plan.states.col(k) - state).norm(),
                    (plan.controls.col(k) - input).norm(),
                    (plan.optimization.constraint_multipliers.segment(n * horizon + m * k, m) - path_dual).norm(),
                    std::abs(plan.optimization.variable_multipliers(n * k + 3) -
                             (at_state_cap ? signed_dual(1) : 0.0))});
                state = (a * state + b * effective).eval();
                objective += 0.5 * signed_dual.squaredNorm();
            }
            error = std::max(error, (plan.states.col(horizon) - state).norm());
            if (!(error < 2e-6 && std::abs(plan.optimization.objective - objective) < 1e-7 &&
                  plan.optimization.feasibility_residual <= options.feasibility_tolerance &&
                  plan.optimization.stationarity_residual <= options.optimality_tolerance)) {
                throw std::runtime_error("Changing-activity MPC disagrees with the independent clipping reference");
            }
            if (repeat >= 0) {
                latencies.push_back(elapsed);
                worst_error = std::max(worst_error, error);
            }
            batch_ms += elapsed;
            batch_iterations += plan.optimization.iterations;
            batch_evaluations += plan.optimization.function_evaluations;
        }
        if (repeat == 0) {
            iterations = batch_iterations;
            evaluations = batch_evaluations;
        }
        if (repeat >= 0) {
            if (iterations != batch_iterations || evaluations != batch_evaluations) {
                throw std::runtime_error("Changing-activity MPC work count changed across repeats");
            }
            batches.push_back(batch_ms);
        }
    }
    std::sort(latencies.begin(), latencies.end());
    const auto tail = static_cast<std::size_t>(std::ceil(0.95 * latencies.size())) - 1;
    std::cout << "Changing-activity MPC, horizon=" << horizon << ", " << (warm ? "warm" : "cold")
              << ", " << sample_count << " solves per batch\n" << std::setprecision(10)
              << "Batch median " << median(batches) << " ms, call p50 " << median(latencies)
              << " ms, p95 " << latencies[tail] << " ms\n"
              << "Batch SQP iterations " << iterations << ", evaluations " << evaluations
              << ", maximum reference error " << std::scientific << worst_error << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc > 1 && std::string(argv[1]) == "--long-changing") {
        for (const auto horizon : {32, 64})
            benchmark_changing_activity(horizon, false, 2, 3, 1);
        return 0;
    }
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    if (argc > 1 && std::string(argv[1]) == "--profile-nonlinear") {
        benchmark_nonlinear_horizon_profile(10);
        benchmark_nonlinear_horizon_profile(20);
        benchmark_nonlinear_horizon_profile(40);
        benchmark_nonlinear_horizon_profile(80);
        return 0;
    }
#endif
    if (argc > 1 && std::string(argv[1]) == "--nonlinear") {
        benchmark_nonlinear_horizon(10);
        benchmark_nonlinear_horizon(20);
        benchmark_nonlinear_horizon(40);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--mpc-warm") {
        benchmark_nonlinear_mpc_warm_start(10);
        benchmark_nonlinear_mpc_warm_start(20);
        benchmark_nonlinear_mpc_warm_start(40);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--coupled-path") {
        benchmark_coupled_path_mpc(6);
        benchmark_coupled_path_mpc(12);
        benchmark_coupled_path_mpc(20);
        return 0;
    }
    if (argc > 1 && (std::string(argv[1]) == "--changing-warm" ||
                     std::string(argv[1]) == "--changing-cold")) {
        const bool warm = std::string(argv[1]) == "--changing-warm";
        for (const auto horizon : {6, 12, 20}) {
            benchmark_changing_activity(horizon, warm);
        }
        return 0;
    }
    benchmark_horizon(10);
    benchmark_horizon(20);
    benchmark_horizon(40);
}

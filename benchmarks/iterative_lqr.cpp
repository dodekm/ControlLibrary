#include <control_library/iterative_lqr.hpp>

#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    IterativeLqrProblem problem;
    Matrix state_matrix;
    Matrix input_matrix;
    Matrix state_cost;
    Matrix input_cost;
    Matrix cross_cost;
    Matrix terminal_cost;
    Matrix reference_states;
    Matrix reference_controls;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Workload make_workload(Eigen::Index n, Eigen::Index m, Eigen::Index horizon) {
    Workload workload;
    auto& w = workload;
    w.state_matrix.resize(n, n);
    Matrix seed(n, n);
    for (Eigen::Index row = 0; row < n; ++row) {
        for (Eigen::Index col = 0; col < n; ++col) {
            seed(row, col) = 0.08 * std::sin(0.31 * static_cast<double>((row + 1) * (col + 2))) /
                             std::sqrt(static_cast<double>(n));
        }
    }
    w.state_matrix = 0.72 * Matrix::Identity(n, n) + seed;
    w.input_matrix.resize(n, m);
    for (Eigen::Index row = 0; row < n; ++row)
        for (Eigen::Index col = 0; col < m; ++col)
            w.input_matrix(row, col) =
                0.12 * std::cos(0.23 * static_cast<double>((row + 1) * (col + 2))) /
                std::sqrt(static_cast<double>(n));

    w.state_cost = Matrix::Identity(n, n);
    w.input_cost = 0.6 * Matrix::Identity(m, m);
    for (Eigen::Index row = 0; row < n; ++row)
        for (Eigen::Index col = 0; col < n; ++col)
            w.state_cost(row, col) += 0.015 * std::cos(static_cast<double>(row - col));
    for (Eigen::Index row = 0; row < m; ++row)
        for (Eigen::Index col = 0; col < m; ++col)
            w.input_cost(row, col) += 0.02 * std::cos(static_cast<double>(row - col));
    w.state_cost = 0.5 * (w.state_cost + w.state_cost.transpose()).eval();
    w.input_cost = 0.5 * (w.input_cost + w.input_cost.transpose()).eval();
    w.cross_cost.resize(m, n);
    for (Eigen::Index row = 0; row < m; ++row)
        for (Eigen::Index col = 0; col < n; ++col)
            w.cross_cost(row, col) =
                0.004 * std::sin(0.17 * static_cast<double>((row + 1) * (col + 2)));
    w.terminal_cost = 2.0 * w.state_cost;
    w.reference_states.resize(n, horizon + 1);
    w.reference_controls.resize(m, horizon);

    auto& problem = w.problem;
    problem.system.state_dimension = n;
    problem.system.input_dimension = m;
    problem.system.sample_time = 0.05;
    problem.system.transition.value = [A = w.state_matrix, B = w.input_matrix](
                                          double, const Vector& state, const Vector& input,
                                          const Vector&) { return A * state + B * input; };
    problem.system.transition.jacobian = [A = w.state_matrix, B = w.input_matrix](
                                             double, const Vector&, const Vector&,
                                             const Vector&) {
        return ModelJacobian{A, B, Matrix(A.rows(), 0)};
    };
    problem.horizon = horizon;
    problem.initial_time = 0.0;
    problem.initial_state.resize(n);
    for (Eigen::Index i = 0; i < n; ++i)
        problem.initial_state(i) = 0.3 * std::sin(0.41 * static_cast<double>(i + 1));
    problem.parameters.resize(0);
    problem.stage_cost = [Q = w.state_cost, R = w.input_cost, S = w.cross_cost](
                             double, const Vector& state, const Vector& input) {
        return IterativeLqrStageEvaluation{
            0.5 * (state.dot(Q * state) + input.dot(R * input)) + input.dot(S * state),
            Q * state + S.transpose() * input, R * input + S * state, Q, R, S};
    };
    problem.terminal_cost = [Qf = w.terminal_cost](double, const Vector& state) {
        return IterativeLqrTerminalEvaluation{0.5 * state.dot(Qf * state), Qf * state, Qf};
    };

    Matrix value = w.terminal_cost;
    std::vector<Matrix> gains(static_cast<std::size_t>(horizon));
    for (Eigen::Index k = horizon; k-- > 0;) {
        const Matrix control_hessian =
            w.input_cost + w.input_matrix.transpose() * value * w.input_matrix;
        const Matrix cross = w.cross_cost + w.input_matrix.transpose() * value * w.state_matrix;
        const Eigen::LLT<Matrix> factor(control_hessian);
        if (factor.info() != Eigen::Success)
            throw std::runtime_error("Independent finite-horizon Riccati factorization failed");
        gains[static_cast<std::size_t>(k)] = factor.solve(cross);
        value = w.state_cost + w.state_matrix.transpose() * value * w.state_matrix -
                cross.transpose() * gains[static_cast<std::size_t>(k)];
        value = 0.5 * (value + value.transpose()).eval();
    }
    w.reference_states.col(0) = problem.initial_state;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        const Vector input = -gains[static_cast<std::size_t>(k)] * w.reference_states.col(k);
        w.reference_controls.col(k) = input;
        w.reference_states.col(k + 1) = w.state_matrix * w.reference_states.col(k) +
                                        w.input_matrix * input;
    }
    return workload;
}

void validate(const Workload& workload, const IterativeLqrResult& result) {
    if (!result.complete() || result.controls.rows() != workload.reference_controls.rows() ||
        result.controls.cols() != workload.reference_controls.cols() ||
        result.states.rows() != workload.reference_states.rows() ||
        result.states.cols() != workload.reference_states.cols())
        throw std::runtime_error(
            "iLQR benchmark failed to converge or returned invalid dimensions");
    const double control_error = (result.controls - workload.reference_controls).stableNorm();
    const double state_error = (result.states - workload.reference_states).stableNorm();
    double objective_reference = 0.0;
    for (Eigen::Index k = 0; k < result.controls.cols(); ++k) {
        const Vector& state = workload.reference_states.col(k);
        const Vector& input = workload.reference_controls.col(k);
        objective_reference += 0.5 * (state.dot(workload.state_cost * state) +
                                       input.dot(workload.input_cost * input)) +
                               input.dot(workload.cross_cost * state);
    }
    objective_reference +=
        0.5 * workload.reference_states.col(result.states.cols() - 1).dot(
                  workload.terminal_cost * workload.reference_states.col(result.states.cols() - 1));
    if (control_error > 2e-8 || state_error > 2e-8 || result.gradient_norm > 2e-8 ||
        std::abs(result.objective - objective_reference) >
            2e-9 * (1.0 + std::abs(objective_reference)))
        throw std::runtime_error("iLQR benchmark differs from independent Riccati reference");
}

void run(Eigen::Index n, Eigen::Index m, Eigen::Index horizon) {
    const Workload workload = make_workload(n, m, horizon);
    IterativeLqrOptions options;
    options.maximum_iterations = 4;
    options.gradient_tolerance = 1e-9;
    options.initial_regularization = 0.0;
    const Matrix initial = Matrix::Zero(m, horizon);
    const auto solve = [&] { return solve_iterative_lqr(workload.problem, initial, options); };
    for (int warmup = 0; warmup < 2; ++warmup)
        validate(workload, solve());

    constexpr int repetitions = 9;
    constexpr int solves_per_batch = 3;
    std::vector<double> times;
    times.reserve(repetitions);
    double checksum = 0.0;
    Eigen::Index iterations = 0;
    for (int batch = 0; batch < repetitions; ++batch) {
        std::vector<IterativeLqrResult> results;
        results.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int repetition = 0; repetition < solves_per_batch; ++repetition)
            results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        static_cast<double>(solves_per_batch));
        for (const auto& result : results) {
            validate(workload, result);
            iterations += result.iterations;
            checksum += result.objective + result.controls.sum() + result.states.sum();
        }
    }
    std::cout << "Finite-horizon LQ via iLQR, state=" << n << ", input=" << m
              << ", horizon=" << horizon << ", median of " << repetitions
              << " batches x " << solves_per_batch << " solves\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per solve, range "
              << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms; mean iterations "
              << static_cast<double>(iterations) / (repetitions * solves_per_batch)
              << ", checksum " << checksum << '\n';
}

IterativeLqrProblem make_nonlinear_problem() {
    IterativeLqrProblem problem;
    problem.system.state_dimension = 1;
    problem.system.input_dimension = 1;
    problem.system.sample_time = 0.15;
    problem.system.transition.value = [](double, const Vector& state, const Vector& input,
                                         const Vector&) {
        return Vector::Constant(1, state(0) + 0.15 * (input(0) - 0.8 * std::sin(state(0))));
    };
    problem.system.transition.jacobian = [](double, const Vector& state, const Vector&,
                                           const Vector&) {
        return ModelJacobian{Matrix::Constant(1, 1, 1.0 - 0.12 * std::cos(state(0))),
                             Matrix::Constant(1, 1, 0.15), Matrix(1, 0)};
    };
    problem.horizon = 16;
    problem.initial_time = 1.0;
    problem.initial_state = Vector::Constant(1, -0.6);
    problem.parameters = Vector::Zero(0);
    problem.stage_cost = [](double time, const Vector& state, const Vector& input) {
        const double residual = state(0) - 0.6 * time;
        return IterativeLqrStageEvaluation{0.15 * residual * residual + 0.05 * input.squaredNorm(),
                                           Vector::Constant(1, 0.3 * residual), 0.1 * input,
                                           Matrix::Constant(1, 1, 0.3), Matrix::Constant(1, 1, 0.1),
                                           Matrix::Zero(1, 1)};
    };
    problem.terminal_cost = [](double, const Vector& state) {
        const double residual = state(0) - 2.0;
        return IterativeLqrTerminalEvaluation{2.0 * residual * residual,
                                              Vector::Constant(1, 4.0 * residual),
                                              Matrix::Constant(1, 1, 4.0)};
    };
    return problem;
}

double nonlinear_objective(const IterativeLqrProblem& problem, const Matrix& controls) {
    Vector state = problem.initial_state;
    double objective = 0.0;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        const double time = problem.initial_time + k * problem.system.sample_time;
        const Vector input = controls.col(k);
        objective += problem.stage_cost(time, state, input).value;
        state = problem.system.transition.value(time, state, input, problem.parameters);
    }
    const double terminal_time =
        problem.initial_time + problem.horizon * problem.system.sample_time;
    return objective + problem.terminal_cost(terminal_time, state).value;
}

double validate_nonlinear(const IterativeLqrProblem& problem, const IterativeLqrResult& result) {
    if (!result.complete() || result.controls.rows() != 1 ||
        result.controls.cols() != problem.horizon || result.states.rows() != 1 ||
        result.states.cols() != problem.horizon + 1 || result.objective_history.size() < 2 ||
        result.gradient_norm > 2e-7)
        throw std::runtime_error("Nonlinear iLQR benchmark failed to converge");
    for (std::size_t i = 1; i < result.objective_history.size(); ++i)
        if (!(result.objective_history[i] < result.objective_history[i - 1]))
            throw std::runtime_error("Nonlinear iLQR accepted a nondecreasing objective");

    double maximum_defect = 0.0;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        const double time = problem.initial_time + k * problem.system.sample_time;
        const Vector predicted = problem.system.transition.value(
            time, result.states.col(k), result.controls.col(k), problem.parameters);
        maximum_defect = std::max(maximum_defect,
                                  (result.states.col(k + 1) - predicted).stableNorm());
    }
    const double objective_error =
        std::abs(nonlinear_objective(problem, result.controls) - result.objective);
    constexpr double perturbation = 1e-5;
    double maximum_gradient_error = 0.0;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        Matrix plus = result.controls;
        Matrix minus = result.controls;
        plus(0, k) += perturbation;
        minus(0, k) -= perturbation;
        const double finite_difference =
            (nonlinear_objective(problem, plus) - nonlinear_objective(problem, minus)) /
            (2.0 * perturbation);
        maximum_gradient_error = std::max(
            maximum_gradient_error,
            std::abs(finite_difference - result.control_gradient(0, k)));
    }
    if (maximum_defect > 1e-12 || objective_error > 1e-12 || maximum_gradient_error > 1e-8)
        throw std::runtime_error(
            "Nonlinear iLQR benchmark missed its rollout or gradient reference");
    return maximum_gradient_error;
}

void run_nonlinear() {
    const IterativeLqrProblem problem = make_nonlinear_problem();
    IterativeLqrOptions options;
    options.gradient_tolerance = 2e-7;
    const Matrix initial = Matrix::Zero(1, problem.horizon);
    const auto solve = [&] { return solve_iterative_lqr(problem, initial, options); };
    for (int warmup = 0; warmup < 2; ++warmup)
        (void)validate_nonlinear(problem, solve());

    constexpr int batches = 9;
    constexpr int solves_per_batch = 3;
    std::vector<double> times;
    times.reserve(batches);
    double maximum_gradient_error = 0.0;
    double checksum = 0.0;
    Eigen::Index iterations = 0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<IterativeLqrResult> results;
        results.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int solve_index = 0; solve_index < solves_per_batch; ++solve_index)
            results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        static_cast<double>(solves_per_batch));
        for (const auto& result : results) {
            maximum_gradient_error = std::max(
                maximum_gradient_error, validate_nonlinear(problem, result));
            iterations += result.iterations;
            checksum += result.objective + result.controls.sum() + result.states.sum();
        }
    }
    std::cout << "Nonlinear scalar iLQR with backtracking, horizon=" << problem.horizon
              << ", median of " << batches << " batches x " << solves_per_batch << " solves\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per solve, range "
              << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms; mean iterations "
              << static_cast<double>(iterations) / (batches * solves_per_batch)
              << ", maximum gradient error " << maximum_gradient_error << ", checksum "
              << checksum << '\n';
}

struct CoupledCallbackCounts {
    std::size_t transitions{0};
    std::size_t stage_costs{0};
};

struct CoupledNonlinearWorkload {
    IterativeLqrProblem problem;
    Matrix reference_states;
    Matrix reference_controls;
    Matrix initial_controls;
    std::shared_ptr<CoupledCallbackCounts> callback_counts;
};

CoupledNonlinearWorkload make_coupled_nonlinear_workload(Eigen::Index horizon) {
    constexpr Eigen::Index n = 4;
    constexpr Eigen::Index m = 2;
    CoupledNonlinearWorkload workload;
    workload.callback_counts = std::make_shared<CoupledCallbackCounts>();
    const auto callback_counts = workload.callback_counts;
    auto& problem = workload.problem;
    problem.system.state_dimension = n;
    problem.system.input_dimension = m;
    problem.system.sample_time = 0.08;
    problem.system.transition.value = [callback_counts](double, const Vector& state,
                                                        const Vector& input, const Vector&) {
        ++callback_counts->transitions;
        Vector next(4);
        next(0) = 0.82 * state(0) + 0.05 * std::sin(state(1)) + 0.12 * input(0);
        next(1) = 0.78 * state(1) + 0.04 * state(0) * state(0) + 0.08 * input(1);
        next(2) = 0.74 * state(2) + 0.03 * std::sin(state(3)) -
                  0.05 * state(0) * state(1);
        next(3) = 0.70 * state(3) + 0.02 * state(2) * state(2) + 0.06 * input(1);
        return next;
    };
    problem.system.transition.jacobian = [](double, const Vector& state, const Vector&,
                                            const Vector&) {
        Matrix state_jacobian(4, 4), input_jacobian = Matrix::Zero(4, 2);
        state_jacobian << 0.82, 0.05 * std::cos(state(1)), 0.0, 0.0,
            0.08 * state(0), 0.78, 0.0, 0.0,
            -0.05 * state(1), -0.05 * state(0), 0.74, 0.03 * std::cos(state(3)),
            0.0, 0.0, 0.04 * state(2), 0.70;
        input_jacobian(0, 0) = 0.12;
        input_jacobian(1, 1) = 0.08;
        input_jacobian(3, 1) = 0.06;
        return ModelJacobian{std::move(state_jacobian), std::move(input_jacobian), Matrix(4, 0)};
    };
    problem.horizon = horizon;
    problem.initial_time = 0.3;
    problem.initial_state = (Vector(n) << 0.12, -0.08, 0.06, -0.03).finished();
    problem.parameters = Vector(0);

    const Matrix state_weight = (Vector(n) << 2.0, 1.5, 1.1, 0.8).finished().asDiagonal();
    const Matrix terminal_weight = 3.0 * state_weight;
    const Matrix input_weight = (Vector(m) << 0.4, 0.6).finished().asDiagonal();
    workload.reference_controls.resize(m, horizon);
    workload.reference_states.resize(n, horizon + 1);
    workload.reference_states.col(0) = problem.initial_state;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        workload.reference_controls(0, k) = 0.02 * std::sin(0.09 * static_cast<double>(k + 1));
        workload.reference_controls(1, k) = 0.15 + 0.01 * std::cos(0.07 * static_cast<double>(k));
        workload.reference_states.col(k + 1) = problem.system.transition.value(
            problem.initial_time + k * problem.system.sample_time,
            workload.reference_states.col(k), workload.reference_controls.col(k),
            problem.parameters);
    }
    const Matrix reference_states = workload.reference_states;
    const Matrix reference_controls = workload.reference_controls;
    const double initial_time = problem.initial_time;
    const double sample_time = problem.system.sample_time;
    problem.stage_cost = [state_weight, input_weight, reference_states, reference_controls,
                          initial_time, sample_time,
                          callback_counts](double time, const Vector& state, const Vector& input) {
        ++callback_counts->stage_costs;
        const Eigen::Index k = static_cast<Eigen::Index>(
            std::llround((time - initial_time) / sample_time));
        const Vector state_error = state - reference_states.col(k);
        const Vector input_error = input - reference_controls.col(k);
        return IterativeLqrStageEvaluation{0.5 * state_error.dot(state_weight * state_error) +
                                               0.5 * input_error.dot(input_weight * input_error),
                                           state_weight * state_error,
                                           input_weight * input_error,
                                           state_weight,
                                           input_weight,
                                           Matrix::Zero(input_weight.rows(), state_weight.rows())};
    };
    const Vector terminal_state = workload.reference_states.col(horizon);
    problem.terminal_cost = [terminal_weight, terminal_state](double, const Vector& state) {
        const Vector error = state - terminal_state;
        return IterativeLqrTerminalEvaluation{0.5 * error.dot(terminal_weight * error),
                                              terminal_weight * error, terminal_weight};
    };

    workload.initial_controls = workload.reference_controls;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        workload.initial_controls(0, k) += 0.75 * std::cos(0.17 * static_cast<double>(k + 1));
        workload.initial_controls(1, k) -= 0.32 + 0.08 * std::sin(0.13 * static_cast<double>(k));
    }
    return workload;
}

double validate_coupled_nonlinear(const CoupledNonlinearWorkload& workload,
                                  const IterativeLqrResult& result) {
    const auto& problem = workload.problem;
    if (!result.complete() || result.controls.rows() != problem.system.input_dimension ||
        result.controls.cols() != problem.horizon || result.states.rows() != problem.system.state_dimension ||
        result.states.cols() != problem.horizon + 1 || result.objective_history.size() < 2 ||
        result.gradient_norm > 1.1e-6) {
        throw std::runtime_error("Coupled nonlinear iLQR benchmark failed to converge");
    }
    for (std::size_t index = 1; index < result.objective_history.size(); ++index) {
        if (!(result.objective_history[index] < result.objective_history[index - 1])) {
            throw std::runtime_error("Coupled nonlinear iLQR accepted a nondecreasing objective");
        }
    }

    const double state_error = (result.states - workload.reference_states).stableNorm();
    const double control_error = (result.controls - workload.reference_controls).stableNorm();
    double maximum_defect = 0.0;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        const Vector next = problem.system.transition.value(
            problem.initial_time + k * problem.system.sample_time, result.states.col(k),
            result.controls.col(k), problem.parameters);
        maximum_defect = std::max(maximum_defect,
                                  (result.states.col(k + 1) - next).stableNorm());
    }
    const double objective_error =
        std::abs(nonlinear_objective(problem, result.controls) - result.objective);

    Matrix direction(problem.system.input_dimension, problem.horizon);
    for (Eigen::Index index = 0; index < direction.size(); ++index) {
        direction.data()[index] = std::sin(0.17 * static_cast<double>(index + 1));
    }
    direction /= direction.stableNorm();
    constexpr double perturbation = 2e-5;
    const double finite_difference =
        (nonlinear_objective(problem, result.controls + perturbation * direction) -
         nonlinear_objective(problem, result.controls - perturbation * direction)) /
        (2.0 * perturbation);
    const double analytic_directional =
        (result.control_gradient.array() * direction.array()).sum();
    const double gradient_error = std::abs(finite_difference - analytic_directional);

    if (state_error > 2e-4 || control_error > 2e-4 || result.objective > 1e-7 ||
        maximum_defect > 1e-12 || objective_error > 1e-12 || gradient_error > 2e-5) {
        throw std::runtime_error(
            "Coupled nonlinear iLQR missed its planted trajectory or gradient");
    }
    return std::max({state_error, control_error, gradient_error});
}

void run_coupled_nonlinear(Eigen::Index horizon) {
    const auto workload = make_coupled_nonlinear_workload(horizon);
    IterativeLqrOptions options;
    options.maximum_iterations = 80;
    options.maximum_backtracking_steps = 16;
    options.gradient_tolerance = 1e-6;
    options.initial_regularization = 1e-5;
    const auto solve = [&] {
        workload.callback_counts->transitions = 0;
        workload.callback_counts->stage_costs = 0;
        return solve_iterative_lqr(workload.problem, workload.initial_controls, options);
    };
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate_coupled_nonlinear(workload, solve());
    }

    constexpr int batches = 9;
    constexpr int solves_per_batch = 3;
    std::vector<double> timings;
    timings.reserve(batches);
    double maximum_error = 0.0;
    double checksum = 0.0;
    Eigen::Index iterations = 0;
    Eigen::Index accepted_updates = 0;
    std::size_t transition_evaluations = 0;
    std::size_t stage_evaluations = 0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<IterativeLqrResult> results;
        results.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int solve_index = 0; solve_index < solves_per_batch; ++solve_index) {
            auto result = solve();
            transition_evaluations += workload.callback_counts->transitions;
            stage_evaluations += workload.callback_counts->stage_costs;
            results.push_back(std::move(result));
        }
        timings.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
            static_cast<double>(solves_per_batch));
        for (const auto& result : results) {
            maximum_error =
                std::max(maximum_error, validate_coupled_nonlinear(workload, result));
            iterations += result.iterations;
            accepted_updates += static_cast<Eigen::Index>(result.objective_history.size()) - 1;
            checksum += result.objective + result.controls.sum() + result.states.sum();
        }
    }
    std::cout << "Nonlinear coupled iLQR, state=4, input=2, horizon=" << horizon
              << ", median of " << batches << " batches x " << solves_per_batch << " solves\n"
              << std::setprecision(10) << "Median " << median(timings)
              << " ms per solve, range " << *std::min_element(timings.begin(), timings.end())
              << " to " << *std::max_element(timings.begin(), timings.end())
              << " ms; mean iterations "
              << static_cast<double>(iterations) / (batches * solves_per_batch)
              << ", mean accepted updates "
              << static_cast<double>(accepted_updates) / (batches * solves_per_batch)
              << ", mean transition/stage callback evaluations "
              << static_cast<double>(transition_evaluations) / (batches * solves_per_batch) << "/"
              << static_cast<double>(stage_evaluations) / (batches * solves_per_batch)
              << ", maximum state/control/gradient error " << maximum_error << ", checksum "
              << checksum << '\n';
}

CoupledNonlinearWorkload make_backtracking_workload(Eigen::Index n, Eigen::Index m,
                                                   Eigen::Index horizon, bool analytic) {
    CoupledNonlinearWorkload workload;
    workload.callback_counts = std::make_shared<CoupledCallbackCounts>();
    auto& problem = workload.problem;
    problem.horizon = horizon;
    problem.initial_time = 0.25;
    problem.initial_state = Vector::LinSpaced(n, -0.07, 0.12);
    problem.parameters = Vector::Constant(1, 0.04);
    problem.system.state_dimension = n;
    problem.system.input_dimension = m;
    problem.system.parameter_dimension = 1;
    problem.system.sample_time = 0.0625;
    Matrix A(n, n), B(n, m), mixing(n, n);
    const Vector forcing = Vector::LinSpaced(n, -0.06, 0.08);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const double index = static_cast<double>((i + 1) * (j + 2));
            A(i, j) = (i == j ? 0.78 : 0.0) + 0.11 * std::sin(0.13 * index) / n;
            mixing(i, j) = (i == j ? 0.4 : 0.0) + 0.22 * std::cos(0.09 * index) / n;
        }
    }
    for (Eigen::Index j = 0; j < m; ++j) {
        for (Eigen::Index i = 0; i < n; ++i)
            B(i, j) = 0.14 * std::sin(0.27 * static_cast<double>((i + 1) * (j + 1))) / std::sqrt(m);
    }
    const auto counts = workload.callback_counts;
    problem.system.transition.value = [A, B, mixing, forcing, counts](
        double, const Vector& state, const Vector& input, const Vector& parameters) -> Vector {
        ++counts->transitions;
        return A * state + B * input + parameters(0) * forcing +
               0.12 * (mixing * state).array().sin().matrix();
    };
    if (analytic) {
        problem.system.transition.jacobian = [A, B, mixing, forcing](
            double, const Vector& state, const Vector&, const Vector&) {
            const Vector derivative = 0.12 * (mixing * state).array().cos().matrix();
            return ModelJacobian{A + derivative.asDiagonal() * mixing, B, forcing};
        };
    }
    workload.reference_controls.resize(m, horizon);
    workload.reference_states.resize(n, horizon + 1);
    workload.reference_states.col(0) = problem.initial_state;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        for (Eigen::Index i = 0; i < m; ++i) {
            workload.reference_controls(i, k) = 0.06 * std::sin(0.11 * static_cast<double>((k + 1) * (i + 1)));
        }
        workload.reference_states.col(k + 1) = problem.system.transition.value(
            problem.initial_time + k * problem.system.sample_time,
            workload.reference_states.col(k), workload.reference_controls.col(k), problem.parameters);
    }
    const Matrix Q = 0.8 * Matrix::Identity(n, n) + (0.1 / n) * Matrix::Ones(n, n);
    const Matrix R = 0.6 * Matrix::Identity(m, m) + (0.1 / m) * Matrix::Ones(m, m);
    const Matrix cross = 0.015 * Matrix::Ones(m, n) / std::sqrt(static_cast<double>(m * n));
    const Matrix terminal_weight = 2.0 * Q;
    const Matrix xref = workload.reference_states, uref = workload.reference_controls;
    const double t0 = problem.initial_time, dt = problem.system.sample_time;
    problem.stage_cost = [Q, R, cross, xref, uref, t0, dt, counts](
        double t, const Vector& state, const Vector& input) {
        ++counts->stage_costs;
        const auto k = static_cast<Eigen::Index>(std::llround((t - t0) / dt));
        const Vector dx = state - xref.col(k);
        const Vector du = input - uref.col(k);
        const Vector q = Q * dx;
        const Vector r = R * du;
        return IterativeLqrStageEvaluation{
            0.5 * (dx.dot(q) + du.dot(r)) + du.dot(cross * dx),
            q + cross.transpose() * du, r + cross * dx, Q, R, cross};
    };
    const Vector terminal = xref.col(horizon);
    problem.terminal_cost = [terminal, terminal_weight](double, const Vector& state) {
        const Vector error = state - terminal;
        const Vector gradient = terminal_weight * error;
        return IterativeLqrTerminalEvaluation{0.5 * error.dot(gradient), gradient, terminal_weight};
    };
    workload.initial_controls = workload.reference_controls;
    for (Eigen::Index i = 0; i < workload.initial_controls.size(); ++i)
        workload.initial_controls.data()[i] += 0.17 * std::cos(0.17 * static_cast<double>(i + 1));
    return workload;
}

void run_backtracking(Eigen::Index n, Eigen::Index m, Eigen::Index horizon, bool analytic) {
    const auto workload = make_backtracking_workload(n, m, horizon, analytic);
    const auto& problem = workload.problem;
    IterativeLqrOptions options;
    options.maximum_iterations = 1;
    options.gradient_tolerance = 1e-9;
    options.initial_regularization = 0.02;
    const auto full = solve_iterative_lqr(problem, workload.initial_controls, options);
    if (full.objective_history.size() != 2) {
        throw std::runtime_error("Full iLQR reference step failed");
    }
    options.armijo_constant = 0.8;
    const auto solve = [&] {
        workload.callback_counts->stage_costs = 0;
        workload.callback_counts->transitions = 0;
        return solve_iterative_lqr(problem, workload.initial_controls, options);
    };
    Matrix probe(m, horizon);
    for (Eigen::Index i = 0; i < probe.size(); ++i)
        probe.data()[i] = std::sin(0.19 * static_cast<double>(i + 1));
    probe /= probe.norm();
    double gradient_error = 0.0;
    auto verify = [&](const IterativeLqrResult& result) {
        const auto stage_calls = workload.callback_counts->stage_costs;
        if (result.status != NumericalStatus::max_iterations || result.objective_history.size() != 2 ||
            stage_calls != 4 * horizon || result.iterations != 1) {
            throw std::runtime_error("Expected two rejected iLQR trials and one accepted quarter step");
        }
        const Vector displacement = result.controls.col(0) - workload.initial_controls.col(0);
        const Vector full_displacement = full.controls.col(0) - workload.initial_controls.col(0);
        if ((displacement - 0.25 * full_displacement).norm() > 2e-13 ||
            !(result.objective < result.objective_history.front()) ||
            std::abs(nonlinear_objective(problem, result.controls) - result.objective) > 2e-12) {
            throw std::runtime_error("iLQR missed the Armijo step or its independently replayed objective");
        }
        constexpr double epsilon = 2e-5;
        const double finite_difference = (nonlinear_objective(problem, result.controls + epsilon * probe) -
                                          nonlinear_objective(problem, result.controls - epsilon * probe)) /
                                         (2.0 * epsilon);
        const double error = std::abs(finite_difference - (result.control_gradient.array() * probe.array()).sum());
        if (error > 2e-8)
            throw std::runtime_error("Backtracking iLQR gradient disagrees with a finite difference");
        gradient_error = std::max(gradient_error, error);
    };
    for (int warmup = 0; warmup < 2; ++warmup)
        verify(solve());
    std::vector<double> timings;
    for (int repetition = 0; repetition < 9; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        verify(result);
    }
    const auto result = solve();
    const auto transition_calls = workload.callback_counts->transitions;
    std::cout << "Backtracking iLQR, states/inputs/horizon=" << n << '/' << m << '/' << horizon
              << ", Jacobian " << (analytic ? "analytic" : "finite difference") << '\n'
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Transitions " << transition_calls << ", rejected trials 2, scaled step 0.25, objective "
              << std::scientific << result.objective << ", gradient error " << gradient_error << std::fixed << '\n';
}

CoupledNonlinearWorkload make_long_workload(Eigen::Index n, Eigen::Index horizon, bool dense) {
    const Eigen::Index m = n / 4;
    CoupledNonlinearWorkload workload;
    workload.callback_counts = std::make_shared<CoupledCallbackCounts>();
    const auto counts = workload.callback_counts;
    Matrix a = Matrix::Zero(n, n), b = Matrix::Zero(n, m);
    for (Eigen::Index i = 0; i < n; ++i) {
        a(i, i) = 0.62 + 0.07 * (i % 7) / 6.0;
        a(i, (i + 1) % n) = 0.12;
        a(i, (i + 3) % n) = -0.07;
        b(i, i % m) = 0.17;
        b(i, (i + 1) % m) = -0.06;
        if (dense) {
            for (Eigen::Index j = 0; j < n; ++j) {
                a(i, j) += 0.0007 * (1.0 + 0.15 * std::sin(0.13 * (i + 1) * (j + 1)));
            }
        }
    }
    auto& problem = workload.problem;
    problem.horizon = horizon;
    problem.initial_time = 0.125;
    problem.initial_state = Vector::LinSpaced(n, -0.23, 0.19);
    problem.system = {n, m, 0, 0, 0.125, {}, {}};
    problem.system.transition.value = [a, b, counts, n](double, const Vector& x, const Vector& u, const Vector&) {
        ++counts->transitions;
        Vector next = a * x + b * u;
        for (Eigen::Index i = 0; i < n; ++i) {
            next(i) += 0.11 * std::sin(1.7 * x((i + n - 1) % n)) +
                       0.05 * x((i + 2) % n) * x((i + 2) % n);
        }
        return next;
    };
    problem.system.transition.jacobian = [a, b, n](double, const Vector& x, const Vector&, const Vector&) {
        Matrix jacobian = a;
        for (Eigen::Index i = 0; i < n; ++i) {
            const auto previous = (i + n - 1) % n;
            jacobian(i, previous) += 0.187 * std::cos(1.7 * x(previous));
            jacobian(i, (i + 2) % n) += 0.10 * x((i + 2) % n);
        }
        return ModelJacobian{std::move(jacobian), b, Matrix(n, 0)};
    };
    Matrix q = Matrix::Constant(n, n, 0.18 / n);
    q.diagonal() += Vector::LinSpaced(n, 0.45, 1.2);
    const Matrix terminal = 2.0 * q;
    const Vector r = Vector::LinSpaced(m, 0.35, 0.55);
    Matrix cross = Matrix::Zero(m, n);
    for (Eigen::Index i = 0; i < m; ++i) {
        cross(i, 2 * i) = 0.04;
        cross(i, 2 * i + 1) = -0.025;
    }

    workload.reference_states.resize(n, horizon + 1);
    workload.reference_controls.resize(m, horizon);
    workload.initial_controls.resize(m, horizon);
    workload.reference_states.col(0) = problem.initial_state;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        for (Eigen::Index j = 0; j < m; ++j) {
            const double command = 0.03 * std::sin(0.09 * (k + 1) * (j + 1));
            workload.reference_controls(j, k) = command;
            workload.initial_controls(j, k) = command + 1.3 * std::cos(0.16 * (k + 2) * (j + 1));
        }
        workload.reference_states.col(k + 1) = problem.system.transition.value(
            problem.initial_time + k * problem.system.sample_time, workload.reference_states.col(k),
            workload.reference_controls.col(k), problem.parameters);
    }
    problem.stage_cost = [q, r, cross, counts, states = workload.reference_states,
                          controls = workload.reference_controls](double time, const Vector& x, const Vector& u) {
        ++counts->stage_costs;
        const auto k = static_cast<Eigen::Index>(std::llround(8.0 * time - 1.0));
        const Vector dx = x - states.col(k), du = u - controls.col(k);
        const Vector squares = du.cwiseProduct(du);
        const Vector state_gradient = q * dx;
        return IterativeLqrStageEvaluation{
            0.5 * (dx.dot(state_gradient) + r.dot(squares)) + 0.65 * squares.squaredNorm() +
                du.dot(cross * dx),
            state_gradient + cross.transpose() * du,
            du.cwiseProduct(r + 2.6 * squares) + cross * dx,
            q, (r + 7.8 * squares).asDiagonal(), cross};
    };
    problem.terminal_cost = [terminal, target = Vector(workload.reference_states.col(horizon))](
                                double, const Vector& state) {
        const Vector error = state - target;
        const Vector gradient = terminal * error;
        return IterativeLqrTerminalEvaluation{0.5 * error.dot(gradient), gradient, terminal};
    };
    return workload;
}

void run_long_nonlinear(Eigen::Index n, Eigen::Index horizon, bool dense) {
    const auto workload = make_long_workload(n, horizon, dense);
    IterativeLqrOptions options;
    options.maximum_iterations = 60;
    options.gradient_tolerance = 1e-7;
    options.initial_regularization = 1e-5;
    std::vector<double> timings;
    Eigen::Index iterations = 0, updates = 0;
    std::size_t transitions = 0;
    double worst_error = 0.0;
    for (int repeat = -2; repeat < 5; ++repeat) {
        workload.callback_counts->transitions = 0;
        const auto start = Clock::now();
        const auto result = solve_iterative_lqr(workload.problem, workload.initial_controls, options);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto calls = workload.callback_counts->transitions;
        const auto accepted = static_cast<Eigen::Index>(result.objective_history.size()) - 1;
        const double error = validate_coupled_nonlinear(workload, result);
        if (accepted < 4) {
            throw std::runtime_error("Long nonlinear iLQR benchmark needs several convergent updates");
        }
        if (repeat == 0) {
            iterations = result.iterations;
            updates = accepted;
            transitions = calls;
        }
        if (repeat >= 0) {
            if (iterations != result.iterations || updates != accepted || transitions != calls) {
                throw std::runtime_error("Long nonlinear iLQR work counts changed across repeats");
            }
            timings.push_back(elapsed);
            worst_error = std::max(worst_error, error);
        }
    }
    std::cout << "Long iLQR, states=" << n << ", inputs=" << n / 4 << ", horizon=" << horizon
              << ", " << (dense ? "dense" : "local") << " Jacobian\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, iterations "
              << iterations << ", updates " << updates << ", transitions " << transitions
              << ", maximum reference error " << std::scientific << worst_error << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc == 1) {
            run(8, 2, 80);
            run(16, 4, 160);
        } else if (argc == 2 && std::string(argv[1]) == "--nonlinear") {
            run_nonlinear();
        } else if (argc == 2 && std::string(argv[1]) == "--nonlinear-coupled") {
            run_coupled_nonlinear(16);
            run_coupled_nonlinear(40);
            run_coupled_nonlinear(80);
        } else if (argc == 2 && std::string(argv[1]) == "--backtracking") {
            run_backtracking(8, 2, 40, true);
            run_backtracking(8, 2, 40, false);
            run_backtracking(16, 4, 80, true);
            run_backtracking(32, 8, 120, true);
        } else if (argc == 2 && std::string(argv[1]) == "--long-local") {
            run_long_nonlinear(32, 120, false);
            run_long_nonlinear(48, 240, false);
            run_long_nonlinear(64, 360, false);
        } else if (argc == 2 && std::string(argv[1]) == "--long-dense") {
            run_long_nonlinear(32, 120, true);
            run_long_nonlinear(64, 360, true);
        } else {
            throw std::invalid_argument("expected no arguments, --nonlinear, --nonlinear-coupled, "
                                        "--backtracking, --long-local, or --long-dense");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

#include <control_library/trajectory_optimization.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    DirectShootingProblem problem;
    Matrix evaluation_controls;
    Matrix initial_controls;
    Vector reference_controls;
    double equilibrium{0.0};
    double reference_objective{0.0};
};

struct Timing {
    double median_ms;
    double minimum_ms;
    double maximum_ms;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Workload make_workload(Eigen::Index horizon) {
    Workload workload;
    // At u=0.15 the nonlinear scalar transition has the positive equilibrium
    // 0.8*x + 0.1*x^2 + 0.05*u = x.
    workload.equilibrium = 1.0 - std::sqrt(0.925);
    auto& problem = workload.problem;
    problem.system.state_dimension = 1;
    problem.system.input_dimension = 1;
    problem.system.sample_time = 0.1;
    problem.system.g = [](const Vector& state, const Vector& input) {
        return Vector::Constant(1, 0.8 * state(0) + 0.1 * state(0) * state(0) + 0.05 * input(0));
    };
    problem.initial_state = Vector::Constant(1, workload.equilibrium);
    problem.horizon = horizon;
    problem.stage_cost = [target = workload.equilibrium](const Vector& state, const Vector& input) {
        const double state_error = state(0) - target;
        const double input_error = input(0) - 0.22;
        return 0.05 * state_error * state_error + 0.1 * input_error * input_error;
    };
    problem.stage_state_gradient = [target = workload.equilibrium](const Vector& state,
                                                                   const Vector&) {
        return Vector::Constant(1, 0.1 * (state(0) - target));
    };
    problem.stage_input_gradient = [](const Vector&, const Vector& input) {
        return Vector::Constant(1, 0.2 * (input(0) - 0.22));
    };
    problem.terminal_cost = [target = workload.equilibrium](const Vector& state) {
        const double error = state(0) - target;
        return 0.1 * error * error;
    };
    problem.terminal_gradient = [target = workload.equilibrium](const Vector& state) {
        return Vector::Constant(1, 0.2 * (state(0) - target));
    };
    problem.dynamics_state_jacobian = [](const Vector& state, const Vector&) {
        return Matrix::Constant(1, 1, 0.8 + 0.2 * state(0));
    };
    problem.dynamics_input_jacobian = [](const Vector&, const Vector&) {
        return Matrix::Constant(1, 1, 0.05);
    };
    problem.lower_input = Vector::Constant(1, -0.25);
    problem.upper_input = Vector::Constant(1, 0.15);

    workload.reference_controls = Vector::Constant(horizon, 0.15);
    workload.reference_objective = 0.5 * 0.2 * 0.07 * 0.07 * static_cast<double>(horizon);
    workload.initial_controls.resize(1, horizon);
    workload.evaluation_controls.resize(1, horizon);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        workload.initial_controls(0, k) = 0.02 * std::sin(0.13 * static_cast<double>(k + 1));
        workload.evaluation_controls(0, k) =
            0.07 + 0.04 * std::sin(0.11 * static_cast<double>(k + 1));
    }
    return workload;
}

double direct_objective(const DirectShootingProblem& problem, const Matrix& controls) {
    Vector state = problem.initial_state;
    double objective = 0.0;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        const Vector input = controls.col(k);
        objective += problem.stage_cost(state, input);
        state = problem.system.g(state, input);
    }
    return objective + problem.terminal_cost(state);
}

double validate_evaluation(const DirectShootingProblem& problem, const Matrix& controls,
                           const DirectShootingEvaluation& result) {
    if (result.states.size() != static_cast<std::size_t>(problem.horizon + 1) ||
        result.control_gradient.rows() != problem.system.input_dimension ||
        result.control_gradient.cols() != problem.horizon ||
        !result.control_gradient.allFinite()) {
        throw std::runtime_error("Direct-shooting evaluation returned invalid shapes or values");
    }
    const double objective_error = std::abs(result.objective - direct_objective(problem, controls));
    if (objective_error > 2e-12) {
        throw std::runtime_error("Direct-shooting objective differs from the direct rollout");
    }
    constexpr double perturbation = 1e-6;
    double maximum_gradient_error = 0.0;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        for (Eigen::Index i = 0; i < problem.system.input_dimension; ++i) {
            Matrix plus = controls;
            Matrix minus = controls;
            plus(i, k) += perturbation;
            minus(i, k) -= perturbation;
            const double finite_difference =
                (direct_objective(problem, plus) - direct_objective(problem, minus)) /
                (2.0 * perturbation);
            maximum_gradient_error = std::max(
                maximum_gradient_error,
                std::abs(finite_difference - result.control_gradient(i, k)));
        }
    }
    if (maximum_gradient_error > 2e-7) {
        throw std::runtime_error("Direct-shooting adjoint differs from centered finite differences");
    }
    return maximum_gradient_error;
}

Timing measure_evaluations(const DirectShootingProblem& problem, const Matrix& controls,
                           double& maximum_gradient_error, double& checksum) {
    constexpr int repetitions = 9;
    constexpr int evaluations_per_batch = 8;
    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int warmup = 0; warmup < 2; ++warmup) {
        const auto result = evaluate_direct_shooting(problem, controls);
        maximum_gradient_error =
            std::max(maximum_gradient_error, validate_evaluation(problem, controls, result));
    }
    for (int batch = 0; batch < repetitions; ++batch) {
        std::vector<DirectShootingEvaluation> results;
        results.reserve(evaluations_per_batch);
        const auto start = Clock::now();
        for (int call = 0; call < evaluations_per_batch; ++call)
            results.push_back(evaluate_direct_shooting(problem, controls));
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                          static_cast<double>(evaluations_per_batch));
        for (const auto& result : results) {
            maximum_gradient_error = std::max(
                maximum_gradient_error, validate_evaluation(problem, controls, result));
            checksum += result.objective + result.control_gradient.sum();
        }
    }
    return {median(timings), *std::min_element(timings.begin(), timings.end()),
            *std::max_element(timings.begin(), timings.end())};
}

void benchmark_horizon(Eigen::Index horizon) {
    const Workload workload = make_workload(horizon);
    double maximum_gradient_error = 0.0;
    double evaluation_checksum = 0.0;
    const Timing evaluation = measure_evaluations(
        workload.problem, workload.evaluation_controls, maximum_gradient_error, evaluation_checksum);

    DirectShootingOptions options;
    options.maximum_iterations = 2000;
    options.gradient_tolerance = 1e-7;
    const auto solve = [&] {
        return solve_direct_shooting(workload.problem, workload.initial_controls, options);
    };
    const auto validate_solution = [&](const DirectShootingResult& result) {
        if (!result.complete() || result.controls.rows() != 1 ||
            result.controls.cols() != horizon ||
            result.states.size() != static_cast<std::size_t>(horizon + 1)) {
            throw std::runtime_error("Direct-shooting solve did not converge");
        }
        const double control_error =
            (result.controls.row(0).transpose() - workload.reference_controls).stableNorm();
        double maximum_state_error = 0.0;
        for (const auto& state : result.states)
            maximum_state_error =
                std::max(maximum_state_error, std::abs(state(0) - workload.equilibrium));
        if (control_error > 2e-5 || maximum_state_error > 2e-5 ||
            std::abs(result.objective - workload.reference_objective) > 1e-8 ||
            result.projected_gradient_norm > 1e-7 ||
            (result.controls.row(0).array() > workload.problem.upper_input[0] + 1e-10).any() ||
            (result.controls.row(0).array() < workload.problem.lower_input[0] - 1e-10).any()) {
            throw std::runtime_error("Direct-shooting solution differs from the active-bound oracle");
        }
        return control_error;
    };
    constexpr int solve_repetitions = 9;
    std::vector<double> solve_times;
    solve_times.reserve(solve_repetitions);
    Eigen::Index iterations = 0;
    Eigen::Index evaluations = 0;
    for (int warmup = 0; warmup < 2; ++warmup)
        (void)validate_solution(solve());
    double maximum_control_error = 0.0;
    for (int repetition = 0; repetition < solve_repetitions; ++repetition) {
        const auto start = Clock::now();
        const DirectShootingResult result = solve();
        solve_times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        maximum_control_error = std::max(maximum_control_error, validate_solution(result));
        iterations += result.iterations;
        evaluations += result.objective_evaluations;
    }

    std::cout << "Nonlinear direct shooting, state=1, input=1, horizon=" << horizon
              << ", active upper input bound, median of 9 solves\n"
              << std::setprecision(10) << "Evaluate median " << evaluation.median_ms
              << " ms per rollout, range " << evaluation.minimum_ms << " to "
              << evaluation.maximum_ms << " ms\n"
              << "Solve median " << median(solve_times) << " ms, range "
              << *std::min_element(solve_times.begin(), solve_times.end()) << " to "
              << *std::max_element(solve_times.begin(), solve_times.end()) << " ms\n"
              << "Mean iterations " << static_cast<double>(iterations) / solve_repetitions
              << ", mean objective rollouts " << static_cast<double>(evaluations) / solve_repetitions
              << ", maximum control error " << maximum_control_error
              << ", adjoint FD error " << maximum_gradient_error << ", evaluation checksum "
              << evaluation_checksum << '\n';
}

struct CoupledWorkload {
    DirectShootingProblem problem;
    Matrix evaluation_controls;
    Matrix initial_controls;
    Matrix reference_controls;
    Matrix reference_states;
    double reference_objective{0.0};
};

CoupledWorkload make_coupled_workload(Eigen::Index horizon) {
    CoupledWorkload workload;
    auto& problem = workload.problem;
    problem.system.state_dimension = 2;
    problem.system.input_dimension = 1;
    problem.system.sample_time = 0.1;
    problem.system.g = [](const Vector& x, const Vector& u) {
        return (Vector(2) << 0.8 * x(0) + 0.1 * x(1) + 0.02 * std::sin(x(0) * x(1)) +
                                 0.05 * (u(0) - 0.15),
                             0.75 * x(1) + 0.05 * x(0) * x(0) + 0.04 * (u(0) - 0.15))
            .finished();
    };
    problem.initial_state = Vector::Zero(2);
    problem.horizon = horizon;
    problem.stage_cost = [](const Vector& x, const Vector& u) {
        const double input_error = u(0) - 0.22;
        return 0.05 * x(0) * x(0) + 0.04 * x(1) * x(1) + 0.1 * input_error * input_error;
    };
    problem.stage_state_gradient = [](const Vector& x, const Vector&) {
        return (Vector(2) << 0.1 * x(0), 0.08 * x(1)).finished();
    };
    problem.stage_input_gradient = [](const Vector&, const Vector& u) {
        return Vector::Constant(1, 0.2 * (u(0) - 0.22));
    };
    problem.terminal_cost = [](const Vector& x) {
        return 0.1 * x(0) * x(0) + 0.075 * x(1) * x(1);
    };
    problem.terminal_gradient = [](const Vector& x) {
        return (Vector(2) << 0.2 * x(0), 0.15 * x(1)).finished();
    };
    problem.dynamics_state_jacobian = [](const Vector& x, const Vector&) {
        Matrix jacobian(2, 2);
        jacobian << 0.8 + 0.02 * x(1) * std::cos(x(0) * x(1)),
            0.1 + 0.02 * x(0) * std::cos(x(0) * x(1)), 0.1 * x(0), 0.75;
        return jacobian;
    };
    problem.dynamics_input_jacobian = [](const Vector&, const Vector&) {
        return (Matrix(2, 1) << 0.05, 0.04).finished();
    };
    problem.lower_input = Vector::Constant(1, -0.25);
    problem.upper_input = Vector::Constant(1, 0.15);

    workload.reference_controls = Matrix::Constant(1, horizon, 0.15);
    workload.reference_states = Matrix::Zero(2, horizon + 1);
    workload.initial_controls.resize(1, horizon);
    workload.evaluation_controls.resize(1, horizon);
    workload.reference_objective = 0.1 * 0.07 * 0.07 * static_cast<double>(horizon);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        workload.initial_controls(0, k) = 0.03 * std::sin(0.17 * static_cast<double>(k + 1));
        workload.evaluation_controls(0, k) =
            0.06 + 0.05 * std::sin(0.09 * static_cast<double>(k + 1));
    }
    return workload;
}

void benchmark_coupled_horizon(Eigen::Index horizon) {
    const CoupledWorkload workload = make_coupled_workload(horizon);
    double maximum_gradient_error = 0.0;
    double evaluation_checksum = 0.0;
    const Timing evaluation = measure_evaluations(
        workload.problem, workload.evaluation_controls, maximum_gradient_error, evaluation_checksum);

    DirectShootingOptions options;
    options.maximum_iterations = 2000;
    options.gradient_tolerance = 1e-7;
    const auto solve = [&] {
        return solve_direct_shooting(workload.problem, workload.initial_controls, options);
    };
    const auto validate_solution = [&](const DirectShootingResult& result) {
        if (!result.complete() || result.controls.rows() != 1 ||
            result.controls.cols() != horizon ||
            result.states.size() != static_cast<std::size_t>(horizon + 1)) {
            throw std::runtime_error("Coupled direct-shooting solve did not converge");
        }
        const double control_error =
            (result.controls - workload.reference_controls).stableNorm();
        Matrix states(2, horizon + 1);
        for (Eigen::Index k = 0; k <= horizon; ++k)
            states.col(k) = result.states[static_cast<std::size_t>(k)];
        const double state_error = (states - workload.reference_states).stableNorm();
        double maximum_defect = 0.0;
        for (Eigen::Index k = 0; k < horizon; ++k) {
            const Vector next = workload.problem.system.g(states.col(k), result.controls.col(k));
            maximum_defect = std::max(maximum_defect, (states.col(k + 1) - next).stableNorm());
        }
        const double bound_violation =
            (result.controls.array() - workload.problem.upper_input[0]).max(0.0).max(
                (workload.problem.lower_input[0] - result.controls.array()).max(0.0)).maxCoeff();
        if (control_error > 2e-5 || state_error > 2e-5 || maximum_defect > 1e-8 ||
            bound_violation > 1e-10 ||
            std::abs(result.objective - workload.reference_objective) > 1e-8 ||
            result.projected_gradient_norm > 1e-7) {
            throw std::runtime_error("Coupled direct shooting missed its planted bound optimum");
        }
        return std::array<double, 3>{control_error, state_error, maximum_defect};
    };
    constexpr int repetitions = 9;
    std::vector<double> solve_times;
    solve_times.reserve(repetitions);
    Eigen::Index iterations = 0;
    Eigen::Index evaluations = 0;
    for (int warmup = 0; warmup < 2; ++warmup)
        (void)validate_solution(solve());
    std::array<double, 3> maximum_error = {0.0, 0.0, 0.0};
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const DirectShootingResult result = solve();
        solve_times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const auto errors = validate_solution(result);
        for (std::size_t i = 0; i < errors.size(); ++i)
            maximum_error[i] = std::max(maximum_error[i], errors[i]);
        iterations += result.iterations;
        evaluations += result.objective_evaluations;
    }

    std::cout << "Coupled nonlinear direct shooting, state=2, input=1, horizon=" << horizon
              << ", active upper input bound, median of 9 solves\n"
              << std::setprecision(10) << "Evaluate median " << evaluation.median_ms
              << " ms per rollout, range " << evaluation.minimum_ms << " to "
              << evaluation.maximum_ms << " ms\n"
              << "Solve median " << median(solve_times) << " ms, range "
              << *std::min_element(solve_times.begin(), solve_times.end()) << " to "
              << *std::max_element(solve_times.begin(), solve_times.end()) << " ms\n"
              << "Mean iterations " << static_cast<double>(iterations) / repetitions
              << ", mean objective rollouts " << static_cast<double>(evaluations) / repetitions
              << ", max control/state/defect errors " << maximum_error[0] << ' '
              << maximum_error[1] << ' ' << maximum_error[2] << ", adjoint FD error "
              << maximum_gradient_error << ", evaluation checksum " << evaluation_checksum << '\n';
}

void benchmark_heterogeneous_shooting(Eigen::Index n, Eigen::Index m, Eigen::Index horizon) {
    Matrix A(n, n), B(n, m), mixing(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const double index = static_cast<double>((i + 1) * (j + 2));
            A(i, j) = (i == j ? 0.55 + 0.18 * i / n : 0.0) + 0.12 * std::sin(0.11 * index) / n;
            mixing(i, j) = (i == j ? 0.65 : 0.0) + 0.23 * std::cos(0.17 * index) / n;
        }
    }
    for (Eigen::Index j = 0; j < m; ++j) {
        for (Eigen::Index i = 0; i < n; ++i)
            B(i, j) = 0.13 * std::sin(0.29 * static_cast<double>((i + 1) * (j + 1))) / std::sqrt(n);
    }
    const Vector weights = Vector::LinSpaced(m, std::log(0.09), std::log(7.2)).array().exp();
    Vector target = Vector::LinSpaced(m, -0.08, 0.08);
    for (Eigen::Index i = 1; i < m; i += 4)
        target(i) = 0.38;
    const Vector planted = target.cwiseMin(0.22);
    const Vector state_weight = Vector::LinSpaced(n, 0.12, 0.21);
    DirectShootingProblem problem;
    problem.system.state_dimension = n;
    problem.system.input_dimension = m;
    problem.system.sample_time = 0.04;
    problem.system.g = [A, B, mixing, planted](const Vector& x, const Vector& u) -> Vector {
        return A * x + B * (u - planted) + 0.1 * (mixing * x).array().sin().matrix();
    };
    problem.horizon = horizon;
    problem.initial_state = Vector::Zero(n);
    problem.lower_input = Vector::Constant(m, -0.22);
    problem.upper_input = Vector::Constant(m, 0.22);
    problem.stage_cost = [state_weight, target, weights](const Vector& x, const Vector& u) {
        return 0.5 * (state_weight.dot(x.cwiseAbs2()) + weights.dot((u - target).cwiseAbs2()));
    };
    problem.stage_state_gradient = [state_weight](const Vector& x, const Vector&) -> Vector {
        return state_weight.cwiseProduct(x);
    };
    problem.stage_input_gradient = [target, weights](const Vector&, const Vector& u) -> Vector {
        return weights.cwiseProduct(u - target);
    };
    problem.terminal_cost = [](const Vector& x) { return 0.15 * x.squaredNorm(); };
    problem.terminal_gradient = [](const Vector& x) -> Vector { return 0.3 * x; };
    problem.dynamics_state_jacobian = [A, mixing](const Vector& x, const Vector&) -> Matrix {
        const Vector diagonal = 0.1 * (mixing * x).array().cos().matrix();
        return A + diagonal.asDiagonal() * mixing;
    };
    problem.dynamics_input_jacobian = [B](const Vector&, const Vector&) { return B; };

    Matrix initial(m, horizon);
    for (Eigen::Index j = 0; j < horizon; ++j)
        for (Eigen::Index i = 0; i < m; ++i)
            initial(i, j) = 0.14 * std::sin(0.12 * static_cast<double>((i + 1) * (j + 2)));
    const double optimum = 0.5 * static_cast<double>(horizon) * weights.dot((planted - target).cwiseAbs2());
    DirectShootingOptions options;
    options.maximum_iterations = 4000;
    options.gradient_tolerance = 2e-6;
    const auto solve = [&] { return solve_direct_shooting(problem, initial, options); };

    Matrix probe(m, horizon);
    for (Eigen::Index i = 0; i < probe.size(); ++i)
        probe.data()[i] = std::cos(0.17 * static_cast<double>(i + 1));
    probe /= probe.norm();
    const auto validate = [&](const DirectShootingResult& result) {
        const double control_error = (result.controls.colwise() - planted).stableNorm();
        if (!result.complete() || result.projected_gradient_norm > options.gradient_tolerance ||
            control_error > 3e-5 || std::abs(result.objective - optimum) > 1e-9 ||
            (result.controls.array() > 0.22).any() || (result.controls.array() < -0.22).any()) {
            throw std::runtime_error("Heterogeneous direct shooting missed the planted bounded optimum");
        }
        for (Eigen::Index k = 0; k < horizon; ++k) {
            const Vector& x = result.states[static_cast<std::size_t>(k)];
            const Vector& next = result.states[static_cast<std::size_t>(k + 1)];
            if ((problem.system.g(x, result.controls.col(k)) - next).stableNorm() > 1e-13)
                throw std::runtime_error("Heterogeneous direct shooting has a rollout defect");
        }
        constexpr double epsilon = 2e-5;
        const double upper = evaluate_direct_shooting(problem, result.controls + epsilon * probe).objective;
        const double lower = evaluate_direct_shooting(problem, result.controls - epsilon * probe).objective;
        const double gradient_error = std::abs((upper - lower) / (2.0 * epsilon) -
                                              (probe.array() * result.control_gradient.array()).sum());
        if (gradient_error > 1e-8)
            throw std::runtime_error("Heterogeneous direct-shooting gradient differs from its reference");
        return std::pair{control_error, gradient_error};
    };

    std::vector<double> timings;
    double worst_control = 0.0, worst_gradient = 0.0;
    Eigen::Index iterations = 0, rollouts = 0;
    for (int repeat = -2; repeat < 5; ++repeat) {
        const auto start = Clock::now();
        const auto result = solve();
        const double time = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto [control_error, gradient_error] = validate(result);
        if (repeat == 0) {
            iterations = result.iterations;
            rollouts = result.objective_evaluations;
        }
        if (repeat >= 0) {
            if (iterations != result.iterations || rollouts != result.objective_evaluations)
                throw std::runtime_error("Heterogeneous direct-shooting work changed across repetitions");
            timings.push_back(time);
            worst_control = std::max(worst_control, control_error);
            worst_gradient = std::max(worst_gradient, gradient_error);
        }
    }
    std::cout << "Heterogeneous direct shooting, states/inputs/horizon=" << n << '/' << m << '/' << horizon
              << ", median of five solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Iterations " << iterations << ", rollouts " << rollouts
              << ", maximum control error " << std::scientific << worst_control
              << ", maximum gradient error " << worst_gradient << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc == 2 && std::string(argv[1]) == "--nonlinear") {
            benchmark_horizon(10);
            benchmark_horizon(20);
            benchmark_horizon(40);
            benchmark_horizon(80);
        } else if (argc == 2 && std::string(argv[1]) == "--coupled") {
            benchmark_coupled_horizon(10);
            benchmark_coupled_horizon(20);
            benchmark_coupled_horizon(40);
            benchmark_coupled_horizon(80);
        } else if (argc == 2 && std::string(argv[1]) == "--heterogeneous") {
            benchmark_heterogeneous_shooting(8, 4, 32);
            benchmark_heterogeneous_shooting(16, 6, 56);
            benchmark_heterogeneous_shooting(24, 8, 80);
        } else {
            throw std::invalid_argument("expected --nonlinear, --coupled, or --heterogeneous");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

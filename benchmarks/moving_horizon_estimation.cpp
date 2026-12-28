#include <control_library/moving_horizon_estimation.hpp>

#include "../tests/mhe_sliding_fixture.hpp"

#include <Eigen/Cholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct MheFixture {
    MovingHorizonEstimationProblem problem;
    Matrix reference;
    std::vector<Matrix> coordinate_precisions;
    std::vector<Vector> coordinate_linear_terms;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

MheFixture make_fixture(Eigen::Index horizon) {
    constexpr Eigen::Index dimensions = 4;
    Vector transition(dimensions), arrival(dimensions), process(dimensions),
        measurement(dimensions);
    for (Eigen::Index i = 0; i < dimensions; ++i) {
        transition(i) = 0.70 + 0.03 * static_cast<double>(i);
        arrival(i) = 0.5 + 0.1 * static_cast<double>(i);
        process(i) = 0.03 + 0.01 * static_cast<double>(i);
        measurement(i) = 0.07 + 0.01 * static_cast<double>(i);
    }

    DifferentiableModelMap transition_map;
    transition_map.value = [transition](double, const Vector& state, const Vector&, const Vector&) {
        return transition.asDiagonal() * state;
    };
    transition_map.jacobian = [transition](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{transition.asDiagonal(), Matrix(4, 0), Matrix(4, 0)};
    };
    DifferentiableModelMap output_map;
    output_map.value = [](double, const Vector& state, const Vector&, const Vector&) {
        return state;
    };
    output_map.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Identity(4, 4), Matrix(4, 0), Matrix(4, 0)};
    };

    MheFixture fixture;
    auto& problem = fixture.problem;
    problem.system = {dimensions, 0, 0, dimensions, 0.05, transition_map, output_map};
    problem.initial_time = 1.0;
    problem.arrival_mean = Vector::LinSpaced(dimensions, -0.3, 0.4);
    problem.arrival_covariance = arrival.asDiagonal();
    problem.process_covariance = process.asDiagonal();
    problem.measurement_covariance = measurement.asDiagonal();
    problem.inputs = Matrix::Zero(0, horizon);
    problem.initial_measurement_input = Vector(0);
    problem.parameters = Vector(0);
    problem.measurements.resize(static_cast<std::size_t>(horizon + 1));
    for (Eigen::Index node = 0; node <= horizon; ++node) {
        if (node % 7 == 3) {
            continue;
        }
        Vector observation(dimensions);
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            observation(i) = 0.4 * std::sin(0.071 * static_cast<double>((node + 1) * (i + 1))) +
                             0.03 * std::cos(0.11 * static_cast<double>(node + 2 * i));
        }
        problem.measurements[static_cast<std::size_t>(node)] = std::move(observation);
    }

    fixture.reference.resize(dimensions, horizon + 1);
    fixture.coordinate_precisions.resize(static_cast<std::size_t>(dimensions));
    fixture.coordinate_linear_terms.resize(static_cast<std::size_t>(dimensions));
    for (Eigen::Index coordinate = 0; coordinate < dimensions; ++coordinate) {
        Matrix precision = Matrix::Zero(horizon + 1, horizon + 1);
        Vector linear = Vector::Zero(horizon + 1);
        precision(0, 0) += 1.0 / arrival(coordinate);
        linear(0) -= problem.arrival_mean(coordinate) / arrival(coordinate);
        for (Eigen::Index interval = 0; interval < horizon; ++interval) {
            const double a = transition(coordinate);
            const double inverse_process = 1.0 / process(coordinate);
            precision(interval, interval) += a * a * inverse_process;
            precision(interval + 1, interval + 1) += inverse_process;
            precision(interval, interval + 1) -= a * inverse_process;
            precision(interval + 1, interval) -= a * inverse_process;
        }
        for (Eigen::Index node = 0; node <= horizon; ++node) {
            const auto& observation = problem.measurements[static_cast<std::size_t>(node)];
            if (observation) {
                const double inverse_measurement = 1.0 / measurement(coordinate);
                precision(node, node) += inverse_measurement;
                linear(node) -= (*observation)(coordinate)*inverse_measurement;
            }
        }
        fixture.reference.row(coordinate) = precision.ldlt().solve(-linear).transpose();
        fixture.coordinate_precisions[static_cast<std::size_t>(coordinate)] =
            std::move(precision);
        fixture.coordinate_linear_terms[static_cast<std::size_t>(coordinate)] = std::move(linear);
    }
    return fixture;
}

void benchmark_horizon(Eigen::Index horizon) {
    const auto fixture = make_fixture(horizon);
    NonlinearProgramOptions options;
    options.maximum_iterations = 300;
    const auto solve = [&] {
        return solve_moving_horizon_estimation(fixture.problem, Matrix{}, options);
    };
    const auto validate = [&](const MovingHorizonEstimationResult& result) {
        const double error = (result.states - fixture.reference).stableNorm();
        if (!result.complete()) {
            std::cerr << "MHE horizon " << horizon << " stopped with "
                      << static_cast<int>(result.optimization.status) << " after "
                      << result.optimization.iterations << " iterations, feasibility "
                      << result.optimization.feasibility_residual << ", stationarity "
                      << result.optimization.stationarity_residual << ": "
                      << result.optimization.message << '\n';
            throw std::runtime_error("MHE scaling benchmark did not converge");
        }
        if (error > 2e-5 || !result.states.allFinite()) {
            throw std::runtime_error("MHE result differs from the batch Gaussian MAP oracle");
        }
        return error;
    };
    const auto first = solve();
    const double first_error = validate(first);
    constexpr int repetitions = 9;
    std::vector<double> timings;
    double maximum_error = first_error;
    double checksum = first.optimization.objective;
    for (int warmup = 0; warmup < 2; ++warmup) {
        const auto result = solve();
        checksum += result.optimization.objective;
        maximum_error = std::max(maximum_error, validate(result));
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        maximum_error = std::max(maximum_error, validate(result));
        checksum += result.optimization.objective;
    }
    std::cout << "Linear Gaussian MHE, n=4, nodes " << horizon + 1 << ", median of 9\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Maximum trajectory error " << maximum_error << ", iterations "
              << first.optimization.iterations << ", objective checksum " << checksum << '\n';
}

void benchmark_bounded_horizon(Eigen::Index horizon, bool multiple_bounds = false) {
    auto fixture = make_fixture(horizon);
    const Eigen::Index dimensions = fixture.problem.system.state_dimension;
    const Eigen::Index nodes = horizon + 1;
    fixture.problem.upper_state = Matrix::Constant(
        dimensions, nodes, std::numeric_limits<double>::infinity());
    struct ActiveReference {
        Eigen::Index coordinate;
        Eigen::Index node;
        double bound;
        double correction;
    };
    std::vector<ActiveReference> active_bounds;
    active_bounds.push_back({0, horizon, fixture.reference(0, horizon) - 0.05, 0.0});
    if (multiple_bounds)
        active_bounds.push_back(
            {1, horizon / 2, fixture.reference(1, horizon / 2) - 0.04, 0.0});
    for (auto& active : active_bounds) {
        fixture.problem.upper_state(active.coordinate, active.node) = active.bound;
        const Vector selector = Vector::Unit(nodes, active.node);
        const Matrix& precision =
            fixture.coordinate_precisions[static_cast<std::size_t>(active.coordinate)];
        const Vector sensitivity = precision.ldlt().solve(selector);
        active.correction =
            (fixture.reference(active.coordinate, active.node) - active.bound) /
            sensitivity(active.node);
        fixture.reference.row(active.coordinate) -= active.correction * sensitivity.transpose();
    }

    NonlinearProgramOptions options;
    options.maximum_iterations = 300;
    const auto solve = [&] {
        return solve_moving_horizon_estimation(fixture.problem, Matrix{}, options);
    };
    const auto validate = [&](const MovingHorizonEstimationResult& result) {
        if (!result.complete() || !result.states.allFinite())
            throw std::runtime_error("Bounded MHE benchmark did not converge");
        const double error = (result.states - fixture.reference).stableNorm();
        const double maximum_violation =
            (result.states - fixture.problem.upper_state).maxCoeff();
        if (error > 2e-5 || maximum_violation > 1e-10) {
            throw std::runtime_error("Bounded MHE solution missed the independent KKT reference");
        }
        for (Eigen::Index coordinate = 0; coordinate < dimensions; ++coordinate) {
            const Matrix& precision =
                fixture.coordinate_precisions[static_cast<std::size_t>(coordinate)];
            const Vector& linear =
                fixture.coordinate_linear_terms[static_cast<std::size_t>(coordinate)];
            const Vector gradient = precision * result.states.row(coordinate).transpose() + linear;
            Vector free_gradient = gradient;
            for (const auto& active : active_bounds) {
                if (active.coordinate != coordinate)
                    continue;
                free_gradient(active.node) = 0.0;
                const Eigen::Index multiplier_index = active.node * dimensions + coordinate;
                if (std::abs(result.states(coordinate, active.node) - active.bound) > 2e-7 ||
                    gradient(active.node) >= 0.0 ||
                    std::abs(gradient(active.node) + active.correction) > 2e-5 ||
                    std::abs(result.optimization.variable_multipliers(multiplier_index) -
                             active.correction) > 2e-5) {
                    throw std::runtime_error("Bounded MHE active multiplier missed its KKT reference");
                }
            }
            if (free_gradient.lpNorm<Eigen::Infinity>() > 2e-5)
                throw std::runtime_error("Bounded MHE free-state stationarity exceeded its limit");
        }
        return error;
    };

    const auto first = solve();
    const double first_error = validate(first);
    constexpr int repetitions = 9;
    std::vector<double> timings;
    double maximum_error = first_error;
    for (int warmup = 0; warmup < 2; ++warmup)
        maximum_error = std::max(maximum_error, validate(solve()));
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        maximum_error = std::max(maximum_error, validate(result));
    }
    const char* bound_description =
        multiple_bounds ? "two active state upper bounds" : "one active state upper bound";
    std::cout << "Linear Gaussian MHE with " << bound_description << ", n=4, nodes " << nodes
              << ", median of 9\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Maximum trajectory error " << maximum_error << ", iterations "
              << first.optimization.iterations
              << (active_bounds.size() == 1 ? ", bound multiplier " : ", bound multipliers ");
    for (std::size_t index = 0; index < active_bounds.size(); ++index) {
        if (index > 0)
            std::cout << ", ";
        const auto& active = active_bounds[index];
        const Eigen::Index multiplier_index = active.node * dimensions + active.coordinate;
        std::cout << first.optimization.variable_multipliers(multiplier_index);
    }
    std::cout << '\n';
}

struct NonlinearMheFixture {
    MovingHorizonEstimationProblem problem;
    Matrix reference_states;
    Matrix initial_states;
};

NonlinearMheFixture make_nonlinear_fixture(Eigen::Index horizon) {
    constexpr Eigen::Index dimensions = 4;
    Vector linear(dimensions), coupling(dimensions), input_gain(dimensions);
    Vector output_gain(dimensions), output_coupling(dimensions), output_input_gain(dimensions);
    for (Eigen::Index i = 0; i < dimensions; ++i) {
        const double index = static_cast<double>(i + 1);
        linear[i] = 0.56 + 0.02 * static_cast<double>(i);
        coupling[i] = 0.035 + 0.003 * static_cast<double>(i);
        input_gain[i] = 0.06 + 0.005 * static_cast<double>(i);
        output_gain[i] = 0.88 + 0.015 * static_cast<double>(i);
        output_coupling[i] = 0.025 + 0.002 * static_cast<double>(i);
        output_input_gain[i] = 0.02 * std::cos(0.1 * index);
    }

    DifferentiableModelMap transition;
    transition.value = [linear, coupling, input_gain](double time, const Vector& state,
                                                      const Vector& input, const Vector&) {
        Vector next(state.size());
        for (Eigen::Index i = 0; i < state.size(); ++i) {
            const Eigen::Index neighbor = (i + 1) % state.size();
            next[i] = linear[i] * state[i] + coupling[i] * std::sin(state[neighbor]) +
                      0.02 * state[i] * state[neighbor] + input_gain[i] * input[0] +
                      0.005 * std::cos(time);
        }
        return next;
    };
    transition.jacobian = [linear, coupling](double, const Vector& state, const Vector&,
                                             const Vector&) {
        Matrix state_jacobian = Matrix::Zero(state.size(), state.size());
        Matrix input_jacobian = Matrix::Zero(state.size(), 1);
        for (Eigen::Index i = 0; i < state.size(); ++i) {
            const Eigen::Index neighbor = (i + 1) % state.size();
            state_jacobian(i, i) = linear[i] + 0.02 * state[neighbor];
            state_jacobian(i, neighbor) = coupling[i] * std::cos(state[neighbor]) +
                                          0.02 * state[i];
            input_jacobian(i, 0) = 0.06 + 0.005 * static_cast<double>(i);
        }
        return ModelJacobian{std::move(state_jacobian), std::move(input_jacobian),
                             Matrix(state.size(), 0)};
    };

    DifferentiableModelMap output;
    output.value = [output_gain, output_coupling, output_input_gain](
                       double time, const Vector& state, const Vector& input, const Vector&) {
        Vector measurement(state.size());
        for (Eigen::Index i = 0; i < state.size(); ++i) {
            const Eigen::Index neighbor = (i + 1) % state.size();
            measurement[i] = output_gain[i] * state[i] +
                             output_coupling[i] * std::sin(state[neighbor]) +
                             output_input_gain[i] * input[0] + 0.003 * std::sin(time);
        }
        return measurement;
    };
    output.jacobian = [output_gain, output_coupling, output_input_gain](
                          double, const Vector& state, const Vector&, const Vector&) {
        Matrix state_jacobian = Matrix::Zero(state.size(), state.size());
        Matrix input_jacobian = Matrix::Zero(state.size(), 1);
        for (Eigen::Index i = 0; i < state.size(); ++i) {
            const Eigen::Index neighbor = (i + 1) % state.size();
            state_jacobian(i, i) = output_gain[i];
            state_jacobian(i, neighbor) = output_coupling[i] * std::cos(state[neighbor]);
            input_jacobian(i, 0) = output_input_gain[i];
        }
        return ModelJacobian{std::move(state_jacobian), std::move(input_jacobian),
                             Matrix(state.size(), 0)};
    };

    NonlinearMheFixture fixture;
    auto& problem = fixture.problem;
    problem.system = {dimensions, 1, 0, dimensions, 0.05, std::move(transition), std::move(output)};
    problem.initial_time = 0.8;
    problem.arrival_mean = Vector::LinSpaced(dimensions, -0.15, 0.2);
    problem.arrival_covariance = 0.1 * Matrix::Identity(dimensions, dimensions);
    problem.process_covariance = 0.025 * Matrix::Identity(dimensions, dimensions);
    problem.measurement_covariance = 0.04 * Matrix::Identity(dimensions, dimensions);
    problem.inputs.resize(1, horizon);
    problem.initial_measurement_input = Vector::Constant(1, -0.03);
    problem.parameters = Vector(0);
    problem.measurements.resize(static_cast<std::size_t>(horizon + 1));
    for (Eigen::Index interval = 0; interval < horizon; ++interval)
        problem.inputs(0, interval) = 0.08 * std::sin(0.12 * static_cast<double>(interval + 1));

    fixture.reference_states.resize(dimensions, horizon + 1);
    fixture.reference_states.col(0) = problem.arrival_mean;
    for (Eigen::Index interval = 0; interval < horizon; ++interval) {
        const double time = problem.initial_time + interval * problem.system.sample_time;
        const double input = problem.inputs(0, interval);
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            const Eigen::Index neighbor = (i + 1) % dimensions;
            const double state = fixture.reference_states(i, interval);
            const double adjacent = fixture.reference_states(neighbor, interval);
            fixture.reference_states(i, interval + 1) =
                linear[i] * state + coupling[i] * std::sin(adjacent) + 0.02 * state * adjacent +
                input_gain[i] * input + 0.005 * std::cos(time);
        }
    }
    for (Eigen::Index node = 0; node <= horizon; ++node) {
        if (node % 11 == 5)
            continue;
        const double time = problem.initial_time + node * problem.system.sample_time;
        const double input = node == 0 ? problem.initial_measurement_input[0]
                                       : problem.inputs(0, node - 1);
        Vector measurement(dimensions);
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            const Eigen::Index neighbor = (i + 1) % dimensions;
            const double state = fixture.reference_states(i, node);
            const double adjacent = fixture.reference_states(neighbor, node);
            measurement[i] = output_gain[i] * state +
                             output_coupling[i] * std::sin(adjacent) +
                             output_input_gain[i] * input + 0.003 * std::sin(time);
        }
        problem.measurements[static_cast<std::size_t>(node)] = std::move(measurement);
    }

    fixture.initial_states = fixture.reference_states;
    for (Eigen::Index node = 0; node <= horizon; ++node) {
        for (Eigen::Index i = 0; i < dimensions; ++i)
            fixture.initial_states(i, node) +=
                0.015 * std::sin(0.19 * static_cast<double>((i + 1) * (node + 1)));
    }
    return fixture;
}

void benchmark_nonlinear_horizon(Eigen::Index horizon) {
    const auto fixture = make_nonlinear_fixture(horizon);
    NonlinearProgramOptions options;
    options.maximum_iterations = 300;
    options.feasibility_tolerance = 1e-7;
    options.optimality_tolerance = 1e-6;
    const auto solve = [&] {
        return solve_moving_horizon_estimation(fixture.problem, fixture.initial_states, options);
    };
    const auto validate = [&](const MovingHorizonEstimationResult& result) {
        if (!result.complete() || !result.states.allFinite()) {
            std::cerr << "Nonlinear MHE horizon " << horizon << " stopped with "
                      << static_cast<int>(result.optimization.status) << " after "
                      << result.optimization.iterations << " iterations, feasibility "
                      << result.optimization.feasibility_residual << ", stationarity "
                      << result.optimization.stationarity_residual << ": "
                      << result.optimization.message << '\n';
            throw std::runtime_error("Nonlinear MHE profile did not converge");
        }
        const double error = (result.states - fixture.reference_states).stableNorm();
        if (error > 2e-4 || result.optimization.objective > 1e-7 ||
            result.optimization.feasibility_residual > 1e-7 ||
            result.optimization.stationarity_residual > 1e-5) {
            throw std::runtime_error("Nonlinear MHE profile missed its planted trajectory");
        }
        return error;
    };
    const double first_error = validate(solve());
    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    double maximum_error = first_error;
    double objective_checksum = 0.0;
    Eigen::Index iteration_count = 0;
    Eigen::Index evaluation_count = 0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        const auto result = solve();
        maximum_error = std::max(maximum_error, validate(result));
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        maximum_error = std::max(maximum_error, validate(result));
        objective_checksum += result.optimization.objective;
        iteration_count += result.optimization.iterations;
        evaluation_count += result.optimization.function_evaluations;
    }
    std::cout << "Nonlinear MHE, n=4, nodes " << horizon + 1 << ", median of 9 cold solves\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Maximum trajectory error " << maximum_error << ", mean iterations "
              << static_cast<double>(iteration_count) / repetitions << ", mean function evaluations "
              << static_cast<double>(evaluation_count) / repetitions << ", objective checksum "
              << objective_checksum << '\n';
}

void benchmark_coupled_bounded_mhe(Eigen::Index horizon) {
    static constexpr Eigen::Index n = 4;
    const Matrix A = (Matrix(n, n) << 0.59, 0.13, 0.07, -0.02,
                      -0.05, 0.64, 0.08, 0.05, 0.02, -0.04, 0.65, 0.12,
                      0.07, 0.1, -0.06, 0.62).finished();
    const Matrix H = (Matrix(n, n) << 0.7, 0.2, 0.1, 0.0, 0.12, 0.55, 0.18, 0.0,
                      0.1, 0.16, 0.64, 0.0, 0.0, 0.0, 0.0, 0.75).finished();
    MovingHorizonEstimationProblem problem;
    problem.system.state_dimension = n;
    problem.system.output_dimension = n;
    problem.system.sample_time = 0.08;
    problem.system.transition.value = [A](double, const Vector& state, const Vector&, const Vector&) -> Vector {
        return A * state + 0.08 * state.array().sin().matrix();
    };
    problem.system.transition.jacobian = [A](double, const Vector& state, const Vector&, const Vector&) {
        Matrix derivative = A;
        derivative.diagonal().array() += 0.08 * state.array().cos();
        return ModelJacobian{std::move(derivative), Matrix(n, 0), Matrix(n, 0)};
    };
    problem.system.output.value = [H](double, const Vector& state, const Vector&, const Vector&) -> Vector {
        return (H * state).array().tanh().matrix();
    };
    problem.system.output.jacobian = [H](double, const Vector& state, const Vector&, const Vector&) {
        const Vector derivative = 1.0 - (H * state).array().tanh().square();
        return ModelJacobian{derivative.asDiagonal() * H, Matrix(n, 0), Matrix(n, 0)};
    };
    problem.arrival_mean = Vector::Zero(n);
    problem.arrival_covariance = Matrix::Identity(n, n);
    problem.process_covariance = 0.3 * Matrix::Identity(n, n);
    problem.measurement_covariance = Matrix::Identity(n, n);
    problem.inputs = Matrix(0, horizon);
    problem.upper_state = Matrix::Constant(n, horizon + 1, std::numeric_limits<double>::infinity());
    problem.upper_state.topRows(3).setZero();
    Matrix initial(n, horizon + 1), expected_dual(n, horizon + 1);
    double expected_objective = 0.0;
    for (Eigen::Index k = 0; k <= horizon; ++k) {
        const double node = static_cast<double>(k);
        Vector measurement(n);
        measurement << 0.2 + 0.019 * std::sin(0.35 * node), 0.16 - 0.014 * std::cos(0.19 * node),
                       0.13 + 0.009 * std::sin(0.26 * node), 0.0;
        expected_objective += 0.5 * measurement.squaredNorm();
        expected_dual.col(k).noalias() = H.transpose() * measurement;
        problem.measurements.emplace_back(std::move(measurement));
        initial.col(k) << -0.21, -0.15 - 0.017 * std::sin(0.13 * node), -0.12,
                          0.07 * std::sin(0.21 * node + 0.2);
    }

    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-7;
    std::vector<double> timings;
    Eigen::Index iterations = 0, evaluations = 0;
    double worst_error = 0.0;
    for (int repeat = -2; repeat < 7; ++repeat) {
        const auto start = Clock::now();
        const auto result = solve_moving_horizon_estimation(problem, initial, options);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (!result.complete()) {
            std::cerr << "Coupled bounded MHE: " << result.optimization.message << " after "
                      << result.optimization.iterations << " SQP steps\n";
            throw std::runtime_error("Coupled bounded MHE did not converge");
        }
        const double error = std::max(result.states.stableNorm(),
                                      (result.optimization.variable_multipliers - expected_dual.reshaped()).stableNorm());
        if (error > 2e-6 || std::abs(result.optimization.objective - expected_objective) > 2e-8 ||
            result.optimization.feasibility_residual > 1e-8 ||
            result.optimization.stationarity_residual > 1e-7) {
            throw std::runtime_error("Coupled bounded MHE differs from its planted trajectory or bound multipliers");
        }
        if (repeat == 0) {
            iterations = result.optimization.iterations;
            evaluations = result.optimization.function_evaluations;
        }
        if (repeat >= 0) {
            if (iterations != result.optimization.iterations || evaluations != result.optimization.function_evaluations)
                throw std::runtime_error("Coupled bounded MHE work counts changed across repeats");
            timings.push_back(elapsed);
            worst_error = std::max(worst_error, error);
        }
    }
    std::cout << "Coupled bounded MHE, horizon=" << horizon << ", 4 states and 3 active bounds per node, median of 7 solves\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "SQP iterations " << iterations << ", evaluations " << evaluations
              << ", maximum reference error " << std::scientific << worst_error << std::fixed << '\n';
}

using mhe_test_fixture::SlidingWindow;
using mhe_test_fixture::nonlinear_sliding_windows;

std::vector<SlidingWindow> sliding_windows(Eigen::Index horizon) {
    static constexpr Eigen::Index n = 4;
    constexpr double dt = 0.125, infinity = std::numeric_limits<double>::infinity();
    const Matrix a = (Matrix(n, n) << 0.67, 0.13, 0.03, -0.02, 0.02, 0.64, -0.10, 0.04,
                      -0.03, 0.07, 0.70, 0.08, 0.02, -0.06, 0.12, 0.65).finished();
    const Vector b = (Vector(n) << 0.16, -0.07, 0.23, 0.11).finished();
    const Vector feed = (Vector(n) << 0.13, 0.06, -0.16, 0.05).finished();
    const Matrix c = (Matrix(n, n) << 0.84, 0.21, 0.0, -0.12, -0.15, 0.77, 0.11, 0.10,
                      0.10, 0.15, 0.86, 0.05, 0.06, -0.03, 0.18, 0.74).finished();
    const auto covariance = [](double base, const Vector& direction) -> Matrix {
        return base * Matrix::Identity(n, n) + direction * direction.transpose();
    };
    MovingHorizonEstimationProblem prototype;
    prototype.system = {n, 1, 0, n, dt, {}, {}};
    prototype.system.transition.value = [a, b](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return a * x + b * u(0);
    };
    prototype.system.transition.jacobian = [a, b](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{a, b, Matrix(n, 0)};
    };
    prototype.system.output.value = [c, feed](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return c * x + feed * u(0);
    };
    prototype.system.output.jacobian = [c, feed](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{c, feed, Matrix(n, 0)};
    };
    prototype.arrival_covariance = covariance(0.55, (Vector(n) << 0.18, -0.12, 0.17, 0.08).finished());
    prototype.process_covariance = covariance(0.18, (Vector(n) << 0.21, -0.13, 0.24, 0.12).finished());
    prototype.measurement_covariance = covariance(0.30, (Vector(n) << -0.24, 0.13, 0.11, 0.16).finished());
    const Matrix identity = Matrix::Identity(n, n);
    const Matrix pa = prototype.arrival_covariance.llt().solve(identity);
    const Matrix pq = prototype.process_covariance.llt().solve(identity);
    const Matrix pr = prototype.measurement_covariance.llt().solve(identity);
    const auto input = [](Eigen::Index k) { return 0.4 * std::sin(0.31 * (k + 1)); };

    std::vector<SlidingWindow> windows;
    const Eigen::Index nodes = horizon + 1, dim = n * nodes;
    for (Eigen::Index first = 0; first < 10; ++first) {
        auto problem = prototype;
        problem.initial_time = dt * first;
        problem.arrival_mean = (Vector(n) << 0.18 * std::sin(0.29 * first), 0.1, -0.11, 0.12).finished();
        problem.initial_measurement_input = Vector::Constant(1, input(first - 1));
        problem.inputs.resize(1, horizon);
        problem.lower_state = Matrix::Constant(n, nodes, -infinity);
        problem.upper_state = Matrix::Constant(n, nodes, infinity);
        Matrix precision = Matrix::Zero(dim, dim);
        Vector linear = Vector::Zero(dim);
        double constant = 0.0;
        const auto add_residual = [&](const Matrix& map, const Matrix& weight, const Vector& observation) {
            precision.noalias() += map.transpose() * weight * map;
            linear.noalias() -= map.transpose() * weight * observation;
            constant += 0.5 * observation.dot(weight * observation);
        };
        Matrix map = Matrix::Zero(n, dim);
        map.leftCols(n).setIdentity();
        add_residual(map, pa, problem.arrival_mean);
        for (Eigen::Index k = 0; k < nodes; ++k) {
            const auto time = first + k;
            if (k < horizon) {
                problem.inputs(0, k) = input(time);
                map.setZero();
                map.middleCols(n * k, n) = -a;
                map.middleCols(n * (k + 1), n).setIdentity();
                add_residual(map, pq, b * input(time));
            }
            if (time % 7 == 2) {
                problem.measurements.emplace_back(std::nullopt);
            } else {
                Vector sample = (Vector(n) << 0.72 * std::sin(0.48 * time + 0.4),
                                  0.64 * std::cos(0.37 * time), -0.2 * std::sin(0.63 * time),
                                  0.25 * std::cos(0.21 * time + 0.2)).finished();
                map.setZero();
                map.middleCols(n * k, n) = c;
                add_residual(map, pr, sample - feed * input(time - 1));
                problem.measurements.emplace_back(std::move(sample));
            }
            problem.lower_state.col(k).head(2) << -0.12, -0.15;
            problem.upper_state.col(k).head(2) << 0.14, 0.11;
        }

        // Coordinate minimization of the independently assembled convex batch
        // posterior gives a reference without invoking the SQP or library QP.
        const Eigen::Map<const Vector> lower(problem.lower_state.data(), dim);
        const Eigen::Map<const Vector> upper(problem.upper_state.data(), dim);
        Vector state = precision.llt().solve(-linear).cwiseMax(lower).cwiseMin(upper);
        Vector gradient(dim);
        for (int sweep = 0; sweep < 2000; ++sweep) {
            gradient = precision * state + linear;
            for (Eigen::Index i = 0; i < dim; ++i) {
                const double next = std::clamp(state(i) - gradient(i) / precision(i, i), lower(i), upper(i));
                gradient.noalias() += (next - state(i)) * precision.col(i);
                state(i) = next;
            }
            const Vector projected = (state - gradient).cwiseMax(lower).cwiseMin(upper);
            if ((projected - state).lpNorm<Eigen::Infinity>() <= 1e-12) {
                break;
            }
        }
        gradient = precision * state + linear;
        if (((state - gradient).cwiseMax(lower).cwiseMin(upper) - state).lpNorm<Eigen::Infinity>() > 2e-12) {
            throw std::runtime_error("Independent sliding MHE reference did not converge");
        }
        Vector multipliers = Vector::Zero(dim);
        for (Eigen::Index i = 0; i < dim; ++i) {
            if (state(i) == lower(i) || state(i) == upper(i)) {
                multipliers(i) = -gradient(i);
            }
        }
        const double objective = 0.5 * state.dot(precision * state) + linear.dot(state) + constant;
        windows.push_back({std::move(problem), Eigen::Map<const Matrix>(state.data(), n, nodes),
                           std::move(multipliers), objective});
    }
    return windows;
}

void benchmark_sliding(Eigen::Index horizon, bool warm, bool nonlinear = false) {
    const auto windows = nonlinear ? nonlinear_sliding_windows(horizon) : sliding_windows(horizon);
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = nonlinear ? 5e-7 : 1e-7;
    options.maximum_iterations = 250;
    std::vector<double> timings;
    Eigen::Index iterations = 0, evaluations = 0;
    std::size_t failures = 0;
    double worst_error = 0.0, worst_failed_stationarity = 0.0;
    for (int repeat = -2; repeat < 5; ++repeat) {
        Matrix guess;
        std::vector<MovingHorizonEstimationResult> results;
        results.reserve(windows.size());
        const auto start = Clock::now();
        for (const auto& window : windows) {
            results.push_back(solve_moving_horizon_estimation(window.problem, guess, options));
            if (warm && results.back().complete()) {
                guess = results.back().states;
                guess.leftCols(horizon) = results.back().states.rightCols(horizon);
            }
        }
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        Eigen::Index batch_iterations = 0, batch_evaluations = 0;
        std::size_t batch_failures = 0;
        for (std::size_t k = 0; k < results.size(); ++k) {
            const auto& result = results[k];
            const auto& expected = windows[k];
            batch_iterations += result.optimization.iterations;
            batch_evaluations += result.optimization.function_evaluations;
            if (!result.complete()) {
                if (nonlinear && !warm) {
                    ++batch_failures;
                    worst_failed_stationarity = std::max(worst_failed_stationarity,
                                                         result.optimization.stationarity_residual);
                    continue;
                }
                std::cerr << "Sliding MHE, horizon=" << horizon << ", window=" << k
                          << ", feasibility=" << result.optimization.feasibility_residual
                          << ", stationarity=" << result.optimization.stationarity_residual << '\n';
                throw std::runtime_error("Sliding MHE did not converge: " + result.optimization.message);
            }
            const double error = std::max((result.states - expected.states).cwiseAbs().maxCoeff(),
                (result.optimization.variable_multipliers - expected.multipliers).lpNorm<Eigen::Infinity>());
            if (!(error < 2e-6 && std::abs(result.optimization.objective - expected.objective) < 1e-8 &&
                  result.optimization.feasibility_residual <= options.feasibility_tolerance &&
                  result.optimization.stationarity_residual <= options.optimality_tolerance)) {
                throw std::runtime_error("Sliding MHE missed the independent reference trajectory");
            }
            worst_error = std::max(worst_error, error);
        }
        if (repeat == 0) {
            iterations = batch_iterations;
            evaluations = batch_evaluations;
            failures = batch_failures;
        }
        if (repeat >= 0) {
            if (iterations != batch_iterations || evaluations != batch_evaluations ||
                failures != batch_failures) {
                throw std::runtime_error("Sliding MHE work count changed across repeats");
            }
            timings.push_back(elapsed);
        }
    }
    std::cout << (nonlinear ? "Nonlinear sliding MHE" : "Sliding MHE")
              << ", horizon=" << horizon << ", " << (warm ? "warm" : "cold")
              << ", ten windows\n" << std::setprecision(10)
              << "Batch median " << median(timings) << " ms\n"
              << "Batch SQP iterations " << iterations << ", evaluations " << evaluations
              << ", maximum reference error " << std::scientific << worst_error << std::fixed << '\n';
    if (nonlinear && !warm) {
        std::cout << "Cold control failures " << failures << " per batch, maximum failed stationarity "
                  << std::scientific << worst_failed_stationarity << std::fixed << '\n';
    }
}

void benchmark_large_bounded(Eigen::Index n, Eigen::Index horizon) {
    MovingHorizonEstimationProblem problem;
    problem.system.state_dimension = n;
    problem.system.input_dimension = n;
    problem.system.output_dimension = n;
    problem.system.sample_time = .125;
    problem.system.transition.value = [n](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        Vector next(n);
        for (Eigen::Index i = 0; i < n; ++i)
            next(i) = .5*x(i) + .0625*x(i)*x(i) + .03125*x((i+1)%n) + u(i);
        return next;
    };
    problem.system.transition.jacobian = [n](double, const Vector& x, const Vector&, const Vector&) {
        Matrix J = Matrix::Zero(n,n);
        for (Eigen::Index i = 0; i < n; ++i) {
            J(i,i) = .5 + .125*x(i);
            J(i,(i+1)%n) += .03125;
        }
        return ModelJacobian{J, Matrix::Identity(n,n), Matrix(n,0)};
    };
    problem.system.output.value = [](double, const Vector& x, const Vector&, const Vector&) -> Vector { return x; };
    problem.system.output.jacobian = [n](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Identity(n,n), Matrix::Zero(n,n), Matrix(n,0)};
    };
    const Matrix covariance = Matrix::Identity(n,n) + .125 * Matrix::Ones(n,n);
    problem.arrival_covariance = Matrix::Identity(n,n);
    problem.process_covariance = .5 * Matrix::Identity(n,n);
    problem.measurement_covariance = covariance;
    problem.inputs.resize(n,horizon);
    problem.initial_measurement_input = Vector::Zero(n);
    const double inf = std::numeric_limits<double>::infinity();
    problem.lower_state = Matrix::Constant(n,horizon+1,-inf);
    problem.upper_state = Matrix::Constant(n,horizon+1,inf);
    Matrix exact(n,horizon+1), initial(n,horizon+1), dual(n,horizon+1);
    double objective = 0;
    for (Eigen::Index k = 0; k <= horizon; ++k) {
        Vector gradient = Vector::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            exact(i,k) = .15 * std::sin(.13 * (i+1) + .07 * k);
            const int activity = static_cast<int>((i+k)%3);
            if (activity == 0) {
                problem.upper_state(i,k) = exact(i,k);
                gradient(i) = -.08;
            } else if (activity == 1) {
                problem.lower_state(i,k) = exact(i,k);
                gradient(i) = .08;
            }
            initial(i,k) = exact(i,k) - .12;
            dual(i,k) = -gradient(i);
        }
        problem.measurements.emplace_back((exact.col(k) - covariance*gradient).eval());
        objective += .5 * gradient.dot(covariance*gradient);
    }
    problem.arrival_mean = exact.col(0);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        const Vector x = exact.col(k);
        problem.inputs.col(k) = exact.col(k+1) -
            problem.system.transition.value(.125*k, x, Vector::Zero(n), Vector{});
    }
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-7;
    std::vector<double> timings;
    Eigen::Index iterations = -1, evaluations = -1;
    double checksum = 0, worst_state = 0, worst_dual = 0, worst_objective = 0;
    for (int repeat = -1; repeat < 3; ++repeat) {
        const auto start = Clock::now();
        const auto result = solve_moving_horizon_estimation(problem, initial, options);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        if (!result.complete()) {
            std::cerr << "Large bounded MHE n=" << n << " horizon=" << horizon << ": "
                      << result.optimization.message << " after " << result.optimization.iterations << " iterations\n";
            throw std::runtime_error("Large bounded MHE failed");
        }
        const double state_error = (result.states-exact).cwiseAbs().maxCoeff();
        const double dual_error = (result.optimization.variable_multipliers-dual.reshaped()).cwiseAbs().maxCoeff();
        const double objective_error = std::abs(result.optimization.objective-objective);
        if (state_error > 3e-6 || dual_error > 3e-6 || objective_error > 2e-7 ||
            result.optimization.feasibility_residual > 1e-8 || result.optimization.stationarity_residual > 1e-7)
            throw std::runtime_error("Large bounded MHE planted KKT reference failed");
        if (repeat == 0) {
            iterations = result.optimization.iterations;
            evaluations = result.optimization.function_evaluations;
        }
        if (repeat >= 0) {
            if (iterations != result.optimization.iterations || evaluations != result.optimization.function_evaluations)
                throw std::runtime_error("Large bounded MHE work count changed");
            timings.push_back(elapsed);
            checksum += result.optimization.objective + result.states.sum();
            worst_state = std::max(worst_state,state_error);
            worst_dual = std::max(worst_dual,dual_error);
            worst_objective = std::max(worst_objective,objective_error);
        }
    }
    std::cout << "large_bounded_mhe,n=" << n << ",horizon=" << horizon << ",nodes=" << horizon+1
              << ",repeats=3,iterations=" << iterations << ",evaluations=" << evaluations
              << ",median_ms=" << median(timings) << ",min_ms=" << *std::min_element(timings.begin(),timings.end())
              << ",max_ms=" << *std::max_element(timings.begin(),timings.end())
              << ",state_error=" << worst_state << ",dual_error=" << worst_dual
              << ",objective_error=" << worst_objective << ",checksum=" << checksum << '\n';
}
} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc > 1 && std::string(argv[1]) == "--large-bounded") {
        for (Eigen::Index n : {4,8})
            for (Eigen::Index horizon : {32,64,128}) benchmark_large_bounded(n,horizon);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bounded") {
        benchmark_bounded_horizon(10);
        benchmark_bounded_horizon(20);
        benchmark_bounded_horizon(40);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bounded-multiple") {
        benchmark_bounded_horizon(10, true);
        benchmark_bounded_horizon(20, true);
        benchmark_bounded_horizon(40, true);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--nonlinear") {
        benchmark_nonlinear_horizon(10);
        benchmark_nonlinear_horizon(20);
        benchmark_nonlinear_horizon(40);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--coupled-bounds") {
        benchmark_coupled_bounded_mhe(8);
        benchmark_coupled_bounded_mhe(16);
        benchmark_coupled_bounded_mhe(28);
        return 0;
    }
    if (argc > 1 && (std::string(argv[1]) == "--sliding-warm" ||
                     std::string(argv[1]) == "--sliding-cold")) {
        const bool warm = std::string(argv[1]) == "--sliding-warm";
        for (const auto horizon : {8, 16, 28}) {
            benchmark_sliding(horizon, warm);
        }
        return 0;
    }
    if (argc > 1 && (std::string(argv[1]) == "--nonlinear-sliding-warm" ||
                     std::string(argv[1]) == "--nonlinear-sliding-cold")) {
        const bool warm = std::string(argv[1]) == "--nonlinear-sliding-warm";
        for (const auto horizon : {16, 32, 64}) {
            benchmark_sliding(horizon, warm, true);
        }
        return 0;
    }
    benchmark_horizon(10);
    benchmark_horizon(20);
    benchmark_horizon(40);
}

#include <control_library/robust_least_squares.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Workload {
    LeastSquaresProblem problem;
    Vector initial;
    Vector expected;
    double expected_objective{0.0};
};

Workload make_workload(Eigen::Index parameters) {
    constexpr Eigen::Index pairs_per_parameter = 14;
    constexpr Eigen::Index outliers_per_parameter = 4;
    const Eigen::Index outliers = outliers_per_parameter * parameters;
    const Eigen::Index residual_count = 2 * parameters * pairs_per_parameter + outliers;
    constexpr double delta = 0.1;

    Workload workload;
    workload.expected = Vector::LinSpaced(parameters, -0.3, 0.4);
    workload.initial = workload.expected.array() + 0.15;
    Vector targets(residual_count);
    Eigen::Index row = 0;
    for (Eigen::Index parameter = 0; parameter < parameters; ++parameter) {
        const double value = workload.expected[parameter] +
                             0.05 * workload.expected[parameter] * workload.expected[parameter];
        for (Eigen::Index pair = 0; pair < pairs_per_parameter; ++pair) {
            const double noise = 0.008 + 0.0002 * static_cast<double>(pair);
            targets[row++] = value + noise;
            targets[row++] = value - noise;
            workload.expected_objective += noise * noise;
        }
    }
    for (Eigen::Index outlier = 0; outlier < outliers; ++outlier) {
        targets[row++] = -5.0 - 0.01 * static_cast<double>(outlier % 5);
        const double residual = -targets[row - 1];
        workload.expected_objective += delta * (residual - 0.5 * delta);
    }

    workload.problem.residual = [targets, pairs_per_parameter](const Vector& x) {
        Vector residual(targets.size());
        Eigen::Index current = 0;
        for (Eigen::Index parameter = 0; parameter < x.size(); ++parameter) {
            const double prediction = x[parameter] + 0.05 * x[parameter] * x[parameter];
            for (Eigen::Index pair = 0; pair < pairs_per_parameter; ++pair) {
                residual[current] = prediction - targets[current];
                ++current;
                residual[current] = prediction - targets[current];
                ++current;
            }
        }
        while (current < targets.size()) {
            residual[current] = -targets[current];
            ++current;
        }
        return residual;
    };
    workload.problem.jacobian = [pairs_per_parameter, residual_count](const Vector& x) {
        Matrix jacobian = Matrix::Zero(residual_count, x.size());
        Eigen::Index row_index = 0;
        for (Eigen::Index parameter = 0; parameter < x.size(); ++parameter) {
            const double derivative = 1.0 + 0.1 * x[parameter];
            for (Eigen::Index pair = 0; pair < pairs_per_parameter; ++pair) {
                jacobian(row_index++, parameter) = derivative;
                jacobian(row_index++, parameter) = derivative;
            }
        }
        return jacobian;
    };
    return workload;
}

void benchmark(Eigen::Index parameters) {
    const auto workload = make_workload(parameters);
    RobustLeastSquaresOptions options;
    options.loss = RobustLoss::huber;
    options.huber_delta = 0.1;
    options.estimate_residual_variance = false;
    options.solver.max_iterations = 80;
    options.solver.gradient_tolerance = 1e-10;
    options.solver.step_tolerance = 1e-12;

    const auto validate = [&](const RobustLeastSquaresResult& result) {
        const double solution_error =
            (result.solution - workload.expected).stableNorm() /
            std::max(1.0, workload.expected.stableNorm());
        const double objective_error =
            std::abs(result.objective - workload.expected_objective) /
            std::max(1.0, std::abs(workload.expected_objective));
        if (result.status != NumericalStatus::success || result.rank != workload.expected.size() ||
            !result.solution.allFinite() || !result.parameter_covariance.allFinite() ||
            !result.standard_errors.allFinite() || solution_error > 2e-8 ||
            objective_error > 2e-8 || result.gradient_norm > options.solver.gradient_tolerance) {
            throw std::runtime_error(
                "Robust nonlinear least-squares benchmark missed its reference");
        }
    };
    const auto solve = [&] {
        return robust_nonlinear_least_squares(workload.problem, workload.initial, options);
    };

    constexpr int repetitions = 9;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(solve());
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    int iterations = 0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result);
        if (repetition == 0) {
            iterations = result.iterations;
        } else if (result.iterations != iterations) {
            throw std::runtime_error("Robust least-squares iteration count changed across repeats");
        }
    }
    std::cout << "Huber nonlinear least squares, rows="
              << workload.problem.residual(workload.initial).size() << ", parameters=" << parameters
              << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Iterations " << iterations << ", full rank " << workload.expected.size()
              << ", relative solution/objective errors bounded by 2e-8\n";
}

} // namespace

int main() {
    benchmark(8);
    benchmark(32);
    benchmark(64);
}

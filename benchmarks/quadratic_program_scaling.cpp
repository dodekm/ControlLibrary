#include <control_library/quadratic_program.hpp>

#include <algorithm>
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
constexpr Eigen::Index cases_per_batch = 12;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void benchmark_dimension(Eigen::Index dimension) {
    Matrix hessian = 4.0 * Matrix::Identity(dimension, dimension);
    for (Eigen::Index i = 0; i + 1 < dimension; ++i) {
        hessian(i, i + 1) = -1.0;
        hessian(i + 1, i) = -1.0;
    }
    const Matrix constraints = Matrix::Identity(dimension, dimension);
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-8;
    options.relative_tolerance = 1e-8;
    options.max_iterations = 2000;
    PreparedQuadraticProgram solver(hessian, constraints, options);
    const Vector lower = Vector::Constant(dimension, -0.5);
    const Vector upper = Vector::Constant(dimension, 0.5);
    std::vector<Vector> objectives;
    std::vector<Vector> optima;
    std::vector<Vector> duals;
    for (Eigen::Index sample = 0; sample < cases_per_batch; ++sample) {
        Vector optimum(dimension), dual = Vector::Zero(dimension);
        for (Eigen::Index i = 0; i < dimension; ++i) {
            if ((i + sample) % 3 == 0) {
                optimum(i) = 0.5;
                dual(i) = 0.7 + 0.01 * static_cast<double>(i % 5);
            } else if ((i + sample) % 3 == 1) {
                optimum(i) = -0.5;
                dual(i) = -0.6 - 0.01 * static_cast<double>(i % 7);
            } else {
                optimum(i) = 0.1 * std::sin(0.13 * static_cast<double>((i + 1) * (sample + 1)));
            }
        }
        const Vector q = -hessian * optimum - dual;
        optima.push_back(std::move(optimum));
        duals.push_back(std::move(dual));
        objectives.push_back(q);
    }

    const auto validate_batch = [&] {
        double checksum = 0.0;
        double maximum_primal_error = 0.0;
        double maximum_dual_error = 0.0;
        std::size_t iteration_sum = 0;
        for (Eigen::Index sample = 0; sample < cases_per_batch; ++sample) {
            const auto result =
                solver.solve(objectives[static_cast<std::size_t>(sample)], lower, upper);
            if (result.status != NumericalStatus::success) {
                throw std::runtime_error("QP scaling benchmark failed to converge");
            }
            maximum_primal_error =
                std::max(maximum_primal_error,
                         (result.primal - optima[static_cast<std::size_t>(sample)]).stableNorm());
            maximum_dual_error = std::max(
                maximum_dual_error,
                (result.multipliers - duals[static_cast<std::size_t>(sample)]).stableNorm());
            iteration_sum += result.iterations;
            checksum += result.primal.sum() + result.multipliers.sum();
        }
        if (maximum_primal_error > 2e-6 || maximum_dual_error > 2e-5) {
            throw std::runtime_error(
                "QP scaling benchmark differs from its manufactured KKT solution");
        }
        return std::pair<double, std::size_t>(
            checksum, iteration_sum / static_cast<std::size_t>(cases_per_batch));
    };

    const auto expected = validate_batch();
    constexpr int repetitions = 9;
    std::vector<double> timings;
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate_batch();
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto diagnostics = validate_batch();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        if (std::abs(diagnostics.first - expected.first) > 1e-9 ||
            diagnostics.second != expected.second) {
            throw std::runtime_error("Repeated QP diagnostics changed");
        }
    }
    std::cout << "Prepared dense QP, n=m=" << dimension << ", 12 active-set cases per batch, "
              << "median of 9\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Average ADMM iterations per QP " << expected.second << ", checksum "
              << expected.first << '\n';
}

struct PlantedQp {
    Vector primal;
    Vector dual;
    Vector q;
    Vector lower;
    Vector upper;
};

void benchmark_dense_active(Eigen::Index n, Eigen::Index active_count) {
    const Eigen::Index m = n + n / 4;
    constexpr double pi = 3.14159265358979323846;
    Matrix bounds(m, n), weight(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        bounds(0, j) = 1.0 / std::sqrt(static_cast<double>(n));
        for (Eigen::Index i = 1; i < n; ++i)
            bounds(i, j) = std::sqrt(2.0 / n) * std::cos(pi * (j + 0.5) * i / n);
        for (Eigen::Index i = n; i < m; ++i)
            bounds(i, j) = 0.7 * std::sin(0.37 * static_cast<double>((i + 1) * (j + 2))) / std::sqrt(n);
        for (Eigen::Index i = 0; i < n; ++i)
            weight(i, j) = std::sin(0.11 * static_cast<double>((i + 1) * (j + 3))) / std::sqrt(n);
    }
    for (Eigen::Index i = 0; i < m; ++i)
        bounds.row(i) *= std::exp2(0.35 * static_cast<double>(i % 13 - 6));
    const Matrix hessian = 1.4 * Matrix::Identity(n, n) + 0.15 * weight.transpose() * weight;
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-8;
    options.relative_tolerance = 1e-8;
    options.max_iterations = 2000;
    const PreparedQuadraticProgram solver(hessian, bounds, options);

    constexpr Eigen::Index case_count = 5;
    std::vector<PlantedQp> problems;
    for (Eigen::Index sample = 0; sample < case_count; ++sample) {
        PlantedQp problem;
        problem.primal.resize(n);
        for (Eigen::Index i = 0; i < n; ++i)
            problem.primal(i) = 0.3 * std::cos(0.071 * static_cast<double>((i + 1) * (sample + 1)));
        const Vector row_value = bounds * problem.primal;
        problem.lower = row_value.array() - 0.65;
        problem.upper = row_value.array() + 0.65;
        problem.dual = Vector::Zero(m);
        for (Eigen::Index k = 0; k < active_count; ++k) {
            const Eigen::Index i = (k + 3 * sample) % n;
            const double dual = 0.38 + 0.017 * static_cast<double>((k + sample) % 7);
            if (k % 3 == 0) {
                problem.lower(i) = row_value(i);
                problem.dual(i) = -dual;
            } else if (k % 3 == 1) {
                problem.upper(i) = row_value(i);
                problem.dual(i) = dual;
            } else {
                problem.lower(i) = problem.upper(i) = row_value(i);
                problem.dual(i) = k % 2 == 0 ? dual : -dual;
            }
        }
        problem.q = -hessian * problem.primal - bounds.transpose() * problem.dual;
        problems.push_back(std::move(problem));
    }

    constexpr int repetitions = 7;
    std::vector<double> timings;
    double maximum_primal = 0.0, maximum_dual = 0.0, worst_kkt = 0.0;
    std::size_t iterations = 0;
    for (int repeat = -2; repeat < repetitions; ++repeat) {
        std::vector<QuadraticProgramResult> results;
        results.reserve(problems.size());
        const auto start = Clock::now();
        for (const auto& problem : problems)
            results.push_back(solver.solve(problem.q, problem.lower, problem.upper));
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::size_t iteration_sum = 0;
        for (std::size_t i = 0; i < problems.size(); ++i) {
            const auto& result = results[i];
            const auto& problem = problems[i];
            if (result.status != NumericalStatus::success)
                throw std::runtime_error("Dense active QP failed to converge");
            const auto error_x = (result.primal - problem.primal).stableNorm();
            const auto error_y = (result.multipliers - problem.dual).stableNorm();
            const Vector ax = bounds * result.primal;
            const double primal = (ax - ax.cwiseMax(problem.lower).cwiseMin(problem.upper))
                                      .lpNorm<Eigen::Infinity>();
            const double dual = (hessian * result.primal + problem.q + bounds.transpose() * result.multipliers)
                                    .lpNorm<Eigen::Infinity>();
            if (error_x > 2e-6 || error_y > 2e-6 || primal > 2e-7 || dual > 2e-7)
                throw std::runtime_error("Dense active QP differs from the planted KKT solution");
            maximum_primal = std::max(maximum_primal, error_x);
            maximum_dual = std::max(maximum_dual, error_y);
            worst_kkt = std::max({worst_kkt, primal, dual});
            iteration_sum += result.iterations;
        }
        if (repeat >= 0) {
            timings.push_back(elapsed);
            if (repeat > 0 && iteration_sum != iterations)
                throw std::runtime_error("Dense active QP iteration counts changed");
            iterations = iteration_sum;
        }
    }
    std::cout << "Dense active QP, variables/rows/active=" << n << '/' << m << '/' << active_count
              << ", five prepared solves per batch\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Iteration sum " << iterations << ", max primal/dual/KKT error " << std::scientific
              << maximum_primal << ' ' << maximum_dual << ' ' << worst_kkt << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) try {
    std::cout << std::fixed;
    if (argc > 1 && std::string(argv[1]) == "--dense-active") {
        benchmark_dense_active(16, 14);
        benchmark_dense_active(32, 28);
        benchmark_dense_active(64, 56);
        benchmark_dense_active(64, 64);
        benchmark_dense_active(128, 112);
        return 0;
    }
    benchmark_dimension(16);
    benchmark_dimension(32);
    benchmark_dimension(64);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

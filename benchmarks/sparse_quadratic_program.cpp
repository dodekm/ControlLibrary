#include <control_library/sparse_quadratic_program.hpp>

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Sparse = Eigen::SparseMatrix<double>;
using Clock = std::chrono::steady_clock;

struct Workload {
    Sparse hessian;
    Sparse constraints;
    Vector lower;
    Vector upper;
    std::vector<Vector> objectives;
    std::vector<Vector> optima;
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

Timing summarize(std::vector<double> samples) {
    const auto minimum = *std::min_element(samples.begin(), samples.end());
    const auto maximum = *std::max_element(samples.begin(), samples.end());
    return {median(std::move(samples)), minimum, maximum};
}

Workload make_workload(Eigen::Index n) {
    Workload workload;
    workload.hessian.resize(n, n);
    workload.hessian.reserve(Eigen::VectorXi::Constant(n, 3));
    workload.constraints.resize(n, n);
    workload.constraints.reserve(n);
    for (Eigen::Index column = 0; column < n; ++column) {
        if (column > 0) {
            workload.hessian.insert(column - 1, column) = -0.5;
        }
        workload.hessian.insert(column, column) = 3.0;
        workload.constraints.insert(column, column) = 1.0;
        if (column + 1 < n) {
            workload.hessian.insert(column + 1, column) = -0.5;
            workload.constraints.insert(column + 1, column) = -1.0;
        }
    }
    workload.hessian.makeCompressed();
    workload.constraints.makeCompressed();
    workload.lower = Vector::Constant(n, -0.5);
    workload.upper = Vector::Constant(n, 0.5);

    constexpr Eigen::Index cases_per_batch = 12;
    workload.objectives.reserve(static_cast<std::size_t>(cases_per_batch));
    workload.optima.reserve(static_cast<std::size_t>(cases_per_batch));
    for (Eigen::Index sample = 0; sample < cases_per_batch; ++sample) {
        Vector optimum(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            optimum[i] = 0.2 * std::sin(0.017 * static_cast<double>(i + 1) +
                                        0.13 * static_cast<double>(sample));
        }
        workload.objectives.push_back(-(workload.hessian * optimum).eval());
        workload.optima.push_back(std::move(optimum));
    }
    return workload;
}

Timing measure_setup(const Workload& workload, const QuadraticProgramOptions& options) {
    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int warmup = 0; warmup < 2; ++warmup) {
        const PreparedSparseQuadraticProgram solver(workload.hessian, workload.constraints, options);
        (void)solver;
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const PreparedSparseQuadraticProgram solver(workload.hessian, workload.constraints, options);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        (void)solver;
    }
    return summarize(std::move(timings));
}

struct SolveSummary {
    double checksum;
    double maximum_error;
    std::size_t average_iterations;
};

SolveSummary validate_solve_batch(const Workload& workload,
                                  const PreparedSparseQuadraticProgram& solver) {
    double checksum = 0.0;
    double maximum_error = 0.0;
    std::size_t iterations = 0;
    for (std::size_t sample = 0; sample < workload.objectives.size(); ++sample) {
        const auto result = solver.solve(workload.objectives[sample], workload.lower, workload.upper);
        if (result.status != NumericalStatus::success) {
            throw std::runtime_error("Sparse QP benchmark did not converge");
        }
        const double error = (result.primal - workload.optima[sample]).stableNorm();
        if (!std::isfinite(error) || error > 2e-6 || result.primal_residual > 2e-7 ||
            result.dual_residual > 2e-7) {
            throw std::runtime_error("Sparse QP benchmark failed its KKT reference checks");
        }
        maximum_error = std::max(maximum_error, error);
        iterations += result.iterations;
        checksum += result.primal.sum() + result.multipliers.sum();
    }
    return {checksum, maximum_error, iterations / workload.objectives.size()};
}

Timing measure_solves(const Workload& workload, const PreparedSparseQuadraticProgram& solver,
                      const SolveSummary& reference) {
    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate_solve_batch(workload, solver);
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const SolveSummary result = validate_solve_batch(workload, solver);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        if (std::abs(result.checksum - reference.checksum) >
                1e-9 * std::max(1.0, std::abs(reference.checksum)) ||
            result.average_iterations != reference.average_iterations ||
            result.maximum_error > 2e-6) {
            throw std::runtime_error("Repeated sparse QP benchmark results changed");
        }
    }
    return summarize(std::move(timings));
}

void benchmark_dimension(Eigen::Index n) {
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-8;
    options.relative_tolerance = 1e-8;
    options.max_iterations = 2000;
    const Workload workload = make_workload(n);
    const Timing setup = measure_setup(workload, options);
    const PreparedSparseQuadraticProgram solver(workload.hessian, workload.constraints, options);
    const SolveSummary expected = validate_solve_batch(workload, solver);
    const Timing solves = measure_solves(workload, solver, expected);

    std::cout << "Sparse prepared QP, n=m=" << n << ", nnz(P)=" << workload.hessian.nonZeros()
              << ", nnz(A)=" << workload.constraints.nonZeros()
              << ", 12 cold solves per batch, median of 9\n"
              << std::setprecision(10) << "Setup median " << setup.median_ms << " ms, range "
              << setup.minimum_ms << " to " << setup.maximum_ms << " ms\n"
              << "Repeated-solve batch median " << solves.median_ms << " ms, range "
              << solves.minimum_ms << " to " << solves.maximum_ms << " ms\n"
              << "Average ADMM iterations " << expected.average_iterations << ", maximum primal error "
              << expected.maximum_error << ", checksum " << expected.checksum << '\n';
}

struct ActiveQuery {
    Vector objective, lower, upper, primal, dual;
};

std::vector<ActiveQuery> make_active_workload(Eigen::Index n, Workload& workload) {
    workload.hessian.resize(n, n);
    const Eigen::Index rows = 3 * n / 4;
    workload.constraints.resize(rows, n);
    std::vector<Eigen::Triplet<double>> hessian, constraints;
    Vector diagonal = Vector::Constant(n, 2.0);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (const Eigen::Index offset : {Eigen::Index{1}, 3 + i % 7}) {
            if (i + offset >= n) {
                continue;
            }
            const double value = -0.07 * (1 + (i + offset) % 4);
            hessian.emplace_back(i, i + offset, value);
            hessian.emplace_back(i + offset, i, value);
            diagonal[i] += std::abs(value);
            diagonal[i + offset] += std::abs(value);
        }
        if (i < rows) {
            constraints.emplace_back(i, i, 1.0);
            constraints.emplace_back(i, (i + 1 + i % 5) % n, -0.19);
            constraints.emplace_back(i, (i + 11 + i % 8) % n, 0.13);
        }
    }
    for (Eigen::Index i = 0; i < n; ++i) {
        hessian.emplace_back(i, i, diagonal[i]);
    }
    workload.hessian.setFromTriplets(hessian.begin(), hessian.end());
    workload.constraints.setFromTriplets(constraints.begin(), constraints.end());

    constexpr double infinity = std::numeric_limits<double>::infinity();
    std::vector<ActiveQuery> queries;
    for (Eigen::Index sample = 0; sample < 8; ++sample) {
        ActiveQuery query;
        query.primal.resize(n);
        query.dual = Vector::Zero(rows);
        for (Eigen::Index i = 0; i < n; ++i) {
            query.primal[i] = 0.22 * std::sin(0.021 * (i + 1) + 0.07 * sample);
        }
        const Vector value = workload.constraints * query.primal;
        query.lower = value.array() - 0.18;
        query.upper = value.array() + 0.17;
        for (Eigen::Index i = 0; i < rows; ++i) {
            const Eigen::Index mode = (i + sample) % 9;
            const double magnitude = 0.13 + 0.02 * (i % 5);
            if (mode == 0) {
                query.lower[i] = query.upper[i] = value[i];
                query.dual[i] = i % 2 == 0 ? magnitude : -magnitude;
            } else if (mode < 3) {
                query.upper[i] = value[i];
                query.dual[i] = magnitude;
            } else if (mode < 5) {
                query.lower[i] = value[i];
                query.dual[i] = -magnitude;
            } else if (mode == 8) {
                query.lower[i] = -infinity;
                query.upper[i] = infinity;
            }
        }
        query.objective = -workload.hessian * query.primal -
                          workload.constraints.transpose() * query.dual;
        queries.push_back(std::move(query));
    }
    return queries;
}

void benchmark_active(Eigen::Index n, bool warm) {
    QuadraticProgramOptions options;
    options.rho = 0.2;
    options.absolute_tolerance = options.relative_tolerance = 1e-8;
    Workload workload;
    const auto queries = make_active_workload(n, workload);
    const Timing setup = measure_setup(workload, options);
    const PreparedSparseQuadraticProgram solver(workload.hessian, workload.constraints, options);
    std::vector<double> timings;
    std::size_t iteration_sum = 0;
    double worst_error = 0.0;
    for (int repeat = -2; repeat < 7; ++repeat) {
        std::vector<QuadraticProgramResult> results;
        results.reserve(queries.size());
        const auto start = Clock::now();
        for (const auto& query : queries) {
            if (warm && !results.empty()) {
                results.push_back(solver.solve(query.objective, query.lower, query.upper,
                                               results.back().primal, results.back().multipliers));
            } else {
                results.push_back(solver.solve(query.objective, query.lower, query.upper));
            }
        }
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::size_t iterations = 0;
        for (std::size_t j = 0; j < results.size(); ++j) {
            const auto& result = results[j];
            const auto& query = queries[j];
            const double error = std::max((result.primal - query.primal).lpNorm<Eigen::Infinity>(),
                                          (result.multipliers - query.dual).lpNorm<Eigen::Infinity>());
            if (result.status != NumericalStatus::success || !(error < 2e-7) ||
                !(result.primal_residual < 3e-8 && result.dual_residual < 3e-8)) {
                throw std::runtime_error("Active sparse QP missed its planted KKT reference");
            }
            iterations += result.iterations;
            worst_error = std::max(worst_error, error);
        }
        if (repeat == 0) {
            iteration_sum = iterations;
        }
        if (repeat >= 0) {
            if (iterations != iteration_sum) {
                throw std::runtime_error("Active sparse QP work count changed across repeats");
            }
            timings.push_back(elapsed);
        }
    }
    std::cout << "Active sparse QP, n=" << n << ", m=" << workload.constraints.rows()
              << ", " << (warm ? "warm" : "cold") << " starts, eight solves per batch\n"
              << std::setprecision(10) << "Setup median " << setup.median_ms
              << " ms; solve batch median " << median(timings) << " ms\n"
              << "Batch ADMM iterations " << iteration_sum
              << ", maximum primal or dual error " << std::scientific << worst_error << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc > 1) {
        const std::string mode(argv[1]);
        if (mode == "--active-warm" || mode == "--active-cold") {
            for (const auto dimension : {256, 1024, 4096}) {
                benchmark_active(dimension, mode == "--active-warm");
            }
            return 0;
        }
        benchmark_dimension(static_cast<Eigen::Index>(std::stoll(argv[1])));
        return 0;
    }
    benchmark_dimension(256);
    benchmark_dimension(1024);
    benchmark_dimension(4096);
    benchmark_dimension(16384);
}

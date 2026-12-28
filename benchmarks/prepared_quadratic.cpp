#include <control_library/optimization.hpp>
#include <control_library/quadratic_program.hpp>

#include <Eigen/Cholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {
using Clock = std::chrono::steady_clock;
constexpr int repetitions = 200;
constexpr double check_tolerance = 1e-6;

struct Measurement {
    double milliseconds;
    double checksum;
};

template <typename Solve> Measurement measure(const std::vector<Vector>& terms, Solve solve) {
    double checksum = 0;
    const auto start = Clock::now();
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        for (const auto& term : terms) {
            const auto result = solve(term);
            if (result.status != NumericalStatus::success) {
                throw std::runtime_error("Benchmark solve failed");
            }
            checksum += result.objective;
        }
    }
    return {std::chrono::duration<double, std::milli>(Clock::now() - start).count(), checksum};
}

double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    return times.at(times.size() / 2);
}

// Recover the exact stationary point for the candidate's active set by solving
// the free-variable equations independently, then certify it with signed KKT
// conditions. Strict convexity makes a certified point the unique minimizer.
void verify(const BoxQuadraticProblem& problem, const BoxQuadraticResult& result) {
    if (result.status != NumericalStatus::success || !result.solution.allFinite()) {
        throw std::runtime_error("Benchmark verification: solve failed");
    }
    const Eigen::Index n = problem.g.size();
    Vector reference = result.solution;
    std::vector<Eigen::Index> free;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (std::abs(reference(i) - problem.lower(i)) <= check_tolerance) {
            reference(i) = problem.lower(i);
        } else if (std::abs(reference(i) - problem.upper(i)) <= check_tolerance) {
            reference(i) = problem.upper(i);
        } else {
            free.push_back(i);
            reference(i) = 0;
        }
    }
    if (!free.empty()) {
        Matrix reduced(free.size(), free.size());
        Vector rhs(free.size());
        const Vector fixed_gradient = problem.H * reference + problem.g;
        for (std::size_t i = 0; i < free.size(); ++i) {
            rhs(static_cast<Eigen::Index>(i)) = -fixed_gradient(free[i]);
            for (std::size_t j = 0; j < free.size(); ++j) {
                reduced(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                    problem.H(free[i], free[j]);
            }
        }
        Eigen::LDLT<Matrix> factor(reduced);
        if (factor.info() != Eigen::Success) {
            throw std::runtime_error("Benchmark verification: reference factorization failed");
        }
        const Vector solution = factor.solve(rhs);
        if (factor.info() != Eigen::Success || !solution.allFinite()) {
            throw std::runtime_error("Benchmark verification: reference solve failed");
        }
        for (std::size_t i = 0; i < free.size(); ++i) {
            reference(free[i]) = solution(static_cast<Eigen::Index>(i));
        }
    }
    const Vector gradient = problem.H * reference + problem.g;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (reference(i) < problem.lower(i) - check_tolerance ||
            reference(i) > problem.upper(i) + check_tolerance ||
            (reference(i) == problem.lower(i) && gradient(i) < -check_tolerance) ||
            (reference(i) == problem.upper(i) && gradient(i) > check_tolerance) ||
            (reference(i) != problem.lower(i) && reference(i) != problem.upper(i) &&
             std::abs(gradient(i)) > check_tolerance)) {
            throw std::runtime_error("Benchmark verification: reference KKT failed");
        }
    }
    if ((reference - result.solution).lpNorm<Eigen::Infinity>() > check_tolerance) {
        throw std::runtime_error("Benchmark verification: primal mismatch");
    }
    // Check signed stationarity at the returned point as well as the reference.
    const Vector candidate_gradient = problem.H * result.solution + problem.g;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double x = result.solution(i);
        const double g = candidate_gradient(i);
        if (x < problem.lower(i) - check_tolerance || x > problem.upper(i) + check_tolerance ||
            (x <= problem.lower(i) + check_tolerance && g < -check_tolerance) ||
            (x >= problem.upper(i) - check_tolerance && g > check_tolerance) ||
            (x > problem.lower(i) + check_tolerance && x < problem.upper(i) - check_tolerance &&
             std::abs(g) > check_tolerance)) {
            throw std::runtime_error("Benchmark verification: candidate KKT failed");
        }
    }
}

void run_case(Eigen::Index dimensions, bool asymmetric) {
    BoxQuadraticProblem problem{4 * Matrix::Identity(dimensions, dimensions), {},
                                Vector::Constant(dimensions, asymmetric ? -0.3 : -0.5),
                                Vector::Constant(dimensions, asymmetric ? 0.7 : 0.5)};
    problem.H.diagonal(1).setConstant(-1);
    problem.H.diagonal(-1).setConstant(-1);
    if (asymmetric) {
        problem.H.diagonal(2).setConstant(0.25);
        problem.H.diagonal(-2).setConstant(0.25);
    }
    std::vector<Vector> terms;
    for (int sample = 0; sample < 16; ++sample) {
        Vector term(dimensions);
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            term(i) = 2 * std::sin(0.37 * static_cast<double>(i) + 0.09 * sample);
        }
        terms.push_back(term);
    }

    // Keep objects alive until after timing so construction cannot be elided.
    std::vector<std::unique_ptr<BoxQuadraticSolver>> setups;
    const auto setup_start = Clock::now();
    for (int i = 0; i < 20; ++i) {
        setups.emplace_back(new BoxQuadraticSolver(problem.H, problem.lower, problem.upper));
    }
    const double setup_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - setup_start).count() / 20;
    const BoxQuadraticSolver& prepared = *setups.front();
    const auto reuse = [&](const Vector& term) { return prepared.solve(term); };
    const auto rebuild = [&](const Vector& term) {
        problem.g = term;
        return solve_box_quadratic(problem);
    };
    // Every distinct solve on both paths is checked outside the timed regions.
    for (const auto& term : terms) {
        problem.g = term;
        verify(problem, reuse(term));
        verify(problem, rebuild(term));
    }
    std::vector<double> reuse_times;
    std::vector<double> rebuild_times;
    for (int round = 0; round < 5; ++round) {
        const auto first = round % 2 == 0 ? measure(terms, rebuild) : measure(terms, reuse);
        const auto second = round % 2 == 0 ? measure(terms, reuse) : measure(terms, rebuild);
        if (std::abs(first.checksum - second.checksum) > 1e-10) {
            throw std::runtime_error("Benchmark paths returned different objectives");
        }
        rebuild_times.push_back(round % 2 == 0 ? first.milliseconds : second.milliseconds);
        reuse_times.push_back(round % 2 == 0 ? second.milliseconds : first.milliseconds);
    }
    const double prepared_ms = median(reuse_times);
    const double rebuilt_ms = median(rebuild_times);
    std::cout << "n=" << dimensions << (asymmetric ? " asymmetric coupled" : " original")
              << ": setup mean " << setup_ms << " ms; 3,200 solves, median of 5: rebuild "
              << rebuilt_ms << " ms, reuse " << prepared_ms << " ms, ratio "
              << rebuilt_ms / prepared_ms << '\n';
}
struct DenseSample {
    Vector q, lower, upper, primal, dual;
};

void verify_dense(const Matrix& P, const Matrix& A, const DenseSample& sample,
                  const QuadraticProgramResult& result) {
    constexpr double tolerance = 2e-6;
    if (result.status != NumericalStatus::success || !result.primal.allFinite() ||
        !result.multipliers.allFinite()) {
        throw std::runtime_error("Dense benchmark: solve failed");
    }
    const Vector ax = A * result.primal;
    const Vector stationarity = P * result.primal + sample.q + A.transpose() * result.multipliers;
    if ((result.primal - sample.primal).lpNorm<Eigen::Infinity>() > tolerance ||
        (result.multipliers - sample.dual).lpNorm<Eigen::Infinity>() > tolerance ||
        stationarity.lpNorm<Eigen::Infinity>() > tolerance) {
        throw std::runtime_error("Dense benchmark: reference or stationarity mismatch");
    }
    for (Eigen::Index i = 0; i < ax.size(); ++i) {
        const double y = result.multipliers(i);
        if (ax(i) < sample.lower(i) - tolerance || ax(i) > sample.upper(i) + tolerance ||
            (y > tolerance && std::abs(ax(i) - sample.upper(i)) > tolerance) ||
            (y < -tolerance && std::abs(ax(i) - sample.lower(i)) > tolerance)) {
            throw std::runtime_error("Dense benchmark: primal or signed KKT mismatch");
        }
    }
}

void run_dense(Eigen::Index n) {
    const Eigen::Index m = 2 * n;
    Matrix P = 2 * Matrix::Identity(n, n);
    Matrix A(m, n);
    for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            A(i, j) = (std::sin(0.13 * (i + 1) * (j + 1)) +
                       0.4 * std::cos(0.071 * (i + 2) * (j + 1))) / std::sqrt(double(n));
        }
    }
    std::vector<DenseSample> samples;
    for (int k = 0; k < 4; ++k) {
        DenseSample sample;
        sample.primal.resize(n);
        for (Eigen::Index j = 0; j < n; ++j) {
            sample.primal(j) = 0.2 * std::sin(0.23 * (j + 1) + 0.4 * k);
        }
        sample.dual = Vector::Zero(m);
        const Vector ax = A * sample.primal;
        sample.lower = ax.array() - 0.8;
        sample.upper = ax.array() + 0.8;
        if (k != 0) {
            const Eigen::Index lower_row = (2 * k) % m;
            const Eigen::Index upper_row = (2 * k + 1) % m;
            sample.dual(lower_row) = -0.15;
            sample.dual(upper_row) = 0.2;
            sample.lower(lower_row) = ax(lower_row);
            sample.upper(upper_row) = ax(upper_row);
        }
        sample.q = -P * sample.primal - A.transpose() * sample.dual;
        samples.push_back(sample);
    }
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-7;
    options.relative_tolerance = 1e-7;
    options.max_iterations = 10000;
    const PreparedQuadraticProgram solver(P, A, options);
    constexpr int setups_per_batch = 8;
    std::vector<double> setup_times;
    for (int round = 0; round < 7; ++round) {
        std::vector<PreparedQuadraticProgram> prepared;
        prepared.reserve(setups_per_batch);
        const auto start = Clock::now();
        for (int i = 0; i < setups_per_batch; ++i) {
            prepared.emplace_back(P, A, options);
        }
        setup_times.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
            setups_per_batch);
        const auto& sample = samples.front();
        verify_dense(P, A, sample,
                     prepared.back().solve(sample.q, sample.lower, sample.upper));
    }
    std::size_t iteration_sum = 0;
    for (const auto& sample : samples) {
        const auto result = solver.solve(sample.q, sample.lower, sample.upper);
        verify_dense(P, A, sample, result);
        iteration_sum += result.iterations;
    }
    std::vector<double> times;
    double checksum = 0;
    constexpr int batch_repetitions = 5;
    for (int round = 0; round < 7; ++round) {
        const auto start = Clock::now();
        for (int repeat = 0; repeat < batch_repetitions; ++repeat) {
            for (const auto& sample : samples) {
                const auto result = solver.solve(sample.q, sample.lower, sample.upper);
                if (result.status != NumericalStatus::success) {
                    throw std::runtime_error("Dense benchmark: timed solve failed");
                }
                checksum += result.primal.sum();
            }
        }
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    const auto& sample = samples.front();
    const auto warm = solver.solve(sample.q, sample.lower, sample.upper, sample.primal);
    verify_dense(P, A, sample, warm);
    if (warm.iterations != 0) {
        throw std::runtime_error("Dense benchmark: exact warm start required an iteration");
    }
    constexpr int warm_solves_per_batch = 200;
    std::vector<double> warm_times;
    for (int round = 0; round < 7; ++round) {
        const auto start = Clock::now();
        for (int i = 0; i < warm_solves_per_batch; ++i) {
            const auto checked = solver.solve(sample.q, sample.lower, sample.upper, sample.primal);
            if (checked.status != NumericalStatus::success || checked.iterations != 0) {
                throw std::runtime_error("Dense benchmark: timed warm solve failed");
            }
            checksum += checked.primal.sum();
        }
        warm_times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    std::cout << "dense,n=" << n << ",m=" << m << ",setup_median_ms=" << median(setup_times)
              << ",solves_per_batch=" << batch_repetitions * samples.size()
              << ",reuse_median_ms=" << median(times)
              << ",warm_solves_per_batch=" << warm_solves_per_batch
              << ",warm_median_ms=" << median(warm_times) << ",verification_iterations="
              << iteration_sum << ",checksum=" << checksum << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--dense") {
        std::cout << std::fixed << std::setprecision(6);
        for (Eigen::Index n : {8, 32, 64, 128}) {
            run_dense(n);
        }
        return 0;
    }
    if (argc != 1) {
        throw std::invalid_argument("Usage: benchmark_prepared_quadratic [--dense]");
    }
    std::cout << std::fixed << std::setprecision(4);
    for (Eigen::Index n : {8, 32, 64}) {
        run_case(n, false);
        run_case(n, true);
    }
}

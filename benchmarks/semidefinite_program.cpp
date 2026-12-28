#include <control_library/semidefinite_program.hpp>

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
constexpr double pi = 3.14159265358979323846;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Workload {
    SemidefiniteProgram problem;
    Vector initial;
    Matrix transform;
    Vector objective_coordinates;
};

Matrix orthogonal_dct(Eigen::Index dimension) {
    Matrix transform(dimension, dimension);
    const double normalization = std::sqrt(2.0 / static_cast<double>(dimension));
    for (Eigen::Index row = 0; row < dimension; ++row) {
        transform(row, 0) = 1.0 / std::sqrt(static_cast<double>(dimension));
        for (Eigen::Index column = 1; column < dimension; ++column) {
            transform(row, column) =
                normalization * std::cos(pi * (static_cast<double>(row) + 0.5) *
                                         static_cast<double>(column) /
                                         static_cast<double>(dimension));
        }
    }
    return transform;
}

Workload make_workload(Eigen::Index variables, bool dense_lmi) {
    Workload workload;
    workload.transform = orthogonal_dct(variables);
    workload.objective_coordinates = Vector::LinSpaced(variables, 0.5, 1.5);
    workload.problem.objective = workload.transform.transpose() * workload.objective_coordinates;
    workload.initial = Vector::Zero(variables);

    if (dense_lmi) {
        SemidefiniteBlock block;
        block.constant = Matrix::Identity(variables, variables);
        block.coefficients.reserve(static_cast<std::size_t>(variables));
        for (Eigen::Index variable = 0; variable < variables; ++variable) {
            const Matrix diagonal = workload.transform.col(variable).asDiagonal();
            block.coefficients.push_back(workload.transform * diagonal *
                                         workload.transform.transpose());
        }
        workload.problem.blocks.push_back(std::move(block));
    } else {
        workload.problem.blocks.reserve(static_cast<std::size_t>(variables));
        for (Eigen::Index row = 0; row < variables; ++row) {
            SemidefiniteBlock block;
            block.constant = Matrix::Ones(1, 1);
            block.coefficients.reserve(static_cast<std::size_t>(variables));
            for (Eigen::Index variable = 0; variable < variables; ++variable) {
                block.coefficients.push_back(
                    Matrix::Constant(1, 1, workload.transform(row, variable)));
            }
            workload.problem.blocks.push_back(std::move(block));
        }
    }
    return workload;
}

void benchmark(Eigen::Index variables, bool dense_lmi) {
    const auto workload = make_workload(variables, dense_lmi);
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    options.newton_decrement_tolerance = 1e-10;

    const auto solve = [&] {
        return solve_semidefinite_program(workload.problem, workload.initial, options);
    };
    const auto validate = [&](const SemidefiniteProgramResult& result) {
        if (!result.complete() || result.solution.size() != variables ||
            !result.solution.allFinite() || !(result.minimum_eigenvalue > 0.0) ||
            result.barrier_gap_bound > options.duality_gap_tolerance) {
            std::cerr << "SDP status=" << static_cast<int>(result.status)
                      << ", minimum eigenvalue=" << result.minimum_eigenvalue
                      << ", gap bound=" << result.barrier_gap_bound
                      << ", message=" << result.message << '\n';
            throw std::runtime_error("Semidefinite benchmark missed feasibility or convergence");
        }
        const double barrier_parameter = static_cast<double>(variables) / result.barrier_gap_bound;
        Vector central_coordinates(variables);
        for (Eigen::Index i = 0; i < variables; ++i) {
            const double coefficient = workload.objective_coordinates(i);
            central_coordinates(i) = 1.0 / (barrier_parameter * coefficient) - 1.0;
        }
        const Vector expected = workload.transform.transpose() * central_coordinates;
        const double solution_error =
            (result.solution - expected).stableNorm() / std::max(1.0, expected.stableNorm());
        const double expected_objective = workload.objective_coordinates.dot(central_coordinates);
        const double objective_error =
            std::abs(result.objective - expected_objective) /
            std::max(1.0, std::abs(expected_objective));
        if (solution_error > 2e-7 || objective_error > 2e-7) {
            throw std::runtime_error("Semidefinite benchmark missed its central-path reference");
        }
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
            throw std::runtime_error("Semidefinite iteration count changed across repeats");
        }
    }
    std::cout << (dense_lmi ? "Dense matrix LMI" : "Scalar LMI blocks")
              << " with variables=" << variables << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Newton iterations " << iterations << ", central-path solution error < 2e-7, "
              << "objective error < 2e-7\n";
}

SemidefiniteBlock coupled_block(Eigen::Index variables, Eigen::Index part, double mix) {
    const Eigen::Index size = 2 * part;
    const Matrix basis = orthogonal_dct(part);
    Matrix congruence = orthogonal_dct(size);
    congruence.diagonal().array() += mix;
    const auto dense_symmetric = [&](const Matrix& value) -> Matrix {
        const Matrix transformed = congruence.transpose() * value * congruence;
        return transformed.selfadjointView<Eigen::Lower>();
    };
    Matrix diagonal = Matrix::Zero(size, size);
    diagonal.bottomRightCorner(part, part).setIdentity();
    SemidefiniteBlock block;
    block.constant = dense_symmetric(diagonal);
    diagonal.diagonal().reverseInPlace();
    block.coefficients.push_back(dense_symmetric(diagonal));
    for (Eigen::Index j = 0; j < variables - 1; ++j) {
        Matrix direction = Matrix::Zero(size, size);
        direction.topRightCorner(part, part).noalias() =
            basis.col(j / part) * basis.col(j % part).transpose();
        direction.bottomLeftCorner(part, part) = direction.topRightCorner(part, part).transpose();
        block.coefficients.push_back(dense_symmetric(direction));
    }
    return block;
}

void benchmark_coupled(Eigen::Index variables, Eigen::Index part) {
    SemidefiniteProgram problem;
    problem.objective = Vector::Unit(variables, 0);
    problem.blocks = {coupled_block(variables, part, 0.23),
                      coupled_block(variables, part + 1, -0.17)};
    const auto& a = problem.blocks.front().coefficients;
    if ((a[1] * a[2] - a[2] * a[1]).norm() <= 0.1) {
        throw std::runtime_error("Coupled SDP fixture must use noncommuting directions");
    }
    Vector initial = 0.025 * Vector::LinSpaced(variables, -1.0, 1.0);
    initial(0) = 0.85;
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 5e-6;
    options.newton_decrement_tolerance = 1e-9;
    std::vector<double> timings;
    int iterations = 0;
    double worst_error = 0.0;
    for (int repeat = -2; repeat < 7; ++repeat) {
        const auto start = Clock::now();
        const auto result = solve_semidefinite_program(problem, initial, options);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        // The determinant is largest at X=0 for a given top diagonal x.
        // Each untransformed block then contributes part * log(x).
        const double central_solution = 0.5 * result.barrier_gap_bound;
        const double error = std::max(std::abs(result.solution(0) - central_solution),
                                      result.solution.tail(variables - 1).stableNorm());
        if (!result.complete() || !(result.minimum_eigenvalue > 0.0) ||
            !(result.barrier_gap_bound <= options.duality_gap_tolerance) ||
            !(error < 2e-7) || !(std::abs(result.objective - central_solution) < 2e-8)) {
            std::cerr << "Coupled SDP n=" << variables << ", status=" << static_cast<int>(result.status)
                      << ", gap=" << result.barrier_gap_bound << ", margin=" << result.minimum_eigenvalue
                      << ", error=" << error << ", " << result.message << '\n';
            throw std::runtime_error("Coupled SDP benchmark missed its central-path reference");
        }
        if (repeat == 0) {
            iterations = result.iterations;
        }
        if (repeat >= 0) {
            if (iterations != result.iterations) {
                throw std::runtime_error("Coupled SDP iteration count changed across repeats");
            }
            timings.push_back(elapsed);
            worst_error = std::max(worst_error, error);
        }
    }
    std::cout << "Coupled matrix LMIs, variables=" << variables << ", sides="
              << 2 * part << '/' << 2 * (part + 1) << ", median of 7 solves\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Newton iterations " << iterations << ", maximum central-path error "
              << std::scientific << worst_error << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--coupled") {
        benchmark_coupled(8, 4);
        benchmark_coupled(16, 6);
        benchmark_coupled(32, 8);
        return 0;
    }
    if (argc != 1) {
        throw std::invalid_argument("Expected no arguments or --coupled");
    }
    benchmark(4, true);
    benchmark(8, true);
    benchmark(16, true);
    benchmark(8, false);
    benchmark(16, false);
    benchmark(32, false);
    benchmark(64, false);
}

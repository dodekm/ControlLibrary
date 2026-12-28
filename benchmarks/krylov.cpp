#include <control_library/krylov.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    std::shared_ptr<Vector> diagonal_scale;
    Vector right_hand_side;
    Vector reference_solution;
    ConjugateGradientOptions options;
    KrylovOperator apply;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Workload make_workload(Eigen::Index n) {
    Workload workload;
    workload.diagonal_scale = std::make_shared<Vector>(n);
    workload.right_hand_side.resize(n);
    workload.reference_solution.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double scale = 1.0 + static_cast<double>(i % 16);
        (*workload.diagonal_scale)[i] = scale;
        workload.reference_solution[i] = 1.0 / scale;
        const bool has_left = i > 0;
        const bool has_right = i + 1 < n;
        workload.right_hand_side[i] =
            (4.0 - static_cast<double>(has_left) - static_cast<double>(has_right)) * scale;
    }
    const auto diagonal = workload.diagonal_scale;
    workload.apply = [diagonal, n](const Vector& input, Vector& output) {
        output.array() = 4.0 * diagonal->array().square() * input.array();
        for (Eigen::Index i = 1; i < n; ++i) {
            const double weight = (*diagonal)[i - 1] * (*diagonal)[i];
            output[i - 1] -= weight * input[i];
            output[i] -= weight * input[i - 1];
        }
    };
    workload.options.maximum_iterations = 100;
    workload.options.relative_tolerance = 1e-10;
    workload.options.inverse_preconditioner = [diagonal](const Vector& input, Vector& output) {
        output.array() = input.array() / (4.0 * diagonal->array().square());
    };
    return workload;
}

void validate(const Workload& workload, const ConjugateGradientResult& result) {
    if (!result.complete() || result.solution.size() != workload.reference_solution.size() ||
        !result.solution.allFinite())
        throw std::runtime_error("PCG benchmark did not return a finite converged solution");
    const double solution_error = (result.solution - workload.reference_solution).stableNorm();
    Vector image(workload.right_hand_side.size());
    workload.apply(result.solution, image);
    const double true_residual = (workload.right_hand_side - image).stableNorm();
    const double tolerance = workload.options.relative_tolerance *
                             workload.right_hand_side.stableNorm();
    const double residual_comparison_tolerance =
        1e-12 * std::max({true_residual, result.residual_norm, tolerance});
    if (solution_error > 2e-8 * workload.reference_solution.stableNorm() ||
        true_residual > tolerance ||
        std::abs(result.residual_norm - true_residual) > residual_comparison_tolerance ||
        result.operator_applications != result.iterations + 2 ||
        result.preconditioner_applications != result.iterations || result.residual_restarts != 0) {
        std::cerr << "PCG n=" << workload.right_hand_side.size()
                  << ", solution error=" << solution_error << ", true residual=" << true_residual
                  << ", reported residual=" << result.residual_norm << ", tolerance=" << tolerance
                  << ", residual difference=" << std::abs(result.residual_norm - true_residual)
                  << ", comparison tolerance=" << residual_comparison_tolerance
                  << ", iterations=" << result.iterations
                  << ", operator/preconditioner applications=" << result.operator_applications << '/'
                  << result.preconditioner_applications << ", restarts=" << result.residual_restarts
                  << '\n';
        throw std::runtime_error("PCG benchmark missed its solution, residual, or work reference");
    }
}

void run(Eigen::Index n) {
    const Workload workload = make_workload(n);
    const auto solve = [&] {
        return conjugate_gradient(workload.apply, workload.right_hand_side, workload.options);
    };
    for (int warmup = 0; warmup < 2; ++warmup)
        validate(workload, solve());

    constexpr int batches = 9;
    constexpr int solves_per_batch = 5;
    std::vector<double> times;
    times.reserve(batches);
    double checksum = 0.0;
    Eigen::Index iterations = 0;
    Eigen::Index operator_applications = 0;
    Eigen::Index preconditioner_applications = 0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<ConjugateGradientResult> results;
        results.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int repetition = 0; repetition < solves_per_batch; ++repetition)
            results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        static_cast<double>(solves_per_batch));
        for (const auto& result : results) {
            validate(workload, result);
            iterations += result.iterations;
            operator_applications += result.operator_applications;
            preconditioner_applications += result.preconditioner_applications;
            checksum += result.solution.sum() + result.residual_norm;
        }
    }
    std::cout << "Matrix-free Jacobi PCG, dimension=" << n << ", median of " << batches
              << " batches x " << solves_per_batch << " solves\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per solve, range "
              << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms; mean iterations "
              << static_cast<double>(iterations) / (batches * solves_per_batch)
              << ", mean operator/preconditioner applications "
              << static_cast<double>(operator_applications) / (batches * solves_per_batch) << '/'
              << static_cast<double>(preconditioner_applications) / (batches * solves_per_batch)
              << ", checksum " << checksum << '\n';
}

struct Edge {
    Eigen::Index i, j;
    double weight;
};

void run_irregular(Eigen::Index n, bool jacobi) {
    Vector diagonal(n), exact(n), rhs(n), diagonal_preconditioner(n);
    std::vector<Edge> edges;
    edges.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i) {
        diagonal(i) = 1.0 + 3.0 * (i % 19) / 18.0;
        exact(i) = std::sin(0.017 * i) + 0.3 * std::cos(0.071 * i);
        const Eigen::Index j = (i + 1 + ((17 * i + 3) % 31)) % n;
        edges.push_back({i, j, 0.1 + 0.01 * (i % 11)});
    }
    // Independent edge accumulation for b and the Jacobi diagonal. Duplicate
    // edges remain distinct in both the definition and the operator.
    rhs = diagonal.array() * exact.array();
    diagonal_preconditioner = diagonal;
    for (const auto& edge : edges) {
        const double difference = exact(edge.i) - exact(edge.j);
        rhs(edge.i) += edge.weight * difference;
        rhs(edge.j) -= edge.weight * difference;
        diagonal_preconditioner(edge.i) += edge.weight;
        diagonal_preconditioner(edge.j) += edge.weight;
    }
    std::uint64_t operator_calls = 0, preconditioner_calls = 0;
    const KrylovOperator apply = [&](const Vector& input, Vector& output) {
        ++operator_calls;
        output.array() = diagonal.array() * input.array();
        for (const auto& edge : edges) {
            const double flow = edge.weight * (input(edge.i) - input(edge.j));
            output(edge.i) += flow;
            output(edge.j) -= flow;
        }
    };
    ConjugateGradientOptions options;
    options.maximum_iterations = 100;
    options.relative_tolerance = 1e-10;
    if (jacobi) {
        options.inverse_preconditioner = [&](const Vector& input, Vector& output) {
            ++preconditioner_calls;
            output.array() = input.array() / diagonal_preconditioner.array();
        };
    }
    const auto validate = [&](const ConjugateGradientResult& result) {
        if (!result.complete() || result.breakdown != ConjugateGradientBreakdown::none ||
            result.solution.size() != n || !result.solution.allFinite())
            throw std::runtime_error("Irregular PCG failed or returned invalid solution");
        Vector residual = rhs - (diagonal.array() * result.solution.array()).matrix();
        for (const auto& edge : edges) {
            const double flow = edge.weight * (result.solution(edge.i) - result.solution(edge.j));
            residual(edge.i) -= flow;
            residual(edge.j) += flow;
        }
        const double true_residual = residual.stableNorm();
        const double threshold = options.relative_tolerance * rhs.stableNorm();
        if (true_residual > threshold ||
            std::abs(true_residual - result.residual_norm) > 1e-10 * std::max(1.0, threshold) ||
            (result.solution - exact).stableNorm() > 1e-8 * std::max(1.0, exact.stableNorm()))
            throw std::runtime_error("Irregular PCG failed independent residual or solution check");
        return true_residual;
    };
    const auto solve = [&] { return conjugate_gradient(apply, rhs, options); };
    for (int i = 0; i < 2; ++i) validate(solve());
    std::vector<double> timings;
    Eigen::Index iterations = -1, applications = -1, preconditions = -1, restarts = -1;
    double residual = 0.0, checksum = 0.0;
    for (int batch = 0; batch < 7; ++batch) {
        const auto old_operator = operator_calls, old_preconditioner = preconditioner_calls;
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        residual = validate(result);
        if (operator_calls - old_operator != static_cast<std::uint64_t>(result.operator_applications) ||
            preconditioner_calls - old_preconditioner != static_cast<std::uint64_t>(result.preconditioner_applications))
            throw std::runtime_error("Irregular PCG callback counts disagree");
        if (batch == 0) {
            iterations = result.iterations; applications = result.operator_applications;
            preconditions = result.preconditioner_applications; restarts = result.residual_restarts;
        } else if (iterations != result.iterations || applications != result.operator_applications ||
                   preconditions != result.preconditioner_applications || restarts != result.residual_restarts)
            throw std::runtime_error("Irregular PCG work counts changed");
        checksum += result.solution.sum();
    }
    std::cout << "Irregular graph PCG, n=" << n << ", preconditioner=" << (jacobi ? "Jacobi" : "none")
              << ", median ms=" << median(timings) << ", range="
              << *std::min_element(timings.begin(), timings.end()) << ".."
              << *std::max_element(timings.begin(), timings.end()) << ", iterations=" << iterations
              << ", operator=" << applications << ", preconditioner calls=" << preconditions
              << ", restarts=" << restarts << ", true residual=" << residual
              << ", checksum=" << checksum << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc == 2 && std::string(argv[1]) == "--irregular") {
            std::cout << std::scientific << std::setprecision(10);
            for (Eigen::Index n : {Eigen::Index{1024}, Eigen::Index{8192}, Eigen::Index{32768}}) {
                run_irregular(n, false);
                run_irregular(n, true);
            }
            return 0;
        }
        if (argc != 1) throw std::invalid_argument("Expected no arguments or --irregular");
        run(1024);
        run(8192);
        run(32768);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

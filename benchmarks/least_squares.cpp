#include <control_library/optimization.hpp>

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

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values.at(values.size() / 2);
}

void linear_case(Eigen::Index rows, Eigen::Index cols, bool deficient, bool weighted) {
    const Eigen::Index order = std::max(rows, cols);
    const double pi = std::acos(-1.0);
    Matrix design(rows, cols);
    for (Eigen::Index i = 0; i < rows; ++i)
        for (Eigen::Index j = 0; j < cols; ++j)
            design(i, j) = std::sqrt((j == 0 ? 1.0 : 2.0) / static_cast<double>(order)) *
                std::cos(pi * (static_cast<double>(i) + 0.5) * static_cast<double>(j) /
                         static_cast<double>(order));
    if (deficient) design.col(cols - 1).setZero();
    Vector expected(cols);
    for (Eigen::Index j = 0; j < cols; ++j)
        expected(j) = 0.3 * std::sin(0.17 * static_cast<double>(j + 1));
    if (rows < cols) {
        Vector seed(rows);
        for (Eigen::Index i = 0; i < rows; ++i) seed(i) = 0.1 * std::cos(0.21 * (i + 1));
        expected = design.transpose() * seed;
    }
    if (deficient) expected(cols - 1) = 0.0;
    const Vector observations = design * expected;
    Vector weights(rows);
    for (Eigen::Index i = 0; i < rows; ++i) weights(i) = 0.5 + 0.1 * (i % 9);
    auto solve = [&]() {
        return weighted ? solve_weighted_least_squares(design, observations, weights) :
                          solve_least_squares(design, observations);
    };
    const auto reference = solve();
    const Eigen::Index rank = std::min(rows, cols) - (deficient ? 1 : 0);
    const double error = (reference.solution - expected).lpNorm<Eigen::Infinity>();
    if (reference.rank != rank || !reference.solution.allFinite() || error > 2e-8 ||
        reference.residual_norm > 2e-8)
        throw std::runtime_error("linear least-squares reference check failed");
    constexpr int repetitions = 3;
    constexpr int batches = 7;
    for (int i = 0; i < 2; ++i) (void)solve();
    std::vector<double> times;
    double checksum = 0.0;
    for (int batch = 0; batch < batches; ++batch) {
        const auto start = Clock::now();
        for (int i = 0; i < repetitions; ++i) {
            const auto result = solve();
            checksum += result.solution.sum() + result.residual_norm + static_cast<double>(result.rank);
        }
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        repetitions);
    }
    std::cout << "linear,rows=" << rows << ",cols=" << cols << ",rank=" << rank
              << ",weighted=" << weighted << ",batches=" << batches
              << ",repeats=" << repetitions << ",median_ms=" << median(times)
              << ",error=" << error << ",residual=" << reference.residual_norm
              << ",checksum=" << checksum << '\n';
}

void nonlinear_case(Eigen::Index n, bool analytic) {
    LeastSquaresProblem problem;
    problem.residual = [n](const Vector& x) -> Vector {
        Vector residual(3 * n);
        for (Eigen::Index i = 0; i < n; ++i) {
            residual(i) = x(i) - 1.0;
            residual(n + i) = 0.5 * (x(i) * x(i) - 1.0);
            residual(2 * n + i) = 0.1 * (x(i) + x((i + 1) % n) - 2.0);
        }
        return residual;
    };
    const auto jacobian = [n](const Vector& x) -> Matrix {
        Matrix J = Matrix::Zero(3 * n, n);
        for (Eigen::Index i = 0; i < n; ++i) {
            J(i, i) = 1.0;
            J(n + i, i) = x(i);
            J(2 * n + i, i) += 0.1;
            J(2 * n + i, (i + 1) % n) += 0.1;
        }
        return J;
    };
    if (analytic) problem.jacobian = jacobian;
    Vector initial(n);
    for (Eigen::Index i = 0; i < n; ++i)
        initial(i) = 0.2 + 0.2 * std::sin(0.13 * static_cast<double>(i + 1));
    const auto solve = [&]() { return solve_nonlinear_least_squares(problem, initial); };
    const auto reference = solve();
    const double error = (reference.solution.array() - 1.0).abs().maxCoeff();
    const Vector residual = problem.residual(reference.solution);
    const double stationarity = (jacobian(reference.solution).transpose() * residual)
                                    .lpNorm<Eigen::Infinity>();
    if (reference.status != NumericalStatus::success || !reference.solution.allFinite() ||
        error > 2e-7 || residual.norm() > 2e-7 || stationarity > 2e-7)
        throw std::runtime_error("nonlinear least-squares reference check failed");
    constexpr int repetitions = 3;
    constexpr int batches = 7;
    for (int i = 0; i < 2; ++i) (void)solve();
    std::vector<double> times;
    double checksum = 0.0;
    int iteration_sum = 0;
    for (int batch = 0; batch < batches; ++batch) {
        const auto start = Clock::now();
        for (int i = 0; i < repetitions; ++i) {
            const auto result = solve();
            if (result.status != NumericalStatus::success)
                throw std::runtime_error("nonlinear timed solve failed");
            checksum += result.solution.sum() + result.residual_norm;
            iteration_sum += result.iterations;
        }
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        repetitions);
    }
    std::cout << "nonlinear,rows=" << 3 * n << ",cols=" << n
              << ",analytic=" << analytic << ",batches=" << batches
              << ",repeats=" << repetitions << ",iterations=" << reference.iterations
              << ",iteration_sum=" << iteration_sum << ",median_ms=" << median(times)
              << ",error=" << error << ",residual=" << residual.norm()
              << ",stationarity=" << stationarity << ",checksum=" << checksum << '\n';
}
void stiff_lm_case(Eigen::Index n, bool analytic) {
    const Eigen::Index rows = 4 * n;
    const double pi = std::acos(-1.0);
    Matrix design(rows, n);
    // DCT columns with known singular values from 1 down to 0.05. A dense
    // orthogonal mixing makes all parameters contribute to each direction.
    Matrix mixing(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            mixing(i, j) = std::sqrt((j == 0 ? 1.0 : 2.0) / static_cast<double>(n)) *
                std::cos(pi * (static_cast<double>(i) + 0.5) * j / static_cast<double>(n));
    for (Eigen::Index i = 0; i < rows; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            design(i, j) = std::sqrt((j == 0 ? 1.0 : 2.0) / static_cast<double>(rows)) *
                std::cos(pi * (static_cast<double>(i) + 0.5) * j / static_cast<double>(rows)) *
                std::exp(std::log(0.05) * j / static_cast<double>(n - 1));
    design = (design * mixing.transpose()).eval();
    Vector target(n), initial(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        target(i) = 0.3 + 0.1 * std::sin(0.31 * (i + 1));
        initial(i) = -0.5 + 0.1 * std::cos(0.19 * (i + 1));
    }
    const Vector planted = (target.array().sin() + 0.1 * target.array()).matrix();
    int residual_calls = 0, jacobian_calls = 0;
    LeastSquaresProblem problem;
    problem.residual = [&](const Vector& x) -> Vector {
        ++residual_calls;
        return design * ((x.array().sin() + 0.1 * x.array()).matrix() - planted);
    };
    const auto exact_jacobian = [&](const Vector& x) -> Matrix {
        return design * (x.array().cos() + 0.1).matrix().asDiagonal();
    };
    if (analytic) problem.jacobian = [&](const Vector& x) -> Matrix {
        ++jacobian_calls;
        return exact_jacobian(x);
    };
    NonlinearLeastSquaresOptions options;
    options.gradient_tolerance = 1e-10;
    const auto solve = [&]() { return solve_nonlinear_least_squares(problem, initial, options); };
    const auto reference = solve();
    const int reference_residual_calls = residual_calls;
    const int reference_jacobian_calls = jacobian_calls;
    const Vector difference = (reference.solution.array().sin() +
                               0.1 * reference.solution.array()).matrix() - planted;
    const Vector residual = design * difference;
    const double error = (reference.solution - target).lpNorm<Eigen::Infinity>();
    const double stationarity = (exact_jacobian(reference.solution).transpose() * residual)
                                    .lpNorm<Eigen::Infinity>();
    if (reference.status != NumericalStatus::success || !reference.solution.allFinite() ||
        error > 2e-6 || residual.norm() > 2e-7 || stationarity > 2e-9)
        throw std::runtime_error("stiff LM reference check failed");
    constexpr int batches = 7, repetitions = 3;
    for (int i = 0; i < 2; ++i) (void)solve();
    std::vector<double> times;
    double checksum = 0.0;
    int total_iterations = 0, total_residual_calls = 0, total_jacobian_calls = 0;
    for (int batch = 0; batch < batches; ++batch) {
        const auto start = Clock::now();
        for (int repeat = 0; repeat < repetitions; ++repeat) {
            residual_calls = jacobian_calls = 0;
            const auto result = solve();
            if (result.status != NumericalStatus::success ||
                result.iterations != reference.iterations ||
                residual_calls != reference_residual_calls || jacobian_calls != reference_jacobian_calls)
                throw std::runtime_error("stiff LM work markers changed");
            total_iterations += result.iterations;
            total_residual_calls += residual_calls;
            total_jacobian_calls += jacobian_calls;
            checksum += result.solution.sum() + result.residual_norm;
        }
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        repetitions);
    }
    std::cout << "stiff_lm,rows=" << rows << ",cols=" << n << ",analytic=" << analytic
              << ",batches=" << batches << ",repeats=" << repetitions
              << ",iterations=" << reference.iterations << ",residual_calls=" << reference_residual_calls
              << ",jacobian_calls=" << reference_jacobian_calls << ",total_iterations=" << total_iterations
              << ",total_residual_calls=" << total_residual_calls
              << ",total_jacobian_calls=" << total_jacobian_calls << ",median_ms=" << median(times)
              << ",error=" << error << ",residual=" << residual.norm()
              << ",stationarity=" << stationarity << ",checksum=" << checksum << '\n';
}
void range_lm_case(Eigen::Index n, int scale_exponent, bool dense = false) {
    constexpr Eigen::Index pairs = 4;
    const double scale = std::ldexp(1.0, scale_exponent);
    const Matrix transform = Matrix::Identity(n, n) +
                             (dense ? .125 : 0.0) * Matrix::Ones(n, n);
    int residual_calls = 0, jacobian_calls = 0;
    LeastSquaresProblem problem;
    problem.residual = [&](const Vector& x) -> Vector {
        ++residual_calls;
        Vector r(2 * pairs * n);
        const Vector projected = dense ? (transform * x).eval() : x;
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = 0; j < pairs; ++j) {
                const Eigen::Index row = 2 * (pairs * i + j);
                r(row) = scale * (projected(i) + 1);
                r(row + 1) = scale * (projected(i) - 1);
            }
        return r;
    };
    problem.jacobian = [&](const Vector&) -> Matrix {
        ++jacobian_calls;
        Matrix J = Matrix::Zero(2 * pairs * n, n);
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = 0; j < 2 * pairs; ++j)
                if (dense) J.row(2 * pairs * i + j) = scale * transform.row(i);
                else J(2 * pairs * i + j, i) = scale;
        return J;
    };
    const Vector initial = Vector::Constant(n, .25);
    NonlinearLeastSquaresOptions options;
    options.max_iterations = 1;
    const auto solve = [&] { return solve_nonlinear_least_squares(problem, initial, options); };
    const auto result = solve();
    const int reference_residual_calls = residual_calls, reference_jacobian_calls = jacobian_calls;
    // Each pair contributes (x+1)^2+(x-1)^2, so the unique optimum is zero.
    // Jacobian/residual products exceed the ordinary safe-range threshold;
    // at 2^600, individual products overflow while opposite signs cancel.
    const double error = result.solution.cwiseAbs().maxCoeff();
    const double normalized_residual = result.residual_norm / scale;
    const double expected_residual = std::sqrt(static_cast<double>(2 * pairs * n));
    check(result.status != NumericalStatus::numerical_failure && result.iterations == 1 &&
              result.solution.allFinite() && error < 1e-12 &&
              std::abs(normalized_residual - expected_residual) < 1e-11,
          "range LM planted optimum failed");
    constexpr int repetitions = 3, batches = 7;
    std::vector<double> times;
    double checksum = 0;
    int total_iterations = 0, total_residual_calls = 0, total_jacobian_calls = 0;
    for (int batch = -2; batch < batches; ++batch) {
        const auto start = Clock::now();
        for (int repeat = 0; repeat < repetitions; ++repeat) {
            residual_calls = jacobian_calls = 0;
            const auto candidate = solve();
            check(candidate.status == result.status && candidate.iterations == result.iterations &&
                      residual_calls == reference_residual_calls && jacobian_calls == reference_jacobian_calls,
                  "range LM work markers changed");
            checksum += candidate.solution.sum() + candidate.residual_norm / scale;
            total_iterations += candidate.iterations;
            total_residual_calls += residual_calls;
            total_jacobian_calls += jacobian_calls;
        }
        if (batch >= 0)
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                            repetitions);
    }
    std::cout << "range_lm";
    if (dense) std::cout << ",kind=dense";
    std::cout << ",rows=" << 2*pairs*n << ",cols=" << n
              << ",scale_exponent=" << scale_exponent << ",batches=" << batches
              << ",repeats=" << repetitions << ",iterations=" << result.iterations
              << ",residual_calls=" << reference_residual_calls
              << ",jacobian_calls=" << reference_jacobian_calls
              << ",total_iterations=" << total_iterations
              << ",total_residual_calls=" << total_residual_calls
              << ",total_jacobian_calls=" << total_jacobian_calls
              << ",median_ms=" << median(times) << ",error=" << error
              << ",normalized_residual=" << normalized_residual << ",checksum=" << checksum << '\n';
}
} // namespace

int main(int argc, char** argv) {
    std::cout << std::scientific << std::setprecision(9);
    if (argc == 2 && std::string(argv[1]) == "--stiff-lm") {
        for (bool analytic : {false, true})
            for (Eigen::Index n : {8, 16, 32, 64}) stiff_lm_case(n, analytic);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--range-lm") {
        for (int exponent : {460, 600})
            for (Eigen::Index n : {4, 16, 32}) range_lm_case(n, exponent);
        range_lm_case(16, 600, true);
        return 0;
    }
    if (argc != 1)
        throw std::invalid_argument("Usage: benchmark_least_squares [--stiff-lm|--range-lm]");
    for (bool weighted : {false, true}) {
        linear_case(128, 8, false, weighted);
        linear_case(512, 32, false, weighted);
        linear_case(256, 32, true, weighted);
        linear_case(16, 64, false, weighted);
    }
    for (bool analytic : {false, true}) {
        for (Eigen::Index n : {4, 16, 32}) nonlinear_case(n, analytic);
    }
}

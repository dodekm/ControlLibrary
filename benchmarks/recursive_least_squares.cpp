#include <control_library/optimization.hpp>

#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace control_library;
using Clock = std::chrono::steady_clock;

struct Sample {
    Vector regressor;
    double observation;
};

void benchmark(Eigen::Index parameters) {
    constexpr double forgetting = 0.995;
    constexpr int sample_count = 192;
    const Vector initial = Vector::LinSpaced(parameters, -0.3, 0.4);
    const Vector truth = Vector::LinSpaced(parameters, 0.15, 0.8);
    const Vector coupling = Vector::LinSpaced(parameters, -0.2, 0.3) /
                            std::sqrt(static_cast<double>(parameters));
    const Matrix identity = Matrix::Identity(parameters, parameters);
    const Matrix prior = identity + coupling * coupling.transpose();
    Matrix information = identity - coupling * coupling.transpose() /
                                         (1.0 + coupling.squaredNorm());
    Vector rhs = information * initial;
    std::vector<Sample> samples;
    samples.reserve(sample_count);
    const double scale = 0.2 / std::sqrt(static_cast<double>(parameters));
    for (int k = 0; k < sample_count; ++k) {
        Vector a(parameters);
        for (Eigen::Index j = 0; j < parameters; ++j) {
            a(j) = scale * std::sin(0.31 * static_cast<double>((k + 1) * (j + 1)));
        }
        a(k % parameters) += 1.0;
        const double b = a.dot(truth) + 0.03 * std::cos(0.17 * k);
        information = forgetting * information + a * a.transpose();
        rhs = forgetting * rhs + b * a;
        samples.push_back({std::move(a), b});
    }

    // Independent information-form solution of the discounted batch criterion.
    const Eigen::LLT<Matrix> factor(information);
    if (factor.info() != Eigen::Success) {
        throw std::runtime_error("Recursive least squares batch reference is not positive definite");
    }
    const Vector expected = factor.solve(rhs);
    const auto run = [&] {
        RecursiveLeastSquares estimator(initial, prior, forgetting);
        const auto start = Clock::now();
        for (const auto& sample : samples) {
            if (estimator.update(sample.regressor, sample.observation) != NumericalStatus::success) {
                throw std::runtime_error("Recursive least squares update failed");
            }
        }
        const double elapsed =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const double parameter_error = (estimator.parameters() - expected).stableNorm();
        const Matrix& covariance = estimator.covariance();
        const double residual =
            (information * covariance - identity).stableNorm() / identity.stableNorm();
        if (!(parameter_error <= 5e-12 && residual <= 5e-12) ||
            !(covariance.array() == covariance.transpose().array()).all() ||
            Eigen::LLT<Matrix>(covariance).info() != Eigen::Success) {
            throw std::runtime_error("Recursive least squares missed its batch reference");
        }
        return elapsed;
    };

    for (int i = 0; i < 2; ++i) {
        (void)run();
    }
    std::array<double, 9> timings{};
    for (double& elapsed : timings) {
        elapsed = run();
    }
    std::sort(timings.begin(), timings.end());
    std::cout << std::setprecision(10) << "RLS, parameters=" << parameters
              << ", observations=" << sample_count << ", median_ms=" << timings[4]
              << ", min_ms=" << timings.front() << ", max_ms=" << timings.back() << '\n';
}

} // namespace

int main() {
    for (Eigen::Index parameters : {4, 16, 64, 128}) {
        benchmark(parameters);
    }
}

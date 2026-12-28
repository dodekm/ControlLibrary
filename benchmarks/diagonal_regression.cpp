#include <control_library/regression.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

using namespace control_library;
using Clock = std::chrono::steady_clock;
constexpr Eigen::Index parameters = 12;

template <typename Solve>
void measure(const char* method, Eigen::Index observations, Solve solve,
             const Vector& expected, const Vector& variance, const Vector& residual) {
    const Matrix expected_covariance = variance.asDiagonal();
    const auto validate = [&](const LinearRegressionResult& result) {
        if (!result.complete() || result.rank != parameters ||
            !result.coefficients.isApprox(expected, 1e-11) ||
            !result.coefficient_covariance.isApprox(expected_covariance, 1e-11) ||
            !result.residual.isApprox(residual, 1e-11)) {
            throw std::runtime_error("Diagonal regression benchmark missed its analytical reference");
        }
    };
    for (int i = 0; i < 2; ++i) {
        validate(solve());
    }

    std::array<double, 9> timings{};
    for (double& elapsed : timings) {
        const auto start = Clock::now();
        const auto result = solve();
        elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        validate(result);
    }
    std::sort(timings.begin(), timings.end());
    std::cout << method << ", observations=" << observations << ", parameters=" << parameters
              << ", median_ms=" << timings[4] << ", min_ms=" << timings.front()
              << ", max_ms=" << timings.back() << '\n';
}

void benchmark(Eigen::Index observations) {
    Matrix basis(observations, parameters + 1);
    const double n = static_cast<double>(observations);
    const double pi = std::acos(-1.0);
    for (Eigen::Index row = 0; row < observations; ++row) {
        for (Eigen::Index col = 0; col <= parameters; ++col) {
            basis(row, col) = std::sqrt(2.0 / n) *
                              std::cos(pi * (static_cast<double>(row) + 0.5) *
                                       static_cast<double>(col + 1) / n);
        }
    }
    // Whitened design columns are orthogonal with known norms. The residual
    // is in the next DCT column, orthogonal to the entire design.
    const Vector weights = Vector::LinSpaced(parameters, 0.8, 1.3);
    const Vector truth = Vector::LinSpaced(parameters, -1.0, 0.7);
    const Vector deviation = Vector::LinSpaced(observations, 0.3, 2.5);
    const Vector observation_variance = deviation.array().square().matrix();
    const Matrix covariance = observation_variance.asDiagonal();
    const Matrix design =
        deviation.asDiagonal() * basis.leftCols(parameters) * weights.asDiagonal();
    const Vector residual = deviation.cwiseProduct(basis.col(parameters));
    const Vector observed = design * truth + residual;
    const Vector information = weights.array().square().matrix();
    measure(
        "GLS", observations, [&] { return generalized_least_squares(design, observed, covariance); },
        truth, information.cwiseInverse(), residual);

    const Vector prior_mean = Vector::LinSpaced(parameters, 0.5, -0.4);
    const Vector prior_variance = Vector::LinSpaced(parameters, 0.5, 2.0);
    const Matrix prior_covariance = prior_variance.asDiagonal();
    const Vector posterior_variance = (information + prior_variance.cwiseInverse()).cwiseInverse();
    const Vector posterior_mean = posterior_variance.cwiseProduct(
        information.cwiseProduct(truth) + prior_mean.cwiseQuotient(prior_variance));
    const Vector posterior_residual = residual + design * (truth - posterior_mean);
    measure(
        "Bayes", observations,
        [&] {
            return bayesian_linear_regression(design, observed, covariance, prior_mean,
                                              prior_covariance);
        },
        posterior_mean, posterior_variance, posterior_residual);
}

} // namespace

int main() {
    for (Eigen::Index observations : {128, 512, 1024}) {
        benchmark(observations);
    }
}

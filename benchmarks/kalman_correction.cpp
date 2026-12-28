#include <control_library/estimation.hpp>

#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct CorrectionFixture {
    DiscreteStateSpace model;
    Matrix measurement_covariance;
    Matrix prior_covariance;
    Vector prior_state;
    Vector measurement;
    Vector reference_state;
    Matrix reference_covariance;
};

CorrectionFixture make_fixture(Eigen::Index states, Eigen::Index measurements) {
    CorrectionFixture fixture;
    fixture.model.A = Matrix::Identity(states, states);
    fixture.model.B.resize(states, 0);
    fixture.model.C.resize(measurements, states);
    fixture.model.D.resize(measurements, 0);
    fixture.model.sample_time = 0.1;

    Matrix prior_factor = Matrix::Zero(states, states);
    for (Eigen::Index row = 0; row < states; ++row) {
        prior_factor(row, row) = 0.25 + 0.002 * static_cast<double>(row % 17);
        for (Eigen::Index column = 0; column < row; ++column) {
            prior_factor(row, column) =
                0.012 * std::sin(0.13 * static_cast<double>((row + 1) * (column + 2))) /
                std::sqrt(static_cast<double>(states));
        }
    }
    fixture.prior_covariance = prior_factor * prior_factor.transpose();

    Matrix measurement_factor = Matrix::Zero(measurements, measurements);
    for (Eigen::Index row = 0; row < measurements; ++row) {
        measurement_factor(row, row) = 0.18 + 0.003 * static_cast<double>(row % 13);
        for (Eigen::Index column = 0; column < row; ++column) {
            measurement_factor(row, column) =
                0.009 * std::cos(0.17 * static_cast<double>((row + 2) * (column + 1))) /
                std::sqrt(static_cast<double>(measurements));
        }
    }
    fixture.measurement_covariance = measurement_factor * measurement_factor.transpose();

    for (Eigen::Index row = 0; row < measurements; ++row) {
        for (Eigen::Index column = 0; column < states; ++column) {
            fixture.model.C(row, column) =
                std::sin(0.09 * static_cast<double>((row + 1) * (column + 1))) /
                    std::sqrt(static_cast<double>(states)) +
                (column == row ? 0.45 : 0.0);
        }
    }
    fixture.prior_state = Vector::LinSpaced(states, -0.3, 0.4).array().sin().matrix();
    fixture.measurement.resize(measurements);
    for (Eigen::Index row = 0; row < measurements; ++row)
        fixture.measurement(row) = 0.2 * std::cos(0.23 * static_cast<double>(row + 1));

    const Matrix cross = fixture.prior_covariance * fixture.model.C.transpose();
    const Matrix innovation_covariance =
        fixture.model.C * cross + fixture.measurement_covariance;
    const Eigen::LLT<Matrix> factorization(innovation_covariance);
    if (factorization.info() != Eigen::Success)
        throw std::runtime_error("Kalman correction fixture has an invalid innovation covariance");
    const Vector innovation = fixture.measurement - fixture.model.C * fixture.prior_state;
    const Matrix gain = factorization.solve(cross.transpose()).transpose();
    fixture.reference_state = fixture.prior_state + gain * innovation;
    fixture.reference_covariance =
        fixture.prior_covariance - cross * factorization.solve(cross.transpose());
    fixture.reference_covariance =
        0.5 * fixture.reference_covariance + 0.5 * fixture.reference_covariance.transpose();
    if (Eigen::LLT<Matrix>(fixture.reference_covariance).info() != Eigen::Success)
        throw std::runtime_error("Kalman correction reference covariance is not positive definite");
    return fixture;
}

void validate_result(const CorrectionFixture& fixture, const EstimatorResult& result) {
    const double state_error = (result.state - fixture.reference_state).stableNorm();
    const double covariance_error =
        (result.covariance - fixture.reference_covariance).stableNorm();
    const double state_scale = std::max(1.0, fixture.reference_state.stableNorm());
    const double covariance_scale = std::max(1.0, fixture.reference_covariance.stableNorm());
    const double symmetry_error =
        (result.covariance - result.covariance.transpose()).stableNorm();
    if (!result.complete() || state_error / state_scale > 2e-11 ||
        covariance_error / covariance_scale > 2e-11 ||
        symmetry_error / covariance_scale > 2e-14 ||
        Eigen::LLT<Matrix>(result.covariance).info() != Eigen::Success) {
        throw std::runtime_error("Kalman correction differs from its Gaussian conditioning reference");
    }
}

void benchmark_correction(Eigen::Index states, Eigen::Index measurements) {
    const auto fixture = make_fixture(states, measurements);
    constexpr int corrections_per_batch = 8;
    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    double checksum = 0.0;

    const auto run_batch = [&] {
        std::vector<KalmanFilter> filters;
        filters.reserve(corrections_per_batch);
        for (int index = 0; index < corrections_per_batch; ++index) {
            filters.emplace_back(fixture.model, Matrix::Zero(states, states),
                                 fixture.measurement_covariance, fixture.prior_state,
                                 fixture.prior_covariance);
        }
        EstimatorResult last;
        const auto start = Clock::now();
        double batch_checksum = 0.0;
        for (auto& filter : filters) {
            last = filter.correct(fixture.measurement);
            if (!last.complete())
                throw std::runtime_error("Kalman correction failed during benchmark");
            batch_checksum += last.state.sum() + last.covariance.diagonal().sum();
        }
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        validate_result(fixture, last);
        return std::pair<double, double>(elapsed / corrections_per_batch, batch_checksum);
    };

    for (int warmup = 0; warmup < 2; ++warmup)
        checksum += run_batch().second;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto [milliseconds, batch_checksum] = run_batch();
        timings.push_back(milliseconds);
        checksum += batch_checksum;
    }

    std::cout << "Dense Kalman correction, states=" << states << ", measurements=" << measurements
              << ", median of 9 batches x " << corrections_per_batch << " corrections\n"
              << std::setprecision(10) << "Median per correction " << median(timings)
              << " ms, range " << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end())
              << " ms, covariance reference and symmetry checks passed, checksum " << checksum << '\n';
}

} // namespace

int main() {
    std::cout << std::fixed;
    benchmark_correction(8, 4);
    benchmark_correction(32, 16);
    benchmark_correction(64, 32);
}

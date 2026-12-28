#include <control_library/discretization.hpp>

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
constexpr double pi = 3.14159265358979323846;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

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

struct Workload {
    ContinuousStateSpace model;
    Matrix spectral_density;
    Matrix expected_covariance;
    double sample_time{0.35};
};

Workload make_workload(Eigen::Index states) {
    Workload workload;
    const Matrix basis = orthogonal_dct(states);
    Vector rates = Vector::LinSpaced(states, -0.3, -1.5);
    Matrix weight_basis = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i < states; ++i) {
        weight_basis(i, i) = 0.8 + 0.01 * static_cast<double>(i);
    }
    weight_basis += 0.025 * Matrix::Ones(states, states);
    workload.model.A = basis * rates.asDiagonal() * basis.transpose();
    workload.model.B = Matrix::Zero(states, 0);
    workload.model.C = Matrix::Zero(0, states);
    workload.model.D = Matrix::Zero(0, 0);
    workload.spectral_density = basis * weight_basis * basis.transpose();

    Matrix diagonal_basis(states, states);
    for (Eigen::Index i = 0; i < states; ++i) {
        for (Eigen::Index j = 0; j < states; ++j) {
            const double rate = rates(i) + rates(j);
            diagonal_basis(i, j) = weight_basis(i, j) * std::expm1(rate * workload.sample_time) /
                                   rate;
        }
    }
    workload.expected_covariance = basis * diagonal_basis * basis.transpose();
    return workload;
}

Workload make_stiff_workload(Eigen::Index states, bool rank_one) {
    Workload workload;
    workload.sample_time = 0.6;
    const Matrix basis = orthogonal_dct(states);
    const Vector rates = Vector::LinSpaced(states / 2, 8.0, 1000.0);
    Matrix jordan = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i < rates.size(); ++i) {
        jordan(2 * i, 2 * i) = jordan(2 * i + 1, 2 * i + 1) = -rates(i);
        jordan(2 * i, 2 * i + 1) = 2.0 * rates(i);
    }
    Matrix weight = Matrix::Identity(states, states);
    weight.array() += 0.02 / static_cast<double>(states);
    workload.model.A = basis * jordan * basis.transpose();
    workload.model.B = Matrix::Zero(states, 0);
    workload.model.C = Matrix::Zero(0, states);
    workload.model.D = Matrix::Zero(0, 0);
    if (rank_one) {
        const Vector seed = Vector::LinSpaced(states, 1.0, 0.1);
        const Vector physical = basis * seed;
        weight.noalias() = seed * seed.transpose();
        workload.spectral_density = physical * physical.transpose();
    } else {
        workload.spectral_density = basis * weight * basis.transpose();
    }

    // Each two-state block has a linear polynomial times exponential.
    // Integrate the product of two blocks using its first three moments.
    Eigen::Matrix2d shear;
    shear << 0, 1, 0, 0;
    Matrix covariance(states, states);
    for (Eigen::Index j = 0; j < rates.size(); ++j) {
        for (Eigen::Index i = 0; i < rates.size(); ++i) {
            const double lambda = rates(i) + rates(j);
            const double x = lambda * workload.sample_time;
            const double decay = std::exp(-x);
            const double m0 = -std::expm1(-x) / lambda;
            const double m1 = (m0 - workload.sample_time * decay) / lambda;
            const double m2 = (2.0 * m1 - workload.sample_time * workload.sample_time * decay) /
                              lambda;
            const Eigen::Matrix2d w = weight.block<2, 2>(2 * i, 2 * j);
            const Eigen::Matrix2d left = (2.0 * rates(i) * shear) * w;
            const Eigen::Matrix2d right = w * (2.0 * rates(j) * shear.transpose());
            covariance.block<2, 2>(2 * i, 2 * j) =
                m0 * w + m1 * (left + right) + m2 * left * (2.0 * rates(j) * shear.transpose());
        }
    }
    workload.expected_covariance = basis * covariance * basis.transpose();
    return workload;
}

enum class CovarianceCase { coupled, stiff, rank_one };

void benchmark(Eigen::Index states, CovarianceCase kind, const char* label) {
    const auto workload = kind == CovarianceCase::coupled
                              ? make_workload(states)
                              : make_stiff_workload(states, kind == CovarianceCase::rank_one);
    const auto solve = [&] {
        return discretize_process_noise_covariance(workload.model, workload.spectral_density,
                                                   workload.sample_time);
    };
    double worst_error = 0.0;
    const auto validate = [&](const Matrix& result) {
        const double error = (result - workload.expected_covariance).stableNorm() /
                             workload.expected_covariance.stableNorm();
        if (!result.allFinite() || !std::isfinite(error) || error > 2e-10 ||
            (result - result.transpose()).stableNorm() > 2e-12) {
            throw std::runtime_error("Discretization benchmark missed its analytic reference");
        }
        worst_error = std::max(worst_error, error);
    };

    constexpr int repetitions = 9;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(solve());
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const Matrix result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result);
    }
    std::cout << label << " process-noise discretization, states=" << states
              << ", sample time=" << workload.sample_time
              << ", median of 9 calls after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Maximum relative reference error " << worst_error << '\n';
}

} // namespace

int main() {
    for (Eigen::Index states : {4, 8, 16, 32, 64}) {
        benchmark(states, CovarianceCase::coupled, "Coupled");
        benchmark(states, CovarianceCase::stiff, "Stiff nonnormal");
        benchmark(states, CovarianceCase::rank_one, "Stiff rank-one");
    }
}

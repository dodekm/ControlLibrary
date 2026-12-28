#include <control_library/particle_filter.hpp>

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

struct ReferenceMoments {
    Vector mean;
    Matrix covariance;
    double witness;
};

struct TimedMoments {
    double milliseconds;
    double witness;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Matrix make_particles(Eigen::Index count, Eigen::Index dimension) {
    Matrix particles(count, dimension);
    for (Eigen::Index row = 0; row < count; ++row) {
        for (Eigen::Index column = 0; column < dimension; ++column) {
            const double i = static_cast<double>(row + 1);
            const double j = static_cast<double>(column + 1);
            particles(row, column) = std::sin(0.003 * i * j) + std::cos(0.017 * i + 0.02 * j);
        }
    }
    return particles;
}

ReferenceMoments reference_moments(const Matrix& particles, const Vector& weights) {
    const Eigen::Index count = particles.rows();
    const Eigen::Index dimension = particles.cols();
    std::vector<long double> sums(static_cast<std::size_t>(dimension), 0.0L);
    for (Eigen::Index row = 0; row < count; ++row) {
        for (Eigen::Index column = 0; column < dimension; ++column) {
            sums[static_cast<std::size_t>(column)] +=
                static_cast<long double>(weights(row)) * particles(row, column);
        }
    }
    ReferenceMoments expected{Vector(dimension), Matrix::Zero(dimension, dimension), 0.0};
    for (Eigen::Index column = 0; column < dimension; ++column) {
        expected.mean(column) = static_cast<double>(sums[static_cast<std::size_t>(column)]);
    }
    std::vector<long double> covariance_sum(static_cast<std::size_t>(dimension * dimension), 0.0L);
    for (Eigen::Index row = 0; row < count; ++row) {
        for (Eigen::Index left = 0; left < dimension; ++left) {
            const long double a =
                static_cast<long double>(particles(row, left)) - expected.mean(left);
            for (Eigen::Index right = 0; right < dimension; ++right) {
                const long double b =
                    static_cast<long double>(particles(row, right)) - expected.mean(right);
                const auto index = static_cast<std::size_t>(left * dimension + right);
                covariance_sum[index] += static_cast<long double>(weights(row)) * a * b;
            }
        }
    }
    for (Eigen::Index left = 0; left < dimension; ++left) {
        for (Eigen::Index right = 0; right < dimension; ++right) {
            const auto index = static_cast<std::size_t>(left * dimension + right);
            expected.covariance(left, right) = static_cast<double>(covariance_sum[index]);
        }
    }
    expected.witness = expected.mean.sum() + expected.covariance.trace();
    return expected;
}

TimedMoments measure(ParticleFilter& filter) {
    const auto start = Clock::now();
    const auto result = filter.estimate();
    const double milliseconds =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (!result.complete()) {
        throw std::runtime_error("Particle estimate failed during timing");
    }
    return {milliseconds, result.state.sum() + result.covariance.trace()};
}

void benchmark_case(Eigen::Index count, Eigen::Index dimension) {
    Matrix particles = make_particles(count, dimension);
    ParticleFilter filter(particles, 0.0, ParticleResampling::none);
    std::mt19937_64 random(0x71a5u);
    const auto posterior = filter.update(
        Vector{}, Vector{},
        [](const Vector& state, const Vector&, std::mt19937_64&) { return state; },
        [](const Vector& state, const Vector&) {
            return -0.2 * state(0) * state(0) -
                   0.03 * state(state.size() - 1) * state(state.size() - 1);
        },
        random);
    if (!posterior.complete() || posterior.resampled) {
        throw std::runtime_error("Particle benchmark setup did not retain the weighted set");
    }
    const ReferenceMoments expected = reference_moments(filter.particles(), filter.weights());
    const auto check_result = [&expected](const ParticleFilterResult& result) {
        const double mean_error = (result.state - expected.mean).stableNorm();
        const double covariance_error = (result.covariance - expected.covariance).stableNorm();
        if (!result.complete() || mean_error > 2e-11 ||
            covariance_error > 2e-11 * std::max(1.0, expected.covariance.stableNorm())) {
            throw std::runtime_error("Particle moments differ from the weighted reference");
        }
    };
    check_result(filter.estimate());

    constexpr int repetitions = 9;
    std::vector<double> timings;
    double checksum = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        checksum += measure(filter).witness;
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto timed = measure(filter);
        timings.push_back(timed.milliseconds);
        if (std::abs(timed.witness - expected.witness) > 2e-11) {
            throw std::runtime_error("Repeated particle moments are not deterministic");
        }
        checksum += timed.witness;
    }
    std::cout << "Particle moment summary, particles " << count << ", state dimension " << dimension
              << ", median of 9\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Effective sample size " << posterior.effective_sample_size << ", checksum "
              << checksum << '\n';
}

} // namespace

int main() {
    std::cout << std::fixed;
    benchmark_case(1000, 2);
    benchmark_case(10000, 8);
    benchmark_case(10000, 32);
    benchmark_case(50000, 8);
}

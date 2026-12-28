#include <control_library/particle_filter.hpp>

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

using namespace control_library;

int main() {
    constexpr Eigen::Index particle_count = 512;
    Matrix particles(particle_count, 2);
    for (Eigen::Index i = 0; i < particle_count; ++i) {
        const double phase = 0.037 * static_cast<double>(i);
        particles(i, 0) = 0.8 * std::sin(phase);
        particles(i, 1) = 0.6 * std::cos(1.3 * phase);
    }

    Vector input(2), measurement(2);
    input << 0.04, -0.02;
    measurement << 0.22, -0.11;
    ParticleFilter filter(std::move(particles), 0.95, ParticleResampling::systematic);
    const ParticleFilter::InPlacePropagator propagate =
        [](const Vector& state, const Vector& held_input, std::mt19937_64&, Eigen::Ref<Vector> next) {
            next[0] = 0.97 * state[0] + 0.05 * std::sin(state[1]) + 0.02 * held_input[0];
            next[1] = 0.96 * state[1] + 0.03 * std::sin(state[0]) + 0.02 * held_input[1];
        };
    const ParticleFilter::LogLikelihood likelihood = [](const Vector& state, const Vector& observed) {
        return -0.5 * (state - observed).squaredNorm() / (0.25 * 0.25);
    };

    std::mt19937_64 random(0xC0FFEEu);
    const ParticleFilterResult result = filter.update_in_place(input, measurement, propagate,
                                                               likelihood, random);
    if (!result.complete() || !result.state.allFinite() || !result.covariance.allFinite() ||
        std::abs(result.weights.sum() - 1.0) > 1e-12 || !result.resampled ||
        (filter.weights() - Vector::Constant(particle_count, 1.0 / particle_count)).norm() != 0.0) {
        throw std::runtime_error("Particle filter update failed its example checks");
    }

    std::cout << "Posterior mean: " << result.state.transpose()
              << "\nEffective sample size: " << result.effective_sample_size
              << "\nSystematic resampling: " << (result.resampled ? "yes" : "no") << '\n';
}

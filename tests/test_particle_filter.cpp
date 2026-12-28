#include <control_library/particle_filter.hpp>

#include "../src/particle_resampling_internal.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void near(double value, double expected, double tolerance, const char* message) {
    check(std::isfinite(value) && std::abs(value - expected) <= tolerance, message);
}
ParticleFilter::Propagator identity() {
    return [](const Vector& x, const Vector&, std::mt19937_64&) { return x; };
}

void in_place_propagation() {
    Matrix initial(6, 2);
    initial << -1.0, 0.5, -0.4, -0.7, 0.0, 1.0, 0.25, -0.2, 0.8, 0.3, 1.1, -0.6;
    Vector input(2), measurement(2);
    input << 0.1, -0.2;
    measurement << 0.3, -0.1;
    const auto value_propagator = [](const Vector& state, const Vector& held,
                                     std::mt19937_64&) {
        Vector next(state.size());
        for (Eigen::Index i = 0; i < state.size(); ++i)
            next[i] = 0.9 * state[i] + held[i] + 0.1 * state[(i + 1) % state.size()];
        return next;
    };
    const ParticleFilter::InPlacePropagator in_place =
        [](const Vector& state, const Vector& held, std::mt19937_64&, Eigen::Ref<Vector> next) {
            for (Eigen::Index i = 0; i < state.size(); ++i)
                next[i] = 0.9 * state[i] + held[i] + 0.1 * state[(i + 1) % state.size()];
        };
    const ParticleFilter::LogLikelihood likelihood = [](const Vector& state, const Vector& y) {
        return -8.0 * (state - y).squaredNorm();
    };
    for (const ParticleResampling mode : {ParticleResampling::none,
                                          ParticleResampling::systematic}) {
        const double threshold = mode == ParticleResampling::none ? 0.0 : 0.99;
        ParticleFilter returned(initial, threshold, mode);
        ParticleFilter buffered(initial, threshold, mode);
        std::mt19937_64 return_random(0x951u), buffer_random(0x951u);
        const auto expected = returned.update(input, measurement, value_propagator, likelihood,
                                              return_random);
        const auto actual = buffered.update_in_place(input, measurement, in_place, likelihood,
                                                     buffer_random);
        check(expected.complete() && actual.complete() && expected.resampled == actual.resampled,
              "Returning and output-buffer propagators have matching status");
        check((expected.state - actual.state).norm() < 1e-14 &&
                  (expected.covariance - actual.covariance).norm() < 1e-14 &&
                  (expected.weights - actual.weights).norm() < 1e-14 &&
                  std::abs(expected.effective_sample_size - actual.effective_sample_size) < 1e-13,
              "Returning and output-buffer propagators have matching posterior moments");
        check((returned.particles() - buffered.particles()).norm() == 0.0 &&
                  (returned.weights() - buffered.weights()).norm() == 0.0,
              "Returning and output-buffer propagators have matching committed state");
    }

    ParticleFilter retained(initial, 0.0, ParticleResampling::none);
    const Matrix prior_particles = retained.particles();
    const Vector prior_weights = retained.weights();
    const ParticleFilter::InPlacePropagator incomplete =
        [](const Vector&, const Vector&, std::mt19937_64&, Eigen::Ref<Vector> next) {
            next[0] = 1.0; // The unwritten coordinate remains NaN and invalidates the update.
        };
    std::mt19937_64 random(0x951u);
    const auto failed = retained.update_in_place(input, measurement, incomplete, likelihood, random);
    check(failed.status == NumericalStatus::numerical_failure &&
              (retained.particles() - prior_particles).norm() == 0.0 &&
              (retained.weights() - prior_weights).norm() == 0.0,
          "Incomplete output-buffer writes fail without committing filter state");

    ParticleFilter throwing_filter(initial, 0.0, ParticleResampling::none);
    const ParticleFilter::InPlacePropagator throwing =
        [](const Vector&, const Vector&, std::mt19937_64&, Eigen::Ref<Vector>) {
            throw std::runtime_error("in-place transition failed");
        };
    std::mt19937_64 throwing_random(0x951u);
    const auto threw = throwing_filter.update_in_place(input, measurement, throwing, likelihood,
                                                       throwing_random);
    check(threw.status == NumericalStatus::numerical_failure &&
              (throwing_filter.particles() - prior_particles).norm() == 0.0 &&
              (throwing_filter.weights() - prior_weights).norm() == 0.0,
          "Throwing output-buffer callbacks do not commit filter state");

    ParticleFilter empty_filter(initial, 0.0, ParticleResampling::none);
    std::mt19937_64 empty_random(0x951u);
    const auto empty = empty_filter.update_in_place({}, measurement, {}, likelihood, empty_random);
    check(empty.status == NumericalStatus::numerical_failure &&
              (empty_filter.particles() - prior_particles).norm() == 0.0 &&
              (empty_filter.weights() - prior_weights).norm() == 0.0,
          "Missing output-buffer callbacks do not commit filter state");
}

void extreme_moments() {
    Matrix points(2, 1);
    points << -0x1p1023, 0x1p1023;
    std::mt19937_64 random(123);
    ParticleFilter unsupported(points, 0.0, ParticleResampling::none);
    const auto selected = unsupported.update(
        {}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) < 0.0 ? 0.0 : -INFINITY; }, random);
    check(selected.complete() && selected.weights(0) == 1.0 && selected.weights(1) == 0.0 &&
              selected.state(0) == -0x1p1023 && selected.covariance(0, 0) == 0.0,
          "Zero weight on the opposite extreme does not contaminate the covariance");

    ParticleFilter small_mass(points, 0.0, ParticleResampling::none);
    const auto rare = small_mass.update(
        {}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) < 0.0 ? 0.0 : -720.0; }, random);
    check(rare.complete() && rare.state(0) == -0x1p1023 && rare.weights(1) > 0.0,
          "Tiny positive mass retains a finite covariance");
    const double expected = std::scalbn(rare.weights(1), 2048);
    near(rare.covariance(0, 0) / expected, 1.0, 2e-13,
         "Weight the extreme centered difference before restoring its magnitude");

    Matrix common(10, 2);
    common.col(0).setConstant(0x1p600);
    for (Eigen::Index i = 0; i < common.rows(); ++i)
        common(i, 1) = static_cast<double>(i) - 4.5;
    const auto estimate = ParticleFilter(common).estimate();
    check(estimate.complete() && estimate.state(0) == 0x1p600 &&
              estimate.covariance.row(0).isZero(0.0) && estimate.covariance.col(0).isZero(0.0),
          "Identical extreme coordinates have zero variance and cross covariance");
    near(estimate.covariance(1, 1), 8.25, 2e-14, "Ordinary coordinate variance remains accurate");

    const double limit = std::numeric_limits<double>::max();
    const auto largest = ParticleFilter(Matrix::Constant(3, 1, limit)).estimate();
    check(largest.complete() && largest.state(0) == limit && largest.covariance(0, 0) == 0.0,
          "The mean of repeated largest finite states remains exactly that state");
}

void resampling_boundaries() {
    const Vector singleton = (Vector(3) << 0.0, 1.0, 0.0).finished();
    detail::ParticleResamplingCdf endpoints(singleton);
    check(endpoints.select(0.0) == 1 && endpoints.select(1.0) == 1,
          "Zero and rounded-one positions never select zero-mass rows");

    const Vector split = (Vector(3) << 0.5, 0.0, 0.5).finished();
    detail::ParticleResamplingCdf ties(split);
    check(ties.select(0.5) == 0 && ties.select(std::nextafter(0.5, 1.0)) == 2,
          "Preserve the positive-mass tie rule and skip an interior plateau");

    const double half = std::nextafter(0.5, 0.0);
    const Vector short_sum = (Vector(3) << half, half, 0.0).finished();
    detail::ParticleResamplingCdf rounded_tail(short_sum);
    check(rounded_tail.select(1.0) == 1, "A rounded CDF tail stays on its last supported row");
}

void failed_noisy_update() {
    Matrix points(3, 1);
    points << 1.0, 2.0, 3.0;
    ParticleFilter filter(points, 1.0);
    const Vector weights = filter.weights();
    std::mt19937_64 random(718), expected(718);
    int calls = 0;
    const auto failed = filter.update(
        {}, {},
        [](const Vector& x, const Vector&, std::mt19937_64& engine) -> Vector {
            return x.array() + static_cast<double>(engine() >> 56) * 0x1p-10;
        },
        [&](const Vector&, const Vector&) {
            return ++calls == 2 ? std::numeric_limits<double>::quiet_NaN() : 0.0;
        }, random);
    expected.discard(2);
    check(!failed.complete() && calls == 2 && random == expected && filter.particles() == points &&
              filter.weights() == weights,
          "Failure keeps particle storage and retains exactly the consumed RNG draws");
}
} // namespace

int main() {
    in_place_propagation();
    extreme_moments();
    resampling_boundaries();
    failed_noisy_update();
    Matrix x(4, 1);
    x << -1, 0, 1, 2;
    ParticleFilter uniform(x, 0.0, ParticleResampling::none);
    auto result = uniform.estimate();
    near(result.state(0), 0.5, 1e-14, "Uniform weighted mean");
    near(result.covariance(0, 0), 1.25, 1e-14, "Population covariance");
    near(result.effective_sample_size, 4.0, 1e-14, "Uniform ESS");

    // Extreme common offsets exercise log-domain normalization without underflow.
    std::mt19937_64 rng(42);
    auto weighted = uniform.update(
        Vector{}, Vector{}, identity(),
        [](const Vector& s, const Vector&) { return -10000.0 - 0.5 * s(0) * s(0); }, rng);
    check(weighted.complete(), "Large-magnitude log likelihood normalized");
    const double raw[] = {std::exp(-0.5), 1.0, std::exp(-0.5), std::exp(-2.0)};
    const double z = raw[0] + raw[1] + raw[2] + raw[3];
    const double mean = (-raw[0] + raw[2] + 2 * raw[3]) / z;
    near(weighted.state(0), mean, 1e-13, "Weighted mean against direct reference");

    // A flat likelihood on the support must preserve even a nonuniform prior.
    // The impossible particle must not determine the normalization offset.
    Matrix support(3, 1);
    support << 0, 1, 2;
    ParticleFilter retained(support, 0.0, ParticleResampling::none);
    const auto prior = retained.update(
        {}, {}, identity(),
        [](const Vector& s, const Vector&) {
            return s(0) == 0 ? std::log(3.0) : (s(0) == 1 ? 0.0 : -INFINITY);
        },
        rng);
    check(prior.complete(), "Nonuniform prior");
    const auto flat = retained.update(
        {}, {}, identity(), [](const Vector& s, const Vector&) { return s(0) == 2 ? 1e20 : -1e20; },
        rng);
    check(flat.complete() && flat.weights.isApprox(prior.weights) && flat.weights(2) == 0.0,
          "Common log-likelihood offset must not erase the prior");
    near(flat.state(0), 0.25, 1e-14, "Posterior mean after flat likelihood");
    near(flat.covariance(0, 0), 0.1875, 1e-14, "Posterior variance after flat likelihood");
    near(flat.effective_sample_size, 1.6, 1e-14, "ESS after flat likelihood");

    const auto overflow = retained.update(
        {}, {}, [](const Vector& s, const Vector&, std::mt19937_64&) { return Vector(s * 1e160); },
        [](const Vector&, const Vector&) { return 0.0; }, rng);
    check(overflow.status == NumericalStatus::numerical_failure &&
              retained.particles() == support && retained.weights() == flat.weights &&
              overflow.state == flat.state && overflow.covariance == flat.covariance,
          "Unrepresentable covariance must return prior moments without committing");

    Matrix extremes(2, 1);
    extremes << 0.0, 1e160;
    ParticleFilter rare(extremes, 0.0, ParticleResampling::none);
    check(!rare.estimate().complete(), "Unrepresentable initial variance");
    const auto recovered = rare.update(
        {}, {}, identity(),
        [](const Vector& s, const Vector&) { return s(0) == 0 ? 0.0 : -64.0 * std::log(2.0); },
        rng);
    check(recovered.complete(), "A representable posterior can recover from a large spread");
    // Var = p(1-p) * 1e320 with p = 1/(1+2^64). Scale first to avoid overflow.
    near(recovered.covariance(0, 0) / 1e160 / 1e160 * std::ldexp(1.0, 64), 1.0, 1e-13,
         "Small mass on a large state must have finite variance");

    Matrix singleton(4, 1);
    singleton << 0, 1, 2, 3;
    ParticleFilter filter(singleton, 0.8, ParticleResampling::systematic);
    const Matrix before = filter.particles();
    auto failed = filter.update(
        Vector{}, Vector{}, identity(), [](const Vector&, const Vector&) { return -INFINITY; },
        rng);
    check(!failed.complete() && (filter.particles() - before).norm() == 0.0,
          "All-zero likelihood leaves filter unchanged");

    auto chosen = filter.update(
        Vector{}, Vector{}, identity(),
        [](const Vector& s, const Vector&) { return s(0) == 2.0 ? 0.0 : -INFINITY; }, rng);
    check(chosen.complete() && chosen.resampled &&
              filter.weights().isApprox(Vector::Constant(4, .25)),
          "Degenerate posterior resampled to uniform weights");
    for (Eigen::Index i = 0; i < 4; ++i)
        near(filter.particles()(i, 0), 2.0, 0.0,
             "Systematic resampling selects supported particle");

    std::cout << "Particle filter checks passed\n";
}

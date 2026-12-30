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
    for (auto base : {0.0, 0x1p53}) {
        Matrix pair(2, 2), expected(2,2);
        pair << base, base+2., base+2., base;
        expected << 1., -1., -1., 1.;
        auto result = ParticleFilter(pair).estimate();
        check(result.complete() && (result.covariance - expected).cwiseAbs().maxCoeff() < 4e-15, "Covariance is independent of origin");
    }
    auto same = ParticleFilter(Matrix::Constant(200, 1, 0x1p53)).estimate();
    check(same.complete() && same.state(0) == 0x1p53 && same.covariance(0,0) == 0.0, "Identical moderate coordinates must preserve mean and zero variance");

    // A nonzero but negligible outlier must not turn a one-ULP error in the
    // main cloud's mean into substantial variance. Reverse its position too.
    for (double base : {0.0, 0x1p53, -0x1p53}) {
        for (int outlier : {0, 200}) {
            Matrix particles = Matrix::Constant(201, 1, base);
            particles(outlier, 0) = base + 0x1p30;
            ParticleFilter filter(particles, 0.0, ParticleResampling::none);
            std::mt19937_64 rng(42);
            const auto posterior = filter.update({}, {}, identity(),
                [base](const Vector& x, const Vector&) { return x(0) == base ? 0.0 : -72.0; }, rng);
            const double p = posterior.weights(outlier);
            const double reference = p * (1.0 - p) * 0x1p60;
            check(posterior.complete() && p > 0.0 &&
                      std::abs(posterior.covariance(0, 0) / reference - 1.0) < 2e-13,
                  "Rare outlier must not introduce translation-dependent variance");
        }
    }
    for (double value : {std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max()}) {
        const auto repeated = ParticleFilter(Matrix::Constant(201, 1, value)).estimate();
        check(repeated.complete() && repeated.state(0) == value && repeated.covariance(0, 0) == 0.0,
              "Identical extreme coordinates reproduce the common value exactly");
    }
    Matrix cancelling(3, 1);
    cancelling << 1.0, -0x1p100, 0x1p100;
    const auto balanced = ParticleFilter(cancelling).estimate();
    check(balanced.complete() && std::abs(balanced.state(0) - 1.0 / 3.0) < 1e-15,
          "Opposite broad support does not erase the small weighted mean");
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
    // The displayed exp(-720) mass is subnormal and loses relative precision.
    // The exact Gaussian-independent two-point reference uses its *normal*
    // square root and restores the endpoint difference before squaring.
    const double difference_scaled = std::scalbn(std::exp(-360.0), 1024);
    const double expected = difference_scaled * difference_scaled;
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

void ordinary_subnormal_moments() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    Matrix symmetric(2, 1);
    symmetric << -0x1p-537, 0x1p-537;
    const auto estimate = ParticleFilter(symmetric, 0.0, ParticleResampling::none).estimate();
    check(estimate.complete() && estimate.state(0) == 0.0 && estimate.covariance(0, 0) == tiny,
          "Ordinary uniform half-subnormal squares must aggregate to one subnormal quantum");
    Matrix midpoint(4, 1);
    midpoint << -0x1p-537, 0x1p-537, -tiny, tiny;
    // Exact variance = 0.5*tiny + 0.5*tiny^2, strictly above the
    // half-subnormal boundary although a scaled intermediate rounds to it.
    const auto above = ParticleFilter(midpoint, 0.0, ParticleResampling::none).estimate();
    check(above.complete() && above.covariance(0, 0) == tiny,
          "Normalization must not double-round an exact moment just above a subnormal midpoint");
    midpoint(2, 0) = midpoint(3, 0) = 0.0;
    const auto tie = ParticleFilter(midpoint, 0.0, ParticleResampling::none).estimate();
    check(tie.complete() && tie.covariance(0, 0) == 0.0,
          "Exact half-subnormal midpoint rounds to even zero");
    Matrix mixed(2, 2);
    mixed << -tiny, -0x1p500, tiny, 0x1p500;
    const auto cross = ParticleFilter(mixed, 0.0, ParticleResampling::none).estimate();
    check(cross.complete() && cross.state.isZero(0.0) && cross.covariance(0, 0) == 0.0 &&
              cross.covariance(0, 1) == 0x1p-574 && cross.covariance(1, 0) == 0x1p-574,
          "Rounded square-root coordinate cannot distort a finite mixed-scale cross moment");
    near(cross.covariance(1, 1) / 0x1p1000, 1.0, 3e-15, "Large ordinary variance unchanged");
    // Uniform mean of the first coordinate rounds to one subnormal although
    // its mathematical value is (2/3)*tiny. True cross is -2/9*tiny*2^500.
    Matrix shifted(3, 2);
    shifted << tiny, 0x1p500, tiny, -0x1p500, 0.0, 0x1p500;
    const auto central = ParticleFilter(shifted, 0.0, ParticleResampling::none).estimate();
    check(central.complete() && central.state(0) == tiny && central.covariance(0, 0) == 0.0,
          "Tiny mean rounds only after aggregating equal masses");
    near(central.covariance(0, 1) / (-2.0 / 9.0 * 0x1p-574), 1.0, 3e-15,
         "Cross covariance uses the unrounded centered mean, not its displayed subnormal");
    // A very small but *normal* probability, times the smallest nonzero
    // coordinate and a huge other coordinate, has one subnormal cross quantum.
    Matrix ordinary_weight(2, 2);
    ordinary_weight << 0.0, 0.0, tiny, 0x1p1000;
    ParticleFilter filter(ordinary_weight, 0.0, ParticleResampling::none);
    std::mt19937_64 random(93);
    const auto weighted = filter.update({}, {}, identity(), [](const Vector& state, const Vector&) {
        return state(0) == 0.0 ? 0.0 : -1000.0 * std::log(2.0);
    }, random);
    check(weighted.complete() && weighted.weights(1) >= std::numeric_limits<double>::min() &&
              weighted.covariance(0, 1) == tiny && weighted.covariance(1, 0) == tiny,
          "A normal weight can still have an underflowing weighted coordinate and finite cross covariance");
    check(filter.estimate().covariance == weighted.covariance && !weighted.resampled,
          "Small ordinary moments and ESS are stable across estimate queries");
    ParticleFilter unequal(symmetric, 0.0, ParticleResampling::none);
    const auto weighted_variance = unequal.update({}, {}, identity(), [](const Vector& state, const Vector&) {
        return state(0) < 0.0 ? 0.0 : -std::log(3.0);
    }, random);
    check(weighted_variance.complete() && weighted_variance.covariance(0, 0) == tiny,
          "Unequal ordinary masses aggregate their subnormal variance correctly");
}

void resampling_strict_ess_boundary() {
    // Non-power-of-two uniform weights are rounded in binary64. Equal log
    // masses must not cause resampling at an exactly equal ESS threshold.
    for (const auto method : {ParticleResampling::systematic, ParticleResampling::stratified}) {
        for (Eigen::Index count = 2; count <= 200; ++count) {
            const Matrix points = Vector::LinSpaced(count, 0.0, static_cast<double>(count - 1));
            ParticleFilter filter(points, 1.0, method);
            check(filter.estimate().effective_sample_size == static_cast<double>(count),
                  "Exactly uniform initialized ESS is the particle count");
            std::mt19937_64 random(42), untouched(42);
            const auto update = filter.update({}, {}, identity(),
                                              [](const Vector&, const Vector&) { return 0.0; }, random);
            check(update.complete() && update.effective_sample_size == static_cast<double>(count) &&
                      !update.resampled && random == untouched && filter.particles() == points,
                  "Uniform posterior must not resample or consume RNG at equal threshold");
        }
        // Uniform probability on a strict subset is the exact support count.
        for (Eigen::Index supported = 2; supported <= 40; ++supported) {
            const Eigen::Index count = 2 * supported;
            const Matrix points = Vector::LinSpaced(count, 0.0, static_cast<double>(count - 1));
            ParticleFilter filter(points, 0.5, method);
            std::mt19937_64 random(91), untouched(91);
            const auto update = filter.update({}, {}, identity(), [&](const Vector& state, const Vector&) {
                return state(0) < static_cast<double>(supported) ? 0.0 : -INFINITY;
            }, random);
            check(update.complete() && update.effective_sample_size == static_cast<double>(supported) &&
                      !update.resampled && random == untouched && filter.particles() == points,
                  "Equal supported masses do not cross their strict ESS threshold");
            check((filter.weights().tail(supported).array() == 0.0).all(),
                  "Impossible support remains impossible without resampling");
        }
        // For a genuinely nonuniform posterior, equality is also strict:
        // moving the threshold one representable value upward must resample.
        const Matrix points = (Vector(2) << 0.0, 1.0).finished();
        const auto likelihood = [](const Vector& state, const Vector&) {
            return state(0) == 0.0 ? 0.0 : -std::log(3.0);
        };
        ParticleFilter reference(points, 0.0, ParticleResampling::none);
        std::mt19937_64 engine(7);
        const auto expected = reference.update({}, {}, identity(), likelihood, engine);
        check(expected.complete(), "Nonuniform ESS reference completes");
        const double threshold = 0.5 * expected.effective_sample_size;
        for (const double fraction : {std::nextafter(threshold, 0.0), threshold,
                                      std::nextafter(threshold, 1.0)}) {
            ParticleFilter filter(points, fraction, method);
            std::mt19937_64 random(156), expected_engine(156);
            const auto result = filter.update({}, {}, identity(), likelihood, random);
            const bool should_resample = fraction > threshold;
            check(result.complete() && result.effective_sample_size == expected.effective_sample_size &&
                      result.resampled == should_resample,
                  "Strict one-ULP nonuniform resampling boundary, no tolerance suppression");
            if (should_resample) {
                std::uniform_real_distribution<double> uniform(0.0, 1.0);
                if (method == ParticleResampling::systematic) (void)uniform(expected_engine);
                else { (void)uniform(expected_engine); (void)uniform(expected_engine); }
                check(filter.weights() == Vector::Constant(2, 0.5), "Valid resampling resets weights");
            }
            check(random == expected_engine, "Valid resampling retains the original RNG draw chronology");
        }
    }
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
void retained_compensated_log_tails() {
    const Matrix points = (Vector(3) << 0.0, 1.0, 2.0).finished();
    for (bool in_place : {false, true}) {
        for (const double adjustment : {1.0, 0.1, -0.25}) {
            const int count = adjustment == 1.0 ? 1 : adjustment == 0.1 ? 10 : 7;
            ParticleFilter filter(points, 0.0, ParticleResampling::none);
            std::mt19937_64 random(17), untouched(17);
            const ParticleFilter::InPlacePropagator propagate =
                [](const Vector& x, const Vector&, std::mt19937_64&, Eigen::Ref<Vector> next) { next = x; };
            const auto update = [&](double l0, double l1, double l2) {
                const ParticleFilter::LogLikelihood likelihood = [=](const Vector& x, const Vector&) {
                    return x(0) == 0.0 ? l0 : x(0) == 1.0 ? l1 : l2;
                };
                return in_place ? filter.update_in_place({}, {}, propagate, likelihood, random)
                                : filter.update({}, {}, identity(), likelihood, random);
            };
            constexpr double h = 0x1p54;
            const auto first = update(0.0, -h, -h);
            check(first.complete() && first.weights(1) == 0.0 && first.weights(2) == 0.0,
                  "Finite rare masses begin with equal zero displayed weights");
            for (int i = 0; i < count; ++i) {
                const auto shifted = update(0.0, adjustment, 0.0);
                check(shifted.complete() && shifted.weights(1) == 0.0 && shifted.weights(2) == 0.0,
                      "Small adjustments to rare log masses remain finite support");
            }
            // A failed update must retain the compensated low part as well as
            // the stored displayed particles/weights.
            const Vector before = filter.weights();
            const auto failed = update(0.0, std::numeric_limits<double>::quiet_NaN(), 0.0);
            check(!failed.complete() && filter.weights() == before && filter.particles() == points,
                  "Failed update retains compensated rare scores transactionally");
            const auto restored = update(-INFINITY, h, h);
            const double expected = 1.0 / (1.0 + std::exp(-static_cast<double>(count) * adjustment));
            check(restored.complete() && restored.weights(0) == 0.0 && random == untouched &&
                      !restored.resampled, "Counterevidence retains original support and RNG chronology");
            near(restored.weights(1), expected, 3e-15, "Retain rare relative score's compensated low part");
            near(restored.weights(2), 1.0 - expected, 3e-15, "Counterevidence odds preserve multiple small adjustments");
            near(restored.state(0), 2.0 - expected, 3e-15, "Restored weighted mean follows retained log tails");
            const auto impossible = update(0.0, -INFINITY, 0.0);
            check(impossible.complete() && impossible.weights(1) == 0.0 && impossible.weights(2) == 1.0,
                  "Truly impossible likelihood clears finite compensated support");
            const auto no_revival = update(1e100, 1e100, 0.0);
            check(no_revival.complete() && no_revival.weights(0) == 0.0 && no_revival.weights(1) == 0.0 &&
                      no_revival.weights(2) == 1.0, "Negative-infinite support is never revived by a low part");
        }
    }
}

void retained_log_support() {
    Matrix points(2, 1);
    points << 0.0, 2.0;
    for (bool in_place : {false, true}) {
        ParticleFilter filter(points, 0.0, ParticleResampling::none);
        std::mt19937_64 random(815), original_engine(815);
        const ParticleFilter::InPlacePropagator propagate_in_place =
            [](const Vector& x, const Vector&, std::mt19937_64&, Eigen::Ref<Vector> next) {
                next = x;
            };
        const auto update = [&](const ParticleFilter::LogLikelihood& fn) {
            return in_place ? filter.update_in_place({}, {}, propagate_in_place, fn, random)
                            : filter.update({}, {}, identity(), fn, random);
        };
        for (int repeat = 0; repeat < 8; ++repeat) {
            const auto first = update([](const Vector& x, const Vector&) {
                return x(0) == 0 ? 0.0 : -1000.0;
            });
            check(first.complete() && first.weights(0) == 1.0 && first.weights(1) == 0.0 &&
                      filter.estimate().weights == first.weights,
                  "Finite relative log support may round to zero only in the displayed weights");
            if (repeat == 0) {
                const auto failed = update([](const Vector&, const Vector&) { return -INFINITY; });
                check(!failed.complete() && filter.weights() == first.weights &&
                          filter.particles() == points,
                      "All-impossible failure preserves previously underflowed support");
                const double max = std::numeric_limits<double>::max();
                const auto out_of_range = update([max](const Vector& x, const Vector&) {
                    return x(0) == 0 ? max : -max;
                });
                check(!out_of_range.complete() && filter.weights() == first.weights &&
                          filter.particles() == points,
                      "Unrepresentable finite relative log score fails transactionally");
            }
            const auto second = update([](const Vector& x, const Vector&) {
                return x(0) == 0 ? -1000.0 : 0.0;
            });
            check(second.complete() && second.weights(0) == 0.5 && second.weights(1) == 0.5,
                  "Counter-evidence revives finite log support after linear underflow");
            near(second.state(0), 1.0, 0.0, "Restored posterior mean");
            near(second.covariance(0, 0), 1.0, 4e-15, "Restored posterior variance");
            near(second.effective_sample_size, 2.0, 0.0, "Restored posterior ESS");
        }
        check(random == original_engine, "Deterministic propagation consumes no random draws");
    }

    // True impossibility differs from rounding of the public linear weight.
    ParticleFilter impossible(points, 0.0, ParticleResampling::none);
    std::mt19937_64 rng(123);
    const auto rejected = impossible.update({}, {}, identity(), [](const Vector& x, const Vector&) {
        return x(0) == 0 ? 0.0 : -INFINITY;
    }, rng);
    const auto later = impossible.update({}, {}, identity(), [](const Vector& x, const Vector&) {
        return x(0) == 0 ? -1000.0 : 0.0;
    }, rng);
    check(rejected.complete() && later.complete() && later.weights(0) == 1.0 &&
              later.weights(1) == 0.0,
          "Negative-infinite likelihood remains genuinely impossible before resampling");
    const auto impossible_only = impossible.update({}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) == 0 ? -INFINITY : 1e300; }, rng);
    check(!impossible_only.complete() && impossible.weights() == later.weights,
          "An impossible particle cannot determine normalization");

    // Resampling commits a new particle set, and resets both linear and log
    // weights. A subsequent transition can split its copies into two states.
    for (auto method : {ParticleResampling::systematic, ParticleResampling::stratified}) {
        ParticleFilter resampling(points, 0.9, method);
        const auto first = resampling.update({}, {}, identity(),
            [](const Vector& x, const Vector&) { return x(0) == 0 ? 0.0 : -1000.0; }, rng);
        check(first.complete() && first.resampled && resampling.particles().isZero(0.0) &&
                  resampling.weights() == Vector::Constant(2, 0.5),
              "Resampling eliminates rounded-zero rows and resets weights");
        int call = 0;
        const auto second = resampling.update({}, {},
            [&call](const Vector&, const Vector&, std::mt19937_64&) -> Vector {
                return Vector::Constant(1, 2.0 * call++);
            }, [](const Vector&, const Vector&) { return 0.0; }, rng);
        check(second.complete() && !second.resampled &&
                  second.weights == Vector::Constant(2, 0.5),
              "Resampling also resets retained relative log weights");
    }
}

void extreme_relative_log_scores() {
    Matrix points(3, 1);
    points << 0.0, 1.0, 2.0;
    ParticleFilter filter(points, 0.0, ParticleResampling::none);
    std::mt19937_64 rng(4356);
    const double amplitude = 0x1p600;
    const auto prior = filter.update({}, {}, identity(), [amplitude](const Vector& x, const Vector&) {
        return x(0) == 0 ? 0.0 : (x(0) == 1 ? -1.0 : -amplitude);
    }, rng);
    check(prior.complete() && prior.weights(2) == 0.0, "Finite huge log separation retained");
    const auto posterior = filter.update({}, {}, identity(), [amplitude](const Vector& x, const Vector&) {
        return x(0) == 2 ? 0.0 : -amplitude;
    }, rng);
    // Exact unnormalized scores are -A, -A-1, -A. Subtract the maximum
    // algebraically before any rounding of those individual scores.
    const double normalizer = 2.0 + std::exp(-1.0);
    check(posterior.complete(), "Opposing extreme log evidence resolved");
    near(posterior.weights(0), 1.0 / normalizer, 2e-16, "First extreme-cancellation mass");
    near(posterior.weights(1), std::exp(-1.0) / normalizer, 2e-16,
         "Small prior log difference survives huge common posterior offset");
    near(posterior.weights(2), 1.0 / normalizer, 2e-16, "Third extreme-cancellation mass");

    ParticleFilter wide(points, 0.0, ParticleResampling::none);
    const auto first = wide.update({}, {}, identity(), [](const Vector& x, const Vector&) {
        return x(0) == 0 ? 0.0 : (x(0) == 1 ? -1e308 : -1.7e308);
    }, rng);
    check(first.complete(), "Finite relative log support near binary64 limit");
    const auto second = wide.update({}, {}, identity(), [](const Vector& x, const Vector&) {
        return x(0) == 0 ? -1.2e308 : (x(0) == 1 ? 0.0 : -0.5e308);
    }, rng);
    check(second.complete() && second.weights(1) == 1.0 && second.weights(0) == 0.0 &&
              second.weights(2) == 0.0,
          "Intermediate log-score overflow is recovered when relative scores are finite");
}

void ordinary_sequential_reference() {
    Matrix points(9, 1);
    for (Eigen::Index i = 0; i < points.rows(); ++i)
        points(i, 0) = static_cast<double>(i) - 4.0;
    ParticleFilter filter(points, 0.0, ParticleResampling::none);
    Vector cumulative = Vector::Zero(points.rows());
    std::mt19937_64 rng(15);
    for (int k = 0; k < 150; ++k) {
        const double center = 2.0 * std::sin(k * 0.37);
        const auto score = [center, k](const Vector& x, const Vector&) {
            const double innovation = x(0) - center;
            return (k % 3 == 0 ? -10000.0 : 10000.0) - 0.01 * innovation * innovation;
        };
        const auto posterior = filter.update({}, {}, identity(), score, rng);
        Vector logs(points.rows());
        for (Eigen::Index i = 0; i < points.rows(); ++i)
            logs(i) = score(points.row(i).transpose(), {});
        // Independent batch history of the original supplied double likelihoods.
        // Shift each sample before summation; no previous normalized weights or
        // recursion of log-weight ratios enters this oracle.
        cumulative.array() += logs.array() - logs.maxCoeff();
        Vector expected = (cumulative.array() - cumulative.maxCoeff()).exp().matrix();
        expected /= expected.sum();
        check(posterior.complete() && (posterior.weights - expected).norm() <= 2e-14,
              "Ordinary sequential weights match independently accumulated likelihood history");
        near(posterior.state(0), points.col(0).dot(expected), 2e-14,
             "Ordinary sequential posterior mean");
    }
}

void retained_log_moments() {
    std::mt19937_64 random(822);
    const auto near_ratio = [](double actual, double expected, double tolerance,
                               const char* message) {
        check(expected > 0.0 && std::isfinite(expected), "Representable positive reference");
        near(actual / expected, 1.0, tolerance, message);
    };
    for (double log_mass : {-1000.0, -744.0}) {
        const int exponent = log_mass == -1000.0 ? 700 : 600;
        Matrix points(2, 1);
        points << 0.0, std::ldexp(1.0, exponent);
        ParticleFilter filter(points, 0.0, ParticleResampling::none);
        const auto result = filter.update({}, {}, identity(),
            [log_mass](const Vector& x, const Vector&) { return x(0) == 0 ? 0.0 : log_mass; },
            random);
        check(result.complete(), "Representable rare log moment");
        if (log_mass == -1000.0)
            check(result.weights(1) == 0.0, "Display weight underflows independently of moments");
        else
            check(result.weights(1) > 0.0 &&
                      result.weights(1) < std::numeric_limits<double>::min(),
                  "Display weight is subnormal");
        // p and (1-p) are indistinguishable from their limiting factors zero
        // and one in the normalizer, but p*x and p*x^2 remain representable.
        const double mean = std::exp(log_mass + exponent * std::log(2.0));
        const double variance = std::exp(log_mass + 2.0 * exponent * std::log(2.0));
        near_ratio(result.state(0), mean, 3e-13, "Log-scaled mean with rounded tiny probability");
        near_ratio(result.covariance(0, 0), variance, 3e-13,
                   "Log-scaled population covariance with rounded tiny probability");
        const auto queried = filter.estimate();
        check(queried.complete() && queried.state == result.state &&
                  queried.covariance == result.covariance && queried.weights == result.weights,
              "Stored log-moment query matches accepted posterior");
    }

    // The tiny root-weighted second coordinate cannot itself be represented,
    // yet its cross covariance with a huge first coordinate is finite.
    Matrix mixed(3, 2);
    mixed << 0.0, -1.0, 0.0, 1.0, 0x1p1020, 0x1p-400;
    ParticleFilter mixed_filter(mixed, 0.0, ParticleResampling::none);
    const auto mixed_result = mixed_filter.update({}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) == 0 ? 0.0 : -1000.0; }, random);
    check(mixed_result.complete() && mixed_result.weights(2) == 0.0,
          "Log-domain cross moment from a rounded-zero probability");
    const double cross = 0.5 * std::exp(-1000.0 + 620.0 * std::log(2.0));
    near_ratio(mixed_result.covariance(0, 1), cross, 3e-13,
               "Cross covariance preserved without rounding each root-weighted coordinate");
    check(mixed_result.covariance(0, 1) == mixed_result.covariance(1, 0),
          "Symmetric rare cross covariance");
    near(mixed_result.covariance(1, 1), 1.0, 3e-15, "Ordinary group's covariance preserved");

    // Opposite extreme endpoints have an unrepresentable centered difference.
    // The scaled probability times its square is nevertheless finite.
    Matrix opposite(2, 1);
    opposite << -0x1p1023, 0x1p1023;
    ParticleFilter extreme(opposite, 0.0, ParticleResampling::none);
    const auto extreme_result = extreme.update({}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) < 0 ? 0.0 : -1500.0; }, random);
    check(extreme_result.complete() && extreme_result.state(0) == -0x1p1023 &&
              extreme_result.weights(1) == 0.0, "Extreme opposite states with finite rare covariance");
    near_ratio(extreme_result.covariance(0, 0),
               std::exp(-1500.0 + 2048.0 * std::log(2.0)), 4e-13,
               "Scale rare mass before opposite-extreme squared difference");

    // Signed rare tails that would vanish individually in display space must
    // retain covariance and cancel in the *unrounded* weighted mean.
    Matrix cancelling(3, 1);
    cancelling << 0.0, 0x1p700, -0x1p700;
    ParticleFilter balanced(cancelling, 0.0, ParticleResampling::none);
    const auto balanced_result = balanced.update({}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) == 0 ? 0.0 : -1000.0; }, random);
    check(balanced_result.complete() && balanced_result.state(0) == 0.0,
          "Equal opposite rare log means cancel");
    near_ratio(balanced_result.covariance(0, 0),
               2.0 * std::exp(-1000.0 + 1400.0 * std::log(2.0)), 3e-13,
               "Both rare components contribute population variance");

    // Each tiny probability is unrepresentable by itself; the sum of 32 of
    // them is representable as a subnormal first and second moment.
    Matrix many = Matrix::Ones(33, 1);
    many(0, 0) = 0.0;
    ParticleFilter accumulated(many, 0.0, ParticleResampling::none);
    const auto total = accumulated.update({}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) == 0 ? 0.0 : -746.9; }, random);
    const double tiny_mass = std::exp(-746.9 + std::log(32.0));
    check(total.complete() && total.weights.tail(32).isZero(0.0) && tiny_mass > 0.0 &&
              total.state(0) == tiny_mass && total.covariance(0, 0) == tiny_mass,
          "Aggregate rare contributions before rounding to subnormal moments");

    // A very small finite weight is irrelevant for moments here but remains
    // possible for later evidence and must not trigger unsafe integer scaling.
    ParticleFilter distant(opposite, 0.0, ParticleResampling::none);
    const auto distant_result = distant.update({}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) < 0 ? 0.0 : -50000.0; }, random);
    check(distant_result.complete() && distant_result.state(0) == -0x1p1023 &&
              distant_result.covariance(0, 0) == 0.0, "Proven negligible moment safely skipped");

    // The true covariance may be too large even after weighting. Do not
    // conceal it by rounding the mass to zero; reject without committing.
    Matrix huge(2, 1);
    huge << 0.0, std::numeric_limits<double>::max();
    ParticleFilter overflow(huge, 0.0, ParticleResampling::none);
    const Vector before = overflow.weights();
    const auto overflow_result = overflow.update({}, {}, identity(),
        [](const Vector& x, const Vector&) { return x(0) == 0 ? 0.0 : -708.5; }, random);
    check(!overflow_result.complete() && overflow.particles() == huge &&
              overflow.weights() == before,
          "True out-of-range rare covariance fails transactionally");
}

} // namespace

int main() {
    in_place_propagation();
    extreme_moments();
    resampling_boundaries();
    resampling_strict_ess_boundary();
    ordinary_subnormal_moments();
    failed_noisy_update();
    retained_log_support();
    retained_compensated_log_tails();
    extreme_relative_log_scores();
    ordinary_sequential_reference();
    retained_log_moments();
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

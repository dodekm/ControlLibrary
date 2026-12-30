#include <control_library/unscented_kalman_filter.hpp>

#include <Eigen/Cholesky>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

Vector scalar(double value) {
    return Vector::Constant(1, value);
}

Matrix variance(double value) {
    return Matrix::Constant(1, 1, value);
}

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

void test_linear_reduction() {
    Matrix a(2, 2), b(2, 1), c(2, 2), d(2, 1), q(2, 2), r(2, 2), p(2, 2);
    a << 1.0, 0.2, 0.0, 0.9;
    b << 0.01, 0.1;
    c << 1.0, 0.0, -0.5, 0.8;
    d << 0.1, -0.3;
    q << 0.08, -0.01, -0.01, 0.05;
    r << 0.3, 0.02, 0.02, 0.2;
    p << 0.4, 0.1, 0.1, 0.3;
    const Vector initial = (Vector(2) << 0.8, -0.2).finished();
    const NonlinearDiscreteSystem system{
        2,
        1,
        2,
        0.2,
        [a, b](const Vector& x, const Vector& u) -> Vector { return a * x + b * u; },
        [c, d](const Vector& x, const Vector& u) -> Vector { return c * x + d * u; }};
    const DiscreteStateSpace linear{a, b, c, d, 0.2};
    UnscentedKalmanFilter unscented(system, q, r, initial, p, {0.25, 2.0, 1.0});
    KalmanFilter reference(linear, q, r, initial, p);
    for (int k = 0; k < 10; ++k) {
        const Vector input = scalar(0.7 - 0.05 * k);
        const Vector measurement = (Vector(2) << 0.9 + 0.01 * k, -0.7 + 0.04 * k).finished();
        check(unscented.predict(input).complete() && reference.predict(input).complete(),
              "Linear prediction status");
        check(unscented.state().isApprox(reference.state(), 2e-13),
              "Linear prediction mean matches Kalman filter");
        check(unscented.covariance().isApprox(reference.covariance(), 2e-13),
              "Linear prediction covariance matches Kalman filter");
        check(unscented.correct(measurement, input).complete() &&
                  reference.correct(measurement, input).complete(),
              "Linear correction status");
        check(unscented.state().isApprox(reference.state(), 2e-13),
              "Linear correction mean matches Kalman filter");
        check(unscented.covariance().isApprox(reference.covariance(), 2e-13),
              "Linear correction covariance matches Kalman filter");
    }
}

void test_quadratic_moments() {
    const auto square = [](const Vector& x, const Vector&) { return scalar(x(0) * x(0)); };
    const NonlinearDiscreteSystem system{1, 0, 1, 0.1, square, square};
    const double mean = 0.7, p = 0.3, q = 0.11, r = 0.18;
    const Vector input;
    UnscentedKalmanFilter filter(system, variance(q), variance(r), scalar(mean), variance(p),
                                 {0.01, 2.0, 0.0});
    const double predicted_mean = mean * mean + p;
    const double predicted_variance = 4 * mean * mean * p + 2 * p * p + q;
    const auto predicted = filter.predict(input);
    check(predicted.complete(), "Quadratic prediction status");
    near(predicted.state(0), predicted_mean, 2e-11, "Quadratic prediction mean");
    near(predicted.covariance(0, 0), predicted_variance, 2e-11, "Quadratic prediction variance");

    // Gaussian fourth moments determine the measurement moments of the regenerated prior.
    const double measurement = 1.2;
    const double expected_measurement = predicted_mean * predicted_mean + predicted_variance;
    const double innovation_variance = 4 * predicted_mean * predicted_mean * predicted_variance +
                                       2 * predicted_variance * predicted_variance + r;
    const double cross_covariance = 2 * predicted_mean * predicted_variance;
    const double gain = cross_covariance / innovation_variance;
    const auto corrected = filter.correct(scalar(measurement), input);
    check(corrected.complete(), "Quadratic correction status");
    near(corrected.state(0), predicted_mean + gain * (measurement - expected_measurement), 2e-11,
         "Quadratic correction mean");
    near(corrected.covariance(0, 0), predicted_variance - gain * cross_covariance, 2e-11,
         "Quadratic correction variance");
}

void test_multivariate_quadratic_transform() {
    constexpr Eigen::Index n = 3;
    const NonlinearDiscreteSystem system{
        n,
        1,
        n,
        0.05,
        [](const Vector& x, const Vector& u) {
            Vector next(3);
            next << x[0] * x[0] + 0.1 * u[0], 0.8 * x[1] + 0.2 * u[0],
                1.1 * x[2] - 0.1 * u[0];
            return next;
        },
        [](const Vector& x, const Vector& u) {
            Vector output(3);
            output << x[0] * x[0] + 0.05 * u[0], 0.7 * x[1] - 0.15 * u[0],
                1.2 * x[2] + 0.1 * u[0];
            return output;
        }};
    Matrix process = Matrix::Zero(n, n), measurement_noise = Matrix::Zero(n, n);
    process.diagonal() << 0.01, 0.02, 0.03;
    measurement_noise.diagonal() << 0.04, 0.05, 0.06;
    Vector initial(3), observed(3), input(1);
    initial << 0.3, -0.2, 0.1;
    observed << 0.25, 0.15, -0.18;
    input << 0.2;
    Matrix covariance = Matrix::Zero(n, n);
    covariance.diagonal() << 0.2, 0.3, 0.4;

    UnscentedKalmanFilter filter(system, process, measurement_noise, initial, covariance,
                                 {1.0, 2.0, 0.0});
    Vector predicted_mean(3);
    Matrix predicted_covariance = Matrix::Zero(3, 3);
    predicted_mean << initial[0] * initial[0] + covariance(0, 0) + 0.1 * input[0],
        0.8 * initial[1] + 0.2 * input[0], 1.1 * initial[2] - 0.1 * input[0];
    predicted_covariance(0, 0) = 4 * initial[0] * initial[0] * covariance(0, 0) +
                                 (n + 1) * covariance(0, 0) * covariance(0, 0) + process(0, 0);
    predicted_covariance(1, 1) = 0.8 * 0.8 * covariance(1, 1) + process(1, 1);
    predicted_covariance(2, 2) = 1.1 * 1.1 * covariance(2, 2) + process(2, 2);

    const auto predicted = filter.predict(input);
    check(predicted.complete() && predicted.state.isApprox(predicted_mean, 1e-12) &&
              predicted.covariance.isApprox(predicted_covariance, 1e-12),
          "Multivariate quadratic prediction matches the scaled-transform moment equations");

    Vector measurement_mean(3), cross(3), innovation_variance(3), gain(3);
    measurement_mean << predicted_mean[0] * predicted_mean[0] + predicted_covariance(0, 0) +
                            0.05 * input[0],
        0.7 * predicted_mean[1] - 0.15 * input[0],
        1.2 * predicted_mean[2] + 0.1 * input[0];
    cross << 2 * predicted_mean[0] * predicted_covariance(0, 0),
        0.7 * predicted_covariance(1, 1), 1.2 * predicted_covariance(2, 2);
    innovation_variance <<
        4 * predicted_mean[0] * predicted_mean[0] * predicted_covariance(0, 0) +
            (n + 1) * predicted_covariance(0, 0) * predicted_covariance(0, 0) +
            measurement_noise(0, 0),
        0.7 * 0.7 * predicted_covariance(1, 1) + measurement_noise(1, 1),
        1.2 * 1.2 * predicted_covariance(2, 2) + measurement_noise(2, 2);
    gain = cross.cwiseQuotient(innovation_variance);
    const Vector posterior_mean =
        predicted_mean + gain.cwiseProduct(observed - measurement_mean);
    Matrix posterior_covariance = Matrix::Zero(3, 3);
    posterior_covariance.diagonal() =
        predicted_covariance.diagonal() - cross.cwiseProduct(gain);
    const auto corrected = filter.correct(observed, input);
    check(corrected.complete() && corrected.state.isApprox(posterior_mean, 2e-11) &&
              corrected.covariance.isApprox(posterior_covariance, 2e-11),
          "Multivariate quadratic correction matches independent sigma-moment equations");
}

void test_covariance_limits() {
    const auto identity = [](const Vector& x, const Vector&) { return x; };
    const Vector input;
    const NonlinearDiscreteSystem system{2, 0, 2, 1.0, identity, identity};
    const Matrix rank_one = Matrix::Ones(2, 2);
    UnscentedKalmanFilter rank_deficient(system, Matrix::Zero(2, 2), Matrix::Identity(2, 2),
                                         Vector::Zero(2), rank_one);
    check(rank_deficient.predict(input).complete(), "Rank-deficient prediction");
    check(rank_deficient.covariance().isApprox(rank_one, 1e-14), "Rank-one covariance preserved");
    check(rank_deficient.correct(Vector::Ones(2), input).complete(), "Rank-deficient correction");
    check(rank_deficient.covariance().isApprox(rank_one / 3.0, 1e-14), "Rank-one posterior");

    const NonlinearDiscreteSystem scalar_system{1, 0, 1, 1.0, identity, identity};
    UnscentedKalmanFilter precise(scalar_system, variance(0.0), variance(1e-20), scalar(0.0),
                                  variance(1.0));
    check(precise.correct(scalar(1.0), input).complete(), "Precise measurement correction");
    near(precise.covariance()(0, 0), 1e-20, 1e-31, "Small posterior variance survives correction");

    UnscentedKalmanFilter deterministic(scalar_system, variance(0.0), variance(0.0), scalar(2.0),
                                        variance(0.0));
    check(deterministic.predict(input).complete(), "Zero covariance prediction");
    const auto failed = deterministic.correct(scalar(1.0), input);
    check(failed.status == NumericalStatus::numerical_failure, "Singular innovation fails");
    check(deterministic.state()(0) == 2.0 && deterministic.covariance()(0, 0) == 0.0 &&
              failed.state(0) == 2.0 && failed.covariance(0, 0) == 0.0,
          "Singular innovation preserves estimate");
}

void test_positive_definite_fast_path_preserves_spectral_fallback() {
    const auto identity = [](const Vector& x, const Vector&) { return x; };
    const Vector input;
    const NonlinearDiscreteSystem system{2, 0, 2, 1.0, identity, identity};
    Matrix tolerated_roundoff(2, 2);
    tolerated_roundoff << 1.0, 1.0 + 5e-11, 1.0 + 5e-11, 1.0;
    UnscentedKalmanFilter filter(system, Matrix::Zero(2, 2), Matrix::Identity(2, 2),
                                 Vector::Zero(2), tolerated_roundoff);
    const auto prediction = filter.predict(input);
    check(prediction.complete() && prediction.covariance.isApprox(Matrix::Ones(2, 2), 1e-9),
          "Near-semidefinite covariance retains the spectral tolerance fallback");

    Matrix rejected_covariance(2, 2);
    rejected_covariance << 1.0, 1.0 + 2e-10, 1.0 + 2e-10, 1.0;
    bool rejected = false;
    try {
        filter.reset(Vector::Ones(2), rejected_covariance);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected && filter.state().isZero() &&
              filter.covariance().isApprox(prediction.covariance, 1e-14),
          "A covariance beyond the PSD tolerance is rejected without changing the estimate");
}

void test_sigma_resolution_and_scaling() {
    const auto identity = [](const Vector& x, const Vector&) { return x; };
    const NonlinearDiscreteSystem system{1, 0, 1, 1.0, identity, identity};
    for (double offset : {0x1p53, 0x1p54}) {
        // At 2^53 only one side rounds to the center; at 2^54 both do.
        UnscentedKalmanFilter filter(system, variance(0), variance(1), scalar(offset),
                                     variance(1));
        const auto predicted = filter.predict(Vector());
        const auto corrected = filter.correct(scalar(offset), Vector());
        for (const auto* result : {&predicted, &corrected}) {
            check(result->status == NumericalStatus::numerical_failure &&
                      result->state(0) == offset && result->covariance(0, 0) == 1,
                  "Unrepresentable sigma points report the original estimate");
        }
        check(filter.state()(0) == offset && filter.covariance()(0, 0) == 1,
              "Rejected sigma points leave the filter unchanged");
    }

    // Global normalization would underflow the second variance to zero.
    const NonlinearDiscreteSystem pair{2, 0, 2, 1.0, identity, identity};
    Matrix prior = Matrix::Zero(2, 2);
    prior.diagonal() << 1e200, 1e-200;
    UnscentedKalmanFilter mixed(pair, Matrix::Zero(2, 2), prior, Vector::Zero(2), prior);
    check(mixed.predict(Vector()).complete(), "Mixed-scale identity prediction");
    for (int i = 0; i < 2; ++i) {
        near(mixed.covariance()(i, i) / prior(i, i), 1, 1e-13, "Each variance is preserved");
    }
    check(mixed.correct(Vector::Zero(2), Vector()).complete(), "Mixed-scale correction");
    for (int i = 0; i < 2; ++i) {
        near(mixed.covariance()(i, i) / prior(i, i), 0.5, 1e-13,
             "Equal independent prior and measurement variances halve");
    }

    prior(0, 1) = prior(1, 0) = 0.3;
    UnscentedKalmanFilter correlated(pair, Matrix::Zero(2, 2), prior, Vector::Zero(2), prior);
    check(correlated.predict(Vector()).complete(), "Mixed-scale correlated prediction");
    check(correlated.correct(Vector::Zero(2), Vector()).complete(), "Mixed-scale correlated correction");
    near(correlated.covariance()(0, 1), 0.15, 2e-13, "Cross covariance in the original coordinates");
    for (int i = 0; i < 2; ++i)
        near(correlated.covariance()(i, i) / prior(i, i), 0.5, 2e-13,
             "Correlated prior and measurement covariance halve in each coordinate");
}

void test_covariance_validation_across_units() {
    Matrix bad(3, 3);
    bad << 1e12, 0, 0, 0, 1, 2, 0, 2, 1;
    // The projected variance on [0,1,-1] is -2 regardless of coordinate 0.
    const DiscreteStateSpace model{Matrix::Identity(3, 3), Matrix::Zero(3, 0),
                                   (Matrix(1, 3) << 0, 1, -1).finished(), Matrix::Zero(1, 0), 1.0};
    KalmanFilter linear(model, Matrix::Zero(3, 3), variance(3), Vector::Zero(3),
                        Matrix::Identity(3, 3));
    bool rejected = false;
    try {
        linear.reset(Vector::Ones(3), bad);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected && linear.state().isZero() && linear.covariance().isIdentity(),
          "Unrelated large variance does not mask an invalid covariance at reset");
}

void test_invalid_and_failed_prediction() {
    const auto model = [](const Vector& x, const Vector& u) {
        return scalar(u(0) > 0.0 ? 1e200 * x(0) : x(0));
    };
    const NonlinearDiscreteSystem system{1, 1, 0, 0.1, model, {}};
    UnscentedKalmanFilter filter(system, variance(0.0), Matrix(), scalar(2.0), variance(0.5));
    const auto failed = filter.predict(scalar(1.0));
    check(failed.status == NumericalStatus::numerical_failure, "Overflowing covariance fails");
    check(filter.state()(0) == 2.0 && filter.covariance()(0, 0) == 0.5,
          "Failed prediction preserves estimate");
    check(filter.predict(scalar(0.0)).complete(), "Prediction retry");
    check(filter.correct(Vector(), scalar(0.0)).complete(), "Zero-dimensional measurement");
    bool threw = false;
    try {
        filter.reset(scalar(3.0), variance(-1.0));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw && filter.state()(0) == 2.0, "Invalid reset preserves state");

    threw = false;
    try {
        filter.predict(scalar(std::numeric_limits<double>::quiet_NaN()));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw && filter.state()(0) == 2.0, "Invalid input preserves estimate");
}

void test_sigma_basis_and_retry() {
    Matrix prior(3, 3);
    prior << 0.41, 0.054, 0.03, 0.054, 0.76, -0.07, 0.03, -0.07, 1.55;
    const Matrix noise = 0.04 * Matrix::Identity(2, 2);
    const Matrix process = 0.01 * Matrix::Identity(3, 3);
    const Vector initial = (Vector(3) << 0.3, -0.2, 0.1).finished();
    const Vector measurement = (Vector(2) << 0.2, -0.05).finished();
    const Vector input;
    std::vector<Vector> sampled;
    bool overflow = false;
    const NonlinearDiscreteSystem system{
        3, 0, 2, 0.1,
        [&](const Vector& x, const Vector&) -> Vector {
            sampled.push_back(x);
            if (overflow)
                return 1e200 * x;
            Vector y(3);
            y << 0.7 * x(0) + 0.12 * x(1) * x(2), 0.6 * x(1) + 0.04 * x(0) * x(2),
                 0.65 * x(2) + 0.07 * x(0) * x(1);
            return y;
        },
        [](const Vector& x, const Vector&) -> Vector {
            Vector y(2);
            y << x(0) + 0.1 * x(1) * x(2), 0.8 * x(2) + 0.2 * x(0);
            return y;
        }};
    const UnscentedKalmanFilterOptions options{0.51, 2.0, 0.0};
    UnscentedKalmanFilter filter(system, process, noise, initial, prior, options);
    const auto verify_sigma_basis = [&](const Vector& center, const Matrix& covariance) {
        const Vector scale = covariance.diagonal().cwiseSqrt();
        const Vector inverse = scale.cwiseInverse();
        Matrix normal = inverse.asDiagonal() * covariance * inverse.asDiagonal();
        normal.diagonal().setOnes();
        const Matrix root = scale.asDiagonal() * Matrix(Eigen::LLT<Matrix>(normal).matrixL());
        const Matrix offsets = (options.alpha * std::sqrt(3.0)) * root;
        check(sampled.size() == 7 && (sampled[0].array() == center.array()).all(),
              "Nonlinear transform starts with the center point");
        for (Eigen::Index i = 0; i < 3; ++i) {
            const auto upper = static_cast<std::size_t>(2 * i + 1);
            check((sampled[upper].array() == (center + offsets.col(i)).array()).all() &&
                      (sampled[upper + 1].array() == (center - offsets.col(i)).array()).all(),
                  "Prediction preserves the lower-triangular sigma basis and order");
        }
    };
    check(filter.predict(input).complete(), "Initial prediction");
    verify_sigma_basis(initial, prior);
    const Vector predicted = filter.state();
    const Matrix predicted_covariance = filter.covariance();

    Matrix invalid = predicted_covariance;
    invalid(1, 0) = invalid(0, 1) = 2.0;
    bool rejected = false;
    try {
        filter.reset(Vector::Zero(3), invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Invalid reset rejects the candidate covariance");
    overflow = true;
    check(filter.predict(input).status == NumericalStatus::numerical_failure,
          "Invalid prediction does not commit its covariance");
    overflow = false;
    check(filter.state().isApprox(predicted, 0.0) &&
              filter.covariance().isApprox(predicted_covariance, 0.0),
          "Failed reset and prediction retain the accepted estimate");
    UnscentedKalmanFilter fresh(system, process, noise, predicted, predicted_covariance, options);
    check(filter.correct(measurement, input).complete() && fresh.correct(measurement, input).complete(),
          "Correction succeeds after failed updates");
    check(filter.state().isApprox(fresh.state(), 1e-14) &&
              filter.covariance().isApprox(fresh.covariance(), 1e-14),
          "Retry equals a fresh filter initialized from the accepted estimate");

    prior(0, 1) += 1e-13;
    const Matrix symmetric_prior = 0.5 * prior + 0.5 * prior.transpose();
    filter.reset(initial, prior);
    sampled.clear();
    check(filter.predict(input).complete(), "Prediction after a valid replacement covariance");
    verify_sigma_basis(initial, symmetric_prior);

    const Vector direction = (Vector(3) << 0.4, -0.2, 0.3).finished();
    const Matrix rank_one = direction * direction.transpose();
    filter.reset(initial, rank_one);
    fresh.reset(initial, rank_one);
    check(filter.predict(input).complete() && fresh.predict(input).complete(),
          "Prediction after replacing a positive definite covariance with a rank-one covariance");
    check(filter.state().isApprox(fresh.state(), 1e-14) &&
              filter.covariance().isApprox(fresh.covariance(), 1e-14),
          "Rank-deficient reset selects the same sigma points as a fresh filter");
}

void test_subnormal_variance_is_retained() {
    double signed_radius = 0.0;
    const NonlinearDiscreteSystem system{
        1, 0, 0, 1.0,
        [&](const Vector& state, const Vector&) -> Vector {
            signed_radius = state(0);
            return state;
        }, {}};
    const double tiny = std::numeric_limits<double>::denorm_min();
    UnscentedKalmanFilter filter(system, variance(0.0), Matrix(), scalar(0.0), variance(tiny));
    check(filter.covariance()(0, 0) == tiny, "Symmetrization retains a subnormal diagonal variance");
    check(filter.predict(Vector()).complete() && signed_radius < 0.0 &&
              filter.covariance()(0, 0) == tiny,
          "Positive subnormal variance generates nonzero sigma offsets and survives summation");
}

void test_negative_covariance_adjustment() {
    const auto square = [](const Vector& x, const Vector&) { return scalar(x(0) * x(0)); };
    const NonlinearDiscreteSystem system{1, 0, 0, 0.1, square, {}};
    UnscentedKalmanFilter stable(system, variance(0.02), Matrix(), scalar(0.6),
                                variance(0.35), {0.5, 0.0, 0.0});
    const auto predicted = stable.predict(Vector());
    check(predicted.complete(), "A negative central adjustment can produce a valid covariance");
    near(predicted.state(0), 0.6 * 0.6 + 0.35, 1e-14, "Negative-adjustment mean");
    near(predicted.covariance(0, 0), 4.0 * 0.6 * 0.6 * 0.35 + 0.02, 1e-14,
         "The negative central adjustment is applied to the covariance");

    UnscentedKalmanFilter invalid(system, variance(0.0), Matrix(), scalar(0.0),
                                  variance(0.5), {0.5, 0.0, -0.75});
    check(invalid.predict(Vector()).status == NumericalStatus::numerical_failure,
          "A negative transformed variance still fails covariance validation");
    check(invalid.state()(0) == 0.0 && invalid.covariance()(0, 0) == 0.5,
          "An indefinite transformed covariance preserves the prior estimate");
}

void test_centered_signed_covariance() {
    // At a zero-mean scalar quadratic map the UT covariance is
    // amplitude^2 * (beta + alpha^2 * kappa).
    for (double alpha : {1.0, 0.5, 0.25}) {
        for (double amplitude : {1.0, 1e8, 0x1p600}) {
            const auto square = [amplitude](const Vector& x, const Vector&) {
                return scalar(amplitude * x[0] * x[0]);
            };
            const NonlinearDiscreteSystem system{1, 0, 0, 1.0, square, {}};
            for (double noise : {0.0, 0x1p-100}) {
                UnscentedKalmanFilter filter(system, variance(noise), Matrix(), scalar(0.0),
                                             variance(1.0), {alpha, 0.0, 0.0});
                const auto predicted = filter.predict(Vector());
                check(predicted.complete(), "Identical transformed outer points are valid");
                near(predicted.state[0] / amplitude, 1.0, 2e-14, "Identical outer-point mean");
                check(predicted.covariance(0, 0) == noise,
                      "Identical outer points preserve exactly zero variance and added process noise");
            }
        }
    }

    struct TinyBeta { double amplitude, beta, covariance; };
    for (const auto& fixture : {TinyBeta{1.0, 0x1p-60, 0x1p-60},
                                TinyBeta{0x1p600, 0x1p-300, 0x1p900}}) {
        const auto square = [&fixture](const Vector& x, const Vector&) {
            return scalar(fixture.amplitude * x[0] * x[0]);
        };
        const NonlinearDiscreteSystem system{1, 0, 0, 1.0, square, {}};
        UnscentedKalmanFilter tiny(system, variance(0.0), Matrix(), scalar(0.0), variance(1.0),
                                  {0.5, fixture.beta, 0.0});
        const auto predicted = tiny.predict(Vector());
        check(predicted.complete(), "Small positive beta does not disappear in subtractive adjustment");
        near(predicted.state[0] / fixture.amplitude, 1.0, 2e-14, "Small-beta mean");
        near(predicted.covariance(0, 0) / fixture.covariance, 1.0, 3e-14,
             "Small-beta covariance in its own units");
    }

    const auto square = [](const Vector& x, const Vector&) { return scalar(x[0] * x[0]); };
    const auto mixed = [](const Vector& x, const Vector&) { return scalar(2.0 * x[0] + x[0] * x[0]); };
    const NonlinearDiscreteSystem system{1, 0, 0, 1.0, square, {}};
    UnscentedKalmanFilter positive_kappa(system, variance(0.0), Matrix(), scalar(0.0),
                                         variance(1.0), {0.5, 0.0, 2.0});
    const auto positive = positive_kappa.predict(Vector());
    check(positive.complete(), "Positive outer-direction weight");
    near(positive.covariance(0, 0), 0.5, 1e-14, "Kappa-dependent quadratic variance");

    const NonlinearDiscreteSystem signed_system{1, 0, 0, 1.0, mixed, {}};
    UnscentedKalmanFilter signed_valid(signed_system, variance(0.0), Matrix(), scalar(0.0),
                                       variance(1.0), {1.0, 0.0, -0.5});
    const auto signed_prediction = signed_valid.predict(Vector());
    check(signed_prediction.complete(), "A negative mean-direction term can yield a PSD result");
    near(signed_prediction.covariance(0, 0), 3.5, 2e-14,
         "Retain the negative covariance contribution");

    for (double beta : {std::nextafter(0.125, 0.0), 0.125, std::nextafter(0.125, 1.0)}) {
        UnscentedKalmanFilter boundary(system, variance(0.0), Matrix(), scalar(0.0),
                                        variance(1.0), {0.5, beta, -0.5});
        const auto prediction = boundary.predict(Vector());
        const double expected = beta - 0.125;
        if (expected < 0.0) {
            check(prediction.status == NumericalStatus::numerical_failure &&
                      boundary.state()[0] == 0.0 && boundary.covariance()(0, 0) == 1.0,
                  "A genuinely negative near-zero variance is not rounded away or clipped");
        } else {
            check(prediction.complete(), "Zero or positive near-cancellation variance");
            if (expected == 0.0) {
                check(prediction.covariance(0, 0) == 0.0, "Exact signed coefficient cancellation");
            } else {
                near(prediction.covariance(0, 0) / expected, 1.0, 3e-14,
                     "Preserve the small positive signed-weight result");
            }
        }
    }

    // Three identical outer-point images also exercise a non-square spread.
    const NonlinearDiscreteSystem multivariate{3, 0, 0, 1.0,
        [](const Vector& x, const Vector&) { return Vector::Constant(3, x.squaredNorm()); }, {}};
    UnscentedKalmanFilter many(multivariate, Matrix::Zero(3, 3), Matrix(), Vector::Zero(3),
                                Matrix::Identity(3, 3), {0.7, 0.0, 0.0});
    const auto many_result = many.predict(Vector());
    check(many_result.complete() && many_result.covariance.isZero(0.0),
          "Coincident outer images have zero covariance in three dimensions");
    check((many_result.state.array() - 3.0).abs().maxCoeff() < 3e-14,
          "Three-dimensional quadratic moment");

    // A flat transformed measurement still admits a correction when R>0,
    // but no fictitious information; with R=0 the innovation is truly singular.
    const NonlinearDiscreteSystem measurement_system{1, 0, 1, 1.0, square, square};
    for (double noise : {1e-20, 0.0}) {
        UnscentedKalmanFilter filter(measurement_system, variance(0.0), variance(noise),
                                     scalar(0.0), variance(1.0), {1.0, 0.0, 0.0});
        const auto correction = filter.correct(scalar(1.0), Vector());
        check(correction.complete() == (noise > 0.0) &&
                  filter.state()[0] == 0.0 && filter.covariance()(0, 0) == 1.0,
              "Zero transformed measurement covariance does not invent information or jitter");
    }
}

void test_exact_zero_center_mean_weight() {
    // At c=n the mean assigns zero weight to the mapped center. A very large
    // central image is legal and must not erase the distinct outer images.
    for (double spike : {0x1p54, -0x1p54, std::numeric_limits<double>::max()}) {
        const auto map = [spike](const Vector& x, const Vector&) -> Vector {
            return scalar(x(0) == 0.0 ? spike : x(0));
        };
        const NonlinearDiscreteSystem system{1, 0, 1, 1.0, map, map};
        UnscentedKalmanFilter predict(system, variance(0.0), variance(1.0), scalar(0.0),
                                      variance(1.0), {1.0, 0.0, 0.0});
        const auto a = predict.predict(Vector());
        check(a.complete(), "Zero central mean/covariance weight accepts a huge central image");
        near(a.state(0), 0.0, 2e-15, "Outer-only prediction mean");
        near(a.covariance(0, 0), 1.0, 2e-15, "Outer-only prediction covariance");
        UnscentedKalmanFilter correct(system, variance(0.0), variance(1.0), scalar(0.0),
                                       variance(1.0), {1.0, 0.0, 0.0});
        const auto b = correct.correct(scalar(1.0), Vector());
        check(b.complete(), "Outer-only correction completes");
        near(b.state(0), 0.5, 2e-15, "Outer-only cross covariance");
        near(b.covariance(0, 0), 0.5, 3e-15, "Outer-only posterior covariance");
    }

    // Default beta contributes covariance but not mean. A tiny beta can also
    // contribute a finite nonzero variance despite beta-alpha^2 rounding to -1.
    for (auto beta : {0x1p-60, 2.0}) {
        const double spike = beta < 1.0 ? 0x1p30 : 0x1p54;
        const auto map = [spike](const Vector& x, const Vector&) {
            return scalar(x(0) == 0.0 ? spike : x(0));
        };
        const NonlinearDiscreteSystem system{1, 0, 1, 1.0, map, map};
        const double covariance = 1.0 + beta * spike * spike;
        UnscentedKalmanFilter predict(system, variance(0.0), variance(1.0), scalar(0.0),
                                      variance(1.0), {1.0, beta, 0.0});
        const auto a = predict.predict(Vector());
        check(a.complete(), "Positive central covariance weight preserved");
        near(a.state(0), 0.0, 2e-15, "Central covariance weight does not change outer mean");
        near(a.covariance(0, 0) / covariance, 1.0, 3e-15,
             "Separate outer and positive central covariance");
        UnscentedKalmanFilter correct(system, variance(0.0), variance(1.0), scalar(0.0),
                                       variance(1.0), {1.0, beta, 0.0});
        const auto b = correct.correct(scalar(1.0), Vector());
        check(b.complete(), "Positive central covariance measurement correction completes");
        const double gain = 1.0 / (covariance + 1.0);
        near(b.state(0) / gain, 1.0, 4e-15,
             "Nonzero outer cross covariance survives huge central image");
        near(b.covariance(0, 0), 1.0 - gain, 4e-15,
             "Central covariance noise enters innovation but not cross term");
    }

    // Zero central mean weight is not restricted to the default alpha/kappa.
    const double spike = 0x1p30;
    const auto map = [spike](const Vector& x, const Vector&) {
        return scalar(x(0) == 0.0 ? spike : x(0));
    };
    const NonlinearDiscreteSystem nondefault{1,0,1,1.0,map,map};
    UnscentedKalmanFilter alternative(nondefault, variance(0.0), variance(1.0), scalar(0.0),
                                      variance(1.0), {0.5, 0.0, 3.0});
    const auto b = alternative.predict(Vector());
    check(b.complete(), "Non-default exact c=n");
    near(b.state(0), 0.0, 2e-15, "Alternative zero center mean");
    near(b.covariance(0,0) / (1.0 + 0.75 * spike * spike), 1.0, 3e-15,
         "Alternative central covariance weight equals 1-alpha^2+beta");

    // Rounded n+kappa is one in both cases, but nonzero kappa still
    // creates a positive or genuinely negative exact signed covariance term.
    const NonlinearDiscreteSystem square_system{1, 0, 0, 1.0,
        [](const Vector& x, const Vector&) { return scalar(x(0) * x(0)); }, {}};
    for (double kappa : {0x1p-60, -0x1p-60}) {
        UnscentedKalmanFilter near_zero(square_system, variance(0.0), Matrix(),
                                       scalar(0.0), variance(1.0), {1.0, 0.0, kappa});
        const auto result = near_zero.predict(Vector());
        if (kappa > 0) {
            check(result.complete(), "Tiny positive kappa must not be mistaken for exact c=n");
            near(result.covariance(0,0) / kappa, 1.0, 3e-15,
                 "Preserve tiny signed covariance despite rounded spread dimension");
        } else {
            check(!result.complete() && near_zero.state()(0) == 0.0 &&
                      near_zero.covariance()(0,0) == 1.0,
                  "Tiny genuinely negative covariance retains the prior");
        }
    }

    // The raw central difference between opposite extremes overflows.
    // Its tiny positive covariance-weight root leaves a finite contribution.
    const auto extreme_map = [](const Vector& x,const Vector&) {
        return scalar(x(0) == 0.0 ? -0x1p1023 : 0x1p1023);
    };
    const NonlinearDiscreteSystem extreme{1,0,0,1.0,extreme_map,{}};
    UnscentedKalmanFilter scaled(extreme, variance(0.0), Matrix(), scalar(0.0),
                                variance(1.0), {1.0, 0x1p-1030, 0.0});
    const auto q = scaled.predict(Vector());
    check(q.complete() && q.state(0) == 0x1p1023,
          "Tiny central covariance weight scales opposite-extreme difference");
    near(q.covariance(0,0) / 0x1p1018, 1.0, 2e-15,
         "Finite covariance after scaling overflowing unweighted center displacement");

    const NonlinearDiscreteSystem multivariate{3,0,0,1.0,
        [](const Vector& x,const Vector&) -> Vector {
            if (x.isZero(0.0))
                return Vector::Constant(3, 0x1p60);
            return x;
        },{}};
    UnscentedKalmanFilter multidim(multivariate, Matrix::Zero(3,3), Matrix(),
        Vector::Zero(3), Matrix::Identity(3,3), {1.0,0.0,0.0});
    const auto multi = multidim.predict(Vector());
    check(multi.complete() && multi.state.norm() < 3e-15 &&
              (multi.covariance - Matrix::Identity(3,3)).norm() < 4e-15,
          "Non-square spread equal-outer multivariate covariance");

    // Large signed outer values cancel, but two small outer samples still
    // contribute a finite centroid. Referencing to a huge first outer
    // without exact mean recovery would erase that centroid.
    const NonlinearDiscreteSystem cancelling{2,0,0,1.0,
        [](const Vector& x,const Vector&) -> Vector {
            const double y = x(0)>0.0?0x1p500 : (x(0)<0.0?-0x1p500 :
                             (x(1)>0.0?1.0 : (x(1)<0.0?2.0:0x1p600)));
            return Eigen::Vector2d(y, 0.0);
        },{}};
    UnscentedKalmanFilter cancel(cancelling, Matrix::Zero(2,2), Matrix(),
        Vector::Zero(2), Matrix::Identity(2,2), {1.0,0.0,0.0});
    const auto c = cancel.predict(Vector());
    check(c.complete(), "Signed outer cancellation with small nonzero centroid");
    near(c.state(0), 0.75, 2e-15, "Exact small mean after signed outer cancellation");
    near(c.covariance(0,0) / 0x1p999, 1.0, 3e-15, "Finite dominant outer variance");
}

// Independent scalar UT polynomial moments, across physical output units.
// For x~(0,P) at the three sigma points and f=d+a*x+b*x^2+c*x^3:
// mean=d+b*P; cross=P*(a+c*radius^2);
// covariance=P*(a+c*radius^2)^2+b^2*P^2*(beta+alpha^2*kappa).
void test_signed_polynomial_quadrature() {
    constexpr double prior = 0.75, b = 1.2, d = -0.4;
    for (double units : {0x1p-250, 1.0, 0x1p250}) {
        const double covariance_units = units * units;
        for (double alpha : {0.25, 0.6, 1.0}) {
            for (double kappa : {-0.5, 0.0, 1.25}) {
                for (double beta : {0.0, 0.25 * alpha * alpha, 2.0}) {
                    for (double a : {0.0, 1.3}) {
                        const double c = a == 0.0 ? 0.0 : 0.2;
                        const auto polynomial = [=](const Vector& x, const Vector&) {
                            return scalar(units * (d + x[0] * (a + x[0] * (b + c * x[0]))));
                        };
                        const NonlinearDiscreteSystem system{1, 0, 1, 1.0, polynomial, polynomial};
                        const double radius_squared = alpha * alpha * (1.0 + kappa) * prior;
                        const double effective_linear = a + c * radius_squared;
                        const double signed_term = b * b * prior * prior *
                                                   (beta + alpha * alpha * kappa);
                        const double mean = d + b * prior;
                        const double cross = prior * effective_linear;
                        const double variance_reference =
                            prior * effective_linear * effective_linear + signed_term;
                        const double noise = 3.0 + std::abs(signed_term);
                        UnscentedKalmanFilter prediction(system, variance(0.0),
                            variance(noise * covariance_units), scalar(0.0), variance(prior),
                            {alpha, beta, kappa});
                        const auto predicted = prediction.predict(Vector());
                        if (variance_reference < -1e-14) {
                            check(predicted.status == NumericalStatus::numerical_failure &&
                                      prediction.state()[0] == 0.0 &&
                                      prediction.covariance()(0, 0) == prior,
                                  "Negative polynomial UT covariance retains the prior");
                        } else {
                            check(predicted.complete(), "Analytic polynomial prediction completes");
                            near(predicted.state[0] / units, mean, 3e-13,
                                 "Analytic polynomial mean");
                            near(predicted.covariance(0, 0) / covariance_units,
                                 variance_reference, 3e-12, "Analytic signed polynomial variance");
                        }
                        // A fresh scalar correction has an independently known
                        // innovation covariance and cross term.
                        UnscentedKalmanFilter correction(system, variance(0.0),
                            variance(noise * covariance_units), scalar(0.0), variance(prior),
                            {alpha, beta, kappa});
                        const auto corrected = correction.correct(scalar(units * (mean + 0.4)),
                                                                    Vector());
                        const double innovation = variance_reference + noise;
                        check(corrected.complete(), "Analytic polynomial correction completes");
                        near(corrected.state[0], 0.4 * cross / innovation, 3e-13,
                             "Analytic signed polynomial correction state");
                        near(corrected.covariance(0, 0), prior - cross * cross / innovation, 3e-12,
                             "Analytic signed polynomial posterior covariance");
                    }
                }
            }
        }
    }
}

void test_guarded_covariance_downdate() {
    const auto identity = [](const Vector& x, const Vector&) { return x; };
    const NonlinearDiscreteSystem system{2, 0, 2, 1.0, identity, identity};
    Matrix covariance(2, 2);
    covariance << 2.0, 0.25, 0.25, 1.3;
    const Vector measurement = (Vector(2) << 0.2, -0.3).finished();
    const Matrix zero = Matrix::Zero(2, 2);
    for (double noise_ratio : {4.0, 1e-20}) {
        UnscentedKalmanFilter filter(system, zero, noise_ratio * covariance,
                                     Vector::Zero(2), covariance);
        const auto result = filter.correct(measurement, Vector());
        const double posterior_ratio = noise_ratio / (1.0 + noise_ratio);
        check(result.complete(), "Correlated measurement correction succeeds");
        check((result.state - measurement / (1.0 + noise_ratio)).stableNorm() < 2e-14,
              "Moderate and nearly exact measurements match the analytic state update");
        check((result.covariance / posterior_ratio - covariance).stableNorm() < 2e-11,
              "Correlated correction preserves posterior variance at both noise scales");
    }
}

} // namespace

int main() try {
    test_linear_reduction();
    test_quadratic_moments();
    test_multivariate_quadratic_transform();
    test_covariance_limits();
    test_positive_definite_fast_path_preserves_spectral_fallback();
    test_sigma_resolution_and_scaling();
    test_covariance_validation_across_units();
    test_invalid_and_failed_prediction();
    test_sigma_basis_and_retry();
    test_subnormal_variance_is_retained();
    test_negative_covariance_adjustment();
    test_centered_signed_covariance();
    test_exact_zero_center_mean_weight();
    test_signed_polynomial_quadrature();
    test_guarded_covariance_downdate();
} catch (const std::exception& error) {
    std::fprintf(stderr, "UKF test failure: %s\n", error.what());
    return 1;
}

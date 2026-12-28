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
    check(filter.predict(Vector()).complete() && signed_radius < 0.0,
          "Positive subnormal variance generates nonzero sigma offsets");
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
    test_guarded_covariance_downdate();
} catch (const std::exception& error) {
    std::fprintf(stderr, "UKF test failure: %s\n", error.what());
    return 1;
}

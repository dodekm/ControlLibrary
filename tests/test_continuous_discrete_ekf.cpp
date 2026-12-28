#include <control_library/continuous_discrete_ekf.hpp>
#include <control_library/statistics.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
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
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

struct ScalarLinearMap {
    double state_coefficient;
    double input_coefficient;

    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(double, const Eigen::VectorX<Scalar>& x,
                                      const Eigen::VectorX<Scalar>& u,
                                      const Eigen::VectorX<Scalar>&) const {
        Eigen::VectorX<Scalar> result(1);
        result(0) = state_coefficient * x(0) + input_coefficient * u(0);
        return result;
    }
};

TimedContinuousSystem affine_fixture() {
    const auto dynamics = make_automatic_model_map(ScalarLinearMap{-2.0, 3.0});
    const auto output = make_automatic_model_map(ScalarLinearMap{1.0, 0.1});
    return {1, 1, 0, 1, dynamics, output};
}

void test_linear_reduction() {
    const auto model = affine_fixture();
    ContinuousDiscreteEkf filter(model, variance(0.2), variance(0.3), 0.0, scalar(0.6),
                                 variance(0.4));
    TimedOdeOptions options;
    options.absolute_tolerance = 1e-12;
    options.relative_tolerance = 1e-11;
    const auto prediction = filter.predict_to(0.25, scalar(0.5), options);
    check(prediction.complete() && prediction.accepted_steps > 0, "Continuous-discrete prediction");
    const double transition = std::exp(-0.5);
    const double x = transition * 0.6 + 0.75 * (1 - transition);
    const double p = 0.4 * std::exp(-1) + 0.05 * (1 - std::exp(-1));
    near(filter.state()(0), x, 2e-11, "Analytical state prediction");
    near(filter.covariance()(0, 0), p, 2e-11, "Analytical covariance prediction");

    const double residual = 0.8 - x - 0.05;
    const auto posterior = filter.correct(0.25, scalar(0.8), scalar(0.5));
    check(posterior.complete() && posterior.innovation.has_value(), "Sampled correction");
    const double innovation_variance = p + 0.3;
    near(posterior.innovation->residual(0), residual, 2e-11, "Correct held actuator feedthrough");
    near(posterior.innovation->covariance(0, 0), innovation_variance, 2e-11,
         "Innovation covariance");
    near(posterior.innovation->normalized_squared, residual * residual / innovation_variance, 2e-11,
         "NIS against exact scalar formula");
    const double log_likelihood = -0.5 * (std::log(2 * std::acos(-1.0) * innovation_variance) +
                                          residual * residual / innovation_variance);
    near(posterior.innovation->log_likelihood, log_likelihood, 2e-11,
         "Innovation Gaussian log-likelihood");
    near(filter.state()(0), x + p * residual / innovation_variance, 2e-11, "Posterior state");
    near(filter.covariance()(0, 0), 0.3 * p / innovation_variance, 2e-11, "Posterior covariance");
}

void test_correlated_dense_measurement_correction() {
    Matrix measurement_map(2, 3), direct(2, 1), prior_factor(3, 3), noise_factor(2, 2);
    measurement_map << 1.0, -0.2, 0.4, 0.3, 0.8, -0.5;
    direct << 0.15, -0.08;
    prior_factor << 0.8, 0.0, 0.0, 0.2, 0.65, 0.0, -0.1, 0.12, 0.5;
    noise_factor << 0.35, 0.0, -0.08, 0.28;
    const Matrix prior = prior_factor * prior_factor.transpose();
    const Matrix noise = noise_factor * noise_factor.transpose();
    const Vector initial = (Vector(3) << 0.4, -0.25, 0.6).finished();
    const Vector input = scalar(0.35);
    const Vector residual = (Vector(2) << 0.12, -0.07).finished();

    TimedContinuousSystem model;
    model.state_dimension = 3;
    model.input_dimension = 1;
    model.output_dimension = 2;
    model.dynamics.value = [](double, const Vector& state, const Vector& input,
                              const Vector&) {
        return -0.2 * state + 0.03 * input(0) * Vector::Ones(3);
    };
    model.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{-0.2 * Matrix::Identity(3, 3), Matrix::Constant(3, 1, 0.03),
                             Matrix(3, 0)};
    };
    model.output.value = [measurement_map, direct](double, const Vector& state, const Vector& input,
                                                   const Vector&) {
        return measurement_map * state + direct * input;
    };
    model.output.jacobian = [measurement_map, direct](double, const Vector&, const Vector&,
                                                      const Vector&) {
        return ModelJacobian{measurement_map, direct, Matrix(2, 0)};
    };

    const Vector measurement = measurement_map * initial + direct * input + residual;
    ContinuousDiscreteEkf filter(model, Matrix::Zero(3, 3), noise, 0.0, initial, prior);
    const auto posterior = filter.correct(0.0, measurement, input);
    check(posterior.complete() && posterior.innovation.has_value(),
          "Correlated dense correction completes and returns diagnostics");

    const Matrix cross = prior * measurement_map.transpose();
    const Matrix innovation_covariance = measurement_map * cross + noise;
    const Eigen::LDLT<Matrix> factorization(innovation_covariance);
    check(factorization.info() == Eigen::Success,
          "Independent innovation covariance reference is positive definite");
    const Matrix gain = factorization.solve(cross.transpose()).transpose();
    const Vector expected_state = initial + gain * residual;
    const Matrix joseph_left = Matrix::Identity(3, 3) - gain * measurement_map;
    Matrix expected_covariance = joseph_left * prior * joseph_left.transpose() +
                                 gain * noise * gain.transpose();
    expected_covariance = 0.5 * (expected_covariance + expected_covariance.transpose());
    const Vector whitened = factorization.solve(residual);
    const double expected_nis = residual.dot(whitened);
    const double expected_log_likelihood =
        -0.5 * (2.0 * std::log(2.0 * std::acos(-1.0)) +
                factorization.vectorD().array().log().sum() + expected_nis);

    check((posterior.estimate.state - expected_state).stableNorm() /
                  (1.0 + expected_state.stableNorm()) < 2e-12,
          "Dense correlated correction matches independent posterior state");
    const double covariance_error =
        (posterior.estimate.covariance - expected_covariance).stableNorm() /
        (1.0 + expected_covariance.stableNorm());
    if (covariance_error >= 2e-12)
        throw std::runtime_error("Dense correlated correction covariance relative error is " +
                                 std::to_string(covariance_error));
    check((posterior.innovation->covariance - innovation_covariance).stableNorm() < 2e-13 &&
              (posterior.innovation->residual - residual).norm() < 1e-14 &&
              std::abs(posterior.innovation->normalized_squared - expected_nis) < 2e-12 &&
              std::abs(posterior.innovation->log_likelihood - expected_log_likelihood) < 2e-12,
          "Innovation covariance, residual, NIS, and log likelihood match the reference");
    const Eigen::SelfAdjointEigenSolver<Matrix> covariance_spectrum(posterior.estimate.covariance);
    check((posterior.estimate.covariance - posterior.estimate.covariance.transpose()).norm() < 1e-13 &&
              covariance_spectrum.info() == Eigen::Success &&
              covariance_spectrum.eigenvalues().minCoeff() >= -1e-12,
          "Corrected covariance is symmetric positive semidefinite");

    const Vector retained_state = filter.state();
    const Matrix retained_covariance = filter.covariance();
    Vector invalid_measurement = measurement;
    invalid_measurement(0) = std::numeric_limits<double>::quiet_NaN();
    bool rejected = false;
    try {
        (void)filter.correct(0.0, invalid_measurement, input);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected && (filter.state() - retained_state).norm() == 0.0 &&
              (filter.covariance() - retained_covariance).norm() == 0.0,
          "Invalid correction preserves the last valid estimate and covariance");
}

void test_large_state_repeated_correction_workspace() {
    constexpr Eigen::Index n = 64;
    constexpr Eigen::Index m = 32;
    Matrix measurement_map(m, n);
    for (Eigen::Index row = 0; row < m; ++row) {
        for (Eigen::Index column = 0; column < n; ++column) {
            measurement_map(row, column) =
                0.015 * std::cos(0.13 * static_cast<double>((row + 1) * (column + 2))) +
                (column == row ? 0.2 : 0.0);
        }
    }

    Matrix prior_factor = Matrix::Zero(n, n);
    Matrix noise_factor = Matrix::Zero(m, m);
    for (Eigen::Index row = 0; row < n; ++row) {
        prior_factor(row, row) = 0.7 + 0.002 * static_cast<double>(row);
        for (Eigen::Index column = 0; column < row; ++column) {
            prior_factor(row, column) =
                0.002 * std::sin(0.11 * static_cast<double>(row + 2 * column + 1));
        }
    }
    for (Eigen::Index row = 0; row < m; ++row) {
        noise_factor(row, row) = 0.45 + 0.003 * static_cast<double>(row);
        for (Eigen::Index column = 0; column < row; ++column) {
            noise_factor(row, column) =
                0.008 * std::cos(0.17 * static_cast<double>(row + 3 * column + 1));
        }
    }
    const Matrix initial_covariance = prior_factor * prior_factor.transpose();
    const Matrix noise = noise_factor * noise_factor.transpose();
    Vector initial_state = Vector::LinSpaced(n, -0.2, 0.2);

    bool use_overflowing_map = false;
    TimedContinuousSystem model;
    model.state_dimension = n;
    model.input_dimension = 0;
    model.output_dimension = m;
    model.dynamics.value = [](double, const Vector& state, const Vector&, const Vector&) {
        return Vector::Zero(state.size());
    };
    model.dynamics.jacobian = [](double, const Vector& state, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Zero(state.size(), state.size()), Matrix(state.size(), 0),
                             Matrix(state.size(), 0)};
    };
    model.output.value = [&measurement_map, &use_overflowing_map, m, n](
                             double, const Vector& state, const Vector&, const Vector&) {
        if (!use_overflowing_map) {
            Vector output = measurement_map * state;
            return output;
        }
        Matrix overflowing_map = Matrix::Zero(m, n);
        overflowing_map(0, 0) = 1e200;
        Vector output = overflowing_map * state;
        return output;
    };
    model.output.jacobian = [&measurement_map, &use_overflowing_map, m](
                                double, const Vector&, const Vector&, const Vector&) {
        Matrix output_map = measurement_map;
        if (use_overflowing_map) {
            output_map.setZero();
            output_map(0, 0) = 1e200;
        }
        return ModelJacobian{std::move(output_map), Matrix(m, 0), Matrix(m, 0)};
    };

    ContinuousDiscreteEkf filter(model, Matrix::Zero(n, n), noise, 0.0, initial_state,
                                 initial_covariance);
    Vector reference_state = initial_state;
    Matrix reference_covariance = initial_covariance;
    struct ReferenceCorrection {
        Matrix innovation_covariance;
        double normalized_squared;
        double log_likelihood;
    };
    const auto apply_reference_correction = [&](const Vector& residual) {
        const Matrix cross = reference_covariance * measurement_map.transpose();
        const Matrix innovation_covariance = measurement_map * cross + noise;
        const Eigen::LDLT<Matrix> factorization(innovation_covariance);
        check(factorization.info() == Eigen::Success,
              "Independent large-state innovation covariance reference factors");
        const Matrix gain = factorization.solve(cross.transpose()).transpose();
        const Matrix joseph_left = Matrix::Identity(n, n) - gain * measurement_map;
        reference_state += gain * residual;
        reference_covariance = joseph_left * reference_covariance * joseph_left.transpose() +
                               gain * noise * gain.transpose();
        reference_covariance =
            0.5 * (reference_covariance + reference_covariance.transpose());
        const double normalized_squared = residual.dot(factorization.solve(residual));
        const double log_determinant = factorization.vectorD().array().log().sum();
        const double log_likelihood =
            -0.5 * (static_cast<double>(m) * std::log(2.0 * std::acos(-1.0)) +
                    log_determinant + normalized_squared);
        return ReferenceCorrection{innovation_covariance, normalized_squared, log_likelihood};
    };

    const Vector empty_input(0);
    for (int step = 0; step < 3; ++step) {
        Vector residual(m);
        for (Eigen::Index row = 0; row < m; ++row) {
            residual(row) = 0.03 * std::sin(0.4 * static_cast<double>(step + 1) +
                                            0.19 * static_cast<double>(row));
        }
        const auto expected = apply_reference_correction(residual);
        const Vector measurement = measurement_map * filter.state() + residual;
        const auto actual = filter.correct(0.0, measurement, empty_input);
        check(actual.complete() && actual.innovation.has_value(),
              "Repeated large-state correction completes and returns diagnostics");
        check((actual.estimate.state - reference_state).stableNorm() /
                      (1.0 + reference_state.stableNorm()) < 2e-11 &&
                  (actual.estimate.covariance - reference_covariance).stableNorm() /
                          (1.0 + reference_covariance.stableNorm()) <
                      3e-11,
              "Repeated large-state correction matches independent Joseph references");
        const Matrix& actual_covariance = actual.estimate.covariance;
        const double symmetry_error =
            (actual_covariance - actual_covariance.transpose()).stableNorm() /
            (1.0 + actual_covariance.stableNorm());
        check((actual.innovation->covariance - expected.innovation_covariance).stableNorm() /
                      (1.0 + expected.innovation_covariance.stableNorm()) < 2e-12 &&
                  (actual.innovation->residual - residual).stableNorm() < 2e-12 &&
                  std::abs(actual.innovation->normalized_squared - expected.normalized_squared) <
                      2e-11 &&
                  std::abs(actual.innovation->log_likelihood - expected.log_likelihood) < 2e-11 &&
                  symmetry_error < 2e-14,
              "Large-state innovation, likelihood, and symmetry match independent references");
    }

    const Eigen::SelfAdjointEigenSolver<Matrix> covariance_spectrum(filter.covariance());
    check(covariance_spectrum.info() == Eigen::Success &&
              covariance_spectrum.eigenvalues().minCoeff() >= -1e-12,
          "Repeated large-state correction preserves a positive-semidefinite covariance");

    const Vector retained_state = filter.state();
    const Matrix retained_covariance = filter.covariance();
    use_overflowing_map = true;
    const auto failed = filter.correct(0.0, Vector::Zero(m), empty_input);
    check(failed.estimate.status == NumericalStatus::numerical_failure &&
              !failed.innovation.has_value() && filter.state() == retained_state &&
              filter.covariance() == retained_covariance,
          "Nonfinite large-state correction preserves the last valid estimate");

    use_overflowing_map = false;
    Vector retry_residual = Vector::Constant(m, -0.015);
    const auto retry_expected = apply_reference_correction(retry_residual);
    const auto retry = filter.correct(0.0, measurement_map * filter.state() + retry_residual,
                                      empty_input);
    check(retry.complete() && retry.innovation.has_value() &&
              (retry.estimate.state - reference_state).stableNorm() /
                      (1.0 + reference_state.stableNorm()) < 2e-11 &&
              (retry.estimate.covariance - reference_covariance).stableNorm() /
                      (1.0 + reference_covariance.stableNorm()) <
                  3e-11 &&
              (retry.innovation->covariance - retry_expected.innovation_covariance).stableNorm() /
                      (1.0 + retry_expected.innovation_covariance.stableNorm()) < 2e-12 &&
              std::abs(retry.innovation->normalized_squared - retry_expected.normalized_squared) <
                  2e-11 &&
              std::abs(retry.innovation->log_likelihood - retry_expected.log_likelihood) < 2e-11,
          "Persistent workspace remains usable after a failed correction");
}

void test_time_varying_input_and_atomic_failure() {
    ContinuousDiscreteEkf held_input_filter(affine_fixture(), variance(0.2), variance(0.3), 0,
                                            scalar(0.6), variance(0.4));
    ContinuousDiscreteEkf callback_filter(affine_fixture(), variance(0.2), variance(0.3), 0,
                                          scalar(0.6), variance(0.4));
    const Vector constant_input = scalar(0.5);
    const auto held_input_result = held_input_filter.predict_to(1.0, constant_input);
    const auto callback_result = callback_filter.predict_to(
        1.0, TimedInput{[constant_input](double) { return constant_input; }});
    check(held_input_result.complete() && callback_result.complete() &&
              held_input_result.timestamp == callback_result.timestamp &&
              held_input_result.accepted_steps == callback_result.accepted_steps &&
              held_input_result.rejected_steps == callback_result.rejected_steps &&
              held_input_result.estimate.state.isApprox(callback_result.estimate.state, 1e-14) &&
              held_input_result.estimate.covariance.isApprox(
                  callback_result.estimate.covariance, 1e-14),
          "Held and constant callback inputs produce the same EKF prediction");

    ContinuousDiscreteEkf filter(affine_fixture(), variance(0.2), variance(0.3), 0, scalar(0.6),
                                 variance(0.4));
    TimedOdeOptions stopped;
    stopped.initial_step = 0.001;
    stopped.maximum_steps = 1;
    const auto failure = filter.predict_to(1.0, scalar(0.5), stopped);
    check(!failure.complete() && filter.time() == 0 && filter.state()(0) == 0.6 &&
              filter.covariance()(0, 0) == 0.4,
          "Incomplete propagation must leave the estimate unchanged");

    const auto accepted = filter.predict_to(1.0, TimedInput{[](double t) { return scalar(t); }});
    check(accepted.complete(), "Timed input integrated");
    // Solution of x' + 2x = 3t is 1.5t - 0.75 + 1.35 exp(-2t).
    near(filter.state()(0), 0.75 + 1.35 * std::exp(-2), 3e-8, "Time-varying input reference");

    ContinuousDiscreteEkf throwing_filter(affine_fixture(), variance(0.2), variance(0.3), 0,
                                          scalar(0.6), variance(0.4));
    const auto callback_failure = throwing_filter.predict_to(
        1.0, TimedInput{[](double) -> Vector { throw std::runtime_error("input callback failure"); }});
    check(callback_failure.estimate.status == NumericalStatus::numerical_failure &&
              throwing_filter.time() == 0.0 && throwing_filter.state()(0) == 0.6 &&
              throwing_filter.covariance()(0, 0) == 0.4,
          "A throwing time-varying input retains the prior EKF estimate");
    check(throwing_filter.predict_to(1.0, scalar(0.5)).complete(),
          "A held-input retry remains usable after callback failure");

    bool rejected = false;
    try {
        filter.correct(0.9, scalar(1), scalar(0.9));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Out-of-sequence measurement rejected");
    constexpr double time = 1e16;
    ContinuousDiscreteEkf far_future(affine_fixture(), variance(0.2), variance(0.3), time,
                                     scalar(0.0), variance(0.4));
    rejected = false;
    try {
        far_future.correct(std::nextafter(time, 2 * time), scalar(2), scalar(0.0));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected && far_future.time() == time && far_future.state()(0) == 0 &&
              far_future.covariance()(0, 0) == 0.4,
          "The next representable timestamp still requires prediction");
}

void test_discrete_covariance_propagation() {
    // A nonzero coupling of 2^-700 becomes significant after state scaling.
    // In the diagonal case the smaller transition times P(0,1) underflows,
    // yet the complete transformed covariance is finite on both coordinates.
    Matrix initial(2, 2);
    initial << 0x1p-1000, 0x1p-700, 0x1p-700, 1.0;
    Matrix dynamics = Matrix::Zero(2, 2);
    dynamics.diagonal() << 0x1p500, 0x1p-450;
    const auto model = [](const Matrix& transition) {
        return DiscreteStateSpace{transition, Matrix(2, 0), Matrix(0, 2), Matrix(0, 0), 1.0};
    };
    KalmanFilter calibrated(model(dynamics), Matrix::Zero(2, 2), Matrix(), Vector::Zero(2),
                            initial);
    const auto predicted = calibrated.predict(Vector());
    check(predicted.complete() && predicted.covariance(0, 0) == 1.0 &&
              predicted.covariance(0, 1) == 0x1p-650 && predicted.covariance(1, 0) == 0x1p-650 &&
              predicted.covariance(1, 1) == 0x1p-900,
          "Recover representable cross-covariance under different state scales");

    Matrix independent_transition = Matrix::Zero(4, 4);
    independent_transition.diagonal() << -2.0, 0.5, -1.0, 0.0;
    Matrix independent_prior = Matrix::Zero(4, 4);
    independent_prior.diagonal() << 1e-200, 1e200, 0.4, 1.0;
    Matrix independent_noise = Matrix::Zero(4, 4);
    independent_noise.diagonal() << 1e-200, 2.0, 0.1, 0.5;
    const DiscreteStateSpace independent_model{independent_transition, Matrix(4, 0), Matrix(0, 4),
                                               Matrix(0, 0), 1.0};
    KalmanFilter independent_filter(independent_model, independent_noise, Matrix(0, 0),
                                    Vector::Zero(4), independent_prior);
    const auto independent_prediction = independent_filter.predict(Vector());
    Vector independent_expected(4);
    independent_expected << (1e-200 * -2.0) * -2.0 + 1e-200, (1e200 * 0.5) * 0.5 + 2.0,
        (0.4 * -1.0) * -1.0 + 0.1, 0.5;
    const Vector independent_relative_error =
        (independent_prediction.covariance.diagonal() - independent_expected)
            .cwiseQuotient(independent_expected.cwiseAbs());
    check(independent_prediction.complete() && independent_relative_error.allFinite() &&
              independent_relative_error.cwiseAbs().maxCoeff() <= 2e-15 &&
              independent_prediction.covariance.isDiagonal(0.0),
          "Independent scaled covariance prediction matches its elementwise recurrence");

    Matrix noise(2, 2);
    noise << 0.125, -0.0625, -0.0625, 0.5;
    const Matrix prior = Matrix::Identity(2, 2);
    KalmanFilter walk(model(prior), noise, Matrix(), Vector::Zero(2), prior);
    for (int step = 1; step <= 8; ++step) {
        const auto result = walk.predict(Vector());
        check(result.complete() && result.covariance == prior + step * noise,
              "Random walk preserves correlated noise");
    }

    // The EKF Jacobian can change structure at each prediction. No stale
    // classification, and no tolerance that silently drops a small coupling.
    Matrix transition = Matrix::Identity(2, 2);
    const NonlinearDiscreteSystem system{
        2, 0, 0, 1.0, [&](const Vector& x, const Vector&) -> Vector { return transition * x; }, {}};
    Matrix spread = Matrix::Zero(2, 2);
    spread.diagonal() << 1.0, 0x1p700;
    ExtendedKalmanFilter ekf(
        system, [&](const Vector&, const Vector&) { return transition; }, {}, Matrix::Zero(2, 2),
        Matrix(), Vector::Zero(2), spread);
    check(ekf.predict(Vector()).complete(), "EKF identity Jacobian");
    transition(0, 1) = 0x1p-700;
    const auto dense = ekf.predict(Vector());
    check(dense.complete() && dense.covariance(0, 1) == 1.0, "Retain tiny nonzero coupling");
    transition(0, 1) = 0;
    transition.diagonal() << -2.0, 0.5;
    const auto diagonal = ekf.predict(Vector());
    check(diagonal.complete() && diagonal.covariance(0, 1) == -1.0,
          "EKF diagonal Jacobian and opposite signs");
    transition(1, 1) = 0x1p700;
    const auto failure = ekf.predict(Vector());
    check(failure.status == NumericalStatus::numerical_failure &&
              ekf.covariance() == diagonal.covariance && ekf.state() == diagonal.state,
          "Failed prediction leaves the estimate unchanged");
}

void test_state_only_prediction_differences() {
    TimedContinuousSystem fixed;
    fixed.state_dimension = 1;
    fixed.input_dimension = 1;
    fixed.parameter_dimension = 1;
    fixed.dynamics.value = [](double, const Vector& state, const Vector& input, const Vector& parameters) {
        if (input(0) != 0.5 || parameters(0) != 0.25)
            throw std::invalid_argument("Inputs and parameters are held by the model");
        return scalar(-2.0 * state(0) + 3.0 * input(0) + 2.0 * parameters(0));
    };
    const Vector input = scalar(0.5), parameters = scalar(0.25);
    const Vector initial = scalar(0.6);
    TimedOdeOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-9;
    ContinuousDiscreteEkf filter(fixed, variance(0.2), Matrix(), 0.0, initial, variance(0.4), parameters);
    const auto result = filter.predict_to(0.5, input, options);
    check(result.complete() && result.timestamp == 0.5, "Prediction perturbs only the state");
    near(result.estimate.state(0), 1.0 - 0.4 * std::exp(-1.0), 2e-9, "Fixed-input state solution");
    near(result.estimate.covariance(0, 0), 0.05 + 0.35 * std::exp(-2.0), 2e-9,
         "Fixed-parameter covariance solution");

    bool full_rejected = false;
    try {
        (void)evaluate_model_jacobian(fixed.dynamics, {0.0, initial, input, parameters});
    } catch (const std::invalid_argument&) {
        full_rejected = true;
    }
    check(full_rejected, "Public finite differences still evaluate the input and parameter blocks");

    fixed.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{variance(-2.0), Matrix(1, 0), variance(2.0)};
    };
    ContinuousDiscreteEkf invalid(fixed, variance(0.2), Matrix(), 0.0, initial, variance(0.4), parameters);
    const auto failed = invalid.predict_to(0.5, input, options);
    check(failed.estimate.status == NumericalStatus::numerical_failure && failed.accepted_steps == 0 &&
              failed.timestamp == 0.0 && invalid.state()(0) == 0.6 && invalid.covariance()(0, 0) == 0.4,
          "Prediction still validates every block of an analytic Jacobian");
}

void test_endpoint_prediction_event_trace() {
    const auto model = affine_fixture();
    const Vector initial = scalar(0.6);
    const Matrix prior = variance(0.4);
    const auto make_filter = [&] { return ContinuousDiscreteEkf(model, variance(0.2), variance(0.3),
                                                               0.0, initial, prior); };
    const auto make_options = [] {
        TimedOdeOptions options;
        options.initial_step = 0.5;
        options.maximum_step = 0.125;
        options.requested_times = {0.375, 0.125, 0.125, 0.25};
        return options;
    };
    std::vector<double> reference_rhs_times, filter_rhs_times, reference_event_times, filter_event_times;
    auto options = make_options();
    options.events = {{[&](double t, const Vector& state) {
        check(state.size() == 2, "Public event sees the augmented state");
        reference_event_times.push_back(t);
        return t - 0.3;
    }, ODEEventDirection::rising, false}, {[](double t, const Vector&) { return t - 0.5; },
                                          ODEEventDirection::rising, true}};
    const auto reference = integrate_dormand_prince([&](double t, const Vector& state) -> Vector {
        reference_rhs_times.push_back(t);
        return (Vector(2) << -2.0 * state(0) + 1.5, -4.0 * state(1) + 0.2).finished();
    }, (Vector(2) << 0.6, 0.4).finished(), 0.0, 0.5, options);
    options.events.front().value = [&](double t, const Vector& state) {
        check(state.size() == 2, "Prediction event sees the augmented state");
        filter_event_times.push_back(t);
        return t - 0.3;
    };
    auto filter = make_filter();
    const auto result = filter.predict_to(0.5, TimedInput{[&](double t) {
        filter_rhs_times.push_back(t);
        return scalar(0.5);
    }}, options);
    check(reference.complete() && reference.events.size() == 2 &&
              result.complete() && result.timestamp == 0.5 &&
              result.accepted_steps == reference.accepted_steps && result.rejected_steps == reference.rejected_steps,
          "Endpoint-only prediction commits a terminal event exactly at the requested time");
    check(filter_rhs_times == reference_rhs_times && filter_event_times == reference_event_times &&
              std::find(filter_rhs_times.begin(), filter_rhs_times.end(), 0.375) != filter_rhs_times.end(),
          "Endpoint-only prediction retains the public integrator's grid and callback order");
    near(filter.state()(0), reference.state(0), 1e-14, "Endpoint retained state");
    near(filter.covariance()(0, 0), reference.state(1), 1e-14, "Endpoint retained covariance");

    auto early = make_filter();
    options = make_options();
    options.events = {{[](double t, const Vector&) { return t - 0.25; },
                       ODEEventDirection::rising, true}};
    const auto stopped = early.predict_to(0.5, scalar(0.5), options);
    check(stopped.estimate.status == NumericalStatus::tolerance_not_met && stopped.accepted_steps > 0 &&
              stopped.timestamp == 0.0 && early.state() == initial && early.covariance() == prior,
          "An earlier terminal event retains the original estimate and attempted step counts");

    options.events = {{[](double t, const Vector&) {
        return t <= 0.25 ? 1.0 : std::numeric_limits<double>::quiet_NaN();
    }}};
    const auto failed = early.predict_to(0.5, scalar(0.5), options);
    check(failed.estimate.status == NumericalStatus::numerical_failure &&
              failed.accepted_steps == stopped.accepted_steps && failed.timestamp == 0.0 &&
              early.state() == initial && early.covariance() == prior,
          "An event failure after accepted steps leaves the filter estimate intact");
    check(early.predict_to(0.5, scalar(0.5), make_options()).complete(),
          "Endpoint event failure leaves a usable estimate for a retry");
}

} // namespace

int main() try {
    test_discrete_covariance_propagation();
    test_linear_reduction();
    test_correlated_dense_measurement_correction();
    test_large_state_repeated_correction_workspace();
    test_time_varying_input_and_atomic_failure();
    test_state_only_prediction_differences();
    test_endpoint_prediction_event_trace();
} catch (const std::exception& error) {
    std::fprintf(stderr, "Continuous-discrete EKF test failure: %s\n", error.what());
    return 1;
}

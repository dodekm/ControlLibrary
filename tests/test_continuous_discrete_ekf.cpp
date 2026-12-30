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

void test_linear_innovation_range_and_cancellation() {
    const DiscreteStateSpace model{variance(1), variance(0), variance(1), variance(1), 1.0};
    const double bias = std::ldexp(1.0, 54);
    KalmanFilter filter(model, variance(0), variance(1), scalar(1), variance(1));
    const auto posterior = filter.correct(scalar(bias), scalar(bias));
    check(posterior.complete(), "Mixed-scale feedthrough correction succeeds");
    near(posterior.state[0], 0.5, 4e-16, "Known large feedthrough preserves unit residual");
    near(posterior.covariance(0, 0), 0.5, 4e-16, "Scalar posterior covariance");
    DiscreteObserver observer(model, variance(1), scalar(1));
    const auto step = observer.step(scalar(bias), scalar(bias));
    check(step.complete() && step.state[0] == 0.0, "Luenberger uses the same recovered innovation");

    const double top = std::numeric_limits<double>::max();
    KalmanFilter finite(model, variance(0), variance(1), scalar(-top), variance(1));
    const auto recovered = finite.correct(scalar(top), scalar(top));
    check(recovered.complete() && std::abs(recovered.state[0] / top + 0.5) <= 4e-16,
          "Finite innovation survives intermediate subtraction overflow");

    // Overflow in both modeled output products cancels before rounding.
    const DiscreteStateSpace opposite{variance(0), variance(0), variance(2), variance(2), 1.0};
    DiscreteObserver cancelled(opposite, variance(1), scalar(top));
    const auto unit = cancelled.step(scalar(-top), scalar(1));
    check(unit.complete() && unit.state[0] == 1.0,
          "Opposite out-of-range products cancel to the measured residual");

    // Cancellation entirely inside the output dot product, with zero feedthrough.
    Matrix output(1, 3);
    output << bias, 1.0, -bias;
    const DiscreteStateSpace dot{Matrix::Zero(3, 3), Matrix(3, 0), output, Matrix(1, 0), 1.0};
    DiscreteObserver coupled(dot, Matrix::Ones(3, 1), Vector::Ones(3));
    const auto dot_result = coupled.step(Vector(), scalar(0.0));
    check(dot_result.complete() && (dot_result.state.array() == -1.0).all(),
          "Exact fallback recovers cancellation inside the output row");

    // Two half-denormal products add before rounding to a nonzero residual.
    const double tiny = std::numeric_limits<double>::denorm_min();
    const DiscreteStateSpace underflow{Matrix::Zero(2, 2), Matrix(2, 0),
                                         Matrix::Constant(1, 2, 0.5), Matrix(1, 0), 1.0};
    DiscreteObserver microscopic(underflow, Matrix::Ones(2, 1), Vector::Constant(2, tiny));
    const auto denormal = microscopic.step(Vector(), scalar(0.0));
    check(denormal.complete() && (denormal.state.array() == -tiny).all(),
          "Exact fallback adds underflowing products before rounding");

    // A genuinely unrepresentable residual must not be used or commit a partial update.
    KalmanFilter out_of_range(model, variance(0), variance(1), scalar(-top), variance(1));
    const auto rejected = out_of_range.correct(scalar(top), scalar(0.0));
    check(rejected.status == NumericalStatus::numerical_failure &&
              out_of_range.state()[0] == -top && out_of_range.covariance()(0, 0) == 1.0,
          "Unrepresentable innovation fails without changing state or covariance");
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


void test_independent_measurement_correction_range() {
    const auto make = [](double p, double h, double r) {
        return KalmanFilter({variance(1.0), Matrix(1, 0), variance(h), Matrix(1, 0), 1.0},
                            variance(0.0), variance(r), scalar(0.0), variance(p));
    };
    const auto relative = [](double actual, double expected, const char* message) {
        check(std::isfinite(actual) && std::abs(actual / expected - 1.0) < 2e-14, message);
    };
    const auto verify = [&](double p, double h, double r, double measurement,
                            double expected_state, double expected_variance) {
        auto filter = make(p, h, r);
        const auto result = filter.correct(scalar(measurement));
        check(result.complete(), "Independent scalar correction completes");
        relative(result.state(0), expected_state, "Independent correction uses exact scalar gain");
        relative(result.covariance(0, 0), expected_variance,
                 "Conditional scalar covariance preserves representable uncertainty");
    };
    // The rank-one subtraction in an algebraically equivalent Joseph expression
    // can inflate the posterior by nine orders of magnitude for a precise sensor.
    verify(2.0, 1.4, 1e-40, 1.0, 1.0 / 1.4, 1e-40 / (1.4 * 1.4));
    // A cross-product rounds to zero but is subsequently divided by tiny noise.
    verify(0x1p-100, 0x1p-1000, 0x1p-1074, 1.0, 0x1p-26, 0x1p-100);
    // Neither PH nor K can be materialized, but K times the innovation can.
    verify(0x1p-1000, -0x1p-1000, 1.0, 0x1p1000, -0x1p-1000, 0x1p-1000);
    verify(0x1p1023, 0x1p-250, 0x1p-1000, 1.0, 0x1p250, 0x1p-500);
    // S=3*denorm_min, K=2^1049/3, posterior=P/3: only the gain is too large.
    verify(0x1p1023, 0x1p-1048, 0x1p-1074, 0x1p-1000, 0x1p49 / 3.0, 0x1p1023 / 3.0);

    const double r = 1e-40, h = 1.4, p = 2.0;
    NonlinearDiscreteSystem system{1, 0, 1, 1.0,
        [](const Vector& x, const Vector&) { return x; },
        [h](const Vector& x, const Vector&) { return scalar(h * x(0)); }};
    ExtendedKalmanFilter nonlinear(system, [](const Vector&, const Vector&) { return variance(1.0); },
                                   [h](const Vector&, const Vector&) { return variance(h); },
                                   variance(0.0), variance(r), scalar(0.0), variance(p));
    const auto ekf = nonlinear.correct(scalar(1.0), Vector());
    check(ekf.complete(), "Discrete EKF independent precise measurement");
    relative(ekf.covariance(0, 0), r / (h * h), "Discrete EKF conditional covariance");

    auto zero_prior = make(0.0, h, 0x1p-1074);
    const auto deterministic = zero_prior.correct(scalar(1.0));
    check(deterministic.complete() && deterministic.state(0) == 0.0 && deterministic.covariance(0, 0) == 0.0,
          "Deterministic prior is not modified");
    auto zero_sensor = make(0x1p-1074, 0.0, r);
    const auto hidden = zero_sensor.correct(scalar(1.0));
    check(hidden.complete() && hidden.state(0) == 0.0 && hidden.covariance(0, 0) == 0x1p-1074,
          "Unobserved independent state retains its subnormal prior");

    // An exactly nonzero off-diagonal coupling, however small, must still use
    // the dense path; the second state contributes one unit to innovation variance.
    Matrix H = Matrix::Zero(2, 2), prior = Matrix::Identity(2, 2);
    H(0, 0) = 1.0; H(0, 1) = 0x1p-350; prior(1, 1) = 0x1p700;
    KalmanFilter coupled({Matrix::Identity(2, 2), Matrix(2, 0), H, Matrix(2, 0), 1.0},
                         Matrix::Zero(2, 2), Matrix::Identity(2, 2), Vector::Zero(2), prior);
    const auto dense = coupled.correct((Vector(2) << 1.0, 0.0).finished());
    check(dense.complete(), "Exactly nonzero coupling remains dense");
    relative(dense.state(0), 1.0/3.0, "First dense gain");
    relative(dense.state(1), 0x1p350/3.0, "Tiny coupling retains large physical-unit gain");

    // The second channel's unrepresentable S must not commit an earlier
    // successful scalar correction. The public covariance range is unchanged.
    H = Matrix::Identity(2, 2); H(1, 1) = 0x1p200;
    prior = Matrix::Identity(2, 2); prior(1, 1) = 0x1p800;
    KalmanFilter failed({Matrix::Identity(2, 2), Matrix(2, 0), H, Matrix(2, 0), 1.0},
                        Matrix::Zero(2, 2), Matrix::Identity(2, 2), Vector::Zero(2), prior);
    check(!failed.correct(Vector::Ones(2)).complete() && failed.state().isZero(0.0) &&
              failed.covariance() == prior, "Independent failure is transactional");

    // Both timed paths (local and persistent workspace) share the exact same
    // independent posterior and diagnostics, including a subnormal innovation
    // variance whose scalar gain is not representable.
    for (Eigen::Index n : {Eigen::Index{1}, Eigen::Index{64}}) {
        TimedContinuousSystem model;
        model.state_dimension = n; model.output_dimension = n;
        const Matrix H = h * Matrix::Identity(n, n);
        model.dynamics.value = [n](double, const Vector&, const Vector&, const Vector&) {
            return Vector::Zero(n).eval();
        };
        model.output.value = [H](double, const Vector& state, const Vector&, const Vector&) {
            return (H * state).eval();
        };
        model.output.jacobian = [H,n](double, const Vector&, const Vector&, const Vector&) {
            return ModelJacobian{H, Matrix(n, 0), Matrix(n, 0)};
        };
        const Matrix initial = p * Matrix::Identity(n, n), noise = r * Matrix::Identity(n, n);
        ContinuousDiscreteEkf timed(model, Matrix::Zero(n, n), noise, 0.0, Vector::Zero(n), initial);
        auto result = timed.correct(0.0, Vector::Ones(n), Vector());
        check(result.complete() && result.innovation.has_value(), "Timed independent correction");
        relative(result.innovation->covariance(0, 0), p*h*h, "Timed innovation variance");
        relative(result.innovation->normalized_squared, n/(p*h*h), "Timed independent NIS");
        near(result.innovation->log_likelihood,
             -0.5*n*(std::log(2*std::acos(-1.0)*p*h*h)+1.0/(p*h*h)), 1e-12,
             "Timed exact log likelihood");
        check(result.estimate.covariance.isDiagonal(0.0), "Independent covariance remains diagonal");
        for (Eigen::Index i = 0; i < n; ++i) {
            relative(result.estimate.state(i), 1.0/h, "Timed independent state");
            relative(result.estimate.covariance(i,i), r/(h*h), "Timed precise posterior");
        }
        ContinuousDiscreteEkf invalid(model, Matrix::Zero(n, n), noise, 0.0, Vector::Zero(n), initial);
        auto bad = invalid.correct(0.0, Vector::Constant(n, std::numeric_limits<double>::max()), Vector());
        check(!bad.complete() && !bad.innovation.has_value() && invalid.state().isZero(0.0) &&
                  invalid.covariance() == initial, "Nonfinite NIS retains the original estimate");

        const Matrix tiny_H = 0x1p-1048 * Matrix::Identity(n, n);
        model.output.value = [tiny_H](double, const Vector& state, const Vector&, const Vector&) {
            return (tiny_H * state).eval();
        };
        model.output.jacobian = [tiny_H,n](double, const Vector&, const Vector&, const Vector&) {
            return ModelJacobian{tiny_H, Matrix(n, 0), Matrix(n, 0)};
        };
        ContinuousDiscreteEkf wide(model, Matrix::Zero(n, n), 0x1p-1074 * Matrix::Identity(n,n),
                                   0.0, Vector::Zero(n), 0x1p1023 * Matrix::Identity(n,n));
        const auto scaled = wide.correct(0.0, Vector::Constant(n, 0x1p-537), Vector());
        check(scaled.complete() && scaled.innovation.has_value() &&
                  scaled.innovation->covariance(0,0) == 3.0*0x1p-1074,
              "Timed subnormal innovation covariance with unrepresentable scalar gain");
        relative(scaled.innovation->normalized_squared, n/3.0, "Scaled diagnostic NIS");
        relative(scaled.estimate.state(0), 0x1p512/3.0, "Scaled timed state correction");
        relative(scaled.estimate.covariance(0,0), 0x1p1023/3.0, "Scaled timed posterior");
    }
}

void test_representable_covariance_symmetry() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    const DiscreteStateSpace scalar_model{variance(1.0), Matrix(1, 0), variance(1.0),
                                           Matrix(1, 0), 1.0};
    KalmanFilter observed(scalar_model, variance(0.0), variance(tiny), scalar(0.0),
                          variance(3.0 * tiny));
    check(observed.covariance()(0, 0) == 3.0 * tiny,
          "Symmetry must preserve the exact supplied subnormal variance");
    const auto posterior = observed.correct(scalar(2.0));
    // K = 3/4, P+ = (3/4)*tiny (rounds to the smallest subnormal).
    check(posterior.complete() && posterior.state(0) == 1.5 &&
              posterior.covariance(0, 0) == tiny,
          "Subnormal measurement and prior covariance retain the exact Kalman gain");

    const DiscreteStateSpace no_measurements{variance(1.0), Matrix(1, 0), Matrix(0, 1),
                                              Matrix(0, 0), 1.0};
    KalmanFilter walk(no_measurements, variance(tiny), Matrix(0, 0), scalar(0.0), variance(tiny));
    const auto prediction = walk.predict(Vector());
    check(prediction.complete() && prediction.covariance(0, 0) == 2.0 * tiny,
          "Random-walk prediction preserves subnormal prior and process covariance");

    // This covariance has a representable nonzero symmetric cross-entry,
    // but halving it separately would lose its last bit. Exercise both input
    // symmetry and the dense prediction path, including a near-normal entry.
    const Matrix swap = (Matrix(2, 2) << 0.0, 1.0, 1.0, 0.0).finished();
    const DiscreteStateSpace dense_model{swap, Matrix(2, 0), Matrix(0, 2), Matrix(0, 0), 1.0};
    for (double cross : {tiny, std::nextafter(std::numeric_limits<double>::min(), 1.0)}) {
        const Matrix prior = (Matrix(2, 2) << 3.0 * cross, cross, cross, 5.0 * cross).finished();
        KalmanFilter dense(dense_model, Matrix::Zero(2, 2), Matrix(0, 0), Vector::Zero(2),
                          prior);
        check(dense.covariance() == prior, "Symmetric representable covariance stays unchanged");
        const auto result = dense.predict(Vector());
        const Matrix expected = (Matrix(2, 2) << 5.0 * cross, cross, cross, 3.0 * cross).finished();
        check(result.complete() && result.covariance == expected,
              "Dense prediction preserves the exact representable cross-covariance");
    }

    // Near-symmetric inputs accepted by covariance validation are averaged
    // before use. The correct midpoint of tiny and 5*tiny is 3*tiny.
    Matrix asymmetric = Matrix::Identity(2, 2);
    asymmetric(0, 1) = tiny;
    asymmetric(1, 0) = 5.0 * tiny;
    KalmanFilter averaged(dense_model, Matrix::Zero(2, 2), Matrix(0, 0), Vector::Zero(2),
                          asymmetric);
    check(averaged.covariance()(0, 1) == 3.0 * tiny &&
              averaged.covariance()(1, 0) == 3.0 * tiny,
          "Average the two tiny covariances before halving");

    // Large symmetric entries must not overflow during averaging.
    const double largest = std::numeric_limits<double>::max();
    const Matrix huge = (Matrix(2, 2) << largest, 0.75 * largest,
                         0.75 * largest, largest).finished();
    KalmanFilter large(dense_model, Matrix::Zero(2, 2), Matrix(0, 0), Vector::Zero(2), huge);
    check(large.covariance() == huge,
          "Covariance symmetry retains the overflow-safe mean of large entries");

    // The ordinary arithmetic remains identical to the existing half-sum.
    const Matrix ordinary = (Matrix(2, 2) << 1.0, 0.2, 0.2 + 1e-14, 0.8).finished();
    const Matrix ordinary_reference = 0.5 * ordinary + 0.5 * ordinary.transpose();
    KalmanFilter normal(dense_model, Matrix::Zero(2, 2), Matrix(0, 0), Vector::Zero(2), ordinary);
    check(normal.covariance() == ordinary_reference,
          "Normal covariance arithmetic is unchanged");

    // Both the local and persistent continuous-discrete EKF correction paths
    // must keep a representable posterior cross-covariance. A small innovation
    // additionally makes the normalized diagnostic itself representable.
    for (Eigen::Index n : {Eigen::Index{2}, Eigen::Index{64}}) {
        TimedContinuousSystem model;
        model.state_dimension = n;
        model.output_dimension = 1;
        model.dynamics.value = [n](double, const Vector&, const Vector&, const Vector&) {
            return Vector::Zero(n).eval();
        };
        model.output.value = [](double, const Vector& state, const Vector&, const Vector&) {
            return scalar(state(0));
        };
        model.output.jacobian = [n](double, const Vector&, const Vector&, const Vector&) {
            Matrix row = Matrix::Zero(1, n);
            row(0, 0) = 1.0;
            return ModelJacobian{row, Matrix(1, 0), Matrix(1, 0)};
        };
        Matrix prior = Matrix::Identity(n, n);
        prior.topLeftCorner(2, 2) =
            (Matrix(2, 2) << 3.0 * tiny, 3.0 * tiny, 3.0 * tiny, 9.0 * tiny).finished();
        ContinuousDiscreteEkf filter(model, Matrix::Zero(n, n), variance(tiny), 0.0,
                                      Vector::Zero(n), prior);
        const auto corrected = filter.correct(0.0, scalar(0x1p-537), Vector());
        check(corrected.complete() && corrected.innovation.has_value() &&
                  filter.state()(0) == 0.75 * 0x1p-537 &&
                  filter.state()(1) == 0.75 * 0x1p-537,
              "Both EKF correction paths preserve the analytic gain");
        Matrix expected = prior;
        expected.topLeftCorner(2, 2) =
            (Matrix(2, 2) << tiny, tiny, tiny, 7.0 * tiny).finished();
        check(filter.covariance() == expected &&
                  corrected.innovation->covariance(0, 0) == 4.0 * tiny &&
                  corrected.innovation->normalized_squared == 0.25,
              "Both EKF correction paths retain the exact rounded covariance and NIS");
    }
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

void test_state_only_correction_differences() {
    // The sensor's dependence on these known coordinates may have a domain
    // boundary, but its state derivative is finite and sufficient for EKF.
    const Vector input = (Vector(2) << 0.0, 0.25).finished();
    const Vector parameters = (Vector(2) << 0.0, -0.125).finished();
    const Vector measurement = scalar(1.5);
    for (Eigen::Index n : {Eigen::Index{1}, Eigen::Index{64}}) {
        for (bool boundary : {true, false}) {
            TimedContinuousSystem fixed;
            fixed.state_dimension = n;
            fixed.input_dimension = 2;
            fixed.parameter_dimension = 2;
            fixed.output_dimension = 1;
            fixed.dynamics.value = [n](double, const Vector&, const Vector&, const Vector&) {
                return Vector::Zero(n).eval();
            };
            int calls = 0;
            bool known_coordinates = true;
            fixed.output.value = [&](double t, const Vector& state, const Vector& u, const Vector& p) {
                ++calls;
                known_coordinates &= t == 1.0 && u == input && p == parameters;
                const double u0 = boundary ? std::sqrt(u(0)) : u(0);
                const double p0 = boundary ? std::sqrt(p(0)) : p(0);
                return scalar(2.0 * state(0) + u0 + u(1) + p0 + p(1));
            };
            const Vector initial = Vector::Constant(n, 0.5);
            const Matrix prior = 0.4 * Matrix::Identity(n, n);
            ContinuousDiscreteEkf filter(fixed, Matrix::Zero(n, n), variance(0.2), 1.0,
                                          initial, prior, parameters);
            const auto correction = filter.correct(1.0, measurement, input);
            check(correction.complete() && correction.timestamp == 1.0 &&
                      correction.innovation.has_value(),
                  "EKF correction remains valid at prescribed sensor domain boundaries");

            // Independent scalar Gaussian conditioning: h=2*x+1/8,
            // residual=3/8, S=9/5, K=4/9, x+=2/3, P+=2/45.
            Vector expected_state = initial;
            expected_state(0) = 2.0 / 3.0;
            Matrix expected_covariance = prior;
            expected_covariance(0, 0) = 2.0 / 45.0;
            check((filter.state() - expected_state).stableNorm() < 1e-10 &&
                      (filter.covariance() - expected_covariance).stableNorm() < 1e-10,
                  "Both correction workspaces agree with the independent Gaussian update");
            near(correction.innovation->residual(0), 3.0 / 8.0, 1e-14,
                 "Known sensor feedthrough is unchanged");
            near(correction.innovation->covariance(0, 0), 9.0 / 5.0, 1e-10,
                 "Innovation variance uses the state derivative only");
            near(correction.innovation->normalized_squared, 5.0 / 64.0, 1e-10,
                 "Independent normalized innovation");
            near(correction.innovation->log_likelihood,
                 -0.5 * (std::log(2.0 * std::acos(-1.0) * (9.0 / 5.0)) + 5.0 / 64.0),
                 1e-10, "Independent Gaussian log-likelihood");
            check(known_coordinates && calls == 1 + 2 * n,
                  "Correction finite differences evaluate only the state coordinates");

            if (boundary && n == 1) {
                bool full_rejected = false;
                try {
                    (void)evaluate_model_jacobian(fixed.output, {1.0, initial, input, parameters});
                } catch (const NonfiniteEvaluation&) {
                    full_rejected = true;
                }
                check(full_rejected, "Public full Jacobians still require all derivative blocks");

                // A supplied analytic Jacobian must still match the declared
                // input and parameter dimensions, even though only its state
                // block is needed by correction.
                fixed.output.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
                    return ModelJacobian{variance(2.0), Matrix(1, 0), Matrix::Ones(1, 2)};
                };
                ContinuousDiscreteEkf invalid(fixed, Matrix::Zero(n, n), variance(0.2), 1.0,
                                              initial, prior, parameters);
                bool rejected = false;
                try {
                    (void)invalid.correct(1.0, measurement, input);
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                check(rejected && invalid.state() == initial && invalid.covariance() == prior,
                      "Invalid analytic input block is rejected without changing the estimate");
            }
        }
    }
}

void test_supplied_state_only_held_singularities() {
    const Vector input=scalar(0.), parameters=scalar(0.);
    const double inf=std::numeric_limits<double>::infinity();
    for (bool joint : {false,true}) {
        TimedContinuousSystem model;
        model.state_dimension=model.input_dimension=model.parameter_dimension=model.output_dimension=1;
        model.dynamics.value=[](double,const Vector& x,const Vector& u,const Vector& p){
            return scalar(-2*x(0)+std::sqrt(u(0))+std::sqrt(p(0)));
        };
        model.output.value=[](double,const Vector& x,const Vector& u,const Vector& p){
            return scalar(2*x(0)+std::sqrt(u(0))+std::sqrt(p(0)));
        };
        const auto dynamics_derivative=[&](double,const Vector&,const Vector&,const Vector&){
            return ModelJacobian{variance(-2.),variance(inf),variance(inf)};
        };
        const auto output_derivative=[&](double,const Vector&,const Vector&,const Vector&){
            return ModelJacobian{variance(2.),variance(inf),variance(inf)};
        };
        if (joint) {
            model.dynamics.joint=[&](double t,const Vector& x,const Vector& u,const Vector& p){
                return ModelEvaluation{model.dynamics.value(t,x,u,p),dynamics_derivative(t,x,u,p)};
            };
            model.output.joint=[&](double t,const Vector& x,const Vector& u,const Vector& p){
                return ModelEvaluation{model.output.value(t,x,u,p),output_derivative(t,x,u,p)};
            };
        } else {
            model.dynamics.jacobian=dynamics_derivative;
            model.output.jacobian=output_derivative;
        }
        ContinuousDiscreteEkf filter(model,variance(0.2),variance(0.3),0.,scalar(0.6),variance(0.4),parameters);
        TimedOdeOptions options;
        options.absolute_tolerance=1e-12;options.relative_tolerance=1e-11;
        const auto pred=filter.predict_to(0.25,input,options);
        const double x=0.6*std::exp(-0.5), P=0.05+0.35*std::exp(-1.0);
        check(pred.complete(),"State-only supplied prediction succeeds with singular held input/parameter derivatives");
        near(filter.state()(0),x,2e-11,"State-only supplied exact state");
        near(filter.covariance()(0,0),P,2e-11,"State-only supplied exact covariance");
        const double S=4*P+0.3;
        const auto corr=filter.correct(0.25,scalar(2*x+0.3),input);
        check(corr.complete()&&corr.innovation.has_value(),"State-only supplied correction succeeds at held singularities");
        near(filter.state()(0),x+2*P*0.3/S,2e-11,"State-only supplied exact posterior state");
        near(filter.covariance()(0,0),P*0.3/S,2e-11,"State-only supplied exact posterior covariance");
        near(corr.innovation->normalized_squared,0.09/S,2e-11,"State-only supplied exact NIS");
        bool full_rejected=false;
        try {(void)evaluate_model_jacobian(model.output,{0.,scalar(0.6),input,parameters});}
        catch(const NonfiniteEvaluation&){full_rejected=true;}
        check(full_rejected,"Full supplied Jacobian remains strict for held derivative entries");
        if (!joint) {
            model.dynamics.jacobian=[&](double,const Vector&,const Vector&,const Vector&){
                return ModelJacobian{variance(inf),variance(inf),variance(inf)};
            };
            model.output.jacobian=model.dynamics.jacobian;
            ContinuousDiscreteEkf invalid(model,variance(0.2),variance(0.3),0.,scalar(0.6),variance(0.4),parameters);
            const auto failed=invalid.predict_to(0.25,input,options);
            check(!failed.complete()&&failed.accepted_steps==0&&invalid.time()==0.&&
                  invalid.state()(0)==0.6&&invalid.covariance()(0,0)==0.4,
                  "Nonfinite requested state derivative rejects prediction transactionally");
            bool rejected=false;
            try{(void)invalid.correct(0.,scalar(1.2),input);}catch(const NonfiniteEvaluation&){rejected=true;}
            check(rejected&&invalid.state()(0)==0.6&&invalid.covariance()(0,0)==0.4,
                  "Nonfinite requested state derivative rejects correction transactionally");
        }
    }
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

void linear_scalar_information_mean() {
    // A precise, ordinary finite scalar sensor: S=p+r rounds to p, K
    // rounds to 1/H, and x+K*(y-H*x) may lose the small measured value.
    const double expected=std::nextafter(2.0,0.0);
    for (double h:{1.,-1.}) for (double sign:{1.,-1.}) {
        for (int inputs:{0,1,2}) {
            Matrix d=Matrix::Zero(1,inputs);
            Vector u=Vector::Ones(inputs);
            // Single nonzero feedthrough subtracts one from a measured
            // value; two known terms cancel exactly but must not be rounded
            // separately in the information numerator.
            if(inputs==1)d(0,0)=1.;
            if(inputs==2)d<<1e16,-1e16;
            const double y=sign*h+(inputs==1?1.:0.);
            KalmanFilter filter({variance(1.),Matrix::Zero(1,inputs),variance(h),d,1.},
                                variance(0.),variance(1.),scalar(sign*1e16),variance(1e16));
            const auto update=filter.correct(scalar(y),u);
            check(update.complete()&&update.state(0)==sign*expected&&update.covariance(0,0)==1.,
                  "Linear independent severe mean cancellation retains exact rounded information mean and existing variance");
        }
    }
    // An exact zero numerator is a valid state and not a numerical failure.
    KalmanFilter zero({variance(1.),Matrix(1,0),variance(1.),Matrix(1,0),1.},
                      variance(0.),variance(1.),scalar(1e16),variance(1e16));
    const auto balanced=zero.correct(scalar(-1.));
    check(balanced.complete()&&balanced.state(0)==0.,"Exact canceling linear information mean");
    // Independent axes remain structurally independent, with a coupled
    // deterministic feedthrough matrix (not measurement-noise coupling).
    const Matrix eye=Matrix::Identity(2,2);
    Matrix covariance=eye;covariance(0,0)=1e16;
    Vector prior(2);prior<<1e16,2.;
    Matrix d(2,2);d<<1e16,-1e16,1.,2.;
    KalmanFilter multi({eye,Matrix::Zero(2,2),eye,d,1.},Matrix::Zero(2,2),eye,prior,covariance);
    const auto both=multi.correct((Vector(2)<<1.,7.).finished(),Vector::Ones(2));
    check(both.complete()&&both.state(0)==expected&&both.state(1)==3.&&
              both.covariance(0,0)==1.&&both.covariance(1,1)==.5&&both.covariance(0,1)==0.,
          "Only severely canceling independent linear axis is replayed");
}

void linear_kalman_prediction_cancellation() {
    // Finite scalar prediction: 1e16 + (1 - 1e16) = 1 in exact
    // represented input arithmetic. Covariance is deterministic and zero.
    const auto scalar_prediction=[](double a,double x,double u2) {
        Matrix b(1,2);b<<1.,-a;
        KalmanFilter f({variance(a),b,variance(1.),Matrix::Zero(1,2),1.},
                       variance(0.),variance(1.),scalar(x),variance(0.));
        const auto result=f.predict((Vector(2)<<1.,u2).finished());
        check(result.complete()&&result.state(0)==1.&&result.covariance(0,0)==0.,
              "Linear Kalman prediction preserves exact represented signed state sum");
    };
    scalar_prediction(1e16,1.,1.);
    // Individual products exceed binary64, but their exact sum is finite.
    scalar_prediction(0x1p600,0x1p600,0x1p600);
    Matrix a=Matrix::Identity(3,3);a.row(0)<<1e16,1.,-1e16;
    KalmanFilter dense({a,Matrix(3,0),Matrix::Identity(3,3),Matrix(3,0),1.},
                       Matrix::Zero(3,3),Matrix::Identity(3,3),Vector::Ones(3),Matrix::Zero(3,3));
    const auto correlated=dense.predict(Vector());
    check(correlated.complete()&&(correlated.state.array()==1.).all()&&correlated.covariance.isZero(0.),
          "Dense state-prediction dot retains the small finite cancellation remainder");
    // Two individually half-subnormal rounded products sum to one
    // representable subnormal when reduced jointly.
    KalmanFilter tiny({variance(0x1p-537),variance(0x1p-537),variance(1.),variance(0.),1.},
                      variance(0.),variance(1.),scalar(0x1p-538),variance(0.));
    const auto tiny_result=tiny.predict(scalar(0x1p-538));
    check(tiny_result.complete()&&tiny_result.state(0)==std::numeric_limits<double>::denorm_min(),
          "Predictor sums individually underflowing represented products");
    KalmanFilter overflow({variance(0x1p600),Matrix(1,0),variance(1.),Matrix(1,0),1.},
                          variance(0.),variance(1.),scalar(0x1p600),variance(0.));
    const auto failed=overflow.predict(Vector());
    check(!failed.complete()&&failed.state(0)==0x1p600&&overflow.state()(0)==0x1p600&&
              failed.covariance(0,0)==0.,"True overflow retains deterministic previous estimate");
}

void coupled_linear_single_output_mean_tail() {
    // The true innovation is sign*(1+2^-54), and its displayed value
    // rounds to sign. Use the actual represented gain of the unchanged
    // Cholesky solve, independently calibrated with a zero prior.
    constexpr int n=6;
    const Matrix P=Matrix::Identity(n,n),Q=Matrix::Zero(n,n);
    for(double feed:{0.,1.})for(double H:{0x1p10,0x1p27,0x1p53,0x1p100})for(double sign:{-1.,1.}){
        const DiscreteStateSpace m{P,Matrix::Zero(n,1),Matrix::Ones(1,n),variance(feed),1.};
        KalmanFilter calibration(m,Q,variance(1.),Vector::Zero(n),P);
        const auto calibrated=calibration.correct(scalar(feed+1.),scalar(1.));
        check(calibrated.complete(),"Calibrated single-output coupled gain");
        const double g=calibrated.state(4);
        Vector prior(n);prior<<H,-H,-sign*0x1p-54,0.,-sign*g,sign*g;
        KalmanFilter filter(m,Q,variance(1.),prior,P);
        const auto result=filter.correct(scalar(feed+sign),scalar(1.));
        check(result.complete()&&result.state(4)==sign*std::scalbn(g,-54)&&
              result.covariance==calibrated.covariance,
              "Original represented-gain coupled state retains finite innovation tail without changing covariance");
    }
    // Unit-scale feedthrough products can also hide the low part
    // determining a nearly cancelled state in a coupled linear correction.
    {
        const Matrix eye=Matrix::Identity(2,2),zero_cov=Matrix::Zero(2,2);
        Matrix D(1,2);D<<1.,0x1p-54;
        const DiscreteStateSpace m{eye,Matrix::Zero(2,2),Matrix::Ones(1,2),D,1.};
        KalmanFilter g(m,zero_cov,variance(1.),Vector::Zero(2),eye);
        const auto gain=g.correct(scalar(1.),Vector::Zero(2));
        Vector prior(2);prior<<-gain.state(0),gain.state(0);
        KalmanFilter f(m,zero_cov,variance(1.),prior,eye);
        const auto result=f.correct(scalar(2.),Vector::Ones(2));
        check(result.complete()&&result.state(0)==-std::scalbn(gain.state(0),-54)&&
              result.covariance==gain.covariance,"Unit-scale known feedthrough low tail recovered");
    }
    // The raw innovation is below the display range; a finite gain can
    // amplify it back to a represented state correction.
    for(int e:{540,600,650}){
        const double h=std::scalbn(1.,-e);
        const Matrix cov=Matrix::Identity(2,2)*0x1p1000,zero_cov=Matrix::Zero(2,2);
        const DiscreteStateSpace m{Matrix::Identity(2,2),Matrix::Zero(2,0),Matrix::Constant(1,2,h),Matrix::Zero(1,0),1.};
        KalmanFilter g(m,zero_cov,variance(1.),Vector::Zero(2),cov);
        const auto gain=g.correct(scalar(1.));
        Vector prior(2);prior<<h,0.;
        KalmanFilter filter(m,zero_cov,variance(1.),prior,cov);
        const auto result=filter.correct(scalar(0.));
        check(result.complete()&&result.state(1)==-std::scalbn(gain.state(1),-2*e)&&
              result.covariance==gain.covariance,"Amplified subnormal raw innovation retains finite coupled state");
    }
    // A nonzero displayed subnormal can double-round even for a
    // gain below one. Exact raw innovation is 1.25*minsub in this fixture.
    {
        Matrix P(2,2),C(1,2);P<<1.,1.,1.,2.;C<<1.,0.;
        const double tiny=std::numeric_limits<double>::denorm_min();
        const DiscreteStateSpace m{Matrix::Identity(2,2),Matrix::Zero(2,1),C,variance(0x1p-538),1.};
        for(double sign:{-1.,1.}){
            KalmanFilter g(m,Matrix::Zero(2,2),variance(1.),Vector::Zero(2),P);
            const auto cal=g.correct(scalar(1.),scalar(0.));
            KalmanFilter filter(m,Matrix::Zero(2,2),variance(1.),Vector::Zero(2),P);
            const auto r=filter.correct(scalar(sign*tiny),scalar(-sign*0x1p-538));
            check(r.complete()&&r.state(1)==sign*tiny&&r.covariance==cal.covariance,
                  "Nonzero subnormal innovation recovery with small coupled gain");
        }
    }
    // Finite displayed innovation and gain: an overflowing intermediate
    // gain product may still cancel a large prior to a finite updated state.
    {
        const Matrix cov=Matrix::Identity(2,2)*16.,zero_cov=Matrix::Zero(2,2);
        const DiscreteStateSpace m{Matrix::Identity(2,2),Matrix::Zero(2,0),Matrix::Constant(1,2,.25),Matrix::Zero(1,0),1.};
        KalmanFilter g(m,zero_cov,variance(1.),Vector::Zero(2),cov);
        const auto gain=g.correct(scalar(1.));
        const Vector prior=Vector::Constant(2,-0x1p1023);
        KalmanFilter filter(m,zero_cov,variance(1.),prior,cov);
        const auto result=filter.correct(scalar(0x1p1023));
        const double expected=std::fma(gain.state(0),3.*0x1p1022,prior(0));
        check(std::isfinite(expected)&&result.complete()&&result.state(0)==expected&&
              result.state(1)==expected&&result.covariance==gain.covariance,
              "Finite original state correction despite overflowing gain product");
    }
    // An actual nonfinite innovation retains the previous estimate even
    // if a scaled complete correction might otherwise be representable.
    const double maximum=std::numeric_limits<double>::max();
    const Matrix eye=Matrix::Identity(2,2),zero_cov=Matrix::Zero(2,2);
    const DiscreteStateSpace m{eye,Matrix::Zero(2,0),Matrix::Ones(1,2),Matrix::Zero(1,0),1.};
    Vector prior(2);prior<<maximum,-maximum;
    KalmanFilter overflow(m,zero_cov,variance(1.),prior,eye);
    const auto failed=overflow.correct(scalar(maximum));
    check(!failed.complete()&&overflow.state()==prior&&overflow.covariance()==eye,
          "Truly nonrepresentable coupled correction retains state and covariance");
    prior.setConstant(maximum);
    KalmanFilter innovation_failure(m,zero_cov,variance(1.),prior,eye);
    const auto bad=innovation_failure.correct(scalar(-maximum));
    check(!bad.complete()&&innovation_failure.state()==prior&&innovation_failure.covariance()==eye,
          "Existing nonfinite linear innovation rejection remains transactional");
}

int main() try {
    linear_kalman_prediction_cancellation();
    linear_scalar_information_mean();
    coupled_linear_single_output_mean_tail();
    test_linear_innovation_range_and_cancellation();
    test_discrete_covariance_propagation();
    test_independent_measurement_correction_range();
    test_representable_covariance_symmetry();
    test_linear_reduction();
    test_correlated_dense_measurement_correction();
    test_large_state_repeated_correction_workspace();
    test_time_varying_input_and_atomic_failure();
    test_state_only_prediction_differences();
    test_state_only_correction_differences();
    test_supplied_state_only_held_singularities();
    test_endpoint_prediction_event_trace();
} catch (const std::exception& error) {
    std::fprintf(stderr, "Continuous-discrete EKF test failure: %s\n", error.what());
    return 1;
}

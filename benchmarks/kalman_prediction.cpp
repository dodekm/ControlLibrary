#include <control_library/estimation.hpp>
#include <control_library/continuous_discrete_ekf.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;
constexpr Eigen::Index predictions_per_batch = 16;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void benchmark_prediction(Eigen::Index dimension) {
    DiscreteStateSpace model{Matrix::Zero(dimension, dimension), Matrix(dimension, 0),
                             Matrix(0, dimension), Matrix(0, 0), 0.01};
    Matrix process_noise = Matrix::Zero(dimension, dimension);
    Matrix initial_covariance = Matrix::Zero(dimension, dimension);
    Vector transition(dimension), expected(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        const double magnitude = 0.6 + 0.001 * static_cast<double>(i % 100);
        transition(i) = i % 2 == 0 ? magnitude : -magnitude;
        model.A(i, i) = transition(i);
        process_noise(i, i) = 1e-3 * static_cast<double>(1 + i % 7);
        initial_covariance(i, i) = 1.0 + 1e-3 * static_cast<double>(i % 13);
        double variance = initial_covariance(i, i);
        for (Eigen::Index step = 0; step < predictions_per_batch; ++step) {
            variance = transition(i) * variance * transition(i) + process_noise(i, i);
        }
        expected(i) = variance;
    }

    KalmanFilter filter(model, process_noise, Matrix(0, 0), Vector::Zero(dimension),
                        initial_covariance);
    const Vector no_input(0);
    const auto validate_batch = [&] {
        filter.reset(Vector::Zero(dimension), initial_covariance);
        EstimatorResult result;
        double checksum = 0.0;
        for (Eigen::Index step = 0; step < predictions_per_batch; ++step) {
            result = filter.predict(no_input);
            if (!result.complete()) {
                throw std::runtime_error("Kalman prediction benchmark failed");
            }
            checksum += result.covariance.diagonal().sum();
        }
        const double error = (result.covariance.diagonal() - expected).stableNorm();
        if (error > 1e-11 * std::max(1.0, expected.stableNorm()) ||
            (result.covariance.diagonal().array() < 0.0).any() ||
            !result.covariance.isDiagonal(0.0)) {
            throw std::runtime_error(
                "Kalman prediction differs from its diagonal covariance oracle");
        }
        return checksum;
    };

    double checksum = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        checksum += validate_batch();
    }
    constexpr int repetitions = 9;
    std::vector<double> timings;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        filter.reset(Vector::Zero(dimension), initial_covariance);
        double batch_checksum = 0.0;
        const auto start = Clock::now();
        EstimatorResult result;
        for (Eigen::Index step = 0; step < predictions_per_batch; ++step) {
            result = filter.predict(no_input);
            if (!result.complete()) {
                throw std::runtime_error("Kalman prediction benchmark failed");
            }
            batch_checksum += result.covariance.diagonal().sum();
        }
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const double error = (result.covariance.diagonal() - expected).stableNorm();
        if (error > 1e-11 * std::max(1.0, expected.stableNorm()) ||
            !result.covariance.isDiagonal(0.0)) {
            throw std::runtime_error(
                "Kalman prediction differs from its diagonal covariance oracle");
        }
        checksum += batch_checksum;
    }

    std::cout << "Diagonal Kalman prediction, n=" << dimension << ", 16 updates per batch, "
              << "median of 9\n"
              << std::setprecision(9) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Final covariance error "
              << (filter.covariance().diagonal() - expected).stableNorm() << ", checksum "
              << checksum << '\n';
}

Matrix dense_covariance(Eigen::Index dimension, double diagonal_scale, double coupling_scale) {
    Matrix factor = Matrix::Zero(dimension, dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        factor(i, i) = diagonal_scale * (1.0 + 0.01 * static_cast<double>(i % 7));
        for (Eigen::Index j = 0; j < i; ++j) {
            factor(i, j) = coupling_scale *
                           std::sin(0.13 * static_cast<double>((i + 1) * (j + 2))) /
                           std::sqrt(static_cast<double>(dimension));
        }
    }
    return factor * factor.transpose();
}

void benchmark_continuous_discrete_ekf(Eigen::Index dimension) {
    constexpr double rate = -0.45;
    constexpr double interval = 0.4;
    const Matrix prior = dense_covariance(dimension, 0.25, 0.08);
    const Matrix process = dense_covariance(dimension, 0.025, 0.007);
    Vector initial_state(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        initial_state[i] = 0.2 * std::sin(0.17 * static_cast<double>(i + 1));
    }

    TimedContinuousSystem model;
    model.state_dimension = dimension;
    model.dynamics.value = [rate](double, const Vector& state, const Vector&,
                                  const Vector&) { return rate * state; };
    model.dynamics.jacobian = [dimension, rate](double, const Vector&, const Vector&,
                                                const Vector&) {
        Matrix state = rate * Matrix::Identity(dimension, dimension);
        return ModelJacobian{std::move(state), Matrix(dimension, 0), Matrix(dimension, 0)};
    };

    const double state_factor = std::exp(rate * interval);
    const Vector expected_state = state_factor * initial_state;
    const double covariance_factor = std::exp(2.0 * rate * interval);
    const Matrix expected_covariance =
        covariance_factor * prior + (covariance_factor - 1.0) / (2.0 * rate) * process;

    TimedOdeOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-9;
    options.initial_step = interval / 4.0;
    options.maximum_step = interval / 4.0;
    options.maximum_steps = 1000;
    const Vector input(0);
    const Matrix measurement_covariance(0, 0);
    const auto make_filter = [&] {
        return ContinuousDiscreteEkf(model, process, measurement_covariance, 0.0, initial_state,
                                     prior);
    };
    const auto validate = [&](const TimedEkfResult& result) {
        const double state_error = (result.estimate.state - expected_state).stableNorm();
        const double covariance_error =
            (result.estimate.covariance - expected_covariance).stableNorm();
        const double state_scale = std::max(1.0, expected_state.stableNorm());
        const double covariance_scale = std::max(1.0, expected_covariance.stableNorm());
        const double symmetry_error =
            (result.estimate.covariance - result.estimate.covariance.transpose()).stableNorm();
        if (!result.complete() || result.timestamp != interval ||
            !result.estimate.state.allFinite() || !result.estimate.covariance.allFinite() ||
            state_error / state_scale > 2e-8 || covariance_error / covariance_scale > 2e-8 ||
            symmetry_error / covariance_scale > 1e-10) {
            throw std::runtime_error("Continuous-discrete EKF differs from the affine exact solution");
        }
        return std::pair<Eigen::Index, Eigen::Index>(result.accepted_steps,
                                                      result.rejected_steps);
    };

    auto warmup_filter = make_filter();
    (void)validate(warmup_filter.predict_to(interval, input, options));
    auto second_warmup_filter = make_filter();
    (void)validate(second_warmup_filter.predict_to(interval, input, options));

    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    Eigen::Index accepted_steps = 0;
    Eigen::Index rejected_steps = 0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        auto filter = make_filter();
        const auto start = Clock::now();
        const auto result = filter.predict_to(interval, input, options);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const auto [accepted, rejected] = validate(result);
        if (repetition == 0) {
            accepted_steps = accepted;
            rejected_steps = rejected;
        } else if (accepted != accepted_steps || rejected != rejected_steps) {
            throw std::runtime_error("Continuous-discrete EKF changed its adaptive step path");
        }
    }
    std::cout << "Continuous-discrete EKF affine dense covariance, n=" << dimension
              << ", interval=" << interval << ", median of 9 predictions after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Accepted/rejected ODE steps " << accepted_steps << '/' << rejected_steps
              << ", scaled exact state/covariance bounds 2e-8\n";
}

struct DenseCorrectionWorkload {
    TimedContinuousSystem model;
    Vector initial_state;
    Vector input;
    Matrix prior;
    Matrix measurement_covariance;
    struct ReferenceStep {
        Vector measurement;
        Vector state;
        Matrix covariance;
        Matrix innovation_covariance;
        Vector residual;
        double nis{0.0};
        double log_likelihood{0.0};
    };
    std::vector<ReferenceStep> sequence;
};

DenseCorrectionWorkload make_dense_correction_workload(Eigen::Index state_dimension) {
    const Eigen::Index measurement_dimension = state_dimension / 2;
    DenseCorrectionWorkload workload;
    workload.model.state_dimension = state_dimension;
    workload.model.input_dimension = 1;
    workload.model.output_dimension = measurement_dimension;
    workload.initial_state.resize(state_dimension);
    for (Eigen::Index index = 0; index < state_dimension; ++index)
        workload.initial_state(index) =
            0.15 * std::sin(0.13 * static_cast<double>(index + 1));
    workload.input = Vector::Constant(1, 0.17);
    workload.prior = dense_covariance(state_dimension, 0.3, 0.09);
    workload.measurement_covariance = dense_covariance(measurement_dimension, 0.18, 0.04);

    Matrix measurement_map(measurement_dimension, state_dimension);
    Matrix direct = Matrix::Zero(measurement_dimension, 1);
    for (Eigen::Index row = 0; row < measurement_dimension; ++row) {
        direct(row, 0) = 0.04 * std::cos(0.2 * static_cast<double>(row + 1));
        for (Eigen::Index column = 0; column < state_dimension; ++column) {
            measurement_map(row, column) =
                (0.45 * std::sin(0.09 * static_cast<double>((row + 1) * (column + 2))) +
                 0.25 * std::cos(0.04 * static_cast<double>((row + 3) * (column + 1)))) /
                std::sqrt(static_cast<double>(state_dimension));
        }
    }
    workload.model.dynamics.value = [](double, const Vector& state, const Vector& input,
                                       const Vector&) {
        return -0.15 * state + 0.01 * input(0) * Vector::Ones(state.size());
    };
    workload.model.dynamics.jacobian = [state_dimension](double, const Vector&, const Vector&,
                                                         const Vector&) {
        return ModelJacobian{-0.15 * Matrix::Identity(state_dimension, state_dimension),
                             Matrix::Constant(state_dimension, 1, 0.01),
                             Matrix(state_dimension, 0)};
    };
    workload.model.output.value = [measurement_map, direct](double, const Vector& state,
                                                            const Vector& input, const Vector&) {
        return measurement_map * state + direct * input;
    };
    workload.model.output.jacobian = [measurement_map, direct](double, const Vector&,
                                                              const Vector&, const Vector&) {
        return ModelJacobian{measurement_map, direct, Matrix(measurement_map.rows(), 0)};
    };

    Vector reference_state = workload.initial_state;
    Matrix reference_covariance = workload.prior;
    constexpr int repeated_corrections = 8;
    workload.sequence.reserve(repeated_corrections);
    for (int sample = 0; sample < repeated_corrections; ++sample) {
        Vector residual(measurement_dimension);
        for (Eigen::Index row = 0; row < measurement_dimension; ++row) {
            const double index = static_cast<double>(row + 1);
            residual(row) = 0.04 * std::sin(0.31 * index + 0.11 * sample) -
                            0.02 * std::cos(0.17 * (index + sample + 1.0));
        }
        const Vector measurement =
            measurement_map * reference_state + direct * workload.input + residual;
        const Matrix cross = reference_covariance * measurement_map.transpose();
        const Matrix innovation_covariance =
            measurement_map * cross + workload.measurement_covariance;
        const Eigen::LDLT<Matrix> factorization(innovation_covariance);
        if (factorization.info() != Eigen::Success || !factorization.isPositive())
            throw std::runtime_error("Dense correction reference innovation is not positive definite");
        const Matrix gain = factorization.solve(cross.transpose()).transpose();
        const Vector corrected_state = reference_state + gain * residual;
        const Matrix joseph_left =
            Matrix::Identity(state_dimension, state_dimension) - gain * measurement_map;
        Matrix corrected_covariance = joseph_left * reference_covariance * joseph_left.transpose() +
                                      gain * workload.measurement_covariance * gain.transpose();
        corrected_covariance =
            0.5 * (corrected_covariance + corrected_covariance.transpose());
        const double nis = residual.dot(factorization.solve(residual));
        const double log_likelihood =
            -0.5 * (static_cast<double>(measurement_dimension) * std::log(2.0 * std::acos(-1.0)) +
                    factorization.vectorD().array().log().sum() + nis);
        workload.sequence.push_back({measurement, corrected_state, corrected_covariance,
                                     innovation_covariance, residual, nis, log_likelihood});
        reference_state = corrected_state;
        reference_covariance = corrected_covariance;
    }
    return workload;
}

void benchmark_dense_ekf_correction(Eigen::Index state_dimension) {
    const auto workload = make_dense_correction_workload(state_dimension);
    const Matrix no_process_noise = Matrix::Zero(state_dimension, state_dimension);
    const auto make_filter = [&] {
        return ContinuousDiscreteEkf(workload.model, no_process_noise,
                                     workload.measurement_covariance, 0.0,
                                     workload.initial_state, workload.prior);
    };
    double maximum_state_error = 0.0;
    double maximum_covariance_error = 0.0;
    const auto validate = [&](const TimedEkfResult& result, std::size_t sample) {
        const auto& reference = workload.sequence[sample];
        if (!result.complete() || !result.innovation || !result.estimate.state.allFinite() ||
            !result.estimate.covariance.allFinite())
            throw std::runtime_error("Dense EKF correction did not complete successfully");
        const double state_error =
            (result.estimate.state - reference.state).stableNorm() /
            (1.0 + reference.state.stableNorm());
        const double covariance_error =
            (result.estimate.covariance - reference.covariance).stableNorm() /
            (1.0 + reference.covariance.stableNorm());
        const double innovation_error =
            (result.innovation->covariance - reference.innovation_covariance).stableNorm() /
            (1.0 + reference.innovation_covariance.stableNorm());
        const double symmetry_error =
            (result.estimate.covariance - result.estimate.covariance.transpose()).stableNorm();
        const Eigen::SelfAdjointEigenSolver<Matrix> covariance_spectrum(
            result.estimate.covariance, Eigen::EigenvaluesOnly);
        if (state_error > 2e-11 || covariance_error > 2e-11 || innovation_error > 2e-12 ||
            symmetry_error > 2e-12 * (1.0 + result.estimate.covariance.stableNorm()) ||
            covariance_spectrum.info() != Eigen::Success ||
            covariance_spectrum.eigenvalues().minCoeff() < -2e-12 ||
            (result.innovation->residual - reference.residual).stableNorm() > 2e-12 ||
            std::abs(result.innovation->normalized_squared - reference.nis) >
                2e-11 * (1.0 + reference.nis) ||
            std::abs(result.innovation->log_likelihood - reference.log_likelihood) >
                2e-11 * (1.0 + std::abs(reference.log_likelihood))) {
            std::cerr << "Dense EKF correction errors: state=" << state_error
                      << ", covariance=" << covariance_error << ", innovation=" << innovation_error
                      << ", symmetry=" << symmetry_error << '\n';
            throw std::runtime_error("Dense EKF correction missed its correlated Kalman reference");
        }
        maximum_state_error = std::max(maximum_state_error, state_error);
        maximum_covariance_error = std::max(maximum_covariance_error, covariance_error);
    };

    constexpr int corrections_per_batch = 8;
    constexpr int measured_batches = 9;
    const auto run_batch = [&] {
        auto filter = make_filter();
        std::vector<TimedEkfResult> results;
        results.reserve(corrections_per_batch);
        const Vector input = workload.input;
        const auto first_start = Clock::now();
        results.push_back(filter.correct(0.0, workload.sequence[0].measurement, input));
        const double first_milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - first_start).count();
        const auto repeated_start = Clock::now();
        for (std::size_t sample = 1; sample < workload.sequence.size(); ++sample)
            results.push_back(filter.correct(0.0, workload.sequence[sample].measurement, input));
        const double repeated_milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - repeated_start).count();
        for (std::size_t index = 0; index < results.size(); ++index)
            validate(results[index], index);
        const double repeated_per_call =
            repeated_milliseconds / static_cast<double>(results.size() - 1);
        const double total_per_call =
            (first_milliseconds + repeated_milliseconds) / static_cast<double>(results.size());
        return std::array<double, 3>{first_milliseconds, repeated_per_call, total_per_call};
    };

    for (int warmup = 0; warmup < 2; ++warmup)
        (void)run_batch();
    std::array<std::vector<double>, 3> timings;
    for (auto& values : timings)
        values.reserve(measured_batches);
    for (int batch = 0; batch < measured_batches; ++batch) {
        const auto measured = run_batch();
        for (std::size_t route = 0; route < timings.size(); ++route)
            timings[route].push_back(measured[route]);
    }
    std::cout << "Continuous-discrete EKF dense correlated correction, state/output="
              << state_dimension << '/' << workload.sequence.front().measurement.size()
              << ", median of 9 batches x " << workload.sequence.size() << " sequential corrections\n"
              << std::setprecision(10) << "First correction " << median(timings[0]) << " ms, range "
              << *std::min_element(timings[0].begin(), timings[0].end()) << " to "
              << *std::max_element(timings[0].begin(), timings[0].end()) << " ms\n"
              << "Repeated correction " << median(timings[1]) << " ms per call, range "
              << *std::min_element(timings[1].begin(), timings[1].end()) << " to "
              << *std::max_element(timings[1].begin(), timings[1].end()) << " ms\n"
              << "Full sequence " << median(timings[2]) << " ms per correction, range "
              << *std::min_element(timings[2].begin(), timings[2].end()) << " to "
              << *std::max_element(timings[2].begin(), timings[2].end()) << " ms\n"
              << "Maximum scaled state/covariance errors " << maximum_state_error << "/"
              << maximum_covariance_error
              << ", innovation/PSD/NIS/log-likelihood checks passed\n";
}

void benchmark_held_input_overload(Eigen::Index state_dimension, Eigen::Index input_dimension) {
    constexpr double rate = -0.45;
    constexpr double interval = 0.4;
    const Matrix prior = dense_covariance(state_dimension, 0.25, 0.08);
    const Matrix process = dense_covariance(state_dimension, 0.025, 0.007);
    Matrix actuation(state_dimension, input_dimension);
    Vector held_input(input_dimension);
    Vector initial_state(state_dimension);
    for (Eigen::Index i = 0; i < state_dimension; ++i) {
        initial_state[i] = 0.2 * std::sin(0.17 * static_cast<double>(i + 1));
        for (Eigen::Index j = 0; j < input_dimension; ++j) {
            actuation(i, j) = 0.01 * std::sin(0.11 * static_cast<double>((i + 1) * (j + 2))) /
                              std::sqrt(static_cast<double>(input_dimension));
        }
    }
    for (Eigen::Index j = 0; j < input_dimension; ++j) {
        held_input[j] = 0.15 * std::cos(0.07 * static_cast<double>(j + 1));
    }

    std::size_t dynamics_evaluations = 0;
    TimedContinuousSystem model;
    model.state_dimension = state_dimension;
    model.input_dimension = input_dimension;
    model.dynamics.value = [rate, actuation, &dynamics_evaluations](
                               double, const Vector& state, const Vector& input, const Vector&) {
        ++dynamics_evaluations;
        return rate * state + actuation * input;
    };
    model.dynamics.jacobian = [state_dimension, rate, actuation](double, const Vector&,
                                                                 const Vector&,
                                                                 const Vector&) {
        Matrix state = rate * Matrix::Identity(state_dimension, state_dimension);
        return ModelJacobian{std::move(state), actuation, Matrix(state_dimension, 0)};
    };

    const double state_factor = std::exp(rate * interval);
    const Vector forcing = actuation * held_input;
    const Vector expected_state =
        state_factor * initial_state + (state_factor - 1.0) / rate * forcing;
    const double covariance_factor = std::exp(2.0 * rate * interval);
    const Matrix expected_covariance =
        covariance_factor * prior + (covariance_factor - 1.0) / (2.0 * rate) * process;

    TimedOdeOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-9;
    options.initial_step = interval / 4.0;
    options.maximum_step = interval / 4.0;
    const Matrix measurement_covariance(0, 0);
    const auto make_filter = [&] {
        return ContinuousDiscreteEkf(model, process, measurement_covariance, 0.0, initial_state,
                                     prior);
    };
    const auto validate = [&](const TimedEkfResult& result) {
        const double state_scale = std::max(1.0, expected_state.stableNorm());
        const double covariance_scale = std::max(1.0, expected_covariance.stableNorm());
        if (!result.complete() || result.timestamp != interval ||
            (result.estimate.state - expected_state).stableNorm() / state_scale > 2e-8 ||
            (result.estimate.covariance - expected_covariance).stableNorm() / covariance_scale >
                2e-8 ||
            (result.estimate.covariance - result.estimate.covariance.transpose()).stableNorm() /
                    covariance_scale >
                1e-10) {
            throw std::runtime_error("Held-input EKF result differs from the affine exact solution");
        }
        return std::pair<Eigen::Index, Eigen::Index>(result.accepted_steps,
                                                      result.rejected_steps);
    };
    struct HeldInputRun {
        double milliseconds;
        TimedEkfResult result;
        std::size_t dynamics_evaluations;
    };

    const auto run_held = [&] {
        dynamics_evaluations = 0;
        auto filter = make_filter();
        const auto start = Clock::now();
        auto result = filter.predict_to(interval, held_input, options);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return HeldInputRun{elapsed, std::move(result), dynamics_evaluations};
    };
    const auto run_callback = [&] {
        dynamics_evaluations = 0;
        auto filter = make_filter();
        const auto start = Clock::now();
        auto result = filter.predict_to(
            interval, TimedInput{[&held_input](double) { return held_input; }}, options);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return HeldInputRun{elapsed, std::move(result), dynamics_evaluations};
    };

    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate(run_held().result);
        (void)validate(run_callback().result);
    }
    constexpr int repetitions = 9;
    std::vector<double> held_timings;
    std::vector<double> callback_timings;
    held_timings.reserve(repetitions);
    callback_timings.reserve(repetitions);
    Eigen::Index accepted_steps = 0;
    Eigen::Index rejected_steps = 0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto results = [&] {
            if (repetition % 2 == 0) {
                auto held = run_held();
                auto callback = run_callback();
                return std::make_pair(std::move(held), std::move(callback));
            }
            auto callback = run_callback();
            auto held = run_held();
            return std::make_pair(std::move(held), std::move(callback));
        }();
        const auto& held_result = results.first;
        const auto& callback_result = results.second;
        held_timings.push_back(held_result.milliseconds);
        callback_timings.push_back(callback_result.milliseconds);
        const auto held_steps = validate(held_result.result);
        const auto callback_steps = validate(callback_result.result);
        if (held_steps != callback_steps ||
            held_result.dynamics_evaluations != callback_result.dynamics_evaluations ||
            (held_result.result.estimate.state - callback_result.result.estimate.state)
                    .stableNorm() >
                2e-10 ||
            (held_result.result.estimate.covariance - callback_result.result.estimate.covariance)
                    .stableNorm() >
                2e-10) {
            throw std::runtime_error("Held and callback EKF inputs disagree");
        }
        if (held_result.dynamics_evaluations !=
            static_cast<std::size_t>(6 * (held_steps.first + held_steps.second) + 1)) {
            throw std::runtime_error("Unexpected Dormand-Prince callback count");
        }
        if (repetition == 0) {
            accepted_steps = held_steps.first;
            rejected_steps = held_steps.second;
        }
    }
    const double held_median = median(held_timings);
    const double callback_median = median(callback_timings);
    std::cout << "Continuous-discrete EKF held-input allocation profile, state/input="
              << state_dimension << '/' << input_dimension << ", median of 9 predictions\n"
              << std::setprecision(10) << "Held-vector overload " << held_median << " ms ["
              << *std::min_element(held_timings.begin(), held_timings.end()) << ", "
              << *std::max_element(held_timings.begin(), held_timings.end())
              << "]; constant TimedInput callback " << callback_median << " ms ["
              << *std::min_element(callback_timings.begin(), callback_timings.end()) << ", "
              << *std::max_element(callback_timings.begin(), callback_timings.end())
              << "]; callback/held ratio " << callback_median / held_median << '\n'
              << "Accepted/rejected ODE steps " << accepted_steps << '/' << rejected_steps
              << "; dynamics callback evaluations "
              << 6 * (accepted_steps + rejected_steps) + 1
              << "; both routes matched the affine exact state and covariance\n";
}

void benchmark_nonlinear_ekf(Eigen::Index n, Eigen::Index m, Eigen::Index p, bool analytic) {
    constexpr double pi = 3.14159265358979323846;
    constexpr double duration = 1.5;
    Matrix basis(n, n), input_matrix(n, m), parameter_matrix(n, p);
    for (Eigen::Index i = 0; i < n; ++i) {
        basis(i, 0) = 1.0 / std::sqrt(static_cast<double>(n));
        for (Eigen::Index j = 1; j < n; ++j)
            basis(i, j) = std::sqrt(2.0 / n) * std::cos(pi * (i + 0.5) * j / n);
        for (Eigen::Index j = 0; j < m; ++j)
            input_matrix(i, j) = 0.03 * std::sin(0.13 * static_cast<double>((i + 1) * (j + 1)));
        for (Eigen::Index j = 0; j < p; ++j)
            parameter_matrix(i, j) = 0.025 * std::cos(0.09 * static_cast<double>((i + 1) * (j + 2)));
    }

    const Vector rates = Vector::LinSpaced(n, -0.15, -3.2);
    const Matrix A = basis * rates.asDiagonal() * basis.transpose();
    const Vector frequency = Vector::LinSpaced(n, 6.0, 9.0);
    const Vector phase = Vector::LinSpaced(n, -0.4, 0.5);
    const Vector parameters = Vector::LinSpaced(p, 0.06, 0.22);
    const Vector input = Vector::LinSpaced(m, -0.15, 0.15);
    const auto exact_state = [&](double t) -> Vector {
        return 0.18 * (t * frequency + phase).array().sin().matrix();
    };
    Matrix spectral_prior = 0.16 * Matrix::Identity(n, n);
    Matrix spectral_noise = 0.008 * Matrix::Identity(n, n);
    spectral_prior.array() += 0.04 / n;
    spectral_noise.array() += 0.003 / n;
    const Matrix prior = basis * spectral_prior * basis.transpose();
    const Matrix noise = basis * spectral_noise * basis.transpose();
    Matrix spectral_final(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const double lambda = rates(i) + rates(j);
            spectral_final(i, j) = std::exp(lambda * duration) * spectral_prior(i, j) +
                                   std::expm1(lambda * duration) / lambda * spectral_noise(i, j);
        }
    }
    const Matrix expected_covariance = basis * spectral_final * basis.transpose();
    std::size_t dynamics_calls = 0;
    TimedContinuousSystem model;
    model.state_dimension = n;
    model.input_dimension = m;
    model.parameter_dimension = p;
    model.dynamics.value = [&](double t, const Vector& state, const Vector& u, const Vector& theta) -> Vector {
        ++dynamics_calls;
        const Vector delta = state - exact_state(t);
        const Vector drift = 0.18 * frequency.array() * (t * frequency + phase).array().cos();
        return drift + A * (delta.array() + 0.12 * delta.array().cube()).matrix() +
               input_matrix * (u - input) + parameter_matrix * (theta - parameters);
    };
    if (analytic) {
        model.dynamics.jacobian = [&](double t, const Vector& state, const Vector&, const Vector&) {
            const Vector derivative = 1.0 + 0.36 * (state - exact_state(t)).array().square();
            return ModelJacobian{A * derivative.asDiagonal(), input_matrix, parameter_matrix};
        };
    }
    TimedOdeOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-8;
    options.initial_step = 0.55;
    options.maximum_step = 0.2;
    options.requested_times = {0.375, 0.75, 0.9};
    std::vector<double> timings;
    Eigen::Index accepted = 0, rejected = 0;
    std::size_t evaluations = 0;
    double worst_error = 0.0;
    for (int repeat = -2; repeat < 9; ++repeat) {
        ContinuousDiscreteEkf filter(model, noise, Matrix(0, 0), 0.0, exact_state(0.0), prior, parameters);
        dynamics_calls = 0;
        const auto start = Clock::now();
        const auto result = filter.predict_to(duration, input, options);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (!result.complete() || result.timestamp != duration || result.rejected_steps == 0) {
            throw std::runtime_error("Nonlinear EKF prediction failed or did not exercise rejection");
        }
        const double error = std::max((result.estimate.state - exact_state(duration)).stableNorm(),
                                      (result.estimate.covariance - expected_covariance).stableNorm() /
                                          expected_covariance.stableNorm());
        if (error > 2e-7)
            throw std::runtime_error("Nonlinear EKF prediction differs from its manufactured reference");
        if (repeat == 0) {
            accepted = result.accepted_steps;
            rejected = result.rejected_steps;
            evaluations = dynamics_calls;
        } else if (repeat > 0 && (accepted != result.accepted_steps || rejected != result.rejected_steps ||
                                 evaluations != dynamics_calls)) {
            throw std::runtime_error("Nonlinear EKF work counts changed across repeats");
        }
        if (repeat >= 0) {
            timings.push_back(elapsed);
            worst_error = std::max(worst_error, error);
        }
    }
    std::cout << "Nonlinear continuous-discrete EKF, state/input/parameter=" << n << '/' << m << '/' << p
              << ", " << (analytic ? "analytic" : "finite difference") << '\n'
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Accepted " << accepted << ", rejected " << rejected << ", dynamics evaluations "
              << evaluations << ", max error " << std::scientific << worst_error << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc > 1 && std::string(argv[1]) == "--nonlinear-ekf") {
        benchmark_nonlinear_ekf(8, 4, 12, false);
        benchmark_nonlinear_ekf(16, 8, 16, false);
        benchmark_nonlinear_ekf(32, 8, 16, true);
        benchmark_nonlinear_ekf(64, 16, 32, true);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--continuous-discrete") {
        benchmark_continuous_discrete_ekf(4);
        benchmark_continuous_discrete_ekf(8);
        benchmark_continuous_discrete_ekf(16);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--ekf-correction") {
        benchmark_dense_ekf_correction(8);
        benchmark_dense_ekf_correction(32);
        benchmark_dense_ekf_correction(64);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--held-input") {
        benchmark_held_input_overload(4, 4);
        benchmark_held_input_overload(8, 8);
        benchmark_held_input_overload(16, 16);
        return 0;
    }
    benchmark_prediction(32);
    benchmark_prediction(128);
    benchmark_prediction(512);
}

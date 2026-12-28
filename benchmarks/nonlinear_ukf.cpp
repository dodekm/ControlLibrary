#include <control_library/unscented_kalman_filter.hpp>

#include "../src/positive_semidefinite.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    NonlinearDiscreteSystem system;
    Matrix process_covariance;
    Matrix measurement_covariance;
    Vector initial_state;
    Matrix initial_covariance;
    Vector input;
    Vector measurement;
    Vector predicted_state;
    Matrix predicted_covariance;
    Vector posterior_state;
    Matrix posterior_covariance;
};

struct Timing {
    double median_ms;
    double minimum_ms;
    double maximum_ms;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Workload make_workload(Eigen::Index n) {
    Vector transition_linear(n), transition_quadratic(n), transition_input(n);
    Vector output_linear(n), output_quadratic(n), output_input(n);
    Vector initial_state(n), input(1), measurement(n);
    Matrix process = Matrix::Zero(n, n), measurement_noise = Matrix::Zero(n, n);
    Matrix initial_covariance = Matrix::Zero(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double index = static_cast<double>(i + 1);
        transition_linear[i] = i == 0 ? 0.86 : 0.70 + 0.003 * static_cast<double>(i % 40);
        transition_quadratic[i] = i == 0 ? 0.075 : 0.0;
        transition_input[i] = i == 0 ? 0.04 : 0.01 * std::sin(0.07 * index);
        output_linear[i] = i == 0 ? 0.91 : 0.76 + 0.002 * static_cast<double>(i % 30);
        output_quadratic[i] = i == 0 ? 0.055 : 0.0;
        output_input[i] = i == 0 ? 0.03 : 0.006 * std::cos(0.09 * index);
        initial_state[i] = i == 0 ? 0.24 : 0.1 * std::sin(0.13 * index);
        initial_covariance(i, i) = i == 0 ? 0.18 : 0.08 + 0.001 * static_cast<double>(i % 10);
        process(i, i) = 0.002 + 0.0001 * static_cast<double>(i % 5);
        measurement_noise(i, i) = 0.025 + 0.0002 * static_cast<double>(i % 7);
    }
    input[0] = 0.12;

    const NonlinearDiscreteSystem system{
        n,
        1,
        n,
        0.02,
        [transition_linear, transition_quadratic, transition_input](const Vector& state,
                                                                    const Vector& u) {
            Vector next(state.size());
            for (Eigen::Index i = 0; i < state.size(); ++i)
                next[i] = transition_linear[i] * state[i] +
                          transition_quadratic[i] * state[i] * state[i] +
                          transition_input[i] * u[0];
            return next;
        },
        [output_linear, output_quadratic, output_input](const Vector& state, const Vector& u) {
            Vector output(state.size());
            for (Eigen::Index i = 0; i < state.size(); ++i)
                output[i] = output_linear[i] * state[i] +
                            output_quadratic[i] * state[i] * state[i] + output_input[i] * u[0];
            return output;
        }};

    Vector predicted_state(n);
    Matrix predicted_covariance = Matrix::Zero(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double mean = initial_state[i];
        const double variance = initial_covariance(i, i);
        const double linear = transition_linear[i];
        const double quadratic = transition_quadratic[i];
        predicted_state[i] = linear * mean + quadratic * (mean * mean + variance) +
                             transition_input[i] * input[0];
        predicted_covariance(i, i) =
            (linear + 2.0 * quadratic * mean) * (linear + 2.0 * quadratic * mean) * variance +
            static_cast<double>(n + 1) * quadratic * quadratic * variance * variance +
            process(i, i);
    }

    Vector posterior_state(n);
    Matrix posterior_covariance = Matrix::Zero(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double mean = predicted_state[i];
        const double variance = predicted_covariance(i, i);
        const double linear = output_linear[i];
        const double quadratic = output_quadratic[i];
        const double output_mean = linear * mean + quadratic * (mean * mean + variance) +
                                   output_input[i] * input[0];
        const double cross = linear * variance + 2.0 * quadratic * mean * variance;
        const double innovation_variance =
            (linear + 2.0 * quadratic * mean) * (linear + 2.0 * quadratic * mean) * variance +
            static_cast<double>(n + 1) * quadratic * quadratic * variance * variance +
            measurement_noise(i, i);
        measurement[i] = output_mean + 0.04 * std::sin(0.17 * static_cast<double>(i + 1));
        const double gain = cross / innovation_variance;
        posterior_state[i] = mean + gain * (measurement[i] - output_mean);
        posterior_covariance(i, i) = variance - cross * gain;
    }

    return {system,
            std::move(process),
            std::move(measurement_noise),
            std::move(initial_state),
            std::move(initial_covariance),
            std::move(input),
            std::move(measurement),
            std::move(predicted_state),
            std::move(predicted_covariance),
            std::move(posterior_state),
            std::move(posterior_covariance)};
}

double validate(const EstimatorResult& result, const Vector& expected_state,
                const Matrix& expected_covariance, const char* stage) {
    const double state_scale = std::max(1.0, expected_state.stableNorm());
    const double covariance_scale = std::max(1.0, expected_covariance.stableNorm());
    const double state_error = (result.state - expected_state).stableNorm();
    const double covariance_error = (result.covariance - expected_covariance).stableNorm();
    const double symmetry_error =
        (result.covariance - result.covariance.transpose()).stableNorm();
    if (!result.complete() || !result.state.allFinite() || !result.covariance.allFinite() ||
        state_error > 2e-10 * state_scale || covariance_error > 2e-10 * covariance_scale ||
        symmetry_error > 2e-12 * covariance_scale) {
        std::ostringstream message;
        message << std::setprecision(17) << "Nonlinear UKF " << stage
                << " reference error: state=" << state_error << ", covariance=" << covariance_error
                << ", symmetry=" << symmetry_error << ", state0=" << result.state(0) << "/"
                << expected_state(0) << ", variance0=" << result.covariance(0, 0) << "/"
                << expected_covariance(0, 0);
        throw std::runtime_error(message.str());
    }
    return result.state.sum() + result.covariance.trace();
}

template <typename Prepare, typename Run, typename Verify>
Timing measure(Prepare prepare, Run run, Verify verify) {
    constexpr int repetitions = 9;
    prepare();
    const double expected = verify(run());
    for (int warmup = 0; warmup < 2; ++warmup) {
        prepare();
        if (std::abs(verify(run()) - expected) > 1e-10 * std::max(1.0, std::abs(expected)))
            throw std::runtime_error("Nonlinear UKF warmup changed its witness");
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        prepare();
        const auto start = Clock::now();
        const auto result = run();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        if (std::abs(verify(result) - expected) > 1e-10 * std::max(1.0, std::abs(expected)))
            throw std::runtime_error("Nonlinear UKF repeated result changed its witness");
    }
    return {median(timings), *std::min_element(timings.begin(), timings.end()),
            *std::max_element(timings.begin(), timings.end())};
}

void benchmark_dimension(Eigen::Index n) {
    const Workload workload = make_workload(n);
    UnscentedKalmanFilter prediction_filter(workload.system, workload.process_covariance,
                                           workload.measurement_covariance,
                                           workload.initial_state, workload.initial_covariance,
                                           {1.0, 2.0, 0.0});
    const auto prepare_prediction = [&] {
        prediction_filter.reset(workload.initial_state, workload.initial_covariance);
    };
    const auto predict = [&] { return prediction_filter.predict(workload.input); };
    const Timing prediction = measure(
        prepare_prediction, predict, [&](const EstimatorResult& result) {
            return validate(result, workload.predicted_state, workload.predicted_covariance,
                            "prediction");
        });

    UnscentedKalmanFilter correction_filter(workload.system, Matrix::Zero(n, n),
                                            workload.measurement_covariance,
                                            workload.predicted_state, workload.predicted_covariance,
                                            {1.0, 2.0, 0.0});
    const auto prepare_correction = [&] {
        correction_filter.reset(workload.predicted_state, workload.predicted_covariance);
    };
    const auto correct = [&] { return correction_filter.correct(workload.measurement, workload.input); };
    const Timing correction = measure(
        prepare_correction, correct, [&](const EstimatorResult& result) {
            return validate(result, workload.posterior_state, workload.posterior_covariance,
                            "correction");
        });

    std::cout << "Nonlinear diagonal-quadratic UKF, state/output=" << n
              << ", median of 9 public calls after two warmups\n"
              << std::setprecision(10) << "Predict " << prediction.median_ms << " ms ["
              << prediction.minimum_ms << ", " << prediction.maximum_ms << "]\n"
              << "Correct " << correction.median_ms << " ms [" << correction.minimum_ms << ", "
              << correction.maximum_ms << "]\n";
}

Matrix dense_covariance(Eigen::Index n, double diagonal_scale, double coupling_scale) {
    Matrix factor = Matrix::Zero(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        factor(i, i) = diagonal_scale * (1.0 + 0.01 * static_cast<double>(i % 7));
        for (Eigen::Index j = 0; j < i; ++j) {
            factor(i, j) = coupling_scale *
                           std::sin(0.13 * static_cast<double>((i + 1) * (j + 2))) /
                           std::sqrt(static_cast<double>(n));
        }
    }
    return factor * factor.transpose();
}

void benchmark_dense_covariance_dimension(Eigen::Index n) {
    Matrix transition = Matrix::Zero(n, n);
    Matrix output = Matrix::Zero(n, n);
    Vector initial_state(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        initial_state[i] = 0.2 * std::sin(0.19 * static_cast<double>(i + 1));
        for (Eigen::Index j = 0; j < n; ++j) {
            const double index = static_cast<double>((i + 1) * (j + 2));
            transition(i, j) = (i == j ? 0.48 : 0.0) +
                               0.16 * std::cos(0.11 * index) / static_cast<double>(n);
            output(i, j) = (i == j ? 0.82 : 0.0) +
                           0.12 * std::sin(0.09 * index) / static_cast<double>(n);
        }
    }
    const Matrix initial_covariance = dense_covariance(n, 0.24, 0.08);
    const Matrix process_covariance = dense_covariance(n, 0.018, 0.005);
    const Matrix measurement_covariance = dense_covariance(n, 0.11, 0.025);
    const Vector input(0);
    const NonlinearDiscreteSystem system{
        n,
        0,
        n,
        0.02,
        [transition](const Vector& state, const Vector&) { return Vector(transition * state); },
        [output](const Vector& state, const Vector&) { return Vector(output * state); }};
    const DiscreteStateSpace reference_model{transition, Matrix(n, 0), output, Matrix(n, 0), 0.02};

    KalmanFilter reference(reference_model, process_covariance, measurement_covariance,
                           initial_state, initial_covariance);
    const auto reference_prediction = reference.predict(input);
    if (!reference_prediction.complete()) {
        throw std::runtime_error("Dense-covariance Kalman prediction reference failed");
    }
    Vector measurement = output * reference.state();
    for (Eigen::Index i = 0; i < n; ++i) {
        measurement[i] += 0.025 * std::sin(0.17 * static_cast<double>(i + 1));
    }
    const auto reference_correction = reference.correct(measurement, input);
    if (!reference_correction.complete()) {
        throw std::runtime_error("Dense-covariance Kalman correction reference failed");
    }

    UnscentedKalmanFilter prediction_filter(system, process_covariance,
                                           measurement_covariance, initial_state,
                                           initial_covariance, {0.8, 2.0, 0.0});
    const auto prepare_prediction = [&] {
        prediction_filter.reset(initial_state, initial_covariance);
    };
    const auto prediction = measure(
        prepare_prediction, [&] { return prediction_filter.predict(input); },
        [&](const EstimatorResult& result) {
            return validate(result, reference_prediction.state, reference_prediction.covariance,
                            "dense-covariance linear prediction");
        });

    UnscentedKalmanFilter correction_filter(system, Matrix::Zero(n, n), measurement_covariance,
                                           reference_prediction.state,
                                           reference_prediction.covariance, {0.8, 2.0, 0.0});
    const auto prepare_correction = [&] {
        correction_filter.reset(reference_prediction.state, reference_prediction.covariance);
    };
    const auto correction = measure(
        prepare_correction,
        [&] { return correction_filter.correct(measurement, input); },
        [&](const EstimatorResult& result) {
            return validate(result, reference_correction.state, reference_correction.covariance,
                            "dense-covariance linear correction");
        });

    std::cout << "Coupled linear UKF with dense correlated covariance, state/output=" << n
              << ", median of 9 public calls after two warmups\n"
              << std::setprecision(10) << "Predict " << prediction.median_ms << " ms ["
              << prediction.minimum_ms << ", " << prediction.maximum_ms << "]\n"
              << "Correct " << correction.median_ms << " ms [" << correction.minimum_ms << ", "
              << correction.maximum_ms << "]\n";
}

struct ReferenceTransform {
    Matrix input_deviations;
    Matrix output_deviations;
    Vector mean;
};

ReferenceTransform reference_transform(const Vector& center, const Matrix& covariance,
                                       const std::function<Vector(const Vector&, const Vector&)>& map,
                                       const Vector& input, const Vector& mean_weights, double spread) {
    const Eigen::Index n = center.size();
    const Matrix point_offsets = spread * Matrix(Eigen::LLT<Matrix>(covariance).matrixL());
    Matrix sigma = center.replicate(1, 2 * n + 1);
    sigma.middleCols(1, n) += point_offsets;
    sigma.rightCols(n) -= point_offsets;
    const Vector central = map(center, input);
    Matrix mapped(central.size(), sigma.cols());
    mapped.col(0) = central;
    for (Eigen::Index j = 1; j < sigma.cols(); ++j)
        mapped.col(j) = map(sigma.col(j), input);
    const Vector mean = mapped * mean_weights;
    return {sigma.colwise() - center, mapped.colwise() - mean, mean};
}

void benchmark_coupled_nonlinear_sequence(Eigen::Index n, Eigen::Index m) {
    Matrix transition(n, n), output(m, n);
    Vector initial(n);
    for (Eigen::Index j = 0; j < n; ++j) {
        initial(j) = 0.16 * std::cos(0.23 * static_cast<double>(j + 1));
        for (Eigen::Index i = 0; i < n; ++i)
            transition(i, j) = (i == j ? 0.57 : 0.0) +
                               0.12 * std::cos(0.11 * static_cast<double>((i + 1) * (j + 2))) / n;
        for (Eigen::Index i = 0; i < m; ++i)
            output(i, j) = (i == j ? 0.76 : 0.0) +
                           0.16 * std::sin(0.13 * static_cast<double>((i + 1) * (j + 1))) / n;
    }
    const NonlinearDiscreteSystem system{
        n, 0, m, 0.02,
        [transition](const Vector& x, const Vector&) -> Vector {
            const Vector linear = transition * x;
            return (linear.array() + 0.13 * linear.array().square()).matrix();
        },
        [output](const Vector& x, const Vector&) -> Vector {
            const Vector linear = output * x;
            return (linear.array() + 0.18 * linear.array().square()).matrix();
        }};
    const Matrix raw_prior = dense_covariance(n, 0.24, 0.019);
    const Matrix prior = 0.5 * raw_prior + 0.5 * raw_prior.transpose();
    const Matrix process = dense_covariance(n, 0.044, 0.004);
    const Matrix noise = dense_covariance(m, 0.11, 0.015);
    const Vector input(0);
    constexpr double alpha = 0.45;
    constexpr int cycles = 10;
    const double spread = alpha * std::sqrt(static_cast<double>(n));
    Vector mean_weights = Vector::Constant(2 * n + 1, 0.5 / (spread * spread));
    mean_weights(0) = 1.0 - static_cast<double>(n) / (spread * spread);
    Vector covariance_weights = mean_weights;
    covariance_weights(0) += 3.0 - alpha * alpha;

    std::vector<Vector> measurements;
    std::vector<EstimatorResult> reference;
    Vector state = initial;
    Matrix covariance = prior;
    for (int k = 0; k < cycles; ++k) {
        const auto predicted = reference_transform(state, covariance, system.g, input,
                                                   mean_weights, spread);
        state = predicted.mean;
        covariance.noalias() = (predicted.output_deviations * covariance_weights.asDiagonal()) *
                               predicted.output_deviations.transpose();
        covariance += process;
        covariance = (0.5 * (covariance + covariance.transpose())).eval();
        reference.push_back({state, covariance, NumericalStatus::success, {}});
        const auto measured = reference_transform(state, covariance, system.h, input,
                                                  mean_weights, spread);
        Vector observation = measured.mean;
        for (Eigen::Index i = 0; i < m; ++i)
            observation(i) += 0.035 * std::sin(0.19 * static_cast<double>((i + 1) * (k + 2)));
        measurements.push_back(observation);
        const Matrix innovation = (measured.output_deviations * covariance_weights.asDiagonal()) *
                                  measured.output_deviations.transpose() + noise;
        const Matrix cross = (measured.input_deviations * covariance_weights.asDiagonal()) *
                              measured.output_deviations.transpose();
        const Matrix gain = innovation.llt().solve(cross.transpose()).transpose();
        state.noalias() += gain * (observation - measured.mean);
        covariance.noalias() -= cross * gain.transpose();
        covariance = (0.5 * (covariance + covariance.transpose())).eval();
        reference.push_back({state, covariance, NumericalStatus::success, {}});
    }

    UnscentedKalmanFilter filter(system, process, noise, initial, prior, {alpha, 2.0, 0.0});
    const auto reset = [&] {
        filter.reset(initial, prior);
        return true;
    };
    const Timing reset_timing = measure([] {}, reset, [&](bool) {
        if (!filter.state().isApprox(initial, 0.0) || !filter.covariance().isApprox(prior, 0.0))
            throw std::runtime_error("UKF reset changed the input estimate");
        return filter.state().sum();
    });
    const Timing first = measure([] {}, [&] {
        filter.reset(initial, prior);
        return filter.predict(input);
    }, [&](const EstimatorResult& result) {
        return validate(result, reference.front().state, reference.front().covariance, "first prediction");
    });
    const Timing sequence = measure([] {}, [&] {
        filter.reset(initial, prior);
        std::vector<EstimatorResult> trace;
        trace.reserve(2 * cycles);
        for (const Vector& measurement : measurements) {
            trace.push_back(filter.predict(input));
            trace.push_back(filter.correct(measurement, input));
        }
        return trace;
    }, [&](const std::vector<EstimatorResult>& trace) {
        double checksum = 0.0;
        for (std::size_t i = 0; i < trace.size(); ++i)
            checksum += validate(trace[i], reference[i].state, reference[i].covariance, "coupled nonlinear");
        return checksum;
    });
    std::cout << "Coupled nonlinear UKF, states/outputs=" << n << '/' << m
              << ", reset and " << cycles << " cycles, median of 9 after two warmups\n"
              << std::setprecision(10)
              << "Reset " << reset_timing.median_ms << " ms [" << reset_timing.minimum_ms << ", "
              << reset_timing.maximum_ms << "]\n"
              << "First " << first.median_ms << " ms [" << first.minimum_ms << ", "
              << first.maximum_ms << "]\n"
              << "Sequence " << sequence.median_ms << " ms [" << sequence.minimum_ms << ", "
              << sequence.maximum_ms << "]\n";
}

void benchmark_psd_validation(Eigen::Index n) {
    constexpr Eigen::Index matrix_count = 8;
    std::vector<Matrix> covariances;
    covariances.reserve(matrix_count);
    double expected_scale_sum = 0.0;
    for (Eigen::Index index = 0; index < matrix_count; ++index) {
        covariances.push_back(dense_covariance(
            n, 0.28 + 0.002 * static_cast<double>(index),
            0.07 + 0.001 * static_cast<double>(index)));
        expected_scale_sum += covariances.back().cwiseAbs().maxCoeff();
    }
    const Eigen::Index checks_per_batch = n <= 16 ? 400 : n <= 32 ? 100 : n <= 64 ? 25 : 6;
    const auto validate_batch = [&] {
        double scale_sum = 0.0;
        for (Eigen::Index check = 0; check < checks_per_batch; ++check) {
            const auto& covariance =
                covariances[static_cast<std::size_t>(check % matrix_count)];
            scale_sum += detail::validate_positive_semidefinite(covariance, "UKF benchmark P");
        }
        return scale_sum;
    };
    const Timing timing = measure(
        [] {}, validate_batch, [&](double scale_sum) {
            const double expected = expected_scale_sum *
                                    static_cast<double>(checks_per_batch / matrix_count) +
                                    [&] {
                                        double remainder = 0.0;
                                        for (Eigen::Index index = 0;
                                             index < checks_per_batch % matrix_count; ++index) {
                                            remainder += covariances[static_cast<std::size_t>(index)]
                                                             .cwiseAbs()
                                                             .maxCoeff();
                                        }
                                        return remainder;
                                    }();
            if (std::abs(scale_sum - expected) >
                1e-12 * std::max(1.0, std::abs(expected))) {
                throw std::runtime_error("PSD validation changed the covariance scale");
            }
            return scale_sum;
        });
    std::cout << "Dense positive-definite covariance validation, state dimension=" << n
              << ", " << checks_per_batch << " validations per batch, median of 9 batches\n"
              << std::setprecision(10) << "Per validation "
              << 1000.0 * timing.median_ms / static_cast<double>(checks_per_batch) << " us ["
              << 1000.0 * timing.minimum_ms / static_cast<double>(checks_per_batch) << ", "
              << 1000.0 * timing.maximum_ms / static_cast<double>(checks_per_batch) << "]\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc > 1 && std::string(argv[1]) == "--dense") {
            benchmark_dense_covariance_dimension(8);
            benchmark_dense_covariance_dimension(16);
            benchmark_dense_covariance_dimension(32);
            benchmark_dense_covariance_dimension(64);
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--coupled-nonlinear") {
            benchmark_coupled_nonlinear_sequence(8, 4);
            benchmark_coupled_nonlinear_sequence(16, 8);
            benchmark_coupled_nonlinear_sequence(32, 16);
            benchmark_coupled_nonlinear_sequence(64, 24);
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--psd") {
            benchmark_psd_validation(16);
            benchmark_psd_validation(32);
            benchmark_psd_validation(64);
            benchmark_psd_validation(128);
            return 0;
        }
        benchmark_dimension(2);
        benchmark_dimension(8);
        benchmark_dimension(32);
        benchmark_dimension(64);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

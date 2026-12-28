#include <control_library/unscented_kalman_filter.hpp>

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

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct FilterPair {
    UnscentedKalmanFilter unscented;
    KalmanFilter linear;
    Vector input;
    Vector measurement;
    Vector initial_state;
    Matrix initial_covariance;
};

FilterPair make_filters(Eigen::Index dimension) {
    const Eigen::Index outputs = dimension / 2;
    Matrix transition = Matrix::Zero(dimension, dimension);
    Matrix measurement_map = Matrix::Zero(outputs, dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        transition(i, i) = 0.7 + 0.002 * static_cast<double>(i % 40);
        if (i > 0) {
            transition(i, i - 1) = 0.015;
        }
        if (i + 1 < dimension) {
            transition(i, i + 1) = -0.01;
        }
    }
    for (Eigen::Index row = 0; row < outputs; ++row) {
        measurement_map(row, 2 * row) = 1.0;
        measurement_map(row, 2 * row + 1) = 0.1;
    }
    Matrix lower = Matrix::Zero(dimension, dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        lower(i, i) = 0.2 + 0.002 * static_cast<double>(i % 30);
        if (i > 0) {
            lower(i, i - 1) = 0.01;
        }
    }
    const Matrix initial_covariance = lower * lower.transpose();
    Matrix process = Matrix::Zero(dimension, dimension);
    process.diagonal().setConstant(1e-4);
    Matrix measurement_noise = Matrix::Zero(outputs, outputs);
    measurement_noise.diagonal().setConstant(0.01);
    const Vector initial_state = Vector::LinSpaced(dimension, -0.3, 0.4).array().sin().matrix();
    Vector measurement(outputs);
    for (Eigen::Index i = 0; i < outputs; ++i) {
        measurement(i) = 0.2 * std::cos(0.17 * static_cast<double>(i + 1));
    }
    const Vector input(0);

    const NonlinearDiscreteSystem system{
        dimension,
        0,
        outputs,
        0.02,
        [transition](const Vector& state, const Vector&) { return Vector(transition * state); },
        [measurement_map](const Vector& state, const Vector&) {
            return Vector(measurement_map * state);
        }};
    const DiscreteStateSpace linear_model{transition, Matrix(dimension, 0), measurement_map,
                                          Matrix(outputs, 0), 0.02};
    UnscentedKalmanFilter unscented(system, process, measurement_noise, initial_state,
                                    initial_covariance, {1.0, 2.0, 0.0});
    KalmanFilter linear(linear_model, process, measurement_noise, initial_state,
                        initial_covariance);
    return {std::move(unscented), std::move(linear), input,
            measurement,          initial_state,     initial_covariance};
}

struct Timing {
    double milliseconds;
    double checksum;
};

template <typename Filter>
Timing measure(Filter& filter, const Vector& input, const Vector& measurement, int updates) {
    const auto start = Clock::now();
    double checksum = 0.0;
    for (int step = 0; step < updates; ++step) {
        if (!filter.predict(input).complete()) {
            throw std::runtime_error("UKF/KF prediction failed during timing");
        }
        const auto corrected = filter.correct(measurement, input);
        if (!corrected.complete()) {
            throw std::runtime_error("UKF/KF correction failed during timing");
        }
        checksum += corrected.state.sum() + corrected.covariance.diagonal().sum();
    }
    return {std::chrono::duration<double, std::milli>(Clock::now() - start).count(), checksum};
}

void benchmark_dimension(Eigen::Index dimension, int updates_per_batch) {
    auto filters = make_filters(dimension);
    std::vector<double> unscented_times, linear_times;
    double checksum = 0.0;
    double maximum_state_error = 0.0;
    double maximum_covariance_error = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        filters.unscented.reset(filters.initial_state, filters.initial_covariance);
        filters.linear.reset(filters.initial_state, filters.initial_covariance);
        (void)measure(filters.unscented, filters.input, filters.measurement, updates_per_batch);
        (void)measure(filters.linear, filters.input, filters.measurement, updates_per_batch);
    }
    for (int repetition = 0; repetition < 9; ++repetition) {
        filters.unscented.reset(filters.initial_state, filters.initial_covariance);
        filters.linear.reset(filters.initial_state, filters.initial_covariance);
        Timing first, second;
        if (repetition % 2 == 0) {
            first =
                measure(filters.unscented, filters.input, filters.measurement, updates_per_batch);
            second = measure(filters.linear, filters.input, filters.measurement, updates_per_batch);
            unscented_times.push_back(first.milliseconds);
            linear_times.push_back(second.milliseconds);
        } else {
            first = measure(filters.linear, filters.input, filters.measurement, updates_per_batch);
            second =
                measure(filters.unscented, filters.input, filters.measurement, updates_per_batch);
            linear_times.push_back(first.milliseconds);
            unscented_times.push_back(second.milliseconds);
        }
        if (std::abs(first.checksum - second.checksum) > 2e-8) {
            throw std::runtime_error("Linear UKF and KF results disagree");
        }
        maximum_state_error = std::max(maximum_state_error,
                                       (filters.unscented.state() - filters.linear.state()).norm());
        maximum_covariance_error =
            std::max(maximum_covariance_error,
                     (filters.unscented.covariance() - filters.linear.covariance()).norm());
        checksum += first.checksum + second.checksum;
    }

    const double unscented_median = median(unscented_times);
    const double linear_median = median(linear_times);
    std::cout << "Linear UKF/KF, state " << dimension << ", output " << dimension / 2
              << ", updates per batch " << updates_per_batch << ", median of 9\n"
              << std::setprecision(10) << "UKF " << unscented_median << " ms, range "
              << *std::min_element(unscented_times.begin(), unscented_times.end()) << " to "
              << *std::max_element(unscented_times.begin(), unscented_times.end()) << " ms\n"
              << "KF " << linear_median << " ms, range "
              << *std::min_element(linear_times.begin(), linear_times.end()) << " to "
              << *std::max_element(linear_times.begin(), linear_times.end()) << " ms\n"
              << "KF-to-UKF ratio " << linear_median / unscented_median
              << ", maximum state/covariance "
              << "errors " << maximum_state_error << ' ' << maximum_covariance_error
              << ", checksum " << checksum << '\n';
}

} // namespace

int main() {
    std::cout << std::fixed;
    benchmark_dimension(2, 32);
    benchmark_dimension(8, 8);
    benchmark_dimension(32, 2);
}

#include <control_library/kalman_smoother.hpp>

#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct SmootherFixture {
    std::vector<EstimatorResult> filtered;
    std::vector<RtsInterval> intervals;
    Matrix expected_states;
    Matrix expected_variances;
    Matrix expected_lag_covariances;
};

struct SmootherError {
    double mean;
    double covariance;
    double lag;
};

struct DenseSmootherFixture {
    std::vector<EstimatorResult> filtered;
    std::vector<RtsInterval> intervals;
    Matrix expected_states;
    std::vector<Matrix> expected_covariances;
    std::vector<Matrix> expected_lag_covariances;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

SmootherFixture make_fixture(Eigen::Index dimension, Eigen::Index nodes) {
    Vector transition(dimension), process_noise(dimension), filtered_variance(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        transition(i) = 0.65 + 0.002 * static_cast<double>(i % 40);
        process_noise(i) = 0.2 + 0.002 * static_cast<double>(i % 5);
        filtered_variance(i) = 0.1 + 0.001 * static_cast<double>(i);
    }

    SmootherFixture fixture;
    fixture.filtered.reserve(static_cast<std::size_t>(nodes));
    fixture.intervals.reserve(static_cast<std::size_t>(nodes - 1));
    fixture.expected_states.resize(dimension, nodes);
    fixture.expected_variances.resize(dimension, nodes);
    fixture.expected_lag_covariances.resize(dimension, nodes - 1);
    for (Eigen::Index node = 0; node < nodes; ++node) {
        Vector mean(dimension);
        for (Eigen::Index i = 0; i < dimension; ++i) {
            mean(i) = 0.2 * std::sin(0.013 * static_cast<double>((i + 1) * node)) +
                      0.1 * std::cos(0.07 * static_cast<double>(i + 2 * node));
        }
        Matrix covariance = filtered_variance.asDiagonal();
        fixture.filtered.push_back(
            {std::move(mean), std::move(covariance), NumericalStatus::success, {}});
    }
    for (Eigen::Index node = 0; node + 1 < nodes; ++node) {
        fixture.intervals.push_back(
            {transition.asDiagonal(), process_noise.asDiagonal(), Vector{}});
    }

    fixture.expected_states.col(nodes - 1) = fixture.filtered.back().state;
    fixture.expected_variances.col(nodes - 1) = filtered_variance;
    for (Eigen::Index node = nodes - 1; node-- > 0;) {
        for (Eigen::Index i = 0; i < dimension; ++i) {
            const double a = transition(i);
            const double p = filtered_variance(i);
            const double q = process_noise(i);
            const double forecast = (p * a) * a + q;
            const double gain = (p * a) / forecast;
            const double next_mean = fixture.expected_states(i, node + 1);
            const double filtered_mean = fixture.filtered[static_cast<std::size_t>(node)].state(i);
            const double next_variance = fixture.expected_variances(i, node + 1);
            const double lag = gain * next_variance;
            fixture.expected_states(i, node) =
                filtered_mean + gain * (next_mean - a * filtered_mean);
            fixture.expected_variances(i, node) =
                lag * gain + (1.0 - gain * a) * (1.0 - gain * a) * p + gain * gain * q;
            fixture.expected_lag_covariances(i, node) = lag;
        }
    }
    return fixture;
}

SmootherError check_result(const RtsResult& result, const SmootherFixture& fixture) {
    if (!result.complete() || result.smoothed.size() != fixture.filtered.size() ||
        result.lag_one_covariances.size() != fixture.intervals.size()) {
        throw std::runtime_error("RTS scaling benchmark failed");
    }
    Matrix states(fixture.expected_states.rows(), fixture.expected_states.cols());
    Matrix variances(fixture.expected_variances.rows(), fixture.expected_variances.cols());
    Matrix lag_covariances(fixture.expected_lag_covariances.rows(),
                           fixture.expected_lag_covariances.cols());
    for (std::size_t node = 0; node < result.smoothed.size(); ++node) {
        states.col(static_cast<Eigen::Index>(node)) = result.smoothed[node].state;
        variances.col(static_cast<Eigen::Index>(node)) =
            result.smoothed[node].covariance.diagonal();
        if (!result.smoothed[node].covariance.isDiagonal(0.0)) {
            throw std::runtime_error("Independent RTS coordinates acquired cross covariance");
        }
    }
    for (std::size_t node = 0; node < result.lag_one_covariances.size(); ++node) {
        lag_covariances.col(static_cast<Eigen::Index>(node)) =
            result.lag_one_covariances[node].diagonal();
        if (!result.lag_one_covariances[node].isDiagonal(0.0)) {
            throw std::runtime_error("Independent RTS coordinates acquired lag cross covariance");
        }
    }
    const double mean_error = (states - fixture.expected_states).stableNorm();
    const double covariance_error = (variances - fixture.expected_variances).stableNorm();
    const double lag_error = (lag_covariances - fixture.expected_lag_covariances).stableNorm();
    if (mean_error > 2e-10 || covariance_error > 2e-10 || lag_error > 2e-10) {
        throw std::runtime_error("RTS result differs from the scalar backward-recursion oracle");
    }
    return {mean_error, covariance_error, lag_error};
}

void benchmark_case(Eigen::Index dimension, Eigen::Index nodes) {
    const auto fixture = make_fixture(dimension, nodes);
    const auto validate = [&] {
        const auto result = smooth_rts(fixture.filtered, fixture.intervals);
        return check_result(result, fixture);
    };
    (void)validate();
    constexpr int repetitions = 9;
    std::vector<double> timings;
    SmootherError error{};
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate();
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = smooth_rts(fixture.filtered, fixture.intervals);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        error = check_result(result, fixture);
    }
    std::cout << "Diagonal RTS, n=" << dimension << ", nodes=" << nodes << ", median of 9\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Scaled mean/covariance/lag errors " << error.mean << ' ' << error.covariance
              << ' ' << error.lag << '\n';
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

DenseSmootherFixture make_dense_fixture(Eigen::Index dimension, Eigen::Index nodes) {
    const Eigen::Index outputs = std::min<Eigen::Index>(4, dimension);
    Matrix transition = Matrix::Zero(dimension, dimension);
    Matrix observation = Matrix::Zero(outputs, dimension);
    Vector initial_state(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        initial_state[i] = 0.25 * std::sin(0.17 * static_cast<double>(i + 1));
        for (Eigen::Index j = 0; j < dimension; ++j) {
            const double index = static_cast<double>((i + 1) * (j + 2));
            transition(i, j) = (i == j ? 0.61 : 0.0) +
                               0.08 * std::sin(0.11 * index) / static_cast<double>(dimension);
        }
    }
    for (Eigen::Index i = 0; i < outputs; ++i) {
        for (Eigen::Index j = 0; j < dimension; ++j) {
            const double index = static_cast<double>((i + 1) * (j + 1));
            observation(i, j) = (i == j ? 0.72 : 0.0) +
                                0.35 * std::cos(0.09 * index) /
                                    std::sqrt(static_cast<double>(dimension));
        }
    }

    const Matrix initial_covariance = dense_covariance(dimension, 0.30, 0.09);
    const Matrix process_covariance = dense_covariance(dimension, 0.045, 0.012);
    const Matrix measurement_covariance = dense_covariance(outputs, 0.13, 0.025);

    Matrix truth(dimension, nodes);
    Matrix measurements(outputs, nodes);
    truth.col(0) = initial_state + Vector::Constant(dimension, 0.03);
    for (Eigen::Index node = 0; node < nodes; ++node) {
        if (node > 0) {
            truth.col(node) = transition * truth.col(node - 1);
            for (Eigen::Index i = 0; i < dimension; ++i) {
                truth(i, node) += 0.02 * std::sin(0.23 * static_cast<double>((i + 1) * node));
            }
        }
        measurements.col(node) = observation * truth.col(node);
        for (Eigen::Index i = 0; i < outputs; ++i) {
            measurements(i, node) +=
                0.04 * std::cos(0.19 * static_cast<double>((i + 1) * (node + 1)));
        }
    }

    DenseSmootherFixture fixture;
    fixture.filtered.reserve(static_cast<std::size_t>(nodes));
    fixture.intervals.reserve(static_cast<std::size_t>(nodes - 1));
    fixture.expected_states.resize(dimension, nodes);
    fixture.expected_covariances.reserve(static_cast<std::size_t>(nodes));
    fixture.expected_lag_covariances.reserve(static_cast<std::size_t>(nodes - 1));

    Vector filtered_state = initial_state;
    Matrix filtered_covariance = initial_covariance;
    for (Eigen::Index node = 0; node < nodes; ++node) {
        if (node > 0) {
            filtered_state = transition * filtered_state;
            filtered_covariance = transition * filtered_covariance * transition.transpose() +
                                 process_covariance;
            filtered_covariance =
                0.5 * filtered_covariance + 0.5 * Matrix(filtered_covariance.transpose());
        }
        const Vector measurement = measurements.col(node);
        const Matrix state_measurement_cross = filtered_covariance * observation.transpose();
        const Matrix innovation_covariance =
            observation * state_measurement_cross + measurement_covariance;
        const Eigen::LLT<Matrix> innovation_factor(innovation_covariance);
        if (innovation_factor.info() != Eigen::Success) {
            throw std::runtime_error("Dense RTS forward-reference factorization failed");
        }
        const Matrix gain =
            innovation_factor.solve(state_measurement_cross.transpose()).transpose();
        filtered_state += gain * (measurement - observation * filtered_state);
        const Matrix left = filtered_covariance - gain * state_measurement_cross.transpose();
        const Matrix adjustment = gain * measurement_covariance - left * observation.transpose();
        filtered_covariance =
            left + adjustment * gain.transpose();
        filtered_covariance =
            0.5 * filtered_covariance + 0.5 * Matrix(filtered_covariance.transpose());
        fixture.filtered.push_back(
            {filtered_state, filtered_covariance, NumericalStatus::success, {}});
        if (node + 1 < nodes) {
            fixture.intervals.push_back({transition, process_covariance, Vector{}});
        }
    }

    const Eigen::Index trajectory_dimension = dimension * nodes;
    const Eigen::Index measurement_count = outputs * nodes;
    Vector prior_mean(trajectory_dimension);
    Matrix prior_covariance = Matrix::Zero(trajectory_dimension, trajectory_dimension);
    prior_mean.head(dimension) = initial_state;
    prior_covariance.topLeftCorner(dimension, dimension) = initial_covariance;
    for (Eigen::Index node = 1; node < nodes; ++node) {
        const Eigen::Index current = node * dimension;
        const Eigen::Index previous = (node - 1) * dimension;
        prior_mean.segment(current, dimension) = transition * prior_mean.segment(previous, dimension);
        for (Eigen::Index earlier = 0; earlier < node; ++earlier) {
            const Eigen::Index column = earlier * dimension;
            const Matrix cross = transition *
                                 prior_covariance.block(previous, column, dimension, dimension);
            prior_covariance.block(current, column, dimension, dimension) = cross;
            prior_covariance.block(column, current, dimension, dimension) = cross.transpose();
        }
        prior_covariance.block(current, current, dimension, dimension) =
            transition * prior_covariance.block(previous, previous, dimension, dimension) *
                transition.transpose() +
            process_covariance;
    }

    Matrix measurement_map = Matrix::Zero(measurement_count, trajectory_dimension);
    Matrix measurement_noise = Matrix::Zero(measurement_count, measurement_count);
    Vector stacked_measurements(measurement_count);
    for (Eigen::Index node = 0; node < nodes; ++node) {
        const Eigen::Index row = node * outputs;
        const Eigen::Index column = node * dimension;
        measurement_map.block(row, column, outputs, dimension) = observation;
        measurement_noise.block(row, row, outputs, outputs) = measurement_covariance;
        stacked_measurements.segment(row, outputs) = measurements.col(node);
    }
    const Matrix prior_measurement_cross = prior_covariance * measurement_map.transpose();
    const Matrix innovation_covariance =
        measurement_map * prior_measurement_cross + measurement_noise;
    const Eigen::LLT<Matrix> factor(innovation_covariance);
    if (factor.info() != Eigen::Success) {
        throw std::runtime_error("Dense RTS batch reference factorization failed");
    }
    const Vector posterior_mean =
        prior_mean + prior_measurement_cross *
                         factor.solve(stacked_measurements - measurement_map * prior_mean);
    Matrix posterior_covariance =
        prior_covariance - prior_measurement_cross *
                              factor.solve(prior_measurement_cross.transpose());
    posterior_covariance = 0.5 * posterior_covariance +
                           0.5 * Matrix(posterior_covariance.transpose());
    for (Eigen::Index node = 0; node < nodes; ++node) {
        const Eigen::Index offset = node * dimension;
        fixture.expected_states.col(node) = posterior_mean.segment(offset, dimension);
        fixture.expected_covariances.push_back(
            posterior_covariance.block(offset, offset, dimension, dimension));
        if (node + 1 < nodes) {
            fixture.expected_lag_covariances.push_back(
                posterior_covariance.block(offset, offset + dimension, dimension, dimension));
        }
    }
    return fixture;
}

SmootherError check_dense_result(const RtsResult& result, const DenseSmootherFixture& fixture) {
    if (!result.complete() || result.smoothed.size() != fixture.filtered.size() ||
        result.lag_one_covariances.size() != fixture.intervals.size()) {
        throw std::runtime_error("Dense RTS benchmark failed to converge");
    }
    double maximum_mean_error = 0.0;
    double maximum_covariance_error = 0.0;
    double maximum_lag_error = 0.0;
    for (std::size_t node = 0; node < result.smoothed.size(); ++node) {
        const auto& estimate = result.smoothed[node];
        const Eigen::Index index = static_cast<Eigen::Index>(node);
        const double mean_scale = std::max(1.0, fixture.expected_states.col(index).stableNorm());
        const double covariance_scale =
            std::max(1.0, fixture.expected_covariances[node].stableNorm());
        maximum_mean_error = std::max(
            maximum_mean_error,
            (estimate.state - fixture.expected_states.col(index)).stableNorm() / mean_scale);
        maximum_covariance_error = std::max(
            maximum_covariance_error,
            (estimate.covariance - fixture.expected_covariances[node]).stableNorm() /
                covariance_scale);
        if (!estimate.state.allFinite() || !estimate.covariance.allFinite() ||
            (estimate.covariance - estimate.covariance.transpose()).stableNorm() >
                1e-10 * covariance_scale) {
            throw std::runtime_error("Dense RTS returned a nonfinite or asymmetric estimate");
        }
    }
    for (std::size_t interval = 0; interval < result.lag_one_covariances.size(); ++interval) {
        const double scale = std::max(1.0, fixture.expected_lag_covariances[interval].stableNorm());
        maximum_lag_error = std::max(
            maximum_lag_error,
            (result.lag_one_covariances[interval] - fixture.expected_lag_covariances[interval])
                    .stableNorm() /
                scale);
    }
    if (maximum_mean_error > 2e-8 || maximum_covariance_error > 2e-8 ||
        maximum_lag_error > 2e-8) {
        throw std::runtime_error("Dense RTS differs from the independent batch Gaussian reference");
    }
    return {maximum_mean_error, maximum_covariance_error, maximum_lag_error};
}

void benchmark_dense_case(Eigen::Index dimension, Eigen::Index nodes) {
    const auto fixture = make_dense_fixture(dimension, nodes);
    constexpr int repetitions = 9;
    std::vector<double> timings;
    SmootherError error{};
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)check_dense_result(smooth_rts(fixture.filtered, fixture.intervals), fixture);
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = smooth_rts(fixture.filtered, fixture.intervals);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        error = check_dense_result(result, fixture);
    }
    std::cout << "Dense coupled RTS, n=" << dimension << ", nodes=" << nodes
              << ", median of 9 after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Scaled mean/covariance/lag errors " << error.mean << ' ' << error.covariance
              << ' ' << error.lag << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc > 1 && std::string(argv[1]) == "--dense") {
        benchmark_dense_case(4, 16);
        benchmark_dense_case(8, 32);
        benchmark_dense_case(16, 32);
        return 0;
    }
    benchmark_case(8, 32);
    benchmark_case(16, 64);
    benchmark_case(32, 128);
}

#include <control_library/statistics.hpp>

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

struct StatisticsOutput {
    Vector mean;
    Matrix covariance;
    double witness;
};

struct Measurement {
    double milliseconds;
    double witness;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Matrix make_data(Eigen::Index rows, Eigen::Index columns) {
    Matrix data(rows, columns);
    for (Eigen::Index j = 0; j < columns; ++j) {
        for (Eigen::Index i = 0; i < rows; ++i) {
            const auto code = (53 * i + 37 * j + i * j) % 1021;
            data(i, j) = static_cast<double>(code - 510) / 512.0;
        }
    }
    return data;
}

StatisticsOutput independent_statistics(const Matrix& data) {
    std::vector<long double> sums(static_cast<std::size_t>(data.cols()), 0.0L);
    for (Eigen::Index row = 0; row < data.rows(); ++row) {
        for (Eigen::Index column = 0; column < data.cols(); ++column) {
            sums[static_cast<std::size_t>(column)] += static_cast<long double>(data(row, column));
        }
    }

    StatisticsOutput expected{Vector(data.cols()), Matrix::Zero(data.cols(), data.cols()), 0.0};
    for (Eigen::Index column = 0; column < data.cols(); ++column) {
        expected.mean(column) = static_cast<double>(sums[static_cast<std::size_t>(column)] /
                                                    static_cast<long double>(data.rows()));
    }
    std::vector<long double> cross_products(static_cast<std::size_t>(data.cols() * data.cols()),
                                            0.0L);
    for (Eigen::Index row = 0; row < data.rows(); ++row) {
        for (Eigen::Index left = 0; left < data.cols(); ++left) {
            const long double a = static_cast<long double>(data(row, left)) -
                                  static_cast<long double>(expected.mean(left));
            for (Eigen::Index right = 0; right < data.cols(); ++right) {
                const long double b = static_cast<long double>(data(row, right)) -
                                      static_cast<long double>(expected.mean(right));
                const auto index = static_cast<std::size_t>(left * data.cols() + right);
                cross_products[index] += a * b;
            }
        }
    }
    const long double divisor = static_cast<long double>(data.rows() - 1);
    for (Eigen::Index left = 0; left < data.cols(); ++left) {
        for (Eigen::Index right = 0; right < data.cols(); ++right) {
            const auto index = static_cast<std::size_t>(left * data.cols() + right);
            expected.covariance(left, right) = static_cast<double>(cross_products[index] / divisor);
        }
    }
    expected.witness = expected.mean.sum() + expected.covariance.trace();
    return expected;
}

StatisticsOutput batch_statistics(const Matrix& data) {
    const auto result = sample_statistics(data);
    return {result.mean, result.covariance, result.mean.sum() + result.covariance.trace()};
}

StatisticsOutput streaming_statistics(const Matrix& data) {
    RunningStatistics accumulator(data.cols());
    for (Eigen::Index row = 0; row < data.rows(); ++row) {
        accumulator.update(data.row(row).transpose());
    }
    const Matrix covariance =
        data.rows() > 1 ? accumulator.sample_covariance() : Matrix::Zero(data.cols(), data.cols());
    return {accumulator.mean(), covariance, accumulator.mean().sum() + covariance.trace()};
}

void check_reference(const StatisticsOutput& actual, const StatisticsOutput& expected) {
    const double mean_error = (actual.mean - expected.mean).norm();
    const double covariance_error = (actual.covariance - expected.covariance).norm();
    const double scale = std::max(1.0, expected.covariance.norm());
    if (mean_error > 1e-12 || covariance_error > 1e-11 * scale) {
        throw std::runtime_error("Statistics result differs from the direct long-double reference");
    }
}

template <typename Calculate> Measurement measure(Calculate calculate, const Matrix& data) {
    const auto start = Clock::now();
    const StatisticsOutput result = calculate(data);
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return {elapsed, result.witness};
}

Vector direct_autocorrelation(const Vector& residual, Eigen::Index max_lag) {
    const double peak = residual.cwiseAbs().maxCoeff();
    Vector result = Vector::Zero(max_lag + 1);
    result(0) = 1.0;
    if (peak == 0.0) {
        return result;
    }

    const int exponent = std::clamp(std::ilogb(peak), -1022, 1022);
    Vector centered = residual * std::scalbn(1.0, -exponent);
    centered.array() -= centered(0);
    centered.array() -= centered.mean();
    const double denominator = centered.squaredNorm();
    if (denominator == 0.0) {
        return result;
    }
    for (Eigen::Index lag = 1; lag <= max_lag; ++lag) {
        result(lag) =
            centered.head(centered.size() - lag).dot(centered.tail(centered.size() - lag)) /
            denominator;
    }
    return result;
}

Measurement measure_autocorrelation(const Vector& residual, Eigen::Index max_lag,
                                    Vector (*calculate)(const Vector&, Eigen::Index)) {
    const auto start = Clock::now();
    const Vector result = calculate(residual, max_lag);
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return {elapsed, result.sum()};
}

void benchmark_autocorrelation(Eigen::Index sample_count, Eigen::Index max_lag) {
    Vector residual(sample_count);
    for (Eigen::Index i = 0; i < sample_count; ++i) {
        const double time = static_cast<double>(i);
        const double periodic = std::sin(0.013 * time) + 0.45 * std::cos(0.037 * time);
        const double deterministic = 0.05 * static_cast<double>((17 * i) % 19 - 9);
        residual(i) = 1e12 + 0.1 * (periodic + deterministic);
    }
    const Vector expected = direct_autocorrelation(residual, max_lag);
    const Vector result = residual_autocorrelation(residual, max_lag);
    const auto check_result = [&expected](const Vector& result) {
        if (result.size() != expected.size() || !result.allFinite() ||
            (result - expected).stableNorm() >
                2e-11 * std::sqrt(static_cast<double>(expected.size()))) {
            throw std::runtime_error(
                "Autocorrelation disagrees with the direct finite-sum reference");
        }
    };
    check_result(result);
    const double max_error = (result - expected).cwiseAbs().maxCoeff();

    constexpr int repetitions = 9;
    std::vector<double> library_times, direct_times;
    double checksum = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)measure_autocorrelation(residual, max_lag, residual_autocorrelation);
        (void)measure_autocorrelation(residual, max_lag, direct_autocorrelation);
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const Measurement first =
            repetition % 2 == 0
                ? measure_autocorrelation(residual, max_lag, residual_autocorrelation)
                : measure_autocorrelation(residual, max_lag, direct_autocorrelation);
        const Measurement second =
            repetition % 2 == 0
                ? measure_autocorrelation(residual, max_lag, direct_autocorrelation)
                : measure_autocorrelation(residual, max_lag, residual_autocorrelation);
        library_times.push_back(repetition % 2 == 0 ? first.milliseconds : second.milliseconds);
        direct_times.push_back(repetition % 2 == 0 ? second.milliseconds : first.milliseconds);
        if (std::abs(first.witness - second.witness) > 1e-10) {
            throw std::runtime_error("Autocorrelation paths disagree");
        }
        checksum += first.witness + second.witness;
    }
    const double library_median = median(library_times);
    const double direct_median = median(direct_times);
    std::cout << "Residual autocorrelation, N=" << sample_count << ", max lag=" << max_lag
              << ", offset=1e12, median of 9\n"
              << std::setprecision(9) << "Direct-reference witness: " << expected.sum() << '\n'
              << "Public implementation median: " << library_median << " ms\n"
              << "Direct finite-sum median: " << direct_median << " ms\n"
              << "Direct-to-public time ratio: " << direct_median / library_median << ", checksum "
              << checksum << '\n'
              << "Public timing range: "
              << *std::min_element(library_times.begin(), library_times.end()) << " to "
              << *std::max_element(library_times.begin(), library_times.end()) << " ms\n"
              << "Maximum coefficient error: " << max_error << '\n';
}

void benchmark_case(Eigen::Index rows, Eigen::Index columns) {
    const Matrix data = make_data(rows, columns);
    const StatisticsOutput expected = independent_statistics(data);
    check_reference(batch_statistics(data), expected);
    check_reference(streaming_statistics(data), expected);

    constexpr int repetitions = 9;
    std::vector<double> batch_times, streaming_times;
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)measure(batch_statistics, data);
        (void)measure(streaming_statistics, data);
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const Measurement first = repetition % 2 == 0 ? measure(batch_statistics, data)
                                                      : measure(streaming_statistics, data);
        const Measurement second = repetition % 2 == 0 ? measure(streaming_statistics, data)
                                                       : measure(batch_statistics, data);
        batch_times.push_back(repetition % 2 == 0 ? first.milliseconds : second.milliseconds);
        streaming_times.push_back(repetition % 2 == 0 ? second.milliseconds : first.milliseconds);
        if (std::abs(first.witness - second.witness) >
            1e-10 * std::max(1.0, std::abs(expected.witness))) {
            throw std::runtime_error("Statistics paths disagree");
        }
    }

    const double batch_median = median(batch_times);
    const double streaming_median = median(streaming_times);
    std::cout << rows << " observations x " << columns << " variables\n"
              << std::setprecision(9) << "Direct-reference witness: " << expected.witness << '\n'
              << "Batch sample_statistics median, 9 alternating runs: " << batch_median << " ms\n"
              << "Streaming RunningStatistics median, 9 alternating runs: " << streaming_median
              << " ms\n"
              << "Streaming-to-batch time ratio: " << streaming_median / batch_median << "\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "autocorrelation") {
        for (const Eigen::Index max_lag : {128, 512, 513, 1024, 2047, 4095}) {
            benchmark_autocorrelation(4096, max_lag);
        }
        benchmark_autocorrelation(3071, 1025);
        benchmark_autocorrelation(3071, 1026);
        benchmark_autocorrelation(8192, 4095);
        return 0;
    }
    std::cout << std::fixed;
    benchmark_case(2048, 96);
    benchmark_case(4096, 32);
}

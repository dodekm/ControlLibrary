#include <control_library/arx.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void make_record(Eigen::Index sample_count, Eigen::Index taps, Matrix& inputs, Vector& outputs,
                 ArxStructure& structure, Vector& expected_coefficients) {
    structure = ArxStructure{4, {{taps, 0}, {taps, 3}}, 0.01};
    const Eigen::Index history = std::max<Eigen::Index>(4, taps + 2);
    inputs.resize(2, sample_count);
    outputs = Vector::Zero(sample_count);
    expected_coefficients = Vector::Zero(4 + 2 * taps);
    expected_coefficients.head(4) << 0.35, -0.12, 0.06, -0.02;
    Eigen::Index coefficient = 4;
    for (Eigen::Index channel = 0; channel < 2; ++channel) {
        for (Eigen::Index tap = 0; tap < taps; ++tap) {
            const double sign = (channel + tap) % 2 == 0 ? 1.0 : -1.0;
            expected_coefficients(coefficient++) =
                sign * (channel == 0 ? 0.08 : 0.055) / static_cast<double>(tap + 1);
        }
    }

    std::uint32_t random_state = 0x12345678u;
    for (Eigen::Index sample = 0; sample < sample_count; ++sample) {
        for (Eigen::Index channel = 0; channel < inputs.rows(); ++channel) {
            random_state = 1664525u * random_state + 1013904223u;
            inputs(channel, sample) = 2.0 * static_cast<double>(random_state) / 4294967296.0 - 1.0;
        }
    }

    for (Eigen::Index sample = history; sample < sample_count; ++sample) {
        double value = 0.0;
        for (Eigen::Index lag = 0; lag < structure.output_order; ++lag) {
            value += expected_coefficients(lag) * outputs(sample - 1 - lag);
        }
        coefficient = structure.output_order;
        for (Eigen::Index channel = 0; channel < inputs.rows(); ++channel) {
            const auto& input_structure = structure.inputs[static_cast<std::size_t>(channel)];
            for (Eigen::Index tap = 0; tap < input_structure.taps; ++tap) {
                const Eigen::Index input_sample = sample - input_structure.delay - tap;
                value += expected_coefficients(coefficient++) * inputs(channel, input_sample);
            }
        }
        outputs(sample) = value;
    }
}

void benchmark_fit(Eigen::Index sample_count, Eigen::Index taps) {
    Matrix inputs;
    Vector outputs, expected_coefficients;
    ArxStructure structure;
    make_record(sample_count, taps, inputs, outputs, structure, expected_coefficients);

    const auto validate_fit = [&] {
        const auto fit = fit_arx(structure, inputs, outputs);
        const double coefficient_error = (fit.model.coefficients - expected_coefficients).norm();
        const double residual_norm = fit.residual.norm();
        if (!fit.complete() || !fit.full_column_rank() || coefficient_error > 2e-8 ||
            residual_norm > 1e-8) {
            throw std::runtime_error("ARX scaling benchmark failed its planted-coefficient check");
        }
        return std::pair<double, Eigen::Index>(coefficient_error, fit.rank);
    };

    const auto [coefficient_error, rank] = validate_fit();
    constexpr int batches = 9;
    std::vector<double> timings;
    double checksum = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate_fit();
    }
    for (int batch = 0; batch < batches; ++batch) {
        const auto start = Clock::now();
        const auto [error, observed_rank] = validate_fit();
        const double milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (observed_rank != rank || error > 2e-8) {
            throw std::runtime_error("ARX fit diagnostics changed during timing");
        }
        checksum += error + static_cast<double>(observed_rank);
        timings.push_back(milliseconds);
    }

    std::cout << "ARX fit, samples " << sample_count << ", terms " << expected_coefficients.size()
              << ", median of 9 fits" << '\n'
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms" << '\n'
              << "Rank " << rank << ", coefficient error " << coefficient_error << ", checksum "
              << checksum << '\n';
}

void benchmark_forecast(Eigen::Index sample_count, Eigen::Index output_order, Eigen::Index taps) {
    // The first input is constructed algebraically from an independently specified
    // output trajectory. Other channels have unequal tap counts and long delays.
    const ArxStructure structure{output_order, {{1, 0}, {taps, 7}, {taps / 2 + 1, 113}}, 0.01};
    const Eigen::Index history = std::max(output_order, 113 + taps / 2);
    Matrix inputs = Matrix::Zero(3, sample_count);
    Vector trajectory(sample_count);
    Vector coefficients(output_order + 1 + taps + taps / 2 + 1);
    for (Eigen::Index i = 0; i < output_order; ++i)
        coefficients(i) = 0.3 / static_cast<double>(output_order);
    coefficients(output_order) = 1.0;
    for (Eigen::Index i = output_order + 1; i < coefficients.size(); ++i)
        coefficients(i) = 0.04 * ((i % 2) ? 1.0 : -1.0) / static_cast<double>(i - output_order);
    for (Eigen::Index k = 0; k < sample_count; ++k) {
        trajectory(k) = 0.4 + 0.2 * std::sin(0.013 * static_cast<double>(k)) +
                        0.1 * std::cos(0.037 * static_cast<double>(k));
        inputs(1, k) = std::sin(0.031 * static_cast<double>(k));
        inputs(2, k) = std::cos(0.017 * static_cast<double>(k));
    }
    for (Eigen::Index k = history; k < sample_count; ++k) {
        long double contribution = 0.0L;
        for (Eigen::Index i = 0; i < output_order; ++i)
            contribution += static_cast<long double>(coefficients(i)) * trajectory(k - 1 - i);
        Eigen::Index coefficient = output_order + 1;
        for (Eigen::Index channel = 1; channel < 3; ++channel) {
            const auto& spec = structure.inputs[static_cast<std::size_t>(channel)];
            for (Eigen::Index i = 0; i < spec.taps; ++i)
                contribution += static_cast<long double>(coefficients(coefficient++)) *
                                inputs(channel, k - spec.delay - i);
        }
        inputs(0, k) = trajectory(k) - static_cast<double>(contribution);
    }
    const ArxModel model{structure, coefficients};
    Vector measurements = trajectory;
    for (Eigen::Index k = history; k < sample_count; ++k)
        measurements(k) += 0.02 * std::sin(0.11 * static_cast<double>(k));
    const Vector prefix = trajectory.head(history);
    Vector one_reference(sample_count - history);
    for (Eigen::Index k = history; k < sample_count; ++k) {
        // Difference from the planted path is exactly the contribution of the
        // changed measured output history; input terms remain identical.
        long double value = trajectory(k);
        for (Eigen::Index i = 0; i < output_order; ++i)
            value += static_cast<long double>(coefficients(i)) *
                     (measurements(k - 1 - i) - trajectory(k - 1 - i));
        one_reference(k - history) = static_cast<double>(value);
    }
    const auto one_step = [&] { return predict_arx_one_step(model, inputs, measurements); };
    const auto free_run = [&] { return simulate_arx(model, inputs, prefix); };
    const Vector one = one_step();
    const Vector free = free_run();
    const double one_error = (one - one_reference).lpNorm<Eigen::Infinity>();
    const double free_error = (free - trajectory.tail(sample_count - history)).lpNorm<Eigen::Infinity>();
    if (one_error > 1e-10 || free_error > 1e-10 || !one.allFinite() || !free.allFinite() ||
        (one - free).lpNorm<Eigen::Infinity>() < 1e-5)
        throw std::runtime_error("ARX forecast failed full trajectory reference checks");

    auto measure = [](const auto& operation) {
        constexpr int repetitions = 3;
        std::vector<double> times;
        double checksum = 0.0;
        for (int warmup = 0; warmup < 2; ++warmup) (void)operation();
        for (int batch = 0; batch < 9; ++batch) {
            const auto start = Clock::now();
            for (int repeat = 0; repeat < repetitions; ++repeat) {
                const Vector result = operation();
                checksum += result(0) + result(result.size() / 2) + result(result.size() - 1);
            }
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                            repetitions);
        }
        return std::pair<double, double>{median(times), checksum};
    };
    const auto one_time = measure(one_step);
    const auto free_time = measure(free_run);
    std::cout << std::setprecision(9) << "forecast,samples=" << sample_count
              << ",output_order=" << output_order << ",taps=" << taps
              << ",history=" << history << ",one_ms=" << one_time.first
              << ",free_ms=" << free_time.first << std::scientific << ",one_error=" << one_error
              << ",free_error=" << free_error << std::fixed << ",one_checksum=" << one_time.second
              << ",free_checksum=" << free_time.second << '\n';
}
} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc == 2 && std::string(argv[1]) == "--forecast") {
        benchmark_forecast(1024, 4, 4);
        benchmark_forecast(8192, 16, 16);
        benchmark_forecast(32768, 32, 64);
        return 0;
    }
    if (argc != 1)
        throw std::invalid_argument("Usage: benchmark_arx_identification [--forecast]");
    benchmark_fit(1024, 2);
    benchmark_fit(4096, 14);
    benchmark_fit(8192, 30);
}

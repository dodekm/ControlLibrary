#include <control_library/frequency_response_design.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

constexpr Eigen::Index target_bin = 7;
constexpr Eigen::Index delay = 3;
constexpr Eigen::Index sample_count = 65536;
constexpr double gain = 0.8;
constexpr double sample_time = 0.01;
constexpr double pi = 3.14159265358979323846;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void make_records(Eigen::Index segment_length, Vector& input, Vector& output) {
    input.resize(sample_count);
    output.resize(sample_count);
    for (Eigen::Index sample = 0; sample < sample_count; ++sample) {
        const Eigen::Index periodic_sample = sample % segment_length;
        const Eigen::Index delayed_sample =
            (periodic_sample + segment_length - delay) % segment_length;
        const double phase = 2.0 * pi * target_bin / static_cast<double>(segment_length);
        input(sample) = std::sin(phase * static_cast<double>(periodic_sample));
        output(sample) = gain * std::sin(phase * static_cast<double>(delayed_sample));
    }
}

Complex expected_response(Eigen::Index segment_length) {
    const double phase =
        -2.0 * pi * static_cast<double>(target_bin * delay) / static_cast<double>(segment_length);
    return gain * std::exp(Complex(0.0, phase));
}

Complex validate_estimate(const Vector& input, const Vector& output, Eigen::Index segment_length,
                          double& coherence) {
    WelchFrequencyResponseOptions options;
    options.segment_length = segment_length;
    options.overlap = segment_length / 2;
    options.window = WelchWindow::hann;
    options.relative_input_power_floor = 0.0;
    const auto estimate = estimate_frequency_response(input, output, sample_time, options);
    const auto index = static_cast<std::size_t>(target_bin);
    if (!estimate.excited.at(index) ||
        std::abs(estimate.response(target_bin) - expected_response(segment_length)) > 2e-10 ||
        std::abs(estimate.coherence(target_bin) - 1.0) > 2e-10) {
        throw std::runtime_error("Welch estimate differs from its delayed-sine reference");
    }
    coherence = estimate.coherence(target_bin);
    return estimate.response(target_bin);
}

void benchmark_case(Eigen::Index segment_length) {
    Vector input, output;
    make_records(segment_length, input, output);
    double coherence = 0.0;
    const Complex expected = expected_response(segment_length);

    constexpr int repetitions = 9;
    std::vector<double> timings;
    Complex checksum = Complex(0.0, 0.0);
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate_estimate(input, output, segment_length, coherence);
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const Complex response = validate_estimate(input, output, segment_length, coherence);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        if (std::abs(response - expected) > 2e-10) {
            throw std::runtime_error("Repeated Welch estimates are not deterministic");
        }
        checksum += response;
    }

    std::cout << "Welch H1, N=65536, segment " << segment_length << ", overlap "
              << segment_length / 2 << ", Hann window, median of 9\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Target gain error "
              << std::abs(expected - checksum / static_cast<double>(repetitions))
              << ", target coherence " << coherence << ", checksum " << checksum << '\n';
}

void benchmark_broadband(Eigen::Index length, WelchWindow shape, bool detrend) {
    const Eigen::Index samples = 12 * length + 7, step = length - length / 2;
    constexpr double floor = 1e-12;
    Vector input(samples), output(samples);
    std::uint32_t state = 0x7d910cf3;
    const auto sample = [&] {
        state = 1664525u * state + 1013904223u;
        return (static_cast<double>(state >> 8u) / 8388608.0) - 1.0;
    };
    for (Eigen::Index k = 0; k < samples; ++k) {
        input(k) = 0.4 + sample();
        output(k) = -0.5 + 0.72 * input(k) + 0.08 * sample();
        if (k >= 3) {
            output(k) -= 0.35 * input(k - 3);
        }
    }

    const Eigen::Index segments = 1 + (samples - length) / step;
    const Eigen::Index bins = length / 2 + 1;
    Vector uu = Vector::Zero(bins), yy = uu;
    ComplexVector yu = ComplexVector::Zero(bins);
    Vector window = Vector::Ones(length);
    if (shape == WelchWindow::hann) {
        for (Eigen::Index j = 0; j < length; ++j) {
            window(j) = 0.5 - 0.5 * std::cos(2.0 * pi * j / length);
        }
    }
    for (Eigen::Index s = 0; s < segments; ++s) {
        Vector x = input.segment(s * step, length), y = output.segment(s * step, length);
        if (detrend) {
            const double x_mean = x.mean(), y_mean = y.mean();
            x.array() -= x_mean;
            y.array() -= y_mean;
        }
        x.array() *= window.array();
        y.array() *= window.array();
        for (Eigen::Index k = 0; k < bins; ++k) {
            const Complex increment = std::polar(1.0, -2.0 * pi * k / length);
            Complex phase(1.0, 0.0), u(0.0, 0.0), v(0.0, 0.0);
            for (Eigen::Index j = 0; j < length; ++j) {
                u += x(j) * phase;
                v += y(j) * phase;
                phase *= increment;
            }
            uu(k) += std::norm(u);
            yy(k) += std::norm(v);
            yu(k) += v * std::conj(u);
        }
    }
    if (detrend && shape == WelchWindow::rectangular) {
        uu(0) = 0.0;
    }
    const double input_floor = floor * uu.maxCoeff();
    WelchFrequencyResponseOptions options;
    options.segment_length = length;
    options.overlap = length - step;
    options.window = shape;
    options.subtract_segment_mean = detrend;
    options.relative_input_power_floor = floor;

    std::vector<double> timings;
    double maximum_gain_error = 0.0, maximum_coherence_error = 0.0;
    for (int repeat = -2; repeat < 7; ++repeat) {
        const auto start = Clock::now();
        const auto estimate = estimate_frequency_response(input, output, sample_time, options);
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (estimate.segments != segments || estimate.response.size() != bins) {
            throw std::runtime_error("Broadband Welch returned an incorrect segment or bin count");
        }
        for (Eigen::Index k = 0; k < bins; ++k) {
            const bool excited = uu(k) > input_floor;
            const bool undefined = std::isnan(estimate.response(k).real()) &&
                                   std::isnan(estimate.coherence(k));
            if (estimate.excited[k] != excited || (!excited && !undefined)) {
                throw std::runtime_error("Broadband Welch disagrees with the direct DFT excitation mask");
            }
            if (excited) {
                const double gain_error = std::abs(estimate.response(k) - yu(k) / uu(k));
                const double coherence_error =
                    std::abs(estimate.coherence(k) - std::norm(yu(k)) / (uu(k) * yy(k)));
                if (!(gain_error < 2e-10 && coherence_error < 2e-10)) {
                    throw std::runtime_error("Broadband Welch disagrees with the direct DFT spectra");
                }
                maximum_gain_error = std::max(maximum_gain_error, gain_error);
                maximum_coherence_error = std::max(maximum_coherence_error, coherence_error);
            }
        }
        if (repeat >= 0) {
            timings.push_back(elapsed);
        }
    }
    std::cout << "Broadband Welch, length=" << length << ", segments=" << segments
              << ", " << (shape == WelchWindow::hann ? "Hann" : "rectangular")
              << ", detrend=" << detrend << '\n'
              << std::setprecision(10) << "Median " << median(timings) << " ms, gain error "
              << std::scientific << maximum_gain_error << ", coherence error "
              << maximum_coherence_error << std::fixed << '\n';
}

void benchmark_lead(std::string_view name, const LeadCompensator& lead) {
    constexpr int points = 16384;
    std::vector<double> frequencies;
    frequencies.reserve(points);
    for (int i = 0; i < points; ++i) {
        const double w = std::exp2(-10.0 + 26.0 * i / (points - 1));
        frequencies.push_back(i % 3 == 0 ? -w : w);
    }
    double maximum_error = 0.0;
    for (double w : frequencies) {
        const std::complex<long double> zero(1.0, static_cast<long double>(w) * lead.zero_time_constant);
        const std::complex<long double> pole(1.0, static_cast<long double>(w) * lead.pole_time_constant);
        const auto reference = static_cast<long double>(lead.gain) * zero / pole;
        const auto response = lead.response(w);
        const double error = std::abs(response - Complex(double(reference.real()),
                                                         double(reference.imag()))) /
                             double(std::abs(reference));
        if (!(error < 4e-15)) {
            throw std::runtime_error("Lead response disagrees with the transfer-function reference");
        }
        maximum_error = std::max(maximum_error, error);
    }
    Complex checksum{};
    std::vector<double> times;
    for (int repeat = -2; repeat < 9; ++repeat) {
        Complex sum{};
        const auto start = Clock::now();
        for (double w : frequencies) {
            sum += lead.response(w);
        }
        const double milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (repeat >= 0) {
            times.push_back(milliseconds);
            checksum += sum;
        }
    }
    std::cout << "lead," << name << ',' << points << ',' << std::setprecision(12)
              << median(times) << ',' << checksum.real() << ',' << checksum.imag() << ','
              << std::scientific << maximum_error << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc == 2 && std::string_view(argv[1]) == "--lead") {
        benchmark_lead("ordinary", {2.75, 0.12, 0.02});
        benchmark_lead("nearby", {2.75, 0.021, 0.02});
        benchmark_lead("constant", {2.75, 0.02, 0.02});
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--prime-broadband") {
        benchmark_broadband(257, WelchWindow::rectangular, true);
        benchmark_broadband(509, WelchWindow::hann, true);
        benchmark_broadband(1009, WelchWindow::hann, false);
        benchmark_broadband(1018, WelchWindow::rectangular, false);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--smooth-broadband") {
        benchmark_broadband(256, WelchWindow::rectangular, true);
        benchmark_broadband(512, WelchWindow::hann, true);
        benchmark_broadband(1024, WelchWindow::hann, false);
        return 0;
    }
    if (argc != 1) {
        throw std::invalid_argument("Expected no arguments, --lead, --prime-broadband, or --smooth-broadband");
    }
    benchmark_case(512);
    benchmark_case(2048);
}

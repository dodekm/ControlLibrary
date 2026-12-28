#include <control_library/controllers.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct PidMemory {
    double integral{0.0};
    double previous_error{0.0};
    double previous_measurement{0.0};
    double derivative{0.0};
    bool initialized{false};
    bool saturated_high{false};
    bool saturated_low{false};
};

double pid_reference_step(const PidOptions& options, PidMemory& memory, double setpoint,
                          double measurement) {
    const double error = setpoint - measurement;
    if (!memory.initialized) {
        memory.previous_measurement = measurement;
        memory.previous_error = error;
        memory.initialized = true;
    }
    const double raw_derivative = (measurement - memory.previous_measurement) / options.sample_time;
    const double alpha = options.derivative_filter_time_constant == 0.0
                             ? 0.0
                             : options.derivative_filter_time_constant /
                                   (options.derivative_filter_time_constant + options.sample_time);
    const double derivative = alpha * memory.derivative + (1.0 - alpha) * raw_derivative;
    const double candidate = memory.integral +
                             0.5 * options.sample_time * (error + memory.previous_error);
    const auto output_for = [&](double integral) {
        return options.kp * error + options.ki * integral - options.kd * derivative;
    };
    double unsaturated = output_for(candidate);
    double command = std::clamp(unsaturated, options.minimum_output, options.maximum_output);
    const bool winds_further = (memory.saturated_high && options.ki * error > 0.0) ||
                               (memory.saturated_low && options.ki * error < 0.0);
    if (winds_further) {
        unsaturated = output_for(memory.integral);
        command = std::clamp(unsaturated, options.minimum_output, options.maximum_output);
    } else {
        memory.integral = candidate;
    }
    memory.derivative = derivative;
    memory.saturated_high = unsaturated > options.maximum_output;
    memory.saturated_low = unsaturated < options.minimum_output;
    memory.previous_measurement = measurement;
    memory.previous_error = error;
    return command;
}

void benchmark_pid() {
    PidOptions options;
    options.kp = 1.4;
    options.ki = 0.8;
    options.kd = 0.07;
    options.sample_time = 0.01;
    options.derivative_filter_time_constant = 0.04;
    options.minimum_output = -2.0;
    options.maximum_output = 2.0;
    constexpr Eigen::Index samples = 100000;
    std::vector<double> setpoints(samples), measurements(samples), reference(samples);
    for (Eigen::Index k = 0; k < samples; ++k) {
        const double phase = static_cast<double>(k % 20000);
        setpoints[static_cast<std::size_t>(k)] =
            k % 40000 < 20000 ? 2.4 + 0.2 * std::sin(0.003 * phase)
                              : -2.4 + 0.2 * std::sin(0.003 * phase);
        measurements[static_cast<std::size_t>(k)] = 0.8 * std::sin(0.0017 * static_cast<double>(k));
    }
    PidMemory memory;
    for (Eigen::Index k = 0; k < samples; ++k)
        reference[static_cast<std::size_t>(k)] =
            pid_reference_step(options, memory, setpoints[static_cast<std::size_t>(k)],
                               measurements[static_cast<std::size_t>(k)]);
    constexpr int batches = 9;
    constexpr int solves_per_batch = 5;
    std::vector<double> times;
    double checksum = 0.0;
    double maximum_error = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        SampledPid pid(options);
        for (Eigen::Index k = 0; k < samples; ++k)
            (void)pid.step(setpoints[static_cast<std::size_t>(k)],
                           measurements[static_cast<std::size_t>(k)]);
    }
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<std::vector<double>> outputs;
        outputs.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int solve = 0; solve < solves_per_batch; ++solve) {
            SampledPid pid(options);
            std::vector<double> command(samples);
            for (Eigen::Index k = 0; k < samples; ++k)
                command[static_cast<std::size_t>(k)] =
                    pid.step(setpoints[static_cast<std::size_t>(k)],
                             measurements[static_cast<std::size_t>(k)]);
            outputs.push_back(std::move(command));
        }
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        solves_per_batch);
        for (const auto& command : outputs) {
            for (Eigen::Index k = 0; k < samples; ++k) {
                if (!std::isfinite(command[static_cast<std::size_t>(k)]))
                    throw std::runtime_error("Nonfinite PID benchmark command");
                maximum_error = std::max(maximum_error,
                    std::abs(command[static_cast<std::size_t>(k)] - reference[static_cast<std::size_t>(k)]));
                checksum += command[static_cast<std::size_t>(k)];
            }
        }
    }
    if (maximum_error > 2e-13)
        throw std::runtime_error("PID benchmark differs from independent state recurrence");
    std::cout << "Sampled PID, " << samples << " saturated and reversing samples, median of "
              << batches << " batches x " << solves_per_batch << " runs\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per run, max error "
              << maximum_error << ", checksum " << checksum << '\n';
}

struct MracReference {
    double reference_state{0.0};
    double feedback_parameter{0.0};
    double feedforward_parameter{0.0};
};

MracStepResult mrac_reference_step(const MracOptions& options, MracReference& memory, double state,
                                   double reference_input) {
    const double tracking_error = state - memory.reference_state;
    const MracStepResult result{memory.feedback_parameter * state +
                                    memory.feedforward_parameter * reference_input,
                                tracking_error, memory.reference_state, memory.feedback_parameter,
                                memory.feedforward_parameter};
    memory.feedback_parameter -= options.sample_time * options.feedback_adaptation_rate *
                                 options.control_direction * tracking_error * state;
    memory.feedforward_parameter -= options.sample_time * options.feedforward_adaptation_rate *
                                    options.control_direction * tracking_error * reference_input;
    const double decay = std::exp(options.reference_pole * options.sample_time);
    memory.reference_state = decay * memory.reference_state +
        options.reference_input_gain * std::expm1(options.reference_pole * options.sample_time) /
            options.reference_pole * reference_input;
    return result;
}

void benchmark_mrac() {
    MracOptions options;
    options.reference_pole = -1.2;
    options.reference_input_gain = 0.8;
    options.control_direction = -1.0;
    options.feedback_adaptation_rate = 0.1;
    options.feedforward_adaptation_rate = 0.2;
    options.sample_time = 0.002;
    options.initial_feedback_parameter = 0.05;
    options.initial_feedforward_parameter = 0.2;
    constexpr Eigen::Index samples = 100000;
    std::vector<double> states(samples), references(samples);
    for (Eigen::Index k = 0; k < samples; ++k) {
        states[static_cast<std::size_t>(k)] = 0.4 * std::sin(0.0023 * static_cast<double>(k));
        references[static_cast<std::size_t>(k)] =
            std::sin(0.0011 * static_cast<double>(k)) + 0.1 * std::cos(0.0017 * static_cast<double>(k));
    }
    MracReference memory{0.0, options.initial_feedback_parameter,
                         options.initial_feedforward_parameter};
    std::vector<MracStepResult> reference(samples);
    for (Eigen::Index k = 0; k < samples; ++k)
        reference[static_cast<std::size_t>(k)] =
            mrac_reference_step(options, memory, states[static_cast<std::size_t>(k)],
                                references[static_cast<std::size_t>(k)]);
    constexpr int batches = 9;
    constexpr int solves_per_batch = 5;
    std::vector<double> times;
    double checksum = 0.0;
    double maximum_error = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        FirstOrderMrac controller(options);
        for (Eigen::Index k = 0; k < samples; ++k)
            (void)controller.step(states[static_cast<std::size_t>(k)],
                                  references[static_cast<std::size_t>(k)]);
    }
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<std::vector<MracStepResult>> outputs;
        outputs.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int solve = 0; solve < solves_per_batch; ++solve) {
            FirstOrderMrac controller(options);
            std::vector<MracStepResult> result(samples);
            for (Eigen::Index k = 0; k < samples; ++k)
                result[static_cast<std::size_t>(k)] =
                    controller.step(states[static_cast<std::size_t>(k)],
                                    references[static_cast<std::size_t>(k)]);
            outputs.push_back(std::move(result));
        }
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        solves_per_batch);
        for (const auto& result : outputs) {
            for (Eigen::Index k = 0; k < samples; ++k) {
                const auto& actual = result[static_cast<std::size_t>(k)];
                const auto& expected = reference[static_cast<std::size_t>(k)];
                if (!std::isfinite(actual.control) || !std::isfinite(actual.tracking_error) ||
                    !std::isfinite(actual.reference_state) || !std::isfinite(actual.feedback_parameter) ||
                    !std::isfinite(actual.feedforward_parameter))
                    throw std::runtime_error("Nonfinite MRAC benchmark result");
                maximum_error = std::max({maximum_error, std::abs(actual.control - expected.control),
                                          std::abs(actual.tracking_error - expected.tracking_error),
                                          std::abs(actual.reference_state - expected.reference_state),
                                          std::abs(actual.feedback_parameter - expected.feedback_parameter),
                                          std::abs(actual.feedforward_parameter - expected.feedforward_parameter)});
                checksum += actual.control + actual.tracking_error;
            }
        }
    }
    if (maximum_error > 2e-12)
        throw std::runtime_error("MRAC benchmark differs from independent state recurrence");
    std::cout << "First-order MRAC, " << samples << " adaptive samples, median of " << batches
              << " batches x " << solves_per_batch << " runs\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per run, max error "
              << maximum_error << ", checksum " << checksum << '\n';
}

void benchmark_sliding_mode() {
    constexpr Eigen::Index samples = 100000;
    const SlidingModeOptions options{3.0, 4.0, 0.08};
    std::vector<std::array<double, 5>> inputs(samples);
    for (Eigen::Index k = 0; k < samples; ++k) {
        const double t = 0.001 * static_cast<double>(k);
        inputs[static_cast<std::size_t>(k)] = {0.4 * std::sin(t), 0.2 * std::cos(0.7 * t),
                                               0.3 * std::sin(0.2 * t), 0.15 * std::cos(0.4 * t),
                                               -0.1 * std::sin(0.3 * t)};
    }
    constexpr int batches = 9;
    constexpr int solves_per_batch = 5;
    std::vector<double> times;
    double checksum = 0.0;
    double maximum_error = 0.0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<std::vector<SlidingModeResult>> outputs;
        outputs.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int solve = 0; solve < solves_per_batch; ++solve) {
            std::vector<SlidingModeResult> result(samples);
            for (Eigen::Index k = 0; k < samples; ++k) {
                const auto& in = inputs[static_cast<std::size_t>(k)];
                result[static_cast<std::size_t>(k)] =
                    first_order_sliding_mode(options, in[0], in[1], in[2], in[3], in[4]);
            }
            outputs.push_back(std::move(result));
        }
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        solves_per_batch);
        for (const auto& result : outputs) {
            for (Eigen::Index k = 0; k < samples; ++k) {
                const auto& in = inputs[static_cast<std::size_t>(k)];
                if (!std::isfinite(result[static_cast<std::size_t>(k)].control) ||
                    !std::isfinite(result[static_cast<std::size_t>(k)].surface))
                    throw std::runtime_error("Nonfinite sliding-mode benchmark result");
                const double error = in[0] - in[2];
                const double surface = in[1] - in[3] + options.surface_rate * error;
                const double switching = std::clamp(surface / options.boundary_layer, -1.0, 1.0);
                const double expected = in[4] - options.surface_rate * (in[1] - in[3]) -
                                        options.reaching_gain * switching;
                maximum_error = std::max({maximum_error,
                                          std::abs(result[static_cast<std::size_t>(k)].control - expected),
                                          std::abs(result[static_cast<std::size_t>(k)].surface - surface)});
                checksum += result[static_cast<std::size_t>(k)].control;
            }
        }
    }
    if (maximum_error > 1e-14)
        throw std::runtime_error("Sliding-mode benchmark differs from its closed-form reference");
    std::cout << "First-order sliding mode, " << samples << " stateless calls, median of "
              << batches << " batches x " << solves_per_batch << " runs\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per run, max error "
              << maximum_error << ", checksum " << checksum << '\n';
}

void benchmark_pole_placement(Eigen::Index states) {
    Matrix A = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i + 1 < states; ++i)
        A(i, i + 1) = 1.0;
    Matrix B = Matrix::Zero(states, 1);
    B(states - 1, 0) = 1.0;
    ComplexVector desired(states);
    for (Eigen::Index i = 0; i < states; ++i)
        desired(i) = Complex(-0.1 - 0.07 * static_cast<double>(i), 0.0);
    const auto solve = [&] { return pole_place_siso(A, B, desired); };
    for (int warmup = 0; warmup < 2; ++warmup) {
        const auto result = solve();
        if (!result.complete() || result.controllability_rank != states || result.pole_error > 1e-6) {
            std::cerr << "Pole placement n=" << states << ", status="
                      << static_cast<int>(result.status) << ", rank=" << result.controllability_rank
                      << ", condition=" << result.controllability_condition
                      << ", pole error=" << result.pole_error << ", message=" << result.message << '\n';
            throw std::runtime_error("Pole-placement benchmark missed its closed-loop poles");
        }
    }
    constexpr int batches = 9;
    constexpr int solves_per_batch = 5;
    std::vector<double> times;
    double checksum = 0.0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<PolePlacementResult> results;
        results.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int solve_index = 0; solve_index < solves_per_batch; ++solve_index)
            results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        solves_per_batch);
        for (const auto& result : results) {
            if (!result.complete() || result.controllability_rank != states || result.pole_error > 1e-6) {
                std::cerr << "Pole placement n=" << states << ", status="
                          << static_cast<int>(result.status) << ", rank=" << result.controllability_rank
                          << ", condition=" << result.controllability_condition
                          << ", pole error=" << result.pole_error << ", message=" << result.message << '\n';
                throw std::runtime_error("Pole-placement benchmark missed its closed-loop poles");
            }
            checksum += result.K.sum() + result.poles.real().sum();
        }
    }
    std::cout << "SISO pole placement, states=" << states << ", median of " << batches
              << " batches x " << solves_per_batch << " designs\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per design, max pole error "
              << solve().pole_error << ", checksum " << checksum << '\n';
}

void check_repeated_resets() {
    PidOptions pid_options;
    pid_options.kp = 1.4;
    pid_options.ki = 0.8;
    pid_options.kd = 0.07;
    pid_options.sample_time = 0.01;
    pid_options.derivative_filter_time_constant = 0.04;
    pid_options.minimum_output = -2.0;
    pid_options.maximum_output = 2.0;
    SampledPid pid(pid_options);
    MracOptions options;
    options.reference_pole = -1.2;
    options.reference_input_gain = 0.8;
    options.control_direction = -1.0;
    options.feedback_adaptation_rate = 0.1;
    options.feedforward_adaptation_rate = 0.2;
    options.sample_time = 0.002;
    options.initial_feedback_parameter = 0.05;
    options.initial_feedforward_parameter = 0.2;
    FirstOrderMrac mrac(options);
    double pid_error = 0.0, mrac_error = 0.0;
    for (int cycle = 0; cycle < 32; ++cycle) {
        pid.reset();
        mrac.reset(0.0, options.initial_feedback_parameter, options.initial_feedforward_parameter);
        PidMemory p;
        MracReference m{0.0, options.initial_feedback_parameter, options.initial_feedforward_parameter};
        for (int k = 0; k < 128; ++k) {
            const double setpoint = k < 64 ? 3.0 : -3.0;
            const double measurement = 0.2 * std::sin(0.13 * k);
            const double expected = pid_reference_step(pid_options, p, setpoint, measurement);
            const double actual = pid.step(setpoint, measurement);
            if (!std::isfinite(actual)) throw std::runtime_error("Nonfinite PID reset sequence");
            pid_error = std::max(pid_error, std::abs(actual - expected));
            const double state = 0.2 * std::sin(0.08 * k), input = 0.3 * std::cos(0.05 * k);
            const auto reference = mrac_reference_step(options, m, state, input);
            const auto result = mrac.step(state, input);
            if (!std::isfinite(result.control) || !std::isfinite(result.feedback_parameter) ||
                !std::isfinite(result.feedforward_parameter) || !std::isfinite(result.reference_state))
                throw std::runtime_error("Nonfinite MRAC reset sequence");
            mrac_error = std::max({mrac_error, std::abs(result.control - reference.control),
                                   std::abs(result.tracking_error - reference.tracking_error),
                                   std::abs(result.reference_state - reference.reference_state),
                                   std::abs(result.feedback_parameter - reference.feedback_parameter),
                                   std::abs(result.feedforward_parameter - reference.feedforward_parameter)});
        }
    }
    if (pid_error > 2e-13 || mrac_error > 2e-12)
        throw std::runtime_error("Reset/reversal sequence differs from independent recurrence");
    std::cout << "Reset/reversal reference: 32 cycles x 128 updates; PID max error=" << pid_error
              << ", MRAC max error=" << mrac_error << '\n';
}

void check_range() {
    MracOptions m;
    m.reference_pole = -0x1p-1022;
    m.sample_time = 0x1p-54;
    m.feedback_adaptation_rate = m.feedforward_adaptation_rate = 0.0;
    FirstOrderMrac mrac(m);
    mrac.reset();
    const auto first = mrac.step(0.0, 1.0);
    const auto second = mrac.step(0.0, 1.0);
    if (first.reference_state != 0.0) throw std::runtime_error("Unexpected MRAC initial reference");
    PidOptions p;
    p.kd = 0x1p60;
    p.sample_time = 1.0;
    p.derivative_filter_time_constant = 0x1p60;
    SampledPid pid(p);
    const double initial = pid.step(0.0, 0.0);
    const double command = pid.step(1.0, 1.0);
    if (initial != 0.0) throw std::runtime_error("Unexpected PID initial command");
    const auto sliding = first_order_sliding_mode({2.0, 1.0, 0.0}, 0.0, 0x1p1023,
                                                   0.0, 0.0, 0x1p1023);
    if (sliding.surface != 0x1p1023) throw std::runtime_error("Unexpected sliding surface");
    const auto report = [](const char* label, double actual, double expected) {
        std::cout << label << " range status=" << (actual == expected ? "success" : "mismatch")
                  << ", observed=" << std::hexfloat << actual << ", expected=" << expected
                  << std::defaultfloat << '\n';
    };
    report("MRAC", second.reference_state, 0x1p-54);
    report("PID", command, -1.0);
    report("sliding", sliding.control, -0x1p1023);
}

void benchmark_setup() {
    PidOptions pid_options;
    pid_options.kp = 1.4; pid_options.ki = 0.8; pid_options.kd = 0.07;
    pid_options.sample_time = 0.01; pid_options.derivative_filter_time_constant = 0.04;
    pid_options.minimum_output = -2.0; pid_options.maximum_output = 2.0;
    MracOptions mrac_options;
    mrac_options.reference_pole = -1.2; mrac_options.reference_input_gain = 0.8;
    mrac_options.control_direction = -1.0; mrac_options.feedback_adaptation_rate = 0.1;
    mrac_options.feedforward_adaptation_rate = 0.2; mrac_options.sample_time = 0.002;
    mrac_options.initial_feedback_parameter = 0.05; mrac_options.initial_feedforward_parameter = 0.2;
    constexpr int count = 10000, batches = 9;
    std::vector<double> pid_times, mrac_times;
    double pid_sum = 0.0, mrac_sum = 0.0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<SampledPid> pids;
        std::vector<FirstOrderMrac> mracs;
        pids.reserve(count); mracs.reserve(count);
        auto start = Clock::now();
        for (int k = 0; k < count; ++k) pids.emplace_back(pid_options);
        pid_times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        start = Clock::now();
        for (int k = 0; k < count; ++k) mracs.emplace_back(mrac_options);
        mrac_times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        PidMemory pid_reference;
        const double expected_pid = pid_reference_step(pid_options, pid_reference, 0.4, 0.1);
        MracReference mrac_reference{0.0, 0.05, 0.2};
        const auto expected_mrac = mrac_reference_step(mrac_options, mrac_reference, 0.3, 0.4);
        for (int k = 0; k < count; ++k) {
            const double pc = pids[k].step(0.4, 0.1);
            const auto mc = mracs[k].step(0.3, 0.4);
            if (!std::isfinite(pc) || !std::isfinite(mc.control) ||
                std::abs(pc - expected_pid) > 2e-13 ||
                std::abs(mc.control - expected_mrac.control) > 2e-12)
                throw std::runtime_error("Constructor first output differs from reference");
            pid_sum += pc; mrac_sum += mc.control;
        }
    }
    std::cout << "PID setup " << count << " constructors, median ms=" << median(pid_times)
              << ", checksum=" << pid_sum << '\n'
              << "MRAC setup " << count << " constructors, median ms=" << median(mrac_times)
              << ", checksum=" << mrac_sum << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc == 1) {
            benchmark_pid();
            benchmark_mrac();
            benchmark_sliding_mode();
            for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{8}, Eigen::Index{12}})
                benchmark_pole_placement(states);
        } else if (argc == 2 && std::string(argv[1]) == "--reversal") {
            check_repeated_resets();
        } else if (argc == 2 && std::string(argv[1]) == "--range-stress") {
            check_range();
            check_repeated_resets();
        } else if (argc == 2 && std::string(argv[1]) == "--setup") {
            benchmark_setup();
        } else if (argc == 2 && std::string(argv[1]) == "--pole-placement") {
            for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{8}, Eigen::Index{12}})
                benchmark_pole_placement(states);
        } else {
            throw std::invalid_argument("expected no arguments, --pole-placement, --reversal or --range-stress");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

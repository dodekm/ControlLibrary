#include <control_library/hybrid_simulation.hpp>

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

struct Workload {
    TimedHybridSystem system;
    HybridSimulationOptions options;
    Vector initial_state;
    std::vector<double> sample_times;
    double final_time{100.0};
};

Workload make_workload() {
    Workload workload;
    HybridMode heating, cooling;
    heating.dynamics = [](double, const Vector&) { return Vector::Ones(1); };
    cooling.dynamics = [](double, const Vector&) { return -Vector::Ones(1); };
    HybridGuard hot, cold;
    hot.value = [](double, const Vector& state) { return state(0) - 1.0; };
    hot.direction = ODEEventDirection::rising;
    hot.target_mode = 1;
    hot.reset = [](double, const Vector& state) { return state; };
    cold.value = [](double, const Vector& state) { return state(0); };
    cold.direction = ODEEventDirection::falling;
    cold.target_mode = 0;
    cold.reset = [](double, const Vector& state) { return state; };
    heating.guards.push_back(hot);
    cooling.guards.push_back(cold);
    workload.system.modes = {std::move(heating), std::move(cooling)};

    workload.initial_state = Vector::Constant(1, 0.2);
    workload.options.maximum_resets = 200;
    workload.options.ode.absolute_tolerance = 1e-10;
    workload.options.ode.relative_tolerance = 1e-10;
    workload.options.ode.initial_step = 0.2;
    workload.options.ode.maximum_step = 0.2;
    workload.options.ode.maximum_steps = 10000;
    workload.sample_times.reserve(512);
    workload.options.ode.requested_times.reserve(512);
    for (int i = 0; i < 512; ++i) {
        const double time = 0.137 + 0.19 * static_cast<double>(i);
        workload.sample_times.push_back(time);
        workload.options.ode.requested_times.push_back(time);
    }
    return workload;
}

void validate(const HybridSimulationResult& result, const Workload& workload) {
    if (!result.complete() || result.resets != 100 || result.events.size() != 100 ||
        result.mode != 0 || result.reached_time != workload.final_time ||
        result.state.size() != 1 || std::abs(result.state(0) - 0.2) > 2e-8) {
        std::cerr << "Hybrid benchmark status=" << static_cast<int>(result.status)
                  << ", resets=" << result.resets << ", mode=" << result.mode
                  << ", reached=" << result.reached_time << ", state="
                  << (result.state.size() ? result.state(0) : 0.0)
                  << ", message=" << result.message << '\n';
        throw std::runtime_error("Hybrid-cycle benchmark missed its terminal reference");
    }
    for (std::size_t index = 0; index < result.events.size(); ++index) {
        const auto& event = result.events[index];
        const std::size_t from = index % 2 == 0 ? 0 : 1;
        const std::size_t to = 1 - from;
        const double expected_time = 0.8 + static_cast<double>(index);
        if (event.from_mode != from || event.to_mode != to ||
            std::abs(event.time - expected_time) > 2e-8 ||
            std::abs(event.left_state(0) - (from == 0 ? 1.0 : 0.0)) > 2e-8 ||
            std::abs(event.right_state(0) - event.left_state(0)) > 2e-12) {
            throw std::runtime_error("Hybrid-cycle benchmark missed an event reference");
        }
    }
    for (const double time : workload.sample_times) {
        const auto found = std::find(result.times.begin(), result.times.end(), time);
        if (found == result.times.end() ||
            std::count(result.times.begin(), result.times.end(), time) != 1) {
            throw std::runtime_error("Hybrid-cycle benchmark lost a requested sample time");
        }
        const auto index = static_cast<std::size_t>(found - result.times.begin());
        const double phase = time < 0.8 ? 0.0 : std::fmod(time - 0.8, 2.0);
        const double expected_state =
            time < 0.8 ? 0.2 + time : (phase < 1.0 ? 1.0 - phase : phase - 1.0);
        const std::size_t expected_mode =
            time < 0.8 ? 0 : (phase < 1.0 ? 1 : 0);
        if (std::abs(result.states[index](0) - expected_state) > 2e-8 ||
            result.modes[index] != expected_mode) {
            throw std::runtime_error("Hybrid-cycle benchmark missed a sampled state reference");
        }
    }
}

void benchmark() {
    const auto workload = make_workload();
    const auto solve = [&] {
        return simulate_hybrid_system(workload.system, 0, workload.initial_state, 0.0,
                                      workload.final_time, workload.options);
    };
    constexpr int repetitions = 9;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(solve(), workload);
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    Eigen::Index accepted_steps = 0;
    Eigen::Index resets = 0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result, workload);
        if (repetition == 0) {
            accepted_steps = result.accepted_steps;
            resets = result.resets;
        } else if (result.accepted_steps != accepted_steps || result.resets != resets) {
            throw std::runtime_error("Hybrid-cycle work count changed across repeats");
        }
    }
    std::cout << "Hybrid thermostat cycle, 2 modes, 100 resets, "
              << workload.sample_times.size() << " requested samples, median of 9 simulations\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Accepted ODE steps " << accepted_steps << ", resets " << resets << '\n';
}

} // namespace

int main() {
    benchmark();
}

#include <control_library/modeling.hpp>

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

struct Workload {
    NonlinearContinuousSystem system;
    OperatingPoint point;
    Linearization reference;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Workload make_workload(Eigen::Index states) {
    Workload workload;
    const Eigen::Index inputs = std::max<Eigen::Index>(1, states / 4);
    const Eigen::Index outputs = std::max<Eigen::Index>(1, states / 2);
    workload.system.state_dimension = states;
    workload.system.input_dimension = inputs;
    workload.system.output_dimension = outputs;
    workload.system.f = [](const Vector& state, const Vector& input) {
        Vector derivative(state.size());
        for (Eigen::Index i = 0; i < state.size(); ++i) {
            const Eigen::Index next = (i + 1) % state.size();
            derivative(i) = 0.6 * state(i) + 0.05 * std::sin(state(i)) +
                            0.03 * state(next) * state(next) + 0.1 * input(i % input.size());
        }
        return derivative;
    };
    workload.system.h = [outputs](const Vector& state, const Vector& input) {
        Vector measurement(outputs);
        for (Eigen::Index i = 0; i < outputs; ++i) {
            const Eigen::Index next = (i + 1) % state.size();
            measurement(i) = state(i) * state(i) + 0.2 * state(next) +
                             0.15 * input(i % input.size());
        }
        return measurement;
    };
    workload.point.state.resize(states);
    workload.point.input.resize(inputs);
    for (Eigen::Index i = 0; i < states; ++i)
        workload.point.state(i) = 0.3 * std::sin(0.19 * static_cast<double>(i + 1));
    for (Eigen::Index i = 0; i < inputs; ++i)
        workload.point.input(i) = 0.2 * std::cos(0.23 * static_cast<double>(i + 1));

    auto& expected = workload.reference;
    expected.model.A = Matrix::Zero(states, states);
    expected.model.B = Matrix::Zero(states, inputs);
    expected.model.C = Matrix::Zero(outputs, states);
    expected.model.D = Matrix::Zero(outputs, inputs);
    expected.state_drift.resize(states);
    expected.output_offset.resize(outputs);
    for (Eigen::Index i = 0; i < states; ++i) {
        const Eigen::Index next = (i + 1) % states;
        const double x = workload.point.state(i);
        const double next_state = workload.point.state(next);
        expected.state_drift(i) = 0.6 * x + 0.05 * std::sin(x) +
                                  0.03 * next_state * next_state +
                                  0.1 * workload.point.input(i % inputs);
        expected.model.A(i, i) += 0.6 + 0.05 * std::cos(x);
        expected.model.A(i, next) += 0.06 * next_state;
        expected.model.B(i, i % inputs) = 0.1;
    }
    for (Eigen::Index i = 0; i < outputs; ++i) {
        const Eigen::Index next = (i + 1) % states;
        const double x = workload.point.state(i);
        expected.output_offset(i) = x * x + 0.2 * workload.point.state(next) +
                                    0.15 * workload.point.input(i % inputs);
        expected.model.C(i, i) = 2.0 * x;
        expected.model.C(i, next) += 0.2;
        expected.model.D(i, i % inputs) = 0.15;
    }
    return workload;
}

double scaled_error(const Matrix& value, const Matrix& reference) {
    return (value - reference).stableNorm() / (1.0 + reference.stableNorm());
}

double scaled_error(const Vector& value, const Vector& reference) {
    return (value - reference).stableNorm() / (1.0 + reference.stableNorm());
}

void validate(const Linearization& actual, const Linearization& reference) {
    const double error = std::max({scaled_error(actual.model.A, reference.model.A),
                                   scaled_error(actual.model.B, reference.model.B),
                                   scaled_error(actual.model.C, reference.model.C),
                                   scaled_error(actual.model.D, reference.model.D),
                                   scaled_error(actual.state_drift, reference.state_drift),
                                   scaled_error(actual.output_offset, reference.output_offset)});
    if (error > 2e-8)
        throw std::runtime_error("Nonlinear model linearization missed its analytical reference");
}

void run(Eigen::Index states) {
    const Workload workload = make_workload(states);
    const auto solve = [&] { return linearize(workload.system, workload.point); };
    for (int warmup = 0; warmup < 2; ++warmup)
        validate(solve(), workload.reference);

    constexpr int batches = 9;
    constexpr int solves_per_batch = 5;
    std::vector<double> times;
    times.reserve(batches);
    double checksum = 0.0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<Linearization> results;
        results.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int repetition = 0; repetition < solves_per_batch; ++repetition)
            results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        static_cast<double>(solves_per_batch));
        for (const auto& result : results) {
            validate(result, workload.reference);
            checksum += result.model.A.sum() + result.model.C.sum() + result.state_drift.sum();
        }
    }
    std::cout << "Nonlinear continuous linearization, states=" << states << ", inputs="
              << workload.system.input_dimension << ", outputs=" << workload.system.output_dimension
              << ", median of " << batches << " batches x " << solves_per_batch << " calls\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per call, range "
              << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms, checksum " << checksum << '\n';
}

} // namespace

int main() {
    try {
        std::cout << std::fixed;
        run(4);
        run(16);
        run(64);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

#include <control_library/simulation.hpp>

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

constexpr double sample_time = 0.01;
constexpr std::size_t sample_count = 512;

struct Workload {
    NonlinearContinuousSystem plant;
    Vector initial_state;
    Vector preceding_input;
    Vector feedforward;
    Matrix feedback;
    Matrix exact_transition;
    Matrix exact_input;
    std::vector<Vector> noise;
    std::vector<Vector> expected_states;
    std::vector<Vector> expected_measurements;
    std::vector<Vector> expected_inputs;
    Vector expected_terminal_state;
    SampledControl controller;
    MeasurementNoise noise_callback;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Matrix orthogonal_dct(Eigen::Index n) {
    Matrix basis(n, n);
    for (Eigen::Index row = 0; row < n; ++row)
        for (Eigen::Index column = 0; column < n; ++column) {
            const double scale = std::sqrt((column == 0 ? 1.0 : 2.0) / static_cast<double>(n));
            basis(row, column) = scale *
                std::cos(std::acos(-1.0) * (static_cast<double>(row) + 0.5) *
                         static_cast<double>(column) / static_cast<double>(n));
        }
    return basis;
}

Workload make_workload(Eigen::Index states) {
    const Eigen::Index inputs = states == 4 ? 128 : std::max<Eigen::Index>(2, states / 4);
    constexpr Eigen::Index outputs = 2;
    Workload workload;
    const Matrix basis = orthogonal_dct(states);
    const Vector rates = Vector::LinSpaced(states, -0.4, -1.2);
    const Matrix diagonal = rates.asDiagonal();
    const Matrix A = basis * diagonal * basis.transpose();
    Matrix B(states, inputs);
    Matrix C(outputs, states);
    Matrix D(outputs, inputs);
    for (Eigen::Index row = 0; row < states; ++row)
        for (Eigen::Index column = 0; column < inputs; ++column)
            B(row, column) = 0.12 * std::cos(0.11 * static_cast<double>((row + 1) * (column + 2))) /
                             std::sqrt(static_cast<double>(states));
    for (Eigen::Index row = 0; row < outputs; ++row)
        for (Eigen::Index column = 0; column < states; ++column)
            C(row, column) = 0.3 * std::sin(0.17 * static_cast<double>((row + 2) * (column + 1))) /
                             std::sqrt(static_cast<double>(states));
    for (Eigen::Index row = 0; row < outputs; ++row)
        for (Eigen::Index column = 0; column < inputs; ++column)
            D(row, column) = 0.02 * std::cos(0.21 * static_cast<double>((row + 1) * (column + 2)));
    workload.plant.state_dimension = states;
    workload.plant.input_dimension = inputs;
    workload.plant.output_dimension = outputs;
    workload.plant.f = [A, B](const Vector& state, const Vector& input) {
        Vector derivative = A * state;
        derivative.noalias() += B * input;
        return derivative;
    };
    workload.plant.h = [C, D](const Vector& state, const Vector& input) {
        Vector measurement = C * state;
        measurement.noalias() += D * input;
        return measurement;
    };
    workload.initial_state.resize(states);
    for (Eigen::Index i = 0; i < states; ++i)
        workload.initial_state(i) = 0.2 * std::sin(0.13 * static_cast<double>(i + 1));
    workload.preceding_input.resize(inputs);
    workload.feedforward.resize(inputs);
    for (Eigen::Index i = 0; i < inputs; ++i) {
        workload.preceding_input(i) = 0.1 * std::cos(0.23 * static_cast<double>(i + 1));
        workload.feedforward(i) = 0.12 * std::sin(0.17 * static_cast<double>(i + 1));
    }
    workload.feedback.resize(inputs, states);
    for (Eigen::Index row = 0; row < inputs; ++row)
        for (Eigen::Index column = 0; column < states; ++column)
            workload.feedback(row, column) =
                0.012 * std::sin(0.09 * static_cast<double>((row + 1) * (column + 1))) /
                std::sqrt(static_cast<double>(states));
    workload.controller = [offset = workload.feedforward, K = workload.feedback](
                              double, const Vector& estimate) { return offset - K * estimate; };
    workload.noise.resize(sample_count, Vector::Zero(outputs));
    for (std::size_t k = 0; k < sample_count; ++k) {
        workload.noise[k](0) = 0.005 * std::sin(0.017 * static_cast<double>(k));
        workload.noise[k](1) = 0.004 * std::cos(0.013 * static_cast<double>(k));
    }
    const auto noise = workload.noise;
    workload.noise_callback = [noise](std::size_t sample) { return noise[sample]; };

    const Matrix discrete_basis = basis;
    const Vector decay = (rates.array() * sample_time).exp().matrix();
    workload.exact_transition = discrete_basis * decay.asDiagonal() * discrete_basis.transpose();
    const Vector held_integral =
        (rates.array() * sample_time).unaryExpr([](double value) { return std::expm1(value); })
            .array() /
        rates.array();
    workload.exact_input =
        discrete_basis * held_integral.asDiagonal() * discrete_basis.transpose() * B;

    workload.expected_states.resize(sample_count);
    workload.expected_measurements.resize(sample_count);
    workload.expected_inputs.resize(sample_count);
    Vector state = workload.initial_state;
    Vector previous = workload.preceding_input;
    for (std::size_t k = 0; k < sample_count; ++k) {
        workload.expected_states[k] = state;
        workload.expected_measurements[k] = C * state + D * previous + workload.noise[k];
        const Vector input = workload.feedforward - workload.feedback * state;
        workload.expected_inputs[k] = input;
        state = workload.exact_transition * state + workload.exact_input * input;
        previous = input;
    }
    workload.expected_terminal_state = state;
    return workload;
}

double scaled_error(const Vector& value, const Vector& reference) {
    return (value - reference).stableNorm() / (1.0 + reference.stableNorm());
}

void validate(const Workload& workload, const FeedbackTrajectory& result) {
    if (result.samples.size() != sample_count || result.final_time != sample_time * sample_count)
        throw std::runtime_error("Sampled-simulation benchmark returned invalid sizes or final time");
    double maximum_error = scaled_error(result.final_state, workload.expected_terminal_state);
    for (std::size_t k = 0; k < sample_count; ++k) {
        const auto& sample = result.samples[k];
        if (sample.time != sample_time * static_cast<double>(k))
            throw std::runtime_error("Sampled-simulation timestamp changed");
        maximum_error = std::max({maximum_error,
                                  scaled_error(sample.state, workload.expected_states[k]),
                                  scaled_error(sample.measurement, workload.expected_measurements[k]),
                                  scaled_error(sample.estimate, workload.expected_states[k]),
                                  scaled_error(sample.input, workload.expected_inputs[k])});
    }
    if (maximum_error > 2e-9)
        throw std::runtime_error("Sampled-simulation trajectory differs from exact ZOH reference");
}

void run(Eigen::Index states) {
    const Workload workload = make_workload(states);
    const auto solve = [&] {
        return simulate_sampled(workload.plant, workload.initial_state, sample_time, sample_count,
                                workload.controller, {}, workload.noise_callback,
                                workload.preceding_input);
    };
    for (int warmup = 0; warmup < 2; ++warmup)
        validate(workload, solve());

    constexpr int batches = 9;
    constexpr int runs_per_batch = 3;
    std::vector<double> times;
    times.reserve(batches);
    double checksum = 0.0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<FeedbackTrajectory> results;
        results.reserve(runs_per_batch);
        const auto start = Clock::now();
        for (int repetition = 0; repetition < runs_per_batch; ++repetition)
            results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        static_cast<double>(runs_per_batch));
        for (const auto& result : results) {
            validate(workload, result);
            checksum += result.final_state.sum() + result.samples.back().measurement.sum();
        }
    }
    std::cout << "Sampled feedback simulation, states=" << states << ", inputs="
              << workload.plant.input_dimension << ", outputs=" << workload.plant.output_dimension
              << ", samples=" << sample_count << ", median of " << batches << " batches x "
              << runs_per_batch << " runs\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per simulation, range "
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

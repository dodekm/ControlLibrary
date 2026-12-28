#include <control_library/interconnections.hpp>

#include <Eigen/LU>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

ContinuousStateSpace make_continuous(Eigen::Index states, Eigen::Index seed,
                                     bool strict_output = false, Eigen::Index inputs = 2,
                                     Eigen::Index outputs = 2) {
    ContinuousStateSpace model;
    model.A.resize(states, states);
    model.B.resize(states, inputs);
    model.C.resize(outputs, states);
    model.D.resize(outputs, inputs);
    for (Eigen::Index row = 0; row < states; ++row) {
        for (Eigen::Index column = 0; column < states; ++column) {
            model.A(row, column) = row == column
                                      ? -0.45 - 0.005 * static_cast<double>(row + seed)
                                      : 0.002 * std::sin(0.13 * static_cast<double>((row + 1) *
                                                                                    (column + seed + 2)));
        }
        for (Eigen::Index column = 0; column < inputs; ++column) {
            model.B(row, column) = 0.1 * std::cos(0.17 * static_cast<double>((row + 1) *
                                                                              (column + seed + 1)));
        }
        for (Eigen::Index column = 0; column < outputs; ++column) {
            model.C(column, row) = 0.2 * std::sin(0.19 * static_cast<double>((row + 2) *
                                                                              (column + seed + 1)));
        }
    }
    if (strict_output)
        model.D.setZero();
    else if (inputs == 2 && outputs == 2) {
        model.D << 0.025, 0.004, -0.003, 0.02;
    } else {
        for (Eigen::Index col = 0; col < inputs; ++col) {
            for (Eigen::Index row = 0; row < outputs; ++row) {
                const double angle = 0.31 * static_cast<double>((row + 2) * (col + seed + 1));
                model.D(row, col) = 0.15 * std::sin(angle) / std::sqrt(double(inputs * outputs));
            }
        }
    }
    return model;
}

DiscreteStateSpace as_discrete(const ContinuousStateSpace& model) {
    return {model.A, model.B, model.C, model.D, 0.01};
}

double vector_error(const Vector& lhs, const Vector& rhs) {
    return (lhs - rhs).stableNorm() / (1.0 + rhs.stableNorm());
}

template <typename System>
void validate_cascade(const System& first, const System& second, const System& result,
                      const Vector& state, const Vector& input) {
    const Eigen::Index n1 = first.A.rows();
    const Vector x1 = state.head(n1);
    const Vector x2 = state.tail(second.A.rows());
    const Vector interstage = first.C * x1 + first.D * input;
    Vector next(state.size());
    next.head(n1) = first.A * x1 + first.B * input;
    next.tail(second.A.rows()) = second.A * x2 + second.B * interstage;
    const Vector output = second.C * x2 + second.D * interstage;
    if (vector_error(result.A * state + result.B * input, next) > 2e-12 ||
        vector_error(result.C * state + result.D * input, output) > 2e-12)
        throw std::runtime_error("Cascade benchmark missed its independent state/output equations");
}

template <typename System>
void validate_parallel(const System& first, const System& second, const System& result,
                       const Vector& state, const Vector& input) {
    const Eigen::Index n1 = first.A.rows();
    const Vector x1 = state.head(n1);
    const Vector x2 = state.tail(second.A.rows());
    Vector next(state.size());
    next.head(n1) = first.A * x1 + first.B * input;
    next.tail(second.A.rows()) = second.A * x2 + second.B * input;
    const Vector output = first.C * x1 + first.D * input + second.C * x2 + second.D * input;
    if (vector_error(result.A * state + result.B * input, next) > 2e-12 ||
        vector_error(result.C * state + result.D * input, output) > 2e-12)
        throw std::runtime_error("Parallel benchmark missed its independent state/output equations");
}

template <typename System>
void validate_feedback(const System& plant, const System& controller, const System& result,
                       const Vector& state, const Vector& reference) {
    const Eigen::Index np = plant.A.rows();
    const Vector xp = state.head(np);
    const Vector xc = state.tail(controller.A.rows());
    Matrix loop = Matrix::Identity(plant.C.rows(), plant.C.rows());
    loop.noalias() += plant.D * controller.D;
    const Vector rhs = plant.C * xp + plant.D * (reference - controller.C * xc);
    const Vector output = loop.partialPivLu().solve(rhs);
    const Vector input = reference - controller.C * xc - controller.D * output;
    Vector next(state.size());
    next.head(np) = plant.A * xp + plant.B * input;
    next.tail(controller.A.rows()) = controller.A * xc + controller.B * output;
    if (!(vector_error(plant.C * xp + plant.D * input, output) <= 4e-12) ||
        !(vector_error(result.A * state + result.B * reference, next) <= 4e-12) ||
        !(vector_error(result.C * state + result.D * reference, output) <= 4e-12))
        throw std::runtime_error("Feedback benchmark missed its independent closed-loop equations");
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename System, typename Solve, typename Validate>
void measure(const char* label, Eigen::Index states, Solve solve, Validate validate) {
    constexpr int batches = 9;
    constexpr int calls_per_batch = 5;
    for (int warmup = 0; warmup < 2; ++warmup)
        validate(solve());
    std::vector<double> times;
    times.reserve(batches);
    double checksum = 0.0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<System> results;
        results.reserve(calls_per_batch);
        const auto start = Clock::now();
        for (int call = 0; call < calls_per_batch; ++call)
            results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        static_cast<double>(calls_per_batch));
        for (const auto& result : results) {
            validate(result);
            checksum += result.A.sum() + result.B.sum() + result.C.sum() + result.D.sum();
        }
    }
    std::cout << label << ", total states=" << states << ", median of " << batches << " batches x "
              << calls_per_batch << " calls\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per call, range "
              << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms, checksum " << checksum << '\n';
}

template <typename System> void run_domain(Eigen::Index total_states, bool discrete) {
    const Eigen::Index n1 = total_states / 2;
    const Eigen::Index n2 = total_states - n1;
    const ContinuousStateSpace first_c = make_continuous(n1, 0);
    const ContinuousStateSpace second_c = make_continuous(n2, 1);
    const ContinuousStateSpace controller_direct_c = make_continuous(n2, 2);
    const ContinuousStateSpace controller_strict_c = make_continuous(n2, 3, true);
    const auto convert = [](const ContinuousStateSpace& model) -> System {
        if constexpr (std::is_same_v<System, DiscreteStateSpace>)
            return as_discrete(model);
        else
            return model;
    };
    const System first = convert(first_c);
    const System second = convert(second_c);
    const System plant = convert(first_c);
    const System direct_controller = convert(controller_direct_c);
    const System strict_controller = convert(controller_strict_c);
    const Vector input = (Vector(2) << 0.3, -0.2).finished();
    Vector state(total_states);
    for (Eigen::Index i = 0; i < total_states; ++i)
        state(i) = 0.15 * std::sin(0.11 * static_cast<double>(i + 1));
    const std::string domain = discrete ? "Discrete " : "Continuous ";

    measure<System>((domain + "cascade").c_str(), total_states,
                    [&] { return cascade(first, second); }, [&](const System& result) {
                        validate_cascade(first, second, result, state, input);
                    });
    measure<System>((domain + "parallel sum").c_str(), total_states,
                    [&] { return parallel_sum(first, second); }, [&](const System& result) {
                        validate_parallel(first, second, result, state, input);
                    });
    measure<System>((domain + "feedback with direct feedthrough").c_str(), total_states,
                    [&] { return negative_feedback(plant, direct_controller); },
                    [&](const System& result) {
                        validate_feedback(plant, direct_controller, result, state, input);
                    });
    measure<System>((domain + "feedback with strict controller").c_str(), total_states,
                    [&] { return negative_feedback(plant, strict_controller); },
                    [&](const System& result) {
                        validate_feedback(plant, strict_controller, result, state, input);
                    });
}

void run_wide(Eigen::Index states, Eigen::Index inputs) {
    const Eigen::Index outputs = inputs / 2 + 1;
    const Eigen::Index np = states / 2;
    const auto plant = make_continuous(np, 2, false, inputs, outputs);
    const auto controller = make_continuous(states - np, 3, false, outputs, inputs);
    const auto plant_strict = as_discrete(make_continuous(np, 2, true, inputs, outputs));
    const auto controller_discrete = as_discrete(controller);
    const auto parallel_branch = make_continuous(states - np, 4, false, inputs, outputs);
    const auto downstream = make_continuous(np, 5, false, inputs, outputs);
    const Vector input = Vector::LinSpaced(inputs, -0.3, 0.6);
    const Vector x = Vector::LinSpaced(states + np, -0.2, 0.7);
    const Vector pair_state = x.head(states);
    const auto ports = " (" + std::to_string(inputs) + " inputs, " +
                       std::to_string(outputs) + " outputs)";

    measure<ContinuousStateSpace>(("Wide continuous cascade" + ports).c_str(), states,
        [&] { return cascade(plant, controller); },
        [&](const auto& result) { validate_cascade(plant, controller, result, pair_state, input); });
    measure<ContinuousStateSpace>(("Wide continuous parallel" + ports).c_str(), states,
        [&] { return parallel_sum(plant, parallel_branch); },
        [&](const auto& result) { validate_parallel(plant, parallel_branch, result, pair_state, input); });
    measure<ContinuousStateSpace>(("Wide continuous direct feedback" + ports).c_str(), states,
        [&] { return negative_feedback(plant, controller); },
        [&](const auto& result) { validate_feedback(plant, controller, result, pair_state, input); });
    measure<DiscreteStateSpace>(("Wide discrete strict-plant feedback" + ports).c_str(), states,
        [&] { return negative_feedback(plant_strict, controller_discrete); },
        [&](const auto& result) {
            if (result.sample_time != plant_strict.sample_time)
                throw std::runtime_error("Feedback benchmark changed the discrete sample time");
            validate_feedback(plant_strict, controller_discrete, result, pair_state, input);
        });
    measure<ContinuousStateSpace>(("Wide three-stage cascade" + ports).c_str(), x.size(),
        [&] { return cascade(cascade(plant, controller), downstream); },
        [&](const auto& result) {
            Vector signal = input;
            Vector derivative(x.size());
            Eigen::Index offset = 0;
            for (const auto* stage : {&plant, &controller, &downstream}) {
                const Eigen::Index size = stage->A.rows();
                const auto state = x.segment(offset, size);
                derivative.segment(offset, size) = stage->A * state + stage->B * signal;
                signal = (stage->C * state + stage->D * signal).eval();
                offset += size;
            }
            if (!(vector_error(result.A * x + result.B * input, derivative) <= 4e-12) ||
                !(vector_error(result.C * x + result.D * input, signal) <= 4e-12))
                throw std::runtime_error("Cascade benchmark missed its three-stage equations");
        });
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc == 2 && std::string_view(argv[1]) == "--wide") {
            run_wide(48, 8);
            run_wide(128, 24);
            run_wide(256, 48);
            return 0;
        }
        if (argc != 1)
            throw std::invalid_argument("Expected no arguments or --wide");
        for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{16}, Eigen::Index{64}}) {
            run_domain<ContinuousStateSpace>(states, false);
            run_domain<DiscreteStateSpace>(states, true);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

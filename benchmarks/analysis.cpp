#include <control_library/analysis.hpp>

#include "../tests/frequency_response_fixture.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    ContinuousStateSpace continuous;
    DiscreteStateSpace discrete;
    Matrix expected_controllability;
    Matrix expected_observability;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Workload make_workload(Eigen::Index states) {
    Workload workload;
    workload.continuous.A = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i + 1 < states; ++i)
        workload.continuous.A(i, i + 1) = 1.0;
    workload.continuous.B = Matrix::Zero(states, 1);
    workload.continuous.B(states - 1, 0) = 1.0;
    workload.continuous.C = Matrix::Zero(1, states);
    workload.continuous.C(0, 0) = 1.0;
    workload.continuous.D = Matrix::Constant(1, 1, 0.15);
    workload.discrete = {workload.continuous.A, workload.continuous.B, workload.continuous.C,
                         workload.continuous.D, 0.01};

    workload.expected_controllability = Matrix::Zero(states, states);
    workload.expected_observability = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i < states; ++i) {
        workload.expected_controllability(states - 1 - i, i) = 1.0;
        workload.expected_observability(i, i) = 1.0;
    }
    return workload;
}

void validate_matrices(const Workload& workload) {
    const Matrix controllability = controllability_matrix(workload.continuous);
    const Matrix observability = observability_matrix(workload.continuous);
    if (controllability != workload.expected_controllability ||
        observability != workload.expected_observability)
        throw std::runtime_error("Analysis benchmark matrix assembly differs from its reference");
}

Complex expected_response(Eigen::Index states, Complex spectral_point, double feedthrough) {
    return Complex(feedthrough, 0.0) + Complex(1.0, 0.0) / std::pow(spectral_point, states);
}

struct MimoResponseWorkload {
    ContinuousStateSpace model;
    Vector frequencies;
    std::vector<ComplexMatrix> reference;
    double relative_tolerance{2e-11};
    bool check_scaled_solve_residual{false};
};

MimoResponseWorkload make_mimo_response_workload(Eigen::Index states) {
    MimoResponseWorkload workload;
    auto& model = workload.model;
    model.A = Matrix::Zero(states, states);
    model.B.resize(states, 2);
    model.C.resize(3, states);
    model.D.resize(3, 2);
    for (Eigen::Index row = 0; row < states; ++row) {
        model.A(row, row) = -0.7 - 0.015 * static_cast<double>(row);
        if (row + 1 < states)
            model.A(row, row + 1) = 0.08 + 0.001 * static_cast<double>(row);
        if (row + 3 < states)
            model.A(row, row + 3) = -0.012;
        for (Eigen::Index input = 0; input < model.B.cols(); ++input)
            model.B(row, input) = std::sin(0.11 * static_cast<double>((row + 1) * (input + 1)));
        for (Eigen::Index output = 0; output < model.C.rows(); ++output)
            model.C(output, row) =
                std::cos(0.07 * static_cast<double>((row + 1) * (output + 2)));
    }
    model.D << 0.15, -0.03, 0.04, 0.08, -0.06, 0.11;
    workload.frequencies = Vector::LinSpaced(16, 0.2, 2.15);
    workload.reference.reserve(static_cast<std::size_t>(workload.frequencies.size()));
    for (Eigen::Index index = 0; index < workload.frequencies.size(); ++index) {
        const Complex point(0.0, workload.frequencies(index));
        ComplexMatrix state_response = ComplexMatrix::Zero(states, model.B.cols());
        for (Eigen::Index input = 0; input < model.B.cols(); ++input) {
            for (Eigen::Index row = states; row-- > 0;) {
                Complex right_hand_side(model.B(row, input), 0.0);
                for (Eigen::Index column = row + 1; column < states; ++column)
                    right_hand_side += model.A(row, column) * state_response(column, input);
                state_response(row, input) =
                    right_hand_side / (point - Complex(model.A(row, row), 0.0));
            }
        }
        workload.reference.push_back(model.C.cast<Complex>() * state_response +
                                     model.D.cast<Complex>());
    }
    return workload;
}

MimoResponseWorkload make_near_resonance_workload() {
    constexpr double damping = 1e-8;
    constexpr double natural_frequency = 2.3;
    MimoResponseWorkload workload;
    workload.model.A = (Matrix(2, 2) << -damping, -natural_frequency,
                        natural_frequency, -damping).finished();
    workload.model.B = Matrix::Identity(2, 2);
    workload.model.C = Matrix::Identity(2, 2);
    workload.model.D = Matrix::Zero(2, 2);
    workload.frequencies = Vector::LinSpaced(
        16, natural_frequency - 10.0 * damping, natural_frequency + 10.0 * damping);
    workload.relative_tolerance = 2e-8;
    workload.check_scaled_solve_residual = true;
    workload.reference.reserve(static_cast<std::size_t>(workload.frequencies.size()));
    for (Eigen::Index index = 0; index < workload.frequencies.size(); ++index) {
        const Complex diagonal(damping, workload.frequencies(index));
        const Complex determinant =
            diagonal * diagonal + natural_frequency * natural_frequency;
        ComplexMatrix inverse(2, 2);
        inverse << diagonal / determinant, -natural_frequency / determinant,
            natural_frequency / determinant, diagonal / determinant;
        workload.reference.push_back(std::move(inverse));
    }
    return workload;
}

std::vector<ComplexMatrix> scalar_mimo_responses(const MimoResponseWorkload& workload) {
    std::vector<ComplexMatrix> responses;
    responses.reserve(static_cast<std::size_t>(workload.frequencies.size()));
    for (Eigen::Index index = 0; index < workload.frequencies.size(); ++index)
        responses.push_back(frequency_response(workload.model, workload.frequencies(index)));
    return responses;
}

std::vector<ComplexMatrix> workspace_mimo_responses(const MimoResponseWorkload& workload) {
    return frequency_response(workload.model, workload.frequencies);
}

void validate_mimo_responses(const MimoResponseWorkload& workload,
                             const std::vector<ComplexMatrix>& responses) {
    if (responses.size() != workload.reference.size())
        throw std::runtime_error("MIMO response batch has the wrong number of samples");
    for (std::size_t index = 0; index < responses.size(); ++index) {
        const double scale = workload.reference[index].stableNorm();
        if (!responses[index].allFinite() ||
            (responses[index] - workload.reference[index]).stableNorm() >
                workload.relative_tolerance * (1.0 + scale)) {
            throw std::runtime_error("MIMO response differs from the triangular reference");
        }
        if (workload.check_scaled_solve_residual) {
            const Complex point(0.0, workload.frequencies(static_cast<Eigen::Index>(index)));
            const ComplexMatrix shifted =
                point * ComplexMatrix::Identity(workload.model.A.rows(), workload.model.A.cols()) -
                workload.model.A.cast<Complex>();
            const ComplexMatrix residual =
                shifted * responses[index] - workload.model.B.cast<Complex>();
            const double scale = shifted.stableNorm() * responses[index].stableNorm() +
                                 workload.model.B.cast<Complex>().stableNorm();
            if (!residual.allFinite() || residual.stableNorm() / scale > 2e-14)
                throw std::runtime_error("Near-resonance response has an excessive scaled residual");
        }
    }
}

void run_mimo_response_workspace_comparison(const MimoResponseWorkload& workload,
                                            const char* label) {
    const Eigen::Index states = workload.model.A.rows();
    validate(workload.model);
    validate_mimo_responses(workload, scalar_mimo_responses(workload));
    validate_mimo_responses(workload, workspace_mimo_responses(workload));

    constexpr int batches = 9;
    std::vector<double> scalar_times;
    std::vector<double> workspace_times;
    std::vector<double> paired_ratios;
    scalar_times.reserve(batches);
    workspace_times.reserve(batches);
    paired_ratios.reserve(batches);
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate_mimo_responses(workload, scalar_mimo_responses(workload));
        validate_mimo_responses(workload, workspace_mimo_responses(workload));
    }
    for (int batch = 0; batch < batches; ++batch) {
        const auto measure = [&](auto evaluate) {
            const auto start = Clock::now();
            auto result = evaluate(workload);
            const double elapsed = std::chrono::duration<double, std::milli>(
                                       Clock::now() - start)
                                       .count();
            validate_mimo_responses(workload, result);
            return elapsed;
        };
        double scalar_time;
        double workspace_time;
        if (batch % 2 == 0) {
            scalar_time = measure(scalar_mimo_responses);
            workspace_time = measure(workspace_mimo_responses);
        } else {
            workspace_time = measure(workspace_mimo_responses);
            scalar_time = measure(scalar_mimo_responses);
        }
        scalar_times.push_back(scalar_time);
        workspace_times.push_back(workspace_time);
        paired_ratios.push_back(scalar_time / workspace_time);
    }
    std::cout << label << ", states=" << states << ", inputs=" << workload.model.B.cols()
              << ", outputs=" << workload.model.C.rows() << ", frequencies=16\n"
              << std::setprecision(10) << "Scalar median " << median(scalar_times)
              << " ms, range " << *std::min_element(scalar_times.begin(), scalar_times.end())
              << " to " << *std::max_element(scalar_times.begin(), scalar_times.end()) << " ms; "
              << "workspace median " << median(workspace_times) << " ms, range "
              << *std::min_element(workspace_times.begin(), workspace_times.end()) << " to "
              << *std::max_element(workspace_times.begin(), workspace_times.end())
              << " ms; median paired scalar/workspace " << median(paired_ratios) << "x\n";
}

void run_dense_resonance(Eigen::Index n, Eigen::Index inputs, Eigen::Index outputs, bool discrete) {
    const double damping = n == 16 ? 0x1p-16 : 0x1p-13;
    const auto fixture = test_support::resonant_response_fixture(n, inputs, outputs, damping, discrete);
    const ContinuousStateSpace continuous{fixture.state, fixture.input, fixture.output, fixture.direct};
    const DiscreteStateSpace sampled{fixture.state, fixture.input, fixture.output, fixture.direct,
                                    fixture.sample_time};
    const Eigen::Index count = 2 * n;
    Vector frequencies(count);
    std::vector<ComplexMatrix> reference;
    reference.reserve(static_cast<std::size_t>(count));
    constexpr double half_pi = 1.57079632679489661923;
    for (Eigen::Index i = 0; i < count; ++i) {
        const Eigen::Index block = (i / 4 * (n / 4 + 1)) % (n / 2);
        const double center = discrete ? half_pi : fixture.imaginary_part(block);
        const double offset = static_cast<double>(i % 4 - 2) * 2.0 * damping;
        const double angle = (i % 2 == 0 ? 1.0 : -1.0) * (center + offset);
        frequencies(i) = discrete ? angle / fixture.sample_time : angle;
        const Complex point = discrete ? std::exp(Complex(0.0, angle)) : Complex(0.0, angle);
        reference.push_back(test_support::resonant_response_reference(fixture, point));
    }
    const auto solve = [&]() {
        return discrete ? frequency_response(sampled, frequencies) : frequency_response(continuous, frequencies);
    };
    double maximum_error = 0.0;
    const auto check_result = [&](const std::vector<ComplexMatrix>& values) {
        if (values.size() != reference.size())
            throw std::runtime_error("Dense response size mismatch");
        for (std::size_t j = 0; j < values.size(); ++j) {
            if (values[j].rows() != outputs || values[j].cols() != inputs || !values[j].allFinite())
                throw std::runtime_error("Dense response has invalid shape or values");
            const double error = (values[j] - reference[j]).stableNorm() /
                                 std::max(1.0, reference[j].stableNorm());
            maximum_error = std::max(maximum_error, error);
            if (error > 2e-8)
                throw std::runtime_error("Dense resonant response differs from the modal reference");
        }
    };
    for (int warmup = 0; warmup < 2; ++warmup)
        check_result(solve());
    std::vector<double> timings;
    for (int repetition = 0; repetition < 9; ++repetition) {
        const auto start = Clock::now();
        const auto values = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        check_result(values);
    }
    std::cout << "Dense resonant response, " << (discrete ? "discrete" : "continuous")
              << ", states/inputs/outputs/frequencies=" << n << '/' << inputs << '/' << outputs << '/' << count
              << "\nMedian " << std::setprecision(10) << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Maximum scaled reference error " << std::scientific << maximum_error << std::fixed << '\n';
}

double checksum_value(const Matrix& value) {
    return value.sum();
}

double checksum_value(const std::pair<RankResult, RankResult>& value) {
    return static_cast<double>(value.first.rank + value.second.rank);
}

double checksum_value(Complex value) {
    return value.real() + value.imag();
}

void validate_frequency(const Workload& workload) {
    constexpr double feedthrough = 0.15;
    for (int i = 0; i < 16; ++i) {
        const double frequency = 1.2 + 0.07 * static_cast<double>(i);
        const Complex continuous_point(0.0, frequency);
        const Complex actual_continuous = frequency_response(workload.continuous, frequency)(0, 0);
        const Complex reference_continuous =
            expected_response(workload.continuous.A.rows(), continuous_point, feedthrough);
        if (std::abs(actual_continuous - reference_continuous) >
            2e-10 * (1.0 + std::abs(reference_continuous)))
            throw std::runtime_error("Continuous frequency response differs from the nilpotent reference");

        const Complex discrete_point =
            std::exp(Complex(0.0, frequency * workload.discrete.sample_time));
        const Complex actual_discrete = frequency_response(workload.discrete, frequency)(0, 0);
        const Complex reference_discrete =
            expected_response(workload.discrete.A.rows(), discrete_point, feedthrough);
        if (std::abs(actual_discrete - reference_discrete) > 2e-10)
            throw std::runtime_error("Discrete frequency response differs from the nilpotent reference");
    }
}

template <typename Evaluate, typename Validate>
void measure(const char* label, Eigen::Index states, Evaluate evaluate, Validate validate) {
    constexpr int batches = 9;
    constexpr int operations_per_batch = 8;
    std::vector<double> times;
    times.reserve(batches);
    double checksum = 0.0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(evaluate());
    }
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<decltype(evaluate())> results;
        results.reserve(operations_per_batch);
        const auto start = Clock::now();
        for (int operation = 0; operation < operations_per_batch; ++operation)
            results.push_back(evaluate());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        static_cast<double>(operations_per_batch));
        for (const auto& result : results) {
            validate(result);
            checksum += checksum_value(result);
        }
    }
    std::cout << label << ", states=" << states << ", median of " << batches << " batches x "
              << operations_per_batch << " calls\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per call, range "
              << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms, checksum " << checksum << '\n';
}

void run(Eigen::Index states) {
    const Workload workload = make_workload(states);
    const auto controllability = [&] {
        return controllability_matrix(workload.continuous);
    };
    const auto observability = [&] {
        return observability_matrix(workload.continuous);
    };
    measure("Controllability matrix", states, controllability, [&](const Matrix& result) {
        if (result != workload.expected_controllability)
            throw std::runtime_error("Controllability reference mismatch");
    });
    measure("Observability matrix", states, observability, [&](const Matrix& result) {
        if (result != workload.expected_observability)
            throw std::runtime_error("Observability reference mismatch");
    });

    const auto ranks = [&] {
        return std::pair<RankResult, RankResult>{controllability_rank(workload.continuous),
                                                 observability_rank(workload.continuous)};
    };
    measure("Controllability/observability ranks", states, ranks, [&](const auto& result) {
        if (result.first.rank != states || result.second.rank != states ||
            result.first.rows != states || result.first.columns != states ||
            result.second.rows != states || result.second.columns != states)
            throw std::runtime_error("Analysis rank benchmark did not recover exact full rank");
    });

    const auto response_batch = [&] {
        Complex checksum(0.0, 0.0);
        for (int i = 0; i < 16; ++i) {
            const double frequency = 1.2 + 0.07 * static_cast<double>(i);
            checksum += frequency_response(workload.continuous, frequency)(0, 0);
            checksum += frequency_response(workload.discrete, frequency)(0, 0);
        }
        return checksum;
    };
    Complex expected_checksum(0.0, 0.0);
    for (int i = 0; i < 16; ++i) {
        const double frequency = 1.2 + 0.07 * static_cast<double>(i);
        expected_checksum += expected_response(states, Complex(0.0, frequency), 0.15);
        expected_checksum += expected_response(
            states, std::exp(Complex(0.0, frequency * workload.discrete.sample_time)), 0.15);
    }
    measure("Continuous/discrete response pair", states, response_batch,
            [&](const Complex& result) {
                if (std::abs(result - expected_checksum) >
                    2e-10 * (1.0 + std::abs(expected_checksum)))
                    throw std::runtime_error("Frequency response batch checksum mismatch");
            });
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc > 1 && std::string(argv[1]) == "--mimo-response") {
            for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{16}, Eigen::Index{64}})
                run_mimo_response_workspace_comparison(
                    make_mimo_response_workload(states), "MIMO response batch");
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--near-resonance") {
            run_mimo_response_workspace_comparison(make_near_resonance_workload(),
                                                   "Near-resonance response batch");
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--dense-resonance") {
            run_dense_resonance(16, 3, 4, false);
            run_dense_resonance(32, 6, 8, false);
            run_dense_resonance(64, 8, 12, false);
            run_dense_resonance(64, 8, 12, true);
            return 0;
        }
        for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{16}, Eigen::Index{64}}) {
            const auto workload = make_workload(states);
            validate_matrices(workload);
            validate_frequency(workload);
            run(states);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

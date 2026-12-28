#include <control_library/output_sensitivity.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Matrix orthogonal_dct(Eigen::Index dimension) {
    constexpr double pi = 3.14159265358979323846;
    Matrix transform(dimension, dimension);
    const double normalization = std::sqrt(2.0 / static_cast<double>(dimension));
    for (Eigen::Index row = 0; row < dimension; ++row) {
        transform(row, 0) = 1.0 / std::sqrt(static_cast<double>(dimension));
        for (Eigen::Index column = 1; column < dimension; ++column) {
            transform(row, column) =
                normalization * std::cos(pi * (static_cast<double>(row) + 0.5) *
                                         static_cast<double>(column) /
                                         static_cast<double>(dimension));
        }
    }
    return transform;
}

template <typename Model>
struct Workload {
    Model model;
    SampledExperiment experiment;
    Vector parameters;
    Matrix expected_states;
    Matrix expected_outputs;
    Matrix expected_output_jacobian;
};

Workload<TimedDiscreteSystem> make_workload(Eigen::Index states, Eigen::Index parameters,
                                           Eigen::Index outputs, Eigen::Index samples) {
    Workload<TimedDiscreteSystem> workload;
    constexpr double sample_time = 0.005;
    const Matrix basis = orthogonal_dct(states);
    const Vector rates = Vector::LinSpaced(states, 0.62, 0.88);
    const Matrix transition = basis * rates.asDiagonal() * basis.transpose();
    Matrix parameter_map(states, parameters);
    for (Eigen::Index row = 0; row < states; ++row) {
        for (Eigen::Index column = 0; column < parameters; ++column) {
            parameter_map(row, column) =
                0.002 * std::sin(0.13 * static_cast<double>((row + 1) * (column + 2)));
        }
    }
    const Matrix output_map = basis.topRows(outputs);
    Matrix direct_parameter = Matrix::Zero(outputs, parameters);
    for (Eigen::Index row = 0; row < outputs; ++row) {
        for (Eigen::Index column = 0; column < parameters; ++column) {
            direct_parameter(row, column) =
                0.01 * std::cos(0.07 * static_cast<double>((row + 2) * (column + 1)));
        }
    }

    DifferentiableModelMap transition_model;
    transition_model.value = [transition, parameter_map](double, const Vector& state,
                                                         const Vector&, const Vector& p) {
        return (transition * state + parameter_map * p).eval();
    };
    transition_model.jacobian = [transition, parameter_map](double, const Vector&, const Vector&,
                                                            const Vector&) {
        return ModelJacobian{transition, Matrix(transition.rows(), 0), parameter_map};
    };
    DifferentiableModelMap output_model;
    output_model.value = [output_map, direct_parameter](double, const Vector& state,
                                                        const Vector&, const Vector& p) {
        return (output_map * state + direct_parameter * p).eval();
    };
    output_model.jacobian = [output_map, direct_parameter](double, const Vector&, const Vector&,
                                                           const Vector&) {
        return ModelJacobian{output_map, Matrix(output_map.rows(), 0), direct_parameter};
    };
    workload.model = {states, 0, parameters, outputs, sample_time, std::move(transition_model),
                      std::move(output_model)};

    workload.parameters = Vector::LinSpaced(parameters, -0.2, 0.3);
    workload.experiment.times.resize(static_cast<std::size_t>(samples));
    for (Eigen::Index sample = 0; sample < samples; ++sample) {
        workload.experiment.times[static_cast<std::size_t>(sample)] =
            0.1 + static_cast<double>(sample) * sample_time;
    }
    workload.experiment.initial_state = Vector::LinSpaced(states, -0.4, 0.6);
    workload.experiment.inputs = Matrix::Zero(0, samples);
    workload.experiment.initial_parameter_jacobian.resize(states, parameters);
    for (Eigen::Index row = 0; row < states; ++row) {
        for (Eigen::Index column = 0; column < parameters; ++column) {
            workload.experiment.initial_parameter_jacobian(row, column) =
                0.005 * std::cos(0.11 * static_cast<double>((row + 1) * (column + 1)));
        }
    }

    workload.expected_states.resize(states, samples);
    workload.expected_outputs.resize(outputs, samples);
    workload.expected_output_jacobian.resize(samples * outputs, parameters);
    Vector state = workload.experiment.initial_state;
    Matrix sensitivity = workload.experiment.initial_parameter_jacobian;
    for (Eigen::Index sample = 0; sample < samples; ++sample) {
        workload.expected_states.col(sample) = state;
        workload.expected_outputs.col(sample) =
            output_map * state + direct_parameter * workload.parameters;
        workload.expected_output_jacobian.middleRows(sample * outputs, outputs) =
            output_map * sensitivity + direct_parameter;
        if (sample + 1 < samples) {
            state = (transition * state + parameter_map * workload.parameters).eval();
            sensitivity = (transition * sensitivity + parameter_map).eval();
        }
    }
    return workload;
}

template <typename Model>
void validate(const SampledOutputResult& result, const Workload<Model>& workload, double tolerance) {
    const auto scaled_error = [](const Matrix& actual, const Matrix& expected) {
        return (actual - expected).stableNorm() / std::max(1.0, expected.stableNorm());
    };
    if (!result.complete() || result.completed_samples != workload.expected_states.cols() ||
        scaled_error(result.states, workload.expected_states) > tolerance ||
        scaled_error(result.outputs, workload.expected_outputs) > tolerance ||
        scaled_error(result.output_parameter_jacobian, workload.expected_output_jacobian) > tolerance) {
        throw std::runtime_error("Output-sensitivity benchmark missed its independent reference");
    }
}

Matrix exact_continuous_record(const SampledExperiment& experiment, const Vector& parameters,
                               const Vector& initial_state, Matrix& outputs) {
    const auto count = static_cast<Eigen::Index>(experiment.times.size());
    Matrix states(initial_state.size(), count);
    states.col(0) = initial_state;
    for (Eigen::Index k = 0; k < count; ++k) {
        for (Eigen::Index j = 0; j < parameters.size(); ++j) {
            const double lambda = 0.8 + 0.15 * parameters(j);
            const double input = experiment.inputs(j, k);
            if (k > 0) {
                const double dt = experiment.times[k] - experiment.times[k - 1];
                const double e = std::exp(-lambda * dt);
                const double steady = input / lambda;
                const double a = states(2 * j, k - 1) - steady;
                states(2 * j, k) = steady + a * e;
                const double forcing = steady * steady * (1.0 - e * e) / (2.0 * lambda) +
                                       2.0 * steady * a * (e - e * e) / lambda + a * a * dt * e * e;
                states(2 * j + 1, k) = e * e * states(2 * j + 1, k - 1) + 0.6 * forcing;
            }
            const double z = states(2 * j + 1, k);
            outputs(j, k) = states(2 * j, k) + 0.2 * z * z + 0.07 * parameters(j) * input +
                            0.03 * std::sin(experiment.times[k]);
        }
    }
    return states;
}

Workload<TimedContinuousSystem> make_continuous_workload(Eigen::Index states, Eigen::Index samples) {
    const Eigen::Index blocks = states / 2;
    Workload<TimedContinuousSystem> workload;
    workload.model.state_dimension = states;
    workload.model.input_dimension = blocks;
    workload.model.parameter_dimension = blocks;
    workload.model.output_dimension = blocks;
    workload.model.dynamics.value = [states, blocks](
        double, const Vector& x, const Vector& u, const Vector& p) {
        Vector derivative(states);
        for (Eigen::Index j = 0; j < blocks; ++j) {
            const double lambda = 0.8 + 0.15 * p(j);
            derivative(2 * j) = u(j) - lambda * x(2 * j);
            derivative(2 * j + 1) = 0.6 * x(2 * j) * x(2 * j) - 2.0 * lambda * x(2 * j + 1);
        }
        return derivative;
    };
    workload.model.dynamics.jacobian = [states, blocks](
        double, const Vector& x, const Vector&, const Vector& p) {
        ModelJacobian jac{Matrix::Zero(states, states), Matrix::Zero(states, blocks),
                          Matrix::Zero(states, blocks)};
        for (Eigen::Index j = 0; j < blocks; ++j) {
            const double lambda = 0.8 + 0.15 * p(j);
            jac.state(2 * j, 2 * j) = -lambda;
            jac.state(2 * j + 1, 2 * j) = 1.2 * x(2 * j);
            jac.state(2 * j + 1, 2 * j + 1) = -2.0 * lambda;
            jac.input(2 * j, j) = 1.0;
            jac.parameters(2 * j, j) = -0.15 * x(2 * j);
            jac.parameters(2 * j + 1, j) = -0.3 * x(2 * j + 1);
        }
        return jac;
    };
    workload.model.output.value = [blocks](double t, const Vector& x, const Vector& u,
                                            const Vector& p) {
        Vector output(blocks);
        for (Eigen::Index j = 0; j < blocks; ++j) {
            const double z = x(2 * j + 1);
            output(j) = x(2 * j) + 0.2 * z * z + 0.07 * p(j) * u(j) + 0.03 * std::sin(t);
        }
        return output;
    };
    workload.model.output.jacobian = [states, blocks](
        double, const Vector& x, const Vector& u, const Vector& p) {
        ModelJacobian jac{Matrix::Zero(blocks, states), Matrix::Zero(blocks, blocks),
                          Matrix::Zero(blocks, blocks)};
        for (Eigen::Index j = 0; j < blocks; ++j) {
            jac.state(j, 2 * j) = 1.0;
            jac.state(j, 2 * j + 1) = 0.4 * x(2 * j + 1);
            jac.input(j, j) = 0.07 * p(j);
            jac.parameters(j, j) = 0.07 * u(j);
        }
        return jac;
    };

    auto& experiment = workload.experiment;
    workload.parameters = Vector::LinSpaced(blocks, -0.35, 0.6);
    experiment.initial_state = Vector::LinSpaced(states, -0.3, 0.6);
    experiment.inputs.resize(blocks, samples);
    experiment.initial_parameter_jacobian.resize(states, blocks);
    experiment.times.resize(samples);
    double time = 0.5;
    for (Eigen::Index k = 0; k < samples; ++k) {
        experiment.times[k] = time;
        time += 0.04 + 0.01 * (k % 4);
        for (Eigen::Index j = 0; j < blocks; ++j) {
            experiment.inputs(j, k) = 0.3 * std::sin(0.13 * (k + 1) * (j + 1));
        }
    }
    for (Eigen::Index i = 0; i < states; ++i) {
        for (Eigen::Index j = 0; j < blocks; ++j) {
            experiment.initial_parameter_jacobian(i, j) = 0.025 * std::cos(0.11 * (i + 1) * (j + 1));
        }
    }
    workload.expected_outputs.resize(blocks, samples);
    workload.expected_states = exact_continuous_record(
        experiment, workload.parameters, experiment.initial_state, workload.expected_outputs);
    workload.expected_output_jacobian.resize(samples * blocks, blocks);
    for (Eigen::Index j = 0; j < blocks; ++j) {
        const auto difference = [&](double epsilon) -> Vector {
            Matrix plus(blocks, samples), minus(blocks, samples);
            Vector perturbed = workload.parameters;
            perturbed(j) += epsilon;
            exact_continuous_record(experiment, perturbed, experiment.initial_state +
                epsilon * experiment.initial_parameter_jacobian.col(j), plus);
            perturbed(j) -= 2.0 * epsilon;
            exact_continuous_record(experiment, perturbed, experiment.initial_state -
                epsilon * experiment.initial_parameter_jacobian.col(j), minus);
            return (Eigen::Map<const Vector>(plus.data(), plus.size()) -
                    Eigen::Map<const Vector>(minus.data(), minus.size())) / (2.0 * epsilon);
        };
        const Vector coarse = difference(4e-5);
        const Vector fine = difference(2e-5);
        if ((coarse - fine).cwiseAbs().maxCoeff() > 5e-10) {
            throw std::runtime_error("Closed-form finite-difference reference did not settle");
        }
        workload.expected_output_jacobian.col(j) = fine;
    }
    return workload;
}

template <typename Model>
void benchmark(std::string_view kind, const Workload<Model>& workload,
               const ExperimentOptions& options, double tolerance) {
    constexpr int repetitions = 9;
    const auto solve = [&] {
        return evaluate_sampled_outputs(workload.model, workload.experiment, workload.parameters, options);
    };
    Eigen::Index accepted_steps = 0, rejected_steps = 0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        const auto result = solve();
        validate(result, workload, tolerance);
        accepted_steps = result.accepted_steps;
        rejected_steps = result.rejected_steps;
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result, workload, tolerance);
        if (result.accepted_steps != accepted_steps || result.rejected_steps != rejected_steps) {
            throw std::runtime_error("Output-sensitivity work counts changed across repeats");
        }
    }
    std::cout << kind << " output sensitivities, states=" << workload.model.state_dimension
              << ", parameters=" << workload.model.parameter_dimension << ", outputs="
              << workload.model.output_dimension << ", samples=" << workload.experiment.times.size()
              << ", median of 9 public calls after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "State, output, and sensitivity errors < " << tolerance
              << "; accepted/rejected steps " << accepted_steps << "/" << rejected_steps << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        benchmark("Discrete", make_workload(8, 4, 4, 512), {}, 2e-11);
        benchmark("Discrete", make_workload(16, 8, 8, 256), {}, 2e-11);
        benchmark("Discrete", make_workload(32, 16, 8, 256), {}, 2e-11);
    } else if (argc == 2 && std::string_view(argv[1]) == "--continuous") {
        ExperimentOptions options;
        options.integration.absolute_tolerance = 1e-11;
        options.integration.relative_tolerance = 1e-10;
        options.integration.initial_step = 0.015;
        benchmark("Continuous nonlinear", make_continuous_workload(4, 240), options, 2e-9);
        benchmark("Continuous nonlinear", make_continuous_workload(16, 144), options, 2e-9);
        benchmark("Continuous nonlinear", make_continuous_workload(32, 96), options, 2e-9);
    } else {
        throw std::invalid_argument("Expected no arguments or --continuous");
    }
}

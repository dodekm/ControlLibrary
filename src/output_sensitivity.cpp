#include <control_library/output_sensitivity.hpp>

#include "ode_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

struct Sample {
    Vector state;
    Matrix sensitivity;
};

template <typename Model>
void validate(const Model& model, const SampledExperiment& experiment, const Vector& parameters,
              const ExperimentOptions& options) {
    model.validate();
    require(!experiment.times.empty() && experiment.initial_state.size() == model.state_dimension &&
                experiment.initial_state.allFinite() &&
                parameters.size() == model.parameter_dimension && parameters.allFinite(),
            "Invalid experiment dimensions or initial state");
    require(experiment.inputs.rows() == model.input_dimension &&
                experiment.inputs.cols() == static_cast<Eigen::Index>(experiment.times.size()) &&
                experiment.inputs.allFinite(),
            "The experiment requires one input column per timestamp");
    require(experiment.initial_parameter_jacobian.size() == 0 ||
                (experiment.initial_parameter_jacobian.rows() == model.state_dimension &&
                 experiment.initial_parameter_jacobian.cols() == model.parameter_dimension &&
                 experiment.initial_parameter_jacobian.allFinite()),
            "Invalid initial parameter Jacobian");
    require(options.integration.requested_times.empty() && options.integration.events.empty(),
            "The experiment schedule defines sampling and has prescribed input changes only");
    require(std::isfinite(experiment.times.front()), "Sample times must be finite");
    for (std::size_t k = 1; k < experiment.times.size(); ++k) {
        require(std::isfinite(experiment.times[k]) && experiment.times[k] > experiment.times[k - 1],
                "Sample times must be finite and strictly increasing");
    }
}

template <typename Model, typename Advance>
SampledOutputResult run(const Model& model, const SampledExperiment& experiment,
                        const Vector& parameters, const ExperimentOptions& options,
                        Advance advance) {
    const auto n = model.state_dimension;
    const auto p = model.output_dimension;
    const auto q = model.parameter_dimension;
    const auto count = static_cast<Eigen::Index>(experiment.times.size());
    require(p == 0 || count <= std::numeric_limits<Eigen::Index>::max() / p,
            "Too many experiment output channels to stack");
    const bool sensitivity = options.compute_sensitivities && q > 0;
    Sample sample{experiment.initial_state, {}};
    if (sensitivity) {
        sample.sensitivity = experiment.initial_parameter_jacobian.size()
                                 ? experiment.initial_parameter_jacobian
                                 : Matrix::Zero(n, q);
    }
    SampledOutputResult result;
    result.states.resize(n, count);
    result.outputs.resize(p, count);
    result.output_parameter_jacobian.resize(options.compute_sensitivities ? count * p : 0,
                                            options.compute_sensitivities ? q : 0);
    for (Eigen::Index k = 0; k < count; ++k) {
        const Vector input = experiment.inputs.col(k);
        const double time = experiment.times[k];
        if (k > 0 && !advance(sample, result, input, experiment.times[k - 1], time, sensitivity)) {
            break;
        }
        if (p > 0) {
            if (sensitivity) {
                const auto measurement = evaluate_model_jacobian(
                    model.output, {time, sample.state, input, parameters}, options.differentiation);
                require(measurement.value.size() == p, "Experiment output dimension changed");
                result.outputs.col(k) = measurement.value;
                auto output_sensitivity = result.output_parameter_jacobian.middleRows(k * p, p);
                output_sensitivity.noalias() = measurement.jacobian.state * sample.sensitivity;
                output_sensitivity += measurement.jacobian.parameters;
                if (!result.output_parameter_jacobian.middleRows(k * p, p).allFinite()) {
                    result.status = NumericalStatus::numerical_failure;
                    result.message = "Nonfinite experiment output sensitivity";
                    break;
                }
            } else {
                const Vector measurement =
                    model.output.value(time, sample.state, input, parameters);
                require(measurement.size() == p, "Experiment output dimension changed");
                if (!measurement.allFinite()) {
                    result.status = NumericalStatus::numerical_failure;
                    result.message = "Nonfinite experiment output";
                    break;
                }
                result.outputs.col(k) = measurement;
            }
        }
        result.states.col(k) = sample.state;
        ++result.completed_samples;
    }
    if (result.completed_samples != count) {
        result.states.conservativeResize(Eigen::NoChange, result.completed_samples);
        result.outputs.conservativeResize(Eigen::NoChange, result.completed_samples);
        if (options.compute_sensitivities) {
            result.output_parameter_jacobian.conservativeResize(result.completed_samples * p,
                                                                Eigen::NoChange);
        }
    }
    return result;
}

} // namespace

SampledOutputResult evaluate_sampled_outputs(const TimedContinuousSystem& model,
                                             const SampledExperiment& experiment,
                                             const Vector& parameters,
                                             const ExperimentOptions& options) {
    validate(model, experiment, parameters, options);
    const auto n = model.state_dimension;
    const auto q = model.parameter_dimension;
    require(q < std::numeric_limits<Eigen::Index>::max() &&
                n <= std::numeric_limits<Eigen::Index>::max() / (1 + q),
            "Experiment sensitivity system is too large");
    Vector augmented_initial;
    TimedOperatingPoint point;
    const auto advance = [&](Sample& sample, SampledOutputResult& result, const Vector& input,
                             double start, double stop, bool differentiate) {
        if (differentiate) {
            if (augmented_initial.size() == 0) {
                augmented_initial.resize(n + n * q);
                point.parameters = parameters;
            }
            point.input = input;
            augmented_initial.head(n) = sample.state;
            Eigen::Map<Matrix>(augmented_initial.data() + n, n, q) = sample.sensitivity;
        }
        const TimedRhs rhs = [&](double t, const Vector& stacked) -> Vector {
            if (!differentiate) {
                return model.dynamics.value(t, stacked, input, parameters);
            }
            point.time = t;
            point.state = stacked.head(n);
            const auto evaluation = evaluate_model_jacobian(
                model.dynamics, point, options.differentiation);
            require(evaluation.value.size() == n, "Experiment dynamics dimension changed");
            Vector derivative(stacked.size());
            derivative.head(n) = evaluation.value;
            const Eigen::Map<const Matrix> current(stacked.data() + n, n, q);
            Eigen::Map<Matrix> sensitivity_derivative(derivative.data() + n, n, q);
            sensitivity_derivative.noalias() = evaluation.jacobian.state * current;
            sensitivity_derivative += evaluation.jacobian.parameters;
            return derivative;
        };
        const Vector& initial = differentiate ? augmented_initial : sample.state;
        const auto integrated = detail::integrate_dormand_prince_endpoint(
            rhs, initial, start, stop, options.integration);
        result.accepted_steps += integrated.accepted_steps;
        result.rejected_steps += integrated.rejected_steps;
        if (!integrated.complete()) {
            result.status = integrated.status;
            result.message = integrated.message;
            return false;
        }
        sample.state = integrated.state.head(n);
        if (differentiate) {
            sample.sensitivity = Eigen::Map<const Matrix>(integrated.state.data() + n, n, q);
        }
        return true;
    };
    return run(model, experiment, parameters, options, advance);
}

SampledOutputResult evaluate_sampled_outputs(const TimedDiscreteSystem& model,
                                             const SampledExperiment& experiment,
                                             const Vector& parameters,
                                             const ExperimentOptions& options) {
    validate(model, experiment, parameters, options);
    const Eigen::Index n = model.state_dimension;
    const Eigen::Index q = model.parameter_dimension;
    const double initial_time = experiment.times.front();
    for (std::size_t k = 1; k < experiment.times.size(); ++k) {
        const double expected = initial_time + k * model.sample_time;
        const double time = experiment.times[k];
        const double slack =
            std::min(0.125 * model.sample_time, 4 * std::numeric_limits<double>::epsilon() *
                                                    std::max(std::abs(expected), std::abs(time)));
        require(std::isfinite(expected) && std::abs(time - expected) <= slack,
                "Discrete experiment timestamps do not follow the model sample period");
    }
    Matrix propagated_sensitivity;
    if (options.compute_sensitivities && q > 0) {
        propagated_sensitivity.resize(n, q);
    }
    const auto advance = [&](Sample& sample, SampledOutputResult& result, const Vector& input,
                             double start, double, bool differentiate) {
        if (differentiate) {
            auto next =
                evaluate_model_jacobian(model.transition, {start, sample.state, input, parameters},
                                        options.differentiation);
            require(next.value.size() == model.state_dimension,
                    "Experiment transition dimension changed");
            propagated_sensitivity.noalias() = next.jacobian.state * sample.sensitivity;
            propagated_sensitivity += next.jacobian.parameters;
            sample.sensitivity.swap(propagated_sensitivity);
            sample.state = std::move(next.value);
        } else {
            sample.state = model.transition.value(start, sample.state, input, parameters);
        }
        require(sample.state.size() == model.state_dimension,
                "Experiment transition dimension changed");
        if (!sample.state.allFinite() || !sample.sensitivity.allFinite()) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Nonfinite discrete experiment propagation";
            return false;
        }
        return true;
    };
    return run(model, experiment, parameters, options, advance);
}

} // namespace control_library

#include <control_library/output_sensitivity.hpp>

#include "differentiable_models_internal.hpp"
#include "ode_internal.hpp"
#include "quadratic_cost_accumulator.hpp"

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

// A nonzero binary64 product cannot underflow to a subnormal value if both
// factors have magnitude at least sqrt(min_normal). Structural zeros do not
// need an exact-product fallback.
bool has_tiny_factor(const Eigen::Ref<const Matrix>& matrix) {
    return ((matrix.array().abs() < 0x1p-511) && (matrix.array() != 0.0)).any();
}

bool recover_sensitivity_range(Eigen::Ref<Matrix> result,
                               const Eigen::Ref<const Matrix>& state_jacobian,
                               const Eigen::Ref<const Matrix>& sensitivity,
                               const Eigen::Ref<const Matrix>& parameter_jacobian,
                               bool recover_subnormal) {
    constexpr double normal_min = std::numeric_limits<double>::min();
    const auto one = detail::QuadraticCostAccumulator::split(1.0);
    for (Eigen::Index col = 0; col < result.cols(); ++col) {
        for (Eigen::Index row = 0; row < result.rows(); ++row) {
            if (std::isfinite(result(row, col)) &&
                (!recover_subnormal || std::abs(result(row, col)) >= normal_min)) {
                continue;
            }
            // Sum the products and affine partial derivative exactly before
            // rounding once. Individually overflowing or underflowing terms
            // may cancel or combine into a representable final sensitivity.
            detail::QuadraticCostAccumulator sum;
            for (Eigen::Index k = 0; k < sensitivity.rows(); ++k) {
                const double a = state_jacobian(row, k);
                const double b = sensitivity(k, col);
                if (a != 0.0 && b != 0.0) {
                    sum.add(detail::QuadraticCostAccumulator::split(a),
                            detail::QuadraticCostAccumulator::split(b), 1.0, false);
                }
            }
            if (parameter_jacobian(row, col) != 0.0) {
                sum.add(detail::QuadraticCostAccumulator::split(parameter_jacobian(row, col)),
                        one, 1.0, false);
            }
            result(row, col) = sum.finish();
        }
    }
    return result.allFinite();
}

template <typename Destination, typename Left, typename Right, typename Affine>
bool sensitivity_product(Destination& result, const Left& state_jacobian,
                         const Right& sensitivity, const Affine& parameter_jacobian) {
    // Keep the existing Eigen kernels and storage for the ordinary regime.
    result.noalias() = state_jacobian * sensitivity;
    result += parameter_jacobian;
    constexpr double normal_min = std::numeric_limits<double>::min();
    constexpr double finite_max = std::numeric_limits<double>::max();
    bool finite = true;
    bool has_small = false;
    // Fuse the finiteness and small-entry tests in one column-major pass.
    // The comparisons also reject NaN (unordered) and infinity.
    for (Eigen::Index col = 0; col < result.cols(); ++col) {
        for (Eigen::Index row = 0; row < result.rows(); ++row) {
            const double magnitude = std::abs(result(row, col));
            finite &= magnitude <= finite_max;
            has_small |= magnitude < normal_min;
        }
    }
    const bool recover_subnormal = has_small &&
                                  (has_tiny_factor(state_jacobian) || has_tiny_factor(sensitivity));
    if (finite && !recover_subnormal)
        return true;
    return recover_sensitivity_range(result, state_jacobian, sensitivity, parameter_jacobian,
                                     recover_subnormal);
}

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
                        Advance advance, bool propagate_state_sensitivity = true) {
    const auto n = model.state_dimension;
    const auto p = model.output_dimension;
    const auto q = model.parameter_dimension;
    const auto count = static_cast<Eigen::Index>(experiment.times.size());
    require(p == 0 || count <= std::numeric_limits<Eigen::Index>::max() / p,
            "Too many experiment output channels to stack");
    const bool sensitivity = options.compute_sensitivities && q > 0 && propagate_state_sensitivity;
    const bool fixed_initial_numeric_output = sensitivity &&
        experiment.initial_parameter_jacobian.size() == 0 && !model.output.jacobian && !model.output.joint;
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
            if (k == 0 && fixed_initial_numeric_output) {
                // With no initial-state parameterization supplied, x(0) is
                // prescribed by the experiment. Its initial measurement has
                // derivative h_p alone; numerical x probes cannot contribute
                // and may be outside the fixed state's domain. This is not a
                // shortcut for an arbitrary later zero sensitivity.
                const auto measurement = detail::evaluate_numeric_model_parameter_jacobian(
                    model.output, {time, sample.state, input, parameters}, options.differentiation);
                require(measurement.value.size() == p, "Experiment output dimension changed");
                result.outputs.col(k) = measurement.value;
                result.output_parameter_jacobian.middleRows(k * p, p) = measurement.parameter_jacobian;
            } else if (sensitivity) {
                const auto measurement = detail::evaluate_model_state_parameter_jacobian(
                    model.output, {time, sample.state, input, parameters}, options.differentiation);
                require(measurement.value.size() == p, "Experiment output dimension changed");
                result.outputs.col(k) = measurement.value;
                auto output_sensitivity = result.output_parameter_jacobian.middleRows(k * p, p);
                if (!sensitivity_product(output_sensitivity, measurement.state_jacobian,
                                         sample.sensitivity, measurement.parameter_jacobian)) {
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
    // No output rows means no requested state-sensitivity contribution.
    // For value-only dynamics integrate just the actual states, with the
    // existing state-only adaptive error norm (as when output sensitivities
    // are disabled). Supplied derivatives retain their existing contract.
    const bool omit_numeric_state_sensitivity = options.compute_sensitivities && q > 0 &&
        model.output_dimension == 0 && !model.dynamics.jacobian && !model.dynamics.joint;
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
                if (!omit_numeric_state_sensitivity)
                    return model.dynamics.value(t, stacked, input, parameters);
                // Preserve declared option and true nominal value validation
                // inside each RHS attempt. No unrequested probes or variational
                // error norm are constructed for the empty output Jacobian.
                detail::validate_numeric_model_difference_options(
                    n + model.input_dimension + q, options.differentiation);
                Vector value = model.dynamics.value(t, stacked, input, parameters);
                if (!value.allFinite()) {
                    throw NonfiniteEvaluation("Nonfinite function value at the differentiation point");
                }
                require(value.size() == n, "Experiment dynamics dimension changed");
                return value;
            }
            point.time = t;
            point.state = stacked.head(n);
            const auto evaluation = detail::evaluate_model_state_parameter_jacobian(
                model.dynamics, point, options.differentiation);
            require(evaluation.value.size() == n, "Experiment dynamics dimension changed");
            Vector derivative(stacked.size());
            derivative.head(n) = evaluation.value;
            const Eigen::Map<const Matrix> current(stacked.data() + n, n, q);
            Eigen::Map<Matrix> sensitivity_derivative(derivative.data() + n, n, q);
            (void)sensitivity_product(sensitivity_derivative, evaluation.state_jacobian,
                                      current, evaluation.parameter_jacobian);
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
    return run(model, experiment, parameters, options, advance, !omit_numeric_state_sensitivity);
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
        const double time = experiment.times[k];
        const auto on_grid = [&](double expected) {
            if (!std::isfinite(expected))
                return false;
            const double slack =
                std::min(0.125 * model.sample_time, 4 * std::numeric_limits<double>::epsilon() *
                                                        std::max(std::abs(expected), std::abs(time)));
            return std::abs(time - expected) <= slack;
        };
        // Preserve schedules generated by the usual rounded multiply/add.
        // If that expression does not match, also check the correctly
        // rounded affine grid: its elapsed-time product can overflow before
        // a finite signed addition, or lose a small time by cancellation.
        // Materialize the legacy elapsed product before adding the start.
        // Otherwise compiler contraction can make both checks use the
        // fused clock and reject a valid separately rounded schedule.
        volatile double elapsed = static_cast<double>(k) * model.sample_time;
        const double expected = initial_time + elapsed;
        if (!on_grid(expected))
            require(on_grid(std::fma(static_cast<double>(k), model.sample_time, initial_time)),
                    "Discrete experiment timestamps do not follow the model sample period");
    }
    // Only output derivatives are returned. In a discrete experiment with
    // no output channels, a value-only transition cannot contribute to any
    // requested derivative. Preserve supplied Jacobian/joint validation and
    // ordinary trajectories with actual output sensitivities.
    const bool omit_numeric_state_sensitivity = options.compute_sensitivities && q > 0 &&
        model.output_dimension == 0 && !model.transition.jacobian && !model.transition.joint;
    const bool fixed_initial_numeric_transition = options.compute_sensitivities && q > 0 &&
        experiment.initial_parameter_jacobian.size() == 0 && !model.transition.jacobian && !model.transition.joint;
    Matrix propagated_sensitivity;
    if (options.compute_sensitivities && q > 0 && !omit_numeric_state_sensitivity) {
        propagated_sensitivity.resize(n, q);
    }
    const auto advance = [&](Sample& sample, SampledOutputResult& result, const Vector& input,
                             double start, double, bool differentiate) {
        bool finite_sensitivity = true;
        if (differentiate && fixed_initial_numeric_transition && start == initial_time) {
            // Only the first discrete transition sees the independently
            // prescribed initial state. Its total parameter derivative is
            // g_p alone, with the input of this actual interval held fixed.
            // A later zero sensitivity cannot justify this shortcut.
            auto next = detail::evaluate_numeric_model_parameter_jacobian(
                model.transition, {start, sample.state, input, parameters}, options.differentiation);
            require(next.value.size() == model.state_dimension,
                    "Experiment transition dimension changed");
            sample.sensitivity = std::move(next.parameter_jacobian);
            sample.state = std::move(next.value);
        } else if (differentiate) {
            auto next =
                detail::evaluate_model_state_parameter_jacobian(model.transition, {start, sample.state, input, parameters},
                                        options.differentiation);
            require(next.value.size() == model.state_dimension,
                    "Experiment transition dimension changed");
            finite_sensitivity = sensitivity_product(propagated_sensitivity, next.state_jacobian,
                                                     sample.sensitivity, next.parameter_jacobian);
            sample.sensitivity.swap(propagated_sensitivity);
            sample.state = std::move(next.value);
        } else {
            if (omit_numeric_state_sensitivity) {
                // Check the same declared settings before the nominal callback.
                // No unused probe endpoints are constructed.
                detail::validate_numeric_model_difference_options(
                    n + model.input_dimension + q, options.differentiation);
            }
            sample.state = model.transition.value(start, sample.state, input, parameters);
            if (omit_numeric_state_sensitivity && !sample.state.allFinite()) {
                // Preserve the numerical derivative route's nominal-value
                // failure rather than silently accepting a bad transition.
                throw NonfiniteEvaluation("Nonfinite function value at the differentiation point");
            }
        }
        require(sample.state.size() == model.state_dimension,
                "Experiment transition dimension changed");
        if (!sample.state.allFinite() || !finite_sensitivity) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Nonfinite discrete experiment propagation";
            return false;
        }
        return true;
    };
    return run(model, experiment, parameters, options, advance, !omit_numeric_state_sensitivity);
}

} // namespace control_library

#include <control_library/differentiable_models.hpp>

#include "differentiable_models_internal.hpp"
#include "finite_difference_internal.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void validate_model(Eigen::Index n, Eigen::Index m, Eigen::Index p, Eigen::Index y,
                    const DifferentiableModelMap& dynamics, const DifferentiableModelMap& output) {
    if (n <= 0 || m < 0 || p < 0 || y < 0 || !dynamics.value || (y && !output.value)) {
        throw std::invalid_argument("Invalid timed model dimensions or callback");
    }
}

void validate_point(const TimedOperatingPoint& point) {
    if (!std::isfinite(point.time) || !point.state.allFinite() || !point.input.allFinite() ||
        !point.parameters.allFinite()) {
        throw std::invalid_argument("Operating point must be finite");
    }
}

void validate_point_shape(const TimedOperatingPoint& point, Eigen::Index n, Eigen::Index m,
                          Eigen::Index p) {
    if (point.state.size() != n || point.input.size() != m || point.parameters.size() != p) {
        throw std::invalid_argument("Operating point dimensions do not match model");
    }
}

bool valid_block(const Matrix& block, Eigen::Index rows, Eigen::Index columns) {
    return block.rows() == rows && block.cols() == columns;
}

void validate_jacobian_shapes(const ModelJacobian& derivative, const TimedOperatingPoint& point,
                              Eigen::Index rows) {
    if (!valid_block(derivative.state, rows, point.state.size()) ||
        !valid_block(derivative.input, rows, point.input.size()) ||
        !valid_block(derivative.parameters, rows, point.parameters.size())) {
        throw std::invalid_argument("Invalid model Jacobian block shapes");
    }
}

void validate_jacobian(const ModelJacobian& derivative, const TimedOperatingPoint& point,
                       Eigen::Index rows) {
    validate_jacobian_shapes(derivative, point, rows);
    if (!derivative.state.allFinite() || !derivative.input.allFinite() ||
        !derivative.parameters.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or Jacobian");
    }
}

// State-only and state/parameter algorithms condition on the prescribed
// coordinates. A full supplied derivative must still have the declared
// shapes, but a singular partial derivative in a held direction is not
// part of the mathematical derivative being used. Keep the public full
// evaluation strict and do not rescue nonfinite requested partials.
ModelEvaluation supplied_requested_jacobian(const DifferentiableModelMap& function,
                                             const TimedOperatingPoint& point,
                                             bool include_parameters) {
    validate_point(point);
    if (!function.value) {
        throw std::invalid_argument("A model map requires a value callback");
    }
    const double t = point.time;
    const auto& x = point.state;
    const auto& u = point.input;
    const auto& p = point.parameters;
    ModelEvaluation result = function.jacobian
        ? ModelEvaluation{function.value(t, x, u, p), function.jacobian(t, x, u, p)}
        : function.joint(t, x, u, p);
    validate_jacobian_shapes(result.jacobian, point, result.value.size());
    if (!result.value.allFinite() || !result.jacobian.state.allFinite() ||
        (include_parameters && !result.jacobian.parameters.allFinite())) {
        throw NonfiniteEvaluation("Nonfinite function value or requested model Jacobian");
    }
    return result;
}

enum class DifferenceBlocks { all, state, state_and_parameters, state_and_input, parameters_only, input_only };

ModelEvaluation finite_difference_model_jacobian(const DifferentiableModelMap& function,
                                                 const TimedOperatingPoint& point,
                                                 const DifferentiationOptions& options,
                                                 const Vector* known_value = nullptr,
                                                 DifferenceBlocks blocks = DifferenceBlocks::all) {
    const Eigen::Index n = point.state.size();
    const bool vary_state = blocks != DifferenceBlocks::parameters_only &&
                            blocks != DifferenceBlocks::input_only;
    const bool vary_input = blocks == DifferenceBlocks::all ||
                            blocks == DifferenceBlocks::state_and_input ||
                            blocks == DifferenceBlocks::input_only;
    const bool vary_parameters = blocks == DifferenceBlocks::all ||
                                blocks == DifferenceBlocks::state_and_parameters ||
                                blocks == DifferenceBlocks::parameters_only;
    const Eigen::Index m = vary_input ? point.input.size() : 0;
    const Eigen::Index p = vary_parameters ? point.parameters.size() : 0;
    // Even when a block is held fixed, physical scales keep their public [x, u, p] order.
    const Eigen::Index parameter_offset = n + point.input.size();
    const Eigen::Index total = parameter_offset + point.parameters.size();
    detail::validate_numeric_model_difference_options(total, options);

    Vector state = point.state;
    Vector input = vary_input ? point.input : Vector();
    Vector parameters = vary_parameters ? point.parameters : Vector();
    const Vector& input_argument = vary_input ? input : point.input;
    const Vector& parameter_argument = vary_parameters ? parameters : point.parameters;
    Vector value;
    if (!known_value)
        value = function.value(point.time, state, input_argument, parameter_argument);
    const Vector& checked = known_value ? *known_value : value;
    if (!checked.allFinite())
        throw NonfiniteEvaluation("Nonfinite function value at the differentiation point");
    const Eigen::Index rows = checked.size();
    ModelEvaluation result{std::move(value),
                           {Matrix(rows, vary_state ? n : 0), Matrix(rows, m), Matrix(rows, p)}};
    const Vector& nominal_value = known_value ? *known_value : result.value;

    auto differentiate_block = [&](Vector& argument, Eigen::Index first_coordinate,
                                   Matrix& jacobian) {
        for (Eigen::Index j = 0; j < argument.size(); ++j) {
            const Eigen::Index coordinate = first_coordinate + j;
            const double scale = options.scales.size()
                                     ? options.scales(coordinate)
                                     : std::max(1.0, std::abs(argument(j)));
            const double nominal = argument(j);
            const auto interval =
                detail::central_difference_interval(nominal, options.relative_step * scale);
            argument(j) = interval.lower;
            const Vector left = function.value(point.time, state, input_argument, parameter_argument);
            argument(j) = interval.upper;
            const Vector right = function.value(point.time, state, input_argument, parameter_argument);
            argument(j) = nominal;
            if (left.size() != rows || right.size() != rows) {
                throw std::invalid_argument("Finite differences require values of constant dimension");
            }
            if (!left.allFinite() || !right.allFinite()) {
                throw NonfiniteEvaluation("Finite differences encountered nonfinite values");
            }
            detail::difference_column_at_center(jacobian.col(j), right, left,
                                                nominal_value, nominal, interval);
        }
    };

    if (vary_state)
        differentiate_block(state, 0, result.jacobian.state);
    differentiate_block(input, n, result.jacobian.input);
    differentiate_block(parameters, parameter_offset, result.jacobian.parameters);
    return result;
}

ModelEvaluation output_jacobian(const DifferentiableModelMap& map, Eigen::Index rows,
                                const TimedOperatingPoint& point,
                                const DifferentiationOptions& options) {
    if (!rows && !map.value) {
        return {Vector{},
                {Matrix(0, point.state.size()), Matrix(0, point.input.size()),
                 Matrix(0, point.parameters.size())}};
    }
    auto evaluation = evaluate_model_jacobian(map, point, options);
    if (evaluation.value.size() != rows) {
        throw std::invalid_argument("Output map does not match model output dimension");
    }
    return evaluation;
}

} // namespace

void TimedContinuousSystem::validate() const {
    validate_model(state_dimension, input_dimension, parameter_dimension, output_dimension,
                   dynamics, output);
}

void TimedDiscreteSystem::validate() const {
    validate_model(state_dimension, input_dimension, parameter_dimension, output_dimension,
                   transition, output);
    if (!std::isfinite(sample_time) || sample_time <= 0) {
        throw std::invalid_argument("Timed discrete sample time must be finite and positive");
    }
}

ModelEvaluation evaluate_model_jacobian(const DifferentiableModelMap& function,
                                        const TimedOperatingPoint& point,
                                        const DifferentiationOptions& options) {
    validate_point(point);
    if (!function.value) {
        throw std::invalid_argument("A model map requires a value callback");
    }
    const double t = point.time;
    const auto& x = point.state;
    const auto& u = point.input;
    const auto& p = point.parameters;
    ModelEvaluation result;
    if (function.jacobian) {
        result = {function.value(t, x, u, p), function.jacobian(t, x, u, p)};
    } else if (function.joint) {
        result = function.joint(t, x, u, p);
    } else {
        result = finite_difference_model_jacobian(function, point, options);
    }
    validate_jacobian(result.jacobian, point, result.value.size());
    if (!result.value.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite model value or Jacobian");
    }
    return result;
}

detail::StateInputJacobian detail::state_input_jacobian_at_known_value(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point,
    const Eigen::Ref<const Vector>& value) {
    validate_point(point);
    const Eigen::Index rows = value.size();
    if (function.jacobian || function.joint) {
        ModelJacobian jacobian;
        if (function.jacobian) {
            // The value was already obtained by the nominal rollout.
            jacobian = function.jacobian(point.time, point.state, point.input, point.parameters);
        } else {
            auto evaluation = function.joint(point.time, point.state, point.input, point.parameters);
            if (evaluation.value.size() != rows)
                throw std::invalid_argument("Joint model value has unexpected dimension");
            if (!evaluation.value.allFinite())
                throw NonfiniteEvaluation("Nonfinite model value or Jacobian");
            jacobian = std::move(evaluation.jacobian);
        }
        // Parameters are fixed in the trajectory optimization. Their
        // declared block shape remains mandatory, while only the requested
        // state and input partial derivatives must be finite.
        validate_jacobian_shapes(jacobian, point, rows);
        if (!jacobian.state.allFinite() || !jacobian.input.allFinite())
            throw NonfiniteEvaluation("Nonfinite requested model Jacobian");
        return {std::move(jacobian.state), std::move(jacobian.input)};
    }
    // Reuse the cached transition for nonuniform probes and hold the model's
    // parameters fixed, avoiding 2*q irrelevant evaluations per transition.
    const Vector nominal_value = value;
    auto evaluation = finite_difference_model_jacobian(function, point, {}, &nominal_value,
                                                       DifferenceBlocks::state_and_input);
    if (!evaluation.jacobian.state.allFinite() || !evaluation.jacobian.input.allFinite())
        throw NonfiniteEvaluation("Nonfinite function value or requested model Jacobian");
    return {std::move(evaluation.jacobian.state), std::move(evaluation.jacobian.input)};
}

detail::StateJacobianEvaluation detail::evaluate_model_state_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point) {
    if (function.jacobian || function.joint) {
        auto evaluation = supplied_requested_jacobian(function, point, false);
        return {std::move(evaluation.value), std::move(evaluation.jacobian.state)};
    }
    validate_point(point);
    if (!function.value) {
        throw std::invalid_argument("A model map requires a value callback");
    }
    auto evaluation = finite_difference_model_jacobian(
        function, point, {}, nullptr, DifferenceBlocks::state);
    if (!evaluation.jacobian.state.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or Jacobian");
    }
    return {std::move(evaluation.value), std::move(evaluation.jacobian.state)};
}

Matrix detail::evaluate_numeric_model_state_jacobian_at_known_value(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point, const Vector& value) {
    validate_point(point);
    if (!function.value || function.jacobian || function.joint) {
        throw std::invalid_argument("Known-value numerical state derivative requires a value-only map");
    }
    auto evaluation = finite_difference_model_jacobian(function, point, {}, &value,
                                                        DifferenceBlocks::state);
    if (!evaluation.jacobian.state.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or state Jacobian");
    }
    return std::move(evaluation.jacobian.state);
}

ModelJacobian detail::evaluate_numeric_model_jacobian_at_known_value(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point, const Vector& value,
    bool include_parameters) {
    validate_point(point);
    if (!function.value || function.jacobian || function.joint) {
        throw std::invalid_argument("Known-value numerical derivative requires a value-only map");
    }
    auto evaluation = finite_difference_model_jacobian(function, point, {}, &value,
        include_parameters ? DifferenceBlocks::all : DifferenceBlocks::state_and_input);
    if (!evaluation.jacobian.state.allFinite() || !evaluation.jacobian.input.allFinite() ||
        (include_parameters && !evaluation.jacobian.parameters.allFinite())) {
        throw NonfiniteEvaluation("Nonfinite function value or requested model Jacobian");
    }
    return std::move(evaluation.jacobian);
}

detail::StateParameterEvaluation detail::evaluate_model_state_parameter_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point,
    const DifferentiationOptions& options) {
    ModelEvaluation result;
    if (function.jacobian || function.joint) {
        result = supplied_requested_jacobian(function, point, true);
    } else {
        validate_point(point);
        if (!function.value) {
            throw std::invalid_argument("A model map requires a value callback");
        }
        result = finite_difference_model_jacobian(function, point, options, nullptr,
                                                  DifferenceBlocks::state_and_parameters);
        if (!result.jacobian.state.allFinite() || !result.jacobian.parameters.allFinite()) {
            throw NonfiniteEvaluation("Nonfinite function value or Jacobian");
        }
    }
    return {std::move(result.value), std::move(result.jacobian.state),
            std::move(result.jacobian.parameters)};
}

detail::ParameterEvaluation detail::evaluate_numeric_model_parameter_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point,
    const DifferentiationOptions& options) {
    validate_point(point);
    if (!function.value || function.jacobian || function.joint) {
        throw std::invalid_argument("Fixed-state numerical parameter derivative requires a value-only map");
    }
    auto result = finite_difference_model_jacobian(function, point, options, nullptr,
                                                   DifferenceBlocks::parameters_only);
    if (!result.jacobian.parameters.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or parameter Jacobian");
    }
    return {std::move(result.value), std::move(result.jacobian.parameters)};
}

ModelEvaluation detail::evaluate_numeric_model_state_input_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point) {
    validate_point(point);
    if (!function.value || function.jacobian || function.joint) {
        throw std::invalid_argument("Fixed-parameter numerical derivative requires a value-only map");
    }
    auto evaluation = finite_difference_model_jacobian(function, point, {}, nullptr,
                                                        DifferenceBlocks::state_and_input);
    if (!evaluation.jacobian.state.allFinite() || !evaluation.jacobian.input.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or requested model Jacobian");
    }
    return evaluation;
}

ModelEvaluation detail::evaluate_numeric_model_input_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point) {
    validate_point(point);
    if (!function.value || function.jacobian || function.joint) {
        throw std::invalid_argument("Fixed-state numerical input derivative requires a value-only map");
    }
    auto evaluation = finite_difference_model_jacobian(function, point, {}, nullptr,
                                                        DifferenceBlocks::input_only);
    if (!evaluation.jacobian.input.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or input Jacobian");
    }
    return evaluation;
}

TimedContinuousLinearization linearize(const TimedContinuousSystem& model,
                                       const TimedOperatingPoint& point,
                                       const DifferentiationOptions& options) {
    model.validate();
    validate_point_shape(point, model.state_dimension, model.input_dimension,
                         model.parameter_dimension);
    auto dynamics = evaluate_model_jacobian(model.dynamics, point, options);
    if (dynamics.value.size() != model.state_dimension) {
        throw std::invalid_argument("Dynamics map does not match model state dimension");
    }
    auto output = output_jacobian(model.output, model.output_dimension, point, options);
    return {{std::move(dynamics.jacobian.state), std::move(dynamics.jacobian.input),
             std::move(output.jacobian.state), std::move(output.jacobian.input)},
            std::move(dynamics.jacobian.parameters),
            std::move(output.jacobian.parameters),
            std::move(dynamics.value),
            std::move(output.value)};
}

TimedDiscreteLinearization linearize(const TimedDiscreteSystem& model,
                                     const TimedOperatingPoint& point,
                                     const DifferentiationOptions& options) {
    model.validate();
    validate_point_shape(point, model.state_dimension, model.input_dimension,
                         model.parameter_dimension);
    auto transition = evaluate_model_jacobian(model.transition, point, options);
    if (transition.value.size() != model.state_dimension) {
        throw std::invalid_argument("Transition map does not match model state dimension");
    }
    auto output = output_jacobian(model.output, model.output_dimension, point, options);
    return {{std::move(transition.jacobian.state), std::move(transition.jacobian.input),
             std::move(output.jacobian.state), std::move(output.jacobian.input), model.sample_time},
            std::move(transition.jacobian.parameters),
            std::move(output.jacobian.parameters),
            std::move(transition.value),
            std::move(output.value)};
}

} // namespace control_library

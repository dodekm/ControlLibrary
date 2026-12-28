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

void validate_jacobian(const ModelJacobian& derivative, const TimedOperatingPoint& point,
                       Eigen::Index rows) {
    if (!valid_block(derivative.state, rows, point.state.size()) ||
        !valid_block(derivative.input, rows, point.input.size()) ||
        !valid_block(derivative.parameters, rows, point.parameters.size())) {
        throw std::invalid_argument("Invalid model Jacobian block shapes");
    }
    if (!derivative.state.allFinite() || !derivative.input.allFinite() ||
        !derivative.parameters.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or Jacobian");
    }
}

ModelEvaluation finite_difference_model_jacobian(const DifferentiableModelMap& function,
                                                 const TimedOperatingPoint& point,
                                                 const DifferentiationOptions& options,
                                                 Eigen::Index known_rows = -1,
                                                 bool state_only = false) {
    const Eigen::Index n = point.state.size();
    const Eigen::Index m = state_only ? 0 : point.input.size();
    const Eigen::Index p = state_only ? 0 : point.parameters.size();
    const Eigen::Index total = n + m + p;
    if (!std::isfinite(options.relative_step) || options.relative_step <= 0 ||
        (options.scales.size() &&
         (options.scales.size() != total || !options.scales.allFinite() ||
          (options.scales.array() <= 0).any()))) {
        throw std::invalid_argument("Invalid finite-difference argument or scaling");
    }

    Vector state = point.state;
    Vector input = state_only ? Vector() : point.input;
    Vector parameters = state_only ? Vector() : point.parameters;
    const Vector& input_argument = state_only ? point.input : input;
    const Vector& parameter_argument = state_only ? point.parameters : parameters;
    Vector value;
    Eigen::Index rows = known_rows;
    if (known_rows < 0) {
        value = function.value(point.time, state, input_argument, parameter_argument);
        if (!value.allFinite()) {
            throw NonfiniteEvaluation("Nonfinite function value at the differentiation point");
        }
        rows = value.size();
    }
    ModelEvaluation result{std::move(value), {Matrix(rows, n), Matrix(rows, m), Matrix(rows, p)}};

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
            detail::difference_column(jacobian.col(j), right, left, interval);
        }
    };

    differentiate_block(state, 0, result.jacobian.state);
    differentiate_block(input, n, result.jacobian.input);
    differentiate_block(parameters, n + m, result.jacobian.parameters);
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

ModelJacobian detail::jacobian_at_known_value(const DifferentiableModelMap& function,
                                            const TimedOperatingPoint& point, Eigen::Index rows) {
    validate_point(point);
    if (function.jacobian) {
        auto jacobian = function.jacobian(point.time, point.state, point.input, point.parameters);
        validate_jacobian(jacobian, point, rows);
        return jacobian;
    }
    if (function.joint) {
        auto evaluation = evaluate_model_jacobian(function, point);
        if (evaluation.value.size() != rows) {
            throw std::invalid_argument("Joint model value has unexpected dimension");
        }
        return std::move(evaluation.jacobian);
    }
    auto evaluation = finite_difference_model_jacobian(function, point, {}, rows);
    validate_jacobian(evaluation.jacobian, point, rows);
    return std::move(evaluation.jacobian);
}

detail::StateJacobianEvaluation detail::evaluate_model_state_jacobian(
    const DifferentiableModelMap& function, const TimedOperatingPoint& point) {
    if (function.jacobian || function.joint) {
        auto evaluation = evaluate_model_jacobian(function, point);
        return {std::move(evaluation.value), std::move(evaluation.jacobian.state)};
    }
    validate_point(point);
    if (!function.value) {
        throw std::invalid_argument("A model map requires a value callback");
    }
    auto evaluation = finite_difference_model_jacobian(function, point, {}, -1, true);
    if (!evaluation.jacobian.state.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or Jacobian");
    }
    return {std::move(evaluation.value), std::move(evaluation.jacobian.state)};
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

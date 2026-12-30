#include <control_library/differentiation.hpp>

#include "differentiation_internal.hpp"
#include "finite_difference_internal.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace control_library {
namespace {

void check_value_jacobian(const ValueJacobian& result, Eigen::Index n) {
    if (result.jacobian.rows() != result.value.size() || result.jacobian.cols() != n) {
        throw std::invalid_argument("Invalid function Jacobian shape");
    }
    if (!result.value.allFinite() || !result.jacobian.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or Jacobian");
    }
}

void validate_difference_arguments(const VectorMap& function, const Vector& point,
                                   const DifferentiationOptions& options) {
    if (!function || !point.allFinite() || !std::isfinite(options.relative_step) ||
        options.relative_step <= 0 ||
        (options.scales.size() &&
         (options.scales.size() != point.size() || !options.scales.allFinite() ||
          (options.scales.array() <= 0).any()))) {
        throw std::invalid_argument("Invalid finite-difference argument or scaling");
    }
}

Matrix central_columns(const VectorMap& function, const Vector& point, const Vector& value,
                       const DifferentiationOptions& options) {
    if (!value.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value at the differentiation point");
    }
    Matrix jacobian(value.size(), point.size());
    Vector probe = point;
    for (Eigen::Index j = 0; j < point.size(); ++j) {
        const double scale =
            options.scales.size() ? options.scales(j) : std::max(1.0, std::abs(point(j)));
        const auto interval =
            detail::central_difference_interval(point(j), options.relative_step * scale);
        probe(j) = interval.lower;
        const Vector left = function(probe);
        probe(j) = interval.upper;
        const Vector right = function(probe);
        probe(j) = point(j);
        if (left.size() != value.size() || right.size() != value.size()) {
            throw std::invalid_argument("Finite differences require values of constant dimension");
        }
        if (!left.allFinite() || !right.allFinite()) {
            throw NonfiniteEvaluation("Finite differences encountered nonfinite values");
        }
        detail::difference_column_at_center(jacobian.col(j), right, left, value,
                                            point(j), interval);
    }
    if (!jacobian.allFinite()) {
        throw NonfiniteEvaluation("Nonfinite function value or Jacobian");
    }
    return jacobian;
}

} // namespace

Matrix detail::central_jacobian_at_known_value(const VectorMap& function, const Vector& point,
                                               const Vector& value, const DifferentiationOptions& options) {
    validate_difference_arguments(function, point, options);
    return central_columns(function, point, value, options);
}

ValueJacobian evaluate_central_jacobian(const VectorMap& function, const Vector& point,
                                        const DifferentiationOptions& options) {
    validate_difference_arguments(function, point, options);
    Vector value = function(point);
    Matrix jacobian = central_columns(function, point, value, options);
    return {std::move(value), std::move(jacobian)};
}

ValueJacobian evaluate_jacobian(const DifferentiableVectorMap& function, const Vector& point,
                                const DifferentiationOptions& options) {
    if (!point.allFinite()) {
        throw std::invalid_argument("Differentiation point must be finite");
    }
    if (function.jacobian) {
        if (!function.value) {
            throw std::invalid_argument("An explicit Jacobian requires a value callback");
        }
        ValueJacobian result{function.value(point), function.jacobian(point)};
        check_value_jacobian(result, point.size());
        return result;
    }
    if (function.value_and_jacobian) {
        auto result = function.value_and_jacobian(point);
        check_value_jacobian(result, point.size());
        return result;
    }
    return evaluate_central_jacobian(function.value, point, options);
}

} // namespace control_library

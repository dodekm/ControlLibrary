#pragma once

/** @file
 *  @brief Analytic, automatic, and central-difference Jacobians for vector-valued maps.
 *  @ingroup cl_modeling
 */

#include <control_library/types.hpp>

#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unsupported/Eigen/AutoDiff>
#include <utility>

namespace control_library {

/// A callback produced a nonfinite value or derivative. Derives from std::invalid_argument.
class NonfiniteEvaluation : public std::invalid_argument {
  public:
    /// Construct with the explanatory message.
    using std::invalid_argument::invalid_argument;
};

/// Callback from input coordinates to an owning column vector.
using VectorMap = std::function<Vector(const Vector&)>;
/// Callback from input coordinates to their output Jacobian.
using JacobianMap = std::function<Matrix(const Vector&)>;

/// Value and first derivative evaluated at the same point.
struct ValueJacobian {
    /// Function value.
    Vector value;
    /// Matrix whose entry (i,j) differentiates output i with respect to input j.
    Matrix jacobian;
};

/// Perturbation settings for central finite differences.
struct DifferentiationOptions {
    /// Positive multiplier for each coordinate scale.
    double relative_step{6.055454452393343e-6};
    /// Positive coordinate scales. Empty selects `max(1, abs(x_i))` per coordinate.
    Vector scales;
};

/// Vector map with optional analytic or joint value and derivative callbacks.
struct DifferentiableVectorMap {
    /// Value callback used by the analytic and finite-difference paths.
    VectorMap value;
    /// Optional analytic Jacobian, used when supplied.
    JacobianMap jacobian;
    /// Optional joint evaluator, used when jacobian is empty.
    std::function<ValueJacobian(const Vector&)> value_and_jacobian;
};

/** @brief Estimate a Jacobian column by column using two-sided differences.
 *  @param function Vector map with constant output dimension near point.
 *  @param point Finite evaluation coordinates.
 *  @param options Relative perturbation and optional coordinate scales.
 *  @return Value at point and Jacobian estimate using the actual representable intervals.
 *  @throws NonfiniteEvaluation If a callback or the computed Jacobian is nonfinite.
 *  @throws std::invalid_argument If the map, scaling, probe endpoints, or output dimensions
 *          are invalid.
 */
ValueJacobian evaluate_central_jacobian(const VectorMap& function, const Vector& point,
                                        const DifferentiationOptions& options = {});
/** @brief Evaluate a provided Jacobian or fall back to scaled central differences.
 *  @param function Map with analytic or joint evaluator taking precedence over differencing.
 *  @param point Finite evaluation coordinates.
 *  @param options Finite-difference settings, used only by the fallback.
 *  @return Finite value and Jacobian with matching row counts.
 */
ValueJacobian evaluate_jacobian(const DifferentiableVectorMap& function, const Vector& point,
                                const DifferentiationOptions& options = {});

/// Forward-mode automatic differentiation scalar with dynamic derivative storage.
using ActiveScalar = Eigen::AutoDiffScalar<Vector>;
/// Owning column vector of forward-mode differentiation scalars.
using ActiveVector = Eigen::Matrix<ActiveScalar, Eigen::Dynamic, 1>;

namespace detail {

inline ActiveVector seed_automatic_vector(const Vector& point, Eigen::Index width,
                                          Eigen::Index first_column) {
    if (!point.allFinite()) {
        throw std::invalid_argument("Automatic differentiation point must be finite");
    }
    ActiveVector seeded(point.size());
    for (Eigen::Index j = 0; j < point.size(); ++j) {
        seeded(j) = ActiveScalar(point(j), Vector::Unit(width, first_column + j));
    }
    return seeded;
}

inline ValueJacobian collect_automatic_jacobian(const ActiveVector& output, Eigen::Index n) {
    ValueJacobian result{Vector(output.size()), Matrix::Zero(output.size(), n)};
    for (Eigen::Index i = 0; i < output.size(); ++i) {
        result.value(i) = output(i).value();
        const Vector& derivatives = output(i).derivatives();
        if (derivatives.size()) {
            if (derivatives.size() != n) {
                throw std::invalid_argument("Invalid automatic derivative width");
            }
            result.jacobian.row(i) = derivatives.transpose();
        }
    }
    if (!result.value.allFinite() || !result.jacobian.allFinite()) {
        throw NonfiniteEvaluation("Function returned a nonfinite value or derivative");
    }
    return result;
}

} // namespace detail

/** @brief Differentiate a vector map in one forward-mode evaluation.
 *  @tparam Function Callable accepting a const ActiveVector reference.
 *  @param function Map that preserves active scalars through its operations.
 *                  Return an owning vector when expressions refer to local temporaries.
 *  @param point Finite evaluation coordinates and derivative seed values.
 *  @return Function value and first derivatives. Constant outputs have zero derivatives.
 *  @throws NonfiniteEvaluation If the value or derivatives are nonfinite.
 */
template <typename Function>
ValueJacobian evaluate_automatic_jacobian(const Function& function, const Vector& point) {
    const ActiveVector seeded = detail::seed_automatic_vector(point, point.size(), 0);
    return detail::collect_automatic_jacobian(ActiveVector(function(seeded)), point.size());
}

/** @brief Wrap a scalar-generic callable for value evaluation and automatic differentiation.
 *  @tparam Function Const-callable with overloads or templates for Vector and ActiveVector.
 *  @param function Callable stored by value and shared by the generated callbacks.
 *  @return Map with a value callback and a forward-mode joint evaluator.
 */
template <typename Function> DifferentiableVectorMap make_automatic_vector_map(Function function) {
    const auto callable = std::make_shared<const std::decay_t<Function>>(std::move(function));
    return {[callable](const Vector& point) -> Vector { return (*callable)(point); },
            {},
            [callable](const Vector& point) -> ValueJacobian {
                return evaluate_automatic_jacobian(*callable, point);
            }};
}

} // namespace control_library

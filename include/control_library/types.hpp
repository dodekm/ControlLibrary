#pragma once

/** @file
 *  @brief Common Eigen types and numerical termination status.
 *  @ingroup cl_modeling
 */

#include <Eigen/Core>

/** @brief Public models, algorithms, and numerical results. */
namespace control_library {

/// Owning, dynamically sized matrix of double-precision values.
using Matrix = Eigen::MatrixXd;
/// Owning, dynamically sized column vector of double-precision values.
using Vector = Eigen::VectorXd;

/// Termination status. Consult the algorithm's diagnostics for the stopping criterion.
enum class NumericalStatus {
    success,           ///< The operation met its success criterion.
    max_iterations,    ///< An iteration, step, or search limit was reached.
    infeasible,        ///< The method detected infeasibility under its stated checks.
    numerical_failure, ///< The computation could not produce a valid numerical result.
    tolerance_not_met  ///< Progress stopped before meeting the requested tolerance.
};

} // namespace control_library

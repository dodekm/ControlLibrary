/// @file
/// @brief Adaptive vector-valued numerical quadrature on finite intervals.
/// @ingroup cl_simulation
#pragma once

#include <control_library/types.hpp>

#include <functional>
#include <string>
#include <vector>

namespace control_library {

/// @brief Finite vector-valued integrand evaluated at an interior coordinate.
using QuadratureIntegrand = std::function<Vector(double)>;
/// @brief Finite scalar-valued integrand.
using ScalarQuadratureIntegrand = std::function<double(double)>;

/// @brief Per-component quadrature accuracy, work limits and partition boundaries.
struct QuadratureOptions {
    /// Positive absolute error tolerance, applied to each output component.
    double absolute_tolerance{1e-10};
    /// Nonnegative relative error tolerance, applied to each integral component.
    double relative_tolerance{1e-8};
    /// Maximum callback invocations, including a callback that fails.
    Eigen::Index maximum_evaluations{100000};
    /// Maximum number of intervals in the current complete partition.
    Eigen::Index maximum_intervals{4096};
    /// Known finite interior discontinuities or other required interval boundaries.
    /// Unsorted coordinates and duplicates are accepted; endpoints and outside values are invalid.
    std::vector<double> breakpoints;
};

/// @brief Complete-partition quadrature estimate, error estimates and termination diagnostics.
struct QuadratureResult {
    /// Integral estimate from the last complete partition, oriented from first to last bound.
    Vector integral;
    /// Nonnegative per-component estimated absolute errors (not rigorous bounds).
    Vector estimated_absolute_error;
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Termination status.
    std::string message; ///< Diagnostic accompanying termination.
    Eigen::Index evaluations{0}; ///< Callback invocations, including a failed callback.
    Eigen::Index intervals{0}; ///< Number of intervals in the last complete partition.
    /// False if no entire-interval partition was completed. An estimate outside
    /// binary64 range is diagnosed and represented by signed infinity.
    bool has_estimate{false};
    /// @return True when the estimated error targets were satisfied.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/** @brief Globally adaptive embedded Gauss(7)–Kronrod(15) quadrature.
 *
 * The vector callback is evaluated once per quadrature node for all channels.
 * A globally scaled local-error maximum selects the next interval to subdivide.
 * A failed callback, budget limit, or unrepresentable refinement never commits
 * an incomplete partition. A zero-width interval requires no callback.
 * For normal represented estimates and error quantities near a rounded
 * stopping threshold, the original absolute and relative tolerance products
 * are compared exactly; this concerns the computed heuristic error only.
 *
 * @param integrand Finite vector-valued callback, with output size equal to dimension.
 * @param first_bound Finite starting coordinate.
 * @param last_bound Finite ending coordinate. Earlier values reverse the integral sign.
 * @param dimension Positive number of integrand components.
 * @param options Per-component tolerances, fixed work limits, and optional breakpoints.
 * @return Estimate, heuristic local-error sum, status and work counts.
 * @note This is not a certified error bound. Rapid variation, narrow features,
 *       singularities, cancellations or limited floating-point sampling can
 *       defeat an embedded error estimator. Supply known breakpoints and
 *       verify convergence by independent refinement when accuracy is critical.
 */
QuadratureResult integrate_gauss_kronrod(const QuadratureIntegrand& integrand,
                                          double first_bound, double last_bound,
                                          Eigen::Index dimension,
                                          const QuadratureOptions& options = {});

/// @brief Scalar convenience overload; result vectors each have one component.
/// @param integrand Finite scalar-valued callback.
/// @param first_bound Finite starting coordinate.
/// @param last_bound Finite ending coordinate; earlier values reverse the integral sign.
/// @param options Accuracy, work limits and optional breakpoints.
/// @return Scalar integral and error in one-component vectors, with termination diagnostics.
QuadratureResult integrate_gauss_kronrod(const ScalarQuadratureIntegrand& integrand,
                                          double first_bound, double last_bound,
                                          const QuadratureOptions& options = {});

} // namespace control_library

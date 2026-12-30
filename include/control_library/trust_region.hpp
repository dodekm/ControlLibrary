/// @file
/// @brief Dense Euclidean trust-region quadratic subproblem.
/// @ingroup cl_optimization
#pragma once

#include <control_library/types.hpp>

#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Accuracy and secular-iteration budget for a dense trust-region subproblem.
/// @ingroup cl_optimization
struct TrustRegionOptions {
    /// Relative 2-norm stationarity and shifted-PSD tolerance in scaled coordinates.
    double relative_kkt_tolerance{1e-10};
    /// Relative distance to the radius on an active boundary (lambda > 0).
    double relative_boundary_tolerance{1e-12};
    /// Relative symmetry check against the largest Hessian entry.
    double symmetry_tolerance{1e-12};
    /// Maximum trial shifts after the initial eigenvalue-floor candidate.
    std::size_t maximum_iterations{128};
};

/// @brief Feasible sampled step and KKT diagnostics for a trust-region quadratic.
/// @ingroup cl_optimization
struct TrustRegionResult {
    /// Returned feasible step. Check status before using it as an optimum.
    Vector step;
    /// Multiplier in original units (lambda >= 0), if represented.
    double multiplier{std::numeric_limits<double>::quiet_NaN()};
    /// ||step||_2 / radius, computed without forming squared physical units.
    double relative_radius{std::numeric_limits<double>::quiet_NaN()};
    /// Scaled 2-norm stationarity residual, divided by the problem's spectral scale.
    double relative_stationarity{std::numeric_limits<double>::infinity()};
    /// Relative negative-part of the smallest shifted Hessian eigenvalue.
    double relative_psd_violation{std::numeric_limits<double>::infinity()};
    /// Relative KKT complementarity residual in the scaled coordinates.
    double relative_complementarity{std::numeric_limits<double>::infinity()};
    /// True if a minimum-eigenvector component was added to the singular
    /// eigenvalue-floor solution to complete the sphere (the hard case).
    bool hard_case{false};
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Termination status of the numerical KKT solve.
    /// Number of secular trial-shift evaluations after the floor candidate.
    std::size_t iterations{0};

    /// @return True when the represented step satisfies the numerical success checks.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Minimize 0.5*p^T H p + g^T p subject to ||p||_2 <= radius.
/// @details Uses a symmetric eigensystem and safeguarded secular equation,
/// including singular/unconstrained solutions and the indefinite hard case.
/// For a quadratic with a Euclidean-ball constraint, stationarity,
/// nonnegative multiplier, shifted-Hessian PSD, primal feasibility and
/// complementarity are sufficient for global optimality. Success requires
/// an exact represented primal-bound check and numerical KKT certificates at
/// the returned step and multiplier. Ill-conditioning can still limit the
/// accuracy of the step itself. This is not a general nonlinear optimizer.
/// The symmetric part of an approximately symmetric Hessian is used.
/// @param hessian Finite, nonempty square approximately symmetric matrix.
/// @param gradient Finite matching vector.
/// @param radius Positive finite Euclidean radius.
/// @param options Relative certificates and trial-shift budget.
/// @return Feasible step, multiplier, KKT residuals and termination diagnostics.
/// @throws std::invalid_argument For invalid dimensions, parameters or options.
/// @ingroup cl_optimization
TrustRegionResult solve_trust_region_quadratic(
    const Matrix& hessian, const Vector& gradient, double radius,
    const TrustRegionOptions& options = {});

} // namespace control_library

/// @file
/// @brief Safeguarded derivative-free scalar root finding.
/// @ingroup cl_optimization

#pragma once

#include <control_library/types.hpp>

#include <cstddef>
#include <functional>
#include <limits>

namespace control_library {

/// @brief Bracket-width accuracy and callback-evaluation budget.
/// @ingroup cl_optimization
struct ScalarRootOptions {
    /// Nonnegative absolute tolerance for the final bracket width.
    double absolute_tolerance{1e-12};
    /// Nonnegative relative width tolerance times the largest absolute endpoint.
    /// The two tolerances cannot both be zero.
    double relative_tolerance{1e-10};
    /// Maximum callback evaluations, including the initial endpoint evaluations.
    std::size_t maximum_evaluations{128};
};

/// @brief Sampled root estimate, sign-changing interval, and termination diagnostics.
/// @ingroup cl_optimization
struct ScalarRootResult {
    /// Sampled point with the smallest absolute residual among retained finite
    /// endpoints, or NaN if no finite sample was available.
    double estimate{std::numeric_limits<double>::quiet_NaN()};
    /// Actual residual at estimate (not an interpolated function value).
    double residual{std::numeric_limits<double>::quiet_NaN()};
    /// Lower endpoint of the retained interval.
    double bracket_lower{};
    /// Upper endpoint of the retained interval.
    double bracket_upper{};
    /// Evaluated residual at the lower endpoint, or NaN if not evaluated.
    double lower_residual{std::numeric_limits<double>::quiet_NaN()};
    /// Evaluated residual at the upper endpoint, or NaN if not evaluated.
    double upper_residual{std::numeric_limits<double>::quiet_NaN()};
    /// True if opposite finite endpoint signs or an evaluated zero certify a
    /// bracket for a continuous function, including after a budget/failure exit.
    bool bracketed{false};
    /// Termination status; only success satisfies the documented root criterion.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Number of callback evaluations, including a nonfinite result.
    std::size_t evaluations{0};
    /// Number of successful updates after the initial endpoint samples.
    std::size_t iterations{0};

    /// @brief Whether an exact zero or the requested bracket width was obtained.
    /// @return True when status is success.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Find a zero of a deterministic continuous function in a finite bracket.
/// @details Uses safeguarded inverse quadratic and secant interpolation with
/// bisection fallback. The initial interval must contain an evaluated zero at
/// an endpoint or have opposite endpoint signs. Continuity then guarantees
/// at least one root in the retained interval. Success requires an evaluated
/// zero or bracket width <= absolute_tolerance + relative_tolerance *
/// max(abs(bracket_lower),abs(bracket_upper)); a small residual alone does not
/// imply success. An exactly sampled zero collapses the interval to that point.
/// Same-sign nonzero endpoints return infeasible (no sign-changing bracket,
/// not a proof that no root exists elsewhere or inside the initial interval).
/// Nonfinite callback values return numerical_failure. Callback exceptions
/// propagate. Budget exhaustion returns max_iterations; if no interior binary64
/// point exists and the width remains too large, returns tolerance_not_met.
/// @param function Deterministic continuous function on the initial interval.
/// @param lower Finite lower endpoint.
/// @param upper Finite upper endpoint, not below lower.
/// @param options Bracket-width accuracy and evaluation budget.
/// @return Best retained sample, residual, bracket, and stopping status.
/// @throws std::invalid_argument If the callback, interval, or options are invalid.
/// @ingroup cl_optimization
ScalarRootResult solve_scalar_root_bracketed(
    const std::function<double(double)>& function, double lower, double upper,
    const ScalarRootOptions& options = {});

} // namespace control_library

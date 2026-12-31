/// @file
/// @brief Derivative-free bounded minimization of a scalar function.
/// @ingroup cl_optimization

#pragma once

#include <control_library/types.hpp>

#include <cstddef>
#include <functional>
#include <limits>

namespace control_library {

/// @brief Accuracy and objective-evaluation budget for bounded scalar minimization.
/// @ingroup cl_optimization
struct ScalarMinimizationOptions {
    /// Nonnegative absolute tolerance for the width of the final bracket.
    double absolute_tolerance{1e-10};
    /// Nonnegative relative bracket-width tolerance, scaled by the largest
    /// absolute endpoint. At least one of the two tolerances must be positive.
    double relative_tolerance{1e-8};
    /// Maximum number of objective evaluations, including the endpoints.
    std::size_t maximum_evaluations{128};
};

/// @brief Best sampled point and remaining interval after scalar minimization.
/// @ingroup cl_optimization
struct ScalarMinimizationResult {
    /// Best finite sample in the remaining bracket, or NaN if none was obtained.
    double minimizer{std::numeric_limits<double>::quiet_NaN()};
    /// Objective at the minimizer, or infinity if none was obtained.
    double objective{std::numeric_limits<double>::infinity()};
    double bracket_lower{}; ///< Lower endpoint of the remaining minimizer bracket.
    double bracket_upper{}; ///< Upper endpoint of the remaining minimizer bracket.
    /// Success, evaluation-budget exhaustion, a nonfinite objective, or
    /// inability to shorten the bracket further in binary64 arithmetic.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Number of calls to the objective, including a nonfinite evaluation.
    std::size_t evaluations{0};
    /// Number of bracket updates after the initial samples.
    std::size_t iterations{0};

    /// @return True only when the requested bracket width was reached.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Minimize a continuous unimodal scalar function on a closed finite interval.
/// @details A golden-section search is accelerated by safeguarded parabolic
/// interpolation. The objective must be strictly decreasing up to its set
/// of minimizers and strictly increasing afterwards (a flat minimum is
/// permitted, as are endpoint minimizers). No global guarantee is made for
/// a multimodal or noisy objective. Success means that the bracket width
/// is at most absolute_tolerance + relative_tolerance * max(|lower|,|upper|).
/// Endpoints are sampled explicitly, so a minimum at a bound can be returned
/// exactly. A nonfinite callback value returns numerical_failure, retaining
/// the best available finite sample; exceptions from the callback propagate.
/// @param objective Deterministic scalar objective to evaluate at finite points.
/// @param lower Finite lower bound.
/// @param upper Finite upper bound, not less than lower.
/// @param options Accuracy and evaluation budget.
/// @return Best available sample, bracket, and stopping status.
/// @throws std::invalid_argument If the callback, interval, or options are invalid.
/// @ingroup cl_optimization
ScalarMinimizationResult minimize_scalar_bounded(
    const std::function<double(double)>& objective, double lower, double upper,
    const ScalarMinimizationOptions& options = {});

} // namespace control_library

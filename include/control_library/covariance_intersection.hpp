/// @file
/// @brief Fusion of two estimates with unknown error cross-correlation.
/// @ingroup cl_estimation
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Criterion for selecting the weight of the first estimate.
enum class CovarianceIntersectionCriterion {
    fixed_weight,       ///< Use the caller's first_weight, including either endpoint.
    trace,              ///< Minimize the trace of the fused covariance (unit dependent).
    log_determinant     ///< Minimize the logarithm of its determinant.
};

/// @brief Weight selection and bounded scalar search settings.
struct CovarianceIntersectionOptions {
    /// Criterion used to select the first estimate's weight.
    CovarianceIntersectionCriterion criterion{CovarianceIntersectionCriterion::log_determinant};
    /// Fixed first-estimate weight in [0,1]. Used only for fixed_weight.
    double first_weight{0.5};
    /// Absolute tolerance on the numerically optimized weight bracket, in (0,1).
    /// Equal covariance or coordinatewise ordered diagonal covariances have analytic weights.
    double weight_tolerance{1e-8};
    /// Maximum evaluations of the covariance objective in the weight search.
    /// Fixed and analytically certified weights do not consume this budget.
    std::size_t maximum_evaluations{128};
};

/// @brief Fused estimate, covariance and weight-search diagnostics.
struct CovarianceIntersectionResult {
    /// Fused estimate in the original coordinates. Empty if no finite result was constructed.
    /// Structurally isolated scalar axes in a dense fusion use the same exponent-separated scalar reduction as diagonal pairs.
    Vector state;
    /// Symmetric positive-definite covariance in the original coordinates.
    Matrix covariance;
    /// Selected weight on the first input, NaN when no finite weight was obtained.
    double first_weight{std::numeric_limits<double>::quiet_NaN()};
    /// Natural log of the trace, retained even when the absolute trace would overflow.
    double log_trace{std::numeric_limits<double>::quiet_NaN()};
    /// Natural log of the determinant, without forming a determinant product.
    double log_determinant{std::numeric_limits<double>::quiet_NaN()};
    /// Lower bound of the final scalar search bracket; equals weight for fixed selection.
    double bracket_lower{};
    /// Upper bound of the final scalar search bracket; equals weight for fixed selection.
    double bracket_upper{1.0};
    /// Number of weight-objective evaluations (zero for a fixed/analytic selection).
    std::size_t evaluations{};
    /// Search and numerical construction status. Budget exhaustion is not success.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic message for incomplete results.
    std::string message;
    /// @brief Whether the finite estimate and requested weight selection both succeeded.
    /// @return True only on success.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/// @brief Fuse two estimates of the same state when the cross-covariance is unknown.
/// @details Provided both estimates are unbiased and their supplied SPD covariances
/// conservatively bound the individual errors, covariance intersection gives a
/// conservative covariance in exact arithmetic for any weight in [0,1]. It does
/// not infer cross-correlation or validate those statistical assumptions.
/// @param state_first First estimate, finite and nonempty.
/// @param covariance_first SPD error-covariance bound of the first estimate.
/// @param state_second Second estimate, same coordinates and dimension.
/// @param covariance_second SPD error-covariance bound of the second estimate.
/// @param options Weight selection and search budget.
/// @return Fusion result and diagnostics; dense factorizations or unrepresentable
/// outcomes can return numerical_failure. A budget-limited search may return its
/// best finite fusion with incomplete status. For two diagonal SPD covariances
/// ordered coordinatewise, trace and log-determinant are minimized analytically
/// at the dominating input (strict inequality in at least one coordinate);
/// equal covariances retain the midpoint. These require no objective evaluations.
/// For exactly symmetric 2- and 3-coordinate covariances with close normalized
/// principal minors, the original represented Sylvester minors must be strictly
/// positive; a positive rounded correlation factor alone is insufficient.
/// @throws std::invalid_argument If dimensions, covariance properties or settings are invalid.
CovarianceIntersectionResult covariance_intersection(
    const Vector& state_first, const Matrix& covariance_first,
    const Vector& state_second, const Matrix& covariance_second,
    const CovarianceIntersectionOptions& options = {});

} // namespace control_library

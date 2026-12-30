/// @file
/// @brief Orthogonal-distance regression with uncertainty in both predictors and response.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <limits>
#include <string>

namespace control_library {

/// @brief Settings for scalar-response total least squares.
struct TotalLeastSquaresOptions {
    /// Positive per-channel standard deviations: predictor columns followed by response.
    /// Empty selects unit scales. Relative channel scales determine the correction metric.
    Vector channel_standard_deviations;
    /// Fit a free intercept by centering the uncertain channels; otherwise fit through zero.
    bool fit_intercept{false};
    /// Required gap between smallest design and augmented singular values relative to the
    /// largest augmented singular value, in [0,1). A zero threshold still requires a positive gap.
    /// Compare a fused threshold remainder with the represented smallest singular value;
    /// its rounded equality is resolved by the exact represented signed gap.
    double relative_gap_tolerance{1e-12};
};

/// @brief A finite total-least-squares fit and its nearest-data corrections.
struct TotalLeastSquaresResult {
    /// Coefficients in original predictor/response units. Empty on failure.
    Vector coefficients;
    /// Free intercept in response units, zero for an origin-constrained fit.
    /// A range-lost centroid or strong cancellation is replayed as the mean
    /// of exact represented original-data residuals for the computed slope.
    double intercept{std::numeric_limits<double>::quiet_NaN()};
    /// Add to the measured design to obtain the nearest design. Empty on failure.
    Matrix design_correction;
    /// Add to the measured observations to obtain the nearest observations. Empty on failure.
    Vector observation_correction;
    /// Smallest augmented singular value (norm of the correction in whitened coordinates).
    /// Infinity or zero may denote overflow/underflow of this absolute diagnostic.
    double whitened_correction_norm{std::numeric_limits<double>::quiet_NaN()};
    /// Correction norm divided by the Frobenius norm of the whitened (centered if selected)
    /// augmented observations; dimensionless and in [0,1].
    double relative_correction_norm{std::numeric_limits<double>::quiet_NaN()};
    /// Rounded nonnegative uniqueness margin: (smallest design singular value minus smallest augmented
    /// singular value) divided by largest augmented singular value. This displayed quotient
    /// is not the strict threshold decision: subtraction and division rounding can move it
    /// to either side of the exact represented gap.
    double relative_separation{std::numeric_limits<double>::quiet_NaN()};
    /// Numerical result; a vertical/nonunique or unrepresentable fit is numerical_failure.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic for a failed fit.
    std::string message;
    /// @brief Check whether finite coefficients and data corrections are available.
    /// @return True on success.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/// @brief Fit a scalar-response linear model by column-scaled total least squares.
/// @details Allows corrections to every predictor and response entry, minimizing their
/// squared whitened Frobenius norm subject to an exact linear relation in the corrected data.
/// Optional intercept is free (not a noisy column). Assumes independent, common-across-rows
/// per-channel error scales. This is not arbitrary correlated or row-dependent weighted TLS.
/// @param design Finite measured predictor matrix, at least one column and at least n+1 rows.
/// @param observations Finite measured scalar responses aligned with the rows.
/// @param options Intercept, error scales and numerical uniqueness threshold.
/// @return Coefficients, additive corrections, scale-free and absolute diagnostics.
/// @throws std::invalid_argument On invalid dimensions, nonfinite data or invalid settings.
TotalLeastSquaresResult total_least_squares(
    const Matrix& design, const Vector& observations,
    const TotalLeastSquaresOptions& options = {});

} // namespace control_library

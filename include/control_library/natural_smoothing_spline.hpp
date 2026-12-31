/// @file
/// @brief Weighted natural cubic smoothing spline on strictly increasing knots.
/// @ingroup cl_identification
#pragma once
#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
namespace control_library {
/// @brief Numerical settings and checked named workspace limits.
struct NaturalSmoothingSplineOptions {
    Vector weights; ///< Empty means unit weights; otherwise finite strictly positive row weights.
    double relative_consistency_tolerance{1e-10}; ///< Scale-sensitive natural cubic continuity residual tolerance.
    double relative_stationarity_tolerance{1e-10}; ///< Scale-sensitive physical first-order stationarity tolerance.
    std::size_t maximum_knots{1000000}; ///< Maximum supplied knot count.
    std::size_t maximum_workspace_entries{16000000}; ///< Conservative aggregate dynamic named scalar/index slots, not bytes; fixed exact accumulator stack excluded.
    std::size_t maximum_refinements{3}; ///< Maximum banded residual correction attempts after first solve.
    std::size_t maximum_exact_terms{50000000}; ///< Counted exact signed product visits, including inspected zero terms.
};
/// @brief Nonnegative computed diagnostic in separate binary units.
struct SmoothingSplineQuantity {
    double value{std::numeric_limits<double>::quiet_NaN()}; ///< Rounded physical quantity, possibly zero/infinity.
    double fraction{std::numeric_limits<double>::quiet_NaN()}; ///< Normalized fraction, NaN if unavailable.
    int exponent{}; ///< Binary exponent; fraction*2^exponent represents the computed magnitude.
};
/// @brief Natural spline fit with original knot units and bounded work diagnostics.
struct NaturalSmoothingSplineResult {
    Vector knots; ///< Stored original physical knot coordinates.
    Vector fitted_values; ///< Actual finite physical fitted values at the stored knots of a completed fit.
    Vector second_derivatives; ///< Rounded physical knot curvatures; may lose physical range, see second_derivatives_representable.
    Vector second_derivative_fractions; ///< Signed normalized fractions of the computed knot curvatures.
    Eigen::VectorXi second_derivative_exponents; ///< Binary exponents of computed knot curvatures.
    bool second_derivatives_representable{false}; ///< Every nonzero scaled curvature materializes finite/nonzero.
    double lambda{}; ///< Direct multiplier of integrated squared curvature.
    SmoothingSplineQuantity weighted_residual_squared; ///< Computed weighted squared sample residual in physical units.
    SmoothingSplineQuantity integrated_curvature_squared; ///< Computed integrated squared second derivative in physical units.
    SmoothingSplineQuantity objective; ///< Computed weighted residual plus lambda times integrated squared curvature.
    double relative_consistency_residual{std::numeric_limits<double>::infinity()}; ///< Actual natural continuity check.
    double relative_stationarity_residual{std::numeric_limits<double>::infinity()}; ///< Actual physical stationarity check.
    double min_equilibrated_pivot{std::numeric_limits<double>::quiet_NaN()}; ///< Smallest accepted numerical LDL pivot, NaN without factor.
    std::size_t factorization_attempts{}; ///< Actual banded numerical factorization attempts.
    std::size_t band_rows_completed{}; ///< Number of successfully completed banded factor rows.
    std::size_t refinement_attempts{}; ///< Actual residual-correction attempts.
    std::size_t exact_terms{}; ///< Exact signed product visits, including inspected zero terms.
    std::size_t planned_workspace_entries{}; ///< Conservative bound on named simultaneous slots, not measured allocations.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Success requires verified represented knot values and scaled curvature.
    std::string message; ///< Reason for an incomplete fit.
    /// @return True when the represented knot values and scaled natural curve are resolved and verified.
    bool complete() const noexcept {return status==NumericalStatus::success;}
    /// @brief Evaluate inside the closed knot interval; exact stored value at knots.
    /// @param coordinate Finite physical query within the closed stored knot interval.
    /// @return Computed physical fitted value at this coordinate.
    /// @throws std::domain_error If fit incomplete; std::out_of_range outside knots;
    /// std::invalid_argument for a nonfinite query; std::runtime_error for unresolved cancellation;
    /// std::overflow_error for physical range loss.
    double evaluate(double coordinate) const;
    /// @brief Evaluate first derivative in original coordinate units; same errors as evaluate().
    /// @param coordinate Finite physical query within the closed stored knot interval.
    /// @return Computed first derivative of the fitted curve in original coordinate units.
    double derivative(double coordinate) const;
    /// @brief Evaluate second derivative in original coordinate units; same errors as evaluate().
    /// @param coordinate Finite physical query within the closed stored knot interval.
    /// @return Computed second derivative of the fitted curve in original coordinate units.
    double second_derivative(double coordinate) const;
};
/// @brief Fit a scalar weighted natural cubic smoothing spline.
/// @details Minimizes sum w_i*(y_i-f_i)^2 + lambda*integral(f''^2).
/// At lambda=0 chooses natural minimum-curvature interpolation. Two knots
/// or exact affine data select the affine interpolant without factorization.
/// Uses a bounded half-bandwidth-two numerical LDL factor and original
/// physical residual checks, no normal penalty matrix or jitter. Unresolved
/// scale/range/conditioning returns incomplete status; no monotonicity,
/// causality, statistical calibration, or extrapolation guarantee. Assumes
/// round-to-nearest binary64 with gradual underflow; nonstandard flush modes
/// are not detected. Reported residual tolerances are numerical, not proofs.
/// @param knots At least two finite strictly increasing coordinates.
/// @param samples Finite scalar samples aligned with knots.
/// @param lambda Finite nonnegative direct multiplier, not its square.
/// @param options Weights, residual checks and work limits.
/// @return Verified numerical spline or explicit incomplete result.
/// @throws std::invalid_argument On invalid input/options or non-nearest rounding.
/// @throws std::length_error If explicit required workspace exceeds checked limits.
NaturalSmoothingSplineResult fit_natural_smoothing_spline(const Vector& knots,const Vector& samples,
    double lambda,const NaturalSmoothingSplineOptions& options={});
} // namespace control_library

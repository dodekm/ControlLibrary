/// @file
/// @brief Local parameter/contrast estimability and conditional parameter subset selection.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Scale, noise, rank, estimability and subset-selection settings.
struct ParameterEstimabilityOptions {
    /// Known positive-definite observation covariance; empty means identity.
    /// Near-singular correlated covariance is checked in reversible original binary units;
    /// exact small principal minors distinguish non-SPD data from a positive tiny pivot.
    Matrix observation_covariance;
    /// Positive physical parameter change per unit scaled change; empty means all ones.
    Vector parameter_scales;
    /// Optional physical linear contrasts, one row per contrast and one column per parameter.
    /// A zero-row matrix with zero or the correct number of columns requests none.
    Matrix contrasts;
    /// Relative cutoff on whitened/scaled sensitivity singular values, in [0,1).
    /// General dense SVD also uses a dimension-dependent numerical roundoff floor.
    double relative_rank_tolerance{1e-10};
    /// Maximum fraction of a parameter/contrast covector in the discarded right-singular space, in (0,1).
    double estimability_tolerance{1e-8};
    /// Target upper bound on the magnitude of an unselected-column dependency coefficient, >=1.
    double maximum_dependency_coefficient{2.0};
    /// Maximum accepted max-volume single-column swaps after pivoted QR selection; zero disables refinement.
    int maximum_subset_swaps{64};
    /// Allow guarded ordinary correlated-noise forward substitution; false requires exact signed-product substitution.
    bool use_guarded_whitening{true};
    /// Entry budget for each dense sensitivity, full right basis, contrast or covariance working matrix.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief Physical estimability diagnostics for coordinates or user-specified contrasts.
struct EstimableFunctionals {
    /// Norm fraction of the scaled covector in the discarded right-singular space; zero for a zero contrast.
    /// A reported fraction can round to a subnormal tolerance even if its scaled value is above it.
    Vector unresolved_fraction;
    /// True if the numerical unresolved fraction meets the tolerance; contrast decisions use its exponent-separated value before rounding the report.
    std::vector<bool> estimable;
    /// Local known-noise standard error in physical functional units for an estimable functional.
    /// Infinity for an unresolved functional; 0/Inf may also represent physical range limits (inspect the log).
    Vector standard_error;
    /// Log standard error: +infinity for unresolved, -infinity for exact zero, finite even when absolute range is lost.
    Vector log_standard_error;
};

/// @brief Local estimability and conditional rank-size parameter subset report.
struct ParameterEstimabilityResult {
    /// Positive physical parameter change per scaled coordinate used in this analysis.
    Vector parameter_scales;
    /// Whitened/scaled singular values (length n including structural zeros); 0/Inf can reflect absolute range limits.
    Vector singular_values;
    /// Log singular values, -infinity for a computed zero.
    Vector log_singular_values;
    /// Number of retained numerical right-singular directions.
    Eigen::Index rank{};
    /// Effective relative rank cutoff (requested value or dense roundoff floor, whichever is larger).
    double effective_relative_rank_tolerance{};
    Matrix retained_directions; ///< Orthonormal retained right-singular directions in scaled parameter coordinates.
    Matrix weak_directions; ///< Orthonormal discarded right-singular directions in scaled parameter coordinates.
    /// Diagnostics for physical coordinate functionals theta_j, in original parameter order.
    EstimableFunctionals parameters;
    /// Diagnostics for caller-supplied physical linear contrasts.
    EstimableFunctionals contrasts;
    /// Zero-based original indices of the selected conditional parameter subset, in dependency-row order.
    std::vector<Eigen::Index> selected_parameters;
    /// Rank-by-n retained-space dependency coefficients; selected columns are exact coordinate unit vectors.
    Matrix dependency_coefficients;
    /// Original whitened/scaled reconstruction error norm divided by that column's norm (zero for zero/zero).
    Vector column_relative_reconstruction_error;
    /// Original whitened/scaled reconstruction error norm divided by the full design's largest singular value.
    Vector global_relative_reconstruction_error;
    /// Count of conditional-subset singular values above the same *global* absolute rank cutoff.
    Eigen::Index conditional_rank{};
    /// True if a nonempty selected subset resolves all retained directions under that global threshold.
    bool conditional_resolves_rank{};
    /// Actual selected whitened/scaled singular spectrum, in original weighted units.
    Vector conditional_singular_values;
    /// Log selected singular values (preserves range of physical values).
    Vector conditional_log_singular_values;
    /// Ratio of largest to smallest computed selected singular value (infinity for empty or computed zero).
    /// Conditional numerical rank and the global threshold are reported separately.
    double conditional_condition_number{std::numeric_limits<double>::infinity()};
    double initial_maximum_dependency_coefficient{}; ///< Maximum unselected dependency coefficient magnitude before max-volume refinement.
    double maximum_dependency_coefficient{}; ///< Maximum unselected dependency coefficient magnitude after max-volume refinement.
    double initial_retained_log_volume{}; ///< Initial log absolute determinant of the selected rank-square retained-right-basis block.
    double retained_log_volume{}; ///< Final log absolute determinant of that selected retained-right-basis block.
    /// Number of correlated-noise columns processed by guarded ordinary whitening; zero for independent/identity noise.
    Eigen::Index guarded_whitening_columns{};
    /// Number of correlated-noise columns processed by exact signed-product whitening, including exact small covariance conditional whitening.
    /// Zero for independent/identity noise; exact confirmation of a rank boundary can add work.
    Eigen::Index exact_whitening_columns{};
    /// True if a guarded design near the rank cutoff was refactored with exact signed-product whitening.
    bool exact_rank_confirmation{};
    int subset_swaps{}; ///< Accepted max-volume single-column swaps.
    bool dependency_bound_met{}; ///< Requested dependency coefficient bound reached within numerical allowance.
    /// Outcome of the calculation, not a global identifiability verdict.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic for an incomplete calculation or unresolved conditional subset.
    std::string message;
    /// @brief Check whether the analysis and subset diagnostics completed.
    /// @return True on successful calculation (including rank-deficient or zero-information cases).
    bool complete() const noexcept { return status==NumericalStatus::success; }
};

/// @brief Analyze local estimability of physical parameters/contrasts and select a rank-size conditional parameter subset.
/// @details Uses the SVD of the noise-whitened, parameter-scaled sensitivity matrix.
/// Local estimable functional uncertainty follows the retained singular directions with known observation
/// covariance, not a global confidence interval. A selected subset is interpretable only conditional on
/// holding unselected parameters fixed; its members need not be individually estimable when all parameters
/// vary. Pivoted QR and bounded max-volume refinement choose a well-representing subset, without claiming
/// a globally optimal determinant. No dense information Gram matrix is formed.
/// @param sensitivities Finite nonempty m-by-n output sensitivity Jacobian in physical units.
/// @param options Known noise covariance, physical parameter scales/contrasts and numerical selection settings.
/// @return Rank and functional estimability, conditional subset reconstruction/conditioning diagnostics.
/// @throws std::invalid_argument On invalid dimensions, settings or covariance.
/// @throws std::length_error If a required working matrix exceeds the entry budget.
ParameterEstimabilityResult analyze_parameter_estimability(
    const Matrix& sensitivities,const ParameterEstimabilityOptions& options={});

} // namespace control_library

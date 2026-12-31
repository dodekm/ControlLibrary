/// @file
/// @brief Rank-aware canonical correlation analysis of paired observations.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Coordinate, rank and QR/SVD settings for paired data.
/// @ingroup cl_identification
struct CanonicalCorrelationOptions {
    /// Remove separate sample means (true) or use physical zero.
    bool center{true};
    /// Positive physical scales for x-side variables; empty selects unit scales.
    Vector x_scales;
    /// Positive physical scales for y-side variables; empty selects unit scales.
    Vector y_scales;
    /// Number of retained canonical pairs; zero retains all resolved pairs.
    Eigen::Index order{};
    /// Relative singular-value rank cutoff in each scaled design, in [0,1).
    /// Effective cutoffs also include a reported dense roundoff floor.
    double relative_rank_tolerance{1e-10};
    /// Absolute gap on the canonical correlation scale [0,1] below
    /// which a requested cutoff divides an unresolved cluster.
    double correlation_cluster_tolerance{1e-10};
    /// Try pivoted QR on tall full-column-rank designs. Otherwise use SVD.
    bool prefer_qr{true};
    /// Maximum Frobenius triangular factor/inverse condition estimate
    /// allowed by the full-rank QR screen.
    double maximum_qr_condition{1e8};
    /// Numerical verification tolerance for canonical score orthogonality,
    /// cross-correlation matrix and represented weight maps.
    double verification_tolerance{1e-8};
    /// Return training scores in original row order, including centered rows.
    bool include_training_scores{true};
    /// Preflight cap on tracked dense workspace entries, not process RSS.
    std::size_t maximum_workspace_entries{16000000};
};

/// @brief Affine normalized coordinate map and rank diagnostics for one side.
/// @ingroup cl_identification
struct CanonicalCorrelationSide {
    Eigen::Index dimension{}; ///< Original variable count of this side.
    Vector variable_scales; ///< Positive physical variable scales of this side.
    /// High physical center (sample mean or zero).
    Vector center;
    /// Remaining center displacement in scaled normalized units:
    /// origin = center + diag(variable_scales)*2^data_exponent*scaled_center_offset.
    Vector scaled_center_offset;
    /// Common binary exponent used for the normalized centered data.
    int data_exponent{};
    /// Canonical weights acting on scaled normalized centered variables.
    /// Each training score has unit Euclidean scatter norm.
    Matrix normalized_weights;
    /// Physical-coordinate weights, if representable in binary64.
    /// These act on physical deviations from the same full origin pair.
    Matrix physical_weights;
    /// Whether all physical weights are representable without erasing a nonzero.
    bool physical_weights_available{};
    /// Optional scores of the retained canonical variates in original sample order.
    Matrix training_scores;
    /// Resolved numerical rank of the represented normalized centered design.
    Eigen::Index numerical_rank{};
    /// Actual relative rank cutoff after the dense roundoff floor.
    double effective_relative_rank_tolerance{};
    /// True if the full-column-rank QR screen passed.
    bool used_qr{};
    std::size_t qr_factorizations{}; ///< Attempted pivoted QR count.
    std::size_t svd_factorizations{}; ///< Attempted thin SVD count.
    /// Frobenius triangular condition estimate if QR was attempted.
    double qr_condition_estimate{std::numeric_limits<double>::infinity()};
    double basis_orthogonality_error{std::numeric_limits<double>::infinity()}; ///< Actual data-basis orthogonality error.
    double basis_map_error{std::numeric_limits<double>::infinity()}; ///< Represented basis-map consistency error.
    /// Count of sample mean columns using signed original product reductions.
    std::size_t exact_center_columns{};
    /// Nonzero data differences/center terms lost by the common scale.
    std::size_t lost_scaled_entries{};
};

/// @brief Canonical correlations, verified weight maps and finite-sample diagnostics.
/// @ingroup cl_identification
struct CanonicalCorrelationResult {
    Eigen::Index sample_count{}; ///< Number of paired observations.
    Eigen::Index working_rows{}; ///< Effective contrast rows: sample_count minus one when centered, otherwise sample_count.
    /// True if separate sample means were removed.
    bool centered{};
    CanonicalCorrelationSide x; ///< Resolved x-side coordinate, weight and rank diagnostics.
    CanonicalCorrelationSide y; ///< Resolved y-side coordinate, weight and rank diagnostics.
    /// All descending resolved canonical correlations in [0,1].
    /// Small rounded overshoots above one are reported separately.
    Vector correlations;
    /// Number of retained canonical pairs in each side's weight map.
    Eigen::Index retained_order{};
    /// Minimum shared dimension implied by the two resolved sample
    /// subspace dimensions and the effective observation-space dimension.
    Eigen::Index minimum_shared_dimensions{};
    /// True if requested retained order divided a numerical correlation cluster.
    bool split_cluster{};
    /// Largest computed correlation overshoot above one before the
    /// permitted verified rounding clamp.
    double maximum_correlation_overshoot{};
    /// Frobenius defect of the actual retained x-score scatter matrix relative to identity.
    double x_score_orthogonality_error{std::numeric_limits<double>::infinity()};
    /// Frobenius defect of the actual retained y-score scatter matrix relative to identity.
    double y_score_orthogonality_error{std::numeric_limits<double>::infinity()};
    /// Frobenius defect of retained cross scatter relative to the diagonal
    /// reported canonical correlations.
    double cross_diagonal_error{std::numeric_limits<double>::infinity()};
    /// Maximum map deviation from the orthonormal-basis canonical score.
    double maximum_weight_map_error{std::numeric_limits<double>::infinity()};
    /// Largest original-row mean defect times sqrt(N), when
    /// centered training scores are included (zero otherwise).
    double training_mean_error{};
    /// Number of small cross-subspace singular-value decompositions.
    std::size_t cross_svd_factorizations{};
    /// Conservatively preflighted tracked dense entry count.
    std::size_t tracked_workspace_entries{};
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical completion status.
    std::string message; ///< Diagnostic explanation of status.
    /// @return True only when the retained canonical maps passed their verification.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Rank-aware canonical correlation analysis between paired data blocks.
/// @details Rows correspond to the same observations. Scaled, optionally
/// centered data subspaces are built independently with screened full-column-rank
/// QR or direct rank-aware thin SVD, then their cross orthonormal basis is
/// decomposed. Canonical correlations are cosines of principal angles.
/// Canonical scores have unit Euclidean scatter norm, not unit sample variance;
/// multiply by sqrt(N-1) for the latter on centered data. Tied individual
/// modes are not identifiable; splitting an unresolved cluster is rejected.
/// High-dimensional sample subspace intersections can give perfect correlations
/// without population association. No causality, significance or prediction claim.
/// @param x Finite nonempty observation matrix, one row per observation.
/// @param y Finite nonempty paired observation matrix with the same row count.
/// @param options Centering, variable scales, order, rank and verification settings.
/// @return Verified canonical correlations and normalized/physical maps or incomplete diagnostics.
/// @throws std::invalid_argument For invalid inputs/options.
/// @throws std::length_error If tracked workspace exceeds its cap.
/// @ingroup cl_identification
CanonicalCorrelationResult canonical_correlation_analysis(
    const Matrix& x,const Matrix& y,const CanonicalCorrelationOptions& options={});

/// @brief Project one finite physical observation through the fitted x-side weights.
/// @param fit Successfully fitted canonical correlation analysis.
/// @param observation Physical x-side observation.
/// @return Canonical scores in unit-training-scatter coordinates.
/// @throws std::invalid_argument For incomplete or invalid data.
/// @throws std::overflow_error If a normalized score cannot be represented.
/// @ingroup cl_identification
Vector project_canonical_x(const CanonicalCorrelationResult& fit,const Vector& observation);

/// @brief Project one finite physical observation through the fitted y-side weights.
/// @param fit Successfully fitted canonical correlation analysis.
/// @param observation Physical y-side observation.
/// @return Canonical scores in unit-training-scatter coordinates.
/// @throws std::invalid_argument For incomplete or invalid data.
/// @throws std::overflow_error If a normalized score cannot be represented.
/// @ingroup cl_identification
Vector project_canonical_y(const CanonicalCorrelationResult& fit,const Vector& observation);

} // namespace control_library

/// @file
/// @brief Scale-aware snapshot proper orthogonal decomposition and PCA.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Origin used for snapshot decomposition.
/// @ingroup cl_identification
enum class SnapshotCentering {
    sample_mean, ///< Remove the estimated sample mean (one structural row dimension).
    fixed_origin,///< Remove the explicitly supplied physical origin.
    uncentered   ///< Use the snapshots about physical zero.
};

/// @brief Factorization, coordinate scaling, rank and verification options.
/// @ingroup cl_identification
struct SnapshotPODOptions {
    /// Origin convention; sample mean gives ordinary centered PCA.
    SnapshotCentering centering{SnapshotCentering::sample_mean};
    /// Finite physical origin, required only for fixed_origin.
    Vector origin;
    /// Positive physical variable scale per column; empty selects ones.
    Vector variable_scales;
    /// Desired retained dimension; zero retains the resolved numerical rank.
    Eigen::Index order{};
    /// Relative singular-value cutoff, in [0,1).
    /// The reported effective cutoff also includes a dense roundoff floor.
    double relative_rank_tolerance{1e-10};
    /// Relative singular-value gap below which a requested cutoff is treated
    /// as an unresolved cluster. Equal values are always a cluster.
    double relative_cluster_tolerance{1e-10};
    /// Try the smaller Gram side only on a sufficiently rectangular matrix
    /// with a separated, well-conditioned numerical spectrum and cutoff.
    bool prefer_gram{true};
    /// Maximum conservative Gram eigenvalue relative-error estimate.
    double gram_relative_spectrum_tolerance{1e-8};
    /// Maximum conservative Gram selected-subspace perturbation estimate.
    double gram_subspace_tolerance{1e-7};
    /// Verification tolerance for basis orthogonality, singular modes,
    /// and actual versus spectral truncation error (strictly in (0,1)).
    double verification_tolerance{1e-8};
    /// Preflight cap on tracked dense workspace entries, not process RSS.
    std::size_t maximum_workspace_entries{16000000};
};

/// @brief Scaled orthonormal basis, spectrum, affine map and verification diagnostics.
/// @ingroup cl_identification
struct SnapshotPODResult {
    Eigen::Index sample_count{}; ///< Original snapshot count (rows).
    Eigen::Index dimension{}; ///< Physical variable dimension (columns).
    /// Rows in the equivalent thin snapshot matrix (N-1 if mean centered).
    Eigen::Index working_rows{};
    /// Centering convention used.
    SnapshotCentering centering{SnapshotCentering::sample_mean};
    /// Positive physical variable scales (always expanded to dimension).
    Vector variable_scales;
    /// Rounded physical center (mean high part, fixed origin, or zero).
    Vector center;
    /// Remaining center displacement in scaled normalized coordinates:
    /// physical origin = center + diag(variable_scales)*2^snapshot_exponent
    /// * scaled_center_offset. Retains small mean-centering corrections.
    Vector scaled_center_offset;
    /// Common binary exponent used for the normalized snapshot differences.
    int snapshot_exponent{};
    /// Descending singular values of the scaled normalized thin snapshot
    /// matrix. Actual normalized singular values are 2^snapshot_exponent times these.
    /// The structural centered-row null direction is omitted.
    Vector scaled_singular_values;
    /// Actual normalized singular values rounded to binary64 (0/Inf may
    /// represent absolute range loss; use scaled spectrum and exponent).
    Vector singular_values;
    /// Orthonormal retained right-singular basis in normalized coordinates,
    /// one column per retained mode. Empty on incomplete result.
    Matrix basis;
    Eigen::Index numerical_rank{}; ///< Computed numerical rank of the scaled normalized thin snapshot matrix.
    Eigen::Index retained_order{}; ///< Retained basis dimension.
    /// Actual relative singular-value cutoff after explicit roundoff floor.
    double effective_relative_rank_tolerance{};
    /// Whether the requested cutoff divided an unresolved singular cluster.
    bool split_cluster{};
    /// Relative direct projection/reconstruction error of the scaled
    /// normalized training snapshots. Zero for exact zero snapshot energy.
    double relative_reconstruction_error{std::numeric_limits<double>::infinity()};
    /// Relative discarded singular-value norm (spectral tail).
    double relative_spectral_tail{std::numeric_limits<double>::infinity()};
    /// Fraction of normalized snapshot energy in the retained projection.
    /// Defined as zero for zero training energy.
    double explained_energy_fraction{};
    /// Frobenius basis orthogonality defect.
    double orthogonality_error{std::numeric_limits<double>::infinity()};
    /// Largest relative retained singular-mode verification defect.
    double maximum_mode_error{std::numeric_limits<double>::infinity()};
    /// True only when the guarded Gram route supplied the accepted basis.
    bool used_gram{};
    std::size_t gram_factorizations{}; ///< Number of attempted Gram eigendecompositions.
    std::size_t direct_svd_factorizations{}; ///< Number of attempted direct SVDs.
    /// Conservative estimated relative Gram eigenvalue error (infinity if an attempted screen did not resolve).
    double gram_relative_error_estimate{std::numeric_limits<double>::infinity()};
    /// Conservative estimated selected Gram-subspace perturbation (infinity if an attempted screen did not resolve).
    double gram_subspace_error_estimate{std::numeric_limits<double>::infinity()};
    /// Smaller Gram-side dimension if a Gram decomposition was attempted.
    Eigen::Index gram_dimension{};
    /// Count of sample-mean columns using exact signed original reductions.
    std::size_t exact_center_columns{};
    /// Count of nonzero normalized differences that could not be represented
    /// in the common scaled snapshot units (numerical failure).
    std::size_t lost_scaled_entries{};
    /// Conservatively preflighted tracked dense entry count.
    std::size_t tracked_workspace_entries{};
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical completion state.
    std::string message; ///< Diagnostic explanation of status.

    /// @return True only when the selected basis passed the numerical verification.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Fit a scale-aware snapshot POD or sample-centered PCA basis.
/// @details Rows are snapshots, columns are physical variables. The basis
/// minimizes squared projection error in the caller's normalized coordinate
/// units, for the represented thin snapshot decomposition. Sample-mean
/// centering uses orthogonal contrasts to remove its structural row nullspace.
/// A guarded smaller Gram eigensolver may be used for well-conditioned
/// rectangular matrices; otherwise use direct thin SVD. A tied cutoff is
/// reported as unresolved rather than claiming unique individual directions.
/// The finite-data basis is not a dynamical realization or causal inference.
/// @param snapshots Finite nonempty matrix with one snapshot per row.
/// @param options Origin, variable scales, order, rank and verification settings.
/// @return Verified basis or incomplete result with available diagnostics.
/// @throws std::invalid_argument For invalid dimensions/options/finite inputs.
/// @throws std::length_error If the tracked workspace entry cap is exceeded.
/// @ingroup cl_identification
SnapshotPODResult fit_snapshot_pod(const Matrix& snapshots,const SnapshotPODOptions& options={});

/// @brief Project a physical snapshot onto a completed POD basis.
/// @details Coordinates are in the common scaled normalized snapshot units
/// (actual normalized scores are 2^snapshot_exponent times the returned scores).
/// @param fit Successfully fitted basis and affine map.
/// @param snapshot Finite physical variable vector.
/// @return Scaled normalized retained coordinates, in basis-column order.
/// @throws std::invalid_argument For an incomplete or invalid fit/input.
/// @throws std::overflow_error If scaled projection is not representable.
/// @ingroup cl_identification
Vector project_snapshot_pod(const SnapshotPODResult& fit,const Vector& snapshot);

/// @brief Lift scaled normalized retained coordinates to a physical snapshot.
/// @param fit Successfully fitted basis and affine map.
/// @param scaled_coordinates Finite vector in the units returned by project_snapshot_pod.
/// @return Physical projected reconstruction.
/// @throws std::invalid_argument For an incomplete or invalid fit/input.
/// @throws std::overflow_error If physical reconstruction is not representable.
/// @ingroup cl_identification
Vector reconstruct_snapshot_pod(const SnapshotPODResult& fit,const Vector& scaled_coordinates);

} // namespace control_library

/// @file
/// @brief Scale-aware projected snapshot least-squares operator (DMD).
/// @ingroup cl_identification
#pragma once

#include <control_library/snapshot_pod.hpp>

namespace control_library {

/// @brief Configuration for homogeneous paired-snapshot projected DMD.
/// @ingroup cl_identification
struct SnapshotDMDOptions {
    /// POD settings on X, using a common physical zero or fixed origin.
    /// Sample-mean centering is not supported: it would require an offset.
    /// The entry cap includes tracked DMD plus POD workspace.
    SnapshotPODOptions pod=[]{
        SnapshotPODOptions o;o.centering=SnapshotCentering::uncentered;return o;
    }();
    /// Try the retained POD singular directions as a preconditioned,
    /// approximately orthonormal score solve; otherwise use pivoted QR.
    bool prefer_orthogonal_scores{true};
    /// Maximum normalized per-target-column score stationarity defect,
    /// strictly between zero and one; checked after coefficient conversion.
    double stationarity_tolerance{1e-10};
    /// Allowed direct score QR factorizations (the algorithm needs at most one).
    std::size_t maximum_score_qr_factorizations{1};
};

/// @brief Verified reduced, finite-data least-squares operator and diagnostics.
/// @ingroup cl_identification
struct SnapshotDMDResult {
    /// POD basis, rank, common physical origin, scales and input exponent.
    SnapshotPODResult input_pod;
    /// Binary exponent used for normalized Y, relative to the same origin.
    int output_snapshot_exponent{};
    /// Numerically resolved reduced operator K mapping input columns
    /// normalized by 2^input_pod.snapshot_exponent to output columns
    /// normalized by 2^output_snapshot_exponent.
    Matrix scaled_transition;
    /// Common-coordinate operator = 2^transition_exponent * scaled_transition.
    int transition_exponent{};
    /// Common-coordinate operator, only populated if every nonzero
    /// computed coefficient is representable as a finite binary64 value.
    Matrix transition;
    bool transition_available{}; ///< Whether transition is populated.
    /// Frobenius defect of input scores divided by retained singular values.
    double score_orthogonality_error{std::numeric_limits<double>::infinity()};
    /// Maximum absolute singular-normalized score gradient over the
    /// Euclidean norm of its nonzero target column, in represented units.
    /// Both direct residual and independently formed normal RHS are checked.
    double maximum_score_stationarity{std::numeric_limits<double>::infinity()};
    /// ||projected Y - fitted scores||_F / ||projected Y||_F.
    /// Defined as zero when projected Y and its fit are both zero.
    double relative_projected_fit_error{std::numeric_limits<double>::infinity()};
    /// ||Y - projection of Y on X basis||_F / ||Y||_F, normalized units.
    double relative_output_projection_error{std::numeric_limits<double>::infinity()};
    /// ||Y - fitted scores lifted on X basis||_F / ||Y||_F, normalized units.
    /// Both full-output ratios are zero for exact zero Y differences.
    double relative_one_step_error{std::numeric_limits<double>::infinity()};
    bool used_orthogonal_scores{}; ///< Accepted preconditioned score route.
    std::size_t score_qr_factorizations{}; ///< Actual direct QR attempts.
    std::size_t exact_projected_rows{}; ///< Rows recomputed with guarded POD projection.
    std::size_t exact_score_products{}; ///< Original score dot products reduced with exact summation.
    std::size_t guarded_qr_score_solves{}; ///< Guarded RHS solves using an existing well-conditioned QR.
    std::size_t tracked_workspace_entries{}; ///< Entry budget, not process RSS.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Completion status.
    std::string message; ///< Diagnostic explanation.
    /// @return True only when the reduced operator and checks are complete.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Fit an abstract projected one-step least-squares operator.
/// @details X and Y have corresponding row snapshots of the same variables.
/// In the caller's common fixed-origin normalized coordinates, retain the
/// right-singular POD basis V of X and solve Y V approximately X V K^T.
/// This is the reduced projected DMD operator before eigendecomposition.
/// Results use separately reported binary exponents, no shifts of origin
/// between inputs and outputs, and original represented-score checks.
/// This function does not infer a sampling interval, compute eigenmodes,
/// validate a trajectory, certify predictive validity, or prove stability.
/// @param inputs Finite nonempty matrix X, one snapshot per row.
/// @param outputs Finite corresponding matrix Y of the same shape.
/// @param options Common-origin POD, score solve and verification settings.
/// @return Completed reduced map or incomplete diagnostic with no map.
/// @throws std::invalid_argument For invalid dimensions/options/finite inputs.
/// @throws std::length_error If the tracked workspace entry cap is exceeded.
/// @ingroup cl_identification
SnapshotDMDResult fit_snapshot_dmd(const Matrix& inputs,const Matrix& outputs,
                                  const SnapshotDMDOptions& options={});

} // namespace control_library

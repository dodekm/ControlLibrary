/// @file
/// @brief Rank-aware leave-group-out linear least-squares cross-validation.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Held-out error statistic represented both in binary64 and scaled units.
/// @ingroup cl_identification
struct GroupCrossValidationValue {
    /// Rounded binary64 value, possibly zero or infinite beyond its range.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Signed normalized binary fraction, NaN if unavailable.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent: fraction * 2^exponent represents the computed statistic.
    int exponent{0};
};

/// @brief Rank, numerical accuracy, block and actual fold/refit limits.
/// @ingroup cl_identification
struct LeaveGroupOutOptions {
    /// Relative numerical rank cutoff in each retained training design's
    /// power-of-two column-equilibrated units (also uses a dense roundoff floor).
    double relative_rank_tolerance{1e-12};
    /// Original retained-training relative normal-stationarity tolerance.
    double stationarity_tolerance{1e-10};
    /// Maximum linear refinement attempts per direct/full fit (including an
    /// optional near-exact loss-decreasing correction).
    std::size_t maximum_refinements{3};
    /// Maximum held-group size eligible for the small-block deletion route;
    /// zero disables the shared factor route.
    std::size_t maximum_fast_group_size{64};
    /// Always fit every retained training subset directly.
    bool force_direct_refits{false};
    /// Maximum actual attempted held groups. Zero reports all as unvisited.
    std::size_t maximum_groups{1000000};
    /// Maximum actual direct retained-training refits following fast ineligibility/failure.
    std::size_t maximum_direct_refits{1000000};
    /// Entry budget for each dense matrix, including small deletion blocks.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief One held group's physically verified training fit and predictions.
/// @ingroup cl_identification
struct LeaveGroupOutFold {
    /// User-supplied group identifier.
    std::size_t group{0};
    /// Original held row indices in their input order.
    std::vector<Eigen::Index> held_rows;
    /// Number of retained training observations.
    std::size_t training_rows{0};
    /// Retained training numerical rank, if available.
    Eigen::Index training_rank{0};
    /// Whether retained training numerical rank was resolved.
    bool rank_available{false};
    /// Original-training relative normal-stationarity diagnostic.
    double training_stationarity{std::numeric_limits<double>::infinity()};
    /// Finite physical coefficient estimate from the retained training fit.
    Vector coefficients;
    /// Predictions for the held rows, in observed row units.
    Vector predictions;
    /// Held observations minus actual predictions, rounded to binary64.
    Vector residuals;
    /// PRESS computed from represented exponent-separated held residuals.
    GroupCrossValidationValue squared_error;
    /// A shared-factor small-block deletion was attempted.
    bool fast_attempted{false};
    /// The fast deleted fit met its rank/range/original training checks.
    bool used_fast{false};
    /// A direct retained-training refit was attempted.
    bool direct_refit{false};
    /// Actual bounded refinement attempts in a direct retained training fit.
    std::size_t refinement_attempts{0};
    /// Fold outcome (unvisited defaults to max_iterations).
    NumericalStatus status{NumericalStatus::max_iterations};
    /// Explanation of an unresolved fold.
    std::string message;
    /// @return True when a full-rank certified fit and all held predictions are available.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Grouped cross-validation results and actual search budget diagnostics.
/// @ingroup cl_identification
struct LeaveGroupOutResult {
    /// Fold reports in order of first appearance of the group identifier.
    std::vector<LeaveGroupOutFold> folds;
    /// Predictions in original row order, NaN for incomplete folds.
    Vector predictions;
    /// Observed minus prediction in original row order, NaN for incomplete folds.
    Vector residuals;
    /// Signed residual fractions in original row order, NaN for incomplete folds.
    Vector residual_fractions;
    /// Binary residual exponents in original row order.
    Eigen::VectorXi residual_exponents;
    /// PRESS over completed held predictions only (inspect total coverage).
    GroupCrossValidationValue squared_error;
    /// Root mean squared held prediction error over completed predictions only.
    GroupCrossValidationValue root_mean_squared_error;
    /// Count of completed held predictions, at most the number of input rows.
    std::size_t completed_predictions{0};
    /// Actual group attempts, including unresolved folds.
    std::size_t groups_attempted{0};
    /// Actual fast small-group deletion attempts.
    std::size_t fast_attempts{0};
    /// Successfully certified fast folds.
    std::size_t fast_folds{0};
    /// Actual direct training refits following fallback or explicit selection.
    std::size_t direct_refits{0};
    /// Actual bounded refinement attempts for the shared full-data fit.
    std::size_t shared_fit_refinements{0};
    /// Overall status: success requires coverage of all held groups.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// @return True when every held prediction is available from a certified full-rank fit.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Refit a linear least-squares model while holding out each supplied group.
/// @details Singleton groups give ordinary leave-one-out. A shared direct
/// QR factor yields an algebraic small-held-block deletion candidate when rank,
/// conditioning and training-specific column unit screens permit. Every
/// accepted fold is checked against the actual retained training rows and
/// held prediction equations. Ambiguous/wide/ill-conditioned deletions use
/// direct QR/SVD refits; unresolved numerical rank receives no prediction.
/// Groups may contain temporal blocks but ordinary group deletion can use
/// observations after the held block. It is not chronological forecasting or
/// automatic validation of independence between groups.
/// @param design Finite nonempty n-by-p design, in physical parameter units.
/// @param observations Finite n-vector of observed responses.
/// @param groups Exactly n group identifiers; at least two distinct groups.
/// @param options Rank, original-training certificate and actual group/refit/workspace limits.
/// @return Predictions, held errors, per-fold validity and aggregate covered PRESS/RMSE.
/// @throws std::invalid_argument On invalid inputs or options.
/// @throws std::length_error If a required workspace exceeds its entry cap.
/// @ingroup cl_identification
LeaveGroupOutResult cross_validate_leave_group_out(const Matrix& design,const Vector& observations,
    const std::vector<std::size_t>& groups,const LeaveGroupOutOptions& options={});

} // namespace control_library

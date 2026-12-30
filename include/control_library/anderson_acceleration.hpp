/// @file
/// @brief Safeguarded Jacobian-free Anderson acceleration for fixed points.
/// @ingroup cl_optimization
#pragma once

#include <control_library/differentiation.hpp>

#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Accuracy, bounded multisecant history and evaluation budgets.
/// @ingroup cl_optimization
struct AndersonAccelerationOptions {
    /// Maximum accepted iterations (zero checks the initial point only).
    std::size_t maximum_iterations{500};
    /// Maximum actual map calls, including the initial point and rejected trials.
    std::size_t maximum_evaluations{1500};
    /// Maximum fallback damping trials per iteration.
    std::size_t maximum_backtracking_trials{32};
    /// Maximum accepted secant history (capped by the map dimension).
    /// Zero disables acceleration and uses safeguarded damped Picard.
    std::size_t history_depth{6};
    /// Absolute componentwise scaled fixed-point residual tolerance.
    double residual_tolerance{1e-10};
    /// Positive finite residual scales; empty specifies unit scales.
    Vector residual_scales;
    /// Relaxation of damped map, in (0,1].
    double damping{1.};
    /// A non-root accelerated trial must strictly reduce the infinity norm
    /// and have norm <= this fraction of the current norm, in (0,1].
    double acceptance_factor{1.};
    /// Relative SVD cutoff of the normalized secant-residual matrix, in [0,1).
    /// -1 selects a dimension-aware default.
    double rank_tolerance{-1.};
    /// Maximum absolute multisecant coefficient. Excessive extrapolations
    /// are discarded rather than clipped.
    double coefficient_limit{1e6};
};

/// @brief Accepted iterate, directly evaluated residual and acceleration diagnostics.
/// @ingroup cl_optimization
struct AndersonAccelerationResult {
    /// Last accepted point (initial point if its evaluation failed).
    Vector solution;
    /// Actual, finite callback output at the returned point, if evaluated.
    Vector map_value;
    /// Rounded original residual map_value - solution (may contain infinities
    /// if a physical residual difference is outside double range).
    Vector residual;
    /// Approximate scaled infinity norm; may overflow to infinity or underflow
    /// to zero. The success status uses direct physical component checks.
    double scaled_residual_norm{std::numeric_limits<double>::infinity()};
    /// Success only if every physical fixed-point residual meets its bound.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Accepted updates after the initial point.
    std::size_t iterations{0};
    /// Actual callback evaluations, including rejected trials.
    std::size_t evaluations{0};
    /// Accepted Anderson updates.
    std::size_t accelerated_steps{0};
    /// Accepted damped Picard updates (including fallback).
    std::size_t picard_steps{0};
    /// Unsuccessful Anderson proposals or unusable multisecant systems.
    std::size_t rejected_accelerations{0};
    /// Discarded multisecant histories after rejected acceleration.
    std::size_t restarts{0};
    /// Attempted normalized SVD factorizations.
    std::size_t factorizations{0};
    /// Multisecant systems with retained rank below column count, including
    /// all-zero residual differences.
    std::size_t rank_deficient_histories{0};
    /// Last retained rank (zero before any factorization).
    Eigen::Index last_rank{0};
    /// Callback trials rejected for invalid evaluation or inadequate decrease;
    /// a stricter acceleration rejection may later be reused as Picard.
    /// Does not count rejected candidates that were never evaluated.
    std::size_t rejected_evaluations{0};

    /// @return True only when the original fixed-point residual meets tolerance.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/// @brief Seek a fixed point G(x)=x of a deterministic vector-valued map.
/// @details Type-II Anderson multisecant proposals solve a small rank-aware
/// least-squares problem in scaled residual coordinates, without normal
/// equations or a map Jacobian. Every proposal uses a new map evaluation.
/// An unusable/rejected proposal restarts history and tries damped Picard
/// with residual-decrease backtracking. The method is local; neither
/// existence, uniqueness nor convergence is guaranteed for a general map.
/// Domain errors, NonfiniteEvaluation and nonfinite callback values reject a
/// trial. Other callback exceptions propagate. Incorrect dimensions throw.
/// @param map Deterministic map with equal input and output dimension.
/// @param initial Finite nonempty initial vector.
/// @param options History, accuracy, damping and call limits.
/// @return Last accepted point and actual map output. Check status before use.
/// @throws std::invalid_argument For invalid inputs/options or callback dimensions.
/// @ingroup cl_optimization
AndersonAccelerationResult solve_fixed_point_anderson(
    const VectorMap& map, const Vector& initial,
    const AndersonAccelerationOptions& options = {});

} // namespace control_library

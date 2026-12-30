/// @file
/// @brief One-coordinate nonlinear least-squares profile diagnostics.
/// @ingroup cl_identification
#pragma once

#include <control_library/optimization.hpp>
#include <cstddef>
#include <limits>
#include <vector>

namespace control_library {

/// @brief Rounded binary64 sum and signed exponent-separated representation.
/// @ingroup cl_identification
struct ProfileScaledSum {
    /// Sum rounded to binary64; may overflow to infinity or underflow to zero.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Signed normalized fraction, zero for an exactly zero sum; NaN if unavailable.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent: fraction * 2^exponent represents the same sum.
    int exponent{0};
};

/// @brief Settings for finite-grid profiling and local nuisance optimization.
/// @ingroup cl_identification
struct LeastSquaresProfileOptions {
    /// Local LM settings applied only to free nuisance coordinates.
    NonlinearLeastSquaresOptions nuisance;
    /// Warm-start each side of the sorted grid independently from the previous
    /// certified stationary candidate on that side.
    bool warm_start{true};
    /// Also try the original reference as a cold start when it differs from
    /// the warm start. Even if false, the cold reference is tried after a
    /// failed warm attempt. Additional supplied starts are always attempted.
    bool always_try_reference{false};
    /// Maximum actual residual plus Jacobian callback calls across profiling,
    /// including the reference residual and rejected/invalid evaluations.
    std::size_t maximum_callback_evaluations{100000};
    /// Maximum actual residual plus Jacobian callbacks at any one grid point,
    /// across all its starts. Cached evaluations incur no callback charge.
    std::size_t maximum_point_callback_evaluations{1000};
};

/// @brief Best directly evaluated candidate and local work diagnostics at a fixed value.
/// @ingroup cl_identification
struct LeastSquaresProfilePoint {
    /// Exactly constrained physical parameter value at this grid point.
    double fixed_value{0.0};
    /// Best finite directly evaluated candidate in full original coordinates.
    Vector parameters;
    /// Actual residual sum of squares at the best candidate (not half RSS).
    ProfileScaledSum sum_squares;
    /// Signed actual RSS difference relative to the supplied reference residual,
    /// accumulated before rounding either total.
    ProfileScaledSum delta_sum_squares;
    /// Infinity norm of the represented nuisance gradient of half RSS.
    double nuisance_gradient_norm{std::numeric_limits<double>::infinity()};
    /// The point has at least one finite residual evaluation.
    bool has_evaluation{false};
    /// The selected candidate satisfies the requested original nuisance-gradient
    /// tolerance; does not establish a local or global minimum.
    bool stationary{false};
    /// Every chosen start was attempted to a local termination without callback
    /// budget interruption. May still contain failed or invalid starts.
    bool search_complete{false};
    /// A callback budget prevented a further requested evaluation.
    bool budget_exhausted{false};
    /// Actual residual callback invocations at this grid value.
    std::size_t residual_evaluations{0};
    /// Actual Jacobian callback invocations at this grid value.
    std::size_t jacobian_evaluations{0};
    /// Domain-invalid or nonfinite callback invocations.
    std::size_t invalid_evaluations{0};
    /// Number of distinct attempted nuisance starts.
    std::size_t starts_attempted{0};
    /// Attempts ending with a certified stationary candidate.
    std::size_t starts_stationary{0};
    /// Attempts without any finite residual evaluation.
    std::size_t starts_invalid{0};
    /// Attempts with a finite but unresolved candidate.
    std::size_t starts_unresolved{0};
    /// Work/stationarity outcome for the selected candidate, not an optimality claim.
    NumericalStatus status{NumericalStatus::max_iterations};
    /// @return True when search completed and the best directly evaluated candidate is stationary.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Finite-grid profile and the actual supplied reference evaluation.
/// @ingroup cl_identification
struct LeastSquaresProfileResult {
    /// Supplied reference parameters (not implicitly optimized).
    Vector reference_parameters;
    /// Actual RSS at the supplied reference.
    ProfileScaledSum reference_sum_squares;
    /// Whether a finite reference residual was obtained.
    bool reference_available{false};
    /// Results in original strictly increasing grid order, including unvisited points.
    std::vector<LeastSquaresProfilePoint> points;
    /// Total actual residual callbacks including the supplied reference.
    std::size_t residual_evaluations{0};
    /// Total actual Jacobian callbacks.
    std::size_t jacobian_evaluations{0};
    /// Total domain-invalid or nonfinite callbacks.
    std::size_t invalid_evaluations{0};
    /// Number of points satisfying their work/stationarity criterion.
    std::size_t completed_points{0};
    /// Overall outcome, success only when every grid point completes.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// @return True when all finite-grid searches reached their stated criterion.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Reoptimize all nuisance coordinates at each fixed value of one parameter.
/// @details Uses the supplied reference and independent outward warm continuation
/// on either side of its fixed coordinate, optionally additional nuisance starts.
/// The result is a sampled, locally searched profile, not a global profile or
/// automatic confidence region. Lower residual sums from unresolved starts are
/// retained and marked, never discarded in favor of a worse stationary point.
/// The reference is evaluated as supplied; negative RSS differences are valid.
/// Residual and analytic Jacobian must be deterministic and in the same fixed
/// observation units. For likelihood interpretation, callers may prewhiten
/// with a known, parameter-independent Gaussian covariance.
/// @param problem Residual and analytic Jacobian (Jacobian required if nuisance coordinates exist).
/// @param reference Finite nonempty full reference parameter vector.
/// @param fixed_coordinate Coordinate index held exactly at each grid value.
/// @param grid Finite nonempty, strictly increasing vector of profile values.
/// @param additional_starts Optional matrix with one full starting vector per column;
/// its fixed-coordinate row is ignored. Finite, with the same row count as reference.
/// @param options Local LM, continuation and actual callback limits.
/// @return Best evaluated candidates and signed profile differences, with per-point validity/status.
/// @throws std::invalid_argument On malformed inputs or callback shapes; domain_error and
/// NonfiniteEvaluation denote invalid evaluations; other callback exceptions propagate.
/// @ingroup cl_identification
LeastSquaresProfileResult profile_nonlinear_least_squares(
    const LeastSquaresProblem& problem,const Vector& reference,Eigen::Index fixed_coordinate,
    const Vector& grid,const Matrix& additional_starts={},const LeastSquaresProfileOptions& options={});

} // namespace control_library

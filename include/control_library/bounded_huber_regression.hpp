/// @file
/// @brief Box-constrained convex Huber linear regression.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Original Huber objective and exponent-separated value.
/// @ingroup cl_identification
struct BoundedHuberObjective {
    /// Rounded original standardized objective; may exceed binary64 range.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Nonnegative normalized binary fraction, NaN if unavailable.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent: fraction * 2^exponent represents the computed objective.
    int exponent{0};
};

/// @brief Loss, bound KKT and iteratively reweighted least-squares work settings.
/// @ingroup cl_identification
struct BoundedHuberOptions {
    /// Positive transition threshold of Huber loss in standardized residual units.
    double delta{1.345};
    /// Optional positive standard deviations in original observation units, one per row.
    /// Empty selects unit deviations. No correlated observation weighting is inferred.
    Vector observation_scale;
    /// Finite box-feasible starting point; empty projects zero onto bounds.
    Vector initial;
    /// Original componentwise clipped-score box-KKT relative tolerance in (0,1).
    double relative_kkt_tolerance{1e-8};
    /// Complementary absolute KKT tolerance in standardized column-norm
    /// coordinates (|violating gradient_j| / ||A_j / sigma||_2).
    /// Both this and the original relative criterion must be met.
    double scaled_gradient_tolerance{1e-8};
    /// Inner BVLS componentwise squared-surrogate KKT tolerance in (0,1).
    double inner_relative_kkt_tolerance{1e-11};
    /// Relative rank cutoff for inner column-equilibrated QR/SVD and raw design diagnostic.
    double relative_rank_tolerance{1e-12};
    /// Warm-start each inner weighted fit from the accepted feasible coefficient vector.
    bool warm_start{true};
    /// Maximum outer weighted-fit attempts (zero verifies only the initial point).
    std::size_t maximum_iterations{200};
    /// Maximum actual evaluated Huber candidates including the initial point.
    std::size_t maximum_objective_evaluations{2048};
    /// Maximum total actual inner BVLS passive solves across all outer attempts.
    std::size_t maximum_passive_solves{20000};
    /// Maximum passive solves in any one inner BVLS fit.
    std::size_t maximum_inner_passive_solves{1000};
    /// Maximum corrective refinements per existing inner BVLS factorization.
    std::size_t maximum_inner_refinements{4};
    /// Try a feasible diagonal-curvature coordinate step when a certified
    /// inner surrogate fit cannot make a verified Huber decrease, using the
    /// original clipped gradient (and the same actual-loss acceptance).
    bool coordinate_fallback{true};
    /// Maximum extra feasible half-step trials for each proposal.
    std::size_t maximum_backtracking{32};
    /// Entry budget for each working design/rank matrix.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief Last accepted physically feasible robust fit and actual work diagnostics.
/// @ingroup cl_identification
struct BoundedHuberResult {
    /// Last accepted original-coordinate feasible parameters (also on nonconvergence).
    Vector coefficients;
    /// Original represented residual design*c-observations, rounded to binary64;
    /// genuinely out-of-range entries may be infinite.
    Vector residual;
    /// Standardized residuals, rounded to binary64; may exceed its range.
    Vector standardized_residual;
    /// Original Huber objective, with scaled representation when necessary.
    BoundedHuberObjective objective;
    /// Componentwise normalized physical clipped-score box KKT diagnostic.
    double relative_kkt{std::numeric_limits<double>::infinity()};
    /// Maximum violating original clipped-score gradient divided by its
    /// standardized regressor column norm; independent of coefficient units.
    double scaled_gradient_kkt{std::numeric_limits<double>::infinity()};
    /// Raw design column-equilibrated numerical rank, not unique robust identifiability.
    Eigen::Index data_rank{0};
    /// Whether this raw design numerical rank was determined.
    bool rank_available{false};
    /// Number of standardized residuals outside the quadratic region at the accepted point.
    std::size_t clipped_rows{0};
    /// Actual outer weighted-fit attempts.
    std::size_t iterations{0};
    /// Accepted coefficient updates.
    std::size_t accepted_updates{0};
    /// Actual evaluated Huber candidates, including the initial point and failed/backtracked trials.
    std::size_t objective_evaluations{0};
    /// Actual extra half-step trials.
    std::size_t backtracking_trials{0};
    /// Actual original-gradient coordinate fallback proposals.
    std::size_t coordinate_fallback_attempts{0};
    /// Accepted coordinate fallback updates.
    std::size_t coordinate_fallback_updates{0};
    /// Total actual inner BVLS passive solves.
    std::size_t passive_solves{0};
    /// Total attempted inner QR factorizations.
    std::size_t qr_factorizations{0};
    /// Total attempted inner SVD factorizations.
    std::size_t svd_factorizations{0};
    /// Total additional inner corrective refinements.
    std::size_t inner_refinements{0};
    /// Numerical work/physical KKT outcome; success is a finite-tolerance criterion,
    /// not proof of exact optimum or uniqueness.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of incomplete convergence, certificate or range.
    std::string message;
    /// @return True when original physical bound feasibility and clipped-score KKT passed.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Minimize sum of standardized Huber residual losses subject to coefficient bounds.
/// @details Uses majorizing iteratively reweighted box least squares, an actual
/// signed Huber loss-decrease check, feasible backtracking when needed and an
/// original clipped-score componentwise box-KKT criterion. The model/loss/box
/// are convex; rank-deficiency and clipped-flat directions can make minimizers
/// nonunique. No Gaussian covariance estimate or clinical interpretation is inferred.
/// @param design Finite nonempty m-by-n regression design.
/// @param observations Finite m-vector of measured values.
/// @param lower Lower bounds (finite or negative infinity), empty for none.
/// @param upper Upper bounds (finite or positive infinity), empty for none.
/// @param options Huber threshold, independent observation scales, work and KKT limits.
/// @return Last accepted feasible parameters and original objective/KKT/work result.
/// @throws std::invalid_argument On invalid bounds, dimensions or settings.
/// @throws std::length_error If a required design exceeds the entry limit.
/// @ingroup cl_identification
BoundedHuberResult solve_bounded_huber_regression(const Matrix& design,const Vector& observations,
    const Vector& lower={},const Vector& upper={},const BoundedHuberOptions& options={});

} // namespace control_library

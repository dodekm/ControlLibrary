/// @file
/// @brief Feasible damped Gauss-Newton for box-constrained nonlinear least squares.
/// @ingroup cl_optimization
#pragma once

#include <control_library/optimization.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Nonnegative objective with retained binary exponent.
struct BoxNonlinearLeastSquaresQuantity {
    /// Rounded binary64 magnitude, possibly zero or infinite outside display range.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Normalized binary fraction, NaN if unavailable.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent; fraction * 2^exponent represents the computed magnitude.
    int exponent{};
};

/// @brief Box-constrained least-squares damping and actual work settings.
struct BoxNonlinearLeastSquaresOptions {
    /// Positive physical changes per scaled step coordinate; empty selects all ones.
    Vector parameter_scales;
    /// Absolute projected column-normalized gradient tolerance (in residual units).
    double scaled_gradient_tolerance{1e-8};
    /// Dimensionless initial damping multiplier of squared scaled-Jacobian maximum entry.
    double initial_damping{1e-3};
    /// Positive minimum damping.
    double minimum_damping{1e-18};
    /// Positive maximum damping.
    double maximum_damping{1e18};
    /// Relative rank cutoff for inner bounded linear least squares.
    double inner_relative_rank_tolerance{1e-12};
    /// Relative original-data KKT tolerance for inner bounded linear least squares.
    double inner_relative_kkt_tolerance{1e-10};
    /// Maximum passive-set solve attempts per damped subproblem.
    std::size_t maximum_inner_passive_solves{1000};
    /// Maximum actual passive-set solve attempts across all subproblems.
    std::size_t maximum_total_passive_solves{100000};
    /// Maximum actual trial attempts, including unresolved model proposals.
    std::size_t maximum_trials{200};
    /// Maximum actual residual callback calls (initial, finite and rejected trials).
    std::size_t maximum_residual_evaluations{201};
    /// Maximum actual accepted-point analytic Jacobian callback calls.
    std::size_t maximum_jacobian_evaluations{201};
    /// Reuse a feasible previous step as inner BVLS warm start at a rejected unchanged iterate.
    bool warm_start_inner{true};
    /// Try a feasible original-gradient coordinate proposal if the damped model cannot progress.
    bool coordinate_fallback{true};
    /// Entry limit for each dense matrix, including the augmented damped design.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief Last accepted feasible point and original first-order diagnostics.
struct BoxNonlinearLeastSquaresResult {
    /// Last accepted physical box-feasible parameter vector.
    Vector solution;
    /// Residual at that point, empty if initial evaluation was unavailable.
    Vector residual;
    /// True original half squared residual sum at the accepted point.
    BoxNonlinearLeastSquaresQuantity objective;
    /// Maximum box-violating gradient divided by its Jacobian column norm (residual units).
    double scaled_gradient{std::numeric_limits<double>::infinity()};
    /// Maximum relative box-violating gradient versus sum of absolute column-residual products.
    double relative_gradient{std::numeric_limits<double>::infinity()};
    /// Current dimensionless damping.
    double damping{std::numeric_limits<double>::quiet_NaN()};
    /// Actual trial attempts.
    std::size_t trials{};
    /// Actual accepted strict objective decreases.
    std::size_t accepted_steps{};
    /// Actual rejected trials with nonfinite residual or typed NonfiniteEvaluation.
    std::size_t nonfinite_trials{};
    /// Actual residual callback calls.
    std::size_t residual_evaluations{};
    /// Actual accepted-point analytic Jacobian callback calls.
    std::size_t jacobian_evaluations{};
    /// Actual trials after the first at an unchanged accepted Jacobian.
    std::size_t reused_linearization_trials{};
    /// Actual bounded linear subproblem calls.
    std::size_t inner_solves{};
    /// Actual inner calls initialized from a preceding rejected feasible step.
    std::size_t inner_warm_starts{};
    /// Actual passive-set solves in all bounded subproblems.
    std::size_t passive_solves{};
    /// Actual inner QR factorization attempts.
    std::size_t qr_factorizations{};
    /// Actual inner SVD factorization attempts.
    std::size_t svd_factorizations{};
    /// Actual original-gradient coordinate fallback proposals attempted.
    std::size_t coordinate_fallbacks{};
    /// Local original-data stationarity or incomplete numerical/work outcome.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic for incomplete results.
    std::string message;
    /// @return True when original first-order box stationarity is resolved.
    bool complete()const noexcept{return status==NumericalStatus::success;}
};

/// @brief Solve box-constrained nonlinear least squares with feasible damped Gauss-Newton steps.
/// @details Minimizes half the squared residual norm over the supplied componentwise bounds.
/// Requires an analytic Jacobian callback; neither residual nor Jacobian is evaluated outside
/// the physical box. Rejected steps reuse the accepted Jacobian. Every accepted step must
/// strictly reduce the actual represented residual cost, even when total costs round to a tie.
/// Success is original box first-order stationarity, not a guarantee of local/global
/// minimality, identifiability or second-order sufficiency. A trial residual reporting
/// NonfiniteEvaluation is rejected like a nonfinite returned residual. Initial/accepted
/// nonfinite evaluations give numerical failure; malformed dimensions and other exceptions
/// propagate as specified.
/// @param problem Residual and required analytic Jacobian callbacks in physical coordinates.
/// @param initial Finite physical box-feasible initial point.
/// @param lower Lower bounds (finite or negative infinity), empty for none.
/// @param upper Upper bounds (finite or positive infinity), empty for none.
/// @param options Scaling, damping and actual-work settings.
/// @return Last accepted feasible point, true objective and original first-order diagnostics.
/// @throws std::invalid_argument For invalid problem/settings/bounds, initial point or callback dimensions.
/// @throws std::length_error If a required dense workspace exceeds its cap.
/// @ingroup cl_optimization
BoxNonlinearLeastSquaresResult solve_box_nonlinear_least_squares(
    const LeastSquaresProblem& problem,const Vector& initial,const Vector& lower={},
    const Vector& upper={},const BoxNonlinearLeastSquaresOptions& options={});

} // namespace control_library

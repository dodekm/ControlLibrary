/// @file
/// @brief Safeguarded Newton root finding for square systems with analytic Jacobians.
/// @ingroup cl_optimization
#pragma once

#include <control_library/differentiation.hpp>

#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Accuracy, scaling, linear factorization and line-search settings.
/// @ingroup cl_optimization
struct NonlinearSystemNewtonOptions {
    /// Maximum accepted iterations (zero checks the initial residual only).
    std::size_t maximum_iterations{100};
    /// Maximum combined value/Jacobian callback calls, including the initial point.
    std::size_t maximum_evaluations{600};
    /// Maximum backtracking proposals per Newton or fallback direction.
    std::size_t maximum_line_search_trials{64};
    /// Absolute infinity-norm tolerance for componentwise scaled residuals.
    double residual_tolerance{1e-10};
    /// Positive finite residual scales; empty specifies unit scales. Success
    /// requires abs(F_i) <= residual_tolerance * residual_scales(i).
    Vector residual_scales;
    /// Sufficient-decrease fraction strictly between zero and one.
    double armijo_coefficient{1e-4};
    /// Relative SVD singular-value cutoff of the equilibrated Jacobian in
    /// [0,1), or -1 for the default. Explicit cutoffs select the SVD route.
    double rank_tolerance{-1.};
    /// Always use SVD, rather than trying a verified exact-diagonal solve or
    /// well-conditioned full-rank pivoted QR before falling back to rank-revealing SVD.
    bool force_svd{false};
};

/// @brief Last accepted point, actual residual and linear-step diagnostics.
/// @ingroup cl_optimization
struct NonlinearSystemNewtonResult {
    /// Last accepted point (initial point if its evaluation failed).
    Vector solution;
    /// Actual, unscaled equation residual at the returned point, if evaluated.
    Vector residual;
    /// Infinity norm of the componentwise scaled residual.
    double scaled_residual_norm{std::numeric_limits<double>::infinity()};
    /// Numerical rank at the last linearized solve, not necessarily at the
    /// final accepted point. Zero if no linearized solve was completed.
    Eigen::Index last_linear_rank{0};
    /// Success, budget limit, stalling, or numerical failure.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Accepted nonlinear updates after the initial point.
    std::size_t iterations{0};
    /// Total combined callback evaluations, including rejected trials.
    std::size_t evaluations{0};
    /// Attempted pivoted QR factorizations (including SVD fallback cases).
    std::size_t qr_factorizations{0};
    /// Attempted singular-value decompositions.
    std::size_t svd_factorizations{0};
    /// Attempts with a scaled residual-merit gradient fallback direction.
    std::size_t gradient_fallbacks{0};

    /// @return True only when the componentwise equation-residual test passed.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Seek F(x)=0 for a square smooth real system with an analytic Jacobian.
/// @details Newton steps use power-of-two column equilibration and rank-aware
/// linear algebra. A rank-deficient step is minimum norm in the equilibrated
/// coordinates for the retained singular directions. A merit line search
/// safeguards original-coordinate trials, with one descent-gradient fallback
/// if the Newton direction is unsuitable. Success requires componentwise
/// residual accuracy; a stationary nonzero least-squares residual is not a root.
/// Callback std::domain_error, NonfiniteEvaluation, and nonfinite values/Jacobians reject a trial;
/// other callback exceptions propagate. Incorrect dimensions throw.
/// @param function Deterministic joint residual and analytic Jacobian callback.
/// @param initial Finite nonempty initial decision vector.
/// @param options Residual scales, rank cutoff, tolerances and budgets.
/// @return Last accepted point and actual residual. Inspect status before use.
/// @throws std::invalid_argument For invalid inputs, options or callback dimensions.
/// @ingroup cl_optimization
NonlinearSystemNewtonResult solve_nonlinear_system_newton(
    const std::function<ValueJacobian(const Vector&)>& function,
    const Vector& initial, const NonlinearSystemNewtonOptions& options = {});

} // namespace control_library

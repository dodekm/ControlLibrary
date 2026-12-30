/// @file
/// @brief Proximal-gradient minimization of smooth functions with weighted L1 regularization.
/// @ingroup cl_optimization
#pragma once

#include <control_library/nonlinear_program.hpp>

#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Accuracy, scaling, spectral step and line-search settings.
/// @ingroup cl_optimization
struct L1ProximalGradientOptions {
    /// Maximum accepted iterations (zero checks the initial stationarity only).
    std::size_t maximum_iterations{1000};
    /// Maximum smooth value/gradient calls, including the initial point.
    std::size_t maximum_evaluations{6000};
    /// Maximum proximal step-size proposals per accepted update.
    std::size_t maximum_line_search_trials{64};
    /// Absolute infinity-norm tolerance for the original-coordinate subgradient residual.
    double stationarity_tolerance{1e-8};
    /// Positive initial step within [minimum_step, maximum_step].
    double initial_step{1.};
    /// Smallest positive step scale and spectral estimate.
    double minimum_step{1e-20};
    /// Largest finite step scale and spectral estimate.
    double maximum_step{1e20};
    /// Composite sufficient-decrease fraction strictly between zero and one.
    double armijo_coefficient{1e-4};
    /// Alternate safeguarded Barzilai-Borwein steps after accepted iterates.
    /// False starts each iteration from initial_step, with the same line search.
    bool use_spectral_step{true};
    /// Optional positive finite diagonal inverse-curvature scale. Empty is
    /// the identity. Penalty and stationarity are always in original units.
    Vector inverse_hessian_diagonal;
};

/// @brief Last accepted parameters, objective and composite stationarity diagnostics.
/// @ingroup cl_optimization
struct L1ProximalGradientResult {
    /// Last accepted parameters (initial parameters if the first evaluation failed).
    Vector solution;
    /// Actual gradient of the smooth objective at the returned point, if evaluated.
    Vector smooth_gradient;
    /// Selected element of the weighted L1 subdifferential minimizing residual magnitude.
    Vector penalty_subgradient;
    /// Actual smooth objective at the returned point, if evaluated.
    double smooth_objective{std::numeric_limits<double>::quiet_NaN()};
    /// Weighted L1 penalty, rounded in original units (+infinity if outside range).
    double l1_penalty{std::numeric_limits<double>::quiet_NaN()};
    /// Composite objective, rounded once from represented data (+infinity if outside range).
    double objective{std::numeric_limits<double>::quiet_NaN()};
    /// Infinity norm of smooth_gradient+penalty_subgradient.
    double stationarity_residual{std::numeric_limits<double>::infinity()};
    /// Success, budget limit, stalling, or numerical failure.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Accepted proximal updates after the initial point.
    std::size_t iterations{0};
    /// Smooth callback calls including rejected evaluations.
    std::size_t evaluations{0};
    /// Number of accepted finite spectral step estimates.
    std::size_t spectral_updates{0};
    /// Number of unsuitable secant pairs skipped when spectral mode is enabled.
    std::size_t skipped_spectral_updates{0};

    /// @return True only when the original-coordinate subgradient test passed.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Minimize f(x)+sum_i penalties_i*abs(x_i) for a differentiable smooth f.
/// @details Uses soft-thresholding, monotone composite Armijo backtracking, and
/// optional spectral steps. Penalty weights may be zero (unpenalized coordinates).
/// Success requires an original-coordinate composite stationarity certificate;
/// a small or rounded-zero proximal displacement is not sufficient. For convex f,
/// the subgradient optimality condition is sufficient for a global optimum;
/// otherwise the solver is local and first-order only. Nonfinite trial values
/// and gradients, std::domain_error and NonfiniteEvaluation reject a trial;
/// other callback exceptions propagate. Incorrect gradient dimensions throw.
/// @param objective Deterministic smooth value/gradient callback, excluding L1 penalty.
/// @param initial Finite nonempty initial decision vector.
/// @param penalties Finite nonnegative per-coordinate L1 weights.
/// @param options Tolerances, scaling, spectral and line-search settings.
/// @return Last accepted point and actual diagnostics. Inspect status before use.
/// @throws std::invalid_argument For invalid dimensions, penalties or options.
/// @ingroup cl_optimization
L1ProximalGradientResult solve_l1_proximal_gradient(
    const std::function<ObjectiveEvaluation(const Vector&)>& objective,
    const Vector& initial, const Vector& penalties, const L1ProximalGradientOptions& options = {});

/// @brief Convenience overload applying one nonnegative penalty to all coordinates.
/// @param objective Smooth value/gradient callback (excluding L1 penalty).
/// @param initial Initial decision vector.
/// @param penalty Nonnegative finite uniform L1 weight.
/// @param options Tolerances, scaling, spectral and line-search settings.
/// @return Last accepted point and composite stationarity diagnostics.
/// @ingroup cl_optimization
L1ProximalGradientResult solve_l1_proximal_gradient(
    const std::function<ObjectiveEvaluation(const Vector&)>& objective,
    const Vector& initial, double penalty, const L1ProximalGradientOptions& options = {});

} // namespace control_library

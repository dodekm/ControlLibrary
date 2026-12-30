/// @file
/// @brief Equality-constrained smooth minimization by the augmented Lagrangian method.
/// @ingroup cl_optimization
#pragma once

#include <control_library/lbfgs.hpp>

#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Smooth objective and equality constraints c(x)=0, with analytic derivatives.
/// @ingroup cl_optimization
struct EqualityConstrainedProblem {
    /// Objective value and original-coordinate gradient.
    std::function<ObjectiveEvaluation(const Vector&)> objective;
    /// Equality residual and original-coordinate Jacobian, with constant row count.
    std::function<ValueJacobian(const Vector&)> equalities;
};

/// @brief Outer method-of-multipliers settings and inner limited-memory optimizer.
/// @ingroup cl_optimization
struct EqualityAugmentedLagrangianOptions {
    /// Maximum completed multiplier updates (zero checks the initial KKT conditions).
    std::size_t maximum_outer_iterations{60};
    /// Maximum calls to the combined physical objective/equality model, including rejected trials.
    std::size_t maximum_evaluations{10000};
    /// Componentwise scaled equality feasibility tolerance.
    double feasibility_tolerance{1e-8};
    /// Absolute original-coordinate Lagrangian gradient infinity-norm tolerance.
    double optimality_tolerance{1e-8};
    /// Positive initial augmented penalty.
    double initial_penalty{1.};
    /// Factor strictly greater than one for increasing the penalty.
    double penalty_growth{10.};
    /// Finite upper penalty bound, at least initial_penalty (equal makes it fixed).
    double maximum_penalty{1e12};
    /// Desired feasibility contraction before retaining the current penalty, in (0,1).
    double feasibility_contraction{.25};
    /// Positive finite equality scales; empty specifies unit scales.
    Vector constraint_scales;
    /// Initial equality multipliers in original physical units; empty specifies zero.
    Vector initial_multipliers;
    /// L-BFGS settings for each unconstrained augmented subproblem. Its gradient
    /// tolerance can be tightened by outer feasibility and optimality tolerances.
    /// Its iteration/evaluation budgets must permit at least one trial.
    LbfgsOptions inner;
};

/// @brief Last completed outer point and physical equality-KKT diagnostics.
/// @ingroup cl_optimization
struct EqualityAugmentedLagrangianResult {
    /// Last completed outer parameters (initial point if its evaluation failed).
    Vector solution;
    /// Actual original-coordinate equality residual at the returned point.
    Vector equalities;
    /// Signed physical equality multipliers for L=f+lambda^T c.
    Vector multipliers;
    /// Original smooth objective at the returned point.
    double objective{std::numeric_limits<double>::quiet_NaN()};
    /// Infinity norm of componentwise scaled equality residuals.
    double feasibility_residual{std::numeric_limits<double>::infinity()};
    /// Original-coordinate infinity norm of gradient f + J^T lambda.
    double stationarity_residual{std::numeric_limits<double>::infinity()};
    /// Current augmented penalty.
    double penalty{std::numeric_limits<double>::quiet_NaN()};
    /// Success, budget exhaustion, stalling, or numerical failure.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Last inner L-BFGS status (numerical_failure until invoked).
    NumericalStatus last_inner_status{NumericalStatus::numerical_failure};
    /// Completed outer multiplier updates.
    std::size_t outer_iterations{0};
    /// Total accepted inner L-BFGS updates.
    std::size_t inner_iterations{0};
    /// Total inner callback evaluations (includes reuse of cached physical data).
    std::size_t inner_evaluations{0};
    /// Actual combined physical objective/equality evaluation attempts.
    std::size_t evaluations{0};
    /// Successful penalty increases.
    std::size_t penalty_updates{0};

    /// @return True only when both equality feasibility and physical stationarity passed.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Solve smooth equality-constrained minimization using augmented Lagrangians.
/// @details Each subproblem is unconstrained and solved by limited-memory BFGS.
/// The method uses scaled equalities and signed multiplier updates, with bounded
/// penalty adaptation. Success requires original-coordinate stationarity at the
/// returned physical multipliers and componentwise equality feasibility. Inner
/// solver convergence, a small step, or a stationary infeasible point is not a
/// certificate of success. This is a local first-order method for equality
/// constraints only, not a global feasibility or second-order minimum test.
/// Nonfinite evaluations, std::domain_error and NonfiniteEvaluation reject a
/// trial; other callback exceptions propagate. Incorrect dimensions throw.
/// @param problem Smooth objective and equality residual/Jacobian callbacks.
/// @param initial Finite nonempty initial decision vector.
/// @param options Outer penalty/scaling/tolerances and inner optimizer settings.
/// @return Last completed outer point, physical multipliers and diagnostics.
/// @throws std::invalid_argument For invalid dimensions or options.
/// @ingroup cl_optimization
EqualityAugmentedLagrangianResult solve_equality_augmented_lagrangian(
    const EqualityConstrainedProblem& problem,const Vector& initial,
    const EqualityAugmentedLagrangianOptions& options = {});

} // namespace control_library

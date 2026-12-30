/// @file
/// @brief Limited-memory BFGS for smooth unconstrained minimization.
/// @ingroup cl_optimization
#pragma once

#include <control_library/nonlinear_program.hpp>

#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Limited-memory quasi-Newton and strong-Wolfe line-search settings.
/// @ingroup cl_optimization
struct LbfgsOptions {
    /// Number of retained curvature pairs, determining O(memory * n) storage.
    std::size_t memory{10};
    /// Accepted outer updates; zero checks the initial point only.
    std::size_t maximum_iterations{500};
    /// Maximum combined value/gradient calls, including the initial point.
    std::size_t maximum_evaluations{3000};
    /// Trial step-length attempts per line search (including nonfinite trials).
    std::size_t maximum_line_search_trials{64};
    /// Absolute infinity norm tolerance for the gradient in original units.
    double gradient_tolerance{1e-8};
    /// Positive nominal initial trial step length; first-order directions are
    /// additionally scaled down if their largest magnitude exceeds one.
    double initial_step{1.};
    double armijo_coefficient{1e-4}; ///< Sufficient-decrease coefficient for the line search.
    double wolfe_coefficient{0.9}; ///< Strong-Wolfe curvature coefficient for the line search.
    /// Optional positive finite diagonal inverse-Hessian seed, retained as
    /// H0 in the two-loop recursion. Empty selects scalar curvature scaling.
    Vector initial_inverse_hessian_diagonal;
};

/// @brief Last accepted point, actual derivatives, and bounded-memory diagnostics.
/// @ingroup cl_optimization
struct LbfgsResult {
    Vector solution; ///< Last accepted iterate.
    Vector gradient; ///< Evaluated gradient at the last accepted iterate.
    double objective{std::numeric_limits<double>::quiet_NaN()}; ///< Evaluated objective at the last accepted iterate.
    double gradient_norm{std::numeric_limits<double>::infinity()}; ///< Infinity norm of the last accepted gradient.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Termination status of the optimizer.
    std::size_t iterations{0}; ///< Accepted outer updates.
    std::size_t evaluations{0}; ///< Combined value/gradient callback calls.
    std::size_t stored_pairs{0}; ///< Curvature pairs retained at termination.
    std::size_t accepted_pairs{0}; ///< Curvature pair updates accepted during optimization.
    std::size_t skipped_pairs{0}; ///< Curvature pair updates rejected during optimization.
    std::size_t history_resets{0}; ///< Times bounded-memory curvature history was reset.

    /// @return True when the accepted gradient meets the success tolerance.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Minimize a smooth real scalar objective using limited-memory BFGS.
/// @details Uses a two-loop recursion without allocating an n-by-n Hessian,
/// positive-curvature updates, a safeguarded bracket/zoom strong-Wolfe line
/// search and a first-order retry when the quasi-Newton direction fails.
/// Success indicates the absolute gradient infinity norm at the last accepted
/// point meets gradient_tolerance. It is not a global or second-order minimum
/// certificate. Step lengths, objective decrease and history do not themselves
/// imply success. Trial points with invalid or nonfinite evaluations are rejected;
/// std::domain_error from a callback denotes a point outside its domain, and
/// a provisional differentiation-wrapper NonfiniteEvaluation also rejects that
/// trial while charging its callback. An initial NonfiniteEvaluation and other
/// callback exceptions propagate. Invalid gradient dimensions throw.
/// @param objective Callback returning the scalar objective and gradient at a given point.
/// @param initial Finite nonempty initial decision vector.
/// @param options Memory, gradient tolerance, line-search and evaluation limits.
/// @return Last accepted iterate and objective/gradient, status and work diagnostics.
/// @throws std::invalid_argument For malformed inputs, options or gradient shapes.
/// @ingroup cl_optimization
LbfgsResult solve_lbfgs(const std::function<ObjectiveEvaluation(const Vector&)>& objective,
                        const Vector& initial, const LbfgsOptions& options = {});

} // namespace control_library

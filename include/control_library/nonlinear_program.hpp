/// @file
/// @brief Dense local sequential quadratic programming with general two-sided bounds.
/// @ingroup cl_optimization

#pragma once

#include <control_library/differentiation.hpp>
#include <control_library/quadratic_program.hpp>

#include <string>

namespace control_library {

/// @brief Objective value and first derivative at a single point.
/// @ingroup cl_optimization
struct ObjectiveEvaluation {
    /// Scalar objective value.
    double value;
    /// Objective gradient in the decision coordinates.
    Vector gradient;
};

/// @brief Smooth nonlinear objective and optional bounded constraint functions.
/// @details Minimize \f$f(x)\f$ subject to variable bounds and \f$\ell\le c(x)\le u\f$ . Equal
/// limits impose an equality. Empty vectors indicate an absent side.
/// @ingroup cl_optimization
struct NonlinearProgram {
    /// Required callback returning the scalar objective and its gradient.
    std::function<ObjectiveEvaluation(const Vector&)> objective;
    /// Optional callback returning constraint values and their Jacobian. The number of rows must
    /// remain fixed.
    std::function<ValueJacobian(const Vector&)> constraints;
    /// Componentwise lower limits on the decision vector.
    Vector lower_variables;
    /// Componentwise upper limits on the decision vector.
    Vector upper_variables;
    /// Lower limits in constraint row order.
    Vector lower_constraints;
    /// Upper limits in constraint row order.
    Vector upper_constraints;
};

/// @brief Iteration budgets, tolerances, and quadratic subproblem settings.
/// @ingroup cl_optimization
struct NonlinearProgramOptions {
    /// Maximum SQP iterations. Zero checks the initial iterate only.
    Eigen::Index maximum_iterations{80};
    /// Maximum backtracking steps per line search.
    Eigen::Index maximum_line_search_steps{24};
    /// Absolute bound-violation tolerance.
    double feasibility_tolerance{1e-6};
    /// Absolute tolerance for stationarity and complementarity.
    double optimality_tolerance{1e-5};
    /// Positive initial weight on maximum constraint violation in the merit function.
    double initial_penalty{10.0};
    /// Settings for the dense QP backend. Its residual tolerances can be tightened by the SQP
    /// solver.
    QuadraticProgramOptions quadratic_program;
};

/// @brief Candidate and local first-order diagnostics from SQP.
/// @ingroup cl_optimization
struct NonlinearProgramResult {
    /// Last accepted decision in original coordinates.
    Vector solution;
    /// Signed multipliers for nonlinear constraints. Upper positive, lower negative, equality
    /// unrestricted.
    Vector constraint_multipliers;
    /// Signed multipliers for variable bounds using the same convention.
    Vector variable_multipliers;
    /// Overall local solver status.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic text for failure or budget termination when available.
    std::string message;
    /// Number of attempted outer updates, excluding the initial evaluation.
    Eigen::Index iterations{0};
    /// Number of joint callback evaluations, including the initial point and rejected trial points.
    Eigen::Index function_evaluations{0};
    /// Objective at the accepted decision if it could be evaluated.
    double objective{0.0};
    /// Largest bound violation after a valid evaluation.
    double feasibility_residual{0.0};
    /// Infinity norm of the Lagrangian gradient, including variable-bound multipliers.
    double stationarity_residual{0.0};
    /// Maximum complementarity error across finite inequality sides.
    double complementarity_residual{0.0};

    /// @brief Check convergence.
    /// @return True if feasibility and first-order optimality tolerances were met.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Solve a smooth constrained problem locally with damped BFGS and a merit line search.
/// @details The solver projects the initial point onto the variable bounds and may reject nonfinite
/// trial evaluations. Successful termination indicates local first-order convergence within
/// tolerances.
/// @param problem Objective, derivatives, and optional constraints and bounds.
/// @param initial Finite, nonempty decision vector prior to projection.
/// @param options SQP settings and inner QP options.
/// @return Last accepted decision and available diagnostics. Check status before interpreting
/// residuals.
/// @throws std::invalid_argument If the problem, options, or callback dimensions are invalid.
/// @ingroup cl_optimization
NonlinearProgramResult solve_nonlinear_program(const NonlinearProgram& problem,
                                               const Vector& initial,
                                               const NonlinearProgramOptions& options = {});

} // namespace control_library

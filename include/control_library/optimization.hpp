/// @file
/// @brief Least squares, recursive estimation, and box-constrained quadratic optimization.
/// @ingroup cl_optimization

#pragma once

#include <control_library/types.hpp>
#include <functional>

namespace control_library {

/// @brief Solution and diagnostics for a linear least-squares problem.
/// @ingroup cl_optimization
struct LeastSquaresResult {
    /// Minimum-norm coefficients for the retained singular directions.
    Vector solution;
    /// Numerical rank of the effective design matrix.
    Eigen::Index rank;
    /// Euclidean residual norm, in weighted coordinates if weights were supplied.
    double residual_norm;
};

/// @brief Solve a linear least-squares problem by singular value decomposition.
/// @param design Finite, nonempty matrix with one row per observation.
/// @param observations Finite observation vector.
/// @param rank_tolerance Relative singular-value cutoff in [0, 1), or -1 for the Eigen default.
/// @return Minimum-norm solution in the retained subspace, numerical rank, and residual norm.
/// @throws std::invalid_argument If the inputs are malformed.
/// @throws std::runtime_error If the decomposition fails or the result is nonfinite.
/// @ingroup cl_optimization
LeastSquaresResult solve_least_squares(const Matrix& design, const Vector& observations,
                                       double rank_tolerance = -1.0);
/// @brief Minimize the weighted sum of squared residuals by row scaling and SVD.
/// @param design Finite, nonempty matrix with one row per observation.
/// @param observations Finite observation vector.
/// @param weights Nonnegative finite weights, one per row. Zero suppresses a row.
/// @param rank_tolerance Relative cutoff for the scaled design matrix, or -1 for the Eigen default.
/// @return Minimum-norm solution and diagnostics in the scaled observation space.
/// @throws std::invalid_argument If the inputs are malformed.
/// @throws std::runtime_error If the scaled decomposition cannot produce finite diagnostics.
/// @ingroup cl_optimization
LeastSquaresResult solve_weighted_least_squares(const Matrix& design, const Vector& observations,
                                                const Vector& weights,
                                                double rank_tolerance = -1.0);

/// @brief Stateful recursive least squares for scalar observations with unit noise variance.
/// @details Each update discounts the accumulated information by the forgetting factor.
/// @ingroup cl_optimization
class RecursiveLeastSquares {
  public:
    /// @brief Initialize the estimate and its covariance.
    /// @param parameters Finite, nonempty initial parameter estimate.
    /// @param covariance Finite symmetric positive-definite parameter covariance.
    /// @param forgetting_factor Information discount in (0, 1] per observation.
    /// @throws std::invalid_argument If the initial estimate, covariance, or factor is invalid.
    RecursiveLeastSquares(Vector parameters, Matrix covariance, double forgetting_factor = 1.0);
    /// @brief Incorporate one observation whose prediction is the regressor dot product with the
    /// parameters.
    /// @param regressor Finite vector in the current parameter coordinates.
    /// @param observation Finite scalar observation.
    /// @return Update status. Numerical failure preserves the previous estimate and covariance.
    /// An unscaled coupled innovation or parameter at risk of cancellation or range loss
    /// replays the represented-gain parameter update using original products.
    /// A finite ordinary coupled two-coordinate result is checked for PSD; invalid rounding is replayed with the determinant form when certifiable, or fails transactionally. A zero-design two-coordinate discount is also checked.
    /// @throws std::invalid_argument On inconsistent dimensions or nonfinite observations or
    /// regressors.
    NumericalStatus update(const Vector& regressor, double observation);
    /// @brief Access the current parameter estimate.
    /// @return The current parameter estimate by const reference.
    const Vector& parameters() const noexcept {
        return parameters_;
    }
    /// @brief Access the current parameter covariance.
    /// @return The current parameter covariance by const reference.
    const Matrix& covariance() const noexcept {
        return covariance_;
    }

  private:
    Vector parameters_;
    Matrix covariance_;
    double forgetting_factor_;
};

/// @brief Residual model for unconstrained nonlinear least squares.
/// @ingroup cl_optimization
struct LeastSquaresProblem {
    /// Residual vector at the supplied parameters. Its size must stay fixed and positive.
    std::function<Vector(const Vector&)> residual;
    /// Optional Jacobian with one row per residual and one column per parameter.
    /// An empty callback selects central differences.
    std::function<Matrix(const Vector&)> jacobian;
};

/// @brief Stopping and damping settings for nonlinear least squares.
/// @ingroup cl_optimization
struct NonlinearLeastSquaresOptions {
    /// Maximum number of trial iterations.
    int max_iterations{150};
    /// Infinity-norm tolerance for the gradient of half the residual sum of squares.
    double gradient_tolerance{1e-8};
    /// Scaled step threshold used to detect a stalled, rejected trial.
    double step_tolerance{1e-10};
    /// Positive initial Levenberg–Marquardt damping.
    double initial_damping{1e-3};
    /// Relative central-difference step used when no Jacobian is supplied.
    double difference_step{1e-5};
};

/// @brief Accepted iterate and termination diagnostics for nonlinear least squares.
/// @ingroup cl_optimization
struct NonlinearLeastSquaresResult {
    /// Last accepted parameter vector.
    Vector solution;
    /// Local convergence, budget exhaustion, stalling, or numerical failure.
    NumericalStatus status;
    /// Number of trial iterations completed before the returned diagnostic.
    int iterations;
    /// Euclidean residual norm at the returned point.
    double residual_norm;
};

/// @brief Minimize half the squared Euclidean norm of a residual vector by damped least squares.
/// @param problem Residual and optional Jacobian callbacks.
/// @param initial Finite, nonempty initial parameter vector.
/// @param options Iteration, damping, and stopping settings.
/// @return Local result at the last accepted parameters. Check status before using the result.
/// @throws std::invalid_argument If the problem, options, or callback output dimensions are
/// invalid.
/// A trial residual reporting NonfiniteEvaluation is rejected like a nonfinite
/// returned residual. Initial and accepted-point derivative exceptions propagate.
/// @ingroup cl_optimization
NonlinearLeastSquaresResult
solve_nonlinear_least_squares(const LeastSquaresProblem& problem, const Vector& initial,
                              const NonlinearLeastSquaresOptions& options = {});

/// @brief Quadratic objective and componentwise bounds.
/// @details The objective is \f$\tfrac12 x^T H x + g^T x\f$.
/// @ingroup cl_optimization
struct BoxQuadraticProblem {
    /// Symmetric positive-definite Hessian.
    Matrix H;
    /// Linear coefficient vector.
    Vector g;
    /// Lower bounds, with negative infinity for an absent limit.
    Vector lower;
    /// Upper bounds, with positive infinity for an absent limit.
    Vector upper;
};

/// @brief Stopping criteria for projected-gradient box optimization.
/// @ingroup cl_optimization
struct BoxQuadraticOptions {
    /// Maximum number of projected updates.
    int max_iterations{5000};
    /// Infinity-norm tolerance for the projected gradient mapping.
    double gradient_tolerance{1e-8};
};

/// @brief Feasible candidate and first-order optimality diagnostic.
/// @ingroup cl_optimization
struct BoxQuadraticResult {
    /// Returned feasible iterate.
    Vector solution;
    /// Optimality reached, budget exhaustion, or numerical failure.
    NumericalStatus status;
    /// Number of projected updates.
    int iterations;
    /// Quadratic objective at the returned iterate.
    double objective;
    /// Infinity norm of the projected gradient mapping.
    double projected_gradient_norm;
};

/// @brief Prepared projected-gradient solver for a fixed positive-definite Hessian and box.
/// @details The solver reuses a step size computed from the extreme Hessian eigenvalues.
/// Exactly diagonal Hessians admit a separable minimization step, checked against
/// the same projected-gradient criterion and iteration budget.
/// @ingroup cl_optimization
class BoxQuadraticSolver {
  public:
    /// @brief Store a fixed Hessian and bounds and compute the step size.
    /// @param hessian Finite symmetric positive-definite Hessian.
    /// @param lower Componentwise lower bound. Use negative infinity for an absent limit.
    /// @param upper Componentwise upper bound. Use positive infinity for an absent limit.
    /// @throws std::invalid_argument If the Hessian or bounds are invalid.
    /// @throws std::runtime_error If the Hessian spectrum or step size cannot be computed.
    BoxQuadraticSolver(Matrix hessian, Vector lower, Vector upper);
    /// @brief Solve with a new linear coefficient while keeping the Hessian and bounds fixed.
    /// @param linear_term Finite linear coefficient vector.
    /// @param initial Initial point, projected into the box. An empty vector starts from zero
    /// before projection.
    /// @param options Projected optimality tolerance and iteration budget.
    /// @return Feasible candidate and its termination diagnostics.
    /// @throws std::invalid_argument If the inputs or stopping options are invalid.
    BoxQuadraticResult solve(const Vector& linear_term, const Vector& initial = {},
                             const BoxQuadraticOptions& options = {}) const;

  private:
    Matrix hessian_;
    Vector lower_;
    Vector upper_;
    double inverse_step_;
};

/// @brief Prepare and solve a single box-constrained quadratic program.
/// @param problem Quadratic objective and bounds.
/// @param initial Initial point, projected into the box. An empty vector starts from zero before
/// projection.
/// @param options Projected optimality tolerance and iteration budget.
/// @return Feasible candidate and its termination diagnostics.
/// @see BoxQuadraticSolver
/// @ingroup cl_optimization
BoxQuadraticResult solve_box_quadratic(const BoxQuadraticProblem& problem,
                                       const Vector& initial = {},
                                       const BoxQuadraticOptions& options = {});

} // namespace control_library

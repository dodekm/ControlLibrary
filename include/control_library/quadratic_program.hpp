/// @file
/// @brief Dense convex quadratic programming with a reusable factorization.
/// @ingroup cl_optimization

#pragma once

#include <control_library/types.hpp>

#include <Eigen/Cholesky>
#include <cstddef>

namespace control_library {

/// @brief Splitting parameters and stopping tolerances for the prepared QP solvers.
/// @ingroup cl_optimization
struct QuadraticProgramOptions {
    /// Positive constraint penalty.
    double rho{0.1};
    /// Positive proximal regularization for the primal update.
    double sigma{1e-6};
    /// Nonnegative absolute residual tolerance in original coordinates.
    double absolute_tolerance{1e-6};
    /// Nonnegative relative residual tolerance. At least one residual tolerance must be positive.
    double relative_tolerance{1e-5};
    /// Maximum number of splitting iterations.
    std::size_t max_iterations{4000};
};

/// @brief Primal and signed dual candidates, termination status and residuals.
/// @ingroup cl_optimization
struct QuadraticProgramResult {
    /// Candidate decision vector in original coordinates.
    Vector primal;
    /// One multiplier per row of A. Positive at an upper bound, negative at a lower bound,
    /// unrestricted for an equality.
    Vector multipliers;
    /// Termination status. Budget exhaustion provides no infeasibility certificate.
    NumericalStatus status;
    /// Number of splitting iterations executed.
    std::size_t iterations;
    /// Infinity norm of the difference between A times the primal candidate and the auxiliary point
    /// in the box.
    double primal_residual;
    /// Infinity norm of the stationarity residual \f$Px+q+A^T y\f$ in the original coordinates.
    double dual_residual;
};

/// @brief Solve dense convex quadratic programs with a fixed Hessian and constraint matrix.
/// @details Minimize \f$\tfrac12 x^T P x + q^T x\f$ subject to \f$\ell\le Ax\le u\f$.
/// The object owns its data and reuses the equilibrated system factorization.
/// @ingroup cl_optimization
class PreparedQuadraticProgram {
  public:
    /// @brief Prepare the fixed matrices for repeated solves.
    /// @param P Finite symmetric positive-semidefinite Hessian.
    /// @param A Finite constraint matrix with one column per decision variable. Use zero rows for
    /// no constraints.
    /// @param options Splitting and stopping settings.
    /// @throws std::invalid_argument If the matrices or options are invalid.
    PreparedQuadraticProgram(Matrix P, Matrix A, QuadraticProgramOptions options = {});

    /// @brief Solve with updated linear objective coefficients and constraint bounds.
    /// @details The multiplier iteration starts at zero on each call.
    /// @param q Finite linear objective coefficients in the original decision coordinates.
    /// @param lower Lower limits for A times the decision vector. Use negative infinity for an
    /// absent limit.
    /// @param upper Upper limits for A times the decision vector. Use positive infinity for an
    /// absent limit.
    /// @param primal_warm_start Optional finite primal guess in the original coordinates. An empty
    /// vector selects zero.
    /// @return Primal and dual candidates and convergence diagnostics.
    /// @throws std::invalid_argument If the vectors or bound ordering are invalid.
    QuadraticProgramResult solve(const Vector& q, const Vector& lower, const Vector& upper,
                                 const Vector& primal_warm_start = Vector{}) const;

  private:
    friend class PreparedSteadyStateTarget;

    // Implicit unbounded identity rows retain their scaling and proximal weight.
    PreparedQuadraticProgram(Matrix P, Matrix A, QuadraticProgramOptions options,
                             Vector unbounded_identity);

    Matrix P_;
    Matrix A_;
    Matrix scaled_P_;
    Matrix scaled_A_;
    Vector column_scale_;
    Vector row_scale_;
    Vector unbounded_identity_penalty_;
    QuadraticProgramOptions options_;
    Eigen::LLT<Matrix> factorization_;
};

} // namespace control_library

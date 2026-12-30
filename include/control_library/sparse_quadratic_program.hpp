/// @file
/// @brief Sparse strictly convex quadratic programming with a reusable factorization.
/// @ingroup cl_optimization

#pragma once

#include <control_library/quadratic_program.hpp>

#include <Eigen/SparseCore>
#include <memory>

namespace control_library {

/// @brief Solve sparse QPs with a fixed positive-definite Hessian and fixed constraint matrix.
/// @details Minimize \f$\tfrac12 x^T P x+q^T x\f$ subject to \f$\ell\le Ax\le u\f$.
/// Copies share immutable problem matrices, scaling, and factorization.
/// With zero constraint rows, solves reuse the unregularized Hessian factor; the direct
/// candidate must pass the same original-coordinate residual checks before acceptance.
/// @ingroup cl_optimization
class PreparedSparseQuadraticProgram {
  public:
    /// @brief Prepare the sparse matrices for repeated solves.
    /// @param P Numerically positive-definite Hessian stored with both symmetric triangles.
    /// @param A Finite sparse constraint matrix with one column per decision variable.
    /// @param options Splitting and stopping settings.
    /// @throws std::invalid_argument If the problem matrices or options are invalid.
    PreparedSparseQuadraticProgram(Eigen::SparseMatrix<double> P, Eigen::SparseMatrix<double> A,
                                   QuadraticProgramOptions options = {});

    /// @brief Solve with updated linear coefficients and bounds and optional warm starts.
    /// @param q Finite linear objective coefficients in the original decision coordinates.
    /// @param lower Lower bounds on A times the decision vector. Use negative infinity to omit a
    /// limit.
    /// @param upper Upper bounds on A times the decision vector. Use positive infinity to omit a
    /// limit.
    /// @param primal_warm_start Optional finite decision vector in original coordinates. Empty
    /// means zero.
    /// @param dual_warm_start Optional signed multipliers in original row coordinates. Empty means
    /// zero.
    /// @return Candidates and residual diagnostics in original coordinates. Budget exhaustion does
    /// not certify infeasibility.
    /// @throws std::invalid_argument If the vectors or bounds are invalid.
    /// @throws std::logic_error If called on a moved-from object.
    QuadraticProgramResult solve(const Vector& q, const Vector& lower, const Vector& upper,
                                 const Vector& primal_warm_start = Vector{},
                                 const Vector& dual_warm_start = Vector{}) const;

  private:
    struct Data;
    std::shared_ptr<const Data> data_;
};

} // namespace control_library

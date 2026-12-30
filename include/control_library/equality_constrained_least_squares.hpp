/// @file
/// @brief Equality-constrained linear least squares with a minimum-norm convention.
/// @ingroup cl_optimization
#pragma once

#include <control_library/types.hpp>
#include <limits>
#include <string>

namespace control_library {

/// @brief Numerical rank and certificate settings for dense constrained least squares.
struct EqualityConstrainedLeastSquaresOptions {
    /// Relative singular-value cutoff on the row-equilibrated equality matrix, in [0,1).
    double constraint_rank_tolerance{1e-12};
    /// Relative singular-value cutoff on the projected design, in [0,1).
    /// A projection-cancellation floor also excludes unresolved numerical modes.
    double objective_rank_tolerance{1e-12};
    /// Maximum componentwise relative error in the original equality equations, in (0,1).
    double feasibility_tolerance{1e-10};
    /// Maximum relative projected-gradient error in every computed free direction, in (0,1).
    double stationarity_tolerance{1e-10};
};

/// @brief Certified fit and numerical rank diagnostics.
struct EqualityConstrainedLeastSquaresResult {
    /// Finite minimizer in the input parameter coordinates. Empty unless successful.
    Vector coefficients;
    /// Physical residual A*x-b, in the original observation units. Empty unless successful.
    Vector residual;
    /// Retained numerical rank of the row-equilibrated equality matrix.
    Eigen::Index constraint_rank{};
    /// Retained numerical rank of the objective restricted to the computed equality null space.
    Eigen::Index reduced_rank{};
    /// True if no free parameter direction remains unconstrained by both retained systems.
    bool numerically_unique{};
    /// Largest original-equation backward error (zero for no equalities).
    double relative_feasibility{std::numeric_limits<double>::infinity()};
    /// Largest projected-gradient backward error (including a fast-path roundoff allowance; zero for no free variables).
    double relative_stationarity{std::numeric_limits<double>::infinity()};
    /// Success requires both original-coordinate numerical certificates.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of a failed fit or an unresolved numerical problem.
    std::string message;
    /// @brief Check whether a certified fit is available.
    /// @return True on success.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/// @brief Minimize 1/2 ||A*x-b||_2^2 subject to C*x=d.
/// @details Uses SVD-based orthogonal null-space elimination, without normal equations.
/// Among minimizers of the retained numerical system it selects the minimum Euclidean
/// norm in the original parameter coordinates; rank-deficiency is not itself a failure.
/// Exact zero objective/equality row counts are allowed (use a `0 x n` matrix).
/// Success certifies the original equations and the projected gradient at the requested
/// relative tolerances, not exact symbolic rank or feasibility for arbitrarily ill-conditioned
/// inputs. Inconsistent zero/duplicate equations are detected explicitly; other unresolved
/// equality systems report numerical failure rather than a universal infeasibility claim.
/// @param design Finite m-by-n objective matrix, n>0.
/// @param observations Finite m-vector of objective observations.
/// @param constraints Finite p-by-n equality matrix.
/// @param targets Finite p-vector of equality targets.
/// @param options Relative rank cutoffs and certificate tolerances.
/// @return Fit, original residual, numerical ranks and backward errors.
/// @throws std::invalid_argument On invalid dimensions, nonfinite data or invalid settings.
EqualityConstrainedLeastSquaresResult solve_equality_constrained_least_squares(
    const Matrix& design, const Vector& observations,
    const Matrix& constraints, const Vector& targets,
    const EqualityConstrainedLeastSquaresOptions& options = {});

} // namespace control_library

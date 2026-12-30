/// @file
/// @brief Active-set nonnegative linear least squares.
/// @ingroup cl_optimization
#pragma once

#include <control_library/types.hpp>
#include <limits>
#include <string>

namespace control_library {

/// @brief Controls for dense nonnegative least-squares fitting.
struct NonnegativeLeastSquaresOptions {
    /// Maximum number of passive-set least-squares solves (including a separable direct solve).
    /// Zero allows only verification of the initial point.
    int maximum_passive_solves{1000};
    /// Relative SVD rank cutoff on positively column-equilibrated passive designs, in [0,1).
    double relative_rank_tolerance{1e-12};
    /// Componentwise normalized physical KKT tolerance, in (0,1).
    double relative_kkt_tolerance{1e-10};
    /// Optional finite feasible warm start; empty starts at zero.
    Vector initial;
};

/// @brief Nonnegative fit, active-set work counts and original-data certificate.
struct NonnegativeLeastSquaresResult {
    /// Nonnegative finite coefficients, in physical parameter units. Empty unless successful.
    Vector coefficients;
    /// Physical residual A*x-b; empty unless successful.
    Vector residual;
    /// Most recent rounded original-data KKT check; includes roundoff allowance if applicable.
    /// At a near-boundary exact physical comparison this rounded report may lie on the
    /// other side of the tolerance; status reflects the certified comparison.
    /// A failed mid-passive solve may precede the next KKT check.
    double relative_kkt{std::numeric_limits<double>::infinity()};
    /// Number of unrestricted passive-set solve attempts (one for a direct separable solve).
    int passive_solves{};
    /// Number of passive SVD factorizations; scalar or disjoint-support solves use none.
    int factorizations{};
    /// Number of passive residual-refinement attempts, reusing an existing factorization.
    int refinements{};
    /// Number of inactive-to-passive admission attempts.
    int activations{};
    /// Number of strictly positive final coefficients, when successful.
    Eigen::Index support_size{};
    /// Outcome; success requires exact represented nonnegativity and the numerical KKT certificate.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic for an incomplete fit.
    std::string message;
    /// @brief Check whether the optimum passed the numerical certificate.
    /// @return True on success.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/// @brief Minimize 1/2 ||A*x-b||_2^2 subject to x_i >= 0.
/// @details A feasible Lawson-Hanson-style active set admits violated bound coordinates,
/// solves unrestricted least squares on its passive support, and shortens the step to
/// the first boundary if a passive coordinate would become nonpositive. Rank-aware
/// SVD works directly with column-equilibrated designs, without forming a dense Gram
/// matrix. Exactly disjoint column support admits independent scalar minimization.
/// Rank deficiency and nonunique solutions are allowed; no uniqueness/minimum-norm
/// convention is asserted. Success checks original-data relative KKT conditions, not
/// mere iteration progress or a rounded projected step. A failed fit returns no
/// coefficient vector, even though its internal accepted iterates are feasible.
/// @param design Finite nonempty m-by-n regression matrix (m,n>0).
/// @param observations Finite m-vector of measured observations.
/// @param options Iteration/rank/KKT settings and optional nonnegative warm start.
/// @return Certified coefficients, original residual, work counters and status.
/// @throws std::invalid_argument On invalid inputs, settings or warm start.
NonnegativeLeastSquaresResult solve_nonnegative_least_squares(
    const Matrix& design, const Vector& observations,
    const NonnegativeLeastSquaresOptions& options = {});

} // namespace control_library

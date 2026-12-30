#pragma once

/// @file
/// @brief Continuous-time Lyapunov equation solution.
/// @ingroup cl_modeling

#include <control_library/types.hpp>

namespace control_library {

/// Numerical solution of A X + X A^T + Q = 0 for a Hurwitz A.
struct ContinuousLyapunovResult {
    Matrix solution; ///< Symmetric solution in the original coordinates.
    double spectral_abscissa{}; ///< Largest computed real part of an eigenvalue of A.
    /// Independently recomputed relative equation residual. The measure is
    /// componentwise for exact diagonal/triangular blocks (compare each
    /// diagonal action with its independently summed forcing and strictly
    /// triangular coupling terms) and the Frobenius normwise backward
    /// residual ||AX+XA^T+Q||/(2||A||*||X||+||Q||) for general coupled blocks;
    /// the maximum among independent blocks is reported.
    double relative_residual{};
};

/// @brief Solve the continuous-time Lyapunov equation A X + X A^T + Q = 0.
/// @param dynamics Nonempty finite real square, strictly Hurwitz matrix A.
/// @param forcing Finite symmetric Q with the dimensions of A. May be indefinite.
/// @return Symmetric numerical solution and stability/residual diagnostics.
/// @note For reachability Gramians supply Q=B*B^T. For observability use A^T
/// and Q=C^T*C. The residual and computed spectral separation are numerical
/// diagnostics, not interval certificates of stability or forward accuracy.
/// Coupled real two-state blocks additionally require the strict exact trace /
/// determinant Hurwitz signs of the original represented coefficients. This
/// necessary screen does not relax the numerical Schur or residual checks.
/// @throws std::invalid_argument For invalid dimensions, nonfinite or nonsymmetric data.
/// @throws std::runtime_error If strict Hurwitz stability or equation accuracy cannot be resolved.
/// @throws std::overflow_error If required scaling or a coefficient is outside numerical range.
ContinuousLyapunovResult solve_continuous_lyapunov(const Matrix& dynamics,
                                                    const Matrix& forcing);

/// Numerical solution of X - A X A^T = Q for a strictly Schur-stable A.
struct DiscreteLyapunovResult {
    Matrix solution; ///< Symmetric solution in original coordinates; Q may be indefinite.
    double spectral_radius{}; ///< Largest computed eigenvalue magnitude of A.
    /// Independently recomputed relative equation residual. Diagonal and small
    /// real triangular blocks compare the effective diagonal action and forced
    /// coupling terms componentwise. General coupled blocks use the normwise
    /// backward residual ||X-AXA^T-Q||_F/(||X||_F+||A||_F^2||X||_F+||Q||_F).
    /// The maximum among exactly independent blocks is reported.
    double relative_residual{};
};

/// @brief Solve the discrete-time Lyapunov (Stein) equation X - A X A^T = Q.
/// @param dynamics Nonempty finite real square, strictly Schur-stable A.
/// @param forcing Finite symmetric Q with dimensions of A. May be indefinite.
/// @return Symmetric numerical solution, computed spectral radius and residual.
/// @note Diagonal and small real triangular systems use direct componentwise
/// arithmetic; general coupled systems use a complex Schur reduction and
/// triangular column solves, not a dense Kronecker-sum factorization. The
/// numerical spectral separation and residual do not certify interval stability
/// or forward accuracy. Even exact-stable, highly nonnormal or extreme coupled
/// systems may be conservatively refused if separation or scaling is unresolved.
/// @throws std::invalid_argument For invalid dimensions, nonfinite or nonsymmetric data.
/// @throws std::runtime_error If strict Schur stability or equation accuracy cannot be resolved.
/// @throws std::overflow_error If required scaling or a coefficient is outside numerical range.
DiscreteLyapunovResult solve_discrete_lyapunov(const Matrix& dynamics,
                                                const Matrix& forcing);

} // namespace control_library

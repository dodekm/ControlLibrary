#pragma once

/// @file
/// @brief Continuous Sylvester equation for rectangular matrix solutions.
/// @ingroup cl_modeling

#include <control_library/types.hpp>

namespace control_library {

/// Numerical solution of A X + X B = Q.
struct SylvesterResult {
    Matrix solution; ///< Rectangular real solution in original coordinates.
    /// Smallest computed eigenvalue-sum magnitude divided by ||A||_F+||B||_F.
    /// This is a modal separation diagnostic, not the smallest singular value
    /// of the Sylvester operator. It can round to zero for exact separated
    /// diagonal/triangular systems with extreme units.
    double minimum_relative_modal_separation{};
    /// Independently recomputed relative original-coordinate equation error.
    /// Diagonal/small triangular problems report maximum componentwise
    /// error of the diagonal action against effective forcing; general
    /// coupled problems report ||AX+XB-Q||_F/((||A||_F+||B||_F)||X||_F+||Q||_F).
    double relative_residual{};
};

/// @brief Solve the real continuous Sylvester equation A X + X B = Q.
/// @param left Nonempty finite real square A (n-by-n).
/// @param right Nonempty finite real square B (m-by-m).
/// @param forcing Finite real n-by-m Q, not necessarily symmetric.
/// @return Numerical solution, modal separation and residual diagnostics.
/// @note Exact uniqueness requires lambda_i(A)+lambda_j(B) != 0 for all
/// eigenvalue pairs. Exact diagonal and small real triangular problems use
/// componentwise solves; general coupled problems use two complex Schur
/// reductions and triangular column solves, with numerical modal separation,
/// inverse-growth, scaling and residual screens. Exact separated systems
/// may be conservatively refused if those screens cannot resolve a reliable
/// numerical solution. The screens are not interval stability/uniqueness
/// certificates or a general forward error bound for nonnormal matrices.
/// @throws std::invalid_argument For invalid shapes or nonfinite data.
/// @throws std::runtime_error If uniqueness or equation accuracy cannot be resolved.
/// @throws std::overflow_error If necessary scaling or a coefficient is outside binary64 range.
SylvesterResult solve_sylvester(const Matrix& left,const Matrix& right,
                                  const Matrix& forcing);

} // namespace control_library

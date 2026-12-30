/// @file
/// @brief Feasible active-set linear least squares with arbitrary variable bounds.
/// @ingroup cl_optimization
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Numerical rank, original-coordinate KKT and active-set budgets.
/// @ingroup cl_optimization
struct BoundedLeastSquaresOptions {
    /// Maximum passive-set solve attempts (zero verifies only the initial point).
    std::size_t maximum_passive_solves{1000};
    /// Maximum corrective refinements per existing passive factorization.
    std::size_t maximum_refinements{4};
    /// Relative SVD rank cutoff of column-equilibrated passive design, in [0,1).
    double relative_rank_tolerance{1e-12};
    /// Componentwise normalized physical KKT tolerance, strictly in (0,1).
    double relative_kkt_tolerance{1e-10};
    /// Use SVD for coupled passive solves instead of screened full-rank QR.
    bool force_svd{false};
    /// Optional finite box-feasible warm start. Empty projects zero onto bounds.
    Vector initial;
};

/// @brief Certified fit and active-set work counters.
/// @ingroup cl_optimization
struct BoundedLeastSquaresResult {
    /// Finite physical coefficients. Empty unless successful.
    Vector coefficients;
    /// Original physical residual A*x-b, rounded to binary64; an individual
    /// residual may be infinite if the actual physical residual exceeds range.
    /// Empty unless successful.
    Vector residual;
    /// Approximate residual norm in original observation units, possibly
    /// infinite if out of range; does not determine the success certificate.
    double residual_norm{std::numeric_limits<double>::infinity()};
    /// Most recent componentwise normalized physical KKT violation bound.
    double relative_kkt{std::numeric_limits<double>::infinity()};
    /// Passive-set solve attempts (one for a direct disjoint-support fit).
    std::size_t passive_solves{0};
    /// Attempted column-equilibrated pivoted QR factorizations.
    std::size_t qr_factorizations{0};
    /// Attempted rank-aware SVD factorizations.
    std::size_t svd_factorizations{0};
    /// Additional corrective solves with an existing passive factorization.
    std::size_t refinements{0};
    /// Active-bound coordinates admitted to the passive set.
    std::size_t activations{0};
    /// Passive coordinates removed when a physical bound was reached.
    std::size_t boundary_hits{0};
    /// Original-coordinate interior coefficients at successful fit.
    Eigen::Index free_variables{0};
    /// Lower-bound active coefficients (excluding fixed variables).
    Eigen::Index lower_active{0};
    /// Upper-bound active coefficients (excluding fixed variables).
    Eigen::Index upper_active{0};
    /// Fixed variables (lower==upper).
    Eigen::Index fixed_variables{0};
    /// Original KKT or solve diagnostics.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Description of an incomplete result.
    std::string message;

    /// @return True only when the original box and KKT certificate passed.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Minimize 1/2 ||A*x-b||_2^2 subject to lower_i <= x_i <= upper_i.
/// @details Feasible active-set iterations solve a least-squares correction
/// on the passive columns, and shorten a step to the first reached physical
/// boundary. Screened pivoted QR or rank-revealing SVD operates directly
/// on column-equilibrated designs, without forming normal equations.
/// Exactly disjoint column support permits independent scalar fits.
/// Rank-deficient minimizers need not be unique; no global minimum-norm
/// convention is asserted. Success checks original physical box KKT
/// conditions, not a surrogate Hessian, small update or computed rank.
/// @param design Finite nonempty m-by-n regression matrix (m,n>0).
/// @param observations Finite m-vector.
/// @param lower Lower bounds (finite or negative infinity), empty for none.
/// @param upper Upper bounds (finite or positive infinity), empty for none.
/// @param options Rank, solve/certificate settings and optional warm start.
/// @return Certified fit or an incomplete status with no coefficient vector.
/// @throws std::invalid_argument For invalid inputs, bounds or options.
/// @ingroup cl_optimization
BoundedLeastSquaresResult solve_bounded_least_squares(
    const Matrix& design,const Vector& observations,const Vector& lower={},
    const Vector& upper={},const BoundedLeastSquaresOptions& options={});

} // namespace control_library

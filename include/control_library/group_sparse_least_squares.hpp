/// @file
/// @brief Group-regularized linear regression with optional nonnegative coefficients.
/// @ingroup cl_optimization
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Group proximal-sweep, physical KKT and warm-start settings.
/// @ingroup cl_optimization
struct GroupSparseLeastSquaresOptions {
    /// Maximum full cyclic group sweeps (zero permits initial certification only).
    std::size_t maximum_sweeps{2000};
    /// Maximum step proposals per block gradient (ordinary/exact retry).
    std::size_t maximum_block_trials{32};
    /// Absolute group Euclidean stationarity-residual tolerance.
    double stationarity_absolute_tolerance{0.};
    /// Relative tolerance multiplying lambda_g + ||A_g^T b||_2 +
    /// L_g ||x_g||_2, where local L_g is the group curvature bound.
    double stationarity_relative_tolerance{1e-10};
    /// Use positive group-specific curvature bounds instead of the shared
    /// conservative full-design Frobenius bound.
    bool use_group_curvature{true};
    /// Recompute exact original-data gradients for every block instead of
    /// guarded ordinary residual caching.
    bool force_exact_gradients{false};
    /// Optional per-coordinate mask (0 unrestricted, 1 nonnegative).
    /// Empty selects all unrestricted coordinates.
    std::vector<unsigned char> nonnegative;
    /// Optional finite feasible warm start. Empty selects zero.
    Vector initial;
};

/// @brief Group-sparse candidate, physical objective and numerical work counts.
/// @ingroup cl_optimization
struct GroupSparseLeastSquaresResult {
    /// Last finite cone-feasible candidate. Check status before using as an optimum.
    Vector solution;
    /// Original residual A*x-b, rounded to binary64 (possibly infinite).
    Vector residual;
    /// Original observation residual Euclidean norm (possibly infinite).
    double residual_norm{std::numeric_limits<double>::infinity()};
    /// Sum of lambda_g ||x_g||_2 in original units (possibly infinite).
    double group_penalty{std::numeric_limits<double>::infinity()};
    /// Half squared residual norm plus group penalty (possibly infinite).
    double objective{std::numeric_limits<double>::infinity()};
    /// Largest physical group stationarity defect, rounded diagnostic.
    double stationarity_residual{std::numeric_limits<double>::infinity()};
    /// Largest defect/tolerance scale ratio, approximate diagnostic.
    double relative_stationarity{std::numeric_limits<double>::infinity()};
    /// Completed cyclic sweeps.
    std::size_t sweeps{0};
    /// Block proximal proposals (including rejected/unchanged proposals).
    std::size_t block_trials{0};
    /// Accepted changed block updates.
    std::size_t block_updates{0};
    /// Backtracking proposals after unusable or increasing trials.
    std::size_t backtracks{0};
    /// Ordinary gradient blocks recomputed exactly after a failed proposal sequence.
    std::size_t exact_retries{0};
    /// Whole sweeps using exact original gradients.
    std::size_t exact_sweeps{0};
    /// Ordinary residual-cache refreshes at sweep starts.
    std::size_t residual_refreshes{0};
    /// Block gradient calculations (ordinary or exact).
    std::size_t block_gradients{0};
    /// Exact block gradient calculations, including exact retries.
    std::size_t exact_block_gradients{0};
    /// Exactly diagonal group Gram structures recognized without forming a
    /// Gram matrix (disjoint row supports or small exactly orthogonal groups).
    std::size_t diagonal_curvature_groups{0};
    /// Groups with at least one exactly nonzero represented coefficient.
    std::size_t nonzero_groups{0};
    /// Outcome; success requires the original group/cone KKT certificate.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Description of an incomplete result.
    std::string message;

    /// @return True only when the physical group/cone certificate passed.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Minimize 1/2 ||A*x-b||_2^2 + sum_g lambda_g ||x_g||_2,
/// optionally imposing nonnegativity on selected coordinates.
/// @details Groups are a disjoint contiguous partition of the coefficient
/// vector (offsets begin at 0, strictly increase and end at n).
/// Cyclic block proximal updates use positive curvature bounds without a
/// dense Gram matrix. Radial group shrinkage acts after projecting onto
/// the selected coordinate cone. Zero penalties leave groups unregularized.
/// Success checks the original-data Euclidean group subgradient/cone KKT
/// conditions, including the dual-norm criterion for zero groups. A convex
/// optimum need not be unique. This is not a statistical guarantee of
/// correct support selection.
/// @param design Finite nonempty m-by-n regression matrix (m,n>0).
/// @param observations Finite m-vector.
/// @param offsets Contiguous nonempty group boundaries.
/// @param penalties Finite nonnegative objective penalties, one per group.
/// @param options Curvature strategy, tolerance, budget, mask and warm start.
/// @return Candidate, physical residual/objective and certificate diagnostics.
/// @throws std::invalid_argument For invalid dimensions/options/partition or warm start.
/// @ingroup cl_optimization
GroupSparseLeastSquaresResult solve_group_sparse_least_squares(
    const Matrix& design,const Vector& observations,
    const std::vector<Eigen::Index>& offsets,const Vector& penalties,
    const GroupSparseLeastSquaresOptions& options={});

} // namespace control_library

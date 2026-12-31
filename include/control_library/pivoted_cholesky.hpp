/// @file
/// @brief Matrix-free, rank-revealing pivoted Cholesky for caller-assumed PSD matrices.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Write a fixed matrix column into preallocated, fixed-length storage.
/// @details The column index is zero based. Fill every entry, do not resize or
/// retain the output view or change the caller's rounding environment. The
/// diagonal and every returned column must belong to the same fixed, exactly
/// symmetric positive semidefinite represented matrix. A persistent change of
/// rounding mode is checked after the callback; transient/internal changes and
/// flush-to-zero behavior are not detected.
/// @ingroup cl_identification
using PSDColumnCallback = std::function<void(Eigen::Index, Eigen::Ref<Vector>)>;

/// @brief Rank, error target and explicitly bounded work/storage.
/// @ingroup cl_identification
struct PivotedCholeskyOptions {
    /// Maximum accepted factor columns, capped by dimension; zero is allowed.
    std::size_t maximum_rank{64};
    /// Maximum attempted column callbacks, including failed attempts.
    std::size_t maximum_column_queries{64};
    /// Budget for charged rank-factor products in original-data residuals,
    /// exact pivot/cutoff comparisons, material-negative checks and factor
    /// energy/trace updates. Not callback work, total FLOPs or elapsed time.
    std::size_t maximum_reduction_terms{std::numeric_limits<std::size_t>::max()};
    /// Cap on tracked named scalar/index workspace slots, not process RSS.
    std::size_t maximum_workspace_entries{16000000};
    /// Target conditional numerical spectral-error upper estimate relative
    /// to trace(A), in [0,1]. Zero requires a verified exact-zero estimate.
    double maximum_relative_spectral_error{1e-8};
    /// Strict minimum pivot relative to the original maximum diagonal, in
    /// [0,1]; zero introduces no implicit positive cutoff.
    double minimum_relative_pivot{0.};
    /// Local original-diagonal and queried-entry verification tolerance,
    /// strictly in (0,1). Does not relax exact input consistency checks.
    double verification_tolerance{1e-8};
};

/// @brief Specific reason for stopping matrix-free pivoted Cholesky.
/// @ingroup cl_identification
enum class PivotedCholeskyStop {
    target_met,             ///< Available conditional numerical estimate met target.
    rank_limit,             ///< Accepted-rank cap reached.
    column_query_limit,     ///< Attempted callback cap reached.
    reduction_limit,        ///< A charged residual-reduction budget was exhausted.
    pivot_cutoff,           ///< No unselected pivot strictly exceeds the cutoff.
    callback_failure,       ///< A callback threw or changed the rounding mode (allocation failure propagates).
    invalid_column,         ///< A queried column was not completely finite.
    inconsistent_diagonal,  ///< Queried original diagonal differs from supplied diagonal.
    inconsistent_symmetry,  ///< Queried cross-pivot intersection differs exactly.
    psd_violation,          ///< A necessary PSD condition was violated by queried data.
    range_failure,          ///< Reversible source scale or finite factor conversion failed.
    verification_failure    ///< Local original-data numerical check failed.
};

/// @brief Last locally verified prefix and conditional numerical diagnostics.
/// @ingroup cl_identification
struct PivotedCholeskyResult {
    /// Normalized factor L, with original matrix approximated by
    /// 2^(2*factor_exponent) L L^T. No lossy physical factor is materialized.
    Matrix normalized_factor;
    int factor_exponent{}; ///< Exact original even binary data-scale exponent / 2.
    std::vector<Eigen::Index> pivots; ///< Distinct accepted indices, in pivot order.
    /// Single-round materialization of the exact signed original normalized
    /// diagonal minus represented row energy. Negative numerical remainders
    /// are retained, not clamped.
    Vector scaled_residual_diagonal;
    std::size_t negative_residual_diagonals{}; ///< Exact represented negative signs.
    std::size_t residual_diagonal_underflows{}; ///< Nonzero exact remainders rounding to zero.
    double scaled_input_trace{std::numeric_limits<double>::quiet_NaN()}; ///< Single-round exact normalized diagonal sum.
    double scaled_signed_residual_trace{std::numeric_limits<double>::quiet_NaN()}; ///< Single-round exact signed trace sum.
    bool residual_trace_underflowed{}; ///< Nonzero exact trace rounding to zero.
    /// Computed Frobenius upper estimate of queried residual D in normalized units.
    double scaled_queried_residual_norm_upper{std::numeric_limits<double>::infinity()};
    /// Computed Frobenius upper estimate of pivot-block residual R in normalized units.
    double scaled_pivot_residual_norm_upper{std::numeric_limits<double>::infinity()};
    /// Largest queried-entry error upper relative to sqrt(B_ii B_pp).
    double maximum_relative_queried_entry_error_upper{std::numeric_limits<double>::infinity()};
    /// Estimated upper on inverse pivot-factor norm; infinity means unavailable.
    double inverse_pivot_norm_upper{std::numeric_limits<double>::infinity()};
    /// Corresponding computed pivot perturbation upper estimate rho; infinity means unavailable.
    double pivot_perturbation_upper{std::numeric_limits<double>::infinity()};
    /// Conditional numerical spectral error upper estimate in absolute normalized units.
    /// Not a formal interval bound; applies only under the caller's full PSD assumption.
    double scaled_spectral_error_upper_estimate{std::numeric_limits<double>::infinity()};
    /// Conditional numerical spectral error upper estimate relative to trace(A).
    /// Not a formal interval bound; applies only under the caller's full PSD assumption.
    double relative_spectral_error_upper_estimate{std::numeric_limits<double>::infinity()};
    bool verified_prefix{}; ///< Supplied diagonal/accepted queried columns locally checked.
    bool conditional_error_estimate_available{}; ///< No PSD certification of unseen data.
    std::size_t column_queries{}; ///< Actual attempted callbacks, including failures.
    std::size_t rank_factor_reduction_terms{}; ///< Charged started rank-factor product visits.
    std::size_t exact_signed_reductions{}; ///< Started exact represented signed sums; multiple finalizations do not add visits.
    std::size_t tracked_workspace_entries{}; ///< Checked planned peak named slots for used branch.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical completion status of the matrix-free calculation.
    PivotedCholeskyStop stop{PivotedCholeskyStop::range_failure}; ///< Specific reason for stopping with the last locally verified prefix.
    std::string message; ///< Termination diagnostic.
    /// @return True only when the conditional numerical target was met.
    bool complete() const noexcept { return status==NumericalStatus::success; }
};

/// @brief Greedy matrix-free pivoted Cholesky with transactional verified prefixes.
/// @details Requires a fixed, exactly symmetric PSD represented matrix supplied
/// by the caller. It checks queried diagonals, symmetry intersections, necessary
/// pairwise PSD conditions and original-data factor residuals. It cannot certify
/// unseen entries or global PSD. The exact-error theorem is conditional on PSD;
/// finite arithmetic uses guarded numerical estimates, not formal interval
/// certificates. Uses linear-in-dimension times rank named workspace, without
/// a dense matrix or residual. Requires binary64 round-to-nearest with gradual
/// underflow throughout the call. A persistent callback rounding-mode change
/// rejects the attempt and restores the entry mode if supported; restoration
/// failure is explicitly reported. A throwing callback is checked likewise;
/// allocation failure propagates after attempting restoration. Callback failures
/// and exhausted budgets preserve the preceding locally verified prefix.
/// @param diagonal Finite nonempty original diagonal, exactly nonnegative.
/// @param column Fixed data callback writing an entire original column.
/// @param options Rank, target, local verification and work/storage caps.
/// @return Last locally verified prefix and explicit diagnostic/status.
/// @throws std::invalid_argument For invalid inputs/options/rounding mode.
/// @throws std::length_error If checked planned workspace exceeds its cap/range.
/// @throws std::bad_alloc If storage or the callback cannot allocate memory.
/// @ingroup cl_identification
PivotedCholeskyResult pivoted_cholesky(const Vector& diagonal,
                                      const PSDColumnCallback& column,
                                      const PivotedCholeskyOptions& options={});

} // namespace control_library

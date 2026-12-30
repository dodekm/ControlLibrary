/// @file
/// @brief Rank-aware normalized orthogonal matching pursuit for sparse linear regression.
/// @ingroup cl_optimization
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief A nonnegative magnitude with its scaled representation retained.
/// @ingroup cl_optimization
struct OrthogonalMatchingPursuitMagnitude {
    /// Rounded binary64 value (zero or infinity is possible outside physical range).
    double value{};
    /// Nonnegative binary64 fraction; zero or in [0.5,1).
    double fraction{};
    /// Binary exponent: fraction * 2^exponent represents the magnitude.
    int exponent{};
};

/// @brief Why the greedy path stopped.
/// @ingroup cl_optimization
enum class OrthogonalMatchingPursuitStop {
    cardinality_limit,     ///< Requested maximum number of included columns reached.
    residual_tolerance,   ///< Physical residual norm met the supplied tolerance.
    correlation_tolerance,///< Largest remaining eligible normalized score met its tolerance.
    rank_exhausted,       ///< No more numerically independent candidates were available.
    work_limit,           ///< An actual work budget was exhausted.
    numerical_failure     ///< No further certified representable prefix was produced.
};

/// @brief Scale, rank and actual-work controls for matching pursuit.
/// @ingroup cl_optimization
struct OrthogonalMatchingPursuitOptions {
    /// Stop at ||b-A*x|| <= abs + rel*||b||. Both default to zero.
    double absolute_residual_tolerance{0.};
    /// Relative residual tolerance (nonnegative, less than one).
    double relative_residual_tolerance{0.};
    /// Stop if all eligible |A_j^T r|/||A_j|| are at or below this
    /// absolute tolerance in observation units.
    double absolute_correlation_tolerance{0.};
    /// Minimum new orthogonal component norm of a unit-length candidate.
    /// Strictly between zero and one; numerical rank, not symbolic rank.
    double relative_rank_tolerance{1e-12};
    /// Relative tie tolerance anchored to the largest eligible score.
    /// Select the lowest original column index within that tolerance.
    double relative_score_tie_tolerance{32.*std::numeric_limits<double>::epsilon()};
    /// Componentwise selected-column original-data normal-equation tolerance.
    /// See guide for the local physical forward-error scale.
    double relative_fit_tolerance{1e-10};
    /// Maximum candidate score evaluations, including exact rescoring.
    std::size_t maximum_candidate_scores{10000000};
    /// Maximum rank tests (including rejected candidates).
    std::size_t maximum_rank_tests{1000000};
    /// Maximum actual triangular refit solves, including corrective solves.
    std::size_t maximum_refit_solves{1000000};
    /// Maximum additional corrective refit solves per proposed support.
    std::size_t maximum_refinements{3};
    /// Maximum total dense matrix/path entries for the tracked work arrays.
    std::size_t maximum_workspace_entries{10000000};
    /// Evaluate every remaining candidate from original-data signed products,
    /// instead of screening ordinary scores then exactly rescoring contenders.
    bool force_exact_scores{false};
    /// Recompute every residual row by signed original products, also
    /// on ordinary-range data. Default uses guarded vectorized rows
    /// with exact cancellation fallback; final residual is exact in either mode.
    bool force_exact_residuals{false};
};

/// @brief One accepted greedy prefix with a joint refit in original coefficient units.
/// @ingroup cl_optimization
struct OrthogonalMatchingPursuitStep {
    /// Newly included original column index (zero based).
    Eigen::Index column{};
    /// Score of that column before adding it.
    OrthogonalMatchingPursuitMagnitude selected_score;
    /// Norm of the unit-length candidate after two orthogonalization passes.
    double orthogonal_component_norm{};
    /// Jointly fitted coefficients, ordered as the included prefix.
    Vector coefficients;
    /// Numerical original-data residual norm after refitting the full prefix.
    OrthogonalMatchingPursuitMagnitude residual_norm;
    /// Upper estimate of the largest local componentwise stationarity ratio.
    double relative_fit_residual{};
};

/// @brief Certified accepted prefix, diagnostics and actual work counters.
/// @ingroup cl_optimization
struct OrthogonalMatchingPursuitResult {
    /// Physical coefficients for the last accepted prefix (zero elsewhere).
    /// Also returned on incomplete status; use complete() before relying on
    /// the requested continuation having been performed.
    Vector coefficients;
    /// Original residual b-A*x, evaluated by exact signed products and rounded to binary64.
    Vector residual;
    /// Physical Euclidean residual norm, also in scaled representation.
    OrthogonalMatchingPursuitMagnitude residual_norm;
    /// Accepted distinct indices in greedy order; may include a coefficient
    /// which became zero in a later joint refit.
    std::vector<Eigen::Index> support;
    /// Joint refits of the successive accepted prefixes; initial zero not included.
    std::vector<OrthogonalMatchingPursuitStep> path;
    /// Candidate score evaluations (exact and ordinary).
    std::size_t candidate_scores{};
    /// Ordinary screened candidate scores.
    std::size_t screened_scores{};
    /// Exact signed-product candidate scores.
    std::size_t exact_scores{};
    /// Attempted rank tests (independent or rejected).
    std::size_t rank_tests{};
    /// Numerically dependent nonzero candidates rejected from further testing.
    std::size_t rank_rejections{};
    /// Exact zero original columns excluded from candidate scoring.
    std::size_t zero_columns{};
    /// Actual incremental rank-admitted QR extensions (including a failed refit).
    std::size_t qr_extensions{};
    /// Actual triangular solves.
    std::size_t refit_solves{};
    /// Additional corrective triangular solves.
    std::size_t refinements{};
    /// Original-data residual recomputations.
    std::size_t residual_refreshes{};
    /// Individually accepted ordinary residual rows across all refreshes.
    std::size_t screened_residual_rows{};
    /// Exact signed-product residual rows across all refreshes.
    std::size_t exact_residual_rows{};
    /// Termination status; a work limit or numerical failure is incomplete.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Meaning of the terminal condition.
    OrthogonalMatchingPursuitStop stop{OrthogonalMatchingPursuitStop::numerical_failure};
    /// Description of a normal stop or incomplete result.
    std::string message;

    /// @return True when a specified greedy stopping condition was reached.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Construct a greedy normalized orthogonal matching pursuit path.
/// @details Starting at zero, add a distinct numerically independent column
/// with largest absolute residual correlation divided by its original norm.
/// Refit the entire included subset using incrementally reorthogonalized QR.
/// Original physical correlation and joint-fit residual checks are retained
/// independently of column scaling. The returned path is greedy: it neither
/// exhausts all subsets nor guarantees globally best support or statistical
/// recovery. Rank rejection uses the supplied numerical threshold.
/// @param design Finite nonempty m-by-n regression matrix.
/// @param observations Finite m-vector.
/// @param maximum_columns Maximum distinct included columns, in [0,n].
/// @param options Stopping, tie, rank, numerical and work settings.
/// @return Certified accepted path and separately identified stop condition.
/// @throws std::invalid_argument For invalid dimensions or options.
/// @throws std::length_error If the tracked dense workspace exceeds its budget.
/// @ingroup cl_optimization
OrthogonalMatchingPursuitResult orthogonal_matching_pursuit(
    const Matrix& design,const Vector& observations,Eigen::Index maximum_columns,
    const OrthogonalMatchingPursuitOptions& options={});

} // namespace control_library

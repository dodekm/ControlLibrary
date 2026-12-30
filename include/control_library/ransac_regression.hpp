/// @file
/// @brief Robust random-sample-consensus regression for linear-in-parameters models.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace control_library {

/// @brief Hypothesis scoring policy after passing minimum consensus requirements.
/// @ingroup cl_identification
enum class RansacRegressionScore {
    maximum_consensus,   ///< Prefer more inliers, then smaller inlier squared residual.
    truncated_squared   ///< Prefer smaller MSAC-style normalized truncated squared error.
};

/// @brief Consensus threshold, sampling and weighted-refit settings.
/// @ingroup cl_identification
struct RansacRegressionOptions {
    /// Positive absolute residual threshold in standardized residual units.
    double inlier_threshold{1.};
    /// Optional positive finite independent observation scales; empty is unit scale.
    Vector residual_scales;
    /// Number of distinct rows per hypothesis (zero selects parameter dimension).
    std::size_t sample_size{0};
    /// Required consensus size (zero selects sample_size after resolving its default).
    std::size_t minimum_inliers{0};
    /// Maximum sampled hypotheses, including rank-deficient or unusable subsets.
    std::size_t maximum_trials{512};
    /// Hypothesis scoring policy. Minimum consensus eligibility has priority.
    RansacRegressionScore score{RansacRegressionScore::maximum_consensus};
    /// Maximum local weighted-refit attempts after sample search (zero disables refit).
    std::size_t maximum_refit_iterations{5};
    /// Deterministic seed for unbiased mt19937_64 subset sampling.
    std::uint64_t seed{20261229};
    /// Relative pivoted-QR rank threshold after row and column normalization.
    double rank_tolerance{1e-10};
    /// Enable heuristic trial-budget reduction from the best observed consensus.
    /// This does not alter exhaustive small-subset enumeration.
    bool adaptive_trials{false};
    /// Nominal confidence for the heuristic, strictly between zero and one.
    double confidence{0.99};
};

/// @brief Consensus hypothesis, inlier indices and sampling/refit diagnostics.
/// @ingroup cl_identification
struct RansacRegressionResult {
    /// Final candidate coefficients in physical units; empty if no rank-valid consensus.
    Vector coefficients;
    /// Sorted, zero-based indices classified as inliers at the returned coefficients.
    std::vector<Eigen::Index> inliers;
    /// Sum over inliers of squared, correctly rounded binary64 normalized residual magnitudes.
    /// Terms are accumulated before rounding the total, including subnormal squares.
    double normalized_inlier_squared_error{std::numeric_limits<double>::infinity()};
    /// Inlier normalized squared error plus one per outlier (MSAC-style cost).
    double normalized_truncated_squared_error{std::numeric_limits<double>::infinity()};
    /// Rank of the returned inlier design, if certified during consensus checks.
    Eigen::Index rank{0};
    /// Success means a rank-valid consensus met minimum_inliers. It does not
    /// prove recovery of a true model or global maximum consensus.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Number of sampled subsets, including rejected hypotheses.
    std::size_t trials{0};
    /// Final trial cap (possibly reduced by the optional heuristic).
    std::size_t trial_limit{0};
    /// Number of usable fitted sample hypotheses before consensus checking.
    std::size_t valid_hypotheses{0};
    /// Number of sample fits rejected due to insufficient rank.
    std::size_t rank_rejections{0};
    /// Number of sample fits rejected due to numerical/range limitations.
    std::size_t numerical_rejections{0};
    /// Number of candidate consensus rank/fit checks, including refit checks.
    std::size_t consensus_checks{0};
    /// Number of rank or numerical consensus rejections.
    std::size_t consensus_rejections{0};
    /// Number of final local weighted-refit proposals.
    std::size_t refit_attempts{0};
    /// Number of score-improving refit acceptances.
    std::size_t accepted_refits{0};
    /// True if every subset of sample_size was enumerated within trial budget.
    bool exhaustive_search{false};

    /// @return True only for a rank-valid consensus meeting minimum_inliers.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Estimate coefficients in y=A*x by random sample consensus.
/// @details Classifies a row as an inlier exactly at abs(A_i*x-y_i) <=
/// inlier_threshold*residual_scale_i, with exceptional-range/cancellation
/// safeguards. Hypotheses are scored by inlier count then smaller normalized
/// inlier error, or optional truncated squared (MSAC-style) cost.
/// Close score comparisons use exact sums of the squared binary64 normalized
/// magnitudes obtained from represented residuals; exact score ties retain
/// deterministic earlier-candidate order after policy tie breakers. A consensus
/// meeting minimum_inliers is preferred to an ineligible one. The inlier
/// design must itself have usable full rank.
/// Weighted least-squares refit proposals are accepted only if they improve that
/// score. Small subset spaces are exhaustively enumerated; otherwise hypotheses
/// use seeded random subsets (without replacement within each draw). Bounded
/// nonadaptive near-exhaustive randomized searches may reuse completed identical
/// subset verdicts without changing draws or logical trial/rejection diagnostics.
/// Promising failed consensus refits are not reused. Adaptive
/// stopping is a heuristic based on the observed consensus fraction and the
/// all-inlier subset probability, not a certified probability of correct recovery.
/// @param design Finite nonempty observation-by-parameter matrix, rows >= columns.
/// @param observations Finite matching response vector.
/// @param options Threshold, independent scales, rank, sampling and refit budgets.
/// @return Best rank-valid consensus found and diagnostics; inspect status.
/// @throws std::invalid_argument For invalid dimensions or options.
/// @ingroup cl_identification
RansacRegressionResult solve_ransac_linear_regression(const Matrix& design,
    const Vector& observations, const RansacRegressionOptions& options = {});

} // namespace control_library

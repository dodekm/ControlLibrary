/// @file
/// @brief Conditional Gaussian imputation of partially observed static vectors.
/// @ingroup cl_estimation
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Explicit entry mask, true for observed and false for missing.
using GaussianObservationMask=Eigen::Array<bool,Eigen::Dynamic,Eigen::Dynamic>;

/// @brief Scaled observed-data statistic.
/// @ingroup cl_estimation
struct GaussianImputationValue {
    /// Rounded binary64 value, possibly zero/infinite beyond physical range.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Signed normalized binary fraction, NaN if unavailable.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent: fraction * 2^exponent represents the computed statistic.
    int exponent{0};
};

/// @brief Pattern cache and actual row/factorization/workspace limits.
/// @ingroup cl_estimation
struct GaussianImputationOptions {
    /// Reuse a factor and conditional coefficient map for each repeated mask.
    /// False refactors nonidentity permutations per row; the original-order
    /// prior factor can still be reused for identity permutations.
    bool cache_patterns{true};
    /// Maximum actual row attempts, including observed-invalid rows.
    std::size_t maximum_rows{1000000};
    /// Maximum actual nonidentity pattern factorizations (prior validation separate).
    std::size_t maximum_pattern_factorizations{1000000};
    /// Maximum distinct attempted missingness patterns retained in the result.
    std::size_t maximum_patterns{1024};
    /// Entry budget for each working dense matrix, including output rows.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
    /// Aggregate entry budget for stored pattern factors/maps and uncertainty matrices.
    std::size_t maximum_total_pattern_entries{8U*1024U*1024U};
};

/// @brief Conditional uncertainty shared by all rows with one mask pattern.
/// @ingroup cl_estimation
struct GaussianImputationPattern {
    /// Original observed coordinate indices in ascending order.
    std::vector<Eigen::Index> observed;
    /// Original missing coordinate indices in ascending order.
    std::vector<Eigen::Index> missing;
    /// Lower conditional covariance root in original missing-coordinate units.
    Matrix conditional_root;
    /// Conditional root in normalized binary covariance units.
    Matrix normalized_conditional_root;
    /// Positive binary units per missing coordinate; physical root is diag(units)*normalized root.
    Vector missing_units;
    /// Conditional covariance among missing coordinates, rounded to binary64.
    /// A near-canceling 3D one-observed/two-missing Schur block may use
    /// original scaled cofactors jointly with a reconstructed conditional root.
    Matrix conditional_covariance;
    /// Signed normalized binary fractions of those covariance entries.
    Matrix covariance_fractions;
    /// Corresponding binary exponents, retaining nonzero entries outside binary64.
    Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic> covariance_exponents;
    /// Conditional standard deviations, derived in scaled units.
    Vector standard_deviations;
    /// True if every physical root entry is finite and nonzero entries remained nonzero.
    bool root_representable{false};
    /// True if every covariance entry is finite and nonzero entries remained nonzero.
    bool covariance_representable{false};
    /// Count of completed imputed rows using this uncertainty pattern.
    std::size_t completed_rows{0};
    /// Pattern factor/uncertainty preparation outcome.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of an unresolved pattern.
    std::string message;
};

/// @brief Observed-data likelihood and conditional mean status of one row.
/// @ingroup cl_estimation
struct GaussianImputationRow {
    /// Index into result.patterns; max size_t when no pattern could be prepared/assigned.
    std::size_t pattern_index{std::numeric_limits<std::size_t>::max()};
    /// Observed-only quadratic Mahalanobis norm, with exponent representation.
    GaussianImputationValue observed_mahalanobis_squared;
    /// Observed-only log likelihood under the supplied known Gaussian model.
    /// May be infinite if the actual log likelihood exceeds binary64 range.
    double observed_log_likelihood{std::numeric_limits<double>::quiet_NaN()};
    /// Whether observed-only likelihood computation was resolved.
    bool likelihood_available{false};
    /// Row outcome; unvisited rows default to max_iterations.
    NumericalStatus status{NumericalStatus::max_iterations};
    /// Explanation of an incomplete row.
    std::string message;
    /// @return True when conditional mean and the mask's uncertainty are available.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Imputed means, per-mask uncertainty and actual factor/row work counters.
/// @ingroup cl_estimation
struct GaussianImputationResult {
    /// Conditional means in original row/coordinate order. Attempted observed
    /// entries are copied unchanged; incomplete missing entries remain NaN.
    Matrix conditional_means;
    /// Row status and likelihood in original row order.
    std::vector<GaussianImputationRow> rows;
    /// Uncertainty patterns in order of first attempted occurrence.
    std::vector<GaussianImputationPattern> patterns;
    /// True when original represented prior covariance SPD factor was resolved.
    bool prior_spd_verified{false};
    /// Actual prior factorization attempts (separate from mask pattern budget).
    std::size_t prior_factorizations{0};
    /// Actual nonidentity mask factorization attempts.
    std::size_t pattern_factorizations{0};
    /// Number of exact small (2/3-dimensional) covariance boundary factorizations attempted.
    std::size_t exact_small_factorizations{0};
    /// Row uses of an original-order prior factor, irrespective of caching.
    std::size_t identity_factor_reuses{0};
    /// Actual pattern cache hits for nonidentity rows.
    std::size_t cached_pattern_reuses{0};
    /// Actual attempted rows (including invalid/failing rows).
    std::size_t rows_attempted{0};
    /// Number of successfully completed rows.
    std::size_t completed_rows{0};
    /// Approximate allocated dense entries retained by all mask patterns/maps.
    std::size_t retained_pattern_entries{0};
    /// Overall outcome: success requires all rows to complete.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of an unresolved prior or partial result.
    std::string message;
    /// @return True when all rows have conditional mean and associated uncertainty.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Condition independent static vector rows on their observed coordinates.
/// @details Uses a supplied known Gaussian mean and strictly SPD covariance,
/// reversible binary covariance units, observed-first block Cholesky and
/// triangular conditional maps. Missing placeholders are ignored entirely.
/// Observed coordinates are copied exactly, not estimated. The result is
/// conditional on the supplied known model; no covariance learning, clinical
/// inference or missing-not-at-random assumption is implied.
/// @param values n-by-p values; observed entries must be finite when their row is attempted.
/// @param observed Explicit n-by-p Boolean observation mask (false=missing).
/// @param mean Finite p-vector of known prior mean.
/// @param covariance Finite, exactly symmetric p-by-p covariance, with strictly positive diagonal.
/// @param options Pattern cache and actual work/workspace caps.
/// @return Imputed conditional means, uncertainty patterns, observed likelihood and statuses.
/// @throws std::invalid_argument On malformed dimensions, invalid options or known non-SPD small covariance.
/// @throws std::length_error If a required dense workspace exceeds its entry cap.
/// @ingroup cl_estimation
GaussianImputationResult impute_conditional_gaussian(const Matrix& values,const GaussianObservationMask& observed,
    const Vector& mean,const Matrix& covariance,const GaussianImputationOptions& options={});

} // namespace control_library

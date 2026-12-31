/// @file
/// @brief Gaussian OAS and fixed covariance shrinkage in explicit variable units.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Shrinkage intensity rule.
enum class CovarianceShrinkageMethod {
    oracle_approximating, ///< Original Gaussian OAS formula, including 2/p terms.
    fixed                 ///< User-supplied intensity in [0,1].
};

/// @brief Nonnegative scaled covariance diagnostic.
struct CovarianceShrinkageQuantity {
    /// Rounded binary64 magnitude, possibly zero or infinite outside display range.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Normalized binary fraction, NaN if unavailable.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent; fraction * 2^exponent represents the computed magnitude.
    int exponent{};
};

/// @brief Mean/unit convention, shrinkage rule and actual work settings.
struct CovarianceShrinkageOptions {
    /// Empty estimates the mean and uses N-1 degrees of freedom; supplied finite mean uses N.
    Vector known_mean;
    /// Positive physical variable units for the identity target; empty selects all ones.
    Vector variable_scales;
    /// Select Gaussian OAS or a fixed shrinkage intensity.
    CovarianceShrinkageMethod method{CovarianceShrinkageMethod::oracle_approximating};
    /// Intensity for fixed shrinkage, in [0,1].
    double fixed_intensity{0.1};
    /// Force exact original-data centered covariance reductions for every pair.
    bool force_exact_covariance{false};
    /// Request a strict numerically resolved Cholesky root (independent of covariance availability).
    bool compute_root{true};
    /// Maximum actual exact covariance-pair reductions.
    std::size_t maximum_exact_pairs{1000000};
    /// Entry limit for each sample-sized dense workspace.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
    /// Entry limit for each covariance-sized dense workspace/output.
    std::size_t maximum_covariance_entries{1024U*1024U};
};

/// @brief Empirical and shrunk covariance in physical/scaled coordinates, with range flags.
struct CovarianceShrinkageResult {
    Eigen::Index observations{}; ///< Number of supplied observation rows.
    Eigen::Index degrees_of_freedom{}; ///< Covariance degrees of freedom: N for known mean, otherwise N-1.
    /// True if the supplied known mean was used.
    bool mean_known{};
    /// Rounded physical mean vector.
    Vector mean;
    /// Signed binary fractions retaining the computed mean range.
    Vector mean_fractions;
    /// Binary exponents corresponding to the signed mean_fractions.
    Eigen::VectorXi mean_exponents;
    /// True if computed nonzero mean entries remained nonzero in physical binary64.
    bool mean_representable{};
    /// Original empirical covariance in physical units, rounded.
    Matrix empirical_covariance;
    /// Signed binary fractions of original empirical covariance.
    Matrix empirical_fractions;
    /// Binary exponents corresponding to empirical_fractions.
    Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic> empirical_exponents;
    /// True if the empirical physical covariance materialization retained finite/nonzero entries.
    bool empirical_covariance_representable{};
    /// Shrunk covariance in physical units, rounded.
    Matrix covariance;
    /// Signed binary fractions of the shrunk physical covariance.
    Matrix covariance_fractions;
    /// Binary exponents corresponding to covariance_fractions.
    Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic> covariance_exponents;
    /// True if the shrunk physical covariance materialization retained finite/nonzero entries.
    bool covariance_representable{};
    /// Identity-target variance in specified scaled variable coordinates.
    CovarianceShrinkageQuantity target_variance;
    /// Nonnegative anisotropy tr(C^2) - tr(C)^2/p of the scaled empirical covariance.
    CovarianceShrinkageQuantity anisotropy;
    /// Rounded shrinkage coefficient, 0 <= intensity <= 1.
    double intensity{std::numeric_limits<double>::quiet_NaN()};
    /// Complement coefficient with retained exponent, including small nonzero retention.
    CovarianceShrinkageQuantity retention;
    /// True if a near-cap OAS comparison was replayed from exact represented covariance products.
    bool exact_oas_cap_check{};
    /// True for a zero-trace empirical covariance (no positive covariance inferred).
    bool zero_variance{};
    /// Normalized shrunk covariance in scaled variable coordinates, if reversibly materialized.
    Matrix normalized_covariance;
    /// Even binary exponent: scaled-coordinate covariance = normalized_covariance * 2^this exponent.
    int covariance_binary_exponent{};
    /// True when all computed scaled-coordinate covariance entries round-trip in those units.
    bool normalized_covariance_available{};
    /// Lower Cholesky root of normalized_covariance when strictly numerically resolved.
    Matrix normalized_root;
    /// Lower root in physical variable units, rounded.
    Matrix physical_root;
    /// True when the normalized covariance's strict SPD factor was numerically resolved.
    bool positive_definite_verified{};
    /// True when all materialized physical root entries stayed finite and nonzero when appropriate.
    bool physical_root_representable{};
    /// Actual covariance pairs evaluated through the guarded vectorized Gram path.
    std::size_t fast_pairs{};
    /// Actual exact original-data centered covariance pair reductions.
    std::size_t exact_pairs{};
    /// Actual normalized root factorization attempts.
    std::size_t root_factorizations{};
    /// Covariance estimation status (root availability is a separate diagnostic).
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of incomplete covariance estimation or unresolved root.
    std::string message;
    /// @return True when the empirical and shrunk scaled covariance estimates were computed.
    bool complete()const noexcept{return status==NumericalStatus::success;}
};

/// @brief Estimate sample covariance with shrinkage toward scaled identity.
/// @details With explicit variable units D, forms empirical C = D^-1 S D^-1
/// and shrinks toward tr(C)/p I, restoring the original physical coordinates.
/// Unknown mean uses N-1 and centered data; supplied known mean uses N.
/// Original Gaussian OAS uses these Wishart degrees of freedom, with the
/// full finite-p formula. Fixed intensity is also supported. Positive
/// shrinkage does not fabricate variance from identical centered samples;
/// numerical root availability and physical materialization are reported
/// separately. No assumption of universal covariance estimation improvement.
/// @param samples Finite n-by-p matrix of rows.
/// @param options Mean/unit convention, estimator choice and work limits.
/// @return Empirical/shrunk covariance estimates with scaled diagnostics and optional root.
/// @throws std::invalid_argument For invalid dimensions, known mean, scales, method or intensity.
/// @throws std::length_error If a required workspace exceeds its cap.
/// @ingroup cl_identification
CovarianceShrinkageResult estimate_covariance_shrinkage(const Matrix& samples,const CovarianceShrinkageOptions& options={});

} // namespace control_library

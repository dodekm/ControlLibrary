/// @file
/// @brief Sample moments, Gaussian weights and residual consistency statistics.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>

#include <cstddef>
#include <vector>

namespace control_library {

/// @brief Sample count, mean and covariance.
struct SampleStatistics {
    /// @brief Number of observed vectors.
    Eigen::Index count{};
    /// @brief Mean vector in observation coordinates.
    Vector mean;
    /// @brief Unbiased covariance for at least two observations. Zero matrix for a single observation.
    Matrix covariance;
};

/// @brief Calculate mean and covariance for a finite nonempty batch.
/// @param samples Observations in rows and variables in columns.
/// @return Count, mean and covariance. A single observation has a zero covariance in this result.
SampleStatistics sample_statistics(const Matrix& samples);
/// @brief Calculate the mean of each sample column.
/// @param samples Finite nonempty matrix with one observation per row.
/// @return Vector with one mean per column.
/// Uses compensated sums normally and an exact binary sum/count division where
/// overflow or cancellation of the compensation would lose significant tails.
Vector sample_mean(const Matrix& samples);
/// @brief Calculate centered covariance with the unbiased divisor N−1.
/// @param samples Finite matrix with at least two observed rows.
/// @return Unbiased sample covariance. Wide-unit cross cancellation uses a guarded
/// exact binary centered numerator to recover representable small cross terms.
/// @throws std::invalid_argument If the supplied sample matrix is invalid or too short.
Matrix sample_covariance(const Matrix& samples);

/// @brief Mergeable centered-moment accumulator for streaming observations.
/// Stores count, mean with a compensated observation-sum residual, and centered scatter.
/// Updates and merges retain the prior accumulator on overflow. The public mean
/// is rounded to a double; the private sum residual is retained for subsequent
/// centered-moment operations, including scaled residuals for tiny means.
class RunningStatistics {
  public:
    /// @brief Construct an empty accumulator.
    /// @param dimension Positive dimension of each observation.
    explicit RunningStatistics(Eigen::Index dimension);
    /// @brief Add one observation to the centered moments.
    /// @param observation Finite vector of the configured dimension.
    /// @throws std::invalid_argument If the observation size or values are invalid.
    /// @throws std::overflow_error If the count or moments cannot be represented.
    void update(const Vector& observation);
    /// @brief Combine moments as if both groups of observations were recorded together.
    /// @param other Accumulator of the same observation dimension.
    /// @throws std::invalid_argument If the dimensions differ.
    /// @throws std::overflow_error If the count or moments cannot be represented.
    void merge(const RunningStatistics& other);
    /// @brief Return the number of accumulated observations.
    /// @return Number of observations accumulated so far.
    Eigen::Index count() const noexcept {
        return count_;
    }
    /// @brief Borrow the mean vector, which is initialized to zero for an empty accumulator.
    /// @return Reference to the current mean vector.
    const Vector& mean() const noexcept {
        return mean_;
    }
    /// @brief Return the centered covariance with divisor N.
    /// @throws std::domain_error If no observations were recorded.
    /// @return Centered covariance divided by the observation count.
    Matrix population_covariance() const;
    /// @brief Return the unbiased centered covariance with divisor N−1.
    /// @throws std::domain_error If fewer than two observations were recorded.
    /// @return Centered covariance divided by one less than the observation count.
    Matrix sample_covariance() const;

  private:
    Eigen::Index count_{};
    Vector mean_;
    Vector mean_correction_; ///< Observation-sum residual relative to public mean; scaled for tiny means.
    Matrix scatter_;
    // Lazily allocated transactional workspace, reused across updates and merges.
    void prepare_workspace();
    Vector delta_workspace_;
    Vector mean_workspace_;
    Vector correction_workspace_;
    Matrix scatter_workspace_;
};

/// @brief Whiten a residual using a lower-triangular Cholesky solve.
/// @param residual Finite nonempty residual in observation coordinates.
/// @param covariance Symmetric positive definite covariance of matching dimension.
/// @return The solution of @f$Lz=r@f$, where @f$LL^T@f$ is the covariance.
/// A guarded signed-binary row reduction handles subnormal products and
/// range-overflowing intermediate standardized values for the computed factor.
/// Exactly symmetric coupled two- and three-coordinate covariances additionally
/// require positive original represented Sylvester minors, checked also by
/// Gaussian log likelihood and the innovation diagnostics.
/// @throws std::invalid_argument If the residual or covariance is invalid.
/// @throws std::overflow_error If the whitened residual is not representable.
Vector whiten_residual(const Vector& residual, const Matrix& covariance);
/// @brief Evaluate the logarithm of a multivariate Gaussian density.
/// @param observation Finite nonempty observation vector.
/// @param mean Gaussian mean of matching dimension.
/// @param covariance Symmetric positive definite Gaussian covariance.
/// @return Natural log density including the normalization constant.
/// The half-quadratic term is reduced before rounding when the full squared norm
/// would overflow or individual products become subnormal.
/// @throws std::overflow_error If the log density or standardized residual is not representable.
double gaussian_log_likelihood(const Vector& observation, const Vector& mean,
                               const Matrix& covariance);

/// @brief Compute the sample autocorrelation of a scalar, equally spaced residual sequence.
/// Uses centered lag products normalized by the full centered sum of squares.
/// Long records with a large lag range use a zero-padded FFT. Short lag ranges
/// use direct products, with a guarded exact centered-product ratio for severe
/// cancellation in records that span a wide exponent range.
/// For a constant sequence the positive lag entries are zero by convention.
/// @param residual Finite nonempty sequence ordered in time.
/// @param max_lag Largest requested lag in [0, N).
/// @return Entries from lag zero (one) through max_lag.
/// @throws std::length_error If the zero-padded transform size is not representable.
Vector residual_autocorrelation(const Vector& residual, Eigen::Index max_lag);
/// @brief Calculate the Ljung–Box portmanteau statistic.
/// @param residual Finite nonempty scalar sequence ordered in time.
/// @param max_lag Largest lag in [0, N).
/// @return @f$N(N+2)\sum_{k=1}^{m}\hat\rho_k^2/(N-k)@f$ with @f$m@f$ equal to max_lag.
double ljung_box_statistic(const Vector& residual, Eigen::Index max_lag);
/// @brief Evaluate the upper-tail chi-square approximation for the Ljung–Box statistic.
/// @param residual Finite scalar residual sequence ordered in time.
/// @param max_lag Largest lag, greater than fit_dof and less than the sequence length.
/// @param fit_dof Nonnegative number of fitted degrees of freedom deducted from max_lag.
/// @return Approximate p-value under the white-residual null hypothesis.
double ljung_box_p_value(const Vector& residual, Eigen::Index max_lag, Eigen::Index fit_dof = 0);
/// @brief Return the squared Mahalanobis norm of the innovation.
/// @param residual Innovation vector in measurement coordinates.
/// @param covariance Symmetric positive definite innovation covariance.
/// @return Squared norm of the whitened residual, including representable aggregate subnormal squares.
/// @throws std::overflow_error If the diagnostic or whitened residual is not representable.
double normalized_innovation_squared(const Vector& residual, const Matrix& covariance);

/// @brief Evaluate the chi-square upper-tail probability.
/// @param statistic Finite nonnegative test statistic.
/// @param degrees_of_freedom Positive reference degrees of freedom.
/// @return Probability that a chi-square variable is at least statistic.
/// The extreme continued-fraction tail preserves subnormal outputs with
/// exponent-separated reduction; bounded integer and half-integer shapes
/// use their analytic recurrence here to improve rounding near the last probabilities.
/// @throws std::invalid_argument If the statistic or degrees of freedom is invalid.
/// @throws std::runtime_error If numerical evaluation of the tail fails.
double chi_square_survival_probability(double statistic, Eigen::Index degrees_of_freedom);

/// @brief Chi-square consistency statistic and its upper-tail probability.
struct ChiSquareConsistency {
    /// @brief Squared normalized error, summed when aggregating runs.
    double statistic{};
    /// @brief Reference degrees of freedom.
    Eigen::Index degrees_of_freedom{};
    /// @brief Upper-tail probability for the statistic and degrees of freedom.
    double upper_tail_probability{};
};

/// @brief Compare a normalized squared innovation with a chi-square reference.
/// The reference assumes a zero-mean Gaussian innovation with the specified covariance.
/// @param residual Innovation in measurement coordinates.
/// @param covariance Symmetric positive definite innovation covariance.
/// @param degrees_of_freedom Positive reference degrees of freedom, or zero to use the residual dimension.
/// @return Normalized squared innovation and upper-tail probability.
ChiSquareConsistency innovation_consistency(const Vector& residual, const Matrix& covariance,
                                            Eigen::Index degrees_of_freedom = 0);

/// @brief Combine chi-square diagnostics from independent runs.
/// @param runs Nonempty list of valid diagnostics from independent runs.
/// @return Sum of statistics and degrees of freedom, with a recomputed upper-tail probability.
/// The statistic is summed without order-dependent intermediate rounding.
/// @throws std::overflow_error If the rounded total statistic or integer degrees of freedom overflow.
ChiSquareConsistency
aggregate_independent_consistency(const std::vector<ChiSquareConsistency>& runs);

} // namespace control_library

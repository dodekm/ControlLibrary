/// @file
/// @brief Multichannel residual lag correlations and whiteness diagnostics.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Numerical method for computing lag correlations.
enum class ResidualCorrelationMethod {
    automatic, ///< Choose a zero-padded cross-FFT for a sufficiently long lag range, otherwise direct products.
    direct,    ///< Compute lag products directly in time order.
    fft        ///< Require zero-padded cross-FFT, subject to FFT workspace and backend limits.
};

/// @brief Lag, rank, calibration and workspace settings for multivariate residual analysis.
struct MultivariateWhitenessOptions {
    /// Number of positive lags, in [1, N-1].
    Eigen::Index maximum_lag{1};
    /// Relative rank cutoff on centered, individually normalized residual channels, in [0,1).
    /// A dimension-dependent numerical roundoff floor also applies. The represented
    /// singular value must strictly exceed the product of the effective cutoff and the
    /// largest represented singular value; rounded product equality is disambiguated.
    double relative_rank_tolerance{1e-10};
    /// Caller-specified subtraction from the nominal full-rank chi-square degrees of freedom.
    /// Must be nonnegative and smaller than d*d*maximum_lag. No automatic fit-degree estimate is made.
    Eigen::Index fitted_degrees_of_freedom{};
    /// Whether to compute an asymptotic chi-square upper-tail probability when full covariance rank allows it.
    bool compute_asymptotic_tail{true};
    /// Include lag-correlation matrices in the original normalized channel axes (in addition to whitened axes).
    bool include_channel_correlations{true};
    /// Optional Monte Carlo row permutations for calibration under exchangeable residual vectors.
    /// Zero disables; positive values require fitted_degrees_of_freedom == 0.
    int permutations{};
    /// Seed for reproducible unbiased Fisher-Yates row permutations.
    std::uint64_t permutation_seed{5489U};
    /// Lag calculation route for the observed and all permuted samples.
    ResidualCorrelationMethod correlation_method{ResidualCorrelationMethod::automatic};
    /// Maximum total scalar entries in returned channel and whitened lag matrices, including lag zero.
    std::size_t maximum_diagnostic_entries{8U*1024U*1024U};
    /// Maximum entries in the cross-FFT spectrum cache and explicit scratch arrays, before backend workspace.
    std::size_t maximum_fft_entries{16U*1024U*1024U};
};

/// @brief Multivariate residual diagnosis; the reference distribution is explicit, never a proof of whiteness.
struct MultivariateWhitenessResult {
    Eigen::Index sample_count{}; ///< Number of residual time samples (rows).
    Eigen::Index channel_count{}; ///< Number of original residual channels (columns).
    /// Numerical rank of the centered, channel-equilibrated lag-zero sample covariance.
    Eigen::Index covariance_rank{};
    /// Effective relative rank cutoff (requested cutoff or numerical roundoff floor, whichever is larger).
    double effective_relative_rank_tolerance{};
    /// Singular values after removing the constant sample direction and individually normalizing columns.
    /// Dimensionless; length min(N-1,d), without additional structural zero padding.
    Vector centered_singular_values;
    /// True for channels with nonzero centered energy; false for constant channels.
    std::vector<bool> variable_channels;
    /// Lag k matrix of time-ordered cross-products using individually centered and normalized original channel columns.
    /// Row is the current channel, column is the past channel; includes k=0. Constant-channel entries are zero placeholders.
    /// A detected severe anchor-centering loss is replayed in original channel units independently of the SVD basis.
    std::vector<Matrix> channel_lag_correlations;
    /// Lag k correlations in the r-dimensional sample-whitened orthonormal coordinates, includes k=0.
    std::vector<Matrix> whitened_lag_correlations;
    /// Squared Frobenius norm of each whitened lag matrix, indexed from zero.
    Vector lag_energies;
    /// Portmanteau contributions indexed from zero (lag zero is excluded and has contribution zero).
    Vector lag_contributions;
    /// Ljung-Box-style multivariate portmanteau statistic in the retained numerical subspace.
    double statistic{std::numeric_limits<double>::quiet_NaN()};
    /// Nominal full-rank asymptotic reference degrees of freedom, zero when unavailable/disabled.
    Eigen::Index asymptotic_degrees_of_freedom{};
    /// Approximate chi-square upper-tail probability, NaN when unavailable/disabled.
    double asymptotic_p_value{std::numeric_limits<double>::quiet_NaN()};
    /// True when the full-rank nominal chi-square probability is available.
    bool asymptotic_reference_available{};
    /// Monte Carlo permutation upper-tail probability (NaN when disabled), under row exchangeability.
    double permutation_p_value{std::numeric_limits<double>::quiet_NaN()};
    int permutations_completed{}; ///< Number of completed random row permutations.
    int permutation_exceedances{}; ///< Conservative upper-tail permutation ties and exceedances.
    bool used_fft_whitened{}; ///< Whether cross-FFT was used for the observed whitened lag matrices.
    bool used_fft_channels{}; ///< Whether cross-FFT was used for the observed original-channel lag matrices.
    /// Analysis calculation status, independent of whether the residuals appear white.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic for incomplete analysis or unavailable covariance reference.
    std::string message;
    /// @brief Check whether the lag statistic and requested applicable diagnostics completed.
    /// @return True on successful calculation (including a nonzero-rank, rank-deficient subspace diagnosis).
    bool complete() const noexcept { return status==NumericalStatus::success; }
};

/// @brief Analyze multivariate residual lag dependence after fitting the sample mean and contemporaneous covariance.
/// @details With centered residuals and full covariance rank d, define C_k as the
/// lagged sample covariance with common divisor N and R_k as C_k whitened on both
/// sides by C_0. The statistic is N(N+2) sum_{k=1}^h ||R_k||_F^2/(N-k), a
/// multivariate Ljung-Box-style statistic with the scalar Ljung-Box formula as
/// its one-dimensional case. Its chi-square reference is asymptotic, with
/// nominal d*d*h minus caller-specified fitted degrees of freedom. Rank-deficient
/// data give a diagnostic on the retained nonzero subspace but no full-dimension
/// chi-square p-value. Optional permutation calibration assumes exchangeable
/// residual rows, not residuals fitted/adapted to the same observations.
/// @param residuals Finite matrix with successive equally spaced observations in rows and channels in columns.
/// @param options Lag count, rank, correlation, calibration and workspace settings.
/// @return Channel/whitened lag correlations, statistic, explicit reference availability and status.
/// @throws std::invalid_argument On invalid dimensions or options.
/// @throws std::length_error If requested lag matrices or a required FFT exceed workspace/backend limits.
MultivariateWhitenessResult analyze_multivariate_whiteness(
    const Matrix& residuals,const MultivariateWhitenessOptions& options={});

} // namespace control_library

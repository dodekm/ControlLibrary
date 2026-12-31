/// @file
/// @brief Generalized, Gaussian Bayesian, and instrumental-variable linear regression.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>

#include <limits>
#include <optional>
#include <string>

namespace control_library {

/// @brief Coefficient estimates and diagnostics for a linear observation model.
struct LinearRegressionResult {
    /// @brief Estimated coefficients in the original parameter coordinates.
    Vector coefficients;
    /// @brief Covariance in the original parameter coordinates. NaN marks an unavailable covariance.
    Matrix coefficient_covariance;
    /// @brief Measured observations minus predictions in the original observation units.
    Vector residual;
    /// @brief Numerical rank of the system used for the fit, including prior rows or instrument projection when present.
    Eigen::Index rank{};
    /// @brief Outcome of the regression.
    NumericalStatus status{NumericalStatus::success};
    /// @brief Diagnostic text when the fit reports failure.
    std::string message;
    /// @brief Report a successful regression.
    /// @return True when this operation has success status.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Fit a linear model with known, possibly correlated Gaussian observation errors.
/// Minimizes the squared whitened residual. Full column rank gives coefficient
/// covariance @f$(X^T R^{-1}X)^{-1}@f$ for known covariance @f$R@f$. A deficient fit
/// returns a truncated minimum-norm solution and numerical failure.
/// Exactly zero represented design rows after whitening contribute only a constant;
/// their responses are excluded from the coefficient projection, not original residuals.
/// @param design Regressor matrix with one row per observation.
/// @param observations Observations aligned with the design rows.
/// @param observation_covariance Symmetric positive definite observation covariance.
/// @param relative_rank_tolerance SVD rank cutoff relative to the largest whitened singular value, in [0, 1).
/// @return Coefficients, unscaled observation residuals, covariance and rank diagnostics.
/// @throws std::invalid_argument If the design, observations, covariance or tolerance are invalid.
LinearRegressionResult generalized_least_squares(const Matrix& design, const Vector& observations,
                                                 const Matrix& observation_covariance,
                                                 double relative_rank_tolerance = 1e-10);

/// @brief Compute posterior moments for a Gaussian linear observation model and proper Gaussian prior.
/// Uses a whitened augmented least-squares system. The prior makes the exact posterior
/// identifiable, although the whitened system can still be deficient at the requested numerical cutoff.
/// The same exact zero-row rule applies to the whitened augmented system.
/// @param design Regressor matrix with one row per observation.
/// @param observations Observations aligned with the design rows.
/// @param observation_covariance Symmetric positive definite observation noise covariance.
/// @param prior_mean Mean of the coefficient prior.
/// @param prior_covariance Symmetric positive definite coefficient prior covariance.
/// @param relative_rank_tolerance SVD rank cutoff relative to the largest augmented singular value, in [0, 1).
/// @return Posterior mean and covariance with observation residuals and numerical diagnostics.
/// @throws std::invalid_argument If the dimensions, covariances or tolerance are invalid.
LinearRegressionResult bayesian_linear_regression(const Matrix& design, const Vector& observations,
                                                  const Matrix& observation_covariance,
                                                  const Vector& prior_mean,
                                                  const Matrix& prior_covariance,
                                                  double relative_rank_tolerance = 1e-12);

/// @brief Noise and numerical rank settings for instrumental-variable regression.
struct TwoStageLeastSquaresOptions {
    /// @brief Known positive homoscedastic error variance. Empty estimates it from structural residuals and N minus the number of coefficients.
    std::optional<double> observation_variance;
    /// @brief Relative rank cutoff for the column-normalized instrument matrix, in [0, 1).
    double instrument_rank_tolerance{1e-10};
    /// @brief Relative rank cutoff for the projected regressor matrix, in [0, 1).
    double relative_rank_tolerance{1e-10};
};

/// @brief Point estimate and rank/uncertainty diagnostics for two-stage least squares.
struct TwoStageLeastSquaresResult {
    /// @brief Fit, original residuals, projected regressor rank and homoscedastic coefficient covariance.
    LinearRegressionResult regression;
    /// @brief Singular values of the instrument matrix after nonzero columns are normalized by their maximum magnitude.
    Vector instrument_singular_values;
    /// @brief Number of retained independent instrument directions.
    Eigen::Index instrument_rank{};
    /// @brief Singular values of the regressor projected into the retained instrument space.
    Vector projected_singular_values;
    /// @brief Known or estimated homoscedastic error variance; NaN when an estimate is unavailable.
    /// An estimated variance initially below four times the minimum normal
    /// value is rounded once from the original
    /// structural residual sum divided by its integer degrees of freedom.
    /// Nonzero residuals whose variance rounds to zero are unavailable. The
    /// physical coefficient covariance retains the unrounded variance scale.
    double observation_variance{std::numeric_limits<double>::quiet_NaN()};
    /// @brief True when the observation variance was successfully estimated from the structural residuals.
    bool observation_variance_estimated{};
    /// @return True when both the coefficient fit and its covariance are available.
    bool complete() const noexcept {
        return regression.complete();
    }
};

/// @brief Fit a linear observation model with instruments using two-stage least squares (2SLS).
/// Retains an orthonormal instrument space U and solves the projected least-squares system
/// @f$U^T X b \approx U^T y@f$ without forming the projection matrix or normal equations.
/// With one original instrument and one regressor, severe scalar projection
/// cancellation replays the original represented signed moments to restore
/// the projected singular value and correctly rounded identified ratio.
/// The original projected rank cutoff and variance contract remain in force.
/// Coefficient covariance uses the conventional homoscedastic 2SLS formula
/// @f$\sigma^2[X^T UU^T X]^{-1}@f$. With unknown variance, the estimate uses original
/// observation residuals and N minus the number of coefficients. Instrument exogeneity,
/// relevance, and the suitability of the homoscedastic approximation are modeling assumptions;
/// this method does not test instrument validity or provide heteroscedasticity-robust inference.
/// @param design Regressor matrix with one row per observation.
/// @param observations Observations aligned with design rows.
/// @param instruments Instrument matrix with one row per observation. Redundant columns are allowed.
/// @param options Noise variance and relative numerical rank cutoffs.
/// @return Coefficients, original residuals, rank/spectrum diagnostics and covariance. An underidentified
///         projected fit returns a truncated minimum-norm estimate with unavailable covariance.
/// @throws std::invalid_argument If the problem dimensions, settings or input values are invalid.
/// @throws std::runtime_error If the projection or decomposition cannot be represented.
TwoStageLeastSquaresResult
two_stage_least_squares(const Matrix& design, const Vector& observations,
                        const Matrix& instruments, const TwoStageLeastSquaresOptions& options = {});

} // namespace control_library

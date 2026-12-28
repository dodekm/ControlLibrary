/// @file
/// @brief Generalized least squares and Gaussian linear regression.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>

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
    /// @brief Numerical rank of the whitened system used for the fit, including prior rows when present.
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

} // namespace control_library

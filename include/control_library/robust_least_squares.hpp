/// @file
/// @brief Weighted and robust nonlinear least squares with local uncertainty diagnostics.
/// @ingroup cl_identification
#pragma once

#include <control_library/optimization.hpp>

namespace control_library {

/// @brief Loss applied to each whitened residual.
enum class RobustLoss {
    squared, ///< Half the squared residual.
    huber    ///< Quadratic within the threshold and linear in magnitude beyond it.
};
/// @brief Weighting, robust loss and nonlinear solver options.
struct RobustLeastSquaresOptions {
    /// @brief Damping, differentiation and convergence options for the local solve.
    NonlinearLeastSquaresOptions solver;
    /// @brief Loss function applied to whitened residuals.
    RobustLoss loss{RobustLoss::squared};
    /// @brief Positive transition threshold for Huber loss in whitened residual units.
    double huber_delta{1.345};
    /// @brief Optional positive standard deviations for independent residuals. Supply at most one of scale and covariance.
    Vector scale;
    /// @brief Optional symmetric positive definite residual covariance for correlated observations.
    Matrix covariance;
    /// @brief Relative SVD cutoff in [0, 1) for the weighted Jacobian in scaled coordinates.
    double rank_tolerance{1e-10};
    /// @brief Positive physical units per optimizer coordinate. Empty selects unit scales.
    Vector parameter_scale;
    /// @brief Estimate residual variance from residual energy and remaining degrees of freedom. If false, use unit variance.
    bool estimate_residual_variance{true};
};
/// @brief Local solution with diagnostics in solver and physical coordinates.
struct RobustLeastSquaresResult {
    /// @brief Last accepted parameters in the original coordinates.
    Vector solution;
    /// @brief Termination status. Rank and numerical convergence describe separate properties.
    NumericalStatus status;
    /// @brief Number of attempted solver iterations.
    int iterations;
    /// @brief Sum of the chosen loss over whitened residuals at the solution.
    double objective;
    /// @brief Numerical rank of the weighted Jacobian in scaled coordinates when available.
    Eigen::Index rank;
    /// @brief Ratio of largest to smallest retained singular values for full rank, or infinity if rank deficient.
    double condition_estimate;
    /// @brief Local whitened variance estimate, or NaN when degrees of freedom are insufficient.
    double residual_variance;
    /// @brief Local covariance on the identified subspace in physical coordinates. May be unavailable.
    Matrix parameter_covariance;
    /// @brief Local standard errors in physical coordinates. Unresolved directions can yield infinite errors.
    Vector standard_errors;
    /// @brief Infinity norm of the normalized gradient used by the stopping test.
    double gradient_norm{0};
};

/// @brief Minimize the sum of robust losses on standardized or whitened residuals.
/// The local covariance uses the weighted Jacobian under a Gaussian approximation.
/// For Huber loss it has no sandwich correction. Inspect rank and standard errors
/// separately from convergence. Uncertainty diagnostics can be absent on early failure.
/// A trial residual reporting NonfiniteEvaluation is rejected like a nonfinite
/// returned residual. Initial and accepted-point derivative exceptions propagate.
/// @param problem Residual callback and optional analytical Jacobian in physical coordinates.
/// @param initial Starting point in physical coordinates.
/// @param options Solver options, whitening, loss, scaling and uncertainty settings.
/// @return Last accepted point with termination and local uncertainty diagnostics.
/// @throws std::invalid_argument If model dimensions, settings or initial values are invalid.
RobustLeastSquaresResult
robust_nonlinear_least_squares(const LeastSquaresProblem& problem, const Vector& initial,
                               const RobustLeastSquaresOptions& options = {});

} // namespace control_library

/// @file
/// @brief Square-root information recursive least squares.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>

namespace control_library {

/// @brief Recursive weighted least squares using a triangular square-root information factor.
/// @details With a proper prior and independent scalar measurements, each update minimizes the
/// exponentially discounted sum of squared whitened residuals. The upper triangular factor
/// R satisfies @f$ R^T R = P^{-1} @f$. Givens rotations update R and the transformed right-hand
/// side directly in quadratic work per sample, without forming a normal matrix or covariance.
/// Zero, subnormal or nonfinite computed factor rotation components are replayed from their signed raw-products before rounding.
/// While every accepted nonzero-design sample agrees exactly with the initial center in
/// both supplied and represented whitened coordinates, the estimate stays unchanged;
/// information still accumulates. The first other accepted row resumes ordinary absolute RHS updates.
/// @ingroup cl_identification
class SquareRootRecursiveLeastSquares {
  public:
    /// @brief Initialize from a mean and square-root information factor.
    /// @param prior_mean Finite, nonempty initial parameter estimate.
    /// @param upper_information_factor Finite square upper triangular factor, with strictly
    /// positive diagonal, representing the prior precision as its transpose times itself.
    /// @param forgetting_factor Information discount in (0, 1] per accepted sample.
    /// @throws std::invalid_argument If the inputs are invalid.
    /// @throws std::runtime_error If the transformed initial right-hand side is out of range.
    SquareRootRecursiveLeastSquares(Vector prior_mean, Matrix upper_information_factor,
                                    double forgetting_factor = 1.0);

    /// @brief Initialize from a conventional prior covariance without explicitly inverting it.
    /// @param prior_mean Finite, nonempty initial parameter estimate.
    /// @param prior_covariance Finite symmetric positive-definite parameter covariance.
    /// @param forgetting_factor Information discount in (0, 1] per accepted sample.
    /// @return Initial square-root information estimate.
    /// @throws std::invalid_argument If the inputs are invalid or the normalized covariance
    /// cannot be factored as positive definite.
    /// Exactly symmetric two- or three-coordinate coupled priors additionally
    /// require positive exact represented Sylvester minors before conversion.
    /// @throws std::runtime_error If the initial information coordinates are out of range.
    static SquareRootRecursiveLeastSquares from_covariance(
        Vector prior_mean, const Matrix& prior_covariance, double forgetting_factor = 1.0);

    /// @brief Incorporate one independently weighted scalar observation.
    /// @param regressor Finite vector in the current parameter coordinates.
    /// @param observation Finite scalar observation.
    /// @param observation_standard_deviation Finite strictly positive observation uncertainty
    /// (square root of variance, not variance).
    /// @return Success or numerical failure. Failure preserves the previous estimate and
    /// information factor, including the previous forgetting state. A zero regressor discounts
    /// the prior but does not change the estimate.
    /// @throws std::invalid_argument If the measurement dimensions or values are invalid.
    NumericalStatus update(const Vector& regressor, double observation,
                           double observation_standard_deviation = 1.0);

    /// @brief Current parameter estimate.
    /// @return Estimate in the original coordinates by const reference.
    const Vector& parameters() const noexcept { return parameters_; }

    /// @brief Upper triangular square-root information factor R, with positive diagonal.
    /// @return The current factor by const reference.
    const Matrix& information_factor() const noexcept { return information_factor_; }

    /// @brief Information discount applied per accepted observation.
    /// @return The forgetting factor.
    double forgetting_factor() const noexcept { return forgetting_factor_; }

    /// @brief Compute the upper triangular covariance root S satisfying @f$ P=S S^T @f$.
    /// @details S is R^{-1}; this intentionally does not form the covariance or impose an
    /// arbitrary rank cutoff. Computing the root costs cubic worst-case work.
    /// @return Covariance square root in the original parameter coordinates.
    /// @throws std::runtime_error If the root cannot be represented in double precision.
    Matrix covariance_factor() const;

  private:
    Vector parameters_;
    Matrix information_factor_;
    // First n absolute RHS entries; an extra zero entry marks an exact initial
    // center until the first accepted non-equilibrium row. No object-layout change.
    Vector transformed_rhs_;
    double forgetting_factor_;
};

} // namespace control_library

/// @file
/// @brief Discrete Gramians and square-root balanced truncation.
/// @ingroup cl_modeling
#pragma once

#include <control_library/modeling.hpp>

namespace control_library {

/// @brief Factors of the reachability and observability Gramians for a Schur-stable discrete system.
/// Each Gramian is its factor times the transpose of that factor. The square factors can be singular.
struct DiscreteGramianFactors {
    /// @brief Reachability factor in original state coordinates.
    Matrix reachability;
    /// @brief Observability factor in original state coordinates.
    Matrix observability;
};

/// @brief Compute dense Gramian factors for a strictly Schur-stable discrete system.
/// @note Real two-state models additionally require the strict exact Jury
/// signs of the original represented dynamics, without relaxing the numerical
/// matrix-power decay criterion. No general interval or forward-error
/// certificate is implied.
/// @param model Discrete state-space system in the original coordinates.
/// @return Reachability and observability factors.
/// @throws std::runtime_error If stability cannot be established or the numerical calculation fails.
DiscreteGramianFactors discrete_gramian_factors(const DiscreteStateSpace& model);

/// @brief Compute Hankel singular values of a strictly Schur-stable discrete system.
/// @param model Discrete state-space system in the original coordinates.
/// @return Singular values in descending order, including unresolved and zero values.
/// @note Cancellation-sensitive or exceptional-range cross products of the computed
/// Gramian factors are evaluated as exact signed products before rounding. This
/// does not certify the factors or the true HSVs in ill-conditioned coordinates.
/// @throws std::runtime_error If stability or the singular value calculation cannot be established.
Vector discrete_hankel_singular_values(const DiscreteStateSpace& model);

/// @brief Reduced discrete model with state mappings and error diagnostics.
struct BalancedTruncationResult {
    /// @brief Reduced model with the original feedthrough matrix and sample period.
    DiscreteStateSpace model;
    /// @brief Maps a reduced state to an approximation in the original state coordinates.
    Matrix lift;
    /// @brief Projects an original state into reduced coordinates. The product project times lift should approximate identity.
    Matrix project;
    /// @brief Hankel singular values of the original model in descending order.
    Vector hankel_singular_values;
    /// @brief Number of resolved Hankel singular values.
    Eigen::Index numerical_rank{0};
    /// @brief Twice the sum of discarded Hankel singular values. This classical bound is reported in floating point without certification.
    double error_bound{0.0};
};

/// @brief Reduce a strictly Schur-stable dense system by square-root balanced truncation.
/// Preserves input and output coordinates, direct feedthrough and sample time.
/// The requested order cannot exceed the resolved Hankel rank or cut through an unresolved cluster.
/// @param model Original discrete state-space system.
/// @param order Positive number of retained state coordinates.
/// @return Reduced system, projection, lift and Hankel singular-value diagnostics.
/// @throws std::invalid_argument If the order or model is invalid.
/// @throws std::runtime_error If stability, finite numerical results or projection accuracy cannot be established.
BalancedTruncationResult balanced_truncation(const DiscreteStateSpace& model, Eigen::Index order);

} // namespace control_library

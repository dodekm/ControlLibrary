/// @file
/// @brief Scaled Fisher information for local experiment design.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>

#include <limits>

namespace control_library {

/// @brief Noise weighting and parameter scaling for a local sensitivity matrix.
struct ParameterInformationOptions {
    /// @brief Symmetric positive definite covariance of the stacked observations. Empty selects identity.
    Matrix observation_covariance;
    /// @brief Positive physical change in each parameter per unit scaled change. Empty selects all ones.
    Vector parameter_scales;
    /// @brief Relative singular-value cutoff. Use -1 for machine epsilon times the larger Jacobian dimension.
    double relative_rank_tolerance{-1.0};
};

/// @brief Information matrix and identifiability diagnostics in scaled parameter coordinates.
struct ParameterInformation {
    /// @brief Gram matrix of the whitened and scaled sensitivity matrix.
    Matrix fisher_information;
    /// @brief Singular values of the whitened and scaled sensitivity matrix in descending order.
    Vector singular_values;
    /// @brief Orthonormal columns spanning the directions below the numerical rank cutoff.
    Matrix weak_directions;
    /// @brief Number of singular values strictly above rank_tolerance.
    Eigen::Index rank{0};
    /// @brief Absolute singular-value cutoff used for this result.
    double rank_tolerance{0.0};
    /// @brief Natural logarithm of the information determinant, or negative infinity for deficient rank.
    double log_determinant{-std::numeric_limits<double>::infinity()};
};

/// @brief Assess local parameter identifiability at a fixed experiment and parameter vector.
/// The result uses the SVD of the whitened sensitivity matrix scaled by the supplied parameter scales.
/// Near-singular correlated covariance is checked in reversible original binary units.
/// Two/three-observation principal minors and conditional numerators are evaluated with
/// exact signed products; an unresolved larger covariance cannot supply a valid SPD metric.
/// The Fisher interpretation assumes the specified noise covariance is fixed and independent of the model parameters.
/// @param output_jacobian Finite sensitivity matrix with observation rows and parameter columns.
/// @param options Observation covariance, parameter scaling and rank cutoff.
/// @return Information matrix, numerical rank and weak directions.
/// @throws std::invalid_argument If the sensitivity matrix or options are invalid.
/// @throws std::overflow_error If the weighted sensitivity or information matrix is not representable.
/// @throws std::runtime_error If the singular value decomposition fails.
ParameterInformation analyze_parameter_information(const Matrix& output_jacobian,
                                                   const ParameterInformationOptions& options = {});

} // namespace control_library

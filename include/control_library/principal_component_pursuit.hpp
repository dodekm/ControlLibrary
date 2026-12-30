/// @file
/// @brief Convex low-rank plus sparse matrix decomposition with numerical dual bounds.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>

namespace control_library {

/// @brief Fixed-penalty ADMM, numerical certificate and work settings.
/// @ingroup cl_identification
struct PrincipalComponentPursuitOptions {
    /// Positive dimensionless sparse penalty lambda. Empty uses 1/sqrt(max(m,n)).
    std::optional<double> sparse_weight;
    /// Positive fixed ADMM penalty in normalized data units.
    double penalty{1.};
    std::size_t maximum_iterations{1000}; ///< Maximum ADMM iterations.
    std::size_t maximum_svd_factorizations{3000}; ///< All proximal and certificate SVD attempts.
    /// Evaluate original convex objective/dual certificate at this many
    /// iterations, and on the final iteration.
    std::size_t certificate_interval{5};
    double relative_feasibility_tolerance{1e-8}; ///< Raw and returned-pair relative residual.
    double relative_gap_tolerance{1e-6}; ///< Numerical relative primal upper/dual lower gap.
    double verification_tolerance{1e-8}; ///< Numerical SVD factor verification tolerance.
    std::size_t maximum_workspace_entries{16000000}; ///< Tracked dense entries, not RSS.
};

/// @brief Accepted feasible-pair and dual numerical bounds in explicit units.
/// @ingroup cl_identification
struct PrincipalComponentPursuitResult {
    /// Normalized represented decomposition: M ~= 2^data_exponent*(low_rank+sparse).
    /// The sparse part is corrected from the original normalized M minus
    /// the published low-rank matrix before objective evaluation.
    Matrix low_rank,sparse;
    /// Dimensionless dual matrix for the equality-constrained convex objective.
    Matrix dual;
    int data_exponent{}; ///< Exact common binary input scale.
    double sparse_weight{}; ///< Actual lambda.
    /// Objective bounds in scaled normalized data units. Both share the
    /// objective exponent (physical objective additionally scales by data_exponent).
    int objective_exponent{};
    double scaled_primal_upper{std::numeric_limits<double>::infinity()};
    double scaled_dual_lower{};
    double relative_gap{std::numeric_limits<double>::infinity()}; ///< (upper-lower)/upper.
    /// Original normalized raw iteration residual and returned pair residual,
    /// each divided by original normalized Frobenius norm.
    double raw_relative_feasibility{std::numeric_limits<double>::infinity()};
    double relative_feasibility{std::numeric_limits<double>::infinity()};
    /// Outward numerical feasibility estimates used for acceptance, with
    /// norm reduction and range margins. Not formal interval bounds.
    double raw_relative_feasibility_upper{std::numeric_limits<double>::infinity()};
    double relative_feasibility_upper{std::numeric_limits<double>::infinity()};
    /// Computed upper estimate for dual spectral norm and exact represented
    /// maximum absolute dual entry. These are numerical certificate checks.
    double dual_spectral_upper{std::numeric_limits<double>::infinity()};
    double dual_maximum_absolute{std::numeric_limits<double>::infinity()};
    /// Retained singular directions from the last accepted proximal update
    /// (not a proof of exact rank of the represented matrix).
    Eigen::Index proximal_rank{};
    /// Completed raw ADMM updates, which may exceed the iteration of the
    /// last fully published certificate after work exhaustion/failure.
    std::size_t iterations{};
    /// Iteration of the returned certificate (zero for the feasible
    /// initialization or an analytic endpoint).
    std::size_t certificate_iteration{};
    /// Actual SVD attempts, certificate attempts and exceptional original
    /// residual reductions.
    std::size_t svd_factorizations{},certificate_checks{},exact_residual_entries{};
    std::size_t tracked_workspace_entries{}; ///< Checked dense entry count.
    bool verified_certificate{}; ///< Returned matrices have evaluated numerical bounds.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Termination status.
    std::string message; ///< Diagnostic explanation.
    /// @return True when numerical feasibility and convex objective gap
    /// checks passed. This does not certify unique or true planted components.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Solve the generic equality-constrained principal component pursuit problem.
/// @details Minimize ||L||_* + lambda ||S||_1 subject to L+S=M.
/// The two-block ADMM uses singular and elementwise thresholding. Numerical
/// primal upper/dual lower estimates are evaluated on original represented
/// normalized data, with explicit work limits and nonconvergence status.
/// These are numerical estimates, not formal interval certificates or
/// a guarantee of recovering scientifically identifiable components.
/// @param matrix Finite nonempty matrix M.
/// @param options Penalty, numerical tolerances and explicit work caps.
/// @return Last evaluated candidate, with explicit completion status;
/// empty matrices if no valid certificate is available.
/// @throws std::invalid_argument For invalid dimensions/options/finite inputs.
/// @throws std::length_error If tracked workspace cap is exceeded.
/// @ingroup cl_identification
PrincipalComponentPursuitResult principal_component_pursuit(
    const Matrix& matrix,const PrincipalComponentPursuitOptions& options={});

} // namespace control_library

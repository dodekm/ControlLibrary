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
    /// Normalized represented low-rank component: M ~= 2^data_exponent*(low_rank+sparse).
    Matrix low_rank;
    /// Normalized represented sparse component corrected from original normalized M minus the published low-rank matrix before objective evaluation.
    Matrix sparse;
    /// Dimensionless dual matrix for the equality-constrained convex objective.
    Matrix dual;
    int data_exponent{}; ///< Exact common binary input scale.
    double sparse_weight{}; ///< Actual lambda.
    /// Objective bounds in scaled normalized data units. Both share the
    /// objective exponent (physical objective additionally scales by data_exponent).
    int objective_exponent{};
    double scaled_primal_upper{std::numeric_limits<double>::infinity()}; ///< Computed numerical primal objective upper estimate, in units of 2^objective_exponent of normalized data.
    double scaled_dual_lower{}; ///< Computed numerical dual objective lower estimate in the same units; not a formal interval certificate.
    double relative_gap{std::numeric_limits<double>::infinity()}; ///< (upper-lower)/upper.
    /// Original normalized raw iteration residual divided by original normalized Frobenius norm.
    double raw_relative_feasibility{std::numeric_limits<double>::infinity()};
    /// Returned represented pair residual divided by original normalized Frobenius norm.
    double relative_feasibility{std::numeric_limits<double>::infinity()};
    /// Outward numerical estimate for raw relative feasibility with norm reduction and range margins; not a formal interval bound.
    double raw_relative_feasibility_upper{std::numeric_limits<double>::infinity()};
    /// Outward numerical estimate for returned-pair relative feasibility, checked for acceptance; not a formal interval bound.
    double relative_feasibility_upper{std::numeric_limits<double>::infinity()};
    /// Computed upper estimate for dual spectral norm, evaluated for numerical acceptance.
    double dual_spectral_upper{std::numeric_limits<double>::infinity()};
    /// Exact represented maximum absolute dual entry, evaluated for numerical acceptance.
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
    std::size_t svd_factorizations{}; ///< Actual attempted SVD factorizations.
    std::size_t certificate_checks{}; ///< Actual attempted numerical objective and feasibility checks.
    std::size_t exact_residual_entries{}; ///< Exceptional exact original residual reductions completed.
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

/// @file
/// @brief Separable nonlinear least squares by variable projection.
/// @ingroup cl_optimization
#pragma once

#include <control_library/optimization.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Analytic separable model y ~= design(theta)*c + offset(theta).
/// @ingroup cl_optimization
struct VariableProjectionModel {
    /// Finite m-by-n design at the supplied nonlinear point.
    Matrix design;
    /// Partial derivative of design with respect to each nonlinear coordinate
    /// (same m-by-n dimensions). Empty allows linear-fit-only evaluation.
    std::vector<Matrix> design_derivatives;
    /// Optional finite m-vector additive model offset. Empty is zero.
    Vector offset;
    /// Derivative of the supplied offset (m-by-p); empty when offset is empty
    /// or when requesting a linear-fit-only evaluation.
    Matrix offset_jacobian;
};

/// @brief Linear-factorization and reduced nonlinear-solver controls.
/// @ingroup cl_optimization
struct VariableProjectionOptions {
    /// Relative rank cutoff on the column-equilibrated design, in [0,1).
    double relative_rank_tolerance{1e-12};
    /// Original-data relative linear stationarity tolerance, in (0,1).
    double linear_stationarity_tolerance{1e-10};
    /// Maximum linear correction attempts reusing the design factorization.
    std::size_t maximum_linear_refinements{4};
    /// Use SVD rather than a screened full-column-rank pivoted QR.
    bool force_svd{false};
    /// Reduced analytic-Jacobian Levenberg-Marquardt settings.
    NonlinearLeastSquaresOptions nonlinear;
    /// Maximum actual model callback calls, including the initial point and
    /// invalid/rejected proposals. Does not count cached residual/Jacobian reuse.
    std::size_t maximum_model_evaluations{1000};
};

/// @brief Linear elimination and analytic reduced residual derivative.
/// @ingroup cl_optimization
struct VariableProjectionEvaluation {
    /// Full-rank linear least-squares coefficients in original physical units.
    Vector coefficients;
    /// Actual original residual design*coefficients + offset - observations.
    Vector residual;
    /// Full analytic reduced residual Jacobian, m-by-p, including both
    /// variable-projection terms. Empty when requesting linear fit only or
    /// when a differentiable full-column-rank solution is unresolved.
    Matrix jacobian;
    /// Original-model partial objective gradient at the linear solution,
    /// computed from represented residual and partial derivative (fixed c).
    Vector partial_gradient;
    /// Infinity norm of the represented reduced J^T r gradient.
    double reduced_gradient_norm{std::numeric_limits<double>::infinity()};
    /// Conservative rounding diagnostic for the infinity norm of the represented
    /// original partial gradient.
    double partial_gradient_norm{std::numeric_limits<double>::infinity()};
    /// Numerical rank of the column-equilibrated design, if resolved.
    Eigen::Index rank{0};
    /// Whether a successful factorization actually determined rank.
    bool rank_available{false};
    /// Original-data relative linear stationarity certificate.
    double linear_stationarity{std::numeric_limits<double>::infinity()};
    /// Attempted pivoted QR factorizations.
    std::size_t qr_factorizations{0};
    /// Attempted SVD factorizations.
    std::size_t svd_factorizations{0};
    /// Additional linear corrections using the original factorization.
    std::size_t linear_refinements{0};
    /// Exact span-preserving design/offset derivatives, for which the
    /// reduced tangent is mathematically identically zero.
    std::size_t span_preserving_derivatives{0};
    /// General exact column-space reconstruction proofs attempted
    /// near cancellation (separate from simple proportional proofs).
    std::size_t span_proof_attempts{0};
    /// Success requires full numerical column rank, certified linear
    /// stationarity, finite represented residual/derivative if requested.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of an unresolved evaluation.
    std::string message;

    /// @return True when a full-rank evaluation and requested derivative are available.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Compute the optimal linear coefficients and full analytic variable-
/// projection reduced residual derivative at one nonlinear point.
/// @details Full numerical column rank is required; changing/truncated rank
/// is not given a constant-rank derivative claim. The two derivative terms
/// are both included even when the residual is nonzero. Empty design
/// derivatives request a linear-fit-only evaluation. No normal equations
/// are formed. For weighted data, supply already standardized observations,
/// design, offset and all derivatives consistently in the same row units.
/// @param model Analytic design, derivative and optional offset information.
/// @param observations Finite nonempty observation vector.
/// @param options Linear rank/accuracy/factorization settings.
/// @return Evaluated coefficients, original residual and full reduced Jacobian.
/// @throws std::invalid_argument On invalid dimensions, observations or options.
/// @ingroup cl_optimization
VariableProjectionEvaluation evaluate_variable_projection(
    const VariableProjectionModel& model,const Vector& observations,
    const VariableProjectionOptions& options={});

/// @brief Reduced local solve and its actual final evaluation.
/// @ingroup cl_optimization
struct VariableProjectionResult {
    /// Last accepted nonlinear point (initial point if unavailable).
    Vector nonlinear_parameters;
    /// Actual final evaluated linear coefficients and reduced derivatives.
    VariableProjectionEvaluation evaluation;
    /// Accepted local result's physical residual norm.
    double residual_norm{std::numeric_limits<double>::infinity()};
    /// Actual model callback invocations, including rejected trials.
    std::size_t model_evaluations{0};
    /// Rejected domain, nonfinite, rank-deficient or unresolved evaluations.
    std::size_t invalid_evaluations{0};
    /// Rejected rank-deficient evaluations.
    std::size_t rank_rejections{0};
    /// Total attempted QR factorizations over actual model evaluations.
    std::size_t qr_factorizations{0};
    /// Total attempted SVD factorizations over actual model evaluations.
    std::size_t svd_factorizations{0};
    /// Accepted nonlinear point changes observed through the LM Jacobian cache.
    std::size_t accepted_updates{0};
    /// Reduced nonlinear solver trial iterations when returned normally;
    /// actual callback budget termination is represented by model_evaluations.
    int iterations{0};
    /// Numerical termination status (local first-order only).
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic for incomplete solve.
    std::string message;

    /// @return True for a full-rank linearly certified, locally stationary result.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Locally fit the nonlinear parameters of a separable least-squares
/// model, eliminating its linear coefficients at every evaluated point.
/// @details Uses the existing LM solver with full analytic reduced Jacobian
/// and deterministic cached evaluations. Rank-deficient, domain-invalid or
/// nonfinite trials are rejected, not assigned a spurious derivative.
/// Success is a local first-order result, not a global-optimum,
/// uniqueness or identifiability claim.
/// @param model Deterministic analytic model callback, including one design
/// derivative per nonlinear coordinate and offset Jacobian if applicable.
/// @param observations Finite nonempty observation vector.
/// @param initial Finite nonempty nonlinear starting point.
/// @param options Linear factorization, numerical tolerances and solver budgets.
/// @return Last accepted full-rank evaluated point and work/status diagnostics.
/// @throws std::invalid_argument For invalid dimensions/options. Callback
/// domain_error or NonfiniteEvaluation marks an invalid trial; other exceptions propagate.
/// @ingroup cl_optimization
VariableProjectionResult solve_variable_projection(
    const std::function<VariableProjectionModel(const Vector&)>& model,
    const Vector& observations,const Vector& initial,
    const VariableProjectionOptions& options={});

} // namespace control_library

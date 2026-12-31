/// @file
/// @brief Deterministic finite-record input/output state-space subspace realization.
/// @ingroup cl_identification
#pragma once

#include <control_library/modeling.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Known model order, block horizon and numerical verification/work settings.
struct DeterministicSubspaceOptions {
    Eigen::Index order{}; ///< Required positive state order.
    Eigen::Index block_rows{}; ///< Required future Hankel horizon (at least two).
    bool allow_approximate_order{false}; ///< Permit a separated rank-n truncation meeting all residual checks.
    double relative_rank_tolerance{1e-10}; ///< Strict relative QR-pivot/SVD cutoff in normalized units, with roundoff floor.
    double relative_projected_tail_tolerance{1e-8}; ///< Actual projected reconstruction tolerance.
    double relative_shift_tolerance{1e-8}; ///< Actual observability shift defect divided by basis Frobenius norm.
    double relative_fit_tolerance{1e-8}; ///< Complete original-record prediction tolerance in explicit normalized output units.
    double stationarity_tolerance{1e-8}; ///< Normalized parameter-fit stationarity tolerance.
    double orthogonality_tolerance{1e-8}; ///< Basis orthogonality and input QR null-residual check tolerance.
    std::size_t maximum_factorizations{4}; ///< Actual QR/SVD attempts; autonomous route needs three.
    std::size_t maximum_workspace_entries{16U*1024U*1024U}; ///< Tracked dense entry cap, not RSS.
};

/// @brief Verified deterministic realization and actual rank/residual/work diagnostics.
struct DeterministicSubspaceResult {
    DiscreteStateSpace model; ///< Physical input/output units, arbitrary identified state gauge; empty on failure.
    Vector initial_state; ///< Initial state in returned model coordinates; empty on failure.
    Eigen::VectorXi input_exponents; ///< Input channel units are 2^exponent, repeated over lags.
    Eigen::VectorXi output_exponents; ///< Output channel units are 2^exponent, repeated over lags.
    Vector projected_singular_values; ///< Descending singular values in normalized projected Hankel coordinates.
    Eigen::Index input_rank{}; ///< Resolved numerical rank of the future-input row space (zero on autonomous route).
    Eigen::Index projected_rank{}; ///< Resolved numerical rank of the projected output basis.
    Eigen::Index shift_rank{}; ///< Resolved numerical rank of the observability shift fit.
    Eigen::Index parameter_rank{}; ///< Resolved numerical rank of the joint parameter-design fit.
    double relative_input_null_error{std::numeric_limits<double>::infinity()}; ///< Input QR trailing-coordinate defect; zero for no input.
    double projected_absolute_rank_floor{}; ///< Conservative absolute projection roundoff floor from original normalized Hankel.
    double relative_projected_tail{std::numeric_limits<double>::infinity()}; ///< Actual residual of retained projected basis.
    double basis_orthogonality_error{std::numeric_limits<double>::infinity()}; ///< Frobenius defect of retained basis Gram matrix.
    double relative_shift_error{std::numeric_limits<double>::infinity()}; ///< Original normalized observability shift residual.
    double relative_parameter_fit_error{std::numeric_limits<double>::infinity()}; ///< Actual normalized parameter-design residual.
    double parameter_stationarity{std::numeric_limits<double>::infinity()}; ///< Maximum normalized LS score defect.
    double relative_normalized_recurrence_error{std::numeric_limits<double>::infinity()}; ///< Fitted normalized model's original-record residual.
    double relative_physical_recurrence_error{std::numeric_limits<double>::infinity()}; ///< Physically mapped model's original-record residual in normalized output units.
    std::size_t qr_factorizations{}; ///< Actual attempted QR factorizations.
    std::size_t svd_factorizations{}; ///< Actual attempted SVD factorizations.
    std::size_t exact_affine_replays{}; ///< Exceptional original signed-product reductions.
    std::size_t rounded_affine_to_zero{}; ///< Actual nonzero computed affine sums rounding to zero, not original data loss.
    std::size_t tracked_workspace_entries{}; ///< Checked conservative named dense-entry budget.
    bool verified_model{}; ///< True only after all numerical checks and physical conversion.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical completion status.
    std::string message; ///< Diagnostic explanation of status.
    /// @return True only when the physically mapped model passed the numerical verification.
    bool complete() const noexcept {return verified_model&&status==NumericalStatus::success;}
};

/// @brief Identify a deterministic sampled model from a finite input/output record.
/// @details Known order and horizon. Inputs/outputs are time-node columns with
/// y[k]=C*x[k]+D*u[k], x[k+1]=A*x[k]+B*u[k]. Last input only serves feedthrough.
/// A zero-width input (0-by-N or 0-by-0) selects autonomous output-Hankel realization.
/// Channel powers of two are exactly reversible, repeated over every lag.
/// Implicit input QR removes its row-space without forming a square sample
/// projector. A rank-resolved projected output basis gives A,C by shift
/// invariance; B,D,x0 are fitted jointly for fixed A,C by rank-checked SVD.
/// Rank, tail, shift, original-record recurrence and coefficient conversion
/// checks must all pass; incomplete results expose no partial physical model.
/// Approximate truncation is optional and is not stochastic subspace ID,
/// global joint noisy-data fitting, stability or a unique physical state basis.
/// @param inputs Finite m-by-N input record (m=0 also permits a default empty matrix).
/// @param outputs Finite nonempty p-by-N output record.
/// @param sample_time Finite positive sampling period, not estimated by the method.
/// @param options Explicit order/horizon and numerical settings.
/// @return Verified model or incomplete diagnostic with actual work prefix.
/// @throws std::invalid_argument For invalid dimensions/options/finite data.
/// @throws std::length_error If checked dimensions or tracked-entry cap are exceeded.
/// @ingroup cl_identification
DeterministicSubspaceResult deterministic_subspace_realization(
    const Matrix& inputs,const Matrix& outputs,double sample_time,
    const DeterministicSubspaceOptions& options);

} // namespace control_library

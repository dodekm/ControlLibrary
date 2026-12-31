/// @file
/// @brief Scale-aware nonnegative matrix factorization by alternating rank-one block updates.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Work and stationarity settings for a local HALS factorization.
/// @ingroup cl_identification
struct NonnegativeMatrixFactorizationOptions {
    /// Maximum complete alternating sweeps, including attempted rejected sweeps.
    std::size_t maximum_sweeps{100};
    /// Maximum component-block attempts (one full sweep needs twice the rank).
    std::size_t maximum_block_updates{std::numeric_limits<std::size_t>::max()};
    /// Maximum normalized projected KKT defect, in (0,1).
    double stationarity_tolerance{1e-8};
    /// Rebuild the original residual after each component block rather than
    /// maintaining it by rank-one updates within a half sweep.
    bool refresh_each_block{false};
    /// Cap on tracked dense workspace entries, not process RSS.
    std::size_t maximum_workspace_entries{16000000};
};

/// @brief Last accepted finite nonnegative factors and numerical diagnostics.
/// @ingroup cl_identification
struct NonnegativeMatrixFactorizationResult {
    /// Left factor with each nonzero column normalized to maximum one.
    Matrix left;
    /// Right factor in data-scaled coordinates: A ~= 2^data_exponent * left * scaled_right.
    Matrix scaled_right;
    /// Physical right factor; available only if every computed positive
    /// entry survives finite binary64 conversion.
    Matrix right;
    int data_exponent{}; ///< Common exact binary scaling of the represented data.
    bool right_available{}; ///< Whether right has been populated.
    double initial_residual_norm{std::numeric_limits<double>::infinity()}; ///< Initial Frobenius residual norm in scaled data units.
    double residual_norm{std::numeric_limits<double>::infinity()}; ///< Last accepted Frobenius residual norm in scaled data units.
    /// Last residual norm divided by scaled data norm. Zero for exact zero
    /// data with exact zero residual; infinity for zero data with nonzero residual.
    double relative_residual{std::numeric_limits<double>::infinity()};
    /// Maximum dimensionless projected KKT defect of the left block.
    /// Directions have unit Euclidean norm; each target row/column is
    /// scaled by its maximum data or fitted magnitude, whichever is larger.
    double left_stationarity{std::numeric_limits<double>::infinity()};
    /// Maximum dimensionless projected KKT defect of the right block, with the same scaling convention.
    double right_stationarity{std::numeric_limits<double>::infinity()};
    /// Number of rank-one components with an identically zero factor side.
    Eigen::Index zero_components{};
    std::size_t attempted_sweeps{}; ///< Actual whole-sweep attempts, including rejected attempts.
    std::size_t accepted_sweeps{}; ///< Actual accepted whole sweeps.
    std::size_t block_updates{}; ///< Component-block attempts, including zero directions.
    std::size_t full_residual_evaluations{}; ///< Original residual rebuilds.
    std::size_t exact_residual_entries{}; ///< Exceptional original signed residual reductions.
    std::size_t exact_block_entries{}; ///< Exceptional original leave-one-out block reductions.
    std::size_t exact_stationarity_entries{}; ///< Exceptional original KKT reductions.
    std::size_t exact_objective_comparisons{}; ///< Near-tie signed residual-square comparisons.
    std::size_t exact_sweep_retries{}; ///< Budgeted whole-sweep retries using original block numerators.
    std::size_t tracked_workspace_entries{}; ///< Conservatively tracked dense entry budget.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Termination status.
    std::string message; ///< Diagnostic explanation.
    /// @return True only if the final projected first-order checks were met.
    /// This does not certify a global minimum, a unique factorization, or non-degenerate factors.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Fit a nonnegative matrix by local alternating hierarchical least squares.
/// @details Minimize ||A-WH||_F over W,H >= 0 using caller-provided
/// initialization. Each full alternating sweep must not increase the
/// recomputed represented residual norm. Local first-order checks use the
/// original represented data and accepted factors. Bounds, work limits,
/// incomplete results, scaling and zero components remain explicit.
/// @param data Finite nonempty nonnegative matrix A.
/// @param initial_left Finite nonnegative m-by-r physical left initialization.
/// @param initial_right Finite nonnegative r-by-n physical right initialization.
/// @param options Work caps and projected stationarity settings.
/// @return Last accepted feasible factors (empty if initialization is unresolved),
/// with explicit success/failure status. The method is local and nonconvex.
/// @throws std::invalid_argument For invalid dimensions/options/finite or sign constraints.
/// @throws std::length_error If the tracked workspace entry cap is exceeded.
/// @ingroup cl_identification
NonnegativeMatrixFactorizationResult fit_nonnegative_matrix_factorization(
    const Matrix& data,const Matrix& initial_left,const Matrix& initial_right,
    const NonnegativeMatrixFactorizationOptions& options={});

} // namespace control_library

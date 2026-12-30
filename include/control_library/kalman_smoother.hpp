/// @file
/// @brief Fixed-interval Rauch–Tung–Striebel smoothing.
/// @ingroup cl_estimation
#pragma once

#include <control_library/estimation.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace control_library {

/// @brief State transition from node k to k+1.
/// The next state is the transition matrix times the current state plus the offset and process noise.
struct RtsInterval {
    /// @brief State transition matrix.
    Matrix transition;
    /// @brief Symmetric positive semidefinite covariance of the process increment.
    Matrix process_covariance;
    /// @brief Optional affine increment such as a held input mapped into state coordinates. Empty means zero.
    Vector offset{};
};

/// @brief Fixed-window posterior moments and diagnostics.
struct RtsResult {
    /// @brief Smoothed state means and covariances in time order. Empty on failure.
    std::vector<EstimatorResult> smoothed;
    /// @brief Entry k is the conditional cross-covariance of states k and k+1 given all samples. Empty on failure.
    std::vector<Matrix> lag_one_covariances;
    /// @brief Outcome of the backward pass.
    NumericalStatus status{NumericalStatus::success};
    /// @brief Diagnostic text on failure.
    std::string message;
    /// @brief Zero-based index of the failed backward step when available.
    std::optional<std::size_t> failed_interval;

    /// @brief Report a successful backward pass.
    /// @return True when this operation has success status.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Smooth a record of filtered estimates from one linear Gaussian model.
/// Use the prediction at nodes with missing measurements. Each forecast must be
/// numerically positive definite. Singular forecasts or inconsistent filtered
/// covariances return a numerical failure and an empty trajectory.
/// For zero process noise and an exactly triangular transition, the coupled mean
/// uses the deterministic affine inverse by substitution. For a finite dense gain,
/// failed deterministic lag/covariance dots are retried with exact represented products;
/// the original positive-semidefinite and finite-range checks still apply.
/// @param filtered At least one successful filtered estimate, in forward time order.
/// @param intervals Exactly one transition for each adjacent pair of filtered estimates.
/// @return Smoothed estimates, lag-one cross-covariances and termination diagnostics.
/// @throws std::invalid_argument If the records or covariance dimensions and properties are invalid.
RtsResult smooth_rts(const std::vector<EstimatorResult>& filtered,
                     const std::vector<RtsInterval>& intervals);

} // namespace control_library

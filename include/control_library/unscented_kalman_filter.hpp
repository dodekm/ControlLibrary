/// @file
/// @brief Scaled unscented Kalman filtering in Euclidean coordinates.
/// @ingroup cl_estimation
#pragma once

#include <control_library/estimation.hpp>

namespace control_library {

/// @brief Parameters of the scaled unscented transform.
struct UnscentedKalmanFilterOptions {
    /// @brief Sigma-point spread in (0, 1].
    double alpha{1.0};
    /// @brief Nonnegative correction to the central covariance weight.
    double beta{2.0};
    /// @brief Secondary spread with positive state dimension plus kappa.
    double kappa{0.0};
};

/// @brief Scaled unscented Kalman filter with independent additive Gaussian noise.
/// Uses Euclidean state and measurement coordinates. Prediction advances from k to k+1.
/// Use the same held input for correction at k+1 if the sample precedes the input change.
/// A numerical failure preserves the current estimate.
class UnscentedKalmanFilter {
  public:
    /// @brief Initialize the nonlinear filter.
    /// @param system Discrete nonlinear state transition and output model.
    /// @param process_covariance Symmetric positive semidefinite covariance per transition.
    /// @param measurement_covariance Symmetric positive semidefinite covariance per measurement;
    /// the innovation covariance must be positive definite during correction.
    /// @param initial_state Initial state estimate.
    /// @param initial_covariance Symmetric positive semidefinite state error covariance.
    /// @param options Unscented transform parameters.
    UnscentedKalmanFilter(NonlinearDiscreteSystem system, Matrix process_covariance,
                          Matrix measurement_covariance, Vector initial_state,
                          Matrix initial_covariance, UnscentedKalmanFilterOptions options = {});
    /// @brief Propagate sigma points through one discrete transition and include process noise.
    /// @param input Input held on the transition.
    /// @return Predicted estimate or the retained estimate on numerical failure.
    EstimatorResult predict(const Vector& input);
    /// @brief Map sigma points through the output model and correct the current estimate.
    /// @param measurement Output sample at the current estimate time.
    /// @param input Input present when the output was sampled.
    /// @return Posterior estimate or the retained estimate on numerical failure.
    EstimatorResult correct(const Vector& measurement, const Vector& input);
    /// @brief Borrow the current estimate until the next successful mutation.
    /// @return Reference to the stored state vector.
    const Vector& state() const noexcept {
        return state_;
    }
    /// @brief Borrow the current covariance until the next successful mutation.
    /// @return Reference to the stored state covariance matrix.
    const Matrix& covariance() const noexcept {
        return covariance_;
    }
    /// @brief Replace the stored estimate.
    /// @param state New finite state estimate.
    /// @param covariance Symmetric positive semidefinite state error covariance.
    void reset(Vector state, Matrix covariance);

  private:
    EstimatorResult commit_estimate(Vector state, Matrix covariance);

    NonlinearDiscreteSystem system_;
    Matrix process_covariance_, measurement_covariance_;
    Vector state_;
    Matrix covariance_;
    double spread_;
    double covariance_adjustment_;
    double centered_mean_scale_{0.0}; // Signed mean-direction root for negative adjustments.
    double central_covariance_root_{0.0}; // Equal-outer-mean central covariance weight root.
    bool zero_center_mean_{false};
};

} // namespace control_library

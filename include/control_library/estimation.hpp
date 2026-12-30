/// @file
/// @brief Discrete state observers and Kalman filters.
/// @ingroup cl_estimation
#pragma once

#include <control_library/modeling.hpp>

#include <functional>
#include <string>

namespace control_library {

/// @brief State estimate and diagnostics returned by a filtering operation.
struct EstimatorResult {
    /// @brief State at the returned estimate.
    Vector state;
    /// @brief State error covariance. An observer without a noise model returns an empty matrix.
    Matrix covariance;
    /// @brief Outcome of the operation.
    NumericalStatus status{NumericalStatus::success};
    /// @brief Diagnostic text on failure.
    std::string message;
    /// @brief Report successful completion.
    /// @return True when this operation has success status.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Discrete Luenberger observer with a fixed gain.
/// The update is @f$\hat{x}_{k+1}=A\hat{x}_k+Bu_k+L(y_k-C\hat{x}_k-Du_k)@f$.
class DiscreteObserver {
  public:
    /// @brief Store the discrete plant, gain and initial estimate.
    /// @param model Plant in the observer state coordinates.
    /// @param gain Innovation gain with one row per state and one column per output.
    /// @param initial_state Estimate before the first update.
    /// @throws std::invalid_argument If the gain or initial state has invalid dimensions or values.
    DiscreteObserver(DiscreteStateSpace model, Matrix gain, Vector initial_state);
    /// @brief Propagate and correct using the measurement at the start of the interval.
    /// @param input Input applied on interval k and used for direct feedthrough.
    /// @param measurement Output measured at node k.
    /// @return Node k+1 estimate. Numerical failure retains the previous state.
    /// @note Severe cancellation or nonfinite intermediate products in the linear innovation
    ///       are re-evaluated with an exact binary product sum.
    EstimatorResult step(const Vector& input, const Vector& measurement);
    /// @brief Borrow the current estimate until the next successful mutation.
    /// @return Reference to the stored state vector.
    const Vector& state() const noexcept {
        return state_;
    }
    /// @brief Replace the stored estimate.
    /// @param state New finite state vector in the plant coordinates.
    void reset(Vector state);

  private:
    DiscreteStateSpace model_;
    Matrix gain_;
    Vector state_;
};

/// @brief Discrete linear Kalman filter with independent additive white process and measurement noise.
/// Call predict() to advance from k to k+1. If the sample precedes the next input change,
/// pass the same held input to correct() at k+1. The filter does not track sample times.
class KalmanFilter {
  public:
    /// @brief Initialize the linear estimator.
    /// @param model Discrete state-space plant.
    /// @param process_covariance Symmetric positive semidefinite covariance of one process increment.
    /// @param measurement_covariance Symmetric positive definite covariance of one sample.
    /// @param initial_state Initial state estimate.
    /// @param initial_covariance Symmetric positive semidefinite initial state error covariance.
    /// @throws std::invalid_argument If dimensions, covariance properties or initial values are invalid.
    KalmanFilter(DiscreteStateSpace model, Matrix process_covariance, Matrix measurement_covariance,
                 Vector initial_state, Matrix initial_covariance);
    /// @brief Advance the state and covariance by one sample.
    /// @param input Input applied on the transition interval.
    /// @return Prediction or the retained estimate with a numerical failure status.
    /// @note Severe state-sum cancellation, subnormal loss and nonfinite intermediate
    /// products are guarded by exact represented signed-product replay; covariance is unchanged.
    EstimatorResult predict(const Vector& input);
    /// @brief Correct the current estimate using the innovation @f$y-C\hat{x}-Du@f$.
    /// @param measurement Output at the current estimate time.
    /// @param input Input present when the output was sampled.
    /// @return Posterior estimate or the retained estimate on numerical failure.
    /// @note Severe cancellation or nonfinite intermediate products in the linear innovation
    ///       are re-evaluated with an exact binary product sum. For structurally independent
    ///       linear scalar channels, severe finite posterior-mean cancellation may be
    ///       replayed in the original information form including known feedthrough.
    ///       Coupled single-output linear state correction can also replay the
    ///       original terms with the represented gain when state cancellation,
    ///       a nonfinite intermediate or tiny-innovation rounding loss is indicated;
    ///       covariance arithmetic is unchanged.
    EstimatorResult correct(const Vector& measurement, const Vector& input);
    /// @brief Correct the current estimate when the plant has zero direct feedthrough.
    /// @param measurement Measured output at the current estimate time.
    /// @return Posterior estimate or the retained estimate on numerical failure.
    /// @throws std::invalid_argument If direct feedthrough is nonzero.
    EstimatorResult correct(const Vector& measurement);
    /// @brief Borrow the current state estimate until the next successful mutation.
    /// @return Reference to the stored state vector.
    const Vector& state() const noexcept {
        return state_;
    }
    /// @brief Borrow the current state error covariance until the next successful mutation.
    /// @return Reference to the stored state covariance matrix.
    const Matrix& covariance() const noexcept {
        return covariance_;
    }
    /// @brief Replace the state and state error covariance.
    /// @param state New finite state estimate.
    /// @param covariance Symmetric positive semidefinite error covariance in state coordinates.
    void reset(Vector state, Matrix covariance);

  private:
    DiscreteStateSpace model_;
    Matrix Q_, R_;
    Vector state_;
    Matrix covariance_;
};

/// @brief First-order discrete extended Kalman filter in Euclidean coordinates.
/// Uses additive independent process and measurement noise with fixed covariances.
/// Prediction linearizes the transition at the prior state. Correction linearizes
/// the output at the current estimate.
class ExtendedKalmanFilter {
  public:
    /// @brief Callback returning a state Jacobian given the state and input.
    using Jacobian = std::function<Matrix(const Vector&, const Vector&)>;
    /// @brief Initialize the nonlinear estimator.
    /// @param system Discrete nonlinear state transition and output model.
    /// @param transition_jacobian Derivative of the transition with respect to the state.
    /// @param output_jacobian Derivative of the output with respect to the state.
    /// @param process_covariance Symmetric positive semidefinite covariance of one process increment.
    /// @param measurement_covariance Symmetric positive definite covariance of one output sample.
    /// @param initial_state Initial state estimate.
    /// @param initial_covariance Symmetric positive semidefinite initial state error covariance.
    ExtendedKalmanFilter(NonlinearDiscreteSystem system, Jacobian transition_jacobian,
                         Jacobian output_jacobian, Matrix process_covariance,
                         Matrix measurement_covariance, Vector initial_state,
                         Matrix initial_covariance);
    /// @brief Advance the state and first-order covariance by one sample.
    /// @param input Input applied on the transition interval.
    /// @return Prediction or the retained estimate with a numerical failure status.
    EstimatorResult predict(const Vector& input);
    /// @brief Correct with a measurement at the current estimate time.
    /// @param measurement Output sample in model output coordinates.
    /// @param input Input present when the output was sampled.
    /// @return Posterior estimate or the retained estimate on numerical failure.
    EstimatorResult correct(const Vector& measurement, const Vector& input);
    /// @brief Borrow the current state estimate until the next successful mutation.
    /// @return Reference to the stored state vector.
    const Vector& state() const noexcept {
        return state_;
    }
    /// @brief Borrow the current state error covariance until the next successful mutation.
    /// @return Reference to the stored state covariance matrix.
    const Matrix& covariance() const noexcept {
        return covariance_;
    }
    /// @brief Replace the state and state error covariance.
    /// @param state New finite state estimate.
    /// @param covariance Symmetric positive semidefinite error covariance in state coordinates.
    void reset(Vector state, Matrix covariance);

  private:
    NonlinearDiscreteSystem system_;
    Jacobian transition_jacobian_, output_jacobian_;
    Matrix Q_, R_;
    Vector state_;
    Matrix covariance_;
};

} // namespace control_library

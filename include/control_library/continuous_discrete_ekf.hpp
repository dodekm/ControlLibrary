/// @file
/// @brief Continuous-discrete extended Kalman filtering.
/// @ingroup cl_estimation
#pragma once

#include <control_library/differentiable_models.hpp>
#include <control_library/estimation.hpp>
#include <control_library/ode.hpp>

#include <Eigen/Cholesky>
#include <functional>
#include <optional>

namespace control_library {

namespace detail {
struct EstimatorCorrectionWorkspace {
    Matrix pht;
    Matrix innovation_covariance;
    Matrix gain;
    Matrix left;
    Vector corrected_state;
    Vector whitened_innovation;
    Vector symmetry_workspace;
    Eigen::LLT<Matrix> factorization;
};
} // namespace detail

/// @brief Innovation diagnostics for a successful, nonempty measurement correction.
struct KalmanInnovation {
    /// @brief Measurement minus predicted output.
    Vector residual;
    /// @brief Innovation covariance at the prediction.
    Matrix covariance;
    /// @brief Squared Mahalanobis norm of the innovation.
    double normalized_squared;
    /// @brief Gaussian log density of the measurement under the prediction.
    double log_likelihood;
};

/// @brief Snapshot of a timed prediction or measurement correction.
struct TimedEkfResult {
    /// @brief Time of the returned estimate in the model time units.
    double timestamp;
    /// @brief Current estimate and numerical status.
    EstimatorResult estimate;
    /// @brief Diagnostics when a nonempty measurement correction succeeds.
    std::optional<KalmanInnovation> innovation;
    /// @brief Accepted adaptive integration steps during this prediction.
    Eigen::Index accepted_steps{0};
    /// @brief Rejected adaptive integration steps during this prediction.
    Eigen::Index rejected_steps{0};
    /// @brief Report successful completion.
    /// @return True when this operation has success status.
    bool complete() const noexcept {
        return estimate.complete();
    }
};

/// @brief Input callback taking time and returning a finite vector in model input coordinates.
using TimedInput = std::function<Vector(double)>;

/// @brief First-order filter for continuous dynamics and discrete measurement samples.
/// Prediction integrates the state and @f$\dot{P}=AP+PA^T+Q_c@f$, with @f$A@f$ the state
/// Jacobian along the predicted trajectory. The process spectral density @f$Q_c@f$ is in
/// state covariance units per unit time. Predict to a sample time before correcting.
/// A numerical failure retains the last valid time, state and covariance.
class ContinuousDiscreteEkf {
  public:
    /// @brief Initialize the filter and retain the model and fixed parameters.
    /// @param model Timed continuous plant with differentiable dynamics and output.
    /// @param process_spectral_density Symmetric positive semidefinite spectral density in state coordinates.
    /// @param measurement_covariance Symmetric positive definite covariance per output sample.
    /// @param initial_time Finite start time.
    /// @param initial_state Initial state estimate.
    /// @param initial_covariance Symmetric positive semidefinite initial state error covariance.
    /// @param parameters Fixed model parameter vector of the declared dimension.
    ContinuousDiscreteEkf(TimedContinuousSystem model, Matrix process_spectral_density,
                          Matrix measurement_covariance, double initial_time, Vector initial_state,
                          Matrix initial_covariance, Vector parameters = {});

    /// @brief Integrate to a finite time at or after the current time.
    /// @param time Requested endpoint.
    /// @param held_input Constant input over the interval.
    /// @param options Adaptive integration options.
    /// @return Prediction or retained estimate and integration diagnostics on failure.
    TimedEkfResult predict_to(double time, const Vector& held_input,
                              const TimedOdeOptions& options = {});
    /// @brief Integrate with an input that is evaluated at the solver stage times.
    /// @param time Requested finite endpoint at or after the current time.
    /// @param input Callable input during integration.
    /// @param options Adaptive integration options.
    /// @return Prediction or retained estimate and integration diagnostics on failure.
    TimedEkfResult predict_to(double time, const TimedInput& input,
                              const TimedOdeOptions& options = {});
    /// @brief Correct the stored estimate at its current time.
    /// @param time Measurement timestamp, which must equal the current filter time exactly.
    /// @param measurement Measured output.
    /// @param input Input present at measurement time.
    /// @return Updated estimate with innovation diagnostics when available.
    /// @throws std::invalid_argument If the timestamp, input or measurement is invalid.
    TimedEkfResult correct(double time, const Vector& measurement, const Vector& input);

    /// @brief Return the time of the current estimate.
    /// @return Timestamp of the stored estimate.
    double time() const noexcept {
        return time_;
    }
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

  private:
    TimedEkfResult predict_to_impl(
        double time, const std::function<const Vector&(double)>& input,
        const TimedOdeOptions& options);

    TimedContinuousSystem model_;
    Matrix spectral_density_;
    Matrix measurement_covariance_;
    double time_;
    Vector state_;
    Matrix covariance_;
    Vector parameters_;
    detail::EstimatorCorrectionWorkspace correction_workspace_;
};

} // namespace control_library

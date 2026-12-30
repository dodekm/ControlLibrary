#pragma once

/** @file
 *  @brief State-space models, autonomous nonlinear systems, and held-input simulation.
 *  @ingroup cl_modeling
 */

#include <control_library/types.hpp>

#include <functional>
#include <string>
#include <vector>

namespace control_library {

/** @brief Linear time-invariant system with `dx/dt = A*x + B*u` and `y = C*x + D*u`.
 *
 * If the state, input, and output dimensions are n, m, and p, the matrices
 * have dimensions n-by-n, n-by-m, p-by-n, and p-by-m, respectively.
 */
struct ContinuousStateSpace {
    Matrix A; ///< State matrix.
    Matrix B; ///< Input matrix.
    Matrix C; ///< Output matrix.
    Matrix D; ///< Direct feedthrough matrix.
};
/// Linear time-invariant system with `x[k+1] = A*x[k] + B*u[k]` and `y[k] = C*x[k] + D*u[k]`.
struct DiscreteStateSpace {
    Matrix A; ///< State transition matrix.
    Matrix B; ///< Discrete input matrix.
    Matrix C; ///< Output matrix.
    Matrix D; ///< Direct feedthrough matrix.
    /// Sample period in seconds. Supply a finite positive value before use.
    double sample_time{0.0};
};
/** @brief Check finite matrices and consistent state-space dimensions.
 *  @param model Continuous model with a nonempty square state matrix.
 *  @throws std::invalid_argument If the matrix dimensions or values are invalid.
 */
void validate(const ContinuousStateSpace& model);
/** @brief Check dimensions, finite matrices, and a finite positive sample period.
 *  @param model Discrete model to validate.
 *  @throws std::invalid_argument If a model check fails.
 */
void validate(const DiscreteStateSpace& model);

/// Autonomous plant with `dx/dt = f(x,u)` and `y = h(x,u)`.
struct NonlinearContinuousSystem {
    /// Positive dimension of the state vector.
    Eigen::Index state_dimension{0};
    /// Input dimension. Zero denotes an unforced model.
    Eigen::Index input_dimension{0};
    /// Output dimension. Zero permits an empty measurement callback.
    Eigen::Index output_dimension{0};
    /// Required derivative map, returning a finite vector of length state_dimension.
    std::function<Vector(const Vector&, const Vector&)> f;
    /// Measurement map, returning a finite vector of length output_dimension.
    std::function<Vector(const Vector&, const Vector&)> h;
    /// Check declared dimensions and callback presence. Throws std::invalid_argument on failure.
    void validate() const;
};

/// Sampled plant with `x[k+1] = g(x[k],u[k])` and `y[k] = h(x[k],u[k])`.
struct NonlinearDiscreteSystem {
    /// Positive dimension of the state vector.
    Eigen::Index state_dimension{0};
    /// Input dimension. Zero denotes an unforced model.
    Eigen::Index input_dimension{0};
    /// Output dimension. Zero permits an empty measurement callback.
    Eigen::Index output_dimension{0};
    /// Finite positive sample period in seconds.
    double sample_time{0.0};
    /// Required transition map, returning a finite vector of length state_dimension.
    std::function<Vector(const Vector&, const Vector&)> g;
    /// Measurement map, returning a finite vector of length output_dimension.
    std::function<Vector(const Vector&, const Vector&)> h;
    /// Check dimensions, sample period, and callback presence. Throws std::invalid_argument on failure.
    void validate() const;
};
/** @brief Evaluate the transition of a nonlinear sampled plant.
 *  @param system Discrete nonlinear model.
 *  @param state State at the current sample.
 *  @param input Input applied for the transition.
 *  @return State at the next sample.
 *  @throws std::invalid_argument If the model or any vector is invalid.
 */
Vector step(const NonlinearDiscreteSystem& system, const Vector& state, const Vector& input);
/** @brief Evaluate the measurement of a nonlinear sampled plant.
 *  @param system Discrete nonlinear model.
 *  @param state State at measurement time.
 *  @param input Input present at measurement time.
 *  @return Output vector, possibly empty.
 *  @throws std::invalid_argument If the model or any vector is invalid.
 */
Vector output(const NonlinearDiscreteSystem& system, const Vector& state, const Vector& input);

/// State, input, and optional output used as the origin of a local approximation.
struct OperatingPoint {
    /// Nominal state in plant coordinates.
    Vector state;
    /// Nominal input in plant coordinates.
    Vector input;
    /// Optional output offset. When empty, use the model output at this operating point.
    Vector output;
};

/// Continuous local approximation around an OperatingPoint.
struct Linearization {
    /// Jacobian blocks of the dynamics and output with respect to state and input.
    ContinuousStateSpace model;
    /// Derivative at the nominal state and input. This can be nonzero away from equilibrium.
    Vector state_drift;
    /// Offset added to the output perturbation `C*dx + D*du`.
    Vector output_offset;
};
/** @brief Linearize an autonomous plant using scaled central differences.
 *  @param system Nonlinear model with finite dynamics and measurement callbacks.
 *  @param point Nominal state and input, with an optional output offset.
 *  @param finite_difference_step Positive relative perturbation, scaled by `max(1, abs(q))` per coordinate.
 *  @return Finite local model computed with the actual probe separations, and operating-point
 *          values. At a fixed nominal state,
 *          `d(dx)/dt = state_drift + A*dx + B*du` to first order.
 *  @throws std::invalid_argument If the model, point, probe endpoints, callback values,
 *          or resulting derivatives are invalid.
 */
Linearization linearize(const NonlinearContinuousSystem& system, const OperatingPoint& point,
                        double finite_difference_step = 1e-6);

/// Error and step limits for adaptive integration of an autonomous plant.
struct ODEIntegrationOptions {
    /// Positive absolute term in the state-norm error scale.
    double absolute_tolerance{1e-9};
    /// Nonnegative relative term in the state-norm error scale.
    double relative_tolerance{1e-7};
    /// Initial step magnitude in seconds. Zero selects one hundredth of the interval length.
    double initial_step{0.0};
    /// Positive lower step magnitude in seconds. The final step may be clipped to the endpoint.
    double minimum_step{1e-12};
    /// Upper step magnitude in seconds. Zero removes this cap.
    double maximum_step{0.0};
    /// Maximum number of attempted steps, including rejected trials.
    Eigen::Index maximum_steps{100000};
};
/// State and diagnostics at the end of autonomous integration.
struct ODEIntegrationResult {
    /// Most recently accepted state.
    Vector state;
    /// Integration termination status.
    NumericalStatus status{NumericalStatus::success};
    /// Diagnostic text when the integrator reports a failure.
    std::string message;
    /// Number of accepted time steps.
    Eigen::Index accepted_steps{0};
    /// Number of rejected adaptive trial steps.
    Eigen::Index rejected_steps{0};
    /// Time in seconds corresponding to state.
    double reached_time{0.0};
    /// @return True when the requested endpoint was reached successfully.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/** @brief Advance one classical fourth-order Runge-Kutta step.
 *  @param system Autonomous plant.
 *  @param state Initial state.
 *  @param input Input held throughout the step.
 *  @param time_step Finite signed step in seconds.
 *  @return State after the step.
 *  @throws std::invalid_argument If dimensions, stages, or the result are invalid.
 */
Vector rk4_step(const NonlinearContinuousSystem& system, const Vector& state, const Vector& input,
                double time_step);
/** @brief Integrate with fixed RK4 steps and clip the last step to the endpoint.
 *  @details The fixed grid is counted against the represented interval magnitude
 *  `abs(final_time-initial_time)`, without accumulating rounded clock steps.
 *  A positive trailing represented interval is integrated even when the rounded
 *  elapsed clock would already equal the endpoint. Excess grid counts fail
 *  before invoking the plant callback.
 *  @param system Autonomous plant.
 *  @param initial_state State at initial_time.
 *  @param input Input held over the interval.
 *  @param initial_time Starting time in seconds.
 *  @param final_time Destination time in seconds, possibly earlier than initial_time.
 *  @param step_size Positive nominal step magnitude in seconds.
 *  @return Final accepted state and time, with a failure status when progression fails.
 */
ODEIntegrationResult integrate_rk4(const NonlinearContinuousSystem& system,
                                   const Vector& initial_state, const Vector& input,
                                   double initial_time, double final_time, double step_size);
/** @brief Integrate using the embedded Fehlberg 4(5) Runge-Kutta pair.
 *  @param system Autonomous plant.
 *  @param initial_state State at initial_time.
 *  @param input Input held over the interval.
 *  @param initial_time Starting time in seconds.
 *  @param final_time Destination time in seconds, possibly earlier than initial_time.
 *  @param options State-norm error tolerances and step limits.
 *  @return Last accepted state, time, and integration status.
 *  @throws std::invalid_argument If the model, options, or callback vectors are invalid.
 */
ODEIntegrationResult integrate_adaptive_rk(const NonlinearContinuousSystem& system,
                                           const Vector& initial_state, const Vector& input,
                                           double initial_time, double final_time,
                                           const ODEIntegrationOptions& options = {});

/** @brief Exact zero-order-hold discretization via an augmented matrix exponential.
 *  @param model Continuous linear model. Singular A is supported.
 *  @param sample_time Finite positive hold interval in seconds.
 *  @return Discrete dynamics with the original output and feedthrough matrices.
 */
DiscreteStateSpace discretize_zoh(const ContinuousStateSpace& model, double sample_time);
/** @brief Evaluate `A*state + B*input` for one discrete time step.
 *  @param model Discrete linear model.
 *  @param state State at the current sample.
 *  @param input Input used for the transition.
 *  @return State at the next sample. Nonfinite ordinary rows are retried
 *          using exact signed products of the represented coefficients.
 *  @throws std::invalid_argument If the model or any vector is invalid,
 *          or a final state coordinate remains unrepresentable.
 */
Vector step(const DiscreteStateSpace& model, const Vector& state, const Vector& input);

} // namespace control_library

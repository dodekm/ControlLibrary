/// @file
/// @brief Pole placement and sampled classical, adaptive and sliding mode controllers.
/// @ingroup cl_control

#pragma once

#include <control_library/analysis.hpp>

#include <complex>
#include <limits>
#include <string>

namespace control_library {

/// @brief SISO pole assignment result and numerical diagnostics.
struct PolePlacementResult {
    /// @brief State feedback gain for u = -Kx.
    Matrix K;
    /// @brief Eigenvalues of A - BK when available.
    ComplexVector poles;
    /// @brief Pole assignment status.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// @brief Numerical rank of the controllability matrix.
    Eigen::Index controllability_rank{0};
    /// @brief Estimated condition number of the controllability matrix.
    double controllability_condition{0.0};
    /// @brief Largest distance from a requested pole to its nearest achieved pole.
    double pole_error{0.0};
    /// @brief Diagnostic information accompanying the status.
    std::string message;
    /// @brief Check the pole assignment status.
    /// @return True if a gain and its achieved poles were computed.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Assign state-feedback poles for a controllable SISO system by Ackermann's formula.
///
/// The dense controllability matrix can be poorly conditioned for higher-order systems. Inspect the
/// returned conditioning and pole discrepancy before using the gain.
/// @param A Real square dynamics matrix in the intended time domain.
/// @param B Finite single-column input matrix with the same row count as A.
/// @param desired_poles One finite pole per state in the intended time domain, with complex poles
/// in conjugate pairs.
/// @param relative_rank_tolerance Relative singular-value tolerance. Negative selects the default.
/// @return Feedback gain and achieved poles when the calculation succeeds.
/// @throws std::invalid_argument If the arguments are incompatible.
PolePlacementResult pole_place_siso(const Matrix& A, const Matrix& B,
                                    const ComplexVector& desired_poles,
                                    double relative_rank_tolerance = -1.0);

/// @brief Gains and limits of a parallel sampled PID controller.
struct PidOptions {
    /// @brief Proportional gain on setpoint minus measurement.
    double kp{0.0};
    /// @brief Gain on the integral of the error.
    double ki{0.0};
    /// @brief Derivative gain applied with a minus sign to the filtered measurement derivative.
    double kd{0.0};
    /// @brief Positive sample period in seconds.
    double sample_time{0.0};
    /// @brief Backward Euler low-pass time constant in seconds. Zero selects an unfiltered finite
    /// difference.
    double derivative_filter_time_constant{0.0};
    /// @brief Lower command limit, optionally negative infinity.
    double minimum_output{-std::numeric_limits<double>::infinity()};
    /// @brief Upper command limit, strictly above the lower limit. Positive infinity is allowed.
    double maximum_output{std::numeric_limits<double>::infinity()};
};

/// @brief Stateful parallel PID for a regularly sampled SISO loop.
///
/// Uses trapezoidal integration and a backward Euler derivative filter. If the preceding
/// unclamped command exceeded a limit, reject a trapezoidal increment whose integral-gain
/// contribution moves farther into that limit. An increment toward the interior is accepted.
class SampledPid {
  public:
    /// @brief Construct with zero controller memory.
    /// @param options Finite gains, positive timing and ordered output limits.
    /// @throws std::invalid_argument If any setting violates its domain.
    explicit SampledPid(PidOptions options);
    /// @brief Advance PID memory by one sample and compute the saturated command.
    ///
    /// The first call after construction or reset seeds the previous error and measurement from the
    /// current sample.
    /// @param setpoint Finite requested output value.
    /// @param measurement Finite measured output value in the same units as setpoint.
    /// @return Command clamped to the configured interval.
    /// @throws std::overflow_error If a required error, retained state or limited command is
    /// not representable; failed calls leave controller memory unchanged.
    double step(double setpoint, double measurement);
    /// @brief Clear derivative and saturation memory and set the integral state.
    /// @param integral_state New accumulated error.
    /// @param measurement Stored historical measurement. The next step uses its own measurement to
    /// initialize the derivative.
    void reset(double integral_state = 0.0, double measurement = 0.0);
    /// @brief Access the integral memory.
    /// @return Accumulated error before applying the integral gain.
    double integral_state() const noexcept {
        return integral_;
    }
    /// @brief Access the derivative memory.
    /// @return Current filtered derivative of the measurement.
    double derivative_state() const noexcept {
        return derivative_;
    }

  private:
    PidOptions options_;
    double derivative_decay_{0.0};
    double derivative_input_weight_{1.0};
    double integral_{0.0};
    double previous_error_{0.0};
    double previous_measurement_{0.0};
    double derivative_{0.0};
    bool initialized_{false};
    bool saturated_high_{false};
    bool saturated_low_{false};
};

/// @brief Reference dynamics, adaptation gains and initialization for a scalar MRAC loop.
struct MracOptions {
    /// @brief Strictly negative pole of the continuous first-order reference model.
    double reference_pole{-1.0};
    /// @brief Input coefficient of the reference dynamics.
    double reference_input_gain{1.0};
    /// @brief Known sign of the plant input gain, either +1 or -1.
    double control_direction{1.0};
    /// @brief Nonnegative adaptation rate for the plant-state coefficient.
    double feedback_adaptation_rate{1.0};
    /// @brief Nonnegative adaptation rate for the reference-input coefficient.
    double feedforward_adaptation_rate{1.0};
    /// @brief Positive period between adaptation updates in seconds.
    double sample_time{0.01};
    /// @brief Initial coefficient multiplying the measured plant state.
    double initial_feedback_parameter{0.0};
    /// @brief Initial coefficient multiplying the reference command.
    double initial_feedforward_parameter{0.0};
};
/// @brief Control and diagnostic values evaluated at the start of the sample.
struct MracStepResult {
    /// @brief Input computed with the pre-update parameter estimates.
    double control{0.0};
    /// @brief Measured plant state minus the reference state.
    double tracking_error{0.0};
    /// @brief Reference state before propagation.
    double reference_state{0.0};
    /// @brief State coefficient used to compute this input.
    double feedback_parameter{0.0};
    /// @brief Reference coefficient used to compute this input.
    double feedforward_parameter{0.0};
};

/// @brief Direct model reference adaptive control for xdot = a*x + b*u.
///
/// Assumes full state measurement, unknown constant plant coefficients with known sign(b), and a
/// matched first-order reference. The reference model is propagated exactly for a held reference
/// command. Parameter adaptation uses forward Euler. The tracking argument applies to the matched,
/// continuous-time model. Sampling and saturation require separate analysis.
class FirstOrderMrac {
  public:
    /// @brief Initialize the reference model at zero and set the adaptive parameters.
    /// @param options Reference model and adaptation settings.
    /// @throws std::invalid_argument If timing or adaptation settings are invalid.
    explicit FirstOrderMrac(MracOptions options);
    /// @brief Compute u = theta_x*x + theta_r*r and advance internal states by one sample.
    /// @param plant_state Measured scalar state x.
    /// @param reference_input Reference command r held for this interval.
    /// @return Command, tracking error and parameter values before the update.
    MracStepResult step(double plant_state, double reference_input);
    /// @brief Assign the reference state and both current adaptive parameters.
    /// @param reference_state Reference state to use at the next sample.
    /// @param feedback_parameter Coefficient of the measured plant state.
    /// @param feedforward_parameter Coefficient of the reference input.
    void reset(double reference_state = 0.0, double feedback_parameter = 0.0,
               double feedforward_parameter = 0.0);
    /// @brief Access the reference model state.
    /// @return Reference state to be used in the next update.
    double reference_state() const noexcept {
        return reference_state_;
    }
    /// @brief Access the current feedback parameter.
    /// @return Coefficient multiplying the measured plant state.
    double feedback_parameter() const noexcept {
        return feedback_parameter_;
    }
    /// @brief Access the current feedforward parameter.
    /// @return Coefficient multiplying the reference command.
    double feedforward_parameter() const noexcept {
        return feedforward_parameter_;
    }

  private:
    MracOptions options_;
    double reference_decay_{0.0};
    double reference_input_weight_{0.0};
    int reference_input_exponent_{0}; // Zero when the cached weight needs no rescaling.
    double reference_state_{0.0};
    double feedback_parameter_{0.0};
    double feedforward_parameter_{0.0};
};

/// @brief Parameters of a first-order sliding surface and switching law.
struct SlidingModeOptions {
    /// @brief Positive coefficient of position error in the sliding surface.
    double surface_rate{1.0};
    /// @brief Positive switching amplitude in acceleration units.
    double reaching_gain{1.0};
    /// @brief Layer width in surface units. Zero selects hard switching.
    double boundary_layer{0.0};
};
/// @brief Computed acceleration command and sliding variable.
struct SlidingModeResult {
    /// @brief Requested acceleration including the switching term.
    double control{0.0};
    /// @brief Velocity error plus surface_rate times the position error.
    double surface{0.0};
};

/// @brief Compute one sliding-mode action for xddot = u + d.
///
/// The controller uses the reference acceleration as feedforward and sign(s) or
/// sat(s/boundary_layer) as the switching function. The reaching argument outside the layer assumes
/// the magnitude of the matched disturbance d is below reaching_gain.
/// @param options Positive surface and reaching rates and a nonnegative layer width.
/// @param position Measured position.
/// @param velocity Measured velocity.
/// @param reference_position Desired position.
/// @param reference_velocity Desired velocity.
/// @param reference_acceleration Desired acceleration.
/// @return Command and value of the sliding surface.
/// @throws std::invalid_argument On nonfinite inputs or settings outside their domains.
SlidingModeResult first_order_sliding_mode(const SlidingModeOptions& options, double position,
                                           double velocity, double reference_position,
                                           double reference_velocity,
                                           double reference_acceleration);

}

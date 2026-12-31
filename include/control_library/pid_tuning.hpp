/// @file
/// @brief Model-based IMC/direct-synthesis and SIMC tuning for a stable time-delay plant.
/// @ingroup cl_control
#pragma once

#include <control_library/types.hpp>
#include <limits>
#include <string>

namespace control_library {

/// @brief Stable real-pole first/second-order plus time-delay process model.
/// G(s) = process_gain*exp(-dead_time*s)/((1+dominant_time_constant*s)*(1+secondary_time_constant*s)).
/// Times are in seconds (or a consistently chosen time unit); gain is output/input.
struct PidTimeDelayModel {
    double process_gain{0.0};             ///< Finite nonzero gain, either sign.
    double dominant_time_constant{0.0};  ///< Finite strictly positive dominant lag.
    double secondary_time_constant{0.0}; ///< Finite nonnegative lag <= dominant; zero means FOPDT.
    double dead_time{0.0};                ///< Finite nonnegative delay.
};

/// @brief Choose the integral-time rule in the Skogestad (2003) derivation.
enum class PidTimeDelayRule {
    imc_direct_synthesis, ///< Cancel the dominant lag using its time constant as Ti (Eq. 19).
    simc                  ///< Limit Ti to 4*(desired_response_time+dead_time) (Eqs. 23-25).
};

/// @brief Continuous unfiltered series settings and corresponding parallel feedback gains.
/// @details Series: Kc*(1+1/(Ti*s))*(1+Td*s). Parallel: kp+ki/s+kd*s.
/// Negative plant gain produces negative controller gains for the convention e=r-y.
/// Only populated on success. No sample period, filter, output limits, setpoint weights,
/// plant-identification, robustness certificate or automatic commissioning is implied.
struct PidTimeDelayTuningResult {
    double controller_gain{std::numeric_limits<double>::quiet_NaN()}; ///< Kc, input/output.
    double integral_time{std::numeric_limits<double>::quiet_NaN()};   ///< Ti, time.
    double derivative_time{std::numeric_limits<double>::quiet_NaN()}; ///< Td, time; zero for FOPDT.
    double kp{std::numeric_limits<double>::quiet_NaN()}; ///< Parallel input/output gain.
    double ki{std::numeric_limits<double>::quiet_NaN()}; ///< Parallel input/(output*time) gain.
    double kd{std::numeric_limits<double>::quiet_NaN()}; ///< Parallel input*time/output gain.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical completion status of the tuning calculation.
    std::string message; ///< Diagnostic explanation of status.
    /// @return True only when the required finite series and parallel feedback forms were computed.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/// @brief Calculate model-based PI/PID settings for the given stable real-pole time-delay model.
/// @param model Process gain and ordered nonnegative lags/delay.
/// @param desired_response_time Finite strictly positive requested time constant (same time unit).
///        Choosing it near the nonzero dead time is a common starting point, not a guarantee.
/// @param rule Original SIMC or its direct-synthesis/IMC integral-time variant.
/// @return Both finite series and parallel feedback forms, or numerical failure (no partial gains)
///         when a computed required nonzero gain is outside the representable numerical range.
/// @throws std::invalid_argument If the model or settings violate the domain.
/// @note Intended for ordinary binary64 arithmetic. This is a reduced-model tuning rule with
///       a first-order delay approximation, not an arbitrary plant or closed-loop stability test.
///       It does not impose a robust tuning time for an exact zero-delay or other plant.
PidTimeDelayTuningResult tune_pid_time_delay(
    const PidTimeDelayModel& model, double desired_response_time,
    PidTimeDelayRule rule = PidTimeDelayRule::simc);

} // namespace control_library

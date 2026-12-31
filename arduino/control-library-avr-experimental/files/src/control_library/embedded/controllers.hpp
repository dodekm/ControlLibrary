/// @file
/// @brief Portable sampled P/PI/PD/PID and hysteretic relay controllers.
/// @ingroup cl_control
#pragma once

#include <control_library/embedded/core.hpp>

namespace control_library {
namespace embedded {

/// @brief The direction of a preceding successful command's strict clipping.
enum class Saturation : int8_t {
    low = -1, ///< Strict lower-limit clipping.
    none = 0, ///< Command not strictly clipped.
    high = 1 ///< Strict upper-limit clipping.
};

/// @brief Parallel PID settings on a target's native float or double.
/// @details Setting ki or kd to zero disables that state update. Output limits
/// must be finite and ordered. Use a meaningful actuator interval in examples;
/// default finite machine bounds are not a physical safety limit.
/// @tparam Real Native float or double scalar.
template <class Real = float> struct PidOptions {
    Real kp, ///< Proportional gain.
         ki, ///< Integral gain.
         kd; ///< Measurement derivative gain.
    Real sample_time; ///< Finite positive nominal sample period in seconds.
    Real derivative_filter_time_constant; ///< Finite nonnegative backward-Euler filter time constant.
    Real minimum_output, ///< Finite lower command limit.
         maximum_output; ///< Finite upper command limit, strictly above lower.
    /// @brief Initialize zero gains and unset timing with native finite bounds.
    PidOptions() noexcept
        : kp(Real(0)), ki(Real(0)), kd(Real(0)), sample_time(Real(0)),
          derivative_filter_time_constant(Real(0)),
          minimum_output(-detail::ScalarLimits<Real>::largest_finite()),
          maximum_output(detail::ScalarLimits<Real>::largest_finite()) {}
};

/// @brief Fixed-memory parallel sampled P/PI/PD/PID (no heap or exceptions).
/// @details Use one successful step per caller-managed fixed sampling interval.
/// e=r-y; candidate I=Iold+Ts*(e+eold)/2; filtered measurement derivative
/// d=tau/(tau+Ts)*dold+(y-yold)/(tau+Ts); u=kp*e+ki*I-kd*d.
/// First successful step seeds eold=e and yold=y, so its I increment is Ts*e
/// and d=0. As in desktop SampledPid, strict clipping on the preceding sample
/// rejects a new integral increment whose ki contribution moves farther into
/// that same limit; increments toward the interior are allowed. Equality is
/// not clipping. Zero ki/kd bypasses the unused state update for P/PI/PD.
/// Finite values that cannot be handled by native arithmetic return an explicit
/// failure, without publishing any output or state. This portable path does
/// not import the desktop binary64 wide-range exact accumulator. It is not a
/// timing, stability, actuator-safety or physical-plant certification.
/// @tparam Real Native float or double scalar.
template <class Real = float> class SampledPid {
  public:
    /// @brief Initialize an unconfigured controller with zero memory.
    SampledPid() noexcept
        : options_(), half_period_(Real(0)), derivative_decay_(Real(0)),
          derivative_slope_(Real(0)), integral_(Real(0)), previous_error_(Real(0)),
          previous_measurement_(Real(0)), derivative_(Real(0)), flags_(0) {}

    /// @brief Validate and install fixed settings, then clear memory.
    /// A failed configuration preserves the previously configured controller.
    /// @param options Fixed gains, timing, filter and output limits.
    /// @return Success, invalid configuration, or numerical range failure.
    Status configure(const PidOptions<Real>& options) noexcept {
        if (!detail::finite(options.kp) || !detail::finite(options.ki) ||
            !detail::finite(options.kd) || !detail::finite(options.sample_time) ||
            !detail::finite(options.derivative_filter_time_constant) ||
            !detail::finite(options.minimum_output) || !detail::finite(options.maximum_output) ||
            !(options.sample_time > Real(0)) || options.derivative_filter_time_constant < Real(0) ||
            !(options.minimum_output < options.maximum_output)) return Status::invalid_configuration;
        Real half_period = Real(0), decay = Real(0), slope = Real(0), sample_weight = Real(0);
        if (options.ki != Real(0)) {
            half_period = Real(0.5) * options.sample_time;
            if (!(half_period > Real(0))) return Status::numerical_failure;
        }
        if (options.kd != Real(0) &&
            !detail::positive_pair_weights(options.derivative_filter_time_constant,
                                           options.sample_time, decay, sample_weight, &slope))
            return Status::numerical_failure;
        options_ = options;
        half_period_ = half_period;
        derivative_decay_ = decay;
        derivative_slope_ = slope;
        integral_ = previous_error_ = previous_measurement_ = derivative_ = Real(0);
        flags_ = configured_bit;
        return Status::ok;
    }

    /// @brief Clear derivative and clipping memory and set the raw integral.
    /// The next successful step seeds its own previous measurement and error.
    /// @param integral_state New accumulated error before integral gain.
    /// @param measurement Historical measurement; the next sample seeds fresh history.
    /// @return Success, not configured, or invalid input.
    Status reset(Real integral_state = Real(0), Real measurement = Real(0)) noexcept {
        if (!configured()) return Status::not_configured;
        if (!detail::finite(integral_state) || !detail::finite(measurement)) return Status::invalid_input;
        integral_ = integral_state;
        previous_measurement_ = measurement;
        previous_error_ = derivative_ = Real(0);
        flags_ = configured_bit;
        return Status::ok;
    }

    /// @brief Compute one new finite clipped command and then commit state.
    /// On any failure, output and every retained state remain unchanged.
    /// The caller decides how to handle failures; no actuator is accessed here.
    /// @param setpoint Finite requested scalar value.
    /// @param measurement Finite measured scalar value in the same units.
    /// @param output Finite command written only on success.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status step(Real setpoint, Real measurement, Real& output) noexcept {
        if (!configured()) return Status::not_configured;
        if (!detail::finite(setpoint) || !detail::finite(measurement)) return Status::invalid_input;
        const Real error = setpoint - measurement;
        if (!detail::finite(error)) return Status::numerical_failure;
        const bool initialized = (flags_ & initialized_bit) != 0;
        const Real previous_error = initialized ? previous_error_ : error;
        const Real previous_measurement = initialized ? previous_measurement_ : measurement;

        Real next_integral = integral_, next_derivative = Real(0);
        bool blocked = false;
        if (options_.ki != Real(0)) {
            const int direction = (options_.ki < Real(0) ? -1 : 1) * detail::sum_sign(error, previous_error);
            blocked = ((flags_ & high_bit) != 0 && direction > 0) ||
                      ((flags_ & low_bit) != 0 && direction < 0);
            if (!blocked) {
                Real increment;
                if (!detail::scaled_sum(half_period_, error, previous_error, increment) ||
                    !detail::checked_sum(integral_, increment, next_integral))
                    return Status::numerical_failure;
            }
        }
        if (options_.kd != Real(0)) {
            Real derivative_input, decayed;
            if (!detail::scaled_difference(derivative_slope_, measurement, previous_measurement, derivative_input) ||
                !detail::checked_product(derivative_decay_, derivative_, decayed) ||
                !detail::checked_sum(decayed, derivative_input, next_derivative))
                return Status::numerical_failure;
        }

        Real p, i, d, pi, raw;
        if (!detail::checked_product(options_.kp, error, p) ||
            !detail::checked_product(options_.ki, next_integral, i) ||
            !detail::checked_product(options_.kd, next_derivative, d) ||
            !detail::checked_sum(p, i, pi) || !detail::checked_sum(pi, -d, raw))
            return Status::numerical_failure;
        const Real limited = detail::command_limit(raw, options_.minimum_output, options_.maximum_output);
        uint8_t new_flags = configured_bit | initialized_bit;
        if (raw > options_.maximum_output) new_flags |= high_bit;
        if (raw < options_.minimum_output) new_flags |= low_bit;
        if (blocked) new_flags |= blocked_bit;

        integral_ = next_integral;
        derivative_ = next_derivative;
        previous_measurement_ = measurement;
        previous_error_ = error;
        flags_ = new_flags;
        output = limited;
        return Status::ok;
    }

    /// @return True when valid settings have been installed.
    bool configured() const noexcept { return (flags_ & configured_bit) != 0; }
    /// @return True after the first successful step since configure or reset.
    bool initialized() const noexcept { return (flags_ & initialized_bit) != 0; }
    /// @return Retained integral before applying integral gain.
    Real integral_state() const noexcept { return integral_; }
    /// @return Retained filtered measurement derivative.
    Real derivative_state() const noexcept { return derivative_; }
    /// @return True if the previous successful integral update was blocked.
    bool integration_blocked() const noexcept { return (flags_ & blocked_bit) != 0; }
    /// @return Strict clipping direction of the last successful command.
    Saturation saturation() const noexcept {
        return (flags_ & high_bit) != 0 ? Saturation::high :
               ((flags_ & low_bit) != 0 ? Saturation::low : Saturation::none);
    }
    /// @return Read-only reference to the current fixed settings.
    const PidOptions<Real>& options() const noexcept { return options_; }

  private:
    enum : uint8_t { configured_bit=1, initialized_bit=2, high_bit=4, low_bit=8, blocked_bit=16 };
    PidOptions<Real> options_;
    Real half_period_, derivative_decay_, derivative_slope_;
    Real integral_, previous_error_, previous_measurement_, derivative_;
    uint8_t flags_;
};

/// @brief Convenient explicit binary32 controller and options names.
typedef SampledPid<float> Pid;
/// @brief Convenient explicit binary32 PID options.
typedef PidOptions<float> PidSettings;

/// @brief Which side of a setpoint calls for the high output.
enum class RelayDirection : uint8_t {
    high_when_below, ///< High when the measurement is below the lower deadband edge.
    high_when_above ///< High when the measurement is above the upper deadband edge.
};

/// @brief Fixed scalar hysteresis settings.
/// @tparam Real Native float or double scalar.
template <class Real = float> struct HysteresisOptions {
    Real half_width; ///< Finite nonnegative half-width in error units.
    Real low_output, ///< Finite low command level.
         high_output; ///< Finite high command level, strictly above low.
    RelayDirection direction; ///< Select which side calls for high.
    bool initial_high; ///< Logical state after a successful configuration.
    /// @brief Initialize zero half-width, outputs 0/1 and low heating state.
    HysteresisOptions() noexcept
        : half_width(Real(0)), low_output(Real(0)), high_output(Real(1)),
          direction(RelayDirection::high_when_below), initial_high(false) {}
};

/// @brief Fixed-memory two-level rule with a symmetric error deadband.
/// @details For high_when_below (e=r-y), e>half_width selects high, e<-half_width
/// selects low. The reversed direction swaps those decisions. Equality and
/// interior values hold the preceding state; zero width is valid. Native
/// represented subtraction is used, not a physical fault/safety detector.
/// @tparam Real Native float or double scalar.
template <class Real = float> class HysteresisRelay {
  public:
    /// @brief Initialize an unconfigured relay in the low state.
    HysteresisRelay() noexcept : options_(), configured_(false), high_(false) {}
    /// @brief Validate and install options transactionally.
    /// @param options Fixed deadband, levels and direction.
    /// @return Success or invalid configuration.
    Status configure(const HysteresisOptions<Real>& options) noexcept {
        if (!detail::finite(options.half_width) || options.half_width < Real(0) ||
            !detail::finite(options.low_output) || !detail::finite(options.high_output) ||
            !(options.low_output < options.high_output) ||
            (options.direction != RelayDirection::high_when_below &&
             options.direction != RelayDirection::high_when_above)) return Status::invalid_configuration;
        options_ = options;
        high_ = options.initial_high;
        configured_ = true;
        return Status::ok;
    }
    /// @brief Set the logical state without performing any external action.
    /// @param high Requested logical high state.
    /// @return Success or not configured.
    Status reset(bool high = false) noexcept {
        if (!configured_) return Status::not_configured;
        high_ = high;
        return Status::ok;
    }
    /// @brief Evaluate a scalar deadband and update logical state.
    /// @param setpoint Finite requested value.
    /// @param measurement Finite measured value.
    /// @param output Logical command level written only on success.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status step(Real setpoint, Real measurement, Real& output) noexcept {
        if (!configured_) return Status::not_configured;
        if (!detail::finite(setpoint) || !detail::finite(measurement)) return Status::invalid_input;
        const Real error = setpoint - measurement;
        if (!detail::finite(error)) return Status::numerical_failure;
        const Real directed_error = options_.direction == RelayDirection::high_when_below ? error : -error;
        bool next = high_;
        if (directed_error > options_.half_width) next = true;
        else if (directed_error < -options_.half_width) next = false;
        const Real value = next ? options_.high_output : options_.low_output;
        high_ = next;
        output = value;
        return Status::ok;
    }
    /// @return True when valid settings have been installed.
    bool configured() const noexcept { return configured_; }
    /// @return The current logical high state.
    bool high() const noexcept { return high_; }
    /// @return Read-only reference to current fixed settings.
    const HysteresisOptions<Real>& options() const noexcept { return options_; }

  private:
    HysteresisOptions<Real> options_;
    bool configured_, high_;
};

/// @brief Convenient explicit binary32 hysteresis relay.
typedef HysteresisRelay<float> Relay;
/// @brief Convenient explicit binary32 hysteresis options.
typedef HysteresisOptions<float> RelaySettings;

} // namespace embedded
} // namespace control_library
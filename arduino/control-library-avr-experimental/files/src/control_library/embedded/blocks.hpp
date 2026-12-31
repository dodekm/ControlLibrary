/// @file
/// @brief Small allocation-free scalar control blocks.
#pragma once
#include <control_library/embedded/core.hpp>
namespace control_library { namespace embedded {

/// @brief Clamp a finite scalar to strictly ordered finite bounds, transactionally.
/// @tparam Real Native float or double scalar.
/// @param input Finite scalar input.
/// @param lo Finite lower bound.
/// @param hi Finite upper bound, strictly greater than lo.
/// @param output Clipped value written only on success.
/// @return Success, invalid configuration, or invalid input.
template <class Real>
inline Status clamp_value(Real input, Real lo, Real hi, Real& output) noexcept {
    if (!detail::finite(lo) || !detail::finite(hi) || !(lo < hi)) return Status::invalid_configuration;
    if (!detail::finite(input)) return Status::invalid_input;
    output = detail::command_limit(input,lo,hi);
    return Status::ok;
}
/// @brief Continuous symmetric dead-zone: zero inside, subtract width outside.
/// Nonnegative width is in the input's units. No physical deadband inference.
/// @tparam Real Native float or double scalar.
/// @param input Finite scalar input.
/// @param half_width Finite nonnegative half-width.
/// @param output Dead-zone value written only on success.
/// @return Success, invalid configuration, or invalid input.
template <class Real>
inline Status dead_zone(Real input, Real half_width, Real& output) noexcept {
    if (!detail::finite(half_width) || half_width < Real(0)) return Status::invalid_configuration;
    if (!detail::finite(input)) return Status::invalid_input;
    output = input > half_width ? input-half_width :
             (input < -half_width ? input+half_width : Real(0));
    return Status::ok;
}

/// @brief Fixed-period scalar rate limiter with separate nonnegative rise/fall rates.
/// Rates in units per second; a zero rate holds that direction. Configuring a
/// nonzero rate whose represented per-sample increment is zero/nonfinite fails.
/// This is native-precision interpolation, not a physical rate/safety certificate.
/// @tparam Real Native float or double scalar.
template <class Real = float> class SlewRateLimiter {
  public:
    /// @brief Initialize an unconfigured limiter.
    SlewRateLimiter() noexcept : value_(Real(0)), rise_step_(Real(0)), fall_step_(Real(0)), configured_(false) {}
    /// @brief Set fixed rates, period and initial state transactionally.
    /// @param sample_time Finite positive nominal sample period in seconds.
    /// @param rising_rate Finite nonnegative upward units per second.
    /// @param falling_rate Finite nonnegative downward units per second.
    /// @param initial Finite initial scalar output.
    /// @return Success, invalid configuration/input, or numerical failure.
    Status configure(Real sample_time, Real rising_rate, Real falling_rate, Real initial) noexcept {
        if (!detail::finite(sample_time) || !(sample_time > Real(0)) || !detail::finite(rising_rate) ||
            !detail::finite(falling_rate) || rising_rate < Real(0) || falling_rate < Real(0)) return Status::invalid_configuration;
        if (!detail::finite(initial)) return Status::invalid_input;
        Real rise, fall;
        if (!detail::checked_product(sample_time,rising_rate,rise) ||
            !detail::checked_product(sample_time,falling_rate,fall) ||
            (rising_rate > Real(0) && rise == Real(0)) || (falling_rate > Real(0) && fall == Real(0)))
            return Status::numerical_failure;
        value_=initial;rise_step_=rise;fall_step_=fall;configured_=true;
        return Status::ok;
    }
    /// @brief Replace the current output without changing fixed rates.
    /// @param value Finite new scalar state.
    /// @return Success, not configured, or invalid input.
    Status reset(Real value) noexcept {
        if (!configured_) return Status::not_configured;
        if (!detail::finite(value)) return Status::invalid_input;
        value_=value;return Status::ok;
    }
    /// @brief Advance toward the target by a bounded native scalar step.
    /// @param target Finite requested scalar value.
    /// @param output New value written only on success.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status step(Real target, Real& output) noexcept {
        if (!configured_) return Status::not_configured;
        if (!detail::finite(target)) return Status::invalid_input;
        Real next=value_;
        if (target > value_) {
            const Real difference=target-value_;
            if (detail::finite(difference) && difference<=rise_step_) next=target;
            else if (!detail::checked_sum(value_,rise_step_,next)) return Status::numerical_failure;
            // Rounded movement cannot deliberately overshoot an attainable target.
            if (next>target)next=target;
        } else if (target < value_) {
            const Real difference=value_-target;
            if (detail::finite(difference) && difference<=fall_step_) next=target;
            else if (!detail::checked_sum(value_,-fall_step_,next)) return Status::numerical_failure;
            if (next<target)next=target;
        }
        value_=next;output=next;return Status::ok;
    }
    /// @return True when valid settings have been installed.
    bool configured() const noexcept { return configured_; }
    /// @return Current retained scalar output.
    Real value() const noexcept { return value_; }
    /// @return Cached represented upward interval increment.
    Real rise_step() const noexcept { return rise_step_; }
    /// @return Cached represented downward interval increment magnitude.
    Real fall_step() const noexcept { return fall_step_; }
  private:
    Real value_,rise_step_,fall_step_;
    bool configured_;
};

} } // namespace control_library::embedded (C++11 namespace syntax above)
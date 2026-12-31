/// @file
/// @brief Allocation-free low-pass and fixed trailing-window mean filters.
#pragma once
#include <control_library/embedded/core.hpp>
namespace control_library { namespace embedded {

/// @brief First-order backward-Euler low-pass for a caller-managed sample period.
/// y[k]=tau/(tau+Ts)*y[k-1]+Ts/(tau+Ts)*input. Zero tau is exact identity.
/// Explicit initial value; native precision with an overflow-safe convex blend.
/// A positive weight rounded to zero is a configuration range failure.
/// Anchor the increment at the operand carrying the greater represented weight,
/// so a small nonzero decay is retained even when the input weight rounds to one.
/// @tparam Real Native float or double scalar.
template <class Real = float> class FirstOrderLowPass {
  public:
    /// @brief Initialize an unconfigured scalar filter.
    FirstOrderLowPass() noexcept : state_(Real(0)), decay_(Real(0)), input_weight_(Real(0)), configured_(false) {}
    /// @brief Validate and install fixed period, filter constant and initial value.
    /// @param sample_time Finite positive nominal sample interval.
    /// @param time_constant Finite nonnegative low-pass time constant.
    /// @param initial Finite initial filter value.
    /// @return Success, invalid configuration/input, or numerical failure.
    Status configure(Real sample_time, Real time_constant, Real initial) noexcept {
        if (!detail::finite(sample_time) || !(sample_time>Real(0)) ||
            !detail::finite(time_constant) || time_constant<Real(0)) return Status::invalid_configuration;
        if (!detail::finite(initial)) return Status::invalid_input;
        Real decay,weight;
        if (!detail::positive_pair_weights(time_constant,sample_time,decay,weight) || !(weight>Real(0)) ||
            (time_constant>Real(0) && !(decay>Real(0))))
            return Status::numerical_failure;
        state_=initial;decay_=decay;input_weight_=weight;configured_=true;return Status::ok;
    }
    /// @brief Replace the current state without changing the fixed weights.
    /// @param state Finite new filter value.
    /// @return Success, not configured, or invalid input.
    Status reset(Real state) noexcept {
        if (!configured_) return Status::not_configured;
        if (!detail::finite(state)) return Status::invalid_input;
        state_=state;return Status::ok;
    }
    /// @brief Advance one sample and publish a finite convex blend.
    /// @param input Finite new scalar input.
    /// @param output Filter value written only on success.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status step(Real input, Real& output) noexcept {
        if (!configured_) return Status::not_configured;
        if (!detail::finite(input)) return Status::invalid_input;
        Real next=state_;
        if (decay_==Real(0)) next=input;
        else if (input!=state_) {
            Real increment;
            const bool input_anchor=input_weight_>decay_;
            const Real anchor=input_anchor?input:state_,other=input_anchor?state_:input;
            const Real weight=input_anchor?decay_:input_weight_;
            const Real difference=other-anchor;
            bool good=detail::finite(difference) && detail::checked_product(weight,difference,increment) &&
                      detail::checked_sum(anchor,increment,next);
            if (!good) {
                Real left,right;
                good=detail::checked_product(decay_,state_,left) && detail::checked_product(input_weight_,input,right) &&
                     detail::checked_sum(left,right,next);
            }
            if (!good) return Status::numerical_failure;
            // A convex blend must remain in the interval of the two operands.
            // Correct only an arithmetic excursion outside that simple hull.
            const Real lo=state_<input?state_:input,hi=state_>input?state_:input;
            next=detail::command_limit(next,lo,hi);
        }
        state_=next;output=next;return Status::ok;
    }
    /// @return True when valid settings have been installed.
    bool configured() const noexcept {return configured_;}
    /// @return Current retained filter value.
    Real state() const noexcept {return state_;}
    /// @return Cached represented weight of the new input.
    Real input_weight() const noexcept {return input_weight_;}
  private:
    Real state_,decay_,input_weight_;
    bool configured_;
};

/// @brief Complete fixed trailing raw-window mean with explicit constant prehistory.
/// @details Uses Window native scalars of retained storage, no heap and no
/// artificial architecture-dependent cap. The next mean is recomputed from
/// the prospective raw ring in normalized units with compensation, avoiding
/// rolling-sum drift/overflow; O(Window) work and no per-call growing storage.
/// Window is a compile-time user choice; actual target RAM/stack/time must fit.
/// Native accumulation is not a correctly-rounded arbitrary-range sum.
/// @tparam Real Native float or double scalar.
/// @tparam Window Positive complete raw trailing window length, compile-time chosen.
template <class Real, size_t Window> class FixedMovingAverage {
    static_assert(Window>0,"Moving-average window must be nonempty");
  public:
    /// @brief Initialize an unconfigured fixed buffer.
    FixedMovingAverage() noexcept : history_(), next_(0), state_(Real(0)), configured_(false) {}
    /// @brief Initialize every raw history entry to one finite scalar.
    /// @param prehistory Explicit constant raw prehistory.
    /// @return Success, invalid input, or numerical failure.
    Status configure(Real prehistory) noexcept {
        if (!detail::finite(prehistory)) return Status::invalid_input;
        // A representable positive count is required, not a hard window cap.
        const Real count=static_cast<Real>(Window);
        if (!detail::finite(count) || !(count>Real(0))) return Status::numerical_failure;
        for (size_t j=0;j<Window;++j)history_[j]=prehistory;
        next_=0;state_=prehistory;configured_=true;return Status::ok;
    }
    /// @brief Reset the fixed raw buffer and write cursor.
    /// @param prehistory Finite replacement constant raw prehistory.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status reset(Real prehistory) noexcept {
        if (!configured_) return Status::not_configured;
        return configure(prehistory);
    }
    /// @brief Replace the oldest raw sample and publish its new window mean.
    /// @param input New finite raw observation.
    /// @param output Mean written only on success.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status step(Real input, Real& output) noexcept {
        if (!configured_) return Status::not_configured;
        if (!detail::finite(input)) return Status::invalid_input;
        Real lo=input,hi=input,peak=detail::magnitude(input);
        for (size_t j=0;j<Window;++j) {
            if (j==next_)continue;
            const Real x=history_[j],mag=detail::magnitude(x);
            if (x<lo)lo=x;
            if (x>hi)hi=x;
            if (mag>peak)peak=mag;
        }
        Real value=input;
        if (lo!=hi) {
            Real sum=Real(0),correction=Real(0);
            for (size_t j=0;j<Window;++j) {
                const Real x=(j==next_?input:history_[j])/peak;
                const Real next=sum+x;
                const Real tail=detail::magnitude(sum)>=detail::magnitude(x)?(sum-next)+x:(x-next)+sum;
                if (!detail::finite(next) || !detail::checked_sum(correction,tail,correction))
                    return Status::numerical_failure;
                sum=next;
            }
            Real total;
            if (!detail::checked_sum(sum,correction,total)) return Status::numerical_failure;
            const Real normalized=detail::command_limit(total/static_cast<Real>(Window),Real(-1),Real(1));
            if (!detail::checked_product(peak,normalized,value)) return Status::numerical_failure;
            value=detail::command_limit(value,lo,hi);
        }
        history_[next_]=input;
        if (++next_==Window)next_=0;
        state_=value;output=value;return Status::ok;
    }
    /// @return True when finite prehistory has been installed.
    bool configured() const noexcept {return configured_;}
    /// @return Current retained mean.
    Real state() const noexcept {return state_;}
    /// @return Compile-time raw window length.
    static size_t window_samples() noexcept {return Window;}
  private:
    Real history_[Window];
    size_t next_;
    Real state_;
    bool configured_;
};

} } // namespace control_library::embedded
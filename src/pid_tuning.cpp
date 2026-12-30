#include <control_library/pid_tuning.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {

// A nonnegative number represented by a normalized binary64 fraction and
// separate exponent. In this calculation all sums are same-sign and the
// number of factors is fixed, so normalization avoids range loss without
// requiring a physical representation of a large sum or product.
struct Positive {
    double fraction{};
    int exponent{};
};

Positive normalized(double fraction, int exponent) {
    if (fraction == 0.0) return {};
    int shift = 0;
    const double m = std::frexp(fraction, &shift);
    return {m, exponent + shift};
}
Positive split(double value) { return normalized(value, 0); }
Positive sum(Positive a, Positive b) {
    if (a.fraction == 0.0) return b;
    if (b.fraction == 0.0) return a;
    if (a.exponent < b.exponent) return sum(b, a);
    return normalized(a.fraction + std::scalbn(b.fraction, b.exponent-a.exponent), a.exponent);
}
Positive multiply(Positive a, Positive b) {
    if (a.fraction == 0.0 || b.fraction == 0.0) return {};
    return normalized(a.fraction*b.fraction,a.exponent+b.exponent);
}
Positive divide(Positive a, Positive b) {
    if (a.fraction == 0.0) return {};
    return normalized(a.fraction/b.fraction,a.exponent-b.exponent);
}
bool less(Positive a,Positive b) {
    if (a.fraction == 0.0 || b.fraction == 0.0) return a.fraction < b.fraction;
    return a.exponent == b.exponent ? a.fraction < b.fraction : a.exponent < b.exponent;
}

// A required mathematical positive gain must not disappear as zero. Check
// the normalized exponent before attempting conversion, then accept normal
// or nonzero subnormal binary64. No claim of correctly rounded analytic
// gains at the last representable bit is made.
bool materialize(Positive value,double& out) {
    if (value.fraction == 0.0) {out=0.0;return true;}
    constexpr int high=std::numeric_limits<double>::max_exponent;
    constexpr int low=std::numeric_limits<double>::min_exponent-std::numeric_limits<double>::digits;
    if (value.exponent > high || value.exponent < low) return false;
    out=std::scalbn(value.fraction,value.exponent);
    return out>0.0 && std::isfinite(out);
}

bool positive_finite(double x) {return x>0.0 && std::isfinite(x);}
bool nonnegative_finite(double x) {return x>=0.0 && std::isfinite(x);}

} // namespace

PidTimeDelayTuningResult tune_pid_time_delay(const PidTimeDelayModel& model,
                                             double desired_response_time,
                                             PidTimeDelayRule rule) {
    if (!std::isfinite(model.process_gain) || model.process_gain==0.0 ||
        !positive_finite(model.dominant_time_constant) ||
        !nonnegative_finite(model.secondary_time_constant) ||
        model.secondary_time_constant>model.dominant_time_constant ||
        !nonnegative_finite(model.dead_time) || !positive_finite(desired_response_time) ||
        (rule!=PidTimeDelayRule::imc_direct_synthesis && rule!=PidTimeDelayRule::simc))
        throw std::invalid_argument("Invalid FOPDT/SOPDT PID tuning model or response time");

    const Positive lag=split(model.dominant_time_constant), secondary=split(model.secondary_time_constant);
    const Positive q=sum(split(desired_response_time),split(model.dead_time));
    const Positive denominator=multiply(split(std::abs(model.process_gain)),q);
    const Positive kc=divide(lag,denominator);
    const Positive four_q{q.fraction,q.exponent+2};
    const bool shortened=rule==PidTimeDelayRule::simc && less(four_q,lag);
    const Positive ti=shortened?four_q:lag;
    // Algebraically cancel tau1 when Ti=tau1, rather than rounding Kc first.
    const Positive ki=shortened?divide(kc,ti):divide(split(1.0),denominator);
    const Positive kd=multiply(kc,secondary);
    const Positive kp=shortened?sum(kc,multiply(ki,secondary)):
                                    divide(sum(lag,secondary),denominator);

    PidTimeDelayTuningResult result;
    double kc_magnitude=0.,ti_value=0.,kp_magnitude=0.,ki_magnitude=0.,kd_magnitude=0.;
    if (!materialize(kc,kc_magnitude) || !materialize(ti,ti_value) ||
        !materialize(kp,kp_magnitude) || !materialize(ki,ki_magnitude) ||
        !materialize(kd,kd_magnitude)) {
        result.message="PID tuning gain or integral time exceeds finite nonzero range";
        return result;
    }
    result.controller_gain=std::copysign(kc_magnitude,model.process_gain);
    result.integral_time=ti_value;
    result.derivative_time=secondary.fraction==0.0?0.0:model.secondary_time_constant;
    result.kp=std::copysign(kp_magnitude,model.process_gain);
    result.ki=std::copysign(ki_magnitude,model.process_gain);
    result.kd=secondary.fraction==0.0?0.0:std::copysign(kd_magnitude,model.process_gain);
    result.status=NumericalStatus::success;
    return result;
}

} // namespace control_library

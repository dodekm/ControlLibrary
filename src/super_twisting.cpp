#include <control_library/super_twisting.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559&&
              std::numeric_limits<double>::radix==2&&std::numeric_limits<double>::digits==53,
              "Super-twisting exact products require IEC 559 binary64");
void require_environment(){
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    throw std::runtime_error("Super-twisting requires nearest/gradual binary64 arithmetic");
#else
    if(std::fegetround()!=FE_TONEAREST)
        throw std::runtime_error("Super-twisting requires nearest/gradual binary64 arithmetic");
    std::fexcept_t saved{};
    if(std::fegetexceptflag(&saved,FE_ALL_EXCEPT)!=0)throw std::runtime_error("Unable to check floating environment");
    volatile double tiny=std::numeric_limits<double>::denorm_min(),one=1.,normal=std::numeric_limits<double>::min(),half=.5;
    volatile double minus_one=-1.,delta=0x1.8p-53,minus_delta=-0x1.8p-53;
    volatile double half_ulp=0x1p-53,minus_half_ulp=-0x1p-53,half_plus=0x1.0000000000001p-1;
    // Force every probe arithmetic operation into a sequenced volatile store.
    // Nonvolatile results may be evaluated after fesetexceptflag by an
    // optimizing compiler, leaking underflow/inexact after restoration.
    volatile double probe_input=tiny*one,probe_output=normal*half;
    volatile double probe_pos=one+delta,probe_neg=minus_one+minus_delta;
    volatile double probe_tie_pos=one+half_ulp,probe_tie_neg=minus_one+minus_half_ulp;
    volatile double probe_tie_subnormal=normal*half_plus;
    const double input=probe_input,output=probe_output,pos=probe_pos,neg=probe_neg;
    const double tie_pos=probe_tie_pos,tie_neg=probe_tie_neg,tie_subnormal=probe_tie_subnormal;
    const double want_input=std::numeric_limits<double>::denorm_min(),want_output=0x1p-1023;
    const double want_pos=0x1.0000000000001p0,want_neg=-0x1.0000000000001p0,one_up=1.,one_down=-1.;
    const bool ok=std::memcmp(&input,&want_input,sizeof(double))==0&&
                  std::memcmp(&output,&want_output,sizeof(double))==0&&
                  std::memcmp(&pos,&want_pos,sizeof(double))==0&&
                  std::memcmp(&neg,&want_neg,sizeof(double))==0&&
                  std::memcmp(&tie_pos,&one_up,sizeof(double))==0&&
                  std::memcmp(&tie_neg,&one_down,sizeof(double))==0&&
                  std::memcmp(&tie_subnormal,&want_output,sizeof(double))==0;
    const bool restored=std::fesetexceptflag(&saved,FE_ALL_EXCEPT)==0;
    if(!ok||!restored||std::fegetround()!=FE_TONEAREST)
        throw std::runtime_error("Super-twisting requires nearest/gradual binary64 arithmetic");
#endif
}
void term(Sum& sum,double a,double b,double sign){
    if(a!=0.&&b!=0.&&sign!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
void scalar(Sum& sum,double x,double sign=1.){term(sum,x,1.,sign);}
void validate_options(const SuperTwistingOptions& o){
    if(!std::isfinite(o.square_root_gain)||!(o.square_root_gain>0.)||
       !std::isfinite(o.integral_gain)||!(o.integral_gain>0.)||
       !std::isfinite(o.sample_time)||!(o.sample_time>0.)||
       !(o.minimum_output<o.maximum_output))
        throw std::invalid_argument("Super-twisting requires finite positive gains/time and strictly ordered non-NaN output limits");
}
// Construct exact represented aggregate without materializing either product.
// A valid clipped control or state update can survive a standalone product
// outside range. finish_scaled().fraction supplies the exact aggregate sign
// for comparing finite bounds (including differences below one subnormal).
struct EvaluatedSample {
    const SuperTwistingOptions& o;
    double v,root,direction; // direction=-sign(s)
    void raw_terms(Sum& z) const {
        scalar(z,v);term(z,o.square_root_gain,root,direction);
    }
    void increment(Sum& z) const {term(z,o.sample_time,o.integral_gain,direction);}
    bool below(double bound) const {
        if(!std::isfinite(bound))return false;
        Sum z;raw_terms(z);scalar(z,bound,-1.);return z.finish_scaled().fraction<0.;
    }
    bool above(double bound) const {
        if(!std::isfinite(bound))return false;
        Sum z;raw_terms(z);scalar(z,bound,-1.);return z.finish_scaled().fraction>0.;
    }
    bool freeze() const {
        if(!o.conditional_anti_windup||direction==0.)return false;
        const double bound=direction>0.?o.maximum_output:o.minimum_output;
        if(!std::isfinite(bound))return false;
        Sum z;raw_terms(z);increment(z);scalar(z,bound,-1.);
        const auto sign=z.finish_scaled().fraction;
        return direction>0.?sign>0.:sign<0.;
    }
    double raw_rounded() const {
        Sum z;raw_terms(z);return z.finish();
    }
    double next_rounded() const {
        if(direction==0.)return v;
        Sum z;scalar(z,v);increment(z);return z.finish();
    }
};
} // namespace

SampledSuperTwisting::SampledSuperTwisting(SuperTwistingOptions o,double integral_state)
    :options_(o),integral_(integral_state){
    require_environment();validate_options(options_);
    if(!std::isfinite(integral_))throw std::invalid_argument("Super-twisting integral state must be finite");
}
void SampledSuperTwisting::reset(double integral_state){
    require_environment();
    if(!std::isfinite(integral_state))throw std::invalid_argument("Super-twisting reset state must be finite");
    integral_=integral_state;
}
SuperTwistingStepResult SampledSuperTwisting::step(double surface){
    require_environment();
    if(!std::isfinite(surface))throw std::invalid_argument("Super-twisting surface must be finite");
    const double root=std::sqrt(std::abs(surface));
    const double direction=surface>0.?-1.:surface<0.?1.:0.;
    const EvaluatedSample sample{options_,integral_,root,direction};
    SuperTwistingStepResult out;
    out.surface=surface;out.integral_before=integral_;
    out.saturated_low=sample.below(options_.minimum_output);
    out.saturated_high=sample.above(options_.maximum_output);
    const double raw=sample.raw_rounded();
    if(std::isfinite(raw))out.unclamped_control=raw;
    if(out.saturated_low)out.control=options_.minimum_output;
    else if(out.saturated_high)out.control=options_.maximum_output;
    else out.control=raw;
    if(!std::isfinite(out.control))throw std::overflow_error("Super-twisting rounded command is nonfinite");
    out.integration_frozen=sample.freeze();
    double next=out.integration_frozen?integral_:sample.next_rounded();
    if(!std::isfinite(next))throw std::overflow_error("Super-twisting rounded integral update is nonfinite");
    // The prospective exact aggregate can lie exactly on a bound while
    // rounding the retained integrator moves the actual next raw law across
    // it. Check the represented next state at the same measured surface too.
    if(!out.integration_frozen&&options_.conditional_anti_windup&&direction!=0.&&next!=integral_){
        const EvaluatedSample retained{options_,next,root,direction};
        if(direction>0.?retained.above(options_.maximum_output):retained.below(options_.minimum_output)){
            out.integration_frozen=true;next=integral_;
        }
    }
    out.integral_after=next;
    out.update_rounded_away=!out.integration_frozen&&direction!=0.&&next==integral_;
    // Commit once, after all diagnostics, control and update validation.
    integral_=next;
    return out;
}

} // namespace control_library

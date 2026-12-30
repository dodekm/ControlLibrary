#include <control_library/backstepping.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
constexpr double inf=std::numeric_limits<double>::infinity();
static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559&&
              std::numeric_limits<double>::radix==2&&std::numeric_limits<double>::digits==53,
              "Backstepping exact products require IEC 559 binary64");
bool supported_environment(){
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t saved{};if(std::fegetexceptflag(&saved,FE_ALL_EXCEPT)!=0)return false;
    volatile double tiny=std::numeric_limits<double>::denorm_min(),one=1.,normal=std::numeric_limits<double>::min(),half=.5;
    volatile double minus_one=-1.,delta=0x1.8p-53,minus_delta=-0x1.8p-53;
    volatile double half_ulp=0x1p-53,minus_half_ulp=-0x1p-53,half_plus=0x1.0000000000001p-1;
    const int initial_flags=std::fetestexcept(FE_ALL_EXCEPT);
    // Materialize the probe arithmetic itself, not only its operands,
    // before comparing bits and restoring the flags.
    volatile double tested_input=tiny*one,tested_output=normal*half,tested_pos=one+delta,tested_neg=minus_one+minus_delta;
    const double input=tested_input,output=tested_output,pos=tested_pos,neg=tested_neg;
    volatile double tested_tie_pos=one+half_ulp,tested_tie_neg=minus_one+minus_half_ulp,tested_tie_subnormal=normal*half_plus;
    const double tie_pos=tested_tie_pos,tie_neg=tested_tie_neg,tie_subnormal=tested_tie_subnormal;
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
    return ok&&restored&&std::fegetround()==FE_TONEAREST&&std::fetestexcept(FE_ALL_EXCEPT)==initial_flags;
#endif
}
void validate(const BacksteppingOptions& o,double x1,double x2,const BacksteppingReference& r,
              const StrictFeedbackCascadeEvaluation& p){
    for(const double v:{x1,x2,r.value,r.rate,r.acceleration,p.f1,p.g1,p.df1_dx1,p.dg1_dx1,p.f2,p.g2,
        o.first_gain,o.second_gain,o.minimum_abs_virtual_gain,o.minimum_abs_input_gain,o.relative_residual_tolerance})
        if(!std::isfinite(v))throw std::invalid_argument("Backstepping inputs and options must be finite");
    if(!(o.first_gain>0.)||!(o.second_gain>0.)||o.minimum_abs_virtual_gain<0.||o.minimum_abs_input_gain<0.||
        o.relative_residual_tolerance<0.||o.relative_residual_tolerance>=1.)
        throw std::invalid_argument("Invalid backstepping damping, gain guard or residual tolerance");
    if(p.g1==0.||p.g2==0.||std::abs(p.g1)<o.minimum_abs_virtual_gain||std::abs(p.g2)<o.minimum_abs_input_gain)
        throw std::invalid_argument("Backstepping input coefficient zero or below supplied physical gain bound");
}
void term(Sum& sum,double a,double b=1.,double c=1.){
    if(a!=0.&&b!=0.&&c!=0.)sum.add(Sum::split(a),Sum::split(b),c,false);
}
double difference(double a,double b){Sum s;term(s,a);term(s,b,1.,-1.);return s.finish();}
double drift(double f,double g,double x){Sum s;term(s,f);term(s,g,x);return s.finish();}
double quotient(Sum& numerator,double divisor){
    const auto h=numerator.finish_scaled();if(h.fraction==0.)return 0.;
    int e=0;const double d=std::frexp(divisor,&e);
    return std::scalbn(h.fraction/d,h.exponent-e);
}
double ratio(Sum::Scaled n,Sum::Scaled d){
    if(n.fraction==0.)return 0.;
    if(!(d.fraction>0.))return inf;
    const double r=std::scalbn(std::abs(n.fraction)/d.fraction,n.exponent-d.exponent);
    return r==0.?std::numeric_limits<double>::denorm_min():r;
}
struct Residual{
    Sum signed_sum,magnitude;
    void add(double a,double b=1.,double c=1.){
        term(signed_sum,a,b,c);term(magnitude,std::abs(a),std::abs(b),std::abs(c));
    }
    double get(){return ratio(signed_sum.finish_scaled(),magnitude.finish_scaled());}
};
void virtual_numerator(Sum& s,const BacksteppingOptions& o,const BacksteppingReference& r,
                       const StrictFeedbackCascadeEvaluation& p,double z1){
    term(s,r.rate);term(s,p.f1,1.,-1.);term(s,o.first_gain,z1,-1.);
}
void rate_numerator(Sum& s,const BacksteppingOptions& o,const BacksteppingReference& r,
                    const StrictFeedbackCascadeEvaluation& p,double dx1,double alpha){
    // Full product rule; never form dx1-rdot or (f1'+c1+g1'*alpha)
    // before cancellation of its original signed represented products.
    term(s,r.acceleration);term(s,p.df1_dx1,dx1,-1.);term(s,o.first_gain,dx1,-1.);
    term(s,o.first_gain,r.rate);term(s,p.dg1_dx1,dx1,-alpha);
}
void control_numerator(Sum& s,const BacksteppingOptions& o,const StrictFeedbackCascadeEvaluation& p,
                       double rate,double z1,double z2){
    term(s,rate);term(s,p.f2,1.,-1.);term(s,o.second_gain,z2,-1.);term(s,p.g1,z1,-1.);
}
// Decay check denominator is NET evaluated |Vdot| + target positive energy,
// not individual cross contributions. Large cancelling cross terms must not
// conceal loss of the intended damping. The ratio is a scaled approximation.
double decay_ratio(Sum::Scaled difference,Sum::Scaled actual,Sum::Scaled target){
    if(difference.fraction==0.)return 0.;
    if(actual.fraction==0.&&target.fraction==0.)return inf;
    if(actual.fraction==0.)return ratio(difference,target);
    if(target.fraction==0.){actual.fraction=std::abs(actual.fraction);return ratio(difference,actual);}
    const int e=std::max(actual.exponent,target.exponent);
    const double d=std::scalbn(std::abs(actual.fraction),actual.exponent-e)+
                   std::scalbn(target.fraction,target.exponent-e);
    return ratio(difference,{d,e});
}
bool finite_diagnostics(BacksteppingDiagnostics& d,const BacksteppingOptions& o,const BacksteppingReference& r,
                        const StrictFeedbackCascadeEvaluation& p,double x2,double u){
    const double z1=d.first_error,z2=d.second_error,a=d.virtual_control,da=d.virtual_rate,dx=d.first_state_rate;
    Residual ve,vr,ce,ez1,ez2;
    ve.add(p.g1,a);ve.add(p.f1);ve.add(o.first_gain,z1);ve.add(r.rate,1.,-1.);
    vr.add(p.g1,da);vr.add(p.df1_dx1,dx);vr.add(o.first_gain,dx);vr.add(o.first_gain,r.rate,-1.);
    vr.add(p.dg1_dx1,dx,a);vr.add(r.acceleration,1.,-1.);
    ce.add(p.g2,u);ce.add(p.f2);ce.add(o.second_gain,z2);ce.add(p.g1,z1);ce.add(da,1.,-1.);
    ez1.add(d.first_error_rate);ez1.add(o.first_gain,z1);ez1.add(p.g1,z2,-1.);
    ez2.add(d.second_error_rate);ez2.add(o.second_gain,z2);ez2.add(p.g1,z1);
    d.virtual_gain_residual=ve.get();d.virtual_rate_residual=vr.get();d.control_gain_residual=ce.get();
    d.first_error_residual=ez1.get();d.second_error_residual=ez2.get();
    Sum value,actual,target,decay;
    if(z1!=0.)value.add(Sum::split(z1),Sum::split(z1),1.,true);
    if(z2!=0.)value.add(Sum::split(z2),Sum::split(z2),1.,true);
    term(actual,z1,d.first_error_rate);term(actual,z2,d.second_error_rate);
    term(target,z1,z1,o.first_gain);term(target,z2,z2,o.second_gain);
    term(decay,z1,d.first_error_rate);term(decay,z2,d.second_error_rate);
    term(decay,z1,z1,o.first_gain);term(decay,z2,z2,o.second_gain);
    auto actual_for_rounding=actual;
    const double v=value.finish(),vdot=actual_for_rounding.finish();
    if(std::isfinite(v))d.lyapunov_value=v;
    if(std::isfinite(vdot))d.lyapunov_derivative=vdot;
    const auto lhs=actual.finish_scaled(),rhs=target.finish_scaled(),err=decay.finish_scaled();
    d.lyapunov_derivative_sign=(lhs.fraction>0.)-(lhs.fraction<0.);
    d.lyapunov_decay_residual=decay_ratio(err,lhs,rhs);
    // Also verify the original plant contributors before rounding either
    // state/error rate. A rounded negative balance can hide a positive
    // original-component balance even with exact error coordinates and alpha_dot.
    // These are still represented errors and virtual rate, not an interval
    // certificate of the ideal unrounded coordinate transformation.
    Sum original;
    term(original,z1,p.f1);term(original,z1,p.g1,x2);term(original,z1,r.rate,-1.);
    term(original,z2,p.f2);term(original,z2,p.g2,u);term(original,z2,da,-1.);
    auto original_rounded=original;
    auto original_decay=original;
    term(original_decay,z1,z1,o.first_gain);term(original_decay,z2,z2,o.second_gain);
    const double original_vdot=original_rounded.finish();
    if(std::isfinite(original_vdot))d.original_component_lyapunov_derivative=original_vdot;
    const auto original_lhs=original.finish_scaled(),original_err=original_decay.finish_scaled();
    d.original_component_lyapunov_derivative_sign=(original_lhs.fraction>0.)-(original_lhs.fraction<0.);
    d.original_component_decay_residual=decay_ratio(original_err,original_lhs,rhs);
    for(const double x:{d.virtual_gain_residual,d.virtual_rate_residual,d.control_gain_residual,
        d.first_error_residual,d.second_error_residual,d.lyapunov_decay_residual,d.original_component_decay_residual})
        if(!std::isfinite(x))return false;
    return true;
}
} // namespace

BacksteppingResult backstepping_strict_feedback(const BacksteppingOptions& o,double x1,double x2,
    const BacksteppingReference& r,const StrictFeedbackCascadeEvaluation& p){
    BacksteppingResult out;
    if(!supported_environment()){out.message="Backstepping requires supported nearest/gradual binary64 arithmetic";return out;}
    validate(o,x1,x2,r,p);
    auto& d=out.diagnostics;
    d.first_error=difference(x1,r.value);
    if(!std::isfinite(d.first_error)){out.message="First error rounded outside range";return out;}
    Sum alpha;virtual_numerator(alpha,o,r,p,d.first_error);d.virtual_control=quotient(alpha,p.g1);
    if(!std::isfinite(d.virtual_control)){out.message="Virtual control quotient unresolved";return out;}
    d.second_error=difference(x2,d.virtual_control);d.first_state_rate=drift(p.f1,p.g1,x2);
    if(!std::isfinite(d.second_error)||!std::isfinite(d.first_state_rate)){
        out.message="Physical second error or first state rate rounded outside range";return out;
    }
    Sum adot;rate_numerator(adot,o,r,p,d.first_state_rate,d.virtual_control);d.virtual_rate=quotient(adot,p.g1);
    if(!std::isfinite(d.virtual_rate)){out.message="Virtual derivative quotient unresolved";return out;}
    Sum u;control_numerator(u,o,p,d.virtual_rate,d.first_error,d.second_error);
    const double command=quotient(u,p.g2);
    if(!std::isfinite(command)){out.message="Physical input quotient unresolved";return out;}
    d.second_state_rate=drift(p.f2,p.g2,command);
    if(!std::isfinite(d.second_state_rate)){out.message="Physical second state rate rounded outside range";return out;}
    d.first_error_rate=difference(d.first_state_rate,r.rate);
    d.second_error_rate=difference(d.second_state_rate,d.virtual_rate);
    if(!std::isfinite(d.first_error_rate)||!std::isfinite(d.second_error_rate)){
        out.message="Physical error rates rounded outside range";return out;
    }
    if(!finite_diagnostics(d,o,r,p,x2,command)){out.message="Physical residual or decay ratio unresolved";return out;}
    const double worst=std::max({d.virtual_gain_residual,d.virtual_rate_residual,d.control_gain_residual,
        d.first_error_residual,d.second_error_residual,d.lyapunov_decay_residual,d.original_component_decay_residual});
    if(worst>o.relative_residual_tolerance||
       ((d.first_error!=0.||d.second_error!=0.)&&
        (*d.lyapunov_derivative_sign>=0||*d.original_component_lyapunov_derivative_sign>=0))){
        out.status=NumericalStatus::tolerance_not_met;
        out.message="Represented physical error equations or net Lyapunov decay not resolved";return out;
    }
    out.control=command;out.status=NumericalStatus::success;out.message="Nominal continuous backstepping action accepted";
    return out;
}

} // namespace control_library

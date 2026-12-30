#include <control_library/feedback_linearization.hpp>
#include "quadratic_cost_accumulator.hpp"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using I=Eigen::Index;

bool supported_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(!std::numeric_limits<double>::is_iec559||sizeof(double)!=8||
       std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t flags{};
    if(std::fegetexceptflag(&flags,FE_ALL_EXCEPT)!=0)return false;
    volatile double m=std::numeric_limits<double>::denorm_min(),one=1.;
    volatile double normal=std::numeric_limits<double>::min(),half=.5;
    volatile double half_plus=0x1.0000000000001p-1;
    volatile double half_ulp=0x1p-53,three_quarter_ulp=0x1.8p-53;
    // Materialize the probe arithmetic in volatile result objects, in
    // separate full expressions BEFORE restoring standard exception flags.
    // Volatile operands alone do not enforce this ordering in every compiler.
    volatile double input_probe=m*one;
    volatile double exact_probe=normal*half;
    volatile double inexact_probe=normal*half_plus;
    volatile double tie_probe=one+half_ulp;
    volatile double above_probe=one+three_quarter_ulp;
    const double input=input_probe,exact=exact_probe,inexact=inexact_probe;
    const double tie=tie_probe,above=above_probe;
    const double expected_min=std::numeric_limits<double>::denorm_min();
    const double expected_half=0x1p-1023,expected_tie=1.,expected_above=0x1.0000000000001p0;
    const bool pass=std::memcmp(&input,&expected_min,sizeof(double))==0 &&
                    std::memcmp(&exact,&expected_half,sizeof(double))==0 &&
                    std::memcmp(&inexact,&expected_half,sizeof(double))==0 &&
                    std::memcmp(&tie,&expected_tie,sizeof(double))==0 &&
                    std::memcmp(&above,&expected_above,sizeof(double))==0;
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    return pass&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}

void product(Sum& sum,double a,double b,double weight=1.,bool half=false) {
    if(a!=0.&&b!=0.&&weight!=0.)sum.add(Sum::split(a),Sum::split(b),weight,half);
}
void scalar(Sum& sum,double value,double sign=1.) {product(sum,value,1.,sign);}
void dot(Sum& sum,const Vector& a,const Vector& b,double weight=1.,bool half=false) {
    for(I i=0;i<a.size();++i)product(sum,a(i),b(i),weight,half);
}
double rounded(const Sum& sum) {Sum copy=sum;return copy.finish();}
Sum::Scaled scaled(const Sum& sum) {Sum copy=sum;return copy.finish_scaled();}

void fail(FeedbackLinearizationResult& out,FeedbackLinearizationReason reason,
          NumericalStatus status,const char* message) {
    out.reason=reason;out.status=status;out.message=message;
}
bool degree_two(const FeedbackLinearizationOptions& o) {
    return o.relative_degree==InputOutputRelativeDegree::two;
}
void validate_arguments(const InputAffineSisoModel& model,const Vector& x,
                        const FeedbackLinearizationOptions& o) {
    if((o.relative_degree!=InputOutputRelativeDegree::one&&!degree_two(o))||
       model.state_dimension<(degree_two(o)?2:1)||x.size()!=model.state_dimension||
       !x.allFinite()||!model.drift||!model.input_field||!model.output||!model.output_gradient||
       (degree_two(o)&&!model.lie_drift_gradient)||
       !std::isfinite(o.minimum_decoupling_gain)||o.minimum_decoupling_gain<0.||
       std::isnan(o.minimum_input)||std::isnan(o.maximum_input)||!(o.minimum_input<o.maximum_input)||
       std::isnan(o.maximum_virtual_residual)||o.maximum_virtual_residual<0.)
        throw std::invalid_argument("Invalid SISO input-affine model, state, relative degree or pointwise limits");
}
void validate_vector(const Vector& value,I n,const char* message) {
    if(value.size()!=n||!value.allFinite())throw std::invalid_argument(message);
}
struct Data {
    Vector f,g,h_gradient,lf_gradient;
    double h{};
};
struct VirtualLaw {
    bool tracking{};
    double direct{};
    FeedbackLinearizationReference reference;
    FeedbackLinearizationTrackingGains gains;
};

void validate_law(const VirtualLaw& law,const FeedbackLinearizationOptions& o) {
    if(!law.tracking) {
        if(!std::isfinite(law.direct))throw std::invalid_argument("Virtual input must be finite");
        return;
    }
    const auto& r=law.reference;
    const auto& k=law.gains;
    if(!std::isfinite(r.output)||!std::isfinite(r.first_derivative)||
       !std::isfinite(r.second_derivative)||!std::isfinite(k.output_error_gain)||
       !(k.output_error_gain>0.)||!std::isfinite(k.output_rate_error_gain)||
       (degree_two(o)&&!(k.output_rate_error_gain>0.)))
        throw std::invalid_argument("Invalid continuous tracking reference or active error gains");
}

void virtual_terms(Sum& sum,const Data& d,const VirtualLaw& law,
                   const FeedbackLinearizationOptions& o,double sign=1.) {
    if(!law.tracking) {scalar(sum,law.direct,sign);return;}
    const auto& r=law.reference;const auto& k=law.gains;
    scalar(sum,degree_two(o)?r.second_derivative:r.first_derivative,sign);
    product(sum,k.output_error_gain,d.h,-sign);
    product(sum,k.output_error_gain,r.output,sign);
    if(degree_two(o)) {
        // -k_d*(L_f h-rdot). Expand L_f h into represented dot products
        // before multiplication by k_d, not through its rounded diagnostic.
        dot(sum,d.h_gradient,d.f,-sign*k.output_rate_error_gain);
        product(sum,k.output_rate_error_gain,r.first_derivative,sign);
    }
}

bool above_gain_threshold(const Sum& b,double sign,double threshold) {
    if(sign==0.)return false;
    Sum compare=b;
    scalar(compare,threshold,sign>0.?-1.:1.);
    const double diff=compare.finish_scaled().fraction;
    return sign>0.?diff>0.:diff<0.;
}

bool within_residual(const Sum& residual,double sign,double tolerance) {
    if(sign==0.||std::isinf(tolerance))return true;
    Sum compare=residual;
    scalar(compare,tolerance,sign>0.?-1.:1.);
    const double diff=compare.finish_scaled().fraction;
    return sign>0.?diff<=0.:diff>=0.;
}

bool even_significand(double value) {
    if(value<std::numeric_limits<double>::min())
        return (static_cast<std::uint64_t>(std::scalbn(value,1074))&1U)==0;
    int exponent=0;
    const double mantissa=std::frexp(value,&exponent);
    return (static_cast<std::uint64_t>(std::scalbn(mantissa,53))&1U)==0;
}

// Exact sign of |numerator| - |b|*(q+neighbor)/2. b is a dot product;
// the half terms are accumulated as three factors, not rounded products.
double midpoint_sign(const Sum& magnitude,const Vector& gradient,const Vector& g,
                     double bsign,double q,double neighbor) {
    Sum compare=magnitude;
    dot(compare,gradient,g,-bsign*q,true);
    dot(compare,gradient,g,-bsign*neighbor,true);
    return compare.finish_scaled().fraction;
}
double overflow_midpoint_sign(const Sum& magnitude,const Vector& gradient,const Vector& g,
                              double bsign) {
    Sum compare=magnitude;
    dot(compare,gradient,g,-bsign*std::numeric_limits<double>::max());
    dot(compare,gradient,g,-bsign*0x1p970);
    return compare.finish_scaled().fraction;
}

enum class QuotientStatus { success,overflow,uncertain };
struct Quotient {double value{};QuotientStatus status{QuotientStatus::uncertain};};

Quotient exact_rounded_quotient(const Sum& num,const Sum& b,const Data& d,
                                const Vector& gradient,const VirtualLaw& law,
                                const FeedbackLinearizationOptions& o,
                                FeedbackLinearizationResult& out) {
    const auto ns=scaled(num),bs=scaled(b);
    if(ns.fraction==0.)return {0.,QuotientStatus::success};
    // The exact nonzero decoupling threshold has already been checked.
    const double bsign=bs.fraction>0.?1.:-1.;
    const bool negative=(ns.fraction<0.)!=(bs.fraction<0.);
    Sum magnitude;
    if(ns.fraction>0.)magnitude=num;
    else {
        virtual_terms(magnitude,d,law,o,-1.);
        dot(magnitude,gradient,d.f);
    }
    const double maximum=std::numeric_limits<double>::max();
    double q=std::scalbn(std::abs(ns.fraction/bs.fraction),ns.exponent-bs.exponent);
    if(!std::isfinite(q))q=maximum;
    for(int attempt=0;attempt<8;++attempt) {
        ++out.quotient_checks;
        const bool even=even_significand(q);
        if(q>0.) {
            const double lower=std::nextafter(q,0.);
            const double c=midpoint_sign(magnitude,gradient,d.g,bsign,q,lower);
            if(c<0.||(c==0.&&!even)) {q=lower;continue;}
        }
        if(q==maximum) {
            if(overflow_midpoint_sign(magnitude,gradient,d.g,bsign)>=0.)
                return {negative?-std::numeric_limits<double>::infinity():std::numeric_limits<double>::infinity(),
                        QuotientStatus::overflow};
        } else {
            const double upper=std::nextafter(q,std::numeric_limits<double>::infinity());
            const double c=midpoint_sign(magnitude,gradient,d.g,bsign,q,upper);
            if(c>0.||(c==0.&&!even)) {q=upper;continue;}
        }
        return {negative?-q:q,QuotientStatus::success};
    }
    return {};
}

FeedbackLinearizationResult evaluate(const InputAffineSisoModel& model,const Vector& state,
                                    const VirtualLaw& law,const FeedbackLinearizationOptions& o) {
    FeedbackLinearizationResult out;
    if(!supported_environment()) {
        fail(out,FeedbackLinearizationReason::unsupported_floating_environment,NumericalStatus::numerical_failure,
             "Unsupported detected feedback-linearization floating environment");
        return out;
    }
    validate_arguments(model,state,o);validate_law(law,o);
    const I n=model.state_dimension;
    if(static_cast<std::size_t>(n)>o.maximum_state_dimension) {
        fail(out,FeedbackLinearizationReason::state_dimension_limit,NumericalStatus::max_iterations,
             "Feedback-linearization state dimension cap exceeded");return out;
    }

    // A user callback is ordinary arbitrary code and may change its
    // floating environment. Do not execute another callback or the exact
    // numerical kernel after a detected change to an unsupported domain.
    const auto callback_environment=[&](){
        if(supported_environment())return true;
        fail(out,FeedbackLinearizationReason::unsupported_floating_environment,NumericalStatus::numerical_failure,
             "Callback left a detected unsupported floating environment");
        return false;
    };
    // Each required callback is evaluated once. The second Lie gradient
    // is not invoked when the degree-two first input Lie check fails.
    Data d;
    d.f=model.drift(state);
    if(!callback_environment())return out;
    validate_vector(d.f,n,"Invalid input-affine drift");
    d.g=model.input_field(state);
    if(!callback_environment())return out;
    validate_vector(d.g,n,"Invalid input-affine input field");
    d.h=model.output(state);
    if(!callback_environment())return out;
    if(!std::isfinite(d.h))throw std::invalid_argument("Invalid scalar output value");
    d.h_gradient=model.output_gradient(state);
    if(!callback_environment())return out;
    validate_vector(d.h_gradient,n,"Invalid analytic output gradient");
    out.output=d.h;
    Sum lf,lg;
    dot(lf,d.h_gradient,d.f);dot(lg,d.h_gradient,d.g);
    out.lie_f_h=rounded(lf);out.lie_g_h=rounded(lg);
    const auto lg_scaled=scaled(lg);
    out.first_input_lie_exact_zero=lg_scaled.fraction==0.;

    if(degree_two(o)) {
        if(!out.first_input_lie_exact_zero) {
            fail(out,FeedbackLinearizationReason::first_input_lie_nonzero,NumericalStatus::tolerance_not_met,
                 "Degree two requires exact represented L_g h=0 at this state");return out;
        }
        d.lf_gradient=model.lie_drift_gradient(state);
        if(!callback_environment())return out;
        validate_vector(d.lf_gradient,n,"Invalid analytic gradient of L_f h");
    }
    const Vector& gradient=degree_two(o)?d.lf_gradient:d.h_gradient;
    Sum a,b;
    if(degree_two(o)) {
        dot(a,gradient,d.f);dot(b,gradient,d.g);
    } else {a=lf;b=lg;}
    out.drift_lie=rounded(a);out.decoupling_gain=rounded(b);
    const auto bs=scaled(b);
    out.decoupling_nonzero_exact=bs.fraction!=0.;
    out.decoupling_above_threshold=above_gain_threshold(b,bs.fraction,o.minimum_decoupling_gain);
    if(!out.decoupling_above_threshold) {
        fail(out,FeedbackLinearizationReason::decoupling_gain_too_small,NumericalStatus::tolerance_not_met,
             "Exact represented decoupling gain did not exceed the threshold");return out;
    }

    Sum v;
    virtual_terms(v,d,law,o);
    out.virtual_input=rounded(v);
    Sum numerator=v;
    dot(numerator,gradient,d.f,-1.);
    const Quotient quotient=exact_rounded_quotient(numerator,b,d,gradient,law,o,out);
    if(quotient.status==QuotientStatus::overflow) {
        fail(out,FeedbackLinearizationReason::unrepresentable_input,NumericalStatus::numerical_failure,
             "Correct rounding of the ideal pointwise input overflows binary64");return out;
    }
    if(quotient.status!=QuotientStatus::success) {
        fail(out,FeedbackLinearizationReason::numerical_failure,NumericalStatus::numerical_failure,
             "Could not establish the rounded pointwise input within the correction bound");return out;
    }
    const double u=quotient.value;
    out.unconstrained_input=u;

    // Exact residual v-a-b*u, opposite sign to actual virtual derivative
    // error, which suffices for exact magnitude comparison.
    Sum residual=numerator;
    dot(residual,gradient,d.g,-u);
    const auto rs=scaled(residual);
    out.virtual_residual=std::abs(rounded(residual));
    out.residual_exact_zero=rs.fraction==0.;
    if(u<o.minimum_input||u>o.maximum_input) {
        fail(out,FeedbackLinearizationReason::input_limit,NumericalStatus::tolerance_not_met,
             "Ideal represented input exceeds the configured bound; no silent saturation");return out;
    }
    if(!within_residual(residual,rs.fraction,o.maximum_virtual_residual)) {
        fail(out,FeedbackLinearizationReason::virtual_residual_limit,NumericalStatus::tolerance_not_met,
             "Actual represented-model virtual derivative residual exceeds tolerance");return out;
    }
    out.input=u;
    out.reason=FeedbackLinearizationReason::none;out.status=NumericalStatus::success;
    out.message="Pointwise represented input passed the configured checks";
    return out;
}

} // namespace

FeedbackLinearizationResult input_output_feedback_linearize(
    const InputAffineSisoModel& model,const Vector& state,double virtual_input,
    const FeedbackLinearizationOptions& options) {
    VirtualLaw law;law.direct=virtual_input;
    return evaluate(model,state,law,options);
}
FeedbackLinearizationResult feedback_linearization_track(
    const InputAffineSisoModel& model,const Vector& state,
    const FeedbackLinearizationReference& reference,
    const FeedbackLinearizationTrackingGains& gains,
    const FeedbackLinearizationOptions& options) {
    VirtualLaw law;law.tracking=true;law.reference=reference;law.gains=gains;
    return evaluate(model,state,law,options);
}

} // namespace control_library

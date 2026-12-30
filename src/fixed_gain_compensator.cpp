#include <control_library/fixed_gain_compensator.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using Key=std::uint64_t;
constexpr Key sign_bit=Key{1}<<63;
Key bits(double value) {Key q{};static_assert(sizeof(q)==sizeof(value),"binary64 lattice layout");std::memcpy(&q,&value,sizeof(q));return q;}
double number(Key k) {double v{};std::memcpy(&v,&k,sizeof(k));return v;}
bool even(double q) {return (bits(q)&1U)==0;}
bool supported_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(!std::numeric_limits<double>::is_iec559||std::numeric_limits<double>::digits!=53||sizeof(double)!=8||
       bits(1.)!=0x3ff0000000000000ULL||bits(-0.)!=sign_bit||bits(std::numeric_limits<double>::max())!=0x7fefffffffffffffULL||
       bits(std::numeric_limits<double>::denorm_min())!=1U||std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t flags{};
    if(std::fegetexceptflag(&flags,FE_ALL_EXCEPT)!=0)return false;
    volatile double m=std::numeric_limits<double>::denorm_min(),one=1.;
    volatile double normal=std::numeric_limits<double>::min(),half=.5;
    volatile double half_plus=0x1.0000000000001p-1,half_ulp=0x1p-53,three_quarter_ulp=0x1.8p-53;
    volatile double input_probe=m*one;
    volatile double exact_probe=normal*half;
    volatile double inexact_probe=normal*half_plus;
    volatile double tie_probe=one+half_ulp;
    volatile double above_probe=one+three_quarter_ulp;
    const double input=input_probe,exact=exact_probe,inexact=inexact_probe,tie=tie_probe,above=above_probe;
    const bool pass=bits(input)==1U&&bits(exact)==0x0008000000000000ULL&&bits(inexact)==0x0008000000000000ULL&&
        bits(tie)==0x3ff0000000000000ULL&&bits(above)==0x3ff0000000000001ULL;
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    return pass&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}
void product(Sum& sum,double a,double b,double weight=1.,bool half=false) {
    if(a!=0.&&b!=0.&&weight!=0.)sum.add(Sum::split(a),Sum::split(b),weight,half);
}
void scalar(Sum& sum,double a) {product(sum,a,1.);}
Sum::Scaled scaled(Sum sum) {return sum.finish_scaled();}
int sign(Sum sum) {const double f=sum.finish_scaled().fraction;return f<0.?-1:(f>0.?1:0);}
double round(Sum sum) {return sum.finish();}
void fail(FixedDcGainDesignResult& out,FixedDcGainDesignReason reason,NumericalStatus status,const char* why) {
    out.reason=reason;out.status=status;out.message=why;
}

// Exact quotient comparison against candidate q: sign(N - d1*d2*q),
// oriented by sign(d1*d2). For an inter-float midpoint use separate half
// products of both endpoints. For the overflow midpoint, use M+2^970 without
// constructing/rounding it. All terms contain at most three represented factors.
struct Quotient {
    const Sum& N;
    double d1,d2;
    int denominator_sign;
    int compare(double q,double neighbor=0.,bool midpoint=false,bool overflow_boundary=false) const {
        Sum residual=N;product(residual,d1,d2,-q,midpoint);
        if(midpoint)product(residual,d1,d2,-neighbor,true);
        if(overflow_boundary)product(residual,d1,d2,-0x1p970);
        return denominator_sign*sign(residual);
    }
};
struct Rounded {bool resolved{false};double value{std::numeric_limits<double>::quiet_NaN()};};
Rounded overflow_endpoint(const Quotient& q) {
    const double M=std::numeric_limits<double>::max();
    return {true,q.compare(M,0.,false,true)>=0?std::numeric_limits<double>::infinity():M};
}
Rounded positive_quotient(const Sum& N,double d1,double d2,std::size_t local_limit,FixedDcGainRoundingWork& work) {
    Sum denom;product(denom,d1,d2);
    const auto ns=scaled(N),ds=scaled(denom);
    if(ns.fraction==0.||ds.fraction==0.||((ns.fraction<0.)!=(ds.fraction<0.)))return {};
    const Quotient quotient{N,d1,d2,ds.fraction>0.?1:-1};
    const double M=std::numeric_limits<double>::max();
    if(local_limit) {
        double q=std::scalbn(ns.fraction/ds.fraction,ns.exponent-ds.exponent);
        if(std::isnan(q)||q<0.)return {};
        q=std::min(q,M);
        for(std::size_t i=0;i<local_limit;++i) {
            ++work.local_cells;
            const int s=quotient.compare(q);
            if(s==0)return {true,q};
            if(q==M&&s>0)return overflow_endpoint(quotient);
            if(q==0.&&s<0)break;
            const double neighbor=std::nextafter(q,s>0?M:0.);
            if(!std::isfinite(neighbor)||neighbor==q)break;
            const int mid=quotient.compare(q,neighbor,true);
            if(mid==0)return {true,even(q)?q:neighbor};
            if((s>0&&mid<0)||(s<0&&mid>0))return {true,q};
            q=neighbor;
        }
    }
    work.used_lattice=true;
    if(quotient.compare(0.)<=0)return {}; // Required mathematical quotient is strictly positive.
    const int top=quotient.compare(M);
    if(top==0)return {true,M};
    if(top>0)return overflow_endpoint(quotient);
    Key low=bits(0.),high=bits(M);
    while(high-low>1U) {
        if(work.lattice_midpoints>=64U)return {};
        const Key middle=low+(high-low)/2U;
        ++work.lattice_midpoints;
        const double q=number(middle);
        if(!std::isfinite(q))return {};
        const int s=quotient.compare(q);
        if(s==0)return {true,q};
        if(s>0)low=middle;else high=middle;
    }
    const double a=number(low),b=number(high);
    if(!(a<b))return {};
    const int mid=quotient.compare(a,b,true);
    return {true,mid<0?a:(mid>0?b:(even(a)?a:b))};
}

// Add direction * value * 2^power / 2 exactly, without requiring the scaled
// value or 2^power to fit in one binary64 number. Split exponent across three
// finite represented factors; first factor stays normal and retains all bits.
// Certificate powers below are bounded: abs tolerance exponent + d <=3070,
// relative exponent + target exponent + d in [-2147,3069].
bool add_bound(Sum& sum,double value,int power,int direction) {
    if(value==0.)return true;
    int e=0;const double f=std::frexp(value,&e);
    const int total=e+power;
    const int e1=std::clamp(total,-1021,1024);
    const int remaining=total-e1;
    const int e2=std::clamp(remaining,-1074,1023);
    const int e3=remaining-e2;
    if(e3< -1074||e3>1023)return false;
    const double a=std::scalbn(f,e1),b=std::scalbn(1.,e2),c=std::scalbn(1.,e3);
    if(!(a>0.)||!(b>0.)||!(c>0.)||!std::isfinite(a)||!std::isfinite(b)||!std::isfinite(c))return false;
    product(sum,a,b,direction>0?c:-c,true);return true;
}
struct Certificate {bool resolved{false};bool pass{false};};
Certificate check_component(const Sum& residual,int d,int t,const FixedDcGainDesignOptions& options) {
    const int s=sign(residual);
    if(s==0)return {true,true};
    Sum difference=residual;
    if(!add_bound(difference,options.absolute_response_tolerance,d,-s)||
       !add_bound(difference,options.relative_response_tolerance,t+d,-s))return {};
    const int diff=sign(difference);
    return {true,s>0?diff<=0:diff>=0};
}
} // namespace

FixedDcGainDesignResult design_fixed_dc_gain_compensator(double K,double omega,std::complex<double> target,
    const FixedDcGainDesignOptions& options) {
    FixedDcGainDesignResult out;
    if(!supported_environment()) {
        fail(out,FixedDcGainDesignReason::unsupported_floating_environment,NumericalStatus::numerical_failure,
             "Unsupported detected fixed-gain compensator floating environment or lattice layout");return out;
    }
    const double a=target.real(),b=target.imag();
    if(!std::isfinite(K)||!(K>0.)||!std::isfinite(omega)||!(omega>0.)||!std::isfinite(a)||!std::isfinite(b)||
       !std::isfinite(options.absolute_response_tolerance)||options.absolute_response_tolerance<0.||
       !std::isfinite(options.relative_response_tolerance)||options.relative_response_tolerance<0.||
       options.relative_response_tolerance>=1.||options.maximum_local_rounding_cell_checks>8U)
        throw std::invalid_argument("Invalid fixed-gain compensator inputs or certificate settings");
    if(!(a>0.)) {
        fail(out,FixedDcGainDesignReason::target_not_realizable,NumericalStatus::infeasible,
             "Positive-gain first-order lead/lag stage requires strictly positive real target component");return out;
    }
    out.target_scale_exponent=std::ilogb(std::max(std::abs(a),std::abs(b)));
    if(b==0.) {
        if(a!=K) {
            fail(out,FixedDcGainDesignReason::target_not_realizable,NumericalStatus::infeasible,
                 "Real response at positive frequency requires the prescribed pure DC gain");return out;
        }
        out.exact_target_realizable=true;out.local_response_error_certified=true;
        out.candidate_pole_time_constant=out.candidate_zero_time_constant=0.;
        out.real_cross_residual=out.imaginary_cross_residual=0.;
        out.real_cross_residual_exact_zero=out.imaginary_cross_residual_exact_zero=true;
        out.compensator=FixedDcGainCompensator{K,0.,0.,FixedDcGainCompensatorKind::pure_gain};
        out.status=NumericalStatus::success;out.reason=FixedDcGainDesignReason::none;out.message="Exact pure DC gain target";return out;
    }
    Sum pole_numerator;scalar(pole_numerator,a);scalar(pole_numerator,-K);
    Sum ideal_zero_numerator;product(ideal_zero_numerator,a,a);product(ideal_zero_numerator,a,K,-1.);product(ideal_zero_numerator,b,b);
    const int sb=b>0.?1:-1;
    if(sign(pole_numerator)!=sb||sign(ideal_zero_numerator)!=sb) {
        fail(out,FixedDcGainDesignReason::target_not_realizable,NumericalStatus::infeasible,
             "Exact target does not permit strictly positive pole and zero time constants at fixed DC gain");return out;
    }
    out.exact_target_realizable=true;
    const auto pole=positive_quotient(pole_numerator,b,omega,options.maximum_local_rounding_cell_checks,out.pole_rounding);
    if(!pole.resolved) {
        fail(out,FixedDcGainDesignReason::numerical_failure,NumericalStatus::numerical_failure,
             "Could not establish correctly rounded pole time constant");return out;
    }
    const double Tp=pole.value;out.candidate_pole_time_constant=Tp;
    if(!(Tp>0.)||!std::isfinite(Tp)) {
        fail(out,FixedDcGainDesignReason::unrepresentable_time_constant,NumericalStatus::numerical_failure,
             "Correctly rounded pole time constant is not finite positive");return out;
    }
    // Use represented Tp in the imaginary equation instead of rounding a
    // separate a^2-aK+b^2 quotient with a four-factor comparison. Retain every
    // original signed represented term in this sequential solve.
    Sum zero_numerator;scalar(zero_numerator,b);product(zero_numerator,a,omega,Tp);
    if(sign(zero_numerator)<=0) {
        fail(out,FixedDcGainDesignReason::rounded_phase_order_lost,NumericalStatus::numerical_failure,
             "Represented pole time constant loses positive sequential zero time constant");return out;
    }
    const auto zero=positive_quotient(zero_numerator,K,omega,options.maximum_local_rounding_cell_checks,out.zero_rounding);
    if(!zero.resolved) {
        fail(out,FixedDcGainDesignReason::numerical_failure,NumericalStatus::numerical_failure,
             "Could not establish correctly rounded sequential zero time constant");return out;
    }
    const double Tz=zero.value;out.candidate_zero_time_constant=Tz;
    if(!(Tz>0.)||!std::isfinite(Tz)) {
        fail(out,FixedDcGainDesignReason::unrepresentable_time_constant,NumericalStatus::numerical_failure,
             "Correctly rounded sequential zero time constant is not finite positive");return out;
    }
    if((b>0.&&!(Tz>Tp))||(b<0.&&!(Tz<Tp))) {
        fail(out,FixedDcGainDesignReason::rounded_phase_order_lost,NumericalStatus::numerical_failure,
             "Represented time constants lose the required strict lead/lag order");return out;
    }
    Sum rr=pole_numerator;product(rr,b,omega,-Tp);
    Sum ri=zero_numerator;product(ri,K,omega,-Tz);
    out.real_cross_residual=round(rr);out.imaginary_cross_residual=round(ri);
    out.real_cross_residual_exact_zero=sign(rr)==0;out.imaginary_cross_residual_exact_zero=sign(ri)==0;
    int ew=0,ep=0;(void)std::frexp(omega,&ew);(void)std::frexp(Tp,&ep);
    // omega*Tp >= 2^(ew+ep-2); |1+j*omega*Tp| >= max(1,omega*Tp).
    out.denominator_scale_exponent=std::max(0,ew+ep-2);
    const auto real=check_component(rr,out.denominator_scale_exponent,out.target_scale_exponent,options);
    const auto imag=check_component(ri,out.denominator_scale_exponent,out.target_scale_exponent,options);
    if(!real.resolved||!imag.resolved) {
        fail(out,FixedDcGainDesignReason::numerical_failure,NumericalStatus::numerical_failure,
             "Could not construct exact conservative local response threshold");return out;
    }
    // |rr|,|ri| <= (absTol + relTol*2^t)*2^d/2 suffices for complex
    // response magnitude error <= absTol + relTol*|target|, because
    // 2^d <= |denominator| and 2^t <= |target|.
    if(!real.pass||!imag.pass) {
        fail(out,FixedDcGainDesignReason::response_error_limit,NumericalStatus::tolerance_not_met,
             "Represented stage did not pass the conservative exact local complex-response error check");return out;
    }
    out.local_response_error_certified=true;
    out.compensator=FixedDcGainCompensator{K,Tz,Tp,b>0.?FixedDcGainCompensatorKind::lead:FixedDcGainCompensatorKind::lag};
    out.status=NumericalStatus::success;out.reason=FixedDcGainDesignReason::none;out.message="Finite represented fixed-DC-gain stage passed exact local response check";
    return out;
}
} // namespace control_library

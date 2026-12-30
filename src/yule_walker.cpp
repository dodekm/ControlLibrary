#include <control_library/yule_walker.hpp>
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
constexpr Key one_key=0x3ff0000000000000ULL;
constexpr std::size_t max_supported_order=4096;
Key bits(double value) {
    Key q{};static_assert(sizeof(q)==sizeof(value),"binary64 layout");
    std::memcpy(&q,&value,sizeof(q));return q;
}
double number(Key q) {
    double value{};std::memcpy(&value,&q,sizeof(q));return value;
}
bool supported_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(!std::numeric_limits<double>::is_iec559||std::numeric_limits<double>::digits!=53||
       sizeof(double)!=8||bits(1.)!=one_key||bits(-0.)!=sign_bit||
       bits(std::numeric_limits<double>::max())!=0x7fefffffffffffffULL||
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
    const bool pass=bits(input_probe)==1U&&bits(exact_probe)==0x0008000000000000ULL&&
        bits(inexact_probe)==0x0008000000000000ULL&&bits(tie_probe)==one_key&&bits(above_probe)==one_key+1;
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    return pass&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}
void add(Sum& sum,double a,double b=1.,double w=1.,bool half=false) {
    if(a!=0.&&b!=0.&&w!=0.)sum.add(Sum::split(a),Sum::split(b),w,half);
}
Sum::Scaled leading(Sum sum) {return sum.finish_scaled();}
int sign(Sum sum) {
    const double f=sum.finish_scaled().fraction;return (f>0.)-(f<0.);
}
double display_ratio(const Sum::Scaled& n,const Sum::Scaled& d) {
    return n.fraction==0.?0.:std::scalbn(n.fraction/d.fraction,n.exponent-d.exponent);
}
// Sign of |numerator| - r0*previous_error*point. Exact triple-product
// threshold comparisons; numerator itself is the represented signed sum.
int compare_point(const Sum& n,int s,double r0,double e,double point) {
    Sum t=n;add(t,r0,e,-static_cast<double>(s)*point);return s*sign(t);
}
// Adjacent nonnegative binary64 endpoints. Their gap is exactly represented
// (including denorm_min next to zero); half is applied as an exponent shift,
// never by rounding an intermediate half-gap to binary64.
int compare_midpoint(const Sum& n,int s,double r0,double e,double lo,double hi) {
    Sum t=n;add(t,r0,e,-static_cast<double>(s)*lo);
    add(t,r0,e,-static_cast<double>(s)*(hi-lo),true);return s*sign(t);
}
// Precondition: |n| < r0*e, and r0,e positive. Exact certification of the
// rounded reflection against original represented products, not an already
// rounded numerator or denominator. Local approximation normally avoids the
// bounded monotone lattice fallback; no unbounded nextafter walk.
double reflection(const Sum& n,const Sum::Scaled& v,int s,double r0,double e) {
    if(s==0)return 0.;
    Sum den;add(den,r0,e);const auto d=leading(den);
    const double approximate=std::abs(display_ratio(v,d));
    Key k=bits(std::min(1.,approximate));
    for(int attempt=0;attempt<4;++attempt){
        const double x=number(k);const bool odd=(k&1U)!=0;
        if(k!=0){const int c=compare_midpoint(n,s,r0,e,number(k-1),x);
            if(c<0||(c==0&&odd)){--k;continue;}}
        if(k!=one_key){const int c=compare_midpoint(n,s,r0,e,x,number(k+1));
            if(c>0||(c==0&&odd)){++k;continue;}}
        return std::copysign(x,static_cast<double>(s));
    }
    Key lo=0,hi=one_key;
    while(hi-lo>1){
        const Key mid=lo+(hi-lo)/2;const int c=compare_point(n,s,r0,e,number(mid));
        if(c==0)return std::copysign(number(mid),static_cast<double>(s));
        if(c>0)lo=mid;else hi=mid;
    }
    const int c=compare_midpoint(n,s,r0,e,number(lo),number(hi));
    k=(c>0||(c==0&&(lo&1U)!=0))?hi:lo;
    return std::copysign(number(k),static_cast<double>(s));
}
void diagnose(YuleWalkerResult& out,const std::vector<double>& r,double tolerance) {
    const std::size_t p=out.coefficients.size();const double r0=r[0];
    Sum sigma;add(sigma,r0);
    for(std::size_t j=0;j<p;++j)add(sigma,out.coefficients[j],r[j+1],-1.);
    const auto sig=leading(sigma);out.direct_innovation_positive=sig.fraction>0.;
    Sum scale;add(scale,r0);out.normalized_direct_innovation=display_ratio(sig,leading(scale));
    out.represented_equations_within_tolerance=true;
    out.max_scaled_equation_residual=0.;
    for(std::size_t i=0;i<p;++i){
        Sum residual,denominator;add(residual,-r[i+1]);add(denominator,r0);add(denominator,std::abs(r[i+1]));
        for(std::size_t j=0;j<p;++j){
            const double rho=r[i>j?i-j:j-i],a=out.coefficients[j];
            add(residual,a,rho);add(denominator,std::abs(a),std::abs(rho));
        }
        const auto v=leading(residual);const int s=(v.fraction>0.)-(v.fraction<0.);
        out.max_scaled_equation_residual=std::max(out.max_scaled_equation_residual,std::abs(display_ratio(v,leading(denominator))));
        if(s!=0){
            Sum margin=residual;const double w=-static_cast<double>(s)*tolerance;
            add(margin,r0,1.,w);add(margin,std::abs(r[i+1]),1.,w);
            for(std::size_t j=0;j<p;++j){const double rho=r[i>j?i-j:j-i];add(margin,std::abs(out.coefficients[j]),std::abs(rho),w);}
            if(s*sign(margin)>0)out.represented_equations_within_tolerance=false;
        }
    }
}
} // namespace

YuleWalkerResult fit_yule_walker(const std::vector<double>& r,const YuleWalkerOptions& o) {
    if(!supported_environment())throw std::runtime_error("Unsupported detected Yule-Walker floating environment");
    if(r.empty()||!std::isfinite(o.relative_innovation_floor)||o.relative_innovation_floor<0.||o.relative_innovation_floor>=1.||
       !std::isfinite(o.residual_tolerance)||o.residual_tolerance<0.||o.residual_tolerance>1.||o.max_order>max_supported_order)
        throw std::invalid_argument("Invalid Yule-Walker covariance/options");
    if(r.size()-1>o.max_order)throw std::length_error("Yule-Walker order budget exceeded");
    if(!(r[0]>0.)||!std::all_of(r.begin(),r.end(),[](double x){return std::isfinite(x);}))
        throw std::invalid_argument("Yule-Walker requires finite lags and positive lag zero");
    YuleWalkerResult out;out.requested_order=r.size()-1;
    out.applied_relative_innovation_floor=std::max(o.relative_innovation_floor,0x1p-46);
    out.coefficients.reserve(out.requested_order);out.reflection_coefficients.reserve(out.requested_order);
    out.normalized_innovation_variances.reserve(r.size());out.normalized_innovation_variances.push_back(1.);
    std::vector<double> next(out.requested_order);double e=1.;const double r0=r[0];
    auto fail=[&](std::size_t k,YuleWalkerStatus status){out.failed_order=k;out.status=status;};
    for(std::size_t k=1;k<r.size();++k){
        if(std::abs(r[k])>=r0){fail(k,YuleWalkerStatus::nonpositive_innovation);break;}
        Sum n;add(n,r[k]);
        for(std::size_t j=1;j<k;++j)add(n,out.coefficients[j-1],r[k-j],-1.);
        const auto q=leading(n);const int s=(q.fraction>0.)-(q.fraction<0.);
        if(s!=0&&compare_point(n,s,r0,e,1.)>=0){fail(k,YuleWalkerStatus::nonpositive_innovation);break;}
        const double kappa=reflection(n,q,s,r0,e);
        if(!std::isfinite(kappa)||std::abs(kappa)>=1.){fail(k,YuleWalkerStatus::coefficient_range);break;}
        Sum error;add(error,e);add(error,kappa,kappa,-e);
        Sum floor=error;add(floor,-out.applied_relative_innovation_floor);
        if(sign(floor)<=0){fail(k,YuleWalkerStatus::innovation_floor);break;}
        const double next_error=error.finish();
        if(!(next_error>0.)||!std::isfinite(next_error)){fail(k,YuleWalkerStatus::coefficient_range);break;}
        bool finite=true;
        for(std::size_t j=1;j<k;++j){
            next[j-1]=std::fma(-kappa,out.coefficients[k-j-1],out.coefficients[j-1]);
            finite=finite&&std::isfinite(next[j-1]);
        }
        if(!finite){fail(k,YuleWalkerStatus::coefficient_range);break;}
        for(std::size_t j=1;j<k;++j)out.coefficients[j-1]=next[j-1];
        out.coefficients.push_back(kappa);out.reflection_coefficients.push_back(kappa);
        e=next_error;out.normalized_innovation_variances.push_back(e);out.completed_order=k;
    }
    Sum variance;add(variance,r0,e);out.innovation_variance=variance.finish();
    diagnose(out,r,o.residual_tolerance);
    if(out.status==YuleWalkerStatus::success&&(!out.direct_innovation_positive||!out.represented_equations_within_tolerance))
        out.status=YuleWalkerStatus::inaccurate_solution;
    return out;
}

} // namespace control_library

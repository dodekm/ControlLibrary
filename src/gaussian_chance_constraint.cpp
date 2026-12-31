#include <control_library/gaussian_chance_constraint.hpp>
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
using Key=std::uint64_t;
constexpr Key center=Key{1}<<63;
Key raw(double v){
    Key bits{};static_assert(sizeof(v)==sizeof(bits),"Gaussian chance bound requires binary64 storage");
    std::memcpy(&bits,&v,sizeof(bits));return bits;
}
Key lattice_key(double v){
    const Key bits=raw(v),magnitude=bits&~center;
    return bits&center?center-magnitude:center+magnitude;
}
double lattice_number(Key k){
    const Key bits=k<center?(center|(center-k)):k-center;
    double v{};std::memcpy(&v,&bits,sizeof(v));return v;
}
void require_environment(){
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    throw std::runtime_error("Unsupported Gaussian chance bound fast-math build");
#else
    if(!std::numeric_limits<double>::is_iec559||std::numeric_limits<double>::digits!=53||
       raw(1.)!=UINT64_C(0x3ff0000000000000)||raw(-0.)!=center||
       raw(std::numeric_limits<double>::max())!=UINT64_C(0x7fefffffffffffff)||
       raw(std::numeric_limits<double>::denorm_min())!=1U||std::fegetround()!=FE_TONEAREST)
        throw std::runtime_error("Unsupported Gaussian chance bound floating environment");
    std::fexcept_t flags{};
    if(std::fegetexceptflag(&flags,FE_ALL_EXCEPT)!=0)
        throw std::runtime_error("Cannot inspect Gaussian chance bound flags");
    volatile double eta=std::numeric_limits<double>::denorm_min(),one=1.;
    volatile double n=std::numeric_limits<double>::min(),half=.5,half_plus=0x1.0000000000001p-1;
    volatile double half_ulp=0x1p-53,three_quarter_ulp=0x1.8p-53;
    // Volatile computed results must be materialized before restoring flags.
    volatile double p0=eta*one,p1=n*half,p2=n*half_plus;
    volatile double p3=one+half_ulp,p4=one+three_quarter_ulp;
    const bool pass=raw(p0)==1U&&raw(p1)==UINT64_C(0x0008000000000000)&&
        raw(p2)==UINT64_C(0x0008000000000000)&&raw(p3)==UINT64_C(0x3ff0000000000000)&&
        raw(p4)==UINT64_C(0x3ff0000000000001);
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    if(!pass||!restored||std::fegetround()!=FE_TONEAREST)
        throw std::runtime_error("Unsupported detected Gaussian chance bound arithmetic");
#endif
}
void validate(double upper,double variance,double quantile){
    if(!std::isfinite(upper)||!std::isfinite(variance)||variance<0.||
       !std::isfinite(quantile)||quantile<0.)
        throw std::invalid_argument("Gaussian chance bound requires finite limit, nonnegative variance and quantile");
}
void add(Sum& sum,double a,double b,double weight=1.){
    if(a!=0.&&b!=0.&&weight!=0.)sum.add(Sum::split(a),Sum::split(b),weight,false);
}
// Positive sign = strictly feasible; zero = exact equality; negative =
// violation. Sign of b-mu must be resolved BEFORE squaring. Evaluate
// (b-mu)^2-k^2*v as original signed terms, including the three-factor
// term k*k*v, never using a rounded difference or rounded product.
int margin(double mean,double upper,double variance,double quantile){
    if(mean>upper)return -1;
    if(variance==0.||quantile==0.)return mean==upper?0:1;
    if(mean==upper)return -1;
    Sum s;add(s,upper,upper);add(s,mean,mean);add(s,upper,mean,-2.);
    add(s,quantile,quantile,-variance);
    const double f=s.finish_scaled().fraction;
    return (f>0.)-(f<0.);
}
} // namespace

bool gaussian_upper_chance_feasible(double mean,double upper_limit,double variance,double quantile){
    require_environment();validate(upper_limit,variance,quantile);
    if(!std::isfinite(mean))throw std::invalid_argument("Gaussian chance mean must be finite");
    return margin(mean,upper_limit,variance,quantile)>=0;
}
GaussianChanceMeanBound gaussian_upper_chance_mean_bound(double upper_limit,double variance,double quantile){
    require_environment();validate(upper_limit,variance,quantile);
    GaussianChanceMeanBound out;
    // Positive or negative zero is one numerical lattice value.
    if(variance==0.||quantile==0.){
        out.status=GaussianChanceBoundStatus::finite_mean_bound;
        out.maximum_mean=upper_limit==0.?0.:upper_limit;out.exact_boundary=true;return out;
    }
    const double max=std::numeric_limits<double>::max();
    const Key max_key=lattice_key(max);
    const auto compare=[&](double value){++out.comparisons;return margin(value,upper_limit,variance,quantile);};
    const auto finish=[&](Key k,bool equality){
        const double value=lattice_number(k);
        if(k>=max_key||!std::isfinite(value))
            throw std::runtime_error("Gaussian chance bound finite-lattice upper witness is invalid");
        // Verify both selected value and the immediately larger finite value.
        // For a positive margin the real bound is strictly below finite b,
        // hence the selected key must have a finite successor.
        const int chosen=compare(value),next=compare(lattice_number(k+1U));
        if((equality?chosen!=0:chosen<=0)||next>=0)
            throw std::runtime_error("Gaussian chance bound exact adjacent witness failed");
        out.status=GaussianChanceBoundStatus::finite_mean_bound;
        out.maximum_mean=value;out.exact_boundary=equality;return out;
    };
    Key lo=lattice_key(-max),hi=lattice_key(upper_limit);
    const int lower=compare(-max);
    if(lower<0)return out; // No finite mean in [-MAX,MAX] can satisfy it.
    if(lower==0)return finish(lo,true);
    // hi represents b, strictly infeasible for v,k>0; lo is strict feasible.
    if(!(lo<hi))throw std::runtime_error("Gaussian chance bound finite bracket is invalid");
    while(hi-lo>1U){
        if(out.lattice_midpoints>=64U)
            throw std::runtime_error("Gaussian chance bound lattice budget exhausted");
        const Key mid=lo+(hi-lo)/2U;
        ++out.lattice_midpoints;
        const double value=lattice_number(mid);
        if(!std::isfinite(value))throw std::runtime_error("Gaussian chance bound nonfinite bracket midpoint");
        const int c=compare(value);
        if(c==0)return finish(mid,true);
        if(c>0)lo=mid;else hi=mid;
    }
    return finish(lo,false);
}

} // namespace control_library

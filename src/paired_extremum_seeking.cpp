#include <control_library/paired_extremum_seeking.hpp>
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
constexpr Key sign_bit=Key{1}<<63;
Key representation(double x) {
    Key q{};static_assert(sizeof(q)==sizeof(x),"binary64 lattice layout");
    std::memcpy(&q,&x,sizeof(q));return q;
}
// Numeric monotone finite lattice with only one zero key (canonical +0).
Key key(double x) {
    const Key q=representation(x),mag=q&~sign_bit;
    return (q&sign_bit)?sign_bit-mag:sign_bit+mag;
}
double number(Key k) {
    const Key q=k<sign_bit?sign_bit|(sign_bit-k):k-sign_bit;double x{};std::memcpy(&x,&q,sizeof(x));return x;
}
double canonical(double x){return x==0.?0.:x;}
bool supported_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(!std::numeric_limits<double>::is_iec559||std::numeric_limits<double>::digits!=53||
       sizeof(double)!=8||representation(1.)!=0x3ff0000000000000ULL||
       representation(-0.)!=sign_bit||representation(std::numeric_limits<double>::max())!=0x7fefffffffffffffULL||
       representation(std::numeric_limits<double>::denorm_min())!=1U||
       std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t flags{};
    if(std::fegetexceptflag(&flags,FE_ALL_EXCEPT)!=0)return false;
    volatile double m=std::numeric_limits<double>::denorm_min(),one=1.;
    volatile double normal=std::numeric_limits<double>::min(),half=.5;
    volatile double half_plus=0x1.0000000000001p-1,half_ulp=0x1p-53,three_quarter_ulp=0x1.8p-53;
    // Volatile *results* in separate full expressions, before restoring flags.
    volatile double input_probe=m*one;
    volatile double exact_probe=normal*half;
    volatile double inexact_probe=normal*half_plus;
    volatile double tie_probe=one+half_ulp;
    volatile double above_probe=one+three_quarter_ulp;
    const double input=input_probe,exact=exact_probe,inexact=inexact_probe;
    const double tie=tie_probe,above=above_probe;
    const bool pass=representation(input)==1U && representation(exact)==0x0008000000000000ULL &&
                    representation(inexact)==0x0008000000000000ULL &&
                    representation(tie)==0x3ff0000000000000ULL && representation(above)==0x3ff0000000000001ULL;
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    return pass&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}

void require_environment() {
    if(!supported_environment())throw std::runtime_error("Unsupported detected paired extremum seeking floating environment");
}
void validate_options(const PairedExtremumSeekingOptions& o) {
    if(!std::isfinite(o.lower_parameter)||!std::isfinite(o.upper_parameter)||o.lower_parameter>o.upper_parameter||
       !std::isfinite(o.probe_radius)||o.probe_radius<=0.||!std::isfinite(o.adaptation_gain)||o.adaptation_gain<0.||
       !std::isfinite(o.maximum_center_move)||o.maximum_center_move<0.)
        throw std::invalid_argument("Paired extremum seeking requires finite ordered bounds, positive probe radius, nonnegative gain and maximum move");
}
void validate_center(double c,const PairedExtremumSeekingOptions& o) {
    if(!std::isfinite(c)||c<o.lower_parameter||c>o.upper_parameter)
        throw std::invalid_argument("Paired extremum seeking center must be finite and inside parameter bounds");
}
void add(Sum& sum,double a,double b=1.,bool half=false) {
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),1.,half);
}
int sign(Sum& s){const double f=s.finish_scaled().fraction;return f<0.?-1:(f>0.?1:0);}
int compare(Sum sum,double x){add(sum,-x);return sign(sum);}
struct Bracket{double floor,ceil;};
// A comparator returns the exact sign of target minus a represented parameter.
// This search is only admitted when target is inside/inclusive of finite bounds.
template<class Compare> Bracket bracket(double lower,double upper,Compare cmp,std::size_t& count) {
    Key lo=key(lower),hi=key(upper);const int l=cmp(lower),h=cmp(upper);
    if(lo>hi||l<0||h>0)throw std::runtime_error("Paired extremum seeking invalid finite bracket");
    if(l==0)return {number(lo),number(lo)};
    if(h==0)return {number(hi),number(hi)};
    if(lo==hi)throw std::runtime_error("Paired extremum seeking inconsistent singleton bracket");
    while(hi-lo>1U){
        if(count>=64U)throw std::runtime_error("Paired extremum seeking bounded lattice did not close");
        const Key middle=lo+(hi-lo)/2U;const double x=number(middle);++count;
        if(!std::isfinite(x))throw std::runtime_error("Paired extremum seeking nonfinite finite bracket midpoint");
        const int c=cmp(x);if(c==0)return {x,x};if(c>0)lo=middle;else hi=middle;
    }
    const double a=number(lo),b=number(hi);
    if(!std::isfinite(a)||!std::isfinite(b)||!(a<b)||cmp(a)<=0||cmp(b)>=0)
        throw std::runtime_error("Paired extremum seeking failed adjacent endpoint witness");
    return {a,b};
}
struct Neighborhood{double lower,upper;std::size_t lower_checks{0},upper_checks{0};};
// Inward rounding of exact affine radius limits intersected with the finite domain.
// The center is always a known representable member even when no distinct probe fits.
Neighborhood neighborhood(double center,double radius,double lower,double upper) {
    if(radius==0.)return {canonical(center),canonical(center),0,0};
    Neighborhood n{canonical(lower),canonical(upper),0,0};
    Sum left;add(left,center);add(left,-radius);
    Sum right;add(right,center);add(right,radius);
    if(compare(left,lower)>0){
        if(compare(left,center)>0)throw std::runtime_error("Paired extremum seeking lower radius inconsistency");
        n.lower=bracket(lower,center,[&](double v){return compare(left,v);},n.lower_checks).ceil;
    }
    if(compare(right,upper)<0){
        if(compare(right,center)<0)throw std::runtime_error("Paired extremum seeking upper radius inconsistency");
        n.upper=bracket(center,upper,[&](double v){return compare(right,v);},n.upper_checks).floor;
    }
    if(!std::isfinite(n.lower)||!std::isfinite(n.upper)||n.lower<lower||n.upper>upper||n.lower>center||n.upper<center||
       compare(left,n.lower)>0||compare(right,n.upper)<0)
        throw std::runtime_error("Paired extremum seeking radius/domain invariant failed");
    return n;
}

// Exact signed numerator of (c_star - x):
//   (center-x)*(upper_probe-lower_probe)-gain*(upper_cost-lower_cost).
// Denominator is strictly positive; distribute each product over original
// represented operands. A midpoint uses half products of both endpoints.
struct Proposal {
    double center,lo,hi,gain,cost_lo,cost_hi;
    void append_fixed(Sum& s) const {add(s,center,hi);add(s,-center,lo);add(s,-gain,cost_hi);add(s,gain,cost_lo);}
    void append_parameter(Sum& s,double x,bool half=false) const {add(s,-x,hi,half);add(s,x,lo,half);}
    int compare(double x) const {Sum s;append_fixed(s);append_parameter(s,x);return sign(s);}
    int compare_midpoint(double a,double b) const {Sum s;append_fixed(s);append_parameter(s,a,true);append_parameter(s,b,true);return sign(s);}
};
double rounded_proposal(const Proposal& p,double lo,double hi,std::size_t& count) {
    const Bracket b=bracket(lo,hi,[&](double x){return p.compare(x);},count);
    if(b.floor==b.ceil)return b.floor;
    const int c=p.compare_midpoint(b.floor,b.ceil);
    double v=c<0?b.floor:(c>0?b.ceil:((representation(b.floor)&1U)==0?b.floor:b.ceil));
    if(v==0.&&p.compare(0.)<0)v=-0.;
    return v;
}
} // namespace

PairedExtremumSeeker::PairedExtremumSeeker(double center,const PairedExtremumSeekingOptions& o):options_(o) {
    require_environment();validate_options(options_);validate_center(center,options_);center_=center;
}
PairedExtremumProbes PairedExtremumSeeker::evaluate_probes() const {
    const auto n=neighborhood(center_,options_.probe_radius,options_.lower_parameter,options_.upper_parameter);
    return {generation_,iteration_,center_,n.lower,n.upper,n.lower<n.upper,n.lower_checks,n.upper_checks};
}
PairedExtremumProbes PairedExtremumSeeker::probes() const {
    require_environment();return evaluate_probes();
}
PairedExtremumSeekingStep PairedExtremumSeeker::advance(const PairedExtremumProbes& issued,double lower_cost,double upper_cost) {
    require_environment();
    if(!std::isfinite(lower_cost)||!std::isfinite(upper_cost))throw std::invalid_argument("Paired extremum seeking measured costs must be finite");
    const auto actual=evaluate_probes();
    if(issued.generation!=actual.generation||issued.iteration!=actual.iteration||issued.available!=actual.available||
       representation(issued.center)!=representation(actual.center)||representation(issued.lower_probe)!=representation(actual.lower_probe)||
       representation(issued.upper_probe)!=representation(actual.upper_probe))
        throw std::invalid_argument("Paired extremum seeking pair does not match current generation/iteration/coordinates");
    if(!actual.available)throw std::logic_error("Paired extremum seeking no two distinct represented probes within radius");
    if(iteration_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("Paired extremum seeking iteration index exhausted");
    PairedExtremumSeekingStep out;out.probes=actual;
    out.secant_gradient_sign=upper_cost>lower_cost?1:(upper_cost<lower_cost?-1:0);
    const auto n=neighborhood(center_,options_.maximum_center_move,options_.lower_parameter,options_.upper_parameter);
    out.least_allowed_center=n.lower;out.greatest_allowed_center=n.upper;
    out.lower_move_lattice_midpoints=n.lower_checks;out.upper_move_lattice_midpoints=n.upper_checks;
    const Proposal p{center_,actual.lower_probe,actual.upper_probe,options_.adaptation_gain,lower_cost,upper_cost};
    const int low=p.compare(n.lower),high=p.compare(n.upper);
    if(low<0&&high>0)throw std::runtime_error("Paired extremum seeking inconsistent proposal signs");
    if(low<0){out.projection=PairedExtremumProjection::lower;out.next_center=n.lower;}
    else if(high>0){out.projection=PairedExtremumProjection::upper;out.next_center=n.upper;}
    else out.next_center=rounded_proposal(p,n.lower,n.upper,out.proposal_lattice_midpoints);
    if(!std::isfinite(out.next_center)||out.next_center<n.lower||out.next_center>n.upper)
        throw std::runtime_error("Paired extremum seeking finite center proposal not resolved");
    out.center_changed=out.next_center!=center_;
    center_=out.next_center;++iteration_;return out;
}
void PairedExtremumSeeker::reset(double center) {
    require_environment();validate_center(center,options_);
    if(generation_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("Paired extremum seeking reset generation exhausted");
    center_=center;iteration_=0;++generation_;
}

} // namespace control_library

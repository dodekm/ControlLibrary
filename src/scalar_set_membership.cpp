#include <control_library/scalar_set_membership.hpp>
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
// Numeric lattice order, with exactly one zero key (canonical +0).
Key key(double x) {
    const Key q=representation(x),mag=q&~sign_bit;
    return (q&sign_bit)?sign_bit-mag:sign_bit+mag;
}
double number(Key k) {
    const Key q=k<sign_bit?sign_bit|(sign_bit-k):k-sign_bit;
    double x{};std::memcpy(&x,&q,sizeof(x));return x;
}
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
    if(!supported_environment())throw std::runtime_error("Unsupported detected scalar set-membership floating environment or lattice layout");
}
void add_product(Sum& sum,double a,double b) {
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),1.,false);
}
int sign(Sum& sum) {
    const double s=sum.finish_scaled().fraction;
    return s<0.?-1:(s>0.?1:0);
}
void validate_interval(double lo,double hi) {
    if(!std::isfinite(lo)||!std::isfinite(hi)||lo>hi)
        throw std::invalid_argument("Scalar set-membership interval must be finite and ordered");
}
} // namespace

// Exact cross multiplying (a.first-a.second)/a.den and (b.first-b.second)/b.den.
// Denominators are represented positive numbers; no subtraction or multiply is rounded first.
int ScalarSetMembershipEstimator::compare(const Bound& a,const Bound& b) {
    Sum s;
    add_product(s,a.first,b.denominator);
    add_product(s,-a.second,b.denominator);
    add_product(s,-b.first,a.denominator);
    add_product(s,b.second,a.denominator);
    return sign(s);
}
int ScalarSetMembershipEstimator::compare(const Bound& a,double b) {
    Sum s;
    add_product(s,a.first,1.);add_product(s,-a.second,1.);
    add_product(s,-b,a.denominator);
    return sign(s);
}

ScalarSetMembershipEstimator::ScalarSetMembershipEstimator(double prior_lower,double prior_upper) {
    reset(prior_lower,prior_upper);
}
void ScalarSetMembershipEstimator::reset(double prior_lower,double prior_upper) {
    require_environment();validate_interval(prior_lower,prior_upper);
    prior_lower_=prior_lower==0.?0.:prior_lower;
    prior_upper_=prior_upper==0.?0.:prior_upper;
    lower_={prior_lower_,0.,1.,std::nullopt};upper_={prior_upper_,0.,1.,std::nullopt};
    observations_=0;conflict_=ScalarMembershipConflict::none;first_conflict_.reset();
}

ScalarMembershipUpdate ScalarSetMembershipEstimator::observe(const ScalarMembershipObservation& o) {
    require_environment();validate_interval(o.observed_lower,o.observed_upper);
    if(!std::isfinite(o.coefficient)||!std::isfinite(o.intercept))
        throw std::invalid_argument("Scalar set-membership coefficient and intercept must be finite");
    if(observations_==std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Scalar set-membership observation index exhausted");
    ScalarMembershipUpdate out;out.observation_index=observations_;out.conflict=conflict_;
    if(conflict_!=ScalarMembershipConflict::none){++observations_;return out;}
    Bound next_l=lower_,next_u=upper_;
    if(o.coefficient==0.) {
        if(o.intercept<o.observed_lower||o.intercept>o.observed_upper)
            out.conflict=ScalarMembershipConflict::constant_observation;
    } else {
        // Negative slope reverses the observation slab. Normalize signs exactly,
        // without ever forming either boundary numerator in double arithmetic.
        const bool positive=o.coefficient>0.;
        const Bound candidate_l=positive?Bound{o.observed_lower,o.intercept,o.coefficient,observations_}:
            Bound{-o.observed_upper,-o.intercept,-o.coefficient,observations_};
        const Bound candidate_u=positive?Bound{o.observed_upper,o.intercept,o.coefficient,observations_}:
            Bound{-o.observed_lower,-o.intercept,-o.coefficient,observations_};
        out.tightened_lower=compare(candidate_l,lower_)>0;
        out.tightened_upper=compare(candidate_u,upper_)<0;
        if(out.tightened_lower)next_l=candidate_l;
        if(out.tightened_upper)next_u=candidate_u;
        if(compare(next_l,next_u)>0)out.conflict=ScalarMembershipConflict::incompatible_bounds;
    }
    // All potentially unsupported arithmetic and validation is finished before commit.
    lower_=next_l;upper_=next_u;conflict_=out.conflict;
    if(conflict_!=ScalarMembershipConflict::none)first_conflict_=observations_;
    ++observations_;return out;
}

ScalarMembershipEndpoint ScalarSetMembershipEstimator::enclose(const Bound& b,std::size_t& count) const {
    Key lo=key(prior_lower_),hi=key(prior_upper_);
    const int low=compare(b,prior_lower_),high=compare(b,prior_upper_);
    if(lo>hi||low<0||high>0)throw std::runtime_error("Scalar membership exact bound outside prior bracket");
    if(low==0)return {number(lo),number(lo),b.source};
    if(high==0)return {number(hi),number(hi),b.source};
    if(lo==hi)throw std::runtime_error("Scalar membership inconsistent singleton prior");
    // Invariant: finite lo<exact bound<hi. Keys ignore duplicate signed zero.
    while(hi-lo>1U) {
        if(count>=64U)throw std::runtime_error("Scalar membership exact lattice search did not close");
        const Key middle=lo+(hi-lo)/2U;
        const double value=number(middle);
        ++count;
        if(!std::isfinite(value))throw std::runtime_error("Nonfinite scalar membership finite lattice midpoint");
        const int cmp=compare(b,value);
        if(cmp==0)return {value,value,b.source};
        if(cmp>0)lo=middle;else hi=middle;
    }
    const double a=number(lo),c=number(hi);
    if(!std::isfinite(a)||!std::isfinite(c)||!(a<c)||compare(b,a)<=0||compare(b,c)>=0)
        throw std::runtime_error("Scalar membership exact adjacent endpoint witness failed");
    return {a,c,b.source};
}

ScalarMembershipSnapshot ScalarSetMembershipEstimator::snapshot() const {
    require_environment();
    ScalarMembershipSnapshot out;out.observations=observations_;out.conflict=conflict_;
    out.first_conflicting_observation=first_conflict_;out.active_lower_source=lower_.source;
    out.active_upper_source=upper_.source;
    if(conflict_!=ScalarMembershipConflict::none)return out;
    if(compare(lower_,upper_)>0)throw std::runtime_error("Scalar membership unexpected inconsistent active exact bounds");
    out.lower=enclose(lower_,out.lower_lattice_midpoints);out.upper=enclose(upper_,out.upper_lattice_midpoints);
    // The inward enclosures are the exact first and last feasible represented values,
    // if ordered. Real interval emptiness was checked using exact ratios, not this test.
    const double low=out.lower->ceiling,high=out.upper->floor;
    if(low<=high) {
        if(compare(lower_,low)>0||compare(upper_,high)<0||
           compare(upper_,low)<0||compare(lower_,high)>0)
            throw std::runtime_error("Scalar membership represented endpoint failed exact active constraints");
        out.represented=ScalarMembershipRepresentedInterval{low,high};
    }
    return out;
}

} // namespace control_library

#include <control_library/scalar_interval_state_estimator.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <array>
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
    if(!supported_environment())throw std::runtime_error("Unsupported detected scalar interval estimation floating environment or lattice layout");
}
void validate_interval(const ScalarStateInterval& x) {
    if(!std::isfinite(x.lower)||!std::isfinite(x.upper)||x.lower>x.upper)
        throw std::invalid_argument("Scalar state interval must be finite and ordered");
}
void validate_model(const ScalarIntervalModel& m) {
    if(!std::isfinite(m.a)||!std::isfinite(m.b)||!std::isfinite(m.c))
        throw std::invalid_argument("Scalar interval model coefficients must be finite");
    validate_interval(m.process_error);validate_interval(m.measurement_error);
}
ScalarStateInterval canonical_interval(const ScalarStateInterval& x) {
    return {x.lower==0.?0.:x.lower,x.upper==0.?0.:x.upper};
}
struct Product {double a{0.},b{1.};};
// Exactly sum(numerator[i].a*numerator[i].b)/denominator, denominator positive.
// A prediction uses 3 terms; a measurement endpoint uses at most 2.
struct Bound {std::array<Product,3> numerator{};double denominator{1.};};
void add(Sum& s,double a,double b,double c) {
    // Guard zero factors, including signed zeros. At most six terms per compare.
    if(a!=0.&&b!=0.&&c!=0.)s.add(Sum::split(a),Sum::split(b),c,false);
}
int sign(Sum& s) {
    const double x=s.finish_scaled().fraction;
    return x<0.?-1:(x>0.?1:0);
}
int compare(const Bound& a,const Bound& b) {
    Sum s;
    for(const auto& t:a.numerator)add(s,t.a,t.b,b.denominator);
    for(const auto& t:b.numerator)add(s,-t.a,t.b,a.denominator);
    return sign(s);
}
int compare(const Bound& a,double x) {
    Sum s;
    for(const auto& t:a.numerator)add(s,t.a,t.b,1.);
    add(s,-x,a.denominator,1.);
    return sign(s);
}
Bound predicted(double a,double x,double b,double u,double w) {
    return Bound{{Product{a,x},Product{b,u},Product{w,1.}},1.};
}
// Caller chooses the correct noise endpoint before normalizing the sign of c.
Bound observed(double y,double v,double c) {
    if(c>0.)return Bound{{Product{y,1.},Product{-v,1.},Product{}},c};
    return Bound{{Product{-y,1.},Product{v,1.},Product{}},-c};
}
struct Adjacent {double floor,ceiling;};
Adjacent enclose(const Bound& b,std::size_t& count) {
    const double m=std::numeric_limits<double>::max();
    Key lo=key(-m),hi=key(m);
    const int low=compare(b,-m),high=compare(b,m);
    if(low<0||high>0)throw std::runtime_error("Scalar interval bound outside finite lattice");
    if(low==0)return {-m,-m};
    if(high==0)return {m,m};
    while(hi-lo>1U) {
        if(count>=64U)throw std::runtime_error("Scalar interval exact lattice search did not close");
        const Key middle=lo+(hi-lo)/2U;
        const double x=number(middle);++count;
        if(!std::isfinite(x))throw std::runtime_error("Scalar interval nonfinite lattice midpoint");
        const int cmp=compare(b,x);
        if(cmp==0)return {x,x};
        if(cmp>0)lo=middle;else hi=middle;
    }
    const double a=number(lo),c=number(hi);
    if(!std::isfinite(a)||!std::isfinite(c)||!(a<c)||compare(b,a)<=0||compare(b,c)>=0)
        throw std::runtime_error("Scalar interval adjacent endpoint witness failed");
    return {a,c};
}
} // namespace

ScalarIntervalStateEstimator::ScalarIntervalStateEstimator(const ScalarStateInterval& prior,const ScalarIntervalModel& model):model_(model) {
    require_environment();validate_model(model_);validate_interval(prior);
    interval_=canonical_interval(prior);
}

void ScalarIntervalStateEstimator::reset(const ScalarStateInterval& prior) {
    require_environment();validate_interval(prior);
    interval_=canonical_interval(prior);sample_index_=0;first_conflict_.reset();
}

ScalarIntervalUpdate ScalarIntervalStateEstimator::preview(double u,std::optional<double> measurement) const {
    require_environment();
    if(!std::isfinite(u)||(measurement&&!std::isfinite(*measurement)))
        throw std::invalid_argument("Scalar interval estimation input and supplied measurement must be finite");
    ScalarIntervalUpdate out;out.sample_index=sample_index_;
    if(!interval_) {
        out.status=ScalarIntervalStatus::inconsistent;out.previously_inconsistent=true;return out;
    }
    const auto& m=model_;const auto& prior=*interval_;
    // Multiplying by negative a reverses the endpoints, exact before rounding.
    Bound lo=predicted(m.a,m.a<0.?prior.upper:prior.lower,m.b,u,m.process_error.lower);
    Bound hi=predicted(m.a,m.a<0.?prior.lower:prior.upper,m.b,u,m.process_error.upper);
    if(measurement) {
        out.measurement_used=true;const double y=*measurement;
        const auto& v=m.measurement_error;
        if(m.c==0.) {
            if(y<v.lower||y>v.upper) {out.status=ScalarIntervalStatus::inconsistent;return out;}
        } else {
            // v=upper gives the lower x for positive c; negative c reverses.
            const Bound meas_lo=observed(y,m.c>0.?v.upper:v.lower,m.c);
            const Bound meas_hi=observed(y,m.c>0.?v.lower:v.upper,m.c);
            out.tightened_lower=compare(meas_lo,lo)>0;
            out.tightened_upper=compare(meas_hi,hi)<0;
            if(out.tightened_lower)lo=meas_lo;
            if(out.tightened_upper)hi=meas_hi;
        }
    }
    // Exact classification precedes finite range checks (even a huge prediction
    // may be clipped into range or contradicted by the measurement).
    if(compare(lo,hi)>0) {out.status=ScalarIntervalStatus::inconsistent;return out;}
    const double mm=std::numeric_limits<double>::max();
    if(compare(lo,-mm)<0||compare(hi,mm)>0) {
        out.status=ScalarIntervalStatus::no_finite_enclosure;return out;
    }
    const auto lower=enclose(lo,out.lower_lattice_midpoints);
    const auto upper=enclose(hi,out.upper_lattice_midpoints);
    out.enclosure=ScalarStateInterval{lower.floor,upper.ceiling};
    if(lower.ceiling<=upper.floor) {
        if(compare(lo,lower.ceiling)>0||compare(hi,upper.floor)<0||
           compare(hi,lower.ceiling)<0||compare(lo,upper.floor)>0)
            throw std::runtime_error("Scalar interval represented points failed exact active constraints");
        out.represented_points=ScalarStateInterval{lower.ceiling,upper.floor};
    }
    return out;
}

ScalarIntervalUpdate ScalarIntervalStateEstimator::step(double u,std::optional<double> measurement) {
    auto out=preview(u,measurement);
    if(out.status==ScalarIntervalStatus::no_finite_enclosure)return out;
    if(sample_index_==std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Scalar interval transition index exhausted");
    // All validation and exact algebra complete before changing fields.
    if(out.status==ScalarIntervalStatus::inconsistent) {
        if(!first_conflict_)first_conflict_=sample_index_;
        interval_.reset();
    } else interval_=out.enclosure;
    ++sample_index_;out.advanced=true;return out;
}

} // namespace control_library

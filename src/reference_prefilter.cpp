#include <control_library/reference_prefilter.hpp>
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
using I=Eigen::Index;
using Key=std::uint64_t;
using Sum=detail::QuadraticCostAccumulator;
constexpr Key sign_bit=Key{1}<<63;
Key bits(double value) {
    Key q{};static_assert(sizeof(q)==sizeof(value),"binary64 lattice layout");
    std::memcpy(&q,&value,sizeof(q));return q;
}
Key key(double value) {const Key q=bits(value);return (q&sign_bit)?~q:q^sign_bit;}
double number(Key k) {const Key q=(k&sign_bit)?k^sign_bit:~k;double v{};std::memcpy(&v,&q,sizeof(v));return v;}
bool even(double value) {return (bits(value)&1U)==0;}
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
void require_environment() {
    if(!supported_environment())throw std::runtime_error("Unsupported detected reference prefilter floating environment or lattice layout");
}
void append(Sum& sum,const ReferencePrefilterTap& tap,double value,bool half=false) {
    if(value!=0.)sum.add(Sum::split(tap.weight),Sum::split(tap.factor),value,half);
}
Sum::Scaled scaled(Sum sum) {return sum.finish_scaled();}
// Sign of N-D*a, or N-D*(a+b)/2 if midpoint. Every denominator term
// uses the two represented weight factors and the candidate/midpoint endpoint.
int compare(Sum sum,const std::vector<ReferencePrefilterTap>& taps,double a,double b=0.,bool midpoint=false) {
    for(const auto& tap:taps){append(sum,tap,-a,midpoint);if(midpoint)append(sum,tap,-b,true);}
    const double f=sum.finish_scaled().fraction;
    return f<0.?-1:(f>0.?1:0);
}
double round_zero_sign(double value,double sign) {return value==0.?std::copysign(0.,sign):value;}

// Exact RN by a bounded local cell search from a scaled estimate. If the
// estimate does not close within the small local bound, an independent exact
// finite-lattice bracket search still establishes a correctly rounded result.
double rounded_average(const Sum& N,const std::vector<ReferencePrefilterTap>& taps,double denominator_fraction,
    int denominator_exponent,std::size_t local_checks,ReferencePrefilterStep& out) {
    const auto ns=scaled(N);
    if(ns.fraction==0.)return 0.;
    const double lo=out.minimum_active_input,hi=out.maximum_active_input;
    if(local_checks!=0) {
        double q=std::scalbn(ns.fraction/denominator_fraction,ns.exponent-denominator_exponent);
        if(std::isnan(q))throw std::runtime_error("Reference prefilter scaled quotient unavailable");
        q=std::max(lo,std::min(hi,q));
        for(std::size_t i=0;i<local_checks;++i) {
            ++out.rounding_cell_checks;
            const int s=compare(N,taps,q);
            if(s==0)return round_zero_sign(q,ns.fraction);
            const double bound=s>0?hi:lo;
            if(q==bound)break; // Unexpected hull inconsistency; independent bracket validation below.
            const double neighbor=std::nextafter(q,bound);
            if(!std::isfinite(neighbor)||neighbor==q)break;
            const int mid=compare(N,taps,q,neighbor,true);
            if(mid==0)return round_zero_sign(even(q)?q:neighbor,ns.fraction);
            if((s>0&&mid<0)||(s<0&&mid>0))return round_zero_sign(q,ns.fraction);
            q=neighbor;
        }
    }
    out.used_lattice_fallback=true;
    Key low=key(lo),high=key(hi);
    const int lower=compare(N,taps,lo),upper=compare(N,taps,hi);
    if(low>=high||lower<0||upper>0)throw std::runtime_error("Reference prefilter exact convex bracket inconsistency");
    if(lower==0)return round_zero_sign(lo,ns.fraction);
    if(upper==0)return round_zero_sign(hi,ns.fraction);
    // low passes N-D*x>0, high passes N-D*x<0. Both finite ordered
    // keys; width shrinks at least by ceiling half. No division in this path.
    while(high-low>1U) {
        if(out.lattice_midpoints>=64U)throw std::runtime_error("Reference prefilter exact rounding bracket limit");
        const Key middle=low+(high-low)/2U;const double value=number(middle);
        ++out.lattice_midpoints;
        if(!std::isfinite(value))throw std::runtime_error("Reference prefilter nonfinite point inside finite lattice");
        const int s=compare(N,taps,value);
        if(s==0)return round_zero_sign(value,ns.fraction);
        if(s>0)low=middle;else high=middle;
    }
    const double a=number(low),b=number(high);
    if(!(a<b))throw std::runtime_error("Reference prefilter distinct rounding bracket not established");
    const int mid=compare(N,taps,a,b,true);
    return round_zero_sign(mid>0?b:(mid<0?a:(even(a)?a:b)),ns.fraction);
}
} // namespace

std::vector<ReferencePrefilterTap> discrete_reference_shaper_taps(std::size_t lag,double attenuation,ReferenceShaperOrder order) {
    require_environment();
    if(lag==0||!std::isfinite(attenuation)||!(attenuation>0.)||attenuation>1.||
       (order!=ReferenceShaperOrder::zero_vibration&&order!=ReferenceShaperOrder::zero_vibration_derivative))
        throw std::invalid_argument("Invalid discrete reference shaper half-period, attenuation or order");
    if(order==ReferenceShaperOrder::zero_vibration)return {{0,1.,1.},{lag,attenuation,1.}};
    if(lag>std::numeric_limits<std::size_t>::max()/2U)throw std::length_error("Reference shaper doubled lag exceeds size_t");
    return {{0,1.,1.},{lag,2.,attenuation},{2U*lag,attenuation,attenuation}};
}

SampledReferencePrefilter::SampledReferencePrefilter(const std::vector<ReferencePrefilterTap>& taps,const Vector& history,
    const ReferencePrefilterOptions& options) {initialize(taps,&history,0.,options);}
SampledReferencePrefilter::SampledReferencePrefilter(const std::vector<ReferencePrefilterTap>& taps,double initial,
    const ReferencePrefilterOptions& options,ConstantHistoryTag) {initialize(taps,nullptr,initial,options);}
SampledReferencePrefilter SampledReferencePrefilter::constant_prehistory(const std::vector<ReferencePrefilterTap>& taps,
    double initial,const ReferencePrefilterOptions& options) {return SampledReferencePrefilter(taps,initial,options,ConstantHistoryTag{});}
void SampledReferencePrefilter::initialize(const std::vector<ReferencePrefilterTap>& taps,const Vector* history,double initial,
    const ReferencePrefilterOptions& options) {
    require_environment();
    if(!std::isfinite(options.sample_time)||!(options.sample_time>0.)||(!history&&!std::isfinite(initial))||options.maximum_local_rounding_cell_checks>8U)
        throw std::invalid_argument("Reference prefilter sample period, constant prehistory or rounding policy invalid");
    if(taps.size()>options.maximum_taps)throw std::length_error("Reference prefilter tap cap exceeded");
    std::size_t count=0,max_lag=0;
    Sum denominator;
    for(const auto& tap:taps){
        if(!std::isfinite(tap.weight)||!std::isfinite(tap.factor)||tap.weight<0.||tap.factor<0.)
            throw std::invalid_argument("Reference prefilter tap factors must be finite and nonnegative");
        if(tap.delay_samples>options.maximum_delay_samples)throw std::length_error("Reference prefilter lag cap exceeded");
        if(tap.weight==0.||tap.factor==0.)continue;
        ++count;max_lag=std::max(max_lag,tap.delay_samples);append(denominator,tap,1.);
    }
    if(count==0)throw std::invalid_argument("Reference prefilter requires at least one positive tap");
    if(max_lag>static_cast<std::size_t>(std::numeric_limits<I>::max())||max_lag>std::numeric_limits<std::size_t>::max()/sizeof(double))
        throw std::length_error("Reference prefilter delay history exceeds index/byte range");
    if(history&&(static_cast<std::size_t>(history->size())!=max_lag||!history->allFinite()))
        throw std::invalid_argument("Reference prefilter requires exactly D finite chronological prior samples");
    const auto ds=denominator.finish_scaled();
    if(!(ds.fraction>0.)||!std::isfinite(ds.fraction))throw std::runtime_error("Reference prefilter exact positive weight sum unavailable");
    denominator_fraction_=ds.fraction;denominator_exponent_=ds.exponent;
    taps_.reserve(count);for(const auto& tap:taps)if(tap.weight!=0.&&tap.factor!=0.)taps_.push_back(tap);
    delay_=max_lag;sample_time_=options.sample_time;local_checks_=options.maximum_local_rounding_cell_checks;history_.resize(static_cast<I>(delay_));
    if(history)history_=*history;else history_.setConstant(initial);
}
void SampledReferencePrefilter::require_ready() const {
    if(taps_.empty()||!(denominator_fraction_>0.)||static_cast<std::size_t>(history_.size())!=delay_||
       (delay_?cursor_>=delay_:cursor_!=0))throw std::logic_error("Reference prefilter not initialized (possibly moved-from)");
}
double SampledReferencePrefilter::sample(std::size_t lag,double current) const {
    if(lag==0)return current;
    // cursor points to oldest entry/next write. For lag>=1, use the
    // corresponding prior sample without shifting the raw input history.
    const std::size_t index=cursor_>=lag?cursor_-lag:delay_-(lag-cursor_);
    return history_(static_cast<I>(index));
}
ReferencePrefilterStep SampledReferencePrefilter::evaluate(double current) const {
    if(!std::isfinite(current))throw std::invalid_argument("Reference prefilter raw sample must be finite");
    ReferencePrefilterStep r;r.sample_index=sample_index_;
    r.minimum_active_input=r.maximum_active_input=sample(taps_.front().delay_samples,current);
    for(const auto& tap:taps_) {
        const double value=sample(tap.delay_samples,current);
        r.minimum_active_input=std::min(r.minimum_active_input,value);
        r.maximum_active_input=std::max(r.maximum_active_input,value);
    }
    if(r.minimum_active_input==r.maximum_active_input) {
        // Exact constant-input identity; no product accumulation or division.
        r.reference=r.minimum_active_input==0.?0.:r.minimum_active_input;
        return r;
    }
    Sum numerator;
    for(const auto& tap:taps_)append(numerator,tap,sample(tap.delay_samples,current));
    r.reference=rounded_average(numerator,taps_,denominator_fraction_,denominator_exponent_,local_checks_,r);
    if(!std::isfinite(r.reference)||r.reference<r.minimum_active_input||r.reference>r.maximum_active_input)
        throw std::runtime_error("Reference prefilter rounded output outside exact represented convex hull");
    return r;
}
ReferencePrefilterStep SampledReferencePrefilter::preview(double current) const {
    require_environment();require_ready();return evaluate(current);
}
ReferencePrefilterStep SampledReferencePrefilter::step(double current) {
    require_environment();require_ready();
    if(sample_index_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("Reference prefilter sample index exceeds range");
    const auto result=evaluate(current);
    if(delay_) {history_(static_cast<I>(cursor_))=current;++cursor_;if(cursor_==delay_)cursor_=0;}
    ++sample_index_;return result;
}
void SampledReferencePrefilter::reset(const Vector& history) {
    require_environment();require_ready();
    if(static_cast<std::size_t>(history.size())!=delay_||!history.allFinite())
        throw std::invalid_argument("Reference prefilter reset history must contain exactly D finite samples");
    Vector next=history;history_.swap(next);cursor_=0;sample_index_=0;
}
void SampledReferencePrefilter::reset_constant_prehistory(double initial) {
    require_environment();require_ready();
    if(!std::isfinite(initial))throw std::invalid_argument("Reference prefilter reset reference must be finite");
    history_.setConstant(initial);cursor_=0;sample_index_=0;
}

} // namespace control_library

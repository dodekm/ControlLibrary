#include <control_library/hampel_filter.hpp>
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
Key representation(double x) {
    Key q{};static_assert(sizeof(q)==sizeof(x),"binary64 layout");std::memcpy(&q,&x,sizeof(q));return q;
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
    if(!supported_environment())throw std::runtime_error("Unsupported detected Hampel filter floating environment");
}
void validate_options(const HampelFilterOptions& o,std::size_t max_vector) {
    if(o.window_samples<3U||o.window_samples%2U==0||!std::isfinite(o.threshold_multiplier)||o.threshold_multiplier<0.||
       !std::isfinite(o.absolute_threshold_floor)||o.absolute_threshold_floor<0.)
        throw std::invalid_argument("Hampel filter requires odd window >=3, finite nonnegative multiplier and threshold floor");
    if(o.window_samples>o.maximum_window_samples||o.window_samples>max_vector||
       o.window_samples>(std::numeric_limits<std::size_t>::max()/sizeof(double)+1U)/2U)
        throw std::length_error("Hampel filter window exceeds configured or representable phase/workspace storage");
}
void validate_sample(double x) {
    if(!std::isfinite(x))throw std::invalid_argument("Hampel filter raw sample/history must be finite");
}
double canonical(double x){return x==0.?0.:x;}
void add(Sum& sum,double x,double weight=1.) {
    if(x!=0.&&weight!=0.)sum.add(Sum::split(x),Sum::split(1.),weight,false);
}
int sign(Sum& sum){const double f=sum.finish_scaled().fraction;return f<0.?-1:(f>0.?1:0);}
// Signed weighted exact |a-b|, never forming the difference or product first.
void append_deviation(Sum& sum,double a,double b,double weight=1.) {
    if(a>=b){add(sum,a,weight);add(sum,-b,weight);}
    else{add(sum,b,weight);add(sum,-a,weight);}
}
// For left<=median<=right, sign of (median-left)-(right-median).
// Equality takes the left element, deterministically at numeric value ties.
bool take_left(double median,double left,double right) {
    Sum s;add(s,median);add(s,median);add(s,-left);add(s,-right);return sign(s)<=0;
}
} // namespace

SampledHampelFilter::SampledHampelFilter(const std::vector<double>& history,const HampelFilterOptions& o):options_(o) {
    require_environment();validate_options(options_,scratch_.max_size());
    if(history.size()!=options_.window_samples-1U)throw std::invalid_argument("Hampel filter history must contain N-1 prior raw samples");
    for(double x:history)validate_sample(x);
    history_=history;scratch_.resize(options_.window_samples);
}
SampledHampelFilter::SampledHampelFilter(double initial,const HampelFilterOptions& o,ConstantHistoryTag):options_(o) {
    require_environment();validate_options(options_,scratch_.max_size());validate_sample(initial);
    history_.assign(options_.window_samples-1U,initial);scratch_.resize(options_.window_samples);
}
SampledHampelFilter SampledHampelFilter::constant_prehistory(double initial,const HampelFilterOptions& o) {
    return SampledHampelFilter(initial,o,ConstantHistoryTag{});
}
void SampledHampelFilter::require_ready() const {
    if(history_.size()<2U||scratch_.size()!=history_.size()+1U||cursor_>=history_.size())
        throw std::logic_error("Moved-from or uninitialized Hampel filter");
}
HampelFilterStep SampledHampelFilter::evaluate(double sample) const {
    validate_sample(sample);HampelFilterStep out;out.sample_index=sample_index_;
    // The full raw window membership is the ring plus current sample. Order in
    // scratch is immaterial to its median/MAD; no replaced value enters the ring.
    std::copy(history_.begin(),history_.end(),scratch_.begin());scratch_.back()=sample;
    std::sort(scratch_.begin(),scratch_.end());
    const std::size_t rank=scratch_.size()/2U;out.median=canonical(scratch_[rank]);
    // The center deviation is zero. Merge r further smallest deviations from
    // the two sorted outward sequences to reach their rank-r median.
    std::size_t left_count=0,right_count=0;double anchor=out.median;
    for(std::size_t j=0;j<rank;++j){
        if(left_count==rank)anchor=scratch_[rank+1U+right_count++];
        else if(right_count==rank)anchor=scratch_[rank-1U-left_count++];
        else{
            const double left=scratch_[rank-1U-left_count],right=scratch_[rank+1U+right_count];
            ++out.deviation_merge_comparisons;
            if(take_left(out.median,left,right)){anchor=left;++left_count;}
            else{anchor=right;++right_count;}
        }
    }
    // Preserve all original operands for exact threshold and replacement signs.
    Sum mad;append_deviation(mad,anchor,out.median);
    Sum deviation;append_deviation(deviation,sample,out.median);
    Sum scale;append_deviation(scale,anchor,out.median,options_.threshold_multiplier);
    Sum sf=scale;add(sf,-options_.absolute_threshold_floor);out.floor_active=sign(sf)<0;
    Sum df=deviation;add(df,-options_.absolute_threshold_floor);
    Sum ds=deviation;append_deviation(ds,anchor,out.median,-options_.threshold_multiplier);
    out.replaced=sign(df)>0&&sign(ds)>0;
    out.median_absolute_deviation=mad.finish();out.absolute_deviation=deviation.finish();
    out.threshold=out.floor_active?canonical(options_.absolute_threshold_floor):scale.finish();
    out.filtered_sample=out.replaced?out.median:sample;
    out.finite_deviation=std::isfinite(out.absolute_deviation);out.finite_threshold=std::isfinite(out.threshold);
    // Odd median property: at least r+1 samples on the same side as the nearer
    // finite domain endpoint have deviations <=M. Thus MAD itself is finite.
    if(!std::isfinite(out.median_absolute_deviation)||out.median_absolute_deviation<0.||
       std::isnan(out.absolute_deviation)||out.absolute_deviation<0.||std::isnan(out.threshold)||out.threshold<0.||
       !std::isfinite(out.filtered_sample))throw std::runtime_error("Hampel filter unresolved nonnegative exact diagnostic");
    return out;
}
HampelFilterStep SampledHampelFilter::preview(double sample) const {
    require_ready();require_environment();return evaluate(sample);
}
HampelFilterStep SampledHampelFilter::step(double sample) {
    require_ready();require_environment();
    if(sample_index_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("Hampel filter sample index exhausted");
    const auto out=evaluate(sample);history_[cursor_]=sample;++sample_index_;if(++cursor_==history_.size())cursor_=0;
    return out;
}
void SampledHampelFilter::reset(const std::vector<double>& history) {
    require_ready();require_environment();
    if(history.size()!=history_.size())throw std::invalid_argument("Hampel filter reset must preserve raw history length");
    for(double x:history)validate_sample(x);
    std::copy(history.begin(),history.end(),history_.begin());cursor_=sample_index_=0;
}
void SampledHampelFilter::reset_constant(double initial) {
    require_ready();require_environment();validate_sample(initial);std::fill(history_.begin(),history_.end(),initial);cursor_=sample_index_=0;
}

} // namespace control_library

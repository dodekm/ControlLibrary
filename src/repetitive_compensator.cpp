#include <control_library/repetitive_compensator.hpp>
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
    Key q{};static_assert(sizeof(q)==sizeof(x),"binary64 layout");
    std::memcpy(&q,&x,sizeof(q));return q;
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
    if(!supported_environment())throw std::runtime_error("Unsupported detected repetitive compensator floating environment");
}
void validate_options(const RepetitiveCompensatorOptions& o) {
    if(!std::isfinite(o.forgetting_factor)||o.forgetting_factor<0.||o.forgetting_factor>1.||
       !std::isfinite(o.learning_gain)||!std::isfinite(o.lower_correction)||!std::isfinite(o.upper_correction)||
       o.lower_correction>o.upper_correction)
        throw std::invalid_argument("Repetitive compensation requires q in [0,1], finite learning gain and finite ordered bounds");
}
void validate_period(std::size_t n,std::size_t vector_max,const RepetitiveCompensatorOptions& o) {
    if(n==0)throw std::invalid_argument("Repetitive compensation period must contain at least one phase");
    if(n>o.maximum_period_samples||n>vector_max||n>std::numeric_limits<std::size_t>::max()/sizeof(double))
        throw std::length_error("Repetitive compensation phase memory exceeds configured or representable size");
}
void validate_value(double value,const RepetitiveCompensatorOptions& o) {
    if(!std::isfinite(value)||value<o.lower_correction||value>o.upper_correction)
        throw std::invalid_argument("Repetitive compensator initial phase value must be finite and within bounds");
}
void add_product(Sum& sum,double a,double b) {
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),1.,false);
}
int compare(Sum sum,double boundary) {
    add_product(sum,-boundary,1.);const double f=sum.finish_scaled().fraction;
    return f<0.?-1:(f>0.?1:0);
}
} // namespace

SampledRepetitiveCompensator::SampledRepetitiveCompensator(const std::vector<double>& initial,
    const RepetitiveCompensatorOptions& options):options_(options) {
    require_environment();validate_options(options_);validate_period(initial.size(),memory_.max_size(),options_);
    for(double value:initial)validate_value(value,options_);
    memory_=initial;
}
SampledRepetitiveCompensator::SampledRepetitiveCompensator(std::size_t period,double value,
    const RepetitiveCompensatorOptions& options,ConstantInitializationTag):options_(options) {
    require_environment();validate_options(options_);validate_period(period,memory_.max_size(),options_);validate_value(value,options_);
    memory_.assign(period,value);
}
SampledRepetitiveCompensator SampledRepetitiveCompensator::constant_initialization(std::size_t period,double value,
    const RepetitiveCompensatorOptions& options) {
    return SampledRepetitiveCompensator(period,value,options,ConstantInitializationTag{});
}
void SampledRepetitiveCompensator::require_ready() const {
    if(memory_.empty()||phase_index_>=memory_.size())throw std::logic_error("Moved-from or uninitialized repetitive compensator");
}
double SampledRepetitiveCompensator::current_correction() const {
    require_ready();return memory_[phase_index_];
}
RepetitiveCompensatorStep SampledRepetitiveCompensator::evaluate(double error) const {
    if(!std::isfinite(error))throw std::invalid_argument("Repetitive compensator error must be finite");
    RepetitiveCompensatorStep out;
    out.sample_index=sample_index_;out.phase_index=phase_index_;out.current_correction=memory_[phase_index_];
    // q*c[k] + ell*e[k], using original represented product factors even if
    // a product or a partial sum is outside standalone finite binary64 range.
    Sum sum;add_product(sum,options_.forgetting_factor,out.current_correction);add_product(sum,options_.learning_gain,error);
    const int lower=compare(sum,options_.lower_correction),upper=compare(sum,options_.upper_correction);
    if(lower<0&&upper>0)throw std::runtime_error("Repetitive compensation inconsistent exact clip comparisons");
    out.unconstrained_correction=sum.finish();
    if(lower<0){out.clip=RepetitiveCorrectionClip::lower;out.scheduled_correction=options_.lower_correction;}
    else if(upper>0){out.clip=RepetitiveCorrectionClip::upper;out.scheduled_correction=options_.upper_correction;}
    else {out.scheduled_correction=out.unconstrained_correction;}
    // A real in-range sum rounded RN remains between represented bounds. Any
    // violated invariant fails closed before touching phase memory.
    if(std::isnan(out.unconstrained_correction)||!std::isfinite(out.scheduled_correction)||
       out.scheduled_correction<options_.lower_correction||out.scheduled_correction>options_.upper_correction)
        throw std::runtime_error("Repetitive compensation finite bounded update was not resolved");
    return out;
}
RepetitiveCompensatorStep SampledRepetitiveCompensator::preview(double error) const {
    require_ready();require_environment();return evaluate(error);
}
RepetitiveCompensatorStep SampledRepetitiveCompensator::advance(double error) {
    require_ready();require_environment();
    if(sample_index_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("Repetitive compensator sample index exhausted");
    const auto out=evaluate(error);
    memory_[phase_index_]=out.scheduled_correction;
    ++sample_index_;if(++phase_index_==memory_.size())phase_index_=0;
    return out;
}
void SampledRepetitiveCompensator::reset(const std::vector<double>& initial) {
    require_ready();require_environment();
    if(initial.size()!=memory_.size())throw std::invalid_argument("Repetitive compensator reset must preserve period length");
    for(double value:initial)validate_value(value,options_);
    std::copy(initial.begin(),initial.end(),memory_.begin());sample_index_=phase_index_=0;
}
void SampledRepetitiveCompensator::reset_constant(double value) {
    require_ready();require_environment();validate_value(value,options_);
    std::fill(memory_.begin(),memory_.end(),value);sample_index_=phase_index_=0;
}

} // namespace control_library

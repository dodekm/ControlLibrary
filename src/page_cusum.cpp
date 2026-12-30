#include <control_library/page_cusum.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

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
    if(!supported_environment())throw std::runtime_error("Unsupported detected Page CUSUM floating environment");
}
void validate_options(const PageCusumOptions& o) {
    if(!std::isfinite(o.baseline)||!std::isfinite(o.upward_allowance)||!std::isfinite(o.downward_allowance)||
       !std::isfinite(o.upward_threshold)||!std::isfinite(o.downward_threshold)||o.upward_allowance<0.||
       o.downward_allowance<0.||o.upward_threshold<=0.||o.downward_threshold<=0.)
        throw std::invalid_argument("Page CUSUM requires finite baseline, nonnegative allowances and positive thresholds");
}
void add(Sum& sum,double x) {
    if(x!=0.)sum.add(Sum::split(x),Sum::split(1.),1.,false);
}
Sum::Scaled leading(Sum sum) {return sum.finish_scaled();}
// Do not round a residual before adding it. Do not compare rounded displays
// against the threshold. Only copies are destructively finalized for diagnostics.
PageCusumStatistic update(Sum& state,double first,double second,double allowance,double threshold) {
    add(state,first);add(state,second);add(state,-allowance);
    const auto q=leading(state);
    if(q.fraction<=0.) {state=Sum{};return {};}
    Sum comparison=state;add(comparison,-threshold);
    const bool crosses=comparison.finish_scaled().fraction>=0.;
    Sum display=state;
    return {display.finish(),q.fraction,q.exponent,crosses};
}
} // namespace

// Each accumulator has at most three terms per consumed sample, plus one
// threshold term in a temporary comparison. The size_t sample-count guard and
// reset-to-zero accounting bound these nonnegative magnitude sums far below the
// shared triple-product accumulator range, even with arbitrarily long cancellation.
struct PageCusumDetector::State {
    Sum upward,downward;
    PageCusumResult last;
};
PageCusumDetector::PageCusumDetector(const PageCusumOptions& o):options_(o) {
    require_environment();validate_options(options_);state_=std::make_unique<State>();
}
PageCusumDetector::~PageCusumDetector()=default;
PageCusumDetector::PageCusumDetector(const PageCusumDetector& other):options_(other.options_) {
    other.require_ready();state_=std::make_unique<State>(*other.state_);
}
PageCusumDetector& PageCusumDetector::operator=(const PageCusumDetector& other) {
    if(this!=&other){PageCusumDetector fresh(other);*this=std::move(fresh);}return *this;
}
PageCusumDetector::PageCusumDetector(PageCusumDetector&& other) noexcept=default;
PageCusumDetector& PageCusumDetector::operator=(PageCusumDetector&& other) noexcept=default;
void PageCusumDetector::require_ready() const {
    if(!state_)throw std::logic_error("Moved-from Page CUSUM detector");
}
PageCusumResult PageCusumDetector::snapshot() const {
    require_ready();auto out=state_->last;out.consumed=false;return out;
}
void PageCusumDetector::reset() {
    require_ready();require_environment();*state_=State{};
}
PageCusumResult PageCusumDetector::step(double observation) {
    require_ready();require_environment();
    if(!std::isfinite(observation))throw std::invalid_argument("Page CUSUM observation must be finite");
    if(state_->last.alarm!=PageCusumAlarm::none)return snapshot();
    const std::size_t count=state_->last.observations;
    if(count==std::numeric_limits<std::size_t>::max())throw std::overflow_error("Page CUSUM observation index exhausted");
    State next=*state_;
    auto& out=next.last;
    out.upward=update(next.upward,observation,-options_.baseline,options_.upward_allowance,options_.upward_threshold);
    out.downward=update(next.downward,options_.baseline,-observation,options_.downward_allowance,options_.downward_threshold);
    out.consumed=true;out.observations=count+1;
    // Prior statistics were strictly below thresholds. With nonnegative
    // allowances the two signed increments cannot both be positive.
    if(out.upward.reaches_threshold&&out.downward.reaches_threshold)
        throw std::runtime_error("Page CUSUM unexpected simultaneous first crossing");
    if(out.upward.reaches_threshold||out.downward.reaches_threshold){
        out.alarm=out.upward.reaches_threshold?PageCusumAlarm::upward:PageCusumAlarm::downward;
        out.first_alarm_observation=count;
    }
    *state_=next;return out;
}

} // namespace control_library

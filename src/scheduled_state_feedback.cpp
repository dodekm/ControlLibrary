#include <control_library/scheduled_state_feedback.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using Index=Eigen::Index;
static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559&&
              std::numeric_limits<double>::radix==2&&std::numeric_limits<double>::digits==53,
              "Scheduled state feedback exact products require IEC 559 binary64");
void require_environment(){
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    throw std::runtime_error("Scheduled state feedback requires nearest/gradual binary64 arithmetic");
#else
    if(std::fegetround()!=FE_TONEAREST)
        throw std::runtime_error("Scheduled state feedback requires nearest/gradual binary64 arithmetic");
    std::fexcept_t saved{};
    if(std::fegetexceptflag(&saved,FE_ALL_EXCEPT)!=0)throw std::runtime_error("Unable to check floating environment");
    volatile double tiny=std::numeric_limits<double>::denorm_min(),one_value=1.,normal=std::numeric_limits<double>::min(),half=.5;
    volatile double minus_one=-1.,delta=0x1.8p-53,minus_delta=-0x1.8p-53;
    volatile double half_ulp=0x1p-53,minus_half_ulp=-0x1p-53,half_plus=0x1.0000000000001p-1;
    // Force every probe arithmetic operation into a sequenced volatile store.
    // Nonvolatile results may be evaluated after fesetexceptflag by an
    // optimizing compiler, leaking underflow/inexact after restoration.
    volatile double probe_input=tiny*one_value,probe_output=normal*half;
    volatile double probe_pos=one_value+delta,probe_neg=minus_one+minus_delta;
    volatile double probe_tie_pos=one_value+half_ulp,probe_tie_neg=minus_one+minus_half_ulp;
    volatile double probe_tie_subnormal=normal*half_plus;
    const double input=probe_input,output=probe_output,pos=probe_pos,neg=probe_neg;
    const double tie_pos=probe_tie_pos,tie_neg=probe_tie_neg,tie_subnormal=probe_tie_subnormal;
    const double want_input=std::numeric_limits<double>::denorm_min(),want_output=0x1p-1023;
    const double want_pos=0x1.0000000000001p0,want_neg=-0x1.0000000000001p0,one_up=1.,one_down=-1.;
    const bool ok=std::memcmp(&input,&want_input,sizeof(double))==0&&
                  std::memcmp(&output,&want_output,sizeof(double))==0&&
                  std::memcmp(&pos,&want_pos,sizeof(double))==0&&
                  std::memcmp(&neg,&want_neg,sizeof(double))==0&&
                  std::memcmp(&tie_pos,&one_up,sizeof(double))==0&&
                  std::memcmp(&tie_neg,&one_down,sizeof(double))==0&&
                  std::memcmp(&tie_subnormal,&want_output,sizeof(double))==0;
    const bool restored=std::fesetexceptflag(&saved,FE_ALL_EXCEPT)==0;
    if(!ok||!restored||std::fegetround()!=FE_TONEAREST)
        throw std::runtime_error("Scheduled state feedback requires nearest/gradual binary64 arithmetic");
#endif
}
void term(Sum& sum,double a,double b,double sign){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
} // namespace

ScheduledStateFeedback::ScheduledStateFeedback(Vector knots,std::vector<Matrix> gains,std::vector<Vector> biases)
    :knots_(std::move(knots)),gains_(std::move(gains)),biases_(std::move(biases)){
    require_environment();
    const Index count=knots_.size();
    if(count<=0||!knots_.allFinite()||gains_.size()!=static_cast<std::size_t>(count)||
       (!biases_.empty()&&biases_.size()!=gains_.size()))
        throw std::invalid_argument("Schedule requires finite knots and one gain/bias per knot");
    const Index m=gains_.front().rows(),n=gains_.front().cols();
    if(m<=0||n<=0)throw std::invalid_argument("Scheduled gain must be nonempty");
    for(Index i=0;i<count;++i){
        const auto j=static_cast<std::size_t>(i);
        if((i&&!(knots_(i)>knots_(i-1)))||gains_[j].rows()!=m||gains_[j].cols()!=n||!gains_[j].allFinite()||
            (!biases_.empty()&&(biases_[j].size()!=m||!biases_[j].allFinite())))
            throw std::invalid_argument("Invalid schedule knot order or gain/bias dimensions or values");
    }
    widths_.reserve(static_cast<std::size_t>(count-1));
    for(Index i=1;i<count;++i){
        Sum h;term(h,knots_(i),1.,1.);term(h,knots_(i-1),1.,-1.);
        const auto exact=h.finish_scaled();
        if(!(exact.fraction>0.))throw std::runtime_error("Schedule interval width unresolved");
        // Store an ordinary width only when scaled conversion can stay finite;
        // the scaled representation also handles widths wider than DBL_MAX.
        const double ordinary=exact.exponent<=std::numeric_limits<double>::max_exponent?
            std::scalbn(exact.fraction,exact.exponent):0.;
        widths_.push_back({exact.fraction,exact.exponent,std::isfinite(ordinary)?ordinary:0.});
    }
}
ScheduledStateFeedback::Location ScheduledStateFeedback::locate(double parameter,ScheduleBoundary boundary) const {
    if(!std::isfinite(parameter))throw std::invalid_argument("Schedule parameter must be finite");
    if(boundary!=ScheduleBoundary::reject&&boundary!=ScheduleBoundary::clamp)
        throw std::invalid_argument("Unknown schedule boundary policy");
    if(knots_.size()==0||gains_.empty())throw std::logic_error("Cannot query a moved-from schedule");
    const Index last=knots_.size()-1;
    if(parameter<knots_(0)||parameter>knots_(last)){
        if(boundary==ScheduleBoundary::reject)throw std::out_of_range("Schedule parameter outside closed knot interval");
        const Index i=parameter<knots_(0)?0:last;
        return {i,i,knots_(i),0.,true,false,false};
    }
    const double* it=std::lower_bound(knots_.data(),knots_.data()+knots_.size(),parameter);
    const Index upper=static_cast<Index>(it-knots_.data());
    if(*it==parameter)return {upper,upper,parameter,0.,false,false,false};
    const Index lower=upper-1;
    const auto& width=widths_[static_cast<std::size_t>(lower)];
    Location loc{lower,upper,parameter,0.,false,false,false};
    // Smallest distance and its own ratio, not 1 - a rounded weight. Only
    // normal ratios take the ordinary path; extreme coordinates and weights
    // fall back to exact represented barycentric products.
    if(width.ordinary>0.){
        const double lo=parameter-knots_(lower),hi=knots_(upper)-parameter;
        if(std::isfinite(lo)&&std::isfinite(hi)&&lo>0.&&hi>0.){
            loc.reverse=hi<lo;
            loc.weight=(loc.reverse?hi:lo)/width.ordinary;
            loc.ordinary=std::isnormal(loc.weight)&&loc.weight<=.5;
        }
    }
    return loc;
}
double ScheduledStateFeedback::interpolate(const Location& loc,double left,double right) const {
    if(loc.lower==loc.upper||left==right)return left;
    const auto bound=[&](double value){return std::max(std::min(left,right),std::min(std::max(left,right),value));};
    // No opposing-sign cancellation, nonfinite difference or tiny rounded
    // branch parameter in this ordinary anchored path. Return an interior
    // normal result; use exact barycentric numerator near gradual underflow.
    if(loc.ordinary&&(left==0.||right==0.||std::signbit(left)==std::signbit(right))){
        const double start=loc.reverse?right:left,finish=loc.reverse?left:right;
        const double value=std::fma(loc.weight,finish-start,start);
        if(std::isnormal(value))return bound(value);
    }
    // Numerator = (upper-x)*left + (x-lower)*right. Expand original
    // represented input products before summing, so neither the interval
    // width nor a floating theta need be representable. In particular
    // x inside [-DBL_MAX,DBL_MAX] and y=x cannot lose a tiny x in a
    // rounded theta=1/2. finish_scaled() retains the exact sign and one
    // rounded normalized mantissa; the subsequent quotient is approximate.
    Sum weighted;
    const double a=knots_(loc.lower),b=knots_(loc.upper),x=loc.parameter;
    term(weighted,b,left,1.);term(weighted,x,left,-1.);
    term(weighted,x,right,1.);term(weighted,a,right,-1.);
    const auto num=weighted.finish_scaled();
    if(num.fraction==0.)return bound(0.);
    const auto& den=widths_[static_cast<std::size_t>(loc.lower)];
    const double value=std::scalbn(num.fraction/den.fraction,num.exponent-den.exponent);
    if(std::isnan(value))throw std::runtime_error("Scheduled interpolation quotient unresolved");
    // The exact convex combination is finite and inside this interval;
    // a final approximation just beyond its bounds is clipped to the bound.
    return bound(value);
}
ScheduledFeedbackPoint ScheduledStateFeedback::evaluate(double parameter,ScheduleBoundary boundary) const {
    require_environment();
    const auto loc=locate(parameter,boundary);
    const auto i=static_cast<std::size_t>(loc.lower),j=static_cast<std::size_t>(loc.upper);
    ScheduledFeedbackPoint out;
    out.parameter_used=loc.parameter;out.lower_knot=loc.lower;out.upper_knot=loc.upper;out.clamped=loc.clamped;
    if(i==j){
        out.K=gains_[i];
        out.bias=biases_.empty()?Vector::Zero(input_dimension()):biases_[i];
        return out;
    }
    out.K.resize(input_dimension(),state_dimension());out.bias.resize(input_dimension());
    for(Index k=0;k<state_dimension();++k)for(Index r=0;r<input_dimension();++r)
        out.K(r,k)=interpolate(loc,gains_[i](r,k),gains_[j](r,k));
    for(Index r=0;r<input_dimension();++r)
        out.bias(r)=biases_.empty()?0.:interpolate(loc,biases_[i](r),biases_[j](r));
    return out;
}
Vector ScheduledStateFeedback::control(double parameter,const Vector& state,ScheduleBoundary boundary) const {
    require_environment();
    if(state.size()!=state_dimension()||!state.allFinite())throw std::invalid_argument("Scheduled state has wrong dimension or nonfinite entries");
    const auto loc=locate(parameter,boundary);
    const auto i=static_cast<std::size_t>(loc.lower),j=static_cast<std::size_t>(loc.upper);
    Vector out(input_dimension());
    // No temporary m-by-n gain allocation. Apply exactly the same represented
    // coefficients as evaluate(); signed products and bias summed once per
    // row to avoid cancellation/overflow in intermediate ordinary dot products.
    for(Index r=0;r<input_dimension();++r){
        Sum command;
        if(!biases_.empty()){
            const double b=interpolate(loc,biases_[i](r),biases_[j](r));
            term(command,b,1.,1.);
        }
        for(Index k=0;k<state_dimension();++k){
            const double g=interpolate(loc,gains_[i](r,k),gains_[j](r,k));
            term(command,g,state(k),-1.);
        }
        out(r)=command.finish();
        if(!std::isfinite(out(r)))throw std::overflow_error("Scheduled control rounded outside finite binary64 range");
    }
    return out;
}

} // namespace control_library

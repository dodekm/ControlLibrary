#include <control_library/capped_simplex_projection.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr auto absent=std::numeric_limits<std::size_t>::max();

Scaled split(double x) {
    int e=0;const double f=std::frexp(x,&e);return {f,e};
}
Scaled negate(Scaled a){return {-a.fraction,a.exponent};}
Scaled positive(Scaled a){return {std::abs(a.fraction),a.exponent};}
Scaled add(Scaled a,Scaled b) {
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    const int e=std::max(a.exponent,b.exponent);
    auto c=split(std::scalbn(a.fraction,a.exponent-e)+std::scalbn(b.fraction,b.exponent-e));
    if(c.fraction!=0.)c.exponent+=e;
    return c;
}
Scaled product(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return {};
    auto c=split(a.fraction*b.fraction);c.exponent+=a.exponent+b.exponent;return c;
}
Scaled quotient(Scaled a,Scaled b) {
    if(a.fraction==0.)return {};
    auto c=split(a.fraction/b.fraction);c.exponent+=a.exponent-b.exponent;return c;
}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
int sign(Scaled a){return(a.fraction>0.)-(a.fraction<0.);}
int order_positive(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return sign(a)-sign(b);
    if(a.exponent!=b.exponent)return a.exponent>b.exponent?1:-1;
    return(a.fraction>b.fraction)-(a.fraction<b.fraction);
}
// Reliable order for already-rounded scaled endpoints, 0 means uncertain.
int estimated_order(Scaled a,Scaled b) {
    if(sign(a)!=sign(b))return sign(a)>sign(b)?1:-1;
    if(a.fraction==0.)return 0;
    // Normalized binary significands differ by at least a factor two
    // when their exponents are more than one apart. For adjacent
    // exponents, the sole power-of-two normalization is exactly /2.
    if(a.exponent>b.exponent+1)return sign(a);
    if(b.exponent>a.exponent+1)return -sign(a);
    const int e=std::max(a.exponent,b.exponent);
    const double x=a.exponent==e?a.fraction:.5*a.fraction;
    const double y=b.exponent==e?b.fraction:.5*b.fraction;
    const double error=32.*eps*std::max(std::abs(x),std::abs(y));
    return x-y>error?1:(y-x>error?-1:0);
}
void add_value(Sum& sum,double x,double coefficient=1.) {
    sum.add(Sum::split(x),Sum::split(1.),coefficient,false);
}

Scaled mass_delta(const Vector& x,double mass) {
    Sum sum;add_value(sum,mass);
    for(Eigen::Index i=0;i<x.size();++i)add_value(sum,x(i),-1.);
    return sum.finish_scaled();
}
bool mass_certificate(const Vector& x,double mass,Scaled delta,const CappedSimplexProjectionOptions& o) {
    if(delta.fraction==0.)return true;
    const auto tolerance=add(split(o.mass_absolute_tolerance),
        product(split(o.mass_relative_tolerance),split(mass)));
    if(tolerance.fraction==0.)return false;
    const int estimate=estimated_order(positive(delta),tolerance);
    if(estimate!=0)return estimate<0;
    // Exact comparison when the rounded residual quotient/tolerance ties.
    Sum margin;
    const double direction=delta.fraction>0.?1.:-1.;
    add_value(margin,mass,direction);
    for(Eigen::Index i=0;i<x.size();++i)add_value(margin,x(i),-direction);
    add_value(margin,o.mass_absolute_tolerance,-1.);
    margin.add(Sum::split(mass),Sum::split(o.mass_relative_tolerance),-1.,false);
    return margin.finish_scaled().fraction<=0.;
}

struct Data {
    const Vector& v;const Vector& w;const Vector& lo;const Vector& hi;
    double mass;const CappedSimplexProjectionOptions& options;
};
struct Event {
    Eigen::Index i;double bound;bool enter;Scaled lambda;
};
void event_terms(Sum& sum,const Data& d,const Event& e,double side) {
    const auto wf=Sum::split(d.w(e.i));
    sum.add(wf,Sum::split(d.v(e.i)),side,false);
    sum.add(wf,Sum::split(e.bound),-side,false);
}
Event event(const Data& d,Eigen::Index i,double bound,bool enter) {
    Event e{i,bound,enter,{}};
    // Ordinary subtraction is well conditioned or exact when nearby.
    // Products use a separate exponent to avoid raw intermediate overflow.
    const double delta=d.v(i)-bound;
    if(std::isfinite(delta))e.lambda=product(split(delta),split(d.w(i)));
    else {Sum sum;event_terms(sum,d,e,1.);e.lambda=sum.finish_scaled();}
    return e;
}
int compare_event(const Event& a,const Event& b,const Data& d) {
    const int estimate=estimated_order(a.lambda,b.lambda);
    if(estimate!=0)return estimate;
    if(a.i==b.i&&a.bound==b.bound)return 0;
    // Identical represented operands give exactly the same weighted
    // breakpoint, including mathematical equality of signed zeros. Avoid
    // the full accumulator only for this identity, not for approximate or
    // equal rounded products from different expressions.
    if(a.bound==b.bound&&d.v(a.i)==d.v(b.i)&&d.w(a.i)==d.w(b.i))return 0;
    Sum sum;event_terms(sum,d,a,1.);event_terms(sum,d,b,-1.);
    return sign(sum.finish_scaled());
}
Scaled event_difference(const Event& a,const Event& b,const Data& d) {
    // The sweep only predicts an interval, verified by the independent
    // anchor solve and certificate. Well-separated scaled breakpoints can
    // use their ordinary difference. Hidden/near ties use exact products.
    const auto approximate=add(a.lambda,negate(b.lambda));
    if(approximate.fraction>0.&&estimated_order(a.lambda,b.lambda)>0)return approximate;
    Sum sum;event_terms(sum,d,a,1.);event_terms(sum,d,b,-1.);
    return sum.finish_scaled();
}

struct Breakpoints {
    std::vector<Event> events;
    std::vector<std::size_t> starts,enter,exit;
    const Event& anchor(std::size_t g) const{return events[starts[g]];}
    bool free(Eigen::Index i,std::size_t g) const {
        const auto j=static_cast<std::size_t>(i);
        return enter[j]!=absent&&enter[j]<=g&&exit[j]>g;
    }
};
Breakpoints sort_events(const Data& d) {
    Breakpoints b;
    b.enter.assign(static_cast<std::size_t>(d.v.size()),absent);
    b.exit.assign(static_cast<std::size_t>(d.v.size()),absent);
    for(Eigen::Index i=0;i<d.v.size();++i)if(d.lo(i)<d.hi(i)) {
        b.events.push_back(event(d,i,d.lo(i),true));
        if(std::isfinite(d.hi(i)))b.events.push_back(event(d,i,d.hi(i),false));
    }
    std::sort(b.events.begin(),b.events.end(),[&](const Event& a,const Event& c){
        const int cmp=compare_event(a,c,d);
        if(cmp!=0)return cmp>0;
        if(a.i!=c.i)return a.i<c.i;
        return a.enter&&!c.enter;
    });
    for(std::size_t k=0;k<b.events.size();++k) {
        if(k==0||compare_event(b.events[k],b.events[k-1],d)!=0)b.starts.push_back(k);
        const auto i=static_cast<std::size_t>(b.events[k].i);
        if(b.events[k].enter)b.enter[i]=b.starts.size()-1;
        else b.exit[i]=b.starts.size()-1;
    }
    return b;
}

std::optional<std::size_t> sweep(const Data& d,const Breakpoints& b,Scaled remaining,
                                CappedSimplexProjectionResult& result) {
    Scaled slope{};std::size_t active=0;
    for(std::size_t g=0;g<b.starts.size();++g) {
        const std::size_t end=g+1<b.starts.size()?b.starts[g+1]:b.events.size();
        for(std::size_t k=b.starts[g];k<end;++k) {
            const auto& e=b.events[k];
            const auto inv=quotient(split(1.),split(d.w(e.i)));
            if(e.enter){slope=add(slope,inv);++active;}
            else {
                if(active==0)return std::nullopt;
                --active;
                if(active==0)slope={};
                else {
                    const auto previous=slope;
                    slope=add(slope,negate(inv));
                    // Loss of weak free-coordinate slopes after removal of
                    // a dominant term is unsafe. Direct breakpoint search
                    // evaluates original masses instead.
                    if(slope.fraction<=0.||order_positive(slope,product(previous,split(1e-10)))<=0)
                        return std::nullopt;
                }
            }
        }
        ++result.sweep_intervals;
        if(active==0)continue;
        if(g+1==b.starts.size())return g; // unbounded upper interval
        const auto width=event_difference(b.anchor(g),b.anchor(g+1),d);
        if(width.fraction<=0.||slope.fraction<=0.)return std::nullopt;
        const auto increment=product(slope,width);
        if(order_positive(increment,remaining)>=0)return g;
        remaining=add(remaining,negate(increment));
        if(remaining.fraction<=0.)return g;
    }
    return std::nullopt;
}

// Evaluate x(lambda_anchor) by the exact anchored numerator w_i*v_i -
// w_j*(v_j-bound_j). A large common dual shift is not rounded away before
// cancellation. At a breakpoint, the entering/leaving coordinate is
// assigned its physical bound exactly.
struct AnchorEvaluation {Vector x;Scaled delta;bool above;};
AnchorEvaluation anchor(const Data& d,const Breakpoints& b,std::size_t g) {
    Vector x(d.v.size());bool above=false;
    const Event& e=b.anchor(g);
    for(Eigen::Index i=0;i<x.size();++i) {
        const auto j=static_cast<std::size_t>(i);
        if(b.enter[j]==absent||b.enter[j]>=g)x(i)=d.lo(i);
        else if(b.exit[j]<=g)x(i)=d.hi(i);
        else {
            Sum sum;
            sum.add(Sum::split(d.w(i)),Sum::split(d.v(i)),1.,false);
            event_terms(sum,d,e,-1.);
            const auto raw=quotient(sum.finish_scaled(),split(d.w(i)));
            const double level=value(raw);
            x(i)=std::clamp(level,d.lo(i),d.hi(i));
        }
        if(!std::isfinite(x(i))||x(i)>d.mass) {
            // Nonnegative coordinates make any such actual anchor exceed
            // the entire finite budget. Keep a finite candidate for trials,
            // but do not mistake the cap for the anchor's mass.
            above=true;x(i)=std::min(d.hi(i),d.mass);
        }
    }
    const auto delta=mass_delta(x,d.mass);
    return {std::move(x),delta,above||delta.fraction<0.};
}

// A sufficient ordinary mass-order screen for direct search. Only the
// interval prediction uses this approximation; final coordinate construction
// always uses the anchored physical products. Ambiguous signs go through
// the exact-anchor route.
std::optional<bool> fast_anchor_above(const Data& d,const Breakpoints& b,std::size_t g) {
    const auto& e=b.anchor(g);
    const double lambda=value(e.lambda);
    if(!std::isfinite(lambda)||(lambda==0.&&e.lambda.fraction!=0.)||
        (lambda!=0.&&!std::isnormal(lambda)))return std::nullopt;
    double sum=0.,correction=0.,uncertainty=0.;
    const double factor=32.*eps*static_cast<double>(d.v.size());
    if(factor>=.125)return std::nullopt;
    for(Eigen::Index i=0;i<d.v.size();++i) {
        const auto j=static_cast<std::size_t>(i);
        double x;
        if(b.enter[j]==absent||b.enter[j]>=g)x=d.lo(i);
        else if(b.exit[j]<=g)x=d.hi(i);
        else {
            const double quotient=lambda/d.w(i);
            if(!std::isfinite(quotient)||(lambda!=0.&&!std::isnormal(quotient)))return std::nullopt;
            const double raw=d.v(i)-quotient;
            if(!std::isfinite(raw))return std::nullopt;
            x=std::clamp(raw,d.lo(i),d.hi(i));
            uncertainty+=32.*eps*(std::abs(d.v(i))+std::abs(quotient)+std::abs(raw))+
                16.*std::numeric_limits<double>::denorm_min();
        }
        const double a=x-correction,t=sum+a;
        correction=(t-sum)-a;sum=t;
        if(!std::isfinite(sum)||!std::isfinite(uncertainty))return std::nullopt;
    }
    const double error=2.*uncertainty+factor*sum+
        64.*static_cast<double>(d.v.size())*std::numeric_limits<double>::denorm_min();
    const double margin=sum-d.mass;
    if(!std::isfinite(error)||!std::isfinite(margin))return std::nullopt;
    if(margin>error)return true;
    if(margin<-error)return false;
    return std::nullopt;
}

// Endpoints of the perturbed common multiplier interval in physical units.
// tau_i = w_i*(stationarity_absolute + stationarity_relative * mass).
// Comparing represented lambda_i differences after expanding original
// products is essential when a huge shared dual offset hides small errors.
struct Endpoint {Eigen::Index i;double side;Scaled lambda;};
void endpoint_terms(Sum& sum,const Data& d,const Vector& x,const Endpoint& e,double side) {
    const auto wf=Sum::split(d.w(e.i));
    sum.add(wf,Sum::split(d.v(e.i)),side,false);
    sum.add(wf,Sum::split(x(e.i)),-side,false);
    sum.add(wf,Sum::split(d.options.stationarity_absolute_tolerance),side*e.side,false);
    sum.add(wf,Sum::split(d.mass),side*e.side*d.options.stationarity_relative_tolerance,false);
}
Endpoint endpoint(const Data& d,const Vector& x,Eigen::Index i,double side) {
    Endpoint e{i,side,{}};Sum sum;endpoint_terms(sum,d,x,e,1.);e.lambda=sum.finish_scaled();return e;
}
int compare_endpoint(const Endpoint& a,const Endpoint& b,const Data& d,const Vector& x) {
    const int estimate=estimated_order(a.lambda,b.lambda);
    if(estimate!=0)return estimate;
    if(a.i==b.i&&a.side==b.side)return 0;
    Sum sum;endpoint_terms(sum,d,x,a,1.);endpoint_terms(sum,d,x,b,-1.);
    return sign(sum.finish_scaled());
}
bool normal_product(double a,double b,double& c) {
    c=a*b;
    return a==0.||b==0.?c==0.:std::isnormal(c);
}

// Sufficient proof using a single finite represented multiplier. A generous
// forward-error bound includes original physical products, not just the
// cancelled gradient. Underflow/overflow or a boundary-tied inequality
// goes to exact endpoints, so extreme shared dual offsets cannot hide
// wrong mass allocation.
std::optional<double> fast_stationarity(const Data& d,const Vector& x) {
    double relative=0.;
    if(!normal_product(d.options.stationarity_relative_tolerance,d.mass,relative))return std::nullopt;
    const double tau=d.options.stationarity_absolute_tolerance+relative;
    if(!std::isnormal(tau))return std::nullopt;
    std::optional<double> lambda;
    for(Eigen::Index i=0;i<x.size();++i)if(x(i)!=d.lo(i)&&x(i)!=d.hi(i)) {
        double g=0.;
        if(normal_product(d.w(i),d.v(i)-x(i),g)) {lambda=g;break;}
    }
    if(!lambda)return std::nullopt;
    for(Eigen::Index i=0;i<x.size();++i)if(d.lo(i)<d.hi(i)) {
        double pv=0.,px=0.,gradient=0.,threshold=0.;
        if(!normal_product(d.w(i),d.v(i),pv)||
            !normal_product(d.w(i),x(i),px)||
            !normal_product(d.w(i),d.v(i)-x(i),gradient)||
            !normal_product(d.w(i),tau,threshold))return std::nullopt;
        const double difference=gradient-*lambda;
        const double magnitude=std::abs(pv)+std::abs(px)+std::abs(gradient)+
            std::abs(*lambda)+threshold;
        const double error=128.*eps*magnitude+128.*std::numeric_limits<double>::denorm_min();
        if(!std::isfinite(difference)||!std::isfinite(error))return std::nullopt;
        if(x(i)!=d.hi(i)&&!(difference-threshold<-error))return std::nullopt;
        if(x(i)!=d.lo(i)&&!(-difference-threshold<-error))return std::nullopt;
    }
    return lambda;
}

bool certificate(const Data& d,const Vector& x,CappedSimplexProjectionResult& result) {
    if(!x.allFinite()||(x.array()<d.lo.array()).any()||(x.array()>d.hi.array()).any())return false;
    const auto delta=mass_delta(x,d.mass);
    result.mass_residual=value(negate(delta));
    result.mass_met=mass_certificate(x,d.mass,delta,d.options);
    result.used_fast_stationarity=false;
    if(auto lambda=fast_stationarity(d,x)) {
        const auto representative=split(*lambda);
        result.used_fast_stationarity=true;result.stationarity_met=true;
        result.multiplier_fraction=representative.fraction;
        result.multiplier_exponent=representative.exponent;
        result.multiplier=*lambda;
        return result.mass_met;
    }
    ++result.exact_stationarity_checks;
    std::optional<Endpoint> lower,upper;
    for(Eigen::Index i=0;i<x.size();++i)if(d.lo(i)<d.hi(i)) {
        // At original lower: lambda >= w(v-x). At upper: lambda <= it.
        // Fixed coordinates impose no multiplier restriction.
        if(x(i)!=d.hi(i)) {
            const auto e=endpoint(d,x,i,-1.);
            if(!lower||compare_endpoint(e,*lower,d,x)>0)lower=e;
        }
        if(x(i)!=d.lo(i)) {
            const auto e=endpoint(d,x,i,1.);
            if(!upper||compare_endpoint(e,*upper,d,x)<0)upper=e;
        }
    }
    result.stationarity_met=!lower||!upper||compare_endpoint(*lower,*upper,d,x)<=0;
    if(result.stationarity_met) {
        const auto representative=lower?lower->lambda:(upper?upper->lambda:Scaled{});
        result.multiplier_fraction=representative.fraction;
        result.multiplier_exponent=representative.exponent;
        result.multiplier=value(representative);
    } else {
        result.multiplier_fraction=0.;result.multiplier_exponent=0;
        result.multiplier=std::numeric_limits<double>::quiet_NaN();
    }
    return result.mass_met&&result.stationarity_met;
}

// Move the free coordinates along the normalized inverse-metric direction.
// With min(w_free) as a reference, all ratios are <=1; keeping the product
// in scaled form preserves a weak ratio even if its raw double is zero.
bool adjust(const Data& d,const Breakpoints& b,std::size_t g,Vector& x,Scaled delta) {
    if(delta.fraction==0.)return false;
    double minimum=std::numeric_limits<double>::infinity();
    for(Eigen::Index i=0;i<x.size();++i)if(b.free(i,g))
        minimum=std::min(minimum,d.w(i));
    if(!std::isfinite(minimum))return false;
    double sum=0.,correction=0.;
    const auto ref=split(minimum);
    for(Eigen::Index i=0;i<x.size();++i)if(b.free(i,g)) {
        const double r=value(quotient(ref,split(d.w(i))));
        const double a=r-correction,t=sum+a;
        correction=(t-sum)-a;sum=t;
    }
    if(!(sum>=1.)||!std::isfinite(sum))return false;
    const auto step=quotient(delta,split(sum));
    bool changed=false;
    for(Eigen::Index i=0;i<x.size();++i)if(b.free(i,g)) {
        const auto displacement=product(step,quotient(ref,split(d.w(i))));
        const double next=std::clamp(value(add(split(x(i)),displacement)),d.lo(i),std::min(d.hi(i),d.mass));
        if(!std::isfinite(next))return false;
        changed|=next!=x(i);x(i)=next;
    }
    return changed;
}

// A tiny representable mass can be smaller than the rounded proportional
// update on every free coordinate. Try a single original-coordinate mass
// correction only if it reduces the exact residual; the independent KKT
// interval must still pass before exposing success.
bool repair_mass(const Data& d,const Breakpoints& b,std::size_t g,Vector& x,Scaled delta) {
    if(delta.fraction==0.)return false;
    Eigen::Index best=-1;double best_value=0.;
    Scaled best_residual=positive(delta);
    Sum original;
    add_value(original,d.mass);
    for(Eigen::Index i=0;i<x.size();++i)add_value(original,x(i),-1.);
    double best_weight=std::numeric_limits<double>::infinity();
    for(Eigen::Index i=0;i<x.size();++i)if(b.free(i,g)) {
        const double next=std::clamp(value(add(split(x(i)),delta)),d.lo(i),std::min(d.hi(i),d.mass));
        if(next==x(i)||!std::isfinite(next))continue;
        // Reuse the exact original budget sum, replacing only this
        // represented coordinate. The candidate must still pass KKT.
        Sum trial=original;add_value(trial,x(i));add_value(trial,next,-1.);
        const auto residual=positive(trial.finish_scaled());
        const int cmp=order_positive(residual,best_residual);
        if(cmp<0||(cmp==0&&best>=0&&d.w(i)<best_weight)) {
            best=i;best_value=next;best_weight=d.w(i);best_residual=residual;
        }
    }
    if(best<0)return false;
    x(best)=best_value;return true;
}

bool try_interval(const Data& d,const Breakpoints& b,std::size_t g,CappedSimplexProjectionResult& result) {
    ++result.attempted_intervals;
    auto evaluation=anchor(d,b,g);
    Vector x=std::move(evaluation.x);
    // A negative rounded mass residual close to the anchor is also
    // representable as a signed inverse-metric correction. Certification
    // uses the original bounds, not an artificial finite upper budget cap.
    adjust(d,b,g,x,evaluation.delta);
    for(std::size_t k=0;;++k) {
        result.projection=x;
        if(certificate(d,x,result))return true;
        if(result.mass_met||k==d.options.maximum_mass_corrections)break;
        const auto delta=mass_delta(x,d.mass);
        ++result.mass_corrections;
        if(!adjust(d,b,g,x,delta)&&!repair_mass(d,b,g,x,delta))break;
    }
    return false;
}
bool direct_search(const Data& d,const Breakpoints& b,CappedSimplexProjectionResult& result,
                   std::optional<std::size_t> already) {
    result.used_direct_search=true;
    if(b.starts.empty())return false;
    // At the highest breakpoint every coordinate is at its lower bound.
    // Anchor mass increases monotonically as the exact breakpoints decrease.
    // Rounding near a budget can shift an adjacent interval choice, which
    // is why the bordering candidates are certified independently.
    std::size_t lo=0,hi=b.starts.size();
    while(lo+1<hi) {
        const std::size_t mid=lo+(hi-lo)/2;
        ++result.direct_evaluations;
        auto above=fast_anchor_above(d,b,mid);
        if(!above){++result.direct_exact_evaluations;above=anchor(d,b,mid).above;}
        if(*above)hi=mid;else lo=mid;
    }
    std::vector<std::size_t> candidates;
    for(const std::size_t c:{lo,hi,lo==0?absent:lo-1,hi<b.starts.size()-1?hi+1:absent})
        if(c<b.starts.size()&&(!already||c!=*already)&&
            std::find(candidates.begin(),candidates.end(),c)==candidates.end())candidates.push_back(c);
    for(const auto g:candidates)if(try_interval(d,b,g,result))return true;
    return false;
}

double distance(const Data& d,const Vector& x) {
    Sum sum;for(Eigen::Index i=0;i<x.size();++i)if(x(i)!=d.v(i)) {
        const auto xf=Sum::split(x(i)),vf=Sum::split(d.v(i));const double w=d.w(i);
        sum.add(xf,xf,w,false);sum.add(vf,vf,w,false);
        sum.add(xf,vf,-w,false);sum.add(xf,vf,-w,false);
    }
    const auto sq=sum.finish_scaled();
    if(sq.fraction==0.)return 0.;
    const int e=sq.exponent/2;
    return std::scalbn(std::sqrt(std::scalbn(sq.fraction,sq.exponent-2*e)),e);
}
bool valid(const Vector& v,double mass,const Vector& w,const Vector& lo,const Vector& hi,
           const CappedSimplexProjectionOptions& o) {
    const Eigen::Index n=v.size();
    const auto tol=[](double t){return std::isfinite(t)&&t>=0.;};
    return n>0&&v.allFinite()&&std::isfinite(mass)&&mass>=0.&&
        (w.size()==0||(w.size()==n&&w.allFinite()&&w.minCoeff()>0.))&&
        (lo.size()==0||(lo.size()==n&&lo.allFinite()&&lo.minCoeff()>=0.))&&
        (hi.size()==0||(hi.size()==n&&!hi.array().isNaN().any()&&(hi.array()>=0.).all()))&&
        tol(o.mass_absolute_tolerance)&&tol(o.mass_relative_tolerance)&&o.mass_relative_tolerance<1.&&
        tol(o.stationarity_absolute_tolerance)&&tol(o.stationarity_relative_tolerance)&&o.stationarity_relative_tolerance<1.;
}
} // namespace

CappedSimplexProjectionResult project_weighted_capped_simplex(
    const Vector& v,double mass,const Vector& weights,const Vector& lower,const Vector& upper,
    const CappedSimplexProjectionOptions& options) {
    if(!valid(v,mass,weights,lower,upper,options))
        throw std::invalid_argument("Invalid capped simplex projection inputs/options");
    const Eigen::Index n=v.size();
    const Vector w=weights.size()==0?Vector::Ones(n):weights;
    const Vector lo=lower.size()==0?Vector::Zero(n):lower;
    const Vector hi=upper.size()==0?Vector::Constant(n,std::numeric_limits<double>::infinity()):upper;
    if((lo.array()>hi.array()).any())throw std::invalid_argument("Capped simplex lower bound exceeds upper bound");
    const Data d{v,w,lo,hi,mass,options};
    CappedSimplexProjectionResult result;
    const auto remaining=mass_delta(lo,mass);
    if(remaining.fraction<0.){result.status=NumericalStatus::infeasible;return result;}
    if(remaining.fraction==0.)result.projection=lo;
    if(hi.allFinite()) {
        const auto upper_remaining=mass_delta(hi,mass);
        if(upper_remaining.fraction>0.){result.status=NumericalStatus::infeasible;return result;}
        if(upper_remaining.fraction==0.)result.projection=hi;
    }
    bool passed=false;
    if(result.projection.size()==n)passed=certificate(d,result.projection,result);
    else {
        const auto b=sort_events(d);
        result.breakpoints=b.events.size();result.breakpoint_groups=b.starts.size();
        std::optional<std::size_t> g;
        if(!options.force_direct_search) {
            g=sweep(d,b,remaining,result);
            if(g)passed=try_interval(d,b,*g,result);
            if(!passed)result.used_direct_fallback=true;
        }
        if(!passed)passed=direct_search(d,b,result,g);
    }
    if(result.projection.size()==n)result.weighted_distance=distance(d,result.projection);
    result.status=passed?NumericalStatus::success:
        (result.projection.size()==n?NumericalStatus::tolerance_not_met:NumericalStatus::numerical_failure);
    return result;
}

} // namespace control_library

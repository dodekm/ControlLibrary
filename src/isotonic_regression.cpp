#include <control_library/isotonic_regression.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();

Scaled split(double x) {
    int e=0;const double f=std::frexp(x,&e);return {f,e};
}
Scaled abs_scaled(Scaled x) {return {std::abs(x.fraction),x.exponent};}
Scaled add(Scaled a,Scaled b) {
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    const int e=std::max(a.exponent,b.exponent);
    auto s=split(std::scalbn(a.fraction,a.exponent-e)+std::scalbn(b.fraction,b.exponent-e));
    if(s.fraction!=0.)s.exponent+=e;
    return s;
}
Scaled product(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return {};
    auto p=split(a.fraction*b.fraction);p.exponent+=a.exponent+b.exponent;return p;
}
Scaled quotient(Scaled a,Scaled b) {
    if(a.fraction==0.)return {};
    auto q=split(a.fraction/b.fraction);q.exponent+=a.exponent-b.exponent;return q;
}
double value(Scaled a) {return std::scalbn(a.fraction,a.exponent);}
int compare_positive(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return (a.fraction>0.)-(b.fraction>0.);
    if(a.exponent!=b.exponent)return a.exponent>b.exponent?1:-1;
    return (a.fraction>b.fraction)-(a.fraction<b.fraction);
}
Scaled finished(const Sum& sum) {
    Sum copy=sum;return copy.finish_scaled();
}

// Sterbenz's lemma with gradual underflow: same-sign represented finite
// operands within a factor two have an exact represented difference. Zero
// operands are exact as well. Doubling the smaller magnitude avoids a rounded
// subnormal half-threshold; screen the large case before evaluating it.
bool exact_residual(double x,double y,double& d) {
    if(x==0.||y==0.){d=x-y;return true;}
    if(std::signbit(x)!=std::signbit(y))return false;
    const double lo=std::min(std::abs(x),std::abs(y)),hi=std::max(std::abs(x),std::abs(y));
    if(lo<std::numeric_limits<double>::max()/2.&&hi>2.*lo)return false;
    d=x-y;return true;
}
double convex_mean(Scaled numerator,Scaled weight,double lo,double hi) {
    // All weights are positive: exact weighted means lie in this range even
    // if rounding the separate significands would slightly exceed it.
    if(lo==hi)return lo;
    return std::clamp(value(quotient(numerator,weight)),lo,hi);
}

struct Exact {
    Sum weight,numerator;
    void append(double y,double w) {
        const auto one=Sum::split(1.),wf=Sum::split(w);
        weight.add(wf,one,1.,false);
        numerator.add(wf,Sum::split(y),1.,false);
    }
    bool merge(const Exact& b) {
        return weight.merge(b.weight)&&numerator.merge(b.numerator);
    }
};

struct Pool {
    Eigen::Index begin{},end{};
    double lo{},hi{},mean{},error{};
    Scaled weight,numerator,absolute_numerator;
    std::unique_ptr<Exact> exact;
};
Pool initial_pool(Eigen::Index i,double y,double w) {
    const auto weight=split(w),numerator=product(weight,split(y));
    return {i,i+1,y,y,y,0.,weight,numerator,abs_scaled(numerator),nullptr};
}

bool exact_merge(Pool& a,Pool& b,const Vector& y,const Vector& w) {
    // Singleton states are implicit and allocate nothing. Each block is
    // consumed once; word-wise exact merging has fixed storage/work per pool.
    if(!a.exact) {
        if(b.exact) {
            a.exact=std::move(b.exact);
            a.exact->append(y(a.begin),w(a.begin));
        } else {
            a.exact=std::make_unique<Exact>();
            a.exact->append(y(a.begin),w(a.begin));
            a.exact->append(y(b.begin),w(b.begin));
        }
    } else if(b.exact) {
        if(!a.exact->merge(*b.exact))return false;
    } else a.exact->append(y(b.begin),w(b.begin));
    a.end=b.end;a.lo=std::min(a.lo,b.lo);a.hi=std::max(a.hi,b.hi);
    a.mean=convex_mean(finished(a.exact->numerator),finished(a.exact->weight),a.lo,a.hi);
    return std::isfinite(a.mean);
}

bool scaled_merge(Pool& a,const Pool& b) {
    a.end=b.end;a.lo=std::min(a.lo,b.lo);a.hi=std::max(a.hi,b.hi);
    a.weight=add(a.weight,b.weight);
    a.numerator=add(a.numerator,b.numerator);
    a.absolute_numerator=add(a.absolute_numerator,b.absolute_numerator);
    // Opposite-sign weighted observations can lose an arbitrarily important
    // tail. Restart with exact mergeable moments before choosing a new pool
    // order in such a cancellation-prone block.
    if(a.absolute_numerator.fraction!=0.&&
       compare_positive(abs_scaled(a.numerator),product(a.absolute_numerator,split(1e-8)))<=0)
        return false;
    a.mean=convex_mean(a.numerator,a.weight,a.lo,a.hi);
    const double mean_abs=std::min(std::max(std::abs(a.lo),std::abs(a.hi)),
        value(quotient(a.absolute_numerator,a.weight)));
    // A conservative ordering screen for accumulated scaled moment error.
    // It never changes the monotonic inequality; ambiguous comparisons
    // invoke the exact-sum route instead.
    a.error=a.lo==a.hi?0.:std::min(.125,32.*eps*static_cast<double>(a.end-a.begin))*mean_abs;
    return std::isfinite(a.mean)&&std::isfinite(a.error);
}

enum class PoolStatus {valid,retry,failure};
PoolStatus pool(const Vector& y,const Vector& w,bool exact,std::vector<Pool>& stack,
                std::size_t& merges) {
    stack.clear();
    stack.reserve(static_cast<std::size_t>(y.size()));
    for(Eigen::Index i=0;i<y.size();++i) {
        stack.push_back(initial_pool(i,y(i),w(i)));
        while(stack.size()>=2) {
            auto& a=stack[stack.size()-2];auto& b=stack.back();
            if(!exact&&(a.error>0.||b.error>0.)) {
                const double margin=std::abs(a.mean-b.mean);
                const double uncertainty=2.*(a.error+b.error);
                if(margin<=uncertainty || !std::isfinite(uncertainty))
                    return PoolStatus::retry;
            }
            if(a.mean<=b.mean)break;
            ++merges;
            if(exact) {
                if(!exact_merge(a,b,y,w))return PoolStatus::failure;
            } else if(!scaled_merge(a,b))return PoolStatus::retry;
            stack.pop_back();
        }
    }
    return PoolStatus::valid;
}

// Recompute exact final block moments, and use an original-data weighted
// residual correction to remove division error when a nearby representable
// value is more accurate. The common range clamp is applied afterwards.
double refined_mean(const Pool& p,const Vector& y,const Vector& w) {
    if(p.lo==p.hi)return p.lo;
    Exact scratch;
    const Exact* sums=p.exact.get();
    if(!sums) {
        for(Eigen::Index i=p.begin;i<p.end;++i)scratch.append(y(i),w(i));
        sums=&scratch;
    }
    const Scaled weight=finished(sums->weight);
    double mean=convex_mean(finished(sums->numerator),weight,p.lo,p.hi);
    Sum residual;
    for(Eigen::Index i=p.begin;i<p.end;++i) {
        if(y(i)==mean)continue;
        const auto wf=Sum::split(w(i));
        double d;
        if(exact_residual(y(i),mean,d))residual.add(wf,Sum::split(d),1.,false);
        else {
            residual.add(wf,Sum::split(y(i)),1.,false);
            residual.add(wf,Sum::split(mean),-1.,false);
        }
    }
    const double correction=value(quotient(residual.finish_scaled(),weight));
    if(std::isfinite(correction))mean=std::clamp(mean+correction,p.lo,p.hi);
    return mean;
}

std::optional<Vector> fitted_values(const std::vector<Pool>& stack,const Vector& y,const Vector& w,
                                     double lo,double hi,bool refine) {
    Vector x(y.size());
    double last=-std::numeric_limits<double>::infinity();
    for(const auto& block:stack) {
        const double mean=refine?refined_mean(block,y,w):block.mean;
        const double level=std::clamp(mean,lo,hi);
        if(!std::isfinite(level)||level<last)return std::nullopt;
        x.segment(block.begin,block.end-block.begin).setConstant(level);
        last=level;
    }
    return x;
}

// Exact directional inequality in original units: direction times sum of
// w_i(x-y_i) <= (atol + rtol*local_scale) sum of w_i. The rank-free
// certificate uses prefixes/suffixes of each maximal constant block.
bool exact_direction(const Vector& y,const Vector& w,Eigen::Index lo,Eigen::Index hi,
                     double x,double direction,double scale,const IsotonicRegressionOptions& o) {
    Sum margin;
    for(Eigen::Index i=lo;i<hi;++i) {
        const auto wf=Sum::split(w(i));
        if(x!=y(i)) {
            double d;
            if(exact_residual(x,y(i),d))margin.add(wf,Sum::split(d),direction,false);
            else {
                margin.add(wf,Sum::split(x),direction,false);
                margin.add(wf,Sum::split(y(i)),-direction,false);
            }
        }
        margin.add(wf,Sum::split(o.absolute_tolerance),-1.,false);
        margin.add(wf,Sum::split(scale),-o.relative_tolerance,false);
    }
    return margin.finish_scaled().fraction<=0.;
}

bool scan(const Vector& y,const Vector& w,Eigen::Index lo,Eigen::Index hi,double x,
          bool prefix,const IsotonicRegressionOptions& o,Scaled& maximum) {
    Sum gradient,weights;
    const auto xf=Sum::split(x),one=Sum::split(1.);
    const double direction=prefix?1.:-1.;
    double scale=std::abs(x);
    bool passed=true;
    for(Eigen::Index k=0;k<hi-lo;++k) {
        const Eigen::Index i=prefix?lo+k:hi-1-k;
        const auto wf=Sum::split(w(i));
        weights.add(wf,one,1.,false);
        if(x!=y(i)) {
            double d;
            if(exact_residual(x,y(i),d))gradient.add(wf,Sum::split(d),1.,false);
            else {
                gradient.add(wf,xf,1.,false);
                gradient.add(wf,Sum::split(y(i)),-1.,false);
            }
        }
        scale=std::max(scale,std::abs(y(i)));
        auto g=finished(gradient);
        g.fraction*=direction;
        if(g.fraction<=0.)continue;
        const auto violation=quotient(g,finished(weights));
        if(compare_positive(violation,maximum)>0)maximum=violation;
        const auto tolerance=add(split(o.absolute_tolerance),product(split(o.relative_tolerance),split(scale)));
        if(tolerance.fraction==0.){passed=false;continue;}
        // Quotient and tolerance are independently rounded. Use exact
        // physical products when they are close enough for a possible tie.
        const int e=std::max(violation.exponent,tolerance.exponent);
        const double a=std::scalbn(violation.fraction,violation.exponent-e);
        const double b=std::scalbn(tolerance.fraction,tolerance.exponent-e);
        const double uncertainty=32.*eps*std::max(a,b);
        if(a-b>uncertainty){passed=false;continue;}
        if(b-a>uncertainty)continue;
        if(!exact_direction(y,w,prefix?lo:i,prefix?i+1:hi,x,direction,scale,o))passed=false;
    }
    return passed;
}

std::vector<IsotonicBlock> equal_blocks(const Vector& x) {
    std::vector<IsotonicBlock> blocks;
    for(Eigen::Index i=0;i<x.size();) {
        Eigen::Index j=i+1;
        while(j<x.size()&&x(j)==x(i))++j;
        blocks.push_back({i,j,x(i)});i=j;
    }
    return blocks;
}

bool certify(const Vector& x,const Vector& y,const Vector& w,double lo,double hi,
             const IsotonicRegressionOptions& o,double& violation) {
    if(!x.allFinite()||(x.array()<lo).any()||(x.array()>hi).any())return false;
    for(Eigen::Index i=1;i<x.size();++i)if(x(i)<x(i-1))return false;
    Scaled maximum{};
    bool passed=true;
    if(lo!=hi)for(const auto& block:equal_blocks(x)) {
        const double v=block.level;
        if((y.segment(block.begin,block.end-block.begin).array()==v).all())continue;
        // Interior flat levels admit both prefix decreases and suffix
        // increases. Lower/upper bound levels admit only the latter/former.
        if(v!=lo&&!scan(y,w,block.begin,block.end,v,true,o,maximum))passed=false;
        if(v!=hi&&!scan(y,w,block.begin,block.end,v,false,o,maximum))passed=false;
    }
    violation=value(maximum);
    return passed;
}

double residual_norm(const Vector& x,const Vector& y,const Vector& w) {
    // Expand weighted squares exactly, including an out-of-range difference
    // or a weighted square whose square root can still be finite.
    Sum sum;
    for(Eigen::Index i=0;i<x.size();++i)if(x(i)!=y(i)) {
        double d;
        if(exact_residual(x(i),y(i),d)) {
            // The difference is exact, but its square need not be representable.
            // Keep the entire weighted square in the exact integer sum.
            const auto df=Sum::split(d);
            sum.add(df,df,w(i),false);
        } else {
            const auto xf=Sum::split(x(i)),yf=Sum::split(y(i));
            sum.add(xf,xf,w(i),false);sum.add(yf,yf,w(i),false);
            sum.add(xf,yf,-w(i),false);sum.add(xf,yf,-w(i),false);
        }
    }
    const auto sq=sum.finish_scaled();
    if(sq.fraction==0.)return 0.;
    const int e=sq.exponent/2;
    return std::scalbn(std::sqrt(std::scalbn(sq.fraction,sq.exponent-2*e)),e);
}

bool valid(const Vector& y,const Vector& w,const IsotonicRegressionOptions& o) {
    return y.size()>0&&y.allFinite()&&
        (w.size()==0||(w.size()==y.size()&&w.allFinite()&&w.minCoeff()>0.))&&
        !std::isnan(o.lower_bound)&&!std::isnan(o.upper_bound)&&
        o.lower_bound!=std::numeric_limits<double>::infinity()&&
        o.upper_bound!=-std::numeric_limits<double>::infinity()&&o.lower_bound<=o.upper_bound&&
        std::isfinite(o.absolute_tolerance)&&o.absolute_tolerance>=0.&&
        std::isfinite(o.relative_tolerance)&&o.relative_tolerance>=0.&&o.relative_tolerance<1.;
}

} // namespace

IsotonicRegressionResult solve_isotonic_regression(
    const Vector& observations,const Vector& weights,const IsotonicRegressionOptions& options) {
    if(!valid(observations,weights,options))
        throw std::invalid_argument("Invalid isotonic observations, weights or options");
    const Vector y=options.increasing?observations:Vector(-observations);
    const Vector w=weights.size()==0?Vector::Ones(y.size()):weights;
    const double lo=options.increasing?options.lower_bound:-options.upper_bound;
    const double hi=options.increasing?options.upper_bound:-options.lower_bound;
    IsotonicRegressionResult result;
    std::optional<Vector> fitted;
    bool passed=false;
    if(lo==hi) {
        fitted=Vector::Constant(y.size(),lo);
        result.maximum_directional_violation=0.;
        passed=true;
    } else {
        std::vector<Pool> pools;
        if(!options.force_exact_block_sums) {
            const auto outcome=pool(y,w,false,pools,result.scaled_merges);
            if(outcome==PoolStatus::valid) {
                fitted=fitted_values(pools,y,w,lo,hi,true);
                if(fitted)passed=certify(*fitted,y,w,lo,hi,options,result.maximum_directional_violation);
            }
            if(!passed)result.used_exact_fallback=true;
        }
        if(!passed) {
            result.used_exact_blocks=true;
            const auto outcome=pool(y,w,true,pools,result.exact_merges);
            if(outcome!=PoolStatus::valid)return result;
            auto exact_fit=fitted_values(pools,y,w,lo,hi,true);
            // Independently refined neighbouring means can tie or reverse
            // by rounding; the original pooled means are already ordered.
            if(!exact_fit)exact_fit=fitted_values(pools,y,w,lo,hi,false);
            if(!exact_fit)return result;
            fitted=std::move(exact_fit);
            passed=certify(*fitted,y,w,lo,hi,options,result.maximum_directional_violation);
        }
    }
    result.fitted=options.increasing?*fitted:Vector(-*fitted);
    result.blocks=equal_blocks(result.fitted);
    result.weighted_residual_norm=residual_norm(result.fitted,observations,w);
    result.status=passed?NumericalStatus::success:NumericalStatus::tolerance_not_met;
    return result;
}

} // namespace control_library

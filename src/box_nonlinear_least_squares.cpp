#include <control_library/box_nonlinear_least_squares.hpp>
#include <control_library/bounded_least_squares.hpp>
#include <control_library/differentiation.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double inf=std::numeric_limits<double>::infinity();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shifted(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled abs_s(Scaled a){a.fraction=std::abs(a.fraction);return a;}
Scaled mul(Scaled a,Scaled b){return shifted(split(a.fraction*b.fraction),a.exponent+b.exponent);}
Scaled div(Scaled a,Scaled b){return shifted(split(a.fraction/b.fraction),a.exponent-b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
Scaled sqrt_s(Scaled a){if(a.fraction==0.)return {};if(a.exponent%2!=0){a.fraction*=2.;--a.exponent;}return shifted(split(std::sqrt(a.fraction)),a.exponent/2);}
int compare(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction==0.?0:-1;
    if(b.fraction==0.)return 1;
    if(a.exponent!=b.exponent)return a.exponent<b.exponent?-1:1;
    const double x=std::abs(a.fraction),y=std::abs(b.fraction);return (x>y)-(x<y);
}
BoxNonlinearLeastSquaresQuantity quantity(Scaled a){return {val(a),a.fraction,a.exponent};}
void raw(Sum& sum,double a,double b,double sign=1.,bool half=false){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,half);
}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
template<class Emit> std::optional<Scaled> reduce(Emit emit){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,double,bool half){if(a.fraction==0.||b.fraction==0.)return;
        const int e=a.exponent+b.exponent-static_cast<int>(half);lo=std::min(lo,e);hi=std::max(hi,e);});
    if(lo>hi)return Scaled{};
    const int smin=hi-high,smax=lo-low;if(smin>smax)return std::nullopt;
    const int shift=std::min(std::max(0,smin),smax);Sum sum;
    emit([&](Scaled a,Scaled b,double sign,bool half){if(a.fraction==0.||b.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent-shift;fb.exponent+=b.exponent;
        sum.add(fa,fb,sign,half);});
    return shifted(sum.finish_scaled(),shift);
}
struct Positive{
    double sum{},correction{};int exponent{};
    void add(Scaled a){if(a.fraction==0.)return;if(sum==0.)exponent=a.exponent;
        if(a.exponent>exponent){sum=std::scalbn(sum,exponent-a.exponent);correction=std::scalbn(correction,exponent-a.exponent);exponent=a.exponent;}
        const double x=std::scalbn(a.fraction,a.exponent-exponent),next=sum+x;
        correction+=(sum>=x)?(sum-next)+x:(x-next)+sum;sum=next;}
    Scaled total()const{return shifted(split(sum+correction),exponent);}
};
void require_entries(Index n,Index p,std::size_t cap){
    if(n<0||p<0||(p!=0&&static_cast<std::size_t>(n)>cap/static_cast<std::size_t>(p)))
        throw std::length_error("Box nonlinear least squares workspace exceeds entry limit");
}
Scaled objective(const Vector& r){Sum s;for(Index i=0;i<r.size();++i)raw(s,r(i),r(i),1.,true);return s.finish_scaled();}
Scaled improvement(const Vector& old,const Vector& next){
    Sum s;for(Index i=0;i<old.size();++i){raw(s,old(i),old(i),1.,true);raw(s,next(i),next(i),-1.,true);}
    return s.finish_scaled();
}
Scaled difference(double a,double b){Sum s;raw(s,a,1.);raw(s,b,1.,-1.);return s.finish_scaled();}
bool feasible(const Vector& x,const Vector& l,const Vector& u){return x.allFinite()&&(x.array()>=l.array()).all()&&(x.array()<=u.array()).all();}
bool violation(Scaled g,double x,double l,double u){
    if(l==u||g.fraction==0.)return false;
    return !((x==l&&g.fraction>0.)||(x==u&&g.fraction<0.));
}
struct KKT{
    std::vector<Scaled> gradients,norm2;
    Scaled scaled,relative;
    Index coordinate{-1};
};
KKT stationarity(const Matrix& J,const Vector& r,const Vector& x,const Vector& l,const Vector& u){
    const Index p=J.cols();KKT k;k.gradients.resize(static_cast<std::size_t>(p));k.norm2.resize(static_cast<std::size_t>(p));
    Scaled corrected;bool has_singleton=false;
    for(Index j=0;j<p;++j){
        if(l(j)==u(j))continue;
        Sum grad,norm,den;
        // -1: no nonzero entry yet; -2: multiple entries, or the existing
        // single-residual-row shortcut below handles the whole diagnostic.
        Index singleton=J.rows()==1?-2:-1;
        for(Index i=0;i<J.rows();++i){
            const double a=J(i,j);if(a==0.)continue;
            if(singleton!=-2)singleton=singleton==-1?i:-2;
            raw(grad,a,r(i));raw(norm,a,a);raw(den,std::abs(a),std::abs(r(i)));
        }
        const auto g=grad.finish_scaled(),n=norm.finish_scaled(),d=den.finish_scaled();k.gradients[j]=g;k.norm2[j]=n;
        if(!violation(g,x(j),l(j),u(j)))continue;
        const auto v=div(abs_s(g),sqrt_s(n)),rel=div(abs_s(g),d);
        // Exactly one nonzero entry gives |J_j^T*r|/||J_j|| = |r_i|.
        // Seed the corrected maximum with earlier ordinary contributions,
        // then keep the raw maximum separately for coordinate selection.
        if(singleton>=0){
            if(!has_singleton){corrected=k.scaled;has_singleton=true;}
            const auto exact=abs_s(split(r(singleton)));
            if(compare(exact,corrected)>0)corrected=exact;
        }else if(has_singleton&&compare(v,corrected)>0)corrected=v;
        if(k.coordinate<0||compare(v,k.scaled)>0){k.scaled=v;k.coordinate=j;}
        if(compare(rel,k.relative)>0)k.relative=rel;
    }
    // Preserve the original single-row shortcut and raw coordinate ordering.
    if(J.rows()==1&&k.coordinate>=0)k.scaled=abs_s(split(r(0)));
    else if(has_singleton)k.scaled=corrected;
    return k;
}
struct Geometry{
    std::vector<Index> informative;
    Scaled max_scaled_jacobian;
};
Geometry geometry(const Matrix& J,const Vector& scales,const Vector& l,const Vector& u){
    Geometry g;
    for(Index i=0;i<J.rows();++i){bool any=false;
        for(Index j=0;j<J.cols();++j)if(l(j)!=u(j)&&J(i,j)!=0.){
            any=true;const auto a=abs_s(mul(split(J(i,j)),split(scales(j))));
            if(compare(a,g.max_scaled_jacobian)>0)g.max_scaled_jacobian=a;
        }
        if(any)g.informative.push_back(i);
    }
    return g;
}
Scaled damping_root(const Geometry& g,double mu){return mul(g.max_scaled_jacobian,sqrt_s(split(mu)));}
struct Subproblem{
    Matrix A;Vector b,l,u;
};
std::optional<Subproblem> model(const Matrix& J,const Vector& r,const Vector& x,const Vector& scales,
    const Vector& l,const Vector& u,const Geometry& g,Scaled damp){
    const Index p=J.cols(),m=static_cast<Index>(g.informative.size());Subproblem s;
    s.l.resize(p);s.u.resize(p);
    for(Index j=0;j<p;++j){
        if(l(j)==u(j)){s.l(j)=s.u(j)=0.;continue;}
        const auto bound=[&](double v,double& out){
            if(!std::isfinite(v)){out=v;return true;}
            const auto a=div(difference(v,x(j)),split(scales(j)));out=val(a);
            return std::isfinite(out)&&(a.fraction==0.||out!=0.);
        };
        if(!bound(l(j),s.l(j))||!bound(u(j),s.u(j))||s.l(j)>0.||s.u(j)<0.)return std::nullopt;
    }
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    const auto track=[&](Scaled a){if(a.fraction!=0.){lo=std::min(lo,a.exponent);hi=std::max(hi,a.exponent);}};
    track(damp);
    for(Index i:g.informative){track(split(r(i)));for(Index j=0;j<p;++j)if(l(j)!=u(j))track(mul(split(J(i,j)),split(scales(j))));}
    if(lo>hi)return std::nullopt;
    const int smin=hi-std::numeric_limits<double>::max_exponent+1;
    const int smax=lo-(std::numeric_limits<double>::min_exponent-digits+1);
    if(smin>smax)return std::nullopt;
    const auto materialize=[&](int shift){
        s.A=Matrix::Zero(m+p,p);s.b=Vector::Zero(m+p);
        const auto put=[&](Scaled v,double& out){
            const auto q=shifted(v,-shift);out=val(q);
            return std::isfinite(out)&&(q.fraction==0.||(out!=0.&&std::scalbn(out,-q.exponent)==q.fraction));
        };
        for(Index k=0;k<m;++k){const Index i=g.informative[k];if(!put(split(-r(i)),s.b(k)))return false;
            for(Index j=0;j<p;++j)if(l(j)!=u(j)&&!put(mul(split(J(i,j)),split(scales(j))),s.A(k,j)))return false;}
        for(Index j=0;j<p;++j)if(l(j)!=u(j)&&!put(damp,s.A(m+j,j)))return false;
        return true;
    };
    const int shift=std::min(std::max(hi,smin),smax);
    if(!materialize(shift)&&(shift==smin||!materialize(smin)))return std::nullopt;
    return s;
}
std::optional<double> physical_value(double x,Scaled change,double l,double u){
    const auto q=reduce([&](auto add){add(split(x),split(1.),1.,false);add(change,split(1.),1.,false);});
    if(!q)return std::nullopt;
    double v=val(*q);
    if(!std::isfinite(v)){if(v>0.&&std::isfinite(u))v=u;else if(v<0.&&std::isfinite(l))v=l;else return std::nullopt;}
    // A shifted model bound may round; the actual physical point is always
    // clipped to the original bound and checked, with no tolerance slack.
    v=std::clamp(v,l,u);
    if(v==0.&&q->fraction!=0.&&l!=0.&&u!=0.)return std::nullopt;
    return v;
}
std::optional<Vector> physical_candidate(const Vector& x,const Vector& z,const Vector& scales,const Vector& l,const Vector& u){
    Vector next(x.size());
    for(Index j=0;j<x.size();++j){
        const auto q=physical_value(x(j),mul(split(scales(j)),split(z(j))),l(j),u(j));
        if(!q)return std::nullopt;
        next(j)=*q;
    }
    return feasible(next,l,u)?std::optional<Vector>(std::move(next)):std::nullopt;
}
std::optional<Vector> coordinate_candidate(const Vector& x,const Vector& l,const Vector& u,const Vector& scales,Scaled damp,const KKT& k){
    const Index j=k.coordinate;if(j<0)return std::nullopt;
    Positive denom;denom.add(k.norm2[j]);const auto d=div(damp,split(scales(j)));denom.add(mul(d,d));
    auto step=div(k.gradients[j],denom.total());step.fraction=-step.fraction;
    const auto q=physical_value(x(j),step,l(j),u(j));if(!q||*q==x(j))return std::nullopt;
    Vector next=x;next(j)=*q;return next;
}
std::optional<Scaled> predicted_improvement(const Matrix& J,const Vector& r,const Vector& old,const Vector& next){
    // Accumulate both raw parameter terms so a small actual represented
    // step or huge opposing coordinates do not disappear before J*dx.
    std::vector<Scaled> change(static_cast<std::size_t>(r.size()));
    for(Index i=0;i<J.rows();++i){Sum s;
        for(Index j=0;j<J.cols();++j)if(old(j)!=next(j)){
            raw(s,J(i,j),next(j));raw(s,J(i,j),old(j),-1.);
        }
        change[i]=s.finish_scaled();
    }
    return reduce([&](auto add){for(Index i=0;i<r.size();++i){add(split(r(i)),change[i],-1.,false);add(change[i],change[i],-1.,true);}});
}
double increased(double mu,double max){return mu>=max/4.?max:4.*mu;}
} // namespace

BoxNonlinearLeastSquaresResult solve_box_nonlinear_least_squares(const LeastSquaresProblem& problem,const Vector& initial,
    const Vector& lower,const Vector& upper,const BoxNonlinearLeastSquaresOptions& o){
    const Index p=initial.size();
    if(p<=0||!initial.allFinite()||!problem.residual||!problem.jacobian||
        !std::isfinite(o.scaled_gradient_tolerance)||o.scaled_gradient_tolerance<0.||
        !std::isfinite(o.initial_damping)||!std::isfinite(o.minimum_damping)||!std::isfinite(o.maximum_damping)||
        !(o.minimum_damping>0.&&o.minimum_damping<=o.initial_damping&&o.initial_damping<=o.maximum_damping)||
        !std::isfinite(o.inner_relative_rank_tolerance)||o.inner_relative_rank_tolerance<0.||o.inner_relative_rank_tolerance>=1.||
        !std::isfinite(o.inner_relative_kkt_tolerance)||o.inner_relative_kkt_tolerance<=0.||o.inner_relative_kkt_tolerance>=1.||o.maximum_workspace_entries==0)
        throw std::invalid_argument("Invalid box nonlinear least squares model or options");
    const Vector l=lower.size()?lower:Vector::Constant(p,-inf),u=upper.size()?upper:Vector::Constant(p,inf);
    const Vector scales=o.parameter_scales.size()?o.parameter_scales:Vector::Ones(p);
    if(l.size()!=p||u.size()!=p||scales.size()!=p||!scales.allFinite()||(scales.array()<=0.).any())
        throw std::invalid_argument("Invalid box nonlinear least squares bounds/scales");
    for(Index j=0;j<p;++j)if(std::isnan(l(j))||std::isnan(u(j))||l(j)==inf||u(j)==-inf||l(j)>u(j))
        throw std::invalid_argument("Invalid box nonlinear least squares bound interval");
    if(!feasible(initial,l,u))throw std::invalid_argument("Box nonlinear least squares initial point must be feasible");
    BoxNonlinearLeastSquaresResult out;out.solution=initial;out.damping=o.initial_damping;
    if(o.maximum_residual_evaluations==0){out.status=NumericalStatus::max_iterations;out.message="Initial residual budget exhausted";return out;}
    const auto evaluate=[&](const Vector& x,Index expected)->std::optional<Vector>{
        ++out.residual_evaluations;
        try{Vector r=problem.residual(x);
            if(r.size()<=0||(expected>=0&&r.size()!=expected))throw std::invalid_argument("Box nonlinear least squares residual dimension changed");
            if(!r.allFinite())return std::nullopt;
            return r;
        }catch(const NonfiniteEvaluation&){return std::nullopt;}
    };
    auto r=evaluate(initial,-1);
    if(!r){out.message="Initial residual nonfinite";return out;}
    out.residual=std::move(*r);out.objective=quantity(objective(out.residual));
    const Index m=out.residual.size();bool have_linearization=false;Matrix J;KKT k;Geometry geom;Vector warm;
    std::size_t trials_at_point=0;
    for(;;){
        if(!have_linearization){
            out.scaled_gradient=out.relative_gradient=inf;
            if((l.array()==u.array()).all()||(out.residual.array()==0.).all()){
                out.scaled_gradient=out.relative_gradient=0.;out.status=NumericalStatus::success;return out;}
            if(m>std::numeric_limits<Index>::max()-p)throw std::length_error("Box nonlinear least squares augmented dimension exceeds range");
            require_entries(m+p,p,o.maximum_workspace_entries);
            if(out.jacobian_evaluations>=o.maximum_jacobian_evaluations){out.status=NumericalStatus::max_iterations;out.message="Accepted-point Jacobian budget exhausted";return out;}
            ++out.jacobian_evaluations;
            try{J=problem.jacobian(out.solution);}catch(const NonfiniteEvaluation&){out.status=NumericalStatus::numerical_failure;out.message="Accepted-point Jacobian nonfinite";return out;}
            if(J.rows()!=m||J.cols()!=p)throw std::invalid_argument("Box nonlinear least squares Jacobian dimension mismatch");
            if(!J.allFinite()){out.status=NumericalStatus::numerical_failure;out.message="Accepted-point Jacobian nonfinite";return out;}
            k=stationarity(J,out.residual,out.solution,l,u);out.scaled_gradient=val(k.scaled);out.relative_gradient=val(k.relative);
            if(compare(k.scaled,split(o.scaled_gradient_tolerance))<=0){out.status=NumericalStatus::success;return out;}
            geom=geometry(J,scales,l,u);have_linearization=true;trials_at_point=0;warm.resize(0);
        }
        if(out.trials>=o.maximum_trials||out.residual_evaluations>=o.maximum_residual_evaluations){
            out.status=NumericalStatus::max_iterations;out.message="Box nonlinear least squares trial/residual budget exhausted";return out;}
        const auto remaining=o.maximum_total_passive_solves-out.passive_solves;
        if((remaining==0||o.maximum_inner_passive_solves==0)&&!o.coordinate_fallback){
            out.status=NumericalStatus::max_iterations;out.message="Bounded linear subproblem passive-solve budget exhausted";return out;}
        if(trials_at_point>0)++out.reused_linearization_trials;
        ++trials_at_point;++out.trials;
        const double mu=out.damping;const auto damp=damping_root(geom,mu);
        std::optional<Vector> candidate;bool range_failure=false,inner_limited=false;
        if(remaining&&o.maximum_inner_passive_solves){
            const auto sub=model(J,out.residual,out.solution,scales,l,u,geom,damp);
            if(sub){
                BoundedLeastSquaresOptions options;
                options.maximum_passive_solves=std::min(o.maximum_inner_passive_solves,remaining);
                options.relative_rank_tolerance=o.inner_relative_rank_tolerance;options.relative_kkt_tolerance=o.inner_relative_kkt_tolerance;
                if(o.warm_start_inner&&warm.size()==p&&feasible(warm,sub->l,sub->u)){options.initial=warm;++out.inner_warm_starts;}
                ++out.inner_solves;const auto fit=solve_bounded_least_squares(sub->A,sub->b,sub->l,sub->u,options);
                out.passive_solves+=fit.passive_solves;out.qr_factorizations+=fit.qr_factorizations;out.svd_factorizations+=fit.svd_factorizations;
                if(fit.complete()){warm=fit.coefficients;candidate=physical_candidate(out.solution,fit.coefficients,scales,l,u);range_failure=!candidate;}
                else{inner_limited=fit.status==NumericalStatus::max_iterations;range_failure=fit.status==NumericalStatus::numerical_failure;}
            }else range_failure=true;
        }else inner_limited=true;
        if(candidate&&*candidate==out.solution)candidate.reset();
        auto predicted=candidate?predicted_improvement(J,out.residual,out.solution,*candidate):std::optional<Scaled>{};
        if(o.coordinate_fallback&&(!candidate||!predicted||predicted->fraction<=0.)){
            ++out.coordinate_fallbacks;
            const auto c=coordinate_candidate(out.solution,l,u,scales,damp,k);
            if(c){candidate=c;predicted=predicted_improvement(J,out.residual,out.solution,*candidate);}
        }
        if(candidate&&*candidate!=out.solution&&feasible(*candidate,l,u)){
            auto trial=evaluate(*candidate,m);
            if(trial){
                const auto actual=improvement(out.residual,*trial);
                if(actual.fraction>0.){
                    out.solution=std::move(*candidate);out.residual=std::move(*trial);out.objective=quantity(objective(out.residual));++out.accepted_steps;
                    if(predicted&&predicted->fraction>0.){
                        const auto ratio=div(actual,*predicted);
                        if(compare(ratio,split(.75))>=0)out.damping=std::max(o.minimum_damping,mu/3.);
                        else if(compare(ratio,split(.25))<0)out.damping=increased(mu,o.maximum_damping);
                    }else out.damping=increased(mu,o.maximum_damping);
                    have_linearization=false;continue;
                }
            }else ++out.nonfinite_trials;
        }
        const double next=increased(mu,o.maximum_damping);
        if(next==mu){
            if(!candidate&&inner_limited&&!o.coordinate_fallback){out.status=NumericalStatus::max_iterations;out.message="Bounded linear subproblem budget unresolved";}
            else if(!candidate&&range_failure){out.status=NumericalStatus::numerical_failure;out.message="Damped model or physical candidate range unresolved";}
            else{out.status=NumericalStatus::tolerance_not_met;out.message="No verified feasible improvement at maximum damping";}
            return out;
        }
        out.damping=next;
    }
}

} // namespace control_library

#include <control_library/bounded_huber_regression.hpp>
#include <control_library/bounded_least_squares.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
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
constexpr double inf=std::numeric_limits<double>::infinity(),eps=std::numeric_limits<double>::epsilon();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
Scaled abs_s(Scaled a){a.fraction=std::abs(a.fraction);return a;}
Scaled divide(Scaled a,Scaled b){if(a.fraction==0.)return {};auto c=split(a.fraction/b.fraction);c.exponent+=a.exponent-b.exponent;return c;}
Scaled multiply(Scaled a,Scaled b){if(a.fraction==0.||b.fraction==0.)return {};auto c=split(a.fraction*b.fraction);c.exponent+=a.exponent+b.exponent;return c;}
Scaled shifted(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled sqrt_s(Scaled a){if(a.fraction==0.)return {};if(a.exponent%2!=0){a.fraction*=2.;--a.exponent;}return shifted(split(std::sqrt(a.fraction)),a.exponent/2);}
int compare_abs(Scaled a,Scaled b){a=abs_s(a);b=abs_s(b);if(a.fraction==0.||b.fraction==0.)return(a.fraction>0.)-(b.fraction>0.);return a.exponent==b.exponent?(a.fraction>b.fraction)-(a.fraction<b.fraction):a.exponent>b.exponent?1:-1;}
BoundedHuberObjective output(Scaled s){return {value(s),s.fraction,s.exponent};}
void raw(Sum& sum,double a,double b,double sign=1.){if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
bool add_scaled(Sum& sum,Scaled a,Scaled b,double sign=1.,bool half=false){
    if(a.fraction==0.||b.fraction==0.)return true;
    const int e=a.exponent+b.exponent;if(e<low||e>high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    sum.add(fa,fb,sign,half);return true;
}

// Exact raw residual expansion; rounding a huge residual to a single
// mantissa can discard a small coefficient effect, which later reappears
// after opposing clipped scores or loss changes cancel.
bool expand(Sum remaining,std::vector<Scaled>& components,Scaled& first){
    components.clear();constexpr std::size_t cap=static_cast<std::size_t>((limit-base)/(digits-1)+4);
    for(std::size_t k=0;k<cap;++k){auto copy=remaining;const auto leading=copy.finish_scaled();
        // Before the first subtraction, this is also the original raw
        // residual's normalized value, including exact zero. Reuse it
        // rather than finishing a second identical copy of that sum.
        if(k==0)first=leading;
        if(leading.fraction==0.)return true;
        components.push_back(leading);if(!add_scaled(remaining,leading,split(1.),-1.))return false;}
    return false;
}

template<class Emit> std::optional<Scaled> reduce_three(Emit emit){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,Scaled c,double,bool){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        const int e=a.exponent+b.exponent+c.exponent;lo=std::min(lo,e);hi=std::max(hi,e);});
    if(lo>hi)return Scaled{};
    const int s_min=hi-high,s_max=lo-low;if(s_min>s_max)return std::nullopt;
    const int shift=std::min(std::max(0,s_min),s_max);Sum sum;
    emit([&](Scaled a,Scaled b,Scaled c,double sign,bool half){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
        fa.exponent+=a.exponent+c.exponent-shift;fb.exponent+=b.exponent;
        sum.add(fa,fb,sign*c.fraction,half);});
    return shifted(sum.finish_scaled(),shift);
}
struct Row {
    Scaled residual,standardized,forward_bound,weight_root,inverse_sigma,inverse_sigma2;
    std::vector<Scaled> exact_residual;
    bool clipped{};
};
struct Eval {std::vector<Row> rows;std::vector<Scaled> gradients;Scaled loss;double kkt{inf},scaled_kkt{inf};std::size_t clipped{};bool valid{};};

// Original represented residual components are used in each quadratic or
// linear loss term. In particular a pair of huge clipped residuals whose
// leading mantissas round identically can still change the Huber objective.
template<class Add> void loss_terms(const Row& r,Scaled delta,double sign,Add add){
    if(r.clipped){
        const double orientation=r.residual.fraction<0.?-1.:1.;
        for(const auto a:r.exact_residual)add(a,delta,r.inverse_sigma,sign*orientation,false);
        add(delta,delta,split(1.),-sign,true);
    }else for(const auto a:r.exact_residual)for(const auto b:r.exact_residual)add(a,b,r.inverse_sigma2,sign,true);
}
bool identical_magnitude(const Row& a,const Row& b){
    if(a.exact_residual.size()!=b.exact_residual.size())return false;
    const double sign=(a.residual.fraction<0.)==(b.residual.fraction<0.)?1.:-1.;
    for(std::size_t k=0;k<a.exact_residual.size();++k)if(a.exact_residual[k].exponent!=b.exact_residual[k].exponent||
        a.exact_residual[k].fraction!=sign*b.exact_residual[k].fraction)return false;
    return true;
}
std::optional<int> compare_loss(const Eval& a,const Eval& b,Scaled delta){
    const auto q=reduce_three([&](auto add){for(std::size_t i=0;i<a.rows.size();++i){const auto& x=a.rows[i];const auto& y=b.rows[i];
        if(identical_magnitude(x,y))continue;
        if(x.clipped&&y.clipped){
            // Constants cancel algebraically, even when each total is huge.
            const double sx=x.residual.fraction<0.?-1.:1.,sy=y.residual.fraction<0.?-1.:1.;
            for(const auto r:x.exact_residual)add(r,delta,x.inverse_sigma,sx,false);
            for(const auto r:y.exact_residual)add(r,delta,y.inverse_sigma,-sy,false);
        }else{loss_terms(x,delta,1.,add);loss_terms(y,delta,-1.,add);}}});
    if(!q)return std::nullopt;
    return(q->fraction>0.)-(q->fraction<0.);
}

// Standardized column 2-norms determine a complementary gradient criterion:
// an enormous opposing residual pair cannot by itself make a physically
// significant remaining score look relatively stationary. Accumulate scaled
// nonnegative squares without forming an overflowing column norm.
std::vector<Scaled> column_norms(const Matrix& A,const Vector& sigma){
    std::vector<Scaled> result(static_cast<std::size_t>(A.cols()));
    for(Index j=0;j<A.cols();++j){int exponent=0;double sum=0.,correction=0.;
        for(Index i=0;i<A.rows();++i){auto q=divide(split(A(i,j)),split(sigma(i)));if(q.fraction==0.)continue;
            q=multiply(q,q);if(sum==0.)exponent=q.exponent;
            if(q.exponent>exponent){sum=std::scalbn(sum,exponent-q.exponent);correction=std::scalbn(correction,exponent-q.exponent);exponent=q.exponent;}
            const double term=std::scalbn(q.fraction,q.exponent-exponent),next=sum+term;
            correction+=(sum>=term)?(sum-next)+term:(term-next)+sum;sum=next;}
        result[static_cast<std::size_t>(j)]=sqrt_s(shifted(split(sum+correction),exponent));}
    return result;
}
Eval evaluate(const Matrix& A,const Vector& b,const Vector& x,const Vector& sigma,const Vector& lower,const Vector& upper,
    const std::vector<Scaled>& norms,const BoundedHuberOptions& o){
    Eval e;e.rows.resize(static_cast<std::size_t>(A.rows()));e.gradients.resize(static_cast<std::size_t>(A.cols()));const auto delta=split(o.delta);
    for(Index i=0;i<A.rows();++i){Sum r,forward;raw(r,b(i),1.,-1.);raw(forward,std::abs(b(i)),1.);
        for(Index j=0;j<A.cols();++j){raw(r,A(i,j),x(j));raw(forward,std::abs(A(i,j)),std::abs(x(j)));}
        auto& row=e.rows[static_cast<std::size_t>(i)];
        if(!expand(r,row.exact_residual,row.residual))return e;
        row.inverse_sigma=divide(split(1.),split(sigma(i)));row.inverse_sigma2=multiply(row.inverse_sigma,row.inverse_sigma);
        row.standardized=divide(row.residual,split(sigma(i)));
        const auto scale=divide(forward.finish_scaled(),split(sigma(i)));
        row.forward_bound=compare_abs(scale,delta)>0?delta:scale;
        // Determine clipping against the exact original physical product
        // delta*sigma, not a standardized residual rounded across the kink.
        if(row.residual.fraction!=0.){
            auto kink=r;raw(kink,o.delta,sigma(i),row.residual.fraction>0.?-1.:1.);
            const auto d=kink.finish_scaled();row.clipped=(row.residual.fraction>0.&&d.fraction>0.)||
                (row.residual.fraction<0.&&d.fraction<0.);
        }
        if(row.clipped){++e.clipped;
            // Exact physical kink comparison can be just outside while the
            // reported standardized quotient rounds to the boundary. Keep
            // the represented majorizer weight in its mathematical (0,1].
            row.weight_root=compare_abs(row.standardized,delta)>0?sqrt_s(divide(delta,abs_s(row.standardized))):split(1.);
        }else row.weight_root=split(1.);
    }
    const auto loss=reduce_three([&](auto add){for(const auto& row:e.rows)loss_terms(row,delta,1.,add);});
    if(!loss||loss->fraction<0.)return e;
    e.loss=*loss;e.kkt=0.;e.scaled_kkt=0.;
    for(Index j=0;j<A.cols();++j){
        if(lower(j)==upper(j))continue; // Fixed coordinate has no feasible variation.
        const auto gradient=reduce_three([&](auto add){for(Index i=0;i<A.rows();++i){const auto& row=e.rows[static_cast<std::size_t>(i)];
            if(row.clipped)add(split(A(i,j)),delta,row.inverse_sigma,row.residual.fraction<0.?-1.:1.,false);
            else for(const auto r:row.exact_residual)add(split(A(i,j)),r,row.inverse_sigma2,1.,false);}});
        if(!gradient){e.kkt=inf;e.scaled_kkt=inf;return e;}
        e.gradients[static_cast<std::size_t>(j)]=*gradient;
        if(gradient->fraction==0.||(x(j)==lower(j)&&gradient->fraction>0.)||(x(j)==upper(j)&&gradient->fraction<0.))continue;
        const auto scale=reduce_three([&](auto add){for(Index i=0;i<A.rows();++i){const auto& row=e.rows[static_cast<std::size_t>(i)];
            add(split(std::abs(A(i,j))),row.inverse_sigma,row.forward_bound,1.,false);}});
        if(!scale||scale->fraction==0.||norms[static_cast<std::size_t>(j)].fraction==0.){e.kkt=inf;e.scaled_kkt=inf;return e;}
        const double ratio=std::abs(value(divide(*gradient,*scale)));
        if(!std::isfinite(ratio)){e.kkt=inf;e.scaled_kkt=inf;return e;}
        const double normalized=std::abs(value(divide(*gradient,norms[static_cast<std::size_t>(j)])));
        e.kkt=std::max(e.kkt,std::nextafter(ratio*(1.+16.*eps),inf));
        e.scaled_kkt=std::max(e.scaled_kkt,std::nextafter(normalized*(1.+16.*eps),inf));
    }
    e.valid=true;return e;
}

bool weighted_design(const Matrix& A,const Vector& b,const Vector& sigma,const Eval& e,Matrix& weighted,Vector& rhs){
    const Index n=A.rows(),p=A.cols();std::vector<Scaled> factors(static_cast<std::size_t>(n));
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    const auto track=[&](Scaled a){if(a.fraction!=0.){lo=std::min(lo,a.exponent);hi=std::max(hi,a.exponent);}};
    for(Index i=0;i<n;++i){const auto factor=divide(e.rows[static_cast<std::size_t>(i)].weight_root,split(sigma(i)));
        factors[static_cast<std::size_t>(i)]=factor;track(multiply(factor,split(b(i))));
        for(Index j=0;j<p;++j)track(multiply(factor,split(A(i,j))));}
    weighted.resize(n,p);rhs.resize(n);
    if(lo>hi){weighted.setZero();rhs.setZero();return true;}
    const int minimum_shift=hi-std::numeric_limits<double>::max_exponent;
    const int maximum_shift=lo-(std::numeric_limits<double>::min_exponent-digits+1);
    if(minimum_shift>maximum_shift)return false;
    int shift=0;if(hi>450||lo<-450)shift=std::min(std::max(hi-200,minimum_shift),maximum_shift);
    const auto attempt=[&](int e_shift){
        const auto convert=[&](Scaled s,double& v){v=value(shifted(s,-e_shift));
            return std::isfinite(v)&&(s.fraction==0.||(v!=0.&&std::scalbn(v,e_shift-s.exponent)==s.fraction));};
        for(Index i=0;i<n;++i){const auto f=factors[static_cast<std::size_t>(i)];
            if(!convert(multiply(f,split(b(i))),rhs(i)))return false;
            for(Index j=0;j<p;++j)if(!convert(multiply(f,split(A(i,j))),weighted(i,j)))return false;}
        return true;};
    // One common exact power-of-two shift changes no surrogate minimizer.
    // A nonzero weighted entry may not silently vanish at materialization.
    return attempt(shift)||(shift!=minimum_shift&&attempt(minimum_shift));
}
std::optional<Vector> interpolate(const Vector& a,const Vector& b,double t){
    Vector c(a.size());for(Index j=0;j<a.size();++j){Sum sum;raw(sum,a(j),1.-t);raw(sum,b(j),t);c(j)=sum.finish();if(!std::isfinite(c(j)))return std::nullopt;}return c;
}
bool feasible(const Vector& x,const Vector& l,const Vector& u){return x.allFinite()&&(x.array()>=l.array()).all()&&(x.array()<=u.array()).all();}
std::optional<Vector> coordinate_candidate(const Vector& x,const Vector& l,const Vector& u,const Eval& e,
    const std::vector<Scaled>& norms){
    Index selected=-1;Scaled best{};
    for(Index j=0;j<x.size();++j){const auto g=e.gradients[static_cast<std::size_t>(j)],n=norms[static_cast<std::size_t>(j)];
        if(l(j)==u(j)||g.fraction==0.||n.fraction==0.||(x(j)==l(j)&&g.fraction>0.)||(x(j)==u(j)&&g.fraction<0.))continue;
        const auto magnitude=abs_s(divide(g,n));if(compare_abs(magnitude,best)>0){best=magnitude;selected=j;}}
    if(selected<0)return std::nullopt;
    const auto g=e.gradients[static_cast<std::size_t>(selected)],n=norms[static_cast<std::size_t>(selected)];
    auto step=divide(divide(g,n),n);step.fraction=-step.fraction;
    // L_j = ||A_j / sigma||^2 is a coordinate gradient Lipschitz bound
    // for Huber loss. The projected step is a bounded descent proposal,
    // never a certificate; require the same actual represented loss check.
    const auto target=reduce_three([&](auto add){add(split(x(selected)),split(1.),split(1.),1.,false);add(step,split(1.),split(1.),1.,false);});
    if(!target)return std::nullopt;
    double t=value(*target);
    if(!std::isfinite(t))t=std::copysign(std::numeric_limits<double>::max(),t);
    t=std::min(u(selected),std::max(l(selected),t));
    if(t==x(selected)){const double direction=step.fraction>0.?inf:-inf;
        t=std::nextafter(t,direction);t=std::min(u(selected),std::max(l(selected),t));}
    if(!std::isfinite(t)||t==x(selected))return std::nullopt;
    Vector c=x;c(selected)=t;return c;
}
void rank_diagnostic(const Matrix& A,const BoundedHuberOptions& o,BoundedHuberResult& result){
    Matrix normalized(A.rows(),A.cols());
    for(Index j=0;j<A.cols();++j){const double a=A.col(j).cwiseAbs().maxCoeff();const int e=a==0.?0:std::ilogb(a);
        for(Index i=0;i<A.rows();++i){normalized(i,j)=std::scalbn(A(i,j),-e);if(!std::isfinite(normalized(i,j))||std::scalbn(normalized(i,j),e)!=A(i,j))return;}}
    Eigen::JacobiSVD<Matrix> svd(normalized);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite())return;
    const auto& s=svd.singularValues();const double cutoff=std::max(o.relative_rank_tolerance,eps*static_cast<double>(std::max(A.rows(),A.cols())));
    const double threshold=cutoff*s(0);
    result.data_rank=(s.array()>threshold).count();
    // The singular values are sorted descending. Inspect a rounded tie
    // only at the first excluded value; all other tied values have the
    // same exact product discrepancy. Every nonzero column was scaled to
    // a largest entry in [1,2), so nonzero s(0)>=1 and the cutoff has an
    // epsilon floor. The FMA discrepancy at this normal product cannot
    // underflow: its nonzero dyadic gap is well inside the binary64 range.
    if(result.data_rank<s.size()&&threshold>0.&&s(result.data_rank)==threshold&&
        std::fma(-cutoff,s(0),threshold)>0.){
        do{++result.data_rank;}while(result.data_rank<s.size()&&s(result.data_rank)==threshold);
    }
    result.rank_available=true;
}
void store(const Vector& x,const Eval& e,BoundedHuberResult& out){
    out.coefficients=x;out.residual.resize(static_cast<Index>(e.rows.size()));out.standardized_residual.resize(out.residual.size());
    for(Index i=0;i<out.residual.size();++i){const auto& r=e.rows[static_cast<std::size_t>(i)];out.residual(i)=value(r.residual);out.standardized_residual(i)=value(r.standardized);}
    out.objective=output(e.loss);out.relative_kkt=e.kkt;out.scaled_gradient_kkt=e.scaled_kkt;out.clipped_rows=e.clipped;
}

} // namespace

BoundedHuberResult solve_bounded_huber_regression(const Matrix& A,const Vector& b,const Vector& lower,const Vector& upper,const BoundedHuberOptions& o){
    const Index n=A.rows(),p=A.cols();
    const auto positive=[](double x){return std::isfinite(x)&&x>0.;};
    if(n<=0||p<=0||b.size()!=n||!A.allFinite()||!b.allFinite()||(lower.size()&&lower.size()!=p)||(upper.size()&&upper.size()!=p)||
        (o.observation_scale.size()&&(o.observation_scale.size()!=n||!o.observation_scale.allFinite()||(o.observation_scale.array()<=0.).any()))||
        (o.initial.size()&&(o.initial.size()!=p||!o.initial.allFinite()))||!positive(o.delta)||
        !positive(o.relative_kkt_tolerance)||o.relative_kkt_tolerance>=1.||!positive(o.scaled_gradient_tolerance)||!positive(o.inner_relative_kkt_tolerance)||o.inner_relative_kkt_tolerance>=1.||
        !std::isfinite(o.relative_rank_tolerance)||o.relative_rank_tolerance<0.||o.relative_rank_tolerance>=1.||
        o.maximum_objective_evaluations==0||o.maximum_workspace_entries==0)
        throw std::invalid_argument("Invalid bounded Huber input or options");
    if(static_cast<std::size_t>(n)>o.maximum_workspace_entries/static_cast<std::size_t>(p)||
        static_cast<std::size_t>(p)>o.maximum_workspace_entries/static_cast<std::size_t>(p))throw std::length_error("Bounded Huber design exceeds workspace cap");
    const Vector l=lower.size()?lower:Vector::Constant(p,-inf),u=upper.size()?upper:Vector::Constant(p,inf);
    if(l.array().isNaN().any()||u.array().isNaN().any()||(l.array()>u.array()).any()||(l.array()==inf).any()||(u.array()==-inf).any())
        throw std::invalid_argument("Invalid bounded Huber physical bounds");
    Vector x=o.initial.size()?o.initial:Vector::Zero(p).cwiseMax(l).cwiseMin(u).eval();
    if(!feasible(x,l,u))throw std::invalid_argument("Bounded Huber initial point is not box feasible");
    const Vector sigma=o.observation_scale.size()?o.observation_scale:Vector::Ones(n);
    BoundedHuberResult out;out.coefficients=x;rank_diagnostic(A,o,out);
    const auto norms=column_norms(A,sigma);
    Eval current=evaluate(A,b,x,sigma,l,u,norms,o);++out.objective_evaluations;
    if(!current.valid){out.message="Original initial Huber objective or clipped-score KKT range unresolved";return out;}
    store(x,current,out);
    const auto complete=[&](){return current.kkt<=o.relative_kkt_tolerance&&current.scaled_kkt<=o.scaled_gradient_tolerance;};
    if(complete()){out.status=NumericalStatus::success;return out;}
    Matrix weighted;Vector rhs;
    while(out.iterations<o.maximum_iterations){
        if(out.passive_solves>=o.maximum_passive_solves||o.maximum_inner_passive_solves==0||out.objective_evaluations>=o.maximum_objective_evaluations){
            out.status=NumericalStatus::max_iterations;out.message="Bounded Huber work budget exhausted";return out;}
        if(!weighted_design(A,b,sigma,current,weighted,rhs)){out.message="Weighted majorizer cannot be materialized without losing a represented entry";return out;}
        BoundedLeastSquaresOptions inner;inner.relative_kkt_tolerance=o.inner_relative_kkt_tolerance;
        inner.relative_rank_tolerance=o.relative_rank_tolerance;inner.maximum_refinements=o.maximum_inner_refinements;
        inner.maximum_passive_solves=std::min(o.maximum_inner_passive_solves,o.maximum_passive_solves-out.passive_solves);
        if(o.warm_start)inner.initial=x;
        ++out.iterations;
        const auto fit=solve_bounded_least_squares(weighted,rhs,l,u,inner);
        out.passive_solves+=fit.passive_solves;out.qr_factorizations+=fit.qr_factorizations;out.svd_factorizations+=fit.svd_factorizations;out.inner_refinements+=fit.refinements;
        if(!fit.complete()||!feasible(fit.coefficients,l,u)){
            out.status=fit.complete()?NumericalStatus::numerical_failure:fit.status;out.message="Inner weighted BVLS unresolved: "+fit.message;return out;}
        bool accepted=false,unresolved_change=false,budget_exhausted=false;
        const auto attempt=[&](const Vector& target){
            double t=1.;
            for(std::size_t k=0;;++k){
                if(out.objective_evaluations>=o.maximum_objective_evaluations){budget_exhausted=true;return;}
                if(k!=0){t*=.5;if(t==0.)break;++out.backtracking_trials;}
                const auto candidate=k==0?std::optional<Vector>(target):interpolate(x,target,t);
                if(!candidate||!feasible(*candidate,l,u))break;
                if((candidate->array()==x.array()).all())break;
                Eval trial=evaluate(A,b,*candidate,sigma,l,u,norms,o);++out.objective_evaluations;
                if(trial.valid){const auto change=compare_loss(trial,current,split(o.delta));
                    if(change&&(*change<0||(*change==0&&trial.kkt<=o.relative_kkt_tolerance&&trial.scaled_kkt<=o.scaled_gradient_tolerance))){
                        x=*candidate;current=std::move(trial);++out.accepted_updates;store(x,current,out);accepted=true;return;}
                    unresolved_change|=!change.has_value();
                }else unresolved_change=true;
                if(k==o.maximum_backtracking)break;
            }
        };
        attempt(fit.coefficients);
        if(!accepted&&!budget_exhausted&&o.coordinate_fallback){
            const auto target=coordinate_candidate(x,l,u,current,norms);
            if(target){++out.coordinate_fallback_attempts;attempt(*target);if(accepted)++out.coordinate_fallback_updates;}
        }
        if(budget_exhausted){out.status=NumericalStatus::max_iterations;out.message="Huber candidate evaluation budget exhausted";return out;}
        if(accepted){if(complete()){out.status=NumericalStatus::success;out.message.clear();return out;}continue;}
        out.status=unresolved_change?NumericalStatus::numerical_failure:NumericalStatus::tolerance_not_met;
        out.message=unresolved_change?"Actual Huber loss comparison unresolved":"No verified Huber decrease before original clipped-score KKT";return out;
    }
    out.status=NumericalStatus::max_iterations;out.message="Outer Huber iteration limit reached before original KKT";return out;
}

} // namespace control_library

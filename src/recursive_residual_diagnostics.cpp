#include <control_library/recursive_residual_diagnostics.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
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
Scaled divided(Scaled a,Scaled b){if(a.fraction==0.)return {};auto c=split(a.fraction/b.fraction);c.exponent+=a.exponent-b.exponent;return c;}
Scaled squared(Scaled a){if(a.fraction==0.)return {};auto c=split(a.fraction*a.fraction);c.exponent+=2*a.exponent;return c;}
RecursiveResidualValue report(Scaled a){return {value(a),a.fraction,a.exponent};}
void require_entries(Index n,Index p,std::size_t cap){if(p<=0||n<0||static_cast<std::size_t>(n)>cap/static_cast<std::size_t>(p))throw std::length_error("Recursive residual training workspace exceeds entry budget");}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int product_low=base+3*digits,product_high=limit-std::numeric_limits<std::size_t>::digits-16;
bool add_scaled(Sum& sum,Scaled a,Scaled b,double sign=1.){
    if(a.fraction==0.||b.fraction==0.)return true;
    if(a.exponent+b.exponent<product_low||a.exponent+b.exponent>product_high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    sum.add(fa,fb,sign,false);return true;
}
std::optional<Scaled> rotation(Scaled a,Scaled x,Scaled b,Scaled y,Scaled norm){
    Sum sum;if(!add_scaled(sum,a,x)||!add_scaled(sum,b,y))return std::nullopt;
    return divided(sum.finish_scaled(),norm);
}
// Factor entries use an ordinary safe Givens path, with original signed
// product replay at cancellation/underflow/overflow. The transformed response
// uses exponent-separated rotations unconditionally.
std::optional<double> factor_rotation(double a,double x,double b,double y,double h){
    if(x==0.&&y==0.)return 0.;
    const double c=a/h,s=b/h,l=c*x,r=s*y,q=l+r;
    if(std::isfinite(q)&&std::isnormal(q)&&std::abs(q)>32.*eps*(std::abs(l)+std::abs(r))&&
        (a==0.||x==0.||std::isnormal(l))&&(b==0.||y==0.||std::isnormal(r)))return q;
    const auto exact=rotation(split(a),split(x),split(b),split(y),split(h));
    if(!exact)return std::nullopt;
    const double v=value(*exact);
    if(!std::isfinite(v)||(exact->fraction!=0.&&v==0.))return std::nullopt;
    return v;
}
struct Factor {
    Matrix R;
    std::vector<Scaled> rhs;
    std::vector<int> exponents;
    std::vector<std::vector<Scaled>> center;
    // Scale changes occur using only the current row and previously accepted
    // information factor. They preserve every existing represented entry.
    bool normalize(const Vector& raw,Vector& x,std::size_t& rescalings){
        x.resize(raw.size());
        for(Index j=0;j<raw.size();++j){
            const double a=raw(j);const int old=exponents[static_cast<std::size_t>(j)];
            double q=std::scalbn(a,-old);
            if(std::isfinite(q)&&std::abs(q)<=0x1p900&&std::scalbn(q,old)==a){x(j)=q;continue;}
            if(a==0.){x(j)=0.;continue;}
            const int f=std::ilogb(std::abs(a));
            // Shift only as far as necessary for a comfortably representable
            // incoming component or recovery of an underflowed tiny row.
            const int next=(!std::isfinite(q)||std::abs(q)>0x1p900||f-old>=900)?f-899:f+1000;
            const int delta=next-old;
            if(delta==0)return false;
            q=std::scalbn(a,-next);
            if(!std::isfinite(q)||std::abs(q)>0x1p900||std::scalbn(q,next)!=a)return false;
            for(Index i=0;i<R.rows();++i){const double v=std::scalbn(R(i,j),-delta);
                if(!std::isfinite(v)||std::abs(v)>0x1p900||std::scalbn(v,delta)!=R(i,j))return false;}
            for(Index i=0;i<R.rows();++i)R(i,j)=std::scalbn(R(i,j),-delta);
            exponents[static_cast<std::size_t>(j)]=next;
            for(auto& c:center[static_cast<std::size_t>(j)])if(c.fraction!=0.)c.exponent+=delta;
            x(j)=q;++rescalings;
        }
        return true;
    }
    std::optional<Scaled> centered(const Vector& x,double observation) const {
        Sum sum;if(!add_scaled(sum,split(observation),split(1.)))return std::nullopt;
        for(Index j=0;j<x.size();++j)for(const auto c:center[static_cast<std::size_t>(j)])
            if(!add_scaled(sum,split(x(j)),c,-1.))return std::nullopt;
        return sum.finish_scaled();
    }
    std::optional<std::vector<Scaled>> solve() const {
        const Index p=R.rows();std::vector<Scaled> c(static_cast<std::size_t>(p));
        for(Index j=p;j-- >0;){
            if(!(R(j,j)>0.))return std::nullopt;
            Sum sum;if(!add_scaled(sum,rhs[static_cast<std::size_t>(j)],split(1.)))return std::nullopt;
            for(Index k=j+1;k<p;++k)if(!add_scaled(sum,split(R(j,k)),c[static_cast<std::size_t>(k)],-1.))return std::nullopt;
            c[static_cast<std::size_t>(j)]=divided(sum.finish_scaled(),split(R(j,j)));
        }
        return c;
    }
    std::optional<Scaled> append(Vector x,Scaled observation){
        Scaled b=observation;
        for(Index j=0;j<x.size();++j){
            const double a=R(j,j),d=x(j),h=std::hypot(a,d);
            if(!std::isfinite(h))return std::nullopt;
            if(h==0.)continue;
            if(d==0.)continue; // a is nonnegative, existing row unchanged
            const Scaled h_s=split(h),a_s=split(a),d_s=split(d),negative_d=split(-d);
            for(Index k=j+1;k<x.size();++k){const double up=R(j,k),lo=x(k);
                const auto top=factor_rotation(a,up,d,lo,h),bottom=factor_rotation(a,lo,-d,up,h);
                if(!top||!bottom)return std::nullopt;
                R(j,k)=*top;x(k)=*bottom;
            }
            const auto upper=rhs[static_cast<std::size_t>(j)];
            const auto top=rotation(a_s,upper,d_s,b,h_s),bottom=rotation(a_s,b,negative_d,upper,h_s);
            if(!top||!bottom)return std::nullopt;
            rhs[static_cast<std::size_t>(j)]=*top;b=*bottom;R(j,j)=h;x(j)=0.;
        }
        return b;
    }
};

bool less_magnitude(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction!=0.;
    if(b.fraction==0.)return false;
    return a.exponent==b.exponent?std::abs(a.fraction)<std::abs(b.fraction):a.exponent<b.exponent;
}
struct CenteredTraining {Factor factor;Scaled magnitude;};
std::optional<CenteredTraining> replay_center(const Matrix& initial,const Vector& y,const Factor& origin,
        std::vector<std::vector<Scaled>> baseline){
    const Index p=initial.cols();
    Factor f{Matrix::Zero(p,p),std::vector<Scaled>(static_cast<std::size_t>(p)),origin.exponents,std::move(baseline)};
    Scaled magnitude{};
    for(Index i=0;i<initial.rows();++i){
        const Vector row=initial.row(i).transpose();const auto centered=f.centered(row,y(i));
        if(!centered||!f.append(row,*centered))return std::nullopt;
        if(less_magnitude(magnitude,*centered))magnitude={std::abs(centered->fraction),centered->exponent};
    }
    if((f.R.diagonal().array()<=0.).any())return std::nullopt;
    return CenteredTraining{std::move(f),magnitude};
}

// Nonnegative sum in a movable exponent. Squared standardized residuals can
// exceed the exact accumulator's raw exponent range; preserve their scale
// without subtracting nearly equal positive terms. Near a statistical bound,
// replay the represented standardized squares exactly instead of relying on
// the rounded moving sum.
struct Energy {
    int exponent{};double sum{},correction{};
    void add(Scaled v){v=squared(v);if(v.fraction==0.)return;
        if(sum==0.)exponent=v.exponent;
        if(v.exponent>exponent){sum=std::scalbn(sum,exponent-v.exponent);correction=std::scalbn(correction,exponent-v.exponent);exponent=v.exponent;}
        const double t=std::scalbn(v.fraction,v.exponent-exponent),next=sum+t;
        correction+=(sum>=t)?(sum-next)+t:(t-next)+sum;sum=next;
    }
    Scaled total() const {auto a=split(sum+correction);if(a.fraction!=0.)a.exponent+=exponent;return a;}
};
bool above(Scaled a,double bound){
    if(a.fraction==0.)return false;
    const auto z=split(bound);const double f=std::abs(a.fraction);
    return a.exponent==z.exponent?f>z.fraction:a.exponent>z.exponent;
}
bool sum_crosses(const Sum& raw,double boundary){
    auto copy=raw;const auto s=copy.finish_scaled();if(s.fraction==0.)return false;
    auto delta=raw;
    if(!add_scaled(delta,split(boundary),split(1.),s.fraction>0.?-1.:1.))return above(s,boundary);
    const auto d=delta.finish_scaled();return (s.fraction>0.&&d.fraction>0.)||(s.fraction<0.&&d.fraction<0.);
}
std::optional<bool> energy_crosses(const Energy& energy,const std::vector<RecursiveResidualSample>& samples,double boundary){
    const auto e=energy.total();if(e.fraction==0.)return false;
    const auto b=split(boundary);
    if(e.exponent>b.exponent+1)return true;
    if(e.exponent<b.exponent-1)return false;
    const double q=value(e),guard=64.*eps*(static_cast<double>(samples.size())+4.);
    if(std::isfinite(q)&&std::abs(q-boundary)>guard*std::max(q,boundary))return q>boundary;
    // All terms are nonnegative. Before replay, terms outside the exact
    // range on the low side can be regrouped only if representable; avoid
    // falsely flagging a near-boundary case if range is unresolved.
    Sum sum;
    for(const auto& s:samples){const Scaled w{s.standardized_residual.fraction,s.standardized_residual.exponent};
        if(!add_scaled(sum,w,w))return std::nullopt;}
    if(!add_scaled(sum,split(boundary),split(1.),-1.))return std::nullopt;
    return sum.finish_scaled().fraction>0.;
}

} // namespace

RecursiveResidualResult analyze_recursive_residuals(const Matrix& design,const Vector& observations,
    Index training_rows,const RecursiveResidualOptions& options){
    const Index n=design.rows(),p=design.cols();
    if(p<=0||n<=p||observations.size()!=n||training_rows<p||training_rows>=n||
        !std::isfinite(options.relative_rank_tolerance)||options.relative_rank_tolerance<0.||options.relative_rank_tolerance>=1.||
        (options.known_noise_standard_deviation&&(!std::isfinite(*options.known_noise_standard_deviation)||*options.known_noise_standard_deviation<=0.))||
        !std::isfinite(options.familywise_alpha)||options.familywise_alpha<=0.||options.familywise_alpha>=1.||options.maximum_workspace_entries==0||options.maximum_centering_refinements>64)
        throw std::invalid_argument("Invalid recursive residual dimensions or options");
    require_entries(training_rows,p,options.maximum_workspace_entries);require_entries(p,p,options.maximum_workspace_entries);
    if(!design.topRows(training_rows).allFinite()||!observations.head(training_rows).allFinite())
        throw std::invalid_argument("Initial recursive residual training rows must be finite");
    RecursiveResidualResult result;result.horizon=static_cast<std::size_t>(n-training_rows);
    result.known_noise_boundaries=options.known_noise_standard_deviation.has_value();
    result.effective_relative_rank_tolerance=std::max(options.relative_rank_tolerance,eps*static_cast<double>(std::max(training_rows,p)));
    Factor factor{Matrix::Zero(p,p),std::vector<Scaled>(static_cast<std::size_t>(p)),std::vector<int>(static_cast<std::size_t>(p)),
        std::vector<std::vector<Scaled>>(static_cast<std::size_t>(p))};
    Matrix initial(training_rows,p);
    for(Index j=0;j<p;++j){const double a=design.col(j).head(training_rows).cwiseAbs().maxCoeff();const int e=a==0.?0:std::ilogb(a);
        factor.exponents[static_cast<std::size_t>(j)]=e;
        for(Index i=0;i<training_rows;++i){initial(i,j)=std::scalbn(design(i,j),-e);
            if(!std::isfinite(initial(i,j))||std::scalbn(initial(i,j),e)!=design(i,j)){
                result.message="Initial training column equilibration lost represented information";return result;}}
    }
    Eigen::JacobiSVD<Matrix> svd(initial,Eigen::ComputeThinU|Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()){result.message="Initial training rank unresolved";return result;}
    const auto& spectrum=svd.singularValues();
    const double cutoff=result.effective_relative_rank_tolerance*spectrum(0);
    result.initial_rank=(spectrum.array()>cutoff).count();
    // Strict comparison is to the product of the represented tolerance
    // and largest singular value. A rounded product may alias a slightly
    // larger represented singular value. On the first excluded positive
    // tie only, establish the exact sign of cutoff-tolerance*maximum.
    // Equal represented singular values are contiguous in the sorted SVD;
    // exact threshold equality and zero singular values stay excluded.
    if(result.initial_rank<spectrum.size()&&cutoff>0.0&&spectrum(result.initial_rank)==cutoff){
        Sum margin;
        margin.add(Sum::split(cutoff),Sum::split(1.0),1.0,false);
        margin.add(Sum::split(result.effective_relative_rank_tolerance),Sum::split(spectrum(0)),-1.0,false);
        if(margin.finish_scaled().fraction>0.0)
            while(result.initial_rank<spectrum.size()&&spectrum(result.initial_rank)==cutoff)++result.initial_rank;
    }
    result.rank_available=true;if(result.initial_rank!=p){result.message="Initial training design requires resolved full column rank";return result;}
    for(Index i=0;i<training_rows;++i){
        if(!factor.append(initial.row(i).transpose(),split(observations(i)))){result.failed_row=i;result.message="Initial training square-root update unresolved";return result;}
        ++result.training_rows_processed;
    }
    if((factor.R.diagonal().array()<=0.).any()){result.message="Initial training factor lost numerical rank";return result;}
    // Adding or subtracting any fixed model response X*b leaves every exact
    // recursive residual unchanged. Choose b solely from the training block
    // to remove large fitted components before monitoring. Preserve small
    // corrective coefficients as separate signed dyadic components instead of
    // rounding them away in a huge baseline coefficient.
    const auto baseline=factor.solve();if(!baseline){result.message="Training response center unresolved";return result;}
    auto center=factor.center;
    for(Index j=0;j<p;++j)if((*baseline)[static_cast<std::size_t>(j)].fraction!=0.)center[static_cast<std::size_t>(j)].push_back((*baseline)[static_cast<std::size_t>(j)]);
    const Vector training_response=observations.head(training_rows);
    ++result.training_centering_replays;
    auto centered=replay_center(initial,training_response,factor,std::move(center));
    if(!centered){result.message="Training response centering replay unresolved";return result;}
    for(std::size_t k=0;k<options.maximum_centering_refinements&&centered->magnitude.fraction!=0.;++k){
        const auto correction=centered->factor.solve();if(!correction)break;
        auto next_center=centered->factor.center;bool changed=false;
        for(Index j=0;j<p;++j){const auto c=(*correction)[static_cast<std::size_t>(j)];
            if(c.fraction!=0.){next_center[static_cast<std::size_t>(j)].push_back(c);changed=true;}}
        if(!changed)break;
        // Also try correctly rounded consolidated coefficients. For a truly
        // representable exact model this can prove a zero centered residual
        // even if an unconsolidated correction retains a tiny rounding tail.
        auto consolidated=next_center;bool can_consolidate=true;
        for(auto& column:consolidated){Sum sum;
            for(const auto c:column)if(!add_scaled(sum,c,split(1.))){can_consolidate=false;break;}
            if(!can_consolidate)break;
            const auto v=sum.finish_scaled();column.clear();if(v.fraction!=0.)column.push_back(v);
        }
        ++result.training_centering_replays;
        auto next=replay_center(initial,training_response,centered->factor,std::move(next_center));
        if(can_consolidate){
            ++result.training_centering_replays;
            auto rounded=replay_center(initial,training_response,centered->factor,std::move(consolidated));
            if(rounded&&(!next||less_magnitude(rounded->magnitude,next->magnitude)))next=std::move(rounded);
        }
        if(!next||!less_magnitude(next->magnitude,centered->magnitude))break;
        auto twice=next->magnitude;if(twice.fraction!=0.)++twice.exponent;
        const bool major=less_magnitude(twice,centered->magnitude);
        centered=std::move(next);++result.centering_refinements;
        // Centering is a numerical coordinate choice, not a second fit.
        // Ordinary noisy training blocks do not need many nearly identical
        // replays; continue only when eliminating a major cancellation scale.
        if(!major)break;
    }
    result.centered_training_magnitude=report(centered->magnitude);
    factor=std::move(centered->factor);
    const double log_horizon=std::log(static_cast<double>(result.horizon)),log_alpha=std::log(options.familywise_alpha);
    const double mean_log=std::log(4.)+log_horizon-log_alpha,energy_log=std::log(2.)+log_horizon-log_alpha;
    const auto upper=[](double x){return std::nextafter(x*(1.+64.*eps),inf);};
    Sum cumulative;Energy energy;
    result.samples.reserve(std::min({result.horizon,options.maximum_recursive_rows,std::size_t{4096}}));
    for(Index row=training_rows;row<n;++row){
        if(result.recursive_rows_attempted>=options.maximum_recursive_rows){result.status=NumericalStatus::max_iterations;result.message="Recursive residual row budget exhausted";return result;}
        ++result.recursive_rows_attempted;
        if(!design.row(row).allFinite()||!std::isfinite(observations(row))){result.failed_row=row;result.message="Nonfinite attempted recursive residual row";return result;}
        // The factor is local, not part of the public result. Every failed
        // row exits immediately, so no uncommitted factor is exposed or
        // reused. Update it directly rather than copying all its storage.
        Vector x;std::size_t changes=0;
        if(!factor.normalize(design.row(row).transpose(),x,changes)){result.failed_row=row;result.message="Causal scale adjustment lost represented information";return result;}
        const auto centered_observation=factor.centered(x,observations(row));
        if(!centered_observation){result.failed_row=row;result.message="Recursive response centering unresolved";return result;}
        const auto r=factor.append(std::move(x),*centered_observation);
        if(!r||(factor.R.diagonal().array()<=0.).any()){result.failed_row=row;result.message="Recursive square-root update unresolved";return result;}
        const auto z=options.known_noise_standard_deviation?divided(*r,split(*options.known_noise_standard_deviation)):*r;
        if(!add_scaled(cumulative,z,split(1.))){result.failed_row=row;result.message="Cumulative residual outside exact signed accumulator range";return result;}
        energy.add(z);
        auto copy=cumulative;RecursiveResidualSample sample;sample.row=row;sample.residual=report(*r);
        sample.cumulative_sum=report(copy.finish_scaled());sample.cumulative_energy=report(energy.total());
        if(result.known_noise_boundaries){
            sample.standardized_residual=report(z);const double k=static_cast<double>(result.samples.size()+1);
            sample.absolute_sum_boundary=upper(std::sqrt(2.*k*mean_log));
            sample.upper_energy_boundary=upper(k+2.*std::sqrt(k*energy_log)+2.*energy_log);
            sample.sum_exceeds_boundary=sum_crosses(cumulative,sample.absolute_sum_boundary);
        }
        result.samples.push_back(sample);
        if(result.known_noise_boundaries){
            auto& accepted=result.samples.back();
            const auto crossing=energy_crosses(energy,result.samples,accepted.upper_energy_boundary);
            accepted.energy_boundary_resolved=crossing.has_value();accepted.energy_exceeds_boundary=crossing.value_or(false);
            if((accepted.sum_exceeds_boundary||accepted.energy_exceeds_boundary)&&!result.first_boundary_exceedance)result.first_boundary_exceedance=row;
        }
        // Commit the public count only after the row and its diagnostics
        // have been accepted, even if a failed local update changed a scale.
        result.column_rescalings+=changes;
    }
    result.status=NumericalStatus::success;return result;
}

} // namespace control_library

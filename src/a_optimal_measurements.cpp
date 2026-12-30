#include <control_library/a_optimal_measurements.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shift(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled positive(Scaled a){return {std::abs(a.fraction),a.exponent};}
Scaled mul(Scaled a,Scaled b){return shift(split(a.fraction*b.fraction),a.exponent+b.exponent);}
Scaled div(Scaled a,Scaled b){return shift(split(a.fraction/b.fraction),a.exponent-b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
bool reversible(Scaled original,double represented,int exponent){
    if(original.fraction==0.)return represented==0.;
    if(!std::isfinite(represented)||represented==0.)return false;
    const auto back=shift(split(represented),exponent);
    return original.fraction==back.fraction&&original.exponent==back.exponent;
}
int compare(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction==0.?0:-1;
    if(b.fraction==0.)return 1;
    if(a.exponent!=b.exponent)return a.exponent<b.exponent?-1:1;
    const double x=std::abs(a.fraction),y=std::abs(b.fraction);return (x>y)-(x<y);
}
Scaled root(Scaled a){
    if(a.fraction==0.)return {};
    if(a.exponent%2!=0){a.fraction*=2.;--a.exponent;}
    return shift(split(std::sqrt(a.fraction)),a.exponent/2);
}
double logv(Scaled a){return a.fraction==0.?-inf:std::log(std::abs(a.fraction))+static_cast<double>(a.exponent)*std::log(2.);}
AOptimalTraceQuantity quantity(Scaled a){a=positive(a);return{val(a),a.fraction,a.exponent,logv(a)};}
struct Positive {
    double sum{},compensation{};int exponent{};
    void add(Scaled a){
        if(a.fraction==0.)return;
        if(sum==0.)exponent=a.exponent;
        if(a.exponent>exponent){
            sum=std::scalbn(sum,exponent-a.exponent);compensation=std::scalbn(compensation,exponent-a.exponent);exponent=a.exponent;
        }
        const double x=std::scalbn(a.fraction,a.exponent-exponent),t=sum+x;
        compensation+=(sum>=x)?(sum-t)+x:(x-t)+sum;sum=t;
    }
    void square(Scaled a){add(mul(a,a));}
    Scaled total()const{return shift(split(sum+compensation),exponent);}
};
Scaled add_positive(Scaled a,Scaled b){Positive s;s.add(a);s.add(b);return s.total();}
template<class Derived> Scaled norm_squared(const Eigen::MatrixBase<Derived>& v){
    // Ordinary squared norms are efficient; if range is uncertain,
    // use an exponent-separated positive sum instead of under/overflow.
    const double peak=v.size()?v.cwiseAbs().maxCoeff():0.;
    if(peak==0.)return {};
    const int e=split(peak).exponent;
    if(e> -450&&e<450)return split(v.squaredNorm());
    Positive sum;for(Index j=0;j<v.cols();++j)for(Index i=0;i<v.rows();++i)sum.square(split(v(i,j)));
    return sum.total();
}
template<class Derived> Scaled exact_norm_squared(const Eigen::MatrixBase<Derived>& v){
    Sum s;for(Index j=0;j<v.cols();++j)for(Index i=0;i<v.rows();++i)if(v(i,j)!=0.)
        s.add(Sum::split(v(i,j)),Sum::split(v(i,j)),1.,false);
    return s.finish_scaled();
}
Scaled whitened(double sensitivity,double scale,double noise){
    return div(mul(split(sensitivity),split(scale)),split(noise));
}
bool take(std::size_t& total,std::size_t cap,Index rows,Index cols){
    if(rows<0||cols<0||total>cap)return false;
    const auto left=cap-total;
    if(cols!=0&&static_cast<std::size_t>(rows)>left/static_cast<std::size_t>(cols))return false;
    total+=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
bool positive_finite(double x){return std::isfinite(x)&&x>0.;}
bool score_budget(const AOptimalMeasurementResult& r,const AOptimalMeasurementOptions& o,std::size_t needed=1){
    return needed<=o.maximum_score_evaluations-r.score_evaluations;
}
struct Work {
    const Matrix& sensitivities;const AOptimalMeasurementOptions& o;
    Matrix prior;Vector scales,noise;
    AOptimalMeasurementResult result;
    std::vector<unsigned char> used;
    Positive total_gain;
};
void accept(Work& w,Index j,Scaled score){
    w.used[static_cast<std::size_t>(j)]=1;w.result.selected_indices.push_back(j);
    w.result.marginal_trace_reductions.push_back(quantity(score));w.total_gain.add(score);
    w.result.cumulative_trace_reductions.push_back(quantity(w.total_gain.total()));
    w.result.total_trace_reduction=quantity(w.total_gain.total());
}
Index select(const Work& w,const std::vector<Scaled>& scores){
    Scaled best{};
    for(Index j=0;j<w.sensitivities.rows();++j)if(!w.used[static_cast<std::size_t>(j)]&&compare(scores[static_cast<std::size_t>(j)],best)>0)
        best=scores[static_cast<std::size_t>(j)];
    const auto bound=mul(best,split(1.-w.o.relative_score_tolerance));
    for(Index j=0;j<w.sensitivities.rows();++j)
        if(!w.used[static_cast<std::size_t>(j)]&&compare(scores[static_cast<std::size_t>(j)],bound)>=0)return j;
    return -1;
}
bool diagonal(const Matrix& r){
    for(Index j=0;j<r.cols();++j)for(Index i=0;i<j;++i)if(r(i,j)!=0.)return false;
    return true;
}
// Own the whitened amplitude until its first budgeted score, then reuse
// the same slot for the rounded square needed by every subsequent score.
struct AxisCandidate {Index axis{-1};Scaled value;};
struct AxisInformation {
    Positive precision;
    Scaled prior, weighted_prior;
};
bool identify_axes(const Work& w,std::vector<AxisCandidate>& candidates){
    if(!diagonal(w.prior))return false;
    candidates.clear();candidates.resize(static_cast<std::size_t>(w.sensitivities.rows()));
    for(Index i=0;i<w.sensitivities.rows();++i){
        auto& c=candidates[static_cast<std::size_t>(i)];
        for(Index j=0;j<w.sensitivities.cols();++j)if(w.sensitivities(i,j)!=0.){
            if(c.axis>=0)return false;
            c.axis=j;c.value=whitened(w.sensitivities(i,j),w.scales(j),w.noise(i));
        }
    }
    return true;
}
AOptimalMeasurementResult disjoint(Work& w,std::vector<AxisCandidate>& candidates){
    const Index p=w.prior.rows(),n=w.sensitivities.rows();
    w.result.exact_disjoint_path=true;
    std::vector<AxisInformation> information(static_cast<std::size_t>(p));
    std::vector<Scaled> weights(static_cast<std::size_t>(p));
    for(Index j=0;j<p;++j){
        information[static_cast<std::size_t>(j)].precision.square(shift(split(w.prior(j,j)),w.o.prior_root_exponent));
        weights[static_cast<std::size_t>(j)]=w.o.contrasts.size()?exact_norm_squared(w.o.contrasts.col(j)):split(1.);
    }
    auto trace=[&](){
        Positive t;for(Index j=0;j<p;++j)t.add(div(weights[static_cast<std::size_t>(j)],information[static_cast<std::size_t>(j)].precision.total()));
        return t.total();
    };
    w.result.prior_trace=quantity(trace());w.result.trace_available=true;
    auto finish=[&](NumericalStatus status,const char* message){
        w.result.status=status;w.result.message=message;w.result.final_trace=quantity(trace());
        int exponent=std::numeric_limits<int>::min();std::vector<Scaled> roots(static_cast<std::size_t>(p));
        w.result.log_information_root_diagonal.resize(p);
        for(Index j=0;j<p;++j){
            const auto v=root(information[static_cast<std::size_t>(j)].precision.total());roots[static_cast<std::size_t>(j)]=v;
            exponent=std::max(exponent,v.exponent);w.result.log_information_root_diagonal(j)=logv(v);
        }
        Matrix r=Matrix::Zero(p,p);bool available=true;
        for(Index j=0;j<p;++j){
            r(j,j)=val(shift(roots[static_cast<std::size_t>(j)],-exponent));
            if(!reversible(roots[static_cast<std::size_t>(j)],r(j,j),exponent))available=false;
        }
        // A common factor may not retain independent axes across an
        // extreme exponent span. The scalar design and trace/log values
        // nevertheless remain meaningful.
        w.result.information_root_available=available;
        w.result.information_root_exponent=available?exponent:0;
        if(available)w.result.information_root=std::move(r);
        return std::move(w.result);
    };
    std::vector<Scaled> scores(static_cast<std::size_t>(n));Index changed=-2;
    for(Index count=0;count<w.o.measurement_count;++count){
        for(Index j=0;j<n;++j){
            if(w.used[static_cast<std::size_t>(j)])continue;
            auto& c=candidates[static_cast<std::size_t>(j)];
            if(w.o.reuse_disjoint_scores&&changed!=-2&&c.axis!=changed)continue;
            if(!score_budget(w.result,w.o))return finish(NumericalStatus::max_iterations,"A-optimal score budget exhausted");
            ++w.result.score_evaluations;
            if(c.axis<0){scores[static_cast<std::size_t>(j)]={};continue;}
            // All rows are visited in the first accepted refresh, or the
            // budget returns before any selection. Compute each original
            // rounded square only when its first actual score is requested.
            if(count==0)c.value=mul(c.value,c.value);
            const auto axis=static_cast<std::size_t>(c.axis);
            auto& info=information[axis];
            // Precision is strictly positive on every independent axis.
            // The zero sentinel marks a cache not yet used or invalidated
            // by an accepted measurement, even when its contrast is zero.
            if(info.prior.fraction==0.){
                info.prior=info.precision.total();
                info.weighted_prior=div(weights[axis],info.prior);
            }
            const auto posterior=add_positive(info.prior,c.value);
            scores[static_cast<std::size_t>(j)]=mul(info.weighted_prior,div(c.value,posterior));
        }
        const Index selected=select(w,scores);if(selected<0)return finish(NumericalStatus::numerical_failure,"No remaining A-optimal candidate");
        const auto c=candidates[static_cast<std::size_t>(selected)];
        if(c.axis>=0){
            if(w.result.factor_updates==w.o.maximum_factor_updates)return finish(NumericalStatus::max_iterations,"A-optimal factor update budget exhausted");
            auto& info=information[static_cast<std::size_t>(c.axis)];
            info.precision.add(c.value);info.prior={};++w.result.factor_updates;
        }
        accept(w,selected,scores[static_cast<std::size_t>(selected)]);changed=c.axis>=0?c.axis:-3;
    }
    return finish(NumericalStatus::success,"Completed independent-axis A-optimal greedy design");
}

struct Coupled {
    Matrix root,original,measurements,unit_measurements,contrasts;
    std::vector<int> measurement_exponents;
    std::vector<Scaled> contrast_row_norms;
    Vector contrast_row_norm_values;
    int exponent{},contrast_exponent{};
};
struct UnitRoot {Matrix value;int exponent{};};
std::optional<UnitRoot> unit_root(const Matrix& r){
    const double peak=r.cwiseAbs().maxCoeff();if(!positive_finite(peak))return std::nullopt;
    const int e=split(peak).exponent;Matrix unit(r.rows(),r.cols());
    for(Index j=0;j<r.cols();++j)for(Index i=0;i<r.rows();++i){
        unit(i,j)=std::scalbn(r(i,j),-e);
        if(!reversible(split(r(i,j)),unit(i,j),e))return std::nullopt;
    }
    return UnitRoot{std::move(unit),e};
}
std::optional<Coupled> normalize(const Work& w){
    const Index p=w.prior.rows(),n=w.sensitivities.rows();Coupled d;
    int e=std::numeric_limits<int>::min(),ce=std::numeric_limits<int>::min();
    for(Index j=0;j<p;++j)for(Index i=0;i<=j;++i)if(w.prior(i,j)!=0.)
        e=std::max(e,split(w.prior(i,j)).exponent+w.o.prior_root_exponent);
    if(w.o.measurement_count!=0)
        for(Index j=0;j<n;++j)for(Index i=0;i<p;++i){
            const auto v=whitened(w.sensitivities(j,i),w.scales(i),w.noise(j));
            if(v.fraction!=0.)e=std::max(e,v.exponent);
        }
    d.exponent=e;
    d.root=Matrix::Zero(p,p);
    for(Index j=0;j<p;++j)for(Index i=0;i<=j;++i){
        const auto x=shift(split(w.prior(i,j)),w.o.prior_root_exponent);const double v=val(shift(x,-e));
        if(!reversible(x,v,e))return std::nullopt;
        d.root(i,j)=v;
    }
    if(!d.root.allFinite()||(d.root.diagonal().array()<=0.).any())return std::nullopt;
    d.original=d.root;
    if(w.o.measurement_count!=0){
        d.measurements.resize(p,n);
        for(Index j=0;j<n;++j)for(Index i=0;i<p;++i){
            const auto a=whitened(w.sensitivities(j,i),w.scales(i),w.noise(j));const double v=val(shift(a,-e));
            if(!reversible(a,v,e))return std::nullopt;
            d.measurements(i,j)=v;
        }
        if(!d.measurements.allFinite())return std::nullopt;
        // A separate reusable exponent per candidate prevents a weak
        // physical measurement from underflowing during triangular
        // solves or a strong one from overflowing an intermediate q.
        d.unit_measurements.resize(p,n);d.measurement_exponents.resize(static_cast<std::size_t>(n));
        for(Index j=0;j<n;++j){
            const double peak=d.measurements.col(j).cwiseAbs().maxCoeff();
            const int a_exponent=peak==0.?0:split(peak).exponent;
            d.measurement_exponents[static_cast<std::size_t>(j)]=a_exponent;
            for(Index i=0;i<p;++i){
                const double a=d.measurements(i,j),u=std::scalbn(a,-a_exponent);
                if(!reversible(split(a),u,a_exponent))return std::nullopt;
                d.unit_measurements(i,j)=u;
            }
        }
    }
    if(w.o.contrasts.size()){
        for(Index j=0;j<w.o.contrasts.cols();++j)for(Index i=0;i<w.o.contrasts.rows();++i)if(w.o.contrasts(i,j)!=0.)
            ce=std::max(ce,split(w.o.contrasts(i,j)).exponent);
        if(ce==std::numeric_limits<int>::min())ce=0;
        d.contrast_exponent=ce;d.contrasts.resize(w.o.contrasts.rows(),p);
        for(Index j=0;j<p;++j)for(Index i=0;i<w.o.contrasts.rows();++i){
            const auto x=split(w.o.contrasts(i,j));const double v=val(shift(x,-ce));
            if(!reversible(x,v,ce))return std::nullopt;
            d.contrasts(i,j)=v;
        }
        if(!d.contrasts.allFinite())return std::nullopt;
        d.contrast_row_norms.resize(static_cast<std::size_t>(d.contrasts.rows()));
        d.contrast_row_norm_values.resize(d.contrasts.rows());
        for(Index i=0;i<d.contrasts.rows();++i){
            const auto v=root(norm_squared(d.contrasts.row(i)));
            d.contrast_row_norms[static_cast<std::size_t>(i)]=v;d.contrast_row_norm_values(i)=val(v);
        }
    }
    return d;
}
std::optional<Scaled> metric(Work& w,const Coupled& d,const Matrix& r){
    ++w.result.root_checks;
    const auto scaled=unit_root(r);if(!scaled)return std::nullopt;
    const Matrix& unit=scaled->value;
    const Matrix inverse=unit.triangularView<Eigen::Upper>().solve(Matrix::Identity(r.rows(),r.cols()));
    if(!inverse.allFinite())return std::nullopt;
    const auto condition=mul(root(norm_squared(unit)),root(norm_squared(inverse)));
    const double c=val(condition);
    w.result.maximum_observed_root_condition=std::max(w.result.maximum_observed_root_condition,c);
    if(!std::isfinite(c)||c>w.o.maximum_root_condition)return std::nullopt;
    Scaled trace;
    if(d.contrasts.size()){
        // ||R^{-T} C^T||_F^2; no covariance inverse and no large trace subtraction.
        const Matrix q=unit.transpose().triangularView<Eigen::Lower>().solve(d.contrasts.transpose());
        if(!q.allFinite())return std::nullopt;
        trace=norm_squared(q);
    }else trace=norm_squared(inverse);
    return shift(trace,2*(d.contrast_exponent-d.exponent-scaled->exponent));
}
double exact_two(double a,double b,double c,double d,double sign){
    Sum sum;
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),1.,false);
    if(c!=0.&&d!=0.)sum.add(Sum::split(c),Sum::split(d),sign,false);
    return sum.finish();
}
double guarded_two(double a,double b,double c,double d,double sign){
    const double forward=std::abs(a*b)+std::abs(c*d);
    const double v=std::fma(a,b,sign*c*d);
    if(std::isfinite(v)&&std::isfinite(forward)&&std::isnormal(v)&&std::abs(v)>32.*eps*forward)return v;
    return exact_two(a,b,c,d,sign);
}
bool update_root(Matrix& r,Vector row){
    for(Index k=0;k<r.rows();++k){
        const double a=r(k,k),b=row(k);if(b==0.)continue;
        const double h=std::hypot(a,b);
        if(!std::isfinite(h)||h<=0.)return false;
        const double c=a/h,s=b/h;
        r(k,k)=h;
        for(Index j=k+1;j<r.cols();++j){
            const double old=r(k,j),x=row(j);
            r(k,j)=guarded_two(c,old,s,x,1.);
            row(j)=guarded_two(c,x,s,old,-1.);
            if(!std::isfinite(r(k,j))||!std::isfinite(row(j)))return false;
        }
    }
    return r.allFinite()&&(r.diagonal().array()>0.).all();
}
std::vector<Scaled> contrast_energies(const Coupled& d,const Matrix& v){
    std::vector<Scaled> result(static_cast<std::size_t>(v.cols()));
    if(d.contrasts.size()==0){
        for(Index j=0;j<v.cols();++j)result[static_cast<std::size_t>(j)]=norm_squared(v.col(j));
        return result;
    }
    const Matrix projections=d.contrasts*v;
    const double allowance=32.*eps*(static_cast<double>(v.rows())+8.);
    std::vector<unsigned char> reliable(static_cast<std::size_t>(projections.rows()));
    for(Index j=0;j<v.cols();++j){
        // Cauchy-Schwarz supplies a conservative magnitude scale for
        // every dot using precomputed contrast-row norms, without a
        // second magnitude matrix multiplication. Near cancellation
        // still needs exact signed products, including below-range
        // scaled numerators.
        const auto vnorm=root(norm_squared(v.col(j)));
        if(vnorm.fraction==0.)continue;
        const double ordinary_scale=allowance*val(vnorm);
        bool ordinary=true;
        for(Index i=0;i<projections.rows();++i){
            const auto cnorm=d.contrast_row_norms[static_cast<std::size_t>(i)];
            if(cnorm.fraction==0.){reliable[static_cast<std::size_t>(i)]=1;continue;}
            const double x=projections(i,j),threshold=ordinary_scale*d.contrast_row_norm_values(i);
            bool safe=false;
            if(std::isnormal(x)){
                if(std::isnormal(threshold))safe=std::abs(x)>threshold;
                else safe=compare(positive(split(x)),mul(mul(cnorm,vnorm),split(allowance)))>0;
            }
            reliable[static_cast<std::size_t>(i)]=static_cast<unsigned char>(safe);
            if(!safe)ordinary=false;
        }
        if(ordinary){result[static_cast<std::size_t>(j)]=norm_squared(projections.col(j));continue;}
        Positive energy;
        for(Index i=0;i<projections.rows();++i){
            if(reliable[static_cast<std::size_t>(i)]){energy.square(split(projections(i,j)));continue;}
            Sum sum;for(Index k=0;k<v.rows();++k)if(d.contrasts(i,k)!=0.&&v(k,j)!=0.)
                sum.add(Sum::split(d.contrasts(i,k)),Sum::split(v(k,j)),1.,false);
            energy.square(sum.finish_scaled());
        }
        result[static_cast<std::size_t>(j)]=energy.total();
    }
    return result;
}
bool scores_for(Work& w,const Coupled& d,const UnitRoot& root_scaled,const std::vector<Index>& ids,std::vector<Scaled>& scores){
    const Index m=static_cast<Index>(ids.size()),p=d.root.rows();
    if(!score_budget(w.result,w.o,ids.size()))return false;
    w.result.score_evaluations+=ids.size();++w.result.candidate_solve_pairs;
    Matrix u(p,m);for(Index j=0;j<m;++j)u.col(j)=d.unit_measurements.col(ids[static_cast<std::size_t>(j)]);
    const Matrix& unit=root_scaled.value;
    unit.transpose().triangularView<Eigen::Lower>().solveInPlace(u);
    if(!u.allFinite())return false;
    Matrix v=u;unit.triangularView<Eigen::Upper>().solveInPlace(v);
    if(!v.allFinite())return false;
    const auto contrast=contrast_energies(d,v);
    for(Index j=0;j<m;++j){
        const Index id=ids[static_cast<std::size_t>(j)];
        const int ae=d.measurement_exponents[static_cast<std::size_t>(id)],re=root_scaled.exponent;
        if(!d.unit_measurements.col(id).isZero(0.)&&(u.col(j).isZero(0.)||v.col(j).isZero(0.)))return false;
        const auto denominator=add_positive(split(1.),shift(norm_squared(u.col(j)),2*(ae-re)));
        const auto numerator=shift(contrast[static_cast<std::size_t>(j)],2*(ae-2*re));
        scores[static_cast<std::size_t>(id)]=shift(div(numerator,denominator),2*(d.contrast_exponent-d.exponent));
    }
    return true;
}
double root_error(const Coupled& d,const Matrix& root,const std::vector<Index>& selected){
    const double peak=std::max(root.cwiseAbs().maxCoeff(),d.original.cwiseAbs().maxCoeff());
    if(!positive_finite(peak))return inf;
    const int exponent=split(peak).exponent;
    const Matrix a=d.original.unaryExpr([&](double v){return std::scalbn(v,-exponent);});
    const Matrix r=root.unaryExpr([&](double v){return std::scalbn(v,-exponent);});
    Matrix reference=a.transpose()*a;
    for(Index index:selected){
        const Vector row=d.measurements.col(index).unaryExpr([&](double v){return std::scalbn(v,-exponent);});
        reference.noalias()+=row*row.transpose();
    }
    const Matrix difference=r.transpose()*r-reference;
    const double norm=reference.stableNorm();
    return norm>0.&&std::isfinite(norm)?difference.stableNorm()/norm:inf;
}
double relative_difference(Scaled a,Scaled b){
    if(compare(a,b)<0)std::swap(a,b);
    if(a.fraction==0.)return 0.;
    return std::abs(1.-val(div(b,a)));
}
AOptimalMeasurementResult coupled(Work& w){
    auto normalized=normalize(w);
    if(!normalized){w.result.message="Common coupled information/contrast scale is not reversible";return std::move(w.result);}
    auto& d=*normalized;
    auto current=metric(w,d,d.root);
    if(!current){w.result.message="Coupled prior covariance metric could not be resolved";return std::move(w.result);}
    w.result.prior_trace=quantity(*current);w.result.trace_available=true;
    auto finish=[&](NumericalStatus status,const char* message){
        w.result.status=status;w.result.message=message;w.result.final_trace=quantity(*current);
        ++w.result.information_verifications;
        w.result.relative_information_error=root_error(d,d.root,w.result.selected_indices);
        if(!std::isfinite(w.result.relative_information_error)||w.result.relative_information_error>w.o.root_verification_tolerance){
            w.result.status=NumericalStatus::numerical_failure;
            w.result.message="Accepted coupled information root failed normwise reconstruction";
        }else{
            w.result.information_root_available=true;w.result.information_root_exponent=d.exponent;
            w.result.information_root=d.root;
            w.result.log_information_root_diagonal.resize(d.root.rows());
            for(Index i=0;i<d.root.rows();++i)w.result.log_information_root_diagonal(i)=logv(shift(split(d.root(i,i)),d.exponent));
        }
        return std::move(w.result);
    };
    std::vector<Scaled> scores(static_cast<std::size_t>(w.sensitivities.rows()));
    std::vector<Index> ids;ids.reserve(static_cast<std::size_t>(w.sensitivities.rows()));
    for(Index count=0;count<w.o.measurement_count;++count){
        ids.clear();for(Index j=0;j<w.sensitivities.rows();++j)if(!w.used[static_cast<std::size_t>(j)])ids.push_back(j);
        if(!score_budget(w.result,w.o,ids.size()))return finish(NumericalStatus::max_iterations,"A-optimal score budget exhausted");
        const auto scaled=unit_root(d.root);
        if(!scaled)return finish(NumericalStatus::numerical_failure,"Current root scale could not be resolved");
        bool valid=true;
        if(w.o.batch_scores)valid=scores_for(w,d,*scaled,ids,scores);
        else for(Index id:ids)if(!scores_for(w,d,*scaled,std::vector<Index>{id},scores)){valid=false;break;}
        if(!valid)return finish(NumericalStatus::numerical_failure,"Coupled candidate score outside numerical range");
        ++w.result.full_score_refreshes;
        const Index selected=select(w,scores);
        if(selected<0)return finish(NumericalStatus::numerical_failure,"No remaining A-optimal candidate");
        const Vector a=d.measurements.col(selected);
        if(!a.isZero(0.)){
            if(w.result.factor_updates==w.o.maximum_factor_updates)return finish(NumericalStatus::max_iterations,"A-optimal factor update budget exhausted");
            Matrix proposed=d.root;if(!update_root(proposed,a))return finish(NumericalStatus::numerical_failure,"Coupled information update failed");
            const auto posterior=metric(w,d,proposed);
            if(!posterior)return finish(NumericalStatus::numerical_failure,"Proposed posterior metric could not be resolved");
            // The score is computed without subtracting traces, but
            // the independently refactored posterior must agree with
            // the posterior-plus-marginal identity at its relative scale.
            const double trace_error=relative_difference(*current,add_positive(*posterior,scores[static_cast<std::size_t>(selected)]));
            if(trace_error>w.o.root_verification_tolerance)
                return finish(NumericalStatus::numerical_failure,"Proposed A-optimal marginal failed posterior trace consistency");
            auto prefix=w.result.selected_indices;prefix.push_back(selected);
            ++w.result.information_verifications;
            const double info_error=root_error(d,proposed,prefix);
            if(!std::isfinite(info_error)||info_error>w.o.root_verification_tolerance)
                return finish(NumericalStatus::numerical_failure,"Proposed information root failed original reconstruction");
            w.result.maximum_trace_consistency_error=std::max(w.result.maximum_trace_consistency_error,trace_error);
            d.root=std::move(proposed);current=posterior;++w.result.factor_updates;
        }
        accept(w,selected,scores[static_cast<std::size_t>(selected)]);
    }
    return finish(NumericalStatus::success,"Completed coupled batched/single A-optimal greedy design");
}
} // namespace
AOptimalMeasurementResult select_a_optimal_measurements(const Matrix& sensitivities,const AOptimalMeasurementOptions& o){
    const Index n=sensitivities.rows(),p=sensitivities.cols();
    if(n<0||p<=0||!sensitivities.allFinite()||o.measurement_count<0||o.measurement_count>n||
        (o.standard_deviations.size()!=0&&(o.standard_deviations.size()!=n||!o.standard_deviations.allFinite()||(o.standard_deviations.array()<=0.).any()))||
        (o.parameter_scales.size()!=0&&(o.parameter_scales.size()!=p||!o.parameter_scales.allFinite()||(o.parameter_scales.array()<=0.).any()))||
        (o.prior_information_root.size()!=0&&(o.prior_information_root.rows()!=p||o.prior_information_root.cols()!=p||!o.prior_information_root.allFinite()))||
        (o.contrasts.size()!=0&&(o.contrasts.cols()!=p||!o.contrasts.allFinite()))||
        o.prior_root_exponent< -1048576||o.prior_root_exponent>1048576||
        !std::isfinite(o.relative_score_tolerance)||o.relative_score_tolerance<0.||o.relative_score_tolerance>=1.||
        !std::isfinite(o.maximum_root_condition)||o.maximum_root_condition<1.||
        !positive_finite(o.root_verification_tolerance)||o.root_verification_tolerance>=1.)
        throw std::invalid_argument("Invalid A-optimal measurement design input/options");
    if(o.prior_information_root.size()){
        for(Index j=0;j<p;++j){
            if(!(o.prior_information_root(j,j)>0.))throw std::invalid_argument("A-optimal prior diagonal must be positive");
            for(Index i=j+1;i<p;++i)if(o.prior_information_root(i,j)!=0.)
                throw std::invalid_argument("A-optimal prior must be upper triangular");
        }
    }
    const Index c=o.contrasts.size()?o.contrasts.rows():p;
    const Index sample_columns=o.measurement_count==0?0:n;
    const Index batch=o.batch_scores?sample_columns:std::min<Index>(1,sample_columns);
    std::size_t entries=0,cap=o.maximum_workspace_entries;
    // Track dense prior/root/inverse/reference/proposal plus batched
    // sensitivity, triangular, contrast and candidate work arrays.
    for(int q=0;q<7;++q)if(!take(entries,cap,p,p))throw std::length_error("A-optimal root workspace exceeds entry limit");
    if(!take(entries,cap,p,sample_columns)||!take(entries,cap,p,sample_columns)||!take(entries,cap,p,batch)||!take(entries,cap,p,batch)||
        !take(entries,cap,c,batch)||!take(entries,cap,c,batch)||!take(entries,cap,c,p)||!take(entries,cap,c,p)||
        !take(entries,cap,n,12)||!take(entries,cap,p,12))
        throw std::length_error("A-optimal candidate workspace exceeds entry limit");
    Work w{sensitivities,o,o.prior_information_root.size()?o.prior_information_root:Matrix::Identity(p,p),
        o.parameter_scales.size()?o.parameter_scales:Vector::Ones(p),
        o.standard_deviations.size()?o.standard_deviations:Vector::Ones(n),{},
        std::vector<unsigned char>(static_cast<std::size_t>(n),0),{}};
    w.result.tracked_workspace_entries=entries;
    std::vector<AxisCandidate> axes;
    if(identify_axes(w,axes))return disjoint(w,axes);
    return coupled(w);
}
} // namespace control_library

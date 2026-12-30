#include <control_library/parameter_estimability.hpp>

#include "quadratic_cost_accumulator.hpp"
#include "covariance_boundary.hpp"
#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
struct Scaled { double fraction{};int exponent{}; };
Scaled scaled(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled magnitude(Scaled x){x.fraction=std::abs(x.fraction);return x;}
Scaled multiply(Scaled a,Scaled b){
    if(a.fraction==0.||b.fraction==0.)return {};
    auto q=scaled(a.fraction*b.fraction);q.exponent+=a.exponent+b.exponent;return q;
}
Scaled divide(Scaled a,Scaled b){
    if(a.fraction==0.)return {};
    auto q=scaled(a.fraction/b.fraction);q.exponent+=a.exponent-b.exponent;return q;
}
bool less(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction!=0.;
    if(b.fraction==0.)return false;
    return a.exponent==b.exponent?a.fraction<b.fraction:a.exponent<b.exponent;
}
double represented(Scaled x){return std::scalbn(x.fraction,x.exponent);}
double log_magnitude(Scaled x){return x.fraction==0.?-std::numeric_limits<double>::infinity():
    std::log(std::abs(x.fraction))+static_cast<double>(x.exponent)*std::log(2.);}
bool fits(Index rows,Index cols,std::size_t limit){
    return rows>=0&&cols>=0&&(cols==0||static_cast<std::size_t>(rows)<=limit/static_cast<std::size_t>(cols));
}
Scaled from_sum(Sum& sum){const auto s=sum.finish_scaled();return {s.fraction,s.exponent};}
void add_product(Sum& sum,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}

// Compensated nonnegative sum of squares in a movable binary exponent. This
// preserves physical standard errors and sensitivity norms even when squaring
// a large or tiny physical unit would overflow or underflow.
struct SquareNorm {
    int exponent{};double sum{},correction{};
    void add(Scaled v){
        if(v.fraction==0.)return;
        if(sum==0.)exponent=v.exponent;
        if(v.exponent>exponent){
            const int shift=2*(exponent-v.exponent);
            sum=std::scalbn(sum,shift);correction=std::scalbn(correction,shift);exponent=v.exponent;
        }
        const double term=std::scalbn(v.fraction*v.fraction,2*(v.exponent-exponent));
        const double next=sum+term;
        correction+=(sum>=term)?(sum-next)+term:(term-next)+sum;
        sum=next;
    }
    Scaled norm() const {auto q=scaled(std::sqrt(sum+correction));q.exponent+=exponent;return q;}
};
void store_spectrum(const std::vector<Scaled>& spectrum,Vector& values,Vector& logs){
    values.resize(static_cast<Index>(spectrum.size()));logs.resize(values.size());
    for(Index j=0;j<values.size();++j){
        const auto v=spectrum[static_cast<std::size_t>(j)];values(j)=represented(v);logs(j)=log_magnitude(v);
    }
}

namespace covariance_boundary=detail::covariance_boundary;

struct Noise {
    Vector deviations;
    Matrix lower; // empty for independent or exact small covariance whitening
    Matrix small_covariance; // reversibly normalized SPD covariance, m=2 or 3
    bool independent{true};
};
bool prepare_noise(const Matrix& covariance,Index m,Noise& noise){
    if(covariance.size()==0){noise.deviations=Vector::Ones(m);return true;}
    noise.deviations=covariance.diagonal().cwiseSqrt();
    noise.independent=covariance.isDiagonal(0.);
    if(noise.independent)return true;
    Matrix correlation=Matrix::Identity(m,m);
    for(Index i=0;i<m;++i)for(Index j=0;j<i;++j){
        const auto denominator=multiply(scaled(noise.deviations(i)),scaled(noise.deviations(j)));
        const double lower=represented(divide(scaled(covariance(i,j)),denominator));
        const double upper=represented(divide(scaled(covariance(j,i)),denominator));
        if(!std::isfinite(lower)||!std::isfinite(upper)||(covariance(i,j)!=0.&&lower==0.)||
           (covariance(j,i)!=0.&&upper==0.))return false;
        if(std::abs(lower-upper)>1e-12)throw std::invalid_argument("Observation covariance is not symmetric in correlation units");
        correlation(i,j)=correlation(j,i)=lower==upper?lower:lower+.5*(upper-lower);
    }
    Eigen::LLT<Matrix> factor(correlation);
    if(covariance_boundary::resolved_covariance_pivots(factor,Vector::Ones(m))) {
        noise.lower=factor.matrixL();
        return noise.lower.allFinite()&&(noise.lower.diagonal().array()>0.).all();
    }
    auto binary=covariance_boundary::reversible_covariance_units(covariance);
    if(!binary)return false;
    noise.deviations=std::move(binary->units);
    if(m<=3) {
        // Prove strict SPD on the original covariance before any sensitivity
        // or estimability calculation. The tiny dummy column checks only
        // the determinant signs; actual conditional numerators are evaluated
        // later in the same exponent-separated design coordinates.
        Matrix dummy=Matrix::Zero(m,1);
        covariance_boundary::exact_small_covariance_whitening(binary->normalized,dummy);
        noise.small_covariance=std::move(binary->normalized);
        return true;
    }
    Eigen::LLT<Matrix> original_factor(binary->normalized);
    if(!covariance_boundary::resolved_covariance_pivots(original_factor,binary->normalized.diagonal()))
        return false;
    noise.lower=original_factor.matrixL();
    return noise.lower.allFinite()&&(noise.lower.diagonal().array()>0.).all();
}
Scaled sensitivity(double j,double scale,double deviation){return divide(multiply(scaled(j),scaled(scale)),scaled(deviation));}

bool disjoint_support(const Matrix& j){
    for(Index i=0;i<j.rows();++i){
        bool found=false;
        for(Index c=0;c<j.cols();++c)if(j(i,c)!=0.){if(found)return false;found=true;}
    }
    return true;
}

struct Design {
    Matrix normalized,V;
    int exponent{};
    std::vector<Scaled> singular,column_norms;
    bool disjoint{};
    Index guarded_whitening_columns{},exact_whitening_columns{};
    std::vector<Index> axes; // sorted original axes for exact disjoint support
};

// Independent, exactly disjoint sensitivity columns have singular values
// equal to their own norms. Avoid scaling all columns by the largest physical
// value, which could erase an otherwise completely resolved weak coordinate.
void make_disjoint(const Matrix& j,const Vector& scales,const Noise& noise,Design& out){
    const Index n=j.cols();out.disjoint=true;
    out.column_norms.resize(static_cast<std::size_t>(n));out.axes.resize(static_cast<std::size_t>(n));
    for(Index c=0;c<n;++c){
        SquareNorm norm;
        for(Index i=0;i<j.rows();++i)if(j(i,c)!=0.)norm.add(sensitivity(j(i,c),scales(c),noise.deviations(i)));
        out.column_norms[static_cast<std::size_t>(c)]=norm.norm();out.axes[static_cast<std::size_t>(c)]=c;
    }
    std::stable_sort(out.axes.begin(),out.axes.end(),[&](Index a,Index b){
        return less(out.column_norms[static_cast<std::size_t>(b)],out.column_norms[static_cast<std::size_t>(a)]);
    });
    out.V=Matrix::Zero(n,n);out.singular.resize(static_cast<std::size_t>(n));
    for(Index k=0;k<n;++k){const Index c=out.axes[static_cast<std::size_t>(k)];
        out.V(c,k)=1.;out.singular[static_cast<std::size_t>(k)]=out.column_norms[static_cast<std::size_t>(c)];}
}

// Exact per-column forward substitution for risky ranges or cancellation.
// A dense correlated noise model was factored in correlation units. Accumulate
// represented row products before exponent-separated division, retaining a
// small signed sensitivity next to large contemporaneous components.
bool exact_forward_column(const Matrix& lower,Matrix& rhs,Index c){
    for(Index i=0;i<rhs.rows();++i){
        Sum sum;add_product(sum,rhs(i,c),1.);
        for(Index k=0;k<i;++k)add_product(sum,lower(i,k),rhs(k,c),-1.);
        const auto q=divide(from_sum(sum),scaled(lower(i,i)));
        rhs(i,c)=represented(q);
        if(!std::isfinite(rhs(i,c))||(q.fraction!=0.&&rhs(i,c)==0.))return false;
    }
    return true;
}

// Ordinary triangular solves are fast in the common well-resolved range. The
// independent backward-error and local cancellation screens must both admit
// a column; otherwise use signed-product substitution on its unchanged RHS.
// Very strict thresholds use exact columns unconditionally.
bool correlated_solve(const Matrix& lower,Matrix& rhs,const ParameterEstimabilityOptions& options,Design& out){
    Matrix ordinary,forward,error;
    bool check=options.use_guarded_whitening&&options.relative_rank_tolerance>=1e-12&&
               options.estimability_tolerance>=1e-10;
    if(check){
        ordinary=lower.triangularView<Eigen::Lower>().solve(rhs);
        check=ordinary.allFinite();
        if(check){
            forward=lower.cwiseAbs()*ordinary.cwiseAbs()+rhs.cwiseAbs();
            error=lower*ordinary-rhs;
        }
    }
    const double tolerance=128.*std::numeric_limits<double>::epsilon()*static_cast<double>(rhs.rows());
    for(Index c=0;c<rhs.cols();++c){
        bool admitted=check;
        if(admitted)for(Index i=0;i<rhs.rows();++i){
            const double scale=forward(i,c),difference=std::abs(error(i,c));
            const double diagonal_term=std::abs(lower(i,i)*ordinary(i,c));
            if(!std::isfinite(scale)||!std::isfinite(difference)||difference>tolerance*scale||
               (scale>0.&&(diagonal_term<1e-6*scale||diagonal_term<std::numeric_limits<double>::min()))){
                admitted=false;break;
            }
        }
        if(admitted){rhs.col(c)=ordinary.col(c);++out.guarded_whitening_columns;}
        else{++out.exact_whitening_columns;if(!exact_forward_column(lower,rhs,c))return false;}
    }
    return true;
}

bool make_dense(const Matrix& j,const Vector& scales,const Noise& noise,
                const ParameterEstimabilityOptions& options,Design& out){
    const Index m=j.rows(),n=j.cols();
    std::vector<Scaled> entries(static_cast<std::size_t>(j.size()));
    Scaled largest{};
    for(Index c=0;c<n;++c)for(Index i=0;i<m;++i){
        auto& value=entries[static_cast<std::size_t>(c*m+i)];
        value=sensitivity(j(i,c),scales(c),noise.deviations(i));
        if(less(largest,magnitude(value)))largest=magnitude(value);
    }
    out.exponent=largest.fraction==0.?0:largest.exponent;
    out.normalized.resize(m,n);
    for(Index c=0;c<n;++c)for(Index i=0;i<m;++i){
        const auto value=entries[static_cast<std::size_t>(c*m+i)];
        out.normalized(i,c)=std::scalbn(value.fraction,value.exponent-out.exponent);
        if(value.fraction!=0.&&out.normalized(i,c)==0.)return false;
    }
    if(noise.small_covariance.size()!=0) {
        try {
            covariance_boundary::exact_small_covariance_whitening(noise.small_covariance,out.normalized);
        } catch(const std::overflow_error&) {return false;}
        out.exact_whitening_columns=n;
    } else if(!noise.independent&&!correlated_solve(noise.lower,out.normalized,options,out))return false;
    const double maximum=out.normalized.cwiseAbs().maxCoeff();
    if(maximum>0.){
        int e=0;std::frexp(maximum,&e);
        for(Index i=0;i<out.normalized.size();++i){
            const double value=out.normalized.data()[i],v=std::scalbn(value,-e);
            if(!std::isfinite(v)||(value!=0.&&v==0.))return false;
            out.normalized.data()[i]=v;
        }
        out.exponent+=e;
    }
    Eigen::JacobiSVD<Matrix> factor(out.normalized,Eigen::ComputeFullV);
    if(factor.info()!=Eigen::Success||!factor.singularValues().allFinite()||!factor.matrixV().allFinite())return false;
    out.V=factor.matrixV();out.singular.resize(static_cast<std::size_t>(n));out.column_norms.resize(static_cast<std::size_t>(n));
    for(Index c=0;c<n;++c){
        if(c<factor.singularValues().size()){
            auto value=scaled(factor.singularValues()(c));value.exponent+=out.exponent;out.singular[static_cast<std::size_t>(c)]=value;
        }
        auto norm=scaled(out.normalized.col(c).stableNorm());norm.exponent+=out.exponent;out.column_norms[static_cast<std::size_t>(c)]=norm;
    }
    return true;
}

double effective_cutoff(Index m,Index n,bool disjoint,double requested){
    return std::max(requested,disjoint?0.:4.*std::numeric_limits<double>::epsilon()*static_cast<double>(std::max(m,n)));
}
struct RankCutoff {Scaled leading,relative,rounded;};
Index rank_from(const std::vector<Scaled>& singular,const RankCutoff& cutoff){
    Index rank=0;
    for(auto value:singular){
        if(less(cutoff.rounded,value)){++rank;continue;}
        if(value.fraction==0.||value.exponent!=cutoff.rounded.exponent||
           value.fraction!=cutoff.rounded.fraction)continue;
        // A rounded product alias is not necessarily exact equality.
        // Align the represented cutoff to the two normalized original
        // significands; this power-of-two shift is exact, regardless of
        // their physical exponents. The product-rounding residual has at
        // most 53 significant bits on a 2^-106 lattice, so its fused
        // subtraction gives the exact sign without underflow or overflow.
        const int alignment=value.exponent-cutoff.leading.exponent-cutoff.relative.exponent;
        const double aligned=std::scalbn(value.fraction,alignment);
        if(std::fma(-cutoff.leading.fraction,cutoff.relative.fraction,aligned)>0.)++rank;
    }
    return rank;
}

void allocate(EstimableFunctionals& out,Index count){
    out.unresolved_fraction.resize(count);out.estimable.resize(static_cast<std::size_t>(count));
    out.standard_error.resize(count);out.log_standard_error.resize(count);
}
void functional(EstimableFunctionals& out,Index index,double unresolved,Scaled uncertainty,bool estimable){
    out.unresolved_fraction(index)=std::min(1.,unresolved);out.estimable[static_cast<std::size_t>(index)]=estimable;
    out.standard_error(index)=estimable?represented(uncertainty):std::numeric_limits<double>::infinity();
    out.log_standard_error(index)=estimable?log_magnitude(uncertainty):std::numeric_limits<double>::infinity();
}
void coordinate_diagnostics(const Design& design,const Vector& scales,Index rank,double tolerance,EstimableFunctionals& out){
    const Index n=scales.size();allocate(out,n);
    for(Index i=0;i<n;++i){
        const double unresolved=design.V.row(i).tail(n-rank).stableNorm();
        SquareNorm uncertainty;
        if(unresolved<=tolerance)for(Index k=0;k<rank;++k)
            uncertainty.add(divide(multiply(scaled(design.V(i,k)),scaled(scales(i))),design.singular[static_cast<std::size_t>(k)]));
        functional(out,i,unresolved,uncertainty.norm(),unresolved<=tolerance);
    }
}
void contrast_diagnostics(const Design& design,const Vector& scales,const Matrix& contrasts,
                          Index rank,double tolerance,EstimableFunctionals& out){
    const Index count=contrasts.rows(),n=scales.size();allocate(out,count);
    const auto cutoff=scaled(tolerance);
    for(Index i=0;i<count;++i){
        SquareNorm norm,weak,uncertainty;
        for(Index j=0;j<n;++j)norm.add(multiply(scaled(contrasts(i,j)),scaled(scales(j))));
        const auto total=norm.norm();
        if(total.fraction==0.){functional(out,i,0.,{},true);continue;}
        // Evaluate each covector projection as the original triple products
        // V_jk * contrast_j * parameter_scale_j, not a materialized physical
        // scale product that can overflow or lose a cancellation tail.
        for(Index k=0;k<n;++k){
            Sum projection;
            for(Index j=0;j<n;++j)if(contrasts(i,j)!=0.&&design.V(j,k)!=0.)
                projection.add(Sum::split(design.V(j,k)),Sum::split(contrasts(i,j)),scales(j),false);
            const auto v=from_sum(projection);
            if(k<rank)uncertainty.add(divide(v,design.singular[static_cast<std::size_t>(k)]));else weak.add(v);
        }
        const auto unresolved=divide(weak.norm(),total);
        // Only the reported fraction is rounded into physical binary64.
        // A legal subnormal tolerance can otherwise alias an above-threshold
        // scaled ratio (e.g. 1.25 minsub rounds to minsub), falsely reporting
        // a finite standard error in a discarded direction.
        functional(out,i,represented(unresolved),uncertainty.norm(),!less(cutoff,unresolved));
    }
}

Matrix selected_columns(const Matrix& a,const std::vector<Index>& indices){
    Matrix selected(a.rows(),static_cast<Index>(indices.size()));
    for(Index j=0;j<selected.cols();++j)selected.col(j)=a.col(indices[static_cast<std::size_t>(j)]);
    return selected;
}
struct Dependency {
    Matrix coefficients;
    double log_volume{},maximum{};
    Index swap_row{-1},swap_column{-1};
    bool valid{};
};
Dependency solve_dependency(const Matrix& row_basis,const std::vector<Index>& indices){
    Dependency result;
    const Matrix subset=selected_columns(row_basis,indices);
    Eigen::FullPivLU<Matrix> lu(subset);
    lu.setThreshold(4.*std::numeric_limits<double>::epsilon()*static_cast<double>(subset.rows()));
    if(lu.rank()!=subset.rows())return result;
    result.coefficients=lu.solve(row_basis);
    if(!result.coefficients.allFinite())return result;
    const Matrix residual=subset*result.coefficients-row_basis;
    const Matrix scale=subset.cwiseAbs()*result.coefficients.cwiseAbs()+row_basis.cwiseAbs();
    const double tolerance=128.*std::numeric_limits<double>::epsilon()*static_cast<double>(subset.rows());
    if(!residual.allFinite()||!scale.allFinite()||
       (residual.cwiseAbs().array()>tolerance*scale.array()).any())return result;
    for(Index k=0;k<subset.rows();++k)result.log_volume+=std::log(std::abs(lu.matrixLU()(k,k)));
    if(!std::isfinite(result.log_volume))return result;
    std::vector<bool> selected(static_cast<std::size_t>(row_basis.cols()),false);
    for(Index k=0;k<static_cast<Index>(indices.size());++k){
        const Index c=indices[static_cast<std::size_t>(k)];selected[static_cast<std::size_t>(c)]=true;
        result.coefficients.col(c)=Vector::Unit(subset.rows(),k);
    }
    for(Index c=0;c<row_basis.cols();++c)if(!selected[static_cast<std::size_t>(c)])
        for(Index k=0;k<subset.rows();++k){
            const double a=std::abs(result.coefficients(k,c));
            if(a>result.maximum){result.maximum=a;result.swap_row=k;result.swap_column=c;}
        }
    result.valid=true;return result;
}

bool select_subset(const Design& design,Index rank,const ParameterEstimabilityOptions& options,ParameterEstimabilityResult& out){
    const Index n=design.V.rows();auto& selected=out.selected_parameters;
    if(rank==0||rank==n||design.disjoint){
        selected.resize(static_cast<std::size_t>(rank));
        out.dependency_coefficients=Matrix::Zero(rank,n);
        for(Index k=0;k<rank;++k){const Index c=design.disjoint?design.axes[static_cast<std::size_t>(k)]:k;
            selected[static_cast<std::size_t>(k)]=c;out.dependency_coefficients(k,c)=1.;}
        out.dependency_bound_met=true;return true;
    }
    const Matrix basis=design.V.leftCols(rank).transpose();
    Eigen::ColPivHouseholderQR<Matrix> qr(basis);
    selected.resize(static_cast<std::size_t>(rank));
    for(Index k=0;k<rank;++k)selected[static_cast<std::size_t>(k)]=qr.colsPermutation().indices()(k);
    auto current=solve_dependency(basis,selected);
    if(!current.valid)return false;
    out.initial_maximum_dependency_coefficient=current.maximum;out.initial_retained_log_volume=current.log_volume;
    const double allowance=64.*std::numeric_limits<double>::epsilon()*static_cast<double>(rank);
    const double target=options.maximum_dependency_coefficient*(1.+allowance);
    while(current.maximum>target&&out.subset_swaps<options.maximum_subset_swaps){
        const Index row=current.swap_row;
        const auto old=selected[static_cast<std::size_t>(row)];
        selected[static_cast<std::size_t>(row)]=current.swap_column;
        auto next=solve_dependency(basis,selected);
        // Replacing column i by column j multiplies the absolute retained-block
        // determinant by |T(i,j)|. Check realized positive log-volume increase
        // after refactorization, not merely the predicted coefficient.
        if(!next.valid||!(next.log_volume>current.log_volume)){
            selected[static_cast<std::size_t>(row)]=old;break;
        }
        current=std::move(next);++out.subset_swaps;
    }
    out.maximum_dependency_coefficient=current.maximum;out.retained_log_volume=current.log_volume;
    out.dependency_bound_met=current.maximum<=target;out.dependency_coefficients=std::move(current.coefficients);
    return true;
}

bool conditional_diagnostics(const Design& design,Index rank,const RankCutoff& cutoff,ParameterEstimabilityResult& out){
    const Index n=design.V.rows();
    out.column_relative_reconstruction_error=Vector::Zero(n);
    out.global_relative_reconstruction_error=Vector::Zero(n);
    std::vector<Scaled> conditional;
    if(design.disjoint){
        conditional.resize(static_cast<std::size_t>(rank));
        std::vector<bool> chosen(static_cast<std::size_t>(n),false);
        for(Index k=0;k<rank;++k){
            const Index c=out.selected_parameters[static_cast<std::size_t>(k)];chosen[static_cast<std::size_t>(c)]=true;
            conditional[static_cast<std::size_t>(k)]=design.column_norms[static_cast<std::size_t>(c)];
        }
        for(Index j=0;j<n;++j)if(!chosen[static_cast<std::size_t>(j)]&&design.column_norms[static_cast<std::size_t>(j)].fraction!=0.){
            out.column_relative_reconstruction_error(j)=1.;
            out.global_relative_reconstruction_error(j)=represented(divide(design.column_norms[static_cast<std::size_t>(j)],design.singular.front()));
        }
    } else if(rank==n)conditional=design.singular;
    else if(rank>0){
        const Matrix subset=selected_columns(design.normalized,out.selected_parameters);
        Eigen::JacobiSVD<Matrix> factor(subset,0);
        if(factor.info()!=Eigen::Success||!factor.singularValues().allFinite())return false;
        conditional.resize(static_cast<std::size_t>(rank));
        for(Index k=0;k<rank;++k){auto value=scaled(factor.singularValues()(k));value.exponent+=design.exponent;
            conditional[static_cast<std::size_t>(k)]=value;}
        const Matrix residual=design.normalized-subset*out.dependency_coefficients;
        if(!residual.allFinite())return false;
        for(Index j=0;j<n;++j){
            auto norm=scaled(residual.col(j).stableNorm());norm.exponent+=design.exponent;
            const auto column=design.column_norms[static_cast<std::size_t>(j)];
            out.column_relative_reconstruction_error(j)=column.fraction==0.?
                (norm.fraction==0.?0.:std::numeric_limits<double>::infinity()):represented(divide(norm,column));
            out.global_relative_reconstruction_error(j)=represented(divide(norm,design.singular.front()));
        }
    }
    store_spectrum(conditional,out.conditional_singular_values,out.conditional_log_singular_values);
    out.conditional_rank=rank_from(conditional,cutoff);
    out.conditional_resolves_rank=rank>0&&out.conditional_rank==rank;
    if(!conditional.empty()&&conditional.back().fraction!=0.)out.conditional_condition_number=represented(divide(conditional.front(),conditional.back()));
    return true;
}
} // namespace

ParameterEstimabilityResult analyze_parameter_estimability(const Matrix& j,const ParameterEstimabilityOptions& options){
    const Index m=j.rows(),n=j.cols();
    const auto& covariance=options.observation_covariance;
    if(m<1||n<1||!j.allFinite()||options.maximum_workspace_entries==0||
       (options.parameter_scales.size()!=0&&options.parameter_scales.size()!=n)||
       !options.parameter_scales.allFinite()||(options.parameter_scales.array()<=0.).any()||
       (options.contrasts.rows()!=0&&options.contrasts.cols()!=n)||
       (options.contrasts.rows()==0&&options.contrasts.cols()!=0&&options.contrasts.cols()!=n)||!options.contrasts.allFinite()||
       (covariance.size()!=0&&(covariance.rows()!=m||covariance.cols()!=m||!covariance.allFinite()||
                             (covariance.diagonal().array()<=0.).any()))||
       !std::isfinite(options.relative_rank_tolerance)||options.relative_rank_tolerance<0.||options.relative_rank_tolerance>=1.||
       !std::isfinite(options.estimability_tolerance)||options.estimability_tolerance<=0.||options.estimability_tolerance>=1.||
       !std::isfinite(options.maximum_dependency_coefficient)||options.maximum_dependency_coefficient<1.||
       options.maximum_subset_swaps<0)throw std::invalid_argument("Invalid parameter-estimability data or options");
    const auto budget=options.maximum_workspace_entries;
    if(!fits(m,n,budget)||!fits(n,n,budget)||!fits(options.contrasts.rows(),n,budget)||
       (covariance.size()!=0&&!covariance.isDiagonal(0.)&&!fits(m,m,budget)))
        throw std::length_error("Parameter-estimability matrix exceeds workspace budget");
    ParameterEstimabilityResult result;
    result.parameter_scales=options.parameter_scales.size()==0?Vector::Ones(n):options.parameter_scales;
    Noise noise;
    if(!prepare_noise(covariance,m,noise)){result.message="Observation covariance positive definiteness or whitening is numerically unresolved";return result;}
    Design design;
    if(noise.independent&&disjoint_support(j))make_disjoint(j,result.parameter_scales,noise,design);
    else if(!make_dense(j,result.parameter_scales,noise,options,design)){
        result.message="Whitened/scaled sensitivity factorization is outside resolved numerical range";return result;
    }
    result.guarded_whitening_columns=design.guarded_whitening_columns;
    result.exact_whitening_columns=design.exact_whitening_columns;
    result.effective_relative_rank_tolerance=effective_cutoff(m,n,design.disjoint,options.relative_rank_tolerance);
    // Compare rank-sensitive designs in the more accurate whitening route.
    // The guard is a numerical admission, never permission to change a close
    // threshold decision merely for performance.
    if(design.guarded_whitening_columns>0&&design.singular.front().fraction!=0.){
        const double margin=128.*std::numeric_limits<double>::epsilon()*static_cast<double>(std::max(m,n));
        bool near_cutoff=false;
        for(const auto value:design.singular)
            if(std::abs(represented(divide(value,design.singular.front()))-result.effective_relative_rank_tolerance)<=margin){near_cutoff=true;break;}
        if(near_cutoff){
            auto exact_options=options;exact_options.use_guarded_whitening=false;
            Design exact;
            if(!make_dense(j,result.parameter_scales,noise,exact_options,exact)){
                result.message="Rank-sensitive exact whitening confirmation failed";return result;
            }
            result.exact_rank_confirmation=true;result.exact_whitening_columns+=exact.exact_whitening_columns;
            design=std::move(exact);
        }
    }
    const auto leading=design.singular.front(),relative=scaled(result.effective_relative_rank_tolerance);
    const RankCutoff cutoff{leading,relative,multiply(leading,relative)};
    result.rank=rank_from(design.singular,cutoff);
    store_spectrum(design.singular,result.singular_values,result.log_singular_values);
    result.retained_directions=design.V.leftCols(result.rank);result.weak_directions=design.V.rightCols(n-result.rank);
    coordinate_diagnostics(design,result.parameter_scales,result.rank,options.estimability_tolerance,result.parameters);
    contrast_diagnostics(design,result.parameter_scales,options.contrasts,result.rank,options.estimability_tolerance,result.contrasts);
    if(!select_subset(design,result.rank,options,result)||!conditional_diagnostics(design,result.rank,cutoff,result)){
        result.message="Conditional subset factorization or original reconstruction is numerically unresolved";return result;
    }
    if(!result.dependency_bound_met)result.message="Conditional subset completed; dependency-coefficient target not reached within swap limit or realized volume improvement";
    else if(result.rank>0&&!result.conditional_resolves_rank)result.message="Conditional subset does not resolve the full retained rank at the global cutoff";
    result.status=NumericalStatus::success;
    return result;
}
} // namespace control_library

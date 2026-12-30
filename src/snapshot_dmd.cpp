#include <control_library/snapshot_dmd.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/QR>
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
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shift(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled divide(Scaled a,Scaled b){return shift(split(a.fraction/b.fraction),a.exponent-b.exponent);}
Scaled multiply(Scaled a,Scaled b){return shift(split(a.fraction*b.fraction),a.exponent+b.exponent);}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
Scaled difference(double a,double b){
    const double d=a-b;
    if(std::isfinite(d))return split(d);
    Sum s;s.add(Sum::split(a),Sum::split(1.),1.,false);
    s.add(Sum::split(b),Sum::split(1.),-1.,false);return s.finish_scaled();
}
Scaled normalized(double x,double center,double scale){return divide(difference(x,center),split(scale));}
template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x){
    constexpr double lo=0x1p-200,hi=0x1p200;
    return((x.array()==0.)||((x.array().abs()>=lo)&&(x.array().abs()<=hi))).all();
}
template<class Derived> double norm(const Eigen::MatrixBase<Derived>& x){
    const double q=x.squaredNorm();
    if(std::isnormal(q)||x.size()==0)return std::sqrt(q);
    return x.stableNorm();
}
bool take(std::size_t& total,std::size_t cap,Index rows,Index cols){
    if(rows<0||cols<0||total>cap)return false;
    const auto left=cap-total;
    if(cols!=0&&static_cast<std::size_t>(rows)>left/static_cast<std::size_t>(cols))return false;
    total+=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
struct Prepared {Matrix rows;int exponent{};};
std::optional<Prepared> prepare(const Matrix& x,const SnapshotPODResult& pod,std::optional<int> required={}){
    Prepared b{Matrix(x.rows(),x.cols()),0};
    int exponent=std::numeric_limits<int>::min();
    if(ordinary_range(x)&&ordinary_range(pod.center)&&ordinary_range(pod.variable_scales)){
        for(Index j=0;j<x.cols();++j)b.rows.col(j)=(x.col(j).array()-pod.center(j))/pod.variable_scales(j);
        if(!b.rows.allFinite())return std::nullopt;
        exponent=required?*required:split(b.rows.cwiseAbs().maxCoeff()).exponent;
        const double factor=std::scalbn(1.,-exponent);
        if(std::isnormal(factor)){
            b.rows*=factor;b.exponent=exponent;
            return b;
        }
    }
    exponent=std::numeric_limits<int>::min();
    if(required)exponent=*required;
    else for(Index j=0;j<x.cols();++j)for(Index i=0;i<x.rows();++i){
        const auto z=normalized(x(i,j),pod.center(j),pod.variable_scales(j));
        if(z.fraction!=0.)exponent=std::max(exponent,z.exponent);
    }
    if(exponent==std::numeric_limits<int>::min())exponent=0;
    for(Index j=0;j<x.cols();++j)for(Index i=0;i<x.rows();++i){
        const auto z=shift(normalized(x(i,j),pod.center(j),pod.variable_scales(j)),-exponent);
        const double v=value(z);
        if(!std::isfinite(v)||(z.fraction!=0.&&v==0.))return std::nullopt;
        b.rows(i,j)=v;
    }
    b.exponent=exponent;return b;
}
bool score(const Matrix& physical,const Prepared& b,const SnapshotPODResult& pod,
           Matrix& result,std::size_t& guarded){
    result.noalias()=b.rows*pod.basis;
    if(!result.allFinite())return false;
    if(result.cols()==0)return true;
    const double allowance=64.*eps*(static_cast<double>(physical.cols())+8.);
    // The usual GEMM path is checked against a conservative row absolute
    // envelope; potentially cancelled or subnormal coordinates use POD's
    // guarded original-physical projection, not merely rounded differences.
    const Vector peaks=b.rows.cwiseAbs().rowwise().maxCoeff();
    const Vector basis_l1=pod.basis.cwiseAbs().colwise().sum().transpose();
    std::optional<SnapshotPODResult> map;
    for(Index i=0;i<result.rows();++i){
        bool fallback=false;
        for(Index j=0;j<result.cols();++j){
            const double estimate=peaks(i)*basis_l1(j);
            const double v=result(i,j);
            if(std::isnormal(v)&&std::isnormal(estimate)&&std::abs(v)>allowance*estimate)continue;
            // Exactly disjoint support is a structural zero, not a dot
            // product whose small terms were rounded away.
            if(v==0.&&((b.rows.row(i).array()==0.)||(pod.basis.col(j).transpose().array()==0.)).all())continue;
            fallback=true;break;
        }
        if(!fallback)continue;
        if(!map){map=pod;map->snapshot_exponent=b.exponent;}
        try{result.row(i)=project_snapshot_pod(*map,physical.row(i).transpose()).transpose();}
        catch(const std::overflow_error&){return false;}
        ++guarded;
    }
    return result.allFinite();
}
// A small original cross-product can be lost when strong terms cancel.
// The fast product uses singular-normalized scores; ambiguous entries
// reduce the original represented scores first and divide by the retained
// singular value only afterwards. This avoids creating a large spurious
// coefficient by rounding every normalized entry before cancellation.
bool guarded_cross(const Matrix& original,const Matrix& q,const Matrix& w,
                   const Vector& singular,Matrix& rhs,std::size_t& reductions){
    rhs.noalias()=q.transpose()*w;
    if(!rhs.allFinite())return false;
    const auto bound=32.*eps*(static_cast<double>(q.rows())+8.);
    Vector lhs(q.cols()),target(w.cols());
    for(Index j=0;j<q.cols();++j)lhs(j)=norm(q.col(j));
    for(Index j=0;j<w.cols();++j)target(j)=norm(w.col(j));
    for(Index j=0;j<w.cols();++j)for(Index i=0;i<q.cols();++i){
        if(target(j)==0.)continue;
        const double envelope=lhs(i)*target(j);
        if(std::isnormal(rhs(i,j))&&std::isnormal(envelope)&&std::abs(rhs(i,j))>bound*envelope)continue;
        Sum sum;
        for(Index t=0;t<q.rows();++t){
            const double a=original(t,i),b=w(t,j);
            if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),1.,false);
        }
        const auto z=divide(sum.finish_scaled(),split(singular(i)));
        const double v=value(z);
        if(!std::isfinite(v)||(z.fraction!=0.&&v==0.))return false;
        rhs(i,j)=v;++reductions;
    }
    return true;
}
bool publish_coefficients(const Matrix& coefficients,const Vector& singular,
                          const std::vector<int>& target_exponent,Matrix& published,Matrix& checked){
    const Index k=singular.size();
    published.resize(k,k);checked.resize(k,k);
    for(Index j=0;j<k;++j)for(Index i=0;i<k;++i){
        const auto z=shift(divide(split(coefficients(i,j)),split(singular(i))),
                           target_exponent[static_cast<std::size_t>(j)]);
        const double v=value(z);
        if(!std::isfinite(v)||(z.fraction!=0.&&v==0.))return false;
        published(j,i)=v;
        const auto actual=shift(multiply(split(v),split(singular(i))),
                               -target_exponent[static_cast<std::size_t>(j)]);
        checked(i,j)=value(actual);
        if(!std::isfinite(checked(i,j))||(actual.fraction!=0.&&checked(i,j)==0.))return false;
    }
    return true;
}
bool certificate(const Matrix& q,const Matrix& targets,const Matrix& coefficients,
                 const Matrix& gram,const Matrix& rhs,double tolerance,double& defect,Matrix& fitted){
    fitted.noalias()=q*coefficients;
    if(!fitted.allFinite())return false;
    const Matrix residual=targets-fitted;
    const Matrix gradient=q.transpose()*residual;
    const Matrix independently_formed=rhs-gram*coefficients;
    if(!gradient.allFinite()||!independently_formed.allFinite())return false;
    defect=0.;
    for(Index j=0;j<targets.cols();++j){
        const double denominator=norm(targets.col(j));
        const double g=std::max(gradient.col(j).cwiseAbs().maxCoeff(),independently_formed.col(j).cwiseAbs().maxCoeff());
        if(denominator==0.){
            if(!fitted.col(j).isZero(0.))return false;
        }else defect=std::max(defect,g/denominator);
    }
    return std::isfinite(defect)&&defect<=tolerance;
}
// Norm of separately scaled columns without rounding the absolute
// projected norm (or its square) through the subnormal range first.
Scaled column_scaled_norm(const Matrix& a,const std::vector<int>& exponents){
    Scaled total{};
    for(Index j=0;j<a.cols();++j){
        auto v=shift(split(norm(a.col(j))),exponents[static_cast<std::size_t>(j)]);
        if(v.fraction==0.)continue;
        if(total.fraction==0.){total=v;continue;}
        if(v.exponent>total.exponent)std::swap(v,total);
        total=shift(split(std::hypot(total.fraction,std::scalbn(v.fraction,v.exponent-total.exponent))),total.exponent);
    }
    return total;
}
double ratio(double e,double total){return total==0.?(e==0.?0.:inf):e/total;}
double ratio(Scaled e,Scaled total){return total.fraction==0.?(e.fraction==0.?0.:inf):value(divide(e,total));}
} // namespace

SnapshotDMDResult fit_snapshot_dmd(const Matrix& inputs,const Matrix& outputs,const SnapshotDMDOptions& options){
    const Index m=inputs.rows(),p=inputs.cols();
    if(m<=0||p<=0||outputs.rows()!=m||outputs.cols()!=p||!inputs.allFinite()||!outputs.allFinite()||
       (options.pod.centering!=SnapshotCentering::uncentered&&options.pod.centering!=SnapshotCentering::fixed_origin)||
       options.pod.order<0||options.pod.order>p||!(options.stationarity_tolerance>0.&&options.stationarity_tolerance<1.))
        throw std::invalid_argument("Invalid paired snapshot DMD dimensions/options");
    SnapshotDMDResult r;
    auto fail=[&](NumericalStatus status,const char* message){
        r.status=status;r.message=message;r.scaled_transition.resize(0,0);
        r.transition.resize(0,0);r.transition_available=false;return std::move(r);
    };
    const Index maxk=options.pod.order==0?std::min(m,p):std::min(m,options.pod.order);
    const auto cap=options.pod.maximum_workspace_entries;
    std::size_t entries=0;
    // Both normalized snapshots, input/output score and normalized target
    // work, QR matrix and residual/scratch, retained-map and block buffers.
    for(int i=0;i<2;++i)if(!take(entries,cap,m,p))throw std::length_error("DMD workspace exceeds entry limit");
    for(int i=0;i<9;++i)if(!take(entries,cap,m,maxk))throw std::length_error("DMD score workspace exceeds entry limit");
    for(int i=0;i<12;++i)if(!take(entries,cap,maxk,maxk))throw std::length_error("DMD operator workspace exceeds entry limit");
    if(!take(entries,cap,p,maxk)||!take(entries,cap,std::min<Index>(64,m),p)||
       !take(entries,cap,std::min<Index>(64,m),p)||
       !take(entries,cap,m,1)||!take(entries,cap,p,8)||!take(entries,cap,maxk,8))
        throw std::length_error("DMD diagnostic workspace exceeds entry limit");
    auto po=options.pod;po.maximum_workspace_entries=cap-entries;
    r.input_pod=fit_snapshot_pod(inputs,po);
    r.tracked_workspace_entries=entries+r.input_pod.tracked_workspace_entries;
    if(!r.input_pod.complete())return fail(r.input_pod.status,"Input POD rank or basis was unresolved");
    const auto& pod=r.input_pod;const Index k=pod.retained_order;
    auto by=prepare(outputs,pod);
    if(!by)return fail(NumericalStatus::numerical_failure,"Output snapshot normalization is not representable");
    r.output_snapshot_exponent=by->exponent;
    r.transition_exponent=by->exponent-pod.snapshot_exponent;
    if(k==0){
        r.scaled_transition.resize(0,0);r.transition.resize(0,0);r.transition_available=true;
        r.score_orthogonality_error=0.;r.maximum_score_stationarity=0.;r.relative_projected_fit_error=0.;
        r.relative_output_projection_error=r.relative_one_step_error=by->rows.isZero(0.)?0.:1.;
        r.status=NumericalStatus::success;r.message="Completed zero-dimensional retained map";return r;
    }
    auto bx=prepare(inputs,pod,pod.snapshot_exponent);
    if(!bx)return fail(NumericalStatus::numerical_failure,"Input snapshot normalization is not representable");
    Matrix zx,zy;
    if(!score(inputs,*bx,pod,zx,r.exact_projected_rows)||!score(outputs,*by,pod,zy,r.exact_projected_rows))
        return fail(NumericalStatus::numerical_failure,"Original snapshot projection could not be resolved");
    bx.reset();
    const Vector singular=pod.scaled_singular_values.head(k);
    Matrix q=zx;
    for(Index j=0;j<k;++j)for(Index i=0;i<m;++i){
        const double v=q(i,j)/singular(j);
        if(!std::isfinite(v)||(q(i,j)!=0.&&v==0.))
            return fail(NumericalStatus::numerical_failure,"Retained score normalization failed");
        q(i,j)=v;
    }
    const Matrix gram=q.transpose()*q;
    r.score_orthogonality_error=norm((gram-Matrix::Identity(k,k)).eval());
    if(!std::isfinite(r.score_orthogonality_error))
        return fail(NumericalStatus::numerical_failure,"Original retained score basis verification failed");
    // Separately normalize each target score column before least squares:
    // strong unrelated output coordinates cannot define a tiny column's
    // stationarity scale or erase its residual norm by squaring.
    Matrix w=zy;
    std::vector<int> exponents(static_cast<std::size_t>(k));
    for(Index j=0;j<k;++j){
        const int e=split(w.col(j).cwiseAbs().maxCoeff()).exponent;
        exponents[static_cast<std::size_t>(j)]=e;
        for(Index i=0;i<m;++i){
            const double v=std::scalbn(w(i,j),-e);
            if(!std::isfinite(v)||(w(i,j)!=0.&&v==0.))
                return fail(NumericalStatus::numerical_failure,"Target score column normalization lost a nonzero entry");
            w(i,j)=v;
        }
    }
    Matrix rhs;
    if(!guarded_cross(zx,q,w,singular,rhs,r.exact_score_products))
        return fail(NumericalStatus::numerical_failure,"Original score cross-product outside range");
    Matrix fitted,published,checked;
    auto accept=[&](const Matrix& c){
        return c.allFinite()&&publish_coefficients(c,singular,exponents,published,checked)&&
            certificate(q,w,checked,gram,rhs,options.stationarity_tolerance,r.maximum_score_stationarity,fitted);
    };
    const double bound=std::min(options.stationarity_tolerance,32.*eps*(static_cast<double>(m)+static_cast<double>(k)+8.));
    bool accepted=false;
    if(options.prefer_orthogonal_scores&&r.score_orthogonality_error<=bound){
        accepted=accept(rhs);r.used_orthogonal_scores=accepted;
    }
    if(!accepted){
        if(options.maximum_score_qr_factorizations==0)
            return fail(NumericalStatus::max_iterations,"Direct score QR budget exhausted");
        ++r.score_qr_factorizations;
        Eigen::ColPivHouseholderQR<Matrix> qr(q);
        qr.setThreshold(std::min(.99,8.*eps*(static_cast<double>(std::max(m,k))+1.)));
        if(qr.rank()!=k)return fail(NumericalStatus::tolerance_not_met,"Retained original scores lost numerical rank");
        if(r.exact_score_products!=0){
            // q consists of the retained scores divided by their verified
            // singular values. If near-orthonormal, its Gram condition
            // number is bounded by (1+0.1)/(1-0.1). Solve the guarded
            // normal RHS using the existing pivoted QR triangular factor
            // rather than recomputing Q_householder^T*w from huge targets.
            // Never use this exceptional correction on uncertain conditioning.
            if(r.score_orthogonality_error>.1)
                return fail(NumericalStatus::tolerance_not_met,"Guarded score solve conditioning is unresolved");
            const Matrix upper=qr.matrixR().topLeftCorner(k,k).template triangularView<Eigen::Upper>();
            const Matrix permuted=qr.colsPermutation().transpose()*rhs;
            const Matrix intermediate=upper.transpose().template triangularView<Eigen::Lower>().solve(permuted);
            const Matrix solution=qr.colsPermutation()*upper.template triangularView<Eigen::Upper>().solve(intermediate);
            ++r.guarded_qr_score_solves;
            accepted=accept(solution);
        }else accepted=accept(qr.solve(w));
        if(!accepted)return fail(NumericalStatus::tolerance_not_met,"Reduced map or score stationarity was unresolved");
    }
    r.relative_projected_fit_error=ratio(column_scaled_norm((w-fitted).eval(),exponents),
                                         column_scaled_norm(w,exponents));
    // Restore output score units only after verifying the published map.
    for(Index j=0;j<k;++j)for(Index i=0;i<m;++i){
        const auto e=exponents[static_cast<std::size_t>(j)];
        fitted(i,j)=std::scalbn(fitted(i,j),e);
    }
    if(!fitted.allFinite())return fail(NumericalStatus::numerical_failure,"Fitted output scores exceed numerical range");
    double projection=0.,full=0.;
    for(Index i=0;i<m;i+=64){
        const Index count=std::min<Index>(64,m-i);
        const Matrix z=by->rows.middleRows(i,count);
        projection=std::hypot(projection,norm((z-zy.middleRows(i,count)*pod.basis.transpose()).eval()));
        full=std::hypot(full,norm((z-fitted.middleRows(i,count)*pod.basis.transpose()).eval()));
    }
    const double total=norm(by->rows);
    r.relative_output_projection_error=ratio(projection,total);
    r.relative_one_step_error=ratio(full,total);
    if(!std::isfinite(r.relative_projected_fit_error)||!std::isfinite(r.relative_output_projection_error)||
       !std::isfinite(r.relative_one_step_error))
        return fail(NumericalStatus::numerical_failure,"Reduced output residual diagnostics are unresolved");
    r.scaled_transition=std::move(published);r.transition.resize(k,k);r.transition_available=true;
    for(Index j=0;j<k;++j)for(Index i=0;i<k;++i){
        const double v=std::scalbn(r.scaled_transition(i,j),r.transition_exponent);
        if(!std::isfinite(v)||(r.scaled_transition(i,j)!=0.&&v==0.))r.transition_available=false;
        r.transition(i,j)=v;
    }
    if(!r.transition_available)r.transition.resize(0,0);
    r.status=NumericalStatus::success;r.message=r.used_orthogonal_scores?
        "Verified projected DMD using retained singular-normalized scores":
        "Verified projected DMD using direct pivoted score QR";
    return r;
}
} // namespace control_library

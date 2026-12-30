#include <control_library/randomized_svd.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <stdexcept>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double tiny=std::numeric_limits<double>::denorm_min();
bool take(std::size_t& total,std::size_t cap,Index rows,Index cols){
    if(rows<0||cols<0||total>cap)return false;
    if(cols!=0&&static_cast<std::size_t>(rows)>(cap-total)/static_cast<std::size_t>(cols))return false;
    total+=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
template<class Derived> double norm(const Eigen::MatrixBase<Derived>& x){
    const double q=x.squaredNorm();
    if(std::isnormal(q)||x.size()==0)return std::sqrt(q);
    const double peak=x.cwiseAbs().maxCoeff();
    if(peak==0.)return 0.;
    int exponent=0;std::frexp(peak,&exponent);
    double sum=0.,correction=0.;
    for(Index j=0;j<x.cols();++j)for(Index i=0;i<x.rows();++i){
        const double v=std::scalbn(x(i,j),-exponent),term=v*v,next=sum+term;
        correction+=(sum>=term)?(sum-next)+term:(term-next)+sum;sum=next;
    }
    return std::scalbn(std::sqrt(sum+correction),exponent);
}
bool pass(RandomizedSVDResult& r,const RandomizedSVDOptions& o){
    if(r.matrix_passes>=o.maximum_matrix_passes)return false;
    ++r.matrix_passes;return true;
}
bool normalize(const Matrix& a,bool transpose,Matrix& b,int& exponent){
    const double peak=a.cwiseAbs().maxCoeff();std::frexp(peak,&exponent);
    b.resize(transpose?a.cols():a.rows(),transpose?a.rows():a.cols());
    for(Index j=0;j<b.cols();++j)for(Index i=0;i<b.rows();++i){
        const double x=transpose?a(j,i):a(i,j),v=std::scalbn(x,-exponent);
        // Power-of-two scaling must preserve the represented original
        // matrix, including nonzero subnormals that might round without
        // vanishing.
        if(!std::isfinite(v)||(x!=0.&&v==0.)||
           (v!=0.&&!std::isnormal(v)&&std::scalbn(v,exponent)!=x))return false;
        b(i,j)=v;
    }
    return true;
}
Matrix gaussian(Index rows,Index cols,std::uint64_t seed){
    std::mt19937_64 rng(seed);
    constexpr double two_pi=6.283185307179586476925286766559;
    Matrix omega(rows,cols);
    // Explicit integer-to-uniform conversion plus Box-Muller avoids
    // implementation-defined distribution state/caching. Transcendentals
    // are repeatable for the same numeric stack, not all libraries.
    for(Index j=0;j<cols;++j)for(Index i=0;i<rows;i+=2){
        const double u=std::ldexp(static_cast<double>((rng()>>12)+1),-52);
        const double angle=two_pi*std::ldexp(static_cast<double>(rng()>>12),-52);
        const double radius=std::sqrt(-2.*std::log(u));
        omega(i,j)=radius*std::cos(angle);
        if(i+1<rows)omega(i+1,j)=radius*std::sin(angle);
    }
    return omega;
}
std::optional<Matrix> orth(const Matrix& y,double rank_tolerance,double verify,RandomizedSVDResult& r){
    if(!y.allFinite())return std::nullopt;
    ++r.qr_factorizations;
    Eigen::ColPivHouseholderQR<Matrix> qr(y);
    qr.setThreshold(rank_tolerance);
    const Index rank=qr.rank();
    Matrix q=y.rows()==0?Matrix(0,0):Matrix(qr.householderQ()*Matrix::Identity(y.rows(),rank));
    if(!q.allFinite()||norm((q.transpose()*q-Matrix::Identity(rank,rank)).eval())>verify)return std::nullopt;
    return q;
}
Index numerical_rank(const Vector& s,double tolerance){
    if(s.size()==0||s(0)<=0.)return 0;
    Index k=0;
    for(;k<s.size();++k){
        if(s(k)==0.)break;
        const double threshold=tolerance*s(0);
        if(s(k)==threshold?std::fma(-tolerance,s(0),s(k))<=0.:s(k)<threshold)break;
    }
    return k;
}
void raw(Sum& sum,double a,double b,double c=1.){
    if(a!=0.&&b!=0.&&c!=0.)sum.add(Sum::split(a),Sum::split(b),c,false);
}
struct Error {double observed{},upper{};};
std::optional<Error> original_error(const Matrix& a,const Matrix& u,const Vector& s,const Matrix& v,
                                    RandomizedSVDResult& report){
    Error e;
    const Index k=s.size();
    const double allowance=32.*eps*(static_cast<double>(k)+8.);
    const double underflow=16.*(static_cast<double>(k)+8.)*tiny;
    const double ss=s.sum();
    const Vector up=u.cwiseAbs().rowwise().maxCoeff(),vp=v.cwiseAbs().rowwise().maxCoeff();
    const Matrix us=u*s.asDiagonal();
    for(Index i=0;i<a.rows();i+=64){
        const Index count=std::min<Index>(64,a.rows()-i);
        Matrix residual=a.middleRows(i,count)-us.middleRows(i,count)*v.transpose();
        if(!residual.allFinite())return std::nullopt;
        Matrix upper(count,a.cols());
        for(Index j=0;j<a.cols();++j)for(Index t=0;t<count;++t){
            const double x=a(i+t,j),r=residual(t,j);
            // Bound ordinary product/subtraction rounding by a conservative
            // absolute product envelope (sum(s)*row maxima) and a gradual
            // underflow allowance. If its sign/magnitude is ambiguous,
            // reduce the actual represented triple products exactly.
            const double magnitude=std::abs(x)+ss*up(i+t)*vp(j);
            const double error=allowance*magnitude+underflow;
            if(std::isnormal(r)&&std::isfinite(error)&&std::abs(r)>error){
                upper(t,j)=std::nextafter(std::abs(r)+error,inf);continue;
            }
            if(r==0.&&x==0.&&((u.row(i+t).array()==0.)||(v.row(j).array()==0.)).all()){
                upper(t,j)=0.;continue;
            }
            Sum sum;raw(sum,x,1.);
            for(Index l=0;l<k;++l)raw(sum,u(i+t,l),v(j,l),-s(l));
            auto c=sum;const auto exact=c.finish_scaled();
            const double d=sum.finish();
            if(!std::isfinite(d))return std::nullopt;
            residual(t,j)=d;++report.exact_residual_entries;
            // Keep a positive upper bound even when a nonzero exact
            // residual rounds through the smallest binary64 magnitude.
            upper(t,j)=exact.fraction==0.?0.:std::nextafter(std::abs(d),inf);
        }
        const double measured=norm(residual),hi=norm(upper);
        if(!std::isfinite(measured)||!std::isfinite(hi))return std::nullopt;
        const double rounding=8.*eps*(static_cast<double>(upper.size())+8.);
        const double outward=hi==0.?0.:std::nextafter(hi*(1.+rounding),inf);
        e.observed=std::hypot(e.observed,measured);
        const double joined=std::hypot(e.upper,outward);
        e.upper=joined==0.?0.:std::nextafter(joined*(1.+16.*eps),inf);
    }
    if(!std::isfinite(e.observed)||!std::isfinite(e.upper))return std::nullopt;
    return e;
}
} // namespace

RandomizedSVDResult randomized_svd(const Matrix& matrix,const RandomizedSVDOptions& o){
    const Index rows=matrix.rows(),cols=matrix.cols(),small=std::min(rows,cols),large=std::max(rows,cols);
    if(rows<=0||cols<=0||!matrix.allFinite()||o.order<=0||o.order>small||
       !(o.relative_rank_tolerance>=0.&&o.relative_rank_tolerance<1.)||
       !(o.verification_tolerance>0.&&o.verification_tolerance<1.)||
       !(o.maximum_relative_frobenius_error>=0.&&o.maximum_relative_frobenius_error<=1.))
        throw std::invalid_argument("Invalid randomized SVD input or options");
    RandomizedSVDResult r;r.requested_order=o.order;r.transposed_working_matrix=rows<cols;
    r.effective_relative_rank_tolerance=std::max(o.relative_rank_tolerance,
        std::min(.99,8.*eps*(static_cast<double>(large)+1.)));
    const Index width=o.order+static_cast<Index>(std::min(o.oversampling,static_cast<std::size_t>(small-o.order)));
    r.sketch_width=width;
    const auto cap=o.maximum_workspace_entries;std::size_t entries=0;
    if(!take(entries,cap,large,small))throw std::length_error("Randomized SVD scaled matrix exceeds entry limit");
    for(int i=0;i<5;++i)
        if(!take(entries,cap,large,width)||!take(entries,cap,small,width))
            throw std::length_error("Randomized SVD sketch workspace exceeds entry limit");
    for(int i=0;i<5;++i)if(!take(entries,cap,width,width))
        throw std::length_error("Randomized SVD compressed workspace exceeds entry limit");
    for(int i=0;i<3;++i)if(!take(entries,cap,std::min<Index>(64,large),small))
        throw std::length_error("Randomized SVD residual workspace exceeds entry limit");
    if(!take(entries,cap,large,4)||!take(entries,cap,small,4)||!take(entries,cap,width,4))
        throw std::length_error("Randomized SVD diagnostic workspace exceeds entry limit");
    r.tracked_workspace_entries=entries;
    auto stop=[&](NumericalStatus status,const char* why){
        r.status=status;r.message=why;
        if(!r.verified_approximation){
            r.left.resize(rows,0);r.right.resize(cols,0);r.scaled_singular_values.resize(0);
            r.singular_values.resize(0);r.singular_values_available=false;r.retained_order=0;
        }
        return std::move(r);
    };
    Matrix a;
    if(!normalize(matrix,r.transposed_working_matrix,a,r.data_exponent))
        return stop(NumericalStatus::numerical_failure,"Exact common input normalization failed");
    r.scaled_input_norm=norm(a);
    if(r.scaled_input_norm==0.){
        r.verified_approximation=true;r.singular_values_available=true;
        r.left.resize(rows,0);r.right.resize(cols,0);r.scaled_residual_norm=0.;
        r.relative_frobenius_error=r.relative_frobenius_error_upper=r.scaled_frobenius_error_upper=0.;
        r.energy_consistency_error=r.left_orthogonality_error=r.right_orthogonality_error=0.;
        r.forward_relation_error=r.adjoint_relation_error=0.;
        return stop(NumericalStatus::success,"Exact zero matrix");
    }
    if(!pass(r,o))return stop(NumericalStatus::max_iterations,"Initial sketch pass unavailable");
    auto q=orth((a*gaussian(small,width,o.seed)).eval(),r.effective_relative_rank_tolerance,o.verification_tolerance,r);
    if(!q||q->cols()==0)return stop(NumericalStatus::tolerance_not_met,"Initial sample range unresolved");
    r.sketch_rank=q->cols();
    for(std::size_t it=0;it<o.power_iterations;++it){
        if(!pass(r,o))return stop(NumericalStatus::max_iterations,"Adjoint power pass unavailable");
        auto z=orth((a.transpose()*(*q)).eval(),r.effective_relative_rank_tolerance,o.verification_tolerance,r);
        if(!z||z->cols()==0)return stop(NumericalStatus::tolerance_not_met,"Adjoint sample range unresolved");
        if(!pass(r,o))return stop(NumericalStatus::max_iterations,"Forward power pass unavailable");
        q=orth((a*(*z)).eval(),r.effective_relative_rank_tolerance,o.verification_tolerance,r);
        if(!q||q->cols()==0)return stop(NumericalStatus::tolerance_not_met,"Forward sample range unresolved");
        r.sketch_rank=q->cols();++r.completed_power_iterations;
    }
    if(!pass(r,o))return stop(NumericalStatus::max_iterations,"Compression pass unavailable");
    const Matrix b=q->transpose()*a;
    if(!b.allFinite())return stop(NumericalStatus::numerical_failure,"Compressed matrix outside range");
    ++r.compressed_svd_factorizations;
    Eigen::JacobiSVD<Matrix> svd(b,Eigen::ComputeThinU|Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite())
        return stop(NumericalStatus::numerical_failure,"Compressed SVD failed");
    r.compressed_rank=numerical_rank(svd.singularValues(),r.effective_relative_rank_tolerance);
    const Index k=std::min(o.order,r.compressed_rank);r.retained_order=k;
    if(k==0)return stop(NumericalStatus::tolerance_not_met,"Compressed numerical range unresolved");
    Matrix u=(*q)*svd.matrixU().leftCols(k),v=svd.matrixV().leftCols(k);
    const Vector s=svd.singularValues().head(k);q.reset();
    const double ortho_u=norm((u.transpose()*u-Matrix::Identity(k,k)).eval());
    const double ortho_v=norm((v.transpose()*v-Matrix::Identity(k,k)).eval());
    if(!u.allFinite()||!v.allFinite()||!std::isfinite(ortho_u)||!std::isfinite(ortho_v)||
       ortho_u>o.verification_tolerance||ortho_v>o.verification_tolerance)
        return stop(NumericalStatus::numerical_failure,"Retained basis orthogonality failed");
    if(!pass(r,o))return stop(NumericalStatus::max_iterations,"Forward verification pass unavailable");
    const Matrix forward=a*v-u*s.asDiagonal();
    const double err_forward=norm(forward)/r.scaled_input_norm;
    if(!pass(r,o))return stop(NumericalStatus::max_iterations,"Adjoint verification pass unavailable");
    const Matrix adjoint=a.transpose()*u-v*s.asDiagonal();
    const double err_adjoint=norm(adjoint)/r.scaled_input_norm;
    // Compression fixes the adjoint relation in the working orientation.
    // The other relation is allowed to be approximate.
    if(!std::isfinite(err_forward)||!std::isfinite(err_adjoint)||err_adjoint>o.verification_tolerance)
        return stop(NumericalStatus::numerical_failure,"Original compressed-side singular relation failed");
    if(!pass(r,o))return stop(NumericalStatus::max_iterations,"Direct residual pass unavailable");
    const auto e=original_error(a,u,s,v,r);
    if(!e)return stop(NumericalStatus::numerical_failure,"Original matrix residual outside range");
    r.scaled_residual_norm=e->observed;r.scaled_frobenius_error_upper=e->upper;
    r.relative_frobenius_error=e->observed/r.scaled_input_norm;
    const double input_rounding=8.*eps*(static_cast<double>(a.size())+8.);
    const double lower=std::nextafter(r.scaled_input_norm*(1.-input_rounding),0.);
    if(!(lower>0.))return stop(NumericalStatus::numerical_failure,"Scaled input norm lower estimate unresolved");
    r.relative_frobenius_error_upper=e->upper==0.?0.:std::nextafter(e->upper/lower,inf);
    const double retained=norm(s)/r.scaled_input_norm;
    r.retained_energy_fraction=retained*retained;
    r.energy_consistency_error=std::abs(1.-r.retained_energy_fraction-
                                        r.relative_frobenius_error*r.relative_frobenius_error);
    if(!std::isfinite(r.energy_consistency_error)||r.energy_consistency_error>o.verification_tolerance||
       !std::isfinite(r.relative_frobenius_error_upper)||
       r.relative_frobenius_error_upper<r.relative_frobenius_error)
        return stop(NumericalStatus::numerical_failure,"Direct residual and retained energy do not agree");
    if(r.transposed_working_matrix){
        r.left=std::move(v);r.right=std::move(u);r.left_orthogonality_error=ortho_v;r.right_orthogonality_error=ortho_u;
        r.forward_relation_error=err_adjoint;r.adjoint_relation_error=err_forward;
    }else{
        r.left=std::move(u);r.right=std::move(v);r.left_orthogonality_error=ortho_u;r.right_orthogonality_error=ortho_v;
        r.forward_relation_error=err_forward;r.adjoint_relation_error=err_adjoint;
    }
    r.scaled_singular_values=s;r.singular_values.resize(k);r.singular_values_available=true;
    for(Index i=0;i<k;++i){
        const double vphysical=std::scalbn(s(i),r.data_exponent);
        // A directed overflow of a positive binary-scaled magnitude can
        // saturate at the finite maximum. Check that cold boundary in
        // exponent units without excluding a genuinely finite DBL_MAX or
        // requiring a reversible rounded subnormal convenience value.
        if(!std::isfinite(vphysical)||(s(i)!=0.&&vphysical==0.)||
           (vphysical==std::numeric_limits<double>::max()&&s(i)>0.&&
            std::ilogb(s(i))+r.data_exponent>=std::numeric_limits<double>::max_exponent))
            r.singular_values_available=false;
        r.singular_values(i)=vphysical;
    }
    if(!r.singular_values_available)r.singular_values.resize(0);
    r.verified_approximation=true;
    if(r.relative_frobenius_error_upper>o.maximum_relative_frobenius_error)
        return stop(NumericalStatus::tolerance_not_met,"Verified approximation exceeds requested Frobenius error budget");
    return stop(NumericalStatus::success,"Verified randomized low-rank approximation meets requested error budget");
}
} // namespace control_library

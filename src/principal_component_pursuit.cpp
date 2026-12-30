#include <control_library/principal_component_pursuit.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double tiny=std::numeric_limits<double>::denorm_min();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shift(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled product(Scaled a,Scaled b){return shift(split(a.fraction*b.fraction),a.exponent+b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
Scaled upper(Scaled a){if(a.fraction>0.)a.fraction=std::nextafter(a.fraction,inf);return shift(split(a.fraction),a.exponent);}
Scaled lower(Scaled a){if(a.fraction>0.)a.fraction=std::nextafter(a.fraction,0.);return shift(split(a.fraction),a.exponent);}
Scaled add_positive(Scaled a,Scaled b){
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    if(a.exponent<b.exponent)std::swap(a,b);
    return upper(shift(split(a.fraction+std::scalbn(b.fraction,b.exponent-a.exponent)),a.exponent));
}
void raw(Sum& sum,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
bool sparse_endpoint_exact(double lambda,std::size_t entries){
    // The sufficient analytic endpoint inequality is lambda^2*m*n <= 1.
    // 1/sqrt(m*n) rounded to binary64 can lie above that boundary.
    // Only shortcut when the integer count is exactly represented.
    if(entries==0||entries>9007199254740992ULL)return false;
    Sum comparison;
    raw(comparison,lambda,lambda,static_cast<double>(entries));
    raw(comparison,1.,1.,-1.);
    return comparison.finish_scaled().fraction<=0.;
}
template<class Derived> Scaled scaled_norm(const Eigen::MatrixBase<Derived>& x){
    const double s=x.squaredNorm();if(std::isnormal(s)||x.size()==0)return split(std::sqrt(s));
    const double peak=x.cwiseAbs().maxCoeff();if(peak==0.)return {};
    if(!std::isfinite(peak))return split(peak);
    int exponent=0;std::frexp(peak,&exponent);
    double q=0.,correction=0.;
    for(Index j=0;j<x.cols();++j)for(Index i=0;i<x.rows();++i){
        const double z=std::scalbn(x(i,j),-exponent),term=z*z,next=q+term;
        correction+=(q>=term)?(q-next)+term:(term-next)+q;q=next;
    }
    return shift(split(std::sqrt(q+correction)),exponent);
}
template<class Derived> double norm(const Eigen::MatrixBase<Derived>& x){return val(scaled_norm(x));}
double reduction_margin(double entries){
    // Generous IEEE ordinary summation/product/sqrt allowance. If the
    // dimension no longer admits a useful bound, refuse the estimate.
    const double delta=8.*eps*(entries+8.);
    return std::isfinite(delta)&&delta<.25?delta:inf;
}
double norm_up(double observed,double entries){
    const double delta=reduction_margin(entries);
    if(!std::isfinite(observed)||observed<0.||!std::isfinite(delta))return inf;
    return observed==0.?0.:std::nextafter(observed/(1.-delta),inf);
}
struct RelativeNorm {double observed{},upper{};};
RelativeNorm relative_norm(const Matrix& x,double input_norm,Scaled arithmetic_error={}){
    const auto z=scaled_norm(x);
    if(z.fraction==0.&&arithmetic_error.fraction==0.&&input_norm>=0.)return {};
    if(!(input_norm>0.)||!std::isfinite(z.fraction)||!std::isfinite(input_norm))return {inf,inf};
    const auto n=split(input_norm);
    const double delta=reduction_margin(static_cast<double>(x.size()));
    const auto ratio=shift(split(z.fraction/n.fraction),z.exponent-n.exponent);
    const double observed=val(ratio);
    if(!std::isfinite(delta)||!std::isfinite(observed))return {observed,inf};
    // Keep the norm significand and exponent through division. Rounding
    // a subnormal absolute norm before division can hide a nonzero larger
    // relative residual. Combine reduction uncertainty with the original
    // residual subtraction envelope, then use an input norm lower
    // estimate and outward final representation.
    const auto numerator=add_positive(upper(shift(split(z.fraction/(1.-delta)),z.exponent)),arithmetic_error);
    const double denominator=std::nextafter(input_norm*(1.-delta),0.);
    if(!(denominator>0.)||!std::isfinite(numerator.fraction))return {observed,inf};
    const auto d=split(denominator);
    const auto conservative=upper(shift(split(numerator.fraction/d.fraction),numerator.exponent-d.exponent));
    return {observed,std::nextafter(val(conservative),inf)};
}
bool take(std::size_t& total,std::size_t cap,Index rows,Index cols){
    if(rows<0||cols<0||total>cap)return false;
    if(cols!=0&&static_cast<std::size_t>(rows)>(cap-total)/static_cast<std::size_t>(cols))return false;
    total+=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
bool normalized(const Matrix& a,Matrix& b,int& exponent){
    if(!a.allFinite())return false;
    std::frexp(a.cwiseAbs().maxCoeff(),&exponent);b.resize(a.rows(),a.cols());
    for(Index j=0;j<a.cols();++j)for(Index i=0;i<a.rows();++i){
        const double x=a(i,j),v=std::scalbn(x,-exponent);
        if(!std::isfinite(v)||(x!=0.&&v==0.)||
           (v!=0.&&!std::isnormal(v)&&std::scalbn(v,exponent)!=x))return false;
        b(i,j)=v;
    }
    return true;
}
struct Factor {Matrix u,v;Vector s;int exponent{};double residual{},ortho_u{},ortho_v{},norm_data{};};
std::optional<Factor> factor(const Matrix& a,PrincipalComponentPursuitResult& r,
                             const PrincipalComponentPursuitOptions& o,bool verify){
    if(r.svd_factorizations>=o.maximum_svd_factorizations){
        r.status=NumericalStatus::max_iterations;return std::nullopt;
    }
    // A failed attempted decomposition remains a numerical failure even
    // when it consumed the final allowed factorization.
    r.status=NumericalStatus::numerical_failure;
    Matrix b;int exponent=0;if(!normalized(a,b,exponent))return std::nullopt;
    ++r.svd_factorizations;
    Eigen::JacobiSVD<Matrix> svd(b,Eigen::ComputeThinU|Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||
       !svd.matrixU().allFinite()||!svd.matrixV().allFinite())return std::nullopt;
    Factor f{svd.matrixU(),svd.matrixV(),svd.singularValues(),exponent};
    if(verify){
        const Index k=f.s.size();f.norm_data=norm(b);
        f.ortho_u=norm((f.u.transpose()*f.u-Matrix::Identity(k,k)).eval());
        f.ortho_v=norm((f.v.transpose()*f.v-Matrix::Identity(k,k)).eval());
        f.residual=norm((b-f.u*f.s.asDiagonal()*f.v.transpose()).eval());
        if(!std::isfinite(f.residual)||!std::isfinite(f.ortho_u)||!std::isfinite(f.ortho_v)||
           f.ortho_u>o.verification_tolerance||f.ortho_v>o.verification_tolerance||
           (f.norm_data!=0.&&f.residual/f.norm_data>o.verification_tolerance)||
           (f.norm_data==0.&&f.residual!=0.))return std::nullopt;
    }
    return f;
}
double gamma(Index m,Index n){return 32.*eps*(static_cast<double>(m)+static_cast<double>(n)+8.);}
struct Envelope {
    double operator_product{},sigma_sum{},reconstruction{};
};
std::optional<Envelope> verified_envelope(const Factor& f,Index m,Index n){
    const double k=static_cast<double>(f.s.size());
    const double mm=static_cast<double>(m),nn=static_cast<double>(n),cells=mm*nn;
    const double product_margin=gamma(m,n);
    if(!std::isfinite(product_margin)||product_margin>=.25)return std::nullopt;
    const double fu=norm_up(norm(f.u),mm*k),fv=norm_up(norm(f.v),nn*k);
    const double eu=norm_up(f.ortho_u,k*k),ev=norm_up(f.ortho_v,k*k);
    const double gram_u=reduction_margin(mm+2.),gram_v=reduction_margin(nn+2.);
    const double root_k=std::sqrt(k);
    // || |U|^T |U| ||_F <= ||U||_F^2. Add the absolute Gram
    // multiplication/subtraction envelope to the observed defect,
    // including the gradual-underflow contribution per entry.
    const double defect_u=eu+gram_u*(fu*fu+root_k)+tiny*(mm+8.)*(k+1.);
    const double defect_v=ev+gram_v*(fv*fv+root_k)+tiny*(nn+8.)*(k+1.);
    const double op_u=std::nextafter(std::sqrt(1.+defect_u)*(1.+8.*eps),inf);
    const double op_v=std::nextafter(std::sqrt(1.+defect_v)*(1.+8.*eps),inf);
    const double op=std::nextafter(op_u*op_v*(1.+8.*eps),inf);
    const double sum_margin=reduction_margin(k);
    const double s=std::nextafter(f.s.sum()/(1.-sum_margin),inf);
    const double bnorm=norm_up(f.norm_data,cells),residual=norm_up(f.residual,cells);
    // |U| Sigma |V|^T has Frobenius norm bounded by the sum of
    // the singular magnitudes times column norms, not merely by
    // their Euclidean norm. Use this dimension-aware absolute
    // product envelope for rounded reconstruction and subtraction.
    const double arithmetic=product_margin*(bnorm+s*op)+
        tiny*(2.*k+8.)*std::sqrt(cells)*std::max(1.,op_v);
    const double recon=std::nextafter((residual+arithmetic)*(1.+8.*eps),inf);
    if(!std::isfinite(fu)||!std::isfinite(fv)||!std::isfinite(eu)||!std::isfinite(ev)||
       !std::isfinite(gram_u)||!std::isfinite(gram_v)||!std::isfinite(sum_margin)||
       !std::isfinite(op)||!std::isfinite(s)||s<0.||!std::isfinite(recon)||recon<0.)
        return std::nullopt;
    return Envelope{op,s,recon};
}
Scaled nuclear_upper(const Factor& f,Index m,Index n){
    const auto e=verified_envelope(f,m,n);
    if(!e)return split(inf);
    // In exact arithmetic ||U Sigma V^T||_* <= ||U||_2 ||V||_2 sum(s).
    // Nuclear norm of the reconstruction residual <= sqrt(min(m,n))*||residual||_F.
    // The local reconstruction/orthogonality envelope is a computed
    // conservative estimate, not formal interval arithmetic.
    const double bound=std::nextafter((e->sigma_sum*e->operator_product+
        std::sqrt(static_cast<double>(std::min(m,n)))*e->reconstruction)*(1.+8.*eps),inf);
    if(!std::isfinite(bound))return split(inf);
    return upper(shift(split(bound),f.exponent));
}
double spectral_upper(const Factor& f,Index m,Index n){
    const auto e=verified_envelope(f,m,n);
    if(!e)return inf;
    const double bound=std::nextafter((f.s(0)*e->operator_product+
                                       e->reconstruction)*(1.+8.*eps),inf);
    return std::nextafter(std::scalbn(bound,f.exponent),inf);
}
bool original_residual(const Matrix& a,const Matrix& l,const Matrix& s,Matrix& residual,
                       PrincipalComponentPursuitResult& r,Scaled& arithmetic_error){
    residual=a-l-s;
    const double margin=32.*eps;
    double ordinary_scale=0.,exact_scale=0.;
    std::size_t ordinary_count=0,exact_count=0;
    for(Index j=0;j<a.cols();++j)for(Index i=0;i<a.rows();++i){
        const double x=a(i,j),y=l(i,j),z=s(i,j),v=residual(i,j);
        const double scale=std::max({std::abs(x),std::abs(y),std::abs(z)});
        if(std::isnormal(v)&&std::abs(v)>margin*scale){
            ordinary_scale=std::max(ordinary_scale,scale);++ordinary_count;continue;
        }
        if(scale==0.||(v==0.&&((y==0.&&x==z)||(z==0.&&x==y)||(x==0.&&y==-z))))continue;
        Sum sum;raw(sum,x,1.);raw(sum,y,1.,-1.);raw(sum,z,1.,-1.);
        const double exact=sum.finish();
        if(!std::isfinite(exact))return false;
        residual(i,j)=exact;++r.exact_residual_entries;
        // Exact represented binary64 sums which are zero/subnormal
        // require no rounding of a nonzero magnitude. A normal result
        // may have rounded once when materialized.
        if(std::isnormal(exact)){exact_scale=std::max(exact_scale,std::abs(exact));++exact_count;}
    }
    auto count_root=[](std::size_t count){
        return std::nextafter(std::sqrt(std::nextafter(static_cast<double>(count),inf)),inf);
    };
    Scaled ordinary{},exact{};
    if(ordinary_count!=0){
        // Two ordinary subtractions: account for their absolute error
        // relative to original operand scale, not relative to a
        // potentially small cancelled residual. A count/maximum
        // Frobenius envelope needs no extra dense workspace.
        const auto per_entry=add_positive(upper(product(split(8.*eps),split(ordinary_scale))),split(4.*tiny));
        ordinary=upper(product(per_entry,split(count_root(ordinary_count))));
    }
    if(exact_count!=0)
        exact=upper(product(upper(product(split(2.*eps),split(exact_scale))),split(count_root(exact_count))));
    arithmetic_error=add_positive(ordinary,exact);
    return residual.allFinite()&&std::isfinite(arithmetic_error.fraction);
}
struct Bounds {Matrix sparse,dual;int exponent{};double primal{},lower{},gap{},spectral{},maximum{};
               RelativeNorm feasibility;};
std::optional<Bounds> certificate(const Matrix& a,const Matrix& l,const Matrix& multiplier,double multiplier_scale,
                                  double lambda,double anorm,PrincipalComponentPursuitResult& r,
                                  const PrincipalComponentPursuitOptions& o,const Factor* precomputed=nullptr){
    ++r.certificate_checks;
    Bounds b;b.sparse=a-l;
    if(!b.sparse.allFinite())return std::nullopt;
    Matrix residual;Scaled residual_error;
    if(!original_residual(a,l,b.sparse,residual,r,residual_error))return std::nullopt;
    b.feasibility=relative_norm(residual,anorm,residual_error);
    if(!std::isfinite(b.feasibility.observed)||!std::isfinite(b.feasibility.upper))return std::nullopt;
    Scaled nuc{};
    if(!l.isZero(0.)){
        std::optional<Factor> owned;
        if(!precomputed){owned=factor(l,r,o,true);if(!owned)return std::nullopt;precomputed=&(*owned);}
        nuc=nuclear_upper(*precomputed,a.rows(),a.cols());
        if(!std::isfinite(nuc.fraction)||nuc.fraction<=0.)return std::nullopt;
    }
    // Evaluate the L1 cost of the mathematically corrected sparse part
    // A-L, not of its possibly rounded returned representation. The
    // sign comparison is exact on the represented operands.
    Sum weighted_l1;
    // The analytic nuclear-only endpoint passes the very same finite
    // normalized Matrix as both a and l. Its exact A-L is zero; an empty
    // accumulator has exactly the same sum as all cancelling products.
    // Distinct Matrix objects always retain the original signed reduction.
    if(&a!=&l){
        for(Index j=0;j<a.cols();++j)for(Index i=0;i<a.rows();++i){
            const double x=a(i,j),y=l(i,j),sign=x>=y?1.:-1.;
            raw(weighted_l1,x,lambda,sign);raw(weighted_l1,y,lambda,-sign);
        }
    }
    const auto sparse_objective=weighted_l1.finish_scaled();
    if(!std::isfinite(sparse_objective.fraction)||sparse_objective.fraction<0.)return std::nullopt;
    const auto primal=add_positive(nuc,upper(sparse_objective));
    if(!std::isfinite(primal.fraction)||primal.fraction<0.)return std::nullopt;
    b.dual=Matrix::Zero(a.rows(),a.cols());Scaled objective_dual{};
    const double peak=multiplier.cwiseAbs().maxCoeff();
    if(peak>0.){
        // A dual candidate can be any direction. Normalize the multiplier
        // before SVD so huge multiplier units do not overflow the solve.
        Matrix d(multiplier.rows(),multiplier.cols());
        if(std::isnormal(peak))d=multiplier/peak;
        else for(Index j=0;j<d.cols();++j)for(Index i=0;i<d.rows();++i)d(i,j)=multiplier(i,j)/peak;
        if(!d.allFinite())return std::nullopt;
        const auto f=factor(d,r,o,true);if(!f)return std::nullopt;
        const double margin=gamma(a.rows(),a.cols());
        const double dn=norm_up(norm(d),static_cast<double>(d.size())),spec=spectral_upper(*f,a.rows(),a.cols());
        if(!(spec>0.)||!std::isfinite(spec)||!std::isfinite(dn)||margin>=.25)return std::nullopt;
        const double guarded=std::nextafter(spec+margin*dn,inf);
        const double spectral_cap=std::nextafter((1.-margin)/guarded,0.);
        const auto requested=product(split(peak),split(multiplier_scale));
        const double alpha=std::min({lambda,spectral_cap,val(requested)});
        if(!std::isfinite(alpha)||alpha<0.)return std::nullopt;
        b.dual=alpha*d;
        b.maximum=b.dual.cwiseAbs().maxCoeff();
        b.spectral=std::nextafter(alpha*guarded+tiny*(std::sqrt(static_cast<double>(d.size()))+8.),inf);
        if(b.maximum>lambda||b.spectral>1.||!b.dual.allFinite())return std::nullopt;
        Sum dot;
        for(Index j=0;j<a.cols();++j)for(Index i=0;i<a.rows();++i)raw(dot,a(i,j),b.dual(i,j));
        objective_dual=lower(dot.finish_scaled());
        if(objective_dual.fraction<0.){objective_dual={};b.dual.setZero();b.spectral=b.maximum=0.;}
    }
    b.exponent=primal.fraction!=0.?primal.exponent:0;
    b.primal=val(shift(primal,-b.exponent));b.lower=val(shift(objective_dual,-b.exponent));
    if(!std::isfinite(b.primal)||!std::isfinite(b.lower)||b.primal<0.||b.lower<0.||b.lower>b.primal)return std::nullopt;
    b.gap=b.primal==0.?0.:(b.primal-b.lower)/b.primal;
    return b;
}
void publish(const Matrix& l,Bounds&& b,RelativeNorm raw_feasibility,Index rank,PrincipalComponentPursuitResult& r){
    r.low_rank=l;r.sparse=std::move(b.sparse);r.dual=std::move(b.dual);
    r.objective_exponent=b.exponent;r.scaled_primal_upper=b.primal;r.scaled_dual_lower=b.lower;r.relative_gap=b.gap;
    r.relative_feasibility=b.feasibility.observed;r.relative_feasibility_upper=b.feasibility.upper;
    r.raw_relative_feasibility=raw_feasibility.observed;r.raw_relative_feasibility_upper=raw_feasibility.upper;
    r.dual_spectral_upper=b.spectral;r.dual_maximum_absolute=b.maximum;
    r.proximal_rank=rank;r.certificate_iteration=r.iterations;r.verified_certificate=true;
}
} // namespace

PrincipalComponentPursuitResult principal_component_pursuit(const Matrix& matrix,const PrincipalComponentPursuitOptions& o){
    const Index m=matrix.rows(),n=matrix.cols(),k=std::min(m,n);
    const double lambda=o.sparse_weight.value_or(1./std::sqrt(static_cast<double>(std::max(m,n))));
    if(m<=0||n<=0||!matrix.allFinite()||!std::isfinite(lambda)||lambda<=0.||
       !std::isfinite(o.penalty)||o.penalty<=0.||o.certificate_interval==0||
       !(o.relative_feasibility_tolerance>0.&&o.relative_feasibility_tolerance<1.)||
       !(o.relative_gap_tolerance>0.&&o.relative_gap_tolerance<1.)||
       !(o.verification_tolerance>0.&&o.verification_tolerance<1.))
        throw std::invalid_argument("Invalid principal component pursuit input or options");
    PrincipalComponentPursuitResult r;r.sparse_weight=lambda;
    std::size_t entries=0;const auto cap=o.maximum_workspace_entries;
    for(int i=0;i<17;++i)if(!take(entries,cap,m,n))
        throw std::length_error("PCP tracked dense workspace exceeded");
    for(int i=0;i<4;++i)if(!take(entries,cap,k,k)||!take(entries,cap,m,k)||!take(entries,cap,n,k))
        throw std::length_error("PCP tracked SVD workspace exceeded");
    r.tracked_workspace_entries=entries;
    auto stop=[&](NumericalStatus status,const char* why){r.status=status;r.message=why;return std::move(r);};
    auto unavailable=[&](const char* why){
        return stop(r.status==NumericalStatus::max_iterations?NumericalStatus::max_iterations:NumericalStatus::numerical_failure,why);
    };
    Matrix a;if(!normalized(matrix,a,r.data_exponent))
        return stop(NumericalStatus::numerical_failure,"Exact common input normalization failed");
    const double anorm=norm(a);Matrix l=Matrix::Zero(m,n),s=l,u=l;Index rank=0;
    auto initial=certificate(a,l,u,1.,lambda,anorm,r,o);
    if(!initial)return stop(NumericalStatus::numerical_failure,"Initial feasible certificate unresolved");
    const double initial_raw=anorm==0.?0.:1.;
    publish(l,std::move(*initial),{initial_raw,initial_raw},0,r);
    if(anorm==0.)return stop(NumericalStatus::success,"Exact zero decomposition");
    auto accepted=[&](){return r.relative_gap<=o.relative_gap_tolerance&&
        r.relative_feasibility_upper<=o.relative_feasibility_tolerance&&
        r.raw_relative_feasibility_upper<=o.relative_feasibility_tolerance;};
    // Analytic extreme penalty regimes, independent of an iterative path.
    // ||S||_* <= ||S||_1 implies L=M is optimal for lambda>=1.
    // ||L||_1 <= sqrt(m n)||L||_* implies S=M is optimal when
    // lambda<=1/sqrt(m n). The same numerical certificate is required.
    if(lambda>=1.){
        auto f=factor(a,r,o,true);if(!f)return unavailable("Low-rank endpoint SVD unavailable");
        const Matrix polar=f->u*f->v.transpose();
        auto b=certificate(a,a,polar,1.,lambda,anorm,r,o,&(*f));
        if(!b)return unavailable("Low-rank endpoint certificate unavailable");
        publish(a,std::move(*b),{},(f->s.array()>0.).count(),r);
        return accepted()?stop(NumericalStatus::success,"Verified nuclear-only endpoint"):
                          stop(NumericalStatus::tolerance_not_met,"Nuclear-only endpoint numerical gap exceeds tolerance");
    }
    const std::size_t input_entries=static_cast<std::size_t>(m)*static_cast<std::size_t>(n);
    if(sparse_endpoint_exact(lambda,input_entries)){
        const Matrix signs=a.unaryExpr([](double x){return x==0.?0.:std::copysign(1.,x);});
        auto b=certificate(a,l,signs,lambda,lambda,anorm,r,o);
        if(!b)return unavailable("Sparse endpoint certificate unavailable");
        publish(l,std::move(*b),{},0,r);
        return accepted()?stop(NumericalStatus::success,"Verified sparse-only endpoint"):
                          stop(NumericalStatus::tolerance_not_met,"Sparse-only endpoint numerical gap exceeds tolerance");
    }
    const double threshold_l=1./o.penalty,threshold_s=lambda/o.penalty;
    if(!std::isfinite(threshold_l)||threshold_l==0.||!std::isfinite(threshold_s)||threshold_s==0.)
        return stop(NumericalStatus::numerical_failure,"ADMM thresholds outside represented range");
    for(std::size_t it=0;it<o.maximum_iterations;++it){
        const Matrix target=a-s+u;
        auto f=factor(target,r,o,false);
        if(!f)return unavailable("Proximal SVD unavailable; last feasible certificate retained");
        Vector shrink(f->s.size());rank=0;
        for(Index j=0;j<f->s.size();++j){
            const double x=std::scalbn(f->s(j),f->exponent);
            if(!std::isfinite(x)||(f->s(j)!=0.&&x==0.))
                return stop(NumericalStatus::numerical_failure,"Proximal singular magnitude outside represented range");
            shrink(j)=std::max(0.,x-threshold_l);if(shrink(j)>0.)++rank;
        }
        l.noalias()=f->u*shrink.asDiagonal()*f->v.transpose();
        const Matrix starget=a-l+u;
        s=starget.unaryExpr([&](double x){return std::copysign(std::max(0.,std::abs(x)-threshold_s),x);});
        Matrix residual;Scaled residual_error;
        if(!l.allFinite()||!s.allFinite()||!starget.allFinite()||!original_residual(a,l,s,residual,r,residual_error))
            return stop(NumericalStatus::numerical_failure,"ADMM represented residual unresolved");
        u+=residual;++r.iterations;
        if(!u.allFinite())return stop(NumericalStatus::numerical_failure,"ADMM multiplier outside represented range");
        const auto feasibility=relative_norm(residual,anorm,residual_error);
        if(!std::isfinite(feasibility.observed)||!std::isfinite(feasibility.upper))
            return stop(NumericalStatus::numerical_failure,"ADMM relative residual range unresolved");
        if(r.iterations%o.certificate_interval!=0&&r.iterations!=o.maximum_iterations)continue;
        auto b=certificate(a,l,u,o.penalty,lambda,anorm,r,o);
        if(!b)return unavailable("Candidate certificate unavailable; last feasible certificate retained");
        publish(l,std::move(*b),feasibility,rank,r);
        if(accepted())return stop(NumericalStatus::success,"Verified original convex primal and dual numerical gap");
    }
    return stop(NumericalStatus::max_iterations,"ADMM work budget exhausted; last feasible certificate retained");
}
} // namespace control_library

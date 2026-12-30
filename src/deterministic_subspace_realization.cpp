#include <control_library/deterministic_subspace_realization.hpp>
#include "quadratic_cost_accumulator.hpp"
#include "subspace_affine_replay.hpp"
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double tiny=std::numeric_limits<double>::denorm_min();
std::size_t mul(std::size_t a,std::size_t b){
    if(b!=0&&a>std::numeric_limits<std::size_t>::max()/b)throw std::length_error("Subspace dimension/entry product overflow");
    return a*b;
}
std::size_t add(std::size_t a,std::size_t b){
    if(a>std::numeric_limits<std::size_t>::max()-b)throw std::length_error("Subspace dimension/entry sum overflow");
    return a+b;
}
Index indexed(std::size_t n){
    if(n>static_cast<std::size_t>(std::numeric_limits<Index>::max()))throw std::length_error("Subspace dimension exceeds Eigen index range");
    return static_cast<Index>(n);
}
struct Dimensions{Index m,p,N,n,h,J,q,r,d,l,rows;std::size_t workspace;};
Dimensions dimensions(Index m,Index p,Index N,Index n,Index h,std::size_t cap){
    const auto M=static_cast<std::size_t>(m),P=static_cast<std::size_t>(p),S=static_cast<std::size_t>(N);
    const auto K=static_cast<std::size_t>(n),H=static_cast<std::size_t>(h),J=S-H+1;
    const auto q=mul(H,M),r=mul(H,P),l=add(K,add(mul(K,M),mul(P,M))),rows=mul(S,P);
    if(J<add(q,K)||r<K||mul(H-1,P)<K||rows<l)
        throw std::invalid_argument("Subspace sample/horizon/order dimensions cannot resolve all requested directions");
    const auto d=J-q;std::size_t total=0;
    auto take=[&](std::size_t a,std::size_t b,std::size_t copies=1){
        const auto entries=mul(a,b);(void)indexed(entries);total=add(total,mul(entries,copies));
        if(total>cap)throw std::length_error("Subspace tracked workspace exceeds entry cap");
    };
    // Conservative named buffers and decomposition copies; not allocator/RSS.
    take(add(M,P),S);take(J,q,3);take(J,r,3);take(d,r,3);take(r,r,4);take(r,K,2);
    take(r-P,K,4);take(K,K,4);take(rows,l,3);take(rows,1,3);take(l,l,3);
    take(K,l,3);take(P,l,2);take(K,K,2);take(K,M,2);take(P,K,2);take(P,M,2);take(K,1,2);
    take(add(add(add(q,r),l),add(add(M,P),K)),1,8);
    // At most one map/output replay per represented entry, and two full
    // original-record recurrences. Bound all actual replay counters as well.
    (void)add(mul(mul(S,add(K,P)),l),mul(mul(2,S),add(K,P)));
    return {m,p,N,n,h,indexed(J),indexed(q),indexed(r),indexed(d),indexed(l),indexed(rows),total};
}
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
void raw(Sum& sum,double a,double b=1.,double s=1.){if(a!=0.&&b!=0.&&s!=0.)sum.add(Sum::split(a),Sum::split(b),s,false);}
bool shift_exact(double x,int exponent,double& y){
    y=std::scalbn(x,exponent);
    return std::isfinite(y)&&(x==0.||y!=0.)&&std::scalbn(y,-exponent)==x;
}
bool normalized_channels(const Matrix& data,Matrix& normalized,Eigen::VectorXi& exponents){
    normalized.resize(data.rows(),data.cols());exponents.resize(data.rows());
    for(Index i=0;i<data.rows();++i){int e=0;std::frexp(data.row(i).cwiseAbs().maxCoeff(),&e);exponents(i)=e;
        for(Index k=0;k<data.cols();++k)if(!shift_exact(data(i,k),-e,normalized(i,k)))return false;}
    return true;
}
template<class Derived> Scaled scaled_norm(const Eigen::MatrixBase<Derived>& x){
    if(x.size()==0)return {};
    const double peak=x.cwiseAbs().maxCoeff();if(peak==0.)return {};
    if(!std::isfinite(peak))return split(peak);
    const double squared=x.squaredNorm();if(std::isnormal(squared))return split(std::sqrt(squared));
    int e=0;std::frexp(peak,&e);double sum=0.,correction=0.;
    for(Index j=0;j<x.cols();++j)for(Index i=0;i<x.rows();++i){const double v=std::scalbn(x(i,j),-e),term=v*v,next=sum+term;
        correction+=(sum>=term)?(sum-next)+term:(term-next)+sum;sum=next;}
    auto q=split(std::sqrt(sum+correction));q.exponent+=e;return q;
}
double norm_value(Scaled v){return std::scalbn(v.fraction,v.exponent);}
double ratio(Scaled a,Scaled b){
    if(a.fraction==0.)return 0.;
    if(!(b.fraction>0.)||!std::isfinite(a.fraction)||!std::isfinite(b.fraction))return inf;
    return std::scalbn(a.fraction/b.fraction,a.exponent-b.exponent);
}
// Deliberately conservative numerical ratio check, not an interval proof.
bool meets(double value,double tolerance){return std::isfinite(value)&&value>=0.&&
    (value==0.||(std::nextafter(value,inf)<=tolerance));}
double cutoff(Index rows,Index cols,double user){
    return std::max(user,8.*eps*static_cast<double>(std::max(rows,cols)));
}
bool strict_product(double x,double tolerance,double maximum){
    if(!(x>0.)||!(maximum>0.))return false;
    const double rounded=tolerance*maximum;
    if(x!=rounded)return x>rounded;
    Sum s;raw(s,x);raw(s,tolerance,maximum,-1.);return s.finish_scaled().fraction>0.;
}
Index resolved_rank(const Vector& values,double tolerance,double absolute_floor=0.){
    if(values.size()==0||!values.allFinite()||!(tolerance<1.))return 0;
    const double largest=values.maxCoeff();Index rank=0;
    for(Index i=0;i<values.size();++i)if(values(i)>absolute_floor&&strict_product(values(i),tolerance,largest))++rank;
    return rank;
}
Matrix hankel_transposed(const Matrix& record,Index h,Index J){
    Matrix H(J,h*record.rows());
    for(Index lag=0;lag<h;++lag)H.middleCols(lag*record.rows(),record.rows())=record.middleCols(lag,J).transpose();
    return H;
}
bool admit(DeterministicSubspaceResult& r,const DeterministicSubspaceOptions& o,bool qr){
    if(r.qr_factorizations+r.svd_factorizations>=o.maximum_factorizations){r.status=NumericalStatus::max_iterations;return false;}
    if(qr)++r.qr_factorizations;else ++r.svd_factorizations;return true;
}
double peak_product(double a,double b){
    if(a==0.||b==0.)return 0.;
    const auto x=split(a),y=split(b);
    return std::scalbn(x.fraction*y.fraction,x.exponent+y.exponent);
}
template<class Visit> bool replay_value(const Visit& visit,double& out,DeterministicSubspaceResult& result){
    bool nonzero=false;
    if(!detail::subspace_replay::reduce(visit,out,nonzero))return false;
    // These are computed affine intermediates, not original represented
    // data or reversible coefficient conversions. A stable recurrence
    // naturally decays below minsub. Keep the once-rounded value, count
    // such events explicitly, and still require all rank/residual checks.
    if(nonzero&&out==0.)++result.rounded_affine_to_zero;
    return std::isfinite(out);
}
// Matrix-times-state-coefficient-map plus sparse input parameter injection.
// Ordinary cells retain efficient Eigen arithmetic. Near cancellation or
// nonfinite/subnormal intermediates are checked using represented raw terms.
template<class Injection> bool product_injected(const Matrix& H,const Matrix& F,Injection injection,
                                                Matrix& out,DeterministicSubspaceResult& result){
    out.noalias()=H*F;
    Vector hp=H.cwiseAbs().rowwise().maxCoeff();Vector fp=F.cwiseAbs().colwise().maxCoeff().transpose();
    const double terms=static_cast<double>(H.cols())+1.,guard=64.*eps*terms*terms;
    for(Index j=0;j<out.cols();++j)for(Index i=0;i<out.rows();++i){
        const double inject=injection(i,j);
        if(hp(i)==0.||fp(j)==0.){out(i,j)=inject;continue;}
        out(i,j)+=inject;
        const double bound=std::max(std::abs(inject),peak_product(hp(i),fp(j)));
        if(std::isnormal(out(i,j))&&std::abs(out(i,j))>guard*bound+16.*terms*tiny)continue;
        ++result.exact_affine_replays;
        const auto visit=[&](auto emit){
            if(!emit(inject,1.))return false;
            for(Index k=0;k<H.cols();++k)if(!emit(H(i,k),F(k,j)))return false;
            return true;
        };
        if(!replay_value(visit,out(i,j),result))return false;
    }
    return out.allFinite();
}
bool affine(const Matrix& A,const Vector& x,const Matrix& B,const Vector& u,Vector& v,DeterministicSubspaceResult& r){
    v.noalias()=A*x;v.noalias()+=B*u;
    const double xp=x.size()?x.cwiseAbs().maxCoeff():0.,up=u.size()?u.cwiseAbs().maxCoeff():0.;
    const double terms=static_cast<double>(x.size())+static_cast<double>(u.size())+1.,guard=64.*eps*terms*terms;
    for(Index i=0;i<v.size();++i){const double ap=xp==0.?0.:A.row(i).cwiseAbs().maxCoeff(),bp=up==0.?0.:B.row(i).cwiseAbs().maxCoeff();
        if(ap==0.&&bp==0.){v(i)=0.;continue;}
        const double bound=std::max(peak_product(ap,xp),peak_product(bp,up));
        if(std::isnormal(v(i))&&std::abs(v(i))>guard*bound+16.*terms*tiny)continue;
        ++r.exact_affine_replays;
        const auto visit=[&](auto emit){
            for(Index j=0;j<x.size();++j)if(!emit(A(i,j),x(j)))return false;
            for(Index j=0;j<u.size();++j)if(!emit(B(i,j),u(j)))return false;
            return true;
        };
        if(!replay_value(visit,v(i),r))return false;
    }
    return v.allFinite();
}
bool recurrence(const DiscreteStateSpace& model,const Vector& initial,const Matrix& U,const Matrix& normalized_Y,
                const Eigen::VectorXi* output_exponents,double& defect,DeterministicSubspaceResult& r){
    Vector x=initial,v,next;Matrix errors(normalized_Y.rows(),normalized_Y.cols());
    for(Index k=0;k<normalized_Y.cols();++k){const Vector u=U.rows()?Vector(U.col(k)):Vector(0);
        if(!affine(model.C,x,model.D,u,v,r))return false;
        for(Index i=0;i<v.size();++i){double value=v(i);
            if(output_exponents&&!shift_exact(value,-(*output_exponents)(i),value))return false;
            errors(i,k)=value-normalized_Y(i,k);}
        if(k+1<normalized_Y.cols()){
            if(!affine(model.A,x,model.B,u,next,r))return false;
            x.swap(next);
        }
    }
    if(!errors.allFinite())return false;
    defect=ratio(scaled_norm(errors),scaled_norm(normalized_Y));return std::isfinite(defect);
}
bool physical_map(const DiscreteStateSpace& normalized,const Eigen::VectorXi& ue,const Eigen::VectorXi& ye,
                  DiscreteStateSpace& out){
    out=normalized;
    for(Index j=0;j<out.B.cols();++j)for(Index i=0;i<out.B.rows();++i)
        if(!shift_exact(normalized.B(i,j),-ue(j),out.B(i,j)))return false;
    for(Index i=0;i<out.C.rows();++i){
        for(Index j=0;j<out.C.cols();++j){
            if(!shift_exact(normalized.C(i,j),ye(i),out.C(i,j)))return false;
        }
        for(Index j=0;j<out.D.cols();++j){
            if(!shift_exact(normalized.D(i,j),ye(i)-ue(j),out.D(i,j)))return false;
        }
    }
    return true;
}
} // namespace

DeterministicSubspaceResult deterministic_subspace_realization(const Matrix& inputs,const Matrix& outputs,double dt,
                                                                 const DeterministicSubspaceOptions& o){
    const auto valid_tolerance=[](double t){return t>0.&&t<1.&&std::isfinite(t);};
    if(outputs.rows()<=0||outputs.cols()<=0||(inputs.cols()!=outputs.cols()&&!(inputs.rows()==0&&inputs.cols()==0))||
       !inputs.allFinite()||!outputs.allFinite()||!(dt>0.)||!std::isfinite(dt)||o.order<=0||o.block_rows<2||o.block_rows>outputs.cols()||
       !valid_tolerance(o.relative_rank_tolerance)||!valid_tolerance(o.relative_projected_tail_tolerance)||
       !valid_tolerance(o.relative_shift_tolerance)||!valid_tolerance(o.relative_fit_tolerance)||
       !valid_tolerance(o.stationarity_tolerance)||!valid_tolerance(o.orthogonality_tolerance))
        throw std::invalid_argument("Invalid deterministic subspace dimensions, finite data, or options");
    const auto d=dimensions(inputs.rows(),outputs.rows(),outputs.cols(),o.order,o.block_rows,o.maximum_workspace_entries);
    DeterministicSubspaceResult result;result.tracked_workspace_entries=d.workspace;
    auto stop=[&](NumericalStatus s,const char* why){result.status=s;result.message=why;return std::move(result);};
    auto budget=[&](){return stop(NumericalStatus::max_iterations,"Subspace factorization budget exhausted");};
    Matrix U,Y;
    if(!normalized_channels(inputs,U,result.input_exponents)||!normalized_channels(outputs,Y,result.output_exponents))
        return stop(NumericalStatus::numerical_failure,"Exact channel normalization would lose represented data");
    Matrix O;
    {
        Matrix rot=hankel_transposed(Y,d.h,d.J);
        const double original_norm=norm_value(scaled_norm(rot));
        if(!(original_norm>0.)||!std::isfinite(original_norm))
            return stop(NumericalStatus::numerical_failure,"Normalized output Hankel has no resolved nonzero data");
        if(d.q>0){
            const Matrix uf=hankel_transposed(U,d.h,d.J);
            if(!admit(result,o,true))return budget();
            Eigen::ColPivHouseholderQR<Matrix> qr(uf);
            const Vector pivots=qr.matrixR().diagonal().cwiseAbs();
            result.input_rank=resolved_rank(pivots,cutoff(d.J,d.q,o.relative_rank_tolerance));
            if(result.input_rank!=d.q)return stop(NumericalStatus::numerical_failure,"Future input row rank unresolved");
            const Matrix transformed=qr.householderQ().adjoint()*uf;
            result.relative_input_null_error=ratio(scaled_norm(transformed.bottomRows(d.d)),scaled_norm(uf));
            if(!meets(result.relative_input_null_error,o.orthogonality_tolerance))
                return stop(NumericalStatus::numerical_failure,"Input QR trailing-coordinate check failed");
            rot=(qr.householderQ().adjoint()*rot).eval();
        }else result.relative_input_null_error=0.;
        const Matrix z=rot.bottomRows(d.d);
        if(!z.allFinite())return stop(NumericalStatus::numerical_failure,"Projected output data nonfinite");
        // An exact row-space cancellation can leave only projection roundoff.
        // A purely relative cutoff against this tiny projected spectrum would
        // manufacture state directions. Include an original-Hankel floor.
        result.projected_absolute_rank_floor=64.*eps*(static_cast<double>(d.J)+static_cast<double>(d.q)+static_cast<double>(d.r)+8.)*original_norm;
        if(!admit(result,o,false))return budget();
        Eigen::JacobiSVD<Matrix> svd(z,Eigen::ComputeThinV);
        if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||!svd.matrixV().allFinite())
            return stop(NumericalStatus::numerical_failure,"Projected output SVD unresolved");
        result.projected_singular_values=svd.singularValues();
        const double tolerance=cutoff(d.d,d.r,o.relative_rank_tolerance);
        result.projected_rank=resolved_rank(result.projected_singular_values,tolerance,result.projected_absolute_rank_floor);
        if(result.projected_rank<d.n||(!o.allow_approximate_order&&result.projected_rank!=d.n))
            return stop(NumericalStatus::numerical_failure,"Projected output rank does not resolve requested deterministic order");
        if(d.n<result.projected_singular_values.size()){
            const double gap=result.projected_singular_values(d.n-1)-result.projected_singular_values(d.n);
            if(!(gap>result.projected_absolute_rank_floor))
                return stop(NumericalStatus::numerical_failure,"Requested projected subspace boundary unresolved");
        }
        O=svd.matrixV().leftCols(d.n);
        result.basis_orthogonality_error=norm_value(scaled_norm((O.transpose()*O-Matrix::Identity(d.n,d.n)).eval()));
        const Matrix error=z-(z*O)*O.transpose();
        result.relative_projected_tail=ratio(scaled_norm(error),scaled_norm(z));
        if(!meets(result.basis_orthogonality_error,o.orthogonality_tolerance)||
           !meets(result.relative_projected_tail,o.relative_projected_tail_tolerance))
            return stop(NumericalStatus::tolerance_not_met,"Projected subspace does not meet actual orthogonality/tail checks");
    }
    DiscreteStateSpace internal;internal.sample_time=dt;internal.C=O.topRows(d.p);
    {
        const Matrix top=O.topRows(d.r-d.p),bottom=O.bottomRows(d.r-d.p);
        if(!admit(result,o,false))return budget();
        Eigen::JacobiSVD<Matrix> factor(top,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(factor.info()!=Eigen::Success||!factor.singularValues().allFinite())
            return stop(NumericalStatus::numerical_failure,"Observability shift factorization unresolved");
        result.shift_rank=resolved_rank(factor.singularValues(),cutoff(top.rows(),top.cols(),o.relative_rank_tolerance));
        if(result.shift_rank!=d.n)return stop(NumericalStatus::numerical_failure,"Observability shift lacks resolved full rank");
        Matrix rhs=factor.matrixU().transpose()*bottom;
        rhs.array().colwise()/=factor.singularValues().array();
        internal.A=factor.matrixV()*rhs;
        if(!internal.A.allFinite())return stop(NumericalStatus::numerical_failure,"State transition not representable");
        result.relative_shift_error=ratio(scaled_norm((top*internal.A-bottom).eval()),scaled_norm(O));
        if(!meets(result.relative_shift_error,o.relative_shift_tolerance))
            return stop(NumericalStatus::tolerance_not_met,"Observability shift residual exceeds tolerance");
    }
    Vector initial;
    {
        Matrix G(d.rows,d.l),map=Matrix::Zero(d.n,d.l),next,block;Vector response(d.rows);
        map.leftCols(d.n).setIdentity();
        const Index dstart=d.n+d.n*d.m;
        for(Index k=0;k<d.N;++k){const Vector u=d.m?Vector(U.col(k)):Vector(0);
            auto inject_D=[&](Index i,Index j){const Index start=dstart+i*d.m;return j>=start&&j<start+d.m?u(j-start):0.;};
            if(!product_injected(internal.C,map,inject_D,block,result))
                return stop(NumericalStatus::numerical_failure,"Output parameter design recurrence unresolved");
            G.middleRows(k*d.p,d.p)=block;response.segment(k*d.p,d.p)=Y.col(k);
            if(k+1<d.N){auto inject_B=[&](Index i,Index j){const Index start=d.n+i*d.m;return j>=start&&j<start+d.m?u(j-start):0.;};
                if(!product_injected(internal.A,map,inject_B,next,result))
                    return stop(NumericalStatus::numerical_failure,"State parameter design recurrence unresolved");
                map.swap(next);
            }
        }
        Eigen::VectorXi units(d.l);
        for(Index j=0;j<d.l;++j){int e=0;std::frexp(G.col(j).cwiseAbs().maxCoeff(),&e);units(j)=e;
            for(Index i=0;i<G.rows();++i){
                double v;
                if(!shift_exact(G(i,j),-e,v))
                    return stop(NumericalStatus::numerical_failure,"Exact parameter design column equilibration unresolved");
                G(i,j)=v;
            }
        }
        if(!admit(result,o,false))return budget();
        Eigen::JacobiSVD<Matrix> fit(G,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(fit.info()!=Eigen::Success||!fit.singularValues().allFinite())return stop(NumericalStatus::numerical_failure,"Parameter SVD unresolved");
        result.parameter_rank=resolved_rank(fit.singularValues(),cutoff(G.rows(),G.cols(),o.relative_rank_tolerance));
        if(result.parameter_rank!=d.l)return stop(NumericalStatus::numerical_failure,"Parameter fit does not resolve all directions");
        Vector transformed=fit.matrixU().transpose()*response;
        transformed.array()/=fit.singularValues().array();
        const Vector theta_equilibrated=fit.matrixV()*transformed;
        if(!theta_equilibrated.allFinite())return stop(NumericalStatus::numerical_failure,"Equilibrated parameter estimate nonfinite");
        const Vector prediction=G*theta_equilibrated,residual=prediction-response;
        if(!prediction.allFinite()||!residual.allFinite())return stop(NumericalStatus::numerical_failure,"Parameter design residual nonfinite");
        result.relative_parameter_fit_error=ratio(scaled_norm(residual),scaled_norm(response));
        const Vector gradient=G.transpose()*residual;
        const double response_scale=norm_value(scaled_norm(response))+norm_value(scaled_norm(prediction));
        result.parameter_stationarity=0.;
        if(!gradient.allFinite()||!(response_scale>0.)||!std::isfinite(response_scale))
            return stop(NumericalStatus::numerical_failure,"Parameter stationarity range unresolved");
        for(Index j=0;j<d.l;++j){const double den=norm_value(scaled_norm(G.col(j)))*response_scale;
            const double score=den>0.&&std::isfinite(den)?std::abs(gradient(j))/den:inf;
            result.parameter_stationarity=std::max(result.parameter_stationarity,score);}
        if(!meets(result.relative_parameter_fit_error,o.relative_fit_tolerance)||!meets(result.parameter_stationarity,o.stationarity_tolerance))
            return stop(NumericalStatus::tolerance_not_met,"Parameter fit residual/stationarity exceeds tolerance");
        Vector theta(d.l);
        for(Index j=0;j<d.l;++j)if(!shift_exact(theta_equilibrated(j),-units(j),theta(j)))
            return stop(NumericalStatus::numerical_failure,"Original normalized parameter coefficient conversion unresolved");
        initial=theta.head(d.n);internal.B.resize(d.n,d.m);internal.D.resize(d.p,d.m);
        for(Index i=0;i<d.n;++i)for(Index j=0;j<d.m;++j)internal.B(i,j)=theta(d.n+i*d.m+j);
        for(Index i=0;i<d.p;++i)for(Index j=0;j<d.m;++j)internal.D(i,j)=theta(dstart+i*d.m+j);
    }
    if(!recurrence(internal,initial,U,Y,nullptr,result.relative_normalized_recurrence_error,result))
        return stop(NumericalStatus::numerical_failure,"Original normalized recurrence unresolved");
    DiscreteStateSpace model;
    if(!physical_map(internal,result.input_exponents,result.output_exponents,model))
        return stop(NumericalStatus::numerical_failure,"Physical input/output coefficient conversion unresolved");
    if(!recurrence(model,initial,inputs,Y,&result.output_exponents,result.relative_physical_recurrence_error,result))
        return stop(NumericalStatus::numerical_failure,"Original physical recurrence unresolved");
    if(!meets(result.relative_normalized_recurrence_error,o.relative_fit_tolerance)||
       !meets(result.relative_physical_recurrence_error,o.relative_fit_tolerance))
        return stop(NumericalStatus::tolerance_not_met,"Verified original-record recurrence exceeds tolerance");
    result.model=std::move(model);result.initial_state=std::move(initial);result.verified_model=true;
    return stop(NumericalStatus::success,"Resolved deterministic finite-record realization");
}
} // namespace control_library

#include <control_library/leave_group_out_least_squares.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
using ScaledVector=std::vector<Scaled>;
constexpr double inf=std::numeric_limits<double>::infinity(),eps=std::numeric_limits<double>::epsilon();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
Scaled divided(Scaled a,Scaled b){if(a.fraction==0.)return {};auto c=split(a.fraction/b.fraction);c.exponent+=a.exponent-b.exponent;return c;}
Scaled shifted(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
GroupCrossValidationValue output(Scaled a){return {value(a),a.fraction,a.exponent};}
void require_entries(Index n,Index p,std::size_t cap){if(n<0||p<0||(p!=0&&static_cast<std::size_t>(n)>cap/static_cast<std::size_t>(p)))throw std::length_error("Grouped CV workspace exceeds entry budget");}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits,high=limit-std::numeric_limits<std::size_t>::digits-16;
bool add_scaled(Sum& sum,Scaled a,Scaled b,double sign=1.){
    if(a.fraction==0.||b.fraction==0.)return true;
    const int e=a.exponent+b.exponent;if(e<low||e>high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    sum.add(fa,fb,sign,false);return true;
}
void raw(Sum& sum,double a,double b,double sign=1.){if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);}
ScaledVector scaled_vector(const Vector& v){ScaledVector x(static_cast<std::size_t>(v.size()));for(Index i=0;i<v.size();++i)x[static_cast<std::size_t>(i)]=split(v(i));return x;}
Vector materialize(const ScaledVector& x){Vector v(static_cast<Index>(x.size()));for(Index i=0;i<v.size();++i)v(i)=value(x[static_cast<std::size_t>(i)]);return v;}

template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x){
    return ((x.array()==0.)||((x.array().abs()>=0x1p-450)&&(x.array().abs()<=0x1p450))).all();
}

template<class Derived> std::optional<ScaledVector> exact_matvec(const Eigen::MatrixBase<Derived>& M,const ScaledVector& x){
    ScaledVector y(static_cast<std::size_t>(M.rows()));
    for(Index i=0;i<M.rows();++i){Sum sum;for(Index j=0;j<M.cols();++j)if(!add_scaled(sum,split(M(i,j)),x[static_cast<std::size_t>(j)]))return std::nullopt;
        y[static_cast<std::size_t>(i)]=sum.finish_scaled();}
    return y;
}

struct Factor {
    Matrix A,abs_A,U,V,R;
    Vector spectrum;
    std::vector<int> exponents;
    Index rank{};
    bool rank_available{},qr{},ordinary_design{};
    double reciprocal_bound{};
    bool prepare(const Matrix& X,const LeaveGroupOutOptions& o){
        const Index n=X.rows(),p=X.cols();A.resize(n,p);exponents.resize(static_cast<std::size_t>(p));
        for(Index j=0;j<p;++j){const double a=X.col(j).cwiseAbs().maxCoeff();const int e=a==0.?0:std::ilogb(a);exponents[static_cast<std::size_t>(j)]=e;
            for(Index i=0;i<n;++i){A(i,j)=std::scalbn(X(i,j),-e);if(!std::isfinite(A(i,j))||std::scalbn(A(i,j),e)!=X(i,j))return false;}}
        abs_A=A.cwiseAbs();ordinary_design=ordinary_range(A);
        const double cutoff=std::max(o.relative_rank_tolerance,eps*static_cast<double>(std::max(n,p)));
        if(n>=p&&cutoff<=1e-12){
            Eigen::ColPivHouseholderQR<Matrix> f(A);const Vector d=f.matrixR().diagonal().cwiseAbs();
            if(f.rank()==p&&d.maxCoeff()>0.&&d.minCoeff()/d.maxCoeff()>=1e-7){
                R=f.matrixR().topLeftCorner(p,p).template triangularView<Eigen::Upper>();
                const Matrix inv=R.template triangularView<Eigen::Upper>().solve(Matrix::Identity(p,p));
                reciprocal_bound=1./R.stableNorm()/inv.stableNorm();
                if(inv.allFinite()&&std::isfinite(reciprocal_bound)&&reciprocal_bound>=std::max(1e-7,64.*cutoff)){
                    U=f.householderQ()*Matrix::Identity(n,p);V=f.colsPermutation().toDenseMatrix().cast<double>();
                    if(U.allFinite()){qr=true;rank=p;rank_available=true;return true;}
                }
            }
        }
        Eigen::JacobiSVD<Matrix> f(A,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(f.info()!=Eigen::Success||!f.singularValues().allFinite()||!f.matrixU().allFinite()||!f.matrixV().allFinite())return false;
        spectrum=f.singularValues();const double threshold=cutoff*spectrum(0);
        rank=(spectrum.array()>threshold).count();
        // The column-equilibrated nonzero spectrum has ordinary scale and
        // the cutoff has a dimension-dependent epsilon floor. Only the
        // sorted first excluded rounded tie can conceal a strictly larger
        // represented singular value; its fused product discrepancy is
        // safely in range and every repeated tie has the same sign.
        if(rank<spectrum.size()&&threshold>0.&&spectrum(rank)==threshold&&
            std::fma(-cutoff,spectrum(0),threshold)>0.){
            do{++rank;}while(rank<spectrum.size()&&spectrum(rank)==threshold);
        }
        rank_available=true;
        if(rank!=p)return false;
        U=f.matrixU();V=f.matrixV();return true;
    }
    Vector ordinary_solve(const Vector& z) const {
        Vector q=U.transpose()*z;
        if(qr)q=R.template triangularView<Eigen::Upper>().solve(q);
        else q.array()/=spectrum.array();
        return V*q;
    }
    std::optional<ScaledVector> exact_solve(const ScaledVector& data) const {
        const auto q=exact_matvec(U.transpose(),data);if(!q)return std::nullopt;
        const Index p=static_cast<Index>(q->size());ScaledVector c(static_cast<std::size_t>(p));
        for(Index j=p;j-- >0;){
            if(!qr){c[static_cast<std::size_t>(j)]=divided((*q)[static_cast<std::size_t>(j)],split(spectrum(j)));continue;}
            Sum sum;if(!add_scaled(sum,(*q)[static_cast<std::size_t>(j)],split(1.)))return std::nullopt;
            for(Index k=j+1;k<p;++k)if(!add_scaled(sum,split(R(j,k)),c[static_cast<std::size_t>(k)],-1.))return std::nullopt;
            c[static_cast<std::size_t>(j)]=divided(sum.finish_scaled(),split(R(j,j)));
        }
        return exact_matvec(V,c);
    }
    std::optional<Vector> physical(const ScaledVector& z) const {
        Vector c(static_cast<Index>(z.size()));for(Index j=0;j<c.size();++j){const auto v=shifted(z[static_cast<std::size_t>(j)],-exponents[static_cast<std::size_t>(j)]);c(j)=value(v);
            if(!std::isfinite(c(j))||(v.fraction!=0.&&c(j)==0.))return std::nullopt;}
        return c;
    }
    ScaledVector normalized(const Vector& c) const {
        auto z=scaled_vector(c);for(std::size_t j=0;j<z.size();++j)z[j]=shifted(z[j],exponents[j]);return z;
    }
};

std::pair<Scaled,Scaled> actual_row(const Matrix& X,const Vector& y,const Vector& c,Index i){
    Sum prediction,residual;raw(residual,y(i),1.);
    for(Index j=0;j<c.size();++j){raw(prediction,X(i,j),c(j));raw(residual,X(i,j),c(j),-1.);}
    return {prediction.finish_scaled(),residual.finish_scaled()};
}
ScaledVector actual_residual(const Matrix& X,const Vector& y,const Vector& c){
    // Training corrections and the shared full-data residual need only
    // the original signed residual, not an independently rounded
    // prediction. Preserve the residual accumulator's exact products and
    // order from actual_row; held predictions still evaluate both sums.
    ScaledVector r(static_cast<std::size_t>(y.size()));
    for(Index i=0;i<y.size();++i){
        Sum residual;raw(residual,y(i),1.);
        for(Index j=0;j<c.size();++j)raw(residual,X(i,j),c(j),-1.);
        r[static_cast<std::size_t>(i)]=residual.finish_scaled();
    }
    return r;
}
// The shared factor always uses the same original responses. Cache their
// range lazily; separately retain the largest absolute response in each
// of the two leading distinct groups. Excluding one group then needs no
// full-row maximum scan. Exact absolute maxima need no arithmetic reduction.
struct FastCertificateData {
    const Vector& y;
    const std::vector<std::size_t>& groups;
    std::optional<bool> ordinary;
    bool maxima_ready{};
    std::size_t leading_group{};
    double leading{},other{};

    FastCertificateData(const Vector& response,const std::vector<std::size_t>& ids):y(response),groups(ids){}
    bool ordinary_range_cached(){if(!ordinary.has_value())ordinary=ordinary_range(y);return *ordinary;}
    double retained_maximum(std::size_t excluded){
        if(!maxima_ready){
            leading_group=groups.front();
            for(Index i=0;i<y.size();++i){
                const auto group=groups[static_cast<std::size_t>(i)];const double a=std::abs(y(i));
                if(group==leading_group)leading=std::max(leading,a);
                else if(a>leading){other=leading;leading=a;leading_group=group;}
                else other=std::max(other,a);
            }
            maxima_ready=true;
        }
        return excluded==leading_group?other:leading;
    }
};

std::pair<Scaled,Scaled> exact_stationarity(const Matrix& X,const Vector& y,const Vector& c,Index j,const std::vector<Index>& held){
    Sum g,scale;std::size_t next_held=0;
    // Held indices are in original strictly increasing input-row order.
    for(Index i=0;i<X.rows();++i){if(next_held<held.size()&&held[next_held]==i){++next_held;continue;}
        const double a=X(i,j);if(a==0.)continue;
        const auto sa=Sum::split(a),aa=Sum::split(std::abs(a));raw(g,a,y(i));raw(scale,std::abs(a),std::abs(y(i)));
        for(Index k=0;k<c.size();++k)if(X(i,k)!=0.&&c(k)!=0.){
            g.add(sa,Sum::split(X(i,k)),-c(k),false);scale.add(aa,Sum::split(std::abs(X(i,k))),std::abs(c(k)),false);}}
    return {g.finish_scaled(),scale.finish_scaled()};
}
double certificate(const Matrix& X,const Vector& y,const Factor& f,const Vector& c,const std::vector<Index>& held,double tolerance,bool* near_fit=nullptr,
    FastCertificateData* fast_data=nullptr,std::size_t excluded_group=0){
    if(near_fit)*near_fit=false;
    const auto zs=f.normalized(c);const Vector z=materialize(zs);
    bool ordinary=f.ordinary_design&&z.allFinite()&&ordinary_range(z)&&(fast_data?fast_data->ordinary_range_cached():ordinary_range(y));
    if(ordinary)for(Index j=0;j<c.size();++j)if(std::scalbn(z(j),-f.exponents[static_cast<std::size_t>(j)])!=c(j)){ordinary=false;break;}
    Vector g,d;const double error=32.*eps*(static_cast<double>(X.rows())+static_cast<double>(X.cols())+4.);
    if(ordinary&&error<.25){
        Vector r=y-f.A*z,forward=y.cwiseAbs()+f.abs_A*z.cwiseAbs();
        double ymax=0.;
        if(fast_data){
            for(Index i:held){r(i)=0.;forward(i)=0.;}
            if(near_fit)ymax=fast_data->retained_maximum(excluded_group);
        }else if(near_fit)for(Index i=0;i<X.rows();++i)ymax=std::max(ymax,std::abs(y(i)));
        if(near_fit)*near_fit=r.cwiseAbs().maxCoeff()<=1e-8*ymax;
        g=f.A.transpose()*r;d=f.abs_A.transpose()*forward;ordinary=g.allFinite()&&d.allFinite();
    }else ordinary=false;
    double worst=0.;
    for(Index j=0;j<c.size();++j){
        if(ordinary&&std::isnormal(d(j))){const double q=std::abs(g(j))/d(j),u=(q+error)/(1.-error),l=std::max(0.,q-error)/(1.+error);
            if(u<=tolerance||l>tolerance){worst=std::max(worst,u);continue;}}
        const auto [v,s]=exact_stationarity(X,y,c,j,held);if(v.fraction==0.)continue;if(s.fraction==0.)return inf;
        const double q=std::abs(value(divided(v,s)));
        if(!std::isfinite(q))return inf;
        worst=std::max(worst,std::nextafter(q*(1.+16.*eps),inf));
    }
    return worst;
}

// Compare actual represented training residual sums of squares before any
// rounding of the objective totals. Use a common pair shift only to fit the
// exact accumulator exponent domain; never discard an ambiguous small tail.
std::optional<int> compare_loss(const ScaledVector& a,const ScaledVector& b){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    const auto same_square=[](Scaled x,Scaled y){return x.exponent==y.exponent&&std::abs(x.fraction)==std::abs(y.fraction);};
    for(std::size_t i=0;i<a.size();++i)if(!same_square(a[i],b[i]))for(auto v:{a[i],b[i]})if(v.fraction!=0.){
        lo=std::min(lo,2*v.exponent);hi=std::max(hi,2*v.exponent);}
    if(lo>hi)return 0;
    const int minimum_shift=hi-high,maximum_shift=lo-low;
    if(minimum_shift>maximum_shift)return std::nullopt;
    const int e=std::min(std::max(0,minimum_shift),maximum_shift);Sum sum;
    for(std::size_t i=0;i<a.size();++i)if(!same_square(a[i],b[i])){
        if(!add_scaled(sum,shifted(a[i],-e),a[i])||!add_scaled(sum,shifted(b[i],-e),b[i],-1.))return std::nullopt;}
    const auto q=sum.finish_scaled();return (q.fraction>0.)-(q.fraction<0.);
}
bool near_exact(const ScaledVector& r,const Vector& y){
    Scaled max{};
    for(const auto a:r)if(a.fraction!=0.&&(max.fraction==0.||a.exponent>max.exponent||
        (a.exponent==max.exponent&&std::abs(a.fraction)>max.fraction)))max={std::abs(a.fraction),a.exponent};
    if(max.fraction==0.)return true;
    const double ymax=y.cwiseAbs().maxCoeff();if(ymax==0.)return false;
    return value(divided(max,split(ymax)))<=1e-8;
}
struct Fit {Vector c;double stationarity{inf};bool valid{},near{};std::size_t refinements{};};
Fit fit(const Matrix& X,const Vector& y,const Factor& f,const LeaveGroupOutOptions& o){
    Fit out;
    const auto try_candidate=[&](const std::optional<Vector>& c){
        if(!c||!c->allFinite())return;
        bool near=false;const double q=certificate(X,y,f,*c,{},o.stationarity_tolerance,&near);
        if(q<out.stationarity||out.c.size()==0){out.c=*c;out.stationarity=q;out.valid=q<=o.stationarity_tolerance;out.near=near;}
    };
    const auto correction=[&](const ScaledVector& residual)->std::optional<Vector>{
        const auto dz=f.exact_solve(residual);if(!dz)return std::nullopt;
        auto next=f.normalized(out.c);
        for(std::size_t j=0;j<next.size();++j){Sum sum;if(!add_scaled(sum,next[j],split(1.))||!add_scaled(sum,(*dz)[j],split(1.)))return std::nullopt;next[j]=sum.finish_scaled();}
        return f.physical(next);
    };
    if(ordinary_range(y)){const Vector z=f.ordinary_solve(y);if(z.allFinite())try_candidate(f.physical(scaled_vector(z)));}
    if(!out.valid){const auto z=f.exact_solve(scaled_vector(y));if(z)try_candidate(f.physical(*z));}
    while(out.refinements<o.maximum_refinements&&!out.valid&&out.c.size()!=0){
        ++out.refinements;const auto c=correction(actual_residual(X,y,out.c));if(!c)break;
        const double before=out.stationarity;try_candidate(c);if(!(out.stationarity<before))break;
    }
    // Relative normal stationarity can be met even if a huge, exactly
    // modeled response leaves a spurious absolute residual from the first
    // rounded QR coefficient. In a nearly exact fit, try a bounded physical
    // correction and accept it only when the actual training loss decreases
    // and the unchanged original stationarity criterion still holds.
    if(out.valid&&out.refinements<o.maximum_refinements&&
        (out.near||!f.ordinary_design||!ordinary_range(y)||!ordinary_range(materialize(f.normalized(out.c))))){
        auto r=actual_residual(X,y,out.c);
        if(near_exact(r,y))while(out.refinements<o.maximum_refinements){
            if(std::all_of(r.begin(),r.end(),[](Scaled a){return a.fraction==0.;}))break;
            ++out.refinements;const auto c=correction(r);if(!c||(c->array()==out.c.array()).all())break;
            const double q=certificate(X,y,f,*c,{},o.stationarity_tolerance);
            if(!(q<=o.stationarity_tolerance))break;
            auto next=actual_residual(X,y,*c);const auto change=compare_loss(next,r);
            if(!change||*change>=0)break;
            out.c=*c;out.stationarity=q;out.valid=true;r=std::move(next);
        }
    }
    return out;
}

// A nonnegative squared residual sum retaining its exponent independently of
// physical PRESS. No cancellation is possible in this aggregate.
struct Energy {int exponent{};double sum{},correction{};
    void add(Scaled r){if(r.fraction==0.)return;auto q=split(r.fraction*r.fraction);q.exponent+=2*r.exponent;
        if(sum==0.)exponent=q.exponent;
        if(q.exponent>exponent){sum=std::scalbn(sum,exponent-q.exponent);correction=std::scalbn(correction,exponent-q.exponent);exponent=q.exponent;}
        const double a=std::scalbn(q.fraction,q.exponent-exponent),next=sum+a;correction+=(sum>=a)?(sum-next)+a:(a-next)+sum;sum=next;}
    Scaled total() const {return shifted(split(sum+correction),exponent);}
};
Scaled sqrt_scaled(Scaled a){if(a.fraction==0.)return {};if(a.exponent%2!=0){a.fraction*=2.;--a.exponent;}return shifted(split(std::sqrt(a.fraction)),a.exponent/2);}

bool predictions(const Matrix& X,const Vector& y,LeaveGroupOutFold& fold,LeaveGroupOutResult& result,Energy& total){
    const Index n=static_cast<Index>(fold.held_rows.size());Vector p(n),r(n);ScaledVector scaled(static_cast<std::size_t>(n));Energy energy;
    for(Index k=0;k<n;++k){const Index i=fold.held_rows[static_cast<std::size_t>(k)];const auto [a,b]=actual_row(X,y,fold.coefficients,i);
        p(k)=value(a);r(k)=value(b);if(!std::isfinite(p(k))||!std::isfinite(r(k)))return false;
        scaled[static_cast<std::size_t>(k)]=b;energy.add(b);}
    for(Index k=0;k<n;++k){const Index i=fold.held_rows[static_cast<std::size_t>(k)];const auto b=scaled[static_cast<std::size_t>(k)];
        result.predictions(i)=p(k);result.residuals(i)=r(k);result.residual_fractions(i)=b.fraction;result.residual_exponents(i)=b.exponent;total.add(b);}
    fold.predictions=std::move(p);fold.residuals=std::move(r);fold.squared_error=output(energy.total());
    result.completed_predictions+=static_cast<std::size_t>(n);return true;
}

bool can_fast(const Factor& f,const LeaveGroupOutFold& fold,const std::vector<Index>& maxima,const LeaveGroupOutOptions& o){
    if(!f.qr||fold.held_rows.size()>o.maximum_fast_group_size||fold.training_rows<static_cast<std::size_t>(f.A.cols()))return false;
    // At least one retained row remains in the same maximum exponent bin for
    // each column. Thus the fast fold uses exactly the same column-scale
    // convention as a direct, training-only equilibrated fit.
    for(Index j=0;j<f.A.cols();++j){Index held=0;for(Index i:fold.held_rows)if(std::abs(f.A(i,j))>=1.)++held;
        if(held>=maxima[static_cast<std::size_t>(j)])return false;}
    return true;
}

std::optional<Vector> fast_fit(const Matrix& X,const Vector& y,const Factor& f,const Vector& full_coefficients,const Vector& full_residual,
    LeaveGroupOutFold& fold,const LeaveGroupOutOptions& o,FastCertificateData& fast_data){
    const Index g=static_cast<Index>(fold.held_rows.size()),p=X.cols();require_entries(g,g,o.maximum_workspace_entries);
    Matrix Qg(g,p);Vector eg(g);
    for(Index k=0;k<g;++k){const Index i=fold.held_rows[static_cast<std::size_t>(k)];Qg.row(k)=f.U.row(i);eg(k)=full_residual(i);}
    Matrix K=Matrix::Identity(g,g)-Qg*Qg.transpose();K=.5*(K+K.transpose()).eval();
    Eigen::SelfAdjointEigenSolver<Matrix> eig(K,Eigen::EigenvaluesOnly);
    if(eig.info()!=Eigen::Success||!eig.eigenvalues().allFinite())return std::nullopt;
    const double m=eig.eigenvalues().minCoeff();const double cutoff=std::max(o.relative_rank_tolerance,eps*static_cast<double>(std::max<Index>(static_cast<Index>(fold.training_rows),p)));
    if(m<1e-6||std::sqrt(m)*f.reciprocal_bound<std::max(1e-7,64.*cutoff)||!ordinary_range(eg))return std::nullopt;
    Eigen::LLT<Matrix> L(K);if(L.info()!=Eigen::Success)return std::nullopt;
    const Vector e=L.solve(eg);if(!e.allFinite())return std::nullopt;
    const Vector delta=-f.V*f.R.template triangularView<Eigen::Upper>().solve(Qg.transpose()*e);
    const Vector z=materialize(f.normalized(full_coefficients));const Vector q=z+delta;
    if(!z.allFinite()||!delta.allFinite()||!q.allFinite()||!ordinary_range(z)||!ordinary_range(delta))return std::nullopt;
    // A held response can dominate the full-data coefficients then cancel
    // almost entirely in deletion. In that case do not retain its rounding
    // error as a held-out prediction: refit using only training observations.
    for(Index j=0;j<p;++j)if(z(j)!=0.&&delta(j)!=0.&&std::abs(q(j))<=1e-8*(std::abs(z(j))+std::abs(delta(j))))return std::nullopt;
    auto c=f.physical(scaled_vector(q));if(!c)return std::nullopt;
    bool near=false;fold.training_stationarity=certificate(X,y,f,*c,fold.held_rows,o.stationarity_tolerance,&near,&fast_data,fold.group);
    if(!(fold.training_stationarity<=o.stationarity_tolerance))return std::nullopt;
    // A held-group deletion of a nearly exact training slice deserves the
    // original-data correction of a direct refit, unless the shared exact
    // fit already has zero residual and the deletion makes no change.
    if(near&&!(full_residual.isZero(0.)&&delta.isZero(0.)))return std::nullopt;
    fold.training_rank=p;fold.rank_available=true;return c;
}

void direct_fit(const Matrix& X,const Vector& y,LeaveGroupOutFold& fold,const LeaveGroupOutOptions& o){
    const Index n=static_cast<Index>(fold.training_rows),p=X.cols();require_entries(n,p,o.maximum_workspace_entries);
    Matrix values(n,p);Vector rhs(n);std::vector<bool> skip(static_cast<std::size_t>(X.rows()),false);
    for(auto i:fold.held_rows)skip[static_cast<std::size_t>(i)]=true;
    Index k=0;for(Index i=0;i<X.rows();++i)if(!skip[static_cast<std::size_t>(i)]){values.row(k)=X.row(i);rhs(k++)=y(i);}
    Factor f;const bool ok=f.prepare(values,o);fold.training_rank=f.rank;fold.rank_available=f.rank_available;
    if(!ok){fold.status=NumericalStatus::numerical_failure;fold.message=f.rank_available&&f.rank<p?"Retained training design lacks resolved full numerical rank":"Retained training factorization unresolved";return;}
    const auto result=fit(values,rhs,f,o);fold.training_stationarity=result.stationarity;fold.refinement_attempts=result.refinements;
    if(!result.valid){fold.status=result.c.size()!=0?NumericalStatus::tolerance_not_met:NumericalStatus::numerical_failure;
        fold.message="Original retained-training stationarity or coefficient range unresolved";return;}
    fold.coefficients=result.c;fold.status=NumericalStatus::success;
}

} // namespace

LeaveGroupOutResult cross_validate_leave_group_out(const Matrix& X,const Vector& y,const std::vector<std::size_t>& groups,const LeaveGroupOutOptions& o){
    const Index n=X.rows(),p=X.cols();
    if(n<=1||p<=0||y.size()!=n||groups.size()!=static_cast<std::size_t>(n)||!X.allFinite()||!y.allFinite()||
        !std::isfinite(o.relative_rank_tolerance)||o.relative_rank_tolerance<0.||o.relative_rank_tolerance>=1.||
        !std::isfinite(o.stationarity_tolerance)||o.stationarity_tolerance<=0.||o.stationarity_tolerance>=1.||o.maximum_workspace_entries==0)
        throw std::invalid_argument("Invalid grouped least-squares cross-validation input or options");
    require_entries(n,p,o.maximum_workspace_entries);require_entries(p,p,o.maximum_workspace_entries);
    LeaveGroupOutResult out;std::map<std::size_t,std::size_t> ids;
    for(Index i=0;i<n;++i){const auto id=groups[static_cast<std::size_t>(i)];const auto [it,inserted]=ids.emplace(id,out.folds.size());
        if(inserted){LeaveGroupOutFold f;f.group=id;out.folds.push_back(std::move(f));}
        out.folds[it->second].held_rows.push_back(i);}
    if(out.folds.size()<2)throw std::invalid_argument("Leave-group-out requires at least two groups");
    for(auto& f:out.folds)f.training_rows=static_cast<std::size_t>(n)-f.held_rows.size();
    const double nan=std::numeric_limits<double>::quiet_NaN();
    out.predictions=Vector::Constant(n,nan);out.residuals=Vector::Constant(n,nan);out.residual_fractions=Vector::Constant(n,nan);out.residual_exponents=Eigen::VectorXi::Zero(n);
    Factor full;Fit full_fit;Vector full_residual;std::vector<Index> maxima(static_cast<std::size_t>(p));
    bool shared=false;
    if(!o.force_direct_refits&&o.maximum_fast_group_size>0&&o.maximum_groups>0&&full.prepare(X,o)&&full.qr){
        full_fit=fit(X,y,full,o);out.shared_fit_refinements=full_fit.refinements;
        if(full_fit.valid){const auto residual=actual_residual(X,y,full_fit.c);full_residual=materialize(residual);shared=full_residual.allFinite();
            for(Index i=0;i<n;++i)if(residual[static_cast<std::size_t>(i)].fraction!=0.&&full_residual(i)==0.){shared=false;break;}
            for(Index j=0;j<p;++j)maxima[static_cast<std::size_t>(j)]=(full.A.col(j).array().abs()>=1.).count();}
    }
    Energy energy;FastCertificateData fast_data(y,groups);
    for(auto& fold:out.folds){
        if(out.groups_attempted>=o.maximum_groups){fold.message="Held-group attempt limit reached";continue;}
        ++out.groups_attempted;
        if(shared&&can_fast(full,fold,maxima,o)&&fold.held_rows.size()<=o.maximum_workspace_entries/fold.held_rows.size()){
            fold.fast_attempted=true;++out.fast_attempts;
            const auto c=fast_fit(X,y,full,full_fit.c,full_residual,fold,o,fast_data);
            if(c){fold.coefficients=*c;
                if(predictions(X,y,fold,out,energy)){fold.used_fast=true;fold.status=NumericalStatus::success;++out.fast_folds;continue;}
                fold.coefficients.resize(0);}
        }
        if(out.direct_refits>=o.maximum_direct_refits){fold.status=NumericalStatus::max_iterations;fold.message="Direct retained-training refit budget exhausted";continue;}
        fold.direct_refit=true;++out.direct_refits;direct_fit(X,y,fold,o);
        if(fold.complete()&&!predictions(X,y,fold,out,energy)) {
            fold.status=NumericalStatus::numerical_failure;fold.message="Held prediction or residual exceeds representable range";
            fold.predictions.resize(0);fold.residuals.resize(0);}
    }
    if(out.completed_predictions>0){const auto e=energy.total();out.squared_error=output(e);out.root_mean_squared_error=output(sqrt_scaled(divided(e,split(static_cast<double>(out.completed_predictions)))));}
    if(out.completed_predictions==static_cast<std::size_t>(n))out.status=NumericalStatus::success;
    else if(std::any_of(out.folds.begin(),out.folds.end(),[](const auto& f){return f.status==NumericalStatus::max_iterations;}))out.status=NumericalStatus::max_iterations;
    else if(std::any_of(out.folds.begin(),out.folds.end(),[](const auto& f){return f.status==NumericalStatus::numerical_failure;}))out.status=NumericalStatus::numerical_failure;
    else out.status=NumericalStatus::tolerance_not_met;
    return out;
}

} // namespace control_library

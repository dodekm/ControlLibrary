#include <control_library/linear_quantile_regression.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon(),inf=std::numeric_limits<double>::infinity();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shifted(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled abs_s(Scaled a){a.fraction=std::abs(a.fraction);return a;}
Scaled mul(Scaled a,Scaled b){return shifted(split(a.fraction*b.fraction),a.exponent+b.exponent);}
Scaled div(Scaled a,Scaled b){return shifted(split(a.fraction/b.fraction),a.exponent-b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
int compare(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction==0.?0:-1;
    if(b.fraction==0.)return 1;
    if(a.exponent!=b.exponent)return a.exponent<b.exponent?-1:1;
    const double x=std::abs(a.fraction),y=std::abs(b.fraction);return (x>y)-(x<y);
}
QuantileRegressionQuantity quantity(Scaled a){return {val(a),a.fraction,a.exponent};}
void raw(Sum& sum,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
template<class Emit> std::optional<Scaled> reduce(Emit emit){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,double){if(a.fraction==0.||b.fraction==0.)return;lo=std::min(lo,a.exponent+b.exponent);hi=std::max(hi,a.exponent+b.exponent);});
    if(lo>hi)return Scaled{};
    const int smin=hi-high,smax=lo-low;if(smin>smax)return std::nullopt;
    const int shift=std::min(std::max(0,smin),smax);Sum sum;
    emit([&](Scaled a,Scaled b,double sign){if(a.fraction==0.||b.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent-shift;fb.exponent+=b.exponent;
        sum.add(fa,fb,sign,false);});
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
template<class D> bool ordinary_range(const Eigen::MatrixBase<D>& x){
    return x.allFinite()&&((x.array()==0.)||((x.array().abs()>=0x1p-400)&&(x.array().abs()<=0x1p400))).all();
}
void require_entries(Index n,Index p,std::size_t cap){
    if(n<0||p<0||(p!=0&&static_cast<std::size_t>(n)>cap/static_cast<std::size_t>(p)))throw std::length_error("Quantile regression workspace exceeds entry limit");
}
struct Data{
    Matrix A,B;Vector b,w,y,wn;std::vector<int> column_exponents;
    int ye{},we{};std::vector<Index> constant;bool ordinary{};
};
std::optional<Data> prepare(const Matrix& A,const Vector& b,const Vector& w,QuantileRegressionResult& out){
    const Index p=A.cols();Data d;
    for(Index i=0;i<A.rows();++i){
        if(w(i)==0.){++out.zero_weight_rows;continue;}
        if((A.row(i).array()==0.).all()){d.constant.push_back(i);continue;}
        out.variable_rows.push_back(i);
    }
    out.constant_rows=d.constant.size();const Index n=static_cast<Index>(out.variable_rows.size());
    d.A.resize(n,p);d.B.resize(n,p);d.b.resize(n);d.w.resize(n);d.y.resize(n);d.wn.resize(n);d.column_exponents.resize(static_cast<std::size_t>(p));
    for(Index i=0;i<n;++i){const auto j=out.variable_rows[i];d.A.row(i)=A.row(j);d.b(i)=b(j);d.w(i)=w(j);}
    if(n==0)return d;
    const double ymax=d.b.cwiseAbs().maxCoeff(),wmax=d.w.maxCoeff();
    d.ye=ymax==0.?0:split(ymax).exponent;d.we=split(wmax).exponent;
    const auto rebase=[](double x,int e,double& y){y=std::scalbn(x,-e);return std::isfinite(y)&&std::scalbn(y,e)==x;};
    for(Index i=0;i<n;++i)if(!rebase(d.b(i),d.ye,d.y(i))||!rebase(d.w(i),d.we,d.wn(i)))return std::nullopt;
    for(Index j=0;j<p;++j){const double m=d.A.col(j).cwiseAbs().maxCoeff();const int e=m==0.?0:split(m).exponent;d.column_exponents[j]=e;
        for(Index i=0;i<n;++i)if(!rebase(d.A(i,j),e,d.B(i,j)))return std::nullopt;}
    d.ordinary=ordinary_range(d.A)&&ordinary_range(d.b);
    return d;
}
// Inward endpoint rounding: a rounded product just outward from the exact
// represented check-loss slope is corrected by one ULP toward the interval.
Scaled slope(double w,double tau,bool positive){Sum sum;if(positive)raw(sum,w,tau);
    else{raw(sum,w,1.);raw(sum,w,tau,-1.);}return sum.finish_scaled();}
struct Bounds{Vector lo,hi;bool complete{};};
Bounds bounds(const Vector& w,double tau){
    Bounds r;r.lo.resize(w.size());r.hi.resize(w.size());
    for(Index i=0;i<w.size();++i){
        r.hi(i)=val(slope(w(i),tau,true));r.lo(i)=-val(slope(w(i),tau,false));
        Sum high;raw(high,r.hi(i),1.);raw(high,w(i),tau,-1.);
        if(high.finish_scaled().fraction>0.)r.hi(i)=std::nextafter(r.hi(i),0.);
        Sum low;raw(low,r.lo(i),1.);raw(low,w(i),1.);raw(low,w(i),tau,-1.);
        if(low.finish_scaled().fraction<0.)r.lo(i)=std::nextafter(r.lo(i),0.);
        if(!(r.lo(i)<0.&&r.hi(i)>0.))return r;
    }
    r.complete=true;return r;
}
double infnorm(const Vector& x){return x.size()?x.cwiseAbs().maxCoeff():0.;}
Vector clipped(const Vector& x,const Bounds& b){return x.cwiseMax(b.lo).cwiseMin(b.hi);}
std::vector<Scaled> actual_residual(const Data& d,const Vector& x){
    std::vector<Scaled> r(static_cast<std::size_t>(d.b.size()));
    const bool ordinary=d.ordinary&&ordinary_range(x);Vector fast,forward;
    if(ordinary){fast=d.b-d.A*x;forward=d.b.cwiseAbs()+d.A.cwiseAbs()*x.cwiseAbs();}
    for(Index i=0;i<d.b.size();++i){
        if(ordinary&&std::isnormal(fast(i))&&std::isfinite(forward(i))&&std::abs(fast(i))>64.*eps*(d.A.cols()+2)*forward(i)){
            r[i]=shifted(split(fast(i)),-d.ye);continue;}
        Sum sum;raw(sum,d.b(i),1.);for(Index j=0;j<d.A.cols();++j)raw(sum,d.A(i,j),x(j),-1.);
        r[i]=shifted(sum.finish_scaled(),-d.ye);
    }
    return r;
}
Scaled constant_loss(const Vector& b,const Vector& w,const std::vector<Index>& rows,double tau){
    Positive s;for(Index i:rows)s.add(mul(abs_s(split(b(i))),slope(w(i),tau,b(i)>=0.)));return s.total();
}
struct Loss{Scaled value,gap;bool valid{true};};
Loss loss_gap(const std::vector<Scaled>& r,const Vector& w,const Vector& u,double tau){
    Positive loss,gap;
    for(Index i=0;i<w.size();++i){
        const auto v=r[i];if(v.fraction==0.)continue;
        const bool pos=v.fraction>0.;const auto a=slope(w(i),tau,pos);loss.add(mul(abs_s(v),a));
        Sum slack;
        if(pos){raw(slack,w(i),tau);raw(slack,u(i),1.,-1.);}
        else{raw(slack,w(i),1.);raw(slack,w(i),tau,-1.);raw(slack,u(i),1.);}
        auto t=slack.finish_scaled();if(t.fraction<0.)return {{},{},false};
        gap.add(mul(abs_s(v),t));
    }
    return {loss.total(),gap.total(),true};
}
struct Score{double max{};bool passes{true};};
Score scores(const Matrix& A,const Vector& u,const Vector& w,const QuantileRegressionOptions& o){
    Score s;const Vector fast=A.transpose()*u,scale=A.cwiseAbs().transpose()*w;
    for(Index j=0;j<A.cols();++j){
        double v=std::abs(fast(j)),d=scale(j);
        // Replay cancellation-sensitive original score before certifying.
        if(!std::isfinite(v)||v<=64.*eps*(A.rows()+2)*d||o.absolute_tolerance+o.relative_tolerance*d<=128.*eps*(A.rows()+2)*d){
            Sum sum,den;for(Index i=0;i<A.rows();++i){raw(sum,A(i,j),u(i));raw(den,std::abs(A(i,j)),w(i));}
            v=std::abs(sum.finish());d=den.finish();
        }
        s.max=std::max(s.max,v);
        if(!std::isfinite(v)||!std::isfinite(d)||v>o.absolute_tolerance+o.relative_tolerance*d)s.passes=false;
    }
    return s;
}
bool gap_passes(const Loss& L,const QuantileRegressionOptions& o){
    if(!L.valid)return false;
    Positive tol;tol.add(split(o.absolute_tolerance));tol.add(mul(split(o.relative_tolerance),L.value));
    return compare(L.gap,tol.total())<=0;
}
bool certificate(const Data& d,const Matrix& U,const Bounds& box,const Vector& full_b,const Vector& full_w,
    const Vector& x,const Vector& u,double tau,const QuantileRegressionOptions& o,QuantileRegressionPoint& out){
    out.dual_box_violation=0.;
    for(Index i=0;i<u.size();++i)out.dual_box_violation=std::max({out.dual_box_violation,u(i)-box.hi(i),box.lo(i)-u(i)});
    if(!u.allFinite()||out.dual_box_violation!=0.)return false;
    const auto retained=scores(U,u,d.wn,o),original=scores(d.B,u,d.wn,o);
    out.retained_score=retained.max;out.original_score=original.max;
    const auto L=loss_gap(actual_residual(d,x),d.wn,u,tau);
    if(!L.valid)return false;
    const int e=d.ye+d.we;
    out.variable_loss=quantity(shifted(L.value,e));out.fenchel_gap=quantity(shifted(L.gap,e));
    Positive full;full.add(shifted(L.value,e));full.add(constant_loss(full_b,full_w,d.constant,tau));out.loss=quantity(full.total());
    return retained.passes&&original.passes&&gap_passes(L,o);
}
std::optional<Vector> physical_coefficients(const Data& d,const Matrix& U,const Matrix& V,const Vector& singular,const Vector& fitted){
    const Vector q=U.transpose()*fitted,qbound=U.cwiseAbs().transpose()*fitted.cwiseAbs();const Index p=V.rows(),r=U.cols();Vector x(p),z(r);
    std::vector<Scaled> modes(static_cast<std::size_t>(r));bool ordinary=true;
    for(Index k=0;k<r;++k){
        Scaled v;
        if(std::isnormal(q(k))&&std::abs(q(k))>64.*eps*(U.rows()+2)*qbound(k))v=split(q(k));
        else{Sum sum;for(Index i=0;i<U.rows();++i)raw(sum,U(i,k),fitted(i));v=sum.finish_scaled();}
        const auto a=div(v,split(singular(k)));modes[k]=a;z(k)=val(a);
        ordinary&=std::isfinite(z(k))&&(a.fraction==0.||z(k)!=0.);}
    ordinary=ordinary&&ordinary_range(z);Vector fast,forward;
    if(ordinary){fast=V*z;forward=V.cwiseAbs()*z.cwiseAbs();}
    for(Index j=0;j<p;++j){
        Scaled v;
        if(ordinary&&std::isnormal(fast(j))&&std::abs(fast(j))>64.*eps*(r+2)*forward(j))v=split(fast(j));
        else{const auto sum=reduce([&](auto add){for(Index k=0;k<r;++k)add(split(V(j,k)),modes[k],1.);});if(!sum)return std::nullopt;v=*sum;}
        v=shifted(v,d.ye-d.column_exponents[j]);x(j)=val(v);
        if(!std::isfinite(x(j))||(v.fraction!=0.&&x(j)==0.))return std::nullopt;
    }
    return x;
}

// Exact comparison of original scalar breakpoints b_i/a_i; no rounded
// quotient sorting error is allowed to change a finite-sample quantile tie.
int breakpoint(const Data& d,Index i,Index j){
    const double ai=d.A(i,0),aj=d.A(j,0);
    if(d.ordinary){
        // Original nonzero operands are in [2^-400,2^400] in magnitude,
        // hence products are finite normal (or exact zero). Monotone
        // rounding of the two exact signed products preserves every
        // strict rounded inequality, in any common IEEE rounding mode.
        // Rounded equality is not an exact tie: keep the original replay.
        const double left=(std::copysign(1.,ai)*d.b(i))*std::abs(aj);
        const double right=(std::copysign(1.,aj)*d.b(j))*std::abs(ai);
        if(left!=right)return left<right?-1:1;
    }
    Sum s;raw(s,std::copysign(1.,ai)*d.b(i),std::abs(aj));raw(s,std::copysign(1.,aj)*d.b(j),std::abs(ai),-1.);
    const auto v=s.finish_scaled();return (v.fraction>0.)-(v.fraction<0.);
}
struct ScalarFit{Vector x,u;bool valid{};};
ScalarFit scalar_fit(const Data& d,const std::vector<Index>& order,double tau,const Bounds& b,
    std::vector<std::size_t>* tie_ends){
    // Target slope before the first breakpoint, with exact weight*|a|*tau
    // and weight*|a|*(1-tau) products on the original represented data.
    Sum remaining;
    for(Index i:order){const double a=std::abs(d.A(i,0)),w=d.w(i);
        if(d.A(i,0)>0.)raw(remaining,w,a,tau);
        else{raw(remaining,w,a,1.);raw(remaining,w,a,-tau);}}
    std::size_t begin=0,end=0,group=0;bool crossed=false;
    for(std::size_t k=0;k<order.size();k=end){
        // Every point scans the same stable sorted groups from the start.
        // Lazily keep the exact head-comparison boundary of only groups
        // that have actually been visited. No group weight/slope/dual is
        // approximated or reused, and no new unseen breakpoint comparison
        // is performed just to prepare the cache.
        if(tie_ends&&group<tie_ends->size())end=(*tie_ends)[group];
        else{
            end=k+1;while(end<order.size()&&breakpoint(d,order[k],order[end])==0)++end;
            if(tie_ends)tie_ends->push_back(end);
        }
        ++group;
        for(std::size_t j=k;j<end;++j)raw(remaining,d.w(order[j]),std::abs(d.A(order[j],0)),-1.);
        auto copy=remaining;if(copy.finish_scaled().fraction<=0.){begin=k;crossed=true;break;}
    }
    if(!crossed||end==0||end>order.size())return {};
    const Index pivot=order[begin];const auto t=div(split(d.b(pivot)),split(d.A(pivot,0)));const double x=val(t);
    if(!std::isfinite(x)||(t.fraction!=0.&&x==0.))return {};
    ScalarFit out;out.x=Vector::Constant(1,x);out.u.resize(d.b.size());
    for(std::size_t k=0;k<order.size();++k){const Index i=order[k];const bool before=k>=begin;
        out.u(i)=before==(d.A(i,0)>0.)?b.hi(i):b.lo(i);}
    // The tied breakpoints supply the subgradient freedom. Start with
    // their left-limit slopes, then reduce the original score inside the
    // representable inward dual box until zero or the box is exhausted.
    Sum score;for(Index i=0;i<d.B.rows();++i)raw(score,d.B(i,0),out.u(i));
    for(std::size_t k=begin;k<end;++k){
        auto copy=score;const auto s=copy.finish_scaled();if(s.fraction<=0.)break;
        const Index i=order[k];const double old=out.u(i),a=d.B(i,0);
        const double change=val(div(s,split(a)));out.u(i)=std::clamp(old-change,b.lo(i),b.hi(i));
        raw(score,a,old,-1.);raw(score,a,out.u(i));
    }
    out.valid=true;return out;
}
struct State{Vector fitted,residual,dual;double rho{1.};};
void copy_diagnostics(QuantileRegressionPoint& out,const QuantileRegressionPoint& verified){
    out.loss=verified.loss;out.variable_loss=verified.variable_loss;out.fenchel_gap=verified.fenchel_gap;
    out.retained_score=verified.retained_score;out.original_score=verified.original_score;out.dual_box_violation=verified.dual_box_violation;
}
// A bounded polishing *proposal* selects independent near-zero residual
// rows and tries their exact affine vertex in the retained fitted space.
// The original certificate remains the only acceptance criterion.
bool polish(const Data& d,const Matrix& U,const Matrix& V,const Vector& singular,const Bounds& box,
    const Vector& full_b,const Vector& full_w,double tau,const QuantileRegressionOptions& o,State& state,QuantileRegressionPoint& out){
    const Index n=U.rows(),r=U.cols();if(r==0)return false;
    const Vector residual=d.y-state.fitted;
    std::vector<Index> order(static_cast<std::size_t>(n));std::iota(order.begin(),order.end(),Index{0});
    std::stable_sort(order.begin(),order.end(),[&](Index i,Index j){return std::abs(residual(i))<std::abs(residual(j));});
    std::vector<Index> active;active.reserve(static_cast<std::size_t>(r));Matrix basis(r,r);
    for(Index i:order){
        Vector v=U.row(i).transpose();const Index k=static_cast<Index>(active.size());
        if(k){v-=basis.leftCols(k)*(basis.leftCols(k).transpose()*v);v-=basis.leftCols(k)*(basis.leftCols(k).transpose()*v);}
        const double norm=v.norm();
        if(norm<=64.*eps*r)continue;
        basis.col(k)=v/norm;active.push_back(i);if(static_cast<Index>(active.size())==r)break;
    }
    if(static_cast<Index>(active.size())!=r)return false;
    Matrix block(r,r);Vector rhs(r);std::vector<bool> selected(static_cast<std::size_t>(n),false);
    for(Index j=0;j<r;++j){const Index i=active[j];block.row(j)=U.row(i);rhs(j)=d.y(i);selected[i]=true;}
    Eigen::FullPivLU<Matrix> factor(block);factor.setThreshold(64.*eps*r);
    if(factor.rank()!=r)return false;
    const Vector coords=factor.solve(rhs),fit=U*coords;
    if(!fit.allFinite())return false;
    const auto x=physical_coefficients(d,U,V,singular,fit);if(!x)return false;
    const auto actual=actual_residual(d,*x);Vector u=Vector::Zero(n);
    for(Index i=0;i<n;++i)if(!selected[i]){
        const auto v=actual[i];const double tolerance=o.absolute_tolerance+o.relative_tolerance*std::abs(d.y(i));
        if(compare(abs_s(v),split(tolerance))<=0)u(i)=std::clamp(state.dual(i),box.lo(i),box.hi(i));
        else u(i)=v.fraction>0.?box.hi(i):box.lo(i);
    }
    Eigen::FullPivLU<Matrix> transposed(block.transpose());transposed.setThreshold(64.*eps*r);
    if(transposed.rank()!=r)return false;
    const Vector candidate=transposed.solve(-U.transpose()*u);
    if(!candidate.allFinite())return false;
    for(Index j=0;j<r;++j){const Index i=active[j];u(i)=std::clamp(candidate(j),box.lo(i),box.hi(i));}
    QuantileRegressionPoint verified;
    if(!certificate(d,U,box,full_b,full_w,*x,u,tau,o,verified))return false;
    out.coefficients=*x;out.normalized_dual=u;copy_diagnostics(out,verified);out.polished=true;
    state.fitted=fit;state.residual=d.y-fit;state.dual=std::move(u);return true;
}
bool preliminary(const Matrix& U,const Vector& den,const Vector& f,const Vector& y,const Vector& u,const Vector& w,double tau,const QuantileRegressionOptions& o){
    const Vector r=y-f;const Vector raw=U.transpose()*u;
    if(!r.allFinite()||!u.allFinite())return false;
    for(Index j=0;j<raw.size();++j)if(std::abs(raw(j))>o.absolute_tolerance+o.relative_tolerance*den(j))return false;
    // Cheap ordinary nonnegative Fenchel terms. Final checks recompute
    // the actual physical residual and exact endpoint slack.
    double loss=0.,gap=0.;
    for(Index i=0;i<r.size();++i){const double a=r(i)>=0.?tau*w(i):(1.-tau)*w(i);
        const double slack=r(i)>=0.?a-u(i):a+u(i);loss+=std::abs(r(i))*a;gap+=std::abs(r(i))*std::max(0.,slack);}
    return std::isfinite(loss)&&std::isfinite(gap)&&gap<=o.absolute_tolerance+o.relative_tolerance*loss;
}
} // namespace

QuantileRegressionResult linear_quantile_regression(const Matrix& A,const Vector& b,const std::vector<double>& quantiles,const QuantileRegressionOptions& o){
    const Index n=A.rows(),p=A.cols();
    if(n<=0||p<=0||b.size()!=n||!A.allFinite()||!b.allFinite()||quantiles.empty()||
        !std::isfinite(o.relative_rank_tolerance)||(o.relative_rank_tolerance!=-1.&&(o.relative_rank_tolerance<0.||o.relative_rank_tolerance>=1.))||
        !std::isfinite(o.absolute_tolerance)||!std::isfinite(o.relative_tolerance)||o.absolute_tolerance<0.||o.relative_tolerance<0.||
        (o.absolute_tolerance==0.&&o.relative_tolerance==0.)||!std::isfinite(o.rho)||o.rho<=0.||!std::isfinite(o.relaxation)||o.relaxation<1.||o.relaxation>=2.||
        o.maximum_workspace_entries==0)
        throw std::invalid_argument("Invalid linear quantile regression data or settings");
    for(double tau:quantiles)if(!std::isfinite(tau)||tau<=0.||tau>=1.)throw std::invalid_argument("Invalid regression quantile");
    const Vector w=o.weights.size()?o.weights:Vector::Ones(n);
    if(w.size()!=n||!w.allFinite()||(w.array()<0.).any())throw std::invalid_argument("Invalid quantile regression weights");
    require_entries(n,p,o.maximum_workspace_entries);
    if(quantiles.size()>o.maximum_grid_points||quantiles.size()>o.maximum_workspace_entries)throw std::length_error("Quantile path grid exceeds entry limit");
    QuantileRegressionResult out;out.points.resize(quantiles.size());for(std::size_t i=0;i<quantiles.size();++i)out.points[i].quantile=quantiles[i];
    out.relative_rank_tolerance=o.relative_rank_tolerance==-1.?eps*static_cast<double>(std::max(n,p)):o.relative_rank_tolerance;
    if(o.maximum_points==0){out.status=NumericalStatus::max_iterations;out.message="Quantile point budget exhausted";return out;}
    const auto setup=prepare(A,b,w,out);
    if(!setup){out.message="Quantile design, response or weight binary normalization unresolved";return out;}
    const Data& d=*setup;const Index m=d.B.rows();out.weight_binary_exponent=d.we;
    if(static_cast<std::size_t>(p)+static_cast<std::size_t>(m)>o.maximum_retained_entries){
        out.status=NumericalStatus::max_iterations;out.message="Quantile point storage budget exhausted";return out;}
    Matrix U,V;Vector singular;std::vector<Index> order;
    if(m>0&&p==1){
        out.numerical_rank=1;order.resize(static_cast<std::size_t>(m));std::iota(order.begin(),order.end(),Index{0});
        std::stable_sort(order.begin(),order.end(),[&](Index i,Index j){return breakpoint(d,i,j)<0;});++out.scalar_sorts;
        const double norm=d.B.col(0).stableNorm();U=d.B/norm;V=Matrix::Ones(1,1);singular=Vector::Constant(1,norm);
        out.normalized_singular_values=singular;
    }else if(m>0){
        ++out.decompositions;Eigen::JacobiSVD<Matrix> svd(d.B,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()){out.message="Quantile SVD failed";return out;}
        out.normalized_singular_values=svd.singularValues();
        for(Index j=0;j<svd.singularValues().size();++j){Sum sign;raw(sign,svd.singularValues()(j),1.);raw(sign,out.relative_rank_tolerance,svd.singularValues()(0),-1.);
            if(sign.finish_scaled().fraction>0.)++out.numerical_rank;}
        U=svd.matrixU().leftCols(out.numerical_rank);V=svd.matrixV().leftCols(out.numerical_rank);singular=svd.singularValues().head(out.numerical_rank);
    }
    const Vector score_scale=m>0?Vector(U.cwiseAbs().transpose()*d.wn):Vector{};
    // One bounded row-sized optional group-end vector; no dynamic allocation
    // for dense, small, oversized, single or tightly budgeted paths. Reserve
    // only when the first scalar fit actually needs grouping.
    std::vector<std::size_t> tie_ends;
    const bool cache_ties=p==1&&m>=16&&m<=65536&&
        std::min({quantiles.size(),o.maximum_points,
            o.maximum_retained_entries/(static_cast<std::size_t>(p)+static_cast<std::size_t>(m))})>=4;
    std::optional<State> previous;std::size_t retained=0;
    for(auto& q:out.points){
        const auto need=static_cast<std::size_t>(p)+static_cast<std::size_t>(m);
        if(out.points_attempted>=o.maximum_points||need>o.maximum_retained_entries-retained){q.message="Quantile point/storage budget exhausted";continue;}
        ++out.points_attempted;
        if(m==0){
            q.coefficients=Vector::Zero(p);q.normalized_dual.resize(0);q.loss=quantity(constant_loss(b,w,d.constant,q.quantile));q.variable_loss=quantity({});q.fenchel_gap=quantity({});
            q.retained_score=q.original_score=q.dual_box_violation=0.;q.status=NumericalStatus::success;++out.completed_points;retained+=need;continue;
        }
        const auto box=bounds(d.wn,q.quantile);
        if(!box.complete){q.status=NumericalStatus::numerical_failure;q.message="Quantile dual endpoints not resolved in normalized range";continue;}
        if(p==1){
            if(cache_ties&&tie_ends.capacity()==0)tie_ends.reserve(order.size());
            auto s=scalar_fit(d,order,q.quantile,box,cache_ties?&tie_ends:nullptr);
            if(!s.valid){q.status=NumericalStatus::numerical_failure;q.message="Scalar quantile breakpoint not representable";continue;}
            q.coefficients=std::move(s.x);q.normalized_dual=std::move(s.u);retained+=need;
            if(certificate(d,U,box,b,w,q.coefficients,q.normalized_dual,q.quantile,o,q)){q.status=NumericalStatus::success;++out.completed_points;}
            else{q.status=NumericalStatus::tolerance_not_met;q.message="Scalar quantile actual coefficient/dual certificate unresolved";}
            continue;
        }
        State s;
        if(o.warm_start&&previous){
            s=*previous;s.dual=clipped(s.dual,box);s.rho=o.rho;q.warm_started=true;
        }
        else{s.fitted=Vector::Zero(m);s.residual=d.y;s.dual=Vector::Zero(m);s.rho=o.rho;}
        bool accepted=false,failed=false;
        const auto try_current=[&](){
            if(!preliminary(U,score_scale,s.fitted,d.y,s.dual,d.wn,q.quantile,o))return false;
            const auto x=physical_coefficients(d,U,V,singular,s.fitted);QuantileRegressionPoint verified;
            if(x&&certificate(d,U,box,b,w,*x,s.dual,q.quantile,o,verified)){q.coefficients=*x;q.normalized_dual=s.dual;copy_diagnostics(q,verified);return true;}
            return false;
        };
        accepted=try_current();std::size_t next_polish=o.polish_interval;
        for(std::size_t k=0;!accepted&&k<o.maximum_iterations&&out.total_iterations<o.maximum_total_iterations;++k){
            ++q.iterations;++out.total_iterations;
            // Do not inherit yesterday's penalty across quantile levels and
            // do not allow residual balancing to oscillate indefinitely.
            // After a finite adaptation window, restore the requested fixed
            // penalty without changing the signed dual.
            if(o.adaptive_rho&&q.iterations>o.rho_adaptation_iterations&&s.rho!=o.rho){s.rho=o.rho;++q.rho_updates;}
            const Vector old=s.residual;
            const Vector rhs=d.y-s.residual+s.dual/s.rho;
            s.fitted=U*(U.transpose()*rhs);
            const Vector over=o.relaxation*s.fitted+(1.-o.relaxation)*(d.y-old);
            const Vector t=d.y-over+s.dual/s.rho;
            if(!t.allFinite()||!s.fitted.allFinite()){failed=true;break;}
            for(Index i=0;i<m;++i){
                // Clamp before multiplying a potentially out-of-range rho*t.
                if(t(i)>=box.hi(i)/s.rho)s.dual(i)=box.hi(i);
                else if(t(i)<=box.lo(i)/s.rho)s.dual(i)=box.lo(i);
                else s.dual(i)=std::clamp(s.rho*t(i),box.lo(i),box.hi(i));
                s.residual(i)=t(i)-s.dual(i)/s.rho;
            }
            if(!s.residual.allFinite()||!s.dual.allFinite()){failed=true;break;}
            if(o.polish_interval&&q.polish_attempts<o.maximum_polish_attempts&&q.iterations>=next_polish){
                ++q.polish_attempts;++out.total_polish_attempts;
                if(polish(d,U,V,singular,box,b,w,q.quantile,o,s,q)){accepted=true;break;}
                const std::size_t shift=std::min(q.polish_attempts/4,static_cast<std::size_t>(std::numeric_limits<std::size_t>::digits-1));
                const auto max=std::numeric_limits<std::size_t>::max();
                const auto spacing=o.polish_interval>max>>shift?max:o.polish_interval<<shift;
                next_polish=spacing>max-q.iterations?max:q.iterations+spacing;
            }
            if(try_current()){accepted=true;break;}
            if(o.adaptive_rho&&q.iterations<=o.rho_adaptation_iterations&&q.iterations%25==0){
                const double primal=infnorm(s.fitted+s.residual-d.y),dual=s.rho*infnorm(U.transpose()*(s.residual-old));
                double next=s.rho;
                if(primal>10.*dual&&s.rho<0x1p40)next=s.rho*2.;
                else if(dual>10.*primal&&s.rho>0x1p-40)next=s.rho*.5;
                if(std::isfinite(next)&&next>0.&&next!=s.rho){s.rho=next;++q.rho_updates;}
            }
        }
        if(accepted){q.status=NumericalStatus::success;++out.completed_points;previous=s;retained+=need;}
        else{
            const auto x=physical_coefficients(d,U,V,singular,s.fitted);
            if(x){q.coefficients=*x;q.normalized_dual=s.dual;(void)certificate(d,U,box,b,w,*x,s.dual,q.quantile,o,q);retained+=need;}
            q.status=failed||!x?NumericalStatus::numerical_failure:NumericalStatus::max_iterations;
            q.message=!x?"Quantile physical coefficient range unresolved":failed?"Quantile splitting range unresolved":"Quantile splitting budget exhausted without actual KKT certificate";
        }
    }
    if(out.completed_points==out.points.size())out.status=NumericalStatus::success;
    else if(std::any_of(out.points.begin(),out.points.end(),[](const auto& q){return q.status==NumericalStatus::max_iterations;}))out.status=NumericalStatus::max_iterations;
    else if(std::any_of(out.points.begin(),out.points.end(),[](const auto& q){return q.status==NumericalStatus::numerical_failure;}))out.status=NumericalStatus::numerical_failure;
    else out.status=NumericalStatus::tolerance_not_met;
    return out;
}

} // namespace control_library

#include <control_library/d_optimal_allocation.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Mass=std::uint64_t;
using Sum=detail::QuadraticCostAccumulator;
constexpr Mass total_mass=Mass{1}<<53;
constexpr int mass_exponent=53;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double tiny=std::numeric_limits<double>::denorm_min();
struct Scaled{double fraction{};int exponent{};};
Scaled scaled(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled positive(Scaled x){x.fraction=std::abs(x.fraction);return x;}
Scaled multiply(Scaled a,Scaled b){
    if(a.fraction==0.||b.fraction==0.)return {};
    auto v=scaled(a.fraction*b.fraction);v.exponent+=a.exponent+b.exponent;return v;
}
Scaled divide(Scaled a,Scaled b){
    if(a.fraction==0.)return {};
    auto v=scaled(a.fraction/b.fraction);v.exponent+=a.exponent-b.exponent;return v;
}
bool less(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction!=0.;
    if(b.fraction==0.)return false;
    return a.exponent==b.exponent?a.fraction<b.fraction:a.exponent<b.exponent;
}
bool materialize(Scaled v,int unit,double& out){
    out=std::scalbn(v.fraction,v.exponent-unit);
    return std::isfinite(out)&&(v.fraction==0.||(out!=0.&&std::scalbn(out,unit-v.exponent)==v.fraction));
}
bool shift_exact(double v,int e,double& out){
    out=std::scalbn(v,e);
    return std::isfinite(out)&&(v==0.||(out!=0.&&std::scalbn(out,-e)==v));
}
double upper(double q){return q==0.?0.:std::nextafter(q,inf);}
double square_upper(double q){
    if(q==0.)return 0.;
    const double v=q*q;
    return v==0.?tiny:std::nextafter(v,inf);
}
void compensated(double v,double& s,double& c){
    const double n=s+v;
    c+=std::abs(s)>=std::abs(v)?(s-n)+v:(v-n)+s;s=n;
}
std::size_t checked_mul(std::size_t a,std::size_t b){
    if(b!=0&&a>std::numeric_limits<std::size_t>::max()/b)throw std::length_error("Allocation workspace product overflow");
    return a*b;
}
std::size_t checked_add(std::size_t a,std::size_t b){
    if(a>std::numeric_limits<std::size_t>::max()-b)throw std::length_error("Allocation workspace sum overflow");
    return a+b;
}
std::size_t workspace(Index m,Index p,std::size_t limit,bool zero_work){
    const auto M=static_cast<std::size_t>(m),P=static_cast<std::size_t>(p);
    if(M>total_mass)throw std::length_error("Too many candidate types for exact mass initialization");
    std::size_t entries=0;
    auto take=[&](std::size_t a,std::size_t b,std::size_t copies){
        const auto n=checked_mul(a,b);
        if(n>static_cast<std::size_t>(std::numeric_limits<Index>::max()))
            throw std::length_error("Allocation matrix size overflow");
        entries=checked_add(entries,checked_mul(n,copies));
        if(entries>limit)throw std::length_error("Allocation tracked workspace cap exceeded");
    };
    if(zero_work){
        // Only exact output weights, scores/envelopes, masses and identity
        // root are required here; don't charge for unallocated QR buffers.
        take(M,1,6);take(P,P,1);
        return entries;
    }
    const auto rows=checked_add(M,P);
    if(rows>static_cast<std::size_t>(std::numeric_limits<Index>::max()))
        throw std::length_error("Allocation augmented dimension overflow");
    // Source scaled factors (2 double-size cells per pair), normalized rows,
    // QR/solve and prior/trial/best copies, diagnostic matrices and vectors.
    // Two projected-vector norm/error scalars per candidate in each of
    // current, best and trial states, used only for the cross-aware direction.
    take(M,P,14);take(P,P,12);take(rows,P,4);take(M,1,24);take(P,1,8);
    return entries;
}
bool valid_positive(const Vector& v,Index n){return v.size()==0||(v.size()==n&&v.allFinite()&&(v.array()>0.).all());}
bool valid_prior(const Matrix& R,Index p){
    if(R.size()==0)return R.rows()==0&&R.cols()==0;
    if(R.rows()!=p||R.cols()!=p||!R.allFinite()||!(R.diagonal().array()>0.).all())return false;
    for(Index j=0;j<p;++j)for(Index i=j+1;i<p;++i)if(R(i,j)!=0.)return false;
    return true;
}
std::vector<Mass> uniform_masses(Index m){
    const auto count=static_cast<Mass>(m);
    const Mass q=total_mass/count,r=total_mass%count;
    std::vector<Mass> masses(static_cast<std::size_t>(m),q);
    for(Mass i=0;i<r;++i)++masses[static_cast<std::size_t>(i)];
    return masses;
}
Vector weights(const std::vector<Mass>& a){
    Vector w(static_cast<Index>(a.size()));
    for(Index i=0;i<w.size();++i)w(i)=std::scalbn(static_cast<double>(a[static_cast<std::size_t>(i)]),-mass_exponent);
    return w;
}
struct Prepared{Matrix u;Vector error;int exponent{};double d{1.};};
bool prepare(const Matrix& H,const DOptimalAllocationOptions& o,const Matrix& prior,Prepared& out){
    const Index m=H.rows(),p=H.cols();
    const double beta=std::sqrt(o.total_budget);
    std::vector<Scaled> a(static_cast<std::size_t>(m)*static_cast<std::size_t>(p));
    Matrix A(m,p),R=prior;
    for(Index j=0;j<p;++j){
        const double s=o.parameter_scales.size()?o.parameter_scales(j):1.;
        auto largest=positive(scaled(prior.col(j).cwiseAbs().maxCoeff()));
        for(Index i=0;i<m;++i){
            const double dev=o.standard_deviations.size()?o.standard_deviations(i):1.;
            const auto v=divide(multiply(multiply(scaled(H(i,j)),scaled(s)),scaled(beta)),scaled(dev));
            a[static_cast<std::size_t>(i+j*m)]=v;
            if(less(largest,positive(v)))largest=positive(v);
        }
        const int unit=largest.exponent;
        for(Index i=0;i<p;++i)if(!shift_exact(prior(i,j),-unit,R(i,j)))return false;
        for(Index i=0;i<m;++i)if(!materialize(a[static_cast<std::size_t>(i+j*m)],unit,A(i,j)))return false;
    }
    const Matrix L=R.transpose();
    const Matrix inv=L.triangularView<Eigen::Lower>().solve(Matrix::Identity(p,p));
    if(!inv.allFinite())return false;
    const double ln=L.stableNorm(),in=inv.stableNorm();
    const double gamma=32.*eps*(static_cast<double>(p)+8.);
    const Matrix identity_defect=L*inv-Matrix::Identity(p,p);
    const double inverse_defect=identity_defect.stableNorm()+gamma*(ln*in+std::sqrt(static_cast<double>(p)));
    if(!std::isfinite(inverse_defect)||inverse_defect>=.125)return false;
    const double inverse_norm=upper((1.+gamma)*in/(1.-inverse_defect));
    if(!std::isfinite(inverse_norm))return false;
    const Matrix v=L.triangularView<Eigen::Lower>().solve(A.transpose());
    if(!v.allFinite())return false;
    const Matrix residual=A.transpose()-L*v;
    if(!residual.allFinite())return false;
    out.error.resize(m);
    for(Index i=0;i<m;++i){
        const double an=A.row(i).stableNorm(),vn=v.col(i).stableNorm();
        if(an!=0.&&vn==0.)return false;
        // Numerical, not formal interval, source-unit transform envelope:
        // exponent-separated products/division and sqrt(B), plus solve defect.
        double e=upper(inverse_norm*(residual.col(i).stableNorm()+gamma*(an+ln*vn)+16.*eps*an));
        // Preserve a nonzero uncertainty allowance if its materialization
        // is below range; this is not a floor on measured data or scores.
        if(e==0.&&(an!=0.||vn!=0.))e=tiny;
        if(!std::isfinite(e))return false;
        out.error(i)=e;
    }
    const double peak=v.cwiseAbs().maxCoeff();
    if(!(peak>0.))return false;
    int k=0;std::frexp(peak,&k);out.exponent=std::max(0,k);
    out.d=std::scalbn(1.,-out.exponent);
    if(!(out.d>0.)||!(out.d*out.d>0.))return false;
    out.u.resize(m,p);
    for(Index j=0;j<p;++j)for(Index i=0;i<m;++i)
        if(!shift_exact(v(j,i),-out.exponent,out.u(i,j)))return false;
    for(Index i=0;i<m;++i){
        const double old=out.error(i);
        out.error(i)=std::scalbn(old,-out.exponent);
        if(old!=0.)out.error(i)=out.error(i)==0.?tiny:upper(out.error(i));
    }
    return out.u.allFinite()&&out.error.allFinite();
}
double log_ratio(double a,double b){
    if(!(a>0.)||!(b>0.))return std::numeric_limits<double>::quiet_NaN();
    if(std::abs(a-b)<=.5*b)return std::log1p((a-b)/b);
    return std::log(a)-std::log(b);
}
struct State{
    Vector w,score,lo,hi;
    Matrix root,projected,projected_bounds;
    double gain{},gap{},gap_upper{},log_error{},factor_uncertainty{};
};
enum class Attempt{ok,cap,unresolved};
Attempt evaluate(const Prepared& a,const std::vector<Mass>& mass,const DOptimalAllocationOptions& o,
                 DOptimalAllocationResult& counters,State& s){
    const Index m=a.u.rows(),p=a.u.cols();
    const auto rows=static_cast<std::size_t>(m);
    if(counters.factorizations>=o.maximum_factorizations||
       rows>o.maximum_score_evaluations-counters.score_evaluations||
       counters.verification_passes>=o.maximum_verification_passes)return Attempt::cap;
    s.w=weights(mass);
    Matrix aug=Matrix::Zero(m+p,p);
    aug.topRows(p).diagonal().setConstant(a.d);
    for(Index i=0;i<m;++i){
        const double factor=std::sqrt(s.w(i));
        for(Index j=0;j<p;++j){
            const double x=a.u(i,j)*factor;
            if(!std::isfinite(x)||(factor!=0.&&a.u(i,j)!=0.&&x==0.))return Attempt::unresolved;
            aug(p+i,j)=x;
        }
    }
    ++counters.factorizations;
    Eigen::HouseholderQR<Matrix> qr(aug);
    s.root=Matrix::Zero(p,p);
    s.root.triangularView<Eigen::Upper>()=qr.matrixQR().topLeftCorner(p,p).triangularView<Eigen::Upper>();
    if(!s.root.allFinite())return Attempt::unresolved;
    double gain=0.,gain_c=0.;
    for(Index i=0;i<p;++i){
        if(s.root(i,i)==0.)return Attempt::unresolved;
        if(s.root(i,i)<0.)s.root.row(i)*=-1.;
        const double value=2.*log_ratio(s.root(i,i),a.d);
        if(!std::isfinite(value))return Attempt::unresolved;
        compensated(value,gain,gain_c);
    }
    s.gain=gain+gain_c;
    if(!std::isfinite(s.gain))return Attempt::unresolved;
    counters.score_evaluations+=rows;
    const Matrix L=s.root.transpose();
    s.projected=L.triangularView<Eigen::Lower>().solve(a.u.transpose());
    if(!s.projected.allFinite())return Attempt::unresolved;
    ++counters.verification_passes;
    // Information Gram below is a diagnostic only, never the factorization
    // or a normal-equation solve. It checks represented independent rows.
    const Matrix weighted=(a.u.array().colwise()*s.w.array()).matrix();
    Matrix F=a.u.transpose()*weighted;
    const double d2=a.d*a.d;
    F.diagonal().array()+=d2;
    const Matrix defect=F-s.root.transpose()*s.root;
    if(!defect.allFinite())return Attempt::unresolved;
    double gram=0.,gram_c=0.,source=0.,source_c=0.;
    for(Index i=0;i<m;++i){
        if(s.w(i)==0.)continue;
        const double n=a.u.row(i).stableNorm(),e=a.error(i);
        compensated(s.w(i)*n*n,gram,gram_c);
        compensated(s.w(i)*e*(2.*n+e),source,source_c);
    }
    const double rn=s.root.stableNorm();
    const double gamma=32.*eps*(static_cast<double>(m)+static_cast<double>(p)+8.);
    const double gamma_p=32.*eps*(static_cast<double>(p)+8.);
    const double env=upper(defect.stableNorm()+gamma*(gram+gram_c+rn*rn+d2*std::sqrt(static_cast<double>(p)))+
                           (1.+gamma)*(source+source_c));
    const double delta=upper(env/d2);
    if(!std::isfinite(delta)||delta>=.125)return Attempt::unresolved;
    s.factor_uncertainty=delta;
    s.log_error=upper(static_cast<double>(p)*(-std::log1p(-delta))+gamma_p*(1.+std::abs(s.gain)));
    if(!std::isfinite(s.log_error)||s.gain<0.)return Attempt::unresolved;
    const Matrix residual=a.u.transpose()-L*s.projected;
    if(!residual.allFinite())return Attempt::unresolved;
    s.score.resize(m);s.lo.resize(m);s.hi.resize(m);s.projected_bounds.resize(2,m);
    const double denominator=a.d*std::sqrt(1.-delta);
    if(!(denominator>0.))return Attempt::unresolved;
    for(Index i=0;i<m;++i){
        const double un=a.u.row(i).stableNorm(),zn=s.projected.col(i).stableNorm();
        double error=upper((residual.col(i).stableNorm()+gamma_p*(un+rn*zn)+a.error(i))/denominator);
        if(error==0.&&(un!=0.||zn!=0.||a.error(i)!=0.))error=tiny;
        const double lower_norm=std::max(0.,zn*(1.-gamma_p)-error),upper_norm=zn*(1.+gamma_p)+error;
        const double q=zn*zn,lo=(1.-delta)*lower_norm*lower_norm;
        const double hi=upper((1.+delta)*square_upper(upper_norm));
        if(!std::isfinite(q)||!std::isfinite(lo)||!std::isfinite(hi)||lo>q||q>hi)return Attempt::unresolved;
        s.score(i)=q;s.lo(i)=lo;s.hi(i)=hi;
        // Already evaluated norm/solve-error quantities, retained privately
        // for the estimated cross-curvature bound. No score change.
        s.projected_bounds(0,i)=upper(zn*(1.+gamma_p));
        s.projected_bounds(1,i)=error;
    }
    const double maximum=s.score.maxCoeff(),maximum_hi=s.hi.maxCoeff();
    double gap=0.,gap_c=0.,gap_hi=0.,gap_hi_c=0.;
    for(Index i=0;i<m;++i){
        compensated(s.w(i)*(maximum-s.score(i)),gap,gap_c);
        const double diff=maximum_hi-s.lo(i);
        if(s.w(i)!=0.&&diff>0.){
            const double term=s.w(i)*upper(diff);
            compensated(term==0.?tiny:upper(term),gap_hi,gap_hi_c);
        }
    }
    s.gap=gap+gap_c;
    s.gap_upper=upper((1.+gamma)*(gap_hi+gap_hi_c));
    if(!std::isfinite(s.gap)||!std::isfinite(s.gap_upper)||s.gap<0.||s.gap_upper<s.gap)return Attempt::unresolved;
    return Attempt::ok;
}
void publish(const Prepared& a,const State& s,DOptimalAllocationResult& out){
    out.weights=s.w;out.prior_relative_information_root=s.root;out.information_root_exponent=a.exponent;
    out.log_information_gain=s.gain;out.scores=s.score;out.score_lower_estimates=s.lo;out.score_upper_estimates=s.hi;
    out.numerical_gap=s.gap;out.numerical_gap_upper_estimate=s.gap_upper;out.log_gain_resolution=s.log_error;
    out.maximum_source_transform_error=a.error.maxCoeff();out.relative_factor_uncertainty=s.factor_uncertainty;
    out.verified_incumbent=true;out.gap_resolved=true;
}
struct Squares{
    int exponent{};double sum{},correction{};
    void add(Scaled x){
        if(x.fraction==0.)return;
        if(sum==0.)exponent=x.exponent;
        if(x.exponent>exponent){
            const int shift=2*(exponent-x.exponent);
            sum=std::scalbn(sum,shift);correction=std::scalbn(correction,shift);exponent=x.exponent;
        }
        const double v=std::scalbn(x.fraction*x.fraction,2*(x.exponent-exponent));
        compensated(v,sum,correction);
    }
    Scaled square()const{auto v=scaled(sum+correction);v.exponent+=2*exponent;return v;}
};
Scaled wedge(double a,double b,double c,double d){
    const double x=a*b,y=c*d,v=x-y;
    if(std::isnormal(v)&&std::isfinite(x)&&std::isfinite(y)&&
       std::abs(v)>32.*eps*std::max(std::abs(x),std::abs(y)))return scaled(v);
    Sum sum;
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),1.,false);
    if(c!=0.&&d!=0.)sum.add(Sum::split(c),Sum::split(d),-1.,false);
    const auto exact=sum.finish_scaled();return {exact.fraction,exact.exponent};
}
Scaled curvature(const State& s,Index i,Index j){
    Squares q;
    for(Index r=0;r<s.projected.rows();++r)for(Index c=r+1;c<s.projected.rows();++c)
        q.add(wedge(s.projected(r,j),s.projected(c,i),s.projected(c,j),s.projected(r,i)));
    return positive(q.square());
}
std::vector<Mass> neighbors(Scaled t,Mass cap){
    const auto bound=scaled(std::scalbn(static_cast<double>(cap),-mass_exponent));
    if(!less(t,bound))return {cap};
    const double x=std::scalbn(t.fraction,t.exponent+mass_exponent);
    const auto lo=static_cast<Mass>(std::floor(x));
    const auto hi=std::min(cap,lo+static_cast<Mass>(x>static_cast<double>(lo)||(x==0.&&t.fraction>0.)));
    if(lo==hi)return lo?std::vector<Mass>{lo}:std::vector<Mass>{};
    if(lo==0)return hi?std::vector<Mass>{hi}:std::vector<Mass>{};
    return {lo,hi};
}
Scaled cauchy_upper(const State& s,Index i,Index j,double margin){
    return multiply(multiply(scaled(s.hi(i)),scaled(s.hi(j))),scaled(margin));
}
double positive_product_upper(double a,double b){
    if(a==0.||b==0.)return 0.;
    const double p=a*b;return p==0.?tiny:upper(p);
}
Scaled cross_curvature_upper(const State& s,Index i,Index j,Scaled cauchy){
    // Conditional on the original numerical factor/solve envelopes,
    // |c-z_i^T z_j| <= e_i||z_j||+e_j||z_i||+e_i*e_j
    //                   + delta(||z_i||+e_i)(||z_j||+e_j).
    // Include a dot-reduction allowance, and keep the original Cauchy
    // bound on any unresolved sign/range. This remains a numerical
    // envelope, not a formal original-input floating certificate.
    const double ni=s.projected_bounds(0,i),nj=s.projected_bounds(0,j);
    const double ei=s.projected_bounds(1,i),ej=s.projected_bounds(1,j);
    const double dot=s.projected.col(i).dot(s.projected.col(j));
    if(!std::isfinite(dot)||dot==0.)return cauchy;
    const double gamma=32.*eps*(static_cast<double>(s.projected.rows())+8.);
    double error=positive_product_upper(ei,nj);
    error=upper(error+positive_product_upper(ej,ni));
    error=upper(error+positive_product_upper(ei,ej));
    error=upper(error+positive_product_upper(s.factor_uncertainty,
                           positive_product_upper(upper(ni+ei),upper(nj+ej))));
    error=upper(error+positive_product_upper(gamma,positive_product_upper(ni,nj)));
    if(!std::isfinite(error)||!(std::abs(dot)>error))return cauchy;
    const double clo=std::nextafter(std::abs(dot)-error,0.);
    if(!(clo>0.)||!(s.hi(i)>0.)||!(s.hi(j)>0.))return cauchy;
    // Represented difference p_hi*q_hi-c_lo^2 can be much smaller
    // than either product. Exact reduction avoids spurious sign loss,
    // underflow or overflow here, but doesn't alter score envelopes.
    Sum sum;
    sum.add(Sum::split(s.hi(i)),Sum::split(s.hi(j)),1.,false);
    sum.add(Sum::split(clo),Sum::split(clo),-1.,false);
    const auto diff=sum.finish_scaled();
    if(!(diff.fraction>0.))return cauchy;
    auto bound=scaled(upper(diff.fraction));bound.exponent+=diff.exponent;
    bound=multiply(bound,scaled(1.+16.*eps));
    return less(bound,cauchy)?bound:cauchy;
}
bool safe_gain(const State& s,Index i,Index j,Mass step,Scaled upper_curvature){
    if(step==0)return false;
    const double diff=std::nextafter(s.lo(j)-s.hi(i),0.);
    if(!(diff>0.))return false;
    const auto loss=multiply(scaled(std::scalbn(static_cast<double>(step),-mass_exponent)),upper_curvature);
    return less(loss,scaled(diff));
}
std::vector<Mass> line_steps(const State& s,Index i,Index j,Mass cap){
    const double diff=s.score(j)-s.score(i);
    if(!(diff>0.))return {};
    const auto D=curvature(s,i,j);
    auto steps=D.fraction==0.?std::vector<Mass>{cap}:
        neighbors(divide(scaled(diff),multiply(scaled(2.),D)),cap);
    // neighbors returns at most two values. Preserve those scalars and
    // reuse the vector's existing capacity if the Cauchy filter empties it.
    const std::size_t analytic_count=steps.size();
    const Mass first=analytic_count!=0?steps[0]:Mass{0};
    const Mass second=analytic_count==2?steps[1]:Mass{0};
    const auto cauchy=cauchy_upper(s,i,j,1.+16.*eps);
    auto bound=cauchy;
    auto unsafe=[&](Mass k){return !safe_gain(s,i,j,k,bound);};
    steps.erase(std::remove_if(steps.begin(),steps.end(),unsafe),steps.end());
    if(!steps.empty())return steps; // unchanged ordinary direction, no cross work
    bound=cross_curvature_upper(s,i,j,cauchy);
    const bool tightened=less(bound,cauchy);
    if(tightened){
        if(analytic_count!=0)steps.push_back(first);
        if(analytic_count==2)steps.push_back(second);
        steps.erase(std::remove_if(steps.begin(),steps.end(),unsafe),steps.end());
        if(!steps.empty())return steps;
    }
    // One bounded conservative alternative. If cross is unresolved,
    // retain the original Cauchy arithmetic exactly. No gap relaxation.
    const double lower=std::nextafter(s.lo(j)-s.hi(i),0.);
    if(!(lower>0.))return {};
    const auto Dhi=tightened?multiply(bound,scaled(2.)):
        cauchy_upper(s,i,j,2.*(1.+16.*eps));
    steps=Dhi.fraction==0.?std::vector<Mass>{cap}:neighbors(divide(scaled(lower),Dhi),cap);
    steps.erase(std::remove_if(steps.begin(),steps.end(),unsafe),steps.end());
    return steps;
}
double gain_change(const State& a,const State& b){
    double sum=0.,c=0.;
    for(Index i=0;i<a.root.rows();++i)compensated(2.*log_ratio(b.root(i,i),a.root(i,i)),sum,c);
    return sum+c;
}
void zero_result(DOptimalAllocationResult& out,Index m,Index p,const std::vector<Mass>& mass){
    out.weights=weights(mass);out.prior_relative_information_root=Matrix::Identity(p,p);
    out.scores=out.score_lower_estimates=out.score_upper_estimates=Vector::Zero(m);
    out.log_information_gain=out.numerical_gap=out.numerical_gap_upper_estimate=out.log_gain_resolution=0.;
    out.maximum_source_transform_error=out.relative_factor_uncertainty=0.;
    out.verified_incumbent=out.gap_resolved=true;out.status=NumericalStatus::success;
    out.message="Exact zero information increment";
}
} // namespace

DOptimalAllocationResult optimize_d_optimal_allocation(const Matrix& H,const DOptimalAllocationOptions& o){
    const Index m=H.rows(),p=H.cols();
    if(m<=0||p<=0||!H.allFinite()||!std::isfinite(o.total_budget)||o.total_budget<0.||
       !std::isfinite(o.absolute_log_gap_tolerance)||!(o.absolute_log_gap_tolerance>0.)||
       !valid_positive(o.standard_deviations,m)||!valid_positive(o.parameter_scales,p)||!valid_prior(o.prior_information_root,p))
        throw std::invalid_argument("Invalid D-optimal allocation data, prior or options");
    DOptimalAllocationResult out;
    const bool zero_work=o.total_budget==0.||H.cwiseAbs().maxCoeff()==0.;
    out.tracked_workspace_entries=workspace(m,p,o.maximum_workspace_entries,zero_work);
    auto mass=uniform_masses(m);
    if(o.total_budget==0.){
        std::fill(mass.begin(),mass.end(),Mass{0});mass.front()=total_mass;zero_result(out,m,p,mass);return out;
    }
    if(zero_work){zero_result(out,m,p,mass);return out;}
    const Matrix prior=o.prior_information_root.size()?o.prior_information_root:Matrix::Identity(p,p);
    auto stop=[&](NumericalStatus status,const char* why){out.status=status;out.message=why;return std::move(out);};
    // The following finite-precision numerical envelopes assume ordinary
    // nearest binary64 arithmetic. Exact zero-work paths above do not.
    if(std::fegetround()!=FE_TONEAREST)
        return stop(NumericalStatus::numerical_failure,"Allocation numerical envelope requires nearest rounding");
    if(o.maximum_factorizations==0||o.maximum_score_evaluations<static_cast<std::size_t>(m)||o.maximum_verification_passes==0)
        return stop(NumericalStatus::max_iterations,"Initial allocation work budget exhausted");
    Prepared prepared;
    if(!prepare(H,o,prior,prepared))return stop(NumericalStatus::numerical_failure,"Source-unit prior-relative transformation unresolved");
    State current;
    auto status=evaluate(prepared,mass,o,out,current);
    if(status==Attempt::cap)return stop(NumericalStatus::max_iterations,"Initial allocation work budget exhausted");
    if(status!=Attempt::ok)return stop(NumericalStatus::numerical_failure,"Initial allocation factor/score envelope unresolved");
    publish(prepared,current,out);
    for(;;){
        if(current.gap_upper<=o.absolute_log_gap_tolerance)
            return stop(NumericalStatus::success,"Resolved numerical continuous log-determinant gap");
        if(out.accepted_exchanges>=o.maximum_exchange_steps)
            return stop(NumericalStatus::max_iterations,"Allocation exchange budget exhausted");
        Index j=0,i=-1;
        for(Index k=0;k<m;++k){
            if(current.score(k)>current.score(j))j=k;
            if(mass[static_cast<std::size_t>(k)]!=0&&(i<0||current.score(k)<current.score(i)))i=k;
        }
        if(i<0||i==j)return stop(NumericalStatus::numerical_failure,"Gap unresolved at represented score ties");
        const auto steps=line_steps(current,i,j,mass[static_cast<std::size_t>(i)]);
        if(steps.empty())return stop(NumericalStatus::numerical_failure,"No resolved positive exchange at requested gap tolerance");
        State best;std::vector<Mass> best_mass;bool found=false;double best_change=0.;
        for(Mass units:steps){
            auto trial_mass=mass;
            trial_mass[static_cast<std::size_t>(i)]-=units;
            trial_mass[static_cast<std::size_t>(j)]+=units;
            State trial;status=evaluate(prepared,trial_mass,o,out,trial);
            if(status==Attempt::cap)return stop(NumericalStatus::max_iterations,"Allocation trial work budget exhausted");
            if(status!=Attempt::ok)return stop(NumericalStatus::numerical_failure,"Trial allocation factor/score envelope unresolved");
            const double change=gain_change(current,trial),error=current.log_error+trial.log_error;
            // Exact arithmetic directional lower ascent formula, evaluated
            // with a numerical envelope. An equal rounded log display is
            // allowed only after independent rebuilt QR/score verification;
            // reject any material decrease inconsistent with that envelope.
            if(!std::isfinite(change)||!std::isfinite(error)||change< -error)
                return stop(NumericalStatus::numerical_failure,"Trial log determinant contradicts resolved positive directional gain");
            if(!found||change>best_change){
                best=std::move(trial);best_mass=std::move(trial_mass);best_change=change;found=true;
            }
        }
        if(!found)return stop(NumericalStatus::numerical_failure,"No verified allocation exchange");
        current=std::move(best);mass=std::move(best_mass);++out.accepted_exchanges;
        publish(prepared,current,out);
    }
}
} // namespace control_library

#include <control_library/natural_smoothing_spline.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int pair_low=base+3*digits,pair_high=limit-std::numeric_limits<std::size_t>::digits-32;
struct RangeFailure{};
struct WorkLimit{};
struct Budget {std::size_t cap,used{};void visit(){if(used>=cap)throw WorkLimit{};++used;}};
Scaled split(double x){if(!std::isfinite(x))throw RangeFailure{};int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shift(Scaled x,long long e){if(x.fraction==0.)return {};const long long z=static_cast<long long>(x.exponent)+e;
    if(z<std::numeric_limits<int>::min()||z>std::numeric_limits<int>::max())throw RangeFailure{};
    x.exponent=static_cast<int>(z);return x;}
Scaled neg(Scaled x){x.fraction=-x.fraction;return x;}
Scaled mag(Scaled x){x.fraction=std::abs(x.fraction);return x;}
Scaled product(Scaled a,Scaled b){if(a.fraction==0.||b.fraction==0.)return {};
    return shift(split(a.fraction*b.fraction),static_cast<long long>(a.exponent)+b.exponent);}
Scaled quotient(Scaled a,Scaled b){if(b.fraction==0.)throw RangeFailure{};if(a.fraction==0.)return {};
    return shift(split(a.fraction/b.fraction),static_cast<long long>(a.exponent)-b.exponent);}
double display(Scaled a){return std::scalbn(a.fraction,a.exponent);}
double finite(Scaled a){const double v=display(a);if(!std::isfinite(v)||(a.fraction!=0.&&v==0.))throw RangeFailure{};return v;}
// Raw finite binary64 triple products fit the shared accumulator's declared
// exponent/count range. Count every inspected logical product, skip zero factors.
void raw(Sum& sum,double a,double b,double w,Budget& work){work.visit();
    if(a!=0.&&b!=0.&&w!=0.)sum.add(Sum::split(a),Sum::split(b),w,false);}
// Exponent-separated two-factor products need an explicit word/offset guard,
// including the trailing zero word writes. Unit sign is the third factor.
void scaled_term(Sum& sum,Scaled a,Scaled b,Budget& work){work.visit();
    if(a.fraction==0.||b.fraction==0.)return;
    const long long e=static_cast<long long>(a.exponent)+b.exponent;
    if(e<pair_low||e>pair_high)throw RangeFailure{};
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
    const long long ea=static_cast<long long>(fa.exponent)+a.exponent,eb=static_cast<long long>(fb.exponent)+b.exponent;
    const long long ab=ea+eb,weighted=ab+1-digits,offset=weighted-base;
    constexpr long long words=(static_cast<long long>(limit)-base+31)/32;
    constexpr long long imin=std::numeric_limits<int>::min(),imax=std::numeric_limits<int>::max();
    if(ea<imin||ea>imax||eb<imin||eb>imax||ab<imin||ab>imax||weighted<imin||weighted>imax||offset<0||offset>imax||offset/32+6>words)
        throw RangeFailure{};
    fa.exponent=static_cast<int>(ea);fb.exponent=static_cast<int>(eb);sum.add(fa,fb,1.,false);
}
Scaled combine(std::initializer_list<Scaled> terms,Budget& work){Sum s;for(auto a:terms)scaled_term(s,a,split(1.),work);return s.finish_scaled();}
Scaled difference(double a,double b,Budget& work){Sum s;raw(s,a,1.,1.,work);raw(s,b,1.,-1.,work);return s.finish_scaled();}
bool same(Scaled a,Scaled b){return a.fraction==b.fraction&&(a.fraction==0.||a.exponent==b.exponent);}
// Original represented slope difference: exact six-product numerator,
// denominator is the product of computed scaled positive physical widths.
// This does not classify an erased nonzero RHS as an exact affine sample.
Scaled slope_difference(double x0,double x1,double x2,double y0,double y1,double y2,
                        Scaled h0,Scaled h1,Budget& work){Sum s;
    raw(s,y2,x1,1.,work);raw(s,y2,x0,-1.,work);raw(s,y1,x0,1.,work);
    raw(s,y1,x2,-1.,work);raw(s,y0,x2,1.,work);raw(s,y0,x1,-1.,work);
    return quotient(s.finish_scaled(),product(h0,h1));
}
Scaled slope(double y1,double y0,Scaled h,Budget& work){return quotient(difference(y1,y0,work),h);}
// Signed residual fraction with no absolute unit floor; preserve a nonzero
// scaled ratio even when its reported double underflows.
double ratio(Scaled residual,Scaled denominator){if(residual.fraction==0.)return 0.;
    if(denominator.fraction==0.)return inf;
    const auto q=quotient(mag(residual),mag(denominator));const double x=display(q);
    return x==0.?std::numeric_limits<double>::denorm_min():x;
}
SmoothingSplineQuantity quantity(Scaled a){if(a.fraction<0.)throw RangeFailure{};return {display(a),a.fraction,a.exponent};}
// Bounded aggregate named-slot plan: fewer than 40 n+64 explicit scalar/index
// slots including all result vectors, scaled-width pairs, band/factor arrays,
// solve/refinement/recovered candidates. Fixed local Sum stack is excluded.
// Not an allocator/RSS measurement.
std::size_t workspace(std::size_t n,const NaturalSmoothingSplineOptions& o){
    if(n>o.maximum_knots||o.maximum_workspace_entries<64||n>(o.maximum_workspace_entries-64)/40||
       n>(std::numeric_limits<std::size_t>::max()-64)/40||n>std::numeric_limits<std::size_t>::max()/sizeof(double)||
       n>std::numeric_limits<std::size_t>::max()/sizeof(int)||n>std::vector<Scaled>{}.max_size())
        throw std::length_error("Natural spline workspace outside configured or addressable size");
    return 40*n+64;
}
struct Band {Vector diag,first,second;explicit Band(Index m):diag(Vector::Zero(m)),first(Vector::Zero(m)),second(Vector::Zero(m)){};};
struct LDL {Vector diag,first,second,scale;explicit LDL(Index m):diag(Vector::Zero(m)),first(Vector::Zero(m)),second(Vector::Zero(m)),scale(Vector::Zero(m)){};};
// One numerical band system with Jacobi equilibration. Use raw exact short
// represented products for the LDL Schur reductions, without diagonal jitter.
void factor(const Band& a,LDL& l,NaturalSmoothingSplineResult& out,Budget& work){const Index m=a.diag.size();
    ++out.factorization_attempts;
    for(Index i=0;i<m;++i){if(!(a.diag(i)>0.)||!std::isfinite(a.diag(i)))throw RangeFailure{};
        l.scale(i)=1./std::sqrt(a.diag(i));if(!std::isfinite(l.scale(i))||l.scale(i)==0.)throw RangeFailure{};}
    for(Index i=0;i<m;++i){const auto di=split(l.scale(i));
        if(i>=2){const auto term=product(product(split(a.second(i)),di),split(l.scale(i-2)));
            l.second(i)=finite(quotient(term,split(l.diag(i-2))));}
        if(i>=1){const auto t=product(product(split(a.first(i)),di),split(l.scale(i-1)));
            Sum s;scaled_term(s,t,split(1.),work);if(i>=2)raw(s,l.second(i),l.first(i-1),-l.diag(i-2),work);
            l.first(i)=finite(quotient(s.finish_scaled(),split(l.diag(i-1))));}
        const auto diag=product(product(split(a.diag(i)),di),di);Sum s;
        scaled_term(s,diag,split(1.),work);if(i>=1)raw(s,l.first(i),l.first(i),-l.diag(i-1),work);
        if(i>=2)raw(s,l.second(i),l.second(i),-l.diag(i-2),work);
        l.diag(i)=finite(s.finish_scaled());if(!(l.diag(i)>0.))throw RangeFailure{};
        if(i==0||l.diag(i)<out.min_equilibrated_pivot)out.min_equilibrated_pivot=l.diag(i);
        ++out.band_rows_completed;
    }
}
Vector solve(const LDL& l,const Vector& b,Budget& work){const Index m=b.size();Vector z(m);
    for(Index i=0;i<m;++i){Sum s;scaled_term(s,split(b(i)),split(l.scale(i)),work);
        if(i>=1){raw(s,l.first(i),z(i-1),-1.,work);}
        if(i>=2){raw(s,l.second(i),z(i-2),-1.,work);}
        z(i)=finite(s.finish_scaled());}
    for(Index i=0;i<m;++i)z(i)=finite(quotient(split(z(i)),split(l.diag(i))));
    for(Index i=m;i-->0;){Sum s;raw(s,z(i),1.,1.,work);if(i+1<m)raw(s,l.first(i+1),z(i+1),-1.,work);
        if(i+2<m){raw(s,l.second(i+2),z(i+2),-1.,work);}
        z(i)=finite(s.finish_scaled());}
    for(Index i=0;i<m;++i){z(i)=finite(product(split(z(i)),split(l.scale(i))));}
    return z;
}
Vector residual(const Band& a,const Vector& b,const Vector& x,Budget& work){const Index m=b.size();Vector r(m);
    for(Index i=0;i<m;++i){Sum s;raw(s,b(i),1.,1.,work);raw(s,a.diag(i),x(i),-1.,work);
        if(i>=1){raw(s,a.first(i),x(i-1),-1.,work);}
        if(i>=2){raw(s,a.second(i),x(i-2),-1.,work);}
        if(i+1<m){raw(s,a.first(i+1),x(i+1),-1.,work);}
        if(i+2<m){raw(s,a.second(i+2),x(i+2),-1.,work);}
        r(i)=finite(s.finish_scaled());}return r;
}
// Q c at a knot, using original represented coordinates and exact numerator
// before scaled width division. c contains padded endpoint zeros.
Scaled qc(const Vector& knots,const Vector& c,const std::vector<Scaled>& h,Index i,int eh,Budget& work){
    const Index n=knots.size();if(i==0)return shift(slope(c(1),0.,h[0],work),eh);
    if(i==n-1)return shift(slope(c(n-2),0.,h[static_cast<std::size_t>(n-2)],work),eh);
    return shift(slope_difference(knots(i-1),knots(i),knots(i+1),c(i-1),c(i),c(i+1),
        h[static_cast<std::size_t>(i-1)],h[static_cast<std::size_t>(i)],work),eh);
}
Scaled rc(const Vector& knots,const Vector& c,Index i,int eh,Budget& work){Sum s;
    // Exact numerator of 6 R*c using raw represented coordinate differences.
    raw(s,knots(i+1),c(i),2.,work);raw(s,knots(i-1),c(i),-2.,work);
    raw(s,knots(i),c(i-1),1.,work);raw(s,knots(i-1),c(i-1),-1.,work);
    raw(s,knots(i+1),c(i+1),1.,work);raw(s,knots(i),c(i+1),-1.,work);
    return quotient(shift(s.finish_scaled(),-static_cast<long long>(eh)),split(6.));
}
struct Units{std::vector<Scaled> h;Vector hn,w,yn;int eh{},ew{},ey{};Scaled lambda;};
// Compute widths once by exact original subtraction (rounded scaled leading).
// Additional power-of-two normalization must round-trip; reject very wide
// normalized gap/weight ranges rather than construct unsafe band products.
Units units(const Vector& x,const Vector& y,const NaturalSmoothingSplineOptions& o,double lambda,Budget& work){
    const Index n=x.size();Units u;u.h.reserve(static_cast<std::size_t>(n-1));u.hn.resize(n-1);u.w.resize(n);u.yn.resize(n);
    for(Index i=0;i<n-1;++i){auto h=difference(x(i+1),x(i),work);if(!(h.fraction>0.))throw RangeFailure{};
        if(i==0||h.exponent-1>u.eh){u.eh=h.exponent-1;}
        u.h.push_back(h);}
    const double ymax=y.cwiseAbs().maxCoeff(),wmax=o.weights.size()==0?1.:o.weights.maxCoeff();
    u.ey=ymax==0.?0:std::ilogb(ymax);u.ew=std::ilogb(wmax);
    for(Index i=0;i<n-1;++i){const auto h=u.h[static_cast<std::size_t>(i)];const double z=finite(shift(h,-static_cast<long long>(u.eh)));
        if(z<0x1p-200||!same(shift(split(z),u.eh),h)){throw RangeFailure{};}
        u.hn(i)=z;}
    for(Index i=0;i<n;++i){const double w=o.weights.size()==0?1.:o.weights(i);
        u.w(i)=finite(shift(split(w),-static_cast<long long>(u.ew)));u.yn(i)=finite(shift(split(y(i)),-static_cast<long long>(u.ey)));
        if(u.w(i)<0x1p-200||std::scalbn(u.w(i),u.ew)!=w||std::scalbn(u.yn(i),u.ey)!=y(i))throw RangeFailure{};}
    u.lambda=shift(split(lambda),-static_cast<long long>(u.ew)-3LL*u.eh);return u;
}
// Build actual represented half-bands; in large-lambda route solve for d=lambda*c.
Band make_band(const Units& u,bool large,Budget& work){const Index m=u.hn.size()-1;Band a(m);
    const Scaled lr=large?quotient(split(1.),u.lambda):split(1.);
    const Scaled lb=large?split(1.):u.lambda;
    for(Index j=0;j<m;++j){const double h0=u.hn(j),h1=u.hn(j+1),inv0=1./h0,inv1=1./h1;
        const Scaled ra=quotient(combine({split(h0),split(h1)},work),split(3.));
        Scaled bd{};if(lb.fraction!=0.){
            const auto v=combine({split(inv0),split(inv1)},work);
            bd=combine({quotient(product(split(inv0),split(inv0)),split(u.w(j))),
                quotient(product(v,v),split(u.w(j+1))),quotient(product(split(inv1),split(inv1)),split(u.w(j+2)))},work);}
        a.diag(j)=finite(combine({product(lr,ra),product(lb,bd)},work));
        if(j>=1){const double prev=1./u.hn(j-1);Scaled bfirst{};
            if(lb.fraction!=0.)bfirst=neg(combine({quotient(product(combine({split(prev),split(inv0)},work),split(inv0)),split(u.w(j))),
                quotient(product(split(inv0),combine({split(inv0),split(inv1)},work)),split(u.w(j+1)))},work));
            a.first(j)=finite(combine({product(lr,quotient(split(h0),split(6.))),product(lb,bfirst)},work));}
        if(j>=2&&lb.fraction!=0.)a.second(j)=finite(product(lb,quotient(product(split(1./u.hn(j-1)),split(inv0)),split(u.w(j)))));
    }return a;
}
// Recover actual physical fitted values and signed scaled curvatures, and check
// both original-domain equations using exact represented slope numerators.
bool recover(const Vector& x,const Vector& y,const Units& u,const Vector& unknown,bool large,bool affine,
             NaturalSmoothingSplineResult& out,Budget& work){const Index n=x.size();Vector c=Vector::Zero(n),d=Vector::Zero(n);
    if(!affine){for(Index i=1;i<n-1;++i){if(large){d(i)=unknown(i-1);c(i)=finite(quotient(split(d(i)),u.lambda));}
        else c(i)=unknown(i-1);}
        // Exact nonzero original RHS must not become an all-zero affine curve.
        if(c.isZero(0.))throw RangeFailure{};}
    out.fitted_values.resize(n);out.second_derivatives.resize(n);out.second_derivative_fractions.resize(n);out.second_derivative_exponents.resize(n);
    bool c_range=true;
    for(Index i=0;i<n;++i){double fit=y(i);
        if(!affine&&u.lambda.fraction!=0.){auto change=qc(x,large?d:c,u.h,i,u.eh,work);
            if(!large)change=product(u.lambda,change);
            const auto mu=combine({split(u.yn(i)),neg(quotient(change,split(u.w(i))))},work);
            fit=finite(shift(mu,u.ey));}
        out.fitted_values(i)=fit;
        const auto z=shift(split(c(i)),static_cast<long long>(u.ey)-2LL*u.eh);const double v=display(z);
        out.second_derivatives(i)=v;out.second_derivative_fractions(i)=z.fraction;out.second_derivative_exponents(i)=z.exponent;
        c_range&=std::isfinite(v)&&(z.fraction==0.||v!=0.);
    }
    out.second_derivatives_representable=c_range;
    out.relative_consistency_residual=0.;out.relative_stationarity_residual=0.;
    for(Index i=1;i<n-1;++i){const auto a=rc(x,c,i,u.eh,work);
        const auto b=shift(slope_difference(x(i-1),x(i),x(i+1),out.fitted_values(i-1),out.fitted_values(i),out.fitted_values(i+1),
            u.h[static_cast<std::size_t>(i-1)],u.h[static_cast<std::size_t>(i)],work),static_cast<long long>(u.eh)-u.ey);
        const auto left=shift(slope(out.fitted_values(i),out.fitted_values(i-1),u.h[static_cast<std::size_t>(i-1)],work),static_cast<long long>(u.eh)-u.ey);
        const auto right=shift(slope(out.fitted_values(i+1),out.fitted_values(i),u.h[static_cast<std::size_t>(i)],work),static_cast<long long>(u.eh)-u.ey);
        const auto den=combine({product(split((u.hn(i-1)+u.hn(i))/3.),mag(split(c(i)))),
            product(split(u.hn(i-1)/6.),mag(split(c(i-1)))),product(split(u.hn(i)/6.),mag(split(c(i+1)))),mag(left),mag(right)},work);
        out.relative_consistency_residual=std::max(out.relative_consistency_residual,ratio(combine({a,neg(b)},work),den));}
    for(Index i=0;i<n;++i){const auto delta=shift(difference(out.fitted_values(i),y(i),work),-static_cast<long long>(u.ey));
        const auto a=product(split(u.w(i)),delta);const auto b=product(u.lambda,qc(x,c,u.h,i,u.eh,work));
        Scaled left{},right{};
        if(i>0)left=product(u.lambda,shift(slope(c(i-1),c(i),u.h[static_cast<std::size_t>(i-1)],work),u.eh));
        if(i+1<n)right=product(u.lambda,shift(slope(c(i+1),c(i),u.h[static_cast<std::size_t>(i)],work),u.eh));
        out.relative_stationarity_residual=std::max(out.relative_stationarity_residual,
            ratio(combine({a,b},work),combine({mag(a),mag(left),mag(right)},work)));}
    // Positive objective terms in scaled physical units. Do not square a
    // subnormal physical residual/curvature or multiply by a tiny raw weight.
    Sum ss,rough;
    for(Index i=0;i<n;++i){const auto e=shift(difference(out.fitted_values(i),y(i),work),-static_cast<long long>(u.ey));
        scaled_term(ss,product(split(u.w(i)),e),e,work);}
    for(Index i=0;i<n-1;++i){const auto a=split(c(i)),b=split(c(i+1)),ab=combine({a,b},work),h=split(u.hn(i));
        scaled_term(rough,product(h,a),a,work);scaled_term(rough,product(h,b),b,work);scaled_term(rough,product(h,ab),ab,work);}
    const auto s=shift(ss.finish_scaled(),static_cast<long long>(u.ew)+2LL*u.ey);
    const auto r=shift(quotient(rough.finish_scaled(),split(6.)),2LL*u.ey-3LL*u.eh);
    const auto objective=combine({s,product(split(out.lambda),r)},work);
    out.weighted_residual_squared=quantity(s);out.integrated_curvature_squared=quantity(r);out.objective=quantity(objective);
    return std::isfinite(out.relative_consistency_residual)&&std::isfinite(out.relative_stationarity_residual);
}
} // namespace
NaturalSmoothingSplineResult fit_natural_smoothing_spline(const Vector& x,const Vector& y,double lambda,const NaturalSmoothingSplineOptions& o){
    const Index n=x.size();
    if(n<2||y.size()!=n||!x.allFinite()||!y.allFinite()||!std::isfinite(lambda)||lambda<0.||
       (o.weights.size()!=0&&(o.weights.size()!=n||!o.weights.allFinite()||(o.weights.array()<=0.).any()))||
       !std::isfinite(o.relative_consistency_tolerance)||o.relative_consistency_tolerance<0.||o.relative_consistency_tolerance>=1.||
       !std::isfinite(o.relative_stationarity_tolerance)||o.relative_stationarity_tolerance<0.||o.relative_stationarity_tolerance>=1.||
       std::fegetround()!=FE_TONEAREST)throw std::invalid_argument("Invalid natural smoothing spline input/options/rounding mode");
    for(Index i=1;i<n;++i)if(!(x(i)>x(i-1)))throw std::invalid_argument("Natural spline knots must increase strictly");
    NaturalSmoothingSplineResult out;out.lambda=lambda;out.planned_workspace_entries=workspace(static_cast<std::size_t>(n),o);out.knots=x;
    Budget work{o.maximum_exact_terms};
    try{
        // Two-knot affine interpolation needs no width normalization or factor.
        if(n==2){out.fitted_values=y;out.second_derivatives=Vector::Zero(n);out.second_derivative_fractions=Vector::Zero(n);
            out.second_derivative_exponents=Eigen::VectorXi::Zero(n);out.second_derivatives_representable=true;
            out.weighted_residual_squared=out.integrated_curvature_squared=out.objective=quantity({});
            out.relative_consistency_residual=out.relative_stationarity_residual=0.;out.status=NumericalStatus::success;return out;}
        const auto u=units(x,y,o,lambda,work);const Index m=n-2;Vector rhs(m);bool affine=true;
        for(Index i=1;i<n-1;++i){const auto q=shift(slope_difference(x(i-1),x(i),x(i+1),y(i-1),y(i),y(i+1),
                u.h[static_cast<std::size_t>(i-1)],u.h[static_cast<std::size_t>(i)],work),static_cast<long long>(u.eh)-u.ey);
            if(q.fraction!=0.){affine=false;}
            rhs(i-1)=finite(q);}
        const auto accepted=[&](const NaturalSmoothingSplineResult& z){return z.relative_consistency_residual<=o.relative_consistency_tolerance&&
            z.relative_stationarity_residual<=o.relative_stationarity_tolerance;};
        if(affine){recover(x,y,u,rhs,false,true,out,work);if(!accepted(out))throw RangeFailure{};
            out.status=NumericalStatus::success;}
        else{const bool large=u.lambda.fraction!=0.&&u.lambda.exponent>1;
            const auto band=make_band(u,large,work);LDL l(m);factor(band,l,out,work);Vector z=solve(l,rhs,work);
            recover(x,y,u,z,large,false,out,work);
            if(accepted(out))out.status=NumericalStatus::success;
            else{
                while(out.refinement_attempts<o.maximum_refinements){const double prior=std::max(out.relative_consistency_residual,out.relative_stationarity_residual);
                    ++out.refinement_attempts;const Vector correction=solve(l,residual(band,rhs,z,work),work);Vector next(m);
                    for(Index i=0;i<m;++i)next(i)=finite(combine({split(z(i)),split(correction(i))},work));
                    if((next.array()==z.array()).all())break;
                    NaturalSmoothingSplineResult trial;trial.lambda=lambda;
                    recover(x,y,u,next,large,false,trial,work);
                    const bool meets=accepted(trial);
                    if(!meets&&!(std::max(trial.relative_consistency_residual,trial.relative_stationarity_residual)<prior))break;
                    // Retain only an improved or verified physical candidate.
                    out.fitted_values=std::move(trial.fitted_values);out.second_derivatives=std::move(trial.second_derivatives);
                    out.second_derivative_fractions=std::move(trial.second_derivative_fractions);
                    out.second_derivative_exponents=std::move(trial.second_derivative_exponents);
                    out.second_derivatives_representable=trial.second_derivatives_representable;
                    out.weighted_residual_squared=trial.weighted_residual_squared;out.integrated_curvature_squared=trial.integrated_curvature_squared;
                    out.objective=trial.objective;out.relative_consistency_residual=trial.relative_consistency_residual;
                    out.relative_stationarity_residual=trial.relative_stationarity_residual;z=std::move(next);
                    if(meets){out.status=NumericalStatus::success;break;}
                }
                if(!out.complete()){out.status=out.refinement_attempts==o.maximum_refinements?NumericalStatus::max_iterations:NumericalStatus::tolerance_not_met;
                    out.message="Natural spline physical consistency/stationarity not resolved";}
            }
        }
    }catch(const WorkLimit&){out.status=NumericalStatus::max_iterations;out.message="Natural spline exact term budget reached";}
     catch(const RangeFailure&){out.status=NumericalStatus::numerical_failure;out.message="Natural spline numerical range, curvature or factor unresolved";}
    out.exact_terms=work.used;return out;
}
namespace {
// Return the exact represented affine numerator divided by the rounded
// scaled physical width. This survives balanced huge endpoints at query 1.
Scaled affine_value(double x0,double x1,double y0,double y1,double q,Scaled h,Budget& work){Sum s;
    raw(s,y0,x1,1.,work);raw(s,y0,q,-1.,work);raw(s,y1,q,1.,work);raw(s,y1,x0,-1.,work);
    return quotient(s.finish_scaled(),h);}
// Rounded intermediate non-affine terms can leave an unresolved near
// cancellation even when their represented sum is exact. Fail closed.
Scaled guarded_sum(std::initializer_list<Scaled> terms,Budget& work){Sum s,m;std::size_t nonzero=0;
    for(auto a:terms){scaled_term(s,a,split(1.),work);scaled_term(m,mag(a),split(1.),work);if(a.fraction!=0.)++nonzero;}
    const auto v=s.finish_scaled();if(nonzero>1&&ratio(v,m.finish_scaled())<=64.*eps)throw RangeFailure{};return v;}
double query(const NaturalSmoothingSplineResult& r,double q,int derivative){
    if(!r.complete()||r.knots.size()<2||r.fitted_values.size()!=r.knots.size()||
       r.second_derivative_fractions.size()!=r.knots.size()||r.second_derivative_exponents.size()!=r.knots.size())
        throw std::domain_error("Cannot evaluate incomplete natural spline");
    if(!std::isfinite(q))throw std::invalid_argument("Nonfinite natural spline query");
    if(q<r.knots(0)||q>r.knots(r.knots.size()-1))throw std::out_of_range("Natural spline query outside knot interval");
    if(std::fegetround()!=FE_TONEAREST)throw std::invalid_argument("Natural spline requires round-to-nearest");
    const auto end=r.knots.data()+r.knots.size();
    const auto it=std::lower_bound(r.knots.data(),end,q);
    Index upper=static_cast<Index>(it-r.knots.data());if(upper==r.knots.size())--upper;
    if(it!=end&&*it==q&&derivative==0)return r.fitted_values(upper);
    if(it!=end&&*it==q&&derivative==2){const Scaled z{r.second_derivative_fractions(upper),r.second_derivative_exponents(upper)};
        const double v=display(z);if(!std::isfinite(v)||(z.fraction!=0.&&v==0.))throw std::overflow_error("Natural spline curvature outside physical range");return v;}
    const Index i=upper==0?0:upper-1;Budget work{128};
    try{const double x0=r.knots(i),x1=r.knots(i+1),y0=r.fitted_values(i),y1=r.fitted_values(i+1);
        const auto h=difference(x1,x0,work),dl=difference(q,x0,work),dr=difference(x1,q,work);
        const auto u=quotient(dl,h),v=quotient(dr,h);
        const Scaled a{r.second_derivative_fractions(i),r.second_derivative_exponents(i)},b{r.second_derivative_fractions(i+1),r.second_derivative_exponents(i+1)};
        Scaled answer;
        if(derivative==0){const auto linear=affine_value(x0,x1,y0,y1,q,h,work);
            if(a.fraction==0.&&b.fraction==0.)answer=linear;
            else{
                // The inner curvature combination can cancel after rounded
                // endpoint distances/ratios even if the actual represented
                // cubic has a nonzero value. Refuse an unresolved inner sum
                // before multiplication makes its alias a structural zero.
                const auto k=guarded_sum({a,b,product(v,a),product(u,b)},work);
                const auto bend=neg(quotient(product(product(dl,dr),k),split(6.)));
                answer=guarded_sum({linear,bend},work);}}
        else if(derivative==1){const auto linear=slope(y1,y0,h,work);
            const auto k=guarded_sum({a,neg(b),neg(product(split(3.),product(product(v,v),a))),product(split(3.),product(product(u,u),b))},work);
            answer=guarded_sum({linear,quotient(product(h,k),split(6.))},work);}
        else answer=guarded_sum({product(v,a),product(u,b)},work);
        const double result=display(answer);if(!std::isfinite(result)||(answer.fraction!=0.&&result==0.))throw std::overflow_error("Natural spline query outside physical range");
        return result;
    }catch(const RangeFailure&){throw std::runtime_error("Natural spline query cancellation/range unresolved");}
     catch(const WorkLimit&){throw std::runtime_error("Natural spline query exact work unresolved");}
}
} // namespace
double NaturalSmoothingSplineResult::evaluate(double q) const{return query(*this,q,0);}
double NaturalSmoothingSplineResult::derivative(double q) const{return query(*this,q,1);}
double NaturalSmoothingSplineResult::second_derivative(double q) const{return query(*this,q,2);}
} // namespace control_library

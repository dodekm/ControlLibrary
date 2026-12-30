#include <control_library/gaussian_imputation.hpp>

#include "covariance_boundary.hpp"
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
namespace boundary=detail::covariance_boundary;
constexpr double inf=std::numeric_limits<double>::infinity(),eps=std::numeric_limits<double>::epsilon();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
Scaled divided(Scaled a,Scaled b){if(a.fraction==0.)return {};auto c=split(a.fraction/b.fraction);c.exponent+=a.exponent-b.exponent;return c;}
Scaled shifted(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled sqrt_s(Scaled a){if(a.fraction==0.)return {};if(a.exponent%2!=0){a.fraction*=2.;--a.exponent;}return shifted(split(std::sqrt(a.fraction)),a.exponent/2);}
GaussianImputationValue output(Scaled a){return {value(a),a.fraction,a.exponent};}
void raw(Sum& sum,double a,double b,double sign=1.){if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);}
std::size_t slot(Index j,Index k,Index n){return static_cast<std::size_t>(j)+static_cast<std::size_t>(n)*static_cast<std::size_t>(k);}
void require_entries(Index n,Index p,std::size_t cap){if(n<0||p<0||(p!=0&&static_cast<std::size_t>(n)>cap/static_cast<std::size_t>(p)))throw std::length_error("Gaussian imputation workspace exceeds entry limit");}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
bool add_scaled(Sum& sum,Scaled a,Scaled b,double sign=1.){
    if(a.fraction==0.||b.fraction==0.)return true;
    const int e=a.exponent+b.exponent;
    if(e<low||e>high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    sum.add(fa,fb,sign,false);return true;
}
template<class Emit> std::optional<Scaled> reduce(Emit emit){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,double){if(a.fraction==0.||b.fraction==0.)return;lo=std::min(lo,a.exponent+b.exponent);hi=std::max(hi,a.exponent+b.exponent);});
    if(lo>hi)return Scaled{};
    const int smin=hi-high,smax=lo-low;if(smin>smax)return std::nullopt;
    const int shift=std::min(std::max(0,smin),smax);Sum sum;bool ok=true;
    emit([&](Scaled a,Scaled b,double sign){if(!add_scaled(sum,shifted(a,-shift),b,sign))ok=false;});
    return ok?std::optional<Scaled>(shifted(sum.finish_scaled(),shift)):std::nullopt;
}
// A three-factor variant retains the exact original determinant/cofactor
// terms before the only final rounding. A common binary shift keeps all
// nonzero represented products inside the private finite accumulator range.
template<class Emit> std::optional<Scaled> reduce3(Emit emit){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,Scaled c){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        const int e=a.exponent+b.exponent+c.exponent;lo=std::min(lo,e);hi=std::max(hi,e);});
    if(lo>hi)return Scaled{};
    const int smin=hi-high,smax=lo-low;if(smin>smax)return std::nullopt;
    const int shift=std::min(std::max(0,smin),smax);Sum sum;
    emit([&](Scaled a,Scaled b,Scaled c){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
        fa.exponent+=a.exponent+c.exponent-shift;fb.exponent+=b.exponent;
        sum.add(fa,fb,c.fraction,false);});
    return shifted(sum.finish_scaled(),shift);
}
Scaled multiply(Scaled a,Scaled b){
    auto r=split(a.fraction*b.fraction);return shifted(r,a.exponent+b.exponent);
}
Scaled determinant2(const Matrix& C){
    Sum d;raw(d,C(0,0),C(1,1));raw(d,C(1,0),C(1,0),-1.);return d.finish_scaled();
}
Scaled determinant3(const Matrix& C){
    const double a=C(0,0),b=C(1,0),c=C(2,0),d=C(1,1),e=C(2,1),f=C(2,2);
    Sum s;boundary::covariance_add(s,a,d,f);boundary::covariance_add(s,b,c,e);boundary::covariance_add(s,b,c,e);
    boundary::covariance_add(s,a,e,-e);boundary::covariance_add(s,d,c,-c);boundary::covariance_add(s,f,b,-b);
    return s.finish_scaled();
}
template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x){
    return ((x.array()==0.)||((x.array().abs()>=0x1p-450)&&(x.array().abs()<=0x1p450))).all();
}

// Exact small Sylvester pivots in reversibly scaled original covariance units.
// A rounded normalized correlation near +/-1 must not hide a nonpositive
// determinant or fabricate a healthy conditional covariance root.
std::optional<Matrix> exact_small(const Matrix& C){
    const Index p=C.rows();Matrix L=Matrix::Zero(p,p);const double a=C(0,0);
    L(0,0)=std::sqrt(a);if(p==1)return L;
    const double b=C(1,0);const auto det=determinant2(C);
    if(det.fraction<=0.)throw std::invalid_argument("Prior covariance is not strictly SPD (exact principal minor)");
    const auto l10=divided(split(b),split(L(0,0))),l11=sqrt_s(divided(det,split(a)));
    L(1,0)=value(l10);L(1,1)=value(l11);
    if(p==3){
        const double c=C(2,0),e=C(2,1);
        const auto det_three=determinant3(C);if(det_three.fraction<=0.)throw std::invalid_argument("Prior covariance is not strictly SPD (exact principal minor)");
        Sum cross;raw(cross,a,e);raw(cross,b,c,-1.);const auto numerator=cross.finish_scaled();
        const auto l20=divided(split(c),split(L(0,0))),l21=divided(divided(numerator,split(L(0,0))),sqrt_s(det)),l22=sqrt_s(divided(det_three,det));
        L(2,0)=value(l20);L(2,1)=value(l21);L(2,2)=value(l22);
        if((l20.fraction!=0.&&L(2,0)==0.)||(l21.fraction!=0.&&L(2,1)==0.))return std::nullopt;
    }
    if(!L.allFinite()||(L.diagonal().array()<=0.).any()||(l10.fraction!=0.&&L(1,0)==0.))return std::nullopt;
    return L;
}
std::optional<Matrix> lower_factor(const Matrix& normalized,GaussianImputationResult& result){
    Eigen::LLT<Matrix> f(normalized);
    if(boundary::resolved_covariance_pivots(f,normalized.diagonal())){Matrix L=f.matrixL();if(L.allFinite())return L;}
    if(normalized.rows()<=3){++result.exact_small_factorizations;return exact_small(normalized);}
    // Do not floor a failed or near-boundary pivot. Dense larger original
    // covariances must be sufficiently resolved in exact binary units.
    return std::nullopt;
}

struct Map {Matrix L,ordinary_gain,observed_covariance_columns;Vector units;std::vector<Scaled> gain;
    double likelihood_normalization{};bool ordinary{},small_likelihood_pivots{true};};

std::optional<Map> make_map(const Matrix& normalized,const Matrix& L,const Vector& units,Index observed){
    const Index p=L.rows(),missing=p-observed;Map map;map.L=L;map.units=units;
    map.observed_covariance_columns=normalized.leftCols(observed);
    // These likelihood terms depend only on the prepared observed mask and
    // its original binary units. Keep the same compensated sum and log order
    // once per map rather than repeating them for every matching row.
    if(observed>0){
        double logs=0.,correction=0.;long long binary_exponents=0;
        for(Index j=0;j<observed;++j){binary_exponents+=std::ilogb(units(j));
            const double d=std::log(L(j,j)),next=logs+d;correction+=(std::abs(logs)>=std::abs(d))?(logs-next)+d:(d-next)+logs;logs=next;}
        map.likelihood_normalization=static_cast<double>(observed)*std::log(2.*std::acos(-1.))+2.*(logs+correction+static_cast<double>(binary_exponents)*std::log(2.));
        if(observed<=3){const double guard=8.*std::sqrt(static_cast<double>(observed)*eps);
            for(Index j=0;j<observed;++j)if(L(j,j)<=guard*std::sqrt(map.observed_covariance_columns(j,j))){map.small_likelihood_pivots=false;break;}}
    }
    map.ordinary_gain.resize(missing,observed);map.gain.resize(static_cast<std::size_t>(missing)*static_cast<std::size_t>(observed));
    if(observed==0||missing==0){map.ordinary=true;return map;}
    const Matrix Loo=L.topLeftCorner(observed,observed),Lmo=L.bottomLeftCorner(missing,observed);
    Matrix ordinary=Loo.transpose().template triangularView<Eigen::Upper>().solve(Lmo.transpose()).transpose();
    // Exact small observed block gains avoid cancellation from rounded square-root
    // off-diagonals when the original determinant is positive but tiny.
    Scaled det{};
    if(observed==2){det=determinant2(normalized);if(det.fraction<=0.)return std::nullopt;}
    for(Index j=0;j<missing;++j){
        std::vector<Scaled> row(static_cast<std::size_t>(observed));
        if(observed==1)row[0]=divided(split(normalized(observed+j,0)),split(normalized(0,0)));
        else if(observed==2){Sum a,b;raw(a,normalized(observed+j,0),normalized(1,1));raw(a,normalized(observed+j,1),normalized(1,0),-1.);
            raw(b,normalized(observed+j,1),normalized(0,0));raw(b,normalized(observed+j,0),normalized(1,0),-1.);
            row[0]=divided(a.finish_scaled(),det);row[1]=divided(b.finish_scaled(),det);}
        else {
            // Guard ordinary transposed triangular solves with original
            // backward error and a local cancellation screen; replay exact
            // signed row products only for risky conditional coefficients.
            bool safe=ordinary.row(j).allFinite()&&ordinary_range(ordinary.row(j));
            if(safe){const Vector v=ordinary.row(j).transpose();const Vector back=Loo.transpose()*v;
                const Vector scale=Lmo.row(j).cwiseAbs().transpose()+Loo.cwiseAbs().transpose()*v.cwiseAbs();
                for(Index k=0;k<observed;++k)if(!std::isfinite(scale(k))||std::abs(back(k)-Lmo(j,k))>64.*eps*observed*scale(k)||
                    (scale(k)>0.&&std::abs(Loo(k,k)*v(k))<=64.*eps*observed*scale(k))){safe=false;break;}}
            if(safe){for(Index k=0;k<observed;++k)row[static_cast<std::size_t>(k)]=split(ordinary(j,k));}
            else for(Index k=observed;k-- >0;){
                const auto num=reduce([&](auto add){add(split(Lmo(j,k)),split(1.),1.);for(Index i=k+1;i<observed;++i)
                    add(split(Loo(i,k)),row[static_cast<std::size_t>(i)],-1.);});
                if(!num)return std::nullopt;
                row[static_cast<std::size_t>(k)]=divided(*num,split(Loo(k,k)));
            }
        }
        for(Index k=0;k<observed;++k){const auto g=shifted(row[static_cast<std::size_t>(k)],std::ilogb(units(observed+j))-std::ilogb(units(k)));
            map.gain[slot(j,k,missing)]=g;map.ordinary_gain(j,k)=value(g);}
    }
    map.ordinary=map.ordinary_gain.allFinite()&&ordinary_range(map.ordinary_gain);
    if(map.ordinary)for(Index j=0;j<missing;++j)for(Index k=0;k<observed;++k){const auto g=map.gain[slot(j,k,missing)];if(g.fraction!=0.&&map.ordinary_gain(j,k)==0.)map.ordinary=false;}
    return map;
}

bool uncertainty(GaussianImputationPattern& p,const Matrix& L,const Vector& ordered_units,const Matrix& original){
    const Index o=static_cast<Index>(p.observed.size()),m=static_cast<Index>(p.missing.size());
    p.normalized_conditional_root=L.bottomRightCorner(m,m);p.missing_units=ordered_units.tail(m);
    p.conditional_root.resize(m,m);p.conditional_covariance.resize(m,m);p.covariance_fractions.resize(m,m);
    p.covariance_exponents.resize(m,m);p.standard_deviations.resize(m);p.root_representable=true;p.covariance_representable=true;
    for(Index j=0;j<m;++j)for(Index k=0;k<m;++k){const auto v=shifted(split(p.normalized_conditional_root(j,k)),std::ilogb(p.missing_units(j)));
        p.conditional_root(j,k)=value(v);p.root_representable&=std::isfinite(p.conditional_root(j,k))&&(v.fraction==0.||p.conditional_root(j,k)!=0.);}
    for(Index j=0;j<m;++j)for(Index k=0;k<=j;++k){Scaled c;
        if(o==0)c=split(original(p.missing[static_cast<std::size_t>(j)],p.missing[static_cast<std::size_t>(k)]));
        else{Sum sum;for(Index i=0;i<m;++i)raw(sum,p.normalized_conditional_root(j,i),p.normalized_conditional_root(k,i));
            c=shifted(sum.finish_scaled(),std::ilogb(p.missing_units(j))+std::ilogb(p.missing_units(k)));}
        const double x=value(c);p.conditional_covariance(j,k)=p.conditional_covariance(k,j)=x;
        p.covariance_fractions(j,k)=p.covariance_fractions(k,j)=c.fraction;p.covariance_exponents(j,k)=p.covariance_exponents(k,j)=c.exponent;
        p.covariance_representable&=std::isfinite(x)&&(c.fraction==0.||x!=0.);
        if(j==k){if(c.fraction<=0.)return false;p.standard_deviations(j)=value(sqrt_s(c));}
    }
    return true;
}

// Near cancellation in a conditional off-diagonal may occur even when the
// prior Cholesky pivots are comfortably resolved. In a 3D pattern with one
// observation, reconstruct the two-dimensional Schur block in original
// reversible covariance units; do not infer its cross entry from separately
// rounded Cholesky products. Work is once per distinct uncertainty pattern.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold,gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool conditional_two_cofactors(double a,double b,double c,double d,double e,double f,
        Matrix& root,std::array<Scaled,3>& schur) {
    Sum first,cross,second;
    raw(first,a,d);raw(first,b,b,-1.);
    raw(cross,a,e);raw(cross,b,c,-1.);
    raw(second,a,f);raw(second,c,c,-1.);
    const auto leading=first.finish_scaled(),off_diagonal=cross.finish_scaled(),
               last=second.finish_scaled();
    Matrix C(3,3);C<<a,b,c,b,d,e,c,e,f;
    const auto determinant=determinant3(C);
    if(leading.fraction<=0.||last.fraction<=0.||determinant.fraction<=0.)return false;
    schur={divided(leading,split(a)),divided(off_diagonal,split(a)),divided(last,split(a))};
    const auto r00=sqrt_s(schur[0]),r10=divided(schur[1],r00),
               r11=sqrt_s(divided(determinant,leading));
    root(0,0)=value(r00);root(0,1)=0.;
    root(1,0)=value(r10);root(1,1)=value(r11);
    return root.allFinite()&&root(0,0)>0.&&root(1,1)>0.&&
        (r10.fraction==0.||root(1,0)!=0.);
}

// Prepare the recovered uncertainty only on the separately identified
// three-coordinate pattern. The ordinary uncertainty loop stays unchanged.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold,gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool recovered_two_uncertainty(GaussianImputationPattern& p,const Map& map,
        double a,double b,double c,double d,double e,double f){
    p.normalized_conditional_root=Matrix::Zero(2,2);
    p.missing_units=map.units.tail(2);
    std::array<Scaled,3> schur{};
    if(!conditional_two_cofactors(a,b,c,d,e,f,p.normalized_conditional_root,schur))return false;
    p.conditional_root.resize(2,2);p.conditional_covariance.resize(2,2);p.covariance_fractions.resize(2,2);
    p.covariance_exponents.resize(2,2);p.standard_deviations.resize(2);p.root_representable=true;p.covariance_representable=true;
    const auto e0=std::ilogb(p.missing_units(0)),e1=std::ilogb(p.missing_units(1));
    for(Index j=0;j<2;++j)for(Index k=0;k<2;++k){
        const auto v=shifted(split(p.normalized_conditional_root(j,k)),j==0?e0:e1);
        p.conditional_root(j,k)=value(v);
        p.root_representable&=std::isfinite(p.conditional_root(j,k))&&(v.fraction==0.||p.conditional_root(j,k)!=0.);
    }
    for(Index j=0;j<2;++j)for(Index k=0;k<=j;++k){
        const auto c=shifted(schur[static_cast<std::size_t>(j+k)],(j==0?e0:e1)+(k==0?e0:e1));
        const double x=value(c);
        p.conditional_covariance(j,k)=p.conditional_covariance(k,j)=x;
        p.covariance_fractions(j,k)=p.covariance_fractions(k,j)=c.fraction;
        p.covariance_exponents(j,k)=p.covariance_exponents(k,j)=c.exponent;
        p.covariance_representable&=std::isfinite(x)&&(c.fraction==0.||x!=0.);
        if(j==k)p.standard_deviations(j)=value(sqrt_s(c));
    }
    return true;
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool pattern_uncertainty(GaussianImputationPattern& p,const Map& map,const Matrix& original){
    if(p.observed.size()==1&&p.missing.size()==2){
        const auto j=p.missing[0],k=p.missing[1];
        const int ej=std::ilogb(map.units(1)),ek=std::ilogb(map.units(2));
        // Reuse already normalized observed covariance columns from the map.
        const double a=map.observed_covariance_columns(0,0),
                     b=map.observed_covariance_columns(1,0),
                     c=map.observed_covariance_columns(2,0),
                     e=std::scalbn(original(k,j),-ek-ej);
        const double lhs=a*e,rhs=b*c;
        // Exact zero links do not entail subtractive cancellation. Replay
        // only nearby nonzero opposing terms.
        if(b!=0.&&c!=0.&&e!=0.&&std::abs(lhs-rhs)<=64.*eps*std::max(std::abs(lhs),std::abs(rhs))){
            const double d=std::scalbn(original(j,j),-2*ej),f=std::scalbn(original(k,k),-2*ek);
            return recovered_two_uncertainty(p,map,a,b,c,d,e,f);
        }
    }
    return uncertainty(p,map.L,map.units,original);
}


struct Energy{int exponent{};double sum{},correction{};void add(Scaled v){if(v.fraction==0.)return;auto q=split(v.fraction*v.fraction);q.exponent+=2*v.exponent;
    if(sum==0.)exponent=q.exponent;
    if(q.exponent>exponent){sum=std::scalbn(sum,exponent-q.exponent);correction=std::scalbn(correction,exponent-q.exponent);exponent=q.exponent;}
    const double a=std::scalbn(q.fraction,q.exponent-exponent),next=sum+a;correction+=(sum>=a)?(sum-next)+a:(a-next)+sum;sum=next;}
    Scaled total()const{return shifted(split(sum+correction),exponent);}};

// Exceptional direct observed whitening, without subtracting rounded
// Cholesky entries. The raw observed vector and mean are kept separate.
bool small_whitening(const Map& map,const Vector& x,const Vector& mu,std::vector<Scaled>& q){
    const Index o=x.size();const Matrix& C=map.observed_covariance_columns;const double a=C(0,0);
    const auto term=[&](auto add,Index i,double f,double g,double sign){
        const int e=-std::ilogb(map.units(i));
        add(split(sign*f),split(g),shifted(split(x(i)),e));
        add(split(-sign*f),split(g),shifted(split(mu(i)),e));
    };
    const auto first=reduce3([&](auto add){term(add,0,1.,1.,1.);});
    if(!first)return false;
    q[0]=divided(*first,sqrt_s(split(a)));if(o==1)return true;
    const double b=C(1,0),d=C(1,1);const auto det2=determinant2(C);
    if(det2.fraction<=0.)return false;
    const auto second=reduce3([&](auto add){term(add,1,a,1.,1.);term(add,0,b,1.,-1.);});
    if(!second)return false;
    q[1]=divided(*second,sqrt_s(multiply(split(a),det2)));if(o==2)return true;
    const double c=C(2,0),e=C(2,1);const auto det3=determinant3(C);
    if(det3.fraction<=0.)return false;
    const auto third=reduce3([&](auto add){term(add,2,a,d,1.);term(add,2,b,b,-1.);
        term(add,1,a,e,-1.);term(add,1,b,c,1.);term(add,0,d,c,-1.);term(add,0,b,e,1.);});
    if(!third)return false;
    q[2]=divided(*third,sqrt_s(multiply(det2,det3)));return true;
}

// Exceptional conditional means for up to three observations: expand the
// original cofactor numerator including the prior mean, then divide once.
// This keeps cancellations involving non-dyadic gains (e.g. 1/3) from
// leaving large fictitious residuals after rounding the coefficient map.
// Two represented binary fractions have a product in [1/4,1).
// FMA gives its exact rounding tail without overflow/underflow. Expand this
// pair into at most two terms before the three-factor reduction below.
template<class Add> void product4(Add add,Scaled a,Scaled b,Scaled c,Scaled d){
    if(a.fraction==0.||b.fraction==0.||c.fraction==0.||d.fraction==0.)return;
    const double hi=a.fraction*b.fraction,lo=std::fma(a.fraction,b.fraction,-hi);
    const int e=a.exponent+b.exponent;
    add(shifted(split(hi),e),c,d);
    if(lo!=0.)add(shifted(split(lo),e),c,d);
}
// Cramer's rule is used only for the exceptional 3-observation numerator,
// never as the ordinary dense solve. Six signed products per determinant.
template<class Emit> void det3_terms(const Matrix& C,Index replacement,Index row,Emit emit){
    constexpr std::array<std::array<Index,3>,6> permutations{{{{0,1,2}},{{1,2,0}},{{2,0,1}},{{0,2,1}},{{1,0,2}},{{2,1,0}}}};
    const auto at=[&](Index i,Index j){return j==replacement?C(row,i):C(i,j);};
    for(std::size_t k=0;k<permutations.size();++k){const auto& p=permutations[k];
        emit(split((k<3?1.:-1.)*at(0,p[0])),split(at(1,p[1])),split(at(2,p[2])));}
}
std::optional<Scaled> small_mean(const Map& map,const Vector& x,const Vector& mu,double missing_mean,Index j){
    const Index o=x.size(),r=o+j;const Matrix& C=map.observed_covariance_columns;
    const double a=C(0,0);
    const auto term=[&](auto add,Index i,double f,double g,double sign){
        const int e=std::ilogb(map.units(r))-std::ilogb(map.units(i));
        add(split(sign*f),split(g),shifted(split(x(i)),e));
        add(split(-sign*f),split(g),shifted(split(mu(i)),e));
    };
    if(o==1){
        const auto numerator=reduce3([&](auto add){add(split(a),split(1.),split(missing_mean));term(add,0,C(r,0),1.,1.);});
        return numerator?std::optional<Scaled>(divided(*numerator,split(a))):std::nullopt;
    }
    if(o==3){
        const auto det=determinant3(C);if(det.fraction<=0.)return std::nullopt;
        const auto numerator=reduce3([&](auto add){
            det3_terms(C,-1,r,[&](Scaled a,Scaled b,Scaled c){product4(add,a,b,c,split(missing_mean));});
            for(Index i=0;i<3;++i){
                const int e=std::ilogb(map.units(r))-std::ilogb(map.units(i));
                det3_terms(C,i,r,[&](Scaled a,Scaled b,Scaled c){
                    product4(add,a,b,c,shifted(split(x(i)),e));
                    product4(add,a,b,c,shifted(split(-mu(i)),e));
                });
            }
        });
        return numerator?std::optional<Scaled>(divided(*numerator,det)):std::nullopt;
    }
    const double b=C(1,0),d=C(1,1),c=C(r,0),e=C(r,1);const auto det=determinant2(C);
    if(det.fraction<=0.)return std::nullopt;
    const auto numerator=reduce3([&](auto add){add(split(a),split(d),split(missing_mean));add(split(-b),split(b),split(missing_mean));
        term(add,0,d,c,1.);term(add,0,b,e,-1.);term(add,1,a,e,1.);term(add,1,b,c,-1.);});
    return numerator?std::optional<Scaled>(divided(*numerator,det)):std::nullopt;
}
bool row_likelihood(const Map& map,const Vector& x,const Vector& mu,GaussianImputationRow& out){
    const Index o=x.size();const auto& units=map.units;
    if(o==0){out.observed_mahalanobis_squared=output({});out.observed_log_likelihood=0.;out.likelihood_available=true;return true;}
    const auto L=map.L.topLeftCorner(o,o);Vector z(o);bool ordinary=ordinary_range(x)&&ordinary_range(mu);
    for(Index j=0;j<o;++j){z(j)=(x(j)-mu(j))/units(j);ordinary=ordinary&&std::isfinite(z(j))&&(x(j)==mu(j)||z(j)!=0.);}
    ordinary=ordinary&&ordinary_range(z);
    ordinary=ordinary&&map.small_likelihood_pivots;
    std::vector<Scaled> q(static_cast<std::size_t>(o));
    if(ordinary&&o>0){const Vector v=L.template triangularView<Eigen::Lower>().solve(z);
        const Vector scale=z.cwiseAbs()+L.cwiseAbs()*v.cwiseAbs(),back=L*v;
        ordinary=v.allFinite()&&scale.allFinite()&&back.allFinite()&&ordinary_range(v);
        if(ordinary)for(Index j=0;j<o;++j)if(std::abs(back(j)-z(j))>64.*eps*(o+1)*scale(j)||
            (scale(j)>0.&&std::abs(L(j,j)*v(j))<=64.*eps*(o+1)*scale(j))){ordinary=false;break;}
        if(ordinary)for(Index j=0;j<o;++j)q[static_cast<std::size_t>(j)]=split(v(j));}
    if(!ordinary&&o<=3){if(!small_whitening(map,x,mu,q))return false;}
    else if(!ordinary)for(Index j=0;j<o;++j){const int e=std::ilogb(units(j));
        const auto r=reduce([&](auto add){add(shifted(split(x(j)),-e),split(1.),1.);add(shifted(split(mu(j)),-e),split(1.),-1.);
            for(Index k=0;k<j;++k)add(split(L(j,k)),q[static_cast<std::size_t>(k)],-1.);});
        if(!r)return false;
        q[static_cast<std::size_t>(j)]=divided(*r,split(L(j,j)));}
    Energy energy;
    for(Index j=0;j<o;++j)energy.add(q[static_cast<std::size_t>(j)]);
    const auto mahal=energy.total();out.observed_mahalanobis_squared=output(mahal);
    const auto loglik=reduce([&](auto add){add(shifted(mahal,-1),split(1.),-1.);add(split(map.likelihood_normalization),split(.5),-1.);});
    if(!loglik)return false;
    out.observed_log_likelihood=value(*loglik);out.likelihood_available=true;return true;
}

int compare_magnitude(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction==0.?0:-1;
    if(b.fraction==0.)return 1;
    if(a.exponent!=b.exponent)return a.exponent<b.exponent?-1:1;
    const double x=std::abs(a.fraction),y=std::abs(b.fraction);return (x>y)-(x<y);
}
// In dense larger systems, exact cancellation of *rounded* gains cannot
// certify cancellation for the original model. If the forward-magnitude
// screen detects an exceptional range/accuracy risk, require the actual
// represented coefficient row to satisfy the original covariance equations
// exactly; otherwise keep the missing value unresolved.
bool exact_map_row(const Map& map,Index j,Index o,Index m){
    const Index r=o+j;const Matrix& C=map.observed_covariance_columns;
    for(Index k=0;k<o;++k){
        const auto residual=reduce([&](auto add){
            add(split(C(r,k)),split(1.),-1.);
            for(Index i=0;i<o;++i){
                const auto g=shifted(map.gain[slot(j,i,m)],std::ilogb(map.units(i))-std::ilogb(map.units(r)));
                add(g,split(C(i,k)),1.);
            }
        });
        if(!residual||residual->fraction!=0.)return false;
    }
    return true;
}
const double severe_screen=64.*std::sqrt(eps);
bool imputed(const Map& map,const Vector& x,const Vector& mu,const Vector& missing_mean,Vector& result){
    const Index o=x.size(),m=missing_mean.size();result.resize(m);
    if(o==0){result=missing_mean;return true;}
    if(m==0)return true;
    bool ordinary=map.ordinary&&ordinary_range(x)&&ordinary_range(mu)&&ordinary_range(missing_mean);
    Vector fast,scale;
    if(ordinary){const Vector innovation=x-mu;fast=missing_mean+map.ordinary_gain*innovation;
        scale=missing_mean.cwiseAbs()+map.ordinary_gain.cwiseAbs()*(x.cwiseAbs()+mu.cwiseAbs());ordinary=fast.allFinite()&&scale.allFinite();}
    for(Index j=0;j<m;++j){
        if(ordinary&&std::isnormal(fast(j))&&std::abs(fast(j))>64.*eps*(o+4)*scale(j)){
            const double possible_error=severe_screen*(o+4)*scale(j);
            if(std::abs(fast(j))>possible_error||possible_error<=map.units(o+j)){result(j)=fast(j);continue;}
        }
        // Accumulate both raw observed value and prior mean terms separately;
        // e.g. (H-1)-H can reveal -1 after huge observed-mean cancellation.
        const auto r=o<=3?small_mean(map,x,mu,missing_mean(j),j):reduce([&](auto add){add(split(missing_mean(j)),split(1.),1.);
            for(Index k=0;k<o;++k){const auto g=map.gain[slot(j,k,m)];add(g,split(x(k)),1.);add(g,split(mu(k)),-1.);}});
        if(!r)return false;
        if(o>3){
            const auto forward=reduce([&](auto add){add(split(std::abs(missing_mean(j))),split(1.),1.);
                for(Index k=0;k<o;++k){auto g=map.gain[slot(j,k,m)];g.fraction=std::abs(g.fraction);
                    add(g,split(std::abs(x(k))),1.);add(g,split(std::abs(mu(k))),1.);}
            });
            if(!forward)return false;
            const auto risk=multiply(*forward,split(severe_screen*(o+4)));
            if(compare_magnitude(*r,risk)<=0&&compare_magnitude(risk,split(map.units(o+j)))>0&&
                !exact_map_row(map,j,o,m))return false;
        }
        result(j)=value(*r);
        if(!std::isfinite(result(j))||(r->fraction!=0.&&result(j)==0.))return false;
    }
    return true;
}

struct State{std::vector<Index> order;std::optional<Map> cached;bool identity{};};
Matrix permuted(const Matrix& C,const std::vector<Index>& order){const Index p=C.rows();Matrix out(p,p);
    for(Index j=0;j<p;++j)for(Index k=0;k<p;++k)out(j,k)=C(order[static_cast<std::size_t>(j)],order[static_cast<std::size_t>(k)]);
    return out;}
Vector ordered(const Vector& v,const std::vector<Index>& order){Vector out(v.size());for(Index j=0;j<v.size();++j)out(j)=v(order[static_cast<std::size_t>(j)]);return out;}
bool pattern_budget(Index p,Index m,const GaussianImputationOptions& o,std::size_t used,std::size_t& needed){
    const auto cap=o.maximum_total_pattern_entries;std::size_t remaining=cap-used;
    const auto consume=[&](std::size_t n,std::size_t k){if(k&&n>remaining/k)return false;remaining-=n*k;return true;};
    const std::size_t P=static_cast<std::size_t>(p),M=static_cast<std::size_t>(m),O=P-M;
    if(!consume(M,M)||!consume(M,M)||!consume(M,M)||!consume(M,M)||!consume(M,M)||!consume(M,2))return false;
    if(o.cache_patterns&&(!consume(P,P)||!consume(M,O)||!consume(M,O)||!consume(M,O)||!consume(P,1)||!consume(P,O)))return false;
    needed=cap-used-remaining;return true;
}
} // namespace

GaussianImputationResult impute_conditional_gaussian(const Matrix& values,const GaussianObservationMask& observed,
    const Vector& mean,const Matrix& covariance,const GaussianImputationOptions& options){
    const Index n=values.rows(),p=values.cols();
    if(n<=0||p<=0||observed.rows()!=n||observed.cols()!=p||mean.size()!=p||!mean.allFinite()||covariance.rows()!=p||covariance.cols()!=p||
        !covariance.allFinite()||covariance!=covariance.transpose()||(covariance.diagonal().array()<=0.).any()||options.maximum_workspace_entries==0)
        throw std::invalid_argument("Invalid Gaussian imputation dimensions, covariance symmetry/diagonal, mean or workspace limit");
    require_entries(n,p,options.maximum_workspace_entries);require_entries(p,p,options.maximum_workspace_entries);
    GaussianImputationResult out;const double nan=std::numeric_limits<double>::quiet_NaN();
    out.conditional_means=Matrix::Constant(n,p,nan);out.rows.resize(static_cast<std::size_t>(n));
    const auto binary=boundary::reversible_covariance_units(covariance);
    if(!binary){out.message="Prior covariance cannot be reversibly equilibrated in binary units";return out;}
    ++out.prior_factorizations;const auto prior=lower_factor(binary->normalized,out);
    if(!prior){out.message="Original represented prior SPD factor is not numerically resolved";return out;}
    out.prior_spd_verified=true;
    std::map<std::vector<std::uint8_t>,std::size_t> ids;std::vector<State> states;
    const auto prepare=[&](const State& state,Index o)->std::optional<Map>{
        const Matrix C=state.identity?binary->normalized:permuted(binary->normalized,state.order);
        const Vector units=ordered(binary->units,state.order);
        std::optional<Matrix> L;
        if(state.identity){L=*prior;++out.identity_factor_reuses;}
        else{if(out.pattern_factorizations>=options.maximum_pattern_factorizations)return std::nullopt;
            ++out.pattern_factorizations;L=lower_factor(C,out);}
        return L?make_map(C,*L,units,o):std::nullopt;
    };
    for(Index i=0;i<n;++i){auto& row=out.rows[static_cast<std::size_t>(i)];
        if(out.rows_attempted>=options.maximum_rows){row.message="Gaussian imputation row limit reached";continue;}++out.rows_attempted;
        std::vector<std::uint8_t> key(static_cast<std::size_t>(p));bool finite=true;
        for(Index j=0;j<p;++j)if(observed(i,j)){key[static_cast<std::size_t>(j)]=1;
            if(std::isfinite(values(i,j)))out.conditional_means(i,j)=values(i,j);else finite=false;}
        if(!finite){row.status=NumericalStatus::numerical_failure;row.message="Nonfinite observed coordinate (missing placeholders are ignored)";continue;}
        auto it=ids.find(key);std::optional<Map> temporary;std::size_t k;
        if(it==ids.end()){
            GaussianImputationPattern pattern;State state;
            for(Index j=0;j<p;++j)(key[static_cast<std::size_t>(j)]?pattern.observed:pattern.missing).push_back(j);
            const Index o=static_cast<Index>(pattern.observed.size()),m=p-o;
            std::size_t needed=0;
            if(out.patterns.size()>=options.maximum_patterns||!pattern_budget(p,m,options,out.retained_pattern_entries,needed)){
                row.status=NumericalStatus::max_iterations;row.message="Missingness pattern storage budget exhausted";continue;}
            state.order=pattern.observed;state.order.insert(state.order.end(),pattern.missing.begin(),pattern.missing.end());state.identity=true;
            for(Index j=0;j<p;++j)if(state.order[static_cast<std::size_t>(j)]!=j)state.identity=false;
            if(!state.identity&&out.pattern_factorizations>=options.maximum_pattern_factorizations){row.status=NumericalStatus::max_iterations;row.message="Pattern factorization budget exhausted";continue;}
            temporary=prepare(state,o);
            if(temporary&&pattern_uncertainty(pattern,*temporary,covariance)){
                pattern.status=NumericalStatus::success;
                if(options.cache_patterns)state.cached=std::move(temporary);
            }else{pattern.status=NumericalStatus::numerical_failure;pattern.message="Observed-first conditional factor or covariance unresolved";temporary.reset();}
            k=out.patterns.size();ids.emplace(key,k);out.patterns.push_back(std::move(pattern));states.push_back(std::move(state));
            out.retained_pattern_entries+=needed;
        }else{
            k=it->second;auto& state=states[k];const auto& pattern=out.patterns[k];
            if(pattern.status==NumericalStatus::success){
                if(state.cached){if(state.identity)++out.identity_factor_reuses;else ++out.cached_pattern_reuses;}
                else{
                    if(!state.identity&&out.pattern_factorizations>=options.maximum_pattern_factorizations){row.pattern_index=k;row.status=NumericalStatus::max_iterations;row.message="Pattern factorization budget exhausted";continue;}
                    temporary=prepare(state,static_cast<Index>(pattern.observed.size()));
                }
            }
        }
        row.pattern_index=k;auto& pattern=out.patterns[k];const auto& state=states[k];
        const Map* map=state.cached?&*state.cached:temporary?&*temporary:nullptr;
        if(pattern.status!=NumericalStatus::success||!map){row.status=NumericalStatus::numerical_failure;row.message="Conditional pattern factor unavailable";continue;}
        const Index o=static_cast<Index>(pattern.observed.size()),m=static_cast<Index>(pattern.missing.size());
        Vector x(o),mu(o),missing_mean(m),predicted;
        for(Index j=0;j<o;++j){const Index c=pattern.observed[static_cast<std::size_t>(j)];x(j)=values(i,c);mu(j)=mean(c);}
        for(Index j=0;j<m;++j)missing_mean(j)=mean(pattern.missing[static_cast<std::size_t>(j)]);
        if(!row_likelihood(*map,x,mu,row)||!imputed(*map,x,mu,missing_mean,predicted)){
            row.status=NumericalStatus::numerical_failure;row.message="Conditional mean or observed likelihood range/accuracy unresolved";continue;}
        for(Index j=0;j<m;++j)out.conditional_means(i,pattern.missing[static_cast<std::size_t>(j)])=predicted(j);
        row.status=NumericalStatus::success;++pattern.completed_rows;++out.completed_rows;
    }
    if(out.completed_rows==static_cast<std::size_t>(n))out.status=NumericalStatus::success;
    else if(std::any_of(out.rows.begin(),out.rows.end(),[](const auto& r){return r.status==NumericalStatus::max_iterations;}))out.status=NumericalStatus::max_iterations;
    else out.status=NumericalStatus::numerical_failure;
    return out;
}

} // namespace control_library

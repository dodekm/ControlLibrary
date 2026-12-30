#include <control_library/covariance_shrinkage.hpp>
#include "quadratic_cost_accumulator.hpp"
#include "covariance_boundary.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shifted(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled mul(Scaled a,Scaled b){return shifted(split(a.fraction*b.fraction),a.exponent+b.exponent);}
Scaled div(Scaled a,Scaled b){return shifted(split(a.fraction/b.fraction),a.exponent-b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
int compare(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction==0.?0:-1;
    if(b.fraction==0.)return 1;
    if(a.exponent!=b.exponent)return a.exponent<b.exponent?-1:1;
    const double x=std::abs(a.fraction),y=std::abs(b.fraction);return (x>y)-(x<y);
}
CovarianceShrinkageQuantity quantity(Scaled a){return {val(a),a.fraction,a.exponent};}
void raw(Sum& sum,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
// Ordered FastTwoSum gives the exact residual of a finite binary64
// addition in round-to-nearest, with gradual underflow. Compress a whole
// original column only while two represented components retain its exact
// signed sum. No accumulator write occurs until every sample is certified;
// if a third component or nonfinite result appears, the caller replays the
// original raw rows in full. Subsequent exact mean midpoint and centered
// covariance expansions see the same exact sum, not a rounded mean.
double mean_addition_error(double a,double b,double sum) {
    return std::abs(a)>=std::abs(b)?b-(sum-a):a-(sum-b);
}
bool compressed_column_sum(const Matrix& x,Index j,Sum& sum) {
    double hi=0.,lo=0.;
    for(Index i=0;i<x.rows();++i) {
        const double v=x(i,j);if(v==0.)continue;
        const double next=hi+v;
        if(!std::isfinite(next))return false;
        const double error=mean_addition_error(hi,v,next);
        if(error!=0.) {
            const double tail=lo+error;
            if(!std::isfinite(error)||!std::isfinite(tail)||mean_addition_error(lo,error,tail)!=0.)return false;
            lo=tail;
        }
        hi=next;
    }
    raw(sum,hi,1.);raw(sum,lo,1.);
    return true;
}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
bool add_scaled(Sum& sum,Scaled a,Scaled b,double sign=1.){
    if(a.fraction==0.||b.fraction==0.)return true;
    const int e=a.exponent+b.exponent;if(e<low||e>high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    sum.add(fa,fb,sign,false);return true;
}
bool expansion(Sum sum,std::vector<Scaled>& parts){
    parts.clear();constexpr std::size_t cap=static_cast<std::size_t>((limit-base)/(digits-1)+4);
    for(std::size_t i=0;i<cap;++i){auto s=sum;const auto a=s.finish_scaled();if(a.fraction==0.)return true;
        parts.push_back(a);if(!add_scaled(sum,a,split(1.),-1.))return false;}
    return false;
}
template<class Emit> std::optional<Scaled> reduce3(Emit emit){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,Scaled c){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;const int e=a.exponent+b.exponent+c.exponent;
        lo=std::min(lo,e);hi=std::max(hi,e);});
    if(lo>hi)return Scaled{};
    const int smin=hi-high,smax=lo-low;if(smin>smax)return std::nullopt;
    const int shift=std::min(std::max(0,smin),smax);Sum sum;
    emit([&](Scaled a,Scaled b,Scaled c){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent+c.exponent-shift;fb.exponent+=b.exponent;
        sum.add(fa,fb,c.fraction,false);});
    return shifted(sum.finish_scaled(),shift);
}
std::optional<Scaled> subtract(Scaled a,Scaled b){
    if(a.fraction==0.){b.fraction=-b.fraction;return b;}
    if(b.fraction==0.)return a;
    // At a gap greater than precision+two bits, the smaller term cannot
    // change the rounded larger fraction. Avoid an unnecessary wide rebase.
    if(a.exponent-b.exponent>digits+2)return a;
    if(b.exponent-a.exponent>digits+2){b.fraction=-b.fraction;return b;}
    return reduce3([&](auto add){add(a,split(1.),split(1.));add(b,split(1.),split(-1.));});
}
// A rounded numerator divided by an integer can double-round. Test
// the exact signed remainder against the midpoint to its adjacent scaled
// binary64 significand, retaining the normalized exponent even when the
// physical quotient is outside binary64. Nearest/even ties are explicit.
template<class Remainder> std::optional<Scaled> rounded_ratio(Scaled numerator,Scaled den1,Scaled den2,Remainder remainder){
    if(numerator.fraction==0.)return Scaled{};
    Scaled a=div(div(numerator,den1),den2);
    for(int attempt=0;attempt<5;++attempt){
        const auto r=remainder(a,Scaled{});if(!r)return std::nullopt;
        if(r->fraction==0.)return a;
        const double direction=r->fraction>0.?std::numeric_limits<double>::infinity():-std::numeric_limits<double>::infinity();
        const auto next=shifted(split(std::nextafter(a.fraction,direction)),a.exponent);
        const auto step=subtract(next,a);if(!step)return std::nullopt;
        const auto midpoint=remainder(a,shifted(*step,-1));if(!midpoint)return std::nullopt;
        const auto mantissa=static_cast<std::uint64_t>(std::scalbn(std::abs(a.fraction),digits));
        const bool odd=(mantissa&1U)!=0;
        const bool advance=r->fraction>0.?midpoint->fraction>0.:midpoint->fraction<0.;
        if(advance||(midpoint->fraction==0.&&odd)){a=next;continue;}
        return a;
    }
    return std::nullopt;
}
struct Positive{
    double sum{},correction{};int exponent{};
    void add(Scaled a){if(a.fraction==0.)return;if(sum==0.)exponent=a.exponent;
        if(a.exponent>exponent){sum=std::scalbn(sum,exponent-a.exponent);correction=std::scalbn(correction,exponent-a.exponent);exponent=a.exponent;}
        const double x=std::scalbn(a.fraction,a.exponent-exponent),next=sum+x;
        correction+=(sum>=x)?(sum-next)+x:(x-next)+sum;sum=next;}
    void square(Scaled a){add(mul(a,a));}
    Scaled total()const{return shifted(split(sum+correction),exponent);}
};
std::size_t slot(Index j,Index k,Index p){return static_cast<std::size_t>(j)+static_cast<std::size_t>(p)*static_cast<std::size_t>(k);}
void require_entries(Index n,Index p,std::size_t cap){
    if(n<0||p<0||(p!=0&&static_cast<std::size_t>(n)>cap/static_cast<std::size_t>(p)))throw std::length_error("Covariance shrinkage workspace exceeds entry limit");
}
struct Centered{
    Matrix gram;std::vector<int> exponents;
    std::vector<bool> exact_column;
};
Centered centered_gram(const Matrix& x,const Vector& mean,bool known,Index nu){
    const Index n=x.rows(),p=x.cols();Centered c;Matrix z(n,p);c.exponents.resize(static_cast<std::size_t>(p));c.exact_column.assign(static_cast<std::size_t>(p),false);
    for(Index j=0;j<p;++j){
        const double peak=std::max(x.col(j).cwiseAbs().maxCoeff(),known?std::abs(mean(j)):0.);
        const int e=peak==0.?0:split(peak).exponent;c.exponents[j]=e;
        const double shift=std::scalbn(1.,-e);
        if(std::isnormal(shift))z.col(j)=x.col(j)*shift;
        else for(Index i=0;i<n;++i)z(i,j)=std::scalbn(x(i,j),-e);
        for(Index i=0;i<n;++i)if(x(i,j)!=0.&&(z(i,j)==0.||std::scalbn(z(i,j),e)!=x(i,j)||std::abs(z(i,j))<0x1p-40)){
            c.exact_column[j]=true;break;
        }
        const double origin=known?std::scalbn(mean(j),-e):z(0,j);
        if(known&&mean(j)!=0.&&(origin==0.||std::scalbn(origin,e)!=mean(j)||std::abs(origin)<0x1p-40))c.exact_column[j]=true;
        if(c.exact_column[j]){z.col(j).setZero();continue;}
        z.col(j).array()-=origin;
        if(!known){
            // Offset-centering avoids erasing variations near a large mean.
            double sum=0.,correction=0.;
            for(Index i=0;i<n;++i){const double v=z(i,j),next=sum+v;correction+=(std::abs(sum)>=std::abs(v))?(sum-next)+v:(v-next)+sum;sum=next;}
            z.col(j).array()-=(sum+correction)/static_cast<double>(n);
        }
    }
    c.gram.resize(p,p);c.gram.noalias()=z.transpose()*z;c.gram/=static_cast<double>(nu);
    return c;
}
std::optional<Scaled> exact_covariance(const Matrix& x,const Vector& mean,bool known,Index nu,Index j,Index k,
    const std::vector<std::vector<Scaled>>& parts){
    const Index n=x.rows();const auto count=split(static_cast<double>(n));
    // Known mean: raw exact expanded centered products.
    // Unknown mean: N*sum(x_j*x_k)-sum(x_j)*sum(x_k), with both
    // exact column sums split into dyadic components before multiplication.
    const auto emit=[&](auto add){
        if(known){
            for(Index i=0;i<n;++i){
                add(split(x(i,j)),split(x(i,k)),split(1.));
                add(split(-mean(j)),split(x(i,k)),split(1.));
                add(split(x(i,j)),split(-mean(k)),split(1.));
            }
            add(split(mean(j)),split(mean(k)),count);
        }else{
            for(Index i=0;i<n;++i)add(split(x(i,j)),split(x(i,k)),count);
            for(const auto a:parts[j])for(const auto b:parts[k])add(a,b,split(-1.));
        }
    };
    // The numerator's original range scan determines whether the exact
    // integer sum can be retained in the unshifted accumulator domain.
    // Keep its positive and negative magnitudes, not a rounded subtotal.
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,Scaled c){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        const int e=a.exponent+b.exponent+c.exponent;lo=std::min(lo,e);hi=std::max(hi,e);});
    const bool reusable=lo<=hi&&lo>=low&&hi<=high;
    const auto append_unshifted=[](Sum& sum,Scaled a,Scaled b,Scaled c){
        if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
        fa.exponent+=a.exponent+c.exponent;fb.exponent+=b.exponent;
        sum.add(fa,fb,c.fraction,false);
    };
    Sum numerator;
    std::optional<Scaled> value;
    if(lo>hi)value=Scaled{};
    else if(reusable){
        emit([&](Scaled a,Scaled b,Scaled c){append_unshifted(numerator,a,b,c);});
        auto copy=numerator;value=copy.finish_scaled();
    }else value=reduce3(emit);
    if(!value)return std::nullopt;
    const auto d1=known?split(1.):count,d2=split(static_cast<double>(nu));
    return rounded_ratio(*value,d1,d2,[&](Scaled candidate,Scaled midpoint)->std::optional<Scaled>{
        auto negative=d2;negative.fraction=-negative.fraction;
        const auto unshifted=[&](Scaled a){
            if(a.fraction==0.||d1.fraction==0.||negative.fraction==0.)return true;
            const int e=a.exponent+d1.exponent+negative.exponent;
            return e>=low&&e<=high;
        };
        // If both additional products fit the same original interval,
        // the complete remainder's range scan also selects shift zero.
        // Append exactly the same signed products in their original order.
        if(reusable&&unshifted(candidate)&&unshifted(midpoint)){
            auto remainder=numerator;
            append_unshifted(remainder,candidate,d1,negative);
            append_unshifted(remainder,midpoint,d1,negative);
            return remainder.finish_scaled();
        }
        // A nonzero rebase or uncertified term keeps the original complete
        // reducer and every existing range and rounding decision.
        return reduce3([&](auto add){emit(add);
            add(candidate,d1,negative);add(midpoint,d1,negative);});
    });
}
// Near alpha=1, rounded numerator/denominator totals can compare
// equal although a strict positive retention remains. Multiplying the
// original ratio difference by p eliminates its fractional coefficients:
// p*(D-N) = p^2*nu*tr(C^2) - [p*(nu+p+1)-2]*tr(C)^2.
// Use signed products of the computed represented scaled covariance
// entries, not the previously rounded trace/anisotropy totals.
std::optional<Scaled> exact_cap_difference(const std::vector<Scaled>& C,Index p,Index nu){
    constexpr std::uint64_t cap=std::uint64_t{1}<<53;
    const auto P=static_cast<std::uint64_t>(p),N=static_cast<std::uint64_t>(nu);
    if(P>cap/P||N>cap/(P*P)||N>=cap-P)return std::nullopt;
    const auto q=P*P*N,s=N+P+1;
    if(P>cap/s)return std::nullopt;
    const auto t=P*s-2;
    const auto cq=split(static_cast<double>(q)),ct=split(-static_cast<double>(t));
    return reduce3([&](auto add){
        for(Index j=0;j<p;++j){const auto d=C[slot(j,j,p)];
            add(d,d,cq);add(d,d,ct);
            for(Index k=0;k<j;++k){
                const auto a=C[slot(j,k,p)],b=C[slot(k,k,p)];
                add(a,a,shifted(cq,1));add(d,b,shifted(ct,1));
            }
        }
    });
}
void materialize(Scaled a,Index j,Index k,Matrix& values,Matrix& fractions,Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic>& exponents,bool& representable){
    const double x=val(a);values(j,k)=values(k,j)=x;fractions(j,k)=fractions(k,j)=a.fraction;exponents(j,k)=exponents(k,j)=a.exponent;
    representable&=std::isfinite(x)&&(a.fraction==0.||x!=0.);
}
} // namespace

CovarianceShrinkageResult estimate_covariance_shrinkage(const Matrix& x,const CovarianceShrinkageOptions& o){
    const Index n=x.rows(),p=x.cols();const bool known=o.known_mean.size()!=0;
    if(n<=0||p<=0||(!known&&n<2)||!x.allFinite()||(known&&(o.known_mean.size()!=p||!o.known_mean.allFinite()))||
        (o.method!=CovarianceShrinkageMethod::oracle_approximating&&o.method!=CovarianceShrinkageMethod::fixed)||
        !std::isfinite(o.fixed_intensity)||o.fixed_intensity<0.||o.fixed_intensity>1.||
        o.maximum_workspace_entries==0||o.maximum_covariance_entries==0)
        throw std::invalid_argument("Invalid covariance shrinkage observations, mean or options");
    const Vector scales=o.variable_scales.size()?o.variable_scales:Vector::Ones(p);
    if(scales.size()!=p||!scales.allFinite()||(scales.array()<=0.).any())throw std::invalid_argument("Invalid covariance shrinkage variable scales");
    require_entries(n,p,o.maximum_workspace_entries);require_entries(p,p,o.maximum_covariance_entries);
    CovarianceShrinkageResult out;out.observations=n;out.degrees_of_freedom=known?n:n-1;out.mean_known=known;
    const Index nu=out.degrees_of_freedom;out.mean.resize(p);out.mean_fractions.resize(p);out.mean_exponents.resize(p);out.mean_representable=true;
    std::vector<Sum> sums(known?0U:static_cast<std::size_t>(p));
    std::vector<std::vector<Scaled>> parts(static_cast<std::size_t>(p));std::vector<bool> expanded(static_cast<std::size_t>(p),false);
    const bool compress_mean=!known&&n>=16&&std::numeric_limits<double>::is_iec559&&
        std::numeric_limits<double>::has_denorm==std::denorm_present&&std::fegetround()==FE_TONEAREST;
    for(Index j=0;j<p;++j){
        Scaled v;
        if(known)v=split(o.known_mean(j));
        else{
            if(!compress_mean||!compressed_column_sum(x,j,sums[j]))
                for(Index i=0;i<n;++i)raw(sums[j],x(i,j),1.);
            auto s=sums[j];const auto count=split(static_cast<double>(n));
            const auto m=rounded_ratio(s.finish_scaled(),count,split(1.),[&](Scaled candidate,Scaled midpoint)->std::optional<Scaled>{
                auto remainder=sums[j];
                if(!add_scaled(remainder,candidate,count,-1.)||!add_scaled(remainder,midpoint,count,-1.))return std::nullopt;
                return remainder.finish_scaled();
            });
            if(!m){out.message="Exact mean quotient range unresolved";return out;}v=*m;
        }
        out.mean(j)=known?o.known_mean(j):std::clamp(val(v),x.col(j).minCoeff(),x.col(j).maxCoeff());
        out.mean_fractions(j)=v.fraction;out.mean_exponents(j)=v.exponent;
        out.mean_representable&=std::isfinite(out.mean(j))&&(v.fraction==0.||out.mean(j)!=0.);
    }
    Centered c;
    if(!o.force_exact_covariance)c=centered_gram(x,out.mean,known,nu);
    const auto count=static_cast<std::size_t>(p)*static_cast<std::size_t>(p);
    std::vector<Scaled> physical(count),standard(count),shrunk_standard(count);
    Positive trace,frob,anisotropy;
    for(Index j=0;j<p;++j)for(Index k=0;k<=j;++k){
        bool exact=o.force_exact_covariance;
        if(!exact){
            exact=c.exact_column[j]||c.exact_column[k];
            if(!exact&&j!=k&&c.gram(j,j)>0.&&c.gram(k,k)>0.){
                const double bound=std::sqrt(c.gram(j,j))*std::sqrt(c.gram(k,k));
                exact=std::abs(c.gram(j,k))<=64.*eps*(n+2)*bound;
            }
        }
        Scaled v;
        if(exact){
            if(out.exact_pairs>=o.maximum_exact_pairs){out.status=NumericalStatus::max_iterations;out.message="Exact centered covariance pair budget exhausted";return out;}
            if(!known)for(Index col:{j,k})if(!expanded[col]){
                if(!expansion(sums[col],parts[col])){out.message="Exact centered column sum range unresolved";return out;}
                expanded[col]=true;
            }
            ++out.exact_pairs;const auto a=exact_covariance(x,out.mean,known,nu,j,k,parts);
            if(!a){out.message="Exact original centered covariance range unresolved";return out;}
            v=*a;
        }else{++out.fast_pairs;v=shifted(split(c.gram(j,k)),c.exponents[j]+c.exponents[k]);}
        if(j==k&&v.fraction<0.){out.message="Computed empirical variance is negative";return out;}
        physical[slot(j,k,p)]=physical[slot(k,j,p)]=v;
        const auto z=div(div(v,split(scales(j))),split(scales(k)));standard[slot(j,k,p)]=standard[slot(k,j,p)]=z;
        if(j==k){trace.add(z);frob.square(z);}
        else{frob.add(shifted(mul(z,z),1));anisotropy.add(shifted(mul(z,z),1));}
    }
    // tr(C^2)-tr(C)^2/p = (sum_{i<j}(Cii-Cjj)^2)/p +
    // 2*sum_{i<j}Cij^2: no subtractive near-spherical cancellation.
    const auto np=split(static_cast<double>(p));
    for(Index j=0;j<p;++j)for(Index k=0;k<j;++k){
        const auto d=subtract(standard[slot(j,j,p)],standard[slot(k,k,p)]);
        if(!d){out.message="Scaled covariance anisotropy range unresolved";return out;}
        anisotropy.add(div(mul(*d,*d),np));
    }
    const auto T=trace.total(),Q=frob.total(),A=anisotropy.total(),target=div(T,np);
    out.target_variance=quantity(target);out.anisotropy=quantity(A);out.zero_variance=T.fraction==0.;
    Scaled intensity,retention;
    if(o.method==CovarianceShrinkageMethod::fixed){
        intensity=split(o.fixed_intensity);const auto a=subtract(split(1.),intensity);
        if(!a){out.message="Fixed shrinkage complement unresolved";return out;}retention=*a;
    }else if(p==1||A.fraction==0.||T.fraction==0.){
        intensity=split(1.);retention={};
    }else{
        // Multiply original OAS numerator and denominator by p, so p=2
        // has exactly zero coefficient on the first numerator term.
        Positive numerator;numerator.add(mul(split(static_cast<double>(p-2)),Q));numerator.add(mul(np,mul(T,T)));
        const auto v=numerator.total(),den=mul(split(static_cast<double>(p)*(static_cast<double>(nu)+1.)-2.),A);
        if(den.fraction<=0.||v.fraction<=0.){out.message="OAS positive shrinkage ratio unresolved";return out;}
        const auto remain=subtract(den,v);
        if(!remain){out.message="OAS retention comparison unresolved";return out;}
        const auto magnitude=compare(v,den)>=0?v:den;
        const bool near_cap=compare(*remain,mul(magnitude,split(128.*eps*(p+2))))<=0;
        if(near_cap){
            out.exact_oas_cap_check=true;const auto exact=exact_cap_difference(standard,p,nu);
            if(!exact){out.message="Exact OAS cap sign/range unresolved";return out;}
            if(exact->fraction<=0.){intensity=split(1.);retention={};}
            else{
                retention=div(*exact,mul(np,den));
                const auto a=subtract(split(1.),retention);
                if(!a||a->fraction<=0.){out.message="Exact OAS retention range unresolved";return out;}
                intensity=*a;
            }
        }else if(remain->fraction<=0.){intensity=split(1.);retention={};}
        else{intensity=div(v,den);retention=div(*remain,den);}
    }
    out.intensity=val(intensity);out.retention=quantity(retention);
    out.empirical_covariance.resize(p,p);out.empirical_fractions.resize(p,p);out.empirical_exponents.resize(p,p);out.empirical_covariance_representable=true;
    out.covariance.resize(p,p);out.covariance_fractions.resize(p,p);out.covariance_exponents.resize(p,p);out.covariance_representable=true;
    const auto isotropic=mul(intensity,target);int hi=std::numeric_limits<int>::min();
    for(Index j=0;j<p;++j)for(Index k=0;k<=j;++k){
        const auto v=physical[slot(j,k,p)];materialize(v,j,k,out.empirical_covariance,out.empirical_fractions,out.empirical_exponents,out.empirical_covariance_representable);
        Scaled z=mul(retention,standard[slot(j,k,p)]),q=mul(retention,v);
        if(p==1){z=standard[slot(j,k,p)];q=v;} // the target is exactly the same scalar covariance
        else if(j==k){
            Positive zs,qs;zs.add(z);zs.add(isotropic);qs.add(q);qs.add(mul(mul(isotropic,split(scales(j))),split(scales(j))));
            z=zs.total();q=qs.total();
        }
        shrunk_standard[slot(j,k,p)]=shrunk_standard[slot(k,j,p)]=z;
        if(z.fraction!=0.)hi=std::max(hi,z.exponent);
        materialize(q,j,k,out.covariance,out.covariance_fractions,out.covariance_exponents,out.covariance_representable);
    }
    // A common even exponent leaves a convenient factored physical unit
    // for the root. No zero/underflowed nonzero normalized entry is silently
    // erased merely to obtain a Cholesky factor.
    int e=hi==std::numeric_limits<int>::min()?0:hi;if(e%2!=0)++e;
    out.covariance_binary_exponent=e;out.normalized_covariance.resize(p,p);out.normalized_covariance_available=true;
    for(Index j=0;j<p;++j)for(Index k=0;k<=j;++k){
        const auto z=shifted(shrunk_standard[slot(j,k,p)],-e);const double v=val(z);
        out.normalized_covariance(j,k)=out.normalized_covariance(k,j)=v;
        out.normalized_covariance_available&=std::isfinite(v)&&(z.fraction==0.||(v!=0.&&std::scalbn(v,-z.exponent)==z.fraction));
    }
    if(!out.normalized_covariance_available){out.normalized_covariance.resize(0,0);out.message="Common scaled covariance materialization unresolved; scaled physical entries remain available";}
    if(o.compute_root&&out.normalized_covariance_available&&!out.zero_variance){
        ++out.root_factorizations;Eigen::LLT<Matrix> factor(out.normalized_covariance);
        if(detail::covariance_boundary::resolved_covariance_pivots(factor,out.normalized_covariance.diagonal())){
            out.normalized_root=factor.matrixL();out.positive_definite_verified=out.normalized_root.allFinite();
            if(out.positive_definite_verified){out.physical_root.resize(p,p);out.physical_root_representable=true;
                for(Index j=0;j<p;++j)for(Index k=0;k<p;++k){
                    const auto v=shifted(mul(split(out.normalized_root(j,k)),split(scales(j))),e/2);
                    out.physical_root(j,k)=val(v);out.physical_root_representable&=std::isfinite(out.physical_root(j,k))&&(v.fraction==0.||out.physical_root(j,k)!=0.);
                }
            }
        }
        if(!out.positive_definite_verified)out.message="Strict numerical SPD root unresolved; covariance estimate retained without flooring";
    }
    out.status=NumericalStatus::success;return out;
}

} // namespace control_library

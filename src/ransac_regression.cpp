#include <control_library/ransac_regression.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/QR>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Sum = detail::QuadraticCostAccumulator;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tiny = std::numeric_limits<double>::denorm_min();

struct Scales {
    Vector fractions;
    std::vector<int> exponents;
    Vector threshold_products;
    Vector threshold_reciprocals;
    double threshold_fraction{};
    int threshold_exponent{};
};
Scales make_scales(const Vector& scale, double threshold) {
    Scales s{Vector(scale.size()), std::vector<int>(static_cast<std::size_t>(scale.size())),
             threshold*scale,Vector::Zero(scale.size()),0.,0};
    s.threshold_fraction = std::frexp(threshold,&s.threshold_exponent);
    for (Eigen::Index i=0;i<scale.size();++i) {
        s.fractions(i)=std::frexp(scale(i),&s.exponents[static_cast<std::size_t>(i)]);
        const double t=s.threshold_products(i);
        if(t>=0x1p-510 && t<=0x1p510)s.threshold_reciprocals(i)=1./t;
    }
    return s;
}

enum class FitState { valid, rank_deficient, numerical_failure };
struct Fit {
    FitState state{FitState::numerical_failure};
    Vector coefficients;
    Eigen::Index rank{0};
};

// Fit selected rows in standardized residual units with power-of-two column
// equilibration. Separate mantissas/exponents avoid overflowing A_i/scale_i
// or an unrepresentable inverse column scale. Rank is checked on this matrix.
Fit fit_rows(const Matrix& A,const Vector& y,const Scales& scale,
             const std::vector<Eigen::Index>& rows,double rank_tolerance) {
    const Eigen::Index p=A.cols(), m=static_cast<Eigen::Index>(rows.size());
    if (m<p) return {FitState::rank_deficient,{},0};
    Matrix B=Matrix::Zero(m,p);
    Vector q=Vector::Zero(m);
    std::vector<int> column_exponents(static_cast<std::size_t>(p));
    for (Eigen::Index j=0;j<p;++j) {
        int exponent=-4096;
        for (const auto i:rows) {
            if (A(i,j)==0.) continue;
            int ae=0;std::frexp(A(i,j),&ae);
            exponent=std::max(exponent,ae-scale.exponents[static_cast<std::size_t>(i)]);
        }
        if (exponent==-4096) exponent=0;
        column_exponents[static_cast<std::size_t>(j)]=exponent;
        for (Eigen::Index k=0;k<m;++k) {
            const auto i=rows[static_cast<std::size_t>(k)];
            if (A(i,j)==0.) continue;
            int ae=0;const double af=std::frexp(A(i,j),&ae);
            const double b=std::scalbn(af/scale.fractions(i),
                           ae-scale.exponents[static_cast<std::size_t>(i)]-exponent);
            if (b==0.||!std::isfinite(b)) return {};
            B(k,j)=b;
        }
    }
    int response_exponent=-4096;
    for (const auto i:rows) {
        if (y(i)==0.) continue;
        int ye=0;std::frexp(y(i),&ye);
        response_exponent=std::max(response_exponent,ye-scale.exponents[static_cast<std::size_t>(i)]);
    }
    if (response_exponent==-4096) response_exponent=0;
    for (Eigen::Index k=0;k<m;++k) {
        const auto i=rows[static_cast<std::size_t>(k)];
        if (y(i)==0.) continue;
        int ye=0;const double yf=std::frexp(y(i),&ye);
        const double b=std::scalbn(yf/scale.fractions(i),
                       ye-scale.exponents[static_cast<std::size_t>(i)]-response_exponent);
        if (b==0.||!std::isfinite(b)) return {};
        q(k)=b;
    }
    Eigen::ColPivHouseholderQR<Matrix> qr(B);
    qr.setThreshold(rank_tolerance);
    const Eigen::Index rank=qr.rank();
    if (rank<p) return {FitState::rank_deficient,{},rank};
    const Vector z=qr.solve(q);
    if (!z.allFinite()) return {};
    const Vector defect=B*z-q;
    const Vector stationary=B.transpose()*defect;
    const double bnorm=B.norm();
    const double bound=256.*eps*static_cast<double>(std::max(m,p))*bnorm*(bnorm*z.norm()+q.norm());
    if (!defect.allFinite()||!stationary.allFinite()||!std::isfinite(bound)||stationary.norm()>bound) return {};
    Vector coefficients(p);
    for (Eigen::Index j=0;j<p;++j) {
        coefficients(j)=std::scalbn(z(j),response_exponent-column_exponents[static_cast<std::size_t>(j)]);
        if (!std::isfinite(coefficients(j))||(z(j)!=0.&&coefficients(j)==0.)) return {};
    }
    return {FitState::valid,std::move(coefficients),rank};
}

void add_residual(Sum& sum,const Matrix& A,const Vector& y,const Vector& beta,Eigen::Index i,double sign) {
    for (Eigen::Index j=0;j<A.cols();++j) sum.add(Sum::split(A(i,j)),Sum::split(beta(j)),sign,false);
    sum.add(Sum::split(y(i)),Sum::split(1.),-sign,false);
}

bool odd_ratio(double x) {
    if(x<std::numeric_limits<double>::min()) return (static_cast<std::uint64_t>(x/tiny)&1U)!=0;
    int exponent=0;const double f=std::frexp(x,&exponent);
    return (static_cast<std::uint64_t>(std::scalbn(f,std::numeric_limits<double>::digits))&1U)!=0;
}
// A short exact expansion often resolves normalized ratios without a full
// integer midpoint replay. FastTwoSum and FMA give error-free decompositions
// in the guarded exponent range. If a third nonzero component would be
// needed, use the general signed binary accumulator instead.
double addition_error(double a,double b,double rounded) {
    return std::abs(a)>=std::abs(b)?b-(rounded-a):a-(rounded-b);
}
struct Twofold {
    double hi{},lo{};
    bool add(double v) {
        const double s=hi+v;
        if(!std::isfinite(s))return false;
        const double e=addition_error(hi,v,s);
        const double l=lo+e;
        if(!std::isfinite(l)||addition_error(lo,e,l)!=0.)return false;
        hi=s;lo=l;return true;
    }
    bool add_product(double a,double b) {
        if(a==0.||b==0.)return true;
        const double p=a*b;
        // A binary64 product has at most 106 significand bits. Within this
        // range its FMA rounding error is exactly representable, including
        // when the operands have very different magnitudes.
        if(!(std::abs(p)>=0x1p-510 && std::abs(p)<=0x1p510))return false;
        return add(p)&&add(std::fma(a,b,-p));
    }
};
std::optional<double> short_exact_ratio(const Matrix& A,const Vector& y,const Vector& beta,
                                       double scale,double threshold,double t,Eigen::Index i) {
    if(!(t>=0x1p-510 && t<=0x1p510)||std::fma(scale,threshold,-t)!=0.)return std::nullopt;
    Twofold r{-y(i),0.};
    for(Eigen::Index j=0;j<A.cols();++j)
        if(!r.add_product(A(i,j),beta(j)))return std::nullopt;
    const double residual=r.hi+r.lo;
    if(!std::isfinite(residual))return std::nullopt;
    const double residual_error=addition_error(r.hi,r.lo,residual);
    // Outside the rounded threshold, or on its upward exact-residual side,
    // membership is definitively false. The negative sentinel means a
    // certified outlier; nullopt means replay the more general exact path.
    if(std::abs(residual)>t || (std::abs(residual)==t &&
       (residual<0.?-residual_error:residual_error)>0.))return -1.;
    double ratio=std::clamp(std::abs(residual)/t,0.,1.);
    if(residual_error==0.)return ratio;
    if(residual<0.){r.hi=-r.hi;r.lo=-r.lo;}
    // Compare the exact twofold numerator against just the midpoint in the
    // direction of the quotient defect. A half-gap must itself be exactly
    // representable: use the general accumulator in the very small range.
    if(ratio<0x1p-510)return std::nullopt;
    for(int attempt=0;attempt<4;++attempt) {
        auto d=r;
        if(!d.add_product(t,-ratio))return std::nullopt;
        const double defect=d.hi+d.lo;
        if(!std::isfinite(defect))return std::nullopt;
        if(defect==0.)return ratio;
        const double next=std::nextafter(ratio,defect>0.?inf:0.);
        if((defect>0.&&ratio==1.)||next==ratio)return ratio;
        const double gap=(next-ratio)*.5;
        if(!d.add_product(t,-gap))return std::nullopt;
        const double comparison=d.hi+d.lo;
        if(!std::isfinite(comparison))return std::nullopt;
        if((defect>0.?comparison>0.:comparison<0.) || (comparison==0.&&odd_ratio(ratio))) {
            ratio=next;continue;
        }
        return ratio;
    }
    return std::nullopt;
}

// Return a normalized residual magnitude for a certified inlier, or nullopt
// if outside. Approximate scores away from classification error bounds are
// cheap; ambiguous/overflowing residuals and thresholds use signed binary sums.
struct InlierScore { double ratio{},error{}; };
InlierScore inlier_ratio(const Matrix& A,const Vector& y,const Vector& beta,const Vector& raw_scale,
                                    const Scales& scale,double threshold,Eigen::Index i,double prediction,
                                    double magnitude) {
    const double r=prediction-y(i), t=scale.threshold_products(i), n=static_cast<double>(A.cols());
    const double factor=(8.*n+16.)*eps;
    const double error=factor<.125?factor*(magnitude+std::abs(y(i)))+(4.*n+16.)*tiny:inf;
    const double margin=std::abs(r)-t;
    const double bound=error+16.*eps*(std::abs(r)+std::abs(t))+16.*tiny;
    if (std::isfinite(margin)&&std::isfinite(bound)&&t>=std::numeric_limits<double>::min()) {
        if (margin>bound) return {-1.,0.};
        if (margin < -bound && std::abs(r)>4.*error) {
            const double reciprocal=scale.threshold_reciprocals(i);
            // A rounded normal reciprocal saves per-hypothesis division.
            // Its extra rounding is covered by the same conservative bound;
            // this path does not certify the returned diagnostic ratios.
            const double ratio=std::min(1.,reciprocal>0.?std::abs(r)*reciprocal:std::abs(r)/t);
            const double e=reciprocal>0.?error*reciprocal:error/t;
            // Bound the score's uncertainty from the dot/subtraction error,
            // rounded normal threshold product, and quotient rounding. The
            // fast path only enters here for a finite nonzero well-separated
            // threshold, so this ratio error cannot overflow.
            return InlierScore{ratio,std::min(1.,2.*e+32.*eps*ratio+4.*tiny)};
        }
    }
    if(auto ratio=short_exact_ratio(A,y,beta,raw_scale(i),threshold,t,i)) {
        if(*ratio<0.)return {-1.,0.};
        return InlierScore{*ratio,0.};
    }
    Sum residual;
    add_residual(residual,A,y,beta,i,1.);
    const auto exact=residual.finish_scaled();
    if (exact.fraction==0.) return InlierScore{0.,0.};
    const double sign=std::signbit(exact.fraction)?-1.:1.;
    Sum comparison;
    add_residual(comparison,A,y,beta,i,sign);
    comparison.add(Sum::split(raw_scale(i)),Sum::split(threshold),-1.,false);
    if (comparison.finish_scaled().fraction>0.) return {-1.,0.};
    const double ratio=std::scalbn(std::abs(exact.fraction)/(scale.fractions(i)*scale.threshold_fraction),
                                  exact.exponent-scale.exponents[static_cast<std::size_t>(i)]-scale.threshold_exponent);
    const double rounded=std::clamp(ratio,0.,1.);
    // The signed binary residual is first rounded to a scaled significand;
    // subsequent divisor multiplication/division can add a few ulps.
    return InlierScore{rounded,8.*eps*rounded+4.*tiny};
}

// A rare exact-score comparison (or final diagnostic) recomputes the signed
// binary residual, then rounds the nonnegative ratio to binary64 by comparing
// the exact numerator with its neighboring quotient midpoints. Ratios are
// in [0,1] because inlier membership was already certified. This eliminates
// both range and premature ratio-product rounding in the score reduction.
// A four-component floating expansion saves the general integer replay in
// typical multi-column final diagnostics where a twofold residual was too
// short. Each insertion is an error-free sum; growth beyond capacity or an
// uncertifiable leading sign is a reason to fall back, never truncate.
struct ShortExpansion {
    std::array<double,4> terms{};
    std::size_t count{};
    bool add(double value) {
        std::array<double,4> out{};
        std::size_t size=0;
        for(std::size_t j=0;j<count;++j) {
            const double sum=terms[j]+value;
            if(!std::isfinite(sum))return false;
            const double tail=addition_error(terms[j],value,sum);
            if(tail!=0.) {
                if(size==out.size())return false;
                out[size++]=tail;
            }
            value=sum;
        }
        if(value!=0.) {
            if(size==out.size())return false;
            out[size++]=value;
        }
        terms=out;count=size;return true;
    }
    bool add_product(double a,double b) {
        if(a==0.||b==0.)return true;
        const double product=a*b;
        if(!(std::abs(product)>=0x1p-510 && std::abs(product)<=0x1p510))return false;
        return add(product)&&add(std::fma(a,b,-product));
    }
    std::optional<int> sign() const {
        if(count==0)return 0;
        double tail=0.;
        for(std::size_t i=0;i+1<count;++i)tail+=std::abs(terms[i]);
        // At most three additions; the doubled bound covers their rounding.
        if(!(std::abs(terms[count-1])>2.*tail))return std::nullopt;
        return terms[count-1]<0.?-1:1;
    }
};
std::optional<double> expansion_ratio(const Matrix& A,const Vector& y,const Vector& beta,
                                      double scale,double threshold,double t,Eigen::Index i) {
    if(!(t>=0x1p-510 && t<=0x1p510)||std::fma(scale,threshold,-t)!=0.)return std::nullopt;
    ShortExpansion r;
    if(!r.add(-y(i)))return std::nullopt;
    for(Eigen::Index j=0;j<A.cols();++j)if(!r.add_product(A(i,j),beta(j)))return std::nullopt;
    auto sign=r.sign();if(!sign)return std::nullopt;
    if(*sign==0)return 0.;
    if(*sign<0)for(std::size_t j=0;j<r.count;++j)r.terms[j]=-r.terms[j];
    double ratio=std::clamp(r.terms[r.count-1]/t,0.,1.);
    if(r.count==1)return ratio;
    if(ratio<0x1p-510)return std::nullopt;
    // Inlier membership was established by the caller. The leading term
    // is only an initial guess; exact expansion signs decide every midpoint.
    for(int attempt=0;attempt<4;++attempt) {
        auto d=r;
        if(!d.add_product(t,-ratio))return std::nullopt;
        const auto defect=d.sign();if(!defect)return std::nullopt;
        if(*defect==0)return ratio;
        const double next=std::nextafter(ratio,*defect>0?inf:0.);
        if((*defect>0&&ratio==1.)||next==ratio)return ratio;
        if(!d.add_product(t,-.5*(next-ratio)))return std::nullopt;
        const auto cmp=d.sign();if(!cmp)return std::nullopt;
        if((*defect>0?*cmp>0:*cmp<0)||(*cmp==0&&odd_ratio(ratio))) {ratio=next;continue;}
        return ratio;
    }
    return std::nullopt;
}
double exact_ratio(const Matrix& A,const Vector& y,const Vector& beta,const Vector& raw_scale,
                   const Scales& scale,double threshold,Eigen::Index i) {
    if(auto ratio=short_exact_ratio(A,y,beta,raw_scale(i),threshold,scale.threshold_products(i),i);ratio && *ratio>=0.)return *ratio;
    if(auto ratio=expansion_ratio(A,y,beta,raw_scale(i),threshold,scale.threshold_products(i),i))return *ratio;
    Sum residual;add_residual(residual,A,y,beta,i,1.);
    auto copy=residual;const auto value=copy.finish_scaled();
    if(value.fraction==0.) return 0.;
    if(value.fraction<0.) {residual=Sum{};add_residual(residual,A,y,beta,i,-1.);}
    double ratio=std::clamp(std::scalbn(std::abs(value.fraction)/(scale.fractions(i)*scale.threshold_fraction),
                            value.exponent-scale.exponents[static_cast<std::size_t>(i)]-scale.threshold_exponent),0.,1.);
    const auto a=Sum::split(raw_scale(i)),b=Sum::split(threshold);
    for(int attempt=0;attempt<8;++attempt) {
        const double upper=std::nextafter(ratio,inf),lower=std::nextafter(ratio,-inf);
        const bool odd=odd_ratio(ratio);
        const auto compare=[&](double signed_gap){
            auto difference=residual;
            if(ratio!=0.)difference.add(a,b,-ratio,false);
            difference.add(a,b,-signed_gap,true);
            return difference.finish_scaled().fraction;
        };
        if(ratio<1.) {
            const double above=compare(upper-ratio);
            if(above>0.||(above==0.&&odd)){ratio=upper;continue;}
        }
        if(ratio>0.) {
            const double below=compare(lower-ratio);
            if(below<0.||(below==0.&&odd)){ratio=lower;continue;}
        }
        return ratio;
    }
    // The independently scaled initial quotient is at most a few ulps
    // away. Do not silently use an unresolved range-limited score.
    throw std::overflow_error("RANSAC normalized ratio rounding did not converge");
}

struct Candidate {
    Vector coefficients;
    std::vector<Eigen::Index> inliers;
    double cost{};
    double error{};
    // Lazily cache the expensive exact-residual ratios of near-tied best
    // hypotheses; subsequent comparisons and the final diagnostic reuse them.
    mutable std::optional<std::vector<double>> exact_ratios;
};
Candidate score(const Matrix& A,const Vector& y,Vector beta,const Vector& raw_scale,
                const Scales& scale,double threshold) {
    const Vector prediction=A*beta;
    const Vector magnitude=A.cwiseAbs()*beta.cwiseAbs();
    Candidate candidate{std::move(beta),{},0.,0.,std::nullopt};
    candidate.inliers.reserve(static_cast<std::size_t>(A.rows()));
    double compensation=0.;
    for (Eigen::Index i=0;i<A.rows();++i) {
        const auto r=inlier_ratio(A,y,candidate.coefficients,raw_scale,scale,threshold,i,prediction(i),magnitude(i));
        if(r.ratio>=0.) {
            candidate.inliers.push_back(i);
            const double v=r.ratio,e=r.error;
            const double squared=v*v;
            const double term=squared-compensation;
            const double update=candidate.cost+term;
            compensation=(update-candidate.cost)-term;
            candidate.cost=update;
            // A conservative squared-error perturbation plus ordinary
            // product rounding. The comparison inflates this accumulated
            // bound; only candidates whose intervals overlap need replay.
            if(v!=0.||e!=0.)candidate.error+=e*(2.*v+e)+8.*eps*squared+4.*tiny;
        }
    }
    return candidate;
}
const std::vector<double>& exact_ratios(const Candidate& candidate,const Matrix& A,const Vector& y,
                                       const Vector& raw_scale,const Scales& scale,double threshold) {
    if(!candidate.exact_ratios) {
        auto& ratios=candidate.exact_ratios.emplace();
        ratios.reserve(candidate.inliers.size());
        for(const auto i:candidate.inliers)
            ratios.push_back(exact_ratio(A,y,candidate.coefficients,raw_scale,scale,threshold,i));
    }
    return *candidate.exact_ratios;
}

void add_ratios(Sum& sum,const std::vector<double>& ratios,double sign) {
    for(double ratio:ratios)if(ratio!=0.) {
        const auto term=Sum::split(ratio);
        sum.add(term,term,sign,false);
    }
}
void add_integer_count(Sum& sum,std::size_t count,double sign) {
    const auto one=Sum::split(1.);
    const auto n=static_cast<std::uint64_t>(count);
    // Each 32-bit component is exactly representable even when the row
    // count exceeds the integer precision of a single double.
    if((n&0xffffffffULL)!=0)
        sum.add(Sum::split(static_cast<double>(n&0xffffffffULL)),one,sign,false);
    if((n>>32)!=0)
        sum.add(Sum::split(std::scalbn(static_cast<double>(n>>32),32)),one,sign,false);
}

int compare_cost(const Candidate& a,const Candidate& b,std::size_t n,bool truncated,
                 const Matrix& A,const Vector& y,const Vector& raw_scale,const Scales& scale,double threshold) {
    const double ac=a.cost+(truncated?static_cast<double>(n-a.inliers.size()):0.);
    const double bc=b.cost+(truncated?static_cast<double>(n-b.inliers.size()):0.);
    const double margin=ac-bc;
    const double bound=4.*(a.error+b.error)+64.*eps*(std::abs(ac)+std::abs(bc))+64.*tiny;
    if(margin < -bound)return -1;
    if(margin > bound)return 1;
    // Identical coefficients and membership have identical exact ratios.
    // Exact-fit zero-cost ties are also common, and require no replay.
    if(a.inliers==b.inliers && (a.coefficients.array()==b.coefficients.array()).all())return 0;
    if(a.cost==0.&&b.cost==0.&&a.error==0.&&b.error==0.) {
        if(!truncated||a.inliers.size()==b.inliers.size())return 0;
        return a.inliers.size()>b.inliers.size()?-1:1;
    }
    Sum difference;
    add_ratios(difference,exact_ratios(a,A,y,raw_scale,scale,threshold),1.);
    add_ratios(difference,exact_ratios(b,A,y,raw_scale,scale,threshold),-1.);
    if(truncated) {
        add_integer_count(difference,n-a.inliers.size(),1.);
        add_integer_count(difference,n-b.inliers.size(),-1.);
    }
    const double exact=difference.finish_scaled().fraction;
    return exact<0.?-1:exact>0.?1:0;
}

bool better(const Candidate& a,const Candidate& b,std::size_t n,std::size_t minimum,
            RansacRegressionScore mode,const Matrix& A,const Vector& y,const Vector& raw_scale,
            const Scales& scale,double threshold) {
    const bool ae=a.inliers.size()>=minimum, be=b.inliers.size()>=minimum;
    if (ae!=be) return ae;
    if (mode==RansacRegressionScore::truncated_squared) {
        const int cmp=compare_cost(a,b,n,true,A,y,raw_scale,scale,threshold);
        if(cmp!=0)return cmp<0;
        // Retain original deterministic fallback on a true exact score tie.
        return a.inliers.size()>b.inliers.size();
    }
    if(a.inliers.size()!=b.inliers.size())return a.inliers.size()>b.inliers.size();
    return compare_cost(a,b,n,false,A,y,raw_scale,scale,threshold)<0;
}

// Compute C(n,k) only when <= cap, eliminating exactly before multiplying.
std::optional<std::size_t> combinations(std::size_t n,std::size_t k,std::size_t cap) {
    k=std::min(k,n-k);
    std::size_t result=1;
    for (std::size_t i=1;i<=k;++i) {
        std::size_t numerator=n-k+i, denominator=i;
        const auto common=std::gcd(numerator,denominator);
        numerator/=common;denominator/=common;
        const auto second=std::gcd(result,denominator);
        result/=second;denominator/=second;
        if (denominator!=1||result>cap/numerator) return std::nullopt;
        result*=numerator;
    }
    return result<=cap?std::optional<std::size_t>(result):std::nullopt;
}
// For a sorted m-subset r[0]<...<r[m-1], sum C(r[i],i+1)
// is its unique colexicographic rank in [0,C(n,m)). The bounded table
// is addressed by this exact combinadic index, without hashes/collisions.
std::optional<std::size_t> subset_rank(const std::vector<Eigen::Index>& rows,std::size_t count) {
    if(count==0)return std::nullopt;
    if(rows.size()==1) {
        const auto rank=static_cast<std::size_t>(rows.front());
        return rank<count?std::optional<std::size_t>(rank):std::nullopt;
    }
    std::size_t rank=0;
    for(std::size_t i=0;i<rows.size();++i) {
        const auto row=static_cast<std::size_t>(rows[i]);
        if(row<i+1)continue; // C(row,i+1)=0.
        const auto term=combinations(row,i+1,count-1-rank);
        if(!term)return std::nullopt;
        rank+=*term;
    }
    return rank;
}
enum class CachedTrial:std::uint8_t {unknown,rank_rejection,numerical_rejection,valid_finalized};

void advance_combination(std::vector<Eigen::Index>& rows,Eigen::Index n) {
    const Eigen::Index m=static_cast<Eigen::Index>(rows.size());
    for (Eigen::Index i=m;i-- >0;) {
        if (rows[static_cast<std::size_t>(i)]<n-m+i) {
            ++rows[static_cast<std::size_t>(i)];
            for (Eigen::Index j=i+1;j<m;++j) rows[static_cast<std::size_t>(j)]=rows[static_cast<std::size_t>(j-1)]+1;
            return;
        }
    }
}
// Standard engine output and an explicit unbiased bounded-integer map avoid
// implementation-dependent std::uniform_int_distribution sample sequences.
std::size_t bounded(std::mt19937_64& engine,std::size_t n) {
    const auto bound=static_cast<std::uint64_t>(n);
    const std::uint64_t threshold=(std::uint64_t{0}-bound)%bound;
    std::uint64_t value;
    do {value=engine();} while (value<threshold);
    return static_cast<std::size_t>(value%bound);
}
void sample(std::mt19937_64& engine,std::vector<Eigen::Index>& pool,std::vector<Eigen::Index>& rows) {
    // Partial Fisher-Yates from any existing permutation is uniform. Reusing
    // the pool avoids a full O(n) initialization for each new draw.
    for (std::size_t i=0;i<rows.size();++i) {
        const std::size_t j=i+bounded(engine,pool.size()-i);
        std::swap(pool[i],pool[j]);rows[i]=pool[i];
    }
    std::sort(rows.begin(),rows.end());
}
std::size_t adaptive_limit(std::size_t n,std::size_t k,std::size_t m,double confidence,std::size_t current) {
    if (k<m) return current;
    long double probability=1.;
    for (std::size_t j=0;j<m;++j) probability*=static_cast<long double>(k-j)/static_cast<long double>(n-j);
    if (probability>=1.) return 1;
    if (!(probability>0.)) return current;
    const long double trials=std::ceil(std::log1p(-static_cast<long double>(confidence))/std::log1p(-probability));
    if (!(trials>0.)||trials>=static_cast<long double>(current)) return current;
    return static_cast<std::size_t>(trials);
}

bool valid_options(const RansacRegressionOptions& options,Eigen::Index rows) {
    return options.maximum_trials>0&&(options.score==RansacRegressionScore::maximum_consensus||
           options.score==RansacRegressionScore::truncated_squared)&&std::isfinite(options.inlier_threshold)&&options.inlier_threshold>0.&&
           std::isfinite(options.rank_tolerance)&&options.rank_tolerance>=0.&&options.rank_tolerance<1.&&
           std::isfinite(options.confidence)&&options.confidence>0.&&options.confidence<1.&&
           (options.residual_scales.size()==0||(options.residual_scales.size()==rows&&
            options.residual_scales.allFinite()&&options.residual_scales.minCoeff()>0.));
}
} // namespace

RansacRegressionResult solve_ransac_linear_regression(const Matrix& design,const Vector& observations,
                                                      const RansacRegressionOptions& options) {
    if (design.cols()==0||design.rows()<design.cols()||observations.size()!=design.rows()||
        !design.allFinite()||!observations.allFinite()||!valid_options(options,design.rows())) {
        throw std::invalid_argument("Invalid RANSAC linear regression problem or options");
    }
    const std::size_t n=static_cast<std::size_t>(design.rows()),p=static_cast<std::size_t>(design.cols());
    const std::size_t m=options.sample_size==0?p:options.sample_size;
    const std::size_t minimum=options.minimum_inliers==0?m:options.minimum_inliers;
    if (m<p||m>n||minimum<p||minimum>n) throw std::invalid_argument("Invalid RANSAC sample/consensus size");
    const Vector raw_scale=options.residual_scales.size()==0?Vector::Ones(design.rows()):options.residual_scales;
    const Scales scale=make_scales(raw_scale,options.inlier_threshold);
    RansacRegressionResult result;
    const auto count=combinations(n,m,options.maximum_trials);
    result.exhaustive_search=count.has_value();
    result.trial_limit=count?*count:options.maximum_trials;
    std::vector<Eigen::Index> rows(m),pool;
    std::iota(rows.begin(),rows.end(),Eigen::Index{0});
    if (!count) {pool.resize(n);std::iota(pool.begin(),pool.end(),Eigen::Index{0});}
    // Dense random-subset coverage makes repeated deterministic work common.
    // Allocate at most 16384 byte-sized verdicts, and only for bounded
    // nonadaptive near-exhaustive randomized searches. Exhaustive, sparse,
    // adaptive and small/large-budget searches retain their old allocation.
    std::vector<CachedTrial> cache;
    if(!count&&!options.adaptive_trials&&m<=16&&options.maximum_trials>=32&&options.maximum_trials<=8192) {
        const auto dense=combinations(n,m,2*options.maximum_trials);
        if(dense)cache.resize(*dense,CachedTrial::unknown);
    }
    std::mt19937_64 engine(options.seed);
    std::optional<Candidate> best;
    Vector best_refit;
    while (result.trials<result.trial_limit) {
        if (!count) sample(engine,pool,rows);
        ++result.trials;
        const auto key=cache.empty()?cache.size():subset_rank(rows,cache.size()).value_or(cache.size());
        if(key<cache.size()) {
            const auto prior=cache[key];
            // Sampling and logical trial diagnostics still advance on every
            // draw. Only deterministically already-completed work is reused.
            if(prior==CachedTrial::rank_rejection){++result.rank_rejections;continue;}
            if(prior==CachedTrial::numerical_rejection){++result.numerical_rejections;continue;}
            if(prior==CachedTrial::valid_finalized){++result.valid_hypotheses;continue;}
        }
        auto fit=fit_rows(design,observations,scale,rows,options.rank_tolerance);
        if (fit.state==FitState::rank_deficient) {
            ++result.rank_rejections;
            if(key<cache.size())cache[key]=CachedTrial::rank_rejection;
        }else if (fit.state==FitState::numerical_failure) {
            ++result.numerical_rejections;
            if(key<cache.size())cache[key]=CachedTrial::numerical_rejection;
        }else {
            ++result.valid_hypotheses;
            bool finalized=true;
            auto candidate=score(design,observations,std::move(fit.coefficients),raw_scale,scale,options.inlier_threshold);
            if (candidate.inliers.size()>=p&&(!best||better(candidate,*best,n,minimum,options.score,design,observations,raw_scale,scale,options.inlier_threshold))) {
                ++result.consensus_checks;
                auto refit=fit_rows(design,observations,scale,candidate.inliers,options.rank_tolerance);
                if (refit.state==FitState::valid) {
                    best=std::move(candidate);best_refit=std::move(refit.coefficients);
                    if (!count&&options.adaptive_trials&&best->inliers.size()>=minimum) {
                        result.trial_limit=std::max(result.trials,adaptive_limit(n,best->inliers.size(),m,
                                                        options.confidence,result.trial_limit));
                    }
                } else {++result.consensus_rejections;finalized=false;}
            }
            // The best candidate only improves in the strict score/tie
            // ordering. A previously non-improving or accepted identical
            // hypothesis cannot win a later draw. A promising candidate
            // with a failed consensus refit is deliberately NOT cached:
            // its repeated checks/rejections must still be counted.
            if(key<cache.size()&&finalized)cache[key]=CachedTrial::valid_finalized;
        }
        if (count) advance_combination(rows,design.rows());
    }
    if (!best) {
        result.status=result.valid_hypotheses==0?NumericalStatus::numerical_failure:NumericalStatus::tolerance_not_met;
        return result;
    }
    for (std::size_t i=0;i<options.maximum_refit_iterations;++i) {
        ++result.refit_attempts;
        auto candidate=score(design,observations,std::move(best_refit),raw_scale,scale,options.inlier_threshold);
        if (!better(candidate,*best,n,minimum,options.score,design,observations,raw_scale,scale,options.inlier_threshold)) break;
        if (candidate.inliers==best->inliers) {
            best=std::move(candidate);++result.accepted_refits;break;
        }
        ++result.consensus_checks;
        auto refit=fit_rows(design,observations,scale,candidate.inliers,options.rank_tolerance);
        if (refit.state!=FitState::valid) {++result.consensus_rejections;break;}
        best=std::move(candidate);best_refit=std::move(refit.coefficients);++result.accepted_refits;
    }
    // Report the selected candidate using the same normalized binary-ratio
    // domain as exact tie comparisons. Add integer outliers before rounding
    // either public diagnostic (not to an already rounded inlier error).
    Sum exact_cost;
    add_ratios(exact_cost,exact_ratios(*best,design,observations,raw_scale,scale,options.inlier_threshold),1.);
    auto truncated_cost=exact_cost;
    add_integer_count(truncated_cost,n-best->inliers.size(),1.);
    result.normalized_inlier_squared_error=exact_cost.finish();
    result.normalized_truncated_squared_error=truncated_cost.finish();
    result.coefficients=std::move(best->coefficients);
    result.inliers=std::move(best->inliers);
    result.rank=design.cols();
    result.status=result.inliers.size()>=minimum?NumericalStatus::success:NumericalStatus::tolerance_not_met;
    return result;
}
} // namespace control_library

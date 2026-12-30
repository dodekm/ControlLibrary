#include <control_library/nonnegative_least_squares.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
using Mask=std::vector<unsigned char>;

Scaled scaled(double x) {
    int e=0;
    const double f=std::frexp(x,&e);
    return {f,e};
}
Scaled magnitude(Scaled x) { x.fraction=std::abs(x.fraction);return x; }
Scaled negative(Scaled x) { x.fraction=-x.fraction;return x; }
Scaled product_positive(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return {};
    Scaled out=scaled(a.fraction*b.fraction);out.exponent+=a.exponent+b.exponent;return out;
}
Scaled add_positive(Scaled a,Scaled b) {
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    if(a.exponent<b.exponent)std::swap(a,b);
    Scaled out=scaled(a.fraction+std::scalbn(b.fraction,b.exponent-a.exponent));
    out.exponent+=a.exponent;return out;
}
double relative(Scaled a,Scaled b) {
    if(a.fraction==0.)return 0.;
    if(b.fraction==0.)return std::numeric_limits<double>::infinity();
    return std::scalbn(std::abs(a.fraction/b.fraction),a.exponent-b.exponent);
}
Scaled quotient(Scaled numerator,Scaled denominator) {
    if(numerator.fraction==0.)return {};
    Scaled out=scaled(numerator.fraction/denominator.fraction);
    out.exponent+=numerator.exponent-denominator.exponent;return out;
}
void add_product(Sum& sum,double a,double b,double sign=1.) {
    if(a!=0.&&b!=0.) sum.add(Sum::split(a),Sum::split(b),sign,false);
}
// The accumulator covers three finite binary64 factors. An exponent-separated
// passive coordinate can exceed that original range after division by a tiny
// singular value; check bounds before passing its adjusted significand in.
bool add_scaled_product(Sum& sum,double a,Scaled b) {
    if(a==0.||b.fraction==0.)return true;
    const auto fa=Sum::split(a);
    auto fb=Sum::split(b.fraction);fb.exponent+=b.exponent;
    constexpr int digits=std::numeric_limits<double>::digits;
    constexpr int subnormal=std::numeric_limits<double>::min_exponent-digits;
    constexpr int base=3*(subnormal+1-digits)-1;
    constexpr int limit=3*std::numeric_limits<double>::max_exponent+
                        3*std::numeric_limits<std::size_t>::digits+2;
    const int low=fa.exponent+fb.exponent+1-digits; // third factor = 1
    if(low<base||low+3*digits+1>=limit)return false;
    sum.add(fa,fb,1.,false);return true;
}

struct RowData { Scaled residual,forward; };
std::vector<RowData> rows_at(const Matrix& a,const Vector& b,const Vector& x) {
    std::vector<RowData> rows(static_cast<std::size_t>(a.rows()));
    for(Eigen::Index i=0;i<a.rows();++i) {
        Sum residual,forward;
        add_product(residual,b(i),1.,-1.);
        add_product(forward,std::abs(b(i)),1.);
        for(Eigen::Index j=0;j<a.cols();++j) {
            add_product(residual,a(i,j),x(j));
            add_product(forward,std::abs(a(i,j)),std::abs(x(j)));
        }
        rows[static_cast<std::size_t>(i)]={residual.finish_scaled(),forward.finish_scaled()};
    }
    return rows;
}

std::pair<Scaled,Scaled> exact_gradient_and_scale(const Matrix& a,const Vector& b,
                                                   const Vector& x,Eigen::Index j) {
    Sum gradient,scale;
    for(Eigen::Index i=0;i<a.rows();++i) {
        const double v=a(i,j);
        if(v==0.)continue;
        add_product(gradient,v,b(i),-1.);
        add_product(scale,std::abs(v),std::abs(b(i)));
        const auto factor=Sum::split(v), abs_factor=Sum::split(std::abs(v));
        for(Eigen::Index k=0;k<a.cols();++k) if(a(i,k)!=0.&&x(k)!=0.) {
            gradient.add(factor,Sum::split(a(i,k)),x(k),false);
            scale.add(abs_factor,Sum::split(std::abs(a(i,k))),std::abs(x(k)),false);
        }
    }
    return {gradient.finish_scaled(),scale.finish_scaled()};
}

// Compare the exact physical signed sum with tolerance times the exact positive
// forward scale. The latter can contain FOUR binary64 factors. Keep this rare
// boundary comparator local: changing the shared three-factor accumulator's
// range/storage would add work throughout unrelated ordinary calculations.
class KktBoundarySum {
    using Word=std::uint32_t;
    using Wide=std::uint64_t;
    static constexpr int bits=std::numeric_limits<Word>::digits;
    static constexpr int digits=std::numeric_limits<double>::digits;
    static constexpr int subnormal=std::numeric_limits<double>::min_exponent-digits;
    static constexpr int base=4*(subnormal+1-digits);
    // Each nonzero term has at most four factors, and there are at most
    // 2*m*(n+1) terms including the signed gradient and weighted forward
    // sum. Three size_t widths of headroom suffice for every finite matrix.
    static constexpr int limit=4*std::numeric_limits<double>::max_exponent+
                               3*std::numeric_limits<std::size_t>::digits+2;
    using Words=std::array<Word,(limit-base+bits-1)/bits>;

    template<std::size_t N>
    static std::array<Word,N+2> multiply(const std::array<Word,N>& a,const std::array<Word,2>& b) {
        std::array<Word,N+2> product{};
        for(std::size_t j=0;j<b.size();++j) {
            Wide carry=0;
            for(std::size_t i=0;i<N;++i) {
                const Wide total=static_cast<Wide>(a[i])*b[j]+product[i+j]+carry;
                product[i+j]=static_cast<Word>(total);carry=total>>bits;
            }
            product[N+j]=static_cast<Word>(carry);
        }
        return product;
    }
    template<std::size_t N>
    static void add(Words& words,const std::array<Word,N>& product,int exponent) {
        const int offset=exponent-base;
        std::size_t i=static_cast<std::size_t>(offset/bits);
        const int shift=offset%bits;
        Wide carry=0;
        for(Word digit:product) {
            const Wide total=(static_cast<Wide>(digit)<<shift)+words[i]+carry;
            words[i++]=static_cast<Word>(total);carry=total>>bits;
        }
        while(carry!=0) {
            const Wide total=static_cast<Wide>(words[i])+carry;
            words[i++]=static_cast<Word>(total);carry=total>>bits;
        }
    }
    Words positive_{},negative_{};
  public:
    void term(const Sum::Factor& a,const Sum::Factor& b,const Sum::Factor& c,
              const Sum::Factor& tolerance,bool negate_gradient) {
        const auto magnitude=multiply(multiply(a.digits,b.digits),c.digits);
        const int exponent=a.exponent+b.exponent+c.exponent;
        const bool negative=((a.negative!=b.negative)!=c.negative)!=negate_gradient;
        add(negative?negative_:positive_,magnitude,exponent);
        add(negative_,multiply(magnitude,tolerance.digits),exponent+tolerance.exponent);
    }
    bool exceeds() const {
        for(std::size_t i=positive_.size();i--!=0;)
            if(positive_[i]!=negative_[i])return positive_[i]>negative_[i];
        return false; // exact equality meets the inclusive KKT tolerance
    }
};

bool exact_boundary_violation(const Matrix& a,const Vector& b,const Vector& x,
                              Eigen::Index j,bool negate_gradient,double tolerance) {
    KktBoundarySum boundary;
    const auto t=Sum::split(tolerance),one=Sum::split(1.);
    for(Eigen::Index i=0;i<a.rows();++i) {
        const double v=a(i,j);
        if(v==0.)continue;
        const auto factor=Sum::split(v);
        if(b(i)!=0.)boundary.term(factor,Sum::split(-b(i)),one,t,negate_gradient);
        for(Eigen::Index k=0;k<a.cols();++k)if(a(i,k)!=0.&&x(k)!=0.)
            boundary.term(factor,Sum::split(a(i,k)),Sum::split(x(k)),t,negate_gradient);
    }
    return boundary.exceeds();
}

struct GradientError { double error{}; bool valid{true},exceeds{}; };
GradientError gradient_error(const Matrix& a,const Vector& b,const Vector& x,
    const std::vector<RowData>& rows,Eigen::Index j,bool free,double tolerance) {
    Sum gradient;
    Scaled denominator{};
    for(Eigen::Index i=0;i<a.rows();++i) {
        const double v=a(i,j);
        if(v==0.)continue;
        const auto& row=rows[static_cast<std::size_t>(i)];
        if(!add_scaled_product(gradient,v,row.residual))return {0.,false};
        denominator=add_positive(denominator,product_positive(magnitude(scaled(v)),row.forward));
    }
    if(denominator.fraction==0.)return {};
    auto g=gradient.finish_scaled();
    auto violation=[&](Scaled v){return free||v.fraction<0. ? relative(v,denominator) : 0.;};
    double error=violation(g);
    // Each represented residual has been rounded once to an exponent-separated
    // binary64 significand. Its contribution to the gradient backward error is
    // bounded by a few eps times the positive forward denominator. Near the
    // decision boundary (or for a strict tolerance), sum all original triple
    // products directly instead of trusting a rounded residual vector.
    constexpr double margin=8.*std::numeric_limits<double>::epsilon();
    const double scale_roundoff=8.*std::numeric_limits<double>::epsilon()*static_cast<double>(a.rows());
    const double upper=scale_roundoff<0.5?(error+margin)/(1.-scale_roundoff):
        std::numeric_limits<double>::infinity();
    const double lower=std::max(0.,error-margin)/(1.+scale_roundoff);
    if(scale_roundoff>=0.5||(lower<=tolerance&&upper>tolerance)) {
        const auto exact=exact_gradient_and_scale(a,b,x,j);
        g=exact.first;denominator=exact.second;error=violation(g);
        bool exceeds=error>tolerance;
        if(g.fraction!=0.&&(free||g.fraction<0.)&&denominator.fraction!=0.) {
            // Rounded normalized G,D (nearest-even) each err by at most
            // eps/2, and their normal significand division by at most eps
            // in any IEEE mode. Before the final binary exponent scaling,
            // the ratio thus differs from the exact ratio relatively by <3eps.
            // Outward thresholds include the final rounding even if subnormal.
            constexpr double band=8.*std::numeric_limits<double>::epsilon();
            const double lo=std::nextafter(tolerance*(1.-band),0.);
            const double hi=std::nextafter(tolerance*(1.+band),
                                          std::numeric_limits<double>::infinity());
            if(error>=lo&&error<=hi)
                exceeds=exact_boundary_violation(a,b,x,j,g.fraction<0.,tolerance);
        }
        // Keep the rounded diagnostic independent of the exact threshold
        // decision: it is not an artificially adjusted certificate value.
        return {error,std::isfinite(error),exceeds};
    }
    return {upper,std::isfinite(upper),upper>tolerance};
}

struct Kkt { double error{}; Eigen::Index admit{-1}; bool valid{true},exceeds{},free_exceeds{}; };
Kkt check_kkt(const Matrix& a,const Vector& b,const Vector& x,
              const std::vector<RowData>& rows,const Mask& blocked,double tolerance) {
    Kkt check;
    double best=tolerance;
    for(Eigen::Index j=0;j<a.cols();++j) {
        const bool free=x(j)>0.;
        const auto g=gradient_error(a,b,x,rows,j,free,tolerance);
        if(!g.valid)return {0.,-1,false};
        check.error=std::max(check.error,g.error);
        check.exceeds=check.exceeds||g.exceeds;
        if(free)check.free_exceeds=check.free_exceeds||g.exceeds;
        else if(!blocked[static_cast<std::size_t>(j)]&&g.exceeds&&
                (check.admit<0||g.error>best)) {
            best=g.error;check.admit=j;
        }
    }
    return check;
}

bool disjoint_support(const Matrix& a,const std::vector<Eigen::Index>& support) {
    for(Eigen::Index i=0;i<a.rows();++i) {
        bool found=false;
        for(Eigen::Index j:support) if(a(i,j)!=0.) {
            if(found)return false;
            found=true;
        }
    }
    return true;
}

bool scalar_solution(const Matrix& a,Eigen::Index j,const std::vector<Scaled>& rhs,double& x,bool nonnegative=false) {
    Sum numerator,denominator;
    for(Eigen::Index i=0;i<a.rows();++i) {
        const double v=a(i,j);
        if(v==0.)continue;
        if(!add_scaled_product(numerator,v,rhs[static_cast<std::size_t>(i)]))return false;
        add_product(denominator,v,v);
    }
    const auto d=denominator.finish_scaled();
    if(d.fraction==0.){x=0.;return true;}
    const auto q=quotient(numerator.finish_scaled(),d);
    if(nonnegative&&q.fraction<=0.){x=0.;return true;}
    x=std::scalbn(q.fraction,q.exponent);
    return std::isfinite(x);
}

struct PassiveFactor {
    const Matrix& a;
    const std::vector<Eigen::Index>& support;
    std::vector<int> exponents;
    std::vector<unsigned char> informative;
    Eigen::JacobiSVD<Matrix> svd;
    Eigen::Index rank{};
    bool separate{};

    PassiveFactor(const Matrix& design,const std::vector<Eigen::Index>& columns)
        : a(design),support(columns) {}

    bool prepare(double rank_tolerance,NonnegativeLeastSquaresResult& result) {
        separate=disjoint_support(a,support);
        if(separate)return true;
        const Eigen::Index k=static_cast<Eigen::Index>(support.size());
        Matrix normalized(a.rows(),k);
        exponents.resize(support.size());
        informative.assign(static_cast<std::size_t>(a.rows()),0);
        for(Eigen::Index j=0;j<k;++j) {
            const Eigen::Index source=support[static_cast<std::size_t>(j)];
            const double scale=a.col(source).cwiseAbs().maxCoeff();
            const int e=scale==0.?0:std::ilogb(scale);
            exponents[static_cast<std::size_t>(j)]=e;
            for(Eigen::Index i=0;i<a.rows();++i) {
                const double v=a(i,source);
                normalized(i,j)=std::scalbn(v,-e);
                if(!std::isfinite(normalized(i,j))||std::scalbn(normalized(i,j),e)!=v)return false;
                if(v!=0.)informative[static_cast<std::size_t>(i)]=1;
            }
        }
        ++result.factorizations;
        svd.compute(normalized,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||
           !svd.matrixU().allFinite()||!svd.matrixV().allFinite())return false;
        const double cutoff=rank_tolerance*svd.singularValues()(0);
        while(rank<svd.singularValues().size()&&svd.singularValues()(rank)>cutoff)++rank;
        return true;
    }

    bool solve(const std::vector<Scaled>& rhs,Vector& x) const {
        x=Vector::Zero(a.cols());
        if(separate) {
            for(Eigen::Index j:support)if(!scalar_solution(a,j,rhs,x(j)))return false;
            return true;
        }
        std::vector<Scaled> coordinates(static_cast<std::size_t>(rank));
        for(Eigen::Index j=0;j<rank;++j) {
            Sum sum;
            for(Eigen::Index i=0;i<a.rows();++i) {
                // A zero row in the passive design contributes only a constant.
                if(informative[static_cast<std::size_t>(i)]&&
                   !add_scaled_product(sum,svd.matrixU()(i,j),rhs[static_cast<std::size_t>(i)]))return false;
            }
            coordinates[static_cast<std::size_t>(j)]=quotient(sum.finish_scaled(),scaled(svd.singularValues()(j)));
        }
        for(Eigen::Index j=0;j<static_cast<Eigen::Index>(support.size());++j) {
            Sum sum;
            for(Eigen::Index k=0;k<rank;++k)
                if(!add_scaled_product(sum,svd.matrixV()(j,k),coordinates[static_cast<std::size_t>(k)]))return false;
            const Scaled y=sum.finish_scaled();
            x(support[static_cast<std::size_t>(j)])=std::scalbn(y.fraction,y.exponent-exponents[static_cast<std::size_t>(j)]);
            if(!std::isfinite(x(support[static_cast<std::size_t>(j)])))return false;
        }
        return true;
    }
};

std::vector<Eigen::Index> indices(const Mask& passive) {
    std::vector<Eigen::Index> support;
    for(std::size_t j=0;j<passive.size();++j)if(passive[j])support.push_back(static_cast<Eigen::Index>(j));
    return support;
}

std::vector<Scaled> rhs_from(const Vector& b) {
    std::vector<Scaled> rhs(static_cast<std::size_t>(b.size()));
    for(Eigen::Index i=0;i<b.size();++i)rhs[static_cast<std::size_t>(i)]=scaled(b(i));
    return rhs;
}

GradientError passive_error(const Matrix& a,const Vector& b,const Vector& x,
                            const std::vector<RowData>& rows,const std::vector<Eigen::Index>& support,double tolerance) {
    GradientError result;
    for(Eigen::Index j:support) {
        const auto g=gradient_error(a,b,x,rows,j,true,tolerance);
        if(!g.valid)return {std::numeric_limits<double>::infinity(),false,true};
        result.error=std::max(result.error,g.error);
        result.exceeds=result.exceeds||g.exceeds;
    }
    return result;
}

// Refine unrestricted passive solves by recomputing the original residual,
// reusing the factorization. This can repair innocuous but important loss of a
// small coordinate when a large unrelated observation perturbs an SVD basis.
void refine_passive(const PassiveFactor& factor,const Matrix& a,const Vector& b,
                    const std::vector<Eigen::Index>& support,double tolerance,
                    Vector& candidate,NonnegativeLeastSquaresResult& result) {
    if(factor.separate)return; // scalar moments are already evaluated directly
    auto rows=rows_at(a,b,candidate);
    auto error=passive_error(a,b,candidate,rows,support,tolerance);
    for(int pass=0;pass<4&&error.exceeds;++pass) {
        std::vector<Scaled> rhs(rows.size());
        for(std::size_t i=0;i<rows.size();++i)rhs[i]=negative(rows[i].residual);
        Vector delta;
        ++result.refinements;
        if(!factor.solve(rhs,delta))break;
        Vector trial=candidate+delta;
        if(!trial.allFinite())break;
        auto new_rows=rows_at(a,b,trial);
        const auto next=passive_error(a,b,trial,new_rows,support,tolerance);
        if(!next.valid||(next.exceeds&&!(next.error<error.error)))break;
        candidate=std::move(trial);rows=std::move(new_rows);error=next;
    }
}

// Ratio x/(x-z) for x>=0 and z<=0, without overflowing x-z.
double boundary_ratio(double x,double z) {
    if(x==0.)return 0.;
    const double mag=-z;
    if(mag<=x)return 1./(1.+mag/x);
    const double q=x/mag;return q/(1.+q);
}

bool step_to_boundary(const Vector& candidate,Mask& passive,Vector& x) {
    double step=1.;
    for(Eigen::Index j=0;j<x.size();++j)
        if(passive[static_cast<std::size_t>(j)]&&candidate(j)<=0.)
            step=std::min(step,boundary_ratio(x(j),candidate(j)));
    bool removed=false;
    for(Eigen::Index j=0;j<x.size();++j)if(passive[static_cast<std::size_t>(j)]) {
        if(candidate(j)<=0.&&boundary_ratio(x(j),candidate(j))<=step) {
            x(j)=0.;passive[static_cast<std::size_t>(j)]=0;removed=true;continue;
        }
        Sum sum;add_product(sum,x(j),1.);add_product(sum,step,x(j),-1.);
        add_product(sum,step,candidate(j));
        x(j)=sum.finish();
        if(!std::isfinite(x(j)))return false;
        // Exact boundary membership, including a rounded additional hit.
        if(x(j)<=0.){x(j)=0.;passive[static_cast<std::size_t>(j)]=0;removed=true;}
    }
    return removed;
}

bool optimize_support(const Matrix& a,const Vector& b,const std::vector<Scaled>& rhs,
                      Mask& passive,Vector& x,const NonnegativeLeastSquaresOptions& options,
                      NonnegativeLeastSquaresResult& result) {
    for(;;) {
        const auto support=indices(passive);
        if(support.empty()){x.setZero();return true;}
        if(result.passive_solves>=options.maximum_passive_solves) {
            result.status=NumericalStatus::max_iterations;result.message="Passive-set solve limit reached";return false;
        }
        ++result.passive_solves;
        PassiveFactor factor(a,support);
        Vector candidate;
        if(!factor.prepare(options.relative_rank_tolerance,result)||!factor.solve(rhs,candidate)) {
            result.message="Passive least-squares solution is outside numerical range or factorization failed";
            return false;
        }
        refine_passive(factor,a,b,support,options.relative_kkt_tolerance,candidate,result);
        bool positive=true;
        for(Eigen::Index j:support)positive=positive&&candidate(j)>0.;
        if(positive){x=std::move(candidate);return true;}
        if(!step_to_boundary(candidate,passive,x)) {
            result.message="Feasible passive-set boundary update failed";return false;
        }
    }
}

bool finish_fit(const Vector& x,const std::vector<RowData>& rows,NonnegativeLeastSquaresResult& result) {
    if(!x.allFinite()||(x.array()<0.).any())return false;
    Vector residual(static_cast<Eigen::Index>(rows.size()));
    for(Eigen::Index i=0;i<residual.size();++i) {
        const auto v=rows[static_cast<std::size_t>(i)].residual;
        residual(i)=std::scalbn(v.fraction,v.exponent);
        if(!std::isfinite(residual(i)))return false;
    }
    result.coefficients=x;result.residual=std::move(residual);
    result.support_size=(x.array()>0.).count();result.status=NumericalStatus::success;
    return true;
}

} // namespace

NonnegativeLeastSquaresResult solve_nonnegative_least_squares(
    const Matrix& a,const Vector& b,const NonnegativeLeastSquaresOptions& options) {
    const Eigen::Index n=a.cols();
    if(a.rows()<1||n<1||b.size()!=a.rows()||!a.allFinite()||!b.allFinite()||
       options.maximum_passive_solves<0||!std::isfinite(options.relative_rank_tolerance)||
       options.relative_rank_tolerance<0.||options.relative_rank_tolerance>=1.||
       !std::isfinite(options.relative_kkt_tolerance)||options.relative_kkt_tolerance<=0.||
       options.relative_kkt_tolerance>=1.||(options.initial.size()!=0&&options.initial.size()!=n)||
       !options.initial.allFinite()||(options.initial.array()<0.).any())
        throw std::invalid_argument("Invalid nonnegative least-squares problem or options");
    NonnegativeLeastSquaresResult result;
    Vector x=options.initial.size()==0?Vector::Zero(n):options.initial;
    Mask passive(static_cast<std::size_t>(n)),blocked(static_cast<std::size_t>(n));
    for(Eigen::Index j=0;j<n;++j) {
        if(a.col(j).isZero(0.))x(j)=0.;
        passive[static_cast<std::size_t>(j)]=x(j)>0.;
    }
    auto rows=rows_at(a,b,x);
    auto check=check_kkt(a,b,x,rows,blocked,options.relative_kkt_tolerance);
    if(!check.valid){result.message="Original KKT evaluation exceeded numerical range";return result;}
    result.relative_kkt=check.error;
    if(!check.exceeds) {
        if(!finish_fit(x,rows,result))result.message="Original residual is outside numerical range";
        return result;
    }
    if(options.maximum_passive_solves==0) {
        result.status=NumericalStatus::max_iterations;result.message="Passive-set solve limit reached";return result;
    }
    const auto rhs=rhs_from(b);
    const auto all=indices(Mask(static_cast<std::size_t>(n),1));
    if(disjoint_support(a,all)) {
        ++result.passive_solves;
        for(Eigen::Index j=0;j<n;++j) {
            double candidate=0.;
            if(!scalar_solution(a,j,rhs,candidate,true)){result.message="Separable fit exceeds numerical range";return result;}
            x(j)=std::max(0.,candidate);
        }
        rows=rows_at(a,b,x);check=check_kkt(a,b,x,rows,blocked,options.relative_kkt_tolerance);
        result.relative_kkt=check.valid?check.error:std::numeric_limits<double>::infinity();
        if(check.valid&&!check.exceeds&&finish_fit(x,rows,result))return result;
        result.message="Separable fit failed the original KKT or residual certificate";return result;
    }
    if(check.free_exceeds) {
        if(!optimize_support(a,b,rhs,passive,x,options,result))return result;
    }
    for(;;) {
        rows=rows_at(a,b,x);check=check_kkt(a,b,x,rows,blocked,options.relative_kkt_tolerance);
        result.relative_kkt=check.valid?check.error:std::numeric_limits<double>::infinity();
        if(!check.valid){result.message="Original KKT evaluation exceeded numerical range";return result;}
        if(!check.exceeds) {
            if(!finish_fit(x,rows,result))result.message="Original residual is outside numerical range";
            return result;
        }
        if(check.free_exceeds) {
            result.status=NumericalStatus::tolerance_not_met;result.message="Passive solution did not meet original stationarity";return result;
        }
        if(check.admit<0) {
            result.status=NumericalStatus::tolerance_not_met;result.message="No remaining admissible bound coordinate; active set stalled";return result;
        }
        if(result.passive_solves>=options.maximum_passive_solves) {
            result.status=NumericalStatus::max_iterations;result.message="Passive-set solve limit reached";return result;
        }
        const Vector previous=x;
        const Eigen::Index admitted=check.admit;
        passive[static_cast<std::size_t>(admitted)]=1;++result.activations;
        if(!optimize_support(a,b,rhs,passive,x,options,result))return result;
        if((previous.array()==x.array()).all())blocked[static_cast<std::size_t>(admitted)]=1;
        else std::fill(blocked.begin(),blocked.end(),0);
    }
}

} // namespace control_library

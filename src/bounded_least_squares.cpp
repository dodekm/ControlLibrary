#include <control_library/bounded_least_squares.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
using Mask=std::vector<unsigned char>;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double eps=std::numeric_limits<double>::epsilon();

Scaled split(double x) {
    int e=0;const double f=std::frexp(x,&e);return {f,e};
}
Scaled positive(Scaled a){return {std::abs(a.fraction),a.exponent};}
Scaled negative(Scaled a){return {-a.fraction,a.exponent};}
Scaled product(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return {};
    auto out=split(a.fraction*b.fraction);out.exponent+=a.exponent+b.exponent;return out;
}
Scaled add(Scaled a,Scaled b) {
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    const int e=std::max(a.exponent,b.exponent);
    auto out=split(std::scalbn(a.fraction,a.exponent-e)+std::scalbn(b.fraction,b.exponent-e));
    if(out.fraction!=0.)out.exponent+=e;
    return out;
}
Scaled quotient(Scaled a,Scaled b) {
    if(a.fraction==0.)return {};
    auto out=split(a.fraction/b.fraction);out.exponent+=a.exponent-b.exponent;return out;
}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
int compare_positive(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return (a.fraction>0.)-(b.fraction>0.);
    if(a.exponent!=b.exponent)return a.exponent>b.exponent?1:-1;
    return(a.fraction>b.fraction)-(a.fraction<b.fraction);
}
void add_product(Sum& sum,double a,double b,double sign=1.) {
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
bool add_scaled_product(Sum& sum,double a,Scaled b) {
    if(a==0.||b.fraction==0.)return true;
    const auto fa=Sum::split(a);
    auto fb=Sum::split(b.fraction);fb.exponent+=b.exponent;
    // The accumulator covers three finite binary64 factors. A corrected
    // passive coefficient may be outside that range; do not address words
    // beyond its fixed storage.
    constexpr int digits=std::numeric_limits<double>::digits;
    constexpr int subnormal=std::numeric_limits<double>::min_exponent-digits;
    constexpr int base=3*(subnormal+1-digits)-1;
    constexpr int limit=3*std::numeric_limits<double>::max_exponent+
                        3*std::numeric_limits<std::size_t>::digits+2;
    const int low=fa.exponent+fb.exponent+1-digits;
    if(low<base||low+3*digits+1>=limit)return false;
    sum.add(fa,fb,1.,false);return true;
}

struct Data {
    const Matrix& a;const Vector& b;const Vector& lo;const Vector& hi;
    const BoundedLeastSquaresOptions& options;
    bool ordinary_data;
};
enum class Position {fixed,lower,upper,free};
Position position(const Data& d,const Vector& x,Eigen::Index j) {
    if(d.lo(j)==d.hi(j))return Position::fixed;
    if(x(j)==d.lo(j))return Position::lower;
    if(x(j)==d.hi(j))return Position::upper;
    return Position::free;
}
bool violates(Scaled g,Position p) {
    return p==Position::free||(p==Position::lower&&g.fraction<0.)||
        (p==Position::upper&&g.fraction>0.);
}
double violation(double g,Position p) {
    return p==Position::free?std::abs(g):
        (p==Position::lower?std::max(0.,-g):std::max(0.,g));
}

template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x) {
    // All nonzero input factors in this range keep their triple products
    // away from underflow/overflow. The independent physical fallback
    // handles any wider scale.
    const double lo=std::scalbn(1.,-250),hi=std::scalbn(1.,250);
    return ((x.array()==0.)||
        ((x.array().abs()>=lo)&&(x.array().abs()<=hi))).all();
}

struct Row {Scaled residual,forward;};
Scaled exact_residual(const Data& d,const Vector& x,Eigen::Index i) {
    Sum sum;
    add_product(sum,d.b(i),1.,-1.);
    for(Eigen::Index k=0;k<d.a.cols();++k)add_product(sum,d.a(i,k),x(k));
    return sum.finish_scaled();
}
Row exact_row(const Data& d,const Vector& x,Eigen::Index i) {
    Sum residual,forward;
    add_product(residual,d.b(i),1.,-1.);
    add_product(forward,std::abs(d.b(i)),1.);
    for(Eigen::Index k=0;k<d.a.cols();++k) {
        add_product(residual,d.a(i,k),x(k));
        add_product(forward,std::abs(d.a(i,k)),std::abs(x(k)));
    }
    return {residual.finish_scaled(),forward.finish_scaled()};
}
std::vector<Row> exact_rows(const Data& d,const Vector& x) {
    std::vector<Row> rows(static_cast<std::size_t>(d.a.rows()));
    for(Eigen::Index i=0;i<d.a.rows();++i)rows[static_cast<std::size_t>(i)]=exact_row(d,x,i);
    return rows;
}
struct Ordinary {Vector residual,forward;};
std::optional<Ordinary> ordinary_rows(const Data& d,const Vector& x) {
    if(!d.ordinary_data||!ordinary_range(x))return std::nullopt;
    Ordinary r{Vector(d.a*x-d.b),Vector(d.a.cwiseAbs()*x.cwiseAbs()+d.b.cwiseAbs())};
    if(!r.residual.allFinite()||!r.forward.allFinite())return std::nullopt;
    return r;
}
std::vector<Scaled> correction_rhs(const Data& d,const Vector& x) {
    std::vector<Scaled> rhs(static_cast<std::size_t>(d.a.rows()));
    const auto ordinary=ordinary_rows(d,x);
    const double margin=64.*eps*(static_cast<double>(d.a.cols())+4.);
    for(Eigen::Index i=0;i<d.a.rows();++i) {
        // Preserve actual residual tails in cancellation-sensitive rows.
        // Ordinary well-conditioned rows avoid exponent-by-exponent products.
        if(ordinary&&std::abs(ordinary->residual(i))>margin*ordinary->forward(i))
            rhs[static_cast<std::size_t>(i)]=split(-ordinary->residual(i));
        else rhs[static_cast<std::size_t>(i)]=negative(exact_residual(d,x,i));
    }
    return rhs;
}

std::pair<Scaled,Scaled> exact_gradient_scale(const Data& d,const Vector& x,Eigen::Index j,bool need_scale=true) {
    Sum gradient,scale;
    for(Eigen::Index i=0;i<d.a.rows();++i) {
        const double a=d.a(i,j);
        if(a==0.)continue;
        add_product(gradient,a,d.b(i),-1.);
        if(need_scale)add_product(scale,std::abs(a),std::abs(d.b(i)));
        const auto af=Sum::split(a),aa=Sum::split(std::abs(a));
        for(Eigen::Index k=0;k<d.a.cols();++k)if(d.a(i,k)!=0.&&x(k)!=0.) {
            gradient.add(af,Sum::split(d.a(i,k)),x(k),false);
            if(need_scale)scale.add(aa,Sum::split(std::abs(d.a(i,k))),std::abs(x(k)),false);
        }
    }
    return {gradient.finish_scaled(),need_scale?scale.finish_scaled():Scaled{}};
}
struct Error {double upper{};double lower{};bool valid{true};};
Error interval(double numerator,double denominator,double allowance) {
    if(!(denominator>0.)||!std::isfinite(numerator)||!std::isfinite(denominator)||allowance>=.25)
        return {0.,0.,false};
    const double ratio=numerator/denominator;
    if(!std::isfinite(ratio))return {0.,0.,false};
    return {(ratio+allowance)/(1.-allowance),
            std::max(0.,ratio-allowance)/(1.+allowance),true};
}
Error exact_interval(const Data& d,const Vector& x,Eigen::Index j,Position p) {
    const auto [g,scale]=exact_gradient_scale(d,x,j);
    if(!violates(g,p)||g.fraction==0.)return {};
    if(scale.fraction==0.)return {0.,0.,false};
    const double q=value(quotient(positive(g),scale));
    if(!std::isfinite(q))return {0.,0.,false};
    // Original triple sums are exact before significand rounding. An outward
    // ratio bound avoids accepting a rounded-down near-tolerance inequality.
    const double upper=std::nextafter(q*(1.+16.*eps),inf);
    const double lower=std::max(0.,std::nextafter(q*(1.-16.*eps),-inf));
    return {upper,lower,true};
}
Error scaled_error(const Data& d,const Vector& x,const std::vector<Row>& rows,
                   Eigen::Index j,Position p) {
    Sum gradient;Scaled denom{};
    for(Eigen::Index i=0;i<d.a.rows();++i) {
        const double a=d.a(i,j);
        if(a==0.)continue;
        const auto& row=rows[static_cast<std::size_t>(i)];
        if(!add_scaled_product(gradient,a,row.residual))return exact_interval(d,x,j,p);
        denom=add(denom,product(positive(split(a)),row.forward));
    }
    const auto g=gradient.finish_scaled();
    if(denom.fraction==0.)return exact_interval(d,x,j,p);
    const double q=violates(g,p)?value(quotient(positive(g),denom)):0.;
    const double allowance=32.*eps*(static_cast<double>(d.a.rows())+4.);
    if(!std::isfinite(q)||allowance>=.25)return exact_interval(d,x,j,p);
    const Error e{(q+allowance)/(1.-allowance),
        std::max(0.,q-allowance)/(1.+allowance),true};
    const double tol=d.options.relative_kkt_tolerance;
    if(e.upper<=tol||e.lower>tol)return e;
    return exact_interval(d,x,j,p);
}
struct Check {double error{},free_error{};Eigen::Index admit{-1};bool valid{true};};
Check check_kkt(const Data& d,const Vector& x,const Mask& blocked) {
    const auto ordinary=ordinary_rows(d,x);
    Vector gradient,denominator;
    if(ordinary) {
        gradient=d.a.transpose()*ordinary->residual;
        denominator=d.a.cwiseAbs().transpose()*ordinary->forward;
    }
    const double allowance=64.*eps*(static_cast<double>(d.a.rows())+
        static_cast<double>(d.a.cols())+4.);
    std::optional<std::vector<Row>> rows;
    Check check;double best=d.options.relative_kkt_tolerance;
    for(Eigen::Index j=0;j<x.size();++j) {
        const auto p=position(d,x,j);
        if(p==Position::fixed)continue;
        Error e{0.,0.,false};
        if(ordinary&&std::isfinite(gradient(j))&&std::isfinite(denominator(j))) {
            if(denominator(j)==0.&&gradient(j)==0.)e={};
            else e=interval(violation(gradient(j),p),denominator(j),allowance);
        }
        const double tol=d.options.relative_kkt_tolerance;
        if(!e.valid||(e.upper>tol&&e.lower<=tol)) {
            if(!rows)rows=exact_rows(d,x);
            e=scaled_error(d,x,*rows,j,p);
        }
        if(!e.valid)return {inf,inf,-1,false};
        check.error=std::max(check.error,e.upper);
        if(p==Position::free)check.free_error=std::max(check.free_error,e.upper);
        else if(!blocked[static_cast<std::size_t>(j)]&&e.lower>best) {
            best=e.lower;check.admit=j;
        }
    }
    return check;
}

std::vector<Eigen::Index> indices(const Mask& passive) {
    std::vector<Eigen::Index> result;
    for(std::size_t j=0;j<passive.size();++j)if(passive[j])result.push_back(static_cast<Eigen::Index>(j));
    return result;
}
bool disjoint(const Matrix& a,const std::vector<Eigen::Index>& columns) {
    for(Eigen::Index i=0;i<a.rows();++i) {
        bool nonzero=false;
        for(auto j:columns)if(a(i,j)!=0.) {
            if(nonzero)return false;
            nonzero=true;
        }
    }
    return true;
}
Scaled scalar_denominator(const Matrix& a,Eigen::Index j) {
    Sum sum;for(Eigen::Index i=0;i<a.rows();++i)add_product(sum,a(i,j),a(i,j));
    return sum.finish_scaled();
}

struct Factor {
    const Data& d;
    const std::vector<Eigen::Index>& support;
    Matrix normalized;
    std::vector<int> exponents;
    std::vector<unsigned char> informative;
    Eigen::ColPivHouseholderQR<Matrix> qr;
    Eigen::JacobiSVD<Matrix> svd;
    Eigen::Index rank{};
    bool scalar{},has_qr{},has_svd{};

    Factor(const Data& problem,const std::vector<Eigen::Index>& columns):d(problem),support(columns){}
    bool prepare_svd(BoundedLeastSquaresResult& result) {
        ++result.svd_factorizations;
        svd.compute(normalized,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||
            !svd.matrixU().allFinite()||!svd.matrixV().allFinite())return false;
        rank=0;
        const double cutoff=d.options.relative_rank_tolerance*svd.singularValues()(0);
        while(rank<svd.singularValues().size()&&svd.singularValues()(rank)>cutoff)++rank;
        has_svd=true;has_qr=false;return true;
    }
    bool prepare(BoundedLeastSquaresResult& result) {
        scalar=disjoint(d.a,support);
        if(scalar)return true;
        const Eigen::Index m=d.a.rows(),n=static_cast<Eigen::Index>(support.size());
        normalized.resize(m,n);
        exponents.resize(support.size());
        informative.assign(static_cast<std::size_t>(m),0);
        for(Eigen::Index j=0;j<n;++j) {
            const auto source=support[static_cast<std::size_t>(j)];
            const double scale=d.a.col(source).cwiseAbs().maxCoeff();
            const int exponent=scale==0.?0:std::ilogb(scale);
            exponents[static_cast<std::size_t>(j)]=exponent;
            for(Eigen::Index i=0;i<m;++i) {
                const double a=d.a(i,source);
                normalized(i,j)=std::scalbn(a,-exponent);
                if(!std::isfinite(normalized(i,j))||std::scalbn(normalized(i,j),exponent)!=a)return false;
                if(a!=0.)informative[static_cast<std::size_t>(i)]=1;
            }
        }
        if(!d.options.force_svd&&d.options.relative_rank_tolerance<=1e-12&&m>=n) {
            ++result.qr_factorizations;
            qr.compute(normalized);
            const auto pivots=qr.matrixR().diagonal().cwiseAbs().eval();
            const double largest=pivots.maxCoeff(),smallest=pivots.minCoeff();
            if(qr.rank()==n&&largest>0.&&smallest/largest>=1e-7) {
                has_qr=true;rank=n;return true;
            }
        }
        return prepare_svd(result);
    }
    bool qr_solve(const std::vector<Scaled>& rhs,std::vector<Scaled>& correction) {
        int exponent=std::numeric_limits<int>::min();
        for(std::size_t i=0;i<rhs.size();++i)if(informative[i]&&rhs[i].fraction!=0.)
            exponent=std::max(exponent,rhs[i].exponent);
        if(exponent==std::numeric_limits<int>::min())return true;
        Vector q=Vector::Zero(d.a.rows());
        for(Eigen::Index i=0;i<q.size();++i)if(informative[static_cast<std::size_t>(i)]) {
            const auto a=rhs[static_cast<std::size_t>(i)];
            q(i)=std::scalbn(a.fraction,a.exponent-exponent);
            if(a.fraction!=0.&&q(i)==0.)return false;
        }
        const Vector z=qr.solve(q);
        if(!z.allFinite())return false;
        const Vector residual=normalized*z-q;
        const Vector gradient=normalized.transpose()*residual;
        const Vector bound=normalized.cwiseAbs().transpose()*
            (normalized.cwiseAbs()*z.cwiseAbs()+q.cwiseAbs());
        if(!residual.allFinite()||!gradient.allFinite()||!bound.allFinite())return false;
        for(Eigen::Index j=0;j<z.size();++j) {
            if(std::abs(gradient(j))>1e-8*bound(j))return false;
            auto p=split(z(j));if(p.fraction!=0.)p.exponent+=exponent-exponents[static_cast<std::size_t>(j)];
            correction[static_cast<std::size_t>(support[static_cast<std::size_t>(j)])]=p;
        }
        return true;
    }
    bool solve(const Vector& x,const std::vector<Scaled>& rhs,std::vector<Scaled>& correction,
               BoundedLeastSquaresResult& result) {
        correction.assign(static_cast<std::size_t>(d.a.cols()),{});
        if(scalar) {
            for(auto j:support) {
                const auto denom=scalar_denominator(d.a,j);
                if(denom.fraction==0.)continue;
                const auto g=exact_gradient_scale(d,x,j,false).first;
                correction[static_cast<std::size_t>(j)]=quotient(negative(g),denom);
            }
            return true;
        }
        if(has_qr) {
            if(qr_solve(rhs,correction))return true;
            correction.assign(static_cast<std::size_t>(d.a.cols()),{});
            if(!prepare_svd(result))return false;
        }
        if(!has_svd)return false;
        std::vector<Scaled> coordinates(static_cast<std::size_t>(rank));
        for(Eigen::Index j=0;j<rank;++j) {
            Sum sum;
            for(Eigen::Index i=0;i<d.a.rows();++i)
                if(informative[static_cast<std::size_t>(i)]&&
                    !add_scaled_product(sum,svd.matrixU()(i,j),rhs[static_cast<std::size_t>(i)]))return false;
            coordinates[static_cast<std::size_t>(j)]=quotient(sum.finish_scaled(),split(svd.singularValues()(j)));
        }
        for(Eigen::Index j=0;j<static_cast<Eigen::Index>(support.size());++j) {
            Sum sum;
            for(Eigen::Index k=0;k<rank;++k)
                if(!add_scaled_product(sum,svd.matrixV()(j,k),coordinates[static_cast<std::size_t>(k)]))return false;
            auto p=sum.finish_scaled();
            if(p.fraction!=0.)p.exponent-=exponents[static_cast<std::size_t>(j)];
            correction[static_cast<std::size_t>(support[static_cast<std::size_t>(j)])]=p;
        }
        return true;
    }
};

Scaled difference(double a,double b) {
    const double r=a-b;
    if(std::isfinite(r))return split(r);
    Sum sum;add_product(sum,a,1.);add_product(sum,b,1.,-1.);return sum.finish_scaled();
}
struct Hit {Scaled alpha;int side{};};
Hit hit(const Data& d,const Vector& x,Eigen::Index j,Scaled p) {
    if(p.fraction>0.&&std::isfinite(d.hi(j)))return {quotient(difference(d.hi(j),x(j)),p),1};
    if(p.fraction<0.&&std::isfinite(d.lo(j)))return {quotient(difference(x(j),d.lo(j)),positive(p)),-1};
    return {{},0};
}
bool physical_update(double x,Scaled displacement,double& next) {
    const auto candidate=add(split(x),displacement);
    next=value(candidate);
    const auto scale=add(positive(split(x)),positive(displacement));
    if(std::isfinite(next)&&compare_positive(positive(candidate),product(scale,split(64.*eps)))>0)
        return true;
    // If even the scaled displacement is too small to affect any represented
    // coordinate, leave x unchanged. Otherwise accumulate the cancellation
    // with an exponent-separated product rather than forming an overflowing p.
    if(value(displacement)==0.&&displacement.fraction!=0.&&displacement.exponent<-1074) {
        next=x;return true;
    }
    Sum sum;add_product(sum,x,1.);
    if(!add_scaled_product(sum,1.,displacement))return false;
    next=sum.finish();return std::isfinite(next);
}
struct Step {bool valid{},boundary{},changed{};};
Step apply_step(const Data& d,const std::vector<Scaled>& correction,Mask& passive,Vector& x,
                BoundedLeastSquaresResult& result) {
    Scaled alpha=split(1.);
    for(Eigen::Index j=0;j<x.size();++j)if(passive[static_cast<std::size_t>(j)]) {
        const auto h=hit(d,x,j,correction[static_cast<std::size_t>(j)]);
        if(h.side!=0&&compare_positive(h.alpha,alpha)<0)alpha=h.alpha;
    }
    bool removed=false,changed=false;
    for(Eigen::Index j=0;j<x.size();++j)if(passive[static_cast<std::size_t>(j)]) {
        const auto p=correction[static_cast<std::size_t>(j)];
        const auto h=hit(d,x,j,p);
        double z=0.;
        if(h.side!=0&&compare_positive(h.alpha,alpha)<=0)
            z=h.side<0?d.lo(j):d.hi(j);
        else if(!physical_update(x(j),product(alpha,p),z))return {};
        // Exact represented feasibility, including another rounded hit.
        z=std::clamp(z,d.lo(j),d.hi(j));
        if(!std::isfinite(z))return {};
        changed|=z!=x(j);x(j)=z;
        if(z==d.lo(j)||z==d.hi(j)) {
            passive[static_cast<std::size_t>(j)]=0;removed=true;++result.boundary_hits;
        }
    }
    return {true,removed,changed};
}

bool optimize_support(const Data& d,Mask& passive,Vector& x,BoundedLeastSquaresResult& result) {
    for(;;) {
        const auto support=indices(passive);
        if(support.empty())return true;
        if(result.passive_solves>=d.options.maximum_passive_solves) {
            result.status=NumericalStatus::max_iterations;result.message="Passive-set solve limit reached";
            return false;
        }
        ++result.passive_solves;
        Factor factor(d,support);
        if(!factor.prepare(result)) {result.message="Passive factorization failed or column range unresolved";return false;}
        double previous=inf;
        for(std::size_t k=0;;++k) {
            if(k!=0)++result.refinements;
            const auto rhs=correction_rhs(d,x);
            std::vector<Scaled> correction;
            if(!factor.solve(x,rhs,correction,result)) {
                result.message="Passive correction outside numerical range or factorization failed";return false;
            }
            const auto step=apply_step(d,correction,passive,x,result);
            if(!step.valid){result.message="Feasible passive correction outside numerical range";return false;}
            if(step.boundary)break;
            const auto check=check_kkt(d,x,Mask(passive.size(),0));
            if(!check.valid){result.message="Original passive KKT check failed";return false;}
            result.relative_kkt=check.error;
            if(check.free_error<=d.options.relative_kkt_tolerance)return true;
            if(!step.changed||k==d.options.maximum_refinements||check.free_error>=previous) {
                result.status=NumericalStatus::tolerance_not_met;
                result.message="Passive solution did not meet original stationarity";
                return false;
            }
            previous=check.free_error;
        }
    }
}

bool separable_fit(const Data& d,Vector& x) {
    for(Eigen::Index j=0;j<x.size();++j)if(d.lo(j)<d.hi(j)) {
        const auto denominator=scalar_denominator(d.a,j);
        if(denominator.fraction==0.)continue; // objective independent
        Sum numerator;
        for(Eigen::Index i=0;i<d.a.rows();++i)add_product(numerator,d.a(i,j),d.b(i));
        // A finite physical bound can be optimal even when the unrestricted
        // scalar fit is unrepresentable. Clamp the signed quotient.
        const double z=std::clamp(value(quotient(numerator.finish_scaled(),denominator)),d.lo(j),d.hi(j));
        if(!std::isfinite(z))return false;
        x(j)=z;
    }
    return true;
}
bool finish(const Data& d,const Vector& x,BoundedLeastSquaresResult& result) {
    if(!x.allFinite()||(x.array()<d.lo.array()).any()||(x.array()>d.hi.array()).any())return false;
    std::vector<Scaled> rows(static_cast<std::size_t>(d.a.rows()));
    Vector residual(d.a.rows());int exponent=std::numeric_limits<int>::min();
    for(Eigen::Index i=0;i<residual.size();++i) {
        const auto r=exact_residual(d,x,i);
        rows[static_cast<std::size_t>(i)]=r;residual(i)=value(r);
        if(r.fraction!=0.)exponent=std::max(exponent,r.exponent);
    }
    double norm=0.;
    if(exponent!=std::numeric_limits<int>::min()) {
        double sum=0.;
        for(const auto r:rows) {
            const double z=std::scalbn(r.fraction,r.exponent-exponent);
            sum+=z*z;
        }
        norm=std::scalbn(std::sqrt(sum),exponent);
    }
    result.coefficients=x;result.residual=std::move(residual);result.residual_norm=norm;
    for(Eigen::Index j=0;j<x.size();++j)switch(position(d,x,j)) {
        case Position::fixed:++result.fixed_variables;break;
        case Position::lower:++result.lower_active;break;
        case Position::upper:++result.upper_active;break;
        case Position::free:++result.free_variables;break;
    }
    result.status=NumericalStatus::success;return true;
}
bool valid(const Matrix& a,const Vector& b,const Vector& lo,const Vector& hi,const BoundedLeastSquaresOptions& o) {
    const Eigen::Index n=a.cols();
    return a.rows()>0&&n>0&&b.size()==a.rows()&&a.allFinite()&&b.allFinite()&&
        (lo.size()==0||(lo.size()==n&&!lo.array().isNaN().any()&&(lo.array()<inf).all()))&&
        (hi.size()==0||(hi.size()==n&&!hi.array().isNaN().any()&&(hi.array()>-inf).all()))&&
        std::isfinite(o.relative_rank_tolerance)&&o.relative_rank_tolerance>=0.&&o.relative_rank_tolerance<1.&&
        std::isfinite(o.relative_kkt_tolerance)&&o.relative_kkt_tolerance>0.&&o.relative_kkt_tolerance<1.&&
        (o.initial.size()==0||(o.initial.size()==n&&o.initial.allFinite()));
}

} // namespace

BoundedLeastSquaresResult solve_bounded_least_squares(
    const Matrix& a,const Vector& b,const Vector& lower,const Vector& upper,
    const BoundedLeastSquaresOptions& options) {
    if(!valid(a,b,lower,upper,options))
        throw std::invalid_argument("Invalid bounded least-squares problem or options");
    const Eigen::Index n=a.cols();
    const Vector lo=lower.size()==0?Vector::Constant(n,-inf):lower;
    const Vector hi=upper.size()==0?Vector::Constant(n,inf):upper;
    if((lo.array()>hi.array()).any())throw std::invalid_argument("Bounded least-squares lower bound exceeds upper bound");
    Vector x=options.initial.size()==0?Vector::Zero(n):options.initial;
    if(options.initial.size()==0) {
        for(Eigen::Index j=0;j<n;++j)x(j)=std::clamp(0.,lo(j),hi(j));
    } else if((x.array()<lo.array()).any()||(x.array()>hi.array()).any())
        throw std::invalid_argument("Bounded least-squares warm start violates original bounds");
    const Data d{a,b,lo,hi,options,ordinary_range(a)&&ordinary_range(b)};
    BoundedLeastSquaresResult result;
    Mask passive(static_cast<std::size_t>(n)),blocked(static_cast<std::size_t>(n));
    for(Eigen::Index j=0;j<n;++j)passive[static_cast<std::size_t>(j)]=position(d,x,j)==Position::free;
    auto check=check_kkt(d,x,blocked);
    result.relative_kkt=check.error;
    if(!check.valid){result.message="Original KKT evaluation exceeded numerical range";return result;}
    if(check.error<=options.relative_kkt_tolerance) {
        if(!finish(d,x,result))result.message="Original coefficient feasibility check failed";
        return result;
    }
    if(options.maximum_passive_solves==0) {
        result.status=NumericalStatus::max_iterations;result.message="Passive-set solve limit reached";return result;
    }
    const auto all=indices(Mask(static_cast<std::size_t>(n),1));
    if(disjoint(a,all)) {
        ++result.passive_solves;
        if(!separable_fit(d,x)){result.message="Separable fit exceeds numerical range";return result;}
        check=check_kkt(d,x,blocked);result.relative_kkt=check.error;
        if(check.valid&&check.error<=options.relative_kkt_tolerance&&finish(d,x,result))return result;
        result.status=check.valid?NumericalStatus::tolerance_not_met:NumericalStatus::numerical_failure;
        result.message="Separable fit failed original physical KKT certificate";return result;
    }
    if(check.free_error>options.relative_kkt_tolerance)
        if(!optimize_support(d,passive,x,result))return result;
    for(;;) {
        check=check_kkt(d,x,blocked);result.relative_kkt=check.error;
        if(!check.valid){result.message="Original KKT evaluation exceeded numerical range";return result;}
        if(check.error<=options.relative_kkt_tolerance) {
            if(!finish(d,x,result))result.message="Original coefficient feasibility check failed";
            return result;
        }
        if(check.free_error>options.relative_kkt_tolerance) {
            result.status=NumericalStatus::tolerance_not_met;result.message="Passive physical stationarity unresolved";return result;
        }
        if(check.admit<0) {
            result.status=NumericalStatus::tolerance_not_met;result.message="No confirmed admissible bound coordinate; active set stalled";return result;
        }
        if(result.passive_solves>=options.maximum_passive_solves) {
            result.status=NumericalStatus::max_iterations;result.message="Passive-set solve limit reached";return result;
        }
        const Vector previous=x;
        passive[static_cast<std::size_t>(check.admit)]=1;++result.activations;
        if(!optimize_support(d,passive,x,result))return result;
        if((previous.array()==x.array()).all())blocked[static_cast<std::size_t>(check.admit)]=1;
        else std::fill(blocked.begin(),blocked.end(),0);
    }
}

} // namespace control_library

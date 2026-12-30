#include <control_library/variable_projection.hpp>
#include <control_library/differentiation.hpp>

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
using SVector=std::vector<Scaled>;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double eps=std::numeric_limits<double>::epsilon();

Scaled split(double x) {
    int e=0;const double f=std::frexp(x,&e);return {f,e};
}
Scaled positive(Scaled a){return {std::abs(a.fraction),a.exponent};}
Scaled negative(Scaled a){return {-a.fraction,a.exponent};}
Scaled add(Scaled a,Scaled b) {
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    const int e=std::max(a.exponent,b.exponent);
    auto c=split(std::scalbn(a.fraction,a.exponent-e)+std::scalbn(b.fraction,b.exponent-e));
    if(c.fraction!=0.)c.exponent+=e;
    return c;
}
Scaled product(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return {};
    auto c=split(a.fraction*b.fraction);c.exponent+=a.exponent+b.exponent;return c;
}
Scaled quotient(Scaled a,Scaled b) {
    if(a.fraction==0.)return {};
    auto c=split(a.fraction/b.fraction);c.exponent+=a.exponent-b.exponent;return c;
}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
int compare_positive(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return(a.fraction>0.)-(b.fraction>0.);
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
    constexpr int digits=std::numeric_limits<double>::digits;
    constexpr int subnormal=std::numeric_limits<double>::min_exponent-digits;
    constexpr int base=3*(subnormal+1-digits)-1;
    constexpr int limit=3*std::numeric_limits<double>::max_exponent+
                        3*std::numeric_limits<std::size_t>::digits+2;
    const int low=fa.exponent+fb.exponent+1-digits;
    if(low<base||low+3*digits+1>=limit)return false;
    sum.add(fa,fb,1.,false);return true;
}
bool add_scaled_exact(Sum& sum,Scaled a,Scaled b,double coefficient=1.) {
    if(a.fraction==0.||b.fraction==0.)return true;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
    fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    constexpr int digits=std::numeric_limits<double>::digits;
    constexpr int subnormal=std::numeric_limits<double>::min_exponent-digits;
    constexpr int base=3*(subnormal+1-digits)-1;
    constexpr int limit=3*std::numeric_limits<double>::max_exponent+
                        3*std::numeric_limits<std::size_t>::digits+2;
    const int low=fa.exponent+fb.exponent+1-digits;
    if(low<base||low+3*digits+1>=limit)return false;
    sum.add(fa,fb,coefficient,false);return true;
}
Scaled difference(double a,double b) {
    const double r=a-b;
    if(std::isfinite(r))return split(r);
    Sum sum;add_product(sum,a,1.);add_product(sum,b,1.,-1.);return sum.finish_scaled();
}
SVector scaled_vector(const Vector& v) {
    SVector result(static_cast<std::size_t>(v.size()));
    for(Eigen::Index i=0;i<v.size();++i)result[static_cast<std::size_t>(i)]=split(v(i));
    return result;
}
Vector represented(const SVector& v) {
    Vector x(static_cast<Eigen::Index>(v.size()));
    for(Eigen::Index i=0;i<x.size();++i)x(i)=value(v[static_cast<std::size_t>(i)]);
    return x;
}

template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x) {
    const double lo=std::scalbn(1.,-250),hi=std::scalbn(1.,250);
    return((x.array()==0.)||((x.array().abs()>=lo)&&(x.array().abs()<=hi))).all();
}

template<class Derived>
std::optional<SVector> matvec(const Eigen::MatrixBase<Derived>& a,const SVector& x) {
    const Vector xv=represented(x);
    bool ordinary=a.cols()==xv.size()&&xv.allFinite()&&ordinary_range(xv)&&ordinary_range(a);
    if(ordinary)for(Eigen::Index i=0;i<xv.size();++i)
        if(xv(i)==0.&&x[static_cast<std::size_t>(i)].fraction!=0.){ordinary=false;break;}
    Vector out,forward;
    if(ordinary) {
        out=a*xv;forward=a.cwiseAbs()*xv.cwiseAbs();
        ordinary=out.allFinite()&&forward.allFinite();
    }
    const double error=64.*eps*(static_cast<double>(a.cols())+4.);
    SVector result(static_cast<std::size_t>(a.rows()));
    for(Eigen::Index i=0;i<a.rows();++i) {
        if(ordinary&&(forward(i)==0.||std::abs(out(i))>error*forward(i))) {
            result[static_cast<std::size_t>(i)]=split(out(i));continue;
        }
        Sum sum;for(Eigen::Index j=0;j<a.cols();++j)
            if(!add_scaled_product(sum,a(i,j),x[static_cast<std::size_t>(j)]))return std::nullopt;
        result[static_cast<std::size_t>(i)]=sum.finish_scaled();
    }
    return result;
}
std::optional<Scaled> exact_combination(Scaled a,Scaled b,Scaled c={}) {
    const auto approximate=add(add(a,b),c);
    const auto magnitude=add(add(positive(a),positive(b)),positive(c));
    if(compare_positive(positive(approximate),product(magnitude,split(64.*eps)))>0)
        return approximate;
    if(magnitude.fraction==0.)return Scaled{};
    Sum sum;
    if(!add_scaled_product(sum,1.,a)||!add_scaled_product(sum,1.,b)||!add_scaled_product(sum,1.,c))
        return std::nullopt;
    return sum.finish_scaled();
}

struct Factor {
    Matrix normalized,U,V,R;
    Vector singular;
    std::vector<int> exponents;
    bool qr{};
    Eigen::Index rank{};
    bool prepare(const Matrix& a,const VariableProjectionOptions& o,VariableProjectionEvaluation& result) {
        normalized.resize(a.rows(),a.cols());exponents.resize(static_cast<std::size_t>(a.cols()));
        for(Eigen::Index j=0;j<a.cols();++j) {
            const double scale=a.col(j).cwiseAbs().maxCoeff();
            const int e=scale==0.?0:std::ilogb(scale);exponents[static_cast<std::size_t>(j)]=e;
            for(Eigen::Index i=0;i<a.rows();++i) {
                const double x=a(i,j);
                normalized(i,j)=std::scalbn(x,-e);
                if(!std::isfinite(normalized(i,j))||std::scalbn(normalized(i,j),e)!=x)return false;
            }
        }
        if(!o.force_svd&&o.relative_rank_tolerance<=1e-12&&a.rows()>=a.cols()) {
            ++result.qr_factorizations;
            Eigen::ColPivHouseholderQR<Matrix> factor(normalized);
            const auto pivots=factor.matrixR().diagonal().cwiseAbs().eval();
            const double largest=pivots.maxCoeff(),smallest=pivots.minCoeff();
            if(factor.rank()==a.cols()&&largest>0.&&smallest/largest>=1e-7) {
                const Eigen::Index n=a.cols();
                U=factor.householderQ()*Matrix::Identity(a.rows(),n);
                R=factor.matrixR().topLeftCorner(n,n).template triangularView<Eigen::Upper>();
                V=factor.colsPermutation().toDenseMatrix().cast<double>();
                if(U.allFinite()&&R.allFinite()&&V.allFinite()) {
                    qr=true;rank=n;result.rank=rank;result.rank_available=true;return true;
                }
            }
        }
        ++result.svd_factorizations;
        Eigen::JacobiSVD<Matrix> factor(normalized,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(factor.info()!=Eigen::Success||!factor.singularValues().allFinite()||
            !factor.matrixU().allFinite()||!factor.matrixV().allFinite())return false;
        singular=factor.singularValues();
        const double cutoff=o.relative_rank_tolerance*singular(0);
        while(rank<singular.size()&&singular(rank)>cutoff)++rank;
        // A strict rounded inequality already orders the represented
        // operands correctly. A positive first-excluded value equal to
        // the rounded cutoff can still exceed the exact represented
        // product; resolve only that tie, not the numerical spectrum.
        if(rank<singular.size()&&singular(rank)>0.&&singular(rank)==cutoff) {
            Sum comparison;
            add_product(comparison,singular(rank),1.);
            add_product(comparison,o.relative_rank_tolerance,singular(0),-1.);
            if(comparison.finish_scaled().fraction>0.) {
                // All equal singular values have exactly the same margin.
                do {++rank;} while(rank<singular.size()&&singular(rank)==cutoff);
            }
        }
        result.rank=rank;result.rank_available=true;
        if(rank!=a.cols())return false;
        U=factor.matrixU();V=factor.matrixV();return true;
    }
    std::optional<SVector> triangular(const SVector& rhs,bool transpose) const {
        if(!qr) {
            SVector result=rhs;
            for(Eigen::Index i=0;i<singular.size();++i)
                result[static_cast<std::size_t>(i)]=quotient(result[static_cast<std::size_t>(i)],split(singular(i)));
            return result;
        }
        SVector result(rhs.size());
        const auto n=static_cast<Eigen::Index>(rhs.size());
        // Direct triangular solves in exponent-separated coordinates. No
        // normal matrix and no raw inverse are formed even for large inputs.
        for(Eigen::Index k=0;k<n;++k) {
            const Eigen::Index i=transpose?k:n-1-k;
            Sum sum;
            if(!add_scaled_product(sum,1.,rhs[static_cast<std::size_t>(i)]))return std::nullopt;
            for(Eigen::Index j=transpose?0:i+1;j<(transpose?i:n);++j) {
                const double v=transpose?R(j,i):R(i,j);
                if(!add_scaled_product(sum,-v,result[static_cast<std::size_t>(j)]))return std::nullopt;
            }
            result[static_cast<std::size_t>(i)]=quotient(sum.finish_scaled(),split(R(i,i)));
        }
        return result;
    }
    std::optional<SVector> solve(const SVector& rhs) const {
        const auto u=matvec(U.transpose(),rhs);
        if(!u)return std::nullopt;
        const auto t=triangular(*u,false);
        if(!t)return std::nullopt;
        return matvec(V,*t);
    }
    std::optional<SVector> inverse_transpose(const SVector& rhs) const {
        const auto v=matvec(V.transpose(),rhs);
        if(!v)return std::nullopt;
        const auto t=triangular(*v,true);
        if(!t)return std::nullopt;
        return matvec(U,*t);
    }
    std::optional<SVector> projection(const SVector& rhs) const {
        const auto u=matvec(U.transpose(),rhs);
        return u?matvec(U,*u):std::nullopt;
    }
    std::optional<Vector> physical(const SVector& z) const {
        Vector c(static_cast<Eigen::Index>(z.size()));
        for(Eigen::Index j=0;j<c.size();++j) {
            auto a=z[static_cast<std::size_t>(j)];a.exponent-=exponents[static_cast<std::size_t>(j)];
            c(j)=value(a);
            if(!std::isfinite(c(j)))return std::nullopt;
        }
        return c;
    }
    SVector normalized_coefficients(const Vector& c) const {
        auto z=scaled_vector(c);
        for(std::size_t j=0;j<z.size();++j)if(z[j].fraction!=0.)z[j].exponent+=exponents[j];
        return z;
    }
};

struct Rows {SVector residual,forward;};
Rows residual_rows(const VariableProjectionModel& m,const Vector& y,const Vector& c) {
    Rows rows{SVector(static_cast<std::size_t>(y.size())),SVector(static_cast<std::size_t>(y.size()))};
    for(Eigen::Index i=0;i<y.size();++i) {
        Sum residual,forward;
        add_product(residual,y(i),1.,-1.);add_product(forward,std::abs(y(i)),1.);
        if(m.offset.size()) {
            add_product(residual,m.offset(i),1.);add_product(forward,std::abs(m.offset(i)),1.);
        }
        for(Eigen::Index j=0;j<c.size();++j) {
            add_product(residual,m.design(i,j),c(j));
            add_product(forward,std::abs(m.design(i,j)),std::abs(c(j)));
        }
        rows.residual[static_cast<std::size_t>(i)]=residual.finish_scaled();
        rows.forward[static_cast<std::size_t>(i)]=forward.finish_scaled();
    }
    return rows;
}
std::pair<Scaled,Scaled> exact_cross(const Matrix& a,const VariableProjectionModel& m,
    const Vector& y,const Vector& c,Eigen::Index j,bool need_forward) {
    Sum gradient,scale;
    for(Eigen::Index i=0;i<y.size();++i) {
        const double v=a(i,j);
        if(v==0.)continue;
        const auto vf=Sum::split(v),av=Sum::split(std::abs(v));
        add_product(gradient,v,y(i),-1.);
        if(need_forward)add_product(scale,std::abs(v),std::abs(y(i)));
        if(m.offset.size()) {
            add_product(gradient,v,m.offset(i));
            if(need_forward)add_product(scale,std::abs(v),std::abs(m.offset(i)));
        }
        for(Eigen::Index k=0;k<c.size();++k)if(m.design(i,k)!=0.&&c(k)!=0.) {
            gradient.add(vf,Sum::split(m.design(i,k)),c(k),false);
            if(need_forward)scale.add(av,Sum::split(std::abs(m.design(i,k))),std::abs(c(k)),false);
        }
    }
    return {gradient.finish_scaled(),need_forward?scale.finish_scaled():Scaled{}};
}
Scaled cross_scale(const Matrix& a,const Rows& rows,Eigen::Index j) {
    Scaled denom{};
    for(Eigen::Index i=0;i<a.rows();++i)denom=add(denom,
        product(positive(split(a(i,j))),rows.forward[static_cast<std::size_t>(i)]));
    return denom;
}
double stationarity(const VariableProjectionModel& m,const Vector& y,const Vector& c,
                    const Rows& rows,double tolerance) {
    const auto approx=matvec(m.design.transpose(),rows.residual);
    const double allowance=32.*eps*(static_cast<double>(y.size())+4.);
    double worst=0.;
    for(Eigen::Index j=0;j<c.size();++j) {
        const auto scale=cross_scale(m.design,rows,j);
        if(approx&&scale.fraction!=0.&&allowance<.25) {
            const auto g=(*approx)[static_cast<std::size_t>(j)];
            const double q=value(quotient(positive(g),scale));
            if(std::isfinite(q)) {
                const double upper=(q+allowance)/(1.-allowance);
                const double lower=std::max(0.,q-allowance)/(1.+allowance);
                if(upper<=tolerance||lower>tolerance) {worst=std::max(worst,upper);continue;}
            }
        }
        const auto [g,d]=exact_cross(m.design,m,y,c,j,true);
        if(g.fraction==0.)continue;
        if(d.fraction==0.)return inf;
        const double q=value(quotient(positive(g),d));
        if(!std::isfinite(q))return inf;
        worst=std::max(worst,std::nextafter(q*(1.+16.*eps),inf));
    }
    return worst;
}
// A column-proportional derivative changes only the linear coefficient
// coordinates, not the column space. Its projected residual tangent is
// exactly zero when there is no offset derivative. Detect this by original
// cross-products, not by the size of a rounded projected tangent.
bool span_preserving(const VariableProjectionModel& m,Eigen::Index j) {
    if(m.offset_jacobian.size()&&!m.offset_jacobian.col(j).isZero(0.))return false;
    const auto& d=m.design_derivatives[static_cast<std::size_t>(j)];
    for(Eigen::Index k=0;k<m.design.cols();++k) {
        Eigen::Index pivot=0;
        m.design.col(k).cwiseAbs().maxCoeff(&pivot);
        const double a=m.design(pivot,k),b=d(pivot,k);
        if(b==0.) {
            if(!d.col(k).isZero(0.))return false;
            continue;
        }
        for(Eigen::Index i=0;i<m.design.rows();++i)if(i!=pivot) {
            const double x=d(i,k),y=m.design(i,k);
            if(x==0.||y==0.) {if(x!=0.||y!=0.)return false;continue;}
            const double p=a*x,q=b*y;
            const double margin=p-q,error=16.*eps*(std::abs(p)+std::abs(q));
            if(std::isfinite(margin)&&std::isfinite(error)&&std::isnormal(p)&&std::isnormal(q)&&
                std::abs(margin)>error)return false;
            Sum sum;add_product(sum,a,x);add_product(sum,b,y,-1.);
            if(sum.finish_scaled().fraction!=0.)return false;
        }
    }
    return true;
}

bool exact_in_span(const Factor& factor,const Vector& rhs,std::size_t refinements) {
    if(rhs.isZero(0.))return true;
    // A represented multiple of any normalized column has a trivial exact
    // span proof, including a pure offset derivative. Avoid relying on an
    // ill-conditioned numerical inverse to recover its unit coordinate.
    for(Eigen::Index j=0;j<factor.normalized.cols();++j) {
        Eigen::Index pivot=0;
        factor.normalized.col(j).cwiseAbs().maxCoeff(&pivot);
        const double a=factor.normalized(pivot,j),b=rhs(pivot);
        if(a==0.||b==0.)continue;
        bool proportional=true;
        for(Eigen::Index i=0;i<rhs.size();++i)if(i!=pivot) {
            const double x=rhs(i),y=factor.normalized(i,j);
            if(x==0.||y==0.) {if(x!=0.||y!=0.){proportional=false;break;}continue;}
            const double p=a*x,q=b*y;
            const double margin=p-q,error=16.*eps*(std::abs(p)+std::abs(q));
            if(std::isfinite(margin)&&std::isfinite(error)&&std::isnormal(p)&&std::isnormal(q)&&
                std::abs(margin)>error){proportional=false;break;}
            Sum sum;add_product(sum,a,x);add_product(sum,b,y,-1.);
            if(sum.finish_scaled().fraction!=0.){proportional=false;break;}
        }
        if(proportional)return true;
    }
    const auto target=scaled_vector(rhs);
    auto z=factor.solve(target);
    if(!z)return false;
    for(std::size_t pass=0;;++pass) {
        SVector correction(target.size());bool zero=true;
        for(Eigen::Index i=0;i<factor.normalized.rows();++i) {
            Sum sum;add_product(sum,rhs(i),1.);
            for(Eigen::Index j=0;j<factor.normalized.cols();++j)
                if(!add_scaled_product(sum,-factor.normalized(i,j),(*z)[static_cast<std::size_t>(j)]))
                    return false;
            const auto r=sum.finish_scaled();
            correction[static_cast<std::size_t>(i)]=r;zero&=r.fraction==0.;
        }
        // Every physical represented row equation must be exactly zero,
        // not just a small reconstructed residual or truncated rank.
        if(zero)return true;
        if(pass==refinements)return false;
        const auto dz=factor.solve(correction);
        if(!dz)return false;
        bool changed=false;
        for(std::size_t j=0;j<z->size();++j) {
            const auto next=exact_combination((*z)[j],(*dz)[j]);
            if(!next)return false;
            changed|=next->fraction!=(*z)[j].fraction||next->exponent!=(*z)[j].exponent;
            (*z)[j]=*next;
        }
        if(!changed)return false;
    }
}

bool general_span_proof(const VariableProjectionModel& m,const Factor& factor,Eigen::Index j,
                        std::size_t refinements) {
    const auto& d=m.design_derivatives[static_cast<std::size_t>(j)];
    for(Eigen::Index k=0;k<d.cols();++k)if(!d.col(k).isZero(0.)&&
        !exact_in_span(factor,d.col(k),refinements))return false;
    return !m.offset_jacobian.size()||m.offset_jacobian.col(j).isZero(0.)||
        exact_in_span(factor,m.offset_jacobian.col(j),refinements);
}
Scaled maximum_magnitude(const SVector& x) {
    Scaled maximum{};
    for(const auto a:x)if(compare_positive(positive(a),maximum)>0)maximum=positive(a);
    return maximum;
}

std::optional<SVector> partial(const VariableProjectionModel& m,const Vector& c,Eigen::Index j) {
    const auto& derivative=m.design_derivatives[static_cast<std::size_t>(j)];
    auto result=matvec(derivative,scaled_vector(c));
    if(!result)return std::nullopt;
    if(m.offset_jacobian.size())for(Eigen::Index i=0;i<derivative.rows();++i) {
        const auto a=(*result)[static_cast<std::size_t>(i)],b=split(m.offset_jacobian(i,j));
        const auto approx=add(a,b),magnitude=add(positive(a),positive(b));
        if(compare_positive(positive(approx),product(magnitude,split(64.*eps)))>0) {
            (*result)[static_cast<std::size_t>(i)]=approx;
        } else {
            // Recover tails when the original design-derivative image
            // and nonlinear offset derivative severely cancel.
            Sum sum;add_product(sum,m.offset_jacobian(i,j),1.);
            for(Eigen::Index k=0;k<c.size();++k)add_product(sum,derivative(i,k),c(k));
            (*result)[static_cast<std::size_t>(i)]=sum.finish_scaled();
        }
    }
    return result;
}
std::optional<SVector> cross_rhs(const VariableProjectionModel& m,const Vector& y,const Vector& c,
                                  const Rows& rows,const Factor& factor,Eigen::Index j) {
    const auto& derivative=m.design_derivatives[static_cast<std::size_t>(j)];
    auto q=matvec(derivative.transpose(),rows.residual);
    const double guard=64.*eps*(static_cast<double>(y.size())+static_cast<double>(c.size())+4.);
    if(!q)q=SVector(static_cast<std::size_t>(c.size()));
    for(Eigen::Index k=0;k<c.size();++k) {
        auto a=(*q)[static_cast<std::size_t>(k)];
        const auto denominator=cross_scale(derivative,rows,k);
        // The exact original residual may contain a tail discarded by its
        // rounded scaled representation. Recompute weighted triple products
        // for cancellation-sensitive derivative inner products.
        if(compare_positive(positive(a),product(denominator,split(guard)))<=0)
            a=exact_cross(derivative,m,y,c,k,false).first;
        if(a.fraction!=0.)a.exponent-=factor.exponents[static_cast<std::size_t>(k)];
        (*q)[static_cast<std::size_t>(k)]=a;
    }
    return q;
}
std::optional<Scaled> dot(const SVector& a,const SVector& b) {
    Sum sum;
    for(std::size_t i=0;i<a.size();++i)
        if(!add_scaled_exact(sum,a[i],b[i]))return std::nullopt;
    return sum.finish_scaled();
}
bool valid_options(const VariableProjectionOptions& o) {
    return std::isfinite(o.relative_rank_tolerance)&&o.relative_rank_tolerance>=0.&&o.relative_rank_tolerance<1.&&
        std::isfinite(o.linear_stationarity_tolerance)&&o.linear_stationarity_tolerance>0.&&o.linear_stationarity_tolerance<1.;
}
bool valid_nonlinear(const NonlinearLeastSquaresOptions& o) {
    const auto positive_finite=[](double x){return std::isfinite(x)&&x>0.;};
    return o.max_iterations>=1&&positive_finite(o.gradient_tolerance)&&
        positive_finite(o.step_tolerance)&&positive_finite(o.initial_damping)&&positive_finite(o.difference_step);
}
void check_shape(const VariableProjectionModel& m,const Vector& y) {
    const Eigen::Index n=m.design.cols(),p=static_cast<Eigen::Index>(m.design_derivatives.size());
    if(n<=0||m.design.rows()!=y.size()||(m.offset.size()&&m.offset.size()!=y.size())||
        (!m.offset.size()&&m.offset_jacobian.size())||
        (m.offset.size()&&p>0&&(m.offset_jacobian.rows()!=y.size()||m.offset_jacobian.cols()!=p))||
        (p==0&&m.offset_jacobian.size()))
        throw std::invalid_argument("Invalid variable-projection model dimensions");
    for(const auto& d:m.design_derivatives)if(d.rows()!=y.size()||d.cols()!=n)
        throw std::invalid_argument("Variable-projection design derivative dimension mismatch");
}
bool finite_model(const VariableProjectionModel& m) {
    if(!m.design.allFinite()||!m.offset.allFinite()||!m.offset_jacobian.allFinite())return false;
    for(const auto& d:m.design_derivatives)if(!d.allFinite())return false;
    return true;
}
bool exact_reduced_gradient_met(const VariableProjectionEvaluation& e,double tolerance) {
    const auto& J=e.jacobian;const auto& r=e.residual;
    for(Eigen::Index j=0;j<J.cols();++j) {
        Sum sum;
        for(Eigen::Index i=0;i<J.rows();++i)add_product(sum,J(i,j),r(i));
        Sum copy=sum;const auto g=copy.finish_scaled();
        if(g.fraction==0.)continue;
        add_product(sum,tolerance,1.,g.fraction>0.?-1.:1.);
        const auto difference=sum.finish_scaled();
        if((g.fraction>0.&&difference.fraction>0.)||
           (g.fraction<0.&&difference.fraction<0.))return false;
    }
    return true;
}

} // namespace

VariableProjectionEvaluation evaluate_variable_projection(
    const VariableProjectionModel& model,const Vector& observations,const VariableProjectionOptions& options) {
    if(observations.size()==0||!observations.allFinite()||!valid_options(options))
        throw std::invalid_argument("Invalid variable-projection observations or options");
    check_shape(model,observations);
    VariableProjectionEvaluation result;
    if(!finite_model(model)){result.message="Nonfinite separable model evaluation";return result;}
    Factor factor;
    if(!factor.prepare(model.design,options,result)) {
        result.message=result.rank_available&&result.rank<model.design.cols()?
            "Design does not have resolved full numerical column rank":
            "Design factorization or column range unresolved";
        return result;
    }
    SVector rhs(static_cast<std::size_t>(observations.size()));
    for(Eigen::Index i=0;i<observations.size();++i)
        rhs[static_cast<std::size_t>(i)]=model.offset.size()?difference(observations(i),model.offset(i)):split(observations(i));
    const auto z=factor.solve(rhs);
    auto c=z?factor.physical(*z):std::nullopt;
    if(!c){result.message="Linear projection coefficients outside numerical range";return result;}
    auto rows=residual_rows(model,observations,*c);
    double error=stationarity(model,observations,*c,rows,options.linear_stationarity_tolerance);
    for(std::size_t k=0;k<options.maximum_linear_refinements&&error>options.linear_stationarity_tolerance;++k) {
        ++result.linear_refinements;
        SVector correction=rows.residual;for(auto& x:correction)x=negative(x);
        const auto dz=factor.solve(correction);
        if(!dz)break;
        auto next=factor.normalized_coefficients(*c);
        bool valid=true;
        for(std::size_t j=0;j<next.size();++j) {
            const auto a=exact_combination(next[j],(*dz)[j]);
            if(!a){valid=false;break;}next[j]=*a;
        }
        if(!valid)break;
        auto trial=factor.physical(next);
        if(!trial)break;
        auto trial_rows=residual_rows(model,observations,*trial);
        const double next_error=stationarity(model,observations,*trial,trial_rows,options.linear_stationarity_tolerance);
        if(!(next_error<error))break;
        c=std::move(trial);rows=std::move(trial_rows);error=next_error;
    }
    result.coefficients=*c;result.residual=represented(rows.residual);result.linear_stationarity=error;
    if(error>options.linear_stationarity_tolerance) {
        result.status=NumericalStatus::tolerance_not_met;
        result.message="Original linear stationarity did not meet tolerance";return result;
    }
    if(!result.residual.allFinite()) {result.message="Original residual outside binary64 range";return result;}
    const Eigen::Index p=static_cast<Eigen::Index>(model.design_derivatives.size());
    const Eigen::Index n=observations.size();
    Matrix jacobian(n,p);Vector partial_gradient(p);
    double reduced_norm=0.,partial_norm=0.;
    for(Eigen::Index j=0;j<p;++j) {
        const auto v=partial(model,*c,j);
        if(!v){result.message="Partial derivative products outside numerical range";return result;}
        const auto pg=dot(*v,rows.residual);
        if(!pg){result.message="Original partial-gradient range unresolved";return result;}
        partial_gradient(j)=value(*pg);
        if(pg->fraction!=0.)partial_norm=std::max(partial_norm,std::nextafter(value(positive(*pg)),inf));
        const auto general=[&]() {
            ++result.span_proof_attempts;
            return general_span_proof(model,factor,j,options.maximum_linear_refinements);
        };
        bool zero=span_preserving(model,j);
        if(!zero) {
            const auto q=cross_rhs(model,observations,*c,rows,factor,j);
            const auto projection=factor.projection(*v);
            const auto transpose_term=q?factor.inverse_transpose(*q):std::nullopt;
            if(!projection||!transpose_term) {
                if(!(zero=general())) {
                    result.message="Reduced derivative factor solves failed or range unresolved";return result;
                }
            } else {
                // Golub-Pereyra derivative for r=Phi*c+h-y:
                // (I-Phi Phi^+) (Phi_j c+h_j) - (Phi^+)^T Phi_j^T r.
                SVector tangent(static_cast<std::size_t>(n));bool valid=true;
                for(Eigen::Index i=0;i<n;++i) {
                    const auto k=static_cast<std::size_t>(i);
                    const auto a=exact_combination((*v)[k],negative((*projection)[k]),negative((*transpose_term)[k]));
                    if(!a){valid=false;break;}tangent[k]=*a;
                }
                const auto scale=add(add(maximum_magnitude(*v),maximum_magnitude(*projection)),
                    maximum_magnitude(*transpose_term));
                if(!valid||(scale.fraction!=0.&&compare_positive(maximum_magnitude(tangent),
                    product(scale,split(1e-5)))<=0))zero=general();
                if(!zero) {
                    if(!valid){result.message="Reduced derivative cancellation range unresolved";return result;}
                    for(Eigen::Index i=0;i<n;++i) {
                        jacobian(i,j)=value(tangent[static_cast<std::size_t>(i)]);
                        if(!std::isfinite(jacobian(i,j))) {
                            result.message="Reduced Jacobian outside binary64 range";return result;
                        }
                    }
                }
            }
        }
        if(zero) {
            // The projector and residual have zero tangent when every
            // design and offset derivative lies in the same column space.
            // This is an exact structural proof, not clipping a small J.
            ++result.span_preserving_derivatives;jacobian.col(j).setZero();continue;
        }
        const auto rg=dot(scaled_vector(jacobian.col(j)),rows.residual);
        if(!rg){result.message="Reduced gradient range unresolved";return result;}
        reduced_norm=std::max(reduced_norm,value(positive(*rg)));
    }
    result.jacobian=std::move(jacobian);result.partial_gradient=std::move(partial_gradient);
    result.partial_gradient_norm=partial_norm;result.reduced_gradient_norm=reduced_norm;
    result.status=NumericalStatus::success;return result;
}

VariableProjectionResult solve_variable_projection(
    const std::function<VariableProjectionModel(const Vector&)>& model,
    const Vector& observations,const Vector& initial,const VariableProjectionOptions& options) {
    if(!model||observations.size()==0||!observations.allFinite()||initial.size()==0||!initial.allFinite()||
        !valid_options(options)||!valid_nonlinear(options.nonlinear)||options.maximum_model_evaluations==0)
        throw std::invalid_argument("Invalid variable-projection problem or options");
    VariableProjectionResult result;result.nonlinear_parameters=initial;
    struct Cached {Vector theta;VariableProjectionEvaluation e;};
    struct BudgetExhausted {};
    std::optional<Cached> accepted,last;
    Eigen::Index columns=0;
    const auto same=[](const Vector& a,const Vector& b){return(a.array()==b.array()).all();};
    const auto evaluate=[&](const Vector& theta)->const Cached& {
        if(last&&same(theta,last->theta))return *last;
        if(accepted&&same(theta,accepted->theta))return *accepted;
        if(result.model_evaluations==options.maximum_model_evaluations)throw BudgetExhausted{};
        ++result.model_evaluations;
        VariableProjectionEvaluation e;
        try {
            const auto m=model(theta);
            if(static_cast<Eigen::Index>(m.design_derivatives.size())!=initial.size())
                throw std::invalid_argument("Variable-projection callback must provide one derivative per nonlinear coordinate");
            if(columns!=0&&m.design.cols()!=columns)
                throw std::invalid_argument("Variable-projection linear dimension changed");
            if(columns==0)columns=m.design.cols();
            e=evaluate_variable_projection(m,observations,options);
        } catch(const std::domain_error&) {
            e.message="Separable model trial outside its domain";
        } catch(const NonfiniteEvaluation&) {
            e.message="Nonfinite separable model trial";
        }
        result.qr_factorizations+=e.qr_factorizations;result.svd_factorizations+=e.svd_factorizations;
        if(!e.complete()) {
            ++result.invalid_evaluations;
            if(columns>0&&e.rank_available&&e.rank<columns)
                ++result.rank_rejections;
        }
        last=Cached{theta,std::move(e)};return *last;
    };
    const auto& first=evaluate(initial);
    accepted=first;
    if(!accepted->e.complete()) {
        result.evaluation=accepted->e;result.message=accepted->e.message;return result;
    }
    LeastSquaresProblem problem;
    const double nan=std::numeric_limits<double>::quiet_NaN();
    problem.residual=[&](const Vector& theta)->Vector {
        const auto& e=evaluate(theta).e;
        return e.complete()?e.residual:Vector::Constant(observations.size(),nan);
    };
    problem.jacobian=[&](const Vector& theta)->Matrix {
        const auto& cached=evaluate(theta);
        if(!cached.e.complete())return Matrix::Constant(observations.size(),initial.size(),nan);
        if(!accepted||!same(theta,accepted->theta)){accepted=cached;++result.accepted_updates;}
        return accepted->e.jacobian;
    };
    try {
        const auto fit=solve_nonlinear_least_squares(problem,initial,options.nonlinear);
        result.nonlinear_parameters=fit.solution;result.status=fit.status;result.iterations=fit.iterations;
    } catch(const BudgetExhausted&) {
        result.nonlinear_parameters=accepted->theta;result.status=NumericalStatus::max_iterations;
        result.message="Variable-projection model evaluation budget exhausted";
    }
    const Cached* final=nullptr;
    if(accepted&&same(result.nonlinear_parameters,accepted->theta))final=&*accepted;
    else if(last&&same(result.nonlinear_parameters,last->theta))final=&*last;
    if(!final||!final->e.complete()) {
        result.status=NumericalStatus::numerical_failure;
        result.message="Final reduced point has no valid cached analytic evaluation";return result;
    }
    result.evaluation=final->e;result.residual_norm=final->e.residual.stableNorm();
    const double tolerance=options.nonlinear.gradient_tolerance;
    // Do not infer joint local stationarity merely from the reduced LM exit.
    // The original fitted linear equations have their own certificate, and
    // both represented reduced and original partial gradients must agree
    // with the requested first-order accuracy.
    if(exact_reduced_gradient_met(result.evaluation,tolerance)&&
        result.evaluation.partial_gradient_norm<=tolerance) {
        result.status=NumericalStatus::success;result.message.clear();
    } else if(result.status==NumericalStatus::success) {
        result.status=NumericalStatus::tolerance_not_met;
        result.message="Original partial or reduced nonlinear stationarity not certified";
    }
    return result;
}

} // namespace control_library

#include <control_library/group_sparse_least_squares.hpp>

#include "quadratic_cost_accumulator.hpp"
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
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double tiny=std::numeric_limits<double>::denorm_min();
constexpr double inf=std::numeric_limits<double>::infinity();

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
Scaled nonnegative(Scaled a){return a.fraction>0.?a:Scaled{};}
Scaled norm(const std::vector<Scaled>& a) {
    int e=std::numeric_limits<int>::min();
    for(const auto x:a)if(x.fraction!=0.)e=std::max(e,x.exponent);
    if(e==std::numeric_limits<int>::min())return {};
    double sum=0.,correction=0.;
    for(const auto x:a) {
        const double z=std::scalbn(x.fraction,x.exponent-e);
        const double y=z*z-correction,t=sum+y;
        correction=(t-sum)-y;sum=t;
    }
    auto r=split(std::sqrt(sum));r.exponent+=e;return r;
}
template<class Derived> Scaled norm_vector(const Eigen::MatrixBase<Derived>& x) {
    // All callers have finite represented coefficient vectors. Their
    // maximum absolute value determines exactly the same common binary
    // exponent as the largest individual frexp exponent, without a buffer.
    if(x.size()==0)return {};
    const double peak=x.cwiseAbs().maxCoeff();if(peak==0.)return {};
    int e=0;std::frexp(peak,&e);
    double sum=0.,correction=0.;
    for(Eigen::Index i=0;i<x.size();++i) {
        // Both scalings represent x(i)*2^-e, rounded only at the final
        // scaled value. Preserve the original chronological compensation.
        const double z=std::scalbn(x(i),-e);
        const double y=z*z-correction,t=sum+y;
        correction=(t-sum)-y;sum=t;
    }
    auto r=split(std::sqrt(sum));r.exponent+=e;return r;
}
void add_product(Sum& sum,double a,double b,double sign=1.) {
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}

template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x) {
    const double lo=std::scalbn(1.,-200),hi=std::scalbn(1.,200);
    return((x.array()==0.)||((x.array().abs()>=lo)&&(x.array().abs()<=hi))).all();
}

struct Group {
    Eigen::Index begin{},size{};
    double penalty{},max_a{};
    Scaled curvature,local_curvature,data_gradient_norm;
    bool diagonal_curvature{};
};
struct Data {
    const Matrix& a;const Vector& b;const GroupSparseLeastSquaresOptions& o;
    std::vector<Group> groups;
    bool ordinary;
    bool constrained(Eigen::Index j) const {
        return !o.nonnegative.empty()&&o.nonnegative[static_cast<std::size_t>(j)]!=0;
    }
};

bool build_groups(Data& d,const std::vector<Eigen::Index>& offsets,const Vector& penalties) {
    Sum global;
    for(Eigen::Index k=0;k<penalties.size();++k) {
        const auto begin=offsets[static_cast<std::size_t>(k)],end=offsets[static_cast<std::size_t>(k+1)];
        Group g{begin,end-begin,penalties(k),0.,{},{},{},false};
        std::vector<Scaled> data_gradient(static_cast<std::size_t>(g.size));
        Sum total;Scaled maximum{};bool disjoint=true;
        for(Eigen::Index i=0;i<d.a.rows();++i) {
            bool occupied=false;
            for(Eigen::Index j=begin;j<end;++j)if(d.a(i,j)!=0.) {
                if(occupied)disjoint=false;
                occupied=true;
            }
        }
        bool orthogonal=disjoint;
        if(!orthogonal&&g.size<=16) {
            // Small dense orthogonal groups deserve the same diagonal
            // curvature bound as disjoint row supports. An ordinary
            // nonzero-dot screen avoids exact work for coupled groups;
            // only exact signed product cancellation proves orthogonality.
            orthogonal=true;
            const double allowance=32.*eps*(static_cast<double>(d.a.rows())+4.);
            for(Eigen::Index j=begin;j<end&&orthogonal;++j)
                for(Eigen::Index k=j+1;k<end;++k) {
                    if(d.ordinary&&allowance<.25) {
                        const double dot=d.a.col(j).dot(d.a.col(k));
                        const double magnitude=d.a.col(j).cwiseAbs().dot(d.a.col(k).cwiseAbs());
                        if(std::isfinite(dot)&&std::isfinite(magnitude)&&std::abs(dot)>allowance*magnitude) {
                            orthogonal=false;break;
                        }
                    }
                    Sum dot;
                    for(Eigen::Index i=0;i<d.a.rows();++i)add_product(dot,d.a(i,j),d.a(i,k));
                    if(dot.finish_scaled().fraction!=0.){orthogonal=false;break;}
                }
        }
        g.diagonal_curvature=orthogonal;
        for(Eigen::Index j=begin;j<end;++j) {
            Sum column,moment;
            for(Eigen::Index i=0;i<d.a.rows();++i) {
                const double a=d.a(i,j);
                g.max_a=std::max(g.max_a,std::abs(a));
                add_product(column,a,a);add_product(moment,a,d.b(i));
            }
            data_gradient[static_cast<std::size_t>(j-begin)]=moment.finish_scaled();
            if(!total.merge(column))return false;
            const auto v=column.finish_scaled(); // no merge after finish
            if(compare_positive(v,maximum)>0)maximum=v;
        }
        if(!global.merge(total))return false;
        g.local_curvature=orthogonal?maximum:total.finish_scaled();
        g.data_gradient_norm=norm(data_gradient);
        g.curvature=g.local_curvature;
        // Round a positive upper curvature outward. The disjoint-row
        // shortcut uses max column sum rather than total Frobenius sum.
        g.curvature=product(g.curvature,split(1.+16.*eps));
        d.groups.push_back(g);
    }
    if(!d.o.use_group_curvature) {
        const auto bound=product(global.finish_scaled(),split(1.+16.*eps));
        for(auto& g:d.groups)if(g.curvature.fraction!=0.)g.curvature=bound;
    }
    return true;
}

struct Gradient {
    std::vector<Scaled> g,forward;
};
std::pair<Scaled,Scaled> exact_coordinate(const Data& d,const Vector& x,Eigen::Index j,bool need_forward) {
    Sum gradient,forward;
    for(Eigen::Index i=0;i<d.a.rows();++i) {
        const double a=d.a(i,j);
        if(a==0.)continue;
        add_product(gradient,a,d.b(i),-1.);
        if(need_forward)add_product(forward,std::abs(a),std::abs(d.b(i)));
        const auto af=Sum::split(a),aa=Sum::split(std::abs(a));
        for(Eigen::Index k=0;k<d.a.cols();++k)if(d.a(i,k)!=0.&&x(k)!=0.) {
            gradient.add(af,Sum::split(d.a(i,k)),x(k),false);
            if(need_forward)forward.add(aa,Sum::split(std::abs(d.a(i,k))),std::abs(x(k)),false);
        }
    }
    return {gradient.finish_scaled(),need_forward?forward.finish_scaled():Scaled{}};
}
Gradient exact_gradient(const Data& d,const Vector& x,const Group& group,bool need_forward) {
    Gradient out{std::vector<Scaled>(static_cast<std::size_t>(group.size)),
                 std::vector<Scaled>(static_cast<std::size_t>(group.size))};
    for(Eigen::Index k=0;k<group.size;++k) {
        const auto [g,f]=exact_coordinate(d,x,group.begin+k,need_forward);
        out.g[static_cast<std::size_t>(k)]=g;
        out.forward[static_cast<std::size_t>(k)]=f;
    }
    return out;
}

struct Cache {Vector residual;double error{};};
std::optional<Cache> refresh(const Data& d,const Vector& x) {
    if(!d.ordinary||!ordinary_range(x))return std::nullopt;
    Vector r=d.a*x-d.b;
    const Vector forward=d.a.cwiseAbs()*x.cwiseAbs()+d.b.cwiseAbs();
    if(!r.allFinite()||!forward.allFinite())return std::nullopt;
    const double allowance=64.*eps*(static_cast<double>(d.a.cols())+4.);
    const double error=allowance*forward.maxCoeff()+64.*tiny;
    if(!std::isfinite(error)||allowance>=.25)return std::nullopt;
    return Cache{std::move(r),error};
}

// Add an exponent-separated product only if all words remain within
// the exact accumulator's fixed binary64 triple-product storage.
bool add_scaled_exact(Sum& sum,Scaled a,Scaled b,double coefficient) {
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

// Special exact zero-group proof for representable original gradients.
// An exact norm threshold can be satisfied at equality (e.g. 3-4-5)
// even with a tolerance below norm-rounding uncertainty. Never treat a
// rounded equality or an unrepresentable squared tail as this proof.
bool exact_zero_threshold(const Data& d,const Vector& x,const Group& group) {
    Sum squares;
    for(Eigen::Index j=group.begin;j<group.begin+group.size;++j) {
        Sum gradient;
        for(Eigen::Index i=0;i<d.a.rows();++i) {
            const double a=d.a(i,j);
            if(a==0.)continue;
            add_product(gradient,a,d.b(i),-1.);
            const auto af=Sum::split(a);
            for(Eigen::Index k=0;k<d.a.cols();++k)if(d.a(i,k)!=0.&&x(k)!=0.)
                gradient.add(af,Sum::split(d.a(i,k)),x(k),false);
        }
        Sum copy=gradient;const auto g=copy.finish_scaled();
        if(g.fraction==0.||(d.constrained(j)&&g.fraction>0.))continue;
        if(!add_scaled_exact(gradient,g,split(1.),-1.)||gradient.finish_scaled().fraction!=0.)return false;
        if(compare_positive(positive(g),split(group.penalty))>0)return false;
        if(!add_scaled_exact(squares,g,g,1.))return false;
    }
    add_product(squares,group.penalty,group.penalty,-1.);
    return squares.finish_scaled().fraction<=0.;
}


// A nonzero group supported on precisely one represented coordinate has
// the exact norm |x_axis| and subgradient lambda*sign(x_axis) on that
// coordinate, zero on all others. Certify exact zero projected defect
// directly from original products, never from a rounded gradient/norm
// cancellation. General nonzero groups retain the conservative proof.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool exact_nonzero_axis_stationarity(const Data& d,const Vector& x,const Group& group) {
    if(group.penalty==0.)return false;
    Eigen::Index axis=-1;
    for(Eigen::Index j=group.begin;j<group.begin+group.size;++j)if(x(j)!=0.) {
        if(axis>=0)return false;
        axis=j;
    }
    if(axis<0)return false;
    for(Eigen::Index j=group.begin;j<group.begin+group.size;++j) {
        Sum defect;
        for(Eigen::Index i=0;i<d.a.rows();++i) {
            const double a=d.a(i,j);
            if(a==0.)continue;
            add_product(defect,a,d.b(i),-1.);
            const auto af=Sum::split(a);
            for(Eigen::Index k=0;k<d.a.cols();++k)if(d.a(i,k)!=0.&&x(k)!=0.)
                defect.add(af,Sum::split(d.a(i,k)),x(k),false);
        }
        if(j==axis)add_product(defect,group.penalty,1.,std::signbit(x(axis))?-1.:1.);
        // finish_scaled preserves exact zero/sign even for an
        // unmaterializable nonzero magnitude. At a constrained zero only
        // a negative subgradient violates stationarity.
        const auto r=defect.finish_scaled();
        if(r.fraction!=0.&&!(d.constrained(j)&&x(j)==0.&&r.fraction>0.))return false;
    }
    return true;
}

struct CheckGroup {Scaled defect,threshold;bool passed{},decisive{};};
CheckGroup check_group(const Data& d,const Vector& x,const Group& group,const Gradient& gradient,bool exact) {
    const auto xg=x.segment(group.begin,group.size);
    const auto nx=norm_vector(xg);
    const auto lambda=split(group.penalty),ng=norm(gradient.g),nf=norm(gradient.forward);
    // A group-local scale prevents a strong orthogonal/unrelated block
    // from masking a weak group's physically resolvable coefficients.
    // Forward contributions remain in the arithmetic-error allowance,
    // not in the requested physical tolerance. The local curvature is
    // independent of the selected iteration metric.
    const auto scale=add(add(lambda,group.data_gradient_norm),product(group.local_curvature,nx));
    const auto threshold=add(split(d.o.stationarity_absolute_tolerance),
        product(split(d.o.stationarity_relative_tolerance),scale));
    const double roundoff=exact?128.*eps*(static_cast<double>(group.size)+4.):
        128.*eps*(static_cast<double>(d.a.rows())+static_cast<double>(d.a.cols())+
                    static_cast<double>(group.size)+4.);
    if(roundoff>=.25)return {{},threshold,false,false};
    std::vector<Scaled> defect(gradient.g.size()),relevant(gradient.g.size());
    const bool zero=nx.fraction==0.;
    for(Eigen::Index k=0;k<group.size;++k) {
        const auto j=static_cast<std::size_t>(k);
        const auto g=gradient.g[j];
        const bool cone=d.constrained(group.begin+k);
        if(zero) {
            if(cone&&g.fraction>=0.)continue;
            defect[j]=positive(g);relevant[j]=positive(g);
        } else {
            const auto s=product(lambda,quotient(split(xg(k)),nx));
            const auto r=add(g,s);
            if(cone&&xg(k)==0.&&r.fraction>=0.)continue;
            defect[j]=positive(r);relevant[j]=positive(g);
        }
    }
    const auto nd=norm(defect);
    // Exact gradients were rounded only after accumulating original triple
    // products. Ordinary gradients include residual and dot-product error
    // in the original positive forward scale.
    const auto error_scale=exact?
        (zero?norm(relevant):add(norm(relevant),lambda)):
        add(add(nf,ng),lambda);
    const auto error=product(split(roundoff),error_scale);
    const auto tol_lo=product(threshold,split(1.-roundoff));
    const auto tol_hi=product(threshold,split(1.+roundoff));
    const auto lhs_hi=add(nd,error),lhs_lo=nonnegative(add(nd,negative(error)));
    if(zero) {
        // At x_g=0 the minimum group subgradient/cone defect is
        // max(0, ||P_cone(-g_g)||_2 - lambda_g). Compare before subtracting
        // equal large norms; avoid a rounded-zero false certificate.
        const auto rhs_lo=add(lambda,tol_lo),rhs_hi=add(lambda,tol_hi);
        const auto residual=nonnegative(add(nd,negative(lambda)));
        const bool passed=compare_positive(lhs_hi,rhs_lo)<=0;
        const bool failed=compare_positive(lhs_lo,rhs_hi)>0;
        return {residual,threshold,passed,passed||failed};
    }
    const bool passed=compare_positive(lhs_hi,tol_lo)<=0;
    const bool failed=compare_positive(lhs_lo,tol_hi)>0;
    return {nd,threshold,passed,passed||failed};
}
bool certify(const Data& d,const Vector& x,GroupSparseLeastSquaresResult& result) {
    if(!x.allFinite())return false;
    for(Eigen::Index i=0;i<x.size();++i)if(d.constrained(i)&&x(i)<0.)return false;
    std::optional<Vector> ordinary_g,ordinary_f;
    if(!d.o.force_exact_gradients)if(auto cache=refresh(d,x)) {
        Vector g=d.a.transpose()*cache->residual;
        Vector f=d.a.cwiseAbs().transpose()*(d.a.cwiseAbs()*x.cwiseAbs()+d.b.cwiseAbs());
        if(g.allFinite()&&f.allFinite()){ordinary_g=std::move(g);ordinary_f=std::move(f);}
    }
    bool passed=true;Scaled maximum{},relative{};
    std::size_t nonzero=0;
    for(const auto& group:d.groups) {
        CheckGroup check;
        if(ordinary_g) {
            Gradient g{std::vector<Scaled>(static_cast<std::size_t>(group.size)),
                std::vector<Scaled>(static_cast<std::size_t>(group.size))};
            for(Eigen::Index k=0;k<group.size;++k) {
                const auto j=static_cast<std::size_t>(k);
                g.g[j]=split((*ordinary_g)(group.begin+k));g.forward[j]=split((*ordinary_f)(group.begin+k));
            }
            check=check_group(d,x,group,g,false);
        }
        if(!check.decisive)check=check_group(d,x,group,exact_gradient(d,x,group,true),true);
        if(!check.passed&&!check.decisive) {
            const bool zero=(x.segment(group.begin,group.size).array()==0.).all();
            if(zero?exact_zero_threshold(d,x,group):exact_nonzero_axis_stationarity(d,x,group)) {
                check.defect={};check.passed=true;
            }
        }
        passed&=check.passed;
        if(compare_positive(check.defect,maximum)>0)maximum=check.defect;
        if(check.defect.fraction!=0.) {
            const auto ratio=check.threshold.fraction>0.?quotient(check.defect,check.threshold):
                Scaled{1.,std::numeric_limits<double>::max_exponent+1};
            if(compare_positive(ratio,relative)>0)relative=ratio;
        }
        if((x.segment(group.begin,group.size).array()!=0.).any())++nonzero;
    }
    result.stationarity_residual=value(maximum);result.relative_stationarity=value(relative);
    result.nonzero_groups=nonzero;return passed;
}

std::optional<Vector> prox(const Data& d,const Vector& x,const Group& group,
                           const std::vector<Scaled>& gradient,double beta) {
    const auto step=quotient(split(beta),group.curvature);
    const auto threshold=product(step,split(group.penalty));
    std::vector<Scaled> z(gradient.size());
    for(Eigen::Index k=0;k<group.size;++k) {
        auto q=add(split(x(group.begin+k)),negative(product(step,gradient[static_cast<std::size_t>(k)])));
        if(d.constrained(group.begin+k)&&q.fraction<0.)q={};
        z[static_cast<std::size_t>(k)]=q;
    }
    const auto rho=norm(z);
    if(compare_positive(rho,threshold)<=0)return Vector::Zero(group.size);
    // Keep a near-threshold radial shrinkage factor separate from the
    // represented input vector. Avoid overflowing the vector norm or a
    // group step before a finite shrunken coefficient is obtained.
    const auto shrink=threshold.fraction==0.?split(1.):quotient(nonnegative(add(rho,negative(threshold))),rho);
    Vector candidate(group.size);
    for(Eigen::Index k=0;k<group.size;++k) {
        candidate(k)=value(product(z[static_cast<std::size_t>(k)],shrink));
        if(!std::isfinite(candidate(k)))return std::nullopt;
    }
    return candidate;
}
Scaled penalty_change(const Vector& old,const Vector& candidate,double lambda) {
    if(lambda==0.)return {};
    Sum numerator;
    for(Eigen::Index k=0;k<old.size();++k) {
        add_product(numerator,candidate(k),candidate(k));
        add_product(numerator,old(k),old(k),-1.);
    }
    const auto denom=add(norm_vector(old),norm_vector(candidate));
    if(denom.fraction==0.)return {};
    return product(split(lambda),quotient(numerator.finish_scaled(),denom));
}
Scaled exact_residual(const Data& d,const Vector& x,Eigen::Index i) {
    Sum residual;add_product(residual,d.b(i),1.,-1.);
    for(Eigen::Index j=0;j<x.size();++j)add_product(residual,d.a(i,j),x(j));
    return residual.finish_scaled();
}
bool definite_increase(const Data& d,const Vector& x,const Group& group,const Vector& candidate,
                       Scaled penalty) {
    Scaled change=penalty,absolute=positive(penalty);
    for(Eigen::Index i=0;i<d.a.rows();++i) {
        Sum residual_change;
        for(Eigen::Index k=0;k<group.size;++k) {
            const double a=d.a(i,group.begin+k);
            add_product(residual_change,a,candidate(k));add_product(residual_change,a,x(group.begin+k),-1.);
        }
        const auto delta=residual_change.finish_scaled();
        if(delta.fraction==0.)continue;
        const auto old=exact_residual(d,x,i);
        const auto first=product(old,delta),second=product(split(.5),product(delta,delta));
        change=add(add(change,first),second);
        absolute=add(add(absolute,positive(first)),second);
    }
    const double allowance=128.*eps*(static_cast<double>(d.a.rows())+8.);
    // The local objective change is represented by exponent-separated
    // signed terms, with a conservative roundoff envelope. A near-zero
    // change can be an unresolved decrease hidden by rounded cancellation;
    // only a clearly positive change rejects the proximal proposal.
    return allowance<.25&&change.fraction>0.&&
        compare_positive(change,product(absolute,split(allowance)))>0;
}

struct LocalTrial {bool acceptable{};std::optional<Vector> delta_residual;double new_error{};};
LocalTrial descent(const Data& d,const Vector& x,const Group& group,const Vector& candidate,
                   const std::optional<Cache>& cache) {
    const Vector old=x.segment(group.begin,group.size);
    const auto penalty=penalty_change(old,candidate,group.penalty);
    if(cache&&ordinary_range(candidate)) {
        const Vector delta=candidate-old;
        Vector dr=d.a.middleCols(group.begin,group.size)*delta;
        const double p=value(penalty),rd=cache->residual.dot(dr),dd=.5*dr.squaredNorm();
        const double change=rd+dd+p;
        const double mr=cache->residual.cwiseAbs().maxCoeff(),md=dr.cwiseAbs().maxCoeff();
        const double steps=static_cast<double>(group.size)+4.,rows=static_cast<double>(d.a.rows());
        const double derr=64.*eps*steps*group.max_a*delta.cwiseAbs().sum()+64.*tiny;
        const double uncertainty=rows*(cache->error*md+mr*derr+cache->error*derr+md*derr+.5*derr*derr)+
            64.*eps*(rows+steps)*(cache->residual.cwiseAbs().dot(dr.cwiseAbs())+dd+std::abs(p));
        const double new_error=cache->error+derr+16.*eps*(mr+md)+64.*tiny;
        if(dr.allFinite()&&std::isfinite(change)&&std::isfinite(uncertainty)&&std::isfinite(new_error)) {
            if(change<-uncertainty)return {true,std::move(dr),new_error};
            if(definite_increase(d,x,group,candidate,penalty))return {};
            return {true,std::move(dr),new_error};
        }
    }
    return {!definite_increase(d,x,group,candidate,penalty),std::nullopt,0.};
}

bool update_group(const Data& d,const Group& group,Vector& x,std::optional<Cache>& cache,
                  bool force_exact,GroupSparseLeastSquaresResult& result) {
    const Vector old=x.segment(group.begin,group.size);
    if(group.curvature.fraction==0.) {
        if(group.penalty==0.||old.isZero(0.))return false;
        x.segment(group.begin,group.size).setZero();++result.block_trials;++result.block_updates;return true;
    }
    bool exact=force_exact||!cache;
    for(int attempt=0;attempt<2;++attempt) {
        std::vector<Scaled> g(static_cast<std::size_t>(group.size));
        ++result.block_gradients;
        if(!exact) {
            const Vector gg=d.a.middleCols(group.begin,group.size).transpose()*cache->residual;
            if(gg.allFinite())for(Eigen::Index k=0;k<group.size;++k)g[static_cast<std::size_t>(k)]=split(gg(k));
            else exact=true;
        }
        if(exact){++result.exact_block_gradients;g=exact_gradient(d,x,group,false).g;}
        double beta=1.;
        for(std::size_t trial=0;trial<d.o.maximum_block_trials;++trial) {
            ++result.block_trials;
            const auto candidate=prox(d,x,group,g,beta);
            if(candidate) {
                if((candidate->array()==old.array()).all())return false;
                auto step=descent(d,x,group,*candidate,cache);
                if(step.acceptable) {
                    x.segment(group.begin,group.size)=*candidate;
                    if(cache&&step.delta_residual) {
                        cache->residual+=*step.delta_residual;cache->error=step.new_error;
                        if(!cache->residual.allFinite())cache.reset();
                    } else cache.reset();
                    ++result.block_updates;return true;
                }
            }
            ++result.backtracks;beta*=.5;
            if(beta==0.)break;
        }
        if(exact)break;
        exact=true;++result.exact_retries;
    }
    return false;
}

void publish(const Data& d,const Vector& x,GroupSparseLeastSquaresResult& result) {
    result.solution=x;
    std::vector<Scaled> r(static_cast<std::size_t>(d.a.rows()));
    result.residual.resize(d.a.rows());
    for(Eigen::Index i=0;i<d.a.rows();++i) {
        const auto ri=exact_residual(d,x,i);r[static_cast<std::size_t>(i)]=ri;
        result.residual(i)=value(ri);
    }
    const auto nr=norm(r);result.residual_norm=value(nr);
    Scaled penalty{};
    for(const auto& group:d.groups)
        penalty=add(penalty,product(split(group.penalty),norm_vector(x.segment(group.begin,group.size))));
    result.group_penalty=value(penalty);
    result.objective=value(add(product(split(.5),product(nr,nr)),penalty));
}

bool valid(const Matrix& a,const Vector& b,const std::vector<Eigen::Index>& offsets,
           const Vector& penalties,const GroupSparseLeastSquaresOptions& o) {
    const Eigen::Index n=a.cols();
    if(a.rows()<1||n<1||b.size()!=a.rows()||!a.allFinite()||!b.allFinite()||
        offsets.size()<2||offsets.front()!=0||offsets.back()!=n||
        penalties.size()!=static_cast<Eigen::Index>(offsets.size()-1)||!penalties.allFinite()||
        penalties.minCoeff()<0.||o.maximum_block_trials==0||
        !std::isfinite(o.stationarity_absolute_tolerance)||o.stationarity_absolute_tolerance<0.||
        !std::isfinite(o.stationarity_relative_tolerance)||o.stationarity_relative_tolerance<0.||
        o.stationarity_relative_tolerance>=1.||(o.stationarity_relative_tolerance==0.&&o.stationarity_absolute_tolerance==0.)||
        (!o.nonnegative.empty()&&o.nonnegative.size()!=static_cast<std::size_t>(n))||
        (o.initial.size()!=0&&(o.initial.size()!=n||!o.initial.allFinite())))return false;
    for(std::size_t k=1;k<offsets.size();++k)if(offsets[k]<=offsets[k-1])return false;
    for(std::size_t j=0;j<o.nonnegative.size();++j)
        if(o.nonnegative[j]>1||(o.nonnegative[j]!=0&&o.initial.size()!=0&&o.initial(static_cast<Eigen::Index>(j))<0.))
            return false;
    return true;
}
} // namespace

GroupSparseLeastSquaresResult solve_group_sparse_least_squares(
    const Matrix& design,const Vector& observations,const std::vector<Eigen::Index>& offsets,
    const Vector& penalties,const GroupSparseLeastSquaresOptions& options) {
    if(!valid(design,observations,offsets,penalties,options))
        throw std::invalid_argument("Invalid group-sparse least-squares problem or options");
    Data d{design,observations,options,{},ordinary_range(design)&&ordinary_range(observations)};
    GroupSparseLeastSquaresResult result;
    Vector x=options.initial.size()==0?Vector::Zero(design.cols()):options.initial;
    if(!build_groups(d,offsets,penalties)) {
        result.solution=x;result.message="Group curvature accumulation failed";return result;
    }
    for(const auto& group:d.groups)if(group.diagonal_curvature)++result.diagonal_curvature_groups;
    bool force_exact=options.force_exact_gradients;
    for(;;) {
        if(certify(d,x,result)) {result.status=NumericalStatus::success;break;}
        if(result.sweeps==options.maximum_sweeps) {
            result.status=NumericalStatus::max_iterations;result.message="Group sweep limit reached";break;
        }
        auto cache=force_exact?std::optional<Cache>{}:refresh(d,x);
        if(cache)++result.residual_refreshes;
        if(force_exact||!cache)++result.exact_sweeps;
        const auto previous=result.block_updates;
        for(const auto& group:d.groups)update_group(d,group,x,cache,force_exact,result);
        ++result.sweeps;
        if(result.block_updates==previous) {
            if(!force_exact)force_exact=true;
            else {
                result.status=NumericalStatus::tolerance_not_met;
                result.message="Represented block updates stalled before original group KKT tolerance";
                break;
            }
        }
    }
    publish(d,x,result);return result;
}

} // namespace control_library

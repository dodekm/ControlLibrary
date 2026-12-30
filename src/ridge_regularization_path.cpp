#include <control_library/ridge_regularization_path.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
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
RidgePathQuantity quantity(Scaled a){return {val(a),a.fraction,a.exponent};}
Scaled from_quantity(const RidgePathQuantity& v){return {v.fraction,v.exponent};}
void raw(Sum& sum,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
// Common binary rebase retains both large and small signed products until
// the exact accumulator's final rounding; fail if their span exceeds it.
template<class Emit> std::optional<Scaled> reduce3(Emit emit){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,Scaled c){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        const int e=a.exponent+b.exponent+c.exponent;lo=std::min(lo,e);hi=std::max(hi,e);});
    if(lo>hi)return Scaled{};
    const int smin=hi-high,smax=lo-low;if(smin>smax)return std::nullopt;
    const int shift=std::min(std::max(0,smin),smax);Sum sum;
    emit([&](Scaled a,Scaled b,Scaled c){if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
        fa.exponent+=a.exponent+c.exponent-shift;fb.exponent+=b.exponent;sum.add(fa,fb,c.fraction,false);});
    return shifted(sum.finish_scaled(),shift);
}
template<class Emit> std::optional<Scaled> reduce(Emit emit){
    return reduce3([&](auto add){emit([&](Scaled a,Scaled b,double sign){add(a,b,split(sign));});});
}

// Exact product of two normalized binary fractions as a rounded head
// and FMA rounding tail, allowing four-factor physical scalar numerators.
template<class Add> void product4(Add add,Scaled a,Scaled b,Scaled c,Scaled d){
    if(a.fraction==0.||b.fraction==0.||c.fraction==0.||d.fraction==0.)return;
    const double hi=a.fraction*b.fraction,lo=std::fma(a.fraction,b.fraction,-hi);
    const int e=a.exponent+b.exponent;add(shifted(split(hi),e),c,d);
    if(lo!=0.)add(shifted(split(lo),e),c,d);
}

struct Positive {
    double sum{},correction{};int exponent{};
    void add(Scaled a){
        if(a.fraction==0.)return;
        if(sum==0.)exponent=a.exponent;
        if(a.exponent>exponent){sum=std::scalbn(sum,exponent-a.exponent);correction=std::scalbn(correction,exponent-a.exponent);exponent=a.exponent;}
        const double x=std::scalbn(a.fraction,a.exponent-exponent),next=sum+x;
        correction+=(sum>=x)?(sum-next)+x:(x-next)+sum;sum=next;
    }
    void square(Scaled a){add(mul(a,a));}
    Scaled total()const{return shifted(split(sum+correction),exponent);}
};

template<class D> bool ordinary_range(const Eigen::MatrixBase<D>& x){
    return x.allFinite()&&((x.array()==0.)||((x.array().abs()>=0x1p-400)&&(x.array().abs()<=0x1p400))).all();
}

void require_entries(Index n,Index p,std::size_t cap){
    if(n<0||p<0||(p!=0&&static_cast<std::size_t>(n)>cap/static_cast<std::size_t>(p)))
        throw std::length_error("Ridge path workspace exceeds entry limit");
}

// Centering/actual residual in physical units. Ordinary exact-equivalent
// evaluation is accepted only when the forward cancellation screen is clear.
struct ResidualWorkspace {
    const Matrix& A;
    const Vector& b;
    std::optional<bool> ordinary_data;
    std::vector<Scaled> values;
    Vector fast,scale;

    ResidualWorkspace(const Matrix& design,const Vector& observations):A(design),b(observations){}
    const std::vector<Scaled>& evaluate(const Vector& x){
        values.resize(static_cast<std::size_t>(b.size()));
        if((x.array()==0.).all()){
            for(Index i=0;i<b.size();++i)values[static_cast<std::size_t>(i)]=split(b(i));
            return values;
        }
        // Both data inputs are invariant for this workspace. The zero-
        // coefficient shortcut above never needs their range scans.
        if(!ordinary_data.has_value())ordinary_data=ordinary_range(A)&&ordinary_range(b);
        const bool ordinary=*ordinary_data&&ordinary_range(x);
        if(ordinary){fast=b-A*x;scale=b.cwiseAbs()+A.cwiseAbs()*x.cwiseAbs();}
        for(Index i=0;i<b.size();++i){
            if(ordinary&&std::isnormal(fast(i))&&std::isfinite(scale(i))&&
                std::abs(fast(i))>64.*eps*(A.cols()+2)*scale(i)){values[static_cast<std::size_t>(i)]=split(fast(i));continue;}
            Sum sum;raw(sum,b(i),1.);for(Index j=0;j<A.cols();++j)raw(sum,A(i,j),x(j),-1.);
            values[static_cast<std::size_t>(i)]=sum.finish_scaled();
        }
        return values;
    }
};
bool normalized_design(const Matrix& A,const Vector& scales,Matrix& B,int& e){
    int hi=std::numeric_limits<int>::min();for(Index j=0;j<A.cols();++j)for(Index i=0;i<A.rows();++i)
        if(A(i,j)!=0.)hi=std::max(hi,mul(split(A(i,j)),split(scales(j))).exponent);
    e=hi==std::numeric_limits<int>::min()?0:hi;B.resizeLike(A);
    for(Index j=0;j<A.cols();++j)for(Index i=0;i<A.rows();++i){
        const auto v=shifted(mul(split(A(i,j)),split(scales(j))),-e);
        B(i,j)=val(v);if(!std::isfinite(B(i,j))||(v.fraction!=0.&&(B(i,j)==0.||std::scalbn(B(i,j),-v.exponent)!=v.fraction)))return false;
    }
    return true;
}
bool normalized_rhs(const std::vector<Scaled>& r,Vector& y,int& e){
    int hi=std::numeric_limits<int>::min();for(auto v:r)if(v.fraction!=0.)hi=std::max(hi,v.exponent);
    e=hi==std::numeric_limits<int>::min()?0:hi;y.resize(static_cast<Index>(r.size()));
    for(Index i=0;i<y.size();++i){const auto v=shifted(r[static_cast<std::size_t>(i)],-e);y(i)=val(v);
        if(!std::isfinite(y(i))||(v.fraction!=0.&&(y(i)==0.||std::scalbn(y(i),-v.exponent)!=v.fraction)))return false;}
    return true;
}

struct Filter {Scaled coefficient,df,remainder;};
Filter filter(double normalized_singular,Scaled lambda,bool keep){
    const auto s=split(normalized_singular),one=split(1.);
    if(s.fraction==0.||(!keep&&lambda.fraction==0.))return {{},{},one};
    if(lambda.fraction==0.)return {div(one,s),one,{}};
    if(compare(s,lambda)>=0){
        const auto t=div(lambda,s),t2=mul(t,t);const auto den=split(1.+val(t2));
        const auto df=div(one,den);return {div(df,s),df,div(t2,den)};
    }
    const auto t=div(s,lambda),t2=mul(t,t);const auto den=split(1.+val(t2));
    return {div(div(t,lambda),den),div(t2,den),div(one,den)};
}

std::vector<Scaled> projections(const Matrix& U,const Vector& y){
    const Vector q=U.transpose()*y,bound=U.cwiseAbs().transpose()*y.cwiseAbs();
    std::vector<Scaled> result(static_cast<std::size_t>(q.size()));
    for(Index i=0;i<q.size();++i){
        if(std::isnormal(q(i))&&std::abs(q(i))>64.*eps*(U.rows()+2)*bound(i)){result[i]=split(q(i));continue;}
        Sum sum;for(Index j=0;j<U.rows();++j)raw(sum,U(j,i),y(j));result[i]=sum.finish_scaled();
    }
    return result;
}
std::optional<Scaled> orthogonal_residual_squared(const Matrix& U,const Vector& y,const std::vector<Scaled>& q){
    if(U.rows()==U.cols())return Scaled{}; // complete left basis: no perpendicular subspace
    Positive energy;Vector v(U.cols());bool ordinary=true;
    for(Index j=0;j<v.size();++j){v(j)=val(q[j]);ordinary&=std::isfinite(v(j))&&(q[j].fraction==0.||std::scalbn(v(j),-q[j].exponent)==q[j].fraction);}
    if(ordinary){ResidualWorkspace residual(U,y);for(auto z:residual.evaluate(v))energy.square(z);}
    else for(Index i=0;i<U.rows();++i){
        const auto r=reduce([&](auto add){add(split(y(i)),split(1.),1.);for(Index j=0;j<U.cols();++j)add(split(U(i,j)),q[j],-1.);});
        if(!r)return std::nullopt;
        energy.square(*r);
    }
    return energy.total();
}

// Accumulate the identical represented three-factor terms as reduce3,
// but only when their original exponent span certifies its rebase is zero.
// A nonzero term outside that span must use the original per-point reducer.
bool add_unshifted_scalar_term(Sum& sum,Scaled a,Scaled b,Scaled c) {
    if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return true;
    const int exponent=a.exponent+b.exponent+c.exponent;
    if(exponent<low||exponent>high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
    fa.exponent+=a.exponent+c.exponent;fb.exponent+=b.exponent;
    sum.add(fa,fb,c.fraction,false);return true;
}
struct ScalarRidgeProducts {
    Sum numerator,denominator;
    bool resolved{true};
    ScalarRidgeProducts(const Matrix& A,const Vector& b,double scale) {
        const auto D=split(scale);
        for(Index i=0;i<A.rows()&&resolved;++i) {
            const auto x=split(A(i,0));
            // Same original four-factor head/tail expansion; do not finish
            // (round) either invariant sum before adding the lambda term.
            product4([&](Scaled a,Scaled b1,Scaled c){
                resolved=resolved&&add_unshifted_scalar_term(numerator,a,b1,c);
            },D,D,x,split(b(i)));
            product4([&](Scaled a,Scaled b1,Scaled c){
                resolved=resolved&&add_unshifted_scalar_term(denominator,a,b1,c);
            },D,D,x,x);
        }
    }
};

// Scalar physical ridge is a signed quotient of original data products.
// This handles x0 + a huge nearly opposing correction without rounding the
// correction before the cancellation. No normal equations are formed for
// multicolumn designs.
std::optional<double> scalar_coefficient(const Matrix& A,const Vector& b,double scale,double reference,double lambda,Index rank,
    const ScalarRidgeProducts* original){
    if(lambda==0.&&rank==0)return reference;
    const auto D=split(scale),L=split(lambda);
    std::optional<Scaled> numerator,denominator;
    if(original&&original->resolved) {
        // Addition is an exact signed integer accumulation. With every
        // emitted exponent in [low,high], reduce3 chooses zero shift for
        // the complete term set, irrespective of lambda placement.
        Sum num=original->numerator,den=original->denominator;
        if(add_unshifted_scalar_term(num,L,L,split(reference))&&
           add_unshifted_scalar_term(den,L,L,split(1.))) {
            numerator=num.finish_scaled();denominator=den.finish_scaled();
        }
    }
    if(!numerator||!denominator) {
        numerator=reduce3([&](auto add){
            add(L,L,split(reference));
            for(Index i=0;i<A.rows();++i)product4(add,D,D,split(A(i,0)),split(b(i)));
        });
        denominator=reduce3([&](auto add){
            add(L,L,split(1.));
            for(Index i=0;i<A.rows();++i)product4(add,D,D,split(A(i,0)),split(A(i,0)));
        });
    }
    if(!numerator||!denominator||denominator->fraction<=0.)return std::nullopt;
    const auto a=div(*numerator,*denominator);const double x=val(a);
    if(!std::isfinite(x)||(a.fraction!=0.&&x==0.))return std::nullopt;
    return x;
}
bool coefficients(const Matrix& V,const std::vector<Scaled>& z,const Vector& scales,const Vector& reference,Vector& x){
    const Index p=V.rows(),k=V.cols();x.resize(p);Vector zv(k);
    bool ordinary=ordinary_range(scales)&&ordinary_range(reference);
    for(Index i=0;i<k;++i){const auto s=z[static_cast<std::size_t>(i)];zv(i)=val(s);ordinary&=std::isfinite(zv(i))&&(s.fraction==0.||zv(i)!=0.);}
    ordinary=ordinary&&ordinary_range(zv);Vector fast,bound;
    if(ordinary){fast=reference+(scales.array()*(V*zv).array()).matrix();
        bound=reference.cwiseAbs()+(scales.array()*(V.cwiseAbs()*zv.cwiseAbs()).array()).matrix();}
    for(Index j=0;j<p;++j){
        if(ordinary&&std::isnormal(fast(j))&&std::isfinite(bound(j))&&std::abs(fast(j))>64.*eps*(k+3)*bound(j)){x(j)=fast(j);continue;}
        const auto exact=reduce3([&](auto add){add(split(reference(j)),split(1.),split(1.));
            for(Index i=0;i<k;++i)add(split(V(j,i)),z[static_cast<std::size_t>(i)],split(scales(j)));});
        if(!exact)return false;
        x(j)=val(*exact);if(!std::isfinite(x(j))||(exact->fraction!=0.&&x(j)==0.))return false;
    }
    return true;
}

std::vector<Scaled> changes(const Vector& x,const Vector& reference,const Vector& scales){
    std::vector<Scaled> z(static_cast<std::size_t>(x.size()));
    for(Index j=0;j<x.size();++j){
        Scaled difference;
        if(reference(j)==0.)difference=split(x(j));
        else{Sum sum;raw(sum,x(j),1.);raw(sum,reference(j),1.,-1.);difference=sum.finish_scaled();}
        z[static_cast<std::size_t>(j)]=div(difference,split(scales(j)));
    }
    return z;
}
double ratio(Scaled g,Scaled d){if(g.fraction==0.)return 0.;if(d.fraction==0.)return inf;return val(div(abs_s(g),d));}

// Certificate is in the re-centered/scaled model, not the enormous physical
// reference magnitude. For lambda=0 only retained directions are optimized.
// The residual is recomputed from actual physical coefficients and original
// observations, so a rounded-away reference correction cannot certify success.
struct Certificate{double relative{inf},correction{inf};};
Scaled correction_scale(Scaled h,Scaled z,int e,int f){
    Positive s;s.add(split(1.));s.add(abs_s(shifted(z,f-e)));
    return mul(h,s.total()); // multiply by 1+physical scaled-coordinate magnitude
}
double correction_ratio(Scaled g,Scaled h,Scaled z,int e,int f){
    return ratio(shifted(g,f-e),correction_scale(h,z,e,f));
}
Certificate stationarity(const Matrix& A,const Vector& b,const Vector& actual,const Vector& scales,
    const Matrix& B,const Matrix& V,const Vector& singular,const std::vector<Scaled>& column_curvature,Index rank,const Vector& y,
    const std::vector<Scaled>& original_residual,const std::vector<Scaled>& z,int e,int f,
    Scaled lambda,double tolerance,double correction_tolerance){
    const Index n=B.rows(),p=B.cols();const auto alpha2=mul(lambda,lambda);
    const bool project=lambda.fraction==0.;
    std::vector<Scaled> zr(static_cast<std::size_t>(p)),rr(static_cast<std::size_t>(n));Vector zv(p),rv(n);
    bool ordinary=true;
    for(Index j=0;j<p;++j){zr[j]=shifted(z[j],e-f);zv(j)=val(zr[j]);ordinary&=std::isfinite(zv(j))&&(zr[j].fraction==0.||zv(j)!=0.);}
    // residuals() returns b-A*x; gradient uses A*x-b.
    for(Index i=0;i<n;++i){rr[i]=shifted(original_residual[i],-f);rr[i].fraction=-rr[i].fraction;rv(i)=val(rr[i]);ordinary&=std::isfinite(rv(i))&&(rr[i].fraction==0.||rv(i)!=0.);}
    const double a2=val(alpha2);
    ordinary=ordinary&&ordinary_range(zv)&&ordinary_range(rv)&&std::isfinite(a2)&&
        (alpha2.fraction==0.||std::isnormal(a2))&&a2<=0x1p400&&tolerance>256.*eps*(n+p+1);
    // Complementary coordinate curvature (or resolved singular curvature)
    // supplies a local correction scale, independent of huge opposing data.
    std::vector<Scaled> h(static_cast<std::size_t>(project?rank:p));
    if(project){for(Index k=0;k<rank;++k)h[k]=mul(split(singular(k)),split(singular(k)));}
    else for(Index j=0;j<p;++j){Positive s;s.add(alpha2);s.add(column_curvature[j]);h[j]=s.total();}
    if(ordinary){
        Vector g=B.transpose()*rv+a2*zv;
        Vector d=B.cwiseAbs().transpose()*(y.cwiseAbs()+B.cwiseAbs()*zv.cwiseAbs())+a2*zv.cwiseAbs();
        Vector mode=zv;
        if(project){g=(V.leftCols(rank).transpose()*g).eval();d=(V.leftCols(rank).cwiseAbs().transpose()*d).eval();mode=(V.leftCols(rank).transpose()*zv).eval();}
        if(g.allFinite()&&d.allFinite()&&mode.allFinite()){
            Certificate cert{0.,0.};double rounding=0.;
            for(Index j=0;j<g.size();++j){
                cert.relative=std::max(cert.relative,ratio(split(g(j)),split(d(j))));
                cert.correction=std::max(cert.correction,correction_ratio(split(g(j)),h[j],split(mode(j)),e,f));
                rounding=std::max(rounding,correction_ratio(mul(split(64.*eps*(n+p+1)),split(d(j))),h[j],split(mode(j)),e,f));
            }
            if(cert.relative<=tolerance&&cert.correction<=correction_tolerance&&rounding<=.25*correction_tolerance)return cert;
        }
    }
    std::vector<Scaled> forward(static_cast<std::size_t>(n)),g(static_cast<std::size_t>(p)),d(static_cast<std::size_t>(p));
    for(Index i=0;i<n;++i){Positive s;s.add(split(std::abs(y(i))));for(Index j=0;j<p;++j)s.add(mul(split(std::abs(B(i,j))),abs_s(zr[j])));forward[i]=s.total();}
    for(Index j=0;j<p;++j){
        // Re-evaluate the *original* signed physical score before reducing
        // each large residual. Otherwise (H-1) and -H can hide a unit score.
        const auto physical=reduce3([&](auto add){for(Index i=0;i<n;++i){
            add(split(-A(i,j)),split(b(i)),split(1.));
            for(Index l=0;l<p;++l)add(split(A(i,j)),split(A(i,l)),split(actual(l)));
        }});
        if(!physical)return {};
        const auto data=shifted(mul(*physical,split(scales(j))),-e-f);
        const auto a=reduce([&](auto add){add(data,split(1.),1.);add(alpha2,zr[j],1.);});
        if(!a)return {};
        g[j]=*a;Positive den;for(Index i=0;i<n;++i)den.add(mul(split(std::abs(B(i,j))),forward[i]));den.add(mul(alpha2,abs_s(zr[j])));d[j]=den.total();
    }
    Certificate cert{0.,0.};
    if(!project){
        for(Index j=0;j<p;++j){cert.relative=std::max(cert.relative,ratio(g[j],d[j]));
            cert.correction=std::max(cert.correction,correction_ratio(g[j],h[j],zr[j],e,f));}
    }else for(Index k=0;k<rank;++k){
        const auto a=reduce([&](auto add){for(Index j=0;j<p;++j)add(split(V(j,k)),g[j],1.);});
        const auto mode=reduce([&](auto add){for(Index j=0;j<p;++j)add(split(V(j,k)),zr[j],1.);});
        if(!a||!mode)return {};
        Positive den;for(Index j=0;j<p;++j)den.add(mul(split(std::abs(V(j,k))),d[j]));
        cert.relative=std::max(cert.relative,ratio(*a,den.total()));
        cert.correction=std::max(cert.correction,correction_ratio(*a,h[k],*mode,e,f));
    }
    return cert;
}

} // namespace

RidgePathResult ridge_regularization_path(const Matrix& A,const Vector& b,const std::vector<double>& lambdas,const RidgePathOptions& o){
    const Index n=A.rows(),p=A.cols();
    if(n<=0||p<=0||b.size()!=n||!A.allFinite()||!b.allFinite()||lambdas.empty()||
        !std::isfinite(o.relative_rank_tolerance)||(o.relative_rank_tolerance!=-1.&&(o.relative_rank_tolerance<0.||o.relative_rank_tolerance>=1.))||
        !std::isfinite(o.relative_stationarity_tolerance)||o.relative_stationarity_tolerance<0.||!std::isfinite(o.scaled_correction_tolerance)||o.scaled_correction_tolerance<0.||o.maximum_workspace_entries==0)
        throw std::invalid_argument("Invalid ridge path dimensions, data, tolerance or workspace");
    for(double l:lambdas)if(!std::isfinite(l)||l<0.)throw std::invalid_argument("Invalid ridge path strength");
    const Vector scales=o.parameter_scales.size()?o.parameter_scales:Vector::Ones(p);
    const Vector reference=o.reference.size()?o.reference:Vector::Zero(p);
    if(scales.size()!=p||!scales.allFinite()||(scales.array()<=0.).any()||reference.size()!=p||!reference.allFinite())
        throw std::invalid_argument("Invalid ridge path physical scales or reference");
    require_entries(n,p,o.maximum_workspace_entries);
    if(lambdas.size()>o.maximum_workspace_entries||lambdas.size()>o.maximum_grid_points)
        throw std::length_error("Ridge grid exceeds metadata entry limit");
    RidgePathResult out;out.points.resize(lambdas.size());for(std::size_t i=0;i<lambdas.size();++i)out.points[i].lambda=lambdas[i];
    out.relative_rank_tolerance=o.relative_rank_tolerance==-1.?eps*static_cast<double>(std::max(n,p)):o.relative_rank_tolerance;
    if(o.maximum_points==0||o.maximum_retained_coefficient_entries<static_cast<std::size_t>(p)){out.status=NumericalStatus::max_iterations;out.message="Ridge grid point or storage budget exhausted";return out;}
    Matrix B;int e=0,f=0;Vector y;ResidualWorkspace physical_residual(A,b);
    if(!normalized_design(A,scales,B,e)||!normalized_rhs(physical_residual.evaluate(reference),y,f)){
        out.message="Ridge design or centered observation range unresolved";return out;}
    out.design_binary_exponent=e;
    ++out.decompositions;Eigen::JacobiSVD<Matrix> svd(B,Eigen::ComputeThinU|Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()){out.message="Ridge SVD failed";return out;}
    out.normalized_singular_values=svd.singularValues();
    const Matrix& U=svd.matrixU();const Matrix& V=svd.matrixV();const Index k=svd.singularValues().size();
    for(Index j=0;j<k;++j){
        Sum sign;raw(sign,svd.singularValues()(j),1.);raw(sign,out.relative_rank_tolerance,svd.singularValues()(0),-1.);
        if(sign.finish_scaled().fraction>0.)++out.numerical_rank;
    }
    auto q=projections(U,y);
    if(p==1&&svd.singularValues()(0)>0.){
        const auto score=reduce3([&](auto add){for(Index i=0;i<n;++i){
            add(split(A(i,0)),split(b(i)),split(1.));
            add(split(-A(i,0)),split(A(i,0)),split(reference(0)));
        }});
        if(!score){out.message="Ridge original scalar projection unresolved";return out;}
        q[0]=shifted(div(mul(mul(*score,split(scales(0))),split(V(0,0))),split(svd.singularValues()(0))),-e-f);
    }
    const auto perpendicular=orthogonal_residual_squared(U,y,q);
    if(!perpendicular){out.message="Ridge perpendicular residual range unresolved";return out;}
    std::vector<Scaled> column_curvature(static_cast<std::size_t>(p));
    for(Index j=0;j<p;++j){Positive s;for(Index i=0;i<n;++i)s.square(split(B(i,j)));column_curvature[j]=s.total();}
    // Bound the extra scalar preparation by actual caller point/storage
    // budgets. Small, single-point, multicolumn and rank-zero zero-strength
    // routes do not need this invariant work. Wide terms retain the original
    // per-point exponent-rebased reduction without any rounded cache.
    std::optional<ScalarRidgeProducts> scalar_products;
    if(p==1&&n>=16) {
        const auto possible=std::min({lambdas.size(),o.maximum_points,o.maximum_retained_coefficient_entries});
        if(possible>=4&&(out.numerical_rank>0||std::count_if(lambdas.begin(),lambdas.begin()+static_cast<std::ptrdiff_t>(possible),
              [](double l){return l!=0.;})>=4)) {
            scalar_products.emplace(A,b,scales(0));
            if(!scalar_products->resolved)scalar_products.reset();
        }
    }
    std::size_t retained=0;
    for(auto& point:out.points){
        if(out.points_attempted>=o.maximum_points||static_cast<std::size_t>(p)>o.maximum_retained_coefficient_entries-retained){
            point.message="Ridge grid point or storage budget exhausted";continue;}
        ++out.points_attempted;
        const auto lambda=shifted(split(point.lambda),-e);std::vector<Scaled> modes(static_cast<std::size_t>(k));
        Positive df,degrees,spectral;degrees.add(split(static_cast<double>(n-k)));spectral.add(*perpendicular);
        for(Index j=0;j<k;++j){
            const auto v=filter(svd.singularValues()(j),lambda,j<out.numerical_rank);df.add(v.df);degrees.add(v.remainder);
            spectral.square(mul(v.remainder,q[j]));modes[j]=shifted(mul(v.coefficient,q[j]),f-e);
        }
        const auto nu=degrees.total(),srss=shifted(spectral.total(),2*f);
        point.effective_degrees_of_freedom=val(df.total());point.residual_degrees_of_freedom=quantity(nu);point.spectral_residual_squared=quantity(srss);
        if(nu.fraction>0.){point.generalized_cross_validation=quantity(div(mul(split(static_cast<double>(n)),srss),mul(nu,nu)));point.gcv_available=true;}
        Vector x;bool represented=false;
        if(p==1){const auto scalar=scalar_coefficient(A,b,scales(0),reference(0),point.lambda,out.numerical_rank,
            scalar_products?&*scalar_products:nullptr);
            if(scalar){x=Vector::Constant(1,*scalar);represented=true;}}
        else represented=coefficients(V,modes,scales,reference,x);
        if(!represented){point.status=NumericalStatus::numerical_failure;point.message="Ridge physical coefficient range unresolved";continue;}
        point.coefficients=std::move(x);retained+=static_cast<std::size_t>(p);
        const auto& residual=physical_residual.evaluate(point.coefficients);const auto z=changes(point.coefficients,reference,scales);
        Positive rs,ps,obj;for(auto v:residual)rs.square(v);for(auto v:z)ps.square(v);
        point.residual_squared=quantity(rs.total());point.penalty_squared=quantity(ps.total());
        obj.add(rs.total());obj.add(mul(mul(split(point.lambda),split(point.lambda)),ps.total()));point.objective=quantity(obj.total());
        const auto cert=stationarity(A,b,point.coefficients,scales,B,V,svd.singularValues(),column_curvature,out.numerical_rank,y,residual,z,e,f,lambda,o.relative_stationarity_tolerance,o.scaled_correction_tolerance);
        point.relative_stationarity=cert.relative;point.scaled_correction=cert.correction;
        if(!std::isfinite(cert.relative)||cert.relative>o.relative_stationarity_tolerance||
            !std::isfinite(cert.correction)||cert.correction>o.scaled_correction_tolerance){
            point.status=NumericalStatus::tolerance_not_met;point.message="Actual physical ridge estimate failed relative stationarity";continue;}
        point.status=NumericalStatus::success;++out.completed_points;
        if(point.gcv_available&&(out.best_gcv_index==std::numeric_limits<std::size_t>::max()||
            compare(from_quantity(point.generalized_cross_validation),from_quantity(out.points[out.best_gcv_index].generalized_cross_validation))<0))
            out.best_gcv_index=static_cast<std::size_t>(&point-out.points.data());
    }
    if(out.completed_points==out.points.size())out.status=NumericalStatus::success;
    else if(std::any_of(out.points.begin(),out.points.end(),[](const auto& p){return p.status==NumericalStatus::max_iterations;}))out.status=NumericalStatus::max_iterations;
    else if(std::any_of(out.points.begin(),out.points.end(),[](const auto& p){return p.status==NumericalStatus::numerical_failure;}))out.status=NumericalStatus::numerical_failure;
    else out.status=NumericalStatus::tolerance_not_met;
    return out;
}

} // namespace control_library

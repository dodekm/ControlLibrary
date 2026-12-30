#include <control_library/sylvester.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

using Index=Eigen::Index;
using Complex=std::complex<double>;
using CM=Eigen::MatrixXcd;
using Sum=detail::QuadraticCostAccumulator;
constexpr double eps=std::numeric_limits<double>::epsilon();

struct Binary {
    double fraction{};
    int exponent{};
};
Binary binary(double value,int exponent=0) {
    if(value==0.)return {};
    int e=0;const double f=std::frexp(value,&e);
    return {f,exponent+e};
}
Binary scaled_sum(Sum& sum) {
    const auto v=sum.finish_scaled();return {v.fraction,v.exponent};
}
Binary add(Binary a,Binary b) {
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    if(a.exponent<b.exponent)std::swap(a,b);
    return binary(a.fraction+std::scalbn(b.fraction,b.exponent-a.exponent),a.exponent);
}
Binary divide(Binary a,Binary b) {
    if(b.fraction==0.)throw std::runtime_error("Sylvester equation has an unresolved zero eigenvalue sum");
    if(a.fraction==0.)return {};
    return binary(a.fraction/b.fraction,a.exponent-b.exponent);
}
Binary positive(Binary a){return {std::abs(a.fraction),a.exponent};}
bool smaller(Binary a,Binary b) {
    if(a.fraction==0.||b.fraction==0.)return a.fraction<b.fraction;
    return a.exponent==b.exponent?a.fraction<b.fraction:a.exponent<b.exponent;
}
double physical(Binary value) {
    const double x=std::scalbn(value.fraction,value.exponent);
    if(!std::isfinite(x)||(value.fraction!=0.&&x==0.))
        throw std::overflow_error("Sylvester solution coefficient is outside binary64 range");
    return x;
}
double ratio(Binary a,Binary b) {
    if(a.fraction==0.)return 0.;
    if(b.fraction==0.)return std::numeric_limits<double>::infinity();
    const auto r=divide(positive(a),positive(b));
    return std::scalbn(r.fraction,r.exponent);
}
Binary norm(const Matrix& a) {
    const double peak=a.cwiseAbs().maxCoeff();
    if(peak==0.)return {};
    // The diagnostic norm needs no reversible scaling of the tiny terms.
    int e=0;std::frexp(peak,&e);double energy=0.;
    for(Index i=0;i<a.size();++i){const double x=std::scalbn(a.data()[i],-e);energy+=x*x;}
    return binary(std::sqrt(energy),e);
}
void product(Sum& sum,double a,double b,double sign=1.) {
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}

// Exact original-coordinate effective triangular forcing. Every non-diagonal
// term is already available in ascending column / descending row order.
void forcing_terms(Sum& sum,const Matrix& a,const Matrix& b,const Matrix& q,
                   const Matrix& x,Index i,Index j,bool diagonal,double sign=1.) {
    product(sum,q(i,j),1.,sign);
    if(diagonal)return;
    for(Index k=i+1;k<a.rows();++k)product(sum,a(i,k),x(k,j),-sign);
    for(Index k=0;k<j;++k)product(sum,x(i,k),b(k,j),-sign);
}

// Guarded ordinary diagonal action. TwoSum obtains the exact tail of h=a+b;
// the independent FMA defect uses (h+tail)*x, not just the rounded divisor.
// On the moderate binary range below, all nonzero EFT/FMA terms remain
// normal and finite. The sum of their magnitudes, with a roundoff margin,
// bounds the true defect even if they cancel. Compare it to |q|, a lower
// bound on the component residual's denominator, before using this path.
bool ordinary_diagonal_error(double a,double b,double x,double q,double& residual) {
    const auto moderate=[](double z) {
        return z==0.||(std::abs(z)>=0x1p-300&&std::abs(z)<=0x1p300);
    };
    if(q==0.||!moderate(a)||!moderate(b)||!moderate(x)||!moderate(q))return false;
    const double h=a+b,z=h-a;
    const double tail=(a-(h-z))+(b-z);
    const double r=std::fma(h,x,-q),p=tail*x;
    // Both correctly rounded terms approximate their exact counterparts
    // within eps relative error in this range. The 128*eps guard lies
    // strictly inside the 256*eps component acceptance bound; adding
    // another roundoff allowance cannot cross that bound.
    if(!(std::abs(r)+std::abs(p)<=128.*eps*std::abs(q)))return false;
    const double action=std::fma(tail,x,h*x);
    residual=std::abs(std::fma(tail,x,r))/(std::abs(action)+std::abs(q));
    return true;
}

double component_error(const Matrix& a,const Matrix& b,const Matrix& q,
                       const Matrix& x,Index i,Index j,bool diagonal) {
    // Form the original represented terms independently; the rounded
    // scalar denominator used by the solve is not an error certificate.
    double ordinary=0.;
    if(diagonal&&ordinary_diagonal_error(a(i,i),b(j,j),x(i,j),q(i,j),ordinary))return ordinary;
    Sum action,rhs,defect;
    product(action,a(i,i),x(i,j));product(action,b(j,j),x(i,j));
    product(defect,a(i,i),x(i,j));product(defect,b(j,j),x(i,j));
    forcing_terms(rhs,a,b,q,x,i,j,diagonal);
    forcing_terms(defect,a,b,q,x,i,j,diagonal,-1.);
    const auto error=scaled_sum(defect);
    if(error.fraction==0.)return 0.;
    return ratio(error,add(positive(scaled_sum(action)),positive(scaled_sum(rhs))));
}

SylvesterResult triangular(const Matrix& a,const Matrix& b,const Matrix& q,bool diagonal) {
    Matrix x=Matrix::Zero(a.rows(),b.rows());
    Binary minimum{};
    const bool zero=q.isZero(0.);
    for(Index j=0;j<b.rows();++j)for(Index i=a.rows();i-->0;) {
        // Exponent-separated addition has no overflowing intermediate.
        // Opposite close binary numbers subtract exactly in the common
        // significand scale; exact zero sums always fail, even for Q=0.
        // The ordinary finite normal scalar sum has no exponent-range
        // obstacle. Preserve the scaled route for all exceptional sums.
        const double h=diagonal?a(i,i)+b(j,j):0.;
        const bool normal_diagonal=diagonal&&std::isnormal(h);
        const auto d=normal_diagonal?binary(h):add(binary(a(i,i)),binary(b(j,j)));
        if(d.fraction==0.)throw std::runtime_error("Sylvester equation is not unique: exact zero eigenvalue sum");
        const auto magnitude=positive(d);
        if(minimum.fraction==0.||smaller(magnitude,minimum))minimum=magnitude;
        if(zero)continue;
        if(diagonal) {
            if(q(i,j)==0.)continue;
            const double value=normal_diagonal?q(i,j)/h:0.;
            x(i,j)=std::isnormal(value)?value:physical(divide(binary(q(i,j)),d));
        } else {
            Sum sum;
            forcing_terms(sum,a,b,q,x,i,j,false);
            x(i,j)=physical(divide(scaled_sum(sum),d));
        }
    }
    double residual=0.;
    if(!zero)for(Index j=0;j<b.rows();++j)for(Index i=0;i<a.rows();++i) {
        if(diagonal&&q(i,j)==0.&&x(i,j)==0.)continue;
        residual=std::max(residual,component_error(a,b,q,x,i,j,diagonal));
    }
    if(!(residual<=256.*eps))
        throw std::runtime_error("Sylvester component residual could not be resolved");
    return {std::move(x),ratio(minimum,add(norm(a),norm(b))),residual};
}

int exponent_of(const Matrix& a) {
    int exponent=0;std::frexp(a.cwiseAbs().maxCoeff(),&exponent);return exponent;
}
Matrix scaled_real(const Matrix& a,int exponent) {
    Matrix result(a.rows(),a.cols());
    for(Index i=0;i<a.size();++i) {
        const double v=std::scalbn(a.data()[i],exponent);
        if(!std::isfinite(v)||std::scalbn(v,-exponent)!=a.data()[i])
            throw std::overflow_error("Sylvester common binary scaling would discard represented data");
        result.data()[i]=v;
    }
    return result;
}
Complex scaled_complex(Complex z,int exponent) {
    return {std::scalbn(z.real(),exponent),std::scalbn(z.imag(),exponent)};
}
double component_peak(Complex z) {return std::max(std::abs(z.real()),std::abs(z.imag()));}
Complex divided(Complex numerator,Complex denominator) {
    const double nm=component_peak(numerator),dm=component_peak(denominator);
    if(!(dm>0.)||!std::isfinite(dm)||!std::isfinite(nm))
        throw std::runtime_error("Sylvester triangular division is unresolved");
    if(nm==0.)return {};
    int ne=0,de=0;std::frexp(nm,&ne);std::frexp(dm,&de);
    const auto ns=scaled_complex(numerator,-ne),ds=scaled_complex(denominator,-de);
    if(scaled_complex(ns,ne)!=numerator||scaled_complex(ds,de)!=denominator)
        throw std::overflow_error("Sylvester triangular division scaling would discard represented data");
    const auto result=scaled_complex(ns/ds,ne-de);
    if(!std::isfinite(result.real())||!std::isfinite(result.imag())||result==Complex{})
        throw std::overflow_error("Sylvester triangular coefficient is outside numerical range");
    return result;
}

struct Schur {
    CM t,u;
    double uncertainty{};
};
Schur decompose(const Matrix& a) {
    const Index n=a.rows();
    if(a.isUpperTriangular(0.))return {a.cast<Complex>(),CM::Identity(n,n),0.};
    if(a.isLowerTriangular(0.)) {
        const CM u=CM::Identity(n,n).rowwise().reverse().eval();
        return {a.reverse().cast<Complex>().eval(),u,0.};
    }
    const Eigen::ComplexSchur<Matrix> factor(a);
    if(factor.info()!=Eigen::Success||!factor.matrixT().allFinite()||!factor.matrixU().allFinite())
        throw std::runtime_error("Sylvester Schur decomposition failed");
    const auto& t=factor.matrixT();const auto& u=factor.matrixU();
    const double scale=a.stableNorm(),tolerance=256.*eps*static_cast<double>(n);
    const double defect=(a.cast<Complex>()*u-u*t).stableNorm();
    const double orth=(u.adjoint()*u-CM::Identity(n,n)).stableNorm();
    if(!(defect<=tolerance*scale&&orth<=tolerance))
        throw std::runtime_error("Sylvester Schur decomposition lost numerical accuracy");
    return {t,u,defect+8.*eps*static_cast<double>(n)*scale};
}

// Bound inverse growth of the triangular Sylvester operator in component
// infinity norm using absolute upper/lower substitutions with forcing one.
// This is a conservative numerical screen for perturbation of Schur
// factors; a small computed eigenvalue sum alone is not a robust separation
// condition for nonnormal matrices. Exact triangular input needs no such
// inferred-spectrum screen.
double check_separation(const Schur& left,const Schur& right) {
    const Index n=left.t.rows(),m=right.t.rows();
    const double uncertainty=left.uncertainty+right.uncertainty;
    const bool uncertain=uncertainty>0.;
    Matrix growth;
    if(uncertain)growth=Matrix::Zero(n,m);
    const double limit=uncertain?.125/(uncertainty*(static_cast<double>(n)+m)):
                                std::numeric_limits<double>::infinity();
    double minimum=std::numeric_limits<double>::infinity();
    for(Index j=0;j<m;++j)for(Index i=n;i-->0;) {
        const double distance=std::abs(left.t(i,i)+right.t(j,j));
        if(!(distance>uncertainty&&std::isfinite(distance)))
            throw std::runtime_error("Sylvester eigenvalue-sum separation is unresolved");
        minimum=std::min(minimum,distance);
        if(uncertain) {
            double bound=1.;
            for(Index k=i+1;k<n;++k)bound+=std::abs(left.t(i,k))*growth(k,j);
            for(Index k=0;k<j;++k)bound+=growth(i,k)*std::abs(right.t(k,j));
            growth(i,j)=bound/distance;
            if(!(growth(i,j)<limit&&std::isfinite(growth(i,j))))
                throw std::runtime_error("Sylvester inverse-growth screen is unresolved");
        }
    }
    return minimum;
}

double coupled_residual(const Matrix& a,const Matrix& b,int ab_exponent,
                        const Matrix& q,int q_exponent,const Matrix& x) {
    const int xe=exponent_of(x);
    const Matrix xs=scaled_real(x,-xe);
    const int action_exp=ab_exponent+xe;
    const bool zero_x=xs.isZero(0.),zero_q=q.isZero(0.);
    if(zero_x&&zero_q)return 0.;
    const int e=zero_x?q_exponent:zero_q?action_exp:std::max(action_exp,q_exponent);
    Matrix defect=a*xs+xs*b;
    const double anorm=a.stableNorm()+b.stableNorm(),xnorm=xs.stableNorm();
    defect=defect.unaryExpr([&](double v){return std::scalbn(v,action_exp-e);}).eval();
    defect-=q.unaryExpr([&](double v){return std::scalbn(v,q_exponent-e);});
    const double denominator=std::scalbn(anorm*xnorm,action_exp-e)+
                             std::scalbn(q.stableNorm(),q_exponent-e);
    if(!defect.allFinite()||!(denominator>0.)||!std::isfinite(denominator))
        throw std::runtime_error("Sylvester original residual scale is unresolved");
    return defect.stableNorm()/denominator;
}

SylvesterResult coupled(const Matrix& a,const Matrix& b,const Matrix& q) {
    const Index n=a.rows(),m=b.rows();
    const double peak=std::max(a.cwiseAbs().maxCoeff(),b.cwiseAbs().maxCoeff());
    if(peak==0.)throw std::runtime_error("Sylvester equation is not unique: both operators are zero");
    int e=0;std::frexp(peak,&e);
    const Matrix as=scaled_real(a,-e),bs=scaled_real(b,-e);
    const auto left=decompose(as),right=decompose(bs);
    const double separation=check_separation(left,right)/(as.stableNorm()+bs.stableNorm());
    if(q.isZero(0.))return {Matrix::Zero(n,m),separation,0.};
    const int f=exponent_of(q);
    const Matrix qs=scaled_real(q,-f);
    const CM w=left.u.adjoint()*qs.cast<Complex>()*right.u;
    if(!w.allFinite())throw std::overflow_error("Sylvester transformed forcing exceeded numerical range");
    CM y=CM::Zero(n,m);
    // For column j in increasing order:
    // (T + S(j,j) I) Y(:,j) = W(:,j) - sum_{k<j} Y(:,k) S(k,j).
    // Backward triangular substitution solves its rows. No Kronecker system.
    for(Index j=0;j<m;++j) {
        Eigen::VectorXcd rhs=w.col(j);
        for(Index k=0;k<j;++k)rhs-=y.col(k)*right.t(k,j);
        if(!rhs.allFinite())throw std::overflow_error("Sylvester triangular forcing exceeded numerical range");
        for(Index i=n;i-->0;) {
            Complex v=rhs(i);
            for(Index k=i+1;k<n;++k)v-=left.t(i,k)*y(k,j);
            y(i,j)=divided(v,left.t(i,i)+right.t(j,j));
        }
    }
    double largest=0.;
    for(Index i=0;i<y.size();++i)largest=std::max(largest,component_peak(y.data()[i]));
    int ye=0;std::frexp(largest,&ye);
    if(ye!=0)for(Index i=0;i<y.size();++i) {
        const auto v=scaled_complex(y.data()[i],-ye);
        if(scaled_complex(v,ye)!=y.data()[i])
            throw std::overflow_error("Sylvester triangular solution scaling would discard represented data");
        y.data()[i]=v;
    }
    const CM transformed=left.u*y*right.u.adjoint();
    const double tolerance=256.*eps*(static_cast<double>(n)+m);
    if(!transformed.allFinite()||!(transformed.imag().stableNorm()<=tolerance*transformed.real().stableNorm()))
        throw std::runtime_error("Sylvester inverse transform did not resolve a real solution");
    Matrix x(n,m);
    for(Index j=0;j<m;++j)for(Index i=0;i<n;++i)x(i,j)=physical(binary(transformed(i,j).real(),f-e+ye));
    const double residual=coupled_residual(as,bs,e,qs,f,x);
    if(!(residual<=tolerance))throw std::runtime_error("Sylvester original equation residual could not be resolved");
    return {std::move(x),separation,residual};
}

} // namespace

SylvesterResult solve_sylvester(const Matrix& a,const Matrix& b,const Matrix& q) {
    if(a.rows()==0||b.rows()==0||a.rows()!=a.cols()||b.rows()!=b.cols()||
       q.rows()!=a.rows()||q.cols()!=b.rows()||!a.allFinite()||!b.allFinite()||!q.allFinite())
        throw std::invalid_argument("Invalid Sylvester operator or forcing dimensions/data");
    if(a.isDiagonal(0.)&&b.isDiagonal(0.))return triangular(a,b,q,true);
    const bool upper_a=a.isUpperTriangular(0.),upper_b=b.isUpperTriangular(0.);
    const bool lower_a=!upper_a&&a.isLowerTriangular(0.),lower_b=!upper_b&&b.isLowerTriangular(0.);
    if(a.rows()<=4&&b.rows()<=4&&(upper_a||lower_a)&&(upper_b||lower_b)) {
        if(!lower_a&&!lower_b)return triangular(a,b,q,false);
        const Matrix ar=lower_a?a.reverse().eval():a;
        const Matrix br=lower_b?b.reverse().eval():b;
        Matrix qr=q;
        if(lower_a)qr=qr.colwise().reverse().eval();
        if(lower_b)qr=qr.rowwise().reverse().eval();
        auto result=triangular(ar,br,qr,false);
        if(lower_a)result.solution=result.solution.colwise().reverse().eval();
        if(lower_b)result.solution=result.solution.rowwise().reverse().eval();
        return result;
    }
    return coupled(a,b,q);
}

} // namespace control_library

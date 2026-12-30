#pragma once

#include <control_library/types.hpp>
#include "quadratic_cost_accumulator.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library::detail::covariance_boundary {

// Normalizing covariance with rounded square roots can turn an exactly
// singular represented covariance into a spuriously positive correlation
// pivot. Keep the ordinary path for well-resolved pivots; confirm the
// exceptional covariance in original, reversibly scaled binary units.
template <typename Factor>
inline bool resolved_covariance_pivots(const Factor& factor,const Vector& diagonal) {
    if (factor.info()!=Eigen::Success) return false;
    const auto pivots=factor.matrixLLT().diagonal();
    const double guard=8.0*std::sqrt(static_cast<double>(diagonal.size())*
                                         std::numeric_limits<double>::epsilon());
    for (Eigen::Index i=0;i<diagonal.size();++i)
        if (!(pivots(i)>guard*std::sqrt(diagonal(i)))) return false;
    return true;
}

using CovarianceSum=detail::QuadraticCostAccumulator;
inline void covariance_add(CovarianceSum& sum,double a,double b,double weight=1.0) {
    if (a!=0.0&&b!=0.0&&weight!=0.0)
        sum.add(CovarianceSum::split(a),CovarianceSum::split(b),weight,false);
}
inline CovarianceSum::Scaled covariance_scaled(double value) {
    int exponent=0;const double fraction=std::frexp(value,&exponent);
    return {fraction,exponent};
}

inline double conditional_whitening(CovarianceSum::Scaled numerator,
                             CovarianceSum::Scaled a,CovarianceSum::Scaled b) {
    if (numerator.fraction==0.0) return 0.0;
    int exponent=a.exponent+b.exponent;
    double product=a.fraction*b.fraction;
    if (exponent%2!=0) { product*=2.0;--exponent; }
    const double value=std::scalbn(numerator.fraction/std::sqrt(product),
                                   numerator.exponent-exponent/2);
    if (!std::isfinite(value)||value==0.0)
        throw std::overflow_error("Near-singular whitened sensitivity is not representable");
    return value;
}

// For two or three observations the original Sylvester determinants and
// expanded conditional residuals have at most three represented factors.
// This avoids both a false singular-pivot sign and a noisy division by a
// rounded Cholesky off-diagonal in an otherwise resolvable small SPD model.
inline void exact_small_covariance_whitening(const Matrix& covariance,Matrix& rhs) {
    const bool three=covariance.rows()==3;
    const double a=covariance(0,0),b=covariance(1,0),d=covariance(1,1);
    const auto a_scaled=covariance_scaled(a);
    CovarianceSum det2;
    covariance_add(det2,a,d);covariance_add(det2,b,b,-1.0);
    const auto minor2=det2.finish_scaled();
    if (!(minor2.fraction>0.0))
        throw std::invalid_argument("Observation covariance is not positive definite (exact principal minor)");
    double c=0.0,e=0.0,f=0.0;
    CovarianceSum::Scaled minor3{};
    if (three) {
        c=covariance(2,0);e=covariance(2,1);f=covariance(2,2);
        CovarianceSum det3;
        covariance_add(det3,a,d,f);
        covariance_add(det3,b,c,e);covariance_add(det3,b,c,e);
        covariance_add(det3,a,e,-e);
        covariance_add(det3,d,c,-c);
        covariance_add(det3,f,b,-b);
        minor3=det3.finish_scaled();
        if (!(minor3.fraction>0.0))
            throw std::invalid_argument("Observation covariance is not positive definite (exact principal minor)");
    }
    if (!rhs.allFinite())
        throw std::overflow_error("Near-singular whitened sensitivities are not representable");
    const auto one=covariance_scaled(1.0);
    for (Eigen::Index j=0;j<rhs.cols();++j) {
        const double x=rhs(0,j),y=rhs(1,j),z=three?rhs(2,j):0.0;
        CovarianceSum second;
        covariance_add(second,a,y);covariance_add(second,b,x,-1.0);
        const auto numerator2=second.finish_scaled();
        rhs(0,j)=conditional_whitening(covariance_scaled(x),a_scaled,one);
        rhs(1,j)=conditional_whitening(numerator2,a_scaled,minor2);
        if (three) {
            // Residual after conditioning on the first two observations:
            // [(ad-b²)z - (ae-bc)y - (dc-be)x] / sqrt(det2*det3).
            CovarianceSum third;
            covariance_add(third,a,d,z);covariance_add(third,b,b,-z);
            covariance_add(third,a,e,-y);covariance_add(third,b,c,y);
            covariance_add(third,d,c,-x);covariance_add(third,b,e,x);
            rhs(2,j)=conditional_whitening(third.finish_scaled(),minor2,minor3);
        }
    }
}

struct BinaryCovariance {
    Matrix normalized;
    Vector units;
};

// Reversible congruence of the original represented symmetric covariance;
// returning no value denotes a numerical range/symmetry limitation.
inline std::optional<BinaryCovariance> reversible_covariance_units(const Matrix& covariance) {
    if (covariance.rows()==0||covariance.rows()!=covariance.cols()||
        !covariance.allFinite()||(covariance.diagonal().array()<=0.0).any()||
        covariance!=covariance.transpose()) return std::nullopt;
    const Eigen::Index m=covariance.rows();
    Vector units(m);
    std::vector<int> exponents(static_cast<std::size_t>(m));
    for (Eigen::Index i=0;i<m;++i) {
        const int e=std::ilogb(covariance(i,i));
        const int half=e>=0?e/2:-((-e+1)/2);
        exponents[static_cast<std::size_t>(i)]=half;
        units(i)=std::scalbn(1.0,half);
    }
    Matrix normalized(m,m);
    for (Eigen::Index j=0;j<m;++j)
        for (Eigen::Index i=0;i<m;++i) {
            const int shift=exponents[static_cast<std::size_t>(i)]+exponents[static_cast<std::size_t>(j)];
            const double original=covariance(i,j);
            normalized(i,j)=std::scalbn(original,-shift);
            if (!std::isfinite(normalized(i,j))||std::scalbn(normalized(i,j),shift)!=original)
                return std::nullopt;
        }
    return BinaryCovariance{std::move(normalized),std::move(units)};
}

} // namespace control_library::detail::covariance_boundary

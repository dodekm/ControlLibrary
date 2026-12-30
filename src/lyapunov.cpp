#include <control_library/lyapunov.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

using Index = Eigen::Index;
using Complex = std::complex<double>;
using ComplexMatrix = Eigen::MatrixXcd;
constexpr double epsilon = std::numeric_limits<double>::epsilon();

void require_finite(const Matrix& value) {
    if (!value.allFinite())
        throw std::overflow_error("Lyapunov solution is outside numerical range");
}

Matrix symmetric_forcing(const Matrix& a, const Matrix& q) {
    if (a.rows() <= 0 || a.rows() != a.cols() || !a.allFinite() ||
        q.rows() != a.rows() || q.cols() != a.cols() || !q.allFinite())
        throw std::invalid_argument("Lyapunov equations require finite square A and matching Q");
    Matrix symmetric = q;
    for (Index j = 0; j < q.cols(); ++j) {
        for (Index i = 0; i < j; ++i) {
            const double x = q(i, j), y = q(j, i);
            if (x != y) {
                const double scale = std::max(std::abs(x), std::abs(y));
                if (std::abs(x / scale - y / scale) > 64.0 * epsilon)
                    throw std::invalid_argument("Lyapunov forcing must be symmetric");
                symmetric(i, j) = symmetric(j, i) = 0.5 * x + 0.5 * y;
            }
        }
    }
    return symmetric;
}

struct BinaryValue {
    double fraction;
    int exponent;
};

BinaryValue binary_value(double value, int exponent = 0) {
    int adjustment = 0;
    const double fraction = std::frexp(value, &adjustment);
    return {fraction, exponent + adjustment};
}

BinaryValue product(BinaryValue a, BinaryValue b) {
    return binary_value(a.fraction * b.fraction, a.exponent + b.exponent);
}

BinaryValue quotient(BinaryValue a, BinaryValue b) {
    return binary_value(a.fraction / b.fraction, a.exponent - b.exponent);
}

double restore(BinaryValue value) {
    return std::scalbn(value.fraction, value.exponent);
}

// Relative residual of q=(a_i+a_j)*x in isolated scalar coordinates. No
// overflowing sum of rates or underflowing intermediate product is needed.
double diagonal_residual(BinaryValue forcing, BinaryValue action) {
    if (forcing.fraction == 0.0 && action.fraction == 0.0)
        return 0.0;
    const int exponent = forcing.fraction == 0.0 ? action.exponent
                       : action.fraction == 0.0 ? forcing.exponent
                       : std::max(forcing.exponent, action.exponent);
    const double q = std::scalbn(forcing.fraction, forcing.exponent - exponent);
    const double y = std::scalbn(action.fraction, action.exponent - exponent);
    return std::abs(q - y) / (std::abs(q) + std::abs(y));
}

ContinuousLyapunovResult diagonal_solution(const Matrix& a, const Matrix& q) {
    const Index n = a.rows();
    const double abscissa = a.diagonal().maxCoeff();
    if (!(abscissa < 0.0))
        throw std::runtime_error("Strict Hurwitz stability not established");
    Matrix x(n, n);
    double residual = 0.0;
    for (Index j = 0; j < n; ++j) {
        for (Index i = 0; i <= j; ++i) {
            const double ri = -a(i, i), rj = -a(j, j);
            const double scale = std::max(ri, rj);
            const auto rate = product(binary_value(scale), binary_value(ri / scale + rj / scale));
            const auto forcing = binary_value(q(i, j));
            const double entry = restore(quotient(forcing, rate));
            if (!std::isfinite(entry))
                throw std::overflow_error("Diagonal Lyapunov solution exceeded numerical range");
            x(i, j) = x(j, i) = entry;
            residual = std::max(residual,
                diagonal_residual(forcing, product(rate, binary_value(entry))));
        }
    }
    if (!(residual <= 256.0 * epsilon))
        throw std::runtime_error("Diagonal Lyapunov residual could not be resolved");
    return {std::move(x), abscissa, residual};
}

// Real triangular systems have exact represented diagonal eigenvalues and
// need neither a complex Schur transform nor a global normalization. Use
// X(i,j)=X(j,i) to solve only the upper triangle in descending column/row
// order. The effective RHS is Q(i,j) plus the already known coupling terms.
template<class Add>
void triangular_terms(const Matrix& a, const Matrix& q, const Matrix& x,
                      Index i, Index j, bool reverse, Add add) {
    if (!reverse) {
        add(q(i,j),1.0);
        for (Index k=i+1;k<a.rows();++k)
            add(a(i,k),x(k,j));
        for (Index k=j+1;k<a.rows();++k)
            add(x(i,k),a(j,k));
    } else {
        for (Index k=a.rows();k-->j+1;)
            add(x(i,k),a(j,k));
        for (Index k=a.rows();k-->i+1;)
            add(a(i,k),x(k,j));
        add(q(i,j),1.0);
    }
}

BinaryValue triangular_rhs(const Matrix& a, const Matrix& q, const Matrix& x,
                           Index i, Index j, bool reverse=false) {
    double sum=0.0,magnitude=0.0;
    bool unsafe=false;
    triangular_terms(a,q,x,i,j,reverse,[&](double l,double r) {
        if (l==0.0 || r==0.0)
            return;
        const double term=l*r;
        if (!std::isnormal(term)) {
            unsafe=true; // underflow/overflow before signed accumulation
            return;
        }
        sum+=term;
        magnitude+=std::abs(term);
    });
    // Ordinary moderately conditioned sums have at most 32-fold relative
    // rounding amplification. Even a rounded zero is ambiguous when actual
    // terms exist; recover it from the original represented factors.
    if (!unsafe && std::isfinite(sum) && std::isfinite(magnitude) &&
            (magnitude==0.0 || (std::isnormal(sum) && std::abs(sum)>=magnitude/32.0)))
        return binary_value(sum);
    detail::QuadraticCostAccumulator exact;
    using Accumulator=detail::QuadraticCostAccumulator;
    triangular_terms(a,q,x,i,j,reverse,[&](double l,double r) {
        if (l!=0.0 && r!=0.0)
            exact.add(Accumulator::split(l),Accumulator::split(r),1.0,false);
    });
    const auto value=exact.finish_scaled();
    return {value.fraction,value.exponent};
}

BinaryValue triangular_rate(double ri,double rj) {
    const double sum=ri+rj;
    if (std::isfinite(sum))
        return binary_value(sum);
    // Both rates are finite positive. Their sum alone may overflow, even
    // when the solution coefficient is representable.
    return binary_value(0.5*ri+0.5*rj,1);
}

ContinuousLyapunovResult triangular_solution(const Matrix& a,const Matrix& q) {
    const Index n=a.rows();
    const double abscissa=a.diagonal().maxCoeff();
    if (!(abscissa<0.0))
        throw std::runtime_error("Strict Hurwitz stability not established");
    Matrix x=Matrix::Zero(n,n);
    if (q.isZero(0.0))
        return {std::move(x),abscissa,0.0};
    for (Index j=n;j-->0;) {
        for (Index i=j+1;i-->0;) {
            const auto rhs=triangular_rhs(a,q,x,i,j);
            const auto rate=triangular_rate(-a(i,i),-a(j,j));
            const double entry=restore(quotient(rhs,rate));
            if (!std::isfinite(entry))
                throw std::overflow_error("Triangular Lyapunov solution exceeded numerical range");
            x(i,j)=x(j,i)=entry;
        }
    }
    // Recompute the signed effective RHS in reverse order, independently of
    // the solve, then compare it with the diagonal action in original units.
    // A normwise residual scaled by a huge off-diagonal coupling can hide
    // an entirely lost variance/cross term after exact cancellation.
    double residual=0.0;
    for (Index j=0;j<n;++j) {
        for (Index i=0;i<=j;++i) {
            const auto rhs=triangular_rhs(a,q,x,i,j,true);
            const auto rate=triangular_rate(-a(i,i),-a(j,j));
            residual=std::max(residual,diagonal_residual(rhs,product(rate,binary_value(x(i,j)))));
        }
    }
    if (!(residual<=256.0*epsilon*static_cast<double>(n)))
        throw std::runtime_error("Triangular Lyapunov component residual could not be resolved");
    return {std::move(x),abscissa,residual};
}

struct ScaledMatrix {
    Matrix value;
    int exponent;
};

ScaledMatrix normalize(const Matrix& matrix) {
    require_finite(matrix);
    int exponent = 0;
    std::frexp(matrix.cwiseAbs().maxCoeff(), &exponent);
    Matrix scaled = matrix;
    for (Index k = 0; k < matrix.size(); ++k) {
        const double original = matrix.data()[k];
        scaled.data()[k] = std::scalbn(original, -exponent);
        if (std::scalbn(scaled.data()[k], exponent) != original)
            throw std::overflow_error("Lyapunov normalization would discard represented entries");
    }
    return {std::move(scaled), exponent};
}

ComplexMatrix scale_complex(const ComplexMatrix& original, int exponent) {
    ComplexMatrix scaled = original;
    for (Index k = 0; k < original.size(); ++k) {
        const Complex value = original.data()[k];
        const Complex v(std::scalbn(value.real(), exponent), std::scalbn(value.imag(), exponent));
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag()) ||
            std::scalbn(v.real(), -exponent) != value.real() ||
            std::scalbn(v.imag(), -exponent) != value.imag())
            throw std::overflow_error("Lyapunov complex scaling would discard represented entries");
        scaled.data()[k] = v;
    }
    return scaled;
}

Complex scaled_division(Complex numerator, Complex denominator) {
    const double dm = std::max(std::abs(denominator.real()), std::abs(denominator.imag()));
    const double nm = std::max(std::abs(numerator.real()), std::abs(numerator.imag()));
    if (dm == 0.0 || !std::isfinite(denominator.real()) || !std::isfinite(denominator.imag()) ||
        !std::isfinite(numerator.real()) || !std::isfinite(numerator.imag()))
        throw std::runtime_error("Lyapunov triangular solve has unresolved separation");
    if (nm == 0.0)
        return Complex{};
    int en = 0, ed = 0;
    std::frexp(nm, &en);
    std::frexp(dm, &ed);
    const Complex n(std::scalbn(numerator.real(), -en), std::scalbn(numerator.imag(), -en));
    const Complex d(std::scalbn(denominator.real(), -ed), std::scalbn(denominator.imag(), -ed));
    const Complex z = n / d;
    const Complex result(std::scalbn(z.real(), en - ed), std::scalbn(z.imag(), en - ed));
    if (!std::isfinite(result.real()) || !std::isfinite(result.imag()))
        throw std::overflow_error("Lyapunov triangular solution exceeded numerical range");
    return result;
}

// Independent normwise backward residual in original equation units, not
// in the Schur basis. Align the exponents of A*X and Q before adding.
// Multiplication roundoff is governed by ||A||*||X||, not ||A*X||,
// which can be small through cancellation in a stiff coupled system.
double residual_in_original_coordinates(const Matrix& a, const Matrix& x, const Matrix& q) {
    const auto as = normalize(a);
    const auto xs = normalize(x);
    const auto qs = normalize(q);
    const bool zero_x = xs.value.isZero(0.0), zero_q = qs.value.isZero(0.0);
    if (zero_x && zero_q)
        return 0.0;
    const int product_exponent = as.exponent + xs.exponent;
    const int exponent = zero_x ? qs.exponent : zero_q ? product_exponent
                                      : std::max(product_exponent, qs.exponent);
    const Matrix ax = as.value * xs.value;
    const Matrix product = ax.unaryExpr([&](double v) {
        return std::scalbn(v, product_exponent - exponent);
    });
    const Matrix forcing = qs.value.unaryExpr([&](double v) {
        return std::scalbn(v, qs.exponent - exponent);
    });
    const Matrix defect = product + product.transpose() + forcing;
    const double denominator = std::scalbn(2.0 * as.value.stableNorm() * xs.value.stableNorm(),
                                          product_exponent - exponent) + forcing.stableNorm();
    if (!(denominator > 0.0) || !std::isfinite(denominator) || !defect.allFinite())
        throw std::runtime_error("Lyapunov residual scale could not be resolved");
    return defect.stableNorm() / denominator;
}

// For a real 2x2 matrix the exact Hurwitz criterion is trace < 0 and
// determinant > 0. A small nonnormal Schur backward error alone does not
// preserve this classification near a defective eigenvalue. Compare the
// original represented inputs before forming any normalized Schur factors.
bool strictly_hurwitz_two_by_two(const Matrix& a) {
    // Negation and comparison give the exact sign of the trace, without
    // overflowing an addition of two large diagonal entries.
    if (!(a(0,0) < -a(1,1)))return false;
    const auto sign_product=[](double x,double y){
        if(x==0.0 || y==0.0)return 0;
        return std::signbit(x)==std::signbit(y)?1:-1;
    };
    const int left_sign=sign_product(a(0,0),a(1,1)),right_sign=sign_product(a(0,1),a(1,0));
    // Most ordinary damped coupled systems have differently signed terms.
    // No multiplication or exponent scaling is necessary for that case.
    if(left_sign!=right_sign)return left_sign>right_sign;
    if(left_sign==0)return false;
    const auto x=binary_value(a(0,0)),y=binary_value(a(1,1));
    const auto z=binary_value(a(0,1)),w=binary_value(a(1,0));
    const int p_exponent=x.exponent+y.exponent,q_exponent=z.exponent+w.exponent;
    const double p=x.fraction*y.fraction,q=z.fraction*w.fraction;
    const auto left=binary_value(p,p_exponent),right=binary_value(q,q_exponent);
    // These are correctly rounded products with unbounded binary exponents.
    // Their strict order implies the exact product order by monotonicity.
    if(left.exponent!=right.exponent)
        return left_sign>0 ? left.exponent>right.exponent : left.exponent<right.exponent;
    if(left.fraction!=right.fraction)return left.fraction>right.fraction;
    // Equal rounded products cancel exactly. The FMA remainder of each
    // product of normalized binary64 mantissas is itself exactly
    // representable (zero or a normal value, no smaller than 2^-106).
    // Since |p| and |q| are in [1/4,1), a rounded-product tie implies
    // |p_exponent - q_exponent| <= 1. Align those exact remainders by the
    // reversible factor of two, then compare them without another sum.
    const double p_error=std::fma(x.fraction,y.fraction,-p);
    const double q_error=std::fma(z.fraction,w.fraction,-q);
    const int common=std::max(p_exponent,q_exponent);
    return std::scalbn(p_error,p_exponent-common)>std::scalbn(q_error,q_exponent-common);
}

ContinuousLyapunovResult schur_solution(const Matrix& a, const Matrix& q) {
    const Index n = a.rows();
    if (n==2 && !strictly_hurwitz_two_by_two(a))
        throw std::runtime_error("Non-Hurwitz represented two-state dynamics");
    const auto as = normalize(a);
    const auto qs = normalize(q);
    const double tolerance = 256.0 * epsilon * static_cast<double>(n);
    ComplexMatrix t, u;
    double uncertainty = 0.0;
    if (as.value.isUpperTriangular(0.0)) {
        // Here the diagonal eigenvalues are known without a numerical Schur
        // reduction, even for an exactly triangular nonnormal realization.
        t = as.value.cast<Complex>();
        u = ComplexMatrix::Identity(n, n);
    } else {
        const Eigen::ComplexSchur<Matrix> schur(as.value);
        if (schur.info() != Eigen::Success || !schur.matrixT().allFinite() ||
            !schur.matrixU().allFinite())
            throw std::runtime_error("Lyapunov Schur decomposition failed");
        t = schur.matrixT();
        u = schur.matrixU();
        const double norm = as.value.stableNorm();
        const double defect = (as.value.cast<Complex>() * u - u * t).stableNorm();
        const double orthogonality =
            (u.adjoint() * u - ComplexMatrix::Identity(n, n)).stableNorm();
        if (!(defect <= tolerance * norm && orthogonality <= tolerance))
            throw std::runtime_error("Lyapunov Schur decomposition lost accuracy");
        // Conservative numerical separation screen, not an interval proof
        // of eigenvalue robustness to general nonnormal perturbations.
        uncertainty = defect + 8.0 * epsilon * static_cast<double>(n) * norm;
    }
    const double scaled_abscissa = t.diagonal().real().maxCoeff();
    const double abscissa = std::scalbn(scaled_abscissa, as.exponent);
    if (!(scaled_abscissa < -uncertainty && abscissa < 0.0 && std::isfinite(abscissa)))
        throw std::runtime_error("Strict Hurwitz stability not established");
    if (q.isZero(0.0))
        return {Matrix::Zero(n, n), abscissa, 0.0};

    // Scale down the forcing by a power comparable to the slowest decay.
    // The correction is restored afterwards. Avoid overflowing the
    // triangular solution merely because the normalized A has tiny rates.
    ComplexMatrix w = u.adjoint() * qs.value.cast<Complex>() * u;
    if (!w.allFinite())
        throw std::overflow_error("Lyapunov Schur forcing is not representable");
    int decay_exponent = 0;
    std::frexp(-scaled_abscissa, &decay_exponent);
    const int shift = std::min(0, decay_exponent);
    if (shift != 0)
        w = scale_complex(w, shift);

    // Bartels-Stewart triangular back-substitution for T Y + Y T^* + W=0.
    // Descending columns and rows make the two required sums known.
    ComplexMatrix y = ComplexMatrix::Zero(n, n);
    for (Index j = n; j-- > 0;) {
        for (Index i = n; i-- > 0;) {
            Complex rhs = -w(i, j);
            for (Index k = i + 1; k < n; ++k)
                rhs -= t(i, k) * y(k, j);
            for (Index k = j + 1; k < n; ++k)
                rhs -= y(i, k) * std::conj(t(j, k));
            const Complex denominator = t(i, i) + std::conj(t(j, j));
            y(i, j) = scaled_division(rhs, denominator);
        }
    }

    // Normalize the solution before the inverse unitary transform, then restore
    // its original units. Reject a significant imaginary part or residual.
    const double y_magnitude = std::max(y.real().cwiseAbs().maxCoeff(),
                                        y.imag().cwiseAbs().maxCoeff());
    int y_exponent = 0;
    std::frexp(y_magnitude, &y_exponent);
    if (y_exponent != 0)
        y = scale_complex(y, -y_exponent);
    const ComplexMatrix transformed = u * y * u.adjoint();
    if (!transformed.allFinite())
        throw std::overflow_error("Lyapunov inverse Schur transform exceeded numerical range");
    const double real_norm = transformed.real().stableNorm();
    if (!(transformed.imag().stableNorm() <= tolerance * real_norm))
        throw std::runtime_error("Lyapunov solution lost real symmetry");
    Matrix x(n, n);
    const int exponent = qs.exponent - as.exponent - shift + y_exponent;
    for (Index j = 0; j < n; ++j) {
        for (Index i = 0; i <= j; ++i) {
            const double p = transformed(i, j).real(), r = transformed(j, i).real();
            const double value = p == r ? p : 0.5 * p + 0.5 * r;
            x(i, j) = x(j, i) = std::scalbn(value, exponent);
        }
    }
    require_finite(x);
    const double residual = residual_in_original_coordinates(a, x, q);
    if (!(residual <= tolerance))
        throw std::runtime_error("Lyapunov residual could not be resolved");
    return {std::move(x), abscissa, residual};
}

// Separate only exactly independent A/Q blocks. Each can then keep its own
// physical scales and numerical stability check.
std::vector<std::vector<Index>> components(const Matrix& a, const Matrix& q) {
    const Index n = a.rows();
    std::vector<std::vector<Index>> blocks;
    std::vector<bool> visited(static_cast<std::size_t>(n), false);
    Index remaining = n;
    for (Index i = 0; i < n; ++i) {
        if (visited[i])
            continue;
        auto& block = blocks.emplace_back();
        block.push_back(i);
        visited[i] = true;
        --remaining;
        for (std::size_t k = 0; k < block.size() && remaining; ++k) {
            const Index row = block[k];
            for (Index col = 0; col < n; ++col) {
                if (!visited[col] && (a(row, col) != 0.0 || a(col, row) != 0.0 ||
                                     q(row, col) != 0.0 || q(col, row) != 0.0)) {
                    block.push_back(col);
                    visited[col] = true;
                    --remaining;
                }
            }
        }
        if (block.size() == static_cast<std::size_t>(n))
            return {};
    }
    return blocks;
}

ContinuousLyapunovResult solve(const Matrix& a, const Matrix& q) {
    if (a.isDiagonal(0.0))
        return diagonal_solution(a, q);
    auto blocks=components(a,q);
    const bool upper=a.isUpperTriangular(0.0), lower=a.isLowerTriangular(0.0);
    if (blocks.empty()) {
        if (upper)
            return triangular_solution(a,q);
        if (lower) {
            auto result=triangular_solution(a.reverse().eval(),q.reverse().eval());
            result.solution=result.solution.reverse().eval();
            return result;
        }
        return schur_solution(a,q);
    }
    ContinuousLyapunovResult result{Matrix::Zero(a.rows(), a.cols()),
                                     -std::numeric_limits<double>::infinity(), 0.0};
    for (auto& indices : blocks) {
        // A graph traversal need not return the original triangular order.
        // Preserve that order for each exact triangular independent block.
        if (upper || lower)
            std::sort(indices.begin(),indices.end());
        const Index size=static_cast<Index>(indices.size());
        Matrix ab(size, size), qb(size, size);
        for (Index j = 0; j < size; ++j)
            for (Index i = 0; i < size; ++i) {
                ab(i, j) = a(indices[i], indices[j]);
                qb(i, j) = q(indices[i], indices[j]);
            }
        const auto block = solve(ab, qb);
        for (Index j = 0; j < size; ++j)
            for (Index i = 0; i < size; ++i)
                result.solution(indices[i], indices[j]) = block.solution(i, j);
        result.spectral_abscissa = std::max(result.spectral_abscissa, block.spectral_abscissa);
        result.relative_residual = std::max(result.relative_residual, block.relative_residual);
    }
    return result;
}

// Exact original two-state Jury signs are a necessary screen before the
// numerical Schur test. A small backward error need not preserve near-
// defective eigenvalues. All three dyadic expressions use the original A.
bool stein_two_state_schur(const Matrix& a) {
    using Sum=detail::QuadraticCostAccumulator;
    const auto one=Sum::split(1.0),x=Sum::split(a(0,0)),y=Sum::split(a(0,1));
    const auto z=Sum::split(a(1,0)),w=Sum::split(a(1,1));
    const auto positive=[&](double trace_sign,double determinant_sign) {
        Sum sum;sum.add(one,one,1.0,false);
        if(trace_sign!=0.0){sum.add(x,one,trace_sign,false);sum.add(w,one,trace_sign,false);}
        sum.add(x,w,determinant_sign,false);sum.add(y,z,-determinant_sign,false);
        return sum.finish_scaled().fraction>0.0;
    };
    return positive(-1.0,1.0)&&positive(1.0,1.0)&&positive(0.0,-1.0);
}

// Componentwise backward error for small exact triangular solves. Retain
// the signed effective forcing and diagonal action separately; using the
// norm of the much larger AXA^T terms could hide a lost small coefficient.
using SteinSum=detail::QuadraticCostAccumulator;
BinaryValue stein_scaled(SteinSum& sum) {
    const auto v=sum.finish_scaled();return {v.fraction,v.exponent};
}
void stein_single(SteinSum& sum,double value,double sign=1.0) {
    if(value!=0.0)sum.add(SteinSum::split(value),SteinSum::split(1.0),sign,false);
}
void stein_triple(SteinSum& sum,double a,double b,double x,double sign=1.0) {
    if(a!=0.0&&b!=0.0&&x!=0.0)sum.add(SteinSum::split(a),SteinSum::split(b),sign*x,false);
}

double stein_component_residual(SteinSum& action,SteinSum& rhs,SteinSum& defect) {
    const auto lhs=stein_scaled(action),right=stein_scaled(rhs),error=stein_scaled(defect);
    if(error.fraction==0.0)return 0.0;
    if(lhs.fraction==0.0&&right.fraction==0.0)return std::numeric_limits<double>::infinity();
    const int exponent=lhs.fraction==0.0?right.exponent:right.fraction==0.0?lhs.exponent:
                       std::max(lhs.exponent,right.exponent);
    const double scale=std::scalbn(std::abs(lhs.fraction),lhs.exponent-exponent)+
                       std::scalbn(std::abs(right.fraction),right.exponent-exponent);
    return std::scalbn(std::abs(error.fraction),error.exponent-exponent)/scale;
}

// A and X are real upper triangular and symmetric respectively. The
// descending-column/descending-row order makes every off-diagonal action
// in this effective forcing known before the current coefficient is solved.
void stein_rhs(SteinSum& sum,const Matrix& a,const Matrix& q,const Matrix& x,
               Index i,Index j,bool diagonal,double sign=1.0) {
    stein_single(sum,q(i,j),sign);
    if(diagonal)return;
    const Index n=a.rows();
    for(Index k=i;k<n;++k)for(Index l=j;l<n;++l) {
        if(k==i&&l==j)continue;
        stein_triple(sum,a(i,k),a(j,l),x(k,l),sign);
    }
}

DiscreteLyapunovResult stein_small_triangular(const Matrix& a,const Matrix& q,bool diagonal) {
    const Index n=a.rows();
    const double rho=a.diagonal().cwiseAbs().maxCoeff();
    if(!(rho<1.0))throw std::runtime_error("Strict Schur stability not established");
    Matrix x=Matrix::Zero(n,n);
    if(q.isZero(0.0))return {std::move(x),rho,0.0};
    for(Index j=n;j-->0;)for(Index i=j+1;i-->0;) {
        const double denominator=std::fma(-a(i,i),a(j,j),1.0);
        if(!(denominator>0.0))throw std::runtime_error("Stein component separation is unresolved");
        if(diagonal) {
            // No physical intermediate product: the FMA retains the
            // nonzero denominator even near either end of the unit disk.
            const double entry=q(i,j)/denominator;
            if(!std::isfinite(entry))throw std::overflow_error("Diagonal Stein solution exceeded numerical range");
            x(i,j)=x(j,i)=entry;
        } else {
            SteinSum rhs;stein_rhs(rhs,a,q,x,i,j,false);
            const double entry=restore(quotient(stein_scaled(rhs),binary_value(denominator)));
            if(!std::isfinite(entry))throw std::overflow_error("Triangular Stein solution exceeded numerical range");
            x(i,j)=x(j,i)=entry;
        }
    }
    // Independently form the equation defect from the represented original
    // coefficients (not the rounded FMA denominator or solved RHS).
    double residual=0.0;
    for(Index j=0;j<n;++j)for(Index i=0;i<=j;++i) {
        SteinSum action,rhs,defect;
        stein_single(action,x(i,j));stein_triple(action,a(i,i),a(j,j),x(i,j),-1.0);
        stein_rhs(rhs,a,q,x,i,j,diagonal);
        stein_single(defect,x(i,j));stein_triple(defect,a(i,i),a(j,j),x(i,j),-1.0);
        stein_rhs(defect,a,q,x,i,j,diagonal,-1.0);
        residual=std::max(residual,stein_component_residual(action,rhs,defect));
    }
    if(!(residual<=256.0*epsilon))throw std::runtime_error("Stein component residual could not be resolved");
    return {std::move(x),rho,residual};
}

// Independently recompute the original-coordinate Stein residual in aligned
// binary exponent units; no physical overflowing AXA^T intermediate is
// needed. This is a normwise backward-error measure, not forward accuracy.
double stein_residual(const Matrix& a,const Matrix& x,const Matrix& q) {
    const auto as=normalize(a),xs=normalize(x),qs=normalize(q);
    if(xs.value.isZero(0.0)&&qs.value.isZero(0.0))return 0.0;
    const bool zero_a=as.value.isZero(0.0),zero_x=xs.value.isZero(0.0),zero_q=qs.value.isZero(0.0);
    const int aex=2*as.exponent+xs.exponent;
    int exponent=std::numeric_limits<int>::min();
    if(!zero_a&&!zero_x)exponent=std::max(exponent,aex);
    if(!zero_x)exponent=std::max(exponent,xs.exponent);
    if(!zero_q)exponent=std::max(exponent,qs.exponent);
    Matrix defect=Matrix::Zero(a.rows(),a.cols());
    if(!zero_x)defect=xs.value.unaryExpr([&](double v){return std::scalbn(v,xs.exponent-exponent);});
    if(!zero_a&&!zero_x) {
        const Matrix propagated=as.value*xs.value*as.value.transpose();
        require_finite(propagated);
        defect-=propagated.unaryExpr([&](double v){return std::scalbn(v,aex-exponent);});
    }
    if(!zero_q)defect-=qs.value.unaryExpr([&](double v){return std::scalbn(v,qs.exponent-exponent);});
    require_finite(defect);
    const double xnorm=xs.value.stableNorm(),anorm=as.value.stableNorm(),qnorm=qs.value.stableNorm();
    double scale=0.0;
    if(!zero_a&&!zero_x)scale+=std::scalbn(anorm*anorm*xnorm,aex-exponent);
    if(!zero_x)scale+=std::scalbn(xnorm,xs.exponent-exponent);
    if(!zero_q)scale+=std::scalbn(qnorm,qs.exponent-exponent);
    if(!(scale>0.0)||!std::isfinite(scale))throw std::runtime_error("Stein residual scale could not be resolved");
    return defect.stableNorm()/scale;
}

Complex stein_denominator(Complex x,Complex y) {
    const Complex ordinary=Complex(1.,0.)-x*std::conj(y);
    if(std::abs(ordinary)>0x1p-10)return ordinary;
    // Small denominators need the actual represented Schur-factor products
    // before cancellation; no claim about exact eigenvalues of original A.
    SteinSum real,imag;stein_single(real,1.0);
    real.add(SteinSum::split(x.real()),SteinSum::split(y.real()),-1.0,false);
    real.add(SteinSum::split(x.imag()),SteinSum::split(y.imag()),-1.0,false);
    imag.add(SteinSum::split(x.imag()),SteinSum::split(y.real()),-1.0,false);
    imag.add(SteinSum::split(x.real()),SteinSum::split(y.imag()),1.0,false);
    return {real.finish(),imag.finish()};
}

DiscreteLyapunovResult stein_schur(const Matrix& a,const Matrix& q) {
    const Index n=a.rows();
    const double tolerance=256.0*epsilon*static_cast<double>(n);
    ComplexMatrix t,u;
    double rho=0.0;
    if(a.isUpperTriangular(0.0)) {
        rho=a.diagonal().cwiseAbs().maxCoeff();
        if(!(rho<1.0))throw std::runtime_error("Strict Schur stability not established");
        t=a.cast<Complex>();u=ComplexMatrix::Identity(n,n);
    } else {
        if(n==2&&!stein_two_state_schur(a))
            throw std::runtime_error("Non-Schur represented two-state dynamics");
        const auto as=normalize(a);
        const Eigen::ComplexSchur<Matrix> factor(as.value);
        if(factor.info()!=Eigen::Success||!factor.matrixT().allFinite()||!factor.matrixU().allFinite())
            throw std::runtime_error("Stein Schur decomposition failed");
        const ComplexMatrix scaled_t=factor.matrixT();u=factor.matrixU();
        const double norm=as.value.stableNorm();
        const double defect=(as.value.cast<Complex>()*u-u*scaled_t).stableNorm();
        const double orthogonality=(u.adjoint()*u-ComplexMatrix::Identity(n,n)).stableNorm();
        if(!(defect<=tolerance*norm&&orthogonality<=tolerance))
            throw std::runtime_error("Stein Schur decomposition lost accuracy");
        const double radius=scaled_t.diagonal().cwiseAbs().maxCoeff();
        // Numerical separation, including a backward-error screen in the
        // same binary units. Not an eigenvalue perturbation certificate for
        // arbitrary nonnormal matrices.
        const double uncertainty=defect+8.0*epsilon*static_cast<double>(n)*norm;
        const double unit=std::scalbn(1.0,-as.exponent);
        rho=std::scalbn(radius,as.exponent);
        if(!(radius<unit-uncertainty&&rho<1.0&&std::isfinite(rho)))
            throw std::runtime_error("Strict Schur stability not established");
        t=scale_complex(scaled_t,as.exponent);
    }
    if(q.isZero(0.0))return {Matrix::Zero(n,n),rho,0.0};
    const auto qs=normalize(q);
    const ComplexMatrix w=u.adjoint()*qs.value.cast<Complex>()*u;
    if(!w.allFinite())throw std::overflow_error("Stein Schur forcing is not representable");
    ComplexMatrix y=ComplexMatrix::Zero(n,n);
    // Column j: (I-conj(Tjj)*T) Y(:,j) = W(:,j) + T * sum_{l>j} Y(:,l)*conj(Tjl).
    // The triangular column equations thus cost O(n^3) rather than a
    // Kronecker factorization, even for an indefinite symmetric forcing.
    for(Index j=n;j-->0;) {
        Eigen::VectorXcd suffix=Eigen::VectorXcd::Zero(n);
        for(Index l=j+1;l<n;++l)suffix+=std::conj(t(j,l))*y.col(l);
        const Eigen::VectorXcd rhs=w.col(j)+t*suffix;
        if(!rhs.allFinite())throw std::overflow_error("Stein triangular forcing exceeded numerical range");
        for(Index i=n;i-->0;) {
            Complex sum=0.0;
            for(Index k=i+1;k<n;++k)sum+=t(i,k)*y(k,j);
            const Complex numerator=rhs(i)+std::conj(t(j,j))*sum;
            y(i,j)=scaled_division(numerator,stein_denominator(t(i,i),t(j,j)));
        }
    }
    const double largest=std::max(y.real().cwiseAbs().maxCoeff(),y.imag().cwiseAbs().maxCoeff());
    int exponent=0;std::frexp(largest,&exponent);
    if(exponent!=0)y=scale_complex(y,-exponent);
    const ComplexMatrix transformed=u*y*u.adjoint();
    if(!transformed.allFinite())throw std::overflow_error("Stein inverse Schur transform exceeded numerical range");
    if(!(transformed.imag().stableNorm()<=tolerance*transformed.real().stableNorm()))
        throw std::runtime_error("Stein solution lost real symmetry");
    Matrix x(n,n);
    for(Index j=0;j<n;++j)for(Index i=0;i<=j;++i) {
        const double p=transformed(i,j).real(),r=transformed(j,i).real();
        x(i,j)=x(j,i)=std::scalbn(p==r?p:0.5*p+0.5*r,qs.exponent+exponent);
    }
    require_finite(x);
    const double residual=stein_residual(a,x,q);
    if(!(residual<=tolerance))throw std::runtime_error("Stein residual could not be resolved");
    return {std::move(x),rho,residual};
}

DiscreteLyapunovResult solve_stein(const Matrix& a,const Matrix& q) {
    if(a.isDiagonal(0.0))return stein_small_triangular(a,q,true);
    const auto blocks=components(a,q);
    const bool upper=a.isUpperTriangular(0.0),lower=a.isLowerTriangular(0.0);
    if(blocks.empty()) {
        if(upper||lower) {
            const auto upper_a=lower?a.reverse().eval():a;
            const auto upper_q=lower?q.reverse().eval():q;
            auto result=a.rows()<=4?stein_small_triangular(upper_a,upper_q,false):stein_schur(upper_a,upper_q);
            if(lower)result.solution=result.solution.reverse().eval();
            return result;
        }
        return stein_schur(a,q);
    }
    DiscreteLyapunovResult result{Matrix::Zero(a.rows(),a.cols()),0.0,0.0};
    for(auto indices:blocks) {
        if(upper||lower)std::sort(indices.begin(),indices.end());
        const Index size=static_cast<Index>(indices.size());
        Matrix ab(size,size),qb(size,size);
        for(Index j=0;j<size;++j)for(Index i=0;i<size;++i){ab(i,j)=a(indices[i],indices[j]);qb(i,j)=q(indices[i],indices[j]);}
        const auto block=solve_stein(ab,qb);
        for(Index j=0;j<size;++j)for(Index i=0;i<size;++i)result.solution(indices[i],indices[j])=block.solution(i,j);
        result.spectral_radius=std::max(result.spectral_radius,block.spectral_radius);
        result.relative_residual=std::max(result.relative_residual,block.relative_residual);
    }
    return result;
}

} // namespace

ContinuousLyapunovResult solve_continuous_lyapunov(const Matrix& dynamics,
                                                    const Matrix& forcing) {
    return solve(dynamics, symmetric_forcing(dynamics, forcing));
}

DiscreteLyapunovResult solve_discrete_lyapunov(const Matrix& dynamics,const Matrix& forcing) {
    return solve_stein(dynamics,symmetric_forcing(dynamics,forcing));
}

} // namespace control_library

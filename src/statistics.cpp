#include <control_library/statistics.hpp>

#include "quadratic_cost_accumulator.hpp"
#include "covariance_boundary.hpp"

#include <Eigen/Cholesky>
#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {

// Stable gamma deviance x/a - 1 - log(x/a). Form the relative
// displacement from x-a rather than subtracting one from a rounded ratio.
// Near the transition use the Taylor expansion to avoid cancellation.
double gamma_deviance(double a, double x, double mu) {
    if (std::abs(mu) < 0.05) {
        double delta = 0.0, power = mu * mu;
        for (int order = 2; order <= 14; ++order) {
            delta += (order % 2 == 0 ? 1.0 : -1.0) * power / static_cast<double>(order);
            power *= mu;
        }
        return delta;
    }
    // x/a may underflow or mu may round to -1 when x is negligible;
    // separate logarithms retain this far-left exponent without log1p(-1).
    return mu - (mu > -0.5 ? std::log1p(mu) : std::log(x) - std::log(a));
}

double gamma_log_factor(double a, double x) {
    if (a < 32.0)
        return -x + a * std::log(x) - std::lgamma(a);
    // Stirling's expansion of log Gamma(a), through 1/a^7. For a>=32
    // the omitted first term is at most 1/(1188*32^9) < 2.4e-17.
    // Cancel a*log(a)-a symbolically instead of subtracting large logs.
    const double inv = 1.0/a, inv2 = inv*inv;
    const double correction = inv * (1.0/12.0 + inv2 * (-1.0/360.0 +
                              inv2 * (1.0/1260.0 - inv2/1680.0)));
    const double mu = (x-a)/a;
    return -a * gamma_deviance(a,x,mu) + 0.5 * std::log(a / (2.0 * std::acos(-1.0))) - correction;
}

// Only the extreme, representability-limited tail needs these extra
// components. For an integer shape the analytic finite gamma polynomial
// permits a bounded twofold evaluation without repeated transcendental log
// rounding at adjacent subnormal probability midpoints.
struct TailPair { double hi; double lo; };
TailPair tail_two_sum(double a,double b) {
    const double hi=a+b;
    const double z=hi-a;
    return {hi,(a-(hi-z))+(b-z)};
}
TailPair tail_add(TailPair a,TailPair b) {
    const auto high=tail_two_sum(a.hi,b.hi),low=tail_two_sum(a.lo,b.lo);
    const auto middle=tail_two_sum(high.lo,low.hi);
    const auto combined=tail_two_sum(high.hi,middle.hi);
    return tail_two_sum(combined.hi,(combined.lo+middle.lo)+low.lo);
}
TailPair tail_multiply(TailPair a,TailPair b) {
    const double p=a.hi*b.hi;
    const double low=std::fma(a.hi,b.hi,-p)+a.hi*b.lo+a.lo*b.hi+a.lo*b.lo;
    return tail_two_sum(p,low);
}
TailPair tail_divide(TailPair a,double b) {
    const double quotient=a.hi/b;
    const double remainder=std::fma(-quotient,b,a.hi)+a.lo;
    return tail_two_sum(quotient,remainder/b);
}
TailPair tail_divide_pair(TailPair a,TailPair b) {
    const double q=a.hi/b.hi;
    const auto product=tail_multiply(b,{q,0.0});
    const auto remainder=tail_add(a,{-product.hi,-product.lo});
    return tail_two_sum(q,(remainder.hi+remainder.lo)/b.hi);
}
TailPair tail_scale(TailPair value,int exponent) {
    return {std::scalbn(value.hi,exponent),std::scalbn(value.lo,exponent)};
}
void normalize_tail(TailPair& value,int& exponent) {
    int shift=0;
    value.hi=std::frexp(value.hi,&shift);
    value.lo=std::scalbn(value.lo,-shift);
    exponent+=shift;
}

double rounded_scaled_tail(TailPair value,int exponent) {
    detail::QuadraticCostAccumulator sum;
    const auto one=detail::QuadraticCostAccumulator::split(1.0);
    for (double part:{value.hi,value.lo}) {
        if(part==0.0) continue;
        auto factor=detail::QuadraticCostAccumulator::split(part);
        factor.exponent+=exponent;
        sum.add(factor,one,1.0,false);
    }
    return std::clamp(sum.finish(),0.0,1.0);
}

// Multiply the normalized polynomial by exp(-x) without materializing
// the tiny exponential or rounding before the final binary exponent.
double finish_gamma_subnormal_tail(TailPair polynomial,int poly_exp,double x) {
    constexpr double log2e=1.4426950408889634074;
    constexpr TailPair ln2{0x1.62e42fefa39efp-1,0x1.abc9e3b39803fp-56};
    const int exp2=static_cast<int>(std::floor(-x*log2e));
    const auto multiple=tail_multiply(ln2,{static_cast<double>(exp2),0.0});
    const auto reduced=tail_add({-x,0.0},{-multiple.hi,-multiple.lo});
    // exp(reduced) with |reduced| bounded by roughly log(2), using 44
    // twofold series terms (ample margin beyond the twofold precision).
    TailPair exponential{1.0,0.0},power=exponential;
    for(int j=1;j<=44;++j) {
        power=tail_divide(tail_multiply(power,reduced),static_cast<double>(j));
        exponential=tail_add(exponential,power);
    }
    return rounded_scaled_tail(tail_multiply(polynomial,exponential),poly_exp+exp2);
}

void add_scaled_tail(TailPair term,int term_exp,TailPair& polynomial,int& poly_exp) {
    const int common=std::max(poly_exp,term_exp);
    polynomial=tail_add(tail_scale(polynomial,poly_exp-common),tail_scale(term,term_exp-common));
    poly_exp=common;normalize_tail(polynomial,poly_exp);
}

// Q(k,x)=exp(-x)*sum_{j=0}^{k-1} x^j/j! for positive integer k.
// This rare-path cap prevents large degrees of freedom from turning a
// continued-fraction evaluation into an unbounded polynomial traversal.
double integer_gamma_subnormal_tail(int k,double x) {
    int xe=0;
    const double xm=std::frexp(x,&xe);
    TailPair term{0.5,0.0},polynomial=term;
    int term_exp=1,poly_exp=1;
    for(int j=1;j<k;++j) {
        term=tail_divide(tail_multiply(term,{xm,0.0}),static_cast<double>(j));
        term_exp+=xe;normalize_tail(term,term_exp);
        add_scaled_tail(term,term_exp,polynomial,poly_exp);
    }
    return finish_gamma_subnormal_tail(polynomial,poly_exp,x);
}

// Half-integer Q starts from erfc(sqrt(x)), then adds k positive gamma
// recurrence terms for a=k+1/2. For x>=512, 32 alternating terms in
// exp(x)*erfc(sqrt(x)) give a first-omitted-term bound far below twofold
// precision (the integration-by-parts remainder has that sign and bound).
// This is only used in the rare extreme-right tail, never ordinary erfc.
double half_integer_gamma_subnormal_tail(int k,double x) {
    constexpr TailPair inverse_sqrt_pi{0x1.20dd750429b6dp-1,0x1.1ae3a914fed80p-57};
    const double root=std::sqrt(x);
    const auto sqrt_x=tail_two_sum(root,std::fma(-root,root,x)/(2.0*root));
    TailPair asymptotic{1.0,0.0},asym_term=asymptotic;
    for(int j=1;j<=32;++j) {
        asym_term=tail_divide(tail_multiply(asym_term,{-static_cast<double>(2*j-1),0.0}),2.0*x);
        asymptotic=tail_add(asymptotic,asym_term);
    }
    TailPair polynomial=tail_multiply(asymptotic,tail_divide_pair(inverse_sqrt_pi,sqrt_x));
    int poly_exp=0;normalize_tail(polynomial,poly_exp);
    if(k>0) {
        TailPair term=tail_scale(tail_multiply(sqrt_x,inverse_sqrt_pi),1);
        int term_exp=0;normalize_tail(term,term_exp);
        add_scaled_tail(term,term_exp,polynomial,poly_exp);
        int xe=0;
        const double xm=std::frexp(x,&xe);
        for(int j=1;j<k;++j) {
            term=tail_divide(tail_multiply(term,{xm,0.0}),static_cast<double>(j)+0.5);
            term_exp+=xe;normalize_tail(term,term_exp);
            add_scaled_tail(term,term_exp,polynomial,poly_exp);
        }
    }
    return finish_gamma_subnormal_tail(polynomial,poly_exp,x);
}

double gamma_q(double a, double x) {
    if (!(a > 0.0) || !std::isfinite(a) || x < 0.0 || !std::isfinite(x))
        throw std::invalid_argument("regularized gamma arguments are out of range");
    if (x == 0.0)
        return 1.0;
    if (a >= 1e7) {
        // Uniform large-shape expansion of Q(a,x), retaining the erfc term
        // and the leading correction c_0(eta)/sqrt(2*pi*a) (DLMF 8.12.3-9).
        const double mu = (x-a)/a;
        const double delta = gamma_deviance(a,x,mu);
        const double eta = mu == 0.0 ? 0.0 : std::copysign(std::sqrt(2.0 * delta), mu);
        double coefficient;
        if (std::abs(eta) < 0.1) {
            const double eta2 = eta * eta;
            coefficient = -1.0 / 3.0 + eta / 12.0 - 2.0 * eta2 / 135.0 + eta2 * eta / 864.0 +
                          eta2 * eta2 / 2835.0;
        } else {
            coefficient = 1.0 / mu - 1.0 / eta;
        }
        const double scaled_eta = eta * std::sqrt(a / 2.0);
        const double correction =
            std::exp(-scaled_eta * scaled_eta) * coefficient / std::sqrt(2.0 * std::acos(-1.0) * a);
        return std::clamp(0.5 * std::erfc(scaled_eta) + correction, 0.0, 1.0);
    }
    constexpr double eps = 2.0e-15;
    constexpr double tiny = std::numeric_limits<double>::min() / eps;
    const double log_factor=gamma_log_factor(a,x);
    const double factor = std::exp(log_factor);
    if (x < a + 1.0) {
        double ap = a, term = 1.0 / a, sum = term, compensation = 0.0;
        bool converged = false;
        // Near x=a the number of materially contributing series terms
        // grows as sqrt(a). A fixed 10000-term cap used to reject valid
        // multi-million-degree statistics. Stay bounded (<38100 terms in
        // this branch) while retaining the original convergence criterion.
        const int series_limit = std::max(10000, static_cast<int>(std::ceil(12.0*std::sqrt(a))) + 100);
        for (int i = 0; i < series_limit; ++i) {
            term *= x / ++ap;
            const double adjusted = term - compensation;
            const double next = sum + adjusted;
            compensation = (next - sum) - adjusted;
            sum = next;
            // Ratios of successive terms decrease. Once x/(ap+1)<1,
            // a geometric tail bounds all omitted terms. The former
            // single-term test understated the remainder near large a.
            const double next_denominator = ap + 1.0;
            const double gap = next_denominator - x;
            if (gap > 0.0 && term * (x / next_denominator) <=
                                 sum * eps * (gap / next_denominator)) {
                converged = true;
                break;
            }
        }
        if (!converged || !std::isfinite(sum))
            throw std::runtime_error("chi-square probability series did not converge");
        return std::clamp(1.0 - factor * sum, 0.0, 1.0);
    }
    double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    bool converged = false;
    for (int i = 1; i <= 10000; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < tiny)
            d = tiny;
        c = b + an / c;
        if (std::abs(c) < tiny)
            c = tiny;
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) <= eps) {
            converged = true;
            break;
        }
    }
    if (!converged || !std::isfinite(h))
        throw std::runtime_error("chi-square probability continued fraction did not converge");
    const double ordinary=factor*h;
    if (ordinary>=2.0*std::numeric_limits<double>::min() || !(h>0.0))
        return std::clamp(ordinary,0.0,1.0);
    // At the last representable probabilities, rounding exp(log_factor)
    // before multiplication by h can turn a finite probability into zero
    // or produce a spurious nonzero. Decide the range from a scaled product.
    if (log_factor+std::log(h)<-800.0) return 0.0;
    if (a<=512.0 && x>=512.0 && x<10000.0) {
        if (std::floor(a)==a) return integer_gamma_subnormal_tail(static_cast<int>(a),x);
        if (std::floor(2.0*a)==2.0*a) return half_integer_gamma_subnormal_tail(static_cast<int>(a),x);
    }
    constexpr double log2e=1.4426950408889634074;
    constexpr double ln2_high=0x1.62e42fefa39efp-1;
    constexpr double ln2_low=2.3190468138462995584e-17;
    const int exponent=static_cast<int>(std::floor(log_factor*log2e));
    const double remainder=std::fma(-static_cast<double>(exponent),ln2_high,log_factor)-
                           static_cast<double>(exponent)*ln2_low;
    detail::QuadraticCostAccumulator scaled;
    auto f=detail::QuadraticCostAccumulator::split(std::exp(remainder));
    f.exponent+=exponent;
    scaled.add(f,detail::QuadraticCostAccumulator::split(h),1.0,false);
    return std::clamp(scaled.finish(),0.0,1.0);
}

struct ScaledCovariance {
    Vector scale;
    Eigen::LLT<Matrix> llt;
};

// Cheap sufficient sign certificate for the exact represented small raw
// covariance. With nonzero entries in [2^-300,2^300], every nonzero two-
// or three-factor product is normal and no product or partial sum can
// overflow. Rounded products have at most two relative roundings, and
// adding five determinant terms needs at most four more. A nonzero sum
// of these rounded products is a multiple of at least 2^-952, hence also
// normal. With u=2^-53 and T the maximum absolute rounded term, the
// absolute determinant error is less than 64*u*T (two multiplies per
// term, four additions, each partial magnitude <= (5+O(u))*T).
// Use a deliberately larger 256*u*T = 128*epsilon*T margin. Only a
// certified positive sign bypasses the exact original-data accumulator;
// ambiguous, nonmoderate, singular or indefinite cases use that proof.
// This is a sign certificate, not an estimate of condition number.
bool certified_small_covariance_signs(const Matrix& covariance) {
    const auto moderate=[](double x) {
        const double a=std::abs(x);
        return a==0.0||(a>=0x1p-300&&a<=0x1p300);
    };
    const double a=covariance(0,0),b=covariance(1,0),d=covariance(1,1);
    if (!moderate(a)||!moderate(b)||!moderate(d)) return false;
    const double ad=a*d,bb=b*b;
    constexpr double margin=0x1p-45;
    if (!(ad-bb>margin*std::max(ad,bb))) return false;
    if (covariance.rows()==2) return true;
    const double c=covariance(2,0),e=covariance(2,1),f=covariance(2,2);
    if (!moderate(c)||!moderate(e)||!moderate(f)) return false;
    const double t0=ad*f,t1=2.0*(b*c*e),t2=a*e*e,t3=d*c*c,t4=f*b*b;
    const double magnitude=std::max({std::abs(t0),std::abs(t1),std::abs(t2),std::abs(t3),std::abs(t4)});
    const double determinant=(((t0+t1)-t2)-t3)-t4;
    return determinant>margin*magnitude;
}

// Fast exact structural check: positive diagonal-only inputs already meet
// the Sylvester criterion, and tolerated asymmetry is intentionally outside
// this original exactly symmetric covariance certificate.
bool coupled_exact_symmetric_small(const Matrix& covariance, Eigen::Index n) {
    if (n==2) return covariance(1,0)!=0.0&&covariance(1,0)==covariance(0,1);
    if (n!=3) return false;
    const double b=covariance(1,0),c=covariance(2,0),e=covariance(2,1);
    return (b!=0.0||c!=0.0||e!=0.0)&&b==covariance(0,1)&&
           c==covariance(0,2)&&e==covariance(1,2);
}

ScaledCovariance factor_covariance(const Matrix& covariance, Eigen::Index n) {
    if (n <= 0 || covariance.rows() != n || covariance.cols() != n || !covariance.allFinite())
        throw std::invalid_argument("Covariance must be finite and match residual dimension");
    Vector scale(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!(covariance(i, i) > 0.0))
            throw std::invalid_argument("Covariance must have a positive diagonal");
        scale(i) = std::sqrt(covariance(i, i));
    }
    Matrix correlation(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            // Divide by the smaller standard deviation first. For valid
            // covariance |Cij| <= si*sj, this intermediate is no larger
            // than the larger deviation. Reversing the order can underflow
            // a mixed-unit correlation before the small divisor restores it.
            const double small = std::min(scale(i), scale(j));
            const double large = std::max(scale(i), scale(j));
            const double scaled_once = covariance(i, j) / small;
            double cij = scaled_once / large;
            if (covariance(i, j) != 0.0 &&
                (std::abs(scaled_once) < std::numeric_limits<double>::min() ||
                 std::abs(cij) < std::numeric_limits<double>::min() || !std::isfinite(cij))) {
                // Avoid rounding a subnormal first quotient before a second
                // small divisor restores the correlation to normal range.
                int ec = 0, es = 0, el = 0;
                const double c = std::frexp(covariance(i, j), &ec);
                const double a = std::frexp(small, &es), b = std::frexp(large, &el);
                cij = std::scalbn((c / a) / b, ec - es - el);
            }
            if (!std::isfinite(cij) || std::abs(cij) > 1.0 + 1e-12)
                throw std::invalid_argument(
                    "Covariance scaling is not representable or violates covariance bounds");
            correlation(i, j) = cij;
        }
    }
    const double asymmetry = (correlation - correlation.transpose()).norm();
    if (asymmetry > 1e-12 * std::max(1.0, correlation.norm()))
        throw std::invalid_argument("Covariance must be symmetric");
    correlation = 0.5 * (correlation + correlation.transpose()).eval();
    Eigen::LLT<Matrix> llt(correlation);
    if (llt.info() != Eigen::Success)
        throw std::invalid_argument("Covariance must be positive definite");
    // The independently rounded normalized entries (including diagonal
    // entries) are not a strict SPD certificate of the original covariance.
    // Preserve the accepted LLT and every ordinary diagnostic computation,
    // but certify original represented positive minors for coupled small
    // exactly symmetric covariances. Positive bounded signs take the cheap
    // sufficient path; all other such inputs use the exact determinant sum.
    if (coupled_exact_symmetric_small(covariance,n) &&
        !certified_small_covariance_signs(covariance)) {
        Matrix no_rhs(n,0);
        try {
            detail::covariance_boundary::exact_small_covariance_whitening(covariance,no_rhs);
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("Covariance must have strictly positive exact principal minors");
        }
    }
    return {std::move(scale), std::move(llt)};
}

void validate_residual(const Vector& residual) {
    if (residual.size() == 0 || !residual.allFinite())
        throw std::invalid_argument("Residual must be finite and nonempty");
}

using WhitenRowSum = detail::QuadraticCostAccumulator;

bool odd_binary_significand(double value) {
    const double mag=std::abs(value);
    if (mag<std::numeric_limits<double>::min())
        return (static_cast<std::uint64_t>(mag/std::numeric_limits<double>::denorm_min()) & 1U)!=0;
    int exponent=0;
    const double fraction=std::frexp(mag,&exponent);
    return (static_cast<std::uint64_t>(std::scalbn(fraction,std::numeric_limits<double>::digits)) & 1U)!=0;
}

// Divide the exact signed row numerator by two positive binary factors.
// A scaled approximate quotient supplies a short search for the correct
// rounding bin; compare its exact midpoints by multiplying the divisors
// back into the original exact numerator. This avoids overflow in the
// divisor product and double rounding at subnormal or high-range ties.
double exact_whiten_quotient(const WhitenRowSum& numerator,double scale,double diagonal) {
    auto copy=numerator;
    const auto value=copy.finish_scaled();
    if (value.fraction==0.0) return 0.0;
    int es=0,ed=0;
    const double s=std::frexp(scale,&es),d=std::frexp(diagonal,&ed);
    double result=std::scalbn((value.fraction/s)/d,value.exponent-es-ed);
    constexpr double limit=std::numeric_limits<double>::max();
    const double infinity=std::numeric_limits<double>::infinity();
    if (!std::isfinite(result)) result=std::copysign(limit,value.fraction);
    const auto sf=WhitenRowSum::split(scale),df=WhitenRowSum::split(diagonal);
    for (int attempt=0;attempt<8;++attempt) {
        const double upper=std::nextafter(result,infinity),lower=std::nextafter(result,-infinity);
        const double upper_gap=std::isfinite(upper)?upper-result:result-lower;
        const double lower_gap=std::isfinite(lower)?result-lower:upper-result;
        const bool odd=odd_binary_significand(result);
        const auto compare=[&](double signed_gap) {
            auto difference=numerator;
            if(result!=0.0) difference.add(sf,df,-result,false);
            difference.add(sf,df,-signed_gap,true);
            return difference.finish_scaled().fraction;
        };
        const double above=compare(upper_gap);
        if (above>0.0 || (above==0.0 && odd)) {
            if (!std::isfinite(upper)) return upper; // exact high-end overflow midpoint
            result=upper;continue;
        }
        const double below=compare(-lower_gap);
        if (below<0.0 || (below==0.0 && odd)) {
            if (!std::isfinite(lower)) return lower;
            result=lower;continue;
        }
        return result;
    }
    throw std::overflow_error("Whitening quotient rounding did not converge");
}

Vector exact_whiten_rows(const Vector& rhs,const ScaledCovariance& factor,bool physical) {
    Vector result(rhs.size());
    const Matrix& lower=factor.llt.matrixLLT();
    const auto one=WhitenRowSum::split(1.0);
    for (Eigen::Index i=0;i<rhs.size();++i) {
        // If the original physical residual is available, solve D L z=r
        // without materializing r_i/D_i. Its standardized RHS can overflow
        // even though cancellation against earlier row terms leaves a finite
        // solution, or underflow before a small pivot amplifies it.
        const double scale=physical?factor.scale(i):1.0;
        const auto sf=WhitenRowSum::split(scale);
        WhitenRowSum sum;
        if(rhs(i)!=0.0) sum.add(WhitenRowSum::split(rhs(i)),one,1.0,false);
        for (Eigen::Index j=0;j<i;++j)
            if(lower(i,j)!=0.0 && result(j)!=0.0)
                sum.add(sf,WhitenRowSum::split(lower(i,j)),-result(j),false);
        result(i)=exact_whiten_quotient(sum,scale,lower(i,i));
        if(!std::isfinite(result(i)))
            throw std::overflow_error("Whitened residual is not representable");
    }
    return result;
}

Vector solve_scaled_whiten(const Vector& scaled, const ScaledCovariance& factor,
                           const Vector* physical=nullptr) {
    if (!scaled.allFinite()) {
        if (physical) return exact_whiten_rows(*physical,factor,true);
        throw std::overflow_error("Scaled residual is not representable");
    }
    Vector whitened = factor.llt.matrixL().solve(scaled);
    // Ordinary factor/solution magnitudes keep all products out of the
    // subnormal region. If a nonzero factor or component is very small,
    // if standardization lost support, or if a signed row intermediate
    // overflowed, repeat the rare solve with exact row reductions.
    constexpr double guard=0x1p-510;
    const auto repair=[&] {
        return physical?exact_whiten_rows(*physical,factor,true):exact_whiten_rows(scaled,factor,false);
    };
    for (Eigen::Index i=0;i<scaled.size();++i) {
        const double a=scaled(i),b=whitened(i);
        if (!std::isfinite(b) || (a!=0.0 && std::abs(a)<guard) ||
            (b!=0.0 && std::abs(b)<guard) || (physical && a==0.0 && (*physical)(i)!=0.0))
            return repair();
    }
    // Only the strict lower triangle multiplies earlier solution components;
    // neither the diagonal pivots nor Eigen's stored upper entries enter
    // those row products. Scan contiguous lower column tails instead of the
    // entire dense factor, skipping scalar solves altogether.
    const Matrix& lower=factor.llt.matrixLLT();
    for (Eigen::Index j=0;j+1<lower.cols();++j) {
        const auto entries=lower.col(j).tail(lower.rows()-j-1).array();
        if (((entries.abs()<guard)&&(entries!=0.0)).any()) return repair();
    }
    return whitened;
}

Vector scaled_whiten(const Vector& residual, const ScaledCovariance& factor) {
    const Vector scaled=residual.cwiseQuotient(factor.scale);
    return solve_scaled_whiten(scaled, factor, &residual);
}

Vector whiten_observation_difference(const Vector& observation, const Vector& mean,
                                     const ScaledCovariance& factor) {
    Vector scaled = observation - mean;
    if (scaled.allFinite()) {
        scaled.array() /= factor.scale.array();
    } else {
        // Finite opposite observations can have an overflowing unscaled
        // difference, despite a finite standardized residual. Halve the
        // opposite extremes before subtracting and restore the factor of two
        // only after dividing by the physical standard deviation.
        for (Eigen::Index i = 0; i < scaled.size(); ++i) {
            if (std::isfinite(scaled(i))) scaled(i) /= factor.scale(i);
            else scaled(i) = 2.0 * ((0.5 * observation(i) - 0.5 * mean(i)) / factor.scale(i));
        }
    }
    return solve_scaled_whiten(scaled, factor);
}

// Use the vectorized squared norm for ordinary residuals; reconstruct a
// signed binary sum of positive products at the exponent boundaries. For a
// Gaussian log density, apply one half *before* rounding so the entire NIS
// need not itself be representable. Several individually subnormal squares
// can also aggregate to a finite nonzero diagnostic.
double guarded_squared_norm(const Vector& value, bool half) {
    const double ordinary = value.squaredNorm();
    constexpr double root_guard = 0x1p-510; // conservatively covers half-subnormal squares
    if (std::isfinite(ordinary) && ordinary < 0.5 * std::numeric_limits<double>::max() &&
        !((value.array().abs() < root_guard) && (value.array() != 0.0)).any())
        return half ? 0.5 * ordinary : ordinary;
    detail::QuadraticCostAccumulator sum;
    for (Eigen::Index i = 0; i < value.size(); ++i) {
        if (value(i) != 0.0) {
            const auto term = detail::QuadraticCostAccumulator::split(value(i));
            sum.add(term, term, 1.0, half);
        }
    }
    return sum.finish();
}

// Signed exact binary64 sum in units of the least subnormal. This
// fallback serves reductions whose floating-point intermediate overflows
// or loses a small remainder. For a mean, divide the integer magnitude by
// the exact row count before rounding to preserve midpoint information.
class ExactBatchCovariance;
class ExactBinarySum {
    friend class ExactBatchCovariance; // reuse the unrounded signed column sums
    using Word = std::uint32_t;
    using Wide = std::uint64_t;
    static constexpr int word_bits = std::numeric_limits<Word>::digits;
    static constexpr int precision = std::numeric_limits<double>::digits;
    static constexpr int quantum = std::numeric_limits<double>::min_exponent - precision;
    static_assert(std::numeric_limits<double>::radix == 2 && precision == 53,
                  "Exact mean requires binary64 precision");
    // In bitwise division, 2 * remainder + bit must fit in Wide.
    static_assert(std::numeric_limits<Eigen::Index>::digits <= 63,
                  "Exact mean requires at most a signed 64-bit index");
    static constexpr int words = (std::numeric_limits<double>::max_exponent - quantum +
                                  std::numeric_limits<Eigen::Index>::digits + word_bits - 1) /
                                 word_bits;
    using Magnitude = std::array<Word, words>;

  public:
    void add(double value) {
        if (value == 0.0)
            return;
        int exponent = 0;
        const double fraction = std::frexp(std::abs(value), &exponent);
        Wide digits = static_cast<Wide>(std::scalbn(fraction, precision));
        int offset = exponent - precision - quantum;
        if (offset < 0) { // subnormals have exact trailing zero bits in frexp's mantissa
            digits >>= -offset;
            offset = 0;
        }
        auto& sum = std::signbit(value) ? negative_ : positive_;
        std::size_t index = static_cast<std::size_t>(offset / word_bits);
        const int shift = offset % word_bits;
        Wide carry = 0;
        for (int i = 0; i < 2; ++i) {
            const Wide total = (static_cast<Wide>(static_cast<Word>(digits)) << shift) +
                               sum[index] + carry;
            sum[index++] = static_cast<Word>(total);
            carry = total >> word_bits;
            digits >>= word_bits;
        }
        while (carry != 0) {
            const Wide total = static_cast<Wide>(sum[index]) + carry;
            sum[index++] = static_cast<Word>(total);
            carry = total >> word_bits;
        }
    }

    void add_multiple(double value, Eigen::Index count) {
        if (value == 0.0 || count == 0) return;
        if (count == 1) { add(value); return; }
        int exponent = 0;
        const double fraction = std::frexp(std::abs(value), &exponent);
        Wide digits = static_cast<Wide>(std::scalbn(fraction, precision));
        int offset = exponent - precision - quantum;
        if (offset < 0) { digits >>= -offset; offset = 0; }
        const Wide multiplier = static_cast<Wide>(count);
        const std::array<Word,2> a{static_cast<Word>(digits), static_cast<Word>(digits >> word_bits)};
        const std::array<Word,2> b{static_cast<Word>(multiplier), static_cast<Word>(multiplier >> word_bits)};
        std::array<Word,4> product{};
        for (std::size_t i = 0; i < a.size(); ++i) {
            Wide carry = 0;
            for (std::size_t j = 0; j < b.size(); ++j) {
                const Wide total = static_cast<Wide>(a[i]) * b[j] + product[i+j] + carry;
                product[i+j] = static_cast<Word>(total);
                carry = total >> word_bits;
            }
            product[i+b.size()] = static_cast<Word>(carry);
        }
        auto& sum = std::signbit(value) ? negative_ : positive_;
        std::size_t index = static_cast<std::size_t>(offset / word_bits);
        const int shift = offset % word_bits;
        Wide carry = 0;
        for (Word digit : product) {
            const Wide total = (static_cast<Wide>(digit) << shift) + sum[index] + carry;
            sum[index++] = static_cast<Word>(total);
            carry = total >> word_bits;
        }
        while (carry != 0) {
            const Wide total = static_cast<Wide>(sum[index]) + carry;
            sum[index++] = static_cast<Word>(total);
            carry = total >> word_bits;
        }
    }

    double finish_divided(Eigen::Index count, int restoration_shift = 0) {
        int top = words - 1;
        while (top >= 0 && positive_[top] == negative_[top])
            --top;
        if (top < 0)
            return 0.0;
        const bool negative = negative_[top] > positive_[top];
        Magnitude& magnitude = negative ? negative_ : positive_;
        const Magnitude& smaller = negative ? positive_ : negative_;
        Wide borrow = 0;
        for (int i = 0; i <= top; ++i) {
            const Wide minuend = magnitude[i];
            const Wide subtrahend = static_cast<Wide>(smaller[i]) + borrow;
            magnitude[i] = static_cast<Word>(minuend - subtrahend);
            borrow = minuend < subtrahend;
        }
        // Higher common words cancel exactly; remove them before quotient scans.
        for (int i = top + 1; i < words; ++i)
            magnitude[i] = 0;
        const int highest = highest_bit(magnitude);
        const Wide divisor = static_cast<Wide>(count);
        Wide remainder = 0;
        // Integer long division in place. The yet-unvisited input bits are
        // untouched; words are only replaced after their individual bit is read.
        for (int position = divisor == 1 ? -1 : highest; position >= 0; --position) {
            remainder = 2 * remainder + bit(magnitude, position);
            const int index = position / word_bits;
            const Word mask = Word{1} << (position % word_bits);
            if (remainder >= divisor) {
                remainder -= divisor;
                magnitude[index] |= mask;
            } else {
                magnitude[index] &= ~mask;
            }
        }
        const int quotient_high = highest_bit(magnitude);
        const int lowest = std::max(restoration_shift, quotient_high - precision + 1);
        Wide retained = 0;
        for (int position = quotient_high; position >= lowest; --position)
            retained = (retained << 1) | bit(magnitude, position);
        bool round_up = false;
        if (lowest == 0) {
            // Here the remainder determines rounding to whole subnormal units.
            const Wide opposite = divisor - remainder;
            round_up = remainder > opposite || (remainder == opposite && (retained & 1U));
        } else if (bit(magnitude, lowest - 1) != 0) {
            // Any discarded quotient bit or nonzero division remainder makes
            // the exactly half-way guard bit strictly greater than half-way.
            bool sticky = remainder != 0;
            for (int position = lowest - 2; position >= 0 && !sticky; --position)
                sticky = bit(magnitude, position) != 0;
            round_up = sticky || (retained & 1U);
        }
        if (round_up)
            ++retained;
        const double rounded = std::scalbn(static_cast<double>(retained), quantum + lowest - restoration_shift);
        return negative ? -rounded : rounded;
    }

  private:
    static Word bit(const Magnitude& value, int position) {
        return (value[position / word_bits] >> (position % word_bits)) & 1U;
    }
    static int highest_bit(const Magnitude& value) {
        int i = words - 1;
        while (i >= 0 && value[i] == 0)
            --i;
        return i < 0 ? -1 : i * word_bits + std::ilogb(static_cast<double>(value[i]));
    }
    Magnitude positive_{};
    Magnitude negative_{};
};

// Exact centered covariance numerator in squared least-subnormal units:
//     N * sum(x*y) - sum(x) * sum(y).
// Form both signed terms before division, preserving cross terms through
// cancellation without ever materializing a raw binary64 product/sum.
// Fixed storage covers two binary64 coordinates and three signed counts,
// including the N^2 scaling for centered autocorrelation numerators,
// with headroom for the final 53-bit ratio reduction.
class ExactBatchCovariance {
    using Word = ExactBinarySum::Word;
    using Wide = ExactBinarySum::Wide;
    static constexpr int word_bits = ExactBinarySum::word_bits;
    static constexpr int precision = ExactBinarySum::precision;
    static constexpr int quantum = 2 * ExactBinarySum::quantum;
    static constexpr std::size_t words = 2 * ExactBinarySum::words + 4;
    using Magnitude = std::array<Word, words>;

    template <std::size_t Size>
    struct SignedMagnitude {
        std::array<Word,Size> digits{};
        bool negative{};
    };
    struct Part {
        std::array<Word,2> digits{};
        int offset{};
        bool negative{};
    };

  public:
    void add_sample(double x, double y, Eigen::Index count) {
        if (x == 0.0 || y == 0.0) return;
        const Part a = split(x), b = split(y);
        const Wide n = static_cast<Wide>(count);
        const std::array<Word,2> multiplier{static_cast<Word>(n), static_cast<Word>(n >> word_bits)};
        add_shifted(multiply(multiply(a.digits,b.digits),multiplier),
                    a.offset+b.offset, a.negative != b.negative);
    }

    void add_lag_sample(double x,double y,Eigen::Index count) {
        if(x==0.0 || y==0.0) return;
        const Part a=split(x),b=split(y);
        const Wide n=static_cast<Wide>(count);
        const std::array<Word,2> q{static_cast<Word>(n),static_cast<Word>(n>>word_bits)};
        add_shifted(multiply(multiply(multiply(a.digits,b.digits),q),q),
                    a.offset+b.offset,a.negative!=b.negative);
    }

    void add_scaled_column_product(const ExactBinarySum& x,const ExactBinarySum& y,
                                   Eigen::Index count,bool subtract_term) {
        const auto a=subtract(x.positive_,x.negative_);
        const auto b=subtract(y.positive_,y.negative_);
        const Wide n=static_cast<Wide>(count);
        const std::array<Word,2> q{static_cast<Word>(n),static_cast<Word>(n>>word_bits)};
        add_shifted(multiply(multiply(a.digits,b.digits),q),0,
                    (a.negative!=b.negative)!=subtract_term);
    }

    void subtract_column_product(const ExactBinarySum& x, const ExactBinarySum& y) {
        const auto a = subtract(x.positive_,x.negative_);
        const auto b = subtract(y.positive_,y.negative_);
        add_shifted(multiply(a.digits,b.digits), 0, a.negative == b.negative);
    }

    double finish(Eigen::Index count) const {
        auto value = subtract(positive_,negative_);
        // Sequential integer divisions retain the quotient of N*(N-1)
        // exactly; the combined remainder is nonzero iff either remainder
        // is nonzero. We only need that sticky bit for binary64 rounding
        // because a product quantum is finer than the output quantum.
        const Wide r1 = divide(value.digits, static_cast<Wide>(count));
        const Wide r2 = divide(value.digits, static_cast<Wide>(count-1));
        const int highest = highest_bit(value.digits);
        const int lowest = std::max(ExactBinarySum::quantum - quantum, highest - precision + 1);
        Wide retained = 0;
        for (int position=highest; position>=lowest; --position)
            retained = (retained << 1) | bit(value.digits,position);
        if (lowest-1 <= highest && bit(value.digits,lowest-1)) {
            bool sticky = r1 != 0 || r2 != 0;
            for (int position=lowest-2; position>=0 && !sticky; --position)
                sticky = bit(value.digits,position) != 0;
            if (sticky || (retained & 1U)) ++retained;
        }
        const double rounded = std::scalbn(static_cast<double>(retained),quantum+lowest);
        return value.negative ? -rounded : rounded;
    }

    // Exact quotient of centered lag numerator and positive full scatter.
    // Both are in the same fixed binary product units. Select the output
    // spacing, divide integer magnitudes to at most 53 bits, then compare
    // twice the exact remainder for nearest/even rounding.
    double ratio(const ExactBatchCovariance& denominator) const {
        const auto num=subtract(positive_,negative_);
        const auto den=subtract(denominator.positive_,denominator.negative_);
        const int nh=highest_bit(num.digits),dh=highest_bit(den.digits);
        if(nh<0) return 0.0;
        if(dh<0 || den.negative || compare(num.digits,den.digits)>0)
            throw std::overflow_error("Exact autocorrelation violates centered-scatter bounds");
        int exponent=nh-dh;
        const auto signed_zero=[&]{return num.negative?-0.0:0.0;};
        if(exponent < ExactBinarySum::quantum-1) return signed_zero();
        if(compare(shift_left(num.digits,-exponent),den.digits)<0) --exponent;
        if(exponent < ExactBinarySum::quantum-1) return signed_zero();
        const int quantum_ratio=std::max(ExactBinarySum::quantum,exponent-precision+1);
        Magnitude remainder=shift_left(num.digits,-quantum_ratio);
        Wide digits=0;
        const int top=highest_bit(remainder)-dh;
        for(int position=top;position>=0;--position) {
            const Magnitude divisor=shift_left(den.digits,position);
            if(compare(remainder,divisor)>=0) {
                subtract_in_place(remainder,divisor);
                digits|=Wide{1}<<position;
            }
        }
        const int midpoint=compare(shift_left(remainder,1),den.digits);
        if(midpoint>0 || (midpoint==0 && (digits&1U))) ++digits;
        const double rounded=std::scalbn(static_cast<double>(digits),quantum_ratio);
        return num.negative?-rounded:rounded;
    }

  private:
    static int compare(const Magnitude& a,const Magnitude& b) {
        for(std::size_t i=words;i>0;--i) {
            if(a[i-1]<b[i-1]) return -1;
            if(a[i-1]>b[i-1]) return 1;
        }
        return 0;
    }
    static Magnitude shift_left(const Magnitude& value,int shift) {
        Magnitude result{};
        const auto whole=static_cast<std::size_t>(shift/word_bits);
        const int bits=shift%word_bits;
        for(std::size_t i=0;i<words;++i) {
            if(value[i]==0) continue;
            const Wide part=static_cast<Wide>(value[i])<<bits;
            if(i+whole>=words) throw std::overflow_error("Autocorrelation integer range");
            result[i+whole]|=static_cast<Word>(part);
            if((part>>word_bits)!=0) {
                if(i+whole+1>=words) throw std::overflow_error("Autocorrelation integer range");
                result[i+whole+1]|=static_cast<Word>(part>>word_bits);
            }
        }
        return result;
    }
    static void subtract_in_place(Magnitude& a,const Magnitude& b) {
        Wide borrow=0;
        for(std::size_t i=0;i<words;++i) {
            const Wide minuend=a[i],subtrahend=static_cast<Wide>(b[i])+borrow;
            a[i]=static_cast<Word>(minuend-subtrahend);
            borrow=minuend<subtrahend;
        }
    }

    static Part split(double value) {
        int exponent=0;
        const double fraction=std::frexp(std::abs(value),&exponent);
        Wide digits=static_cast<Wide>(std::scalbn(fraction,precision));
        int offset=exponent-precision-ExactBinarySum::quantum;
        if (offset<0) { digits >>= -offset; offset=0; }
        return {{static_cast<Word>(digits),static_cast<Word>(digits >> word_bits)},
                offset,std::signbit(value)};
    }

    template <std::size_t A, std::size_t B>
    static std::array<Word,A+B> multiply(const std::array<Word,A>& a,
                                         const std::array<Word,B>& b) {
        std::array<Word,A+B> product{};
        for (std::size_t i=0;i<A;++i) {
            if (a[i]==0) continue;
            Wide carry=0;
            for (std::size_t j=0;j<B;++j) {
                const Wide total=static_cast<Wide>(a[i])*b[j]+product[i+j]+carry;
                product[i+j]=static_cast<Word>(total);
                carry=total >> word_bits;
            }
            product[i+B]=static_cast<Word>(carry);
        }
        return product;
    }

    template <std::size_t Size>
    void add_shifted(const std::array<Word,Size>& digits,int offset,bool negative) {
        auto& sum=negative ? negative_ : positive_;
        std::size_t index=static_cast<std::size_t>(offset/word_bits);
        const int shift=offset%word_bits;
        Wide carry=0;
        for (Word digit:digits) {
            const Wide total=(static_cast<Wide>(digit)<<shift)+sum[index]+carry;
            sum[index++]=static_cast<Word>(total);
            carry=total >> word_bits;
        }
        while (carry!=0) {
            const Wide total=static_cast<Wide>(sum[index])+carry;
            sum[index++]=static_cast<Word>(total);
            carry=total >> word_bits;
        }
    }

    template <std::size_t Size>
    static SignedMagnitude<Size> subtract(const std::array<Word,Size>& positive,
                                          const std::array<Word,Size>& negative) {
        std::size_t top=Size;
        while(top>0 && positive[top-1]==negative[top-1]) --top;
        SignedMagnitude<Size> result;
        if(top==0) return result;
        result.negative=negative[top-1]>positive[top-1];
        const auto& larger=result.negative?negative:positive;
        const auto& smaller=result.negative?positive:negative;
        Wide borrow=0;
        for(std::size_t i=0;i<top;++i) {
            const Wide subtrahend=static_cast<Wide>(smaller[i])+borrow;
            result.digits[i]=static_cast<Word>(static_cast<Wide>(larger[i])-subtrahend);
            borrow=static_cast<Wide>(larger[i])<subtrahend;
        }
        return result;
    }

    static int highest_bit(const Magnitude& value) {
        int i=static_cast<int>(words)-1;
        while(i>=0 && value[static_cast<std::size_t>(i)]==0) --i;
        return i<0 ? -1 : i*word_bits+std::ilogb(static_cast<double>(value[static_cast<std::size_t>(i)]));
    }
    static Word bit(const Magnitude& value,int position) {
        return (value[static_cast<std::size_t>(position/word_bits)]>>(position%word_bits))&1U;
    }
    static Wide divide(Magnitude& value,Wide divisor) {
        if(divisor==1) return 0;
        Wide remainder=0;
        for(int position=highest_bit(value);position>=0;--position) {
            remainder=2*remainder+bit(value,position);
            auto& word=value[static_cast<std::size_t>(position/word_bits)];
            const Word mask=Word{1}<<(position%word_bits);
            if(remainder>=divisor) { remainder-=divisor;word|=mask; }
            else word&=~mask;
        }
        return remainder;
    }
    Magnitude positive_{};
    Magnitude negative_{};
};

double exact_batch_covariance(const Matrix& samples,Eigen::Index i,Eigen::Index j) {
    ExactBinarySum sx,sy;
    ExactBatchCovariance covariance;
    const Eigen::Index n=samples.rows();
    for(Eigen::Index row=0;row<n;++row) {
        const double a=samples(row,i),b=samples(row,j);
        sx.add(a);sy.add(b);covariance.add_sample(a,b,n);
    }
    covariance.subtract_column_product(sx,sy);
    return covariance.finish(n);
}

// Raw exact centered lag products use the full-record mean, not the two
// truncated lag means. Scaling by N^2 eliminates all fractional centers:
// lag = N^2*sum(x_i*x_{i+k}) - N*S*(Sleft+Sright) + (N-k)*S^2.
// denominator = N^2*sum(x_i^2) - N*S^2.
class ExactResidualAutocorrelation {
  public:
    explicit ExactResidualAutocorrelation(const Vector& residual) : size_(residual.size()) {
        for(Eigen::Index i=0;i<size_;++i) {
            full_sum_.add(residual(i));
            denominator_.add_lag_sample(residual(i),residual(i),size_);
        }
        denominator_.add_scaled_column_product(full_sum_,full_sum_,size_,true);
    }
    double lag(const Vector& residual,Eigen::Index k) const {
        const Eigen::Index length=size_-k;
        ExactBinarySum left,right;
        ExactBatchCovariance numerator;
        for(Eigen::Index i=0;i<length;++i) {
            const double a=residual(i),b=residual(i+k);
            left.add(a);right.add(b);numerator.add_lag_sample(a,b,size_);
        }
        numerator.add_scaled_column_product(full_sum_,left,size_,true);
        numerator.add_scaled_column_product(full_sum_,right,size_,true);
        numerator.add_scaled_column_product(full_sum_,full_sum_,length,false);
        return numerator.ratio(denominator_);
    }
  private:
    Eigen::Index size_;
    ExactBinarySum full_sum_;
    ExactBatchCovariance denominator_;
};

template <class Column>
double exact_column_mean(const Column& column) {
    ExactBinarySum exact;
    for (Eigen::Index i = 0; i < column.size(); ++i)
        exact.add(column(i));
    return exact.finish_divided(column.size());
}

// Compensated twofold mean: hi is the public rounded mean and lo retains
// the lost fraction of a floating-point spacing. The correction matters when
// subsequent observations are close to a large common offset. A twofold
// increment also preserves small means when large signed updates cancel.
struct MeanPair {
    double hi;
    double lo;
};

inline MeanPair two_sum(double a, double b) {
    const double hi = a + b;
    if (!std::isfinite(hi))
        return {hi, 0.0};
    const double z = hi - a;
    return {hi, (a - (hi - z)) + (b - z)};
}

MeanPair add_mean_pair(MeanPair a, MeanPair b) {
    const auto high = two_sum(a.hi, b.hi);
    if (!std::isfinite(high.hi))
        return high;
    const auto low = two_sum(a.lo, b.lo);
    const auto middle = two_sum(high.lo, low.hi);
    const auto combined = two_sum(high.hi, middle.hi);
    return two_sum(combined.hi, (combined.lo + middle.lo) + low.lo);
}

MeanPair subtract_mean_pair(MeanPair a, MeanPair b) {
    return add_mean_pair(a, {-b.hi, -b.lo});
}

inline bool finite_mean_pair(MeanPair a) {
    return std::isfinite(a.hi) && std::isfinite(a.lo);
}

// Retain the residual of the observation SUM, R = sum - n*public_mean,
// rather than repeatedly rounding a residual of the divided mean. This
// avoids spurious nonzero means after exact large signed cancellation.
// For tiny public means, preserve fractional subnormal mean spacing by
// encoding the sum residual in scaled units: R = 2^512*(sum-n*public_mean).
// When inputs are subnormal, |R| <= n/2 scaled subnormal quanta, so the
// residual remains exact for all counts up to binary64's integer precision.
// Keeping the sum residual avoids approximating an exact half-quantum tie
// by a sequence of rounded nonterminating mean increments.
constexpr double running_tiny_limit = 0x1p-900;
constexpr int running_tiny_shift = 512;

inline bool tiny_mean_storage(double mean) {
    return std::abs(mean) <= running_tiny_limit;
}

inline double physical_sum_residual(double mean, double stored) {
    return stored != 0.0 && tiny_mean_storage(mean)
        ? std::scalbn(stored, -running_tiny_shift) : stored;
}

MeanPair running_mean_pair(double mean, double stored_low, Eigen::Index count,
                           double inverse_count, bool scaled) {
    if (scaled)
        return {std::scalbn(mean, running_tiny_shift), stored_low / static_cast<double>(count)};
    // Divide before restoring tiny residual units to preserve a low mean
    // whenever that physical value is itself representable.
    if (stored_low != 0.0 && tiny_mean_storage(mean))
        return {mean, std::scalbn(stored_low / static_cast<double>(count), -running_tiny_shift)};
    return {mean, stored_low * inverse_count};
}

void store_scaled_running_sum(ExactBinarySum numerator, Eigen::Index count,
                              double& mean, double& correction) {
    auto residual = numerator;
    // Divide the exact scaled integer sum and restore the original exponent
    // before final rounding; a separately rounded scaled mean would lose ties.
    mean = numerator.finish_divided(count, running_tiny_shift);
    residual.add_multiple(-std::scalbn(mean, running_tiny_shift), count);
    const double scaled_residual = residual.finish_divided(1);
    correction = tiny_mean_storage(mean) ? scaled_residual
        : std::scalbn(scaled_residual, -running_tiny_shift);
}

void store_physical_running_sum(ExactBinarySum numerator, Eigen::Index count,
                                double& mean, double& correction) {
    auto residual = numerator;
    mean = numerator.finish_divided(count);
    residual.add_multiple(-mean, count);
    const double value = residual.finish_divided(1);
    correction = tiny_mean_storage(mean) ? std::scalbn(value, running_tiny_shift) : value;
}

// The ordinary numerator is represented with an error-free multiplication
// and two component sums. If a third nonzero residual is lost, or if the
// raw numerator overflows even though the mean may be finite, use the
// existing exact signed binary accumulator instead of discarding it.
inline bool add_running_low(double first, double second, double& low) {
    low = first + second;
    if (!std::isfinite(low)) return false;
    const bool ordered = std::abs(first) >= std::abs(second);
    return low - (ordered ? first : second) == (ordered ? second : first);
}

bool add_running_sum_term(MeanPair& sum, double value) {
    if (value == 0.0) return true;
    const double high = sum.hi + value;
    if (!std::isfinite(high)) return false;
    // Ordered FastTwoSum recovers the first rounded sum's error. A third
    // low term is representable exactly iff the ordered sum recovers its
    // smaller operand; otherwise use the exact binary fallback.
    const double error = std::abs(sum.hi) >= std::abs(value)
        ? (sum.hi - high) + value : (value - high) + sum.hi;
    double low = 0.0;
    if (!add_running_low(sum.lo, error, low)) return false;
    sum = {high, low};
    return true;
}

inline bool exact_double_count(Eigen::Index count) {
    return static_cast<std::uint64_t>(count) <= (std::uint64_t{1} << 53);
}

bool start_running_sum(double mean, double residual, Eigen::Index count, MeanPair& sum) {
    if (!exact_double_count(count)) return false;
    const double n = static_cast<double>(count);
    const double high = mean * n;
    if (!std::isfinite(high)) return false;
    double low = 0.0;
    if (!add_running_low(std::fma(mean, n, -high), residual, low)) return false;
    sum = {high, low};
    return true;
}

bool finish_running_sum(MeanPair sum, Eigen::Index count, double inverse_count,
                        double& mean, double& residual) {
    if (!exact_double_count(count)) return false;
    // Usually the raw high component already dominates its low residual.
    // Normalize only after a large cancellation or loss of that ordering.
    if (std::abs(sum.lo) >= 0.5 * std::abs(sum.hi)) {
        sum = two_sum(sum.hi, sum.lo);
        if (!finite_mean_pair(sum)) return false;
    }
    if (sum.hi == 0.0 && sum.lo == 0.0) {
        mean = residual = 0.0;
        return true;
    }
    const double n = static_cast<double>(count);
    const double quotient = sum.hi * inverse_count;
    const double remainder = std::fma(-quotient, n, sum.hi) + sum.lo;
    const auto rounded = two_sum(quotient, remainder * inverse_count);
    if (!finite_mean_pair(rounded) || tiny_mean_storage(rounded.hi)) return false;
    mean = rounded.hi;
    // Reconstruct the numerator residual with FMA rather than multiplying a
    // rounded mean correction by N. This is the information needed for the
    // next observation or merge, not a repeatedly divided approximation.
    residual = std::fma(-mean, n, sum.hi) + sum.lo;
    return std::isfinite(residual);
}

void running_rank_update(Matrix& scatter, const Vector& delta,
                         const std::vector<std::uint8_t>& scaled, double weight) {
    if (scaled.empty()) {
        scatter.selfadjointView<Eigen::Lower>().rankUpdate(delta, weight);
        return;
    }
    // Keep the vectorized update of ordinary coordinates. A tiny coordinate
    // can have a nonrepresentable weighted difference but a perfectly
    // representable mixed-unit cross moment. Keep it scaled until the
    // product, and combine the current scatter before rounding.
    Vector ordinary_delta = delta;
    for (Eigen::Index i = 0; i < delta.size(); ++i)
        if (scaled[static_cast<std::size_t>(i)]) ordinary_delta(i) = 0.0;
    scatter.selfadjointView<Eigen::Lower>().rankUpdate(ordinary_delta, weight);
    const auto one = detail::QuadraticCostAccumulator::split(1.0);
    for (Eigen::Index i = 0; i < delta.size(); ++i) {
        for (Eigen::Index j = 0; j <= i; ++j) {
            const bool si = scaled[static_cast<std::size_t>(i)] != 0;
            const bool sj = scaled[static_cast<std::size_t>(j)] != 0;
            if ((!si && !sj) || delta(i) == 0.0 || delta(j) == 0.0 ||
                !std::isfinite(scatter(i, j))) continue;
            detail::QuadraticCostAccumulator sum;
            if (scatter(i, j) != 0.0)
                sum.add(detail::QuadraticCostAccumulator::split(scatter(i, j)), one, 1.0, false);
            auto a = detail::QuadraticCostAccumulator::split(delta(i));
            auto b = detail::QuadraticCostAccumulator::split(delta(j));
            if (si) a.exponent -= running_tiny_shift;
            if (sj) b.exponent -= running_tiny_shift;
            sum.add(a, b, weight, false);
            scatter(i, j) = sum.finish();
        }
    }
}

} // namespace

SampleStatistics sample_statistics(const Matrix& samples) {
    if (samples.rows() == 0 || samples.cols() == 0 || !samples.allFinite())
        throw std::invalid_argument("Samples must be finite and nonempty");
    Vector mean = sample_mean(samples);
    Matrix covariance = Matrix::Zero(samples.cols(), samples.cols());
    if (samples.rows() > 1) {
        std::vector<int> exponents(static_cast<std::size_t>(samples.cols()));
        Matrix centered(samples.rows(), samples.cols());
        for (Eigen::Index column = 0; column < samples.cols(); ++column) {
            const double peak = samples.col(column).cwiseAbs().maxCoeff();
            const int exponent = peak == 0.0 ? 0 : std::ilogb(peak);
            exponents[static_cast<std::size_t>(column)] = exponent;
            // On binary hardware a normal power-of-two multiplier is exact.
            // Hoist it out of the column instead of calling scalbn for every sample.
            const int shift = -exponent;
            if (std::numeric_limits<double>::radix == 2 &&
                shift >= std::numeric_limits<double>::min_exponent - 1 &&
                shift < std::numeric_limits<double>::max_exponent) {
                centered.col(column) = samples.col(column) * std::scalbn(1.0, shift);
            } else {
                // In extreme columns the factor alone may be subnormal or infinite
                // although the scaled readings are finite.
                for (Eigen::Index row = 0; row < samples.rows(); ++row)
                    centered(row, column) = std::scalbn(samples(row, column), shift);
            }
            const double origin = centered(0, column);
            centered.col(column).array() -= origin;
        }
        const Vector mean_offset = sample_mean(centered);
        centered.rowwise() -= mean_offset.transpose();
        Matrix scaled_covariance = Matrix::Zero(samples.cols(), samples.cols());
        scaled_covariance.noalias() = centered.transpose() * centered;
        scaled_covariance /= static_cast<double>(samples.rows() - 1);
        scaled_covariance = (0.5 * (scaled_covariance + scaled_covariance.transpose())).eval();
        if (!scaled_covariance.allFinite())
            throw std::overflow_error("Batch covariance is not representable");
        // A wide within-column exponent range can erase small contributors
        // during scaling or origin subtraction. When a cross product also
        // nearly cancels, restore it from the original observations rather
        // than rounding a tiny normalized answer. Cache the range check
        // only for columns that actually exhibit this cancellation.
        const Vector deviations=scaled_covariance.diagonal().cwiseSqrt();
        std::vector<std::int8_t> wide(static_cast<std::size_t>(samples.cols()),-1);
        const auto wide_column=[&](Eigen::Index j) {
            auto& flag=wide[static_cast<std::size_t>(j)];
            if(flag<0) {
                const double small=std::scalbn(1.0,exponents[static_cast<std::size_t>(j)]-40);
                const auto values=samples.col(j).array().abs();
                flag=((values>0.0)&&(values<small)).any()?1:0;
            }
            return flag!=0;
        };
        for (Eigen::Index column = 0; column < samples.cols(); ++column) {
            for (Eigen::Index row = column; row < samples.cols(); ++row) {
                const int exponent = exponents[static_cast<std::size_t>(row)] +
                                     exponents[static_cast<std::size_t>(column)];
                const double normalized=scaled_covariance(row,column);
                double value=std::scalbn(normalized,exponent);
                const bool cancels=row!=column && deviations(row)>0.0 && deviations(column)>0.0 &&
                    std::abs(normalized)<=0x1p-38*deviations(row)*deviations(column);
                if (!std::isfinite(value) || (cancels && (wide_column(row)||wide_column(column))))
                    value=exact_batch_covariance(samples,row,column);
                if (!std::isfinite(value))
                    throw std::overflow_error("Batch covariance is not representable");
                covariance(row,column)=covariance(column,row)=value;
            }
        }
    }
    return {samples.rows(), std::move(mean), std::move(covariance)};
}

Vector sample_mean(const Matrix& samples) {
    if (samples.rows() == 0 || samples.cols() == 0 || !samples.allFinite())
        throw std::invalid_argument("Samples must be finite and nonempty");
    if (samples.rows() == 1)
        return samples.row(0).transpose();
    Vector mean(samples.cols());
    const double n = static_cast<double>(samples.rows());
    for (Eigen::Index j = 0; j < samples.cols(); ++j) {
        const auto column = samples.col(j);
        const double peak = column.cwiseAbs().maxCoeff();
        if (peak > std::numeric_limits<double>::max() / (2.0 * n)) {
            // A global downscale can erase a subnormal signed tail even though
            // the exact average is nonzero. Accumulate and divide exactly here.
            mean(j) = exact_column_mean(column);
            continue;
        }
        double sum = 0.0, correction = 0.0, correction_peak = 0.0;
        for (Eigen::Index i = 0; i < samples.rows(); ++i) {
            const double term = column(i);
            const double next = sum + term;
            correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term
                                                        : (term - next) + sum;
            correction_peak = std::max(correction_peak, std::abs(correction));
            sum = next;
        }
        const double corrected = sum + correction;
        // First-level compensation can itself cancel after rounding away a
        // smaller term. Its largest partial sum bounds the scale of that
        // second-level error. Screen conservatively for amplified cancellation;
        // exact zeros with no compensation stay on the ordinary path.
        if (correction_peak != 0.0 &&
            std::abs(corrected) <= std::scalbn(correction_peak, -10) * n) {
            mean(j) = exact_column_mean(column);
        } else {
            mean(j) = std::clamp(corrected / n, -peak, peak);
        }
    }
    return mean;
}

Matrix sample_covariance(const Matrix& samples) {
    if (samples.rows() < 2)
        throw std::invalid_argument("At least two samples required for sample covariance");
    return sample_statistics(samples).covariance;
}

RunningStatistics::RunningStatistics(Eigen::Index dimension) {
    if (dimension < 1)
        throw std::invalid_argument("Dimension must be positive");
    mean_ = Vector::Zero(dimension);
    mean_correction_ = Vector::Zero(dimension);
    scatter_ = Matrix::Zero(dimension, dimension);
}

void RunningStatistics::prepare_workspace() {
    const Eigen::Index dimension = mean_.size();
    // Allocate on first nontrivial operation and reuse after committing by
    // swapping with prior state. Mutated scratch after a rejected operation
    // is overwritten completely before it can enter any public result.
    // Initialize newly allocated storage so even copying an accumulator
    // after a failed first operation cannot read indeterminate scratch data.
    if (delta_workspace_.size() != dimension) delta_workspace_ = Vector::Zero(dimension);
    if (mean_workspace_.size() != dimension) mean_workspace_ = Vector::Zero(dimension);
    if (correction_workspace_.size() != dimension) correction_workspace_ = Vector::Zero(dimension);
    if (scatter_workspace_.rows() != dimension || scatter_workspace_.cols() != dimension)
        scatter_workspace_ = Matrix::Zero(dimension, dimension);
}

void RunningStatistics::update(const Vector& observation) {
    if (observation.size() != mean_.size() || !observation.allFinite())
        throw std::invalid_argument("Invalid observation");
    if (count_ == std::numeric_limits<Eigen::Index>::max())
        throw std::overflow_error("Observation count overflow");
    if (count_ == 0) {
        mean_ = observation;
        count_ = 1;
        return;
    }
    const Eigen::Index next_count = count_ + 1;
    const double n = static_cast<double>(next_count);
    prepare_workspace();
    const double inverse_count = 1.0 / n;
    const double old_inverse_count = 1.0 / static_cast<double>(count_);
    std::vector<std::uint8_t> scaled_deltas;
    for (Eigen::Index i = 0; i < mean_.size(); ++i) {
        // Specialized twofold update for a single double observation. A
        // rounded subtraction is corrected before forming the new scatter.
        const bool scaled = tiny_mean_storage(mean_(i)) && tiny_mean_storage(observation(i)) &&
            (mean_(i) != 0.0 || mean_correction_(i) != 0.0 || observation(i) != 0.0);
        const MeanPair old_mean = running_mean_pair(mean_(i), mean_correction_(i), count_, old_inverse_count, scaled);
        const double observed = scaled ? std::scalbn(observation(i), running_tiny_shift) : observation(i);
        const auto difference = two_sum(observed, -old_mean.hi);
        if (!finite_mean_pair(difference))
            throw std::overflow_error("Statistics update is not representable");
        const double tail = difference.lo - old_mean.lo;
        const double delta = difference.hi + tail;
        if (!std::isfinite(delta))
            throw std::overflow_error("Statistics update is not representable");
        delta_workspace_(i) = delta;
        if (scaled) {
            ExactBinarySum sum;
            sum.add_multiple(old_mean.hi, count_);
            sum.add(mean_correction_(i));
            sum.add(observed);
            store_scaled_running_sum(sum, next_count, mean_workspace_(i), correction_workspace_(i));
            if (scaled_deltas.empty()) scaled_deltas.resize(static_cast<std::size_t>(mean_.size()), 0);
            scaled_deltas[static_cast<std::size_t>(i)] = 1;
        } else if (observation(i) == mean_(i) && mean_correction_(i) == 0.0) {
            // Constant streams must not require representing N times the
            // observation, which can overflow even with zero scatter.
            mean_workspace_(i) = mean_(i);
            correction_workspace_(i) = 0.0;
        } else {
            const double residual = physical_sum_residual(mean_(i), mean_correction_(i));
            MeanPair sum{};
            if (!start_running_sum(mean_(i), residual, count_, sum) ||
                !add_running_sum_term(sum, observation(i)) ||
                !finish_running_sum(sum, next_count, inverse_count, mean_workspace_(i), correction_workspace_(i))) {
                ExactBinarySum exact;
                exact.add_multiple(mean_(i), count_);
                exact.add(residual);
                exact.add(observation(i));
                store_physical_running_sum(exact, next_count, mean_workspace_(i), correction_workspace_(i));
            }
        }
        if (!std::isfinite(mean_workspace_(i)) || !std::isfinite(correction_workspace_(i)))
            throw std::overflow_error("Statistics update is not representable");
    }
    // Merge with one observation. Both the old mean's sub-ulp correction
    // and the rank-one formula matter; using a rounded mean loses variance
    // information even if the new mean no longer enters the scatter update.
    scatter_workspace_ = scatter_;
    running_rank_update(scatter_workspace_, delta_workspace_, scaled_deltas, static_cast<double>(count_) / n);
    if (!scatter_workspace_.allFinite())
        throw std::overflow_error("Statistics update is not representable");
    mean_.swap(mean_workspace_);
    mean_correction_.swap(correction_workspace_);
    scatter_.swap(scatter_workspace_);
    count_ = next_count;
}

void RunningStatistics::merge(const RunningStatistics& other) {
    if (other.mean_.size() != mean_.size())
        throw std::invalid_argument("Accumulator dimensions differ");
    if (other.count_ == 0)
        return;
    if (count_ == 0) {
        *this = other;
        return;
    }
    if (other.count_ > std::numeric_limits<Eigen::Index>::max() - count_)
        throw std::overflow_error("Merged observation count overflow");
    const double n = static_cast<double>(count_), m = static_cast<double>(other.count_);
    const double total = n + m;
    const double old_inverse_count = 1.0 / n, other_inverse_count = 1.0 / m;
    const double inverse_count = 1.0 / total;
    prepare_workspace();
    std::vector<std::uint8_t> scaled_deltas;
    for (Eigen::Index i = 0; i < mean_.size(); ++i) {
        const bool scaled = tiny_mean_storage(mean_(i)) && tiny_mean_storage(other.mean_(i)) &&
            (mean_(i) != 0.0 || mean_correction_(i) != 0.0 ||
             other.mean_(i) != 0.0 || other.mean_correction_(i) != 0.0);
        const MeanPair old_mean = running_mean_pair(mean_(i), mean_correction_(i), count_, old_inverse_count, scaled);
        const MeanPair other_mean = running_mean_pair(other.mean_(i), other.mean_correction_(i), other.count_, other_inverse_count, scaled);
        const auto difference = subtract_mean_pair(other_mean, old_mean);
        if (!finite_mean_pair(difference))
            throw std::overflow_error("Statistics merge is not representable");
        delta_workspace_(i) = difference.hi;
        const Eigen::Index next_count = count_ + other.count_;
        if (scaled) {
            ExactBinarySum sum;
            sum.add_multiple(old_mean.hi, count_);
            sum.add(mean_correction_(i));
            sum.add_multiple(other_mean.hi, other.count_);
            sum.add(other.mean_correction_(i));
            store_scaled_running_sum(sum, next_count, mean_workspace_(i), correction_workspace_(i));
            if (scaled_deltas.empty()) scaled_deltas.resize(static_cast<std::size_t>(mean_.size()), 0);
            scaled_deltas[static_cast<std::size_t>(i)] = 1;
        } else if (mean_(i) == other.mean_(i) && mean_correction_(i) == 0.0 && other.mean_correction_(i) == 0.0) {
            mean_workspace_(i) = mean_(i);
            correction_workspace_(i) = 0.0;
        } else {
            const double left_residual = physical_sum_residual(mean_(i), mean_correction_(i));
            const double right_residual = physical_sum_residual(other.mean_(i), other.mean_correction_(i));
            MeanPair left_sum{}, right_sum{};
            if (!start_running_sum(mean_(i), left_residual, count_, left_sum) ||
                !start_running_sum(other.mean_(i), right_residual, other.count_, right_sum) ||
                !add_running_sum_term(left_sum, right_sum.hi) ||
                !add_running_sum_term(left_sum, right_sum.lo) ||
                !finish_running_sum(left_sum, next_count, inverse_count, mean_workspace_(i), correction_workspace_(i))) {
                ExactBinarySum exact;
                exact.add_multiple(mean_(i), count_);
                exact.add(left_residual);
                exact.add_multiple(other.mean_(i), other.count_);
                exact.add(right_residual);
                store_physical_running_sum(exact, next_count, mean_workspace_(i), correction_workspace_(i));
            }
        }
        if (!std::isfinite(mean_workspace_(i)) || !std::isfinite(correction_workspace_(i)))
            throw std::overflow_error("Statistics merge is not representable");
    }
    scatter_workspace_ = scatter_ + other.scatter_;
    running_rank_update(scatter_workspace_, delta_workspace_, scaled_deltas, n * (m / total));
    if (!scatter_workspace_.allFinite())
        throw std::overflow_error("Statistics merge is not representable");
    mean_.swap(mean_workspace_);
    mean_correction_.swap(correction_workspace_);
    scatter_.swap(scatter_workspace_);
    count_ += other.count_;
}

Matrix RunningStatistics::population_covariance() const {
    if (count_ == 0)
        throw std::domain_error("No observations");
    return Matrix(scatter_.selfadjointView<Eigen::Lower>()) / static_cast<double>(count_);
}

Matrix RunningStatistics::sample_covariance() const {
    if (count_ < 2)
        throw std::domain_error("At least two observations required");
    return Matrix(scatter_.selfadjointView<Eigen::Lower>()) / static_cast<double>(count_ - 1);
}

Vector whiten_residual(const Vector& residual, const Matrix& covariance) {
    validate_residual(residual);
    auto factor = factor_covariance(covariance, residual.size());
    return scaled_whiten(residual, factor);
}

double gaussian_log_likelihood(const Vector& observation, const Vector& mean,
                               const Matrix& covariance) {
    if (observation.size() == 0 || observation.size() != mean.size() || !observation.allFinite() ||
        !mean.allFinite())
        throw std::invalid_argument("Invalid Gaussian observation or mean");
    auto factor = factor_covariance(covariance, observation.size());
    const Vector whitened = whiten_observation_difference(observation, mean, factor);
    const double logdet = 2.0 * factor.scale.array().log().sum() +
                          2.0 * factor.llt.matrixLLT().diagonal().array().log().sum();
    const double result =
        -0.5 * (static_cast<double>(observation.size()) * std::log(2.0 * std::acos(-1.0)) + logdet) -
        guarded_squared_norm(whitened, true);
    if (!std::isfinite(result))
        throw std::overflow_error("Gaussian log likelihood is not representable");
    return result;
}

Vector residual_autocorrelation(const Vector& residual, Eigen::Index max_lag) {
    validate_residual(residual);
    if (max_lag < 0 || max_lag >= residual.size())
        throw std::invalid_argument("max_lag must be in [0,N)");
    Vector rho = Vector::Zero(max_lag + 1);
    rho(0) = 1.0;
    const double peak = residual.cwiseAbs().maxCoeff();
    if (max_lag == 0 || peak == 0.0)
        return rho;
    // The ratio is scale invariant. Rescale by an exact power of two
    // before centering so neither summing nor squaring washes out the signal.
    const int exponent = std::clamp(std::ilogb(peak), -1022, 1022);
    Vector centered = residual * std::scalbn(1.0, -exponent);
    const double origin = centered(0);
    centered.array() -= origin;
    centered.array() -= centered.mean();
    const double denominator = centered.squaredNorm();
    if (denominator == 0.0)
        return rho;
    if (residual.size() >= 2048 && max_lag >= residual.size() / 4) {
        const Eigen::Index largest_index = std::numeric_limits<Eigen::Index>::max();
        if (max_lag > largest_index - residual.size())
            throw std::length_error("Residual is too long for zero-padded autocorrelation");
        // The circular term at lag k uses linear lag fft_length - k.
        // At fft_length >= N + max_lag that term lies outside the record.
        const Eigen::Index required_length = residual.size() + max_lag;
        Eigen::Index fft_length = 1;
        while (fft_length < required_length) {
            if (fft_length > largest_index / 2)
                throw std::length_error("Residual is too long for zero-padded autocorrelation");
            fft_length *= 2;
        }
        if (fft_length > std::numeric_limits<int>::max())
            throw std::length_error("Residual is too long for Eigen's FFT backend");
        Vector padded = Vector::Zero(fft_length);
        padded.head(centered.size()) = centered;
        Eigen::FFT<double> fft;
        fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
        Eigen::VectorXcd spectrum;
        fft.fwd(spectrum, padded);
        for (Eigen::Index bin = 0; bin < spectrum.size(); ++bin)
            spectrum(bin) = std::norm(spectrum(bin));
        fft.inv(padded, spectrum, fft_length);
        if (!padded.allFinite())
            throw std::overflow_error("Residual autocorrelation is not representable");
        rho.tail(max_lag) = padded.segment(1, max_lag) / denominator;
        if (!rho.allFinite())
            throw std::overflow_error("Residual autocorrelation is not representable");
        return rho;
    }
    // Keep the existing vectorized direct products, then recover a tiny
    // canceling lag only where the original record has a wide exponent span.
    // Build the exact full-record denominator once on the first such lag.
    // The FFT path above deliberately retains its ordinary error model.
    std::optional<ExactResidualAutocorrelation> exact;
    bool range_checked=false,wide=false;
    for (Eigen::Index lag = 1; lag <= max_lag; ++lag) {
        rho(lag) = centered.head(centered.size() - lag).dot(centered.tail(centered.size() - lag)) /
                   denominator;
        if (std::abs(rho(lag))<=0x1p-38) {
            if(!range_checked) {
                const double small=std::scalbn(peak,-40);
                wide=((residual.array().abs()<small)&&(residual.array()!=0.0)).any();
                range_checked=true;
            }
            if(wide) {
                if(!exact) exact.emplace(residual);
                rho(lag)=exact->lag(residual,lag);
            }
        }
    }
    if (!rho.allFinite())
        throw std::overflow_error("Residual autocorrelation is not representable");
    return rho;
}

double ljung_box_statistic(const Vector& residual, Eigen::Index max_lag) {
    const Vector rho = residual_autocorrelation(residual, max_lag);
    const double n = static_cast<double>(residual.size());
    double sum = 0.0;
    bool tiny=false;
    const double root_guard=2.0*std::sqrt(std::numeric_limits<double>::min()*n);
    for (Eigen::Index lag = 1; lag <= max_lag; ++lag) {
        const double value=rho(lag);
        tiny=tiny || (value!=0.0 && std::abs(value)<root_guard);
        sum += value * value / (n - static_cast<double>(lag));
    }
    double statistic = n * (n + 2.0) * sum;
    if (tiny) {
        // Combining the finite Ljung-Box weight before the squared product
        // is rounded rescues representable subnormal aggregate diagnostics.
        detail::QuadraticCostAccumulator exact;
        for (Eigen::Index lag=1;lag<=max_lag;++lag) {
            if(rho(lag)==0.0) continue;
            const auto term=detail::QuadraticCostAccumulator::split(rho(lag));
            exact.add(term,term,n*(n+2.0)/(n-static_cast<double>(lag)),false);
        }
        statistic=exact.finish();
    }
    if (!std::isfinite(statistic))
        throw std::overflow_error("Ljung-Box statistic is not representable");
    return statistic;
}

double ljung_box_p_value(const Vector& residual, Eigen::Index max_lag, Eigen::Index fit_dof) {
    if (fit_dof < 0 || max_lag <= fit_dof)
        throw std::invalid_argument("Need max_lag greater than nonnegative fit_dof");
    return chi_square_survival_probability(ljung_box_statistic(residual, max_lag),
                                           max_lag - fit_dof);
}

double normalized_innovation_squared(const Vector& residual, const Matrix& covariance) {
    const Vector whitened = whiten_residual(residual, covariance);
    const double statistic = guarded_squared_norm(whitened, false);
    if (!std::isfinite(statistic))
        throw std::overflow_error("Normalized innovation squared is not representable");
    return statistic;
}

double chi_square_survival_probability(double statistic, Eigen::Index degrees_of_freedom) {
    if (!(statistic >= 0.0) || !std::isfinite(statistic) || degrees_of_freedom <= 0)
        throw std::invalid_argument(
            "Chi-square statistic must be finite and nonnegative with positive degrees of freedom");
    return gamma_q(0.5 * static_cast<double>(degrees_of_freedom), 0.5 * statistic);
}

ChiSquareConsistency innovation_consistency(const Vector& residual, const Matrix& covariance,
                                            Eigen::Index degrees_of_freedom) {
    if (degrees_of_freedom == 0)
        degrees_of_freedom = residual.size();
    if (degrees_of_freedom <= 0)
        throw std::invalid_argument("Degrees of freedom must be positive");
    const double statistic = normalized_innovation_squared(residual, covariance);
    return {statistic, degrees_of_freedom,
            chi_square_survival_probability(statistic, degrees_of_freedom)};
}

ChiSquareConsistency
aggregate_independent_consistency(const std::vector<ChiSquareConsistency>& runs) {
    if (runs.empty())
        throw std::invalid_argument("At least one run diagnostic is required");
    double statistic = 0.0, correction = 0.0;
    bool require_exact = false;
    Eigen::Index dof = 0;
    for (const auto& run : runs) {
        if (!(run.statistic >= 0.0) || !std::isfinite(run.statistic) ||
            run.degrees_of_freedom <= 0 ||
            !(run.upper_tail_probability >= 0.0 && run.upper_tail_probability <= 1.0) ||
            !std::isfinite(run.upper_tail_probability))
            throw std::invalid_argument("Run diagnostics must have finite nonnegative statistics "
                                        "and positive degrees of freedom");
        if (run.degrees_of_freedom > std::numeric_limits<Eigen::Index>::max() - dof)
            throw std::overflow_error("Aggregated degrees of freedom overflow");
        if (!require_exact) {
            // Compensated positive sum. FastTwoSum's error is exact for
            // these nonnegative operands in decreasing-magnitude order.
            const double next = statistic + run.statistic;
            if (!std::isfinite(next)) {
                // The exact total may still round to DBL_MAX after a prior
                // upward rounding. Decide overflow from the exact sum below.
                require_exact = true;
            } else {
                const double error = statistic >= run.statistic
                    ? (statistic - next) + run.statistic
                    : (run.statistic - next) + statistic;
                if (error != 0.0) {
                    const double combined = correction + error;
                    // FastTwoSum: choose the larger magnitude as the first
                    // operand. A nonzero residual is exactly equivalent to
                    // recovering a value other than the smaller operand.
                    // Avoid forming a residual that is not needed itself.
                    const bool ordered = std::abs(correction) >= std::abs(error);
                    const double recovered = combined - (ordered ? correction : error);
                    if (!std::isfinite(combined) || recovered != (ordered ? error : correction))
                        require_exact = true;
                    else
                        correction = combined;
                }
                statistic = next;
            }
        }
        dof += run.degrees_of_freedom;
    }
    if (require_exact) {
        ExactBinarySum exact;
        for (const auto& run : runs)
            exact.add(run.statistic);
        statistic = exact.finish_divided(1);
    } else {
        // Both components now represent the exact sum; round only once.
        statistic += correction;
    }
    if (!std::isfinite(statistic))
        throw std::overflow_error("Aggregated statistic is not representable");
    return {statistic, dof, chi_square_survival_probability(statistic, dof)};
}

} // namespace control_library

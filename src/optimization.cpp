#include <control_library/optimization.hpp>
#include <control_library/differentiation.hpp>

#include "binary_fraction_product.hpp"
#include "finite_difference_internal.hpp"
#include "least_squares_detail.hpp"
#include "projected_svd.hpp"
#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

bool positive_finite(double value) {
    return std::isfinite(value) && value > 0;
}

void validate_design(const Matrix& design, const Vector& observations) {
    if (!design.rows() || !design.cols() || observations.size() != design.rows() ||
        !design.allFinite() || !observations.allFinite()) {
        throw std::invalid_argument("Invalid least-squares design or observations");
    }
}

void validate_rank_tolerance(double tolerance) {
    if (tolerance != -1.0 && (!std::isfinite(tolerance) || tolerance < 0 || tolerance >= 1)) {
        throw std::invalid_argument("Invalid relative singular-value cutoff");
    }
}

LeastSquaresResult least_squares(const Matrix& design, const Vector& observations,
                                 double rank_tolerance) {
    if (const auto projected = detail::decompose_tall_design(design, observations)) {
        const auto& singular = projected->singular_values;
        const double default_tolerance =
            static_cast<double>(design.cols()) * std::numeric_limits<double>::epsilon();
        const double relative = rank_tolerance >= 0.0 ? rank_tolerance : default_tolerance;
        // Match Eigen's default tolerance, minimum threshold and equality rule.
        const double cutoff = std::max(singular(0) * relative, std::numeric_limits<double>::min());
        const Eigen::Index rank = (singular.array() >= cutoff).count();
        const auto coordinates =
            projected->projected_observations.head(rank).cwiseQuotient(singular.head(rank));
        Vector solution = projected->right_vectors.leftCols(rank) * coordinates;
        const double residual_norm = (design * solution - observations).stableNorm();
        if (solution.allFinite() && std::isfinite(residual_norm)) {
            return {std::move(solution), rank, residual_norm};
        }
    }

    Eigen::JacobiSVD<Matrix> svd(design, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (rank_tolerance >= 0) {
        svd.setThreshold(rank_tolerance);
    }
    Vector solution = svd.solve(observations);
    double residual_norm = (design * solution - observations).stableNorm();
    if (svd.info() != Eigen::Success || !solution.allFinite()) {
        throw std::runtime_error("Least-squares decomposition failed");
    }
    if (!std::isfinite(residual_norm)) {
        // A finite 1-by-1 SVD coefficient can have a separately overflowing
        // product but a finite complete signed residual. Recover only this
        // scalar diagnostic before rejection; the SVD fit and rank stay
        // unchanged, and the weighted wrapper still checks its own norm.
        if (design.size() == 1)
            residual_norm = std::abs(std::fma(design(0,0), solution(0), -observations(0)));
        if (!std::isfinite(residual_norm))
            throw std::runtime_error("Least-squares decomposition failed");
    }
    return {std::move(solution), svd.rank(), residual_norm};
}

int normalize_weighted_design(const Matrix& design, const Vector& observations, const Vector& scale,
                              Matrix& weighted_design, Vector& weighted_observations) {
    // Reserve room for orthogonal transformations of the scaled data. Use
    // the same power of two for every weighted observation and design entry.
    int exponent = std::numeric_limits<int>::min();
    for (Eigen::Index i = 0; i < design.rows(); ++i) {
        const double magnitude =
            std::max(design.row(i).cwiseAbs().maxCoeff(), std::abs(observations(i)));
        if (scale(i) != 0.0 && magnitude != 0.0) {
            exponent = std::max(exponent, std::ilogb(scale(i)) + std::ilogb(magnitude));
        }
    }
    if (exponent == std::numeric_limits<int>::min()) {
        return 0;
    }
    const int shift = exponent - 450;
    for (Eigen::Index i = 0; i < design.rows(); ++i) {
        if (scale(i) == 0.0) {
            continue;
        }
        int row_exponent = 0;
        const double row_fraction = std::frexp(scale(i), &row_exponent);
        const auto weighted = [&](double value) {
            int value_exponent = 0;
            const double fraction = std::frexp(value, &value_exponent);
            const double result =
                std::scalbn(row_fraction * fraction, row_exponent + value_exponent - shift);
            if (value != 0.0 && result == 0.0) {
                throw std::runtime_error("Weighted least-squares data exceed the common scale range");
            }
            return result;
        };
        for (Eigen::Index j = 0; j < design.cols(); ++j) {
            weighted_design(i, j) = weighted(design(i, j));
        }
        weighted_observations(i) = weighted(observations(i));
    }
    return shift;
}

LeastSquaresResult normalized_least_squares(const Matrix& design, const Vector& observations,
                                            const Vector& scale, Matrix& weighted_design,
                                            Vector& weighted_observations, double rank_tolerance) {
    const int shift = normalize_weighted_design(design, observations, scale, weighted_design,
                                               weighted_observations);
    auto result = least_squares(weighted_design, weighted_observations, rank_tolerance);
    result.residual_norm = std::scalbn(result.residual_norm, shift);
    if (!std::isfinite(result.residual_norm)) {
        throw std::runtime_error("Least-squares residual is out of range");
    }
    return result;
}

bool needs_weighted_range_recovery(const Matrix& design, const Vector& observations,
                                   const Vector& scale, const Matrix& weighted_design,
                                   const Vector& weighted_observations) {
    // A user-specified relative cutoff may retain subnormal or rounded-away
    // weighted directions. Rows with zero weight never supply a direction.
    const auto positive = scale.array() > 0.0;
    constexpr double normal_min = std::numeric_limits<double>::min();
    for (Eigen::Index j = 0; j < design.cols(); ++j) {
        if ((positive && (design.col(j).array() != 0.0) &&
             (weighted_design.col(j).array().abs() < normal_min)).any()) {
            return true;
        }
    }
    return (positive && (observations.array() != 0.0) &&
            (weighted_observations.array().abs() < normal_min)).any();
}

using WeightedSum = detail::QuadraticCostAccumulator;

// Keep residuals in mantissa/exponent form until the norm is reported. This
// matters when several individually unrepresentable weighted residuals have
// a representable aggregate, or when an unweighted residual is out of range.
WeightedSum::Scaled weighted_scaled(double residual, double scale) {
    if (residual == 0.0) return {};
    int re = 0, se = 0, adjustment = 0;
    const double r = std::frexp(residual, &re), w = std::frexp(scale, &se);
    const double fraction = std::frexp(r * w, &adjustment);
    return {fraction, re + se + adjustment};
}

WeightedSum::Scaled exact_weighted_row(const Matrix& design, const Vector& coefficients,
                                       Eigen::Index i, double observation, double scale) {
    // All products include the represented square-root weight before the
    // exact signed sum is rounded to a scaled binary significand.
    WeightedSum sum;
    if (observation != 0.0)
        sum.add(WeightedSum::split(observation), WeightedSum::split(1.0), scale, false);
    for (Eigen::Index j = 0; j < design.cols(); ++j)
        if (design(i,j) != 0.0 && coefficients(j) != 0.0)
            sum.add(WeightedSum::split(design(i,j)), WeightedSum::split(coefficients(j)),
                    -scale, false);
    return sum.finish_scaled();
}

// Sum rounded products together with their exact FMA errors and the exact
// FastTwoSum errors of the main reduction. Only the small correction is
// rounded repeatedly. Its observed absolute term sum bounds that remaining
// rounding error, so a resolved row can bypass the more expensive expansion.
std::optional<double> compensated_weighted_residual(const Matrix& design,
                                                   const Vector& coefficients,
                                                   Eigen::Index i, double observation) {
    if (design.cols() > 256 || std::abs(observation) > 0x1p960) return std::nullopt;
    double high = observation, low = 0.0, error_magnitude = 0.0;
    for (Eigen::Index j = 0; j < design.cols(); ++j) {
        const double a = design(i,j), b = coefficients(j);
        if (a == 0.0 || b == 0.0) continue;
        const double product = -a * b;
        if (!(std::abs(product) >= 0x1p-960 && std::abs(product) <= 0x1p960))
            return std::nullopt;
        const double product_error = std::fma(-a, b, -product);
        double large = high, small = product;
        if (std::abs(large) < std::abs(small)) std::swap(large, small);
        const double next = large + small;
        const double addition_error = small - (next - large);
        high = next;
        low += product_error + addition_error;
        error_magnitude += std::abs(product_error) + std::abs(addition_error);
    }
    const double value = high + low;
    if (error_magnitude == 0.0 && value == 0.0) return 0.0;
    const double count = static_cast<double>(design.cols()) + 1.0;
    // At most two rounding operations per term in the correction. The
    // product guard excludes lost product-error bits and overflow; an
    // additive allowance covers subnormal correction arithmetic.
    const double bound = 8.0 * count *
        (std::numeric_limits<double>::epsilon() * error_magnitude +
         std::numeric_limits<double>::denorm_min());
    if (std::abs(value) >= std::numeric_limits<double>::min() &&
        bound < 1e-10 * std::abs(value))
        return value;
    return std::nullopt;
}

// A short row of ordinary-range products can be summed in a bounded exact
// binary expansion. The product guard leaves all product-error bits in range;
// FastTwoSum retains cancellation. Fall back to the scaled integer sum for
// unusual products, wide rows or results close to the binary64 boundaries.
std::optional<double> short_weighted_residual(const Matrix& design, const Vector& coefficients,
                                              Eigen::Index i, double observation) {
    if (design.cols() > 31 || std::abs(observation) > 0x1p960) return std::nullopt;
    std::array<double,64> partials;
    std::size_t used = 0;
    const auto add = [&](double value) {
        if (value == 0.0) return;
        std::size_t kept = 0;
        for (std::size_t k = 0; k < used; ++k) {
            double previous = partials[k];
            if (std::abs(value) < std::abs(previous)) std::swap(value, previous);
            const double high = value + previous;
            const double low = previous - (high - value);
            if (low != 0.0) partials[kept++] = low;
            value = high;
        }
        if (value != 0.0) partials[kept++] = value;
        used = kept;
    };
    add(observation);
    for (Eigen::Index j = 0; j < design.cols(); ++j) {
        const double a = design(i,j), b = coefficients(j);
        if (a == 0.0 || b == 0.0) continue;
        const double product = -a * b;
        if (!(std::abs(product) >= 0x1p-960 && std::abs(product) <= 0x1p960))
            return std::nullopt;
        add(product);
        add(std::fma(-a, b, -product));
    }
    if (used == 0) return 0.0;
    if (used == 1) return partials[0];
    if (used == 2) return partials[0] + partials[1];
    return std::nullopt;
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double physical_weighted_residual_norm(const Matrix& design, const Vector& observations,
                                       const Vector& scale, const Vector& coefficients) {
    double sum = 0.0, compensation = 0.0, ordinary_sum = 0.0, ordinary_compensation = 0.0;
    int peak_exponent = 0;
    const auto accumulate = [](double term, double& total, double& correction) {
        const double adjusted = term - correction;
        const double next = total + adjusted;
        correction = (next - total) - adjusted;
        total = next;
    };
    const auto add_scaled = [&](WeightedSum::Scaled residual) {
        if (residual.fraction == 0.0) return;
        if (sum == 0.0) peak_exponent = residual.exponent;
        if (residual.exponent > peak_exponent) {
            const int shift = 2 * (peak_exponent - residual.exponent);
            sum = std::scalbn(sum, shift);
            compensation = std::scalbn(compensation, shift);
            peak_exponent = residual.exponent;
        }
        accumulate(std::scalbn(residual.fraction * residual.fraction,
                               2 * (residual.exponent - peak_exponent)), sum, compensation);
    };
    for (Eigen::Index i = 0; i < design.rows(); ++i) {
        if (scale(i) == 0.0) continue;
        auto raw = compensated_weighted_residual(design, coefficients, i, observations(i));
        if (!raw) raw = short_weighted_residual(design, coefficients, i, observations(i));
        if (raw && (*raw == 0.0 || std::abs(*raw) >= std::numeric_limits<double>::min())) {
            if (*raw == 0.0) continue;
            const double weighted = *raw * scale(i);
            // These squares and their sum are comfortably representable even
            // for the maximum possible row count. The ordinary precise-fit
            // path avoids exponent operations on every component.
            if (std::abs(weighted) >= 0x1p-450 && std::abs(weighted) <= 0x1p450) {
                accumulate(weighted * weighted, ordinary_sum, ordinary_compensation);
                continue;
            }
            const auto scaled = weighted_scaled(*raw, scale(i));
            if (scaled.exponent >= -1020 && scaled.exponent <= 1020) {
                add_scaled(scaled);
                continue;
            }
        }
        add_scaled(exact_weighted_row(design, coefficients, i, observations(i), scale(i)));
    }
    if (sum == 0.0) return std::sqrt(ordinary_sum);
    if (ordinary_sum != 0.0)
        add_scaled(weighted_scaled(std::sqrt(ordinary_sum), 1.0));
    return std::scalbn(std::sqrt(sum), peak_exponent);
}

bool is_symmetric(const Matrix& matrix) {
    return matrix.isApprox(matrix.transpose(), 1e-12);
}

Matrix symmetrize(const Matrix& matrix) {
    return 0.5 * matrix + 0.5 * matrix.transpose();
}

// RLS covariances live in heterogeneous parameter units. Preserve already
// symmetric entries (including subnormals) and validate symmetry in local
// standard-deviation units, not against an unrelated large variance.
double rls_pair_mean(double a, double b) {
    if (a == b) return a;
    if ((a != 0.0 && std::abs(a) < 2.0 * std::numeric_limits<double>::min()) ||
        (b != 0.0 && std::abs(b) < 2.0 * std::numeric_limits<double>::min()))
        return 0.5 * (a + b);
    return 0.5 * a + 0.5 * b;
}

bool validate_rls_covariance(Matrix& p) {
    if ((p.diagonal().array() <= 0.0).any()) return false;
    if (p.isDiagonal(0.0)) return true;
    const Vector deviations = p.diagonal().cwiseSqrt();
    Matrix normalized = Matrix::Identity(p.rows(), p.cols());
    for (Eigen::Index j = 0; j < p.cols(); ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            // Divide by the smaller deviation first. A valid covariance has
            // |p_ij| <= deviations_i * deviations_j, so this ordering cannot
            // erase a representable correlation or overflow its intermediate.
            const double small = std::min(deviations(i), deviations(j));
            const double large = std::max(deviations(i), deviations(j));
            const double a = (p(i, j) / small) / large;
            const double b = (p(j, i) / small) / large;
            if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > 1e-12)
                return false;
            const double mean = rls_pair_mean(p(i, j), p(j, i));
            p(i, j) = p(j, i) = mean;
            normalized(i, j) = normalized(j, i) = (mean / small) / large;
        }
    }
    return normalized.allFinite() && Eigen::LLT<Matrix>(normalized).info() == Eigen::Success;
}

// Keep the signed integer work out of the normal 2D covariance check and
// its callers' hot stack frames, including ordinary coupled updates.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool exact_rls_two_dimensional_psd(double a,double b,double c) {
    using Sum=detail::QuadraticCostAccumulator;
    Sum determinant;
    determinant.add(Sum::split(a),Sum::split(c),1.,false);
    determinant.add(Sum::split(b),Sum::split(b),-1.,false);
    return determinant.finish_scaled().fraction>=0.;
}

// A finite symmetric 2x2 covariance is PSD iff the two variances and
// principal determinant are nonnegative. Screen well-separated normal
// products cheaply; the exact represented determinant decides close/range
// cases rather than a rounded subtraction or an arbitrary tolerance.
inline bool rls_two_dimensional_psd(const Matrix& p) {
    const double a=p(0,0),b=p(0,1),c=p(1,1);
    if(a<0.||c<0.)return false;
    if(b==0.)return true;
    const double product=a*c,square=b*b;
    if(std::isnormal(product)&&std::isnormal(square)) {
        const double difference=product-square;
        const double bound=8.*std::numeric_limits<double>::epsilon()*std::max(product,square);
        if(std::abs(difference)>bound)return difference>0.;
    }
    return exact_rls_two_dimensional_psd(a,b,c);
}

// A product of two binary64 significands has at most 106 bits. In this
// guarded range the FMA rounding residual is exact, so no factor in the
// following four/five-product signed sums is rounded away. Out-of-range
// decompositions do not enter the recovery; it fails transactionally.
struct RlsProductPair {double high{},low{};bool valid{true};};
RlsProductPair rls_product_pair(double a,double b) {
    if(a==0.||b==0.)return {};
    const double p=a*b;
    if(!(std::abs(p)>=0x1p-510&&std::abs(p)<=0x1p510))return {0.,0.,false};
    return {p,std::fma(a,b,-p),true};
}
using RlsExactSum=detail::QuadraticCostAccumulator;
void rls_add_product_pairs(RlsExactSum& sum,RlsProductPair a,RlsProductPair b,
                           double weight,bool half=false) {
    for(double left:{a.high,a.low})if(left!=0.)
        for(double right:{b.high,b.low})if(right!=0.)
            sum.add(RlsExactSum::split(left),RlsExactSum::split(right),weight,half);
}
bool rls_odd_significand(double value) {
    const double x=std::abs(value);
    if(x<std::numeric_limits<double>::min())
        return (static_cast<std::uint64_t>(x/std::numeric_limits<double>::denorm_min())&1U)!=0;
    int exponent=0;
    const double f=std::frexp(x,&exponent);
    return (static_cast<std::uint64_t>(std::scalbn(f,std::numeric_limits<double>::digits))&1U)!=0;
}

// For two coordinates, the covariance update has a cancellation-free
// determinant form:
// P+ = (lambda*P + det(P)*[[h1^2,-h0*h1],[-h0*h1,h0^2]]) /
//      (lambda*(lambda+h^T P h)).
// Compute its represented-input signed numerators and denominator exactly
// from guarded FMA pairs, then certify adjacent binary64 quotient midpoints.
// This cold repair runs only when a finite coupled 2D result is not PSD.
// The result still must be PSD after rounding; no eigenvalue flooring or
// unrequested alteration of the parameter update is performed.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool replay_rls_two_dimensional(const Matrix& prior,const Vector& h,double lambda,Matrix& result) {
    if(!rls_two_dimensional_psd(prior))return false;
    const double a=prior(0,0),b=prior(0,1),c=prior(1,1);
    const auto ac=rls_product_pair(a,c),bb=rls_product_pair(b,b);
    const auto la=rls_product_pair(lambda,a),lb=rls_product_pair(lambda,b),lc=rls_product_pair(lambda,c);
    const auto hh0=rls_product_pair(h(0),h(0)),hh1=rls_product_pair(h(1),h(1)),hh01=rls_product_pair(h(0),h(1));
    if(!ac.valid||!bb.valid||!la.valid||!lb.valid||!lc.valid||!hh0.valid||!hh1.valid||!hh01.valid)return false;
    const auto discount=RlsExactSum::split(lambda);
    const auto add_denominator=[&](RlsExactSum& sum,double weight,bool half){
        sum.add(discount,discount,weight,half);
        rls_add_product_pairs(sum,la,hh0,weight,half);
        rls_add_product_pairs(sum,lb,hh01,weight,half);
        rls_add_product_pairs(sum,lb,hh01,weight,half);
        rls_add_product_pairs(sum,lc,hh1,weight,half);
    };
    RlsExactSum denominator;
    add_denominator(denominator,1.,false);
    const auto mass=denominator.finish_scaled();
    if(!(mass.fraction>0.))return false;
    const auto quotient=[&](double p,RlsProductPair pair,double sign){
        RlsExactSum numerator;
        if(p!=0.)numerator.add(discount,RlsExactSum::split(p),1.,false);
        rls_add_product_pairs(numerator,ac,pair,sign);
        rls_add_product_pairs(numerator,bb,pair,-sign);
        auto copy=numerator;
        const auto value=copy.finish_scaled();
        if(value.fraction==0.)return 0.;
        const double inf=std::numeric_limits<double>::infinity(),max=std::numeric_limits<double>::max();
        const double end_gap=std::scalbn(1.,std::numeric_limits<double>::max_exponent-
                                           std::numeric_limits<double>::digits);
        double q=std::scalbn(value.fraction/mass.fraction,value.exponent-mass.exponent);
        if(!std::isfinite(q))q=std::copysign(max,value.fraction);
        for(int attempt=0;attempt<8;++attempt) {
            const double up=std::nextafter(q,inf),down=std::nextafter(q,-inf);
            const bool odd=rls_odd_significand(q);
            const auto compare=[&](double gap){
                auto difference=numerator;
                if(q!=0.)add_denominator(difference,-q,false);
                add_denominator(difference,-gap,true);
                return difference.finish_scaled().fraction;
            };
            const double above=compare(std::isfinite(up)?up-q:end_gap);
            if(above>0.||(above==0.&&odd)) {
                if(!std::isfinite(up))return up;
                q=up;continue;
            }
            const double below=compare(std::isfinite(down)?down-q:-end_gap);
            if(below<0.||(below==0.&&odd)) {
                if(!std::isfinite(down))return down;
                q=down;continue;
            }
            return q;
        }
        return std::numeric_limits<double>::quiet_NaN();
    };
    result(0,0)=quotient(a,hh1,1.);
    result(0,1)=result(1,0)=quotient(b,hh01,-1.);
    result(1,1)=quotient(c,hh0,1.);
    return result.allFinite()&&rls_two_dimensional_psd(result);
}

struct RlsScalarPosterior {
    double parameter, variance;
};

// Keep the expensive exact accumulator out of the ordinary coupled and
// independent update instruction paths. These attributes affect layout only.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
RlsScalarPosterior independent_rls_scaled(double theta, double p, double forgetting, double h,
                                         double measurement) {
    // Both positive denominator terms and signed numerator terms can each
    // exceed the physical binary64 range. Accumulate the represented factors
    // before division, preserving cancellation and nonzero subnormal results.
    using Sum = detail::QuadraticCostAccumulator;
    const auto one = Sum::split(1.0), prior = Sum::split(p), feature = Sum::split(h);
    Sum mass, rhs;
    mass.add(Sum::split(forgetting), one, 1.0, false);
    mass.add(prior, feature, h, false);
    if (theta != 0.0) rhs.add(Sum::split(forgetting), Sum::split(theta), 1.0, false);
    if (measurement != 0.0) rhs.add(prior, feature, measurement, false);
    const auto denominator_scaled = mass.finish_scaled(), numerator_scaled = rhs.finish_scaled();
    int exponent = 0;
    const double fraction = std::frexp(p, &exponent);
    const double next_variance = std::scalbn(fraction / denominator_scaled.fraction,
                                             exponent - denominator_scaled.exponent);
    const double next_parameter = std::scalbn(numerator_scaled.fraction / denominator_scaled.fraction,
                                              numerator_scaled.exponent - denominator_scaled.exponent);
    return {next_parameter, next_variance};
}

RlsScalarPosterior independent_rls(double theta, double p, double forgetting, double h,
                                  double measurement) {
    // Work directly in information form, without first inflating P/forgetting.
    // theta+ = (forgetting*theta + P*h*y)/(forgetting + P*h*h)
    // P+ = P/(forgetting + P*h*h). The mean is not x + K*(y-h*x), which can
    // erase a small informative measurement when the prior mean cancels.
    constexpr double normal_min = std::numeric_limits<double>::min();
    const double cross = p * h;
    const double signal = cross * h;
    const double denominator = forgetting + signal;
    const double prior_weight = forgetting / denominator;
    const double gain = cross / denominator;
    const double posterior = p / denominator;
    if (std::isfinite(denominator) && std::abs(cross) >= normal_min && signal >= normal_min &&
        prior_weight >= normal_min && std::isfinite(gain) && std::abs(gain) >= normal_min &&
        positive_finite(posterior)) {
        const double a = prior_weight * theta, b = gain * measurement;
        const double mean = std::fma(gain, measurement, a);
        const double peak = std::max(std::abs(a), std::abs(b));
        const double cutoff = 16.0 * std::numeric_limits<double>::epsilon() * peak;
        if (std::isfinite(mean) && std::isfinite(peak) &&
            (theta == 0.0 || std::abs(a) >= normal_min) &&
            (measurement == 0.0 || std::abs(b) >= normal_min) &&
            (peak == 0.0 || std::abs(mean) > cutoff))
            return {mean, posterior};
    }
    return independent_rls_scaled(theta, p, forgetting, h, measurement);
}

// A settled exact-model sample need not allocate or replace an unchanged
// parameter vector. Prove the original products and signed subtractions
// exactly; use the signed accumulator when any operation is uncertain.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool exact_zero_coupled_innovation(const Vector& parameters,const Vector& feature,double observation) {
    const auto normal_power_of_two=[](double x){
        if constexpr(std::numeric_limits<double>::is_iec559&&sizeof(double)==sizeof(std::uint64_t)){
            std::uint64_t bits=0;std::memcpy(&bits,&x,sizeof(bits));
            return (bits&0x000fffffffffffffULL)==0&&(bits&0x7ff0000000000000ULL)!=0;
        }else return false;
    };
    double sum=observation;
    for(Eigen::Index j=0;j<parameters.size();++j){
        const double a=feature(j),b=parameters(j);
        if(a==0.0||b==0.0)continue;
        const double product=a*b;
        // A normal binary power-of-two factor scales without rounding in
        // this range. Otherwise a product at least 2^-968 has even its
        // lowest possible binary64 significand-product bit representable.
        if(!std::isfinite(product)||std::abs(product)<0x1p-968||
           (!normal_power_of_two(a)&&!normal_power_of_two(b)&&std::fma(a,b,-product)!=0.0))return false;
        const double next=sum-product;
        if(!std::isfinite(next))return false;
        const double error=std::abs(sum)>=std::abs(product)
            ? -product-(next-sum) : sum-(next+product);
        if(error!=0.0)return false;
        sum=next;
    }
    return sum==0.0;
}

// Preserve the existing represented coupled gain and covariance update.
// In a cancellation/range-sensitive sample, reduce the original innovation
// before rounding. If it is exactly representable, one fused scalar update
// per coordinate suffices. Otherwise replay the full signed state expression
// using at most three represented binary64 factors per term.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold,gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool replay_coupled_rls_parameters(const Vector& parameters,const Vector& feature,
                                  double observation,const Vector& gain,Vector& result,bool& unchanged) {
    if(!gain.allFinite())return false;
    using Sum=detail::QuadraticCostAccumulator;
    const auto one=Sum::split(1.0);
    Sum residual;
    if(observation!=0.0)residual.add(Sum::split(observation),one,1.0,false);
    for(Eigen::Index j=0;j<parameters.size();++j)
        if(feature(j)!=0.0&&parameters(j)!=0.0)
            residual.add(Sum::split(feature(j)),Sum::split(parameters(j)),-1.0,false);
    auto rounded=residual;
    const double innovation=rounded.finish();
    if(std::isfinite(innovation)){
        auto difference=residual;
        if(innovation!=0.0)difference.add(Sum::split(innovation),one,-1.0,false);
        if(difference.finish_scaled().fraction==0.0){
            if(innovation==0.0){unchanged=true;return true;}
            result.resize(parameters.size());
            for(Eigen::Index i=0;i<parameters.size();++i)
                result(i)=std::fma(gain(i),innovation,parameters(i));
            return result.allFinite();
        }
    }
    result.resize(parameters.size());
    for(Eigen::Index i=0;i<parameters.size();++i){
        if(gain(i)==0.0){result(i)=parameters(i);continue;}
        const auto g=Sum::split(gain(i));
        Sum sum;
        if(parameters(i)!=0.0)sum.add(Sum::split(parameters(i)),one,1.0,false);
        if(observation!=0.0)sum.add(g,Sum::split(observation),1.0,false);
        for(Eigen::Index j=0;j<parameters.size();++j)
            if(feature(j)!=0.0&&parameters(j)!=0.0)
                sum.add(g,Sum::split(feature(j)),-parameters(j),false);
        result(i)=sum.finish();
        if(!std::isfinite(result(i)))return false;
    }
    return true;
}

Vector evaluate_residual(const LeastSquaresProblem& problem, const Vector& x,
                         Eigen::Index expected_size) {
    Vector residual = problem.residual(x);
    if (!residual.size() || (expected_size > 0 && residual.size() != expected_size)) {
        throw std::invalid_argument("The residual dimension must remain constant and positive");
    }
    return residual;
}

Matrix evaluate_jacobian(const LeastSquaresProblem& problem, const Vector& x,
                         const Vector& residual, double step) {
    const Eigen::Index residual_size = residual.size();
    if (problem.jacobian) {
        Matrix jacobian = problem.jacobian(x);
        if (jacobian.rows() != residual_size || jacobian.cols() != x.size()) {
            throw std::invalid_argument("Invalid residual Jacobian dimensions");
        }
        return jacobian;
    }
    Matrix jacobian(residual_size, x.size());
    Vector hi = x;
    Vector lo = x;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        const double delta = step * std::max(1.0, std::abs(x(i)));
        const auto interval = [&] {
            try {
                return detail::central_difference_interval(x(i), delta);
            } catch (const std::invalid_argument&) {
                throw std::domain_error("Unrepresentable finite-difference perturbation");
            }
        }();
        hi(i) = interval.upper;
        lo(i) = interval.lower;
        const Vector left = evaluate_residual(problem, lo, residual_size);
        const Vector right = evaluate_residual(problem, hi, residual_size);
        if (!left.allFinite() || !right.allFinite()) {
            throw std::domain_error("Nonfinite residual at finite-difference probes");
        }
        // The accepted residual is already known at exactly x; use it to
        // correct asymmetric rounded probes without another residual call.
        detail::difference_column_at_center(jacobian.col(i), right, left, residual,
                                            x(i), interval);
        hi(i) = lo(i) = x(i);
    }
    return jacobian;
}

double addition_roundoff(double left, double right, double sum) {
    return std::abs(left) >= std::abs(right) ? (left - sum) + right : (right - sum) + left;
}

bool ordinary_gradient_certifies_convergence(double magnitude, double jacobian_max,
                                              const Vector& residual, double tolerance) {
    const double residual_max = residual.cwiseAbs().maxCoeff();
    if (jacobian_max == 0.0 || residual_max == 0.0) {
        return true;
    }
    const double rows = static_cast<double>(residual.size());
    const double relative = rows * std::numeric_limits<double>::epsilon();
    if (relative >= 0.125) {
        return false;
    }
    // Bound the absolute dot-product sum by rows times the two maxima.
    // The margin covers products, additions, and rounded subnormal terms.
    const double error = 8.0 * relative * rows * (jacobian_max * residual_max) +
                         4.0 * rows * std::numeric_limits<double>::denorm_min();
    return std::nextafter(magnitude + error, std::numeric_limits<double>::infinity()) <= tolerance;
}

std::optional<bool> scaled_gradient_within_tolerance(const Matrix& jacobian, const Vector& residual,
                                                      double tolerance) {
    struct Fraction {
        double value{};
        int exponent{};
    };
    struct GradientTerm {
        double derivative;
        double residual;
        int exponent;
    };
    std::vector<Fraction> scaled_residual(static_cast<std::size_t>(residual.size()));
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        auto& row = scaled_residual[static_cast<std::size_t>(i)];
        row.value = std::frexp(residual(i), &row.exponent);
    }
    std::vector<GradientTerm> terms;
    terms.reserve(scaled_residual.size());
    int tolerance_exponent = 0;
    const double tolerance_fraction = std::frexp(tolerance, &tolerance_exponent);
    bool uncertain = false;
    for (Eigen::Index j = 0; j < jacobian.cols(); ++j) {
        terms.clear();
        int exponent = std::numeric_limits<int>::min();
        for (Eigen::Index i = 0; i < residual.size(); ++i) {
            const auto& row = scaled_residual[static_cast<std::size_t>(i)];
            if (jacobian(i, j) != 0.0 && row.value != 0.0) {
                int shift = 0;
                const double derivative = std::frexp(jacobian(i, j), &shift);
                const int product_exponent = shift + row.exponent;
                terms.push_back({derivative, row.value, product_exponent});
                exponent = std::max(exponent, product_exponent - 2);
            }
        }
        if (terms.empty()) {
            continue;
        }
        double sum = 0.0, correction = 0.0, error_bound = 0.0;
        const double infinity = std::numeric_limits<double>::infinity();
        const auto add_error = [&](double error) {
            if (error != 0.0) {
                error_bound = std::nextafter(error_bound + std::abs(error), infinity);
            }
        };
        const auto accumulate = [&](double part, int shift) {
            if (part == 0.0) {
                return;
            }
            const double term = std::scalbn(part, shift);
            if (std::abs(term) <= std::numeric_limits<double>::min()) {
                add_error(std::numeric_limits<double>::denorm_min());
            }
            const double next = sum + term;
            const double roundoff = addition_roundoff(sum, term, next);
            const double corrected = correction + roundoff;
            add_error(addition_roundoff(correction, roundoff, corrected));
            sum = next;
            correction = corrected;
        };
        for (const auto& term : terms) {
            for (double part : detail::binary_fraction_products(term.derivative, term.residual)) {
                accumulate(part, term.exponent - exponent);
            }
        }
        const double corrected = sum + correction;
        add_error(addition_roundoff(sum, correction, corrected));
        const double magnitude = std::abs(corrected);
        // Compare in physical units without rounding a scaled tolerance to zero.
        const auto above_tolerance = [&](double scaled) {
            if (scaled <= 0.0) {
                return false;
            }
            int scaled_exponent = 0;
            const double fraction = std::frexp(scaled, &scaled_exponent);
            const int physical_exponent = scaled_exponent + exponent;
            return physical_exponent > tolerance_exponent ||
                   (physical_exponent == tolerance_exponent && fraction > tolerance_fraction);
        };
        const double lower = error_bound == 0.0 ? magnitude
                                                : std::nextafter(magnitude - error_bound, -infinity);
        if (above_tolerance(lower)) {
            return false;
        }
        if (error_bound != 0.0) {
            uncertain = uncertain || above_tolerance(std::nextafter(magnitude + error_bound, infinity));
        }
    }
    return uncertain ? std::nullopt : std::optional<bool>{true};
}

bool has_large_informative_residual(const Matrix& jacobian, const Vector& residual) {
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        if (std::abs(residual(i)) > 0x1p450 && !jacobian.row(i).isZero(0.0)) {
            return true;
        }
    }
    return false;
}

Vector scaled_damped_step(const Matrix& jacobian, const Vector& residual, double jacobian_max,
                          double damping, detail::DampedStepWorkspace& workspace) {
    const double root_damping = std::sqrt(damping);
    const int matrix_exponent = std::ilogb(std::max(jacobian_max, root_damping));
    const auto normalize_matrix = [matrix_exponent](double value) {
        return std::scalbn(value, -matrix_exponent);
    };
    const Matrix scaled_jacobian = jacobian.unaryExpr(normalize_matrix);
    const double scaled_root = normalize_matrix(root_damping);
    if (scaled_root == 0.0 ||
        ((scaled_jacobian.array() == 0.0) && (jacobian.array() != 0.0)).any()) {
        return {};
    }

    Vector informative = Vector::Zero(residual.size());
    detail::informative_rhs(jacobian, residual, informative);
    const double rhs_max = informative.cwiseAbs().maxCoeff();
    if (rhs_max == 0.0) {
        return Vector::Zero(jacobian.cols());
    }
    const int rhs_exponent = std::ilogb(rhs_max);
    const Vector scaled_residual = informative.unaryExpr([rhs_exponent](double value) {
        return std::scalbn(-value, -rhs_exponent);
    });
    if (((scaled_residual.array() == 0.0) && (informative.array() != 0.0)).any()) {
        return {};
    }
    const Vector step = workspace.solve(scaled_jacobian, scaled_residual, scaled_root);
    return step.unaryExpr([exponent = rhs_exponent - matrix_exponent](double value) {
        return std::scalbn(value, exponent);
    });
}

} // namespace

LeastSquaresResult solve_least_squares(const Matrix& design, const Vector& observations,
                                       double rank_tolerance) {
    validate_design(design, observations);
    validate_rank_tolerance(rank_tolerance);
    const auto report_residual = [&](LeastSquaresResult result) {
        if (design.size() == 1) {
            // In the scalar unweighted case, use the actual returned
            // coefficient. A rounded product followed by subtraction can
            // hide the entire physical residual. The fit and rank are
            // unchanged, and there is no multi-row accumulation here.
            result.residual_norm = std::abs(std::fma(design(0,0), result.solution(0), -observations(0)));
            if (!std::isfinite(result.residual_norm))
                throw std::runtime_error("Least-squares residual is out of range");
        }
        return result;
    };
    if (rank_tolerance >= 0.0) {
        const double magnitude = design.cwiseAbs().maxCoeff();
        if (magnitude > 0.0 && magnitude < 0x1p-900) {
            Matrix scaled_design = design;
            Vector scaled_observations = observations;
            return report_residual(normalized_least_squares(design, observations, Vector::Ones(design.rows()),
                                                            scaled_design, scaled_observations, rank_tolerance));
        }
    }
    return report_residual(least_squares(design, observations, rank_tolerance));
}

LeastSquaresResult solve_weighted_least_squares(const Matrix& design, const Vector& observations,
                                                const Vector& weights, double rank_tolerance) {
    validate_design(design, observations);
    if (weights.size() != observations.size() || !weights.allFinite() ||
        (weights.array() < 0).any()) {
        throw std::invalid_argument("Least-squares weights must be finite and nonnegative");
    }
    validate_rank_tolerance(rank_tolerance);
    const Vector scale = weights.cwiseSqrt();
    Matrix weighted_design = scale.asDiagonal() * design;
    Vector weighted_observations = scale.cwiseProduct(observations);
    const double design_peak = weighted_design.cwiseAbs().maxCoeff<Eigen::PropagateNaN>();
    const double observation_peak = weighted_observations.cwiseAbs().maxCoeff<Eigen::PropagateNaN>();
    const bool materialized_finite = std::isfinite(design_peak) && std::isfinite(observation_peak);
    auto result = materialized_finite &&
        (rank_tolerance < 0.0 ||
         !needs_weighted_range_recovery(design, observations, scale, weighted_design,
                                        weighted_observations))
        ? least_squares(weighted_design, weighted_observations, rank_tolerance)
        : normalized_least_squares(design, observations, scale, weighted_design,
                                   weighted_observations, rank_tolerance);
    // Keep the fit and its rank threshold unchanged. Screen only the reported
    // residual norm: the rounding allowance covers row scaling, the dot
    // product, subtraction, and accumulation across all rows. Absolute
    // underflow in a scaled design entry can be amplified by a large returned
    // coefficient, even if the materialized weighted design looks small.
    const double coefficient_mass = result.solution.lpNorm<1>();
    const double count = static_cast<double>(design.cols()) + 1.0;
    const double rows = std::sqrt(static_cast<double>(design.rows()));
    // Each row has an absolute product sum bounded by max(|weighted X|)
    // times the L1 norm of the coefficients, instead of n times the
    // largest coefficient. The dot and row scaling have O(n) operations;
    // the same bound covers weighted-data rounding and subtraction.
    const double peak = observation_peak + design_peak * coefficient_mass;
    const double floor = std::numeric_limits<double>::denorm_min() * (count + coefficient_mass);
    const double allowance = 8.0 * rows *
        (std::numeric_limits<double>::epsilon() * count * peak + floor);
    if (!materialized_finite || !(allowance < 1e-8 * result.residual_norm)) {
        result.residual_norm = physical_weighted_residual_norm(design, observations, scale,
                                                                result.solution);
        if (!std::isfinite(result.residual_norm))
            throw std::runtime_error("Least-squares residual is out of range");
    }
    return result;
}

RecursiveLeastSquares::RecursiveLeastSquares(Vector parameters, Matrix covariance,
                                             double forgetting_factor)
    : parameters_(std::move(parameters)), covariance_(std::move(covariance)),
      forgetting_factor_(forgetting_factor) {
    const Eigen::Index n = parameters_.size();
    if (!n || !parameters_.allFinite() || covariance_.rows() != n || covariance_.cols() != n ||
        !covariance_.allFinite() ||
        !positive_finite(forgetting_factor_) || forgetting_factor_ > 1) {
        throw std::invalid_argument(
            "Invalid initial recursive least-squares estimate or covariance");
    }
    if (!validate_rls_covariance(covariance_)) {
        throw std::invalid_argument(
            "Initial recursive least-squares covariance must be positive definite");
    }
}

NumericalStatus RecursiveLeastSquares::update(const Vector& regressor, double observation) {
    if (regressor.size() != parameters_.size() || !regressor.allFinite() ||
        !std::isfinite(observation)) {
        throw std::invalid_argument("Invalid recursive least-squares observation");
    }
    // A structural zero observation conveys no parameter information. It can
    // only discount the existing information, even for a very large outcome.
    Eigen::Index active = -1;
    for (Eigen::Index i = 0; i < regressor.size(); ++i) {
        if (regressor(i) != 0.0) {
            if (active >= 0) { active = -2; break; }
            active = i;
        }
    }
    if (active == -1) {
        if (forgetting_factor_ != 1.0) {
            Matrix discounted = covariance_ / forgetting_factor_;
            if(!discounted.allFinite()||(discounted.rows()==2&&!rls_two_dimensional_psd(discounted)))
                return NumericalStatus::numerical_failure;
            covariance_ = std::move(discounted);
        }
        return NumericalStatus::success;
    }
    // The rank-one update preserves exact independence when just one feature
    // is nonzero and the covariance is exactly diagonal. Validate every
    // discounted unobserved coordinate before committing any change.
    if (active >= 0 && covariance_.isDiagonal(0.0) && covariance_(active, active) > 0.0) {
        const auto update = independent_rls(parameters_(active), covariance_(active, active),
                                            forgetting_factor_, regressor(active), observation);
        if (!std::isfinite(update.parameter) || !positive_finite(update.variance))
            return NumericalStatus::numerical_failure;
        if (forgetting_factor_ != 1.0) {
            for (Eigen::Index i = 0; i < parameters_.size(); ++i) {
                if (i != active && !positive_finite(covariance_(i, i) / forgetting_factor_))
                    return NumericalStatus::numerical_failure;
            }
            for (Eigen::Index i = 0; i < parameters_.size(); ++i) {
                if (i != active) covariance_(i, i) /= forgetting_factor_;
            }
        }
        parameters_(active) = update.parameter;
        covariance_(active, active) = update.variance;
        return NumericalStatus::success;
    }
    Matrix next_covariance = covariance_ / forgetting_factor_;
    Vector direction = next_covariance * regressor;
    double innovation_variance = 1.0 + regressor.dot(direction);
    double noise_variance = 1.0;
    Vector scaled_regressor;
    const Vector* feature = &regressor;
    if (!std::isfinite(innovation_variance)) {
        // The same scalar observation in smaller units can have a finite
        // innovation. Keep the positive observation noise in those units.
        const double scale = regressor.cwiseAbs().maxCoeff();
        if (!(scale > 1.0)) {
            return NumericalStatus::numerical_failure;
        }
        const double inverse_scale = 1.0 / scale;
        noise_variance = inverse_scale * inverse_scale;
        if (noise_variance == 0.0) {
            return NumericalStatus::numerical_failure;
        }
        scaled_regressor = regressor / scale;
        feature = &scaled_regressor;
        observation /= scale;
        direction.noalias() = next_covariance * (*feature);
        innovation_variance = noise_variance + feature->dot(direction);
    }
    if (!positive_finite(innovation_variance)) {
        return NumericalStatus::numerical_failure;
    }
    const Vector gain = direction / innovation_variance;
    const double innovation = observation - feature->dot(parameters_);
    const bool unscaled=scaled_regressor.size()==0;
    bool replay=false,unchanged=false;
    Vector next_parameters;
    // The existing ordinary dot/add stay unchanged. A zero innovation
    // needs no parameter allocation if an error-free reduction proves it;
    // otherwise enter the same guarded state replay.
    if(unscaled&&innovation==0.0&&gain.allFinite()){
        unchanged=exact_zero_coupled_innovation(parameters_,*feature,observation);
        replay=!unchanged;
    }else if(unscaled&&!std::isfinite(innovation)){
        replay=true;
    }else{
        next_parameters=parameters_+gain*innovation;
        if(unscaled){
            // One pass over the already computed state/prior and original
            // features: test cancellation/range at the final addition and
            // bound cancellation inside the original innovation.
            double forward=std::abs(observation);
            for(Eigen::Index i=0;i<parameters_.size();++i){
                const double prior=parameters_(i),next=next_parameters(i);
                if(!std::isfinite(next)||(prior!=0.0&&gain(i)!=0.0&&
                                         std::abs(next)<=0x1p-26*std::abs(prior))){
                    replay=true;break;
                }
                forward+=std::abs((*feature)(i))*std::abs(prior);
            }
            const double guard=0x1p-26*(static_cast<double>(parameters_.size())+1.);
            replay=replay||!std::isfinite(forward)||forward<std::numeric_limits<double>::min()||
                std::abs(innovation)<=guard*forward;
        }else if(!next_parameters.allFinite())return NumericalStatus::numerical_failure;
    }
    if(replay&&!replay_coupled_rls_parameters(parameters_,*feature,observation,gain,
                                             next_parameters,unchanged))
        return NumericalStatus::numerical_failure;

    // Apply both sides of the Joseph update in the candidate covariance
    // buffer. Keep the observation-noise term when the prior cancels.
    next_covariance.noalias() -= gain * direction.transpose();
    direction.noalias() = next_covariance * (*feature);
    direction = noise_variance * gain - direction;
    next_covariance.noalias() += direction * gain.transpose();
    for (Eigen::Index col = 1; col < next_covariance.cols(); ++col) {
        direction.head(col).noalias() = 0.5 * next_covariance.col(col).head(col) +
                                         0.5 * next_covariance.row(col).head(col).transpose();
        next_covariance.col(col).head(col) = direction.head(col);
        next_covariance.row(col).head(col) = direction.head(col).transpose();
    }
    if (!next_covariance.allFinite() || (next_covariance.diagonal().array() < 0).any() ||
        (scaled_regressor.size() != 0 &&
         Eigen::LLT<Matrix>(next_covariance).info() != Eigen::Success)) {
        return NumericalStatus::numerical_failure;
    }
    if(next_covariance.rows()==2&&scaled_regressor.size()==0&&
       !rls_two_dimensional_psd(next_covariance)&&
       !replay_rls_two_dimensional(covariance_,regressor,forgetting_factor_,next_covariance))
        return NumericalStatus::numerical_failure;
    if(!unchanged)parameters_ = std::move(next_parameters);
    covariance_ = std::move(next_covariance);
    return NumericalStatus::success;
}

NonlinearLeastSquaresResult
solve_nonlinear_least_squares(const LeastSquaresProblem& problem, const Vector& initial,
                              const NonlinearLeastSquaresOptions& options) {
    if (!problem.residual || !initial.size() || !initial.allFinite() ||
        options.max_iterations < 1 || !positive_finite(options.gradient_tolerance) ||
        !positive_finite(options.step_tolerance) || !positive_finite(options.initial_damping) ||
        !positive_finite(options.difference_step)) {
        throw std::invalid_argument("Invalid nonlinear least-squares problem or options");
    }
    Vector x = initial;
    Vector residual = evaluate_residual(problem, x, 0);
    double norm = residual.stableNorm();
    double damping = options.initial_damping;
    const Eigen::Index m = residual.size();
    Matrix jacobian;
    double jacobian_max = 0.0;
    bool normalize_data = false;
    detail::DampedStepWorkspace workspace;
    for (int iteration = 0; iteration <= options.max_iterations; ++iteration) {
        if (!std::isfinite(norm) || !std::isfinite(damping)) {
            return {x, NumericalStatus::numerical_failure, iteration, norm};
        }
        // A rejected step changes damping, not the linearization point.
        if (!jacobian.size()) {
            try {
                jacobian = evaluate_jacobian(problem, x, residual, options.difference_step);
            } catch (const std::domain_error&) {
                return {x, NumericalStatus::numerical_failure, iteration, norm};
            }
            if (!jacobian.allFinite()) {
                return {x, NumericalStatus::numerical_failure, iteration, norm};
            }
            jacobian_max = jacobian.cwiseAbs().maxCoeff();
            std::optional<bool> converged;
            if (options.gradient_tolerance >= 0x1p-900 && jacobian_max <= 0x1p450 &&
                norm <= 0x1p450) {
                const Vector gradient = jacobian.transpose() * residual;
                if (gradient.allFinite()) {
                    const double magnitude = gradient.lpNorm<Eigen::Infinity>();
                    if (magnitude > options.gradient_tolerance) {
                        converged = false;
                    } else if (ordinary_gradient_certifies_convergence(
                                   magnitude, jacobian_max, residual, options.gradient_tolerance)) {
                        converged = true;
                    }
                }
            }
            if (!converged.has_value()) {
                converged = scaled_gradient_within_tolerance(jacobian, residual,
                                                             options.gradient_tolerance);
            }
            if (!converged.has_value()) {
                return {x, NumericalStatus::numerical_failure, iteration, norm};
            }
            if (*converged) {
                return {x, NumericalStatus::success, iteration, norm};
            }
            // A constant residual row participates in the loss but not the QR solve.
            normalize_data = jacobian_max > 0x1p450 || jacobian_max < 0x1p-450 || norm < 0x1p-450 ||
                             (norm > 0x1p450 && has_large_informative_residual(jacobian, residual));
        }
        if (iteration == options.max_iterations) {
            return {x, NumericalStatus::max_iterations, iteration, norm};
        }
        // Even a finite gradient can accompany a Jacobian whose column-norm
        // calculation would overflow. Keep the range check for the step separate.
        const bool normalize = normalize_data || damping > 0x1p900;
        const Vector step = normalize
                                ? scaled_damped_step(jacobian, residual, jacobian_max, damping, workspace)
                                : detail::damped_step(jacobian, residual, damping, workspace);
        if (step.size() != x.size()) {
            return {x, NumericalStatus::numerical_failure, iteration, norm};
        }
        const Vector trial = x + step;
        if (!step.allFinite() || !trial.allFinite()) {
            damping *= 10;
            continue;
        }
        Vector candidate;
        try {
            candidate = evaluate_residual(problem, trial, m);
        } catch (const NonfiniteEvaluation&) {
            // A differentiated residual may report a nonfinite trial by
            // this typed exception instead of returning NaN. Treat both
            // representations identically, without changing accepted-state
            // Jacobian errors or unrelated callback exceptions.
            candidate = Vector::Constant(m, std::numeric_limits<double>::quiet_NaN());
        }
        const double candidate_norm = candidate.stableNorm();
        if (candidate.allFinite() &&
            detail::norm_decreased(residual, candidate, norm, candidate_norm)) {
            jacobian.resize(0, 0);
            x = trial;
            residual = std::move(candidate);
            norm = candidate_norm;
            damping = std::max(1e-16, damping / 3);
        } else {
            if (step.stableNorm() <= options.step_tolerance * std::max(1.0, x.stableNorm())) {
                return {x, NumericalStatus::tolerance_not_met, iteration, norm};
            }
            damping *= 10;
        }
    }
    return {x, NumericalStatus::max_iterations, options.max_iterations, norm};
}

BoxQuadraticSolver::BoxQuadraticSolver(Matrix hessian, Vector lower, Vector upper)
    : hessian_(std::move(hessian)), lower_(std::move(lower)), upper_(std::move(upper)),
      inverse_step_(0) {
    const Eigen::Index n = hessian_.cols();
    const double inf = std::numeric_limits<double>::infinity();
    if (!n || hessian_.rows() != n || !hessian_.allFinite() || lower_.size() != n ||
        upper_.size() != n || lower_.array().isNaN().any() || upper_.array().isNaN().any() ||
        (lower_.array() > upper_.array()).any() || (lower_.array() == inf).any() ||
        (upper_.array() == -inf).any() || !is_symmetric(hessian_)) {
        throw std::invalid_argument("Invalid box quadratic Hessian or bounds");
    }
    hessian_ = symmetrize(hessian_);
    double smallest, largest;
    if (hessian_.isDiagonal(0.0)) {
        // Exactly separable curvature has known eigenvalues. In particular,
        // diagonal control weights do not need a dense spectral factorization.
        smallest = hessian_.diagonal().minCoeff();
        largest = hessian_.diagonal().maxCoeff();
    } else {
        const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(hessian_, Eigen::EigenvaluesOnly);
        if (spectrum.info() != Eigen::Success || !spectrum.eigenvalues().allFinite()) {
            throw std::runtime_error("Box quadratic spectral factorization failed");
        }
        smallest = spectrum.eigenvalues().minCoeff();
        largest = spectrum.eigenvalues().maxCoeff();
    }
    if (!positive_finite(smallest)) {
        throw std::invalid_argument("The box quadratic Hessian must be positive definite");
    }
    inverse_step_ = 0.5 * largest + 0.5 * smallest;
    if (!positive_finite(1 / inverse_step_)) {
        throw std::runtime_error("Box quadratic step size is unrepresentable");
    }
}

BoxQuadraticResult BoxQuadraticSolver::solve(const Vector& linear_term, const Vector& initial,
                                             const BoxQuadraticOptions& options) const {
    const Eigen::Index n = hessian_.cols();
    if (linear_term.size() != n || !linear_term.allFinite() ||
        (initial.size() && (initial.size() != n || !initial.allFinite())) ||
        options.max_iterations < 1 || !positive_finite(options.gradient_tolerance)) {
        throw std::invalid_argument("Invalid box quadratic linear term, initial point or options");
    }
    Vector x = initial.size() ? initial : Vector::Zero(n).eval();
    x = x.cwiseMax(lower_).cwiseMin(upper_);
    Vector gradient(n);
    Vector next(n);
    for (int iteration = 0;; ++iteration) {
        gradient.noalias() = hessian_ * x;
        gradient += linear_term;
        next = (x - gradient / inverse_step_).cwiseMax(lower_).cwiseMin(upper_);
        // The clipped gradient mapping, evaluated without subtracting nearly
        // equal iterates when projection leaves the step unconstrained.
        double norm = 0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double distance = gradient(i) >= 0 ? x(i) - lower_(i) : upper_(i) - x(i);
            norm = std::max(norm, std::min(std::abs(gradient(i)), inverse_step_ * distance));
        }
        const bool valid = gradient.allFinite() && next.allFinite() && std::isfinite(norm);
        if (!valid || norm <= options.gradient_tolerance || iteration == options.max_iterations) {
            const double objective = x.dot(0.5 * gradient + 0.5 * linear_term);
            if (!valid || !std::isfinite(objective)) {
                return {x, NumericalStatus::numerical_failure, iteration, objective, norm};
            }
            const auto status = norm <= options.gradient_tolerance
                                    ? NumericalStatus::success
                                    : NumericalStatus::max_iterations;
            return {x, status, iteration, objective, norm};
        }
        if (iteration == 0 && hessian_.isDiagonal(0.0)) {
            // Independently minimize each coordinate in its interval. The
            // usual loop still checks the original gradient mapping and
            // objective at the resulting point; a finite candidate alone
            // is not a convergence certificate.
            const Vector separable = (-linear_term.cwiseQuotient(hessian_.diagonal()))
                                         .cwiseMax(lower_).cwiseMin(upper_);
            if (separable.allFinite()) {
                next = separable;
            }
        }
        x.swap(next);
    }
}

BoxQuadraticResult solve_box_quadratic(const BoxQuadraticProblem& problem, const Vector& initial,
                                       const BoxQuadraticOptions& options) {
    return BoxQuadraticSolver(problem.H, problem.lower, problem.upper)
        .solve(problem.g, initial, options);
}

} // namespace control_library

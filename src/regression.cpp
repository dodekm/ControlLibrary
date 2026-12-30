#include <control_library/regression.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

bool exactly_diagonal(const Matrix& covariance) {
    for (Eigen::Index col = 0; col < covariance.cols(); ++col) {
        const auto entries = covariance.col(col).array();
        if ((entries.head(col) != 0.0).any() ||
            (entries.tail(covariance.rows() - col - 1) != 0.0).any()) {
            return false;
        }
    }
    return true;
}

Matrix checked_lower_factor(const Matrix& covariance, const Vector& deviations, const char* name) {

    // Factor in correlation units: one high-variance channel must neither erase
    // a small positive variance nor hide asymmetry in the remaining channels.
    Matrix lower = covariance;
    lower.array().colwise() /= deviations.array();
    lower.array().rowwise() /= deviations.transpose().array();
    if (!lower.allFinite() || (lower - lower.transpose()).cwiseAbs().maxCoeff() > 1e-12)
        throw std::invalid_argument(std::string(name) + " must be symmetric positive definite");

    Eigen::LLT<Eigen::Ref<Matrix>> llt(lower);
    if (llt.info() != Eigen::Success ||
        (lower.diagonal().array().square() <= std::numeric_limits<double>::epsilon()).any())
        throw std::invalid_argument(std::string(name) + " must be numerically positive definite");
    lower.triangularView<Eigen::StrictlyUpper>().setZero();
    lower.array().colwise() *= deviations.array();
    if (!lower.allFinite() || (lower.diagonal().array() <= 0.0).any())
        throw std::invalid_argument(std::string(name) + " cannot be stably factored");
    return lower;
}

void whiten(Eigen::Ref<Matrix> design, Eigen::Ref<Vector> observations,
            const Matrix& covariance, const char* name) {
    if (covariance.rows() != design.rows() || covariance.cols() != design.rows()) {
        throw std::invalid_argument(std::string(name) + " dimensions do not match the data");
    }
    if (!covariance.diagonal().allFinite() || (covariance.diagonal().array() <= 0.0).any()) {
        throw std::invalid_argument(std::string(name) + " must have finite positive variances");
    }
    const Vector deviations = covariance.diagonal().cwiseSqrt();
    // Test both triangles exactly. Tiny raw off-diagonal entries can be
    // substantial correlations in small measurement units.
    if (exactly_diagonal(covariance)) {
        design.array().colwise() /= deviations.array();
        observations.array() /= deviations.array();
    } else {
        const Matrix lower = checked_lower_factor(covariance, deviations, name);
        lower.triangularView<Eigen::Lower>().solveInPlace(design);
        lower.triangularView<Eigen::Lower>().solveInPlace(observations);
    }
    if (!design.allFinite() || !observations.allFinite()) {
        throw std::invalid_argument("Whitening overflowed");
    }
}

void validate_data(const Matrix& x, const Vector& y, double tolerance) {
    if (x.rows() < 1 || x.cols() < 1 || y.size() != x.rows() || !x.allFinite() || !y.allFinite())
        throw std::invalid_argument(
            "Design and observations must be finite and dimensionally valid");
    if (!std::isfinite(tolerance) || tolerance < 0.0 || tolerance >= 1.0)
        throw std::invalid_argument("Relative rank tolerance must be in [0,1)");
}

using ExactSum = detail::QuadraticCostAccumulator;

// For short ordinary-range rows, a binary64 product and its fused error
// form an exact two-component expansion. Grow an exact sum with FastTwoSum
// (larger-magnitude addend first). This keeps precise/noiseless fits fast
// without approximating their residual or changing the rare integer fallback.
std::optional<double> short_exact_residual(const Matrix& design, const Vector& coefficients,
                                           Eigen::Index row, double observation) {
    // At most 63 input components, so the complete expansion fits the
    // fixed buffer. The guarded product exponent leaves all 106 product
    // significand bits representable, including the FMA error. The upper
    // bound and short row also exclude overflow in any expansion transform.
    if (design.cols() > 31 || std::abs(observation) > 0x1p960) return std::nullopt;
    std::array<double,64> partials;
    std::size_t used = 0;
    const auto add = [&](double value) {
        if (value == 0.0) return;
        std::size_t kept = 0;
        for (std::size_t i = 0; i < used; ++i) {
            double previous = partials[i];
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
        const double a = design(row,j), b = coefficients(j);
        if (a == 0.0 || b == 0.0) continue;
        const double product = -a * b;
        if (!(std::abs(product) >= 0x1p-960 && std::abs(product) <= 0x1p960))
            return std::nullopt;
        const double remainder = std::fma(-a, b, -product);
        add(product);
        add(remainder);
    }
    if (used == 0) return 0.0;
    if (used == 1) return partials[0];
    if (used == 2) return partials[0] + partials[1];
    // More than two parts need a single final rounding; use the existing
    // exact accumulator on the (usually much shorter) binary expansion.
    ExactSum sum;
    const auto one = ExactSum::split(1.0);
    for (std::size_t i = 0; i < used; ++i)
        sum.add(ExactSum::split(partials[i]), one, 1.0, false);
    return sum.finish();
}

// Residuals are diagnostics of the *returned* physical coefficients, not a
// second fit of the whitened/projected system. A conservative error bound
// retains the ordinary Eigen reduction and repairs only suspicious rows.
Vector original_residual(const Matrix& design, const Vector& observations,
                         const Vector& coefficients) {
    Vector residual = observations - design * coefficients;
    if (!coefficients.allFinite()) return residual;
    const double coefficient_peak = coefficients.cwiseAbs().maxCoeff();
    if (coefficient_peak == 0.0) return observations;
    const double count = static_cast<double>(design.cols()) + 1.0;
    const double factor = (8.0 * std::numeric_limits<double>::epsilon() * count) * count;
    const double floor = 8.0 * count * std::numeric_limits<double>::denorm_min();
    const auto cutoff = [factor,floor](double peak) { return factor * peak + floor; };
    const double global = cutoff(std::max(observations.cwiseAbs().maxCoeff(),
                                        coefficient_peak * design.cwiseAbs().maxCoeff()));
    if ((residual.array().isFinite() && (residual.array().abs() > global)).all()) return residual;
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        double& value = residual(i);
        if (std::isfinite(value) && std::abs(value) > global) continue;
        double peak = std::abs(observations(i));
        Eigen::Index active = 0, single = 0;
        bool unusual = false;
        for (Eigen::Index j = 0; j < design.cols(); ++j) {
            if (design(i,j) == 0.0 || coefficients(j) == 0.0) continue;
            ++active; single = j;
            const double term = std::abs(design(i,j) * coefficients(j));
            peak = std::max(peak, term);
            unusual = unusual || !std::isfinite(term) || term < std::numeric_limits<double>::min();
        }
        if (active == 0) { value = observations(i); continue; }
        if (!unusual && std::isfinite(value) && std::abs(value) > cutoff(peak)) continue;
        if (active == 1) {
            // Single active product and its subtraction have a fused exact
            // rounding, without allocating an exact multi-product sum.
            value = std::fma(-design(i,single), coefficients(single), observations(i));
            continue;
        }
        if (auto expanded = short_exact_residual(design, coefficients, i, observations(i))) {
            value = *expanded;
            continue;
        }
        ExactSum sum;
        if (observations(i) != 0.0)
            sum.add(ExactSum::split(observations(i)), ExactSum::split(1.0), 1.0, false);
        for (Eigen::Index j = 0; j < design.cols(); ++j)
            if (design(i,j) != 0.0 && coefficients(j) != 0.0)
                sum.add(ExactSum::split(design(i,j)), ExactSum::split(coefficients(j)), -1.0, false);
        value = sum.finish();
    }
    return residual;
}

// The physical coefficient covariance is the Gram matrix of an inverse
// singular-value factor. Individual squared entries can round to zero even
// when their sum rounds to a positive subnormal variance. Recover that row
// and its cross-covariances directly from the represented factor, while
// leaving the ordinary dense Gram path unchanged.
void covariance_from_factor(const Matrix& factor, Matrix& covariance) {
    covariance.noalias() = factor * factor.transpose();
    constexpr double tiny_limit = 2.0 * std::numeric_limits<double>::min();
    if (covariance.diagonal().allFinite() && (covariance.diagonal().array() > tiny_limit).all()) return;
    if (!factor.allFinite()) return;
    std::vector<unsigned char> fragile(static_cast<std::size_t>(factor.rows()));
    for (Eigen::Index i = 0; i < factor.rows(); ++i)
        fragile[static_cast<std::size_t>(i)] = !std::isfinite(covariance(i,i)) || covariance(i,i) <= tiny_limit;
    for (Eigen::Index j = 0; j < factor.rows(); ++j) {
        for (Eigen::Index i = 0; i <= j; ++i) {
            if (!fragile[static_cast<std::size_t>(i)] && !fragile[static_cast<std::size_t>(j)]) continue;
            ExactSum sum;
            for (Eigen::Index k = 0; k < factor.cols(); ++k) {
                if (factor(i,k) != 0.0 && factor(j,k) != 0.0)
                    sum.add(ExactSum::split(factor(i,k)), ExactSum::split(factor(j,k)), 1.0, false);
            }
            covariance(i,j) = covariance(j,i) = sum.finish();
        }
    }
}

// Binary products and their sum are accumulated without rounding until a
// scaled result is requested. In particular a nonzero cross moment that
// would be rounded to zero in double is NOT a certificate of orthogonality.
ExactSum::Scaled exact_dot(const Eigen::Ref<const Vector>& left,
                           const Eigen::Ref<const Vector>& right) {
    ExactSum sum;
    for (Eigen::Index i = 0; i < left.size(); ++i)
        if (left(i) != 0.0 && right(i) != 0.0)
            sum.add(ExactSum::split(left(i)), ExactSum::split(right(i)), 1.0, false);
    return sum.finish_scaled();
}

bool disjoint_column_support(const Matrix& a) {
    for (Eigen::Index i = 0; i < a.rows(); ++i) {
        bool found = false;
        for (Eigen::Index j = 0; j < a.cols(); ++j) {
            if (a(i,j) == 0.0) continue;
            if (found) return false;
            found = true;
        }
    }
    return true;
}

double norm_from_square(ExactSum::Scaled square) {
    int exponent = square.exponent;
    double fraction = square.fraction;
    if (exponent % 2 != 0) {
        --exponent;
        fraction *= 2.0;
    }
    return std::scalbn(std::sqrt(fraction), exponent / 2);
}

// A globally scaled tall QR can square a tiny column norm to zero before
// JacobiSVD sees that direction. When columns are *exactly* orthogonal,
// the singular modes are the original coordinate axes, so independent
// scalar divisions give the physical truncated SVD solution and covariance.
// This also avoids mixing a large unrelated residual into a weak direction
// through a Householder projection. Never infer orthogonality merely from
// a rounded Gram product, or replace a general correlated fit by this path.
std::optional<LinearRegressionResult> solve_extreme_orthogonal(
    const Matrix& a, const Vector& b, double tolerance,
    const Matrix& design, const Vector& observations) {
    if (a.rows() <= a.cols() || a.cols() < 2) return std::nullopt;
    const Vector maxima = a.cwiseAbs().colwise().maxCoeff().transpose();
    const double largest = maxima.maxCoeff();
    double smallest = std::numeric_limits<double>::infinity();
    for (Eigen::Index j = 0; j < a.cols(); ++j)
        if (maxima(j) > 0.0) smallest = std::min(smallest, maxima(j));
    if (largest == 0.0 || smallest / largest >= 0x1p-511)
        return std::nullopt;
    // Disjoint support is a cheap exact proof. Otherwise use a signed exact
    // dot-product certificate for every pair (stop on the first nonzero).
    if (!disjoint_column_support(a)) {
        for (Eigen::Index j = 0; j < a.cols(); ++j)
            for (Eigen::Index k = 0; k < j; ++k)
                if (maxima(j) > 0.0 && maxima(k) > 0.0 && exact_dot(a.col(j),a.col(k)).fraction != 0.0)
                    return std::nullopt;
    }

    const Eigen::Index n = a.cols();
    Vector singular(n);
    std::vector<ExactSum::Scaled> squares(static_cast<std::size_t>(n));
    for (Eigen::Index j = 0; j < n; ++j) {
        squares[static_cast<std::size_t>(j)] = exact_dot(a.col(j),a.col(j));
        singular(j) = norm_from_square(squares[static_cast<std::size_t>(j)]);
    }
    if (!singular.allFinite()) return std::nullopt;
    // Same physical cutoff semantics as Eigen's SVD rank(), including its
    // positive normal floor and equality at the threshold. No tolerance is
    // applied in the column-normalized coordinates.
    const double cutoff = std::max(singular.maxCoeff()*tolerance,std::numeric_limits<double>::min());
    LinearRegressionResult result;
    result.coefficients = Vector::Zero(n);
    for (Eigen::Index j = 0; j < n; ++j) {
        if (singular(j) < cutoff) continue;
        ++result.rank;
        const auto numerator = exact_dot(a.col(j),b);
        const auto denominator = squares[static_cast<std::size_t>(j)];
        if (numerator.fraction != 0.0)
            result.coefficients(j) = std::scalbn(numerator.fraction / denominator.fraction,
                                                numerator.exponent - denominator.exponent);
    }
    result.residual = original_residual(design, observations, result.coefficients);
    if (!result.coefficients.allFinite() || !result.residual.allFinite())
        throw std::runtime_error("Regression result is nonfinite");
    if (result.rank == n) {
        result.coefficient_covariance = Matrix::Zero(n,n);
        for (Eigen::Index j = 0; j < n; ++j) {
            const auto denominator = squares[static_cast<std::size_t>(j)];
            result.coefficient_covariance(j,j) = std::scalbn(1.0 / denominator.fraction,-denominator.exponent);
        }
        if (!result.coefficient_covariance.allFinite() ||
            (result.coefficient_covariance.diagonal().array() <= 0.0).any()) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Coefficient covariance is not representable";
        }
    } else {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Design matrix is rank deficient; covariance is unavailable";
    }
    if (!result.complete())
        result.coefficient_covariance.setConstant(n,n,std::numeric_limits<double>::quiet_NaN());
    return result;
}

LinearRegressionResult solve_svd(const Matrix& a, const Vector& b, double tolerance,
                                 const Matrix& design, const Vector& observations) {
    if (auto independent = solve_extreme_orthogonal(a,b,tolerance,design,observations))
        return std::move(*independent);
    Eigen::JacobiSVD<Matrix> svd(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("Regression SVD failed");
    svd.setThreshold(tolerance);
    LinearRegressionResult result;
    result.rank = svd.rank();
    // Only AFTER whitening, an exactly zero design row contributes a
    // constant to this represented least-squares objective. Exclude its
    // response from the rounded left-basis projection, preserving the
    // original-data residual and all raw/whitened covariance coupling.
    // Allocate a copy only when a nonzero constant observation is present.
    Vector informative;
    for (Eigen::Index i = 0; i < a.rows(); ++i) {
        if (b(i) != 0.0 && a(i, 0) == 0.0 && (a.row(i).array() == 0.0).all()) {
            if (informative.size() == 0) informative = b;
            informative(i) = 0.0;
        }
    }
    if (informative.size() != 0)
        result.coefficients = svd.solve(informative);
    else
        result.coefficients = svd.solve(b);
    // Report observation errors in the caller's units, without the prior block.
    result.residual = original_residual(design, observations, result.coefficients);
    const Eigen::Index n = a.cols();
    if (result.rank == n) {
        const Matrix scaled_v =
            svd.matrixV() * svd.singularValues().head(n).cwiseInverse().asDiagonal();
        covariance_from_factor(scaled_v, result.coefficient_covariance);
        if (!result.coefficient_covariance.allFinite() ||
            (result.coefficient_covariance.diagonal().array() <= 0.0).any()) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Coefficient covariance is not representable";
        }
    } else {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Design matrix is rank deficient; covariance is unavailable";
    }
    if (!result.complete())
        result.coefficient_covariance.setConstant(n, n, std::numeric_limits<double>::quiet_NaN());
    if (!result.coefficients.allFinite() || !result.residual.allFinite())
        throw std::runtime_error("Regression result is nonfinite");
    return result;
}

// A computed orthonormal instrument basis has rounding error. When its
// projection is near numerical zero, certify exact absence of instrument
// relevance using the original binary64 moment products. A genuinely
// nonzero (even very weak) instrument moment is never zeroed by this screen.
void remove_exact_zero_projection(const Matrix& instruments,
                                  Eigen::Ref<const Vector> original,
                                  Eigen::Ref<Vector> projected, double resolution) {
    const double magnitude = original.cwiseAbs().maxCoeff();
    if (magnitude == 0.0) {
        projected.setZero();
        return;
    }
    if (projected.cwiseAbs().maxCoeff() / magnitude > resolution) {
        return;
    }
    using ExactSum = detail::QuadraticCostAccumulator;
    for (Eigen::Index j = 0; j < instruments.cols(); ++j) {
        ExactSum moment;
        for (Eigen::Index i = 0; i < instruments.rows(); ++i) {
            if (instruments(i, j) != 0.0 && original(i) != 0.0) {
                moment.add(ExactSum::split(instruments(i, j)),
                           ExactSum::split(original(i)), 1.0, false);
            }
        }
        // Keep the exponent-separated result: an exact moment might be
        // nonzero even when it would round to zero in ordinary double units.
        if (moment.finish_scaled().fraction != 0.0) {
            return;
        }
    }
    projected.setZero();
}

// Single original instrument and regressor are exactly identified whenever
// z^T x is nonzero and the projected singular value meets the existing rank
// rule. Reconstruct the represented scalar moments in original coordinates:
// the rounded normalized SVD vector can otherwise turn a small nonzero
// moment into an order-dependent coefficient and uncertainty estimate.
struct ScalarMomentReplay {
    double projected_design;
    double projected_observation;
    double coefficient;
};

bool odd_ratio_significand(double value) {
    const double magnitude=std::abs(value);
    if (magnitude<std::numeric_limits<double>::min())
        return (static_cast<std::uint64_t>(magnitude/std::numeric_limits<double>::denorm_min())&1U)!=0;
    int exponent=0;
    const double fraction=std::frexp(magnitude,&exponent);
    return (static_cast<std::uint64_t>(std::scalbn(fraction,std::numeric_limits<double>::digits))&1U)!=0;
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold,gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
ScalarMomentReplay replay_scalar_instrument_moments(const Matrix& instruments,
        const Matrix& design,const Vector& observations,double orientation) {
    ExactSum mass,numerator,norm_square;
    for (Eigen::Index i=0;i<observations.size();++i) {
        const double z=instruments(i,0);
        if(z==0.0) continue;
        const auto factor=ExactSum::split(z);
        norm_square.add(factor,factor,1.0,false);
        if(design(i,0)!=0.0)mass.add(factor,ExactSum::split(design(i,0)),1.0,false);
        if(observations(i)!=0.0)numerator.add(factor,ExactSum::split(observations(i)),1.0,false);
    }
    const auto denominator=mass.finish_scaled();
    auto numerator_copy=numerator;
    const auto response=numerator_copy.finish_scaled();
    auto square=norm_square.finish_scaled();
    if (!(square.fraction>0.0))
        throw std::runtime_error("Scalar instrument normalization failed");
    if(square.exponent%2!=0){square.fraction*=2.0;--square.exponent;}
    const double norm_fraction=std::sqrt(square.fraction);
    const auto project=[&](ExactSum::Scaled value) {
        if(value.fraction==0.0)return 0.0;
        return std::scalbn(orientation*value.fraction/norm_fraction,value.exponent-square.exponent/2);
    };
    ScalarMomentReplay result{project(denominator),project(response),0.0};
    if (!std::isfinite(result.projected_design)||!std::isfinite(result.projected_observation))
        throw std::runtime_error("Scalar instrument projection is not representable");
    // Retain zero/truncated-rank behavior. A scalar projected SVD uses its
    // existing positive normal floor (tolerance<1) for the sole direction.
    if (std::abs(result.projected_design)<std::numeric_limits<double>::min() ||response.fraction==0.0)
        return result;
    const double sign=std::copysign(1.0,denominator.fraction);
    const double inf=std::numeric_limits<double>::infinity(),maximum=std::numeric_limits<double>::max();
    const double end_gap=std::scalbn(1.0,std::numeric_limits<double>::max_exponent-
                                       std::numeric_limits<double>::digits);
    double q=std::scalbn(response.fraction/denominator.fraction,response.exponent-denominator.exponent);
    if (!std::isfinite(q))q=std::copysign(maximum,q);
    // The scaled quotient is an approximation. Compare adjacent binary64
    // midpoints against the exact represented z^T y - midpoint*z^T x,
    // including signed zero/subnormal and finite/infinite boundaries. Each
    // accumulator term is a product of at most three represented factors;
    // the half weight keeps an unrepresentable midpoint in exact units.
    for (int attempt=0;attempt<8;++attempt) {
        const double up=std::nextafter(q,inf),down=std::nextafter(q,-inf);
        auto compare=[&](double gap) {
            auto difference=numerator;
            for(Eigen::Index i=0;i<observations.size();++i) {
                if(instruments(i,0)==0.0||design(i,0)==0.0)continue;
                const auto z=ExactSum::split(instruments(i,0)),x=ExactSum::split(design(i,0));
                if(q!=0.0)difference.add(z,x,-q,false);
                if(gap!=0.0)difference.add(z,x,-gap,true);
            }
            return sign*difference.finish_scaled().fraction;
        };
        const bool odd=odd_ratio_significand(q);
        const double above=compare(std::isfinite(up)?up-q:end_gap);
        if(above>0.0||(above==0.0&&odd)) {
            if(!std::isfinite(up))throw std::runtime_error("Scalar instrumental coefficient is not representable");
            q=up;continue;
        }
        const double below=compare(std::isfinite(down)?down-q:-end_gap);
        if(below<0.0||(below==0.0&&odd)) {
            if(!std::isfinite(down))throw std::runtime_error("Scalar instrumental coefficient is not representable");
            q=down;continue;
        }
        result.coefficient=q;return result;
    }
    throw std::runtime_error("Scalar instrumental coefficient could not be rounded");
}

// Only the subnormal estimated-variance boundary needs this expensive
// exact positive ratio. Certify the rounding of the exact unfinished
// numerator divided by an exact positive denominator supplied as products.
// A rounded zero for nonzero residuals remains unavailable, not an exact fit.
template<class AddDenominator>
double round_positive_uncertainty_ratio(const ExactSum& numerator,double q,AddDenominator add) {
    const double inf=std::numeric_limits<double>::infinity(),maximum=std::numeric_limits<double>::max();
    const double end_gap=std::scalbn(1.0,std::numeric_limits<double>::max_exponent-
                                       std::numeric_limits<double>::digits);
    if(!std::isfinite(q))q=maximum;
    for(int attempt=0;attempt<8;++attempt) {
        const double up=std::nextafter(q,inf),down=std::nextafter(q,-inf);
        const bool odd=odd_ratio_significand(q);
        const auto compare=[&](double gap) {
            auto difference=numerator;
            if(q!=0.0)add(difference,-q,false);
            if(gap!=0.0)add(difference,-gap,true);
            return difference.finish_scaled().fraction;
        };
        const double above=compare(std::isfinite(up)?up-q:end_gap);
        if(above>0.0||(above==0.0&&odd)) {
            if(!std::isfinite(up))return inf;
            q=up;continue;
        }
        const double below=compare(std::isfinite(down)?down-q:-end_gap);
        if(below<0.0||(below==0.0&&odd)) {
            q=down;continue;
        }
        return q;
    }
    return std::numeric_limits<double>::quiet_NaN();
}
struct TinyEstimatedVariance {
    double variance;
    double deviation; // unrounded variance scale, not sqrt(displayed variance)
    std::optional<double> scalar_covariance;
};

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold,gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
TinyEstimatedVariance replay_tiny_estimated_variance(const Vector& residual,Eigen::Index dof,
                                                    std::optional<double> singular) {
    ExactSum sum;
    for(Eigen::Index i=0;i<residual.size();++i)if(residual(i)!=0.0) {
        const auto factor=ExactSum::split(residual(i));sum.add(factor,factor,1.0,false);
    }
    auto copy=sum;
    const auto square=copy.finish_scaled();
    // Split the actual integer count into two binary64-exact pieces, even
    // if a conversion of the whole theoretical Eigen::Index would round.
    const auto count=static_cast<std::uint64_t>(dof);
    const std::array<double,2> count_parts{std::scalbn(static_cast<double>(count>>32),32),
                                          static_cast<double>(count&0xffffffffULL)};
    const auto add_count=[&](ExactSum& diff,double value,bool half) {
        for(double part:count_parts)if(part!=0.0)
            diff.add(ExactSum::split(value),ExactSum::split(part),1.0,half);
    };
    const double fraction=square.fraction/static_cast<double>(dof);
    TinyEstimatedVariance out{round_positive_uncertainty_ratio(sum,std::scalbn(fraction,square.exponent),add_count),0.0,std::nullopt};
    if(!(out.variance>0.0)||!std::isfinite(out.variance))return out;
    int exponent=square.exponent;
    double magnitude=fraction;
    if(exponent%2!=0){magnitude*=2.0;--exponent;}
    out.deviation=std::scalbn(std::sqrt(magnitude),exponent/2);
    if(singular) {
        // For one fitted coefficient, its physical variance is SSE/(dof*s²)
        // for the represented projected singular s. Do not square a rounded
        // deviation or substitute the rounded subnormal displayed variance.
        // An exact two-term product of the normal singular mantissa retains
        // every bit of s²; attach the binary exponent only inside the exact
        // products with the integer count and the test midpoint.
        int e=0;const double sm=std::frexp(*singular,&e),p=sm*sm,tail=std::fma(sm,sm,-p);
        const auto add_scalar_denominator=[&](ExactSum& diff,double value,bool half) {
            for(double term:{p,tail})if(term!=0.0) {
                auto factor=ExactSum::split(term);factor.exponent+=2*e;
                for(double part:count_parts)if(part!=0.0)
                    diff.add(ExactSum::split(value),factor,part,half);
            }
        };
        out.scalar_covariance=round_positive_uncertainty_ratio(sum,
            std::scalbn(fraction/p,square.exponent-2*e),add_scalar_denominator);
    }
    return out;
}

} // namespace

LinearRegressionResult generalized_least_squares(const Matrix& design, const Vector& observations,
                                                 const Matrix& observation_covariance,
                                                 double relative_rank_tolerance) {
    validate_data(design, observations, relative_rank_tolerance);
    Matrix whitened_design = design;
    Vector whitened_observations = observations;
    whiten(whitened_design, whitened_observations, observation_covariance,
           "Observation covariance");
    return solve_svd(whitened_design, whitened_observations, relative_rank_tolerance, design,
                     observations);
}

LinearRegressionResult bayesian_linear_regression(const Matrix& design, const Vector& observations,
                                                  const Matrix& observation_covariance,
                                                  const Vector& prior_mean,
                                                  const Matrix& prior_covariance,
                                                  double relative_rank_tolerance) {
    validate_data(design, observations, relative_rank_tolerance);
    const Eigen::Index n = design.cols();
    if (prior_mean.size() != n || !prior_mean.allFinite())
        throw std::invalid_argument("Prior mean must be finite and match parameter dimension");
    const Eigen::Index m = design.rows();
    Matrix augmented(m + n, n);
    augmented.topRows(m) = design;
    augmented.bottomRows(n).setIdentity();
    Vector rhs(m + n);
    rhs.head(m) = observations;
    rhs.tail(n) = prior_mean;
    whiten(augmented.topRows(m), rhs.head(m), observation_covariance, "Observation covariance");
    whiten(augmented.bottomRows(n), rhs.tail(n), prior_covariance, "Prior covariance");
    return solve_svd(augmented, rhs, relative_rank_tolerance, design, observations);
}

TwoStageLeastSquaresResult
two_stage_least_squares(const Matrix& design, const Vector& observations,
                        const Matrix& instruments, const TwoStageLeastSquaresOptions& options) {
    validate_data(design, observations, options.relative_rank_tolerance);
    if (instruments.rows() != design.rows() || instruments.cols() <= 0 ||
        !instruments.allFinite()) {
        throw std::invalid_argument("Instruments must be finite and aligned with the observations");
    }
    if (!std::isfinite(options.instrument_rank_tolerance) ||
        options.instrument_rank_tolerance < 0.0 || options.instrument_rank_tolerance >= 1.0) {
        throw std::invalid_argument("Relative instrument rank tolerance must be in [0,1)");
    }
    if (options.observation_variance &&
        (!std::isfinite(*options.observation_variance) || *options.observation_variance <= 0.0)) {
        throw std::invalid_argument("Known homoscedastic observation variance must be positive");
    }

    // Nonzero instrument column scaling leaves the exact instrument space
    // unchanged and allows the numerical cutoff to be chosen in comparable
    // units. Use division rather than a potentially unrepresentable reciprocal.
    Matrix normalized = instruments;
    for (Eigen::Index j = 0; j < instruments.cols(); ++j) {
        const double magnitude = instruments.col(j).cwiseAbs().maxCoeff();
        if (magnitude == 0.0) {
            continue;
        }
        for (Eigen::Index i = 0; i < instruments.rows(); ++i) {
            normalized(i, j) = instruments(i, j) / magnitude;
            if (instruments(i, j) != 0.0 && normalized(i, j) == 0.0) {
                throw std::runtime_error("Instrument column normalization lost a nonzero entry");
            }
        }
    }

    Eigen::JacobiSVD<Matrix> instrument_svd(normalized, Eigen::ComputeThinU);
    if (instrument_svd.info() != Eigen::Success || !instrument_svd.singularValues().allFinite()) {
        throw std::runtime_error("Instrument space SVD failed");
    }
    instrument_svd.setThreshold(options.instrument_rank_tolerance);

    TwoStageLeastSquaresResult result;
    result.instrument_rank = instrument_svd.rank();
    result.instrument_singular_values = instrument_svd.singularValues();
    if (options.observation_variance) {
        result.observation_variance = *options.observation_variance;
    }
    auto& fit = result.regression;
    const Eigen::Index n = design.cols();
    const auto unavailable = [&](const char* reason) {
        fit.status = NumericalStatus::numerical_failure;
        fit.message = reason;
        fit.coefficient_covariance.setConstant(n, n, std::numeric_limits<double>::quiet_NaN());
    };
    if (result.instrument_rank == 0) {
        fit.coefficients = Vector::Zero(n);
        fit.residual = observations;
        unavailable("No retained instrument directions");
        return result;
    }

    // Projection onto an orthonormal basis is enough: a full N-by-N
    // projection or first-stage normal equations are not needed.
    const auto basis = instrument_svd.matrixU().leftCols(result.instrument_rank);
    Matrix projected_design = basis.transpose() * design;
    Vector projected_observations = basis.transpose() * observations;
    if (!projected_design.allFinite() || !projected_observations.allFinite()) {
        throw std::runtime_error("Instrument projection is not representable");
    }
    // Screen for possible projection roundoff at the scale of a dot product
    // and an SVD. The threshold only selects which exact zero checks to run;
    // it does not discard any direction with a nonzero raw instrument moment.
    const double projection_resolution =
        8.0 * std::numeric_limits<double>::epsilon() *
        static_cast<double>(std::max(instruments.rows(), instruments.cols())) *
        std::sqrt(static_cast<double>(instruments.rows()));
    std::optional<double> scalar_coefficient;
    if(n==1 && instruments.cols()==1 && result.instrument_rank==1) {
        // Same inexpensive resolution screen as the existing generic
        // exact-zero projection check, but reuse the scan for a coherent
        // replay of both scalar moments when either direction is fragile.
        const double x_peak=design.col(0).cwiseAbs().maxCoeff();
        const double y_peak=observations.cwiseAbs().maxCoeff();
        if(x_peak==0.0)projected_design.setZero();
        if(y_peak==0.0)projected_observations.setZero();
        if((x_peak!=0.0&&std::abs(projected_design(0,0))/x_peak<=projection_resolution)||
           (y_peak!=0.0&&std::abs(projected_observations(0))/y_peak<=projection_resolution)) {
            Eigen::Index pivot=0;
            (void)instruments.col(0).cwiseAbs().maxCoeff(&pivot);
            const double orientation=std::signbit(instruments(pivot,0))==std::signbit(basis(pivot,0))?1.0:-1.0;
            const auto replay=replay_scalar_instrument_moments(instruments,design,observations,orientation);
            projected_design(0,0)=replay.projected_design;
            projected_observations(0)=replay.projected_observation;
            scalar_coefficient=replay.coefficient;
        }
    } else {
        for (Eigen::Index j = 0; j < n; ++j) {
            remove_exact_zero_projection(instruments, design.col(j), projected_design.col(j),
                                         projection_resolution);
        }
        remove_exact_zero_projection(instruments, observations, projected_observations,
                                     projection_resolution);
    }
    Eigen::JacobiSVD<Matrix> projected_svd(projected_design,
                                          Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (projected_svd.info() != Eigen::Success || !projected_svd.singularValues().allFinite()) {
        throw std::runtime_error("Projected regressor SVD failed");
    }
    projected_svd.setThreshold(options.relative_rank_tolerance);
    result.projected_singular_values = projected_svd.singularValues();
    fit.rank = projected_svd.rank();
    fit.coefficients = projected_svd.solve(projected_observations);
    if(scalar_coefficient&&fit.rank==1)fit.coefficients(0)=*scalar_coefficient;
    fit.residual = original_residual(design, observations, fit.coefficients);
    if (!fit.coefficients.allFinite() || !fit.residual.allFinite()) {
        throw std::runtime_error("Instrumental-variable regression result is nonfinite");
    }
    if (fit.rank < n) {
        unavailable("Projected regressor is rank deficient; coefficients are underidentified");
        return result;
    }

    double deviation = 0.0;
    std::optional<double> exact_tiny_scalar_covariance;
    if (options.observation_variance) {
        deviation = std::sqrt(*options.observation_variance);
    } else {
        const Eigen::Index dof = observations.size() - n;
        if (dof <= 0) {
            unavailable("No residual degrees of freedom to estimate observation variance");
            return result;
        }
        // Use the structural residual y-Xb, not the residual of the
        // projected system (which may be zero even under endogeneity).
        deviation = fit.residual.stableNorm() / std::sqrt(static_cast<double>(dof));
        double variance = deviation * deviation;
        if(variance<4.0*std::numeric_limits<double>::min() &&
           (variance!=0.0||!fit.residual.isZero(0.0))) {
            const auto replay=replay_tiny_estimated_variance(fit.residual,dof,
                n==1?std::optional<double>(result.projected_singular_values(0)):std::nullopt);
            variance=replay.variance;
            deviation=replay.deviation;
            exact_tiny_scalar_covariance=replay.scalar_covariance;
        }
        if (!std::isfinite(variance) || (variance == 0.0 && !fit.residual.isZero(0.0))) {
            unavailable("Estimated observation variance is not representable");
            return result;
        }
        result.observation_variance = variance;
        result.observation_variance_estimated = true;
        if (variance == 0.0) {
            // An exact structural fit yields a zero variance estimate.
            fit.coefficient_covariance.setZero(n, n);
            return result;
        }
    }

    if(exact_tiny_scalar_covariance) {
        const double variance=*exact_tiny_scalar_covariance;
        if(!std::isfinite(variance)||!(variance>0.0)) {
            unavailable("Coefficient covariance is not representable");
            return result;
        }
        fit.coefficient_covariance=Matrix::Constant(1,1,variance);
        return result;
    }

    // Scale the singular-vector factor by the standard deviation before
    // forming the Gram matrix. A unit-variance inverse Gram matrix may be
    // unrepresentable even when the covariance in physical units is finite.
    Matrix factor = projected_svd.matrixV();
    for (Eigen::Index j = 0; j < n; ++j) {
        factor.col(j) *= deviation / result.projected_singular_values(j);
    }
    if (!factor.allFinite()) {
        unavailable("Coefficient covariance is not representable");
        return result;
    }
    covariance_from_factor(factor, fit.coefficient_covariance);
    if (!fit.coefficient_covariance.allFinite() ||
        (fit.coefficient_covariance.diagonal().array() <= 0.0).any()) {
        unavailable("Coefficient covariance is not representable");
    }
    return result;
}

} // namespace control_library

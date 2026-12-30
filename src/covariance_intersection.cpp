#include <control_library/covariance_intersection.hpp>
#include <control_library/scalar_optimization.hpp>
#include "quadratic_cost_accumulator.hpp"
#include "covariance_boundary.hpp"
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
using Index = Eigen::Index;
using ExactSum = detail::QuadraticCostAccumulator;
constexpr double ln2 = 0.693147180559945309417232121458176568;

// Keep very large precisions and tiny relative weights out of the binary64
// exponent window until the final operation. Fractions are positive/normalized
// except the single zero representation.
struct Positive {
    double fraction{};
    int exponent{};
};
Positive split_positive(double value) {
    int exponent = 0;
    const double fraction = std::frexp(value, &exponent);
    return {fraction, exponent};
}
Positive normalize(double fraction, int exponent) {
    int offset = 0;
    const double normalized = std::frexp(fraction, &offset);
    return {normalized, normalized == 0 ? 0 : exponent + offset};
}
Positive divide(Positive a, Positive b) {
    if (a.fraction == 0.0) return {};
    return normalize(a.fraction / b.fraction, a.exponent - b.exponent);
}
Positive multiply(Positive a, Positive b) {
    if (a.fraction == 0.0 || b.fraction == 0.0) return {};
    return normalize(a.fraction * b.fraction, a.exponent + b.exponent);
}
Positive add(Positive a, Positive b) {
    if (a.fraction == 0.0) return b;
    if (b.fraction == 0.0) return a;
    if (a.exponent < b.exponent) std::swap(a, b);
    return normalize(a.fraction + std::scalbn(b.fraction, b.exponent - a.exponent), a.exponent);
}
double log_positive(Positive value) {
    return std::log(value.fraction) + static_cast<double>(value.exponent) * ln2;
}
double log_ratio(Positive a, Positive b) {
    return std::log(a.fraction / b.fraction) + static_cast<double>(a.exponent - b.exponent) * ln2;
}
double to_double(Positive value) { return std::scalbn(value.fraction, value.exponent); }

struct Factor {
    Vector root;
    Matrix correlation_lower;
    bool diagonal{};
    double logdet{};
    Positive trace;
};

// Correlation scaling avoids raw covariance inverses and protects each unit
// independently, even if diagonal entries span the binary64 exponent range.
Factor factor_covariance(const Matrix& covariance, Index n) {
    if (covariance.rows() != n || covariance.cols() != n || !covariance.allFinite() ||
        (covariance.diagonal().array() <= 0.0).any())
        throw std::invalid_argument("CI requires finite positive-definite covariance matrices matching the state");
    Factor result;
    result.root = covariance.diagonal().cwiseSqrt();
    result.diagonal = covariance.isDiagonal(0.0);
    result.correlation_lower = Matrix::Identity(n, n);
    for (Index i = 0; i < n; ++i) {
        result.logdet += log_positive(split_positive(covariance(i, i)));
        result.trace = add(result.trace, split_positive(covariance(i, i)));
    }
    if (result.diagonal) return result;
    Matrix corr = Matrix::Identity(n, n);
    constexpr double symmetry_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    for (Index j = 0; j < n; ++j) {
        for (Index i = j + 1; i < n; ++i) {
            const Positive scale = multiply(split_positive(result.root(i)), split_positive(result.root(j)));
            const auto scaled = [&](double value) {
                return std::copysign(to_double(divide(split_positive(std::abs(value)), scale)), value);
            };
            const double a = scaled(covariance(i, j)), b = scaled(covariance(j, i));
            if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a) > 1.0 + symmetry_tolerance ||
                std::abs(b) > 1.0 + symmetry_tolerance || std::abs(a - b) > symmetry_tolerance)
                throw std::invalid_argument("CI covariance must be symmetric and positive definite in correlation units");
            corr(i, j) = corr(j, i) = a == b ? a : 0.5 * a + 0.5 * b;
        }
    }
    const Eigen::LLT<Matrix> cholesky(corr);
    if (cholesky.info() != Eigen::Success)
        throw std::invalid_argument("CI covariance must be strictly positive definite");
    // Individually rounded correlation units can falsely make an exactly
    // singular original covariance appear strictly SPD. For exact symmetric
    // 2/3-coordinate inputs, screen the normalized leading minors before
    // trusting a positive LLT. The polynomial screen uses only unit-scale
    // quantities; its generous absolute margin covers normal rounding in
    // correlations and the few products/sums. The existing shared exact
    // Sylvester-minor proof decides close cases in the original binary units.
    if (n == 2 || n == 3) {
        constexpr double guard = 256.0 * std::numeric_limits<double>::epsilon();
        const double a = corr(1, 0);
        bool unresolved = 1.0 - a * a <= guard;
        if (n == 3) {
            const double b = corr(2, 0), c = corr(2, 1);
            unresolved = unresolved || 1.0 + 2.0 * a * b * c - a * a - b * b - c * c <= guard;
        }
        if (unresolved && covariance == covariance.transpose()) {
            // No whitening is requested: zero RHS columns run only the
            // determinant certificate. Preserve the existing LLT factor on
            // positive exact minors. This is not a dense SPD reconstruction.
            Matrix no_rhs(n, 0);
            try {
                detail::covariance_boundary::exact_small_covariance_whitening(covariance, no_rhs);
            } catch (const std::invalid_argument&) {
                throw std::invalid_argument("CI covariance must have strictly positive exact principal minors");
            }
        }
    }
    result.correlation_lower = cholesky.matrixL();
    for (Index i = 0; i < n; ++i)
        result.logdet += 2.0 * std::log(result.correlation_lower(i, i));
    return result;
}

Matrix symmetric_copy(const Matrix& p) {
    Matrix out = p;
    for (Index j = 0; j < out.cols(); ++j)
        for (Index i = j + 1; i < out.rows(); ++i) {
            const double a = p(i, j), b = p(j, i);
            out(i, j) = out(j, i) = a == b ? a : 0.5 * a + 0.5 * b;
        }
    return out;
}

struct DiagonalTerm { Positive covariance, first, second; };
DiagonalTerm diagonal_term(double p, double q, double w) {
    if (p == q)
        return {split_positive(p), split_positive(w), split_positive(1.0 - w)};
    const Positive a = divide(split_positive(w), split_positive(p));
    const Positive b = divide(split_positive(1.0 - w), split_positive(q));
    const Positive precision = add(a, b);
    Positive covariance = divide(split_positive(1.0), precision);
    // The scalar harmonic mean must lie between its arguments. A tiny
    // rounding overshoot at DBL_MAX need not become a nonfinite covariance.
    const double rounded = to_double(covariance);
    if (rounded < std::min(p, q)) covariance = split_positive(std::min(p, q));
    if (rounded > std::max(p, q)) covariance = split_positive(std::max(p, q));
    return {covariance, divide(a, precision), divide(b, precision)};
}
// Severe cancellation can expose both the product errors in separately
// rounded gains and the missing low part of 1-w. Form the original signed
// information numerator before division, not a combination of rounded
// normalized gains. The represented inputs and weight determine the mean.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double exact_information_mean(double x, double p, double y, double q, double w) {
    const auto one = ExactSum::split(1.0), first = ExactSum::split(x), second = ExactSum::split(y);
    ExactSum numerator;
    if (p == q) {
        numerator.add(first, one, w, false);
        numerator.add(second, one, 1.0, false);
        numerator.add(second, one, -w, false);
        return numerator.finish();
    }
    const auto prior = ExactSum::split(p), other = ExactSum::split(q);
    numerator.add(first, other, w, false);
    numerator.add(second, prior, 1.0, false);
    numerator.add(second, prior, -w, false);
    ExactSum denominator;
    denominator.add(other, one, w, false);
    denominator.add(prior, one, 1.0, false);
    denominator.add(prior, one, -w, false);
    const auto n = numerator.finish_scaled(), d = denominator.finish_scaled();
    return std::scalbn(n.fraction / d.fraction, n.exponent - d.exponent);
}

double convex_combination(double x, double y, Positive a, Positive b,
                          double p, double q, double w) {
    if (x == y) return x;
    const Positive first = multiply(a, split_positive(std::abs(x)));
    const Positive second = multiply(b, split_positive(std::abs(y)));
    if (first.fraction == 0.0 && second.fraction == 0.0) return 0.0;
    const int exponent = first.fraction == 0.0 ? second.exponent :
                         second.fraction == 0.0 ? first.exponent :
                         std::max(first.exponent, second.exponent);
    const double scaled_first = std::copysign(std::scalbn(first.fraction, first.exponent - exponent), x);
    const double scaled_second = std::copysign(std::scalbn(second.fraction, second.exponent - exponent), y);
    const double sum = scaled_first + scaled_second;
    const double peak = std::max(std::abs(scaled_first), std::abs(scaled_second));
    double value;
    if (std::signbit(x) != std::signbit(y) &&
        std::abs(sum) <= 32.0 * std::sqrt(std::numeric_limits<double>::epsilon()) * peak) {
        // For an exactly equal-covariance midpoint the near opposite
        // operands have an exact Sterbenz sum, followed by division by two.
        // Otherwise recover the signed physical information products.
        value = p == q && w == 0.5 ? 0.5 * (x + y)
                                 : exact_information_mean(x, p, y, q, w);
    } else {
        value = std::scalbn(sum, exponent);
    }
    if (std::isnan(value)) return value;
    // The true scalar combination is in the convex hull. Enforce that known
    // bound also for a rounding overshoot near the largest finite double.
    return std::max(std::min(x, y), std::min(std::max(x, y), value));
}

struct ObjectiveData {
    double logtrace{};
    double logdet{};
    double relative_trace{};
    double relative_det{};
};

// Physical trace/log-determinant diagnostics are kept in logarithmic form.
// Compare the optimization objective relative to a constant reference to avoid
// discarding small differences by adding a large unit-dependent log constant.
ObjectiveData diagonal_objective(const Matrix& p, const Matrix& q, double weight, Positive trace_scale) {
    ObjectiveData out;
    Positive sum;
    for (Index i = 0; i < p.rows(); ++i) {
        const Positive v = weight == 1.0 ? split_positive(p(i, i)) : weight == 0.0 ? split_positive(q(i, i)) :
                           diagonal_term(p(i, i), q(i, i), weight).covariance;
        sum = add(sum, v);
        out.logdet += log_positive(v);
        out.relative_det += log_ratio(v, split_positive(std::min(p(i, i), q(i, i))));
    }
    out.logtrace = log_positive(sum);
    out.relative_trace = log_ratio(sum, trace_scale);
    return out;
}

struct DenseContext {
    Vector coordinate_root;
    Matrix first_info_root, second_info_root;
    double log_coordinate_det{};
    double relative_endpoint_det_first{}, relative_endpoint_det_second{};
    Positive trace_scale;
};
DenseContext dense_context(const Factor& a, const Factor& b, Positive trace_scale) {
    DenseContext c;
    c.coordinate_root = a.root.cwiseMin(b.root);
    const Matrix first_ratio = (c.coordinate_root.array() / a.root.array()).matrix().asDiagonal();
    const Matrix second_ratio = (c.coordinate_root.array() / b.root.array()).matrix().asDiagonal();
    c.first_info_root = a.correlation_lower.triangularView<Eigen::Lower>().solve(first_ratio);
    c.second_info_root = b.correlation_lower.triangularView<Eigen::Lower>().solve(second_ratio);
    c.trace_scale = trace_scale;
    for (Index i = 0; i < c.coordinate_root.size(); ++i) {
        const auto scale = split_positive(c.coordinate_root(i));
        c.log_coordinate_det += 2.0 * log_positive(scale);
        c.relative_endpoint_det_first += 2.0 * (log_ratio(split_positive(a.root(i)), scale) +
                                                  std::log(a.correlation_lower(i, i)));
        c.relative_endpoint_det_second += 2.0 * (log_ratio(split_positive(b.root(i)), scale) +
                                                   std::log(b.correlation_lower(i, i)));
    }
    return c;
}

struct DenseEvaluation {
    Matrix triangular;
    Matrix physical_root;
    ObjectiveData objective;
    bool valid{};
};
DenseEvaluation dense_evaluate(const DenseContext& c, double w) {
    DenseEvaluation out;
    const Index n = c.coordinate_root.size();
    if (!c.first_info_root.allFinite() || !c.second_info_root.allFinite()) return out;
    Matrix stacked(2 * n, n);
    stacked.topRows(n) = std::sqrt(w) * c.first_info_root;
    stacked.bottomRows(n) = std::sqrt(1.0 - w) * c.second_info_root;
    const Eigen::HouseholderQR<Matrix> qr(stacked);
    out.triangular = qr.matrixQR().topRows(n).triangularView<Eigen::Upper>();
    if (!out.triangular.allFinite() || (out.triangular.diagonal().array() == 0.0).any()) return out;
    // T^T F^T = D, where T^T T is the scaled information and F F^T is the
    // physical covariance. Solve directly for F, not a raw matrix inverse.
    const Matrix rhs = c.coordinate_root.asDiagonal();
    out.physical_root = out.triangular.transpose().triangularView<Eigen::Lower>().solve(rhs).transpose();
    if (!out.physical_root.allFinite()) return out;
    const double norm = out.physical_root.stableNorm();
    if (!(norm > 0.0) || !std::isfinite(norm)) return out;
    const Positive root_norm = split_positive(norm);
    const Positive trace = multiply(root_norm, root_norm);
    out.objective.logtrace = log_positive(trace);
    out.objective.relative_trace = log_ratio(trace, c.trace_scale);
    for (Index i = 0; i < n; ++i)
        out.objective.relative_det -= 2.0 * log_positive(split_positive(std::abs(out.triangular(i, i))));
    out.objective.logdet = c.log_coordinate_det + out.objective.relative_det;
    out.valid = std::isfinite(out.objective.logdet) && std::isfinite(out.objective.logtrace);
    return out;
}

// Recover troublesome Gram entries without forming unscaled squared norms.
Matrix physical_covariance(const Matrix& root) {
    Matrix out = root * root.transpose();
    const Vector peak = root.cwiseAbs().rowwise().maxCoeff();
    const double cutoff = std::sqrt(std::numeric_limits<double>::epsilon()) * static_cast<double>(root.cols());
    for (Index j = 0; j < out.cols(); ++j)
        for (Index i = j; i < out.rows(); ++i) {
            double value = out(i, j);
            const double bound = peak(i) * peak(j);
            if (!std::isfinite(value) || !std::isfinite(bound) ||
                (peak(i) != 0.0 && peak(j) != 0.0 &&
                 (bound < std::numeric_limits<double>::min() || std::abs(value) <= cutoff * bound))) {
                ExactSum sum;
                for (Index k = 0; k < root.cols(); ++k)
                    if (root(i, k) != 0.0 && root(j, k) != 0.0)
                        sum.add(ExactSum::split(root(i, k)), ExactSum::split(root(j, k)), 1.0, false);
                value = sum.finish();
            }
            out(i, j) = out(j, i) = value;
        }
    return out;
}

Matrix gain_times_root(const DenseEvaluation& eval, const Matrix& info_root,
                       const Factor& factor, double weight) {
    const double scale = std::sqrt(weight);
    const Matrix weighted_transpose = scale * info_root.transpose();
    // U = (sqrt(w) R) T^-1. Its norm is at most one in exact arithmetic.
    const Matrix u_transpose = eval.triangular.transpose().triangularView<Eigen::Lower>().solve(weighted_transpose);
    const Matrix intermediate = scale * (eval.physical_root * u_transpose);
    // The remaining per-coordinate physical inverse roots are left out until
    // the final state dot products, to keep huge normalized states out of view.
    return factor.correlation_lower.transpose().triangularView<Eigen::Upper>()
        .solve(intermediate.transpose()).transpose();
}

Vector dense_state(const DenseContext& c, const DenseEvaluation& eval, const Factor& a,
                   const Factor& b, const Vector& x, const Vector& y, double w) {
    if ((x.array() == y.array()).all()) return x;
    const Matrix ga = gain_times_root(eval, c.first_info_root, a, w);
    const Matrix gb = gain_times_root(eval, c.second_info_root, b, 1.0 - w);
    if (!ga.allFinite() || !gb.allFinite()) return {};
    const Vector inv_a = a.root.cwiseInverse(), inv_b = b.root.cwiseInverse();
    Vector state(x.size());
    for (Index i = 0; i < x.size(); ++i) {
        ExactSum sum;
        for (Index j = 0; j < x.size(); ++j) {
            if (ga(i, j) != 0.0 && x(j) != 0.0)
                sum.add(ExactSum::split(ga(i, j)), ExactSum::split(x(j)), inv_a(j), false);
            if (gb(i, j) != 0.0 && y(j) != 0.0)
                sum.add(ExactSum::split(gb(i, j)), ExactSum::split(y(j)), inv_b(j), false);
        }
        state(i) = sum.finish();
    }
    return state;
}

// A coordinate with exactly zero covariance coupling to every other axis
// in BOTH inputs is an independent scalar information block, even if the
// remaining coordinates require a dense factorization. The dense state gain
// can lose its physical-root/weight product before multiplying by a large
// state and inverse root. Use the existing exponent-separated scalar path
// for these exact structural axes, never infer isolation from small values.
void restore_isolated_scalar_axes(const Vector& x,const Matrix& p,const Vector& y,const Matrix& q,
                                  double w,CovarianceIntersectionResult& result) {
    const Index n=x.size();
    if(result.state.size()!=n||result.covariance.rows()!=n||result.covariance.cols()!=n)return;
    for(Index i=0;i<n;++i) {
        bool isolated=true;
        for(Index j=0;j<n;++j)if(j!=i &&
            (p(i,j)!=0.||p(j,i)!=0.||q(i,j)!=0.||q(j,i)!=0.)) {
            isolated=false;break;
        }
        if(!isolated)continue;
        const auto term=diagonal_term(p(i,i),q(i,i),w);
        result.state(i)=convex_combination(x(i),y(i),term.first,term.second,p(i,i),q(i,i),w);
        result.covariance.row(i).setZero();
        result.covariance.col(i).setZero();
        result.covariance(i,i)=to_double(term.covariance);
    }
}

} // namespace

CovarianceIntersectionResult covariance_intersection(
    const Vector& x, const Matrix& p, const Vector& y, const Matrix& q,
    const CovarianceIntersectionOptions& options) {
    const Index n = x.size();
    if (n <= 0 || y.size() != n || !x.allFinite() || !y.allFinite() ||
        n > std::numeric_limits<Index>::max() / 2 ||
        n > std::numeric_limits<Index>::max() / (2 * n) ||
        static_cast<std::size_t>(n) > std::numeric_limits<std::size_t>::max() / sizeof(double) /
                                          (2 * static_cast<std::size_t>(n)) ||
        !std::isfinite(options.first_weight) || options.first_weight < 0.0 || options.first_weight > 1.0 ||
        !std::isfinite(options.weight_tolerance) || options.weight_tolerance <= 0.0 ||
        options.weight_tolerance >= 1.0 || options.maximum_evaluations == 0 ||
        (options.criterion != CovarianceIntersectionCriterion::fixed_weight &&
         options.criterion != CovarianceIntersectionCriterion::trace &&
         options.criterion != CovarianceIntersectionCriterion::log_determinant))
        throw std::invalid_argument("Invalid covariance intersection states or options");
    const Factor a = factor_covariance(p, n), b = factor_covariance(q, n);
    const bool diagonal = a.diagonal && b.diagonal;
    const bool equal = (p.array() == q.array()).all();
    const Positive trace_scale = split_positive(std::max(p.diagonal().maxCoeff(), q.diagonal().maxCoeff()));
    DenseContext context;
    const bool fixed_endpoint = options.criterion == CovarianceIntersectionCriterion::fixed_weight &&
                                (options.first_weight == 0.0 || options.first_weight == 1.0);
    if (!diagonal && !equal && !fixed_endpoint) context = dense_context(a, b, trace_scale);
    const auto objective = [&](double w) {
        if (diagonal) return diagonal_objective(p, q, w, trace_scale);
        if (w == 0.0 || w == 1.0) {
            const Factor& f = w == 1.0 ? a : b;
            return ObjectiveData{log_positive(f.trace), f.logdet, log_ratio(f.trace, trace_scale),
                                 w == 1.0 ? context.relative_endpoint_det_first : context.relative_endpoint_det_second};
        }
        const auto e = dense_evaluate(context, w);
        if (e.valid) return e.objective;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return ObjectiveData{nan, nan, nan, nan};
    };
    CovarianceIntersectionResult result;
    double w = options.first_weight;
    if (options.criterion != CovarianceIntersectionCriterion::fixed_weight) {
        if (equal) w = 0.5;
        else if (n == 1) w = p(0, 0) < q(0, 0) ? 1.0 : 0.0;
        // Both diagonal inputs have already passed strict finite SPD checks.
        // Each fused variance is 1/(w/p_i + (1-w)/q_i), so if p_i <= q_i
        // for every coordinate and at least one is strict (the equal case
        // is above), both trace and log-determinant strictly decrease with w.
        // Compare represented variances directly, not rounded reciprocals or
        // objective values; the reverse order gives the other endpoint.
        else if (diagonal && (p.diagonal().array() <= q.diagonal().array()).all()) w = 1.0;
        else if (diagonal && (q.diagonal().array() <= p.diagonal().array()).all()) w = 0.0;
        else {
            const auto fit = minimize_scalar_bounded([&](double weight) {
                const auto o = objective(weight);
                return options.criterion == CovarianceIntersectionCriterion::trace ? o.relative_trace : o.relative_det;
            }, 0.0, 1.0, {options.weight_tolerance, 0.0, options.maximum_evaluations});
            w = fit.minimizer;
            result.bracket_lower = fit.bracket_lower;
            result.bracket_upper = fit.bracket_upper;
            result.evaluations = fit.evaluations;
            result.status = fit.status;
            if (!fit.complete()) result.message = "CI weight search did not meet its requested stopping criterion";
            if (!std::isfinite(w)) return result;
        }
    }
    if (result.evaluations == 0) {
        result.status = NumericalStatus::success;
        result.bracket_lower = result.bracket_upper = w;
    }
    result.first_weight = w;
    if (w == 0.0 || w == 1.0) {
        const Factor& f = w == 1.0 ? a : b;
        result.state = w == 1.0 ? x : y;
        result.covariance = symmetric_copy(w == 1.0 ? p : q);
        result.log_trace = log_positive(f.trace);
        result.log_determinant = f.logdet;
        return result;
    }
    if (equal) {
        result.covariance = symmetric_copy(p);
        result.state.resize(n);
        for (Index i = 0; i < n; ++i)
            result.state(i) = convex_combination(x(i), y(i), split_positive(w), split_positive(1.0 - w),
                                                   p(i, i), q(i, i), w);
        result.log_trace = log_positive(a.trace);
        result.log_determinant = a.logdet;
        return result;
    }
    if (diagonal) {
        result.state.resize(n);
        result.covariance = Matrix::Zero(n, n);
        for (Index i = 0; i < n; ++i) {
            const auto term = diagonal_term(p(i, i), q(i, i), w);
            result.state(i) = convex_combination(x(i), y(i), term.first, term.second, p(i, i), q(i, i), w);
            result.covariance(i, i) = to_double(term.covariance);
        }
        const auto o = diagonal_objective(p, q, w, trace_scale);
        result.log_trace = o.logtrace;
        result.log_determinant = o.logdet;
    } else {
        const auto e = dense_evaluate(context, w);
        if (e.valid) {
            result.state = dense_state(context, e, a, b, x, y, w);
            result.covariance = physical_covariance(e.physical_root);
            restore_isolated_scalar_axes(x,p,y,q,w,result);
            result.log_trace = e.objective.logtrace;
            result.log_determinant = e.objective.logdet;
        }
    }
    try {
        if (result.state.size() != n || !result.state.allFinite())
            throw std::invalid_argument("Unrepresentable fused estimate");
        (void)factor_covariance(result.covariance, n);
    } catch (const std::invalid_argument&) {
        result.state.resize(0);
        result.covariance.resize(0, 0);
        result.log_trace = result.log_determinant = std::numeric_limits<double>::quiet_NaN();
        result.status = NumericalStatus::numerical_failure;
        result.message = "CI could not construct a finite positive-definite fusion";
    }
    return result;
}

} // namespace control_library

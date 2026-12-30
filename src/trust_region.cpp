#include <control_library/trust_region.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

// Compare two nonnegative represented operands' exact sum against a
// finite represented bound >= 2*min_normal, without forming the sum.
// The only subtraction is exact by Sterbenz; the half is normal and exact.
int compare_positive_sum(double a, double b, double bound) {
    const double hi = std::max(a, b), lo = std::min(a, b);
    if (hi > bound) return 1;
    if (hi == bound) return lo != 0. ? 1 : 0;
    if (hi < .5 * bound) return -1;
    const double remainder = bound - hi;
    return (lo > remainder) - (lo < remainder);
}

// Resolve the sign of |a-b|-tolerance*scale without forming a possibly
// unrepresentable physical difference or rounded product.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool exact_symmetry_violation(double a, double b, double scale, double tolerance) {
    // If either multiplier is an exact power of two, the product has one
    // represented significand. Materialize it only when the exponent proves
    // a finite normal value >= 2*min_normal, without any rounding or flags.
    // Compare the equivalent nonnegative sums exactly, even if a physical
    // sum of opposite-sign magnitudes would overflow. All other cases still
    // use the original signed accumulator below.
    int te = 0, se = 0;
    const double tf = std::frexp(tolerance, &te), sf = std::frexp(scale, &se);
    const int exponent = te + se - 1;
    if ((tf == .5 || sf == .5) && exponent > std::numeric_limits<double>::min_exponent &&
        exponent <= std::numeric_limits<double>::max_exponent) {
        const double product = std::scalbn(tf == .5 ? sf : tf, exponent);
        const double u = std::abs(a), v = std::abs(b);
        if (std::signbit(a) != std::signbit(b)) {
            return compare_positive_sum(u, v, product) > 0;
        }
        const double hi = std::max(u, v), lo = std::min(u, v);
        // hi-lo > product iff lo+product < hi; in the nontrivial case
        // hi > product >= 2*min_normal, so its half is again exact.
        if (hi <= product) return false;
        return compare_positive_sum(lo, product, hi) < 0;
    }
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    const auto one = Sum::split(1.);
    sum.add(Sum::split(std::max(a, b)), one, 1., false);
    sum.add(Sum::split(std::min(a, b)), one, -1., false);
    sum.add(Sum::split(tolerance), Sum::split(scale), -1., false);
    return sum.finish_scaled().fraction > 0.;
}

bool symmetry_violation(double a, double b, double scale, double tolerance) {
    // Keep the original normalized divisions and subtract (including their
    // rounding behavior); the two ratios lie in [-1,1]. Their separate
    // rounding errors and the subtraction give an absolute error at most
    // 2^-50, even with directed rounding. A wider strict 2^-48 screen
    // therefore certifies the represented inequality away from the boundary.
    const double rounded = std::abs(a / scale - b / scale);
    if (rounded == 0. && a == b) return false;
    if (tolerance == 0.) return rounded != 0. || a != b;
    const double hi = std::max(rounded, tolerance), lo = std::min(rounded, tolerance);
    // Avoid a speculative rounded margin subtraction and its FP flags.
    // For hi > 2^-47 the half is normal and exact. If lo <= hi/2 the
    // margin is strictly greater than 2^-48; otherwise hi-lo is exact by
    // Sterbenz's lemma. Smaller or ambiguous margins use the exact sign.
    if (hi > 0x1p-47 && (lo <= .5 * hi || hi - lo > 0x1p-48)) {
        return rounded > tolerance;
    }
    return exact_symmetry_violation(a, b, scale, tolerance);
}

// A final feasibility certificate of the *represented physical step*, not a
// tolerance-adjusted radius or a squared norm susceptible to range overflow.
bool feasible(const Vector& p, double radius) {
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    for (Eigen::Index i = 0; i < p.size(); ++i) {
        const auto factor = Sum::split(p(i));
        sum.add(factor, factor, 1., false);
    }
    const auto r = Sum::split(radius);
    sum.add(r, r, -1., false);
    return sum.finish_scaled().fraction <= 0.;
}

Vector divided(const Vector& p, double radius) {
    // Avoid forming a reciprocal of a potentially subnormal radius.
    return p.unaryExpr([=](double x) { return x / radius; });
}

struct ShiftPoint {
    Vector coordinates;
    double norm{infinity};
};

// The floor shift and the positive increment are kept separate: adding a
// tiny increment to a large floor first could round the increment away and
// make a solvable hard-case-neighbor look singular.
ShiftPoint shifted_point(const Vector& gap, const Vector& transformed_gradient,
                         double increment) {
    ShiftPoint point{Vector::Zero(gap.size()), infinity};
    for (Eigen::Index i = 0; i < gap.size(); ++i) {
        const double denominator = gap(i) + increment;
        if (denominator == 0.) {
            if (transformed_gradient(i) != 0.) return point;
            continue;
        }
        point.coordinates(i) = -transformed_gradient(i) / denominator;
        if (!std::isfinite(point.coordinates(i))) return point;
    }
    point.norm = point.coordinates.stableNorm();
    if (!std::isfinite(point.norm)) point.norm = infinity;
    return point;
}

bool valid_options(const TrustRegionOptions& o) {
    return std::isfinite(o.relative_kkt_tolerance) && o.relative_kkt_tolerance > 0. &&
           o.relative_kkt_tolerance < 1. &&
           std::isfinite(o.relative_boundary_tolerance) && o.relative_boundary_tolerance > 0. &&
           o.relative_boundary_tolerance < 1. &&
           std::isfinite(o.symmetry_tolerance) && o.symmetry_tolerance >= 0. &&
           o.symmetry_tolerance < 1. && o.maximum_iterations > 0;
}

} // namespace

TrustRegionResult solve_trust_region_quadratic(const Matrix& hessian, const Vector& gradient,
                                                double radius, const TrustRegionOptions& options) {
    const Eigen::Index n = gradient.size();
    if (n == 0 || hessian.rows() != n || hessian.cols() != n || !hessian.allFinite() ||
        !gradient.allFinite() || !std::isfinite(radius) || radius <= 0. || !valid_options(options)) {
        throw std::invalid_argument("Invalid Euclidean trust-region problem or options");
    }
    TrustRegionResult result;
    result.step = Vector::Zero(n);
    const double hmax = hessian.cwiseAbs().maxCoeff();
    const double gmax = gradient.cwiseAbs().maxCoeff();
    if (hmax == 0. && gmax == 0.) {
        result.multiplier = 0.;
        result.relative_radius = result.relative_stationarity = result.relative_psd_violation =
            result.relative_complementarity = 0.;
        result.status = NumericalStatus::success;
        return result;
    }
    if (hmax != 0.) {
        for (Eigen::Index j = 0; j < n; ++j) {
            for (Eigen::Index i = 0; i < j; ++i) {
                if (symmetry_violation(hessian(i, j), hessian(j, i), hmax,
                                       options.symmetry_tolerance)) {
                    throw std::invalid_argument("Trust-region Hessian is not symmetric");
                }
            }
        }
    }
    // z=p/r. Divide the model by r*2^scale_exponent, without actually
    // forming either product. Normalized coefficients are B=r*H/2^e,
    // h=g/2^e; the scaled multiplier is mu=lambda*r/2^e.
    int radius_exponent = 0;
    const double radius_fraction = std::frexp(radius, &radius_exponent);
    const int h_exponent = hmax > 0. ? std::ilogb(hmax) + radius_exponent : -4096;
    const int g_exponent = gmax > 0. ? std::ilogb(gmax) : -4096;
    const int scale_exponent = std::max(h_exponent, g_exponent);
    Matrix B(n, n);
    Vector h(n);
    bool diagonal = true;
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const double original = hessian(i, j);
            B(i, j) = std::scalbn(original, radius_exponent - scale_exponent) * radius_fraction;
            // A nonzero lost coefficient can change an ill-conditioned optimum
            // even if its contribution is tiny compared with a stronger axis.
            if (!std::isfinite(B(i, j)) || (original != 0. && B(i, j) == 0.)) return result;
            if (i != j && B(i, j) != 0.) diagonal = false;
        }
        h(j) = std::scalbn(gradient(j), -scale_exponent);
        if (!std::isfinite(h(j)) || (gradient(j) != 0. && h(j) == 0.)) return result;
    }
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            const double mean = B(i, j) + 0.5 * (B(j, i) - B(i, j));
            B(i, j) = B(j, i) = mean;
        }
    }

    Vector eigenvalues, y;
    Matrix eigenvectors;
    if (diagonal) {
        // Preserve independent weak diagonal directions without a dense
        // eigensystem. The order is arbitrary; use minCoeff for the floor.
        eigenvalues = B.diagonal();
        y = h;
    } else {
        Eigen::SelfAdjointEigenSolver<Matrix> decomposition(B);
        if (decomposition.info() != Eigen::Success) return result;
        eigenvalues = decomposition.eigenvalues();
        eigenvectors = decomposition.eigenvectors();
        y = eigenvectors.transpose() * h;
    }
    if (!eigenvalues.allFinite() || !y.allFinite()) return result;
    Eigen::Index min_index = 0;
    const double d_min = eigenvalues.minCoeff(&min_index);
    const double floor = std::max(0., -d_min);
    const Vector gap = eigenvalues.array() + floor;
    const double spectral = eigenvalues.cwiseAbs().maxCoeff();
    if (!gap.allFinite()) return result;

    // Certify using the actual represented p and lambda, not the pre-rounding
    // eigencoordinates or a rounded intermediate secular residual.
    const auto certify = [&](const Vector& coordinates, double increment, bool hard,
                             NumericalStatus unsuccessful) {
        // A previous near-root certification attempt may have failed; never
        // mix its multiplier/diagnostics with a newly returned candidate.
        result.status = unsuccessful;
        result.step.setZero();
        result.multiplier = result.relative_radius = std::numeric_limits<double>::quiet_NaN();
        result.relative_stationarity = result.relative_psd_violation =
            result.relative_complementarity = infinity;
        result.hard_case = false;
        Vector z = diagonal ? coordinates : Vector(eigenvectors * coordinates);
        const double z_norm = z.stableNorm();
        if (!z.allFinite() || !std::isfinite(z_norm)) {
            result.status = NumericalStatus::numerical_failure;
            return;
        }
        if (z_norm > 1.) z *= std::nextafter(1., 0.) / z_norm;
        // A final component clamp protects multiplication at DBL_MAX as well
        // as an eigensystem whose rounded norm was just below the true norm.
        z = z.cwiseMax(-1.).cwiseMin(1.);
        Vector p = radius * z;
        if (!p.allFinite()) {
            result.status = NumericalStatus::numerical_failure;
            return;
        }
        if (!feasible(p, radius)) {
            const double norm = divided(p, radius).stableNorm();
            if (!std::isfinite(norm) || norm <= 0.) {
                result.status = NumericalStatus::numerical_failure;
                return;
            }
            // Move inward by a rounding-sized amount. A subnormal physical
            // step may need one or more explicit representable inward moves.
            p *= std::nextafter(1., 0.) / std::max(1., norm);
            for (int pass = 0; pass < 4 && !feasible(p, radius); ++pass) {
                p = p.unaryExpr([](double x) { return std::nextafter(x, 0.); });
            }
            if (!feasible(p, radius)) {
                result.status = NumericalStatus::numerical_failure;
                return;
            }
        }
        result.step = p;
        result.hard_case = hard;
        const Vector represented = divided(p, radius);
        const double norm = represented.stableNorm();
        result.relative_radius = norm;
        const double scaled_multiplier = floor + increment;
        const double multiplier = std::scalbn(scaled_multiplier / radius_fraction,
                                              scale_exponent - radius_exponent);
        if (!std::isfinite(multiplier) || (scaled_multiplier > 0. && multiplier == 0.)) {
            result.status = NumericalStatus::numerical_failure;
            return;
        }
        result.multiplier = multiplier;
        const double mu = std::scalbn(multiplier, radius_exponent - scale_exponent) * radius_fraction;
        const double scale = std::max({1., spectral, std::abs(mu), h.stableNorm()});
        const Vector stationarity = B * represented + h + mu * represented;
        result.relative_stationarity = stationarity.stableNorm() / scale;
        result.relative_psd_violation = std::max(0., -(d_min + mu)) / scale;
        result.relative_complementarity = (mu / scale) * std::abs(1. - norm);
        if (!std::isfinite(mu) || !std::isfinite(norm) || !std::isfinite(scale) ||
            !std::isfinite(result.relative_stationarity) ||
            !std::isfinite(result.relative_psd_violation) ||
            !std::isfinite(result.relative_complementarity)) {
            result.status = NumericalStatus::numerical_failure;
            return;
        }
        if (multiplier >= 0. && result.relative_stationarity <= options.relative_kkt_tolerance &&
            result.relative_psd_violation <= options.relative_kkt_tolerance &&
            result.relative_complementarity <= options.relative_kkt_tolerance &&
            (multiplier == 0. || std::abs(1. - norm) <= options.relative_boundary_tolerance)) {
            result.status = NumericalStatus::success;
        }
    };

    auto lower_point = shifted_point(gap, y, 0.);
    if (lower_point.norm <= 1.) {
        if (floor > 0.) {
            // Singular shifted Hessian, gradient orthogonal to its nullspace.
            // The pseudoinverse solution need not reach the active sphere;
            // add a minimum-eigenvector component without changing stationarity.
            const double missing = std::sqrt(std::max(0., (1. - lower_point.norm) *
                                                           (1. + lower_point.norm)));
            lower_point.coordinates(min_index) = missing;
            certify(lower_point.coordinates, 0., missing > 0., NumericalStatus::tolerance_not_met);
        } else {
            certify(lower_point.coordinates, 0., false, NumericalStatus::tolerance_not_met);
        }
        return result;
    }
    // Regular boundary solution. Norm((D+floor+increment)^-1 y) decreases
    // monotonically with increment > 0. A rigorous feasible upper shift is
    // ||y||; verify it numerically before keeping it.
    double lo = 0.;
    double hi = y.stableNorm();
    if (!(hi > 0.) || !std::isfinite(hi)) return result;
    auto sample = [&](double increment) {
        ++result.iterations;
        return shifted_point(gap, y, increment);
    };
    auto upper = sample(hi);
    while (upper.norm > 1.) {
        if (result.iterations == options.maximum_iterations) {
            result.status = NumericalStatus::max_iterations;
            return result;
        }
        hi *= 2.;
        if (!std::isfinite(hi)) return result;
        upper = sample(hi);
    }
    // Each coordinate separately implies increment >= |y_i|-gap_i.
    // Sample the lower bound rather than assuming rounded subtraction gives
    // the correct sign; this is critical near a tiny hard-case perturbation.
    const double lower_bound = (y.cwiseAbs() - gap).maxCoeff();
    if (lower_bound > lo && lower_bound < hi &&
        1. - upper.norm > options.relative_boundary_tolerance &&
        result.iterations < options.maximum_iterations) {
        auto trial = sample(lower_bound);
        if (trial.norm <= 1.) {
            hi = lower_bound;
            upper = std::move(trial);
        } else {
            lo = lower_bound;
            lower_point = std::move(trial);
        }
    }
    unsigned stagnant = 0;
    for (;;) {
        // A slightly outside *eigencoordinate* trial may be moved inward to
        // the represented physical ball and independently certified. This
        // enables Newton convergence from the low shift side, without making
        // a rounded outside norm acceptable as a physical result.
        if (std::abs(1. - lower_point.norm) <= options.relative_boundary_tolerance) {
            certify(lower_point.coordinates, lo, false, NumericalStatus::tolerance_not_met);
            if (result.complete()) return result;
        }
        if (1. - upper.norm <= options.relative_boundary_tolerance) {
            certify(upper.coordinates, hi, false, NumericalStatus::tolerance_not_met);
            if (result.complete()) return result;
        }
        if (result.iterations == options.maximum_iterations) {
            certify(upper.coordinates, hi, false, NumericalStatus::max_iterations);
            return result;
        }
        double trial_shift = lo + 0.5 * (hi - lo);
        if (lo > 0. && hi / lo > 16.) {
            // Geometric contraction across disparate shift magnitudes, without
            // forming a potentially underflowing product lo*hi.
            trial_shift = std::sqrt(lo) * std::sqrt(hi);
        }
        const bool from_lower = std::isfinite(lower_point.norm) && lower_point.norm > 1.;
        const ShiftPoint& anchor = from_lower ? lower_point : upper;
        const double anchor_shift = from_lower ? lo : hi;
        bool used_newton = false;
        if (stagnant < 2 && anchor.norm > 0. && std::isfinite(anchor.norm)) {
            // Newton step for 1/||z|| - 1, normally from the lower shift.
            // Evaluating on the lower side preserves the rapid convergence
            // of the concave secular function instead of bisecting every
            // time its feasible endpoint is far from the root.
            double derivative = 0.;
            for (Eigen::Index i = 0; i < n; ++i) {
                const double w = anchor.coordinates(i) / anchor.norm;
                if (w != 0.) derivative += (w * w) / (gap(i) + anchor_shift);
            }
            if (derivative > 0. && std::isfinite(derivative)) {
                const double newton = anchor_shift + (anchor.norm - 1.) / derivative;
                if (newton > lo && newton < hi) {
                    trial_shift = newton;
                    used_newton = true;
                }
            }
        }
        if (!(trial_shift > lo && trial_shift < hi)) trial_shift = std::nextafter(lo, hi);
        if (!(trial_shift > lo && trial_shift < hi)) {
            certify(upper.coordinates, hi, false, NumericalStatus::tolerance_not_met);
            return result;
        }
        const double quarter = (hi - lo) * 0.25;
        auto trial = sample(trial_shift);
        const bool feasible_shift = trial.norm <= 1.;
        const bool contracted = feasible_shift ? hi - trial_shift >= quarter
                                                : trial_shift - lo >= quarter;
        const bool residual_improved = std::abs(trial.norm - 1.) <=
                                       0.5 * std::abs(anchor.norm - 1.);
        stagnant = !used_newton || contracted || residual_improved ? 0u : stagnant + 1u;
        if (feasible_shift) {
            hi = trial_shift;
            upper = std::move(trial);
        } else {
            lo = trial_shift;
            lower_point = std::move(trial);
        }
    }
}

} // namespace control_library

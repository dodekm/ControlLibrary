#include <control_library/scalar_optimization.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace control_library {
namespace {

constexpr double golden = 0.3819660112501051518;

struct Sample {
    double x{};
    double value{};
};

// Unlike a + t*(b-a), this also stays finite on intervals straddling zero
// whose width is too large to represent.
double interpolate(double a, double b, double t) {
    return a < 0. && b > 0. ? (1. - t) * a + t * b : a + t * (b - a);
}

bool width_met(double a, double b, const ScalarMinimizationOptions& options) {
    const double scale = std::max(std::abs(a), std::abs(b));
    const double width = b - a;
    const double relative = options.relative_tolerance * scale;
    const double margin = width - (options.absolute_tolerance + relative);
    const double magnitude = std::abs(a) + std::abs(b) + options.absolute_tolerance + relative;
    const double error = 16. * std::numeric_limits<double>::epsilon() * magnitude +
                         16. * std::numeric_limits<double>::denorm_min();
    if (std::isfinite(margin) && std::isfinite(error)) {
        if (margin < -error) {
            return true;
        }
        if (margin > error) {
            return false;
        }
    }
    // A subnormal tolerance can round up to the bracket width even though
    // the requested exact tolerance was smaller. Large intervals can also
    // overflow both sides. Compare the signed binary sum without rounding
    // the width or the tolerance product in isolation.
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    const auto one = Sum::split(1.);
    sum.add(Sum::split(b), one, 1., false);
    sum.add(Sum::split(-a), one, 1., false);
    sum.add(Sum::split(-options.absolute_tolerance), one, 1., false);
    sum.add(Sum::split(-options.relative_tolerance), Sum::split(scale), 1., false);
    return sum.finish_scaled().fraction <= 0.;
}

bool strictly_inside(double value, double a, double b) {
    return a < value && value < b;
}

// Fit the parabola with powers-of-two scaling in both axes. Degenerate fits,
// out-of-range vertices and proposals that cannot guarantee progress are
// simply rejected in favor of a golden-section update.
std::optional<double> parabolic(const Sample& x, const Sample& w, const Sample& v,
                                double a, double b) {
    if (x.x == w.x || x.x == v.x || w.x == v.x) {
        return std::nullopt;
    }
    const double coordinate_scale =
        std::max({std::abs(a), std::abs(b), std::abs(w.x), std::abs(v.x)});
    const double value_scale = std::max({std::abs(x.value), std::abs(w.value), std::abs(v.value)});
    if (coordinate_scale == 0. || value_scale == 0.) {
        return std::nullopt;
    }
    const int xe = std::ilogb(coordinate_scale);
    const int fe = std::ilogb(value_scale);
    const double sx = std::scalbn(x.x, -xe), sw = std::scalbn(w.x, -xe),
                 sv = std::scalbn(v.x, -xe);
    const double fx = std::scalbn(x.value, -fe), fw = std::scalbn(w.value, -fe),
                 fv = std::scalbn(v.value, -fe);
    if (sx == sw || sx == sv || sw == sv) {
        return std::nullopt;
    }
    const double r = (sx - sw) * (fx - fv);
    const double q = (sx - sv) * (fx - fw);
    const double denominator = 2. * (q - r);
    // Interpolate a positive-curvature parabola only. With q-r changing
    // sign under permutation, test the divided curvature independently.
    const double curvature = (q - r) / ((sx - sw) * (sx - sv) * (sw - sv));
    if (!(curvature > 0.) || !std::isfinite(curvature) || denominator == 0.) {
        return std::nullopt;
    }
    const double delta = -((sx - sv) * q - (sx - sw) * r) / denominator;
    const double u = std::scalbn(sx + delta, xe);

    const double first = interpolate(a, b, 0.1);
    const double last = interpolate(a, b, 0.9);
    // Either retained endpoint must remove a meaningful fraction of the
    // interval. This also prevents arbitrarily slow tiny parabolic steps.
    if (!strictly_inside(u, a, b) || u == x.x || u == w.x || u == v.x ||
        x.x < first || x.x > last || u < first || u > last) {
        return std::nullopt;
    }
    return u;
}

std::optional<double> golden_trial(double a, double b, double x) {
    const bool right = x < interpolate(a, b, 0.5);
    const double target = right ? b : a;
    double u = right ? interpolate(x, b, golden) : interpolate(a, x, 1. - golden);
    if (strictly_inside(u, a, b) && u != x) {
        return u;
    }
    // At small scales both weighted formulas may round to x or an endpoint.
    // Use a distinct representable interior point if either side has one.
    u = std::nextafter(x, target);
    if (strictly_inside(u, a, b) && u != x) {
        return u;
    }
    u = std::nextafter(x, right ? a : b);
    if (strictly_inside(u, a, b) && u != x) {
        return u;
    }
    return std::nullopt;
}

} // namespace

ScalarMinimizationResult minimize_scalar_bounded(
    const std::function<double(double)>& objective, double lower, double upper,
    const ScalarMinimizationOptions& options) {
    if (!objective || !std::isfinite(lower) || !std::isfinite(upper) || lower > upper ||
        !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance < 0. ||
        !std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0. ||
        (options.absolute_tolerance == 0. && options.relative_tolerance == 0.) ||
        options.maximum_evaluations == 0) {
        throw std::invalid_argument("Invalid bounded scalar minimization problem or options");
    }
    ScalarMinimizationResult result;
    result.bracket_lower = lower;
    result.bracket_upper = upper;
    const auto evaluate = [&](double point, Sample& sample) {
        if (result.evaluations == options.maximum_evaluations) {
            result.status = NumericalStatus::max_iterations;
            return false;
        }
        ++result.evaluations;
        const double value = objective(point);
        if (!std::isfinite(value)) {
            result.status = NumericalStatus::numerical_failure;
            return false;
        }
        sample = {point, value};
        return true;
    };
    const auto consider = [&](const Sample& sample) {
        if (sample.value < result.objective) {
            result.minimizer = sample.x;
            result.objective = sample.value;
        }
    };
    Sample a, b;
    if (!evaluate(lower, a)) {
        return result;
    }
    consider(a);
    if (lower == upper) {
        result.status = NumericalStatus::success;
        return result;
    }
    if (!evaluate(upper, b)) {
        return result;
    }
    consider(b);
    if (width_met(a.x, b.x, options)) {
        result.status = NumericalStatus::success;
        return result;
    }

    double start = interpolate(a.x, b.x, golden);
    if (!strictly_inside(start, a.x, b.x)) {
        start = std::nextafter(a.x, b.x);
    }
    if (!strictly_inside(start, a.x, b.x)) {
        result.status = NumericalStatus::tolerance_not_met;
        return result;
    }
    Sample x;
    if (!evaluate(start, x)) {
        return result;
    }
    consider(x);
    Sample w = x, v = x;
    for (;;) {
        if (width_met(a.x, b.x, options)) {
            result.status = NumericalStatus::success;
            return result;
        }
        auto candidate = parabolic(x, w, v, a.x, b.x);
        if (!candidate) {
            candidate = golden_trial(a.x, b.x, x.x);
        }
        if (!candidate) {
            // No other represented interior point remains. Under the public
            // strict decrease/increase contract (flat minimum only), a
            // sampled endpoint no worse than x proves that its adjacent half
            // contains a minimizer. Reuse that evidence only if the existing
            // exact width predicate can certify the requested accuracy. If
            // x is better than both endpoints, neither half is justified;
            // if no valid half meets the tolerance, preserve the incumbent.
            const bool left = a.value <= x.value && width_met(a.x, x.x, options);
            const bool right = b.value <= x.value && width_met(x.x, b.x, options);
            if (left || right) {
                // The halves are adjacent represented intervals, hence their
                // respective widths are finite and exact. If both satisfy
                // the test prefer the shorter one, then the left on a tie.
                if (left && (!right || x.x - a.x <= b.x - x.x)) b = x;
                else a = x;
                ++result.iterations;
                result.bracket_lower = a.x;
                result.bracket_upper = b.x;
                result.minimizer = x.x;
                result.objective = x.value;
                consider(a);
                consider(b);
                result.status = NumericalStatus::success;
            } else {
                result.status = NumericalStatus::tolerance_not_met;
            }
            return result;
        }

        Sample u;
        if (*candidate == w.x) {
            u = w;
        } else if (*candidate == v.x) {
            u = v;
        } else if (!evaluate(*candidate, u)) {
            return result;
        }
        if (u.value <= x.value) {
            if (u.x < x.x) {
                b = x;
            } else {
                a = x;
            }
            v = w;
            w = x;
            x = u;
        } else {
            if (u.x < x.x) {
                a = u;
            } else {
                b = u;
            }
            if (u.value <= w.value || w.x == x.x) {
                v = w;
                w = u;
            } else if (u.value <= v.value || v.x == x.x || v.x == w.x) {
                v = u;
            }
        }
        ++result.iterations;
        result.bracket_lower = a.x;
        result.bracket_upper = b.x;
        // Only report a sample in the retained bracket, including an exact
        // endpoint optimum. Prefer x when there are tied samples.
        result.minimizer = x.x;
        result.objective = x.value;
        consider(a);
        consider(b);
    }
}

} // namespace control_library

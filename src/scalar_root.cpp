#include <control_library/scalar_root.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace control_library {
namespace {

struct Sample {
    double x{};
    double value{};
};

// Convex interpolation that does not require a representable width. Also permits
// evaluation starting at either endpoint, to preserve a small secant fraction.
double interpolate(double a, double b, double t) {
    const double difference = b - a;
    return std::isfinite(difference) ? std::fma(t, difference, a)
                                     : std::fma(t, b, (1. - t) * a);
}

bool strictly_inside(double x, double a, double b) {
    return a < x && x < b;
}

bool width_met(double a, double b, const ScalarRootOptions& options) {
    const double width = b - a;
    // For absolute-only tolerances, a strict ordering of a correctly
    // rounded normal subtraction and a represented normal tolerance is
    // already the exact ordering: rounding is monotone and fixes the
    // represented comparison operand. Only a displayed equality can hide
    // a signed margin. In particular, a same-sign Sterbenz subtraction
    // with an exact normal half-endpoint is itself exact, even for narrow
    // brackets far from zero. Keep the existing path for uncertain ties,
    // relative tolerance, zero/subnormal endpoints or widths, and overflow.
    if (options.relative_tolerance == 0. && std::isnormal(a) && std::isnormal(b) &&
        std::isnormal(width) && std::isnormal(options.absolute_tolerance)) {
        // Both signed zeros are allowed; do not broaden the fast path if
        // a nonzero subnormal relative tolerance compares as zero in an
        // environment that flushes denormal operands.
        static_assert(sizeof(double)==sizeof(std::uint64_t),"binary64 required");
        std::uint64_t relative_bits;
        std::memcpy(&relative_bits,&options.relative_tolerance,sizeof(relative_bits));
        if ((relative_bits<<1)==0) {
            if (width != options.absolute_tolerance) return width < options.absolute_tolerance;
            const double large=std::max(std::abs(a),std::abs(b));
            const double small=std::min(std::abs(a),std::abs(b));
            if (std::signbit(a)==std::signbit(b) &&
                large>=2.*std::numeric_limits<double>::min() && small>=.5*large) return true;
        }
    }
    const double scale = std::max(std::abs(a), std::abs(b));
    const double relative = options.relative_tolerance * scale;
    const double margin = width - (options.absolute_tolerance + relative);
    const double error = 16. * std::numeric_limits<double>::epsilon() *
                         (std::abs(a) + std::abs(b) + options.absolute_tolerance + relative) +
                         16. * std::numeric_limits<double>::denorm_min();
    if (std::isfinite(margin) && std::isfinite(error)) {
        if (margin < -error) return true;
        if (margin > error) return false;
    }
    // Exact signed comparison when either side overflows, the product is
    // subnormal, or cancellation makes a rounded width comparison uncertain.
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    const auto one = Sum::split(1.);
    sum.add(Sum::split(b), one, 1., false);
    sum.add(Sum::split(-a), one, 1., false);
    sum.add(Sum::split(-options.absolute_tolerance), one, 1., false);
    sum.add(Sum::split(-options.relative_tolerance), Sum::split(scale), 1., false);
    return sum.finish_scaled().fraction <= 0.;
}

bool opposite(double a, double b) {
    // Callers handle zero before testing signs; no potentially underflowing
    // or overflowing product of residuals is formed.
    return std::signbit(a) != std::signbit(b);
}

const Sample& best(const Sample& a, const Sample& b) {
    return std::abs(a.value) <= std::abs(b.value) ? a : b;
}

// A fractional secant weight may lose most of its bits, or round to
// zero, even when its physical displacement across a wide bracket fits.
// Restore the width and residual exponents together before rounding that
// displacement. The existing sampled sign-bracket safeguards still apply.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double tiny_secant_displacement(const Sample& near, const Sample& far,
                                double scaled_denominator, int far_exponent) {
    const double difference = far.x - near.x;
    int width_exponent = 0;
    double width_fraction;
    if (std::isfinite(difference)) {
        width_fraction = std::frexp(difference, &width_exponent);
    } else {
        // Opposite finite endpoints can have an unrepresentable width.
        // Halve before subtracting and carry the omitted exponent.
        width_fraction = std::frexp(.5 * far.x - .5 * near.x, &width_exponent);
        ++width_exponent;
    }
    int near_exponent = 0;
    const double near_fraction = std::frexp(std::abs(near.value), &near_exponent);
    const double fraction = (width_fraction * near_fraction) / scaled_denominator;
    return near.x + std::scalbn(fraction, width_exponent + near_exponent - far_exponent);
}

// Secant across opposite signs, anchored at the smaller residual. The
// fractional step is in [0,1/2], even with extreme finite residuals.
double secant(const Sample& a, const Sample& b) {
    const Sample& near = best(a, b);
    const Sample& far = &near == &a ? b : a;
    const int fe = std::ilogb(std::abs(far.value));
    const double near_value = std::scalbn(std::abs(near.value), -fe);
    const double far_value = std::scalbn(std::abs(far.value), -fe);
    const double denominator = near_value + far_value;
    const double fraction = near_value / denominator;
    double x = fraction < std::numeric_limits<double>::min()
                   ? tiny_secant_displacement(near, far, denominator, fe)
                   : interpolate(near.x, far.x, fraction);
    if (x == near.x) {
        // If a valid root is between adjacent floats, this samples the nearest
        // representable neighbor toward the opposite-sign endpoint.
        x = std::nextafter(near.x, far.x);
    }
    return x;
}

std::optional<double> inverse_quadratic(const Sample& a, const Sample& b,
                                         const Sample& c) {
    if (a.x == c.x || b.x == c.x || a.value == b.value ||
        a.value == c.value || b.value == c.value) {
        return std::nullopt;
    }
    const Sample& p = best(a, b);
    const Sample& q = &p == &a ? b : a;
    const int xe = std::ilogb(std::max({std::abs(p.x), std::abs(q.x), std::abs(c.x)}));
    const int fe = std::ilogb(std::max({std::abs(p.value), std::abs(q.value), std::abs(c.value)}));
    const double px = std::scalbn(p.x, -xe), qx = std::scalbn(q.x, -xe),
                 cx = std::scalbn(c.x, -xe);
    const double pf = std::scalbn(p.value, -fe), qf = std::scalbn(q.value, -fe),
                 cf = std::scalbn(c.value, -fe);
    if (px == qx || px == cx || qx == cx || pf == qf || pf == cf || qf == cf) {
        return std::nullopt;
    }
    // The inverse Lagrange interpolating polynomial at f=0, expressed as
    // an offset from p to reduce coordinate cancellation. Scaling by powers
    // of two protects the differences from range overflow. A degenerate or
    // numerically unsafe proposal is harmless: it is never evaluated.
    const double wq = (pf / (qf - pf)) * (cf / (qf - cf));
    const double wc = (pf / (cf - pf)) * (qf / (cf - qf));
    const double x = std::scalbn(std::fma(qx - px, wq, std::fma(cx - px, wc, px)), xe);
    if (!strictly_inside(x, a.x, b.x)) {
        return std::nullopt;
    }
    return x;
}

} // namespace

ScalarRootResult solve_scalar_root_bracketed(
    const std::function<double(double)>& function, double lower, double upper,
    const ScalarRootOptions& options) {
    if (!function || !std::isfinite(lower) || !std::isfinite(upper) || lower > upper ||
        !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance < 0. ||
        !std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0. ||
        (options.absolute_tolerance == 0. && options.relative_tolerance == 0.) ||
        options.maximum_evaluations == 0) {
        throw std::invalid_argument("Invalid bracketed scalar root problem or options");
    }
    ScalarRootResult result;
    result.bracket_lower = lower;
    result.bracket_upper = upper;
    const auto evaluate = [&](double x, Sample& sample) {
        if (result.evaluations == options.maximum_evaluations) {
            result.status = NumericalStatus::max_iterations;
            return false;
        }
        ++result.evaluations;
        const double value = function(x);
        if (!std::isfinite(value)) {
            result.status = NumericalStatus::numerical_failure;
            return false;
        }
        sample = {x, value};
        return true;
    };
    const auto retain = [&](const Sample& sample) {
        result.estimate = sample.x;
        result.residual = sample.value;
    };
    const auto set_bracket = [&](const Sample& a, const Sample& b) {
        result.bracket_lower = a.x;
        result.bracket_upper = b.x;
        result.lower_residual = a.value;
        result.upper_residual = b.value;
        retain(best(a, b));
    };
    const auto zero = [&](const Sample& sample) {
        set_bracket(sample, sample);
        result.bracketed = true;
        result.status = NumericalStatus::success;
    };
    Sample a, b;
    if (!evaluate(lower, a)) return result;
    result.lower_residual = a.value;
    retain(a);
    if (a.value == 0.) {
        zero(a);
        return result;
    }
    if (lower == upper) {
        set_bracket(a, a);
        result.status = NumericalStatus::infeasible;
        return result;
    }
    if (!evaluate(upper, b)) return result;
    set_bracket(a, b);
    if (b.value == 0.) {
        zero(b);
        return result;
    }
    if (!opposite(a.value, b.value)) {
        result.status = NumericalStatus::infeasible;
        return result;
    }
    result.bracketed = true;
    std::optional<Sample> c;
    bool poor_contraction = false;
    for (;;) {
        if (width_met(a.x, b.x, options)) {
            result.status = NumericalStatus::success;
            return result;
        }
        if (std::nextafter(a.x, b.x) == b.x) {
            result.status = NumericalStatus::tolerance_not_met;
            return result;
        }
        // At most one poorly contracting interpolation step.
        // The next step bisects, preventing false-position endpoint locking.
        const bool bisect = poor_contraction;
        double x = std::numeric_limits<double>::quiet_NaN();
        if (!bisect) {
            const auto candidate = c ? inverse_quadratic(a, b, *c) : std::nullopt;
            x = candidate ? *candidate : secant(a, b);
        }
        if (!strictly_inside(x, a.x, b.x)) {
            x = interpolate(a.x, b.x, 0.5);
            if (!strictly_inside(x, a.x, b.x)) x = std::nextafter(a.x, b.x);
        }
        // This is a conservative progress diagnostic, not a convergence test.
        // Accepting an interior point always preserves the sign bracket.
        const double quarter = interpolate(a.x, b.x, 0.25);
        const double three_quarters = interpolate(a.x, b.x, 0.75);
        Sample u;
        if (!evaluate(x, u)) return result;
        ++result.iterations;
        if (u.value == 0.) {
            zero(u);
            return result;
        }
        const bool replace_upper = opposite(a.value, u.value);
        const bool substantial = replace_upper ? u.x <= three_quarters : u.x >= quarter;
        poor_contraction = !substantial && !bisect;
        if (replace_upper) {
            c = b;
            b = u;
        } else {
            c = a;
            a = u;
        }
        set_bracket(a, b);
    }
}

} // namespace control_library

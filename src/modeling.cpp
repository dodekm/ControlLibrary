#include <control_library/modeling.hpp>

#include "finite_difference_internal.hpp"
#include "quadratic_cost_accumulator.hpp"
#include <unsupported/Eigen/MatrixFunctions>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::invalid_argument(message);
}
void finite(const Vector& v, const char* message) {
    if (!v.allFinite())
        throw std::invalid_argument(message);
}
void finite(const Matrix& m, const char* message) {
    if (!m.allFinite())
        throw std::invalid_argument(message);
}
void check_vector(const Vector& v, Eigen::Index n, const char* name) {
    if (v.size() != n)
        throw std::invalid_argument(std::string(name) + " has wrong dimension");
    finite(v, "callback returned non-finite values");
}
Vector eval_f(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u) {
    Vector v = s.f(x, u);
    check_vector(v, s.state_dimension, "f(x,u)");
    return v;
}
Vector eval_h(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u) {
    if (s.output_dimension == 0)
        return Vector(0);
    Vector v = s.h(x, u);
    check_vector(v, s.output_dimension, "h(x,u)");
    return v;
}
Vector eval_g(const NonlinearDiscreteSystem& s, const Vector& x, const Vector& u) {
    Vector v = s.g(x, u);
    check_vector(v, s.state_dimension, "g(x,u)");
    return v;
}
// Retain the ordinary tableau expressions on well-scaled data. When
// a stage product or the derivative sum cannot be represented, compute
// the same linear combination in binary-scaled units before rounding.
struct ScaledNumber {
    double fraction{};
    int exponent{};
};
ScaledNumber normalized(double fraction, int exponent) {
    if (fraction == 0.) return {fraction, 0};
    int shift;
    const double mantissa = std::frexp(fraction, &shift);
    return {mantissa, exponent + shift};
}
ScaledNumber scaled(double x) { return normalized(x, 0); }
ScaledNumber scaled_add(ScaledNumber a, ScaledNumber b) {
    if (a.fraction == 0.) return b;
    if (b.fraction == 0.) return a;
    if (a.exponent < b.exponent) std::swap(a, b);
    return normalized(a.fraction + std::scalbn(b.fraction, b.exponent - a.exponent), a.exponent);
}
ScaledNumber scaled_negate(ScaledNumber x) { return {-x.fraction, x.exponent}; }
ScaledNumber scaled_multiply(ScaledNumber a, ScaledNumber b) {
    return normalized(a.fraction * b.fraction, a.exponent + b.exponent);
}
ScaledNumber scaled_divide(ScaledNumber a, ScaledNumber b) {
    return normalized(a.fraction / b.fraction, a.exponent - b.exponent);
}
double scaled_value(ScaledNumber x) { return std::scalbn(x.fraction, x.exponent); }

struct ScaledExpansion {
    ScaledNumber high, low;
};
ScaledExpansion sum_with_residual(ScaledNumber a, ScaledNumber b) {
    if (a.fraction == 0.) return {b, {}};
    if (b.fraction == 0.) return {a, {}};
    if (a.exponent < b.exponent) std::swap(a, b);
    if (a.exponent - b.exponent > 54) return {a, b};
    const double shifted = std::scalbn(b.fraction, b.exponent - a.exponent);
    const double sum = a.fraction + shifted;
    const double virtual_b = sum - a.fraction;
    const double error = (a.fraction - (sum - virtual_b)) + (shifted - virtual_b);
    return {normalized(sum, a.exponent), normalized(error, a.exponent)};
}
void accumulate(ScaledExpansion& sum, ScaledNumber term) {
    const auto leading = sum_with_residual(sum.high, term);
    const auto trailing = sum_with_residual(sum.low, leading.low);
    const auto combined = sum_with_residual(leading.high, trailing.high);
    sum = sum_with_residual(combined.high, scaled_add(combined.low, trailing.low));
}
struct WeightedDerivative {
    double coefficient;
    const Vector* value;
};

// A single range guard per stage combines ordinary derivative validation
// with the decision to use the exceptional evaluator. All Fehlberg/RK4
// tableau rows have absolute coefficient sum < 32. If |x| <= max/2 and
// |k| <= max/(64*max(1,|h|)), every ordinary intermediate and endpoint
// combination stays finite. This avoids extra state scans on that fast path.
struct RungeKuttaRange {
    explicit RungeKuttaRange(const Vector& x, double h)
        : limit((std::numeric_limits<double>::max() / 64.) / std::max(1., std::abs(h))),
          exceptional(std::abs(h) < 512. * std::numeric_limits<double>::min() ||
                      std::abs(h) > 0x1p512 ||
                      x.cwiseAbs().maxCoeff() > std::numeric_limits<double>::max() / 2.) {}
    double limit;
    bool exceptional;
};
bool ordinary_derivative_range(const Vector& value, double limit) {
    constexpr double threshold = 512. * std::numeric_limits<double>::min();
    if constexpr (std::numeric_limits<double>::is_iec559 && sizeof(double) == sizeof(std::uint64_t) &&
                  std::numeric_limits<double>::digits == 53 &&
                  std::numeric_limits<double>::max_exponent == 1024) {
        // Binary64 nonnegative magnitude encodings have numerical order.
        // One unsigned range predicate per component covers zero, finite
        // safe magnitudes, tiny values, infinity and NaN. memcpy avoids
        // type-punning aliasing, and the fallback below handles other FP formats.
        constexpr std::uint64_t magnitude_mask = std::uint64_t{0x7fffffffffffffffULL};
        constexpr std::uint64_t lower = std::uint64_t{10} << 52; // 2^-1013
        std::uint64_t upper, threshold_bits;
        std::memcpy(&upper, &limit, sizeof upper);
        std::memcpy(&threshold_bits, &threshold, sizeof threshold_bits);
        if (threshold_bits == lower && upper >= lower) {
            const std::uint64_t width = upper - lower;
            std::uint64_t outside = 0;
            for (Eigen::Index i = 0; i < value.size(); ++i) {
                std::uint64_t bits;
                std::memcpy(&bits, value.data() + i, sizeof bits);
                const std::uint64_t magnitude = bits & magnitude_mask;
                outside |= static_cast<std::uint64_t>((magnitude != 0) & (magnitude - lower > width));
            }
            return outside == 0;
        }
    }
    const auto magnitude = value.array().abs();
    return ((magnitude == 0.) || ((magnitude >= threshold) && (magnitude <= limit))).all();
}
Vector eval_rk(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u,
               RungeKuttaRange& range) {
    Vector value = s.f(x, u);
    if (value.size() != s.state_dimension)
        throw std::invalid_argument("f(x,u) has wrong dimension");
    if (!range.exceptional) {
        if (ordinary_derivative_range(value, range.limit))
            return value;
        range.exceptional = true;
    }
    finite(value, "callback returned non-finite values");
    return value;
}

void scaled_weighted_update(Vector& result, const Vector* base, double h,
                            std::initializer_list<WeightedDerivative> derivatives,
                            bool stage, const Vector* reference = nullptr) {
    const auto step = scaled(h);
    for (Eigen::Index i = 0; i < result.size(); ++i) {
        ScaledExpansion sum{base ? scaled((*base)(i)) : ScaledNumber{}, {}};
        for (const auto& derivative : derivatives) {
            auto value = scaled((*derivative.value)(i));
            // Subtract a common derivative in scaled units for a zero-sum
            // embedded error formula. This preserves exact cancellation of
            // constant RHS even when raw derivative differences overflow.
            if (reference)
                value = scaled_add(value, scaled_negate(scaled((*reference)(i))));
            const auto term = scaled_multiply(scaled_multiply(step, scaled(derivative.coefficient)), value);
            accumulate(sum, term);
        }
        result(i) = scaled_value(scaled_add(sum.high, sum.low));
    }
    if (stage && !result.allFinite())
        throw std::invalid_argument("Runge-Kutta stage produced non-finite state");
}

ScaledNumber norm_scaled(const Vector& x) {
    const double norm = x.stableNorm();
    if (std::isfinite(norm)) return scaled(norm);
    // The true norm can exceed binary64 even when the subsequent relative
    // tolerance product, or the ratio of two such norms, is representable.
    const double largest = x.cwiseAbs().maxCoeff();
    double sum = 0.;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        const double ratio = x(i) / largest;
        sum += ratio * ratio;
    }
    return scaled_multiply(scaled(largest), scaled(std::sqrt(sum)));
}
ScaledNumber max_positive(ScaledNumber a, ScaledNumber b) {
    if (a.fraction == 0.) return b;
    if (b.fraction == 0.) return a;
    return a.exponent != b.exponent ? (a.exponent > b.exponent ? a : b) :
                                      (a.fraction >= b.fraction ? a : b);
}
double fehlberg_ratio(const Vector& error, const Vector& x, const Vector& y,
                      const ODEIntegrationOptions& options, bool exceptional) {
    if (exceptional && !error.allFinite())
        return std::numeric_limits<double>::infinity();
    const double err = error.stableNorm();
    const double norm = options.relative_tolerance == 0. ? 0. :
                        std::max(x.stableNorm(), y.stableNorm());
    const double scale = options.absolute_tolerance + options.relative_tolerance * norm;
    if (std::isfinite(err) && std::isfinite(scale))
        return err / scale;
    ScaledNumber tolerance = scaled(options.absolute_tolerance);
    if (options.relative_tolerance > 0.) {
        const auto magnitude = max_positive(norm_scaled(x), norm_scaled(y));
        tolerance = scaled_add(tolerance, scaled_multiply(scaled(options.relative_tolerance), magnitude));
    }
    return scaled_value(scaled_divide(norm_scaled(error), tolerance));
}

Vector k4(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u, double h) {
    RungeKuttaRange range(x, h);
    const Vector k1 = eval_rk(s, x, u, range);
    Vector intermediate = x;
    if (range.exceptional)
        scaled_weighted_update(intermediate, &x, h, {{.5, &k1}}, true);
    else
        intermediate.noalias() = x + 0.5 * h * k1;
    const Vector k2 = eval_rk(s, intermediate, u, range);
    if (range.exceptional)
        scaled_weighted_update(intermediate, &x, h, {{.5, &k2}}, true);
    else
        intermediate.noalias() = x + 0.5 * h * k2;
    const Vector k3 = eval_rk(s, intermediate, u, range);
    if (range.exceptional)
        scaled_weighted_update(intermediate, &x, h, {{1., &k3}}, true);
    else
        intermediate.noalias() = x + h * k3;
    const Vector k4v = eval_rk(s, intermediate, u, range);
    if (!range.exceptional)
        return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4v);
    Vector result(x.size());
    scaled_weighted_update(result, &x, h, {{1. / 6., &k1}, {1. / 3., &k2},
                                             {1. / 3., &k3}, {1. / 6., &k4v}}, false);
    return result;
}
// These systems are autonomous. Measure elapsed time from zero: advancing
// absolute time directly may absorb or quantize steps at a large time origin.
struct IntegrationClock {
    double start;
    double finish;
    double span = std::abs(finish - start);
    double direction = finish > start ? 1.0 : -1.0;
    double elapsed = 0.0;

    double remaining() const {
        return span - elapsed;
    }
    bool can_advance(double step, ODEIntegrationResult& r) const {
        if (std::isfinite(span) && elapsed + step > elapsed)
            return true;
        r.status = NumericalStatus::numerical_failure;
        r.message = "Integration time cannot advance representably";
        return false;
    }
    void accept(double step, ODEIntegrationResult& r) {
        elapsed = step == remaining() ? span : elapsed + step;
        r.reached_time = elapsed == span ? finish : start + direction * elapsed;
        ++r.accepted_steps;
    }
};

template <typename Model>
void validate_state_space(const Model& m) {
    require(m.A.rows() > 0 && m.A.rows() == m.A.cols(), "A must be nonempty and square");
    require(m.B.rows() == m.A.rows() && m.C.cols() == m.A.cols(),
            "state-space dimensions are inconsistent");
    require(m.D.rows() == m.C.rows() && m.D.cols() == m.B.cols(), "D dimensions are inconsistent");
    finite(m.A, "A contains non-finite values");
    finite(m.B, "B contains non-finite values");
    finite(m.C, "C contains non-finite values");
    finite(m.D, "D contains non-finite values");
}
// Only replay rows whose ordinary update was nonfinite. Validated finite
// coefficients and coordinates can have out-of-range individual products or
// partial dot products even when the complete next state fits binary64.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void repair_discrete_step_range(const DiscreteStateSpace& model, const Vector& state,
                                const Vector& input, Vector& next) {
    using Sum = detail::QuadraticCostAccumulator;
    for (Eigen::Index i = 0; i < next.size(); ++i) {
        if (std::isfinite(next(i))) continue;
        Sum sum;
        for (Eigen::Index j = 0; j < state.size(); ++j) {
            if (model.A(i, j) != 0.0 && state(j) != 0.0)
                sum.add(Sum::split(model.A(i, j)), Sum::split(state(j)), 1.0, false);
        }
        for (Eigen::Index j = 0; j < input.size(); ++j) {
            if (model.B(i, j) != 0.0 && input(j) != 0.0)
                sum.add(Sum::split(model.B(i, j)), Sum::split(input(j)), 1.0, false);
        }
        next(i) = sum.finish();
        if (!std::isfinite(next(i)))
            throw std::invalid_argument("discrete step produced non-finite values");
    }
}

} // namespace

void validate(const ContinuousStateSpace& m) {
    validate_state_space(m);
}
void validate(const DiscreteStateSpace& m) {
    validate_state_space(m);
    require(std::isfinite(m.sample_time) && m.sample_time > 0.0,
            "sample_time must be finite and positive");
}
void NonlinearContinuousSystem::validate() const {
    require(state_dimension > 0 && input_dimension >= 0 && output_dimension >= 0,
            "invalid nonlinear system dimensions");
    require(static_cast<bool>(f), "continuous system requires f");
    require(output_dimension == 0 || static_cast<bool>(h), "nonzero output dimension requires h");
}
void NonlinearDiscreteSystem::validate() const {
    require(state_dimension > 0 && input_dimension >= 0 && output_dimension >= 0,
            "invalid nonlinear system dimensions");
    require(std::isfinite(sample_time) && sample_time > 0.0,
            "sample_time must be finite and positive");
    require(static_cast<bool>(g), "discrete system requires g");
    require(output_dimension == 0 || static_cast<bool>(h), "nonzero output dimension requires h");
}
Vector step(const NonlinearDiscreteSystem& s, const Vector& x, const Vector& u) {
    s.validate();
    check_vector(x, s.state_dimension, "state");
    check_vector(u, s.input_dimension, "input");
    return eval_g(s, x, u);
}
Vector output(const NonlinearDiscreteSystem& s, const Vector& x, const Vector& u) {
    s.validate();
    check_vector(x, s.state_dimension, "state");
    check_vector(u, s.input_dimension, "input");
    if (s.output_dimension == 0)
        return Vector(0);
    Vector y = s.h(x, u);
    check_vector(y, s.output_dimension, "h(x,u)");
    return y;
}

Linearization linearize(const NonlinearContinuousSystem& s, const OperatingPoint& p, double eps) {
    s.validate();
    require(std::isfinite(eps) && eps > 0.0, "finite_difference_step must be finite and positive");
    check_vector(p.state, s.state_dimension, "operating state");
    check_vector(p.input, s.input_dimension, "operating input");
    Linearization out;
    out.model.A.resize(s.state_dimension, s.state_dimension);
    out.model.B.resize(s.state_dimension, s.input_dimension);
    out.model.C.resize(s.output_dimension, s.state_dimension);
    out.model.D.resize(s.output_dimension, s.input_dimension);
    out.state_drift = eval_f(s, p.state, p.input);
    out.output_offset = eval_h(s, p.state, p.input);
    if (p.output.size() != 0) {
        check_vector(p.output, s.output_dimension, "operating output");
    }
    // Keep the actual nominal model measurement until differentiation is
    // complete. A caller-supplied output offset is not a callback value.
    const auto differentiate = [&](Vector& argument, const Vector& state, const Vector& input,
                                   Matrix& dynamics, Matrix& measurement) {
        for (Eigen::Index j = 0; j < argument.size(); ++j) {
            const double nominal = argument(j);
            const auto interval =
                detail::central_difference_interval(nominal, eps * std::max(1.0, std::abs(nominal)));
            argument(j) = interval.upper;
            const Vector f_plus = eval_f(s, state, input);
            argument(j) = interval.lower;
            const Vector f_minus = eval_f(s, state, input);
            argument(j) = nominal;
            detail::difference_column_at_center(dynamics.col(j), f_plus, f_minus,
                                                out.state_drift, nominal, interval);
            if (s.output_dimension) {
                argument(j) = interval.upper;
                const Vector h_plus = eval_h(s, state, input);
                argument(j) = interval.lower;
                const Vector h_minus = eval_h(s, state, input);
                argument(j) = nominal;
                detail::difference_column_at_center(measurement.col(j), h_plus, h_minus,
                                                    out.output_offset, nominal, interval);
            }
        }
    };
    Vector perturbed_state = p.state;
    differentiate(perturbed_state, perturbed_state, p.input, out.model.A, out.model.C);
    Vector perturbed_input = p.input;
    differentiate(perturbed_input, p.state, perturbed_input, out.model.B, out.model.D);
    if (p.output.size() != 0)
        out.output_offset = p.output;
    validate(out.model);
    return out;
}

Vector rk4_step(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u, double h) {
    s.validate();
    check_vector(x, s.state_dimension, "state");
    check_vector(u, s.input_dimension, "input");
    require(std::isfinite(h), "time_step must be finite");
    Vector y = k4(s, x, u, h);
    finite(y, "RK4 produced non-finite state");
    return y;
}
ODEIntegrationResult integrate_rk4(const NonlinearContinuousSystem& s, const Vector& x0,
                                   const Vector& u, double t0, double tf, double h) {
    s.validate();
    check_vector(x0, s.state_dimension, "initial_state");
    check_vector(u, s.input_dimension, "input");
    require(std::isfinite(t0) && std::isfinite(tf) && std::isfinite(h) && h > 0,
            "times must be finite and step_size positive");
    ODEIntegrationResult r;
    r.state = x0;
    r.reached_time = t0;
    if (tf == t0)
        return r;
    const IntegrationClock clock{t0, tf};
    if (!std::isfinite(clock.span) || clock.span - h == clock.span) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "RK4 step too small to resolve the requested interval";
        return r;
    }
    // Fixed autonomous steps belong to the represented elapsed grid k*h,
    // not to a sequence of rounded elapsed += h additions. An integer
    // count within this limit converts exactly to the floating-point type.
    const double count_limit = std::min(
        static_cast<double>(std::numeric_limits<Eigen::Index>::max()),
        std::ldexp(1.0, std::numeric_limits<double>::digits));
    if (std::fma(-count_limit, h, clock.span) > 0.0) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "RK4 fixed step count exceeds the exactly representable grid";
        return r;
    }
    for (;;) {
        const double count = static_cast<double>(r.accepted_steps);
        const double next_count = count + 1.0;
        // Test the sign of the physical residual after the full next step
        // without rounding its product first. A positive residual is a
        // nonzero multiple of the least binary64 subnormal: even a genuine
        // final step much smaller than the spacing of elapsed time survives.
        const bool last = std::fma(-next_count, h, clock.span) <= 0.0;
        const double step = last ? std::fma(-count, h, clock.span) : h;
        if (!(step > 0.0) || !std::isfinite(step)) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "Integration time cannot advance representably";
            return r;
        }
        Vector next = k4(s, r.state, u, clock.direction * step);
        if (!next.allFinite()) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "RK4 produced non-finite state";
            return r;
        }
        r.state.swap(next);
        ++r.accepted_steps;
        if (last) {
            r.reached_time = tf;
            return r;
        }
        // Absolute time is only a diagnostic for an autonomous plant. It
        // may round onto the previous timestamp at a coarse clock origin.
        r.reached_time = std::clamp(std::fma(clock.direction * next_count, h, t0),
                                    std::min(t0, tf), std::max(t0, tf));
    }
}

ODEIntegrationResult integrate_adaptive_rk(const NonlinearContinuousSystem& s, const Vector& x0,
                                           const Vector& u, double t0, double tf,
                                           const ODEIntegrationOptions& o) {
    s.validate();
    check_vector(x0, s.state_dimension, "initial_state");
    check_vector(u, s.input_dimension, "input");
    require(std::isfinite(t0) && std::isfinite(tf), "integration times must be finite");
    require(std::isfinite(o.absolute_tolerance) && o.absolute_tolerance > 0 &&
                std::isfinite(o.relative_tolerance) && o.relative_tolerance >= 0,
            "invalid error tolerances");
    require(std::isfinite(o.minimum_step) && o.minimum_step > 0 && std::isfinite(o.initial_step) &&
                o.initial_step >= 0,
            "invalid step bounds");
    require(std::isfinite(o.maximum_step) &&
                (o.maximum_step == 0 || o.maximum_step >= o.minimum_step) && o.maximum_steps > 0,
            "invalid integration limits");
    ODEIntegrationResult r;
    r.state = x0;
    r.reached_time = t0;
    if (tf == t0)
        return r;
    IntegrationClock clock{t0, tf};
    double h = o.initial_step > 0 ? o.initial_step : clock.span / 100.0;
    if (o.maximum_step > 0)
        h = std::min(h, o.maximum_step);
    h = std::max(h, o.minimum_step);
    for (Eigen::Index it = 0; it < o.maximum_steps && clock.remaining() > 0; ++it) {
        h = std::min(h, clock.remaining());
        if (!clock.can_advance(h, r))
            return r;
        const double hs = clock.direction * h;
        RungeKuttaRange range(r.state, hs);
        const Vector k1 = eval_rk(s, r.state, u, range);
        Vector stage(r.state.size());
        if (range.exceptional)
            scaled_weighted_update(stage, &r.state, hs, {{1. / 4., &k1}}, true);
        else
            stage.noalias() = r.state + hs * (1.0 / 4) * k1;
        const Vector k2 = eval_rk(s, stage, u, range);
        if (range.exceptional)
            scaled_weighted_update(stage, &r.state, hs, {{3. / 32., &k1}, {9. / 32., &k2}}, true);
        else
            stage.noalias() = r.state + hs * ((3.0 / 32) * k1 + (9.0 / 32) * k2);
        const Vector k3 = eval_rk(s, stage, u, range);
        if (range.exceptional)
            scaled_weighted_update(stage, &r.state, hs, {{1932. / 2197., &k1}, {-7200. / 2197., &k2},
                                                         {7296. / 2197., &k3}}, true);
        else
            stage.noalias() = r.state + hs * ((1932.0 / 2197) * k1 - (7200.0 / 2197) * k2 +
                                              (7296.0 / 2197) * k3);
        const Vector k4v = eval_rk(s, stage, u, range);
        if (range.exceptional)
            scaled_weighted_update(stage, &r.state, hs, {{439. / 216., &k1}, {-8., &k2},
                            {3680. / 513., &k3}, {-845. / 4104., &k4v}}, true);
        else
            stage.noalias() = r.state + hs * ((439.0 / 216) * k1 - 8 * k2 + (3680.0 / 513) * k3 -
                                              (845.0 / 4104) * k4v);
        const Vector k5 = eval_rk(s, stage, u, range);
        if (range.exceptional)
            scaled_weighted_update(stage, &r.state, hs, {{-8. / 27., &k1}, {2., &k2},
                            {-3544. / 2565., &k3}, {1859. / 4104., &k4v}, {-11. / 40., &k5}}, true);
        else
            stage.noalias() = r.state + hs * (-(8.0 / 27) * k1 + 2 * k2 - (3544.0 / 2565) * k3 +
                                              (1859.0 / 4104) * k4v - (11.0 / 40) * k5);
        const Vector k6 = eval_rk(s, stage, u, range);
        Vector y5(r.state.size());
        if (range.exceptional) {
            scaled_weighted_update(y5, &r.state, hs, {{16. / 135., &k1}, {6656. / 12825., &k3},
                            {28561. / 56430., &k4v}, {-9. / 50., &k5}, {2. / 55., &k6}}, false);
            if (!y5.allFinite()) {
                r.status = NumericalStatus::numerical_failure;
                r.message = "adaptive RK generated non-finite values";
                return r;
            }
        } else {
            y5.noalias() = r.state + hs * ((16.0 / 135) * k1 + (6656.0 / 12825) * k3 +
                                            (28561.0 / 56430) * k4v - (9.0 / 50) * k5 + (2.0 / 55) * k6);
        }
        // Difference the two Fehlberg tableau weights, not the rounded
        // endpoints. Their sum is zero, so a constant RHS cancels exactly
        // when all derivatives are expressed relative to the last stage.
        constexpr double e1 = 1. / 360., e3 = -128. / 4275., e4 = -2197. / 75240., e5 = 1. / 50.;
        Vector error(r.state.size());
        if (range.exceptional)
            scaled_weighted_update(error, nullptr, hs, {{e1, &k1}, {e3, &k3}, {e4, &k4v}, {e5, &k5}},
                                   false, &k6);
        else
            error.noalias() = hs * (e1 * (k1 - k6) + e3 * (k3 - k6) + e4 * (k4v - k6) + e5 * (k5 - k6));
        const double ratio = fehlberg_ratio(error, r.state, y5, o, range.exceptional);
        if (std::isnan(ratio)) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "adaptive RK generated non-finite error ratio";
            return r;
        }
        if (ratio <= 1.0) {
            r.state = y5;
            clock.accept(h, r);
        } else
            ++r.rejected_steps;
        const double factor = ratio == 0 ? 5.0 : std::clamp(0.9 * std::pow(ratio, -0.2), 0.1, 5.0);
        double next = h * factor;
        if (o.maximum_step > 0)
            next = std::min(next, o.maximum_step);
        // A proposed step below the floor does not prove that the floor fails.
        // Retry at the floor unless that step (or a shorter final step) was rejected.
        if (ratio > 1.0 && h <= o.minimum_step) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "required step fell below minimum_step";
            return r;
        }
        h = std::max(next, o.minimum_step);
    }
    if (clock.remaining() > 0) {
        r.status = NumericalStatus::max_iterations;
        r.message = "maximum_steps exhausted";
    }
    return r;
}

DiscreteStateSpace discretize_zoh(const ContinuousStateSpace& m, double ts) {
    validate(m);
    require(std::isfinite(ts) && ts > 0, "sample_time must be finite and positive");
    const Eigen::Index n = m.A.rows(), q = m.B.cols();
    DiscreteStateSpace d;
    if (m.A.isDiagonal(0.0)) {
        // Independent state modes have exact scalar ZOH coefficients.
        // Do not let the magnitude of an unrelated input column dictate
        // the scaling of an augmented exponential and round A*T away.
        d.A = Matrix::Zero(n, n);
        d.B.resize(n, q);
        for (Eigen::Index i = 0; i < n; ++i) {
            const double a = m.A(i, i);
            const double exponent = a * ts;
            d.A(i, i) = std::exp(exponent);
            if (!std::isfinite(d.A(i, i)))
                throw std::invalid_argument("A contains non-finite values");
            // With a subnormal pole-time product, restoring expm1(a*T)/a
            // could magnify the rounding of a*T despite a finite T. The
            // relative correction to the held-input integral is then below
            // binary64 precision, so use its limit T directly.
            if (std::abs(exponent) < std::numeric_limits<double>::min()) {
                d.B.row(i) = ts * m.B.row(i);
                continue;
            }
            const double numerator = std::expm1(exponent);
            const double gain = numerator / a;
            if (std::isfinite(gain) && gain >= std::numeric_limits<double>::min()) {
                d.B.row(i) = gain * m.B.row(i);
            } else {
                // The scalar held-input gain can overflow or underflow on
                // its own while B times that gain remains representable.
                const auto ratio = scaled_divide(scaled(numerator), scaled(a));
                for (Eigen::Index j = 0; j < q; ++j)
                    d.B(i, j) = scaled_value(scaled_multiply(scaled(m.B(i, j)), ratio));
            }
        }
    } else {
        Matrix aug = Matrix::Zero(n + q, n + q);
        aug.topLeftCorner(n, n) = m.A;
        aug.topRightCorner(n, q) = m.B;
        const Matrix e = (aug * ts).exp();
        d.A = e.topLeftCorner(n, n);
        d.B = e.topRightCorner(n, q);
    }
    d.C = m.C;
    d.D = m.D;
    d.sample_time = ts;
    validate(d);
    return d;
}
Vector step(const DiscreteStateSpace& m, const Vector& x, const Vector& u) {
    validate(m);
    check_vector(x, m.A.cols(), "state");
    check_vector(u, m.B.cols(), "input");
    Vector y = m.A * x + m.B * u;
    if (!y.allFinite()) repair_discrete_step_range(m, x, u, y);
    return y;
}
} // namespace control_library

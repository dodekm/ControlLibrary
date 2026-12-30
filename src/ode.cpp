#include <control_library/ode.hpp>

#include "finite_difference_internal.hpp"
#include "ode_internal.hpp"
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
bool finite(const Vector& x) {
    return x.allFinite();
}
Vector eval_rhs(const TimedRhs& f, double t, const Vector& x) {
    Vector y = f(t, x);
    if (y.size() != x.size() || !finite(y))
        throw std::runtime_error("RHS returned wrong-sized or non-finite value");
    return y;
}
Vector eval(const TimedRhs& f, double t, const Vector& x) {
    if (!std::isfinite(t) || !finite(x))
        throw std::runtime_error("Non-finite ODE stage");
    return eval_rhs(f, t, x);
}

struct StageDerivative {
    double coefficient;
    const Vector* value;
};

// The ordinary tableau can overflow a weighted derivative, its sum, or the
// increment h*sum even if the complete stage x+h*sum is representable. Redo
// only nonfinite components as exact sums of the existing binary64 terms.
void recover_stage_range(Vector& stage, const Vector& base, double h,
                         std::initializer_list<StageDerivative> terms) {
    const auto one = detail::QuadraticCostAccumulator::split(1.0);
    const auto step = detail::QuadraticCostAccumulator::split(h);
    for (Eigen::Index i = 0; i < stage.size(); ++i) {
        if (std::isfinite(stage(i)))
            continue;
        detail::QuadraticCostAccumulator sum;
        if (base(i) != 0.0)
            sum.add(detail::QuadraticCostAccumulator::split(base(i)), one, 1.0, false);
        for (const auto& term : terms) {
            const double value = (*term.value)(i);
            if (value != 0.0 && term.coefficient != 0.0)
                sum.add(step, detail::QuadraticCostAccumulator::split(term.coefficient), value, false);
        }
        stage(i) = sum.finish();
    }
}

template <typename Recover>
Vector eval_explicit_stage(const TimedRhs& f, double t, Vector& stage, Recover&& recover) {
    // Same time/state validation as eval() on the ordinary path. No second
    // scan or construction of fallback terms unless a stage is nonfinite.
    if (!std::isfinite(t))
        throw std::runtime_error("Non-finite ODE stage");
    if (!finite(stage)) {
        recover();
        if (!finite(stage))
            throw std::runtime_error("Non-finite ODE stage");
    }
    return eval_rhs(f, t, stage);
}

bool difference_jacobian(const TimedRhs& f, double t, const Vector& state, const Vector& base_rhs,
                         Vector& positive, Vector& negative, Matrix& jacobian) {
    const double scale = std::sqrt(std::numeric_limits<double>::epsilon());
    positive = state;
    negative = state;
    for (Eigen::Index col = 0; col < state.size(); ++col) {
        const double center = state(col);
        const double offset = scale * std::max(1.0, std::abs(center));
        positive(col) = center + offset;
        negative(col) = center - offset;
        // The base evaluation already checked the time and unchanged entries.
        // At the range limit, the inward displacement still gives a derivative.
        if (!std::isfinite(positive(col))) {
            detail::difference_column(jacobian.col(col), base_rhs, eval_rhs(f, t, negative),
                                      center - negative(col));
        } else if (!std::isfinite(negative(col))) {
            detail::difference_column(jacobian.col(col), eval_rhs(f, t, positive), base_rhs,
                                      positive(col) - center);
        } else {
            // The actual rounded displacement can differ from offset near
            // binade boundaries. Both finite probes remain within the small
            // relative perturbation, so their separation is representable.
            const detail::CentralDifferenceInterval interval{
                negative(col), positive(col), positive(col) - negative(col), false};
            detail::difference_column_at_center(jacobian.col(col), eval_rhs(f, t, positive),
                                                eval_rhs(f, t, negative), base_rhs, center,
                                                interval);
        }
        positive(col) = center;
        negative(col) = center;
    }
    return jacobian.allFinite();
}

Vector dense(const Vector& x0, const Vector& x1, const Vector& f0, const Vector& f1, double h,
             double q) {
    const double q2 = q * q, q3 = q2 * q;
    const double a = 2 * q3 - 3 * q2 + 1, b = -2 * q3 + 3 * q2;
    const double c = q3 - 2 * q2 + q, d = q3 - q2;
    Vector state = a * x0 + b * x1 + c * h * f0 + d * h * f1;
    if (state.allFinite())
        return state;

    // A Hermite derivative contribution or intermediate sum can overflow
    // although the complete interpolant is finite. Retain the ordinary
    // finite components and sum the exceptional represented terms before
    // rounding once, just as for nonfinite explicit trial-stage components.
    const auto one = detail::QuadraticCostAccumulator::split(1.0);
    const auto step = detail::QuadraticCostAccumulator::split(h);
    const auto fa = detail::QuadraticCostAccumulator::split(a);
    const auto fb = detail::QuadraticCostAccumulator::split(b);
    const auto fc = detail::QuadraticCostAccumulator::split(c);
    const auto fd = detail::QuadraticCostAccumulator::split(d);
    for (Eigen::Index i = 0; i < state.size(); ++i) {
        if (std::isfinite(state(i)))
            continue;
        detail::QuadraticCostAccumulator sum;
        if (a != 0.0 && x0(i) != 0.0)
            sum.add(fa, one, x0(i), false);
        if (b != 0.0 && x1(i) != 0.0)
            sum.add(fb, one, x1(i), false);
        if (c != 0.0 && f0(i) != 0.0)
            sum.add(fc, step, f0(i), false);
        if (d != 0.0 && f1(i) != 0.0)
            sum.add(fd, step, f1(i), false);
        state(i) = sum.finish();
    }
    if (!state.allFinite())
        throw std::runtime_error("Non-finite ODE event state during localization");
    return state;
}
// A tolerance scale can exceed binary64 even when its finite numerator
// has a representable normalized error. Evaluate the same positive sum
// and quotient by separating the denominator's binary exponent; do not
// treat overflowed scales as infinite or change the convergence criterion.
double overflowed_tolerance_ratio(double value, double a, double b, double scale,
                                  const TimedOdeOptions& o) {
    const double magnitude = std::max(std::abs(a), std::abs(b));
    if (scale != std::numeric_limits<double>::infinity() || !std::isfinite(value) ||
        !std::isfinite(a) || !std::isfinite(b)) {
        throw std::runtime_error("Non-finite ODE error or scale");
    }
    if (value == 0.0)
        return value;
    const auto one = detail::QuadraticCostAccumulator::split(1.0);
    detail::QuadraticCostAccumulator denominator;
    denominator.add(detail::QuadraticCostAccumulator::split(o.absolute_tolerance), one, 1.0, false);
    if (o.relative_tolerance != 0.0 && magnitude != 0.0) {
        denominator.add(detail::QuadraticCostAccumulator::split(o.relative_tolerance),
                        detail::QuadraticCostAccumulator::split(magnitude), 1.0, false);
    }
    const auto d = denominator.finish_scaled();
    int exponent = 0;
    const double numerator = std::frexp(value, &exponent);
    return std::scalbn(numerator / d.fraction, exponent - d.exponent);
}

double normerr(const Vector& e, const Vector& a, const Vector& b, const TimedOdeOptions& o) {
    Vector s = (o.absolute_tolerance * Vector::Ones(a.size()) +
                o.relative_tolerance * a.cwiseAbs().cwiseMax(b.cwiseAbs()))
                   .eval();
    const bool finite_scale = s.allFinite();
    if (!e.allFinite())
        throw std::runtime_error("Non-finite ODE error or scale");
    if (finite_scale)
        return (e.cwiseQuotient(s)).norm() / std::sqrt(double(a.size()));

    Vector normalized(e.size());
    for (Eigen::Index i = 0; i < s.size(); ++i) {
        normalized(i) = std::isfinite(s(i))
                            ? e(i) / s(i)
                            : overflowed_tolerance_ratio(e(i), a(i), b(i), s(i), o);
    }
    return normalized.norm() / std::sqrt(double(a.size()));
}
// The complete embedded error can exceed binary64 even when its
// dimensionless ratio to a large (possibly also overflowed) tolerance is
// finite. Recover only the nonfinite components after both ordinary error
// forms have been tried. Keep the centered tableau's constant-rate
// cancellation by summing h*e_i*(k_i-k_last) as represented products.
double recovered_explicit_error_norm(const Vector& error, const Vector& x, const Vector& y,
                                     double h, const Vector& last,
                                     std::initializer_list<StageDerivative> terms,
                                     const TimedOdeOptions& o) {
    Vector scale = (o.absolute_tolerance * Vector::Ones(x.size()) +
                    o.relative_tolerance * x.cwiseAbs().cwiseMax(y.cwiseAbs())).eval();
    Vector normalized(error.size());
    using Accumulator = detail::QuadraticCostAccumulator;
    const auto step = Accumulator::split(h);
    const auto one = Accumulator::split(1.0);
    for (Eigen::Index i = 0; i < error.size(); ++i) {
        if (std::isfinite(error(i))) {
            normalized(i) = std::isfinite(scale(i))
                                ? error(i) / scale(i)
                                : overflowed_tolerance_ratio(error(i), x(i), y(i), scale(i), o);
            continue;
        }
        if (!(scale(i) > 0.0) || !std::isfinite(x(i)) || !std::isfinite(y(i)))
            throw std::runtime_error("Non-finite ODE error or scale");
        Accumulator numerator;
        for (const auto& term : terms) {
            if (term.coefficient == 0.0)
                continue;
            const auto coefficient = Accumulator::split(term.coefficient);
            if ((*term.value)(i) != 0.0)
                numerator.add(step, coefficient, (*term.value)(i), false);
            if (last(i) != 0.0)
                numerator.add(step, coefficient, -last(i), false);
        }
        const auto n = numerator.finish_scaled();
        if (n.fraction == 0.0) {
            normalized(i) = 0.0;
            continue;
        }
        Accumulator::Scaled d;
        if (std::isfinite(scale(i))) {
            // Preserve the same rounded positive scale as the ordinary norm.
            d.fraction = std::frexp(scale(i), &d.exponent);
        } else {
            const double magnitude = std::max(std::abs(x(i)), std::abs(y(i)));
            Accumulator denominator;
            denominator.add(Accumulator::split(o.absolute_tolerance), one, 1.0, false);
            if (o.relative_tolerance != 0.0 && magnitude != 0.0)
                denominator.add(Accumulator::split(o.relative_tolerance),
                                Accumulator::split(magnitude), 1.0, false);
            d = denominator.finish_scaled();
        }
        normalized(i) = std::scalbn(n.fraction / d.fraction, n.exponent - d.exponent);
    }
    // A genuinely excessive normalized error may still overflow. It cannot
    // satisfy the tolerance and is rejected by the ordinary controller.
    return normalized.norm() / std::sqrt(double(x.size()));
}

// Normalize a scaled Euler companion difference without losing a finite
// error/tolerance ratio to intermediate overflow or underflow. The optional
// half factor preserves an adjacent-clock half-step before multiplication.
double scaled_euler_difference_error(Vector& normalized, const Vector& x, const Vector& y,
                                     const Vector& positive, const Vector& negative,
                                     double factor, bool half_factor, const TimedOdeOptions& o) {
    const double weight = half_factor ? 0.5 * factor : factor;
    const double normal_min = std::numeric_limits<double>::min();
    using Accumulator = detail::QuadraticCostAccumulator;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        if (negative(i) == positive(i)) {
            normalized(i) = 0.0;
            continue;
        }
        const double magnitude = std::max(std::abs(x(i)), std::abs(y(i)));
        const double scale = o.absolute_tolerance + o.relative_tolerance * magnitude;
        const double error = weight * (positive(i) - negative(i));
        if (std::abs(weight) >= normal_min && std::abs(error) >= normal_min &&
            std::isfinite(error) && std::isfinite(scale)) {
            normalized(i) = error / scale;
            continue;
        }
        // Opposite-sign rates can overflow in their difference, a half step
        // may underflow before multiplication, and both the error and its
        // scale can exceed binary64 while their ratio remains finite.
        const auto multiplier = Accumulator::split(factor);
        const auto one = Accumulator::split(1.0);
        Accumulator numerator, denominator;
        if (positive(i) != 0.0)
            numerator.add(multiplier, one, positive(i), half_factor);
        if (negative(i) != 0.0)
            numerator.add(multiplier, one, -negative(i), half_factor);
        denominator.add(Accumulator::split(o.absolute_tolerance), one, 1.0, false);
        if (o.relative_tolerance != 0.0 && magnitude != 0.0)
            denominator.add(Accumulator::split(o.relative_tolerance),
                            Accumulator::split(magnitude), 1.0, false);
        const auto n = numerator.finish_scaled();
        const auto d = denominator.finish_scaled();
        normalized(i) = std::scalbn(n.fraction / d.fraction, n.exponent - d.exponent);
    }
    return normalized.norm() / std::sqrt(double(x.size()));
}
void setup(TimedOdeResult& r, const Vector& x, double t, bool record_history = true) {
    r.state = x;
    r.reached_time = t;
    if (record_history) {
        r.times.push_back(t);
        r.states.push_back(x);
    }
}
std::vector<double> initial_events(const TimedOdeOptions& o, double t, const Vector& x) {
    std::vector<double> values;
    values.reserve(o.events.size());
    for (const auto& event : o.events) {
        if (!event.value)
            throw std::runtime_error("Empty event callback");
        const double value = event.value(t, x);
        if (!std::isfinite(value))
            throw std::runtime_error("Non-finite event value");
        values.push_back(value);
    }
    return values;
}

// Numeric ranks of finite IEEE binary64 values, with both signed zeros
// sharing one rank. Construct the representation mathematically so no
// assumption about floating-point versus integer storage byte order is needed.
static_assert(std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::radix == 2 &&
              std::numeric_limits<double>::digits == 53 &&
              std::numeric_limits<double>::min_exponent == -1021 &&
              std::numeric_limits<double>::max_exponent == 1024,
              "ODE event clock ranks require IEEE binary64");
constexpr std::uint64_t clock_zero_rank = std::uint64_t{1} << 63U;
constexpr std::uint64_t clock_significand = std::uint64_t{1} << 52U;
std::uint64_t clock_rank(double t) {
    const double magnitude = std::abs(t);
    std::uint64_t rank;
    if (magnitude < std::numeric_limits<double>::min()) {
        rank = static_cast<std::uint64_t>(std::scalbn(magnitude, 1074));
    } else {
        int exponent;
        const double fraction = std::frexp(magnitude, &exponent);
        rank = (static_cast<std::uint64_t>(exponent + 1022) << 52U) +
               static_cast<std::uint64_t>(std::scalbn(fraction, 53)) - clock_significand;
    }
    return std::signbit(t) ? clock_zero_rank - rank : clock_zero_rank + rank;
}
double clock_at_rank(std::uint64_t rank) {
    const bool negative = rank < clock_zero_rank;
    const std::uint64_t magnitude = negative ? clock_zero_rank - rank : rank - clock_zero_rank;
    const int exponent = static_cast<int>(magnitude >> 52U);
    const auto fraction = magnitude & (clock_significand - 1);
    const double value = exponent == 0 ? std::scalbn(static_cast<double>(fraction), -1074) :
        std::scalbn(static_cast<double>(clock_significand + fraction), exponent - 1075);
    return negative ? -value : value;
}
double rank_midpoint(double a, double b) {
    const auto ar = clock_rank(a), br = clock_rank(b);
    const auto lo = std::min(ar, br), hi = std::max(ar, br);
    return clock_at_rank(lo + (hi - lo) / 2);
}

struct Root {
    double time;
    Eigen::Index index;
    Vector state;
    bool terminal;
};
std::vector<Root> locate(const TimedOdeOptions& o, std::vector<double>& g, double dir, double t,
                         double end, double h, const Vector& x, const Vector& y,
                         const Vector& f0, const Vector& f1) {
    std::vector<Root> roots;
    // Every event callback and reported event state uses the same actual
    // representable clock value, even when adding a fractional step rounds
    // to a different interpolation fraction.
    const auto state_at = [&](double time) -> Vector {
        if (time == t)
            return x;
        if (time == end)
            return y;
        const double q = std::clamp((time - t) / h, 0.0, 1.0);
        return dense(x, y, f0, f1, h, q);
    };
    const auto midpoint = [](double a, double b) { return a + (b - a) * 0.5; };
    const auto interior = [&](double a, double mid, double b) {
        return dir * (mid - a) > 0.0 && dir * (b - mid) > 0.0;
    };
    for (size_t j = 0; j < o.events.size(); ++j) {
        const auto& ev = o.events[j];
        if (!ev.value)
            throw std::runtime_error("Empty event callback");
        double gn = ev.value(end, y);
        if (!std::isfinite(gn))
            throw std::runtime_error("Non-finite event value");
        bool cross = (g[j] != 0 && (gn == 0 || std::signbit(g[j]) != std::signbit(gn)));
        bool sense = ev.direction == ODEEventDirection::any ||
                     (ev.direction == ODEEventDirection::rising && dir * (gn - g[j]) > 0) ||
                     (ev.direction == ODEEventDirection::falling && dir * (gn - g[j]) < 0);
        if (cross && sense) {
            if (gn == 0) {
                roots.push_back({end, Eigen::Index(j), y, ev.terminal});
                g[j] = gn;
                continue;
            }
            // Maintain a physical time bracket in integration order. The
            // start of the bracket has the original event sign; the end has
            // the opposite sign. Stop when no interior clock value exists.
            double a = t, b = end;
            const auto refine = [&](double mid) {
                if (!interior(a, mid, b))
                    return false;
                Vector xx = state_at(mid);
                const double v = ev.value(mid, xx);
                if (!std::isfinite(v))
                    throw std::runtime_error("Non-finite event value during localization");
                if (v == 0) {
                    a = b = mid;
                    return false;
                }
                if (std::signbit(v) == std::signbit(g[j]))
                    a = mid;
                else
                    b = mid;
                return true;
            };
            // Keep the ordinary arithmetic bisection and its callback order.
            int z = 0;
            for (; z < 60; ++z)
                if (!refine(midpoint(a, b)))
                    break;
            // A wide exponent range (e.g. a root near zero) can leave many
            // clock ticks after sixty arithmetic subdivisions. Each numeric
            // rank midpoint halves the remaining distance in a uint64_t
            // interval, so at most 64 more refinements suffice for adjacency.
            if (z == 60)
                for (int i = 0; i < 64; ++i)
                    if (!refine(rank_midpoint(a, b)))
                        break;
            // If the root lies between adjacent representable times, report
            // the opposite-sign bracket endpoint in integration order. This
            // avoids claiming advancement in state at an unchanged clock.
            roots.push_back({b, Eigen::Index(j), state_at(b), ev.terminal});
        }
        g[j] = gn;
    }
    std::sort(roots.begin(), roots.end(), [dir](const Root& a, const Root& b) {
        if (a.time != b.time)
            return dir > 0.0 ? a.time < b.time : a.time > b.time;
        return a.index < b.index;
    });
    return roots;
}
// Localize before committing: a failing callback leaves the last accepted
// state, sample history and accepted-step count in agreement.
bool accept_step(TimedOdeResult& r, const TimedOdeOptions& o, std::vector<double>& g, double end,
                 Vector& y, const Vector& f0, const Vector& f1, bool record_history = true) {
    const double h = end - r.reached_time;
    const auto roots =
        locate(o, g, h > 0 ? 1.0 : -1.0, r.reached_time, end, h, r.state, y, f0, f1);
    const Root* stop = nullptr;
    for (const auto& root : roots) {
        if (record_history) {
            r.events.push_back({root.index, root.time, root.state});
        }
        if (root.terminal) {
            stop = &root;
            break;
        }
    }
    ++r.accepted_steps;
    r.reached_time = stop ? stop->time : end;
    if (stop) {
        r.state = stop->state;
    } else {
        r.state.swap(y);
    }
    if (record_history) {
        r.times.push_back(r.reached_time);
        r.states.push_back(r.state);
    }
    return stop != nullptr;
}

bool valid_options(const TimedOdeOptions& o) {
    return std::isfinite(o.absolute_tolerance) && o.absolute_tolerance > 0 &&
           std::isfinite(o.relative_tolerance) && o.relative_tolerance >= 0 &&
           std::isfinite(o.initial_step) && o.initial_step >= 0 &&
           std::isfinite(o.minimum_step) && o.minimum_step >= 0 &&
           std::isfinite(o.maximum_step) && o.maximum_step >= 0 && o.maximum_steps > 0;
}

// Zero initial_step selects an interval-based proposal. The endpoints
// can both be finite even when their difference overflows, and a nonzero
// subnormal interval can disappear when divided by 100. Preserve the ordinary
// expression and the explicit step/minimum choices outside those cases.
double initial_step_magnitude(double t0, double tf, const TimedOdeOptions& o) {
    if (o.initial_step > 0.0)
        return o.initial_step;
    const double span = std::abs(tf - t0);
    double proposal = std::isfinite(span) ? span / 100.0
                                          : std::abs(tf / 100.0 - t0 / 100.0);
    if (proposal == 0.0 && tf != t0)
        proposal = std::numeric_limits<double>::denorm_min();
    return std::max(proposal, o.minimum_step);
}

// Sort once, then consume targets only as the accepted time advances. Rejected
// steps retry the same target, including when integrating in reverse.
class TimeGrid {
    const double direction, final_time;
    std::vector<double> samples;
    std::size_t next{0};
    bool retry_pending{false};
    double rejected_start{0.0}, rejected_end{0.0};

  public:
    TimeGrid(double t0, double tf, const TimedOdeOptions& o)
        : direction(tf >= t0 ? 1.0 : -1.0), final_time(tf) {
        samples.reserve(o.requested_times.size());
        for (double t : o.requested_times)
            if (std::isfinite(t) && direction * (t - t0) > 0 && direction * (tf - t) > 0)
                samples.push_back(t);
        const auto before = [this](double a, double b) { return direction > 0 ? a < b : a > b; };
        if (!std::is_sorted(samples.begin(), samples.end(), before))
            std::sort(samples.begin(), samples.end(), before);
    }

    void reject(double start, double end) {
        retry_pending = true;
        rejected_start = start;
        rejected_end = end;
    }

    bool select_step(const TimedOdeOptions& o, TimedOdeResult& r, double& h, double& end) {
        const double t = r.reached_time;
        if (retry_pending && t != rejected_start)
            retry_pending = false;
        while (next < samples.size() && direction * (samples[next] - t) <= 0)
            ++next;
        const double target = next < samples.size() ? samples[next] : final_time;
        const double gap = std::abs(target - t);
        const bool capped = o.maximum_step > 0.0;
        const auto legal = [&](double actual) {
            return std::isfinite(actual) && actual > 0.0 && actual >= o.minimum_step &&
                   (!capped || actual <= o.maximum_step);
        };
        const auto fail_bounds = [&] {
            r.status = NumericalStatus::tolerance_not_met;
            r.message = "No representable time step within requested bounds";
            return false;
        };
        // After an error rejection, the next trial at this same starting
        // point must end strictly before the rejected endpoint. Otherwise a
        // rounded nominal shrink can repeat an unchanged trial indefinitely.
        // Check the largest smaller clock endpoint for legality first.
        double retry_limit = target;
        if (retry_pending) {
            retry_limit = std::nextafter(rejected_end, t);
            if (!legal(direction * (retry_limit - t))) {
                r.status = NumericalStatus::tolerance_not_met;
                r.message = "No smaller representable interval after step rejection";
                return false;
            }
        }
        // A finite clock interval may require several steps because its
        // total span is outside binary64. An adaptive growth proposal can
        // likewise overflow. With no explicit cap, the largest representable
        // finite step is the only implicit upper bound; never use an
        // infinite interval as a single solver step.
        const double upper = capped ? o.maximum_step : std::numeric_limits<double>::max();
        double length = std::min(std::min(std::abs(h), gap), upper);
        if (length < o.minimum_step) {
            r.status = NumericalStatus::tolerance_not_met;
            r.message = "Minimum step reached";
            return false;
        }
        // Keep the intended endpoint: t + (target - t) need not equal target.
        end = length == gap ? target : t + direction * length;
        if (end == t && length > 0)
            end = std::nextafter(t, target);
        if (direction * (end - target) > 0)
            end = target;
        double actual = direction * (end - t);
        // The rounded time sum, including forced progress to the next tick,
        // can exceed an explicit cap or overflow the actual interval despite
        // a finite legal nominal proposal. Move one representable tick inward.
        if (actual > upper) {
            end = std::nextafter(end, t);
            actual = direction * (end - t);
            if (!(actual > 0.0 && actual <= upper)) {
                if (capped)
                    return fail_bounds();
                r.status = NumericalStatus::numerical_failure;
                r.message = "Time cannot advance representably";
                return false;
            }
        }
        if (!std::isfinite(actual) || actual <= 0.0) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "Time cannot advance representably";
            return false;
        }
        // Rounding can also shorten a nominally legal step below the floor.
        // Choose the next outward clock tick only if it meets both bounds.
        if (actual < o.minimum_step) {
            const double outward = std::nextafter(end, target);
            const double outward_length = direction * (outward - t);
            if (!legal(outward_length) || direction * (target - outward) < 0.0)
                return fail_bounds();
            end = outward;
            actual = outward_length;
        }
        // A nominally smaller proposal can round back to the rejected
        // endpoint (including floor adjustment). Only intervene when
        // necessary; preserve ordinary already-shorter trial endpoints.
        if (retry_pending && direction * (end - retry_limit) > 0.0) {
            end = retry_limit;
            actual = direction * (end - t);
        }
        // A rounded sum can leave a short final/requested-time tail. Retain
        // the adjacent-tick merge only when it does not break the cap. With
        // an explicit cap, otherwise shorten this step if two legal steps
        // can finish the interval. This also handles ordinary fractional
        // caps whose repeated rounded additions leave a tiny final tail.
        const double tail = direction * (target - end);
        if (tail > 0.0 && tail < o.minimum_step) {
            if (std::nextafter(end, target) == target && legal(gap) &&
                (!retry_pending || direction * (target - retry_limit) <= 0.0)) {
                end = target;
                actual = gap;
            } else if (capped) {
                double split = target - direction * o.minimum_step;
                if (direction * (target - split) < o.minimum_step)
                    split = std::nextafter(split, t);
                const double first = direction * (split - t);
                const double last = direction * (target - split);
                if (legal(first) && legal(last) && first <= actual &&
                    (!retry_pending || direction * (split - retry_limit) <= 0.0)) {
                    end = split;
                    actual = first;
                }
            }
        }
        if (!legal(actual))
            return fail_bounds();
        h = direction * actual;
        return true;
    }
};

class ImplicitNewtonFactorization {
    Matrix factored_matrix;
    Vector row_sums;
    Eigen::PartialPivLU<Matrix> partial;
    Eigen::FullPivLU<Matrix> complete;
    bool use_partial{false};

    bool factor_completely(const Matrix& matrix) {
        use_partial = false;
        complete.compute(matrix);
        return complete.rank() == matrix.rows();
    }

    bool well_conditioned(const Matrix& matrix) {
        row_sums = matrix.cwiseAbs().rowwise().sum();
        const double norm = row_sums.maxCoeff();
        // A strictly row-diagonally-dominant matrix has inverse infinity
        // norm bounded by the reciprocal of its smallest row margin.
        const auto diagonal = matrix.diagonal().cwiseAbs().array();
        const double margin = (diagonal - (row_sums.array() - diagonal)).minCoeff();
        return norm >= std::sqrt(std::numeric_limits<double>::min()) &&
               norm <= std::sqrt(std::numeric_limits<double>::max()) &&
               margin > std::sqrt(std::numeric_limits<double>::epsilon()) * norm;
    }

  public:
    bool prepare(Matrix& matrix) {
        // Compare assembled coefficients, including both the actual rounded
        // step length and the current Jacobian, before reusing a factorization.
        if (factored_matrix.size() && (matrix.array() == factored_matrix.array()).all()) {
            return true;
        }
        if (!matrix.allFinite()) {
            return false;
        }
        use_partial = well_conditioned(matrix);
        if (use_partial) {
            partial.compute(matrix);
            use_partial = partial.matrixLU().allFinite() &&
                          (partial.matrixLU().diagonal().array() != 0.0).all();
        }
        if (!use_partial && !factor_completely(matrix)) {
            // The failed complete decomposition has replaced the previous
            // factorization. Do not retain its old matrix's cache label:
            // a smaller retry can require exactly that previous matrix.
            factored_matrix.resize(0, 0);
            return false;
        }
        factored_matrix.swap(matrix);
        return true;
    }

    bool solve(const Vector& residual, Vector& correction) {
        if (use_partial) {
            correction = partial.solve(-residual);
            if (correction.allFinite()) {
                return true;
            }
            if (!factor_completely(factored_matrix)) {
                factored_matrix.resize(0, 0);
                return false;
            }
        }
        correction = complete.solve(-residual);
        return correction.allFinite();
    }
};

// Both implicit integrators solve a stage of the form
// Y = base + coefficient*h*f(t_stage,Y). Keeping one instance per solve
// permits exact factorization reuse when two stages have the same matrix.
enum class ImplicitStageStatus { success, step_failure, invalid_jacobian };

class ImplicitStageSolver {
    const TimedRhs& f;
    const TimedJacobian& jac;
    const TimedOdeOptions& o;
    TimedOdeResult& r;
    const Eigen::Index dimension;
    Vector residual, residual_scale, correction, positive, negative;
    Matrix state_jacobian, newton_matrix;
    ImplicitNewtonFactorization factorization;

  public:
    Vector rhs_at_end;

    ImplicitStageSolver(const TimedRhs& rhs, const TimedJacobian& jacobian,
                        const TimedOdeOptions& options, TimedOdeResult& result,
                        Eigen::Index size)
        : f(rhs), jac(jacobian), o(options), r(result), dimension(size), residual(size),
          residual_scale(size), correction(size), positive(size), negative(size),
          state_jacobian(size, size), newton_matrix(size, size) {}

    ImplicitStageStatus solve(double end, double h, const Vector& base,
                              const Vector& scale_reference, Vector& y,
                              double coefficient = 1., double tolerance_fraction = 1.) {
        y = base;
        const double weight = coefficient * h;
        // If a fractional stage step is subnormal, weight the derivative
        // first instead. This avoids erasing its contribution before it is
        // multiplied by a large, finite derivative or Jacobian coefficient.
        const bool weight_first = coefficient != 1. &&
                                  std::abs(weight) < std::numeric_limits<double>::min();
        bool finite_scale = true;
        const auto evaluate_residual = [&] {
            rhs_at_end = eval(f, end, y);
            if (weight_first)
                residual = y - base - h * (coefficient * rhs_at_end);
            else
                residual = y - base - weight * rhs_at_end;
            residual_scale.setConstant(o.absolute_tolerance);
            residual_scale += o.relative_tolerance * scale_reference.cwiseAbs().cwiseMax(y.cwiseAbs());
            if (!residual.allFinite())
                return false;
            finite_scale = residual_scale.allFinite();
            if (!finite_scale) {
                // Only positive scale overflow from finite state magnitudes
                // and validated tolerances can be recovered.
                for (Eigen::Index i = 0; i < residual_scale.size(); ++i) {
                    if (!std::isfinite(residual_scale(i)) &&
                        (residual_scale(i) != std::numeric_limits<double>::infinity() ||
                         !std::isfinite(scale_reference(i)) || !std::isfinite(y(i)))) {
                        return false;
                    }
                }
            }
            return true;
        };
        const auto converged = [&] {
            if (finite_scale) {
                return (residual.cwiseAbs().cwiseQuotient(residual_scale)).maxCoeff() <=
                       tolerance_fraction;
            }
            for (Eigen::Index i = 0; i < residual.size(); ++i) {
                const double value = std::abs(residual(i));
                const double ratio = std::isfinite(residual_scale(i))
                                         ? value / residual_scale(i)
                                         : overflowed_tolerance_ratio(value, scale_reference(i), y(i),
                                                                      residual_scale(i), o);
                if (!(ratio <= tolerance_fraction))
                    return false;
            }
            return true;
        };
        for (Eigen::Index it = 0; it < o.maximum_newton_iterations; ++it) {
            ++r.newton_iterations;
            if (!evaluate_residual())
                return ImplicitStageStatus::step_failure;
            // Do not suppress a small, nonzero update at every step by
            // accepting the unchanged initial Newton guess.
            if ((it > 0 || residual.isZero(0.0)) && converged())
                return ImplicitStageStatus::success;
            Matrix analytic_jacobian;
            const Matrix* jacobian_matrix = nullptr;
            if (jac) {
                analytic_jacobian = jac(end, y);
                if (analytic_jacobian.rows() != dimension || analytic_jacobian.cols() != dimension ||
                    !analytic_jacobian.allFinite())
                    return ImplicitStageStatus::invalid_jacobian;
                jacobian_matrix = &analytic_jacobian;
            } else {
                if (!difference_jacobian(f, end, y, rhs_at_end, positive, negative, state_jacobian))
                    return ImplicitStageStatus::step_failure;
                jacobian_matrix = &state_jacobian;
            }
            if (weight_first)
                newton_matrix = Matrix::Identity(dimension, dimension) -
                                h * (coefficient * (*jacobian_matrix));
            else
                newton_matrix = Matrix::Identity(dimension, dimension) - weight * (*jacobian_matrix);
            if (!factorization.prepare(newton_matrix) || !factorization.solve(residual, correction))
                return ImplicitStageStatus::step_failure;
            y += correction;
        }
        return evaluate_residual() && converged() ? ImplicitStageStatus::success
                                                  : ImplicitStageStatus::step_failure;
    }
};
} // namespace

static TimedOdeResult integrate_dormand_prince_impl(const TimedRhs& f, const Vector& x0,
                                                   double t0, double tf, const TimedOdeOptions& o,
                                                   bool record_history) {
    TimedOdeResult r;
    setup(r, x0, t0, record_history);
    if (!f || x0.size() == 0 || !finite(x0) || !std::isfinite(t0) || !std::isfinite(tf) ||
        !valid_options(o)) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "Invalid ODE inputs or tolerances";
        return r;
    }
    const double dir = tf >= t0 ? 1 : -1;
    double h = dir * initial_step_magnitude(t0, tf, o);
    TimeGrid grid(t0, tf, o);
    try {
        auto g = initial_events(o, t0, x0);
        Vector stage_state(x0.size());
        Vector k1, k2, k3, k4, k5, k6, k7;
        Vector y(x0.size()), error(x0.size());
        bool have_first_stage = false;
        for (Eigen::Index n = 0; n < o.maximum_steps && dir * (tf - r.reached_time) > 0;) {
            double t = r.reached_time;
            double end;
            if (!grid.select_step(o, r, h, end))
                return r;
            const Vector& x = r.state;
            if (!have_first_stage) {
                k1 = eval(f, t, x);
                have_first_stage = true;
            }
            // Form scalar weights before applying them to stage derivatives.
            // Share the represented tableau coefficients between the ordinary
            // expressions and the exceptional range recovery.
            constexpr double a21 = 1. / 5., a31 = 3. / 40., a32 = 9. / 40.,
                             a41 = 44. / 45., a42 = 56. / 15., a43 = 32. / 9.,
                             a51 = 19372. / 6561., a52 = 25360. / 2187.,
                             a53 = 64448. / 6561., a54 = 212. / 729.,
                             a61 = 9017. / 3168., a62 = 355. / 33.,
                             a63 = 46732. / 5247., a64 = 49. / 176., a65 = 5103. / 18656.,
                             b1 = 35. / 384., b3 = 500. / 1113., b4 = 125. / 192.,
                             b5 = 2187. / 6784., b6 = 11. / 84.;
            stage_state.noalias() = x + h * (a21 * k1);
            k2 = eval_explicit_stage(f, t + h / 5, stage_state, [&] {
                recover_stage_range(stage_state, x, h, {{a21, &k1}});
            });
            stage_state.noalias() = x + h * (a31 * k1 + a32 * k2);
            k3 = eval_explicit_stage(f, t + (3. / 10.) * h, stage_state, [&] {
                recover_stage_range(stage_state, x, h, {{a31, &k1}, {a32, &k2}});
            });
            stage_state.noalias() = x + h * (a41 * k1 - a42 * k2 + a43 * k3);
            k4 = eval_explicit_stage(f, t + (4. / 5.) * h, stage_state, [&] {
                recover_stage_range(stage_state, x, h, {{a41, &k1}, {-a42, &k2}, {a43, &k3}});
            });
            stage_state.noalias() = x + h * (a51 * k1 - a52 * k2 + a53 * k3 - a54 * k4);
            k5 = eval_explicit_stage(f, t + (8. / 9.) * h, stage_state, [&] {
                recover_stage_range(stage_state, x, h, {{a51, &k1}, {-a52, &k2}, {a53, &k3}, {-a54, &k4}});
            });
            stage_state.noalias() = x + h * (a61 * k1 - a62 * k2 + a63 * k3 + a64 * k4 - a65 * k5);
            k6 = eval_explicit_stage(f, end, stage_state, [&] {
                recover_stage_range(stage_state, x, h,
                                    {{a61, &k1}, {-a62, &k2}, {a63, &k3}, {a64, &k4}, {-a65, &k5}});
            });
            y.noalias() = x + h * (b1 * k1 + b3 * k3 + b4 * k4 - b5 * k5 + b6 * k6);
            k7 = eval_explicit_stage(f, end, y, [&] {
                recover_stage_range(y, x, h, {{b1, &k1}, {b3, &k3}, {b4, &k4}, {-b5, &k5}, {b6, &k6}});
            });

            // Subtract the tableau weights before applying them so the
            // estimate keeps differences smaller than the endpoint spacing.
            // The weights sum to zero, so subtracting k7 cancels a constant RHS.
            constexpr double e1 = 71. / 57600., e3 = -71. / 16695., e4 = 71. / 1920.,
                             e5 = -17253. / 339200., e6 = 22. / 525., e7 = -1. / 40.;
            error.noalias() = h * (e1 * (k1 - k7) + e3 * (k3 - k7) + e4 * (k4 - k7) +
                                   e5 * (k5 - k7) + e6 * (k6 - k7));
            double err;
            if (!error.allFinite()) {
                // Opposite-sign derivatives can overflow before weighting.
                error.noalias() = h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7);
                if (error.allFinite())
                    err = normerr(error, x, y, o);
                else
                    err = recovered_explicit_error_norm(error, x, y, h, k7,
                        {{e1, &k1}, {e3, &k3}, {e4, &k4}, {e5, &k5}, {e6, &k6}}, o);
            } else {
                err = normerr(error, x, y, o);
            }
            if (err <= 1) {
                if (accept_step(r, o, g, end, y, k1, k7, record_history))
                    return r;
                // Dormand-Prince is FSAL: the final stage is the derivative at
                // the accepted state and can start the next step. A rejected
                // trial leaves k1 valid because its time and state did not move.
                k1.swap(k7);
            } else {
                ++r.rejected_steps;
                grid.reject(t, end);
            }
            double fac = err == 0 ? 5 : std::clamp(.9 * std::pow(err, -.2), .2, 5.);
            h *= fac;
            ++n;
        }
        if (dir * (tf - r.reached_time) > 0) {
            r.status = NumericalStatus::max_iterations;
            r.message = "Maximum step count reached";
        }
    } catch (const std::exception& e) {
        r.status = NumericalStatus::numerical_failure;
        r.message = e.what();
    } catch (...) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "ODE callback failed";
    }
    return r;
}

TimedOdeResult integrate_dormand_prince(const TimedRhs& f, const Vector& x0, double t0, double tf,
                                       const TimedOdeOptions& o) {
    return integrate_dormand_prince_impl(f, x0, t0, tf, o, true);
}

TimedOdeResult detail::integrate_dormand_prince_endpoint(const TimedRhs& f, const Vector& x0,
                                                        double t0, double tf,
                                                        const TimedOdeOptions& o) {
    return integrate_dormand_prince_impl(f, x0, t0, tf, o, false);
}

TimedOdeResult integrate_implicit_euler(const TimedRhs& f, const TimedJacobian& jac,
                                        const Vector& x0, double t0, double tf,
                                        const TimedOdeOptions& o) {
    TimedOdeResult r;
    r.state = x0;
    r.reached_time = t0;
    if (!f || x0.size() == 0 || !finite(x0) || !std::isfinite(t0) || !std::isfinite(tf) ||
        !valid_options(o) || o.maximum_newton_iterations <= 0) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "Invalid ODE inputs or tolerances";
        return r;
    }
    setup(r, x0, t0);
    const Eigen::Index dimension = x0.size();
    ImplicitStageSolver solver(f, jac, o, r, dimension);
    auto& rhs_at_end = solver.rhs_at_end;
    const auto step = [&](double end, double h, const Vector& x, Vector& y) {
        return solver.solve(end, h, x, x, y);
    };
    double dir = tf >= t0 ? 1 : -1,
           h = dir * initial_step_magnitude(t0, tf, o);
    TimeGrid grid(t0, tf, o);
    const auto retry_newton = [&](ImplicitStageStatus status, double t, double end) {
        if (status == ImplicitStageStatus::invalid_jacobian) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "Implicit Newton iteration failed";
            return false;
        }
        // A finite Newton failure is a rejected trial, not an accepted
        // state. Check the largest strictly smaller representable interval
        // before proposing a reduced step, retaining explicit user bounds.
        ++r.rejected_steps;
        grid.reject(t, end);
        const double smaller = std::abs(std::nextafter(end, t) - t);
        if (!std::isfinite(smaller) || !(smaller > 0.0) || smaller < o.minimum_step) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "Implicit Newton iteration failed at step limit";
            return false;
        }
        const double proposal = std::max(0.5 * std::abs(h), o.minimum_step);
        h = dir * (proposal > 0.0 ? proposal : smaller);
        return true;
    };
    try {
        auto g = initial_events(o, t0, x0);
        Vector f0;
        Vector full(dimension), half(dimension), tmp(dimension);
        for (Eigen::Index n = 0; n < o.maximum_steps && dir * (tf - r.reached_time) > 0; ++n) {
            double t = r.reached_time;
            double end;
            if (!grid.select_step(o, r, h, end))
                return r;
            const Vector& x = r.state;
            if (!f0.size())
                f0 = eval(f, t, x);
            auto status = step(end, h, x, full);
            if (status != ImplicitStageStatus::success) {
                if (!retry_newton(status, t, end))
                    return r;
                continue;
            }
            double mid = t + h / 2, er = 0.;
            if (mid == t || mid == end) {
                half = full;
                // Half the forward/backward Euler difference estimates the
                // leading local defect using the existing endpoint rates.
                er = scaled_euler_difference_error(tmp, x, half, rhs_at_end, f0, h, true, o);
                if (!(er <= 1.0)) {
                    // There is no smaller representable interval: retrying
                    // the same step cannot improve its local error.
                    ++r.rejected_steps;
                    r.status = NumericalStatus::tolerance_not_met;
                    r.message = "Implicit Euler error exceeds tolerance on the smallest time interval";
                    return r;
                }
            } else {
                double h1 = mid - t, h2 = end - mid;
                status = step(mid, h1, x, tmp);
                if (status == ImplicitStageStatus::success)
                    status = step(end, h2, tmp, half);
                if (status != ImplicitStageStatus::success) {
                    if (!retry_newton(status, t, end))
                        return r;
                    continue;
                }
                if (h1 == h2) {
                    er = normerr(half - full, x, half, o);
                } else {
                    // The retained unequal half steps have leading local
                    // error proportional to h1^2+h2^2, whereas their
                    // difference from the full step is proportional to
                    // 2*h1*h2. Form the equivalent factor 1+(a-b)^2/(2*a*b)
                    // from dimensionless lengths to avoid squaring h itself.
                    const double large = std::max(std::abs(h1), std::abs(h2));
                    const double small = std::min(std::abs(h1), std::abs(h2));
                    const double ratio = small / large;
                    const double delta = (large - small) / large;
                    const double factor = 1.0 + (delta * delta) / (2.0 * ratio);
                    if (factor == 1.0)
                        er = normerr(half - full, x, half, o);
                    else if (std::isfinite(factor))
                        er = scaled_euler_difference_error(tmp, x, half, half, full, factor, false, o);
                    else
                        er = std::numeric_limits<double>::infinity();
                }
            }
            if (er <= 1) {
                if (accept_step(r, o, g, end, half, f0, rhs_at_end))
                    return r;
                f0.swap(rhs_at_end);
            } else {
                ++r.rejected_steps;
                grid.reject(t, end);
            }
            h *= er == 0 ? 2 : std::clamp(.9 * std::pow(er, -.5), .2, 2.);
            if (dir * (tf - r.reached_time) > 0 && std::abs(h) < o.minimum_step) {
                r.status = NumericalStatus::tolerance_not_met;
                r.message = "Minimum step reached";
                return r;
            }
        }
    } catch (const std::exception& e) {
        r.status = NumericalStatus::numerical_failure;
        r.message = e.what();
    } catch (...) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "ODE callback failed";
    }
    if (dir * (tf - r.reached_time) > 0 && r.status == NumericalStatus::success) {
        r.status = NumericalStatus::max_iterations;
        r.message = "Maximum step count reached";
    }
    return r;
}


TimedOdeResult integrate_sdirk2(const TimedRhs& f, const TimedJacobian& jac,
                                const Vector& x0, double t0, double tf,
                                const TimedOdeOptions& o) {
    TimedOdeResult r;
    r.state = x0;
    r.reached_time = t0;
    if (!f || x0.size() == 0 || !finite(x0) || !std::isfinite(t0) || !std::isfinite(tf) ||
        !valid_options(o) || o.maximum_newton_iterations <= 0) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "Invalid ODE inputs or tolerances";
        return r;
    }
    setup(r, x0, t0);
    const Eigen::Index dimension = x0.size();
    ImplicitStageSolver solver(f, jac, o, r, dimension);
    // Alexander's two-stage L-stable, stiffly accurate SDIRK method.
    constexpr double gamma = 0.29289321881345247559915563789515096;
    constexpr double first_weight = 1. - gamma;
    constexpr double newton_fraction = 0.05;
    Vector stage(dimension), base(dimension), first_rhs(dimension);
    const auto step = [&](double t, double end, const Vector& x, Vector& y,
                          Vector* embedded_error = nullptr) {
        const double h = end - t;
        // Clamp the intermediate stage to the actual representable interval.
        const double stage_time = std::clamp(t + gamma * h, std::min(t, end), std::max(t, end));
        auto status = solver.solve(stage_time, h, x, x, stage, gamma, newton_fraction);
        if (status != ImplicitStageStatus::success)
            return status;
        if (embedded_error)
            first_rhs = solver.rhs_at_end;
        const double weight = first_weight * h;
        if (std::abs(weight) < std::numeric_limits<double>::min())
            base = x + h * (first_weight * solver.rhs_at_end);
        else
            base = x + weight * solver.rhs_at_end;
        if (!base.allFinite())
            return ImplicitStageStatus::step_failure;
        status = solver.solve(end, h, base, x, y, gamma, newton_fraction);
        if (status == ImplicitStageStatus::success && embedded_error) {
            // Companion first-order formula x+h*f1 for the special case
            // where the clock cannot represent an interior half-step.
            *embedded_error = (gamma * h) * (solver.rhs_at_end - first_rhs);
            if (!embedded_error->allFinite() ||
                std::abs(gamma * h) < std::numeric_limits<double>::min())
                *embedded_error = h * (gamma * solver.rhs_at_end - gamma * first_rhs);
        }
        return status;
    };
    const double dir = tf >= t0 ? 1 : -1;
    double h = dir * initial_step_magnitude(t0, tf, o);
    TimeGrid grid(t0, tf, o);
    try {
        auto g = initial_events(o, t0, x0);
        Vector f0, full(dimension), half(dimension), tmp(dimension), error(dimension);
        for (Eigen::Index n = 0; n < o.maximum_steps && dir * (tf - r.reached_time) > 0; ++n) {
            const double t = r.reached_time;
            double end;
            if (!grid.select_step(o, r, h, end))
                return r;
            const Vector& x = r.state;
            if (!f0.size())
                f0 = eval(f, t, x);
            const double mid = std::clamp(t + h / 2., std::min(t, end), std::max(t, end));
            const bool can_double = mid != t && mid != end;
            auto status = step(t, end, x, full, can_double ? nullptr : &error);
            if (status == ImplicitStageStatus::success && can_double) {
                status = step(t, mid, x, tmp);
                if (status == ImplicitStageStatus::success)
                    status = step(mid, end, tmp, half);
            }
            if (status == ImplicitStageStatus::invalid_jacobian) {
                r.status = NumericalStatus::numerical_failure;
                r.message = "Invalid SDIRK2 Jacobian";
                return r;
            }
            if (status != ImplicitStageStatus::success) {
                // A failed finite Newton solve or singular stage can become
                // well posed on a smaller interval. Only accepted trials
                // mutate the trajectory or starting derivative.
                ++r.rejected_steps;
                h *= .5;
                if (h == 0. || std::abs(h) < o.minimum_step || !can_double) {
                    r.status = NumericalStatus::numerical_failure;
                    r.message = "SDIRK2 Newton iteration failed at step limit";
                    return r;
                }
                continue;
            }
            double order = 2.;
            if (can_double) {
                // The leading local truncation error is cubic in step size.
                // For equal halves the accepted two-half-step error estimate
                // is (half-full)/3. A rounded midpoint can be asymmetric.
                const double a = (mid - t) / h;
                const double b = (end - mid) / h;
                const double factor = (a * a * a + b * b * b) / (3. * a * b);
                error = factor * (half - full);
                if (!error.allFinite() && factor < 1.)
                    error = factor * half - factor * full;
                order = 3.;
            } else {
                half.swap(full);
            }
            const double er = normerr(error, x, half, o);
            if (er <= 1.) {
                if (accept_step(r, o, g, end, half, f0, solver.rhs_at_end))
                    return r;
                f0.swap(solver.rhs_at_end);
            } else {
                ++r.rejected_steps;
                if (!can_double) {
                    r.status = NumericalStatus::tolerance_not_met;
                    r.message = "SDIRK2 error exceeds tolerance on the smallest time interval";
                    return r;
                }
                grid.reject(t, end);
            }
            h *= er == 0. ? 3. : std::clamp(.9 * std::pow(er, -1. / order), .2, 3.);
        }
    } catch (const std::exception& e) {
        r.status = NumericalStatus::numerical_failure;
        r.message = e.what();
    } catch (...) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "ODE callback failed";
    }
    if (dir * (tf - r.reached_time) > 0 && r.status == NumericalStatus::success) {
        r.status = NumericalStatus::max_iterations;
        r.message = "Maximum step count reached";
    }
    return r;
}
} // namespace control_library

#include <control_library/differentiation.hpp>
#include <control_library/spectral_projected_gradient.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

using Sum = detail::QuadraticCostAccumulator;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tiny = std::numeric_limits<double>::denorm_min();

struct Point {
    Vector x;
    ObjectiveEvaluation value;
};

enum class EvaluationState { valid, invalid, exhausted };
struct Evaluation {
    EvaluationState state{EvaluationState::invalid};
    std::optional<Point> point;
};

Evaluation evaluate(const std::function<ObjectiveEvaluation(const Vector&)>& objective,
                    Vector x, std::size_t budget, std::size_t& calls) {
    if (calls == budget) return {EvaluationState::exhausted, std::nullopt};
    ++calls;
    ObjectiveEvaluation value;
    try {
        value = objective(x);
    } catch (const std::domain_error&) {
        return {EvaluationState::invalid, std::nullopt};
    } catch (const NonfiniteEvaluation&) {
        // The differentiation helpers report a nonfinite value or Jacobian
        // through this specific type, rather than returning invalid data.
        // Leave malformed dimensions and other invalid_argument errors visible.
        return {EvaluationState::invalid, std::nullopt};
    }
    if (value.gradient.size() != x.size()) {
        throw std::invalid_argument("Spectral projected-gradient objective dimension changed");
    }
    if (!std::isfinite(value.value) || !value.gradient.allFinite()) {
        return {EvaluationState::invalid, std::nullopt};
    }
    return {EvaluationState::valid, Point{std::move(x), std::move(value)}};
}

// Compare stationarity in the actual optimization coordinates. This is not
// ||x-project(x-g)||, which can be exactly zero from rounding at a large x.
double stationarity(const Point& point, const Vector& lower, const Vector& upper,
                    Vector* lower_dual = nullptr, Vector* upper_dual = nullptr) {
    double residual = 0.;
    for (Eigen::Index i = 0; i < point.x.size(); ++i) {
        const double g = point.value.gradient(i);
        const double lo = point.x(i) == lower(i) ? std::max(0., g) : 0.;
        const double hi = point.x(i) == upper(i) ? std::max(0., -g) : 0.;
        if (lower_dual) (*lower_dual)(i) = lo;
        if (upper_dual) (*upper_dual)(i) = hi;
        // Either g is left untouched, or exactly canceled by a bound's dual.
        residual = std::max(residual, std::abs((g - lo) + hi));
    }
    return residual;
}

// A projection may need to cancel a huge x against a product outside normal
// range. In the exceptional scale case use an exact signed binary sum rather
// than overflowing or underflowing D*g before multiplying by alpha.
double projected_coordinate(double x, double g, double diagonal, double alpha,
                            double lower, double upper) {
    if ((g >= 0. && x == lower) || (g <= 0. && x == upper) || g == 0.) return x;
    double next;
    if (diagonal == 1.) {
        next = std::fma(-alpha, g, x);
    } else {
        const double scaled = diagonal * g;
        if (std::isfinite(scaled) && std::abs(scaled) >= std::numeric_limits<double>::min()) {
            next = std::fma(-alpha, scaled, x);
        } else {
            Sum sum;
            const auto one = Sum::split(1.);
            sum.add(Sum::split(x), one, 1., false);
            sum.add(Sum::split(alpha), Sum::split(diagonal), -g, false);
            next = sum.finish();
        }
    }
    return std::clamp(next, lower, upper);
}

Vector project_target(const Point& point, const Vector& lower, const Vector& upper,
                      const Vector& diagonal, double alpha) {
    Vector target(point.x.size());
    for (Eigen::Index i = 0; i < target.size(); ++i) {
        target(i) = projected_coordinate(point.x(i), point.value.gradient(i),
                                         diagonal.size() == 0 ? 1. : diagonal(i),
                                         alpha, lower(i), upper(i));
    }
    return target;
}

// Only a wholly stalled target at the end of the projection-growth
// budget reaches this cold replay. A normal rounded D*g can land on the
// last half-ULP tie even though the original triple product moves x.
// Preserve all already-moving targets, exact bound/zero-gradient no-motion,
// and the existing arithmetic in non-nearest rounding modes.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold,gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool replay_terminal_stalled_target(const Point& point, const Vector& lower,
        const Vector& upper, const Vector& diagonal, double alpha, Vector& target) {
    if (diagonal.size() == 0 || std::fegetround() != FE_TONEAREST) return false;
    bool moved = false;
    constexpr int half_min_spacing = std::numeric_limits<double>::min_exponent -
        std::numeric_limits<double>::digits - 1;
    const int alpha_exponent=std::ilogb(alpha);
    for (Eigen::Index i = 0; i < target.size(); ++i) {
        const double x=point.x(i),g=point.value.gradient(i),d=diagonal(i);
        if (d==1. || g==0. || (g>=0. && x==lower(i)) || (g<=0. && x==upper(i))) continue;
        // Each nonzero finite factor is strictly smaller than 2^(ilogb+1).
        // A nonzero x has minimum adjacent spacing at least
        // 2^max(ilogb(|x|)-53,-1074); use half of this lower bound, even
        // when that half is too small to represent. This integer-only
        // test cannot discard a possible round-to-nearest move.
        if(x!=0.) {
            const int half_spacing=std::max(std::ilogb(std::abs(x))-
                std::numeric_limits<double>::digits-1,half_min_spacing);
            const int displacement_bound=alpha_exponent+std::ilogb(d)+std::ilogb(std::abs(g))+3;
            if(displacement_bound<=half_spacing) continue;
        }
        const double scaled=d*g;
        if (!std::isnormal(scaled)) continue; // existing exceptional replay already tried
        // At |scaled|>=2^-968 the exact two-factor product has exponent
        // at least -969 and at most 106 significand bits. Its residual
        // from the normal rounded product is on the binary64 lattice
        // (lowest bit >= -1074) with at most 53 significant bits, hence
        // this FMA is exact, with no residual underflow/overflow.
        // A zero residual needs no replay; an opposite-sign residual
        // only reduces the displacement, which cannot escape a zero
        // rounded move in the same direction.
        if(std::abs(scaled)>=0x1p-968) {
            const double residual=std::fma(d,g,-scaled);
            if(residual==0. || std::signbit(residual)!=std::signbit(scaled)) continue;
        }
        Sum sum;
        sum.add(Sum::split(x),Sum::split(1.),1.,false);
        sum.add(Sum::split(alpha),Sum::split(d),-g,false);
        const double repaired=std::clamp(sum.finish(),lower(i),upper(i));
        if (!std::isfinite(repaired)) return false;
        if (repaired!=x) { target(i)=repaired;moved=true; }
    }
    return moved;
}

Vector segment(const Vector& a, const Vector& b, double t) {
    if (t == 1.) return b;
    Vector p(a.size());
    for (Eigen::Index i = 0; i < p.size(); ++i) {
        const double diff = b(i) - a(i);
        const double q = std::isfinite(diff) ? std::fma(t, diff, a(i))
                                              : std::fma(t, b(i), (1. - t) * a(i));
        p(i) = std::clamp(q, std::min(a(i), b(i)), std::max(a(i), b(i)));
    }
    return p;
}

// Use the exact difference of represented endpoints in the exceptional-range
// or cancellation case. The displacement itself need not fit in binary64.
void add_displacement_dot(Sum& sum, const Vector& gradient, const Vector& a,
                          const Vector& b, double weight) {
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        const auto g = Sum::split(gradient(i));
        sum.add(g, Sum::split(b(i)), weight, false);
        sum.add(g, Sum::split(a(i)), -weight, false);
    }
}

bool armijo(const Point& base, const Point& trial, double reference, double coefficient) {
    const Vector& g = base.value.gradient;
    const Vector displacement = trial.x - base.x;
    if (displacement.allFinite()) {
        const double n = static_cast<double>(g.size());
        const double approx = g.dot(displacement);
        const double magnitude = g.cwiseAbs().dot(displacement.cwiseAbs());
        const double factor = (8. * n + 16.) * eps;
        const double error = factor < .125 ? factor * magnitude +
                    (8. * n + 16.) * (tiny + tiny * g.cwiseAbs().maxCoeff()) : inf;
        if (std::isfinite(approx) && std::isfinite(error)) {
            if (approx > error) return false;
            if (approx < -error) {
                const double predicted = coefficient * approx;
                const double margin = (trial.value.value - reference) - predicted;
                const double bound = coefficient * error + 16. * eps *
                        (std::abs(reference) + std::abs(trial.value.value) + std::abs(predicted)) + 16. * tiny;
                if (std::isfinite(margin) && std::isfinite(bound)) {
                    if (margin < -bound) return true;
                    if (margin > bound) return false;
                }
            }
        }
    }
    Sum gradient_step;
    add_displacement_dot(gradient_step, g, base.x, trial.x, 1.);
    if (gradient_step.finish_scaled().fraction >= 0.) return false;
    Sum loss_margin;
    const auto one = Sum::split(1.);
    loss_margin.add(Sum::split(trial.value.value), one, 1., false);
    loss_margin.add(Sum::split(-reference), one, 1., false);
    add_displacement_dot(loss_margin, g, base.x, trial.x, -coefficient);
    return loss_margin.finish_scaled().fraction <= 0.;
}

// A scaled BB update: in the metric defined by D, use
// sbar=D^(-1/2)s and ybar=D^(1/2)y. Normalize both secant vectors before
// dot products, then scale the resulting ratio by powers of two.
std::optional<double> spectral_step(const Point& old, const Point& next, const Vector& scale_sqrt,
                                    bool bb2, const SpectralProjectedGradientOptions& options) {
    Vector s = next.x - old.x;
    Vector y = next.value.gradient - old.value.gradient;
    if (!s.allFinite() || !y.allFinite()) return std::nullopt;
    if (scale_sqrt.size() != 0) {
        for (Eigen::Index i = 0; i < s.size(); ++i) {
            const double a = s(i) / scale_sqrt(i), b = y(i) * scale_sqrt(i);
            if ((s(i) != 0. && a == 0.) || (y(i) != 0. && b == 0.)) return std::nullopt;
            s(i) = a; y(i) = b;
        }
        if (!s.allFinite() || !y.allFinite()) return std::nullopt;
    }
    const double smax = s.cwiseAbs().maxCoeff(), ymax = y.cwiseAbs().maxCoeff();
    if (smax == 0. || ymax == 0.) return std::nullopt;
    s = s.unaryExpr([=](double x) { return x / smax; });
    y = y.unaryExpr([=](double x) { return x / ymax; });
    const double curvature = s.dot(y);
    const double minimum = std::max(1e-12, (8. * static_cast<double>(s.size()) + 16.) * eps) * s.norm() * y.norm();
    if (!(curvature > minimum)) return std::nullopt;
    const double factor = bb2 ? curvature / y.squaredNorm() : s.squaredNorm() / curvature;
    int se = 0, ye = 0;
    const double sf = std::frexp(smax, &se), yf = std::frexp(ymax, &ye);
    const double alpha = std::scalbn((sf / yf) * factor, se - ye);
    if (std::isnan(alpha) || alpha < 0.) return std::nullopt;
    return std::clamp(alpha, options.minimum_step, options.maximum_step);
}

bool valid_options(const SpectralProjectedGradientOptions& o, Eigen::Index n) {
    return o.maximum_evaluations > 0 && o.maximum_line_search_trials > 0 && o.nonmonotone_window > 0 &&
           std::isfinite(o.stationarity_tolerance) && o.stationarity_tolerance > 0. &&
           std::isfinite(o.minimum_step) && o.minimum_step > 0. &&
           std::isfinite(o.maximum_step) && o.maximum_step >= o.minimum_step &&
           std::isfinite(o.initial_step) && o.initial_step >= o.minimum_step && o.initial_step <= o.maximum_step &&
           std::isfinite(o.armijo_coefficient) && o.armijo_coefficient > 0. && o.armijo_coefficient < 1. &&
           (o.inverse_hessian_diagonal.size() == 0 ||
            (o.inverse_hessian_diagonal.size() == n && o.inverse_hessian_diagonal.allFinite() &&
             o.inverse_hessian_diagonal.minCoeff() > 0.));
}

// Exact accepted-objective history. Small windows retain the ordinary
// chronological scan; a large window keeps only candidates for the maximum.
// Each accepted value enters/leaves the latter at most once. Strictly
// smaller values can never win a later window, but equal values remain in
// their original order (including the sign of a first tied zero).
class ReferenceHistory {
public:
    explicit ReferenceHistory(std::size_t window) : window_(window) {}

    double reference(double current, std::size_t index) {
        if (window_ == 1) return current;
        if (window_ <= small_window) {
            if (!chronological_) {
                chronological_.emplace();
                chronological_->push_back(current);
            }
            return *std::max_element(chronological_->begin(), chronological_->end());
        }
        if (!maxima_) {
            maxima_.emplace();
            maxima_->push_back({index, current});
        }
        return maxima_->front().value;
    }

    void accept(double value, std::size_t index) {
        if (window_ == 1) return;
        if (window_ <= small_window) {
            auto& history = *chronological_;
            if (history.size() == window_) history.pop_front();
            history.push_back(value);
            return;
        }
        auto& history = *maxima_;
        // No index+window overflow, even for an unbounded-size option.
        if (index >= window_) {
            while (!history.empty() && history.front().index <= index - window_)
                history.pop_front();
        }
        while (!history.empty() && history.back().value < value) history.pop_back();
        history.push_back({index, value});
    }

private:
    static constexpr std::size_t small_window = 16;
    struct Entry { std::size_t index; double value; };
    std::size_t window_;
    // Neither queue is constructed when no line search is needed.
    std::optional<std::deque<double>> chronological_;
    std::optional<std::deque<Entry>> maxima_;
};

struct LineResult {
    std::optional<Point> point;
    double effective_step{};
    NumericalStatus status{NumericalStatus::tolerance_not_met};
};

LineResult line_search(const std::function<ObjectiveEvaluation(const Vector&)>& objective,
                       const Point& base, const Vector& lower, const Vector& upper,
                       double initial_alpha, double reference, const SpectralProjectedGradientOptions& options,
                       std::size_t& calls) {
    double alpha = initial_alpha;
    bool had_invalid = false, had_valid = false;
    std::size_t attempts = 0;
    Vector target;
    bool usable = false;
    // Large-coordinate or scaled gradients can produce no represented move
    // at a nominal step length. Grow projection scale before declaring a stall.
    // Conversely shrink a target with a genuinely unbounded nonfinite component.
    while (attempts < options.maximum_line_search_trials && calls < options.maximum_evaluations) {
        ++attempts;
        target = project_target(base, lower, upper, options.inverse_hessian_diagonal, alpha);
        if (!target.allFinite()) {
            had_invalid = true;
            const double next = std::max(options.minimum_step, alpha * 0.5);
            if (!(next < alpha)) break;
            alpha = next;
        } else if ((target.array() == base.x.array()).all()) {
            const double next = std::min(options.maximum_step, alpha * 2.);
            if (!(next > alpha) || attempts == options.maximum_line_search_trials) {
                // Reuse this attempted target, not a new step or callback budget.
                usable = replay_terminal_stalled_target(base, lower, upper,
                    options.inverse_hessian_diagonal, alpha, target);
                break;
            }
            alpha = next;
        } else {
            usable = true;
            break;
        }
    }
    if (usable) {
        double lambda = 1.;
        for (;;) {
            Vector x = segment(base.x, target, lambda);
            if ((x.array() == base.x.array()).all()) break;
            auto trial = evaluate(objective, std::move(x), options.maximum_evaluations, calls);
            if (trial.state == EvaluationState::exhausted) break;
            if (trial.state == EvaluationState::valid) {
                had_valid = true;
                if (armijo(base, *trial.point, reference, options.armijo_coefficient)) {
                    return {std::move(trial.point), std::clamp(alpha * lambda, options.minimum_step,
                                                              options.maximum_step), NumericalStatus::success};
                }
            } else {
                had_invalid = true;
            }
            if (attempts == options.maximum_line_search_trials || calls == options.maximum_evaluations) break;
            ++attempts;
            lambda *= .5;
            if (lambda == 0.) break;
        }
    }
    return {std::nullopt, 0., calls == options.maximum_evaluations ? NumericalStatus::max_iterations :
                            (had_invalid && !had_valid ? NumericalStatus::numerical_failure :
                                                        NumericalStatus::tolerance_not_met)};
}

} // namespace

SpectralProjectedGradientResult solve_spectral_projected_gradient(
    const std::function<ObjectiveEvaluation(const Vector&)>& objective,
    const Vector& initial, const Vector& lower, const Vector& upper,
    const SpectralProjectedGradientOptions& options) {
    const Eigen::Index n = initial.size();
    if (!objective || n == 0 || !initial.allFinite() || !valid_options(options, n) ||
        (lower.size() != 0 && lower.size() != n) || (upper.size() != 0 && upper.size() != n)) {
        throw std::invalid_argument("Invalid spectral projected-gradient problem or options");
    }
    const Vector lo = lower.size() == 0 ? Vector::Constant(n, -inf) : lower;
    const Vector hi = upper.size() == 0 ? Vector::Constant(n, inf) : upper;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (std::isnan(lo(i)) || std::isnan(hi(i)) || lo(i) == inf || hi(i) == -inf || lo(i) > hi(i)) {
            throw std::invalid_argument("Invalid spectral projected-gradient bounds");
        }
    }
    SpectralProjectedGradientResult result;
    result.solution = initial.cwiseMax(lo).cwiseMin(hi);
    auto initial_evaluation = evaluate(objective, result.solution, options.maximum_evaluations, result.evaluations);
    if (initial_evaluation.state != EvaluationState::valid) return result;
    Point current = std::move(*initial_evaluation.point);
    Vector scale_sqrt = options.inverse_hessian_diagonal.cwiseSqrt();
    ReferenceHistory history(options.nonmonotone_window);
    double alpha = options.initial_step;
    const auto publish = [&]() {
        result.solution = current.x;
        result.gradient = current.value.gradient;
        result.objective = current.value.value;
        result.lower_multipliers = Vector::Zero(n);
        result.upper_multipliers = Vector::Zero(n);
        result.stationarity_residual = stationarity(current, lo, hi, &result.lower_multipliers,
                                                    &result.upper_multipliers);
    };
    for (;;) {
        if (stationarity(current, lo, hi) <= options.stationarity_tolerance) {
            publish();
            result.status = NumericalStatus::success;
            return result;
        }
        if (result.iterations == options.maximum_iterations || result.evaluations == options.maximum_evaluations) {
            publish();
            result.status = NumericalStatus::max_iterations;
            return result;
        }
        const double reference = history.reference(current.value.value, result.iterations);
        auto line = line_search(objective, current, lo, hi, alpha, reference, options, result.evaluations);
        if (!line.point) {
            publish();
            result.status = line.status;
            return result;
        }
        Point next = std::move(*line.point);
        if (options.use_spectral_step) {
            const auto step = spectral_step(current, next, scale_sqrt, (result.iterations % 2) != 0, options);
            if (step) {
                alpha = *step;
                ++result.spectral_updates;
            } else {
                alpha = line.effective_step;
                ++result.skipped_spectral_updates;
            }
        } else {
            alpha = options.initial_step;
        }
        current = std::move(next);
        // The iteration budget check guarantees index+1 is representable.
        history.accept(current.value.value, result.iterations + 1);
        ++result.iterations;
    }
}

} // namespace control_library

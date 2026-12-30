#include <control_library/lbfgs.hpp>
#include <control_library/differentiation.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

using Sum = detail::QuadraticCostAccumulator;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tiny = std::numeric_limits<double>::denorm_min();

struct Dot {
    double value{};
    double error{};
};

Dot dot_estimate(const Vector& a, const Vector& b) {
    const double n = static_cast<double>(a.size());
    const double value = a.dot(b);
    const double magnitude = a.cwiseAbs().dot(b.cwiseAbs());
    const double factor = (8. * n + 16.) * eps;
    const double error = factor < 0.125 ? factor * magnitude + (4. * n + 16.) * tiny : inf;
    return {value, error};
}

void add_dot(Sum& sum, const Vector& a, const Vector& b, double weight) {
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        sum.add(Sum::split(a(i)), Sum::split(b(i)), weight, false);
    }
}

int dot_sign(const Dot& d, const Vector& a, const Vector& b) {
    if (std::isfinite(d.value) && std::isfinite(d.error)) {
        if (d.value > d.error) return 1;
        if (d.value < -d.error) return -1;
    }
    Sum sum;
    add_dot(sum, a, b, 1.);
    const double f = sum.finish_scaled().fraction;
    return (f > 0.) - (f < 0.);
}

struct Point {
    Vector x;
    ObjectiveEvaluation evaluation;
};

// Endpoints and gradients are finite, but their represented difference can
// exceed the range of a binary64 coordinate. Evaluate the signed endpoint
// products without first constructing that difference or rounding its slope.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool armijo_displacement_range(const Point& base, const Point& trial, double coefficient) {
    const auto& g = base.evaluation.gradient;
    Sum slope;
    add_dot(slope, g, trial.x, 1.);
    add_dot(slope, g, base.x, -1.);
    if (slope.finish_scaled().fraction >= 0.) return false;

    Sum margin;
    const auto one = Sum::split(1.);
    margin.add(Sum::split(trial.evaluation.value), one, 1., false);
    margin.add(Sum::split(-base.evaluation.value), one, 1., false);
    add_dot(margin, g, trial.x, -coefficient);
    add_dot(margin, g, base.x, coefficient);
    return margin.finish_scaled().fraction <= 0.;
}

// The sufficient-decrease test is anchored to the represented displacement,
// not a nominal alpha*p that may round away in original coordinates.
bool armijo(const Point& base, const Point& trial, double coefficient) {
    const Vector step = trial.x - base.x;
    if (!step.allFinite()) return armijo_displacement_range(base, trial, coefficient);
    const auto d = dot_estimate(base.evaluation.gradient, step);
    if (dot_sign(d, base.evaluation.gradient, step) >= 0) return false;
    const double change = trial.evaluation.value - base.evaluation.value;
    const double predicted = coefficient * d.value;
    const double margin = change - predicted;
    const double error = coefficient * d.error + 16. * eps *
                         (std::abs(trial.evaluation.value) + std::abs(base.evaluation.value) +
                          std::abs(predicted)) + 16. * tiny;
    if (std::isfinite(margin) && std::isfinite(error)) {
        if (margin < -error) return true;
        if (margin > error) return false;
    }
    // Avoid false acceptance when both objectives round to the same large
    // constant or when an intermediate derivative product exceeds range.
    Sum sum;
    const auto one = Sum::split(1.);
    sum.add(Sum::split(trial.evaluation.value), one, 1., false);
    sum.add(Sum::split(-base.evaluation.value), one, 1., false);
    add_dot(sum, base.evaluation.gradient, step, -coefficient);
    return sum.finish_scaled().fraction <= 0.;
}

bool strong_wolfe(const Point& base, const Point& trial, const Vector& p, const Dot& d0,
                  const Dot& dt, int trial_sign, double coefficient) {
    if (trial_sign == 0) return true;
    const double scaled_base = coefficient * d0.value;
    const double margin = std::abs(dt.value) + scaled_base;
    const double error = dt.error + coefficient * d0.error +
                         16. * eps * (std::abs(dt.value) + std::abs(scaled_base)) + 16. * tiny;
    if (std::isfinite(margin) && std::isfinite(error)) {
        if (margin < -error) return true;
        if (margin > error) return false;
    }
    Sum sum;
    add_dot(sum, trial.evaluation.gradient, p, static_cast<double>(trial_sign));
    add_dot(sum, base.evaluation.gradient, p, coefficient);
    return sum.finish_scaled().fraction <= 0.;
}

struct Pair {
    Vector u, v;
    double curvature{}; // u^T v, with u=s/maxabs(s) and v=y/maxabs(y)
    double ratio{};     // maxabs(s) / maxabs(y)
    double gamma{};     // scalar inverse-Hessian seed (s^T y)/(y^T y)
};

Vector divided(const Vector& x, double scale) {
    return x.unaryExpr([=](double value) { return value / scale; });
}

std::optional<Pair> make_pair(const Point& old, const Point& next) {
    const Vector s = next.x - old.x;
    const Vector y = next.evaluation.gradient - old.evaluation.gradient;
    if (!s.allFinite() || !y.allFinite()) return std::nullopt;
    const double smax = s.cwiseAbs().maxCoeff(), ymax = y.cwiseAbs().maxCoeff();
    if (smax == 0. || ymax == 0.) return std::nullopt;
    Pair pair{divided(s, smax), divided(y, ymax), 0., smax / ymax, 0.};
    pair.curvature = pair.u.dot(pair.v);
    // Discard numerically singular or nonpositive updates instead of
    // allowing them to make the limited-memory inverse indefinite.
    const double minimum = std::max(1e-12, (8. * static_cast<double>(s.size()) + 16.) * eps) *
                           pair.u.norm() * pair.v.norm();
    if (!(pair.curvature > minimum) || !std::isfinite(pair.ratio) || pair.ratio <= 0.) {
        return std::nullopt;
    }
    pair.gamma = pair.ratio * (pair.curvature / pair.v.squaredNorm());
    if (!(pair.gamma > 0.) || !std::isfinite(pair.gamma)) return std::nullopt;
    return pair;
}

std::optional<Vector> direction(const Vector& gradient, const std::deque<Pair>& history,
                                const Vector& diagonal) {
    Vector q = gradient;
    std::vector<double> alpha(history.size());
    for (std::size_t i = history.size(); i-- > 0;) {
        const auto& pair = history[i];
        alpha[i] = pair.u.dot(q) / pair.curvature;
        if (!std::isfinite(alpha[i])) return std::nullopt;
        q.noalias() -= alpha[i] * pair.v;
        if (!q.allFinite()) return std::nullopt;
    }
    Vector r = diagonal.size() != 0 ? Vector(diagonal.cwiseProduct(q))
                                    : Vector((history.empty() ? 1. : history.back().gamma) * q);
    if (!r.allFinite()) return std::nullopt;
    for (std::size_t i = 0; i < history.size(); ++i) {
        const auto& pair = history[i];
        const double beta = pair.v.dot(r) / pair.curvature;
        const double add = std::fma(pair.ratio, alpha[i], -beta);
        if (!std::isfinite(add)) return std::nullopt;
        r.noalias() += add * pair.u;
        if (!r.allFinite()) return std::nullopt;
    }
    return -r;
}

bool valid_options(const LbfgsOptions& o, Eigen::Index n) {
    return o.memory > 0 && o.maximum_evaluations > 0 && o.maximum_line_search_trials > 0 &&
           std::isfinite(o.gradient_tolerance) && o.gradient_tolerance > 0. &&
           std::isfinite(o.initial_step) && o.initial_step > 0. &&
           std::isfinite(o.armijo_coefficient) && o.armijo_coefficient > 0. &&
           std::isfinite(o.wolfe_coefficient) && o.wolfe_coefficient > o.armijo_coefficient &&
           o.wolfe_coefficient < 1. &&
           (o.initial_inverse_hessian_diagonal.size() == 0 ||
            (o.initial_inverse_hessian_diagonal.size() == n &&
             o.initial_inverse_hessian_diagonal.allFinite() &&
             o.initial_inverse_hessian_diagonal.minCoeff() > 0.));
}

enum class TrialState { valid, no_motion, invalid, exhausted };
struct Trial {
    TrialState state{TrialState::invalid};
    std::optional<Point> point;
};

Trial evaluate(const std::function<ObjectiveEvaluation(const Vector&)>& objective,
               Vector x, std::size_t maximum, std::size_t& calls) {
    if (calls == maximum) return {TrialState::exhausted, std::nullopt};
    ++calls;
    ObjectiveEvaluation value;
    try {
        value = objective(x);
    } catch (const std::domain_error&) {
        return {TrialState::invalid, std::nullopt};
    }
    if (value.gradient.size() != x.size()) {
        throw std::invalid_argument("L-BFGS objective gradient dimension changed");
    }
    if (!std::isfinite(value.value) || !value.gradient.allFinite()) {
        return {TrialState::invalid, std::nullopt};
    }
    return {TrialState::valid, Point{std::move(x), std::move(value)}};
}

struct LineResult {
    std::optional<Point> point;
    NumericalStatus status{NumericalStatus::tolerance_not_met};
};

LineResult line_search(const std::function<ObjectiveEvaluation(const Vector&)>& objective,
                       const Point& base, const Vector& p, const LbfgsOptions& options,
                       bool first_order, std::size_t& calls) {
    const auto d0 = dot_estimate(base.evaluation.gradient, p);
    if (dot_sign(d0, base.evaluation.gradient, p) >= 0) return {};
    std::size_t attempts = 0;
    bool had_valid = false, had_invalid = false;
    const auto try_trial = [&](double alpha) {
        ++attempts;
        Vector x(base.x.size());
        for (Eigen::Index i = 0; i < x.size(); ++i) x(i) = std::fma(alpha, p(i), base.x(i));
        if (!x.allFinite()) {
            had_invalid = true;
            return Trial{TrialState::invalid, std::nullopt};
        }
        if ((x.array() == base.x.array()).all()) return Trial{TrialState::no_motion, std::nullopt};
        try {
            auto trial = evaluate(objective, std::move(x), options.maximum_evaluations, calls);
            had_valid = had_valid || trial.state == TrialState::valid;
            had_invalid = had_invalid || trial.state == TrialState::invalid;
            return trial;
        } catch (const NonfiniteEvaluation&) {
            // Differentiation wrappers signal a nonfinite provisional value
            // or Jacobian with this specific type. The combined callback
            // count is already charged by evaluate; zoom exactly as for
            // a returned nonfinite trial. Initial evaluation and all other
            // invalid_argument/runtime exceptions keep their strict contract.
            had_invalid = true;
            return Trial{TrialState::invalid, std::nullopt};
        }
    };
    const auto failed = [&]() {
        if (calls == options.maximum_evaluations) return LineResult{std::nullopt, NumericalStatus::max_iterations};
        return LineResult{std::nullopt, had_invalid && !had_valid ? NumericalStatus::numerical_failure
                                                                 : NumericalStatus::tolerance_not_met};
    };
    const auto allowed = [&]() {
        return attempts < options.maximum_line_search_trials && calls < options.maximum_evaluations;
    };
    struct Endpoint { double alpha, value; bool at_base; };
    const auto zoom = [&](Endpoint lo, double hi) -> LineResult {
        while (allowed()) {
            const double alpha = lo.alpha + 0.5 * (hi - lo.alpha);
            if (!(alpha > std::min(lo.alpha, hi) && alpha < std::max(lo.alpha, hi))) break;
            auto trial = try_trial(alpha);
            if (trial.state == TrialState::no_motion && lo.at_base) {
                lo.alpha = alpha;
                continue;
            }
            if (trial.state != TrialState::valid) {
                hi = alpha;
                continue;
            }
            auto& point = *trial.point;
            if (!armijo(base, point, options.armijo_coefficient) || point.evaluation.value >= lo.value) {
                hi = alpha;
            } else {
                const auto derivative = dot_estimate(point.evaluation.gradient, p);
                const int sign = dot_sign(derivative, point.evaluation.gradient, p);
                if (strong_wolfe(base, point, p, d0, derivative, sign, options.wolfe_coefficient)) {
                    return {std::move(trial.point), NumericalStatus::success};
                }
                if ((sign > 0 && hi > lo.alpha) || (sign < 0 && hi < lo.alpha)) hi = lo.alpha;
                lo = {alpha, point.evaluation.value, false};
            }
        }
        return failed();
    };
    double alpha = options.initial_step;
    if (first_order) {
        alpha /= std::max(1., p.cwiseAbs().maxCoeff());
        if (alpha == 0.) alpha = tiny;
    }
    Endpoint lo{0., base.evaluation.value, true};
    while (allowed()) {
        auto trial = try_trial(alpha);
        if (trial.state == TrialState::invalid) return zoom(lo, alpha);
        if (trial.state == TrialState::exhausted) return failed();
        if (trial.state == TrialState::no_motion) {
            if (!lo.at_base) return failed();
            lo.alpha = alpha;
        } else {
            auto& point = *trial.point;
            if (!armijo(base, point, options.armijo_coefficient) ||
                (!lo.at_base && point.evaluation.value >= lo.value)) {
                return zoom(lo, alpha);
            }
            const auto derivative = dot_estimate(point.evaluation.gradient, p);
            const int sign = dot_sign(derivative, point.evaluation.gradient, p);
            if (strong_wolfe(base, point, p, d0, derivative, sign, options.wolfe_coefficient)) {
                return {std::move(trial.point), NumericalStatus::success};
            }
            if (sign > 0) return zoom({alpha, point.evaluation.value, false}, lo.alpha);
            lo = {alpha, point.evaluation.value, false};
        }
        const double largest = std::numeric_limits<double>::max();
        const double next = alpha <= 0.5 * largest ? 2. * alpha : largest;
        if (!(next > alpha)) break;
        alpha = next;
    }
    return failed();
}

} // namespace

LbfgsResult solve_lbfgs(const std::function<ObjectiveEvaluation(const Vector&)>& objective,
                        const Vector& initial, const LbfgsOptions& options) {
    const Eigen::Index n = initial.size();
    if (!objective || n == 0 || !initial.allFinite() || !valid_options(options, n)) {
        throw std::invalid_argument("Invalid L-BFGS problem or options");
    }
    LbfgsResult result;
    result.solution = initial;
    auto initial_evaluation = evaluate(objective, initial, options.maximum_evaluations, result.evaluations);
    if (initial_evaluation.state != TrialState::valid) return result;
    Point current = std::move(*initial_evaluation.point);
    std::deque<Pair> history;
    const auto publish = [&]() {
        result.solution = current.x;
        result.gradient = current.evaluation.gradient;
        result.objective = current.evaluation.value;
        result.gradient_norm = result.gradient.cwiseAbs().maxCoeff();
        result.stored_pairs = history.size();
    };
    for (;;) {
        const double gradient_norm = current.evaluation.gradient.cwiseAbs().maxCoeff();
        if (gradient_norm <= options.gradient_tolerance) {
            publish();
            result.status = NumericalStatus::success;
            return result;
        }
        if (result.iterations == options.maximum_iterations || result.evaluations == options.maximum_evaluations) {
            publish();
            result.status = NumericalStatus::max_iterations;
            return result;
        }
        auto candidate = direction(current.evaluation.gradient, history,
                                   options.initial_inverse_hessian_diagonal);
        bool first_order = history.empty() && options.initial_inverse_hessian_diagonal.size() == 0;
        if (!candidate || dot_sign(dot_estimate(current.evaluation.gradient, *candidate),
                                    current.evaluation.gradient, *candidate) >= 0) {
            history.clear();
            ++result.history_resets;
            candidate = -current.evaluation.gradient;
            first_order = true;
        }
        auto line = line_search(objective, current, *candidate, options, first_order, result.evaluations);
        if (!line.point && !first_order && result.evaluations < options.maximum_evaluations) {
            // Forget a bad quasi-Newton model once, then retry from the same
            // accepted point. Preserve every callback evaluation in the budget.
            history.clear();
            ++result.history_resets;
            line = line_search(objective, current, -current.evaluation.gradient,
                               options, true, result.evaluations);
        }
        if (!line.point) {
            publish();
            result.status = line.status;
            return result;
        }
        Point next = std::move(*line.point);
        if (auto pair = make_pair(current, next)) {
            if (history.size() == options.memory) history.pop_front();
            history.push_back(std::move(*pair));
            ++result.accepted_pairs;
        } else {
            ++result.skipped_pairs;
        }
        current = std::move(next);
        ++result.iterations;
    }
}

} // namespace control_library

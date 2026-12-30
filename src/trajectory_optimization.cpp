#include <control_library/trajectory_optimization.hpp>
#include <control_library/differentiation.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void project(Matrix& controls, const Vector& lower, const Vector& upper) {
    for (Eigen::Index k = 0; k < controls.cols(); ++k) {
        auto column = controls.col(k);
        column = column.cwiseMax(lower).cwiseMin(upper);
    }
}

double projected_gradient_norm(const Matrix& U, const Matrix& gradient, const Vector& lo,
                               const Vector& hi) {
    double norm = 0.0;
    for (Eigen::Index k = 0; k < U.cols(); ++k)
        for (Eigen::Index i = 0; i < U.rows(); ++i) {
            const double g = gradient(i, k);
            const double distance = g > 0.0 ? U(i, k) - lo(i) : hi(i) - U(i, k);
            const double component = std::min(std::abs(g), std::max(0.0, distance));
            norm = std::hypot(norm, component);
        }
    return norm;
}

void check_vector(const Vector& x, Eigen::Index n, const char* name) {
    if (x.size() != n || !x.allFinite())
        throw std::invalid_argument(std::string(name) +
                                    " has invalid dimension or nonfinite values");
}

void validate_shooting(const DirectShootingProblem& p, const Matrix& controls) {
    p.system.validate();
    const auto m = p.system.input_dimension;
    if (m <= 0 || p.horizon <= 0)
        throw std::invalid_argument(
            "direct shooting requires positive input dimension and horizon");
    check_vector(p.initial_state, p.system.state_dimension, "initial state");
    if (controls.rows() != m || controls.cols() != p.horizon || !controls.allFinite())
        throw std::invalid_argument("controls must be finite input_dimension-by-horizon");
    if (!p.stage_cost || !p.stage_state_gradient || !p.stage_input_gradient || !p.terminal_cost ||
        !p.terminal_gradient || !p.dynamics_state_jacobian || !p.dynamics_input_jacobian)
        throw std::invalid_argument(
            "direct-shooting cost and dynamics Jacobian callbacks are required");
}

using CostSum = detail::QuadraticCostAccumulator;

void add_cost(CostSum& sum, double value) {
    if (value != 0.0)
        sum.add(CostSum::split(value), CostSum::split(1.0), 1.0, false);
}

// Keep ordinary well-conditioned totals in their existing arithmetic order.
// A finite cost sum can otherwise disappear in cancellation, or overflow an
// intermediate even when its final value is representable.
double resolved_objective(double total, double magnitude, const std::vector<double>& costs) {
    if (std::isfinite(total) && std::isfinite(magnitude) && std::abs(total) >= 0.25 * magnitude)
        return total;
    CostSum sum;
    for (double value : costs) add_cost(sum, value);
    return sum.finish();
}

enum class RolloutStatus { success, stage_cost, transition, terminal_cost, objective };

// An accepted trial reuses this trajectory in the adjoint sweep.
RolloutStatus rollout(const DirectShootingProblem& p, const Matrix& controls,
                     DirectShootingEvaluation& e, std::vector<double>& costs) {
    const auto n = p.system.state_dimension;
    e.states.resize(static_cast<std::size_t>(p.horizon) + 1);
    e.states.front() = p.initial_state;
    costs.resize(e.states.size());
    e.objective = 0.0;
    double magnitude = 0.0;
    Vector input(p.system.input_dimension);
    for (Eigen::Index k = 0; k < p.horizon; ++k) {
        const auto i = static_cast<std::size_t>(k);
        const Vector& x = e.states[i];
        input = controls.col(k);
        const double stage = p.stage_cost(x, input);
        if (!std::isfinite(stage))
            return RolloutStatus::stage_cost;
        costs[i] = stage;
        e.objective += stage;
        magnitude += std::abs(stage);
        e.states[i + 1] = p.system.g(x, input);
        if (e.states[i + 1].size() != n)
            throw std::invalid_argument("discrete dynamics output has invalid dimension or nonfinite values");
        if (!e.states[i + 1].allFinite())
            return RolloutStatus::transition;
    }
    const double terminal = p.terminal_cost(e.states.back());
    if (!std::isfinite(terminal))
        return RolloutStatus::terminal_cost;
    costs.back() = terminal;
    e.objective += terminal;
    magnitude += std::abs(terminal);
    e.objective = resolved_objective(e.objective, magnitude, costs);
    return std::isfinite(e.objective) ? RolloutStatus::success : RolloutStatus::objective;
}

void require_rollout(RolloutStatus status) {
    switch (status) {
    case RolloutStatus::success:
        return;
    case RolloutStatus::stage_cost:
        throw std::runtime_error("stage cost returned a nonfinite value");
    case RolloutStatus::transition:
        throw std::invalid_argument("discrete dynamics output has invalid dimension or nonfinite values");
    case RolloutStatus::terminal_cost:
        throw std::runtime_error("terminal cost returned a nonfinite value");
    case RolloutStatus::objective:
        throw std::runtime_error("objective sum is nonfinite");
    }
}

// Compare callback-level objective decrease, not rounded absolute totals.
// Each represented projected displacement is opposite its gradient (or zero),
// so the slope terms have one sign. An exact fallback also handles a physical
// displacement or product outside binary64 before the Armijo coefficient is
// applied. In unchanged coordinates no slope contribution is needed.
bool sufficient_decrease(const std::vector<double>& before, const std::vector<double>& after,
                         const Matrix& current, const Matrix& candidate, const Matrix& gradient,
                         double coefficient) {
    double margin = 0.0, magnitude = 0.0;
    double terms = 2.0 * static_cast<double>(gradient.size()) + 4.0;
    for (std::size_t k = 0; k < before.size(); ++k) {
        if (before[k] == after[k]) continue;
        margin += before[k] - after[k];
        magnitude += std::abs(before[k]) + std::abs(after[k]);
        terms += 2.0;
    }
    const double slope = (gradient.array() * (candidate - current).array()).sum();
    const double required = coefficient * slope;
    margin += required;
    magnitude += std::abs(required);
    constexpr double eps = std::numeric_limits<double>::epsilon();
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    const double factor = 16.0 * terms * eps;
    const double bound = factor * magnitude + 16.0 * terms * tiny;
    if (factor < 0.125 && std::isfinite(margin) && std::isfinite(bound)) {
        if (margin > bound) return true;
        if (margin < -bound) return false;
    }

    CostSum exact;
    for (std::size_t k = 0; k < before.size(); ++k) {
        if (before[k] == after[k]) continue;
        add_cost(exact, before[k]);
        add_cost(exact, -after[k]);
    }
    for (Eigen::Index k = 0; k < gradient.size(); ++k) {
        const double g = gradient.data()[k], u = candidate.data()[k], old = current.data()[k];
        if (g == 0.0 || u == old) continue;
        const auto factor_g = CostSum::split(g);
        exact.add(factor_g, CostSum::split(u), coefficient, false);
        exact.add(factor_g, CostSum::split(old), -coefficient, false);
    }
    return exact.finish_scaled().fraction >= 0.0;
}

double spectral_step(const Matrix& current, const Matrix& candidate, const Matrix& gradient,
                     const Matrix& candidate_gradient, double accepted, double minimum) {
    const auto displacement = (candidate - current).array();
    const double squared_step = displacement.square().sum();
    const double curvature = (displacement * (candidate_gradient - gradient).array()).sum();
    constexpr double normal_min = std::numeric_limits<double>::min();
    if (!(std::isfinite(squared_step) && squared_step >= normal_min &&
          std::isfinite(curvature) && curvature >= normal_min)) {
        return accepted;
    }
    const double step = squared_step / curvature;
    if (!(std::isfinite(step) && step > 0.0)) {
        return accepted;
    }
    // BB1 fits a scalar inverse Hessian to the accepted projected step.
    // Bound the next trial relative to the step just accepted by Armijo.
    const double maximum = std::min(accepted, 0.5 * std::numeric_limits<double>::max()) * 2.0;
    return std::clamp(step, std::max(minimum, 0.25 * accepted), maximum);
}

// Distinguish a correctly shaped derivative that is unavailable at a
// provisional trial from a malformed callback contract. The specialized
// exceptions retain the public diagnostic's existing base exception types.
void check_adjoint_dimension(const Vector& value, Eigen::Index size, const char* name) {
    if (value.size() != size)
        throw std::invalid_argument(std::string(name) + " has invalid dimension or nonfinite values");
}
void check_adjoint_finite(const Vector& value, const char* name) {
    if (!value.allFinite())
        throw NonfiniteEvaluation(std::string(name) + " has invalid dimension or nonfinite values");
}

class AdjointRangeFailure : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

void adjoint(const DirectShootingProblem& p, const Matrix& controls, DirectShootingEvaluation& e) {
    const auto n = p.system.state_dimension, m = p.system.input_dimension;
    Vector costate = p.terminal_gradient(e.states.back());
    check_adjoint_dimension(costate, n, "terminal gradient");
    check_adjoint_finite(costate, "terminal gradient");
    e.control_gradient.resize(m, p.horizon);
    Vector input(m);
    // Consume each linearization immediately. Only one pair of Jacobians is live.
    for (Eigen::Index k = p.horizon; k-- > 0;) {
        const auto& x = e.states[static_cast<std::size_t>(k)];
        input = controls.col(k);
        Vector previous = p.stage_state_gradient(x, input);
        const Vector direct = p.stage_input_gradient(x, input);
        // Both callbacks have already returned. A malformed dimension in
        // either is fatal even if the other vector is a nonfinite trial.
        check_adjoint_dimension(previous, n, "stage state gradient");
        check_adjoint_dimension(direct, m, "stage input gradient");
        check_adjoint_finite(previous, "stage state gradient");
        check_adjoint_finite(direct, "stage input gradient");
        const Matrix fx = p.dynamics_state_jacobian(x, input);
        const Matrix fu = p.dynamics_input_jacobian(x, input);
        if (fx.rows() != n || fx.cols() != n || fu.rows() != n || fu.cols() != m)
            throw std::invalid_argument(
                "dynamics Jacobian callback returned invalid shape or nonfinite values");
        if (!fx.allFinite() || !fu.allFinite())
            throw NonfiniteEvaluation(
                "dynamics Jacobian callback returned invalid shape or nonfinite values");
        e.control_gradient.col(k) = direct;
        e.control_gradient.col(k).noalias() += fu.transpose() * costate;
        // The initial state is prescribed. Its costate is neither read by
        // another interval nor returned. Retain all supplied derivative
        // callbacks and validation, but omit this unused dense product.
        if (k != 0) {
            previous.noalias() += fx.transpose() * costate;
            costate.swap(previous);
        }
    }
    if (!e.control_gradient.allFinite())
        throw AdjointRangeFailure("adjoint gradient is nonfinite");
}

} // namespace

std::optional<Vector> DirectShootingResult::first_input() const {
    if (!complete() || controls.cols() == 0)
        return std::nullopt;
    return Vector(controls.col(0));
}

DirectShootingEvaluation evaluate_direct_shooting(const DirectShootingProblem& p, const Matrix& U) {
    validate_shooting(p, U);
    DirectShootingEvaluation result;
    std::vector<double> costs;
    require_rollout(rollout(p, U, result, costs));
    adjoint(p, U, result);
    return result;
}

DirectShootingResult solve_direct_shooting(const DirectShootingProblem& p, const Matrix& initial,
                                           const DirectShootingOptions& o) {
    validate_shooting(p, initial);
    const auto m = p.system.input_dimension;
    check_vector(p.lower_input, m, "lower input bound");
    check_vector(p.upper_input, m, "upper input bound");
    if ((p.lower_input.array() > p.upper_input.array()).any())
        throw std::invalid_argument("lower input bound exceeds upper bound");
    if (o.maximum_iterations <= 0 || o.maximum_backtracking_steps <= 0 ||
        !(o.gradient_tolerance > 0) || !(o.initial_step_size > 0) || !(o.minimum_step_size > 0) ||
        !(o.armijo_constant > 0 && o.armijo_constant < 1) || !std::isfinite(o.gradient_tolerance) ||
        !std::isfinite(o.initial_step_size) || !std::isfinite(o.minimum_step_size))
        throw std::invalid_argument("invalid direct-shooting options");

    DirectShootingResult out;
    out.controls = initial;
    project(out.controls, p.lower_input, p.upper_input);
    DirectShootingEvaluation trial;
    std::vector<double> accepted_costs, trial_costs;
    // Do not advance controls until all derivatives for the trial are valid.
    const auto commit = [&] {
        out.states.swap(trial.states);
        out.control_gradient.swap(trial.control_gradient);
        accepted_costs.swap(trial_costs);
        out.objective = trial.objective;
        out.projected_gradient_norm = projected_gradient_norm(
            out.controls, out.control_gradient, p.lower_input, p.upper_input);
    };
    try {
        require_rollout(rollout(p, out.controls, trial, trial_costs));
        ++out.objective_evaluations;
        adjoint(p, out.controls, trial);
        commit();

        double alpha = o.initial_step_size;
        Matrix candidate;
        while (out.iterations < o.maximum_iterations &&
               out.projected_gradient_norm > o.gradient_tolerance) {
            bool accepted = false;
            bool nonfinite_trial = false;
            bool invalid_adjoint_trial = false;
            for (Eigen::Index ls = 0;
                 ls < o.maximum_backtracking_steps && alpha >= o.minimum_step_size;
                 ++ls, alpha *= 0.5) {
                candidate = out.controls - alpha * out.control_gradient;
                // The product alone may exceed the numeric range while its
                // subtraction from the current input is finite. Resolve only
                // exceptional coordinates; a genuinely overflowing affine
                // trial is still projected to the corresponding finite bound.
                if (!candidate.allFinite()) {
                    for (Eigen::Index i = 0; i < candidate.size(); ++i)
                        if (!std::isfinite(candidate.data()[i]))
                            candidate.data()[i] = std::fma(-alpha, out.control_gradient.data()[i],
                                                          out.controls.data()[i]);
                }
                project(candidate, p.lower_input, p.upper_input);
                // A representable step can have a squared norm that underflows.
                if ((candidate.array() == out.controls.array()).all())
                    continue;

                if (rollout(p, candidate, trial, trial_costs) != RolloutStatus::success) {
                    nonfinite_trial = true;
                    continue;
                }
                ++out.objective_evaluations;
                if (sufficient_decrease(accepted_costs, trial_costs, out.controls, candidate,
                                        out.control_gradient, o.armijo_constant)) {
                    // A finite decreasing objective is not an accepted
                    // iterate until its adjoint is also available. A domain
                    // failure at this trial can admit a shorter fully valid
                    // update; arbitrary callback failures and bad dimensions
                    // still terminate with the previous complete iterate.
                    try {
                        adjoint(p, candidate, trial);
                    } catch (const NonfiniteEvaluation&) {
                        invalid_adjoint_trial = true;
                        continue;
                    } catch (const std::domain_error&) {
                        invalid_adjoint_trial = true;
                        continue;
                    } catch (const AdjointRangeFailure&) {
                        invalid_adjoint_trial = true;
                        continue;
                    }
                    if (o.maximum_backtracking_steps > 1) {
                        alpha = spectral_step(out.controls, candidate, out.control_gradient,
                                              trial.control_gradient, alpha, o.minimum_step_size);
                    }
                    out.controls.swap(candidate);
                    commit();
                    ++out.iterations;
                    accepted = true;
                    break;
                }
            }
            if (!accepted) {
                out.status = NumericalStatus::numerical_failure;
                out.message = invalid_adjoint_trial
                                  ? "monotonic backtracking failed after invalid adjoint trials"
                              : nonfinite_trial
                                  ? "monotonic backtracking failed after nonfinite objective trials"
                                  : "monotonic backtracking failed to find an acceptable step";
                return out;
            }
        }
        if (out.projected_gradient_norm <= o.gradient_tolerance) {
            out.status = NumericalStatus::success;
            out.message = out.iterations == o.maximum_iterations
                              ? "projected-gradient tolerance met at iteration limit"
                              : "projected-gradient tolerance met";
        } else {
            out.status = NumericalStatus::max_iterations;
            out.message = "projected-gradient iteration limit reached";
        }
    } catch (const std::exception& ex) {
        out.status = NumericalStatus::numerical_failure;
        out.message = ex.what();
    }
    return out;
}
} // namespace control_library

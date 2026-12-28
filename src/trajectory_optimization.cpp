#include <control_library/trajectory_optimization.hpp>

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

enum class RolloutStatus { success, stage_cost, transition, terminal_cost, objective };

// An accepted trial reuses this trajectory in the adjoint sweep.
RolloutStatus rollout(const DirectShootingProblem& p, const Matrix& controls,
                     DirectShootingEvaluation& e) {
    const auto n = p.system.state_dimension;
    e.states.resize(static_cast<std::size_t>(p.horizon) + 1);
    e.states.front() = p.initial_state;
    e.objective = 0.0;
    Vector input(p.system.input_dimension);
    for (Eigen::Index k = 0; k < p.horizon; ++k) {
        const auto i = static_cast<std::size_t>(k);
        const Vector& x = e.states[i];
        input = controls.col(k);
        const double stage = p.stage_cost(x, input);
        if (!std::isfinite(stage))
            return RolloutStatus::stage_cost;
        e.objective += stage;
        e.states[i + 1] = p.system.g(x, input);
        if (e.states[i + 1].size() != n)
            throw std::invalid_argument("discrete dynamics output has invalid dimension or nonfinite values");
        if (!e.states[i + 1].allFinite())
            return RolloutStatus::transition;
    }
    const double terminal = p.terminal_cost(e.states.back());
    if (!std::isfinite(terminal))
        return RolloutStatus::terminal_cost;
    e.objective += terminal;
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

void adjoint(const DirectShootingProblem& p, const Matrix& controls, DirectShootingEvaluation& e) {
    const auto n = p.system.state_dimension, m = p.system.input_dimension;
    Vector costate = p.terminal_gradient(e.states.back());
    check_vector(costate, n, "terminal gradient");
    e.control_gradient.resize(m, p.horizon);
    Vector input(m);
    // Consume each linearization immediately. Only one pair of Jacobians is live.
    for (Eigen::Index k = p.horizon; k-- > 0;) {
        const auto& x = e.states[static_cast<std::size_t>(k)];
        input = controls.col(k);
        Vector previous = p.stage_state_gradient(x, input);
        const Vector direct = p.stage_input_gradient(x, input);
        check_vector(previous, n, "stage state gradient");
        check_vector(direct, m, "stage input gradient");
        const Matrix fx = p.dynamics_state_jacobian(x, input);
        const Matrix fu = p.dynamics_input_jacobian(x, input);
        if (fx.rows() != n || fx.cols() != n || !fx.allFinite() || fu.rows() != n ||
            fu.cols() != m || !fu.allFinite())
            throw std::invalid_argument(
                "dynamics Jacobian callback returned invalid shape or nonfinite values");
        e.control_gradient.col(k) = direct;
        e.control_gradient.col(k).noalias() += fu.transpose() * costate;
        previous.noalias() += fx.transpose() * costate;
        costate.swap(previous);
    }
    if (!e.control_gradient.allFinite())
        throw std::runtime_error("adjoint gradient is nonfinite");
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
    require_rollout(rollout(p, U, result));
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
    // Do not advance controls until all derivatives for the trial are valid.
    const auto commit = [&] {
        out.states.swap(trial.states);
        out.control_gradient.swap(trial.control_gradient);
        out.objective = trial.objective;
        out.projected_gradient_norm = projected_gradient_norm(
            out.controls, out.control_gradient, p.lower_input, p.upper_input);
    };
    try {
        require_rollout(rollout(p, out.controls, trial));
        ++out.objective_evaluations;
        adjoint(p, out.controls, trial);
        commit();

        double alpha = o.initial_step_size;
        Matrix candidate;
        while (out.iterations < o.maximum_iterations &&
               out.projected_gradient_norm > o.gradient_tolerance) {
            bool accepted = false;
            bool nonfinite_trial = false;
            for (Eigen::Index ls = 0;
                 ls < o.maximum_backtracking_steps && alpha >= o.minimum_step_size;
                 ++ls, alpha *= 0.5) {
                candidate = out.controls - alpha * out.control_gradient;
                project(candidate, p.lower_input, p.upper_input);
                // A representable step can have a squared norm that underflows.
                if ((candidate.array() == out.controls.array()).all())
                    continue;

                if (rollout(p, candidate, trial) != RolloutStatus::success) {
                    nonfinite_trial = true;
                    continue;
                }
                ++out.objective_evaluations;
                const double slope =
                    (out.control_gradient.array() * (candidate - out.controls).array()).sum();
                if (trial.objective <= out.objective + o.armijo_constant * slope) {
                    adjoint(p, candidate, trial);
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
                out.message = nonfinite_trial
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

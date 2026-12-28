#include <control_library/continuous_nmpc.hpp>

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

struct FlowState {
    Vector state;
    Matrix derivative;
    double cost{0.0};
    Vector cost_derivative;

    bool finite() const {
        return state.allFinite() && derivative.allFinite() && std::isfinite(cost) &&
               cost_derivative.allFinite();
    }
};

FlowState shifted(const FlowState& point, const FlowState& slope, double step) {
    return {point.state + step * slope.state, point.derivative + step * slope.derivative,
            point.cost + step * slope.cost, point.cost_derivative + step * slope.cost_derivative};
}

using IntervalProbe = std::function<void(double, const Vector&)>;

void running_cost_slope(FlowState& slope, const ContinuousRunningCost& running_cost,
                        const TimedOperatingPoint& point, const Matrix& derivative,
                        bool differentiate) {
    const Eigen::Index n = point.state.size(), m = point.input.size();
    if (differentiate) {
        slope.cost_derivative = Vector::Zero(n + m);
    }
    if (running_cost) {
        const auto evaluation = running_cost(point.time, point.state, point.input);
        require(evaluation.state_gradient.size() == n && evaluation.input_gradient.size() == m,
                "Incorrect continuous running-cost gradient dimensions");
        slope.cost = evaluation.value;
        if (differentiate) {
            slope.cost_derivative.noalias() = derivative.leftCols(n + m).transpose() *
                                              evaluation.state_gradient;
            slope.cost_derivative.tail(m) += evaluation.input_gradient;
        }
    }
}

FlowState backward_euler_step(const TimedContinuousSystem& system, const FlowState& start,
                              TimedOperatingPoint& point, double time, double step,
                              const HeldInputIntegrationOptions& options, bool differentiate,
                              const ContinuousRunningCost& running_cost) {
    const auto n = system.state_dimension;
    point.time = time;
    point.state = start.state;
    for (Eigen::Index iteration = 0;; ++iteration) {
        const auto evaluation = evaluate_model_jacobian(system.dynamics, point);
        require(evaluation.value.size() == n, "Incorrect continuous dynamics output dimension");
        const Vector increment = step * evaluation.value;
        const Vector residual = point.state - start.state - increment;
        const double norm = residual.lpNorm<Eigen::Infinity>();
        if (!residual.allFinite()) {
            throw NonfiniteEvaluation("Nonfinite backward Euler residual");
        }
        const double scale = std::max({1.0, point.state.lpNorm<Eigen::Infinity>(),
                                       start.state.lpNorm<Eigen::Infinity>(),
                                       increment.lpNorm<Eigen::Infinity>()});
        const bool converged = norm / scale <= options.newton_tolerance;
        if (!converged && iteration == options.maximum_newton_iterations) {
            throw NonfiniteEvaluation("Backward Euler exhausted its Newton budget");
        }

        Eigen::FullPivLU<Matrix> factor;
        if (!converged || differentiate) {
            const Matrix equation = Matrix::Identity(n, n) - step * evaluation.jacobian.state;
            if (!equation.allFinite()) {
                throw NonfiniteEvaluation("Nonfinite backward Euler Jacobian");
            }
            factor.compute(equation);
            if (!factor.isInvertible()) {
                throw NonfiniteEvaluation("Singular backward Euler Jacobian");
            }
        }
        if (converged) {
            FlowState end{point.state, {}, start.cost, start.cost_derivative};
            if (differentiate) {
                Matrix sensitivity_rhs = start.derivative;
                sensitivity_rhs.middleCols(n, system.input_dimension) += step * evaluation.jacobian.input;
                sensitivity_rhs.rightCols(system.parameter_dimension) += step * evaluation.jacobian.parameters;
                end.derivative = factor.solve(sensitivity_rhs);
            }
            FlowState slope;
            running_cost_slope(slope, running_cost, point, end.derivative, differentiate);
            end.cost += step * slope.cost;
            end.cost_derivative += step * slope.cost_derivative;
            return end;
        }

        const Vector direction = factor.solve(-residual);
        const Vector base = point.state;
        bool improved = false;
        double fraction = 1.0;
        for (int attempt = 0; attempt < 8; ++attempt, fraction *= 0.5) {
            point.state = base + fraction * direction;
            if (!point.state.allFinite()) {
                continue;
            }
            try {
                const Vector value = system.dynamics.value(time, point.state, point.input, point.parameters);
                require(value.size() == n, "Incorrect continuous dynamics output dimension");
                const Vector trial = point.state - start.state - step * value;
                if (trial.allFinite() && trial.lpNorm<Eigen::Infinity>() < norm) {
                    improved = true;
                    break;
                }
            } catch (const NonfiniteEvaluation&) {
                continue;
            } catch (const std::domain_error&) {
                continue;
            }
        }
        if (!improved) {
            throw NonfiniteEvaluation("Backward Euler could not decrease its Newton residual");
        }
    }
}

void validate_stepper(const HeldInputIntegrationOptions& options) {
    if (options.method == HeldInputIntegrator::backward_euler) {
        require(options.maximum_newton_iterations > 0 && std::isfinite(options.newton_tolerance) &&
                    options.newton_tolerance > 0.0 && options.newton_tolerance < 1.0,
                "Invalid backward Euler Newton settings");
    } else {
        require(options.method == HeldInputIntegrator::rk4, "Invalid held-input integration method");
    }
}

FlowState integrate_interval(const TimedContinuousSystem& system, const TimedOperatingPoint& initial,
                             double duration, Eigen::Index substeps, bool differentiate,
                             const HeldInputIntegrationOptions& options,
                             const ContinuousRunningCost& running_cost = {},
                             const IntervalProbe& probe = {}) {
    const auto n = system.state_dimension;
    const auto m = system.input_dimension;
    const auto p = system.parameter_dimension;
    const auto index_limit = std::numeric_limits<Eigen::Index>::max();
    require(n <= index_limit - m && p <= index_limit - n - m,
            "Held-input sensitivity dimensions are too large");
    require(initial.state.size() == n && initial.input.size() == m && initial.parameters.size() == p &&
                initial.state.allFinite() && initial.input.allFinite() && initial.parameters.allFinite(),
            "Invalid initial state, input, or parameters for a held interval");
    require(substeps > 0 && std::isfinite(duration) && duration > 0.0 && std::isfinite(initial.time) &&
                std::isfinite(initial.time + duration) && initial.time + duration > initial.time,
            "A held interval requires a finite advancing time grid");

    FlowState flow{initial.state, {}, 0.0, {}};
    if (differentiate) {
        flow.derivative = Matrix::Zero(n, n + m + p);
        flow.derivative.leftCols(n).setIdentity();
        flow.cost_derivative = Vector::Zero(n + m);
    }
    TimedOperatingPoint point = initial;
    const auto rhs = [&](double time, const FlowState& stage) {
        if (!stage.finite()) {
            throw NonfiniteEvaluation("Nonfinite internal stage of the held interval");
        }
        point.time = time;
        point.state = stage.state;
        FlowState slope;
        if (differentiate) {
            auto evaluation = evaluate_model_jacobian(system.dynamics, point);
            slope.state = std::move(evaluation.value);
            require(slope.state.size() == n, "Incorrect continuous dynamics output dimension");
            slope.derivative.noalias() = evaluation.jacobian.state * stage.derivative;
            slope.derivative.middleCols(n, m) += evaluation.jacobian.input;
            slope.derivative.rightCols(p) += evaluation.jacobian.parameters;
        } else {
            slope.state = system.dynamics.value(time, point.state, point.input, point.parameters);
            require(slope.state.size() == n, "Incorrect continuous dynamics output dimension");
        }
        running_cost_slope(slope, running_cost, point, stage.derivative, differentiate);
        if (!slope.finite()) {
            throw NonfiniteEvaluation("Nonfinite dynamics or cost in the held interval");
        }
        return slope;
    };

    double time = initial.time;
    for (Eigen::Index k = 0; k < substeps; ++k) {
        const double fraction = static_cast<double>(k + 1) / static_cast<double>(substeps);
        const double next = initial.time + fraction * duration;
        const double step = next - time;
        require(std::isfinite(step) && step > 0.0, "Held-input integration grid cannot advance");
        if (options.method == HeldInputIntegrator::backward_euler) {
            flow = backward_euler_step(system, flow, point, next, step, options, differentiate, running_cost);
        } else {
            const double half = 0.5 * step;
            const auto k1 = rhs(time, flow);
            const auto k2 = rhs(time + half, shifted(flow, k1, half));
            const auto k3 = rhs(time + half, shifted(flow, k2, half));
            const auto k4 = rhs(next, shifted(flow, k3, step));
            const double sixth = step / 6.0;
            flow.state += sixth * (k1.state + 2.0 * k2.state + 2.0 * k3.state + k4.state);
            flow.derivative += sixth * (k1.derivative + 2.0 * k2.derivative +
                                          2.0 * k3.derivative + k4.derivative);
            flow.cost += sixth * (k1.cost + 2.0 * k2.cost + 2.0 * k3.cost + k4.cost);
            flow.cost_derivative += sixth * (k1.cost_derivative + 2.0 * k2.cost_derivative +
                                              2.0 * k3.cost_derivative + k4.cost_derivative);
        }
        if (!flow.finite()) {
            throw NonfiniteEvaluation("Nonfinite integrated state, cost, or sensitivities");
        }
        time = next;
        if (probe && k + 1 < substeps) {
            probe(time, flow.state);
        }
    }
    return flow;
}

ModelEvaluation transition_from(FlowState& flow, const TimedContinuousSystem& model) {
    const auto n = model.state_dimension;
    const auto m = model.input_dimension;
    return {std::move(flow.state), {flow.derivative.leftCols(n), flow.derivative.middleCols(n, m),
                                   flow.derivative.rightCols(model.parameter_dimension)}};
}

StageObjectiveEvaluation cost_from(const FlowState& flow, const TimedContinuousSystem& model) {
    return {flow.cost, flow.cost_derivative.head(model.state_dimension),
            flow.cost_derivative.tail(model.input_dimension)};
}

MultipleShootingProblem transcribe(const std::shared_ptr<const ContinuousShootingProblem>& problem,
                                   const ContinuousShootingOptions& options) {
    problem->system.validate();
    validate_stepper(options.stepper);
    require(std::isfinite(problem->sample_time) && problem->sample_time > 0.0 &&
                options.integration_substeps > 0 && options.verification_substeps >= 0,
            "Invalid continuous shooting interval or integration settings");
    require(problem->running_cost && problem->terminal_cost,
            "Continuous shooting requires running and terminal cost callbacks");

    MultipleShootingProblem sampled;
    sampled.system.state_dimension = problem->system.state_dimension;
    sampled.system.input_dimension = problem->system.input_dimension;
    sampled.system.parameter_dimension = problem->system.parameter_dimension;
    sampled.system.output_dimension = problem->system.output_dimension;
    sampled.system.output = problem->system.output;
    sampled.system.sample_time = problem->sample_time;
    const auto substeps = options.integration_substeps;
    const auto stepper = options.stepper;
    sampled.system.transition.value = [problem, substeps, stepper](double time, const Vector& state,
                                                          const Vector& input, const Vector& parameters) {
        return integrate_interval(problem->system, {time, state, input, parameters},
                                  problem->sample_time, substeps, false, stepper).state;
    };
    sampled.interval_evaluation = [problem, substeps, stepper](double time, const Vector& state,
                                                               const Vector& input, const Vector& parameters) {
        auto flow = integrate_interval(problem->system, {time, state, input, parameters},
                                       problem->sample_time, substeps, true, stepper,
                                       problem->running_cost);
        auto cost = cost_from(flow, problem->system);
        return ShootingIntervalEvaluation{transition_from(flow, problem->system), std::move(cost)};
    };
    sampled.horizon = problem->horizon;
    sampled.initial_time = problem->initial_time;
    sampled.initial_state = problem->initial_state;
    sampled.parameters = problem->parameters;
    sampled.terminal_cost = problem->terminal_cost;
    sampled.path_constraint = problem->path_constraint;
    sampled.lower_input = problem->lower_input;
    sampled.upper_input = problem->upper_input;
    sampled.lower_state = problem->lower_state;
    sampled.upper_state = problem->upper_state;
    sampled.terminal_constraint = problem->terminal_constraint;
    sampled.input_rate = problem->input_rate;
    return sampled;
}

ContinuousShootingResult failed_rollout(const char* message) {
    ContinuousShootingResult failed;
    failed.plan.optimization.status = NumericalStatus::numerical_failure;
    failed.plan.optimization.message = message;
    return failed;
}

ContinuousShootingResult report_plan(MultipleShootingResult plan, const ContinuousShootingProblem& problem,
                                     double initial_time, const ContinuousShootingOptions& integration,
                                     double tolerance) {
    ContinuousShootingResult result{std::move(plan), false, {}};
    result.sampled_feasible = result.plan.states.cols() == problem.horizon + 1 &&
                              result.plan.states.allFinite() && result.plan.controls.allFinite() &&
                              result.plan.optimization.status != NumericalStatus::numerical_failure &&
                              result.plan.optimization.feasibility_residual <= tolerance;
    const auto& path = problem.path_constraint;
    const auto probes = integration.verification_substeps;
    if (!result.sampled_feasible || probes < 2 || !path.evaluate ||
        (!path.lower.array().isFinite().any() && !path.upper.array().isFinite().any())) {
        return result;
    }

    IntersampleReport& report = result.intersample;
    try {
        for (Eigen::Index k = 0; k < problem.horizon; ++k) {
            const Vector input = result.plan.controls.col(k);
            const double time = initial_time + k * problem.sample_time;
            integrate_interval(problem.system, {time, result.plan.states.col(k), input, problem.parameters},
                               problem.sample_time, probes, false, integration.stepper, {},
                               [&](double probe_time, const Vector& state) {
                const Vector value = path.evaluate(probe_time, state, input).value;
                require((path.lower.size() == 0 || path.lower.size() == value.size()) &&
                            (path.upper.size() == 0 || path.upper.size() == value.size()) &&
                            (result.plan.path_slack.size() == 0 ||
                             result.plan.path_slack.rows() == value.size()),
                        "Intersample path dimension differs from the supplied bounds");
                ++report.evaluations;
                if (!value.allFinite()) {
                    throw NonfiniteEvaluation("Nonfinite path value during intersample verification");
                }
                for (Eigen::Index i = 0; i < value.size(); ++i) {
                    double violation = 0.0;
                    if (path.lower.size() != 0 && std::isfinite(path.lower(i))) {
                        violation = std::max(violation, path.lower(i) - value(i));
                    }
                    if (path.upper.size() != 0 && std::isfinite(path.upper(i))) {
                        violation = std::max(violation, value(i) - path.upper(i));
                    }
                    const double slack = result.plan.path_slack.size() == 0 ? 0.0 : result.plan.path_slack(i, k);
                    report.maximum_violation = std::max(report.maximum_violation, violation);
                    report.maximum_relaxed_violation = std::max(report.maximum_relaxed_violation,
                                                                violation - std::max(0.0, slack));
                }
            });
        }
        report.status = report.maximum_relaxed_violation > tolerance ? IntersampleStatus::violation
                                                                      : IntersampleStatus::no_observed_violation;
    } catch (const NonfiniteEvaluation&) {
        report.status = IntersampleStatus::numerical_failure;
    } catch (const std::domain_error&) {
        report.status = IntersampleStatus::numerical_failure;
    }
    return result;
}

} // namespace

ContinuousIntervalEvaluation integrate_held_interval(
    const TimedContinuousSystem& system, const TimedOperatingPoint& initial, double duration,
    Eigen::Index substeps, const ContinuousRunningCost& running_cost,
    const HeldInputIntegrationOptions& options) {
    system.validate();
    validate_stepper(options);
    auto flow = integrate_interval(system, initial, duration, substeps, true, options, running_cost);
    auto cost = cost_from(flow, system);
    return {transition_from(flow, system), std::move(cost)};
}

bool ContinuousShootingResult::complete() const noexcept {
    return plan.complete() && sampled_feasible &&
           (intersample.status == IntersampleStatus::not_checked ||
            intersample.status == IntersampleStatus::no_observed_violation);
}

std::optional<Vector> ContinuousShootingResult::first_input() const {
    return complete() ? plan.first_input() : std::nullopt;
}

ContinuousShootingResult solve_multiple_shooting(const ContinuousShootingProblem& problem,
                                                const MultipleShootingGuess& guess,
                                                const NonlinearProgramOptions& solver,
                                                const ContinuousShootingOptions& integration) {
    auto sampled = transcribe(std::make_shared<const ContinuousShootingProblem>(problem), integration);
    try {
        auto plan = solve_multiple_shooting(sampled, guess, solver);
        return report_plan(std::move(plan), problem, problem.initial_time,
                           integration, solver.feasibility_tolerance);
    } catch (const NonfiniteEvaluation& error) {
        return failed_rollout(error.what());
    } catch (const std::domain_error& error) {
        return failed_rollout(error.what());
    }
}

ContinuousNonlinearMpc::ContinuousNonlinearMpc(ContinuousShootingProblem problem,
                                               NonlinearProgramOptions solver,
                                               ContinuousShootingOptions integration)
    : problem_(std::make_shared<const ContinuousShootingProblem>(std::move(problem))),
      integration_(integration), feasibility_tolerance_(solver.feasibility_tolerance),
      controller_(transcribe(problem_, integration), std::move(solver)) {}

ContinuousShootingResult ContinuousNonlinearMpc::solve(double initial_time, const Vector& initial_state) {
    return solve_impl(initial_time, initial_state, nullptr);
}

ContinuousShootingResult ContinuousNonlinearMpc::solve(double initial_time, const Vector& initial_state,
                                                      const Vector& previous_input) {
    return solve_impl(initial_time, initial_state, &previous_input);
}

ContinuousShootingResult ContinuousNonlinearMpc::solve_impl(double initial_time, const Vector& initial_state,
                                                           const Vector* previous_input) {
    try {
        auto plan = controller_.plan_impl(initial_time, initial_state, previous_input, false);
        auto result = report_plan(std::move(plan), *problem_, initial_time,
                                  integration_, feasibility_tolerance_);
        if (result.complete()) {
            controller_.commit_plan(result.plan, initial_time);
        }
        return result;
    } catch (const NonfiniteEvaluation& error) {
        return failed_rollout(error.what());
    } catch (const std::domain_error& error) {
        return failed_rollout(error.what());
    }
}

ContinuousMpcIterationResult ContinuousNonlinearMpc::solve_iteration(
    double initial_time, const Vector& initial_state, MpcIterationAcceptance acceptance) {
    return iteration_impl(initial_time, initial_state, nullptr, acceptance);
}

ContinuousMpcIterationResult ContinuousNonlinearMpc::solve_iteration(
    double initial_time, const Vector& initial_state, const Vector& previous_input,
    MpcIterationAcceptance acceptance) {
    return iteration_impl(initial_time, initial_state, &previous_input, acceptance);
}

ContinuousMpcIterationResult ContinuousNonlinearMpc::iteration_impl(
    double initial_time, const Vector& initial_state, const Vector* previous_input,
    MpcIterationAcceptance acceptance) {
    try {
        auto iterate = controller_.iteration_impl(initial_time, initial_state, previous_input, acceptance, false);
        auto result = report_plan(std::move(iterate.plan), *problem_, initial_time,
                                  integration_, feasibility_tolerance_);
        const auto status = result.intersample.status;
        if (iterate.command && result.sampled_feasible &&
            (status == IntersampleStatus::not_checked || status == IntersampleStatus::no_observed_violation)) {
            controller_.commit_plan(result.plan, initial_time);
            return {std::move(result), std::move(iterate.command)};
        }
        return {std::move(result), std::nullopt};
    } catch (const NonfiniteEvaluation& error) {
        return {failed_rollout(error.what()), std::nullopt};
    } catch (const std::domain_error& error) {
        return {failed_rollout(error.what()), std::nullopt};
    }
}

void ContinuousNonlinearMpc::reset() {
    controller_.reset();
}

} // namespace control_library

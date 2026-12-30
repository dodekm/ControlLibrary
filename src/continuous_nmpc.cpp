#include <control_library/continuous_nmpc.hpp>

#include "quadratic_cost_accumulator.hpp"
#include "differentiable_models_internal.hpp"
#include "shooting_time_grid.hpp"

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

// A separate product may overflow despite a finite complete stage update.
// This cold repair is called only after the existing intermediate-stage
// finiteness check fails. All operands were previously validated as finite.
// Leave ordinary components and already evaluated callback values unchanged.
template <typename Block>
void recover_shifted_block(Block& shifted_value, const Block& base,
                           const Block& slope, double step) {
    for (Eigen::Index i = 0; i < shifted_value.size(); ++i) {
        if (!std::isfinite(shifted_value.data()[i])) {
            shifted_value.data()[i] = std::fma(step, slope.data()[i], base.data()[i]);
        }
    }
}

void recover_shifted(FlowState& shifted_value, const FlowState& base,
                     const FlowState& slope, double step) {
    recover_shifted_block(shifted_value.state, base.state, slope.state, step);
    recover_shifted_block(shifted_value.derivative, base.derivative, slope.derivative, step);
    recover_shifted_block(shifted_value.cost_derivative, base.cost_derivative, slope.cost_derivative, step);
    if (!std::isfinite(shifted_value.cost))
        shifted_value.cost = std::fma(step, slope.cost, base.cost);
}

// Only replay a failed endpoint component. All four slopes and the base
// passed finite checks. The usual binary64 weighted stage sum or increment
// can overflow even though the full update using the represented coefficient
// step/6 is finite. A signed exact binary sum also retains cancellation with
// the previous value. This does not change ordinary finite endpoints.
double recovered_rk4_component(double base, double sixth, double k1, double k2,
                               double k3, double k4) {
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    const auto weight = Sum::split(sixth);
    if (base != 0.) sum.add(Sum::split(base), Sum::split(1.), 1., false);
    if (k1 != 0.) sum.add(weight, Sum::split(k1), 1., false);
    if (k2 != 0.) sum.add(weight, Sum::split(k2), 2., false);
    if (k3 != 0.) sum.add(weight, Sum::split(k3), 2., false);
    if (k4 != 0.) sum.add(weight, Sum::split(k4), 1., false);
    return sum.finish();
}

template <typename Block>
void recover_rk4_block(Block& endpoint, const Block& base, double sixth,
                       const Block& k1, const Block& k2, const Block& k3, const Block& k4) {
    for (Eigen::Index i = 0; i < endpoint.size(); ++i) {
        if (!std::isfinite(endpoint.data()[i])) {
            endpoint.data()[i] = recovered_rk4_component(base.data()[i], sixth, k1.data()[i],
                                                         k2.data()[i], k3.data()[i], k4.data()[i]);
        }
    }
}

void recover_rk4_endpoint(FlowState& endpoint, const FlowState& base, double sixth,
                          const FlowState& k1, const FlowState& k2,
                          const FlowState& k3, const FlowState& k4) {
    recover_rk4_block(endpoint.state, base.state, sixth, k1.state, k2.state, k3.state, k4.state);
    recover_rk4_block(endpoint.derivative, base.derivative, sixth, k1.derivative,
                      k2.derivative, k3.derivative, k4.derivative);
    recover_rk4_block(endpoint.cost_derivative, base.cost_derivative, sixth, k1.cost_derivative,
                      k2.cost_derivative, k3.cost_derivative, k4.cost_derivative);
    if (!std::isfinite(endpoint.cost)) {
        endpoint.cost = recovered_rk4_component(base.cost, sixth, k1.cost, k2.cost, k3.cost, k4.cost);
    }
}

// With a subnormal or zero rounded step/6, computing that coefficient
// first can lose most or all of a representable endpoint increment. Form
// 6*base + step*(k1 + 2*k2 + 2*k3 + k4) as an exact binary sum, then round
// the quotient once. Do not alter the already evaluated stages or clocks.
double tiny_rk4_component(double base, double step, double k1, double k2,
                          double k3, double k4) {
    if (k1 == 0. && k2 == 0. && k3 == 0. && k4 == 0.) return base;
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    const auto weight = Sum::split(step);
    if (base != 0.) sum.add(Sum::split(base), Sum::split(1.), 6., false);
    if (k1 != 0.) sum.add(weight, Sum::split(k1), 1., false);
    if (k2 != 0.) sum.add(weight, Sum::split(k2), 2., false);
    if (k3 != 0.) sum.add(weight, Sum::split(k3), 2., false);
    if (k4 != 0.) sum.add(weight, Sum::split(k4), 1., false);
    return sum.finish_divided_by_six();
}

template <typename Block>
void tiny_rk4_block(Block& endpoint, const Block& base, double step,
                    const Block& k1, const Block& k2, const Block& k3, const Block& k4) {
    endpoint.resizeLike(base);
    for (Eigen::Index i = 0; i < base.size(); ++i) {
        endpoint.data()[i] = tiny_rk4_component(base.data()[i], step, k1.data()[i],
                                                 k2.data()[i], k3.data()[i], k4.data()[i]);
    }
}

void tiny_rk4_endpoint(FlowState& endpoint, const FlowState& base, double step,
                       const FlowState& k1, const FlowState& k2,
                       const FlowState& k3, const FlowState& k4) {
    tiny_rk4_block(endpoint.state, base.state, step, k1.state, k2.state, k3.state, k4.state);
    tiny_rk4_block(endpoint.derivative, base.derivative, step, k1.derivative,
                   k2.derivative, k3.derivative, k4.derivative);
    tiny_rk4_block(endpoint.cost_derivative, base.cost_derivative, step, k1.cost_derivative,
                   k2.cost_derivative, k3.cost_derivative, k4.cost_derivative);
    endpoint.cost = tiny_rk4_component(base.cost, step, k1.cost, k2.cost, k3.cost, k4.cost);
}

using IntervalProbe = std::function<void(double, const Vector&)>;

enum class ParameterSensitivity { full, fixed_numeric };

// The private shooting problem conditions on valid immutable model data.
// Malformed parameters retain the normal sampled validation route, and
// supplied analytic/joint derivatives retain their full existing contract.
ParameterSensitivity shooting_parameter_sensitivity(const ContinuousShootingProblem& problem) {
    const auto& model = problem.system;
    return model.parameter_dimension > 0 && !model.dynamics.jacobian && !model.dynamics.joint &&
                   problem.parameters.size() == model.parameter_dimension && problem.parameters.allFinite()
               ? ParameterSensitivity::fixed_numeric : ParameterSensitivity::full;
}

ModelEvaluation interval_model_derivative(const TimedContinuousSystem& system,
                                          const TimedOperatingPoint& point,
                                          ParameterSensitivity sensitivity) {
    if (sensitivity == ParameterSensitivity::fixed_numeric)
        return detail::evaluate_numeric_model_state_input_jacobian(system.dynamics, point);
    return evaluate_model_jacobian(system.dynamics, point);
}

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
                              const ContinuousRunningCost& running_cost,
                              ParameterSensitivity parameter_sensitivity) {
    const auto n = system.state_dimension;
    point.time = time;
    point.state = start.state;
    // Numerical Newton needs only the state derivative at nonconverged
    // iterates. Differentiated intervals require input/parameter derivatives
    // only at the converged implicit endpoint. Keep supplied analytic/joint
    // evaluations on their original full-validation path.
    const bool numerical = !system.dynamics.jacobian && !system.dynamics.joint;
    Vector accepted_value;
    for (Eigen::Index iteration = 0;; ++iteration) {
        ModelEvaluation evaluation;
        if (numerical) {
            evaluation.value = iteration == 0
                ? system.dynamics.value(time, point.state, point.input, point.parameters)
                : std::move(accepted_value);
            if (!evaluation.value.allFinite())
                throw NonfiniteEvaluation("Nonfinite function value at the differentiation point");
        } else {
            evaluation = interval_model_derivative(system, point, parameter_sensitivity);
        }
        require(evaluation.value.size() == n, "Incorrect continuous dynamics output dimension");
        const Vector increment = step * evaluation.value;
        const Vector residual = point.state - start.state - increment;
        if (!residual.allFinite()) {
            throw NonfiniteEvaluation("Nonfinite backward Euler residual");
        }
        // Normalize each equation separately: an unrelated large state must not
        // hide error in another equation. Freeze the scales during line search.
        const Vector scale = point.state.cwiseAbs().cwiseMax(start.state.cwiseAbs())
                                 .cwiseMax(increment.cwiseAbs()).cwiseMax(1.0);
        const double norm = residual.cwiseAbs().cwiseQuotient(scale).maxCoeff();
        const bool converged = norm <= options.newton_tolerance;
        if (!converged && iteration == options.maximum_newton_iterations) {
            throw NonfiniteEvaluation("Backward Euler exhausted its Newton budget");
        }

        Eigen::FullPivLU<Matrix> factor;
        if (!converged || differentiate) {
            if (numerical) {
                if (converged) {
                    evaluation.jacobian = detail::evaluate_numeric_model_jacobian_at_known_value(
                        system.dynamics, point, evaluation.value,
                        parameter_sensitivity == ParameterSensitivity::full);
                } else {
                    evaluation.jacobian.state = detail::evaluate_numeric_model_state_jacobian_at_known_value(
                        system.dynamics, point, evaluation.value);
                }
            }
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
                if (parameter_sensitivity == ParameterSensitivity::full)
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
                Vector value = system.dynamics.value(time, point.state, point.input, point.parameters);
                require(value.size() == n, "Incorrect continuous dynamics output dimension");
                const Vector trial = point.state - start.state - step * value;
                if (trial.allFinite() &&
                    trial.cwiseAbs().cwiseQuotient(scale).maxCoeff() < norm) {
                    if (numerical)
                        accepted_value = std::move(value);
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
                             const IntervalProbe& probe = {},
                             ParameterSensitivity parameter_sensitivity = ParameterSensitivity::full) {
    const auto n = system.state_dimension;
    const auto m = system.input_dimension;
    const auto p = system.parameter_dimension;
    const auto parameter_columns = parameter_sensitivity == ParameterSensitivity::full ? p : 0;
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
        flow.derivative = Matrix::Zero(n, n + m + parameter_columns);
        flow.derivative.leftCols(n).setIdentity();
        flow.cost_derivative = Vector::Zero(n + m);
    }
    TimedOperatingPoint point = initial;
    const auto rhs_at_finite_stage = [&](double time, const FlowState& stage) {
        point.time = time;
        point.state = stage.state;
        FlowState slope;
        if (differentiate) {
            auto evaluation = interval_model_derivative(system, point, parameter_sensitivity);
            slope.state = std::move(evaluation.value);
            require(slope.state.size() == n, "Incorrect continuous dynamics output dimension");
            slope.derivative.noalias() = evaluation.jacobian.state * stage.derivative;
            slope.derivative.middleCols(n, m) += evaluation.jacobian.input;
            if (parameter_sensitivity == ParameterSensitivity::full)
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
    const auto rhs = [&](double time, const FlowState& stage,
                         const FlowState* shifted_by = nullptr, double step = 0.) {
        if (stage.finite())
            return rhs_at_finite_stage(time, stage);
        // Only a shifted RK4 stage has a validated base and slope to replay.
        // Reject a genuinely unrepresentable stage before calling the model.
        if (shifted_by) {
            FlowState recovered = stage;
            recover_shifted(recovered, flow, *shifted_by, step);
            if (recovered.finite())
                return rhs_at_finite_stage(time, recovered);
        }
        throw NonfiniteEvaluation("Nonfinite internal stage of the held interval");
    };

    // Keep an endpoint workspace across iterations so a rare nonfinite
    // RK4 component can be replayed against the unchanged base, without a
    // second set of callback evaluations or repeated endpoint allocations.
    FlowState endpoint;
    double time = initial.time;
    for (Eigen::Index k = 0; k < substeps; ++k) {
        const double fraction = static_cast<double>(k + 1) / static_cast<double>(substeps);
        const double next = initial.time + fraction * duration;
        const double step = next - time;
        require(std::isfinite(step) && step > 0.0, "Held-input integration grid cannot advance");
        if (options.method == HeldInputIntegrator::backward_euler) {
            flow = backward_euler_step(system, flow, point, next, step, options, differentiate,
                                       running_cost, parameter_sensitivity);
            if (!flow.finite()) {
                throw NonfiniteEvaluation("Nonfinite integrated state, cost, or sensitivities");
            }
        } else {
            const double half = 0.5 * step;
            const auto k1 = rhs(time, flow);
            const auto k2 = rhs(time + half, shifted(flow, k1, half), &k1, half);
            const auto k3 = rhs(time + half, shifted(flow, k2, half), &k2, half);
            const auto k4 = rhs(next, shifted(flow, k3, step), &k3, step);
            const double sixth = step / 6.0;
            if (std::isnormal(sixth)) {
                endpoint.state = flow.state + sixth * (k1.state + 2.0 * k2.state + 2.0 * k3.state + k4.state);
                endpoint.derivative = flow.derivative + sixth * (k1.derivative + 2.0 * k2.derivative +
                                                                   2.0 * k3.derivative + k4.derivative);
                endpoint.cost = flow.cost + sixth * (k1.cost + 2.0 * k2.cost + 2.0 * k3.cost + k4.cost);
                endpoint.cost_derivative = flow.cost_derivative + sixth * (k1.cost_derivative + 2.0 * k2.cost_derivative +
                                                                            2.0 * k3.cost_derivative + k4.cost_derivative);
                if (!endpoint.finite()) {
                    recover_rk4_endpoint(endpoint, flow, sixth, k1, k2, k3, k4);
                    if (!endpoint.finite()) {
                        throw NonfiniteEvaluation("Nonfinite integrated state, cost, or sensitivities");
                    }
                }
            } else {
                tiny_rk4_endpoint(endpoint, flow, step, k1, k2, k3, k4);
                if (!endpoint.finite()) {
                    throw NonfiniteEvaluation("Nonfinite integrated state, cost, or sensitivities");
                }
            }
            std::swap(flow, endpoint);
        }
        time = next;
        if (probe && k + 1 < substeps) {
            probe(time, flow.state);
        }
    }
    return flow;
}

ModelEvaluation transition_from(FlowState& flow, const TimedContinuousSystem& model,
                                ParameterSensitivity parameter_sensitivity = ParameterSensitivity::full) {
    const auto n = model.state_dimension;
    const auto m = model.input_dimension;
    const auto p = parameter_sensitivity == ParameterSensitivity::full ? model.parameter_dimension : 0;
    return {std::move(flow.state), {flow.derivative.leftCols(n), flow.derivative.middleCols(n, m),
                                   flow.derivative.rightCols(p)}};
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

    const auto parameter_sensitivity = shooting_parameter_sensitivity(*problem);
    const bool fixed_numeric = parameter_sensitivity == ParameterSensitivity::fixed_numeric;
    MultipleShootingProblem sampled;
    sampled.system.state_dimension = problem->system.state_dimension;
    sampled.system.input_dimension = problem->system.input_dimension;
    // For the conditioned value-only private map, there are no parameter
    // coordinates: the real parameters are captured as immutable model data.
    // Do not generate placeholder derivatives in the old parameter columns.
    sampled.system.parameter_dimension = fixed_numeric ? 0 : problem->system.parameter_dimension;
    sampled.system.output_dimension = problem->system.output_dimension;
    sampled.system.output = problem->system.output;
    if (fixed_numeric && problem->system.output.value) {
        // Output is not used by the shooting transcription, but keep the
        // private map's input signature consistent with its zero p dimension.
        sampled.system.output = {};
        sampled.system.output.value = [problem](double time, const Vector& state,
                                                  const Vector& input, const Vector&) {
            return problem->system.output.value(time, state, input, problem->parameters);
        };
    }
    sampled.system.sample_time = problem->sample_time;
    const auto substeps = options.integration_substeps;
    const auto stepper = options.stepper;
    sampled.system.transition.value = [problem, substeps, stepper, fixed_numeric, parameter_sensitivity](
            double time, const Vector& state, const Vector& input, const Vector& parameters) {
        const Vector& prescribed = fixed_numeric ? problem->parameters : parameters;
        return integrate_interval(problem->system, {time, state, input, prescribed},
                                  problem->sample_time, substeps, false, stepper, {}, {}, parameter_sensitivity).state;
    };
    sampled.interval_evaluation = [problem, substeps, stepper, fixed_numeric, parameter_sensitivity](
            double time, const Vector& state, const Vector& input, const Vector& parameters) {
        const Vector& prescribed = fixed_numeric ? problem->parameters : parameters;
        auto flow = integrate_interval(problem->system, {time, state, input, prescribed},
                                       problem->sample_time, substeps, true, stepper,
                                       problem->running_cost, {}, parameter_sensitivity);
        auto cost = cost_from(flow, problem->system);
        return ShootingIntervalEvaluation{transition_from(flow, problem->system, parameter_sensitivity), std::move(cost)};
    };
    sampled.horizon = problem->horizon;
    sampled.initial_time = problem->initial_time;
    sampled.initial_state = problem->initial_state;
    sampled.parameters = fixed_numeric ? Vector{} : problem->parameters;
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
    const auto parameter_sensitivity = shooting_parameter_sensitivity(problem);
    try {
        std::vector<double> time_grid;
        detail::fill_shooting_time_grid(time_grid, initial_time, problem.sample_time, problem.horizon);
        for (Eigen::Index k = 0; k < problem.horizon; ++k) {
            const Vector input = result.plan.controls.col(k);
            const double time = time_grid[k];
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
            }, parameter_sensitivity);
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

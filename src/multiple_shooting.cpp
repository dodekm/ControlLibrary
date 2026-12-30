#include <control_library/multiple_shooting.hpp>

#include "nonlinear_program_internal.hpp"
#include "differentiable_models_internal.hpp"
#include "shooting_time_grid.hpp"

#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
#include "nonlinear_program_profile.hpp"
#include <chrono>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

Vector bound_vector(const Vector& value, Eigen::Index size, double missing) {
    require(value.size() == 0 || value.size() == size, "Wrong shooting bound vector size");
    return value.size() ? value : Vector::Constant(size, missing);
}

Matrix bound_matrix(const Matrix& value, Eigen::Index rows, Eigen::Index cols, double missing) {
    require(value.size() == 0 || (value.rows() == rows && value.cols() == cols),
            "Shooting state bounds must include all nodes");
    return value.size() ? value : Matrix::Constant(rows, cols, missing);
}

struct Layout {
    Eigen::Index states, inputs, intervals;

    Eigen::Index input(Eigen::Index k) const {
        return intervals * states + k * inputs;
    }
    Eigen::Index state(Eigen::Index k) const {
        return (k - 1) * states;
    }
    Eigen::Index size() const {
        return input(intervals);
    }
};

} // namespace

std::optional<Vector> MultipleShootingResult::first_input() const {
    if (complete() && controls.cols() > 0) {
        return Vector(controls.col(0));
    }
    return std::nullopt;
}

namespace {

MultipleShootingResult solve_multiple_shooting_impl(const MultipleShootingProblem& problem,
                                                    const MultipleShootingGuess& guess,
                                                    const NonlinearProgramOptions& options,
                                                    const detail::NonlinearActiveHint* first_hint,
                                                    detail::ShootingWorkspace& workspace) {
    problem.system.validate();
    const auto& model = problem.system;
    const auto n = model.state_dimension;
    const auto m = model.input_dimension;
    const auto horizon = problem.horizon;
    require(n > 0 && m > 0 && horizon > 0 && (problem.stage_cost || problem.interval_evaluation) && problem.terminal_cost,
            "Multiple shooting requires state, input, positive horizon, and cost callbacks");
    require(problem.initial_state.size() == n && problem.initial_state.allFinite() &&
                problem.parameters.size() == model.parameter_dimension &&
                problem.parameters.allFinite(),
            "Invalid multiple-shooting initial state or parameters");
    require(n <= std::numeric_limits<Eigen::Index>::max() - m &&
                horizon < std::numeric_limits<Eigen::Index>::max() / (n + m),
            "Multiple-shooting problem dimensions are too large");
    const Layout layout{n, m, horizon};
    auto& time = workspace.time;
    detail::fill_shooting_time_grid(time, problem.initial_time, model.sample_time, horizon);
    const auto lower_state = bound_matrix(problem.lower_state, n, horizon + 1, -infinity);
    const auto upper_state = bound_matrix(problem.upper_state, n, horizon + 1, infinity);
    const auto lower_input = bound_vector(problem.lower_input, m, -infinity);
    const auto upper_input = bound_vector(problem.upper_input, m, infinity);
    require((lower_state.array() <= upper_state.array()).all() &&
                (lower_state.array() < infinity).all() && (upper_state.array() > -infinity).all() &&
                (lower_input.array() <= upper_input.array()).all() &&
                (lower_input.array() < infinity).all() && (upper_input.array() > -infinity).all(),
            "Invalid multiple-shooting bounds");
    if ((problem.initial_state.array() < lower_state.col(0).array()).any() ||
        (problem.initial_state.array() > upper_state.col(0).array()).any()) {
        MultipleShootingResult result;
        result.optimization.status = NumericalStatus::infeasible;
        result.optimization.message = "The fixed initial state violates its node bounds";
        return result;
    }
    require(guess.controls.size() == 0 ||
                (guess.controls.rows() == m && guess.controls.cols() == horizon &&
                 guess.controls.allFinite()),
            "Invalid multiple-shooting control guess");
    require(guess.states.size() == 0 ||
                (guess.states.rows() == n && guess.states.cols() == horizon + 1 &&
                 guess.states.allFinite()),
            "Invalid multiple-shooting state guess");
    auto& start = workspace.initial_decision;
    start.resize(layout.size());
    Vector state = problem.initial_state;
    Vector input(m);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        if (guess.controls.size())
            input = guess.controls.col(k);
        else
            input.setZero();
        input = input.cwiseMax(lower_input).cwiseMin(upper_input);
        start.segment(layout.input(k), m) = input;
        if (guess.states.size())
            state = guess.states.col(k + 1);
        else
            state = model.transition.value(time[k], state, input, problem.parameters);
        if (state.size() != n || !state.allFinite()) {
            throw std::invalid_argument(
                "Shooting initialization requires a finite state rollout or guess");
        }
        state = state.cwiseMax(lower_state.col(k + 1)).cwiseMin(upper_state.col(k + 1));
        start.segment(layout.state(k + 1), n) = state;
    }

    const auto& path = problem.path_constraint;
    Eigen::Index path_rows = 0;
    if (path.evaluate) {
        path_rows = path.evaluate(time[0], problem.initial_state, start.segment(layout.input(0), m))
                        .value.size();
    }
    require(path_rows <= std::numeric_limits<Eigen::Index>::max() / horizon - n,
            "Too many multiple-shooting path constraints");
    const auto path_lower = bound_vector(path.lower, path_rows, -infinity);
    const auto path_upper = bound_vector(path.upper, path_rows, infinity);
    const auto& terminal_constraint = problem.terminal_constraint;
    Eigen::Index terminal_rows = 0;
    if (terminal_constraint.evaluate)
        terminal_rows = terminal_constraint.evaluate(time.back(), start.segment(layout.state(horizon), n)).value.size();
    const auto terminal_lower = bound_vector(terminal_constraint.lower, terminal_rows, -infinity);
    const auto terminal_upper = bound_vector(terminal_constraint.upper, terminal_rows, infinity);
    require((path_lower.array() <= path_upper.array()).all() &&
                (path_lower.array() < infinity).all() && (path_upper.array() > -infinity).all() &&
                (terminal_lower.array() <= terminal_upper.array()).all() &&
                (terminal_lower.array() < infinity).all() && (terminal_upper.array() > -infinity).all(),
            "Invalid shooting path or terminal bounds");
    const auto& rate = problem.input_rate;
    require(rate.previous_input.size() == 0 ||
                (rate.previous_input.size() == m && rate.previous_input.allFinite()),
            "Invalid previous input for shooting move bounds");
    const bool rate_enabled = rate.lower.size() != 0 || rate.upper.size() != 0;
    const auto rate_lower = bound_vector(rate.lower, rate_enabled ? m : 0, -infinity);
    const auto rate_upper = bound_vector(rate.upper, rate_enabled ? m : 0, infinity);
    require((rate_lower.array() <= rate_upper.array()).all() &&
                (rate_lower.array() < infinity).all() && (rate_upper.array() > -infinity).all(),
            "Invalid shooting input-move bounds");
    const Eigen::Index rate_stages = rate_enabled ? horizon - (rate.previous_input.size() ? 0 : 1) : 0;
    const Eigen::Index base_rows = horizon * (n + path_rows);
    require(terminal_rows <= std::numeric_limits<Eigen::Index>::max() - base_rows &&
                rate_stages <= (std::numeric_limits<Eigen::Index>::max() - base_rows - terminal_rows) / m,
            "Too many terminal or input-move constraints");
    const Eigen::Index ordinary_rows = base_rows + terminal_rows + rate_stages * m;
    const auto path_linear = bound_vector(path.slack.linear, path_rows, 0.0);
    const auto path_quadratic = bound_vector(path.slack.quadratic, path_rows, 0.0);
    const auto terminal_linear = bound_vector(terminal_constraint.slack.linear, terminal_rows, 0.0);
    const auto terminal_quadratic = bound_vector(terminal_constraint.slack.quadratic, terminal_rows, 0.0);
    require(path_linear.allFinite() && path_quadratic.allFinite() && terminal_linear.allFinite() &&
                terminal_quadratic.allFinite() && (path_linear.array() >= 0).all() &&
                (path_quadratic.array() >= 0).all() && (terminal_linear.array() >= 0).all() &&
                (terminal_quadratic.array() >= 0).all(), "Invalid shooting slack penalty");
    Eigen::Matrix<Eigen::Index, Eigen::Dynamic, Eigen::Dynamic> path_slack(path_rows, horizon);
    Eigen::Matrix<Eigen::Index, Eigen::Dynamic, Eigen::Dynamic> path_split(path_rows, horizon);
    Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 1> terminal_slack(terminal_rows), terminal_split(terminal_rows);
    path_slack.setConstant(-1); path_split.setConstant(-1);
    terminal_slack.setConstant(-1); terminal_split.setConstant(-1);
    Eigen::Index slack_count = 0, split_count = 0;
    const auto add_soft_row = [&](double linear, double quadratic, double lower, double upper,
                                  Eigen::Index& slack, Eigen::Index& split) {
        if (linear == 0 && quadratic == 0) return;
        require(std::isfinite(lower) || std::isfinite(upper), "A soft row needs a finite bound");
        require(slack_count < std::numeric_limits<Eigen::Index>::max() - layout.size(),
                "Too many shooting slacks");
        slack = layout.size() + slack_count++;
        if (std::isfinite(lower) && std::isfinite(upper)) {
            require(split_count < std::numeric_limits<Eigen::Index>::max() - ordinary_rows,
                    "Too many softened shooting rows");
            split = ordinary_rows + split_count++;
        }
    };
    for (Eigen::Index k = 0; k < horizon; ++k)
        for (Eigen::Index i = 0; i < path_rows; ++i)
            add_soft_row(path_linear(i), path_quadratic(i), path_lower(i), path_upper(i),
                         path_slack(i,k), path_split(i,k));
    for (Eigen::Index i = 0; i < terminal_rows; ++i)
        add_soft_row(terminal_linear(i), terminal_quadratic(i), terminal_lower(i), terminal_upper(i),
                     terminal_slack(i), terminal_split(i));
    const Eigen::Index constraint_rows = ordinary_rows + split_count;
    const Eigen::Index variables = layout.size() + slack_count;
    const bool extra_rows = terminal_rows != 0 || rate_stages != 0 || slack_count != 0;
    start.conservativeResize(variables);
    start.tail(slack_count).setZero();
    NonlinearProgram nlp;
    nlp.lower_variables.resize(variables);
    nlp.upper_variables.resize(variables);
    nlp.lower_variables.tail(slack_count).setZero();
    nlp.upper_variables.tail(slack_count).setConstant(infinity);
    nlp.lower_constraints = Vector::Zero(constraint_rows);
    nlp.upper_constraints = nlp.lower_constraints;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        nlp.lower_variables.segment(layout.state(k + 1), n) = lower_state.col(k + 1);
        nlp.upper_variables.segment(layout.state(k + 1), n) = upper_state.col(k + 1);
        nlp.lower_variables.segment(layout.input(k), m) = lower_input;
        nlp.upper_variables.segment(layout.input(k), m) = upper_input;
        nlp.lower_constraints.segment(horizon * n + k * path_rows, path_rows) = path_lower;
        nlp.upper_constraints.segment(horizon * n + k * path_rows, path_rows) = path_upper;
    }
    nlp.lower_constraints.segment(base_rows, terminal_rows) = terminal_lower;
    nlp.upper_constraints.segment(base_rows, terminal_rows) = terminal_upper;
    for (Eigen::Index k = 0; k < rate_stages; ++k) {
        nlp.lower_constraints.segment(base_rows + terminal_rows + k * m, m) = rate_lower;
        nlp.upper_constraints.segment(base_rows + terminal_rows + k * m, m) = rate_upper;
    }
    for (Eigen::Index k = 0; k < horizon; ++k) {
        for (Eigen::Index i = 0; i < path_rows; ++i) {
            if (path_split(i,k) >= 0) {
                nlp.lower_constraints(horizon*n+k*path_rows+i) = -infinity;
                nlp.lower_constraints(path_split(i,k)) = path_lower(i);
                nlp.upper_constraints(path_split(i,k)) = infinity;
            }
        }
    }
    for (Eigen::Index i = 0; i < terminal_rows; ++i) {
        if (terminal_split(i) >= 0) {
            nlp.lower_constraints(base_rows+i) = -infinity;
            nlp.lower_constraints(terminal_split(i)) = terminal_lower(i);
            nlp.upper_constraints(terminal_split(i)) = infinity;
        }
    }

    auto& cached_decision = workspace.interval_decision;
    auto& cached_intervals = workspace.intervals;
    bool cache_valid = false;
    const auto& evaluate_intervals = [&](const Vector& decision) -> const std::vector<ShootingIntervalEvaluation>& {
        if (cache_valid && cached_decision.size() == decision.size() &&
            (cached_decision.array() == decision.array()).all())
            return cached_intervals;
        cache_valid = false;
        cached_intervals.resize(static_cast<std::size_t>(horizon));
        Vector x = problem.initial_state;
        for (Eigen::Index k = 0; k < horizon; ++k) {
            if (k > 0) x = decision.segment(layout.state(k), n);
            const Vector u = decision.segment(layout.input(k), m);
            auto result = problem.interval_evaluation(time[k], x, u, problem.parameters);
            require(result.transition.value.size() == n &&
                        result.transition.jacobian.state.rows() == n && result.transition.jacobian.state.cols() == n &&
                        result.transition.jacobian.input.rows() == n && result.transition.jacobian.input.cols() == m &&
                        result.transition.jacobian.parameters.rows() == n &&
                        result.transition.jacobian.parameters.cols() == model.parameter_dimension &&
                        result.cost.state_gradient.size() == n && result.cost.input_gradient.size() == m,
                    "Incorrect joint shooting interval dimensions");
            cached_intervals[static_cast<std::size_t>(k)] = std::move(result);
        }
        cached_decision = decision;
        cache_valid = true;
        return cached_intervals;
    };

    nlp.objective = [&](const Vector& decision) {
        const Vector terminal_state = decision.segment(layout.state(horizon), n);
        const auto terminal = problem.terminal_cost(time.back(), terminal_state);
        require(terminal.gradient.size() == n, "Incorrect shooting terminal gradient dimension");
        ObjectiveEvaluation value{terminal.value, Vector::Zero(variables)};
        value.gradient.segment(layout.state(horizon), n) = terminal.gradient;
        Vector x = problem.initial_state;
        Vector u(m);
        const auto* intervals = problem.interval_evaluation ? &evaluate_intervals(decision) : nullptr;
        for (Eigen::Index k = 0; k < horizon; ++k) {
            if (k > 0)
                x = decision.segment(layout.state(k), n);
            u = decision.segment(layout.input(k), m);
            StageObjectiveEvaluation separate_stage;
            if (!intervals) separate_stage = problem.stage_cost(time[k], x, u);
            const auto& stage = intervals ? (*intervals)[static_cast<std::size_t>(k)].cost
                                          : separate_stage;
            require(stage.state_gradient.size() == n && stage.input_gradient.size() == m,
                    "Incorrect shooting stage gradient dimensions");
            value.value += stage.value;
            value.gradient.segment(layout.input(k), m) = stage.input_gradient;
            if (k > 0) {
                value.gradient.segment(layout.state(k), n) = stage.state_gradient;
            }
        }
        for (Eigen::Index k = 0; k < horizon; ++k)
            for (Eigen::Index i = 0; i < path_rows; ++i)
                if (path_slack(i,k) >= 0) {
                    const double s = decision(path_slack(i,k));
                    value.value += path_linear(i)*s + .5*path_quadratic(i)*s*s;
                    value.gradient(path_slack(i,k)) = path_linear(i) + path_quadratic(i)*s;
                }
        for (Eigen::Index i = 0; i < terminal_rows; ++i)
            if (terminal_slack(i) >= 0) {
                const double s = decision(terminal_slack(i));
                value.value += terminal_linear(i)*s + .5*terminal_quadratic(i)*s*s;
                value.gradient(terminal_slack(i)) = terminal_linear(i) + terminal_quadratic(i)*s;
            }
        return value;
    };
    // Prescribed model parameters and the first state node are not decision
    // variables. Only numerical input partials are needed at that node; later
    // numerical defects need both state and input partials. Supplied analytic,
    // joint and custom interval evaluations retain their existing contracts.
    const bool numerical_transition = !model.transition.jacobian && !model.transition.joint;
    const bool numerical_held_parameters = model.parameter_dimension > 0 && numerical_transition;
    // Emit only stage-local Jacobian entries; the same callback serves the
    // ordinary dense path and the large hard-constraint sparse path.
    const auto emit_constraints = [&](const Vector& decision, Vector& values, const auto& put) {
        TimedOperatingPoint point{time[0], problem.initial_state, Vector::Zero(m), problem.parameters};
        const auto* intervals = problem.interval_evaluation ? &evaluate_intervals(decision) : nullptr;
        for (Eigen::Index k = 0; k < horizon; ++k) {
            point.time = time[k];
            if (k > 0) point.state = decision.segment(layout.state(k), n);
            point.input = decision.segment(layout.input(k), m);
            ModelEvaluation separate_transition;
            if (!intervals) {
                if (k == 0 && numerical_transition) {
                    separate_transition = detail::evaluate_numeric_model_input_jacobian(model.transition, point);
                } else {
                    separate_transition = numerical_held_parameters
                        ? detail::evaluate_numeric_model_state_input_jacobian(model.transition, point)
                        : evaluate_model_jacobian(model.transition, point);
                }
            }
            const auto& next = intervals ? (*intervals)[static_cast<std::size_t>(k)].transition
                                         : separate_transition;
            require(next.value.size() == n, "Incorrect shooting state transition dimension");
            values.segment(k*n,n) = decision.segment(layout.state(k+1),n) - next.value;
            for (Eigen::Index i = 0; i < n; ++i) {
                put(k*n+i, layout.state(k+1)+i, 1.0);
                for (Eigen::Index j = 0; j < m; ++j)
                    put(k*n+i, layout.input(k)+j, -next.jacobian.input(i,j));
                if (k > 0)
                    for (Eigen::Index j = 0; j < n; ++j)
                        put(k*n+i, layout.state(k)+j, -next.jacobian.state(i,j));
            }
            if (path.evaluate) {
                const auto constraint = path.evaluate(time[k], point.state, point.input);
                require(constraint.value.size() == path_rows && constraint.jacobian.rows() == path_rows &&
                            constraint.jacobian.cols() == n+m,
                        "Incorrect shooting path derivative dimensions");
                for (Eigen::Index i = 0; i < path_rows; ++i) {
                    const Eigen::Index row = horizon*n+k*path_rows+i;
                    const Eigen::Index split = path_split(i,k), slack = path_slack(i,k);
                    values(row) = constraint.value(i);
                    if (split >= 0) values(split) = constraint.value(i) + decision(slack);
                    for (Eigen::Index j = 0; j < m; ++j) {
                        put(row, layout.input(k)+j, constraint.jacobian(i,n+j));
                        if (split >= 0) put(split, layout.input(k)+j, constraint.jacobian(i,n+j));
                    }
                    if (k > 0) for (Eigen::Index j = 0; j < n; ++j) {
                        put(row, layout.state(k)+j, constraint.jacobian(i,j));
                        if (split >= 0) put(split, layout.state(k)+j, constraint.jacobian(i,j));
                    }
                    if (slack >= 0) {
                        if (split >= 0) put(split,slack,1.0);
                        const double sign = std::isfinite(path_upper(i)) ? -1.0 : 1.0;
                        values(row) += sign*decision(slack); put(row,slack,sign);
                    }
                }
            }
        }
        if (terminal_constraint.evaluate) {
            const auto constraint = terminal_constraint.evaluate(time.back(), decision.segment(layout.state(horizon),n));
            require(constraint.value.size() == terminal_rows && constraint.jacobian.rows() == terminal_rows &&
                        constraint.jacobian.cols() == n, "Incorrect shooting terminal constraint dimensions");
            for (Eigen::Index i = 0; i < terminal_rows; ++i) {
                const Eigen::Index row=base_rows+i, slack=terminal_slack(i), split=terminal_split(i);
                values(row)=constraint.value(i);
                if (split >= 0) values(split)=constraint.value(i)+decision(slack);
                for (Eigen::Index j=0; j<n; ++j) {
                    put(row,layout.state(horizon)+j,constraint.jacobian(i,j));
                    if (split >= 0) put(split,layout.state(horizon)+j,constraint.jacobian(i,j));
                }
                if (slack >= 0) {
                    if (split >= 0) put(split,slack,1.0);
                    const double sign=std::isfinite(terminal_upper(i))?-1.0:1.0;
                    values(row)+=sign*decision(slack); put(row,slack,sign);
                }
            }
        }
        for (Eigen::Index j=0; j<rate_stages; ++j) {
            const Eigen::Index k=j+(rate.previous_input.size()?0:1);
            const Eigen::Index row=base_rows+terminal_rows+j*m;
            values.segment(row,m)=decision.segment(layout.input(k),m);
            if (k==0) values.segment(row,m)-=rate.previous_input;
            else values.segment(row,m)-=decision.segment(layout.input(k-1),m);
            for (Eigen::Index i=0; i<m; ++i) {
                put(row+i,layout.input(k)+i,1.0);
                if (k>0) put(row+i,layout.input(k-1)+i,-1.0);
            }
        }
    };
    nlp.constraints = [&](const Vector& decision) {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        const auto callback_start = std::chrono::steady_clock::now();
        const auto storage_start = callback_start;
#endif
        ValueJacobian value{Vector(constraint_rows), Matrix::Zero(constraint_rows, variables)};
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        const auto storage_end = std::chrono::steady_clock::now();
        auto& profile = detail::mutable_nonlinear_program_profile();
        profile.multiple_shooting_constraint_buffer_init_ms +=
            std::chrono::duration<double, std::milli>(storage_end - storage_start).count();
#endif
        emit_constraints(decision,value.value,[&](Eigen::Index row,Eigen::Index col,double v) {
            value.jacobian(row,col) = v;
        });
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        profile.multiple_shooting_constraint_callback_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - callback_start).count();
        ++profile.multiple_shooting_constraint_callback_calls;
#endif
        return value;
    };
    detail::SparseConstraintCallback sparse_constraints = [&](const Vector& decision) {
        detail::SparseConstraintEvaluation value{Vector(constraint_rows),
            detail::SparseConstraintJacobian(constraint_rows, variables)};
        std::vector<Eigen::Triplet<double,Eigen::Index>> entries;
        emit_constraints(decision,value.value,[&](Eigen::Index row,Eigen::Index col,double v) {
            if (v != 0.0) entries.emplace_back(row,col,v);
        });
        value.jacobian.setFromTriplets(entries.begin(),entries.end());
        value.jacobian.makeCompressed();
        return value;
    };

    MultipleShootingResult result;
    const detail::ShootingQpLayout shooting_layout{n, m, horizon, path_rows, terminal_rows, rate_stages};
    const bool sparse_eligible = slack_count == 0 && horizon >= 16 && layout.size() >= 64;
    result.optimization = detail::solve_nonlinear_program_with_hint(
        nlp, start, options, extra_rows ? nullptr : first_hint, nullptr,
        slack_count ? nullptr : &shooting_layout, sparse_eligible ? &sparse_constraints : nullptr);
    const auto& decision = result.optimization.solution;
    result.controls = Eigen::Map<const Matrix>(decision.data() + layout.input(0), m, horizon);
    result.states.resize(n, horizon + 1);
    result.states.col(0) = problem.initial_state;
    result.states.rightCols(horizon) = Eigen::Map<const Matrix>(decision.data(), n, horizon);
    result.path_slack = Matrix::Zero(path_rows, horizon);
    result.terminal_slack = Vector::Zero(terminal_rows);
    for (Eigen::Index k = 0; k < horizon; ++k)
        for (Eigen::Index i = 0; i < path_rows; ++i)
            if (path_slack(i,k) >= 0) result.path_slack(i,k) = decision(path_slack(i,k));
    for (Eigen::Index i = 0; i < terminal_rows; ++i)
        if (terminal_slack(i) >= 0) result.terminal_slack(i) = decision(terminal_slack(i));
    return result;
}

bool follows_sample(double previous, double time, double period) {
    const double expected = previous + period;
    const double roundoff = std::min(0.125 * period, 4.0 * std::numeric_limits<double>::epsilon() *
                                                     std::max(std::abs(expected), std::abs(time)));
    return std::isfinite(expected) && std::isfinite(time) && time > previous &&
           std::abs(time - expected) <= roundoff;
}

void shift_stages(const Vector& multipliers, Vector& shifted, Eigen::Index offset,
                  Eigen::Index width, Eigen::Index horizon) {
    const Eigen::Index carried = width * (horizon - 1);
    shifted.segment(offset, carried) = multipliers.segment(offset + width, carried);
}

} // namespace

MultipleShootingResult solve_multiple_shooting(const MultipleShootingProblem& problem,
                                               const MultipleShootingGuess& guess,
                                               const NonlinearProgramOptions& options) {
    detail::ShootingWorkspace workspace;
    return solve_multiple_shooting_impl(problem, guess, options, nullptr, workspace);
}

NonlinearMpc::NonlinearMpc(MultipleShootingProblem problem, NonlinearProgramOptions options)
    : problem_(std::move(problem)), options_(std::move(options)) {}

MultipleShootingResult NonlinearMpc::solve(double initial_time, const Vector& initial_state) {
    return plan_impl(initial_time, initial_state, nullptr, true);
}

MultipleShootingResult NonlinearMpc::plan_impl(double initial_time, const Vector& initial_state,
                                               const Vector* previous_input, bool commit) {
    problem_.initial_time = initial_time;
    problem_.initial_state = initial_state;
    Vector saved = problem_.input_rate.previous_input;
    if (previous_input) problem_.input_rate.previous_input = *previous_input;
    try {
        const detail::NonlinearActiveHint hint{warm_constraint_hint_, warm_variable_hint_};
        const bool use_hint = warm_time_ && follows_sample(*warm_time_, initial_time, problem_.system.sample_time);
        auto result = solve_multiple_shooting_impl(problem_, {warm_controls_, {}}, options_,
                                                 use_hint ? &hint : nullptr, workspace_);
        if (result.complete() && commit) commit_plan(result, initial_time);
        problem_.input_rate.previous_input = std::move(saved);
        return result;
    } catch (...) {
        problem_.input_rate.previous_input = std::move(saved);
        throw;
    }
}

void NonlinearMpc::commit_plan(const MultipleShootingResult& result, double initial_time) {
        warm_controls_.resize(result.controls.rows(), result.controls.cols());
        warm_controls_.leftCols(warm_controls_.cols() - 1) =
            result.controls.rightCols(warm_controls_.cols() - 1);
        warm_controls_.col(warm_controls_.cols() - 1) =
            result.controls.col(warm_controls_.cols() - 1);
        warm_states_.resize(result.states.rows(), result.states.cols());
        warm_states_.leftCols(warm_states_.cols() - 1) = result.states.rightCols(result.states.cols() - 1);
        warm_states_.col(warm_states_.cols() - 1) = result.states.col(result.states.cols() - 1);
        warm_primal_time_ = initial_time;
        const auto horizon = problem_.horizon;
        const auto n = problem_.system.state_dimension, m = problem_.system.input_dimension;
        const auto& constraints = result.optimization.constraint_multipliers;
        const auto& variables = result.optimization.variable_multipliers;
        const auto path_count = constraints.size() - n * horizon;
        if (!problem_.terminal_constraint.evaluate && problem_.path_constraint.slack.linear.size() == 0 &&
            problem_.path_constraint.slack.quadratic.size() == 0 && problem_.input_rate.lower.size() == 0 &&
            problem_.input_rate.upper.size() == 0 && horizon > 1 && path_count > 0 && variables.size() >= 16) {
            warm_constraint_hint_ = Vector::Zero(constraints.size());
            warm_variable_hint_ = Vector::Zero(variables.size());
            // Dynamics defect rows are equalities and are always selected.
            shift_stages(constraints, warm_constraint_hint_, n * horizon, path_count / horizon, horizon);
            shift_stages(variables, warm_variable_hint_, 0, n, horizon);
            shift_stages(variables, warm_variable_hint_, n * horizon, m, horizon);
            warm_time_ = initial_time;
        } else {
            warm_time_.reset();
        }
}

MultipleShootingResult NonlinearMpc::solve(double initial_time, const Vector& initial_state,
                                            const Vector& previous_input) {
    return plan_impl(initial_time, initial_state, &previous_input, true);
}

NonlinearMpcIterationResult NonlinearMpc::iteration_impl(
    double initial_time, const Vector& initial_state, const Vector* previous_input,
    MpcIterationAcceptance acceptance, bool commit) {
    require(acceptance == MpcIterationAcceptance::converged_only ||
                acceptance == MpcIterationAcceptance::feasible_on_iteration_limit,
            "Invalid MPC iteration acceptance policy");
    problem_.initial_time = initial_time;
    problem_.initial_state = initial_state;
    Vector saved = problem_.input_rate.previous_input;
    if (previous_input) problem_.input_rate.previous_input = *previous_input;
    try {
        const bool scheduled = warm_primal_time_ &&
            follows_sample(*warm_primal_time_, initial_time, problem_.system.sample_time);
        const detail::NonlinearActiveHint hint{warm_constraint_hint_, warm_variable_hint_};
        const bool use_hint = warm_time_ && follows_sample(*warm_time_, initial_time, problem_.system.sample_time);
        NonlinearProgramOptions iteration_options = options_;
        iteration_options.maximum_iterations = 1;
        const MultipleShootingGuess guess = scheduled ? MultipleShootingGuess{warm_controls_, warm_states_}
                                                       : MultipleShootingGuess{};
        NonlinearMpcIterationResult result;
        result.plan = solve_multiple_shooting_impl(problem_, guess, iteration_options,
                                                   use_hint ? &hint : nullptr, workspace_);
        const auto& opt = result.plan.optimization;
        result.sampled_feasible = (opt.status == NumericalStatus::success ||
                                   opt.status == NumericalStatus::max_iterations) &&
                                  result.plan.controls.cols() == problem_.horizon &&
                                  result.plan.controls.rows() == problem_.system.input_dimension &&
                                  result.plan.states.cols() == problem_.horizon + 1 &&
                                  result.plan.states.rows() == problem_.system.state_dimension &&
                                  result.plan.controls.allFinite() && result.plan.states.allFinite() &&
                                  result.plan.path_slack.allFinite() && result.plan.terminal_slack.allFinite() &&
                                  std::isfinite(opt.objective) && std::isfinite(opt.feasibility_residual) &&
                                  opt.feasibility_residual <= options_.feasibility_tolerance;
        const bool accepted_status = opt.status == NumericalStatus::success ||
            (acceptance == MpcIterationAcceptance::feasible_on_iteration_limit &&
             opt.status == NumericalStatus::max_iterations);
        if (result.sampled_feasible && accepted_status) {
            result.command = Vector(result.plan.controls.col(0));
            if (commit) commit_plan(result.plan, initial_time);
        }
        problem_.input_rate.previous_input = std::move(saved);
        return result;
    } catch (...) {
        problem_.input_rate.previous_input = std::move(saved);
        throw;
    }
}

NonlinearMpcIterationResult NonlinearMpc::solve_iteration(
    double initial_time, const Vector& initial_state, MpcIterationAcceptance acceptance) {
    return iteration_impl(initial_time, initial_state, nullptr, acceptance, true);
}

NonlinearMpcIterationResult NonlinearMpc::solve_iteration(
    double initial_time, const Vector& initial_state, const Vector& previous_input,
    MpcIterationAcceptance acceptance) {
    return iteration_impl(initial_time, initial_state, &previous_input, acceptance, true);
}

} // namespace control_library


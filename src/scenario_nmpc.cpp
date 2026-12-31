#include <control_library/scenario_nmpc.hpp>
#include "differentiable_models_internal.hpp"
#include "shooting_time_grid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
constexpr double inf = std::numeric_limits<double>::infinity();

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

Vector bound(const Vector& value, Eigen::Index n, double missing) {
    require(value.size() == 0 || value.size() == n, "Invalid scenario bound size");
    Vector result = value.size() ? value : Vector::Constant(n, missing).eval();
    for (Eigen::Index i = 0; i < n; ++i)
        require(!std::isnan(result(i)) && (missing < 0 ? result(i) != inf : result(i) != -inf),
                "Invalid scenario bound value");
    return result;
}

Matrix node_bound(const Matrix& value, Eigen::Index n, Eigen::Index nodes, double missing) {
    require(!value.size() || (value.rows() == n && value.cols() == nodes),
            "Invalid scenario state bound size");
    Matrix result = value.size() ? value : Matrix::Constant(n, nodes, missing).eval();
    for (Eigen::Index i = 0; i < result.size(); ++i)
        require(!std::isnan(result.data()[i]) &&
                    (missing < 0 ? result.data()[i] != inf : result.data()[i] != -inf),
                "Invalid scenario state bound value");
    return result;
}

void ordered(const Vector& lower, const Vector& upper) {
    require((lower.array() <= upper.array()).all(), "Inconsistent scenario bounds");
}

struct Layout {
    Eigen::Index n, m, h, count, groups{};
    std::vector<std::vector<Eigen::Index>> group;

    Eigen::Index state(Eigen::Index s, Eigen::Index k) const { return (s*h + k-1)*n; }
    Eigen::Index input(Eigen::Index s, Eigen::Index k) const {
        return count*h*n + group[static_cast<std::size_t>(s)][static_cast<std::size_t>(k)]*m;
    }
    Eigen::Index size() const { return count*h*n + groups*m; }
};

struct Tree {
    Layout layout;
    Vector weights, ulo, uhi;
    Matrix xlo, xhi;
    std::vector<double> times;
};

Tree prepare(const ScenarioNmpcProblem& p) {
    p.system.validate();
    const auto n = p.system.state_dimension, m = p.system.input_dimension, h = p.horizon;
    require(n > 0 && m > 0 && h > 0 && !p.scenarios.empty() && p.stage_cost && p.terminal_cost,
            "Invalid scenario problem dimensions or callbacks");
    const auto count = static_cast<Eigen::Index>(p.scenarios.size());
    const auto max = std::numeric_limits<Eigen::Index>::max();
    require(h < max/n && h < max/m && count <= max/(h*n) && count <= max/(h*m) &&
                count*h*n <= max-count*h*m, "Scenario problem too large");
    require(p.initial_state.size() == n && p.initial_state.allFinite() &&
                std::isfinite(p.initial_time), "Invalid scenario initial state or time");
    Layout layout{n, m, h, count, 0,
                  std::vector<std::vector<Eigen::Index>>(p.scenarios.size(),
                                                         std::vector<Eigen::Index>(h))};
    Vector weights(count);
    for (Eigen::Index s = 0; s < count; ++s) {
        const auto& scenario = p.scenarios[static_cast<std::size_t>(s)];
        require(std::isfinite(scenario.weight) && scenario.weight > 0 &&
                    scenario.parameters.rows() == p.system.parameter_dimension &&
                    scenario.parameters.cols() == h && scenario.parameters.allFinite() &&
                    static_cast<Eigen::Index>(scenario.groups.size()) == h,
                "Invalid scenario weight, parameters or groups");
        weights(s) = scenario.weight;
    }
    // Every scenario uses the same clock. Retain the ordinary grid when it
    // advances, and otherwise retry the whole affine grid with one rounding
    // per node. In either case validate before any model or cost callback.
    std::vector<double> times(static_cast<std::size_t>(h + 1));
    bool valid_grid = true;
    for (Eigen::Index k = 0; k <= h; ++k) {
        times[k] = detail::separately_rounded_affine_time_node(p.initial_time, p.system.sample_time, k);
        if (!std::isfinite(times[k]) || (k != 0 && !(times[k] > times[k - 1]))) {
            valid_grid = false;
            break;
        }
    }
    if (!valid_grid) {
        for (Eigen::Index k = 0; k <= h; ++k) {
            times[k] = std::fma(static_cast<double>(k), p.system.sample_time, p.initial_time);
            require(std::isfinite(times[k]) && (k == 0 || times[k] > times[k - 1]),
                    k == h ? "Invalid scenario terminal time" : "Scenario time grid does not advance");
        }
    }
    // Equal information histories cannot be split. Distinct groups cannot merge.
    for (Eigen::Index s = 0; s < count; ++s) {
        for (Eigen::Index t = 0; t < s; ++t) {
            bool same_parameters = true, same_groups = true;
            const auto& a = p.scenarios[static_cast<std::size_t>(s)];
            const auto& b = p.scenarios[static_cast<std::size_t>(t)];
            for (Eigen::Index k = 0; k < h; ++k) {
                const bool equal = a.groups[k] == b.groups[k];
                require(!same_parameters || equal, "Scenario groups anticipate parameters");
                require(same_groups || !equal, "Scenario groups merge different histories");
                same_groups &= equal;
                same_parameters &= (a.parameters.col(k).array() == b.parameters.col(k).array()).all();
            }
        }
    }
    for (Eigen::Index k = 0; k < h; ++k) {
        std::map<int, Eigen::Index> ids;
        for (Eigen::Index s = 0; s < count; ++s) {
            const int label = p.scenarios[static_cast<std::size_t>(s)].groups[k];
            const auto inserted = ids.emplace(label, layout.groups);
            if (inserted.second) ++layout.groups;
            layout.group[s][k] = inserted.first->second;
        }
    }
    const double peak = weights.maxCoeff();
    weights /= peak;
    weights /= weights.sum();
    require((weights.array() > 0).all(), "Scenario probability range is too wide");
    Vector ulo = bound(p.input_lower, m, -inf), uhi = bound(p.input_upper, m, inf);
    ordered(ulo, uhi);
    Matrix xlo = node_bound(p.state_lower, n, h+1, -inf);
    Matrix xhi = node_bound(p.state_upper, n, h+1, inf);
    require((xlo.array() <= xhi.array()).all(), "Inconsistent scenario state bounds");
    return {std::move(layout), std::move(weights), std::move(ulo), std::move(uhi),
            std::move(xlo), std::move(xhi), std::move(times)};
}

Vector stage_parameter(const ScenarioNmpcProblem& p, Eigen::Index s, Eigen::Index k) {
    return p.scenarios[static_cast<std::size_t>(s)].parameters.col(k);
}

ScenarioNmpcResult failure(NumericalStatus status, const char* message) {
    ScenarioNmpcResult result;
    result.optimization.status = status;
    result.optimization.message = message;
    return result;
}
} // namespace

std::optional<Vector> ScenarioNmpcResult::first_input() const {
    if (!complete() || inputs.empty() || inputs.front().cols() == 0) return std::nullopt;
    return Vector(inputs.front().col(0));
}

ScenarioNmpcResult solve_scenario_nmpc(const ScenarioNmpcProblem& p, const ScenarioNmpcGuess& guess,
                                      const NonlinearProgramOptions& options) {
    const Tree tree = prepare(p);
    const auto& l = tree.layout;
    const auto n = l.n, m = l.m, h = l.h, count = l.count;
    if ((p.initial_state.array() < tree.xlo.col(0).array()).any() ||
        (p.initial_state.array() > tree.xhi.col(0).array()).any())
        return failure(NumericalStatus::infeasible, "Initial state violates scenario bounds");
    require(guess.inputs.empty() || static_cast<Eigen::Index>(guess.inputs.size()) == count,
            "Invalid scenario input guesses");
    require(guess.states.empty() || static_cast<Eigen::Index>(guess.states.size()) == count,
            "Invalid scenario state guesses");
    for (const auto& u : guess.inputs)
        require(u.rows() == m && u.cols() == h && u.allFinite(), "Invalid scenario input guess");
    for (const auto& x : guess.states)
        require(x.rows() == n && x.cols() == h+1 && x.allFinite(), "Invalid scenario state guess");
    Vector start = Vector::Zero(l.size());
    std::vector<bool> assigned(static_cast<std::size_t>(l.groups), false);
    for (Eigen::Index s = 0; s < count; ++s) {
        for (Eigen::Index k = 0; k < h; ++k) {
            const auto group = l.group[s][k];
            const Vector u = guess.inputs.empty() ? Vector::Zero(m).eval() : Vector(guess.inputs[s].col(k));
            if (assigned[group]) {
                if (!guess.inputs.empty())
                    require((start.segment(l.input(s,k), m).array() == u.array()).all(),
                            "Scenario input guesses disagree within a group");
            } else {
                start.segment(l.input(s,k), m) = u;
                assigned[group] = true;
            }
        }
    }
    NonlinearProgram program;
    program.lower_variables = Vector::Constant(l.size(), -inf);
    program.upper_variables = Vector::Constant(l.size(), inf);
    for (Eigen::Index s = 0; s < count; ++s) {
        Vector x = p.initial_state;
        for (Eigen::Index k = 0; k < h; ++k) {
            const auto ui = l.input(s,k);
            program.lower_variables.segment(ui,m) = tree.ulo;
            program.upper_variables.segment(ui,m) = tree.uhi;
            start.segment(ui,m) = start.segment(ui,m).cwiseMax(tree.ulo).cwiseMin(tree.uhi);
            const Vector u = start.segment(ui,m);
            const Vector param = stage_parameter(p,s,k);
            if (!guess.states.empty()) x = guess.states[s].col(k+1);
            else {
                x = p.system.transition.value(tree.times[k], x, u, param);
                if (x.size() != n || !x.allFinite())
                    return failure(NumericalStatus::numerical_failure, "Nonfinite scenario rollout");
            }
            const auto xi = l.state(s,k+1);
            start.segment(xi,n) = x;
            program.lower_variables.segment(xi,n) = tree.xlo.col(k+1);
            program.upper_variables.segment(xi,n) = tree.xhi.col(k+1);
        }
    }
    start = start.cwiseMax(program.lower_variables).cwiseMin(program.upper_variables);
    const Vector probe_u = start.segment(l.input(0,0),m);
    const Vector probe_p = stage_parameter(p,0,0);
    const Eigen::Index path_rows = p.path ? p.path(p.initial_time, p.initial_state, probe_u, probe_p).value.size() : 0;
    const Eigen::Index terminal_rows = p.terminal ? p.terminal(tree.times.back(),
                                                             start.segment(l.state(0,h),n)).value.size() : 0;
    require((p.path || (!p.path_lower.size() && !p.path_upper.size())) &&
                (p.terminal || (!p.terminal_lower.size() && !p.terminal_upper.size())),
            "Bounds supplied without a scenario constraint");
    const Vector plo = bound(p.path_lower,path_rows,-inf), phi = bound(p.path_upper,path_rows,inf);
    const Vector tlo = bound(p.terminal_lower,terminal_rows,-inf), thi = bound(p.terminal_upper,terminal_rows,inf);
    ordered(plo,phi);
    ordered(tlo,thi);
    const auto max_index = std::numeric_limits<Eigen::Index>::max();
    require(path_rows <= (max_index-h*n)/h &&
                terminal_rows <= max_index-(h*n+h*path_rows), "Too many scenario constraint rows");
    const auto stride = h*n + h*path_rows + terminal_rows;
    require(count <= max_index/stride, "Too many scenario constraints");
    program.lower_constraints.resize(count*stride);
    program.upper_constraints.resize(count*stride);
    for (Eigen::Index s = 0; s < count; ++s) {
        const auto base = s*stride;
        program.lower_constraints.segment(base,h*n).setZero();
        program.upper_constraints.segment(base,h*n).setZero();
        for (Eigen::Index k = 0; k < h; ++k) {
            program.lower_constraints.segment(base+h*n+k*path_rows,path_rows) = plo;
            program.upper_constraints.segment(base+h*n+k*path_rows,path_rows) = phi;
        }
        program.lower_constraints.segment(base+h*n+h*path_rows,terminal_rows) = tlo;
        program.upper_constraints.segment(base+h*n+h*path_rows,terminal_rows) = thi;
    }
    program.objective = [&](const Vector& z) {
        ObjectiveEvaluation out{0., Vector::Zero(l.size())};
        for (Eigen::Index s = 0; s < count; ++s) {
            Vector x = p.initial_state;
            for (Eigen::Index k = 0; k < h; ++k) {
                if (k) x = z.segment(l.state(s,k),n);
                const auto ui = l.input(s,k);
                const Vector u = z.segment(ui,m), param = stage_parameter(p,s,k);
                const auto value = p.stage_cost(tree.times[k],x,u,param);
                require(value.state_gradient.size() == n && value.input_gradient.size() == m,
                        "Invalid scenario stage gradient");
                out.value += tree.weights(s)*value.value;
                if (k) out.gradient.segment(l.state(s,k),n) += tree.weights(s)*value.state_gradient;
                out.gradient.segment(ui,m) += tree.weights(s)*value.input_gradient;
            }
            const auto terminal = p.terminal_cost(tree.times.back(),z.segment(l.state(s,h),n));
            require(terminal.gradient.size() == n, "Invalid scenario terminal gradient");
            out.value += tree.weights(s)*terminal.value;
            out.gradient.segment(l.state(s,h),n) += tree.weights(s)*terminal.gradient;
        }
        return out;
    };
    // Scenario parameters are supplied tree data, not decision variables.
    // The common initial state is also fixed. Numerical transitions need only
    // input partials at the first node, then state/input partials thereafter.
    const bool numerical_transition = !p.system.transition.jacobian && !p.system.transition.joint;
    const bool numerical_held_parameters = p.system.parameter_dimension > 0 && numerical_transition;
    program.constraints = [&](const Vector& z) {
        ValueJacobian out{Vector::Zero(count*stride), Matrix::Zero(count*stride,l.size())};
        for (Eigen::Index s = 0; s < count; ++s) {
            Vector x = p.initial_state;
            const auto base = s*stride;
            for (Eigen::Index k = 0; k < h; ++k) {
                if (k) x = z.segment(l.state(s,k),n);
                const auto ui = l.input(s,k), xi = l.state(s,k+1), row = base+k*n;
                const Vector u = z.segment(ui,m), param = stage_parameter(p,s,k);
                const double time = tree.times[k];
                const TimedOperatingPoint point{time,x,u,param};
                const bool fixed_numeric_state = k == 0 && numerical_transition;
                const auto next = fixed_numeric_state
                    ? detail::evaluate_numeric_model_input_jacobian(p.system.transition, point)
                    : numerical_held_parameters
                        ? detail::evaluate_numeric_model_state_input_jacobian(p.system.transition, point)
                        : evaluate_model_jacobian(p.system.transition, point);
                require(next.value.size() == n && next.jacobian.state.rows() == n &&
                            next.jacobian.state.cols() == (fixed_numeric_state ? 0 : n) &&
                            next.jacobian.input.rows() == n && next.jacobian.input.cols() == m,
                        "Invalid scenario transition Jacobian");
                out.value.segment(row,n) = z.segment(xi,n)-next.value;
                out.jacobian.block(row,xi,n,n).setIdentity();
                out.jacobian.block(row,ui,n,m) = -next.jacobian.input;
                if (k) out.jacobian.block(row,l.state(s,k),n,n) = -next.jacobian.state;
                if (path_rows) {
                    const auto path = p.path(time,x,u,param);
                    require(path.value.size() == path_rows && path.jacobian.rows() == path_rows &&
                                path.jacobian.cols() == n+m, "Invalid scenario path Jacobian");
                    const auto pr = base+h*n+k*path_rows;
                    out.value.segment(pr,path_rows) = path.value;
                    out.jacobian.block(pr,ui,path_rows,m) = path.jacobian.rightCols(m);
                    if (k) out.jacobian.block(pr,l.state(s,k),path_rows,n) = path.jacobian.leftCols(n);
                }
            }
            if (terminal_rows) {
                const auto xi = l.state(s,h), row = base+h*n+h*path_rows;
                const auto term = p.terminal(tree.times.back(),z.segment(xi,n));
                require(term.value.size() == terminal_rows && term.jacobian.rows() == terminal_rows &&
                            term.jacobian.cols() == n, "Invalid scenario terminal Jacobian");
                out.value.segment(row,terminal_rows) = term.value;
                out.jacobian.block(row,xi,terminal_rows,n) = term.jacobian;
            }
        }
        return out;
    };
    ScenarioNmpcResult result;
    result.optimization = solve_nonlinear_program(program,start,options);
    if (result.optimization.solution.size() != l.size()) return result;
    const auto& z = result.optimization.solution;
    result.states.resize(static_cast<std::size_t>(count));
    result.inputs.resize(static_cast<std::size_t>(count));
    for (Eigen::Index s = 0; s < count; ++s) {
        auto& x = result.states[s];
        auto& u = result.inputs[s];
        x.resize(n,h+1);
        u.resize(m,h);
        x.col(0) = p.initial_state;
        for (Eigen::Index k = 0; k < h; ++k) {
            x.col(k+1) = z.segment(l.state(s,k+1),n);
            u.col(k) = z.segment(l.input(s,k),m);
        }
    }
    return result;
}

ScenarioNmpc::ScenarioNmpc(ScenarioNmpcProblem problem, NonlinearProgramOptions options)
    : problem_(std::move(problem)), options_(options) {
    prepare(problem_);
}

ScenarioNmpcResult ScenarioNmpc::solve(double time, const Vector& state) {
    ScenarioNmpcProblem current = problem_;
    current.initial_time = time;
    current.initial_state = state;
    ScenarioNmpcGuess guess;
    const double next = accepted_time_ + problem_.system.sample_time;
    const double tol = std::min(.25*problem_.system.sample_time,
        16*std::numeric_limits<double>::epsilon()*std::max({1.,std::abs(time),std::abs(next)}));
    if (accepted_ && std::isfinite(next) && time > accepted_time_ && std::abs(time-next) <= tol) {
        const Tree tree = prepare(current);
        const auto h = problem_.horizon;
        guess.states = accepted_->states;
        guess.inputs = accepted_->inputs;
        for (std::size_t s = 0; s < guess.states.size(); ++s) {
            const Matrix old_x = guess.states[s], old_u = guess.inputs[s];
            for (Eigen::Index k = 0; k < h; ++k) {
                guess.states[s].col(k) = old_x.col(k+1);
                guess.inputs[s].col(k) = old_u.col(std::min(k+1,h-1));
            }
            guess.states[s].col(h) = old_x.col(h);
        }
        // The shifted tree can have a different partition. Average the old
        // controls within each new group before submitting the warm start.
        for (Eigen::Index k = 0; k < h; ++k) {
            std::map<int, std::pair<Vector,double>> sums;
            for (std::size_t s = 0; s < guess.inputs.size(); ++s) {
                auto& entry = sums[current.scenarios[s].groups[k]];
                if (!entry.first.size()) entry.first = Vector::Zero(guess.inputs[s].rows());
                entry.second += tree.weights(static_cast<Eigen::Index>(s));
            }
            for (std::size_t s = 0; s < guess.inputs.size(); ++s) {
                auto& entry = sums.at(current.scenarios[s].groups[k]);
                const double fraction = tree.weights(static_cast<Eigen::Index>(s))/entry.second;
                entry.first += fraction*guess.inputs[s].col(k);
            }
            for (std::size_t s = 0; s < guess.inputs.size(); ++s) {
                const auto& entry = sums.at(current.scenarios[s].groups[k]);
                guess.inputs[s].col(k) = entry.first;
            }
        }
    }
    auto result = solve_scenario_nmpc(current,guess,options_);
    if (result.complete()) {
        accepted_ = result;
        accepted_time_ = time;
    }
    return result;
}

void ScenarioNmpc::reset() noexcept { accepted_.reset(); }
} // namespace control_library

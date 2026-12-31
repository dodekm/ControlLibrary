#include <control_library/scenario_nmpc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
Vector one(double v) { return Vector::Constant(1, v); }

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double a, double b, double tolerance, const char* message) {
    check(std::isfinite(a) && std::abs(a-b) <= tolerance, message);
}

ScenarioNmpcProblem problem(bool terminal_bound) {
    constexpr double c = .125;
    ScenarioNmpcProblem p;
    p.system = {1, 1, 1, 0, 1., {}, {}};
    p.system.transition.value = [c](double, const Vector& x, const Vector& u, const Vector& d) -> Vector {
        return one(x(0)+u(0)+c*x(0)*x(0)+d(0));
    };
    p.system.transition.jacobian = [c](double, const Vector& x, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Constant(1,1,1+2*c*x(0)), Matrix::Ones(1,1), Matrix::Zero(1,1)};
    };
    p.horizon = 2;
    p.initial_state = one(0);
    for (double d : {-1., 1.}) {
        NmpcScenario s;
        s.parameters = (Matrix(1,2) << d, 0).finished();
        s.groups = {17, d < 0 ? -8 : 42};
        p.scenarios.push_back(s);
    }
    p.stage_cost = [c](double, const Vector& x, const Vector& u, const Vector&) {
        const double v = u(0)+c*x(0)*x(0);
        return StageObjectiveEvaluation{.5*v*v, one(v*2*c*x(0)), one(v)};
    };
    p.terminal_cost = [](double, const Vector& x) {
        return ObjectiveEvaluation{.5*x(0)*x(0), x};
    };
    p.input_lower = one(-1);
    p.input_upper = one(1);
    p.state_lower = Matrix::Constant(1,3,-2);
    p.state_upper = Matrix::Constant(1,3,2);
    if (terminal_bound) {
        p.terminal = [](double, const Vector& x) {
            return ValueJacobian{x, Matrix::Ones(1,1)};
        };
        p.terminal_lower = one(-.25);
        p.terminal_upper = one(.25);
    }
    return p;
}

void test_exact(bool constrained) {
    const auto p = problem(constrained);
    const auto result = solve_scenario_nmpc(p);
    check(result.complete() && result.first_input() && result.states.size() == 2 &&
              result.inputs.size() == 2, "Scenario solve");
    near((*result.first_input())(0), 0, 2e-6, "Shared first action");
    near(result.optimization.objective, constrained ? 5./16 : 1./4, 2e-6,
         "Exact scenario objective");
    for (int s = 0; s < 2; ++s) {
        const double d = s == 0 ? -1 : 1;
        const double v1 = constrained ? -3*d/4 : -d/2;
        near(result.inputs[s](0,0), 0, 2e-6, "Nonanticipative root");
        near(result.inputs[s](0,1), v1-.125, 3e-6, "Recourse input");
        near(result.states[s](0,1), d, 2e-6, "First disturbed state");
        near(result.states[s](0,2), constrained ? d/4 : d/2, 3e-6, "Terminal state");
    }
    check(result.optimization.feasibility_residual <= 1e-6 &&
              result.optimization.stationarity_residual <= 2e-5, "Physical KKT diagnostics");
}

void test_terminal_domain_probe() {
    ScenarioNmpcProblem p;
    p.system = {1, 1, 0, 0, 1., {}, {}};
    p.horizon = 1;
    p.initial_state = one(-1.);
    p.scenarios.push_back({1., Matrix(0,1), {0}});
    p.system.transition.value = [](double, const Vector&, const Vector&, const Vector&) { return one(1.); };
    p.system.transition.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Zero(1,1), Matrix::Zero(1,1), Matrix(1,0)};
    };
    p.stage_cost = [](double, const Vector&, const Vector& u, const Vector&) {
        return StageObjectiveEvaluation{0.5*u.squaredNorm(), one(0.), u};
    };
    p.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0.,one(0.)}; };
    p.state_lower = (Matrix(1,2) << -2., 0.5).finished();
    p.state_upper = (Matrix(1,2) << 0., 2.).finished();
    p.terminal_lower = one(-1.);
    p.terminal_upper = one(1.);
    p.terminal = [](double, const Vector& x) {
        if (!(x(0) > 0.)) throw std::domain_error("terminal log outside terminal domain");
        return ValueJacobian{one(std::log(x(0))), Matrix::Constant(1,1,1./x(0))};
    };
    const auto fit = solve_scenario_nmpc(p);
    check(fit.complete() && fit.first_input(), "Domain-limited terminal callback");
    near((*fit.first_input())(0), 0., 1e-10, "Analytic optimal input");
    near(fit.states.at(0)(0,1), 1., 1e-10, "Analytic terminal state");
    near(fit.optimization.objective, 0., 1e-10, "Analytic objective");
}

void test_tree_validation() {
    auto invalid = problem(false);
    invalid.scenarios[1].groups[0] = 3;
    bool rejected = false;
    try { solve_scenario_nmpc(invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Anticipative root rejected");

    invalid = problem(false);
    invalid.scenarios[1].parameters(0,0) = -1;
    rejected = false;
    try { solve_scenario_nmpc(invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Identical histories cannot split");

    invalid = problem(false);
    invalid.horizon = 3;
    for (auto& s : invalid.scenarios) {
        s.parameters.conservativeResize(1,3);
        s.parameters(0,2) = 0;
        s.groups.push_back(99);
    }
    rejected = false;
    try { solve_scenario_nmpc(invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Previously separated histories cannot merge");
}

void test_transaction() {
    ScenarioNmpc controller(problem(true));
    check(!controller.has_warm_start(), "Initially cold");
    check(controller.solve(0, one(0)).complete() && controller.has_warm_start(), "Store success");
    const auto failed = controller.solve(1, one(3));
    check(failed.optimization.status == NumericalStatus::infeasible && !failed.first_input() &&
              controller.has_warm_start(), "Failure preserves accepted start");
    check(controller.solve(1, one(0)).complete(), "Retry after failure");
    controller.reset();
    check(!controller.has_warm_start(), "Reset clears accepted start");
}

void test_warm_weight_and_time_scaling() {
    auto weighted = problem(false);
    for (auto& s : weighted.scenarios) s.weight = std::numeric_limits<double>::max();
    ScenarioNmpc controller(weighted);
    ScenarioNmpc unit(problem(false));
    check(controller.solve(0, one(0)).complete(), "Large equal weights solve");
    check(unit.solve(0, one(0)).complete(), "Unit weights solve");
    const auto shifted = controller.solve(1, one(0));
    const auto reference = unit.solve(1, one(0));
    check(shifted.complete() && shifted.first_input(), "Large weights shift safely");
    check(reference.complete() && reference.first_input() &&
              shifted.optimization.status == reference.optimization.status,
          "Unit-weight reference succeeds");
    near((*shifted.first_input())(0), (*reference.first_input())(0), 1e-12,
         "Normalized equal weights preserve shifted solution");
    for (std::size_t s = 0; s < shifted.inputs.size(); ++s) {
        check((shifted.inputs[s] - reference.inputs[s]).norm() <= 1e-12 &&
                  (shifted.states[s] - reference.states[s]).norm() <= 1e-12,
              "Normalized equal weights preserve shifted trajectories");
    }

    auto fast = problem(false);
    fast.system.sample_time = std::ldexp(1., -60);
    ScenarioNmpc repeated(fast);
    const auto first = repeated.solve(0, one(0));
    const auto again = repeated.solve(0, one(0));
    const auto cold = ScenarioNmpc(fast).solve(0, one(0));
    check(first.complete() && again.complete() && cold.complete(), "Repeated-time solves");
    check(again.optimization.iterations == cold.optimization.iterations &&
              again.optimization.function_evaluations == cold.optimization.function_evaluations,
          "Repeated timestamp uses a cold start");
}
void test_representable_affine_time_grid() {
    constexpr double big = 0x1.8p1023, ulp = 0x1p-52;
    constexpr double fractional_step = 0x1.ccccccccccccdp-53;
    const double maximum = std::numeric_limits<double>::max();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    struct GridCase {
        double initial, step;
        Eigen::Index horizon;
        std::vector<double> expected;
        bool rollout{false};
    };
    // Independent two-round binary64 reference for the accepted legacy
    // grid. In particular k=3 is 2^-54, not the fused result 2^-55.
    const std::vector<double> decimal_grid{
        -0x1.3333333333333p-2, -0x1.9999999999999p-3,
        -0x1.9999999999998p-4, 0x1p-54, 0x1.999999999999cp-4};
    const std::vector<GridCase> cases{
        {-big, big, 2, {-big, 0.0, big}, true},
        {-maximum, maximum, 2, {-maximum, 0.0, maximum}},
        {1.0, fractional_step, 5,
         {1.0, 1.0 + ulp, 1.0 + 2.0 * ulp, 1.0 + 3.0 * ulp,
          1.0 + 4.0 * ulp, 1.0 + 5.0 * ulp}},
        {1.0, fractional_step, 4,
         {1.0, 1.0 + ulp, 1.0 + 2.0 * ulp, 1.0 + 3.0 * ulp, 1.0 + 4.0 * ulp}},
        {1.0, fractional_step, 6, {}},
        {-big, big, 3, {}},
        {1.0, ulp / 4.0, 1, {}},
        {nan, 0.1, 4, {}},
        {-0.3, 0.1, 4, decimal_grid},
        {-0.0, 0.125, 2, {0.0, 0.125, 0.25}, true}};
    const auto same_clock = [](const std::vector<double>& a, const std::vector<double>& b) {
        if (a.size() != b.size())
            return false;
        for (std::size_t k = 0; k < a.size(); ++k)
            if (a[k] != b[k] || std::signbit(a[k]) != std::signbit(b[k]))
                return false;
        return true;
    };
    enum class Evaluation { numerical, analytical, joint };
    for (auto method : {Evaluation::numerical, Evaluation::analytical, Evaluation::joint}) {
        for (const auto& fixture : cases) {
            std::vector<double> transitions, jacobians, stages, terminals, paths,
                terminal_constraints, joint_transitions;
            const auto time_index = [&](double t) {
                const auto it = std::find(fixture.expected.begin(), fixture.expected.end(), t);
                check(it != fixture.expected.end(), "Scenario callback received an unexpected clock");
                return static_cast<double>(it - fixture.expected.begin());
            };
            const auto jacobian = [] {
                return ModelJacobian{Matrix::Ones(1, 1), Matrix::Ones(1, 1), Matrix::Ones(1, 1)};
            };
            ScenarioNmpcProblem problem;
            problem.initial_state = Vector::Zero(1);
            problem.initial_time = fixture.initial;
            problem.horizon = fixture.horizon;
            problem.system = {1, 1, 1, 0, fixture.step, {}, {}};
            problem.system.transition.value = [&](double t, const Vector& x, const Vector& u,
                                                    const Vector& d) -> Vector {
                transitions.push_back(t);
                (void)time_index(t);
                return x + u + d;
            };
            if (method == Evaluation::analytical) {
                problem.system.transition.jacobian =
                    [&](double t, const Vector&, const Vector&, const Vector&) {
                        jacobians.push_back(t);
                        (void)time_index(t);
                        return jacobian();
                    };
            } else if (method == Evaluation::joint) {
                problem.system.transition.joint =
                    [&](double t, const Vector& x, const Vector& u, const Vector& d) {
                        joint_transitions.push_back(t);
                        (void)time_index(t);
                        return ModelEvaluation{(x + u + d).eval(), jacobian()};
                    };
            }
            problem.stage_cost = [&](double t, const Vector&, const Vector& u, const Vector&) {
                stages.push_back(t);
                (void)time_index(t);
                const Vector du = u - Vector::Ones(1);
                return StageObjectiveEvaluation{0.5 * du.squaredNorm(), Vector::Zero(1), du};
            };
            problem.terminal_cost = [&](double t, const Vector&) {
                terminals.push_back(t);
                (void)time_index(t);
                return ObjectiveEvaluation{0.0, Vector::Zero(1)};
            };
            problem.path = [&](double t, const Vector& x, const Vector&, const Vector&) {
                paths.push_back(t);
                (void)time_index(t);
                return ValueJacobian{x, (Matrix(1, 2) << 1.0, 0.0).finished()};
            };
            problem.path_upper = one(fixture.horizon + 3.0);
            problem.terminal = [&](double t, const Vector& x) {
                terminal_constraints.push_back(t);
                (void)time_index(t);
                return ValueJacobian{x, Matrix::Ones(1, 1)};
            };
            problem.terminal_upper = problem.path_upper;

            // Three benign causal histories with distinct first parameters;
            // the first control is shared, subsequent groups may branch.
            ScenarioNmpcGuess guess;
            std::vector<Matrix> expected_states;
            for (int s = 0; s < 3; ++s) {
                NmpcScenario scenario;
                scenario.weight = s + 1.0;
                scenario.parameters = Matrix::Zero(1, fixture.horizon);
                scenario.parameters(0, 0) = s - 1.0;
                scenario.groups.assign(fixture.horizon, 10 + s);
                scenario.groups.front() = 3;
                problem.scenarios.push_back(scenario);
                Matrix x(1, fixture.horizon + 1);
                x(0, 0) = 0.0;
                for (Eigen::Index k = 1; k <= fixture.horizon; ++k)
                    x(0, k) = k + s - 1.0;
                expected_states.push_back(x);
                guess.inputs.push_back(Matrix::Ones(1, fixture.horizon));
                if (!fixture.rollout)
                    guess.states.push_back(x);
            }
            NonlinearProgramOptions opts;
            opts.maximum_iterations = 1;
            if (fixture.expected.empty()) {
                bool rejected = false;
                try {
                    (void)solve_scenario_nmpc(problem, guess, opts);
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                check(rejected && transitions.empty() && jacobians.empty() &&
                          joint_transitions.empty() && stages.empty() && terminals.empty() &&
                          paths.empty() && terminal_constraints.empty(),
                      "Invalid scenario clock is rejected before all model and constraint callbacks");
                continue;
            }

            // The one initial path shape probe retains the supplied
            // initial timestamp (including signed zero), as in the
            // legacy implementation. All other nodes use the grid.
            std::vector<double> expected_transitions, expected_jacobians, expected_stages,
                expected_terminals, expected_paths{fixture.initial},
                expected_terminal_constraints{fixture.expected.back()}, expected_joint;
            if (fixture.rollout)
                for (int s = 0; s < 3; ++s)
                    expected_transitions.insert(expected_transitions.end(),
                                                fixture.expected.begin(), fixture.expected.end() - 1);
            for (int s = 0; s < 3; ++s) {
                for (Eigen::Index k = 0; k < fixture.horizon; ++k) {
                    const double t = fixture.expected[k];
                    expected_stages.push_back(t);
                    expected_paths.push_back(t);
                    if (method == Evaluation::joint) {
                        expected_joint.push_back(t);
                    } else {
                        // Nominal and two numeric input probes initially;
                        // later nodes add two state probes. Scenario parameters
                        // are prescribed and are not perturbed.
                        for (int j = 0; j < (method == Evaluation::numerical ? (k ? 5 : 3) : 1); ++j)
                            expected_transitions.push_back(t);
                        if (method == Evaluation::analytical)
                            expected_jacobians.push_back(t);
                    }
                }
                expected_terminals.push_back(fixture.expected.back());
                expected_terminal_constraints.push_back(fixture.expected.back());
            }
            const auto result = solve_scenario_nmpc(problem, guess, opts);
            check(result.complete() && result.states.size() == 3 && result.inputs.size() == 3 &&
                      result.first_input() && (*result.first_input())(0) == 1.0 &&
                      result.optimization.objective == 0.0 &&
                      result.optimization.feasibility_residual == 0.0 &&
                      result.optimization.stationarity_residual == 0.0 &&
                      result.optimization.iterations == 0 &&
                      result.optimization.function_evaluations == 1,
                  "Representable scenario grid retains the feasible zero-cost optimum");
            for (int s = 0; s < 3; ++s)
                check(result.states[s] == expected_states[s] && result.inputs[s] == guess.inputs[s],
                      "Scenario trajectories match the independently propagated histories");
            check(same_clock(transitions, expected_transitions) &&
                      same_clock(jacobians, expected_jacobians) &&
                      same_clock(joint_transitions, expected_joint) &&
                      same_clock(stages, expected_stages) &&
                      same_clock(terminals, expected_terminals) &&
                      same_clock(paths, expected_paths) &&
                      same_clock(terminal_constraints, expected_terminal_constraints),
                  "Scenario rollout, costs, derivatives, and constraints use the same validated clock");
        }
    }
}
void test_prescribed_scenario_derivatives() {
    // The common initial state and each scenario parameter vector are
    // fixed data. Their unused two-sided derivatives may be undefined.
    for (Eigen::Index q : {0,1,16}) {
        for (bool cold : {false,true}) {
            ScenarioNmpcProblem p;
            p.initial_time=2.;p.initial_state=one(0.);p.horizon=2;
            p.system={1,1,q,0,1.,{}, {}};
            const int count=q?2:1;
            ScenarioNmpcGuess guess;
            std::vector<Matrix> desired;
            for(int s=0;s<count;++s) {
                NmpcScenario scenario;
                scenario.parameters=Matrix::Zero(q,2);
                if(q)scenario.parameters.row(0).setConstant(double(s));
                scenario.groups={0,1+s};p.scenarios.push_back(scenario);
                guess.inputs.push_back(Matrix::Ones(1,2));
                Matrix x(1,3);x<<0.,1.+s,std::sqrt(1.+s)+1.+s;
                desired.push_back(x);if(!cold)guess.states.push_back(x);
            }
            struct Call {double t;Vector x,u,p;};
            std::vector<Call> calls;
            p.system.transition.value=[&](double t,const Vector& x,const Vector& u,const Vector& d) {
                calls.push_back({t,x,u,d});
                return one(std::sqrt(x(0))+u(0)+(q?std::sqrt(d(0)):0.));
            };
            p.stage_cost=[](double,const Vector&,const Vector& u,const Vector&) {
                const double r=u(0)-1.;return StageObjectiveEvaluation{.5*r*r,one(0.),one(r)};
            };
            p.terminal_cost=[](double,const Vector&){return ObjectiveEvaluation{0.,one(0.)};};
            NonlinearProgramOptions opts;opts.maximum_iterations=1;
            const auto optimum=solve_scenario_nmpc(p,guess,opts);
            check(optimum.complete() && optimum.optimization.objective==0. && optimum.optimization.iterations==0 &&
                      optimum.optimization.function_evaluations==1 && optimum.first_input() &&
                      *optimum.first_input()==one(1.) && optimum.inputs.size()==static_cast<std::size_t>(count),
                  "Prescribed boundary state and scenario parameters permit a feasible zero-cost optimum");
            const int offset=cold?count*2:0;
            check(calls.size()==static_cast<std::size_t>(offset+8*count),
                  "Three first-node and five later-node numeric evaluations per scenario, plus optional rollout");
            for(int s=0;s<count;++s) {
                check(optimum.states[s]==desired[s] && optimum.inputs[s]==guess.inputs[s],
                      "Independent exact scenario trajectory and shared root input");
                if(cold)for(int k=0;k<2;++k) {
                    const auto& c=calls[2*s+k];
                    check(c.t==2.+k && c.x==desired[s].col(k) && c.u==one(1.) &&
                              c.p==p.scenarios[s].parameters.col(k),"Cold scenario rollout order unchanged");
                }
                const int start=offset+8*s;
                for(int j=0;j<8;++j) {
                    const int k=j<3?0:1;const auto& c=calls[start+j];
                    check(c.t==2.+k && c.p==p.scenarios[s].parameters.col(k) &&
                              (k || c.x==p.initial_state),"Scenario numeric probes hold prescribed coordinates and time");
                }
                check(calls[start].u==one(1.) && calls[start+1].u(0)<1. && calls[start+2].u(0)>1. &&
                          calls[start+3].x==desired[s].col(1) && calls[start+4].x(0)<desired[s](0,1) &&
                          calls[start+5].x(0)>desired[s](0,1) && calls[start+6].u(0)<1. && calls[start+7].u(0)>1.,
                      "Scenario requested input and later state probes preserve their sequence");
            }
        }
    }
    // One shared decision input, two parameter scenarios with unit weights.
    // Reduce the constrained objective to .5*u²+.25*((u-3)²+(u-1)²).
    // Its exact minimizer is u=1, resulting states 1 and 3, objective 1.5.
    ScenarioNmpcProblem p;
    p.initial_state=one(0.);p.horizon=1;p.system={1,1,1,0,1.,{}, {}};
    p.scenarios={{1.,Matrix::Zero(1,1),{0}},{1.,Matrix::Constant(1,1,4.),{0}}};
    bool held=true;
    p.system.transition.value=[&](double,const Vector& x,const Vector& u,const Vector& d) {
        held=held&&x==p.initial_state&&(d==one(0.)||d==one(4.));
        return one(std::sqrt(x(0))+u(0)+std::sqrt(d(0)));};
    p.stage_cost=[](double,const Vector&,const Vector& u,const Vector&){return StageObjectiveEvaluation{.5*u.squaredNorm(),one(0.),u};};
    p.terminal_cost=[](double,const Vector& x){const Vector r=x-one(3.);return ObjectiveEvaluation{.5*r.squaredNorm(),r};};
    NonlinearProgramOptions opts;opts.feasibility_tolerance=1e-8;opts.optimality_tolerance=1e-7;
    const auto optimum=solve_scenario_nmpc(p,{},opts);
    check(optimum.complete() && optimum.first_input() && optimum.optimization.iterations>0 && held,
          "Nonoptimal cold scenario solve uses only requested derivatives");
    near((*optimum.first_input())(0),1.,1e-6,"Independent nonanticipative minimizer");
    near(optimum.states[0](0,1),1.,1e-6,"Independent scenario zero terminal state");
    near(optimum.states[1](0,1),3.,1e-6,"Independent scenario one terminal state");
    near(optimum.optimization.objective,1.5,1e-9,"Independent weighted quadratic objective");
    for(bool joint:{false,true})for(bool invalid_state:{false,true}) {
        const auto invalid=[invalid_state](double,const Vector&,const Vector&,const Vector&){
            const double inf=std::numeric_limits<double>::infinity();
            return ModelJacobian{Matrix::Constant(1,1,invalid_state?inf:1.),Matrix::Ones(1,1),
                                 Matrix::Constant(1,1,invalid_state?1.:inf)};};
        if(joint)p.system.transition.joint=[&](double t,const Vector& x,const Vector& u,const Vector& d){
            return ModelEvaluation{p.system.transition.value(t,x,u,d),invalid(t,x,u,d)};};
        else p.system.transition.jacobian=invalid;
        const auto failed=solve_scenario_nmpc(p,{},opts);
        check(failed.optimization.status==NumericalStatus::numerical_failure,
              "Supplied analytic/joint invalid derivative retains full validation");
        p.system.transition.jacobian={};p.system.transition.joint={};
    }
    // Requested input derivative and later free-state derivative must remain
    // strict even at a point coinciding with the prescribed initial state.
    p.scenarios.resize(1);p.system.transition.value=[](double,const Vector&,const Vector& u,const Vector&){return one(std::sqrt(u(0)));};
    auto failed=solve_scenario_nmpc(p,{},opts);
    check(failed.optimization.status==NumericalStatus::numerical_failure,"Requested first-node input derivative remains strict");
    p.horizon=2;p.scenarios[0].parameters=Matrix::Zero(1,2);p.scenarios[0].groups={0,1};
    p.system.transition.value=[](double,const Vector& x,const Vector& u,const Vector&){return one(std::sqrt(x(0))+u(0));};
    failed=solve_scenario_nmpc(p,{},opts);
    check(failed.optimization.status==NumericalStatus::numerical_failure,"Requested later state derivative remains strict");
}
} // namespace

int main() {
    test_exact(false);
    test_exact(true);
    test_terminal_domain_probe();
    test_tree_validation();
    test_transaction();
    test_warm_weight_and_time_scaling();
    test_representable_affine_time_grid();
    test_prescribed_scenario_derivatives();
}

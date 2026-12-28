#include <control_library/scenario_nmpc.hpp>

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
} // namespace

int main() {
    test_exact(false);
    test_exact(true);
    test_tree_validation();
    test_transaction();
    test_warm_weight_and_time_scaling();
}

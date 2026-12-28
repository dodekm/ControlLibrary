/// @file
/// @brief Finite-scenario nonlinear predictive control with causal recourse.
/// @ingroup cl_control
#pragma once

#include <control_library/differentiable_models.hpp>
#include <control_library/nonlinear_program.hpp>
#include <control_library/multiple_shooting.hpp>

#include <optional>
#include <vector>

namespace control_library {

/// @brief One finite scenario and its information partition.
struct NmpcScenario {
    /// Positive relative probability. Weights are normalized over the supplied scenarios.
    double weight{1.0};
    /// Parameter column k is used during interval k.
    Matrix parameters;
    /// One arbitrary integer information label per interval. Equal labels share the input.
    /// The first labels must agree. Labels cannot distinguish identical parameter histories
    /// or merge scenarios separated at an earlier interval.
    std::vector<int> groups;
};

/// @brief Finite-scenario multiple-shooting problem.
/// @details Parameters from earlier intervals are assumed available when selecting a group.
/// Groups may withhold this information. Bounds on states apply at nodes, path bounds at
/// interval starts and terminal bounds at the final node. The finite tree gives no guarantee
/// for disturbances outside the supplied scenarios.
struct ScenarioNmpcProblem {
    /// Discrete transition model and dimensions of its scenario parameters.
    TimedDiscreteSystem system;
    /// Number of control intervals.
    Eigen::Index horizon{0};
    /// Time of the common initial node.
    double initial_time{0.0};
    /// Fixed initial state shared by all scenarios.
    Vector initial_state;
    /// Finite scenarios and their causal information partitions.
    std::vector<NmpcScenario> scenarios;
    /// Cost and partial derivatives in physical coordinates for the current interval.
    std::function<StageObjectiveEvaluation(double, const Vector&, const Vector&, const Vector&)>
        stage_cost;
    /// Terminal cost and state derivative at the final node.
    std::function<ObjectiveEvaluation(double, const Vector&)> terminal_cost;
    /// Optional path values and Jacobian columns [state,input].
    std::function<ValueJacobian(double, const Vector&, const Vector&, const Vector&)> path;
    Vector path_lower /**< Lower path limits, or empty for no lower side. */,
        path_upper /**< Upper path limits, or empty for no upper side. */;
    /// Optional terminal values and Jacobian columns [state].
    std::function<ValueJacobian(double, const Vector&)> terminal;
    Vector terminal_lower /**< Lower terminal limits, or empty for no lower side. */,
        terminal_upper /**< Upper terminal limits, or empty for no upper side. */;
    Vector input_lower /**< Lower input limits per interval. */,
        input_upper /**< Upper input limits per interval. */;
    Matrix state_lower /**< Lower state limits, one column per node. */,
        state_upper /**< Upper state limits, one column per node. */;
};

/// @brief Optional per-scenario shooting initialization.
/// @details Inputs at shared groups must agree. Empty arrays select a cold rollout.
struct ScenarioNmpcGuess {
    /// State guess per scenario, with one column per node.
    std::vector<Matrix> states;
    /// Input guess per scenario, with one column per interval.
    std::vector<Matrix> inputs;
};

/// @brief Scenario trajectories and local optimization diagnostics.
struct ScenarioNmpcResult {
    /// Candidate node states in scenario order.
    std::vector<Matrix> states;
    /// Candidate held inputs in scenario order.
    std::vector<Matrix> inputs;
    /// Local SQP status and physical-coordinate diagnostics.
    NonlinearProgramResult optimization;
    /// @return True when the local solve succeeded.
    bool complete() const noexcept { return optimization.complete(); }
    /// @return Common first input after a successful solve.
    std::optional<Vector> first_input() const;
};

/// @brief Solve a finite-scenario nonlinear program with shared causal inputs.
/// @param problem Scenario tree, dynamics, costs and bounds.
/// @param guess Optional scenario trajectories with consistent shared inputs.
/// @param options Local SQP settings and work budget.
/// @return Scenario trajectories and local optimization diagnostics.
/// @throws std::invalid_argument If the scenario tree, dimensions, bounds or callbacks are invalid.
ScenarioNmpcResult solve_scenario_nmpc(const ScenarioNmpcProblem& problem,
                                      const ScenarioNmpcGuess& guess = {},
                                      const NonlinearProgramOptions& options = {});

/// @brief Receding-horizon controller that shifts only a successful solution.
class ScenarioNmpc {
  public:
    /// Store the problem template and local solver settings.
    /// @param problem Scenario tree and model template.
    /// @param options Local SQP settings.
    explicit ScenarioNmpc(ScenarioNmpcProblem problem, NonlinearProgramOptions options = {});
    /// Solve from the current state. Failed calls preserve the last accepted warm start.
    /// @param initial_time Time of the current sample.
    /// @param initial_state Observed state shared by the scenarios.
    /// @return Candidate trajectories and local optimization diagnostics.
    /// @throws std::invalid_argument If the state, time or problem data are invalid.
    ScenarioNmpcResult solve(double initial_time, const Vector& initial_state);
    /// Discard the stored warm start.
    void reset() noexcept;
    /// @return Whether a successful solution has been stored.
    bool has_warm_start() const noexcept { return accepted_.has_value(); }

  private:
    ScenarioNmpcProblem problem_;
    NonlinearProgramOptions options_;
    std::optional<ScenarioNmpcResult> accepted_;
    double accepted_time_{};
};
} // namespace control_library

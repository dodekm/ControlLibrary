/// @file
/// @brief Constrained nonlinear multiple shooting and receding-horizon control.
/// @ingroup cl_control

#pragma once

#include <control_library/differentiable_models.hpp>
#include <control_library/nonlinear_program.hpp>

#include <optional>
#include <vector>

namespace control_library {

/// @brief Stage cost and partial derivatives at a sampled state and input.
/// @ingroup cl_control
struct StageObjectiveEvaluation {
    /// Scalar stage cost.
    double value;
    /// Gradient with respect to the state coordinates.
    Vector state_gradient;
    /// Gradient with respect to the input coordinates.
    Vector input_gradient;
};

/// @brief Joint interval transition and stage objective evaluation.
struct ShootingIntervalEvaluation {
    /// State transition and its derivatives at the start of the interval.
    ModelEvaluation transition;
    /// Stage objective and its derivatives at the same operating point.
    StageObjectiveEvaluation cost;
};

namespace detail {

// Reused storage has no accepted-plan semantics. A new solve invalidates cached interval values.
struct ShootingWorkspace {
    std::vector<double> time;
    Vector initial_decision;
    Vector interval_decision;
    std::vector<ShootingIntervalEvaluation> intervals;
};

} // namespace detail

/// @brief Per-row penalties for nonnegative shared constraint slacks.
/// @details Empty vectors mean zero. A row is soft if either nonnegative finite
/// coefficient is positive; its cost is linear*s + 0.5*quadratic*s^2. The same
/// slack relaxes both finite sides of that row.
struct ShootingSlackPenalty {
    Vector linear, quadratic;
};

/// @var ShootingSlackPenalty::linear
/// Coefficient of each slack's linear cost.

/// @var ShootingSlackPenalty::quadratic
/// Coefficient of each slack's squared cost before the factor of one half.

/// @brief Optional two-sided path constraints imposed at the start of each shooting interval.
/// @ingroup cl_control
struct ShootingPathConstraint {
    /// Constraint callback given time, state and input. Its Jacobian columns are ordered [state,
    /// input].
    std::function<ValueJacobian(double, const Vector&, const Vector&)> evaluate;
    /// Lower row limits. Empty means unbounded below.
    Vector lower;
    /// Upper row limits. Empty means unbounded above.
    Vector upper;
    /// Optional per-row slack penalty, applied separately at each shooting interval.
    ShootingSlackPenalty slack;
};

/// @brief Optional terminal constraint evaluated at the final state and time.
struct ShootingTerminalConstraint {
    /// Value and state Jacobian, with one column per state.
    std::function<ValueJacobian(double, const Vector&)> evaluate;
    /// Lower and upper limits; an empty side is unbounded.
    Vector lower, upper;
    /// Optional per-row terminal slack penalty.
    ShootingSlackPenalty slack;
};

/// @var ShootingTerminalConstraint::upper
/// Upper limits for the terminal constraint rows. Empty means unbounded above.

/// @brief Optional componentwise bounds on differences between held inputs.
struct ShootingInputRateConstraint {
    /// Lower and upper limits on input differences; an empty side is unbounded.
    Vector lower, upper;
    /// Previous applied input, or empty to constrain adjacent planned inputs only.
    Vector previous_input;
};

/// @var ShootingInputRateConstraint::upper
/// Upper limits on successive input differences. Empty means unbounded above.

/// @brief Finite-horizon nonlinear program with explicit node states and inputs.
/// @details The dynamics defects constrain each next state to the transition from the preceding
/// state and input.
/// @ingroup cl_control
struct MultipleShootingProblem {
    /// Sampled transition model defining the state, input, and parameter dimensions and sample
    /// interval.
    TimedDiscreteSystem system;
    /// Positive number of shooting intervals.
    Eigen::Index horizon{0};
    /// Start time in the same units as the model sample interval.
    double initial_time{0.};
    /// Fixed state at the initial node.
    Vector initial_state;
    /// Constant model parameters over the horizon.
    Vector parameters;
    /// Cost and derivatives at each interval start, given time, state and input.
    std::function<StageObjectiveEvaluation(double, const Vector&, const Vector&)> stage_cost;
    /// Final cost and state gradient, given terminal time and state.
    std::function<ObjectiveEvaluation(double, const Vector&)> terminal_cost;
    /// Optional constraints at each interval start. Terminal limits can be specified through the
    /// state bounds.
    ShootingPathConstraint path_constraint;
    /// Lower input limits applied at every interval. Empty means unbounded below.
    Vector lower_input;
    /// Upper input limits applied at every interval. Empty means unbounded above.
    Vector upper_input;
    /// Lower state limits with one column per node, including the initial node. Empty omits this
    /// side.
    Matrix lower_state;
    /// Upper state limits with one column per node, including the initial node. Empty omits this
    /// side.
    Matrix upper_state;
    /// Optional final-state constraint, evaluated after path constraints.
    ShootingTerminalConstraint terminal_constraint;
    /// Optional bounds on successive input differences.
    ShootingInputRateConstraint input_rate;
    /// Optional joint transition and stage cost callback. When supplied it replaces
    /// separate transition-Jacobian and stage-cost evaluation during optimization.
    /// The transition value callback is still used for an unprovided initial guess.
    std::function<ShootingIntervalEvaluation(double, const Vector&, const Vector&, const Vector&)>
        interval_evaluation;
};

/// @brief Optional warm start for the input and state decision variables.
/// @ingroup cl_control
struct MultipleShootingGuess {
    /// Input guess with one column per interval. Empty selects zero before bound projection.
    Matrix controls;
    /// State guess with one column per node. The fixed initial state overrides the first column. An
    /// empty matrix selects a propagated guess.
    Matrix states;
};

/// @brief Candidate trajectory and SQP convergence diagnostics.
/// @ingroup cl_control
struct MultipleShootingResult {
    /// Candidate inputs with one column per interval, if a decision was available.
    Matrix controls;
    /// Candidate states with one column per node, including the fixed initial state, if a decision
    /// was available.
    Matrix states;
    /// SQP diagnostics. Check feasibility and status before applying a command.
    /// With soft rows, an original row represents its upper side when present,
    /// otherwise its lower side. Additional lower sides for two-sided soft rows
    /// follow all defect, path, terminal and input-move rows in path-node order,
    /// then terminal-row order. Multipliers use the solver's signed convention.
    NonlinearProgramResult optimization;
    /// Slack per path row and interval; hard rows are zero.
    Matrix path_slack;
    /// Slack per terminal row; hard rows are zero.
    Vector terminal_slack;
    /// @brief Check convergence.
    /// @return True if SQP met its local convergence tolerances.
    bool complete() const noexcept {
        return optimization.complete();
    }
    /// @brief Retrieve a usable command from the optimized plan.
    /// @return A copy of the first command on convergence, or an empty optional.
    std::optional<Vector> first_input() const;
};

/// @brief Solve a constrained nonlinear trajectory problem by direct multiple shooting.
/// @details The method optimizes the sum of stage and terminal costs with dense local SQP. The path
/// callback is evaluated at interval starts.
/// @param problem Timed discrete model, horizon, costs and constraints.
/// @param guess Optional state and input initialization, projected onto node and input limits.
/// @param options Local SQP settings.
/// @return Candidate trajectory and SQP diagnostics. If the fixed initial state violates its node
/// limits, the result reports infeasible.
/// @throws std::invalid_argument If the problem, bounds, guesses, or callback dimensions are
/// invalid.
/// @ingroup cl_control
MultipleShootingResult solve_multiple_shooting(const MultipleShootingProblem& problem,
                                               const MultipleShootingGuess& guess = {},
                                               const NonlinearProgramOptions& options = {});

/// @brief Policy for selecting a command from a one-iteration MPC candidate.
enum class MpcIterationAcceptance { converged_only, feasible_on_iteration_limit };

/// @brief Raw one-iteration plan and command selected by the requested policy.
struct NonlinearMpcIterationResult {
    /// Candidate trajectory and raw SQP status after the bounded iteration.
    MultipleShootingResult plan;
    /// True when the returned finite candidate satisfies sampled constraints to the configured tolerance.
    bool sampled_feasible{false};
    /// Present only when the policy accepts the candidate.
    std::optional<Vector> command;
};

/// @brief Stateful receding-horizon controller that reuses the most recent converged input
/// sequence.
/// @details After success, the warm start shifts by one interval and repeats the final input. A
/// failed solve preserves the previous warm start. At the next scheduled sample, a shifted
/// active-set guess may also seed the first quadratic subproblem.
/// @ingroup cl_control
class NonlinearMpc {
  public:
    /// @brief Store a shooting problem template and solver settings.
    /// @param problem Problem reused at each control step, with initial time and state supplied by
    /// solve().
    /// @param options Local SQP settings.
    explicit NonlinearMpc(MultipleShootingProblem problem, NonlinearProgramOptions options = {});
    /// @brief Plan from the supplied measured or estimated initial state.
    /// @param initial_time Time of the initial node.
    /// @param initial_state Fixed state at that node.
    /// @return Multiple-shooting result with an optional first input. The caller selects the
    /// fallback on failure.
    MultipleShootingResult solve(double initial_time, const Vector& initial_state);
    /// @brief Solve using the explicitly supplied previously applied input for the first move.
    /// @param initial_time Time of the initial node.
    /// @param initial_state Fixed state at that node.
    /// @param previous_input Applied input preceding the first planned move.
    /// @return Candidate trajectory and convergence diagnostics.
    MultipleShootingResult solve(double initial_time, const Vector& initial_state,
                                 const Vector& previous_input);
    /// @brief Attempt at most one SQP update; the raw solver status is retained in the result.
    /// @param initial_time Time of the initial node.
    /// @param initial_state Fixed state at that node.
    /// @param acceptance Policy for accepting a command from the candidate.
    /// @return Candidate plan, sampled feasibility, and any accepted command.
    NonlinearMpcIterationResult solve_iteration(
        double initial_time, const Vector& initial_state,
        MpcIterationAcceptance acceptance = MpcIterationAcceptance::converged_only);
    /// @brief One SQP update using the previously applied input for the first move bound.
    /// @param initial_time Time of the initial node.
    /// @param initial_state Fixed state at that node.
    /// @param previous_input Applied input preceding the first planned move.
    /// @param acceptance Policy for accepting a command from the candidate.
    /// @return Candidate plan, sampled feasibility, and any accepted command.
    NonlinearMpcIterationResult solve_iteration(
        double initial_time, const Vector& initial_state, const Vector& previous_input,
        MpcIterationAcceptance acceptance = MpcIterationAcceptance::converged_only);
    /// @brief Clear the stored warm start.
    void reset() {
        warm_controls_.resize(0, 0);
        warm_states_.resize(0, 0);
        warm_constraint_hint_.resize(0);
        warm_variable_hint_.resize(0);
        warm_time_.reset();
        warm_primal_time_.reset();
    }

  private:
    friend class ContinuousNonlinearMpc;
    friend class TubeNonlinearMpc;
    MultipleShootingResult plan_impl(double initial_time, const Vector& initial_state,
                                    const Vector* previous_input, bool commit);
    void commit_plan(const MultipleShootingResult& result, double initial_time);
    NonlinearMpcIterationResult iteration_impl(double initial_time, const Vector& initial_state,
                                               const Vector* previous_input,
                                               MpcIterationAcceptance acceptance, bool commit);
    MultipleShootingProblem problem_;
    NonlinearProgramOptions options_;
    detail::ShootingWorkspace workspace_;
    Matrix warm_controls_;
    Matrix warm_states_;
    Vector warm_constraint_hint_;
    Vector warm_variable_hint_;
    std::optional<double> warm_time_;
    std::optional<double> warm_primal_time_;
};

} // namespace control_library

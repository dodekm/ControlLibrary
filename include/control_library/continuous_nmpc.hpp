/// @file
/// @brief Constrained multiple shooting for continuous-time ODE models.
/// @ingroup cl_control
#pragma once

#include <control_library/multiple_shooting.hpp>
#include <memory>

namespace control_library {

/// Instantaneous cost and its derivatives at time, state and held input.
using ContinuousRunningCost = std::function<StageObjectiveEvaluation(double, const Vector&, const Vector&)>;

/// Numerical method for a fixed substep of the held-input flow.
enum class HeldInputIntegrator {
    rk4,           ///< Explicit classical fourth-order Runge–Kutta.
    backward_euler ///< Implicit first-order method with damped Newton solves.
};

/// Fixed-step integration method and nonlinear solve controls for an implicit step.
struct HeldInputIntegrationOptions {
    HeldInputIntegrator method{HeldInputIntegrator::rk4}; ///< Method for state and cost integration.
    Eigen::Index maximum_newton_iterations{16}; ///< Nonlinear iteration budget per implicit substep.
    /// Residual tolerance per component, scaled by the maximum of one, its states and increment magnitudes.
    double newton_tolerance{1e-10};
};

/// Integrated state transition and running cost with partial derivatives of both.
struct ContinuousIntervalEvaluation {
    /// Next state and derivatives with respect to the initial state, held input and parameters.
    ModelEvaluation transition;
    /// Integrated running cost and derivatives with respect to the initial state and held input.
    StageObjectiveEvaluation integrated_cost;
};

/// Integrate one positive interval with constant input and parameters. The derivatives
/// differentiate the same RK4 or backward Euler discretization used for state and cost values.
/// @param system Continuous model with time-aware dynamics and first derivatives.
/// @param initial Start time, initial state, held input and fixed parameters.
/// @param duration Positive duration of the hold.
/// @param substeps Number of uniform integration steps.
/// @param running_cost Optional instantaneous cost and partial derivatives. Empty means zero cost.
/// @param options Stepper and implicit solver settings.
/// @return End state, accumulated cost and their derivatives.
ContinuousIntervalEvaluation integrate_held_interval(
    const TimedContinuousSystem& system, const TimedOperatingPoint& initial, double duration,
    Eigen::Index substeps = 4, const ContinuousRunningCost& running_cost = {},
    const HeldInputIntegrationOptions& options = {});

/// Constrained continuous-time control with one zero-order held input per shooting interval.
struct ContinuousShootingProblem {
    TimedContinuousSystem system; ///< Continuous dynamics and first derivatives.
    double sample_time{0.0}; ///< Duration of each zero-order input hold.
    Eigen::Index horizon{0}; ///< Number of holds in the optimization horizon.
    double initial_time{0.0}; ///< Start time used for a one-shot solve.
    Vector initial_state; ///< State fixed at the first shooting node in a one-shot solve.
    Vector parameters; ///< Parameters held fixed across the horizon.
    ContinuousRunningCost running_cost; ///< Instantaneous cost, integrated over each interval.
    std::function<ObjectiveEvaluation(double, const Vector&)> terminal_cost; ///< Cost at the final node.
    /// Checked at shooting starts and at requested interior verification points.
    ShootingPathConstraint path_constraint;
    Vector lower_input; ///< Componentwise lower bound for each held input.
    Vector upper_input; ///< Componentwise upper bound for each held input.
    /// State bounds are imposed at shooting nodes, including the terminal node.
    Matrix lower_state;
    Matrix upper_state; ///< Upper state bounds with one column per shooting node.
    ShootingTerminalConstraint terminal_constraint; ///< Constraint evaluated only at the final node.
    ShootingInputRateConstraint input_rate; ///< Bounds on successive changes in held input.
};

/// Integration grid and optional interior verification settings for the shooting problem.
struct ContinuousShootingOptions {
    /// Number of uniform integration substeps per interval in the optimization.
    Eigen::Index integration_substeps{4};
    /// Independently roll out each accepted interval using this many uniform steps.
    /// Evaluate path constraints at the interior endpoints. Values 0 and 1 disable probes.
    Eigen::Index verification_substeps{0};
    HeldInputIntegrationOptions stepper; ///< Method used for transcription and verification.
};

/// Outcome of the requested observations between shooting nodes.
enum class IntersampleStatus {
    not_checked,          ///< No interior probes were run.
    no_observed_violation, ///< All probes met the requested tolerance.
    violation,            ///< At least one probe exceeded the permitted tolerance.
    numerical_failure     ///< Integration or a path callback failed during verification.
};

/// Observation at finitely many interior times along the ODE rollouts from shooting nodes.
struct IntersampleReport {
    IntersampleStatus status{IntersampleStatus::not_checked}; ///< Outcome of the interior probes.
    Eigen::Index evaluations{0}; ///< Number of evaluated interior probes.
    /// Largest observed violation of the original path limits.
    double maximum_violation{0.0};
    /// Largest observed violation after applying each interval's planned slack.
    double maximum_relaxed_violation{0.0};
};

/// Sampled shooting solution and its separate interior verification report.
struct ContinuousShootingResult {
    MultipleShootingResult plan; ///< Sampled optimization result and physical residuals.
    bool sampled_feasible{false}; ///< Whether shooting constraints met the sampled feasibility tolerance.
    IntersampleReport intersample; ///< Observations along the integrated intervals.
    /// @return True when the solve succeeded and the requested verification accepts the plan.
    bool complete() const noexcept;
    /// @return First held input after sampled convergence and acceptance by the requested probes.
    std::optional<Vector> first_input() const;
};

/// A budget-limited continuous plan and the command accepted by both the policy and probes.
struct ContinuousMpcIterationResult {
    ContinuousShootingResult result; ///< Raw sampled and interior verification outcomes.
    std::optional<Vector> command; ///< First held input if the acceptance policy and probes allow it.
};

/// Transcribe the held-input ODE and integrated running cost to the sampled shooting problem.
/// @param problem Dynamics, costs, bounds and initial conditions.
/// @param guess Optional sampled state and input trajectories.
/// @param solver SQP tolerances and iteration limits.
/// @param integration Transcription and interior verification settings.
/// @return Sampled optimization result and any requested interior observations.
ContinuousShootingResult solve_multiple_shooting(
    const ContinuousShootingProblem& problem, const MultipleShootingGuess& guess = {},
    const NonlinearProgramOptions& solver = {}, const ContinuousShootingOptions& integration = {});

/// Receding-horizon controller for an ODE. Accepted plans commit the sampled solver's warm start.
class ContinuousNonlinearMpc {
  public:
    /// Prepare a reusable controller for the supplied horizon and model.
    /// @param problem Continuous shooting template.
    /// @param solver SQP tolerances and iteration limits.
    /// @param integration Transcription and interior verification settings.
    explicit ContinuousNonlinearMpc(ContinuousShootingProblem problem,
                                    NonlinearProgramOptions solver = {},
                                    ContinuousShootingOptions integration = {});
    /// Solve the sampled problem to the requested tolerance.
    /// @param initial_time Current sample time.
    /// @param initial_state Measured or estimated state at that time.
    /// @return Sampled plan and its separate interior verification outcome.
    ContinuousShootingResult solve(double initial_time, const Vector& initial_state);
    /// Supply the input actually applied immediately before this interval.
    /// @param initial_time Current sample time.
    /// @param initial_state Measured or estimated state at that time.
    /// @param previous_input Applied input used in the first input-move constraint.
    /// @return Sampled plan and its separate interior verification outcome.
    ContinuousShootingResult solve(double initial_time, const Vector& initial_state,
                                   const Vector& previous_input);
    /// Attempt at most one SQP update, with the same intersample policy as a full solve.
    /// @param initial_time Current sample time.
    /// @param initial_state Measured or estimated state at that time.
    /// @param acceptance Policy for a feasible candidate at the iteration limit.
    /// @return Candidate and an optional first input.
    ContinuousMpcIterationResult solve_iteration(
        double initial_time, const Vector& initial_state,
        MpcIterationAcceptance acceptance = MpcIterationAcceptance::converged_only);
    /// Attempt at most one SQP update with an explicit previously applied input.
    /// @param initial_time Current sample time.
    /// @param initial_state Measured or estimated state at that time.
    /// @param previous_input Applied input used in the first input-move constraint.
    /// @param acceptance Policy for a feasible candidate at the iteration limit.
    /// @return Candidate and an optional first input.
    ContinuousMpcIterationResult solve_iteration(
        double initial_time, const Vector& initial_state, const Vector& previous_input,
        MpcIterationAcceptance acceptance = MpcIterationAcceptance::converged_only);
    /// Discard the accepted trajectory and warm-start data.
    void reset();

  private:
    ContinuousShootingResult solve_impl(double initial_time, const Vector& initial_state,
                                       const Vector* previous_input);
    ContinuousMpcIterationResult iteration_impl(double initial_time, const Vector& initial_state,
                                                 const Vector* previous_input, MpcIterationAcceptance acceptance);
    std::shared_ptr<const ContinuousShootingProblem> problem_;
    ContinuousShootingOptions integration_;
    double feasibility_tolerance_;
    NonlinearMpc controller_;
};

} // namespace control_library

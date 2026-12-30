/// @file
/// @brief Output sensitivities for sampled dynamic experiments.
/// @ingroup cl_identification
#pragma once

#include <control_library/differentiable_models.hpp>
#include <control_library/ode.hpp>

namespace control_library {

/// @brief Prescribed times, held inputs and initial condition for an experiment.
struct SampledExperiment {
    /// @brief Finite, strictly increasing sample times including the initial time.
    std::vector<double> times;
    /// @brief State at the first sample.
    Vector initial_state;
    /// @brief Column k is used over the preceding interval and for the measurement at time k.
    Matrix inputs;
    /// @brief Derivative of the initial state with respect to the parameters.
    /// Empty selects a fixed initial state (zero derivative). A value-only
    /// first measurement or first discrete transition then needs numerical
    /// parameter derivatives alone.
    Matrix initial_parameter_jacobian;
};

/// @brief Numerical settings for evaluating a sampled experiment.
struct ExperimentOptions {
    /// @brief Jacobian evaluation settings when sensitivities are requested.
    DifferentiationOptions differentiation;
    /// @brief Continuous integration settings. Leave requested times and events empty for both model types.
    TimedOdeOptions
        integration;
    /// @brief Whether to propagate and record output derivatives with respect to the parameters.
    /// An experiment with no outputs and a numerical value-only dynamics/transition needs
    /// only nominal states; its enabled output Jacobian retains zero rows and q columns.
    /// The continuous case uses the adaptive state-only error norm, as when sensitivities are disabled.
    bool compute_sensitivities{true};
};

/// @brief States, outputs and parameter derivatives for the valid prefix of the schedule.
struct SampledOutputResult {
    /// @brief State columns ordered by sample time.
    Matrix states;
    /// @brief Output columns ordered by sample time.
    Matrix outputs;
    /// @brief Parameter derivative with rows ordered first by sample and then by output channel. Empty when disabled.
    Matrix output_parameter_jacobian;
    /// @brief Completion status. An integration or reported numerical failure returns the valid prefix.
    NumericalStatus status{NumericalStatus::success};
    /// @brief Diagnostic text when the operation reports failure.
    std::string message;
    /// @brief Number of valid samples in the result.
    Eigen::Index completed_samples{0};
    /// @brief Accepted adaptive steps summed across attempted intervals.
    Eigen::Index accepted_steps{0},
        rejected_steps{0}; ///< Rejected adaptive steps summed across attempted intervals.
    /// @brief Report whether the full schedule was evaluated successfully.
    /// @return True when this operation has success status.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Integrate continuous states and sensitivities between the prescribed sample times.
/// State sensitivity obeys @f$\dot S=f_x S+f_p@f$ and output sensitivity is @f$h_x S+h_p@f$.
/// Sample times and held inputs are independent of the parameters.
/// @param model Timed continuous plant with differentiable dynamics and output.
/// @param experiment Sample schedule, inputs and initial data.
/// @param parameters Point at which to evaluate the model and its derivatives.
/// @param options Differentiation and adaptive integration settings.
/// @return Experiment record and numerical diagnostics.
/// @throws std::invalid_argument If the schedule, dimensions or callbacks are invalid.
SampledOutputResult evaluate_sampled_outputs(const TimedContinuousSystem& model,
                                             const SampledExperiment& experiment,
                                             const Vector& parameters,
                                             const ExperimentOptions& options = {});

/// @brief Propagate states and sensitivities on the registered discrete sample grid.
/// The state sensitivity recursion is @f$S_{k+1}=g_x S_k+g_p@f$ and the output derivative at each node is @f$h_x S+h_p@f$.
/// @param model Timed discrete plant with differentiable transition and output.
/// @param experiment Sample schedule, inputs and initial data.
/// @param parameters Point at which to evaluate the model and its derivatives.
/// @param options Differentiation and sensitivity settings.
/// @return Experiment record and numerical diagnostics.
/// @throws std::invalid_argument If the schedule, dimensions or callbacks are invalid.
SampledOutputResult evaluate_sampled_outputs(const TimedDiscreteSystem& model,
                                             const SampledExperiment& experiment,
                                             const Vector& parameters,
                                             const ExperimentOptions& options = {});

} // namespace control_library

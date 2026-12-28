/// @file
/// @brief Sampled nonlinear tube MPC for infinity-norm contractive plants.
/// @ingroup cl_control

#pragma once

#include <control_library/multiple_shooting.hpp>

namespace control_library {

/// @brief Bound the sampled ancillary error contraction for g(x,u)=A*x+B*u+h(x).
/// @details The supplied Lipschitz bound for h must hold in the infinity norm
/// throughout the model domain, including the line segments between paired states.
/// The returned bound covers ||A-BK||_inf + L for u=v-K(x-z).
/// @param A Linear state part of the sampled transition.
/// @param B Linear input part of the sampled transition.
/// @param gain Ancillary gain K in u=v-K(x-z).
/// @param state_residual_lipschitz Certified infinity-norm Lipschitz constant of h.
/// @return Conservative sampled contraction bound.
/// @throws std::invalid_argument If the matrices or Lipschitz bound are malformed.
/// @throws std::overflow_error If the conservative bound is not representable.
double affine_input_contraction_bound(const Matrix& A, const Matrix& B, const Matrix& gain,
                                     double state_residual_lipschitz);

/// @brief Outcome of a sampled nonlinear tube MPC update.
struct TubeNonlinearMpcResult {
    /// Nominal optimization result, distinct from the checked transition rollout.
    MultipleShootingResult plan;
    /// Nominal rollout re-evaluated with the plant transition at every predicted node.
    Matrix verified_nominal_states;
    /// Measured state minus the current nominal center.
    Vector error;
    /// Measured state minus the prediction after the last returned command, if available.
    std::optional<Vector> disturbance;
    /// Verified applied input, present only on success.
    std::optional<Vector> command;
    /// Preparation, time, disturbance, optimizer, or rollout outcome.
    NumericalStatus status{NumericalStatus::numerical_failure};

    /// @return True when a verified command is available.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/// @brief Prepared nonlinear MPC in an infinity-norm disturbance tube.
/// @details The sampled plant obeys x[k+1]=g(t[k],x[k],u[k],parameters)+w[k].
/// A user-supplied certificate must bound
/// ||g(t,x,v-K(x-z),p)-g(t,z,v,p)||_inf <= rho*||x-z||_inf
/// throughout the relevant domain with the same held-input transition, fixed parameters,
/// and sampled times. Disturbance is additive and componentwise bounded.
/// The controller checks hard state and input boxes at sampled nodes only.
/// The tube neither checks intersample states nor establishes recursive feasibility.
/// Callbacks must describe a deterministic transition and cost. On failure,
/// retry at the same sample or reset before re-synchronizing with an advanced plant.
class TubeNonlinearMpc {
  public:
    /// @brief Prepare a nominal planner with tightened hard input and state boxes.
    /// @param problem Sampled shooting template. Time and initial state are supplied by update.
    /// Path, terminal, rate, slack, and joint interval overrides are outside this box-only method.
    /// @param gain Ancillary gain K applied as u=v-K(x-z).
    /// @param disturbance_half_width Finite nonnegative half-widths of the additive disturbance.
    /// @param contraction_bound Certified infinity-norm contraction in [0,1).
    /// @param options Nominal SQP settings.
    /// @throws std::invalid_argument If the model or settings are malformed.
    TubeNonlinearMpc(MultipleShootingProblem problem, Matrix gain, Vector disturbance_half_width,
                     double contraction_bound, NonlinearProgramOptions options = {});

    /// @brief Plan at the current measured sample and commit only after successful verification.
    /// @param time Finite current sample time, one sample period after the last accepted update.
    /// @param measurement Finite observed state after the last returned command has acted.
    /// @return The verified command on success and the nominal solve and rollout diagnostics.
    /// @throws std::invalid_argument If the sample time or measurement data are malformed.
    TubeNonlinearMpcResult update(double time, const Vector& measurement);

    /// Discard the stored center, prediction and sample time.
    void reset() noexcept;
    /// @return Preparation status for the tightened nominal problem.
    NumericalStatus preparation_status() const noexcept { return preparation_status_; }
    /// @return User-supplied certified contraction bound.
    double contraction_bound() const noexcept { return contraction_bound_; }
    /// @return Conservative invariant radius in the infinity norm.
    double state_radius() const noexcept { return radius_; }
    /// @return Input tightening from the ancillary feedback and tube radius.
    const Vector& input_margin() const noexcept { return input_margin_; }
    /// @return Stored nominal center at the next sample, if initialized.
    const std::optional<Vector>& nominal_state() const noexcept { return nominal_state_; }
    /// @return Expected time of the next update, if initialized.
    const std::optional<double>& next_time() const noexcept { return next_time_; }

  private:
    TimedDiscreteSystem system_;
    Vector parameters_;
    Matrix gain_;
    Vector disturbance_half_width_;
    double contraction_bound_;
    double radius_{};
    Vector input_margin_, lower_input_, upper_input_;
    Matrix lower_state_, upper_state_, tightened_lower_state_, tightened_upper_state_;
    Vector tightened_lower_input_, tightened_upper_input_;
    NumericalStatus preparation_status_{NumericalStatus::numerical_failure};
    std::optional<NonlinearMpc> planner_;
    std::optional<Vector> nominal_state_, predicted_measurement_;
    std::optional<double> next_time_;
};

} // namespace control_library

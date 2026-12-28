/// @file
/// @brief Tube-based predictive regulation for a discrete linear plant with bounded disturbance.
/// @ingroup cl_control

#pragma once

#include <control_library/modeling.hpp>
#include <control_library/parametric_quadratic_program.hpp>

#include <optional>
#include <variant>

namespace control_library {

/// @brief Offline tube and nominal QP preparation controls.
struct TubeLinearMpcOptions {
    /// Maximum number of closed-loop powers examined when preparing the invariant tube.
    Eigen::Index max_tube_terms{256};
    /// Stop the power search at or below this contraction. If the budget is exhausted,
    /// a previously verified strict contraction can still be used.
    double target_tail_contraction{0.25};
    /// Settings for the prepared online nominal planner.
    QuadraticProgramOptions online;
    /// Select offline explicit nominal MPC when supplied.
    std::optional<ParametricQuadraticProgramOptions> explicit_solver;
};

/// @brief Outcome of a sampled tube MPC update.
struct TubeLinearMpcResult {
    /// Nominal trajectory, in columns, from its current center through the terminal center.
    Matrix nominal_states;
    /// Nominal inputs in columns over the planning horizon.
    Matrix nominal_inputs;
    /// Measured state minus the current nominal center.
    Vector error;
    /// Measured state minus the last predicted measured state, if a prediction exists.
    std::optional<Vector> disturbance;
    /// Applied input, present only for a successful update.
    std::optional<Vector> command;
    /// Selected region when the explicit nominal planner finds a candidate.
    std::optional<std::size_t> region_index;
    /// Tube preparation, disturbance check, or nominal planning outcome.
    NumericalStatus status{NumericalStatus::numerical_failure};

    /// @return True when a verified command is available.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Stateful linear tube MPC with an online or explicit nominal planner.
///
/// The plant obeys x[k+1] = A*x[k] + B*u[k] + w[k]. The command is
/// u[k] = v[k] + feedback*(x[k] - z[k]), where z is the nominal center and v
/// is the first nominal input. The first successful update after construction
/// or reset initializes z to the measurement. Each successful update advances
/// z and predicts the next measurement using the returned input. Call once per
/// sample and apply that input before the next update.
///
/// The tube protects the state and input bounds under the disturbance model,
/// conditional on successful nominal plans. Optional state bounds are checked
/// on the current measurement and tightened for prediction steps 1 through N.
/// The finite horizon uses a terminal cost. A terminal invariant set and a
/// recursive feasibility or closed-loop stability certificate are separate.
class TubeLinearMpc {
  public:
    /// @brief Prepare an outer invariant tube and a nominal regulation problem.
    /// @param model Discrete-time, full-state plant model.
    /// @param state_weight Positive semidefinite nominal stage state penalty.
    /// @param input_weight Positive definite nominal stage input penalty.
    /// @param terminal_weight Positive semidefinite nominal terminal state penalty.
    /// @param horizon Number of nominal input moves, greater than zero.
    /// @param input_lower Lower physical input bounds, one entry per input.
    /// @param input_upper Upper physical input bounds, one entry per input.
    /// @param feedback Signed ancillary feedback with Schur-stable A + B*feedback.
    /// @param disturbance_half_width Nonnegative half-widths of the centered disturbance box.
    /// @param state_lower Lower physical state bounds, or empty with state_upper.
    /// @param state_upper Upper physical state bounds. Use infinite entries for absent sides.
    /// @param options Tube search, nominal solver, and numerical settings.
    /// @throws std::invalid_argument If the inputs are malformed.
    TubeLinearMpc(DiscreteStateSpace model, Matrix state_weight, Matrix input_weight,
                  Matrix terminal_weight, Eigen::Index horizon, Vector input_lower,
                  Vector input_upper, Matrix feedback, Vector disturbance_half_width,
                  Vector state_lower = {}, Vector state_upper = {},
                  TubeLinearMpcOptions options = {});

    /// @brief Compute a command and advance the controller after a successful solve.
    /// @param measurement Finite current plant state, after the last returned input has acted.
    /// @return Command and diagnostics. Failure preserves the current controller state.
    /// @throws std::invalid_argument If the measurement dimensions or values are invalid.
    TubeLinearMpcResult update(const Vector& measurement);

    /// Forget the stored center, measurement prediction, and nominal warm start.
    void reset() noexcept;
    /// @return The stored nominal center for the next update, if initialized.
    const std::optional<Vector>& nominal_state() const noexcept {
        return nominal_state_;
    }
    /// @return Computed generators before roundoff padding of margins. There is one column
    /// per structurally reachable disturbance axis for each term, in state order within a term.
    const Matrix& tube_generators() const noexcept {
        return prepared_.generators;
    }
    /// @return The box half-width used in the invariant-tube construction.
    const Vector& tube_disturbance_half_width() const noexcept {
        return prepared_.design_width;
    }
    /// @return State support bounds used to tighten the nominal constraints.
    const Vector& state_margin() const noexcept {
        return prepared_.state_margin;
    }
    /// @return Input support bounds of the ancillary feedback used for tightening.
    const Vector& input_margin() const noexcept {
        return prepared_.input_margin;
    }
    /// @return The number of disturbance powers used in the verified tube.
    Eigen::Index tube_terms() const noexcept {
        return prepared_.terms;
    }
    /// @return An upper bound on contraction of the selected closed-loop power.
    double tube_contraction() const noexcept {
        return prepared_.contraction;
    }
    /// @return Tube and nominal preparation status. A partially enumerated explicit policy may
    /// still cover a query.
    NumericalStatus preparation_status() const noexcept {
        return prepared_.status;
    }
    /// @return The number of nominal input moves.
    Eigen::Index horizon() const noexcept {
        return horizon_;
    }
    /// @return The plant sample period in seconds.
    double sample_time() const noexcept {
        return model_.sample_time;
    }

  private:
    struct Prepared {
        Matrix generators;
        Vector design_width, state_margin, input_margin;
        Vector state_lower, state_upper, input_lower, input_upper;
        Eigen::Index terms{};
        double contraction{};
        NumericalStatus status{NumericalStatus::numerical_failure};
        std::variant<std::monostate, PreparedParametricQuadraticProgram,
                     ExplicitParametricQuadraticProgram>
            nominal;
    };

    Prepared prepare(const TubeLinearMpcOptions& options) const;

    DiscreteStateSpace model_;
    Matrix state_weight_, input_weight_, terminal_weight_;
    Eigen::Index horizon_;
    Vector input_lower_, input_upper_, state_lower_, state_upper_;
    Matrix feedback_;
    Vector disturbance_half_width_;
    Prepared prepared_;
    std::optional<Vector> nominal_state_, predicted_measurement_;
    Vector warm_start_;
};

} // namespace control_library

/// @file
/// @brief Explicit linear MPC by multiparametric quadratic programming.
/// @ingroup cl_control

#pragma once

#include <control_library/mpc.hpp>
#include <control_library/parametric_quadratic_program.hpp>

#include <utility>

namespace control_library {

/// @brief Result of evaluating the explicit control law at an initial state.
struct ExplicitLinearMpcResult {
    /// @brief Predicted state sequence in columns, including x[0] and x[N].
    Matrix states;
    /// @brief Held input sequence in columns for stages 0 through N-1.
    Matrix inputs;
    /// @brief First input present only for a verified successful plan.
    std::optional<Vector> command;
    /// @brief Status of the region evaluation and model rollout.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// @brief Index of the selected prepared region when available.
    std::optional<std::size_t> region_index;
    /// @brief Half-quadratic cost of the successful trajectory.
    double objective{};
    /// @brief Check whether the explicit evaluation succeeded.
    /// @return True when a verified command is available.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Prepared piecewise-affine model predictive state regulation.
///
/// Uses the same stage and terminal cost as LinearMpc. Bounds on state apply from x[1] through
/// x[N]. Region candidates are also checked in the rolled-out physical state and input
/// coordinates, using the configured tolerance with unit floor one and no condensed-row scaling.
/// Offline active-set enumeration can grow combinatorially, so the method is intended for
/// small problems.
class ExplicitLinearMpc {
  public:
    /// @brief Condense the fixed optimization problem and enumerate candidate regions.
    /// @param model Discrete-time regulation model.
    /// @param state_weight Symmetric positive semidefinite stage state penalty.
    /// @param input_weight Symmetric positive definite stage input penalty.
    /// @param terminal_weight Symmetric positive semidefinite terminal state penalty.
    /// @param horizon Positive number of control moves.
    /// @param input_lower Lower command bounds, one entry per input.
    /// @param input_upper Upper command bounds, one entry per input.
    /// @param state_lower Lower predicted-state bounds. Leave both state-bound vectors empty to
    /// omit state constraints.
    /// @param state_upper Upper predicted-state bounds. Use infinite components for unbounded
    /// sides.
    /// @param options Region enumeration and verification settings.
    ExplicitLinearMpc(DiscreteStateSpace model, Matrix state_weight, Matrix input_weight,
                      Matrix terminal_weight, Eigen::Index horizon, Vector input_lower,
                      Vector input_upper, Vector state_lower = {}, Vector state_upper = {},
                      ParametricQuadraticProgramOptions options = {});

    /// @brief Evaluate the prepared law and verify the resulting region solution.
    /// @param state Finite current state in the model coordinates.
    /// @return Plan and its command when verification succeeds. Even with incomplete offline
    /// enumeration, a covered point can obtain a verified plan.
    ExplicitLinearMpcResult plan(const Vector& state) const;
    /// @brief Access the prepared regions.
    /// @return Reference to the stored regions, valid during this controller’s lifetime.
    const std::vector<ParametricQuadraticRegion>& regions() const noexcept;
    /// @brief Inspect the offline solution process.
    /// @return Termination status of region enumeration.
    NumericalStatus preparation_status() const noexcept;
    /// @brief Inspect the effort of region enumeration.
    /// @return Number of active sets considered during preparation.
    std::size_t active_sets_examined() const noexcept;
    /// @brief Access the planning horizon.
    /// @return Number of input moves per plan.
    Eigen::Index horizon() const noexcept {
        return horizon_;
    }
    /// @brief Access the discrete plant timing.
    /// @return Plant sample period in seconds.
    double sample_time() const noexcept {
        return model_.sample_time;
    }

  private:
    struct Prepared {
        ExplicitParametricQuadraticProgram qp;
        explicit Prepared(ExplicitParametricQuadraticProgram solver) : qp(std::move(solver)) {}
    };

    static Prepared prepare(const DiscreteStateSpace&, const Matrix&, const Matrix&, const Matrix&,
                            Eigen::Index, const Vector&, const Vector&, const Vector&,
                            const Vector&, const ParametricQuadraticProgramOptions&);

    DiscreteStateSpace model_;
    Matrix state_weight_, input_weight_, terminal_weight_;
    detail::LinearCostRoundoff cost_roundoff_;
    Eigen::Index horizon_;
    Prepared prepared_;
    Vector input_lower_, input_upper_, state_lower_, state_upper_;
    double feasibility_tolerance_;
};

}

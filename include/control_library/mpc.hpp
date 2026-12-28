/// @file
/// @brief Prepared linear MPC with hard input bounds.
/// @ingroup cl_control

#pragma once

#include <control_library/modeling.hpp>
#include <control_library/optimization.hpp>
#include <array>
#include <optional>

namespace control_library {
namespace detail {

struct LinearCostRoundoff {
    std::array<double, 3> maximum_weights{};
    double roundoff{};
    double fast_cost_floor{};
};

} // namespace detail

/// @brief Candidate predicted trajectory and convergence diagnostics from a linear MPC solve.
struct LinearQuadraticTrajectory {
    /// @brief State sequence with x[k] in column k, including the terminal state.
    Matrix states;
    /// @brief Input held at step k in column k.
    Matrix inputs;
    /// @brief Planning status. Check it before applying any candidate input.
    NumericalStatus status;
    /// @brief Number of box-quadratic solver iterations.
    int iterations;
    /// @brief Half-quadratic cost of the predicted trajectory.
    double objective;
    /// @brief Solver stationarity diagnostic for the condensed box problem.
    double projected_gradient_norm;

    /// @brief Access the first command after a successful solve.
    /// @return Copy of the first command or an empty optional if the solve failed or there is no
    /// input column.
    std::optional<Vector> first_input() const;
};

/// @brief Prepared dense linear predictive state regulation in the supplied coordinates.
///
/// The objective is half the sum of stage state and input quadratics and the terminal state
/// quadratic. The model predicts held inputs and imposes hard input bounds at each stage. The class
/// leaves actuator updates and failure handling to the caller.
class LinearMpc {
  public:
    /// @brief Prepare a time-invariant condensed QP for repeated control updates.
    /// @param model Discrete-time regulation model.
    /// @param state_weight Symmetric positive semidefinite stage state penalty.
    /// @param input_weight Symmetric positive definite stage input penalty.
    /// @param terminal_weight Symmetric positive semidefinite terminal state penalty.
    /// @param horizon Positive number of control moves.
    /// @param input_lower Lower command bounds, one entry per input.
    /// @param input_upper Upper command bounds, one entry per input.
    LinearMpc(DiscreteStateSpace model, Matrix state_weight, Matrix input_weight,
              Matrix terminal_weight, Eigen::Index horizon, Vector input_lower, Vector input_upper);

    /// @brief Solve one constrained plan from the measured or estimated initial state.
    /// @param state Finite current state in the model coordinates.
    /// @param initial Optional initial guess with all horizon inputs stacked in time order.
    /// @param options Box-quadratic solver options for this call.
    /// @return Candidate trajectories and solver diagnostics. Use first_input() on the result to
    /// gate application of a command.
    LinearQuadraticTrajectory plan(const Vector& state, const Vector& initial = {},
                                   const BoxQuadraticOptions& options = {}) const;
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
        Matrix gradient_map;
        BoxQuadraticSolver solver;
    };

    static Prepared prepare(const DiscreteStateSpace& model, const Matrix& state_weight,
                            const Matrix& input_weight, const Matrix& terminal_weight,
                            Eigen::Index horizon, const Vector& lower, const Vector& upper);

    DiscreteStateSpace model_;
    Matrix state_weight_;
    Matrix input_weight_;
    Matrix terminal_weight_;
    detail::LinearCostRoundoff cost_roundoff_;
    Eigen::Index horizon_;
    Prepared problem_;
};

}

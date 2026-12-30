/// @file
/// @brief Bounded steady-state selection for affine discrete systems.
/// @ingroup cl_control

#pragma once

#include <control_library/modeling.hpp>
#include <control_library/quadratic_program.hpp>

#include <limits>
#include <optional>

namespace control_library {

/// @struct SteadyStateBounds
/// @brief Bounds in physical coordinates for equilibrium states, inputs and outputs.
///
/// An empty side imposes no bound. Supply infinities to leave individual components unbounded.

/// @var SteadyStateBounds::state_lower
/// Lower bound for each equilibrium state component.

/// @var SteadyStateBounds::state_upper
/// Upper bound for each equilibrium state component.

/// @var SteadyStateBounds::input_lower
/// Lower bound for each equilibrium input component.

/// @var SteadyStateBounds::input_upper
/// Upper bound for each equilibrium input component.

/// @var SteadyStateBounds::output_lower
/// Lower bound for each equilibrium output component.

/// @var SteadyStateBounds::output_upper
/// Upper bound for each equilibrium output component.
struct SteadyStateBounds {
    Vector state_lower, state_upper;
    Vector input_lower, input_upper;
    Vector output_lower, output_upper;
};

/// @enum SteadyStateTargetMode
/// @brief Specifies how to use the desired output in the equilibrium optimization.

/// @var SteadyStateTargetMode::nearest
/// Minimize weighted output tracking error subject to the supplied bounds.

/// @var SteadyStateTargetMode::exact
/// Enforce the desired output as an equality.
enum class SteadyStateTargetMode { nearest, exact };

/// @brief Per-solve reference, disturbance offsets and input preference.
struct SteadyStateTargetRequest {
    /// @brief Desired physical output.
    Vector reference;
    /// @brief Offset added to Ax + Bu in each update. Empty means zero.
    Vector state_offset;
    /// @brief Offset added to Cx + Du. Empty means zero.
    Vector output_offset;
    /// @brief Center of the input penalty. Empty means zero.
    Vector preferred_input;
    /// @brief Select a nearest or exact output target.
    SteadyStateTargetMode mode{SteadyStateTargetMode::nearest};
};

/// @brief Equilibrium candidate and solver diagnostics.
struct SteadyStateTargetResult {
    /// @brief Equilibrium state, input and output available only on success.
    std::optional<OperatingPoint> target;
    /// @brief Equilibrium solve and verification status.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// @brief Number of QP iterations.
    std::size_t iterations{0};
    /// @brief Infinity norm of the physical equilibrium defect, evaluated in the equivalent
    /// balance form (I-A)x - Bu - state_offset, using the original represented
    /// terms rather than a rounded I-A matrix; uncertain products use exact sums.
    double equilibrium_residual{std::numeric_limits<double>::infinity()};
    /// @brief Infinity norm of the output deviation from the requested reference,
    /// accumulated before physical output rounding.
    double output_error{std::numeric_limits<double>::infinity()};
    /// @brief Check acceptance of the equilibrium solve.
    /// @return True if a verified target is available.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Prepare a quadratic program for repeated affine equilibrium selection.
///
/// Minimizes half the weighted squared error in output plus half the weighted squared deviation
/// from the preferred input. In exact mode the output must also match the reference. Only
/// equilibrium bounds are enforced. The result gives no transient feasibility or stability
/// guarantee.
class PreparedSteadyStateTarget {
  public:
    /// @brief Build and factor the QP for a fixed plant and weights.
    /// @param model Discrete-time linear plant. An autonomous model (zero input columns in B
    /// and D) is supported; all input-specific vectors must be empty.
    /// @param output_weights Nonnegative diagonal entries of the output penalty.
    /// @param bounds Bounds on equilibrium state, input and output.
    /// @param input_weights Nonnegative diagonal entries of the input penalty. Empty selects no
    /// penalty.
    /// @param options Options for the prepared quadratic program.
    PreparedSteadyStateTarget(DiscreteStateSpace model, Vector output_weights,
                              SteadyStateBounds bounds = {}, Vector input_weights = {},
                              QuadraticProgramOptions options = {});

    /// @brief Solve for an equilibrium using the existing factorization.
    /// @param request Reference, offsets, mode and preferred input for this solve.
    /// @return Solver status and an equilibrium when it passes verification.
    /// @throws std::invalid_argument If the request dimensions, data or mode are invalid.
    SteadyStateTargetResult solve(const SteadyStateTargetRequest& request) const;

  private:
    struct PreparedProblem {
        Vector physical_lower, physical_upper;
        Vector lower, upper;
        PreparedQuadraticProgram qp;
    };

    static PreparedProblem prepare(const DiscreteStateSpace& model, const Vector& output_weights,
                                   const Vector& input_weights, const SteadyStateBounds& bounds,
                                   const QuadraticProgramOptions& options);

    DiscreteStateSpace model_;
    Vector output_weights_, input_weights_;
    QuadraticProgramOptions options_;
    PreparedProblem problem_;
};

}

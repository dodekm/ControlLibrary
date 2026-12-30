/// @file
/// @brief Dense log-determinant barrier solver for affine semidefinite programs.
/// @ingroup cl_optimization

#pragma once

#include <control_library/types.hpp>

#include <string>
#include <vector>

namespace control_library {

/// @brief One affine symmetric matrix inequality \f$F_0+\sum_j x_j F_j\succeq 0\f$.
/// @ingroup cl_optimization
struct SemidefiniteBlock {
    /// Finite symmetric constant term.
    Matrix constant;
    /// Finite symmetric coefficient matrices with the same shape as the constant term, one per
    /// variable.
    std::vector<Matrix> coefficients;
};

/// @brief Linear objective over one or more affine semidefinite blocks.
/// @ingroup cl_optimization
struct SemidefiniteProgram {
    /// Finite linear objective coefficients. Their dot product with the decision is minimized.
    Vector objective;
    /// Nonempty list of blocks that must be positive semidefinite.
    std::vector<SemidefiniteBlock> blocks;
};

/// @brief Barrier growth, convergence thresholds, and budgets.
/// @ingroup cl_optimization
struct SemidefiniteProgramOptions {
    /// Positive initial objective multiplier in the barrier problem.
    double initial_barrier_parameter{1.0};
    /// Factor greater than one by which the objective multiplier increases.
    double barrier_growth{10.0};
    /// Target central-path gap estimate.
    double duality_gap_tolerance{1e-7};
    /// Centering tolerance applied to half the squared Newton decrement.
    double newton_decrement_tolerance{1e-10};
    /// Maximum Newton iterations per barrier stage.
    int max_newton_iterations{100};
    /// Maximum number of barrier stages.
    int max_outer_iterations{30};
};

/// @brief Final interior iterate and convergence diagnostics.
/// @ingroup cl_optimization
struct SemidefiniteProgramResult {
    /// Final accepted decision vector.
    Vector solution;
    /// Convergence, iteration exhaustion, or numerical failure.
    NumericalStatus status{NumericalStatus::success};
    /// Count of Newton iterations across barrier stages.
    int iterations{};
    /// Linear objective evaluated at the returned decision.
    double objective{};
    /// Smallest eigenvalue over all evaluated LMI blocks.
    double minimum_eigenvalue{};
    /// Barrier degree divided by the last centered objective multiplier. This is a gap bound on the
    /// exact central path.
    double barrier_gap_bound{};
    /// Final Newton decrement, which measures centering error.
    double centrality_residual{};
    /// Human-readable termination reason.
    std::string message;
    /// @brief Check convergence.
    /// @return True if the barrier and numerical checks met their targets.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Minimize a linear objective with dense log-determinant path following.
/// @details The method requires a strictly feasible start and a numerically nonsingular barrier
/// Hessian. Severely cancelling affine cells are replayed from exact represented binary
/// products before the initial/interior/final checks. An out-of-range or nonrepresentable subnormal replay is unresolved.
/// This method provides no phase-I procedure, dual matrices, or general infeasibility certificate.
/// @param problem Objective coefficients and affine matrix blocks.
/// @param strict_initial Finite decision vector making every block positive definite.
/// @param options Barrier, centering, and iteration settings.
/// @return Last accepted interior point and diagnostics. Inspect both centering and the minimum
/// block eigenvalue.
/// @throws std::invalid_argument If data or settings are malformed or the initial point is outside
/// the strict interior.
/// @ingroup cl_optimization
SemidefiniteProgramResult
solve_semidefinite_program(const SemidefiniteProgram& problem, const Vector& strict_initial,
                           const SemidefiniteProgramOptions& options = {});

} // namespace control_library

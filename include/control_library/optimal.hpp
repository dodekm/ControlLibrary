/// @file
/// @brief Continuous and discrete Riccati equations and finite-horizon linear quadratic design.
/// @ingroup cl_control

#pragma once

#include <control_library/modeling.hpp>

#include <string>
#include <vector>

namespace control_library {

/// @brief Stopping criteria for the discrete algebraic Riccati equation.
struct RiccatiOptions {
    /// @brief Positive cap on total structure-preserving doubling iterations,
    /// including any numerical cost-unit fallback.
    Eigen::Index maximum_iterations{10000};
    /// @brief Positive relative tolerance for successive Riccati iterates.
    double tolerance{1e-11};
};
/// @brief Infinite-horizon state feedback and numerical diagnostics.
struct LqrResult {
    /// @brief State feedback gain with sign convention u = -Kx.
    Matrix K;
    /// @brief Riccati value matrix defining the quadratic state cost to go.
    Matrix P;
    /// @brief Outcome after checking convergence, residual and stabilizing feedback as appropriate.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// @brief Number of completed Riccati iterations or one completed CARE solve.
    Eigen::Index iterations{0};
    /// @brief Scaled residual norm of the algebraic Riccati equation when evaluated.
    /// A discrete coordinate-unit fallback reports the residual in the solved
    /// coordinates, with the returned value and gain mapped reversibly.
    double residual{0.0};
    /// @brief For CARE, minimum absolute real part of a Hamiltonian eigenvalue divided by max(1,
    /// its matrix norm), in the common cost units used for the solve (dyadically normalized when
    /// exactly representable).
    double separation{0.0};
    /// @brief Diagnostic information accompanying the status.
    std::string message;
    /// @brief Check the LQR design status.
    /// @return True if the solver accepted a stabilizing solution.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Solve the continuous algebraic Riccati equation from the stable Hamiltonian subspace.
///
/// The Hamiltonian must be separated from the imaginary axis. Inspect the reported spectral
/// separation when the problem is nearly marginal. Common cost units may be normalized
/// by a reversible power of two; the value matrix is returned in the original units.
/// @param model Continuous-time linear dynamics.
/// @param Q Symmetric state cost with positive semidefinite Schur complement Q - N R^(-1) N^T.
/// @param R Symmetric positive definite control cost.
/// @param N State-input cross weight in x^T Q x + 2 x^T N u + u^T R u. Empty selects zero.
/// @return Riccati solution and closed-loop diagnostics. Check complete() before applying the gain.
LqrResult care(const ContinuousStateSpace& model, const Matrix& Q, const Matrix& R,
               const Matrix& N = Matrix());

/// @brief Discrete Riccati sequence in forward time order.
struct FiniteHorizonLqrResult {
    /// @brief Gain at each decision stage k, used in u[k] = -K[k] x[k] - feedforward[k].
    std::vector<Matrix> K;
    /// @brief Quadratic value terms at each stage and the terminal point.
    std::vector<Matrix> P;
    /// @brief Tracking offsets for the gain law. Empty for pure regulation.
    std::vector<Vector> feedforward;
};
/// @brief Solve unconstrained discrete finite-horizon quadratic state regulation by backward
/// recursion.
/// @note Exceptional one-state/one-input stages use scaled exact product sums
/// when the effective scalar Hessian or policy terms suffer range loss or
/// substantial cancellation. Physical outputs must remain numerically resolved.
/// @param model Discrete-time state-space dynamics.
/// @param Q Symmetric per-stage state weight.
/// @param R Symmetric per-stage input weight. The effective stage input Hessian must be positive
/// definite.
/// @param terminal_cost Symmetric terminal state weight.
/// @param horizon Nonnegative number of control moves.
/// @param N State-input cross weight in 2*x^T*N*u. Empty means zero.
/// @return Horizon-sized gain sequence plus horizon+1 Riccati matrices.
/// @throws std::runtime_error If a stage solve fails.
FiniteHorizonLqrResult finite_horizon_dlqr(const DiscreteStateSpace& model, const Matrix& Q,
                                           const Matrix& R, const Matrix& terminal_cost,
                                           Eigen::Index horizon, const Matrix& N = Matrix());

/// @struct FiniteHorizonTrackingProblem
/// @brief Linear time-varying dynamics and quadratic tracking costs over a fixed horizon.
///
/// Dynamics at stage k are A[k]*x[k] + B[k]*u[k] + affine[k]. Cost penalizes deviation from
/// state_reference and input_reference, including the N cross term. Optional arrays can be left
/// empty to select zero for every stage. An autonomous stage has B[k] of shape n-by-0,
/// R[k] of shape 0-by-0, N[k] of shape n-by-0 if supplied, and an empty input_reference[k].
/// Its gain has shape 0-by-n and its feedforward vector is empty.

/// @var FiniteHorizonTrackingProblem::A
/// State-transition matrix at each stage.

/// @var FiniteHorizonTrackingProblem::B
/// Input matrix at each stage.

/// @var FiniteHorizonTrackingProblem::Q
/// Symmetric state error weight at each stage.

/// @var FiniteHorizonTrackingProblem::R
/// Symmetric input deviation weight at each stage.

/// @var FiniteHorizonTrackingProblem::N
/// Optional state-input cross weight at each stage.

/// @var FiniteHorizonTrackingProblem::affine
/// Optional dynamics offset at each stage.

/// @var FiniteHorizonTrackingProblem::state_reference
/// Optional desired state at each stage.

/// @var FiniteHorizonTrackingProblem::input_reference
/// Optional nominal input at each stage.
struct FiniteHorizonTrackingProblem {
    std::vector<Matrix> A, B, Q, R, N;
    std::vector<Vector> affine, state_reference, input_reference;
    /// @brief Symmetric terminal state deviation weight.
    Matrix terminal_cost;
    /// @brief Terminal reference state. Empty means zero.
    Vector terminal_state_reference;
};
/// @brief Solve unconstrained discrete finite-horizon affine tracking LQ.
/// @note The scalar exceptional-range path also evaluates finite feedforward
/// and policy-gradient terms; general matrix stages use the LLT recursion.
/// @param problem Matching dynamics and state, input and cross penalties for each stage.
/// @return Gains and feedforward terms with u[k] = -K[k]x[k] - feedforward[k].
/// @throws std::runtime_error If a stage input Hessian cannot be factored.
FiniteHorizonLqrResult finite_horizon_tracking_lqr(const FiniteHorizonTrackingProblem& problem);

/// @brief Riccati matrices and gains on a uniform grid from time zero to the terminal time.
struct ContinuousFiniteHorizonLqrResult {
    /// @brief Gain R^(-1)(B^T P(t) + N^T) at each grid point, used with negative state feedback.
    std::vector<Matrix> K;
    /// @brief Riccati matrix at each grid point, including the terminal cost.
    std::vector<Matrix> P;
    /// @brief Uniform time interval between successive result entries in seconds.
    double step_size{0.0};
};
/// @brief Integrate the continuous finite-horizon Riccati equation backward using fixed-step RK4.
///
/// Choose the integration grid by checking convergence under step refinement. The routine uses a
/// fixed step and does not estimate local integration error.
/// On independent scalar/diagonal channels a nonfinite ordinary RHS caused
/// by cancelling linear/quadratic terms can be retried using exact represented
/// products, when the input factor product has a finite high part and exact
/// residual. Genuine derivative overflow and other unresolved range cases fail.
/// @param model Continuous-time linear dynamics.
/// @param Q Symmetric running state weight.
/// @param R Symmetric positive definite control weight.
/// @param terminal_cost Symmetric terminal state weight.
/// @param terminal_time Positive length of the control interval in seconds.
/// @param steps Positive number of uniform RK4 steps.
/// @param N Running cost cross weight in 2*x^T*N*u. Empty means zero.
/// @return Matrices in forward time order, including both endpoints.
ContinuousFiniteHorizonLqrResult finite_horizon_clqr(const ContinuousStateSpace& model,
                                                     const Matrix& Q, const Matrix& R,
                                                     const Matrix& terminal_cost,
                                                     double terminal_time, Eigen::Index steps,
                                                     const Matrix& N = Matrix());

/// @brief Solve the discrete algebraic Riccati equation by structure-preserving doubling.
///
/// Checks both the scaled residual and stability of A - BK. Exceptional
/// common cost units may be normalized by a reversible binary power; P is
/// returned in the original units and a rounded restoration is reverified.
/// If a range/conditioning failure persists, reversible binary state/input
/// coordinates may be tried; the physical value and gain must both map back
/// exactly, and the same stability and total iteration checks apply.
/// @param model Discrete-time linear dynamics.
/// @param Q Symmetric state cost with positive semidefinite Schur complement Q - N R^(-1) N^T.
/// @param R Symmetric positive definite input cost.
/// @param N State-input cross weight in x^T Q x + 2 x^T N u + u^T R u. Empty selects zero.
/// @param options Iteration cap and relative convergence tolerance.
/// @return Infinite-horizon design and diagnostics. Check complete() before applying the gain.
LqrResult dlqr(const DiscreteStateSpace& model, const Matrix& Q, const Matrix& R,
               const Matrix& N = Matrix(), const RiccatiOptions& options = {});

}

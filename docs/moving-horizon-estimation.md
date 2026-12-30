# Moving horizon estimation

`solve_moving_horizon_estimation` estimates a discrete state trajectory on a finite window, given a model, a Gaussian arrival distribution, known inputs, and sampled measurements. Use the final column of `result.states` for the latest estimate after a successful solve. Earlier columns contain estimates of the earlier states conditioned on the measurements across the window.

At node \(k\), the time is \(t_k=t_0+kT_s\), where \(t_0\) is the supplied initial time and \(T_s\) is the `TimedDiscreteSystem` sampling period. The ordinary rounded multiply/add grid is retained whenever its nodes are finite and strictly increasing. If it is invalid, the entire grid is retried using a fused affine evaluation at each node, avoiding false rejection from an overflowing elapsed-time product or premature rounding onto a previous node. The fused grid must also be finite and strictly increasing; invalid grids are rejected before evaluating transition or measurement models. With \(N\) input columns, the trajectory contains \(N+1\) state columns. Input \(u_k\) drives the transition from \(k\) to \(k+1\) and is used by the output map for the measurement at \(k+1\). Supply the input present at the first measurement separately in `initial_measurement_input`. When the model has no inputs, a matrix with zero rows and \(N\) columns gives the desired window length.

Each arrival, process or measurement covariance is factored independently in its own physical units. Exactly diagonal positive covariance uses the positive standard deviations directly, without a dense Cholesky factorization. For correlated covariance, use `P=D C D` where `D=diag(sqrt(P_ii))`, validate symmetry and positive definiteness in correlation units, and return the lower triangular root `D*chol(C)`. Standardizing each pair by the smaller deviation first avoids prematurely losing a representable correlation. The original symmetry tolerance is applied in these dimensionless units rather than relative to an unrelated large variance. This preserves covariance orientation and the whitened objective; invalid, singular or nonrepresentable-root covariances still fail. The range and iteration limitations of the nonlinear optimizer remain unchanged.

The ordinary half-squared whitened residual norm retains its fast reduction. When the separate squared norm overflows or lies in the underflow-sensitive range despite finite whitened residuals, evaluate the sum with the half weight applied inside an exact binary accumulator. True nonrepresentable total costs still fail; this preserves an otherwise finite objective without changing its analytic gradient or work counts.

## Estimation objective

The arrival mean \(\mu_0\) and covariance \(P_0\) describe the first state conditional on the information available before the window. The process and measurement noises are independent zero-mean Gaussian vectors with discrete covariances \(Q\) and \(R\). The estimator minimizes

\[
\frac{1}{2}\|x_0-\mu_0\|_{P_0^{-1}}^2
+\frac{1}{2}\sum_{k=0}^{N-1}\|x_{k+1}-g(t_k,x_k,u_k,p)\|_{Q^{-1}}^2
+\frac{1}{2}\sum_{k\in\mathcal M}\|h(t_k,x_k,\tilde u_k,p)-y_k\|_{R^{-1}}^2
\]

subject to the supplied per-node state bounds. Here \(p\) is the known parameter vector, \(\mathcal M\) contains the measured nodes, and \(\tilde u_k=u_{k-1}\) for \(k>0\). At \(k=0\), \(\tilde u_0\) is the explicit initial measurement input. Each missing sample omits its measurement term while retaining the state and process terms. With an empty measurement vector, the objective contains the arrival and process terms only. The caller supplies the next arrival distribution when advancing the window. Its information should exclude any measurements used again in the new objective. [Rawlings, Mayne, and Diehl, *Model Predictive Control: Theory, Computation, and Design*, second edition, §§1.4.4 and 4.3](https://sites.engineering.ucsb.edu/~jbraw/mpc/MPC-book-2nd-edition-4th-printing.pdf).

The covariance matrices are symmetric positive definite. All explicit covariance blocks remain subject to this requirement even when no corresponding process or measurement residual is present. For exactly symmetric coupled two- or three-coordinate covariances, a successful normalized Cholesky factor is additionally checked against the exact represented leading Sylvester minors before model evaluation. Well-separated positive signs can be certified by a conservative bounded raw-determinant evaluation; close or extreme-scale cases use the exact binary accumulator. For example `[[2,4],[4,8]]` is singular even if rounded normalization reports a positive pivot; it is rejected with `std::invalid_argument` as an invalid Gaussian covariance. Positive diagonal covariances need no additional determinant proof. The accepted normalized Cholesky factor and objective remain unchanged for valid inputs; this check does not reconstruct a factor for a nearly singular valid covariance or provide an exact certificate for larger or tolerantly asymmetric matrices. The solver whitens each residual using a triangular solve with the corresponding Cholesky factor. State Jacobians from `TimedDiscreteSystem` give the gradient of each residual term. Sequential quadratic programming optimizes the trajectory and reports local convergence and residuals through `result.optimization`. A nonlinear model can give several local solutions. The initial guess is a matrix with one state vector per node. An empty guess starts from the arrival mean at each node, projected onto the bounds. A previous trajectory shifted into the new window can supply a warm start.

For eligible bounded windows, the QP solver retains the initial block-tridiagonal Gauss–Newton Hessian and up to four damped BFGS updates. Each update adds a positive and a negative rank-one term. The solver factors the banded part on the current free coordinates and applies a small correction for the retained terms. It verifies the QP feasibility and stationarity before using the step. The dense solver takes over when the correction fails its numerical checks or the update limit is reached. [Paired MHE benchmark and factorization counts](performance-optimization.md#banded-bfgs-updates-for-bounded-mhe)

## Using the window

```cpp
using namespace control_library;

MovingHorizonEstimationProblem window;
window.system = system;
window.initial_time = time_at_first_node;
window.arrival_mean = arrival_mean;
window.arrival_covariance = arrival_covariance;
window.process_covariance = process_covariance;
window.measurement_covariance = measurement_covariance;
window.inputs = held_inputs; // Two columns for the three nodes below.
window.parameters = known_parameters;
window.initial_measurement_input = input_at_first_node;
window.measurements = {first_sample, std::nullopt, latest_sample};

const auto estimate = solve_moving_horizon_estimation(window);
if (estimate.complete()) {
    const Vector latest_state = estimate.states.rightCols(1);
    // Use the state estimate at time_at_first_node + 2 * system.sample_time.
}
```

The tests compare an affine time-dependent window with independent joint Gaussian conditioning, including correlated covariances and known measurement feedthrough. A constrained scalar window checks a missing sample and an active bound against its analytical solution. Nonlinear tests check recovery of a consistent state trajectory and compare a longer bounded window with an independent signed-multiplier and objective reference.

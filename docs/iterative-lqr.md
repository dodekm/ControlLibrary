# Iterative linear quadratic regulation

`solve_iterative_lqr` minimizes the finite-horizon objective

\[
J(U)=\sum_{k=0}^{N-1}\ell(t_k,x_k,u_k)+\phi(t_N,x_N),
\qquad x_{k+1}=f(t_k,x_k,u_k,p).
\]

The initial state and parameters are fixed and the controls are
unconstrained. The model uses `TimedDiscreteSystem` and runs at
\(t_k=t_0+kT_s\), where \(T_s\) is the model sample time. Supply a
transition Jacobian, a joint automatic derivative callback, or a value
callback for central differences. Stage callbacks supply the cost, both
gradients, and three Hessian blocks. The mixed block
\(\ell_{ux}\) has input rows and state columns. The state and input
Hessian blocks and the terminal Hessian must be symmetric.

For example, the following model steers a sampled nonlinear scalar state
toward a terminal target.

```cpp
#include <control_library/iterative_lqr.hpp>
#include <cmath>

using namespace control_library;

IterativeLqrProblem problem;
problem.system.state_dimension = 1;
problem.system.input_dimension = 1;
problem.system.sample_time = 0.1;
problem.system.transition.value = [](double, const Vector& x, const Vector& u, const Vector&) {
    return Vector::Constant(1, x(0) + 0.1 * (u(0) - std::sin(x(0))));
};
problem.horizon = 20;
problem.initial_state = Vector::Zero(1);
problem.stage_cost = [](double, const Vector&, const Vector& u) {
    return IterativeLqrStageEvaluation{0.05 * u.squaredNorm(), Vector::Zero(1), 0.1 * u,
                                       Matrix::Zero(1, 1), Matrix::Constant(1, 1, 0.1),
                                       Matrix::Zero(1, 1)};
};
problem.terminal_cost = [](double, const Vector& x) {
    const Vector error = x - Vector::Ones(1);
    return IterativeLqrTerminalEvaluation{2.0 * error.squaredNorm(), 4.0 * error,
                                          Matrix::Constant(1, 1, 4.0)};
};
const auto plan = solve_iterative_lqr(problem); // Zero initial controls.
const auto first = plan.first_input();
```

## Backward and forward passes

The finite-difference dynamics path reuses the validated next-state value from the nominal rollout. Asymmetric rounded probe distances use the same guarded three-point correction as the public timed-model Jacobian; no additional transition evaluation is needed, and supplied analytic or joint callbacks keep their existing precedence. The model parameters are prescribed over the horizon: numerical differentiation probes only state and input coordinates. For supplied analytic or custom joint derivatives, the full declared block shapes and finite model values remain mandatory, while only the state and input partials must be finite in this fixed-parameter optimization. The unused parameter partial can be undefined without invalidating the requested derivatives; public full Jacobian evaluation still requires every block to be finite.

The solver linearizes the dynamics about the nominal trajectory and
uses the cost Hessians to form an affine-quadratic perturbation problem.
A backward Riccati pass computes a feedforward correction \(d_k\) and
a feedback gain \(K_k\). It adds
\(\tfrac12\mu\lVert\delta u_k\rVert^2\) to the quadratic model and
solves the regularized input block using Cholesky factorization. The
value recursion eliminates the controls from that same regularized
model. [Li and Todorov, 2004, §2](https://doi.org/10.5220/0001143902220229), [Tassa et al., 2012, §II and Eq. (9)](https://doi.org/10.1109/IROS.2012.6386025).

The trial control is \(u_k+\alpha d_k+K_k(\hat x_k-x_k)\), where
\(\hat x_k\) is the state reached by applying the earlier trial controls
to the nonlinear model. Backtracking reduces only the feedforward
scale \(\alpha\). The solver accepts a strict cost decrease that
satisfies the Armijo condition using the derivative of the feedback
rollout at \(\alpha=0\). If the backward pass or line search fails,
the next attempt increases \(\mu\). An accepted rollout reduces
\(\mu\). [Tassa et al., 2012, §II.D–F and Eq. (12)](https://doi.org/10.1109/IROS.2012.6386025).

The derivative of the feedback rollout is the sum of the signed stage
products of each input gradient of the local value model and its
feedforward direction. If a rounded stage product or the accumulated slope
loses binary64 range, the solver repeats the same backward arithmetic
without calling the model, cost, or Jacobian callbacks, and accumulates the
represented signed products before rounding to a mantissa and exponent.
The Armijo comparison then includes the scaled demand in the exact
stage-wise objective difference, even when the demand itself exceeds
binary64. A nonzero demand below the smallest positive callback difference
still requires a strict actual decrease. Nonfinite proposed trajectories
or unrepresentable total objectives remain rejected; a provisional stage cost,
transition or terminal cost throwing the differentiation helper's typed
`NonfiniteEvaluation` is rejected in the same way. Initial-rollout and other
callback exception behavior is unchanged, as are the derivative policy,
feedback, convergence test and iteration/backtracking budgets.

## Convergence and diagnostics

An adjoint sweep computes the gradient of the rolled-out objective with
respect to every control. The infinity norm of this gradient determines
first-order convergence. The resulting trajectory satisfies the original
nonlinear transition and the returned objective history contains the
initial cost and accepted decreases. The approximation uses first
derivatives of the dynamics, so the solver targets a stationary trajectory
from the supplied initial controls.

Each backward and forward attempt counts toward `maximum_iterations`.
The result reports `max_iterations` if it reaches that budget and
`tolerance_not_met` if regularization at its configured limit cannot
produce an accepted step. These results retain the latest accepted
trajectory and its diagnostics. An unusable initial rollout or transition
derivative yields `numerical_failure`. The accessor `first_input()` has
a value after first-order convergence.

The numerical checks compare a coupled, time-varying linear-quadratic
problem with an independently condensed solution. They also recompute
the nonlinear trajectory and cost, compare the nonstationary control
gradient with central differences, and exercise the regularization and
finite-rollout limits.

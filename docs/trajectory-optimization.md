# Nonlinear direct single shooting

`DirectShootingProblem` minimizes

\[
J(U)=\sum_{k=0}^{N-1}\ell(x_k,u_k)+\phi(x_N),\quad
x_{k+1}=g(x_k,u_k),\quad x_0=\text{given},
\]

with componentwise hard bounds on every actuator input. State and input
dimensions may differ. The user supplies costs, their exact gradients, and
state/input Jacobians of the discrete transition map. The solver stores the
state trajectory, then evaluates one stage of derivatives at a time during
the reverse discrete adjoint recursion

\[
\lambda_N=\nabla\phi(x_N),\quad
\nabla_{u_k}J=\ell_u(x_k,u_k)+g_u(x_k,u_k)^T\lambda_{k+1},\quad
\lambda_k=\ell_x(x_k,u_k)+g_x(x_k,u_k)^T\lambda_{k+1}.
\]

Thus each objective gradient uses one forward trajectory and one backward
costate sweep. Since the initial state is given and its derivative is not
returned, the sweep needs only the terminal costate and the intermediate
costates through the first updated state; it omits the unused initial-state
costate product. All supplied state/input derivative callbacks are still
evaluated and validated in their original order, including at the first
state. For state dimension n and input dimension m, auxiliary
storage including the trajectories is O(N(n+m) + n(n+m)), not O(N n(n+m)).
This excludes any workspace owned by callbacks. This follows the discrete adjoint treatment
in Ringset, Imsland, and Foss, “On Gradient Computation in Single-Shooting
Nonlinear Model Predictive Control,” DYCOPS 2010, pp. 598–603. The authors
derive adjoint gradient computation using one forward simulation and one
reverse sweep ([paper PDF](https://skoge.folk.ntnu.no/prost/proceedings/dycops-2010/Papers_DYCOPS2010/WeMT2-01.pdf),
Section 3.3, equations 12–17). This implementation uses only input box constraints; it does
not handle state path constraints or infeasible dynamics constraints.

Optimization uses projected gradient with monotonic Armijo backtracking. The
returned gradient is the unconstrained objective gradient; convergence is
reported using the clipped projected-gradient mapping with fixed unit step:
each component has magnitude `min(|gradient_i|, distance to the bound in the
direction of descent)`. This norm is independent of the backtracking step size,
so an oversized or unrepresentably small trial step cannot falsely certify
stationarity. The method can converge to a
local stationary point, including a non-global local minimum or saddle point.
It has no global optimality guarantee for nonlinear problems. An exhausted
iteration budget yields `NumericalStatus::max_iterations`; `first_input()`
returns an input only when the projected-gradient tolerance was met and the
result status is success. Callers must still validate that a local stationary
solution suits their operating region and safety requirements.

Each completed rollout keeps the individual callback cost values in call-local workspace. The reported objective preserves ordinary well-conditioned sums; a signed binary accumulator resolves severe cancellation or intermediate overflow before rejecting a genuinely unrepresentable result. Armijo compares the sum of corresponding stage and terminal cost differences with the slope of the represented projected input displacement. A guarded ordinary reduction and exact binary product fallback prevent a large control-independent cost offset, an unrepresentable intermediate displacement or slope, or rounding of the absolute totals from changing sufficient-decrease acceptance. A trial coordinate whose separate step product overflowed is re-evaluated with fused multiply-add before projecting onto its finite bounds. Accepted/rejected rollout counts and last-complete-iterate rollback are unchanged; no additional callbacks are needed. This cannot recover a cost difference that was already rounded inside an individual user's callback, and does not change the local first-order nature of the solver.

The accepted line-search trajectory is reused, not simulated again.
`objective_evaluations` counts completed objective rollouts, including rejected
trials, including a decreasing objective whose derivative evaluation is rejected.
A trial passing Armijo is committed only if its adjoint also succeeds. Correctly
shaped nonfinite derivatives, derivative callbacks reporting `NonfiniteEvaluation`
or `std::domain_error`, and an unrepresentable adjoint gradient reject that
trial and allow a shorter backtrack within the original work budget. Malformed
callback dimensions and unrelated exceptions remain terminal failures. The
initial derivative must be valid; `evaluate_direct_shooting` still reports
invalid callback results as exceptions. If no valid update is accepted, controls,
states, objective and gradient remain those of the last fully evaluated iterate.

Callbacks should be deterministic functions of their arguments; derivative
callbacks are invoked in reverse stage order and only on trajectories for
which a gradient is requested. They must return finite values of the documented
dimensions. Jacobians are evaluated at the same state and input as the
transition and stage cost. `initial_controls` has shape
`input_dimension x horizon`; it is projected into the box before optimization.
`evaluate_direct_shooting` computes the objective, state trajectory, and
adjoint gradient at a caller-supplied sequence without optimizing it.

Test command from the project root (with Eigen 3.4 on the include path):

```text
g++ -std=c++17 -O0 -DNDEBUG -Iinclude -I<eigen-include> src/modeling.cpp src/trajectory_optimization.cpp tests/test_trajectory_optimization.cpp -o build/test_trajectory_optimization
build/test_trajectory_optimization
```

# Explicit linear MPC

`ExplicitLinearMpc` prepares a finite-horizon, time-invariant linear regulation problem as an `ExplicitParametricQuadraticProgram` with the current state as its parameter. Dynamics use the same `x[k+1]=A x[k]+B u[k]` timing as `LinearMpc`; the objective is the same half-quadratic sum of stage state and input costs plus terminal state cost. Input bounds apply at each decision step. Optional state lower and upper bounds apply to every predicted state `x[1]...x[N]`, including the terminal state. Empty state-bound vectors omit state constraints; infinite entries omit an individual side.

Both reporting planners can recover a finite objective when a quadratic product or intermediate sum overflows, or when cancellation makes the ordinary finite sum unreliable. The planners use a prepared weight bound to screen the objective of the predicted trajectory. If recomputation is needed, the fallback accumulates signed binary products before rounding to binary64. A cost outside the representable range gives a numerical failure and withholds the command.

Call `plan(state)` to evaluate the explicit law. The returned `command` is present only when the parametric QP evaluation verifies a successful region solution; otherwise inspect `status` and no command is supplied. `regions()`, `preparation_status()`, and `active_sets_examined()` expose offline preparation data. If offline active-set enumeration reaches its budget, a state covered by an already prepared region can still receive a command because the QP evaluation checks the candidate's KKT conditions; uncovered states return the underlying failure status.

Active-set enumeration grows combinatorially with the number of input and state inequalities and horizon. Use it for small dense horizons and moderate bound counts. `LinearMpc` is the appropriate repeated online solver when the explicit region table is too large. There is no state-feedback approximation or interpolation between regions.

## Prepared parametric QP

`PreparedParametricQuadraticProgram` solves the same strictly convex affine-parametric problem used by `ExplicitParametricQuadraticProgram`:

$$
\min_z \quad \tfrac12 z^T H z + (g + G\theta)^T z,
\qquad A z \le b + B\theta.
$$

Both classes take `ParametricQuadraticProgram`. The prepared online solver factors the fixed Hessian and constraint system at construction, then updates the linear objective and row limits for each call to `solve(theta)`. It accepts an optional primal warm start. A result includes the primal solution, constraint multipliers, primal and dual residuals, iteration count, and termination status. On success, the multipliers are nonnegative in the order of the original upper-bound rows. The solver screens the affine coefficients for cancellation within the dot product and against the offset. Severe cancellation and nonfinite intermediate results trigger a scaled recomputation with compensated products and summation. Exactly cancelling large products can expose a smaller result across exponent ranges. If recovery cannot resolve the result in binary64, the solver reports `numerical_failure` with infinite residuals. Iteration exhaustion provides no general infeasibility certificate.

The explicit class takes the preparation cost up front and stores a critical-region table. At a shared boundary it returns the first verified candidate in enumeration order. The prepared online solver has no region enumeration budget and is suited to larger or changing parameter workloads. Use their diagnostics to choose how to handle an unavailable command in the application. The two nominal planning paths also serve tube-based robust MPC. [Tube MPC and measured setup crossover](tube-linear-mpc.md#setup-and-repeated-updates)

The explicit evaluator checks the same original affine coefficients as the prepared solver. An exact zero constraint normal is feasible only when its evaluated bound is nonnegative. When affine recovery changes a finite coefficient or recovers one after an intermediate overflow, the evaluator can reconstruct primal and dual candidates from the stored active sets and the recovered coefficients. It checks feasibility, complementarity, and stationarity before returning a solution. The returned region index identifies the active set used in reconstruction. Direct evaluation of its rounded affine gains can lose the contribution recovered by the solver.

Larger explicit tables can use single-coordinate inequalities to rule out candidates before forming their full region products. This check is enabled only where the evaluator can establish that the products stay finite. A decisive negative bound on a shared zero-normal row can also rule out a query before forming the original affine products when both exponent bounds are safe. Remaining ordinary candidates still undergo the full inequality and optimality checks in enumeration order. [Vector-parameter region screening measurements](performance-optimization.md#vector-parameter-region-screening-and-tube-rollout)

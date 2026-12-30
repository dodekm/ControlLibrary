# Equality-constrained augmented Lagrangian

`solve_equality_augmented_lagrangian` solves a smooth equality-constrained minimization problem

\[
\min_x f(x)\quad\text{subject to }c(x)=0.
\]

Provide the smooth objective value and gradient, and a vector of equality residuals and analytic Jacobian. Unlike the general SQP solver, this method solves unconstrained augmented subproblems with the existing limited-memory BFGS routine. It avoids explicitly forming a dense Hessian, penalty Hessian or constrained QP; it still accepts the dense equality Jacobian supplied by the user. It is intended for equality constraints only (no bounds or inequalities), for example model calibration under smooth physical consistency equations.

```cpp
#include <control_library/equality_augmented_lagrangian.hpp>
using namespace control_library;

EqualityConstrainedProblem problem;
problem.objective = [](const Vector& x) {
    Vector target(2); target << 1.5, -0.5;
    Vector gstar(2); gstar << -0.5, -0.5;
    const Vector d=x-target;
    return ObjectiveEvaluation{0.5*d.squaredNorm()+gstar.dot(d), d+gstar};
};
problem.equalities = [](const Vector& x) {
    Matrix J = Matrix::Ones(1,2);
    return ValueJacobian{Vector::Constant(1,x.sum()-1.0), J};
};
const auto fit=solve_equality_augmented_lagrangian(problem,Vector::Zero(2));
if (fit.complete()) {
    // x=(1.5,-0.5) and the physical multiplier is +0.5.
}
```

Optional positive equality scales `s_i` set the normalized equalities `c_hat_i=c_i/s_i`. For fixed penalty rho and normalized multipliers mu, the inner subproblem minimizes

\[
\mathcal L_\rho(x,\mu)=f(x)+\mu^T\widehat c(x)+\tfrac12\rho\|\widehat c(x)\|^2.
\]

After an accepted inner estimate, update `mu <- mu + rho*c_hat(x)`. The published physical multiplier is `lambda_i=mu_i/s_i`, consistent with the sign convention `L=f+lambda^T c`. The initial multiplier provided by the caller is in physical units. If normalized feasibility fails to decrease by the configured contraction fraction and remains outside tolerance, the penalty increases up to `maximum_penalty`; setting the maximum equal to the initial value keeps a fixed penalty. The inner stopping tolerance may be tightened based on outer feasibility and optimality tolerances. An imperfect inner solve can still be followed by a multiplier update if a valid accepted estimate exists, but inner convergence cannot by itself certify outer success.

Each inner scalar augmented objective is shifted by its value at that outer starting point. The shift is a constant and does not change the augmented gradient. Signed binary sums evaluate represented objective differences, multiplier terms and squared residual changes without first rounding large augmented totals. The gradient and final stationarity check use the physical Jacobian and physical multipliers, with exceptional cancellation/range safeguards. The method cannot restore differences already lost in opaque callbacks, and unrepresentable multiplier conversions or normalized residuals are explicit numerical limitations. An already verified physical initial KKT point succeeds without needing a potentially unrepresentable normalized multiplier.

## Stopping and diagnostics

Success requires **both** the componentwise original-data equality bound

\[
|c_i(x)|\leq \text{feasibility_tolerance}\,s_i
\]

and the original-coordinate Lagrangian-gradient condition

\[
\|\nabla f(x)+J_c(x)^T\lambda\|_\infty\leq\text{optimality_tolerance}.
\]

Ambiguous tolerance-boundary sums are checked with the actual represented residuals, Jacobian and returned physical multipliers. This is a local first-order numerical certificate, not a global feasibility proof, a second-order minimum test or a universal convergence guarantee. Inconsistent equalities cannot pass the feasibility test. Redundant equalities can have nonunique multipliers; they do not in themselves require inverting an equality KKT matrix in this method.

- `maximum_outer_iterations` bounds completed multiplier updates (zero checks the initial KKT conditions); `maximum_evaluations` bounds actual combined physical model calls, including rejected trials. Once the initial evaluation and a representable scaled feasibility diagnostic are available, an exhausted outer or model-call budget reports the initial physical certificate and the supplied physical multipliers without converting them to normalized units. A certified initial point still succeeds; otherwise the result is `max_iterations`. Nested L-BFGS settings bound each inner optimization and must allow at least one trial. `inner_evaluations` counts inner callback invocations, including cached reuse of outer physical data; `evaluations` counts only actual combined physical model attempts. A previous accepted physical point is retained if an inner result cannot be re-evaluated within the budget.
- `max_iterations` means that an outer or actual model-call budget was exhausted. `tolerance_not_met` indicates stalled outer progress without an established KKT certificate. `numerical_failure` indicates invalid evaluation or range/inner limitations. None of these statuses proves infeasibility.
- Nonfinite objective/gradient/equality/Jacobian values, callback `std::domain_error` or `NonfiniteEvaluation` reject a trial. Other callback exceptions propagate. Invalid callback dimensions, scales, multiplier dimensions or options throw `std::invalid_argument`.

## Numerical verification and evaluation-count comparison

The dedicated test includes independently known physical KKT solutions for linear and nonlinear equalities, redundant and inconsistent constraints, disparate row units, exact tolerance-boundary checks, domain/caching/budget behavior and a paired adaptive-vs-fixed penalty comparison. A deterministic extra family of 256 dense convex equality quadratics (2–10 variables, disparate equality units) passed all checks at feasibility and optimality tolerances 1e-8: maximum solution error 1.409e-8, normalized multiplier error 6.004e-8, feasibility residual 9.908e-9 and stationarity residual 9.024e-9.

On the committed analytic scalar equality fixture (quadratic curvature 20, target constrained to x=1, initial penalty 1), GCC 14.2/Eigen 3.4.1 optimized verification required 13 outer updates and 89 actual model evaluations with adaptive penalty, versus 378 outer updates and 2269 evaluations with a fixed penalty. Both reached the same known optimum and physical KKT tolerances: feasibility residuals 1.750e-9 versus 9.782e-9, stationarity 0 versus 3.553e-15. This 25.49-fold reduction in physical callback count is a matched fixture-specific comparison, not an elapsed-time or universal superiority claim. Penalty selection and inner accuracy materially affect performance on other systems.

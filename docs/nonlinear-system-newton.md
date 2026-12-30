# Safeguarded Newton root finding for nonlinear systems

`solve_nonlinear_system_newton` seeks an equation root of a square differentiable map

\[
F(x)=0,\qquad F:\mathbb R^n\to\mathbb R^n.
\]

This is useful for nonlinear algebraic equations, steady-state models, implicit relations and other scientific calculations where an actual equation residual must vanish, rather than only the gradient of a least-squares objective. Supply a deterministic analytic value-and-Jacobian callback using `ValueJacobian`.

```cpp
#include <control_library/nonlinear_system_newton.hpp>
using namespace control_library;

Vector initial(2); initial << 5.0, 2.0;
auto fit = solve_nonlinear_system_newton([](const Vector& x) {
    Vector residual(2);
    residual << x(0)*x(0)+x(1)-37.0, x(0)-x(1)*x(1)-5.0;
    Matrix J(2,2);
    J << 2.0*x(0), 1.0, 1.0, -2.0*x(1);
    return ValueJacobian{std::move(residual), std::move(J)};
}, initial);
if (fit.complete()) {
    // fit.solution is near (6,1), and the actual equation residual is certified.
}
```

The step equation is `J p = -F`. Optional positive `residual_scales` define a scaled residual for both the merit and the stopping criterion. The Jacobian is equilibrated by power-of-two column factors in those row units, and the residual right-hand side is also normalized. The code works with mantissas and exponents separately, rather than necessarily forming an overflowing row-scaled Jacobian or an unrepresentable diagonal inverse scaling. A nonzero Jacobian coefficient that cannot be represented in its equilibrated column is not silently discarded.

For an exactly diagonal equilibrated Jacobian with strictly nonzero diagonal entries, the default solver first tries direct componentwise division. It checks full-rank pivots using the same default rank and pivot-ratio criteria and verifies the same normalized linear residual. This preserves independent small residual coordinates that can be lost when a pivoted orthogonal transformation combines them with much larger ones. The path is not a tolerance-based approximation: any nonzero off-diagonal element, a deficient diagonal or an unsuccessful screen uses the existing factorization route. No QR or SVD factorization is counted for a successful direct diagonal solve; its last linear rank is the full dimension. Explicit SVD cutoffs and forced SVD do not enter the direct path.

Otherwise the default linear solver tries pivoted QR on the equilibrated system. Only a clearly full-rank factorization with safely separated pivots and a verified normalized linear residual is accepted. Otherwise the solver falls back to a rank-revealing SVD. `force_svd` selects SVD unconditionally; an explicit `rank_tolerance` also selects SVD to respect the specified relative singular-value cutoff. A rank-deficient step is minimum norm in the **equilibrated** coordinates for the retained singular directions; this is not necessarily a minimum Euclidean norm root in the physical coordinates.

A backtracking line search safeguards the Newton prediction with the merit function `0.5*||F_scaled||²`. An unsuitable or rejected Newton direction can be followed by one scaled merit-gradient attempt, using the equilibrated Jacobian's squared Frobenius norm as a conservative local curvature scale. A root that already meets the explicit componentwise residual criterion can be accepted independently of the merit test. Physical row products and residual-square changes have range/cancellation safeguards; when the ordinary reduction is ambiguous, a signed binary accumulator on represented data avoids losing a small residual decrease behind a huge fixed residual or overflowing squared norm. Backtracking fractions are binary powers of two. If the Armijo coefficient-times-fraction product is subnormal or rounds to zero, the exact comparison instead divides the merit change by the fraction through a binary exponent shift and retains the coefficient in the slope term. Backtracking is not stopped merely because their rounded product vanishes; representable verified roots and genuinely sufficient merit decreases remain eligible without accepting a zero-decrease plateau.

## Stopping and diagnostics

Success requires **every** actual equation residual to satisfy

\[
|F_i(x)|\leq \text{residual_tolerance}\times\text{residual_scales}_i.
\]

The default scales are all one. The tolerance comparison checks represented residual data against the tolerance product, even when a rounded ratio alone could falsely indicate equality. A zero merit gradient, small step, deficient Jacobian or failed line search is not success if the equation residual remains too large. This is a local Newton-family solver: roots may be absent, multiple, nonunique, poorly conditioned, or outside the initial attraction region. A small residual does not necessarily bound the coordinate error for a nearly singular system.

- `maximum_iterations` bounds accepted updates (zero checks the initial residual only), `maximum_evaluations` bounds combined callback calls including rejected trials, and `maximum_line_search_trials` bounds backtracking proposals per Newton or fallback direction.
- `max_iterations` means an outer or callback budget was exhausted; `tolerance_not_met` indicates lack of a valid descent step or representable progress before meeting the residual criterion. `numerical_failure` indicates invalid evaluation, factorization or range limitations. A previously accepted point and actual residual remain available.
- A callback producing a nonfinite value or Jacobian, throwing `std::domain_error`, or throwing `NonfiniteEvaluation` rejects that evaluation. Other callback exceptions propagate. Invalid callback dimensions, residual scales or options throw `std::invalid_argument`.
- `last_linear_rank` describes the last completed linearized solve, not necessarily the Jacobian at the final accepted point. Initial verified roots require no linearized solve; a verified exactly diagonal default step does not require a factorization. The separate QR and SVD counters report attempted decompositions.

## Reproducible performance comparison

Build the opt-in paired benchmark with `cmake --build build --config Release --target benchmark_nonlinear_system_newton`, then run its executable. It uses a deterministic 64-equation coupled nonlinear system with an independently known root, identical initial point, tolerances, callback and globalization for both QR-first and forced-SVD modes. Both routes must meet componentwise residual accuracy and the analytical root check; the benchmark reports their callback/iteration/factorization counts as well as seven paired, alternating-order batches of eight solves after warmup. Timing depends on compiler, hardware and concurrent load; speed ratios are fixture-specific, not claims about general root-finding workloads. The dedicated test also compares both routes on 128 analytical nonlinear systems and exercises rank deficiency, nonroots and extreme scales.

An isolated GCC 14.2 / Eigen 3.4.1 optimized (`-O2`) run pinned to one logical CPU produced a QR-first median of 0.728 ms per solve (batch range 0.622–1.104 ms) versus 10.961 ms for forced SVD (10.658–15.225 ms), about 15.06 times faster on this fixture. Both modes used 6 combined evaluations, 5 accepted updates and 5 factorizations, with scaled residual 1.123e-13 and analytical root error 8.876e-14. This is a matched end-to-end measurement of the registered fixture, not a general speed guarantee. An additional deterministic 256-problem paired stress family (512 solves, two to twelve equations, disparate row and coordinate scales) gave no failures, maximum scaled residual 9.574e-11 at tolerance 1e-10, maximum normalized root error 1.491e-10 and maximum QR/SVD normalized solution difference 1.735e-18.

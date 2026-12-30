# Limited-memory BFGS

`solve_lbfgs` minimizes a smooth differentiable scalar objective over an unconstrained parameter vector. The callback returns the objective value and its gradient together, using the same `ObjectiveEvaluation` type as the nonlinear-program solver. It is useful for calibration, parameter estimation, and large differentiable objectives where explicitly storing or factoring an n-by-n Hessian is expensive.

```cpp
#include <control_library/lbfgs.hpp>
using namespace control_library;

Vector initial = Vector::Zero(2);
auto fit = solve_lbfgs([](const Vector& x) {
    Vector target(2); target << 1.0, -2.0;
    const Vector d = x - target;
    return ObjectiveEvaluation{0.5*d.squaredNorm(), d};
}, initial);

if (fit.complete()) {
    // fit.solution is near (1,-2); fit.gradient is the actual gradient.
}
```

The inverse-Hessian approximation uses the L-BFGS two-loop recursion with a finite history of accepted displacement and gradient-difference pairs. Therefore retained curvature storage is O(mn), where `m=memory`, rather than O(n²). The implementation normalizes each pair's vectors before computing curvature and scaling to avoid squaring huge or tiny gradient changes in their physical units. Updates with unsuitable or nonpositive curvature are skipped. A nonfinite or non-descent quasi-Newton direction resets the history; a failed quasi-Newton line search may retry once with a first-order direction from the same accepted point.

The default initial inverse-Hessian matrix in the recursion is a scalar curvature scale. A positive finite `initial_inverse_hessian_diagonal` may instead be supplied to account for known parameter units or anisotropy. This options vector defines a diagonal inverse-Hessian seed, not parameter bounds or a change to the stopping norm.

The bracket/zoom line search checks sufficient decrease and strong Wolfe curvature. In particular, with base gradient g, direction p, trial x', and displacement s=x'-x between represented trial and base endpoints, the accepted decrease must satisfy

\[
f(x')-f(x)\leq c_1 g^T s,\qquad g^T s<0,
\quad |\nabla f(x')^T p|\leq c_2|g^T p|.
\]

The displacement in the sufficient-decrease test is the actual represented change in the parameter vector, rather than a nominal step length that may round away. Ambiguous signed comparisons use an exact signed binary accumulator on represented data, so overflowed dot products or large equal rounded objectives cannot falsely pass Wolfe tests. If two finite represented endpoints have a displacement outside binary64 range, the sufficient-decrease test instead evaluates the signed endpoint-gradient products and the Armijo margin before rounding. For example, a trial from x = 2^1023 to x' = -2^1023 has an unrepresentable coordinate difference, but its gradient product may be finite. A certified step can be accepted without retaining an unrepresentable curvature pair. Ordinary finite displacements retain the existing calculation. This cannot recover genuine objective differences already lost in the callback's rounded return value: rescale or reformulate an objective if a large constant offset prevents decrease from being resolved.

`complete()` means that the infinity norm of the **original-coordinate gradient** at the last accepted point is at most `gradient_tolerance`. It does not imply a global or strict local minimum; stationary saddles or maxima also meet the first-order criterion. Small steps, small objective changes, or an exhausted search are not reported as convergence.

- `maximum_iterations` bounds accepted outer updates (`0` checks only the initial point). `maximum_evaluations` counts every combined callback call, including rejected nonfinite or domain-error calls. A line-search attempt has a separate `maximum_line_search_trials` budget, including proposals that cannot be evaluated because of range or representability.
- `max_iterations` means that the outer or callback budget is exhausted. `tolerance_not_met` indicates that a valid strong-Wolfe step could not be established. `numerical_failure` indicates an invalid initial evaluation or a search with no finite callback trial and invalid proposals. The last accepted point and actual gradient are retained whenever an initial finite evaluation exists.
- Nonfinite trials and callback `std::domain_error` are rejected while searching for a domain-valid step. A provisional callback `NonfiniteEvaluation` from a library differentiation wrapper is handled in the same way, keeping the attempted callback charged and the last accepted point intact. An initial `NonfiniteEvaluation` and other callback exceptions propagate. A wrong-sized gradient always throws `std::invalid_argument` as a malformed problem.

For noisy or discontinuous objectives, the smooth strong-Wolfe assumptions may be inappropriate; choose the derivative-free methods or a problem formulation suited to the objective. For constrained smooth problems use the corresponding constrained optimizer.

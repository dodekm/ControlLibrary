# Dense trust-region quadratic subproblem

`solve_trust_region_quadratic` minimizes a quadratic model within a Euclidean ball,

\[
\min_{p\in\mathbb{R}^n,\;\|p\|_2\leq r}\; \tfrac12 p^T H p+g^T p,\qquad r>0.
\]

This is the step-selection subproblem underlying many trust-region algorithms. It is also a useful standalone constrained quadratic optimizer when the only constraint is a ball. A symmetric Hessian may be positive definite, singular, or indefinite; no convexity assumption on the objective is required. This method does **not** solve an entire nonlinear trust-region algorithm or a general constrained nonlinear problem.

```cpp
#include <control_library/trust_region.hpp>
using namespace control_library;

Matrix H = Matrix::Zero(2, 2);
H.diagonal() << -2.0, 3.0;
Vector g(2); g << 0.0, -1.0;
const auto fit = solve_trust_region_quadratic(H, g, 1.0);
if (fit.complete()) {
    // lambda=2 and p=(sqrt(0.96), 0.2) or its sign-reflected counterpart.
    // The returned step is a numerically certified global quadratic optimum.
}
```

For this particular quadratic-on-a-ball problem the global optimality conditions are

\[
(H+\lambda I)p+g=0,\quad H+\lambda I\succeq 0,\quad
\lambda\geq 0,\quad \|p\|_2\leq r,\quad \lambda(r-\|p\|_2)=0.
\]

The implementation normalizes the radius and coefficients before computing a symmetric eigensystem. A diagonal Hessian avoids the dense eigendecomposition. The initial multiplier floor is `max(0,-lambda_min(H))`. If the shifted pseudoinverse solution fits inside the ball, it is either an unconstrained optimum, or in the indefinite hard case can be completed in the minimum-eigenvalue eigenspace to reach the sphere. Otherwise a monotone secular equation determines the positive multiplier increment. The solver maintains a feasible upper shift and uses safeguarded Newton and interval contraction; geometric contraction helps when a root's multiplier increment is many orders smaller than the floor. The floor and positive increment are kept separate to avoid rounding a tiny regular increment away.

The final returned physical step, not merely its intermediate eigen-coordinates, must satisfy the radius. The squared-norm inequality is checked with a signed binary accumulator so underflow, overflow or a rounded unit norm cannot admit an outside step. A near-boundary secular trial can be moved inward to the represented physical ball; both this adjustment and any rounding-sized correction are followed by a fresh KKT check using the returned physical step and multiplier.

`relative_stationarity`, `relative_psd_violation` and `relative_complementarity` are computed in normalized coordinates, divided by a scale that includes the spectral magnitude of the Hessian, magnitude of the multiplier and the gradient norm. `relative_boundary_tolerance` additionally controls the distance to the normalized sphere for positive multipliers. Success is **numerical** certification to these explicit tolerances, not exact symbolic optimality, and may not imply a small error in the step for a nearly singular or nonunique problem.

- `max_iterations`: secular trial-shift budget reached, with a feasible approximation retained when available.
- `tolerance_not_met`: floating-point progress or the final KKT check could not achieve requested tolerances.
- `numerical_failure`: decomposition or range limitation. In particular, normalization may not discard a nonzero coefficient, and a multiplier that cannot be represented in the original units is not reported as successful.
- Invalid dimensions, nonfinite inputs, nonsymmetric Hessian beyond the relative tolerance, nonpositive radius, or invalid tolerances throw `std::invalid_argument`.
  For each opposing pair of represented Hessian entries `a,b`, the symmetry check is `abs(a-b) <= symmetry_tolerance * max(abs(H))` with an inclusive boundary, including exact equality when the tolerance is zero. A conservative normalized fast comparison falls back to the exact sign of the physical difference minus the tolerance product when rounding could change the decision. For an exact power-of-two product factor and a safely representable normal product, equivalent nonnegative sums are compared without forming a rounded sum; other ambiguous cases use the signed accumulator. This validates the input only; the symmetric-part construction and numerical KKT certificates are unchanged.

`hard_case` identifies completion by a minimum-eigenvector component. In the case of tied eigenvalues or symmetric equivalent minima the returned representative is not unique. Approximate hard cases with a small but nonzero gradient projection are solved through the regular secular equation rather than by deleting that projection.

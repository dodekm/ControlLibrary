# Nonnegative linear least squares

`solve_nonnegative_least_squares` minimizes

\[
\tfrac12\|Ax-b\|_2^2 \quad\text{subject to }x_j\ge0.
\]

This convex problem occurs when fitting unknown nonnegative mixture proportions (without a sum-to-one constraint), physically sign-restricted coefficients, and nonnegative basis expansions. The specialized dense algorithm operates on the original design instead of forming a square Gram matrix, which would square its condition number. It is not a robust-loss estimator, general box solver, or nonlinear least-squares method.

```cpp
#include <control_library/nonnegative_least_squares.hpp>
using namespace control_library;

Matrix A(2,2); A << 1., 1., 0., 1.;
Vector b(2); b << 1., 2.;
const auto fit = solve_nonnegative_least_squares(A,b);
if (fit.complete()) {
    // x=(0,1.5), residual=(0.5,-0.5), bound multiplier=(0.5,0).
}
```

## Active-set method

A Lawson-Hanson-style feasible active set maintains a passive support and a zero lower-bound set. At a feasible point, a violated zero-bound gradient identifies an admissible coordinate. The implementation uses the largest *normalized* violation rather than an unscaled gradient to avoid giving priority solely to a column's units; ties have deterministic index order. An unrestricted least-squares fit on the enlarged support is accepted if all its passive coefficients are positive. Otherwise move toward that fit only as far as the first nonpositive boundary, set the hit coordinates to exact zero, and remove them before solving the reduced support again. A candidate that returns exactly to the previous feasible point is blocked until the accepted point changes. This prevents a single numerically unresolved admission from cycling indefinitely. The iteration budget always bounds passive solve attempts.

Passive columns are equilibrated by reversible positive binary powers of two. This transformation preserves both the physical least-squares objective and the signs of the coefficients. Rank-aware SVD computes the unrestricted passive fit without normal equations, using exponent-separated products for the projected right-hand side and physical back-transformation. An exactly zero passive-design row is a constant observation: it is excluded from that subproblem's right-hand side but remains in the original residual and in other columns' subsequent gradients. Up to four residual refinements reuse a passive decomposition, accepting improvement in its original-data stationarity or a trial certified to meet the tolerance when the prior trial violated it. If a passive rank cutoff removes a necessary direction, the final KKT check prevents a false success rather than silently relaxing the tolerance.

When column supports are exactly disjoint (at most one nonzero entry per observation row), independent scalar minimization solves the full constrained problem directly:

\[
x_j=\max\left(0,\frac{A_j^Tb}{A_j^TA_j}\right)
\]

for each nonzero column, with zero used for a zero column. Scalar signed moments are accumulated without forming a dense Gram matrix and evaluated in exponent-separated units, so a huge negative unconstrained root can still give an exact zero constrained optimum. A separable passive subset also uses direct scalar solves. A general rank-deficient or underdetermined NNLS problem may have multiple optima; no uniqueness, minimum-norm or support-recovery guarantee is claimed.

## Physical certificate, budgets and status

For the represented physical coefficients and residual `r=Ax-b`, write `g=A^T r`. The bound KKT conditions are `x>=0`, `g>=0`, and `x_j*g_j=0`. They characterize optimality for this convex problem. The implementation checks exact represented nonnegativity and the componentwise normalized violation

\[
\frac{\begin{cases}|g_j|&x_j>0\\ \max(0,-g_j)&x_j=0\end{cases}}
{\sum_i |A_{ij}|\left(|b_i|+\sum_k |A_{ik}x_k|\right)}.
\]

A zero numerator and denominator give zero error. There is deliberately no absolute gradient floor: a tiny physical positive coefficient can still be necessary to match a nonzero observation. This is a relative backward-error certificate, not an absolute error bound on coefficients or objective, and a tiny gradient in the presence of much larger cancelling residuals may require a stricter tolerance. Signed exponent-separated residual and gradient reductions avoid ordinary overflow and preserve small cancellation tails. Near the certificate threshold the implementation rechecks the signed original triple products and their absolute scale directly. If their rounded normalized quotient cannot unambiguously decide the tolerance comparison, an exact dyadic signed sum compares the physical gradient magnitude with the tolerance times its positive forward scale, including four-factor terms and inclusive equality. The ordinary residual-based path includes a conservative roundoff allowance. The numerical certificate does not establish exact symbolic stationarity for arbitrarily ill-conditioned represented data.

- `maximum_passive_solves` counts attempts, including a direct separable solve as one; zero checks only the initial point. `factorizations` counts actual SVD factorizations, `refinements` counts correction attempts reusing the existing decomposition, `activations` counts bound admissions, and `support_size` counts strictly positive returned coefficients. The last `relative_kkt` is the most recent rounded physical check; a failure within a passive solve can occur before a subsequent check. Near an exact threshold, this rounded diagnostic can be on the other side of the tolerance from the certified decision. `status`/`complete()` report that decision without altering the rounded value to force agreement.
- `initial` is an optional finite nonnegative physical warm start. Empty starts at zero. A zero-design column is reset to zero, since it cannot change the objective. A certified initial point succeeds without a passive solve.
- `max_iterations` means the passive-solve budget is exhausted. `tolerance_not_met` indicates unresolved passive stationarity or a blocked/stalled active set. `numerical_failure` indicates factorization, numerical range, residual, or certificate limitations. The zero point is feasible for every valid NNLS problem, so these failures do not assert infeasibility.
- Invalid dimensions, nonfinite observations/design/settings or a negative/nonfinite warm start throw `std::invalid_argument`. Failure does not expose a coefficient or residual vector. Success returns `A*x-b` in the original observation units, not an equilibrated residual.

## Verification and performance

The dedicated test covers correlated active bounds, a warm start requiring boundary deletion, duplicated and rank-deficient columns, independent column scales spanning more than 500 decimal orders of magnitude, subnormal observations and coefficients, an overflowing negative unconstrained root at a known zero optimum, tiny positive physical parameters, severe cancellation of signed scalar moments, loose-rank false-stationarity prevention and exact solve budgets. Near-boundary regressions cover exact represented ratios, adjacent tolerances, bound and warm/free gradients, signed fourth-factor tails down to the fourth power of the smallest subnormal, individually overflowing products with a finite residual, nonseparable admissions, and all four supported IEEE rounding modes. It contains 160 independently planted triangular KKT problems across column exponents ±200 and 192 small dense cases checked against independently enumerated linearly independent supports (125 wide/rank-deficient inputs). The reference enumerator uses ordinary pivoted QR on every independent feasible support, not the new method's admission or deletion logic.

Build the opt-in benchmark with `cmake --build build --config Release --target benchmark_nonnegative_least_squares`. It compares zero initialization with a feasible, 10%-perturbed warm start having the correct support for a 48-parameter triangular known-KKT fixture with 16 positive coefficients. Both paths use the same inputs, physical certificate and known-solution criterion. This measures the benefit of *available nearby support information*, not a universal cold-start speed claim. In another problem an incorrect warm support may be slower than starting at zero.

In isolated GCC 14.2/Eigen 3.4.1 optimized testing, the 160 planted cases had maximum normalized coefficient error 2.37e-15, physical KKT bound 2.78e-15 and independent free-gradient error 2.39e-15. The 192 exhaustive-support cases had maximum squared-residual objective gap 4.45e-16 and KKT bound 2.15e-15; eight cold starts exercised actual support deletion. Three alternating benchmark runs (seven trials, four solves per path) had cold median timings of 4.127/4.106/4.184 ms and warm median timings of 0.537/0.550/0.552 ms. The median of run medians is approximately 4.127 vs 0.550 ms, or 7.50-fold lower elapsed time for this warm fixture. Passive solves fell from 16 to 1, SVD factorizations from 15 to 1, and bound admissions from 16 to 0; both paths passed identical known-root/KKT tolerances of 1e-10, with maximum physical coefficient error 2.49e-15 and KKT bound 2.41e-15. These measurements involve the same seeded problem and a provided nearby support, not a claim that arbitrary warm starts or all NNLS problems will show this speedup.

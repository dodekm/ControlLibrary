# Box-constrained Huber linear regression

Ordinary least squares can be sensitive to large residuals, but physically
meaningful parameter bounds should still be enforced when replacing squared
loss by a robust loss. `solve_bounded_huber_regression` fits a linear model
with independent positive observation scales and arbitrary componentwise
coefficient bounds, using the convex Huber loss.

For residuals `r_i=(A c - b)_i`, standard deviations `sigma_i > 0`, and Huber
threshold `delta > 0` in standardized units, solve

\[
 \min_{\ell\le c\le u}\sum_i\rho_\delta(t_i),\quad
 t_i=r_i/\sigma_i,\qquad
 \rho_\delta(t)=\begin{cases}\tfrac12t^2,&|t|\le\delta,\\
 \delta(|t|-\tfrac12\delta),&|t|>\delta.
 \end{cases}
\]

The derivative is `psi_delta(t) = clamp(t,-delta,delta)`. Large residuals
contribute a bounded standardized score, rather than a score increasing
without limit. This is a convex problem in the coefficients, including linear
rank-deficient designs, but clipped-flat directions or deficient design rank
can leave minimizers nonunique. The raw design numerical rank is a separate
diagnostic; even full rank does not establish uniqueness of a Huber fit.
Fixed coordinates (equal finite bounds) do not require a sign certificate.
Empty bound vectors mean no bound on that side. The initial point must be
finite and box feasible; empty initialization projects zero onto the box.
The returned coefficient vector remains the last accepted feasible point even
when a work, range or stationarity diagnostic is incomplete.

## Iteratively reweighted bounded least squares

At an accepted standardized residual `t`, let

\[
 w_i=\min(1,\delta/|t_i|),\qquad w_i=1\text{ at }t_i=0.
\]

For `|t_i| <= delta`, half the squared residual is a global upper model for
the Huber loss, touching it at the current point. For `s=|t_i| > delta`, a
quadratic majorizer is

\[
 \rho_\delta(z)\le \frac{\delta}{2s}z^2+\frac{\delta s}{2}-\frac{\delta^2}{2},
\]

with equality at the current residual magnitude. The next surrogate is thus a
bounded linear least-squares problem, with row factor `sqrt(w_i)/sigma_i`:

\[
 \min_{\ell\le c\le u}\frac12\left\|
 \operatorname{diag}(\sqrt{w_i}/\sigma_i)(Ac-b)\right\|_2^2.
\]

The existing [bounded-variable least-squares solver](bounded-least-squares.md)
retains feasible active/passive iterates, handles numerical rank deficiency
and uses direct QR/SVD. Warm starts reuse the last accepted box-feasible
coefficient vector, not stale weights or an unconstrained clipped estimate.
A cold-start option is provided for paired comparison.

Every candidate must be feasible and pass an **actual original Huber objective**
comparison: a strict decrease, or an exact represented objective tie only if
its original clipped-score KKT certificate passes. If a surrogate proposal
cannot make verified progress, feasible dyadic half-steps are tried within the
budget. The method does not infer convergence from small steps, the surrogate
certificate, a saturated weight, or rounded objective values which happen to
tie. If a certified surrogate fit yields no verified Huber improvement while
the original gradient is still unresolved, the optional coordinate fallback
uses an original-gradient step. On coordinate `j`, `L_j=sum_i (A_ij/sigma_i)^2`
is a gradient Lipschitz bound for the convex Huber objective, and a projected
step of `-g_j/L_j` is a feasible descent *proposal*. It is accepted only with
the same actual loss or verified-tie check, and may also use guarded half-steps.
This prevents a surrogate's relative tolerance from silently masking
a remaining physical gradient after very large opposing residuals cancel.
It is not a separate unknown-scale estimator or permission to weaken any KKT
criterion. Exhausting the work or inability to make verified progress returns
incomplete status with the accepted feasible point.

## Original clipped-score box certificate

The physical gradient is

\[
 g_j=\sum_i (A_{ij}/\sigma_i)\psi_\delta(t_i).
\]

KKT requires zero gradient for an interior coordinate, nonnegative gradient
at a lower bound, and nonpositive gradient at an upper bound. Let `v_j` denote
the magnitude of a violating gradient component (zero when its sign is valid
or the variable is fixed). The code checks **both** criteria

\[
 \frac{v_j}{d_j}\le \texttt{relative_kkt_tolerance},\qquad
 \frac{v_j}{n_j}\le \texttt{scaled_gradient_tolerance},
\]

where

\[
 d_j=\sum_i |A_{ij}/\sigma_i|\min\!\left(\delta,
       \frac{|b_i|+\sum_k |A_{ik}c_k|}{\sigma_i}\right),\qquad
 n_j=\left(\sum_i(A_{ij}/\sigma_i)^2\right)^{1/2}.
\]

A zero violating numerator satisfies its condition even when its scale is
zero. The forward magnitude in `d_j` ensures the small-residual quadratic
limit is not made arbitrarily permissive just by increasing `delta`.
The complementary standardized-column gradient test controls the remaining
absolute score in coefficient-unit-invariant coordinates; huge opposing
residuals must not by themselves make a meaningful residual gradient look
stationary. The actual checks use the original represented clipped-score
products, not the reweighted surrogate gradient. A finite-tolerance numerical
KKT acceptance in this convex model is not a symbolic proof of exact optimality
or uniqueness. At tighter-than-resolved tolerances the method can correctly
return incomplete status rather than silently relaxing a criterion.

## Numerical range and cancellation

The original physical residual and positive forward bound are accumulated from
finite represented `A`, coefficients and observations with exact signed binary
products. The clipping decision compares the actual original residual against
the exact physical kink product `delta*sigma`, not a rounded standardized
quotient straddling a boundary. Raw residuals are retained as signed dyadic
components: the first extracted leading value also supplies the normalized
raw residual report, before any subtraction from the exact sum. Each
extracted leading component is then subtracted from the still-exact sum. This prevents a small coefficient contribution hidden by a
huge residual from being lost during later cancellation. Quadratic score/loss
terms use the represented inverse observation scales and residual components;
clipped terms use the actual clipped sign and threshold. Standardization and
factorizations still have finite precision, so this is not symbolic exact
arithmetic on arbitrary non-dyadic observation scales.

Signed actual Huber differences are accumulated before either objective total
is rounded. When both row residuals are clipped their constant threshold-square
terms cancel algebraically. The exact raw residual components then retain
small signed score and objective changes even if the two displayed residual
magnitudes or total losses are indistinguishable as binary64 values. The scaled
weight square root and original column norms preserve small contributions over
large exponent ranges; near a rounded kink the surrogate weight remains in
its mathematical `(0,1]` interval. Each weighted design and observation uses a
common power-of-two normalization when necessary. This changes neither its
mathematical minimizer nor its relative surrogate certificate. Materialization
must retain every nonzero represented weighted entry; an unresolved span fails
rather than silently dropping an observation. Exact loss/score reductions also
report unresolved status if their complete signed exponent span cannot be
represented by the exact accumulator.

The residual and standardized residual vectors are rounded physical reports;
a genuinely out-of-range element can be infinite even for a resolved clipped
fit. The Huber objective has a normalized binary fraction/exponent, so its
magnitude remains available outside binary64. `relative_kkt` and
`scaled_gradient_kkt` give the two original physical diagnostic values. A
nonzero objective or weight is not discarded merely because its physical
binary64 representation would underflow.

## Example

The three observations `(0,0,10)` with an intercept-only model and unit scales
have Huber minimizer `c=0.5` for `delta=1`. Restricting the intercept to at most
`0.25` gives its active-bound robust solution:

```cpp
#include <control_library/bounded_huber_regression.hpp>
using namespace control_library;

Matrix A = Matrix::Ones(3, 1);
Vector b(3), upper(1); b << 0., 0., 10.; upper << .25;
BoundedHuberOptions options;
options.delta = 1.;
const auto fit = solve_bounded_huber_regression(A, b, {}, upper, options);
if (fit.complete()) {
    // fit.coefficients(0) == .25, with original clipped-score upper-bound KKT.
}
```

Optional `observation_scale` is a vector of positive independent standard
deviations in the supplied observation units. It is not a correlated noise
model or an estimated robust scale; choose it and the Huber threshold for the
model and experiment. If the required loss is a robust loss on a different
whitened coordinate system, supply a consistent transformed design and response
with those row units (and interpret its outliers in that coordinate system).
No confidence interval, robust sandwich covariance, Gaussian variance or
statistical adequacy claim is produced by this solver.

`maximum_iterations` bounds actual weighted-fit attempts,
`maximum_objective_evaluations` counts actual evaluated candidates (including
the initial point and rejected trial evaluations), and `maximum_passive_solves`
bounds actual total BVLS work across outer attempts. The per-inner passive
cap and refinement cap bound individual surrogate fits. A zero outer/passive
budget still permits checking initial feasibility and original KKT. Coordinate
fallbacks and extra half-step trials are separately counted, not hidden within
an inner iteration. The workspace cap covers each dense design and square
parameter workspace. Always check `complete()`; incomplete status supplies the
last accepted feasible coefficient vector, not a fully certified minimizer.

## Independent verification and benchmark

The tests compare 96 scalar clipped-score monotone bracket references and 64
coupled analytic planted box KKT cases (free, lower and upper active, fixed,
heterogeneous scales and clipped outliers). They also independently enumerate
all `3^5` residual regimes and `3^2` box-active combinations for each of 24
small coupled convex Huber problems, verify the actual regime/KKT and compare
the best objective. In a GCC 14.2/Eigen 3.4.1 optimized run, maximum scalar
parameter/objective discrepancies were `3.58e-8`/`3.56e-15`; coupled planted
parameter/objective discrepancies were `5.21e-10`/`1.43e-14`, with maximum
standardized-column KKT `8.98e-9` under the unchanged `1e-8` criterion. The
exhaustive coupled cases yielded 24 valid region KKT candidates and maximum
objective discrepancy `1.34e-15` (parameter discrepancy `6.85e-8`).

Independent extreme controls include opposing residual magnitudes `2^800`
with small surviving clipped or quadratic gradients, subnormal observation
scales, 1800 binary exponents of separate coefficient units, fixed and active
bounds, nonunique rank-deficient fits, true loss beyond binary64, and actual
objective/passive/iteration limits. In a huge quadratic opposing-residual
fixture with true optimum `c=1`, the relative forward-normalized gradient alone
can be tiny at `c=0`. The standardized-column criterion correctly rejects it;
a certified but unchanged inner BVLS fit triggers an original coordinate
correction and the actual loss comparison verifies improvement instead of a
false stop.

Build `benchmark_bounded_huber_regression` for a matched warm/cold inner BVLS
comparison on 168 rows, 24 coupled parameters, heteroscedastic scales, clipped
outliers and planted active bounds. Both paths use the same physical Huber
objective, original relative and standardized KKT tolerances, and independent
planted solution. Compare both actual passive solves and complete elapsed
performance, including exact score/loss checks. Warm active sets can help on
nearby weighted problems, but do not guarantee a universal speed or convergence
improvement.

In three final optimized runs, both warm and cold paths required 9 outer weighted
fits and 10 original objective evaluations. Warm active sets used 23 actual
passive solves versus 67 cold (65.7% fewer on this fixture); maximum parameter
error was `1.04e-10`, relative KKT `2.97e-10`, standardized-column KKT `1.39e-9`,
objective `109.903432124`, and maximum warm/cold coefficient difference
`5.56e-17`. Their reported objective was identical. Warm elapsed medians were
13.280 / 13.277 / 8.853 ms and cold medians 15.595 / 15.133 / 14.103 ms. The
median of run medians was about 1.14 times lower with warm starts (individual
paired-run ratios 1.14–1.59, reflecting concurrent-load variability). These
are paired work/time measurements on the stated planted fixture only, not a
universal warm-start speedup or statistical guarantee.

The raw column-equilibrated design rank uses a strict cutoff against the
represented SVD spectrum. When the rounded product `cutoff * sigma_max`
equals a represented singular value, an exact product-discrepancy sign
distinguishes a truly smaller cutoff from genuine equality or a larger
cutoff. Repeated singular values with the same represented equality are
classified together. This corrects a numerical diagnostic boundary only;
it does not change the inner BVLS rank policy, fit, work counters, the
accuracy of the computed SVD spectrum, or claims of robust identifiability.

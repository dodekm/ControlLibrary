# Residual sandwich covariance (HC0, HC1 and Bartlett HAC)

The known-noise information inverse describes uncertainty under a specified
observation covariance. A residual-based covariance is useful when fitted
least-squares residuals exhibit heterogeneous variance or serial dependence.
`estimate_sandwich_covariance` estimates a full-rank local least-squares
coefficient covariance from the supplied fitted residual `r` and its actual
Jacobian `J`, in the same row units. It is not a new fitting algorithm.

## Residual score estimators

For an unregularized linear least-squares fit with full column rank, let

\[
 G=(J^TJ)^{-1}J^T,\qquad g_i=G_{:,i}r_i,
\]

where `n` is the number of observation rows and `p` the number of parameters.
The HC0 sandwich covariance is

\[
 C_{HC0}=\sum_{i=0}^{n-1}g_ig_i^T
 = (J^TJ)^{-1}J^T\operatorname{diag}(r_i^2)J(J^TJ)^{-1}.
\]

HC1 scales this estimate by `n/(n-p)`, requiring `n>p`. The method does not
select a small-sample leverage correction (HC2 or HC3) implicitly.

For time-ordered observations, the Bartlett/Newey–West HAC estimate of lag `L`
(`0 <= L < n`) is

\[
 C_{HAC}=\sum_i g_ig_i^T+
 \sum_{\ell=1}^{L}\left(1-\frac{\ell}{L+1}\right)
 \sum_{i=\ell}^{n-1}(g_ig_{i-\ell}^T+g_{i-\ell}g_i^T).
\]

`L=0` is HC0. A separate explicit option applies the HC1 degrees-of-freedom
factor to HAC if desired. Neither a lag nor a degrees-of-freedom adjustment is
automatically inferred from the data. Preserve temporal row order and use an
appropriate bandwidth for the sampling and dependence model.

The implementation avoids an explicit loop over the lagged covariance matrices.
Set `b=L+1`, extend the finite score sequence by zeros outside its observed
range, and compute

\[
 w_q=\sum_{i=q-b+1}^{q}g_i,\qquad
 C_{HAC}=\frac1b\sum_{q=0}^{n+L-1}w_qw_q^T.
\]

The identity follows because score rows separated by distance `d<b` appear
in exactly `b-d` of these padded windows. Including both ends is necessary;
discarding partial windows would weight the boundary observations differently.
This representation is positive semidefinite algebraically (a finite Gram
matrix), unlike arbitrary lag weights. Rounding can affect the materialized
matrix, especially for severely disparate parameter units. Entering and leaving
each score once costs `O(n p)` rolling work, followed by a Gram in
`O((n+L)p²)`, instead of `O(n L p²)` direct lag cross-products. Exceptional
exact covariance pair replays can add work; they also use rolling windows.

## Square-root factors, range and cancellation

The production code **does not form dense normal equations**. It first
power-of-two column-equilibrates `J`, checking that every represented original
entry round-trips (no silently dropped feature). Exact disjoint-support columns
use their scalar sums of squares in exponent-separated units. The common
positive normal-energy denominator of a disjoint column is deferred until
after the score-window Gram reduction. The original equilibrated Jacobian
entry times residual enters each window before any rowwise quotient is
rounded, preserving exact cancellation of rational influence contributions
and a real smaller signed covariance left after larger terms cancel. The
pair's two normal-energy denominators and original parameter units are
then applied in separate binary exponents, so a tiny numerator need not
round away before residual weighting. Dense designs use a
screened full-rank pivoted QR, including a reciprocal-condition lower-bound
screen based on `||R||_F ||R^-1||_F`, or a thin SVD when rank is less well
resolved or SVD is explicitly requested. The dense numerical cutoff is at
least machine epsilon times the larger design dimension, even if the caller
requests zero. Rank is defined in column-equilibrated units. The strict
comparison of a represented computed norm or singular value to the product of
the represented maximum and effective tolerance resolves a rounded cutoff tie
using the original signed product difference. A true exact tie is excluded;
a slightly larger represented value is not discarded merely because the
rounded product aliases it. This does not refine the computed spectrum or
change the rank tolerance. A rank-deficient fit returns incomplete status,
not a misleading truncated inverse covariance.

An exceptionally small nonzero dense design row is independently normalized
and applied through the already available triangular factors (or SVD factors)
before its exponent is restored. This prevents a genuine tiny influence from
underflowing to zero before it is multiplied by a large residual. No new
factorization or dense normal matrix is formed for that replay. These are
numerical factors, not exact symbolic inverses of arbitrary ill-conditioned
designs. The singular rank cutoff and factorization accuracy still limit the
reliability of the resulting uncertainty estimate.

Original represented dense influence/residual products (or disjoint score
numerator/residual products before the shared normal-energy factor) enter
and leave rolling windows by exact signed binary accumulation. The ordinary Gram path uses
separate power-of-two window-column scalings, admits only range-resolved
non-cancellation-dominated products, and checks their forward magnitude.
When cancellation or a lost normalized tail could matter, the relevant
covariance pair is replayed from the original represented score products.
Each exact rolling window is decomposed into signed binary components by
subtracting its rounded leading component from the still-exact sum; all of
these components contribute to the exact signed covariance pair. Rounding each
window to a single value even after exact rolling accumulation is insufficient:
its discarded tail can become observable only after later covariance
cancellation. Exact disjoint supports of the windows yield zero pairs without
additional replay. The `use_guarded_gram=false` option forces exact replay for
nonzero overlaps. It is intentionally more expensive than the guarded route.

Division by the Bartlett width, optional degrees-of-freedom correction and
restoring physical parameter units use exponent-separated arithmetic. Each
computed covariance entry is returned as both a binary64 `covariance(i,j)` and
signed `covariance_fractions(i,j) * 2^covariance_exponents(i,j)`. It may be
impossible to materialize the full physical matrix while individual standard
errors remain representable. `covariance_representable` and
`standard_errors_representable` report these conditions separately; the
standard errors and log standard errors are derived from the scaled diagonal,
not from a possibly overflowing or underflowing physical covariance. A
computed zero variance has zero standard error and log standard error `-Inf`.
A complete scaled diagnostic can have an incomplete physical materialization.

The workspace cap applies to each dense matrix, including the `n+L` padded
window rows. `maximum_exact_replay_products` bounds actual product visits in
cancellation replay (the exponent-range scan and accumulation passes); structural
zeros and ordinary guarded Gram pairs do not consume this budget. If the limit
interrupts an unresolved pair, result status is `max_iterations` rather than a
clipped or fabricated covariance. An exponent span beyond the exact replay
range also returns incomplete status. Do not consume a partial covariance from
an incomplete result; the range-availability flags remain false. Inspect
`rank_available`, rank and `message` first.

## Example

The intercept-only model with three fitted residuals `(1,-2,1)` has zero
residual mean. HC0 covariance is `2/3`, HC1 is `1`, and Bartlett HAC with
maximum lag 1 is `2/9`:

```cpp
#include <control_library/sandwich_covariance.hpp>
using namespace control_library;

Matrix J = Matrix::Ones(3, 1);
Vector r(3); r << 1., -2., 1.;
SandwichCovarianceOptions options;
options.kind = SandwichCovarianceKind::bartlett_hac;
options.maximum_lag = 1;
const auto estimate = estimate_sandwich_covariance(J, r, options);
if (estimate.complete() && estimate.covariance_representable) {
    // estimate.covariance(0,0) ~= 2/9
}
```

This small example is a known-answer numerical check, not an adequate sample
for empirical uncertainty inference.

## Statistical scope

The supplied residual and Jacobian must describe the same fitted, unregularized
squared-loss model in consistent units. For linear OLS, heteroskedasticity-
consistent covariance has its usual large-sample interpretation under valid
exogeneity/score moment conditions, sufficient rank and suitably independent
rows. HAC additionally requires suitable weak dependence/moment conditions and
an appropriate time-series bandwidth with sample size; arbitrary temporal
ordering or strongly nonstationary processes do not acquire valid inference by
selecting HAC. Finite-sample bias, high leverage, non-exogeneity, misspecified
structural models and local or nonunique fits can invalidate uncertainty
interpretation. No automatic confidence interval, hypothesis test or guaranteed
coverage is produced.

For nonlinear least squares, the `J^T J` bread is a **local Gauss–Newton**
linearization approximation. The complete Hessian of a nonlinear loss can also
contain residual-weighted second derivatives. This diagnostic is not a general
misspecified nonlinear or Huber/robust-loss sandwich; their scores and bread
must reflect the actual estimation equations. If preweighting a squared-loss
fit, use its matching weighted residual and Jacobian. Whitening/mixing rows
changes the score sequence; a HAC lag then refers to those transformed rows,
not automatically to original observation times. Use [parameter estimability](parameter-estimability.md)
and [nonlinear least-squares profiles](profile-least-squares.md) to assess rank
and nonlinear trade-offs separately from this local covariance calculation.

## Numerical verification and benchmark

Independent analytical HC0/HC1 and lag 0/1/2 fixtures, coupled direct QR/lag
reference calculations across 96 cases, exact/guarded Gram and QR/SVD routes,
PSD checks, zero residuals, rank deficiency and entry/replay-product budgets
exercise the stated diagnostic. In a GCC 14.2/Eigen 3.4.1 optimized run, maximum
scaled covariance errors against independent direct lag sums were `1.67e-16`
(QR) and `3.34e-16` (SVD), with maximum guarded/exact difference `8.33e-17`;
1048 upper-triangle pairs in the ordinary random reference family used guarded
products. Independent exponent-range checks use 1800 binary exponents of
coefficient units, covariance overflow/underflow with finite standard errors,
standard errors beyond binary64, and both disjoint and dense subnormal influence
rows. Two exact cancellation witnesses preserve covariance cross entries
`-1/8` and `1/5`: the latter requires preserving the small tail after exact
`2^800 + 1 - 2^800` score-window cancellation and subsequent opposing covariance
terms. Neither a rounded-window-only implementation nor an ordinary shared-unit
Gram is sufficient on these examples.

Build `benchmark_sandwich_covariance` for a matched direct-lag vs rolling-window
comparison on 4096 rows, 16 parameters and lag 256. The independent lag reference
forms the moderate well-conditioned information matrix solely in the benchmark;
the production route uses direct QR/SVD factors. Both routes require matching
covariance and standard errors. The test measures complete estimator timings,
not a standalone rolling-kernel microbenchmark. Lag width, number of parameters,
conditioning, number of exact covariance replays, CPU and compiler affect the
elapsed ratio.

In three final optimized alternating-pair runs, rolling estimator medians were
21.949 / 20.452 / 21.074 ms and direct lag medians were 33.067 / 30.997 /
32.080 ms. The median of run medians was about 1.52 times lower for rolling on
this fixture. All 4352 windows and 136 upper-triangle covariance pairs used the
same guarded route; the maximum covariance error was `3.80e-18`, maximum
standard-error discrepancy `6.94e-17`, and covariance trace `0.0106481633`.
Timing is fixture-specific and does not guarantee speedup at short lags or
cancellation-intensive cases.

# Recursive residual stability diagnostics for ordered linear regression

A residual from a fit that already used the same observation is not a genuine
one-step prediction error. `analyze_recursive_residuals` computes chronological
recursive residuals, adjusting each prediction error for uncertainty of the
coefficient estimate from **earlier observations only**. This provides a
model-stability diagnostic complementary to local parameter covariance,
finite-window excitation and residual whiteness.

## Recursive residuals by sequential QR

Let `X` be an ordered design matrix, `y` its scalar response, and let the first
`m` rows form a resolved full-rank initial training fit (`p <= m < n`). For a
post-training row `t` with regressor `x_t`, ordinary least squares on the
previous rows gives

\[
 \hat\beta_{t-1}=\arg\min_\beta\|X_{<t}\beta-y_{<t}\|^2,\qquad
 w_t=\frac{y_t-x_t^T\hat\beta_{t-1}}
 {\sqrt{1+x_t^T(X_{<t}^TX_{<t})^{-1}x_t}}.
\]

The denominator includes the leverage of the new observation relative to the
prior fit. It is not simply an ordinary residual or an in-sample leverage
correction. The sign of `w_t` is the observed minus predicted response.

Instead of forming the inverse information matrix or solving every prefix
again, the implementation maintains a triangular factor `R` with positive
nonzero diagonal and its transformed response `z`. The new row and response
are appended and annihilated via Givens rotations:

\[
 Q_t^T\begin{bmatrix}R&z\\x_t^T&y_t\end{bmatrix}
 =\begin{bmatrix}R^+&z^+\\0&w_t\end{bmatrix}.
\]

The bottom scalar is precisely the leverage-adjusted recursive residual in
exact arithmetic: its coefficient on the new response is positive and its
normalization follows from orthogonality. This directly avoids an overflowing
raw coefficient prediction or leverage matrix. Only after producing the
recursive residual is the new row part of the next fit. The triangular update
has quadratic work per row instead of repeated prefix factorization.

The initial design's numerical column rank is checked on power-of-two
column-equilibrated **training rows only**, with a dimension-dependent numerical
roundoff floor. The strict comparison is against the product of the represented effective cutoff and largest represented singular value; a rounded positive threshold alias is resolved using the exact represented product sign. A true equality and zero singular modes remain excluded. This does not change the tolerance or guarantee the exact mathematical spectrum of the input. No future rows can restore missing initial rank. Feature scales
are initially defined from the training block; when a later row falls outside
its representable column units, a causal power-of-two adjustment rescales the
stored factor column, corresponding response-centering coordinate and new
feature. Every previously represented factor entry must round-trip; if it
cannot, the routine reports numerical failure with the completed prefix, rather
than erasing earlier information. Factor rotations use an ordinary safe path
and signed original-product replay near cancellation or exceptional range.
Transformed responses are rotated as signed exponent-separated values.

### Numerical response centering

Orthogonal factors can introduce a tiny relative error into a transformed
response. For a very large fitted component that error can become a huge,
spurious prediction residual. In exact arithmetic subtracting any fixed model
response `X*b0` from every observation leaves all recursive residuals unchanged.
The implementation chooses `b0` from the initial training fit only, subtracts its
represented row products with exact binary accumulation, and replays the
training factor. It may refine this coordinate choice with training-only
corrections, retaining small signed dyadic coefficient components separately
instead of repeatedly rounding them into an enormous coefficient. It also tests
correctly rounded consolidated coefficients and accepts a candidate only if its
actual maximum centered training response magnitude is reduced. Normal noisy
training data stop after a small improvement; major cancellation-scale
reductions can use up to the explicitly bounded `maximum_centering_refinements`
(default 48, maximum 64). The initial centering replay is always performed.
This is a numerical coordinate choice, not a different estimation method or a
second fit using monitored outcomes. The accepted center is then fixed, with
only causal coordinate rescaling. `training_centering_replays`,
`centering_refinements` and `centered_training_magnitude` report its actual work
and accepted residual scale.

All calculations still have finite factorization accuracy. For badly conditioned
data or a response whose relevant changes cannot be represented in the user's
input values, no numerical transformation can guarantee exact recovery of
those changes. Do not equate every small floating-point recursive residual with
physical noise or every numerical crossing with a proven structural change.

## Descriptive accumulation and conditional known-noise boundaries

Without a specified noise standard deviation, the samples return the raw
recursive residuals, their prefix sum and prefix squared energy. These are
descriptive only: a calibrated confidence or rejection threshold is not
inferred from the same data.

For a **fixed deterministic design**, correctly specified unchanged linear
coefficients and independent identically distributed Gaussian errors with
**known** standard deviation `sigma`, the theoretical recursive residuals
`w_t/sigma` are independent standard normals. This is a fixed-design sampling
statement (not a conditional claim given the observed initial response values).
It follows from the unit-norm orthogonal residual rows annihilating the full
linear model while depending only on the current and earlier observations.
If the design depends on past stochastic outputs, as in many ARX fits, this
fixed-design Gaussian-null calibration does not follow. Such recursive-residual
plots can still be useful descriptively, but the stated simultaneous false-alarm
bound is not justified for stochastic/endogenous regressors, estimated or
heterogeneous noise, serial dependence or model misspecification.

With known `sigma`, write `z_i = w_i/sigma`, and let `M=n-m` denote the
prescribed finite monitoring horizon. For the `k`th prefix:

\[
 S_k=\sum_{i=1}^{k} z_i,\qquad E_k=\sum_{i=1}^{k}z_i^2.
\]

The combined conservative familywise bound `alpha` is allocated equally to the
mean and upper-energy families. The routine reports

\[
 |S_k|\;\text{bound}=\sqrt{2k\log(4M/\alpha)},\qquad
 E_k\;\text{upper bound}=k+2\sqrt{k\log(2M/\alpha)}+2\log(2M/\alpha).
\]

Under the stated exact Gaussian null, the two-sided normal exponential tail
bound makes each mean-prefix crossing probability at most `alpha/(2M)`.
The chi-square upper concentration bound gives the corresponding energy-prefix
probability at most `alpha/(2M)`. A union bound over all `M` prefixes of both
families therefore gives a simultaneous probability of any crossing at most
`alpha`. These are **conservative finite-horizon bounds**, not exact critical
values or the conventional asymptotic CUSUM/CUSUMSQ test. No repeated-look
independence between prefixes is required. The implementation uses a small
outward numerical margin in evaluating the formulas. The horizon length may be
used for the simultaneous boundary, but no future feature or outcome value
influences any earlier recursive residual. A row-budget-limited prefix can
retain the originally prescribed horizon's conservative boundaries.

Residuals and cumulative sums are exponent-separated; the signed cumulative
sum uses exact represented binary accumulation. The nonnegative energy uses
compensated exponent-scaled squares to retain scale beyond binary64, and
replays actual represented standardized squares exactly near a finite boundary
when their exponent range permits. If a near-boundary energy comparison cannot
be resolved, `energy_boundary_resolved` is false and no affirmative crossing is
reported. The comparison flags refer to the computed recursive-residual
statistics. The conditional statistical guarantee is an exact-model property,
not a universal numerical-error bound or clinical decision rule.

## Example and work diagnostics

```cpp
#include <control_library/recursive_residual_diagnostics.hpp>
using namespace control_library;

Matrix X = Matrix::Ones(5, 1);
Vector y(5); y << 1., 3., 5., 2., -1.;
RecursiveResidualOptions options;
options.maximum_recursive_rows = 100;
const auto diagnostic = analyze_recursive_residuals(X, y, 2, options);
if (diagnostic.complete()) {
    // First recursive residual = (5 - mean(1,3))*sqrt(2/3).
    // Plot sample.row vs sample.residual.value or sample.cumulative_sum.value.
}
```

When a known iid Gaussian standard deviation is genuinely appropriate, set
`options.known_noise_standard_deviation` and `familywise_alpha` to request the
conditional mean/energy boundaries. `known_noise_boundaries` records that
request, not independent validation of its model assumptions. The
`first_boundary_exceedance` identifies the first computed crossing of either
resolved bound. No claim is made about estimating the change time optimally or
which particular coefficient changed.

`maximum_recursive_rows` caps actual attempted post-training rows, including a
failed row. A zero cap permits training only. Training-only response-centering
passes are separately bounded and counted. Future rows are checked for finite
values only when attempted; an invalid later row leaves already completed
samples intact. `initial_rank` is obtained before any monitored observation,
`column_rescalings` counts accepted post-training scale changes, and
`failed_row` identifies an actual failed update. A budget exit is
`max_iterations`, numerical/rank failure has a separate status, and
`complete()` means all rows were processed (not that a model is valid or
stationary). All partial samples are chronological directly evaluated results. The local square-root factor and its owned row workspace are updated in place during the monitoring pass, avoiding a full factor/centering copy and one extra row-vector allocation per attempt. A failed row immediately ends the computation; no uncommitted factor is returned, and the public accepted scale-change counter and chronological prefix remain unchanged.

Each `RecursiveResidualValue` includes rounded binary64 value and signed binary
fraction/exponent; absolute residuals, standardized values and especially
energy can exceed binary64 even when their exponent-separated diagnostic is
available. Inspect the latter in range-limited applications. The entry budget
bounds initial training/factorization and p-by-p workspace.

## Independent verification and benchmark

The tests include analytically known intercept recursive residuals, 1420
independent direct prefix QR and leverage references over 96 coupled designs,
and a fixed-design null transform built by applying the diagnostic to each
unit response basis. Maximum recursive-residual discrepancy is `1.34e-15`,
prefix-sum discrepancy `3.56e-15`, and prefix-energy discrepancy `2.14e-14` in
an optimized GCC 14.2/Eigen 3.4.1 run. The basis transform has maximum identity-
covariance and model-annihilation discrepancies `6.67e-16`; future response
columns are exactly zero in all earlier transform rows. Known-noise boundary
formulas, a planted coefficient shift and a zero-residual fixture are checked
without asserting empirical coverage from a single simulation.

Further controls include 1800 binary exponents of independent coefficient units,
a 1600-exponent causal same-column feature change with raw forecast/leverage
outside binary64, exact tiny weighted response cancellation, standardized
energy beyond binary64, initial-rank failure despite future excitation,
explicit row budget/nonfinite future failure and unchanged completed prefix.
A pre-centering prototype spuriously reported a recursive residual about
`8.55e224` and crossed a known-sigma boundary for an exactly constant response
`2^800`. The accepted response-centering implementation gives exact zero
recursive residuals for that case and for a coupled dyadic exact model; the
non-dyadic `2^800/3` coefficient case also stays below the known-noise alarm
resolution after bounded corrective expansion.

Build `benchmark_recursive_residual_diagnostics` for a matched direct prefix
QR and leverage reference versus the sequential QR implementation with 2048
observations, 12 parameters and 32 training rows (2016 monitored residuals).
The ordinary-range reference forms a normal matrix only to compute leverage,
not in production. Both routes require equal numerical residuals and prefix
statistics to the stated tolerance. Timing measures the complete diagnostic,
including training response centering, not just a single Givens kernel; it
depends on dimension, horizon, conditioning and compiler/hardware.

In three final optimized alternating-pair runs, complete sequential medians
were 18.117 / 24.134 / 23.678 ms versus direct prefix medians
150.736 / 168.450 / 175.953 ms. Their median of run medians was about 7.11
times lower with sequential updates for this fixture (paired-run ratios
6.98–8.32). Across all runs, maximum recursive residual discrepancy was
`2.92e-14`, cumulative sum difference `2.56e-13`, energy difference `2.85e-14`,
and energy checksum `227.839928604`. Concurrent load affected timings; no
universal speedup or statistical coverage claim follows from this benchmark.

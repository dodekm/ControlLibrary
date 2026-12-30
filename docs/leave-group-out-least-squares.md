# Rank-aware leave-group-out linear least-squares cross-validation

Prediction errors on the data used to estimate parameters often understate
out-of-sample error. Rows from the same experiment may also be dependent, so
holding individual rows out while leaving their neighboring observations in
training can provide an overly optimistic validation. `cross_validate_leave_group_out`
refits the linear least-squares model while holding out each complete user-defined
group, reporting only predictions from resolved full-rank retained training fits.
Groups of one row give ordinary leave-one-out cross-validation; groups of many
rows may represent independent experimental campaigns, measurement sessions or
user-defined blocks.

## Shared-factor block deletion

For unregularized squared-error regression with design `X`, observations `y`,
and held row group `G`, the target fit is

\[
 \hat c_{-G}=\arg\min_c\|X_{-G}c-y_{-G}\|_2^2.
\]

The direct route performs exactly this training-only fit. When the training
deletion is well resolved, the same result can be computed without refactoring
all retained rows. On a column-equilibrated design `A=X D^-1` with full-rank
pivoted QR `A P=Q R`, let `z=D c`, `e=y-A z` be the shared full-data coefficients
and observation residual, and `Q_G` the selected rows of its thin orthogonal
factor. Then the held-block residual and deleted coefficient candidate are

\[
 K_G=I-Q_GQ_G^T,\qquad
 e_{-G,G}=K_G^{-1}e_G,\qquad
 z_{-G}=z-P R^{-1}Q_G^Te_{-G,G}.
\]

This block identity is equivalent to refitting on the retained rows in exact
arithmetic, provided the retained design remains full column rank. A singleton
block reduces to the familiar hold-one-out formula `e_i/(1-h_i)` with leverage
`h_i=||Q_i||²`. The small block is factored directly, not inverted. The fast
route does **not** form a dense all-observation hat matrix or normal equations.

The full-data QR is admitted only well away from its numerical rank boundary,
using a conservative reciprocal-condition estimate from `R` and its triangular
inverse. Each fast deletion requires a small positive-definite `K_G` safely away
from singularity, and a retained-design rank and conditioning screen. In
particular, the factorization `A_-G=Q_-G R P^T` gives a lower bound for its
reciprocal condition from the smallest eigenvalue of `K_G` and the shared factor.
Every fast fold must also retain at least one entry in each column's maximum
binary exponent bin; this ensures the column scaling convention agrees with a
direct training-only equilibrated fit. Groups which alter that scale convention,
are too large, or lie near rank/conditioning limits use a direct retained-row
factorization. A cancellation-sensitive subtraction of full-data and held
corrections also triggers direct fitting rather than potentially inheriting a
large held response's rounding error. Near-exact training slices can instead
benefit from the direct original-data refinement described below.

The shared QR route uses all-data coefficients and residuals as an algebraic
acceleration; the intended mathematical fit excludes the group's observations.
It is not a guarantee of bitwise identity under extreme floating-point held
values or validation of a broader pipeline. `force_direct_refits` uses strictly
retained rows even computationally and is available as an independent comparison
or when a workflow requires excluding held data from every fitting calculation.

## Numerical training and held prediction checks

Direct refitting obtains power-of-two column scales using only retained rows,
checks all represented scaled entries round-trip to the original values and uses
screened pivoted QR or thin SVD of the equilibrated training design. A dense
rank cutoff includes a dimension-dependent roundoff floor. No normal matrix is
formed for the fit. Rank-deficient, out-of-range or unresolved retained designs
receive no prediction rather than a misleading minimum-norm extrapolation.
This policy deliberately requires full retained column rank, even if an isolated
held contrast might be estimable under a rank-deficient model. Use
[parameter estimability](parameter-estimability.md) for such questions separately.

Every candidate, including the fast deleted coefficient vector, must meet a
physical retained-training relative normal-stationarity certificate. For the
represented physical coefficients `c` and residual `r=y-Xc`, the diagnostic is
an upper numerical check on

\[
 \max_j\frac{\left|\sum_{i\notin G} X_{ij}r_i\right|}
 {\sum_{i\notin G}|X_{ij}|\left(|y_i|+\sum_k|X_{ik}c_k|\right)}.
\]

An exactly zero numerator meets the criterion when the denominator is zero.
Ordinary safe-range vector products are guarded by a forward/cancellation
allowance; ambiguous or exceptional cases replay original signed products,
including the triple products of the physical normal gradient. The relative
numerical tolerance is not a held-out error guarantee or an absolute gradient
threshold. Retained QR/SVD factors can be reused for bounded residual-based
corrections. In a nearly exact training fit, even a nominally satisfied relative
gradient tolerance can hide a very large absolute residual caused by rounding
an enormous fitted coefficient. Such cases get a bounded original-training
residual correction, accepted only when the actual represented training loss
strictly decreases and the same original stationarity criterion still holds.
The exact huge-constant model controls below illustrate why this matters for
validation. No correction uses a held residual to tune the retained fit.
Training residual-only corrections and full-data residual materialization
accumulate the signed physical residual directly, retaining the original
represented products and reduction order without separately constructing an
unused prediction. Held outputs still compute the actual prediction and
signed residual independently before their respective rounding and checks.

Predictions are actual original held-row products from the accepted finite
physical coefficient vector, with signed products accumulated before rounding.
The reported residual is observed minus predicted. A prediction or signed
residual outside binary64 range makes that fold incomplete. Nonzero physical
coefficients that cannot be represented are not silently replaced by zero.
Finite precision still limits the accuracy of physical coefficient estimates,
particularly when exact coefficients are not representable; the method does not
promise exact PRESS for arbitrary rational or ill-conditioned problems.

Each completed held residual is also supplied as signed binary fraction and
exponent, allowing tiny residuals to remain meaningful when their rounded value
or squared contribution underflows. PRESS (sum of squared held errors) and
RMSE use exponent-scaled nonnegative accumulation. PRESS can overflow while
the computed RMSE is finite. Each statistic carries its binary64 value and
scaled fraction/exponent, and the actual number of predicted rows accompanies
the aggregate. If the result is incomplete, aggregate PRESS and RMSE describe
**completed held predictions only**; they are not the full cross-validation
score and should not be used to rank models with unequal coverage.

## Example: hold out entire campaigns

```cpp
#include <control_library/leave_group_out_least_squares.hpp>
using namespace control_library;

Matrix X(6,2);
X << 1., 0., 1., 1., 1., 2., 1., 3., 1., 1., 1., 4.;
Vector y(6); y << .2, 1.1, 2.2, 3.1, .9, 4.2;
std::vector<std::size_t> campaign = {100,100,200,200,300,300};
LeaveGroupOutOptions options;
options.maximum_direct_refits = 20;
const auto validation = cross_validate_leave_group_out(X, y, campaign, options);
if (validation.complete()) {
    // validation.predictions, validation.residuals in original row order.
    // validation.root_mean_squared_error.value is full held-out RMSE.
}
```

Group identifiers are arbitrary nonnegative labels. At least two distinct
labels are required. Groups are reported in order of first appearance, with
held row indices in their original order. Incomplete folds have NaN entries
in the aggregate prediction and residual arrays. A numerical failure, rank
failure, unresolved stationarity, group limit or refit budget does not create
predictions. `maximum_groups` bounds actual attempted groups and
`maximum_direct_refits` bounds actual direct retained-training refits. A
refit-budget-limited fold does not prevent subsequent independently eligible
fast folds from completing. `maximum_refinements` bounds each direct/full fit's
linear correction attempts, and actual refinement counts are provided.
The per-matrix entry limit also bounds full factors and small held-block matrices.

## Statistical scope

Choose the held group to match the prediction unit of interest. For a synthetic
intercept-only example with three two-row campaigns `(0,0)`, `(0,0)`, `(3,3)`,
leave-one-row-out pooled MSE is `72/25 = 2.88`, whereas leave-one-campaign-out
pooled MSE is `9/2 = 4.5`: individual-row errors have absolute values `6/5`
and `12/5`, while campaign-out errors have absolute values `1.5` and `3`.
The smaller row-out score does not estimate generalization to a new campaign.
The reported PRESS/RMSE pool held rows; for unequal group sizes, equal-group
mean MSE is a different estimand (`mean_g PRESS_g/n_g`). If the prediction unit
is a future time block, use time-ordered splits with preprocessing and tuning
inside each training subset rather than ordinary group deletion.

The caller defines the groups, residual units, model formula and any
transformation. No implicit observation weights are applied; consistent fixed
row-standardization of the supplied design and observations reports errors in
those supplied units, not automatically in the unstandardized response. Grouped deletion only guarantees that the retained mathematical
fit excludes the held group's responses; it does not establish independence
between different campaigns, eliminate leakage from preprocessing learned on
all observations, or correct repeated selection based on the same held-out
errors. Freeze transformations and model-tuning decisions within each training
fold when statistical validation requires it. If groups are temporal blocks,
the training subset may include observations **after** the held block. This is
not a causal forecasting test. Use [recursive residual diagnostics](recursive-residual-diagnostics.md)
or an appropriate strictly chronological validation for forecasting. No
confidence interval, expected future prediction error guarantee or model
adequacy test is inferred automatically from the finite group scores.

## Independent verification and benchmark

The regression suite compares 718 held-group fits across 96 coupled designs
with independent retained-only QR refits. In a GCC 14.2/Eigen 3.4.1 optimized run,
maximum coefficient error was `1.56e-15`, maximum auto/direct prediction error
`4.89e-15`, and maximum relative PRESS discrepancy `7.07e-16`; 342 folds were
certified via the shared deletion route and 376 used direct refits. Tests also
cover analytic intercept-only PRESS/RMSE, retained rank loss, high-leverage
refits, group/refit/workspace limits, 1800 binary exponents of independent
coefficient units, held-response dominance, and beyond-binary64 PRESS. The
pre-correction prototype could invent held residuals of about `2.22e225` for
an exact huge constant model `y=2^800`. The accepted bounded training-only
correction recovers a truly zero PRESS in that representable model and a
coupled dyadic exact model, and the original gradient acceptance threshold is
unchanged.

Build `benchmark_leave_group_out_least_squares` for a matched 2048-row,
16-parameter, 512-block (four rows per block) validation benchmark. It compares
the shared-deletion route with forced direct certified refits and independent
direct retained-only QR predictions. Each path is checked against the same
prediction/PRESS/RMSE reference. The benchmark measures complete validation
including actual training certificates, not only the small deletion solve; its
elapsed ratio varies with group size, rank and leverage, correction frequency,
CPU and compiler.

In three final optimized runs all 512 small-block deletions were certified
without any direct fallback, compared with 512 actual certified direct refits.
Maximum auto/direct prediction discrepancies against independent QR were
`1.18e-16` and `1.32e-16`, and the reported PRESS was `441.717623502` on all
routes. Medians were 23.788 / 23.003 / 24.269 ms for shared deletion,
480.404 / 476.457 / 491.521 ms for forced certified direct refits, and
95.362 / 98.752 / 102.871 ms for the independent, cheaper unchecked direct QR
reference. The median of run medians was about 20.20 times lower than the
certified direct route and 4.15 times lower than the independent direct QR
route on this deterministic fixture. These are local elapsed comparisons;
high leverage, changed retained scales or large held blocks can force direct
refits and reduce or remove the speed advantage.

The shared-factor certificate lazily reuses the original response-range decision
and the maximum absolute response in each of the two leading distinct groups.
The retained-response maximum therefore excludes all rows of the held group,
including repeated maximum values; ties in distinct groups still contribute.
Only held rows of the ordinary residual and forward-scale vectors need clearing,
and the exceptional exact certificate traverses retained rows in their original
order using the held index list. Direct refits, numerical screens, actual work
counters and the zero-work limit retain their behavior. The cache uses constant
extra scalar storage and avoids per-fast-fold row-mask allocation.

The strict numerical rank cutoff on the column-equilibrated represented SVD
spectrum distinguishes rounded product ties from true equality. If the
represented cutoff product is strictly smaller than a tied singular value,
that value (and every repeated identical value) is retained; actual equality
and a larger product are excluded. This prevents a false rank-deficient
retained fold at a rounded cutoff boundary without changing the rank floor,
QR eligibility, physical training certificate or actual held prediction
checks. It is not a guarantee of accuracy of the computed SVD spectrum or
physical identifiability.

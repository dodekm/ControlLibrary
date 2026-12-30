# RANSAC and truncated-squared consensus for linear regression

`solve_ransac_linear_regression` estimates coefficients of a linear-in-parameters model `y=A*b` when some observation rows are corrupted or do not follow the model. The design can include an intercept, basis functions, or regressors from a numerical identification problem. This is a robust **point estimator** for individual observation rows, not a model-selection, covariance, or statistical confidence-interval procedure; correlated observation errors require an appropriate model formulation.

```cpp
#include <control_library/ransac_regression.hpp>
using namespace control_library;

Matrix A(6,2);
A << 1,0, 1,1, 1,2, 1,3, 1,4, 1,5;
Vector y(6); y << 1,3,5,50,9,11;
RansacRegressionOptions opt;
opt.inlier_threshold = 0.1;
opt.minimum_inliers = 5;
auto fit = solve_ransac_linear_regression(A,y,opt);
if (fit.complete()) {
    // Coefficients near (1,2), with row 3 classified as an outlier.
}
```

A hypothesis is fitted to `sample_size` distinct rows (default parameter dimension). Small subset spaces that fit within the trial budget are exhaustively enumerated. Otherwise the algorithm uses a seeded MT19937-64 engine with an explicit unbiased bounded-integer sampler and partial Fisher–Yates selection. Rows are distinct **within** a trial; independent random draws can revisit the same subset. Exhaustive search means all subsets of the configured size were tried, not that every possible model was optimized.

A row belongs to the consensus if

\[
|A_i b-y_i|\leq \tau s_i,
\]

where `tau=inlier_threshold` is positive and the independent observation scales `s_i` are positive (unit scales by default). Ambiguous residual calculations near cancellation or the threshold, including overflowing dot products and subnormal or overflowing threshold products, are checked by signed binary sums on represented data. Inlier scores use squared residuals in threshold units. The ordinary compensated scorer tracks a conservative uncertainty bound; overlapping score intervals are replayed from exact represented residuals, rounding each normalized magnitude once to binary64 then summing its square exactly for comparison. Thus subnormal aggregate costs and ties below a rounded output's spacing are not lost. The final inlier and truncated diagnostics use the same normalized binary64 ratio domain and round the summed terms (including the integer outlier count) only at the end. Exact score ties retain deterministic earlier-candidate order after the selected policy's tie breakers. This is not a claim of exact arbitrary-rational squared objectives beyond the binary64 ratios. The fast path uses conservative screening and short error-free floating expansions where their exactness can be certified; otherwise it falls back to signed binary accumulation. Many almost-tied hypotheses can increase scoring work, while exact-fit residuals often benefit from the short path. The correction does not change sampling, rank validation, or weighted fitting.

The default `maximum_consensus` score first prefers more inliers and then a smaller normalized inlier squared error. The optional `truncated_squared` mode uses an MSAC-style score consisting of the normalized inlier squared error plus one per outlier (each residual's squared normalized magnitude is truncated at one). A rank-valid candidate meeting `minimum_inliers` is preferred to an ineligible one in either scoring mode.

The selected rows are fitted by weighted least squares (divide residuals by their observation scales) with power-of-two column equilibration and rank-aware pivoted QR. Only full-rank usable hypotheses are scored, and the inlier design must itself have usable full rank. Column normalization does not erase physically disparate identifiable parameter units; coefficients that cannot be represented, or coefficients lost in normalization, are numerical failures rather than silently used. An optional final local refit applies weighted least squares to the selected inliers, reclassifies them, and retains only rank-valid score improvements. Thus a refit cannot worsen the selected policy's consensus score.

## What the status does and does not mean

`complete()` means a rank-valid consensus was found with at least the requested minimum number of inliers. It does **not** certify the true data-generating model, a global consensus maximum, or a target statistical recovery probability. Thresholds should reflect the residual units and expected inlier scatter, and users should supply a scientifically appropriate minimum consensus size. A model with a few perfect residuals need not be representative of the data.

High-leverage or structured outliers can generate a different model with a **larger** apparent consensus. For example, take twenty rows `A_i=1, y_i=0`, one row `A_i=10, y_i=3`, and threshold 0.5. The planted zero model has twenty inliers; a nonzero coefficient near 0.3 has twenty-one. Classic maximum-consensus scoring prefers the latter by definition, even though its clean-row errors are larger. On this fixture, truncated-squared scoring instead prefers the zero coefficient, with normalized truncated cost 1. This is a useful alternative, not a general protection against arbitrarily strong leverage. A separate noisy moderate-offset/high-leverage experiment also produced competing larger consensuses than the fabricated inlier labels; recovery of those labels was not an appropriate success assertion. Both scoring modes can fail to recover planted parameters when the data and threshold admit competing models.

Optional `adaptive_trials` reduces the random-trial cap using the best observed sufficient consensus, nominal confidence C and the all-inlier subset probability `P=prod_{j=0}^{m-1}(k-j)/(N-j)` for consensus size k and sample size m. The estimated required draws are `ceil(log(1-C)/log(1-P))`. The calculation assumes the observed consensus represents inliers and that an all-inlier sample produces a reliable usable model; rank deficiency, noise or incorrect consensus invalidate that interpretation. Exhaustive enumeration is never truncated by this heuristic. Default fixed-budget sampling avoids this early-stop heuristic.

- `trials` counts every hypothesis draw, including rank and numerical rejections. `consensus_checks` and `consensus_rejections` additionally track independent inlier-design usability checks; `refit_attempts` counts only final local refit proposals.
- `tolerance_not_met` indicates no rank-valid consensus meeting the requested size was found; a rank-valid smaller candidate may still be returned. `numerical_failure` indicates that no sample hypothesis was usable. Inappropriate input dimensions, nonfinite data, nonpositive scales or malformed options throw `std::invalid_argument`.
- For known independent Gaussian noise scales with no gross contamination, weighted least squares may be preferable; for smooth robust fitting without hard consensus, see [robust nonlinear least squares](robust-least-squares.md) or its `robust_nonlinear_least_squares` API. RANSAC is not a replacement for causal identification assumptions or an uncertainty analysis of a selected fit.

## Numerical verification

The dedicated test includes exact high-leverage contamination, an independent weighted-LS consensus oracle, rank-deficient sample and consensus rejection, subnormal and overflowing threshold classification, the analytic competing-consensus counterexample, seeded deterministic sampling, and an adaptive-vs-fixed comparison. A separate 256-case noisy/separable contamination stress (with mixed column/row scales and both scoring policies) recovered all 14,264 known clean and 6,116 gross outlier labels in those fixtures and agreed with the independent known-inlier weighted-LS oracle to a maximum normalized coefficient error of 2.81e-15. Gross outlier response offsets in that family were deliberately scaled with predictor leverage to provide a clear separation margin; the result does not extrapolate to the ambiguous case above.

On the reproducible 120-row, 4-parameter paired noisy fixture with 20% gross response outliers, heuristic adaptive mode used 9 draws versus 256 fixed-budget draws; both returned the same 96 inliers, identical coefficients and normalized inlier squared error about 0.117784. This is a matched sampled-hypothesis count comparison on one fixture, not elapsed-time or universal speed/recovery evidence.

### Bounded repeat-subset work reuse

For nonadaptive randomized searches with sample size at most 16, trial budget
32–8192, and exact subset-space size between that budget and twice the budget,
a dense byte-valued cache remembers completed verdicts by collision-free
combinadic rank of the sorted subset. Each draw still uses the original seeded
partial Fisher–Yates engine and increments the same logical trial and
valid/rank/numerical rejection counts. A successful finalized hypothesis or
one that could not improve the current strictly monotone best score cannot
become preferable on a later identical draw. Promising hypotheses whose
consensus refit failed are deliberately not cached; their repeated physical
consensus checks and rejections retain the original behavior. Exhaustive,
sparse, adaptive and out-of-budget cases allocate no verdict table and keep
the previous search. The table uses at most 16384 bytes; there are no cached
coefficient/inlier arrays. This is reuse of deterministic identical-subset work,
not a change to sampling probability, hypothesis budget, tie ordering,
consensus eligibility or the final refit, nor a universal speed guarantee.

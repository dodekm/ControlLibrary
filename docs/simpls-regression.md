# Scale-aware SIMPLS regression

Partial least squares (PLS) is a supervised way to construct a small
number of latent predictor scores and fit one or more responses from
those scores. It is useful when candidate predictors are correlated or
when a lower-dimensional predictive representation is desired. Unlike
PCA, the predictor score construction uses the paired response block;
unlike CCA it uses a covariance criterion rather than normalizing
both paired scores to maximize their correlation.

The algorithm here follows S. de Jong,
[SIMPLS: An alternative approach to partial least squares regression](https://doi.org/10.1016/0169-7439(93)85002-X),
Chemometrics and Intelligent Laboratory Systems 18 (1993), 251–263.
For one response, the exact SIMPLS construction is equivalent to PLS1
constructed by the usual explicit NIPALS data deflation. For several
responses it is a particular multivariate covariance/deflation
convention; it should **not** be treated as numerically or
mathematically interchangeable with every multivariate NIPALS-PLS2
implementation.

## Paired data and intended units

Rows of X and Y must describe the same paired observations. Columns
are predictors and responses, respectively. By default independent
sample means are removed. Setting `center=false` fits through
physical zero. The procedure does not align time series, infer
missing observations, reweight cases or standardize the variables by
their estimated dispersion automatically.

Choose strictly positive variable scales D_x and D_y to define the
desired normalized predictor and response units. The method retains
a common binary exponent for each data block. In exact arithmetic
their normalized scaled centered rows are

```text
 Z_x[i,:]^T = D_x^(-1) (x_i - mu_x) / 2^e_x
 Z_y[i,:]^T = D_y^(-1) (y_i - mu_y) / 2^e_y .
```

The sample center is stored as a high physical origin plus a small
normalized scaled offset:

```text
 mu = center + diag(variable_scales) * 2^data_exponent * scaled_center_offset .
```

Ordinary sample means use compensated summation and exact
signed-product reductions are used for serious center cancellation,
nearly constant high-offset columns and exceptional data/scale
exponents. In nearest-even with gradual underflow, an exact-center
column of at least 16 samples may compact the original signed total
into at most two represented terms before the exact reduction.
This is used only when every addition preserves the exact total;
a nonfinite intermediate or third necessary term replays the
whole original column, and other rounding modes retain that original
route. The center remainder and physical midpoint comparisons are
unchanged; the exact-center counter still counts the column, not its
number of accumulated terms. The same row-space Householder contrast is applied to
both centered data blocks, removing their structural mean direction.
It preserves the centered predictor scatter, response scatter and
paired cross products in exact arithmetic while reducing the
factorization to N−1 rows. This has the same mathematical origin
and contrast convention as the [snapshot POD](snapshot-pod.md) and
[canonical correlation](canonical-correlation.md) methods.

The normalized mean offsets and scale divisions are still numerical
representations. A nonzero data term lost in the shared scaled block
units is an explicit incomplete fit, not a silently reduced rank.
Nonuniform scaling changes the dominant covariance directions and
the normalized response loss. Those choices should reflect how the
predictors and responses are intended to be weighted.

## Sequential supervised scores

Let A and B be the corresponding effective-row data matrices. Start
with the predictor-response cross matrix S0=A^T B. The initial cross
matrix has its own binary exponent; ordinary signed cross products
are screened and ambiguous cancellation is reduced in signed original
represented products. This retains small cross terms even when
their preceding scaled physical display is below binary64 range.
A nonzero cross term lost by the common cross scale is reported
rather than treated as zero covariance.

The SIMPLS path constructs the following columns for component j:

```text
 w_j : predictor direction (normalized after mapping to the data)
 t_j = A w_j : unit Euclidean predictor score
 p_j = A^T t_j : predictor loading
 q_j = B^T t_j : response loading .
```

The proposed predictor direction is the dominant left singular
direction of the current projected cross matrix. For one response
it is the normalized cross vector, requiring no cross SVD. Successive
predictor loadings are orthogonalized to produce an auxiliary
orthonormal loading basis V and the deflated cross matrix is
recomputed as the projection of S0 onto the complement of V.
A requested tied/unresolved largest cross singular direction is
reported incomplete instead of choosing an arbitrary individual
component.

The score and its variable-space direction are reorthogonalized
together against the previous predictor scores and weight maps.
The actual data-to-score map is independently recomputed and
checked for normalization and orthogonality; a bounded repair is
available if the short score corrections disagree with the actual
represented map. The original signed loading products are also
screened for severe cancellation. The method does not form
predictor normal equations or repeatedly construct deflated full
predictor matrices.

With W, T and Q containing the accepted predictor weights, scores
and response loadings, the represented regression is

```text
 normalized_coefficients = W Q^T
 fitted response          = A W Q^T  approximately equal to T Q^T .
```

The score projection is an orthogonal least-squares fit within
the selected supervised predictor-score subspace. It does not
claim a globally optimal low-rank coefficient matrix under every
possible rank constraint. The final aggregate coefficient map is
checked directly against the retained score projection, as are
score orthogonality, actual response residual and the normalized
response energy identity. If the last aggregate cannot be
represented, the result reports an incomplete status with the
largest earlier verified prefix if available. Only a completed
map is accepted by the prediction helper.

The response-error path refers to the relative Frobenius norm
||B − B_hat||_F / ||B||_F in the caller's normalized response units.
A rank-one residual update is periodically refreshed from the
actual score projection and also refreshed near cancellation or
a proposed increase. The final error is evaluated from the actual
joint coefficient map; explained response energy is its normalized
projection energy fraction (zero for zero response energy). Neither
is an unweighted physical RMSE unless those units are chosen.
The path does not estimate a prediction confidence interval or a
held-out generalization error.

## Component and rank limits

The component option caps the number of latent scores. Zero
requests an origin-only predictor. The effective predictor rank and
cross tolerances are the larger of the caller's relative threshold
and a reported dense roundoff floor. The cross tolerance is
relative to the initial leading cross singular score; predictor
score/loading rank comparisons use the normalized predictor norm
and actual score-map directions. The normal stop conditions
distinguish requested component count, no resolved remaining cross
covariance and numerical predictor rank exhaustion. A lower
component count due to these stops is not automatically a failure.
A tied dominant direction, exhausted required cross-SVD budget,
lost scaled component or failed numerical map check is an
incomplete result.

The reported `scaled_cross_strengths` are dominant singular
scores of the deflated cross matrix in its common scaled units.
Their normalized original-block covariance-product scale also
carries the predictor and response data exponents separately.
They are covariance scores, **not canonical correlation values**
or percent explained response variance. Individual component
signs are arbitrary. A tied leading multivariate direction can
make the subsequent ordered components ambiguous, so the solver
does not force a particular direction in that case.

The actual counters report ordinary and exact initial cross
entries, attempted directions and multivariate cross
factorizations (zero cross SVDs for a single response). The
workspace cap is a conservative preflight on tracked arrays,
not a process-wide memory bound. No claim is made that every
forward coefficient is determined accurately when predictors are
ill conditioned; the score-space and map checks are numerical,
and the component choice and variable scaling matter.

## Predict new physical responses

```cpp
#include <control_library/simpls_regression.hpp>
using namespace control_library;

Matrix x(3,1),y(3,2);
x << -1.,0.,1.;
y << 1.,6.,
     3.,5.,
     5.,4.;
SIMPLSOptions options;
options.maximum_components = 1;
const auto fit = fit_simpls_regression(x,y,options);
if (!fit.complete()) {
    // Inspect the stop condition and available verified prefix.
    return;
}
const auto response = predict_simpls(fit,Vector::Constant(1,2.));
// Approximately (7,3).
```

The normalized coefficients map the normalized scaled predictor
deviation to the corresponding normalized scaled response
deviation. The physical coefficient matrix, if all its nonzero
entries are representable, is supplied separately. It is the
transformation D_x^(-1) W Q^T D_y multiplied by
2^(response_exponent-predictor_exponent). Physical coefficients
act on deviations about the full predictor origin pair and the
response origin must be added after projection. This is not a
separate floating-point intercept obtained by subtracting large
coefficient products.

The prediction helper uses the affine origin maps directly.
Ordinary projection and physical lift use conservative numerical
screens, and signed original predictor differences/products are
used when a small physical value or origin offset would disappear
between large opposing terms. Physical response reconstruction
uses the represented response offset and prediction separately
when needed. A normalized prediction or physical lift outside
reliably represented range raises a range error. The normalized
map can remain available and useful when its individual physical
coefficient entries cannot be represented.

## Interpretation and validation

SIMPLS uses the supplied training responses during latent score
construction. Any choice of number of components, variable units,
preprocessing or other hyperparameters must be made inside the
training data when doing independent validation. A lower training
residual or larger covariance strength is not necessarily a
better prediction in a new experiment. For time series or
grouped experiments, use validation splits that reflect the
chronology and independent prediction units. The fit does not
establish causality, dynamical identifiability, model stability,
or population predictive performance.

The deterministic test compares multivariate paths with an
independent conventional recursive cross-deflation SIMPLS and
single-response fits with independent explicit-data-deflation
NIPALS. It also checks exact analytic score directions and
two-component fits, tied/zero and duplicate predictor cases,
affine centers, physical scale range, hidden signed cross terms
and tiny coefficient recovery, unresolved below-range loadings,
original mean tails and held-out affine cancellation, and
actual cross factorization/work limits.

Build `benchmark_simpls_regression` to compare matched supervised
training fits against independent ordinary SIMPLS and NIPALS.
The conventional ordinary comparators do not perform the same
original signed range checks, exact affine cancellation guards
or final aggregate-map verification. Compare actual component
counts, score subspaces, coefficients and response residuals at
matched accuracy, and disclose the cost of the extra numerical
checks rather than promising a universal acceleration.

An illustrative local GCC 14.2/Eigen 3.4.1 optimized build with 4096
rows, 64 predictors, and 12 retained components produced the
following seven-pair medians:

| Responses | Verified SIMPLS | Independent ordinary comparator |
| --- | ---: | ---: |
| 1 (explicit-data-deflation NIPALS) | 5.405 ms | 3.894 ms |
| 6 (conventional multivariate SIMPLS) | 6.132 ms | 3.323 ms |

The single-response path used zero cross SVDs and the multivariate
path used twelve. Maximum relative coefficient and fitted-response
discrepancies to the independent ordinary comparators were 3.09e-15
and 3.32e-15 respectively, with score subspace discrepancy below
1.77e-14 and response-error path discrepancy below 1.12e-15.
The verified implementation was about 1.39× and 1.85× slower in
these local fixtures; the paired ratios for independent time over
verified time ranged 0.65–0.91 and 0.51–0.56 respectively. Its
additional original signed products, affine range handling and
verified actual score and coefficient maps have a cost. The
short coupled score corrections reduce the repeated tall
matrix-vector work while retaining an independent actual score-map
check; these observations do not imply a general acceleration over
an ordinary unguarded fit.

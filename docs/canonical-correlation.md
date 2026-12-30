# Rank-aware canonical correlation analysis

Canonical correlation analysis (CCA) describes linear associations
between two *paired* blocks of observations. For example, an
experimenter may want to inspect which directions of a multivariate
input-feature block and an output-feature block have the strongest
observed linear association. CCA is different from single-block PCA:
it seeks associated directions across the two blocks, rather than
directions of largest variance within one block.

The classical method is H. Hotelling,
[Relations Between Two Sets of Variates](https://doi.org/10.1093/biomet/28.3-4.321),
Biometrika 28 (1936), 321–377. The present implementation is a
finite-data, rank-aware numerical version. It does not provide
hypothesis tests or population-association confidence limits.

## Data coordinates and paired centering

Use X and Y with the same number N of rows, one corresponding
observation in both blocks per row. Their variable dimensions can
differ. The default removes a separate estimated sample mean from
each variable; `center=false` instead uses zero as the origin and
measures the cosines of uncentered score directions, not necessarily
Pearson correlations. There is no implicit time alignment,
resampling, data imputation, observation weighting or outlier
removal.

Let D_x and D_y be the positive caller-selected physical variable
scales. Each side is expressed in a normalized common binary scale
as well. The fit retains the mean or zero origin as a high physical
part and a small normalized correction:

```text
 mu_x = center_x + diag(x_scales) * 2^x_exponent * offset_x
 z_x  = D_x^(-1) (x - mu_x) / 2^x_exponent .
```

The same construction defines z_y. This explicitly preserves a
small mean displacement below the spacing of the high physical
center. Ordinary means use compensated summation and exact
signed-product reductions are used for extreme exponent ranges,
severe center cancellation or nearly constant large-offset
columns. The scaled mean correction and variable-scale divisions
are still numerical representations. A sample-mean high term on the
exact path uses a direct original-product rounding check.

For centered paired data, both sides use the **same orthogonal
sample-space Householder contrast** which removes the structural
mean direction. With y_i the normalized scaled deviations from
the high center and delta the normalized mean tail, the remaining
N-1 rows are

```text
 B_i = y_i - (N delta + sqrt(N) y_0)/(N + sqrt(N)), i=1,...,N-1 .
```

This equation gives the same centered scatter and cross scatter
for the two data blocks in exact arithmetic, because the
Householder transform is independent of the particular block.
It also preserves a meaningful common observation-space dimension
for detecting shared subspaces. Uncentered data uses all N rows.
One centered snapshot or a constant centered side has zero
numerical rank.

The variable scales specify the intended numerical parameter units
for resolving rank and coefficient magnitudes. In exact full-rank
arithmetic canonical correlations are invariant to invertible
within-block rescalings, but numerical rank decisions, the
minimum-norm convention on deficient sides, and finite precision
can depend on these units. The separate common exponents keep
absolute scales of the blocks out of their factorization. A nonzero
data difference or mean correction lost in those represented common
units is an explicit incomplete result; weak directions are not
silently discarded because of an absolute exponent limit.

## Canonical directions as principal angles

Let A and B be the corresponding effective-row normalized matrices.
For one pair of coefficient directions, CCA seeks

```text
 maximize  (A w_x)^T (B w_y)
 subject to ||A w_x||_2 = ||B w_y||_2 = 1 .
```

Subsequent pairs have score directions orthogonal to the preceding
ones within each block. Let Q_x and Q_y have orthonormal columns
spanning the resolved column spaces, and let T_x and T_y map
normalized variables to those observation directions:

```text
 A T_x = Q_x ,   B T_y = Q_y .
```

If Q_x^T Q_y = U diag(rho) V^T, then its descending singular values
rho are the cosines of the principal angles. The canonical weight
maps are T_x U and T_y V. This calculation avoids explicitly
inverting the sample covariance matrices of the two blocks.

For sufficiently well-conditioned tall full-column-rank sides, the
default attempts pivoted QR with A P=Q R. The variable map is
P R^(-1); its actual represented observation basis is formed by
multiplying the original normalized contrast data by that map and
checking its orthogonality. A conservative Frobenius triangular
factor/inverse condition estimate screens whether the full column
rank is separated from the requested numerical rank cutoff and
whether the solve is well conditioned. This is a numerical
verification of the actual represented basis, not a formal interval
condition certificate.

A side failing its QR condition or orthogonality/rank screen (or
having more variables than contrast rows) uses direct thin SVD.
For a resolved SVD A=U_x diag(s_x) V_x^T, the retained map is
V_x diag(1/s_x) and its actual data-to-basis residual is checked
against the orthonormal retained U_x. This selects the minimum
coefficient norm in the represented normalized coordinates and
retained numerical row space, not necessarily the smallest
unscaled physical coefficient norm. Deficient or unresolved
directions are not whitened by adding an artificial ridge.
Use `prefer_qr=false` to force the direct SVD path for both sides.

The effective rank cutoff of each side is the larger of the
requested relative threshold and the reported dense numerical
floor (eight machine epsilons times the larger original dimension
plus one, capped below one). A represented strict singular-value
product tie is disambiguated with its product remainder.
The cross-subspace singular-value decomposition gives the complete
resolved correlation spectrum; the order setting controls only
how many weight pairs and scores are retained. The default order
zero retains all pairs possible from the resolved side ranks.

Canonical correlations are nonnegative cosines in [0,1] in exact
arithmetic. A small computed overshoot is clamped only within the
specified verification tolerance and its magnitude is retained as a
diagnostic. Requested order that splits a repeated/unresolved
correlation cluster is rejected, including a split zero or perfect
cluster. The cluster tolerance is an absolute gap on the correlation
scale. Signs and individual directions inside a repeated cluster
are not unique; compare the retained score subspaces, not signed
eigenvectors. The actual normalized weight maps must reproduce the
retained canonical observation scores, each side's scatter must be
identity, and cross scatter must equal the diagonal reported
correlations within numerical tolerance. Published original-row
scores are also verified for scatter, cross diagonal and (if
centered) mean-free consistency. Each diagnostic expression is evaluated once; its norm uses the
ordinary bounded-exponent reduction when safe and a stable reduction
otherwise, retaining small represented diagnostic differences rather
than squaring them out of range.

## Output and use on paired observations

The output contains the numerical side ranks, actual QR/SVD counts,
condition estimates, complete canonical correlation spectrum and the
retained normalized coefficient maps. The normalized weights act on
z_x and z_y as defined above. Physical weights are reported separately
where their scaled entries remain representable:

```text
 W_physical = 2^(-data_exponent) D^(-1) W_normalized .
```

Physical weights act on deviations from the full origin pair, not
just the high mean. Their range-availability flag can be false even
when the normalized map and canonical correlations are meaningful.
For example, a very small physical input unit can require a physical
coefficient outside binary64 while its scaled normalized coefficient
is modest.

Optional `training_scores` are returned in original sample order.
Their Euclidean scatter norm is one (score scatter identity), not
unit sample variance; multiply centered scores by sqrt(N−1) if
unit unbiased sample variance is wanted. This convention does not
change correlations. The project functions implement the same map
on new finite physical observations. Ordinary physical scaling and
dot products are screened; severe cancellation or range issues
expand original signed physical differences before the rounded
variable-scale division, retaining a small origin term lost by a
single rounded subtraction. Ambiguous signed products are reduced
in exponent-separated units. In round-to-nearest mode the cold
uncentered map path with exactly equal non-power-of-two variable
scales and zero origin parts first reduces original represented
products, then checks the shared-scale quotient at exact physical
score midpoints, so separate rounded divisions cannot invent a
score from opposing products. Ordinary, power-of-two, centered,
unequal-scale and other rounding-mode routes retain their existing
numerical interpretation. This narrow recovery does not make the
whole numerical map an exact arbitrary-rational normalization.
Unresolved exponent span or unrepresentable scores are reported as
range errors. An incomplete fit is not a usable map.

```cpp
#include <control_library/canonical_correlation.hpp>
using namespace control_library;

Matrix x = Matrix::Zero(4,2), y = Matrix::Zero(4,2);
x(0,0)=1.; x(1,1)=1.;
y(0,0)=.8; y(2,0)=.6;
y(1,1)=.3; y(3,1)=std::sqrt(.91);
CanonicalCorrelationOptions options;
options.center = false;
const auto fit = canonical_correlation_analysis(x,y,options);
if (!fit.complete()) {
    // Inspect rank and numerical diagnostics.
    return;
}
// The principal-angle cosines are approximately 0.8 and 0.3.
Vector observation=Vector::Ones(2);
const Vector canonical = project_canonical_x(fit,observation);
```

## Interpretation

Let the effective observation-space dimension be m_eff, and the two
resolved sample subspace ranks be r_x and r_y. Their intersection
has dimension at least max(0,r_x+r_y−m_eff). CCA reports this lower
bound as `minimum_shared_dimensions`. In particular two wide
full-row-rank centered sample blocks can have every sample canonical
correlation equal to one simply because both span the same entire
mean-free sample space. This remains true for finite samples from
independent populations in the relevant high-dimensional geometry.
Do not treat such perfect sample association, or any of the fitted
canonical correlations, as a population significance result, causal
relationship, dynamical identifiability proof, or held-out prediction
performance. Temporal dependence and experimental grouping may
also matter for independent validation.

The tracked workspace setting bounds conservative work-array
entries for both sides, the cross factorization and output
maps/scores; it is not a process-wide memory cap or Eigen allocator
limit. A failed side or cross decomposition, range loss, insufficient
rank, split cluster, or failed numerical score check returns an
incomplete fit without publishing retained weight maps.

## Validation and benchmark

The deterministic test checks analytical principal-angle cosines,
rank-deficient duplicate columns, weak QR-to-SVD rank fallback,
centered wide sample intersections, explicit tied/zero cases,
positive below-square-underflow canonical correlations, represented
strict rank boundary, extreme scales and exponents, unrepresentable
physical coefficients with usable normalized maps, exact mean tails
and held-out affine cancellation, including common-scale opposing
products and exact physical quotient midpoint/range controls. It compares QR and forced direct
SVD with independent conventionally centered thin SVD references,
and checks correlations, paired score subspaces and original-row
scatter and affine maps.

The optional `benchmark_canonical_correlation` target compares
verified QR and direct-SVD routes and an independent ordinary
conventional thin-SVD CCA on the same tall paired data, including
retained score maps and original-row cross scatter. The independent
ordinary baseline does not provide the same rank/range checks.
Report actual QR and SVD counts, matched accuracy, and local paired
times rather than implying universal acceleration for deficient,
wide or otherwise ill-conditioned sides.

An illustrative local GCC 14.2/Eigen 3.4.1 optimized build with 4096
paired observations, X dimension 48, Y dimension 36 and 12 retained
pairs used two accepted QR side factorizations instead of two side
SVDs (both routes also used the cross-subspace SVD). Relative to the
independent conventional CCA, the maximum correlation discrepancy
was 1.09e-14, retained original-row subspace residual 1.95e-14,
cross-scatter discrepancy 5.14e-14 and physical projection map
discrepancy 1.13e-16. Seven alternating pairs gave medians 11.652 ms
QR, 68.679 ms verified direct SVD and 43.145 ms independent ordinary
SVD: 5.89× relative to the verified direct route and 3.70× relative
to the independent comparator on this fixture. Individual timing
ratios varied (including a substantial load outlier in the
independent comparator). The result is a local full-rank tall-data
benchmark, not a speed guarantee for other shapes or spectra.

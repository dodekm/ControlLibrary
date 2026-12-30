# Conditional Gaussian imputation of partially observed vectors

Given a **supplied known** Gaussian vector model
\(X\sim\mathcal N(\mu,\Sigma)\), with a finite symmetric
strictly positive definite covariance, `impute_conditional_gaussian`
computes per-row conditional means, uncertainty and observed marginal
likelihood for any explicit Boolean mask. This is a static vector
conditioning method, distinct from time-ordered filtering/smoothing and
from learning an unknown covariance.

For observed coordinates \(O\) and missing coordinates \(M\), the Gaussian
conditional law is

\[
 X_M\mid X_O=x_O\sim\mathcal N\left(
 \mu_M+\Sigma_{MO}\Sigma_{OO}^{-1}(x_O-\mu_O),
 \Sigma_{MM}-\Sigma_{MO}\Sigma_{OO}^{-1}\Sigma_{OM}\right).
\]

The observed-only log density (natural logarithm) is

\[
 \ell_O=-\tfrac12\left[
 |O|\log(2\pi)+\log\det\Sigma_{OO}
 +(x_O-\mu_O)^T\Sigma_{OO}^{-1}(x_O-\mu_O)\right].
\]

Coordinates in each index set remain in ascending original order. The
conditional mean of a whole row includes the observed entries copied
**exactly**, not smoothed or estimated. Missing placeholders, including
NaN or infinity, are never used as data. Conditional covariance describes
uncertainty of missing coordinates only; it is not the empirical covariance
of the completed rows. An empty observation set returns the supplied prior
mean and covariance with observed log likelihood zero. An all-observed row
has no missing-coordinate covariance. No single imputation restores the
unobserved random fluctuations.

## Square-root computation and numerical range

Choose exact binary units \(D_{ii}=2^{\lfloor\operatorname{ilogb}(\Sigma_{ii})/2\rfloor}\)
and form \(C=D^{-1}\Sigma D^{-1}\). Every
represented covariance entry must round-trip exactly; silently changing a
small correlation is not allowed. The prior factor is validated in these
units. For up to three observations and small models near the
ordinary pivot limit, original small principal determinants and residual
numerators are evaluated with signed binary products instead of relying on
rounded off-diagonal Cholesky entries. A provably nonpositive small principal
minor is rejected. A larger unresolved dense factor returns an incomplete
status, not a regularized or floored covariance. These are numerical factor
checks, not a symbolic SPD proof in arbitrary dimension.

For each mask, permute covariance coordinates to place observations first
and factor the equivalent normalized covariance as

\[
 C_{(O,M)}=
 \begin{bmatrix}L_{OO}&0\\L_{MO}&L_{MM}\end{bmatrix}
 \begin{bmatrix}L_{OO}^T&L_{MO}^T\\0&L_{MM}^T\end{bmatrix}.
\]

The normalized mean map solves \(K L_{OO}=L_{MO}\), then restores the
physical ratio \(D_M K D_O^{-1}\). The conditional covariance square root is
\(D_M L_{MM}\), rather than a subtraction of nearly equal physical covariance
matrices. Even with resolved prior pivots, a three-coordinate mask with
one observed and two missing coordinates can have an almost cancelling
conditional cross covariance. If both nonzero original normalized products
in `a*e - b*c` differ by at most `64*epsilon` times the larger magnitude, replay
their exact represented cofactor and the related principal determinants.
Reconstruct the conditional 2x2 root and covariance together in binary units,
including a genuinely zero cross covariance or its small signed remainder,
even when the physical cross covariance rounds to zero. A nonzero
unrepresentable normalized root remains unresolved. This once-per-pattern recovery does not repeat the prior or mask factorization,
change conditional means or likelihood, or generalize to arbitrary dense
Schur complements. The observed likelihood uses triangular whitening, a scaled
nonnegative squared norm, and log diagonal terms with the exact binary-unit
log determinant contribution. No dense inverse is formed.

Ordinary mean and whitening reductions are guarded for forward cancellation
and range; exceptional reductions use signed scaled products of **raw**
observed entries and prior mean terms separately. With up to three
observations the exceptional conditional mean uses an original determinant/
cofactor numerator, including the missing prior mean, before division. This
avoids rounding a rational gain before subtracting huge opposing terms
(e.g. \((3H-3)/3-H=-1\)). The four-factor terms for three observations
split a product into its rounded head and exact FMA tail. For larger dense
observation sets, the computed triangular gain remains a finite-precision
approximation. An exceptional severe-cancellation screen compares the
computed magnitude with
`64*sqrt(epsilon)*(|O|+4)*sum(abs(raw mean terms))`; if the indicated
cancellation risk exceeds the missing coordinate's binary unit, the
represented map row must satisfy its original normalized covariance
equations exactly or that row remains unresolved. This screen is deliberately
conservative, not a general rigorous forward error estimate; no claim of
arbitrary ill-conditioned conditioning accuracy is made.

Physical covariance entries can round to zero even while a conditional
variance is genuinely positive and the square root is representable. Each
pattern includes its normalized conditional root, binary units, rounded
physical root and covariance, standard deviations, and signed covariance
fractions/exponents. A nonzero entry is
`covariance_fractions(i,j) * 2^covariance_exponents(i,j)`; inspect the
`root_representable` and `covariance_representable` flags before relying on
rounded physical matrices. The flags describe physical materialization of
computed factors/statistics, not exact equality to all mathematical values.
The observed quadratic norm similarly has a scaled fraction/exponent.
A resolved log density can be negative infinity at extreme observations
outside the display range. A nonfinite or underflowed nonzero missing mean
is not reported as successfully imputed.

## Example

```cpp
#include <control_library/control_library.hpp>
#include <limits>
using namespace control_library;

Vector mean(2); mean << 1., 2.;
Matrix covariance(2,2);
covariance << 4., 2.,
              2., 9.;
Matrix records(1,2);
records << 5., std::numeric_limits<double>::quiet_NaN();
GaussianObservationMask observed(1,2);
observed << true, false;

const auto result = impute_conditional_gaussian(
    records, observed, mean, covariance);
if (result.complete()) {
    // Conditional mean (5,4); variance of the missing coordinate is 8.
    const auto& pattern = result.patterns.at(result.rows.at(0).pattern_index);
    const double missing_variance = pattern.conditional_covariance(0,0);
    (void)missing_variance;
}
```

## Actual work and interpretation

Repeated masks share a conditional uncertainty pattern. By default the
factor and conditional map are cached, including the observed-only likelihood
normalization and small-factor conditioning screen that depend on the mask,
not its values. Both likelihood and uncertainty use the map's original ordered
binary units without a redundant per-row vector. Each row still computes its
own innovation, Mahalanobis norm, likelihood and conditional mean. Setting `cache_patterns=false`
refactors nonidentity permutations per attempted row, while an original-
order observed prefix may still reuse the validated prior factor. The
prior factorization, actual nonidentity pattern factorizations, actual
nonidentity cache hits, original-order factor reuses, row attempts and
completed rows are counted separately.

Bound actual attempted rows, distinct stored patterns, factorizations and
dense storage through the options. The per-matrix entry cap includes the
output matrix; the aggregate retained-pattern cap counts conservative
dense-entry equivalents of maps and uncertainty matrices, not exact heap
bytes or metadata overhead. A nonfinite attempted observed entry fails that
row without factoring a pattern. Finite attempted observed entries remain
copied even when its missing-coordinate estimate fails. Other rows can
still succeed; unvisited and incomplete missing entries remain NaN. Check
row/pattern statuses and `result.complete()`; a work limit is not a
successful imputation. A resolved observed likelihood is independent of
whether the missing mean fits physical range.

Statistical qualifications matter: these are conditional quantities for a
specified known Gaussian model, not an estimator of unknown parameters or
a Gaussian model adequacy test. The mask itself may convey extra information
about missing values; informative selection/missing-not-at-random cannot
be handled solely by this expression. The function neither fits an
expectation-maximization model nor asserts that any real missing mechanism
is ignorable. Per-row observed log densities are not a joint likelihood for
dependent rows. Validate any downstream statistical analysis on appropriate
held-out data, accounting for conditional uncertainty rather than treating
imputed means as actual observations.

The focused suite compares dense random cases against independent
original-coordinate LDLT/Schur-complement references and tests exact small
conditionals, represented near-singular boundaries, covariance scales
\(2^{-900}\) and \(2^{900}\), hidden cancellation tails, subnormal/range flags,
all-observed/all-missing masks and real work budgets. Run
`test_gaussian_imputation` after building tests. The optional target
`benchmark_gaussian_imputation` compares cached and uncached runs of the
same method with identical means, roots, covariance and observed likelihoods
on repeated mask patterns. Its actual factor counts and timings describe
that fixture, not a general batch/runtime guarantee.

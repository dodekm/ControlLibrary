# Covariance shrinkage in explicit variable units

Empirical covariance matrices can be poorly conditioned or singular
when the number of observations is small relative to the dimension.
The `estimate_covariance_shrinkage` API provides fixed linear shrinkage
and the original Gaussian oracle-approximating shrinkage (OAS) rule.

Let the sample rows be \(x_i\in\mathbb R^p\). If the mean is known,
the caller supplies it and the estimator uses

\[
 S=\frac{1}{N}\sum_i(x_i-\mu)(x_i-\mu)^T,\qquad \nu=N.
\]

If the mean is estimated from the same observation rows, the empirical
covariance uses the unbiased divisor \(N-1\), and \(\nu=N-1\).
Under independent identically distributed multivariate Gaussian
observations the respective centered scatter matrices have Wishart
degrees of freedom \(\nu\). This is why the Gaussian coefficient
formula uses \(\nu\), not the raw row count in both cases. This choice
does not assert Gaussianity or independence of a particular dataset;
for dependent or non-Gaussian data the formula is a modeling heuristic.

## Identity target in the intended units

Let \(D=\operatorname{diag}(d_j)\) contain positive user-supplied physical
variable scales; empty scales mean ones. Work with the empirical
covariance

\[
 C=D^{-1}SD^{-1},\qquad \gamma=\operatorname{tr}(C)/p.
\]

For \(0\le\alpha\le1\), the physical estimator is

\[
 \widehat\Sigma =
 D\big[(1-\alpha)C+\alpha\gamma I\big]D
 =(1-\alpha)S+\alpha\gamma D^2.
\]

Thus the target is identity in the declared scaled coordinates, not
necessarily identity in physical units. Variables with different units
need a scientifically chosen scale convention; the API does not infer
a data-dependent scale or silently convert all variables to correlations.
Changing \(D\) changes the statistical estimation problem and the loss
metric for shrinkage. A fixed intensity may be set directly in the
options. Intensity zero retains the empirical physical covariance, and
intensity one eliminates its off-diagonal entries. In one dimension
the target equals the empirical variance exactly, so the estimate is
unchanged for any intensity.

## Original finite-dimension Gaussian OAS formula

Let \(T=\operatorname{tr}(C)\), \(Q=\operatorname{tr}(C^2)\), and
\(A=Q-T^2/p\). For nonzero anisotropy the original OAS coefficient is

\[
 \alpha=\min\left(
 1,\frac{(1-2/p)Q+T^2}{(\nu+1-2/p)A}
 \right).
\]

This implements the full \(2/p\) terms, including small \(p\), of
Chen, Wiesel, Eldar and Hero, *Shrinkage Algorithms for MMSE Covariance
Estimation*, equation (23), [arXiv:0907.4698](https://arxiv.org/abs/0907.4698).
It is an approximation to an oracle for the Gaussian covariance
mean-square-error problem, not an assertion of optimality for every
sample or every distribution. If \(A=0\) the scaled empirical covariance
is spherical at the computed precision; the target is identical and
the convention is \(\alpha=1\). This also covers the one-dimensional
and zero-variance cases.

For reliable near-spherical arithmetic, the implementation computes
anisotropy using nonnegative quantities:

\[
 A=\frac1p\sum_{j<k}(C_{jj}-C_{kk})^2+
 2\sum_{j<k} C_{jk}^2.
\]

This avoids subtracting two nearly equal traces. Trace, squared
magnitudes and ratios retain binary exponents, so a resolved small
anisotropy can survive even if its physical displayed value is zero.

Near the \(\alpha=1\) boundary, comparing separately rounded numerator
and denominator totals may erase a small positive retention. Multiply
the original numerator and denominator by \(p\):

\[
 N_o=(p-2)Q+pT^2,\qquad
 D_o=[p(\nu+1)-2]A.
\]

The exact signed comparison of the **computed represented covariance
entries** uses

\[
 p(D_o-N_o)=
 p^2\nu Q-[p(\nu+p+1)-2]T^2.
\]

All diagonal and off-diagonal products are expanded in the signed
binary accumulator near a rounded cap tie. A strictly positive
difference retains the complement
\((D_o-N_o)/D_o\), even if the displayed intensity rounds to one;
a nonpositive difference gives the true cap. This is a numerical
comparison for the represented input covariance to the OAS formula,
not a claim of symbolic exact covariance estimation for arbitrary
unrounded real data. If the exact sign or range remains unresolved,
the estimate reports incomplete status rather than inventing a
shrinkage floor.

## Centered covariance and range safeguards

Ordinary covariance calculations use an equilibrated centered Gram
matrix. Each sample column is normalized by an exact binary exponent,
and a reference-row offset is removed before centering to avoid
cancellation of variations around a large estimated mean. Known mean
uses the supplied origin. Wide or nonreversibly normalized columns
and near-cancelling cross products are replayed by exact signed
reductions of the original represented observations.

For estimated mean the original pair numerator is

\[
 N\sum_i x_{ij}x_{ik}
 -\left(\sum_i x_{ij}\right)\left(\sum_i x_{ik}\right).
\]

Exact signed column sums are expanded into their dyadic components
before multiplication, retaining the small cross covariance that
would disappear if large opposing terms were rounded prematurely.
The denominator is \(N(N-1)\). For a known mean, the original
products of \(x_{ij}-\mu_j\) and \(x_{ik}-\mu_k\) are expanded before
the division by \(N\). The exact mean and exceptional covariance
quotients compare their signed remainder against the midpoint to
adjacent normalized binary64 significands (nearest/even ties).
When the exact covariance numerator and both remainder products fit the
same unshifted exact accumulator domain, the unrounded signed integer
numerator can be copied and the original signed products appended.
Otherwise the complete original-data range scan and reduction are
replayed. This reuses neither a rounded numerator nor a rounded
quotient, and does not change the checked midpoint or pair budget.
Rounding a numerator first and dividing can otherwise produce a
one-ULP error. The computed normalized quotient retains its exponent
before being materialized into the physical range. Ordinary guarded
Gram values and subsequent transformations remain finite-precision
calculations.

Every physical empirical and shrunk covariance entry has a signed
fraction/exponent representation, in addition to its rounded
binary64 display. For example, an extremely small variance can have
a nonzero scaled magnitude and a finite representable square root
while its displayed covariance rounds to zero. Conversely a huge
variance may display infinity although its exact represented
exponent and physical square root are available. Inspect the
`empirical_covariance_representable` and
`covariance_representable` flags; these describe the finite/nonzero
materialization of computed entries, not exact equality to all
mathematical quantities. Mean diagnostics have analogous scaled
values and flags.

An optional normalized covariance representation uses a common
even exponent \(e\), so that the shrunk scaled-coordinate covariance
is \(2^e C_{\rm norm}\). If all nonzero entries can be materialized
reversibly in those units and a strict numerical SPD Cholesky factor
\(C_{\rm norm}=LL^T\) resolves, a physical lower root is

\[
 R=D\,2^{e/2}L.
\]

The normalized covariance, normalized root, physical root and their
range/verification flags are separate diagnostics. A fixed
unshrunk sample covariance can be singular. Identical centered
samples have zero trace; shrinkage does not generate artificial
variance and no SPD root is asserted. Very small positive shrinkage
can also leave the represented factor numerically unresolved.
The code does not floor eigenvalues or silently discard a nonzero
cross entry to manufacture an SPD factor. An unresolved optional
normalized representation/root does not erase the computed scaled
covariance entries; check `positive_definite_verified` before using
a root or assuming numerical invertibility. Setting `compute_root`
to false skips the factorization and makes no SPD-verification claim.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;

Matrix samples(8,2);
samples <<  2.,0., -2.,0., 2.,0., -2.,0.,
            0.,1., 0.,-1., 0.,1., 0.,-1.;

CovarianceShrinkageOptions options;
options.known_mean = Vector::Zero(2);
const auto result = estimate_covariance_shrinkage(samples,options);
if (result.complete()) {
    // nu=8, empirical diag(2,0.5), original OAS intensity=25/36.
    // Check numerical positive definiteness separately before inversion.
    const double intensity = result.intensity;
    (void)intensity;
}
```

Actual fast/exceptional covariance-pair counts, near-cap sign replay
and root factorization attempts are reported. Work caps limit the
sample-sized and covariance-sized dense matrices and the actual
number of exceptional pair reductions. If a necessary exact pair
cannot be evaluated within its cap, covariance estimation is
incomplete. Forced exact covariance is available for comparison with
the guarded vectorized route; it is not the normal performance path.

## Verification and performance scope

The focused tests compare the full original formula with independent
long-double centered outer products, rational known/estimated-mean
cases and scale-equivalent covariance fixtures. They include exact
mean/covariance quotient rounding witnesses, a positive retention
witness whose rounded OAS moment totals tie, near-spherical
anisotropy, hidden cross covariance after huge opposing products,
opposite physical variance exponents, zero data and singular or
unresolved SPD behavior. The optional
`benchmark_covariance_shrinkage` target compares the guarded Gram
path with a forced exact original-data path at the same estimator
and output requirements, checking both against an independent
long-double formula. It is not a comparison of statistical risk
against another estimator or a guarantee of universal speed or
estimation improvement.

### Exact unknown-mean accumulation reuse

For at least 16 original samples in round-to-nearest binary64 with gradual
underflow, an unknown-mean column may first accumulate an error-free pair of
represented components. Every addition retains its exact FastTwoSum residual;
if the second component itself would lose a nonzero residual or any partial
result is nonfinite, the entire column replays the original signed product
accumulation. Only a successfully certified pair is emitted into the same
original integer accumulator. The exact mean quotient, centered original-data
products, OAS intensity, covariance and covariance root calculations still use
that exact sum and their original rounding/work checks. This is not a mean
approximation or a new covariance formula. Known means, short records and
other rounding modes retain the previous route, and rare failed compression
may require an extra scan before the unchanged exact replay.

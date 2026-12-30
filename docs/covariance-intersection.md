# Covariance intersection with unknown error correlation

Two independently implemented estimators can use overlapping measurements or
shared model errors. Fusing their reported covariances as if errors were
independent can be dangerously overconfident. Use
`<control_library/covariance_intersection.hpp>` for two estimates of the same
finite-dimensional state, in the same units, coordinates and time reference,
when the cross-covariance is unknown.

## Method and assumptions

Each supplied covariance `P1`, `P2` must be symmetric **strictly positive
definite** and conservatively bound its estimate's error covariance. Assume
both estimates are unbiased for the same state. For a first-estimate weight
`w` between zero and one:

```text
J(w) = w P1^{-1} + (1-w) P2^{-1}
P(w) = J(w)^{-1}
x(w) = P(w) [w P1^{-1} x1 + (1-w) P2^{-1} x2]
```

This is covariance intersection, not the independent-information sum used for
uncorrelated errors. Let `K1=w P P1^{-1}`, `K2=(1-w)P P2^{-1}`; their sum is the
identity. For any admissible error cross-covariance, the scalar inequality
`(a+b)^2 <= a^2/w + b^2/(1-w)` gives, in each projection direction, the bound

```text
Cov(K1 e1 + K2 e2) <= K1 P1 K1^T/w + K2 P2 K2^T/(1-w) = P
```

for interior weights, with endpoints selecting one input. For example,
`P1=diag(1,9)`, `P2=diag(9,1)`, and `w=0.5` give `P=1.8 I`. A valid joint
error with swapped shared standardized coordinates attains variance 1.8
in the unit diagonal direction, whereas treating the two inputs as independent
would report 0.9 there. The inequalities
are in the positive-semidefinite matrix order. This argument assumes valid
individual error bounds; it does not estimate cross-correlation, make biased
or inconsistent estimates valid, or guarantee safety of real-world controls.

## Fixed and optimized weight

```cpp
#include <control_library/covariance_intersection.hpp>
using namespace control_library;

// x1,P1 and x2,P2 are estimates and SPD error bounds for the same state.
CovarianceIntersectionResult fuse(const Vector& x1, const Matrix& P1,
                                  const Vector& x2, const Matrix& P2) {
    CovarianceIntersectionOptions options;
    options.criterion = CovarianceIntersectionCriterion::log_determinant;
    return covariance_intersection(x1, P1, x2, P2, options);
}
```

- `fixed_weight`: uses `first_weight` in `[0,1]`, including exact selection of
  either endpoint. Choose this when a repeatable application weight is needed.
- `log_determinant` (default): minimize `log det P`, equivalent to minimizing
  determinant. The minimizing weight is invariant under nonsingular linear
  coordinate transformations in exact arithmetic.
- `trace`: minimize `trace P`, the sum of variances. It depends on units and
  coordinate scaling; choose it only when these reflect the desired metric.

Both covariance objectives are convex in `w` (the trace of the inverse and the
negative log determinant of the affine SPD information matrix); logarithmic
trace comparisons preserve the same ordering. The bounded scalar optimizer
samples endpoints and searches the interval to `weight_tolerance`, subject to
`maximum_evaluations`. It does not certify the true optimizer's location under
roundoff or near-flat objective values. An equal covariance pair chooses 0.5
for automatic weights. For diagonal SPD `P1` and `P2` (including scalar
covariances), if `P1[i,i] <= P2[i,i]` for all `i` and at least one inequality
is strict, each fused variance `1/(w/P1[i,i] + (1-w)/P2[i,i])` is
nonincreasing in `w`, and at least one strictly decreases. Consequently both
trace and log-determinant are minimized exactly at `w=1`, or at `w=0` when
the dominance is reversed. This uses direct represented covariance comparisons,
not rounded reciprocal or objective differences. The analytical endpoint has a
collapsed bracket and zero objective evaluations, including on a one-evaluation
budget. Crossed diagonal axes or correlated input pairs still use the numerical
search; `fixed_weight` always respects the caller's weight.

## Numerical behavior and limitations

- Diagonal covariance pairs use exponent-separated positive precisions and
  normalized weights, keeping precision reciprocals and tiny weight/state
  products out of the ordinary exponent range until the final result.
- For equal covariance pairs and independent diagonal channels, severe
  opposite-sign cancellation in the state mean is recomputed from the
  original represented information products. In a diagonal channel this is
  `(w q x + p y - w p y)/(w q + p - w p)`, with first variance `p` and second
  variance `q`. This retains a small difference that separately rounded
  normalized gains or a rounded `1-w` could erase, while keeping large
  products in scaled signed form. The covariance, chosen weight and
  weight-search objective are unchanged. This targeted recovery does not
  guarantee correctly rounded means in every ill-conditioned fusion.
- Dense pairs are scaled to correlation matrices and Cholesky-factored. A
  stacked weighted information-root QR gives a triangular factor; triangular
  solves recover the physical covariance factor and state gains without a raw
  covariance inverse. The final state reduction uses an exact binary-product
  accumulator for finite gain/root factors. Small/overflowing covariance Gram
  entries are recomputed from the finite factor when needed.
- In a numerically constructed dense fusion, any coordinate with **exactly zero** off-diagonal entries in both its rows and columns in both input covariance matrices is an isolated scalar information block. Its final state and covariance use the exponent-separated scalar reduction, avoiding loss of a tiny weight/root product that a large physical state would subsequently amplify. This is not a small-correlation approximation; the selected weight, objective diagnostics, and genuinely coupled block calculation are unchanged. General dense failures or coupled range limitations are still reported.
- Strict SPD inputs are required. No covariance eigenvalue flooring, diagonal
  jitter, pseudoinverse, or inferred independent noise is added. Symmetry is
  checked in correlation units, and a rounded dense result that is no longer
  numerically SPD is rejected. Extreme ill-conditioned dense factorizations or
  unrepresentable state results can fail; this is not a universal exact solver.
- `log_trace` and `log_determinant` are natural-log factor-based diagnostics.
  They can remain finite even if the absolute trace or determinant is outside
  binary64 range. These are not relative accuracy or statistical certificates.
- Invalid dimensions, nonfinite states/covariances, non-SPD data or settings
  raise `std::invalid_argument`. `complete()` is true only for a finite fusion
  and successful requested selection. A bounded search may return its best
  finite fusion with incomplete status, bracket and evaluation count; a failed
  numerical construction returns empty state/covariance and a diagnostic.

The fixed dense calculation uses `O(n^3)` arithmetic and `O(n^2)` workspace.
An optimized weight repeats the factorization at each objective evaluation;
this is a desktop/research dense method rather than a fixed-memory real-time
estimator. The diagonal path avoids dense factorization. Compare the weights
and individual covariance bounds; a smaller reported `P` alone does not prove
better empirical estimation.

The [survey estimate example](../examples/covariance_intersection.cpp) shows
fusing position estimates with a potentially shared reference. Focused source
regressions `tests/test_covariance_intersection.cpp` check analytic scalar and
diagonal optima, an independent dense 2-by-2 information-form oracle, valid
joint covariance witnesses, coordinate rescaling, and exponent-range cases.
The optional benchmark `benchmarks/covariance_intersection.cpp` validates a
fixed-weight reference before timing dense fusion and optimized weight search.
These are numerical demonstrations, not plant or field validation.

For exactly symmetric covariances of two or three coordinates, a positive
correlation-factor LLT is not sufficient when the normalized principal minors
are close to roundoff. In that case the shared original-data determinant
certificate checks strict positivity of the represented Sylvester minors
before accepting the covariance. For example, `[[2,4],[4,8]]` is singular
although individually rounded standard deviations can produce a correlation
slightly below one. Genuinely positive adjacent covariances retain the existing
factorization path; unresolved/failed numerical factors are not reconstructed.
The check is applied to both input covariances and the constructed output,
including unused fixed-weight endpoint inputs. A failure at input validation
throws `std::invalid_argument`; an invalid constructed output yields numerical
failure. Existing tolerated asymmetry and dimensions above three are unchanged;
this is not a general exact dense SPD certificate.

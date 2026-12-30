# Convex principal component pursuit

Principal component pursuit (PCP) decomposes a finite abstract matrix
into a sum of a low-rank and a sparse component by a convex norm
objective. It is not a guarantee of recovering scientifically
identifiable or unique latent components. See Candès, Li, Ma, and
Wright, *Robust Principal Component Analysis?*, Journal of the ACM
58(3), Article 11, 2011,
[doi:10.1145/1970392.1970395](https://doi.org/10.1145/1970392.1970395).

## Original convex objective

For an m-by-n matrix M and positive dimensionless lambda, solve

    minimize ||L||_* + lambda ||S||_1
    subject to L + S = M.

Here the nuclear norm is the sum of singular values and the
entrywise L1 norm is the sum of absolute entries. The default lambda
is 1/sqrt(max(m,n)); this is a numerical modeling choice, not
evidence that a particular decomposition is identifiable.

Use a common exact binary exponent e to normalize the represented
data, A = 2^-e M. The returned low-rank and sparse matrices are
in these normalized units. If any original nonzero input would be
lost or rounded through that binary scale, the method returns a
numerical failure rather than changing the represented problem.

A fixed-positive-penalty ADMM performs the two convex proximal steps

    L <- singular_value_threshold(A - S + U, 1/rho)
    S <- soft_threshold(A - L + U, lambda/rho)
    U <- U + A - L - S.

The reported proximal rank is the number of retained singular
directions in that proximal step, not an exact rank proof about its
represented matrix product. Potentially cancelled original residual
entries are reduced by signed exact binary sums.

There are independent analytic endpoint regimes in exact arithmetic.
For lambda >= 1, the inequality ||S||_* <= ||S||_1 and triangle
inequality give L=M, S=0 as an optimum. For lambda <= 1/sqrt(m n),
||L||_1 <= sqrt(m n)||L||_* gives L=0, S=M as an optimum.
The implementation tries these endpoint solutions without an ADMM
iteration, but requires the same numerical primal-dual checks. The
sparse-only sufficient threshold is compared via the exact binary sign
of lambda squared times the represented integer entry count minus one,
rather than via a rounded reciprocal square root. If that entry count
cannot be established exactly in the comparison, no sparse endpoint
shortcut is taken.

## Independently evaluated numerical primal and dual bounds

The convex dual is

    maximize <A,Y>
    subject to ||Y||_2 <= 1 and ||Y||_infinity <= lambda.

Any feasible dual gives an objective lower bound. Any low-rank
candidate L with the mathematical corrected sparse part S=A-L
gives a feasible primal upper bound. These are exact-arithmetic
convex statements.

The implementation does not declare success merely from an internal
ADMM residual. At each certificate check:

- Form the returned sparse part from the original A-L and evaluate
  its original feasibility residual separately from the raw ADMM
  residual.
- Verify a direct SVD of the actual represented L by reconstruction
  and orthogonality. Compute a numerical upper estimate of its nuclear
  norm using factor operator-norm estimates and a reconstruction-error
  allowance. Gram reduction envelopes depend on the squared Frobenius
  norms of the represented bases; the absolute reconstruction-product
  envelope uses the sum of singular magnitudes times their operator
  norm estimates, not merely their Euclidean singular norm. Separate
  reduction and gradual-underflow margins are included.
  The weighted L1 norm of the mathematical corrected S=A-L is
  reduced with original signed products, rather than relying on
  possibly rounded stored differences. At the analytic nuclear-only
  endpoint, the original normalized input and low-rank candidate are
  the very same Matrix object: their exact difference and weighted L1
  cost are zero, so the exact accumulator need not add cancelling
  products. Every distinct Matrix pair retains the original signed
  reduction, including all iterative and sparse-only certificates.
  Feasibility, objective envelopes, dual checks and work limits are
  unchanged.
- Construct a dual candidate from the multiplier direction, independently
  normalize its spectral and entrywise constraints with conservative
  numerical allowances, and evaluate the original signed dual dot
  product. A negative candidate lower bound is replaced by the
  feasible zero dual.
- Evaluate the relative objective gap from the numerical primal upper
  and dual lower estimates. Both bounds share a reported objective
  exponent in normalized units (the physical objective scales by
  the additional data exponent). Tiny positive objectives need not
  be rounded through an absolute binary64 value.

These are a posteriori numerical checks and estimates, not formal
interval-arithmetic proofs. A successful numerical gap and feasibility
check addresses the specified convex objective; it does not
establish uniqueness, recovery of planted factors, prediction on
unseen data, or a statistical or scientific model interpretation.

## Work and results

The fixed ADMM penalty is in normalized data units. The caller sets
the maximum iteration and SVD attempt counts (including certificate
SVDs) and certificate interval. A certificate is evaluated at the
specified interval and the final iteration; a tighter interval can
trade extra SVD work for earlier stopping. Work exhaustion or numerical
failure retains the last evaluated feasible-pair/dual certificate,
with incomplete status. Completed ADMM iterations and the iteration
of the returned certificate are reported separately. An unverified
solution is never declared complete merely because a work limit was met. The initial corrected
sparse-only baseline is feasible and evaluated without an SVD; the
analytic endpoints may require SVD work even when no iterations are
allowed.

Completion requires the numerical relative gap and the outward
numerical upper estimates of raw-iteration and corrected-pair relative
feasibility to meet the caller's actual tolerances. The observed
relative residuals are also reported. Norm ratios retain the residual
significand and exponent through division, so a rounded absolute
subnormal norm cannot hide a larger relative residual. The outward
estimates account separately for ordinary subtraction arithmetic,
normal exact-sum materialization, and norm reduction; exact zero or
subnormal signed sums add no per-entry rounding allowance. None of
these estimates is a formal interval certificate. The checked dense workspace
entry limit is not a process memory limit.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;
Matrix a=Matrix::Zero(4,4);
a.topLeftCorner(3,3).setConstant(.4);
a(3,3)=2.;
PrincipalComponentPursuitOptions options;
options.sparse_weight=.5;
auto result=principal_component_pursuit(a,options);
// The exact convex objective has value 3*.4 + .5*2 = 2.2.
// Inspect result.complete(), result.relative_gap and both original
// feasibility diagnostics; the reported bounds are scaled.
```

For this block example a feasible dual with a constant 1/3 dense-block
entry and isolated diagonal .5 proves the displayed exact objective.
It does not imply recovery of arbitrary planted decompositions.

# Finite-horizon discrete Gramians

Use `finite_horizon_gramian_factors(model, samples)` to quantify how a
linear state-space system can respond to a finite input record or reveal
its starting state through a finite output record. Unlike the
[infinite-horizon reduction method](model-reduction.md), this method does
not require a Schur-stable state matrix. It therefore also handles
integrators and finite-window analysis of open-loop unstable dynamics.

For `x[k+1] = A*x[k] + B*u[k]` and `y[k] = C*x[k] + D*u[k]`, define

\[
W_r(N)=\sum_{k=0}^{N-1} A^k B B^\mathsf{T}(A^\mathsf{T})^k,\qquad
W_o(N)=\sum_{k=0}^{N-1}(A^\mathsf{T})^k C^\mathsf{T}C A^k.
\]

The first matrix concerns N state transitions; the second concerns the N
outputs at nodes 0 through N-1 with known inputs removed. The direct
feedthrough D does not change these state Gramians. They are **sample
sums**, not continuous integrals. They use the Euclidean norm of the
supplied input and output coordinates. Scale those coordinates deliberately
before interpreting energy or comparing systems with different units.

The function returns `reachability` and `observability` factors F_r
and F_o, such that W_r = F_r F_r^T and W_o = F_o F_o^T. Each factor has n
rows and at most n columns. For zero samples or an exactly zero factor the
representation has n rows and zero columns. The width is not a numerical
rank estimate; use singular values and domain-appropriate scaling/tolerances
to assess accessible or distinguishable directions.

For example, the zero-input output energy over the measured nodes from x0
is ||F_o^T x0||^2. The reachability Gramian describes the image of the
finite input-energy ball. For a controllable horizon, the minimum summed
squared input required for a specified displacement from the unforced
trajectory is d^T W_r^{-1} d; only displacements in the Gramian range are
feasible when it is singular. Prefer operations on the factor rather than
forming an inverse or squaring its condition number. The library does not
compute a control sequence or enforce constraints in this analysis.

## Algorithm

For a block of p samples, let P=A^p. The reachability root of the next q
samples is translated by P:

\[
W_r(p+q)=W_r(p)+P W_r(q)P^\mathsf{T}.
\]

The corresponding observability update uses P^T. Concatenate the respective
roots, then compress a wide root X using QR of X^T, so X X^T = R^T R.
The shared square-root kernel uses ordinary Householder QR when safe, exact
per-state binary equilibration when scales differ greatly, and exponent-aware
Givens rotations if a tiny within-column rotation has a representable product
in another column. Rotations with normal coefficients screen each output
independently; a common exact binary power lift permits tiny products to be
summed before rounding subnormal outputs. Uncertain ranges retain the
separate exponent calculation. Factors are returned in original units. The algorithm
never subtracts two Gramians or needs either Gramian to be nonsingular.

Binary decomposition of the requested horizon composes blocks of sizes
1, 2, 4, and so on. An exactly represented signed-permutation transition
is propagated and squared by integer row indices and signs. If a power
of such a transition is exactly +I or -I, repeating whole covariance
blocks only scales their roots by the square root of the remaining block
count; any earlier prefix is merged once. No approximate identity or
stability tolerance triggers this shortcut. The protected Givens fallback
also uses ordinary normal-range rotations when every participating term
is representable, retaining separate binary exponents when actual range
risk requires them. The number of transition squarings and root
compressions grows logarithmically with N; dense work is O(n^3 log N)
after the initial input/output compression, with O(n^2) work storage.
Exactly disconnected structural components with neither an input nor an
output are omitted from power arithmetic. No small nonzero coefficient
is deliberately discarded by a rank or stability tolerance.

When transition powers would overflow or underflow, the shared binary
kernel stores a mantissa and signed exponent for each entry, and uses
locally aligned exact binary product sums before rounding the propagated
factors. A common binary exponent is used for ordinary mantissa matrix
products whenever every nonzero power entry is within a safe range. Propagated
root columns have separate temporary scales. Per-dot cancellation/range
screens use the sum of absolute product magnitudes and a conservative
underflow bound; uncertain dots are recovered from the original represented
factors, never from a temporary normalized zero. Portable two-limb exponents
cover the full signed 64-bit horizon;
widely separated product exponent groups are accumulated exactly until a
nonzero leading sum remains, after which only provably below-roundoff lower
groups can be omitted. Ordinary squares or entire factor products computed as zero or
nonfinite are rechecked, and potentially subnormal products are computed
in extended range before summation. A three-state pure delay with an
intermediate A^2 outside binary64 can therefore still give its full finite
Gramian. If an extended power becomes so small that even the largest
representable finite factor gives a product below a denormal quantum,
subsequent powers shrink still further; only then may the representationally
zero tail be omitted. This is not a rank or stability tolerance.

This is a finite double-precision computation, not an all-range
certificate. Connected dot-product exponent spans beyond the exact accumulator's
safe window, numerical exponent overflow, or unrepresentable propagated
or compressed factors are reported as overflow errors. Ill-conditioned or
cancelling finite products may still lose information through rounding.
Forming F F^T may itself exceed double's range even when the factor
is representable. Work in the factor coordinates or rescale the model
as necessary.

## Example and verification

Run `example_finite_horizon_gramians` for a sampled position/velocity
integrator. It checks both Gramians against the exact sums of the integers
and their squares, and evaluates the finite-record output energy.

`tests/test_finite_horizon_gramians.cpp` in the source distribution covers
stable and unstable scalar sums, integrators, coupled matrix recurrences,
zero and rank-deficient directions, disconnected dynamics, very large
sample counts, reciprocal scaled pure delays, correlated multiport systems,
subnormal and cancelling products, tiny Givens rotations, and factors
representing different state units.

From a source build, the optional `benchmark_finite_horizon_gramians`
target times the identity-transition analytical reference at ordinary
horizons and at the largest supported signed 64-bit horizon. Results
describe the current machine and chosen model only; they are not a
general speedup claim over another implementation.

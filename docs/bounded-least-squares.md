# Bounded-variable linear least squares

`solve_bounded_least_squares` fits a linear model when physical
coefficient limits are known independently of the observations. It
extends [nonnegative least squares](nonnegative-least-squares.md) to
arbitrary finite/infinite lower and upper bounds, fixed variables and
unrestricted variables. Unlike forming a box quadratic from normal
equations, the passive problems are solved directly on the design
matrix. It is not a general equality-constrained or nonlinear least-squares
solver.

```cpp
#include <control_library/bounded_least_squares.hpp>

using namespace control_library;
const Matrix A=Matrix::Identity(2,2);
Vector b(2); b << 3., -4.;
const auto fit=solve_bounded_least_squares(
    A,b,Vector::Constant(2,-1.),Vector::Ones(2));
if (fit.complete()) {
    // fit.coefficients = (1, -1).
}
```

All design and observation values must be finite and the design must
be nonempty. An empty lower vector means no lower bounds; an empty
upper vector means no upper bounds. Supplied vectors must have one
entry per parameter, with finite limits or negative infinity for a
lower limit, positive infinity for an upper limit. Equal finite bounds
fix a coefficient. Inverted bounds and an out-of-box warm start are
invalid input and throw; valid independent component bounds always
have a nonempty feasible box.

## Feasible active-set correction

The objective is

```text
minimize (1/2) ||A x-b||_2^2
subject to l_i <= x_i <= u_i.
```

Start from the user-supplied finite feasible `initial` or the coordinatewise
projection of zero onto the box. Unfixed interior variables are passive,
and a violated active-bound coordinate is admitted according to the largest
confirmed componentwise normalized physical KKT violation.

With current residual r=A x-b, passive set F and all other coordinates
held at their current bounds, solve the correction problem

```text
p_F = argmin ||A_F p_F + r||_2^2.
```

The correction rather than a separate shifted observation vector
keeps active coefficients fixed and retains the current null-space
representative in rank-deficient cases. If the full correction violates
a bound, move only to the first physical boundary (both lower and upper
bounds are considered), set the hit coordinates to their exact represented
bounds, remove them from the passive set, and solve the reduced passive
problem. Bounds and membership are enforced in the original coordinates,
not using an arbitrary near-bound epsilon. An unchanged admission that
returns to its bound is blocked until the accepted iterate changes, rather
than admitting the same unresolved coordinate indefinitely.

Passive columns are positively equilibrated by powers of two. A
full-column-rank pivoted QR with safely separated pivots is attempted
for coupled columns when the requested rank cutoff is at most 1e-12
and `force_svd` is false. Poor rank/conditioning, an unresolved scaled
right-hand side, or a dubious QR projected residual trigger a thin
rank-revealing SVD; a larger explicit cutoff selects that route directly.
A zero singular direction can be discarded only by the chosen relative
rank criterion; the original-data KKT conditions remain required.
The rank-deficient correction is minimum norm in the retained
column-equilibrated variables, not a promise that the final original
coefficient vector is a globally minimum-norm minimizer. Rank deficiency
and a nonunique minimizer are legitimate outcomes. Exactly disjoint
column support is handled by independent scalar moments, directly
clipping an unrestricted fit to its bounds, even if the unrestricted
scalar coefficient is outside binary64 range.

Column normalization verifies that no nonzero represented design entry
was silently lost. Extreme residual, coefficient-correction and
first-boundary ratios use binary significands/exponents and original
signed products. In particular a correction can exceed physical double
range while its accepted shortened movement remains representable.
The solver reuses a passive factorization for up to
`maximum_refinements` correction attempts as needed; a numerical rank
cutoff or insufficient range can still prevent a certified fit.
No A^T A matrix is formed.

## Original-data box KKT certificate

Let

```text
r_i = sum_k A_ik x_k - b_i,
g_j = sum_i A_ij r_i,
d_j = sum_i |A_ij| (|b_i| + sum_k |A_ik x_k|).
```

Exact first-order optimality for this convex problem requires
g_j=0 for interior coordinates; g_j>=0 at a lower bound,
g_j<=0 at an upper bound; fixed variables impose no stationarity
condition. The maximum directional violation is compared with
`relative_kkt_tolerance * d_j`. A zero denominator from an objective-independent
direction contributes no violation. This componentwise backward-error
scale avoids mixing unrelated observation units indiscriminately.
Positive tolerance is a certificate at that numerical scale, not a
guarantee on the exact parameter error of a nearly unidentifiable model.

Ordinary-range residual/gradient arithmetic is accepted only with
a conservative forward-error allowance; ambiguous decisions and
extreme ranges use exponent-separated original residual and
gradient sums. At a near-tolerance inequality the implementation
accumulates original signed triple products for the gradient and its
positive denominator, then uses an outward quotient bound. This is
independent of the passive factorization and rank cutoff. An unresolved
numerical boundary is not reported as exact stationarity.
The reported `relative_kkt` can include a roundoff allowance and is
therefore a conservative numerical diagnostic, not simply the
rounded norm of a projected update. The original physical coefficient
bounds must hold exactly before success.

Only a successful result exposes `coefficients` and `residual`.
The original physical residual uses exact signed accumulation before
rounding to binary64; a component, and the separately computed normalized
residual norm, may be infinite if the actual diagnostic is beyond
double range. A finite coefficient vector and an original KKT
certificate can remain valid in that case, for example when all
variables affecting a very large residual are fixed. Incomplete
computations return `max_iterations`, `tolerance_not_met` or
`numerical_failure` and no coefficient vector; no numerical rank
failure is mislabeled as box infeasibility.

`maximum_passive_solves` bounds passive-set solve attempts; zero
verifies the supplied/projected initial point only.
`maximum_refinements` bounds additional corrections with the same
factorization. Counters separately record QR and SVD factorizations,
bound admissions, physical boundary hits and refinements. Warm starts
can reduce passive work for nearby fitted problems, but an incorrect
active-set guess may offer no benefit.

## Verification and paired performance

Dedicated tests include separable signed/fixed/unrestricted variables,
release of upper bounds, simultaneous lower and upper hits, rank-deficient
coupled passive sets, zero columns, column units spanning 1,800 binary
exponents, overflowing corrections or unrestricted scalar fits with
finite box solutions, an unrepresentable unrestricted optimum, and an
unresolved strict physical KKT test after a numerical rank cutoff.
On 128 independent planted analytical KKT systems both guarded QR/SVD
and forced SVD returned maximum parameter error 1.47327e-13. The 192
independent exhaustive box-face references (including 48 wider-than-tall
systems) gave maximum unique-solution error 8.882e-16 for the guarded
route and 1.110e-15 for forced SVD, with maximum original unweighted
squared objective gap 1.041e-17. The guarded route made 137 boundary hits
and 110 admissions across those reference problems.

An optional independently implemented Python Fraction oracle has no
third-party Python dependencies:

```sh
python tests/bounded_least_squares_exact_reference.py build/test_bounded_least_squares
```

Use the test executable path for the chosen build configuration. This
oracle enumerates small full-rank box faces and solves exact rational
normal equations for the independent reference, checks original-data
exact rational KKT inequalities, and compares returned physical
parameters with the independently rounded solution. On 384 deterministic
dyadic cases with disparate column units (exponents from -900 to 900),
mixed finite/infinite/fixed bounds and cold or feasible warm starts,
both routes returned 2,016 of 2,704 coordinates exactly equal to the
rounded rational oracle. Maximum absolute error in column-scaled
units was 4.64906e-16. Very small reference coordinates can have many
ULPs of relative error (observed maximum 666 ULP), so this is not a
claim of correctly rounded coefficients or bounded relative error
near zero. No false successful physical KKT certificate or missed
certifiable oracle solution was observed. This is finite empirical
verification, not a proof over all floating-point inputs.

Build the optional paired benchmark using
`cmake --build build --config Release --target benchmark_bounded_least_squares`.
It compares a cold guarded QR route with a feasible **correct-support**
warm start and the same warm start forced through SVD. The 256-row,
48-variable fixture has an independently planted optimum with 16
interior, 16 lower-active and 16 upper-active variables; both warm
and cold routes use the same physical KKT tolerance and known answer.
Seven alternating-order batches of five solves follow warmup.
Three paired optimized GCC 14.2/Eigen 3.4.1 run medians were
2.388/2.753/2.538 ms cold QR, 0.448/0.480/0.516 ms warm QR and
0.640/0.766/0.614 ms warm SVD. Median run medians give 5.28-fold
lower elapsed time for the known-correct-support warm start versus
cold, and approximately 1.33-fold lower elapsed time for warm QR
versus forced SVD on this fixture. Cold used 44 passive solves,
39 QR factors, 32 admissions and 16 boundary hits; warm needed one
passive solve, one factorization and no admissions/hits. All routes
matched the analytical solution to 2.776e-15 maximum coefficient
error, original normalized KKT <=4.377e-12, and residual norm
5.13908126517.

In a paired before/after implementation comparison, preserving exact
physical residual/gradient sums but omitting unused forward/scale
accumulations reduced median run medians from 3.392 to 2.538 ms cold
QR, 1.096 to 0.480 ms warm QR, and 1.103 to 0.640 ms warm forced SVD.
Reported work counts, coordinate errors, physical KKT values and
residual diagnostics were identical. This comparison does not imply
a universal speedup relative to other bounded least-squares
implementations; active-set behavior, warm support accuracy, design
conditioning, compiler and hardware all matter.

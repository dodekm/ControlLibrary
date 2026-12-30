# Group-sparse linear least squares

`solve_group_sparse_least_squares` fits a linear model with a group Lasso
penalty and optional nonnegative coefficients. It supports the case where
several related regressors should enter or leave together, such as a channel's
set of impulse-response coefficients or a collection of related model
parameters. This complements scalar [L1 proximal gradient](l1-proximal-gradient.md),
[nonnegative least squares](nonnegative-least-squares.md), and ordinary
bounded least squares. It does not infer a group partition, prove that a
selected group is scientifically identifiable, or provide confidence
intervals. A penalty can trade variance for biased coefficients.

```cpp
#include <control_library/group_sparse_least_squares.hpp>

using namespace control_library;
const Matrix A=Matrix::Identity(2,2);
Vector b(2); b << 3., 4.;
std::vector<Eigen::Index> offsets{0,2}; // one group
Vector penalties=Vector::Constant(1,2.);
const auto fit=solve_group_sparse_least_squares(A,b,offsets,penalties);
if (fit.complete()) {
    // fit.solution = (1.8, 2.4).
}
```

All design and observation values must be finite. Groups are a disjoint
**contiguous** partition of the coefficient vector: offsets begin at
zero, strictly increase and end at n. Reorder columns and map the returned
coefficients back if a desired partition is noncontiguous. One finite
nonnegative penalty is supplied per group; zero means unregularized.
The optional `nonnegative` mask has one entry per coordinate (0 means
unrestricted, 1 means nonnegative). An empty mask selects unrestricted
coordinates. A finite feasible `initial` provides a warm start;
otherwise the solver starts at zero.

## Group proximal block algorithm

The problem is

```text
minimize (1/2) ||A x-b||_2^2 + sum_g lambda_g ||x_g||_2
subject to x_i >= 0 for each selected coordinate i.
```

All groups are updated cyclically. For a block gradient
`g_g = A_g^T(A x-b)`, a positive step t and its cone K_g, use the
group proximal map

```text
z   = P_(K_g)(x_g - t g_g)
x_g = max(0, 1 - t lambda_g / ||z||_2) z   (zero if z=0).
```

Projection onto K_g sets only selected negative coordinates to zero,
then group soft-thresholding shrinks the entire remaining block
radially or sets it exactly to zero. This is the prox of the group norm
plus the selected coordinate-cone indicator, not independent L1
thresholding of each coefficient.

The default group curvature L_g safely bounds the squared spectral norm
of A_g. The Frobenius squared norm is a general upper bound. When exact
disjoint row supports establish orthogonal columns, or for groups of at
most 16 columns an exact signed product check proves orthogonality,
the solver uses the maximum squared column norm instead. The small
orthogonality check first screens clearly nonzero cross-products in
ordinary range, then uses exact accumulation to prove zero; **no**
small nonzero correlation is treated as orthogonal. Column norms are
accumulated in exact binary moments and the positive step curvature
is rounded outward. Zero-design groups with positive penalty directly
become zero; a zero-design unpenalized group retains the feasible
initial representative. Set `use_group_curvature=false` to use the
shared full-design Frobenius bound in all informative groups. This
changes the optimization metric but not the physical certificate.

Each block starts with step 1/L_g (or the shared conservative bound).
Positive curvature, gradients, steps and group norms are represented
with significands and binary exponents when intermediate physical
products or norms would over/underflow; the actual coefficient
vector remains binary64. The implementation uses at most
`maximum_block_trials` step proposals per block gradient, halving
the step for unusable or clearly increasing local objective proposals.
The residual cache for ordinary-range data is recomputed from the
actual accepted vector at the start of **every** sweep. Within a sweep
it is updated by the block residual change with a conservative error
allowance. Cancellation/range-sensitive objective-change checks use
original physical residual and difference products, and permit
roundoff-neutral proposals where a strict decrease cannot be resolved.
This is a safeguarded numerical proximal method, not a claim that
every accepted floating-point update strictly decreases the exact
objective. If cached block proposals are unusable, retry the block
with original-data gradients. When an ordinary sweep has no
represented change, try an exact-gradient sweep within the same
sweep budget; if still stalled, report the unmet certificate.
`force_exact_gradients` recomputes original gradients for every block
and skips the ordinary gradient cache.

There is no dense Gram matrix. Curvature computation uses O(mn)
products plus bounded-size orthogonality checks. Ordinary cyclic
block gradient/residual work is O(mn) per sweep (apart from
backtracking/fallback and certification). Exact physical gradients
and objective-change checks can be substantially more expensive near
cancellation or extreme scales; the ordinary and exact modes do not
have identical constant factors.

## Original-data group and cone KKT certificate

Let `g=A^T(Ax-b)` in original data units. For a nonzero group,
the group subgradient is `s_g=lambda_g x_g/||x_g||_2`. The
stationarity defect vector has entries:

- g_i+s_i for unrestricted coordinates or positive nonnegative
  coordinates;
- min(0,g_i+s_i) for selected nonnegative coordinates at zero.

Its Euclidean norm is the group defect.

At an entirely zero group, the correct condition is the **group dual
norm** `||P_(K_g)(-g_g)||_2 <= lambda_g`. The corresponding defect
is its nonnegative excess over lambda_g. The cone removes only
positive gradients at selected nonnegative coordinates. In particular
a large nonviolating positive gradient cannot prevent an otherwise
optimal zero nonnegative group. Unpenalized groups use the same
conditions with lambda_g=0.

For either case success requires each group defect to be within the
user's physical tolerance

```text
tau_g = stationarity_absolute_tolerance
        + stationarity_relative_tolerance *
          (lambda_g + ||A_g^T b||_2 + L_g ||x_g||_2).
```

Here L_g is the **local** group curvature bound described above,
regardless of the metric used for the iterations. This group-local
relative scale avoids allowing an unrelated stronger orthogonal
regressor group to mask a weak group's physically resolvable
coefficient error. The original-data positive forward scale
`d_j=sum_i |a_ij| (|b_i|+sum_k |a_ik*x_k|)` is retained for
arithmetic-error screening, not added as an implicit tolerance floor.
The default absolute tolerance is zero and relative tolerance is
1e-10. Both are nonnegative, the relative tolerance is in [0,1),
and at least one must be positive. An extremely small requested
tolerance may be unattainable on binary64 coordinates; no silent
tolerance relaxation is used.

Each certification recomputes the original gradient rather than
trusting the incremental cache. Conservative norm/roundoff bounds
use ordinary arithmetic when decisive, and uncertain or extreme
cases sum original signed triple products before forming the
group/cone diagnostic. If a zero group's gradient components are
exactly representable in exponent-separated form, a supplemental
exact squared-norm proof can establish its dual-norm threshold even
at exact equality (e.g. 3-4-5) when norm-rounding uncertainty would
otherwise prevent certification. A rounded equality that hides a
nonzero squared tail does not pass that proof. At a nonzero, positive-penalty
group with exactly one represented nonzero coefficient, the exact group
subgradient has magnitude `lambda_g` at that coordinate with its sign,
and is zero elsewhere. If the usual certificate is inconclusive, an exact
original-product sum including this subgradient can prove zero projected
defect for every coordinate (including the nonviolating cone sign at
constrained zeros). This permits exact stationary axis-supported warm
starts to certify without unnecessary sweeps, even at extremely tight
positive tolerances. It does not certify a rounded zero hiding a nonzero
projected tail, replace an already decisive result, or extend to a general
nonzero multisupport group. Unresolved numerical inequalities cannot
establish success.

The result's signed original residual (rounded to binary64), norm,
penalty and objective diagnostics may exceed the finite double range,
even when the coefficient vector is finite. The group defect and
defect/tolerance diagnostics are approximate; check `complete()` for
the conservative certificate. Since this is convex, the exact
subgradient/cone conditions characterize a global minimizer, which
need not be unique. Positive tolerance is a physical numerical
stationarity certificate, not an exact real-arithmetic, parameter
error or statistical support guarantee. Incomplete results return
the last finite cone-feasible candidate with `max_iterations`,
`tolerance_not_met` or `numerical_failure`; do not use that
candidate as a certified optimum.

## Independent validation and paired performance

Focused tests cover orthogonal radial shrinkage with mixed cones and
zero penalties, nonunique rank-deficient group fits, zero-design
groups, invalid partitions/masks/weights/warm starts, budgets, exact
3-4-5 threshold and hidden squared-tail rejection, huge cancelling
products, group norms/curvature beyond binary64 and physical group
scales spanning 1,800 binary exponents. The 128 independent dense
orthogonal shrinkage references returned maximum coefficient error
7.128e-14 in 128 total sweeps after exact orthogonal curvature
detection (versus 9,520 sweeps and 1.279e-9 maximum error with the
conservative Frobenius group bound). This is a work-count comparison
on those analytical fixtures, not a measured elapsed-time ratio.
The 96 independently planted coupled group/cone KKT systems
returned maximum coefficient error 8.277e-10 and maximum objective
gap 6.505e-19 (eight cases also forced exact gradients).
An additional 32 coupled scale-invariant KKT systems with physical
group units separated by 1,800 binary exponents had maximum
normalized coefficient error 8.053e-10 and objective gap 5.421e-19.
Exact-gradient calculations were exercised on the latter systems.

Build the optional paired benchmark using
`cmake --build build --config Release --target benchmark_group_sparse_least_squares`.
It compares cold local-group curvature with cold shared full-design
Frobenius curvature and a local **correct-group-support approximate**
warm start on the same 32-variable, eight-group coupled-block fixture.
The independently planted KKT optimum, group-local physical
tolerance (1e-9 relative), nonnegative mask and penalty are identical.
All routes verify the known solution and independent original
group/cone inequalities, not only an iteration count.
In isolated GCC 14.2/Eigen 3.4.1 optimized comparisons, three
run medians (seven alternating batches of three solves each) were
1.285/1.272/1.239 ms local cold, 23.216/22.686/22.763 ms shared cold,
and 1.129/1.119/1.102 ms local warm. Median run medians give
approximately 17.9-fold lower elapsed time with group curvature
than the shared conservative bound, and 1.14-fold lower elapsed
time for the supplied warm start on this fixture. Actual sweep
counts were 95/1,241/83, block gradients 760/9,928/664,
changed block updates 475/5,798/415, and exact gradient retries
and backtracks zero. Maximum coefficient errors versus the
analytical optimum were 8.835e-9/6.976e-9/8.728e-9; all had
physical KKT ratios below one, the same displayed objective
2.18585489314, and five nonzero groups. This compares the specified
cyclic block metrics, not all available group Lasso solvers;
improvement depends on the design, penalties, accuracy,
warm-start quality, compiler, hardware and concurrent load.

The finite represented coefficient-group norm used in the stationarity,
penalty-change and final objective diagnostics does not allocate an intermediate
vector of scaled entries. The largest absolute coefficient gives the common
binary exponent; each coefficient is scaled directly to that exponent,
retaining the same chronological compensated square sum. Exponent-separated
gradient and residual vectors continue to use their existing scaled norm.
The physical penalty, certificate, update chronology and work limits are
unchanged, including zero and subnormal coefficient groups.

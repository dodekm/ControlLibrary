# Weighted capped simplex projection

`project_weighted_capped_simplex` solves the unique diagonally weighted
Euclidean projection onto a nonnegative box with fixed total mass. It is
useful for constrained mixture weights, resource budgets, probability
vectors and projected/proximal numerical algorithms. It complements
[nonnegative least squares](nonnegative-least-squares.md) and
[spectral projected gradient](spectral-projected-gradient.md), but does
not solve a general constrained QP, arbitrary signed equality or multiple
resource constraints.

```cpp
#include <control_library/capped_simplex_projection.hpp>

using namespace control_library;
Vector v(2); v << 1., 1.;
Vector q(2); q << 1., 3.;
const auto fit = project_weighted_capped_simplex(v, 1., q);
if (fit.complete()) {
    // fit.projection = (0.25, 0.75).
}
```

All input coordinates and positive metric weights must be finite.
Empty weights mean identity metric, empty lower bounds mean zero, and
empty upper bounds mean positive infinity. Supplied lower bounds must be
finite and nonnegative; upper bounds can be finite or positive infinity.
Equal finite bounds fix a coordinate. The requested mass must be finite
and nonnegative. The solver checks the represented sum of lower bounds
and, when all upper bounds are finite, the represented sum of upper
bounds with exact signed accumulation. A sum constraint that is
*mathematically infeasible* for these bounds returns `infeasible` with
no candidate, even if a rounded double sum would hide the violation.
Tolerances do not enlarge the feasible range for this test.

## Scalar dual projection and exact breakpoint order

The problem is

```text
minimize (1/2) sum_i q_i (x_i-v_i)^2
subject to sum_i x_i = b, 0 <= l_i <= x_i <= u_i.
```

For the positive-multiplier convention `+lambda(sum_i x_i-b)`,
stationarity gives

```text
x_i(lambda) = clip(v_i - lambda/q_i, l_i, u_i).
```

The total mass is a continuous nonincreasing piecewise-affine function
of lambda. A variable enters the free set as lambda decreases through
`q_i(v_i-l_i)` and, for finite upper bounds, leaves it at
`q_i(v_i-u_i)`. Sorting these events and sweeping in decreasing order
identifies the interval containing the desired mass. Free slopes are
sums of inverse weights; fixed coordinates do not generate events.
A mass plateau can admit an interval of lambda values even though the
strictly convex primal solution is unique.

Breakpoints, reciprocal weights and widths use binary significands
and exponents to avoid impossible raw products or reciprocal overflows.
Event comparisons use a guarded normalized comparison and exact
original weighted product differences when the rounded values tie or
nearly tie. When two events have exactly equal represented bound, input
and positive weight operands, the original weighted expressions are identical
and may be grouped without a full accumulator, even at distinct indices or
with signed zeros. Equal rounded products of different expressions still
require the exact comparison. Distinct breakpoints hidden by a huge common dual shift
are not grouped artificially. The ordinary slope sweep predicts an
interval, which is independently checked. If removal of a dominant slope
loses much weaker terms in the scaled sum, or a proposed interval fails
the original-coordinate certificate, the solver retries using direct
mass-order evaluations at the sorted breakpoints with binary search.
Clearly separated direct mass comparisons use a conservative ordinary
arithmetic screen; uncertain cases recompute from the exact anchored
products. Set `force_direct_search` to skip the sweep.

For a proposed interval with anchor lambda0 corresponding to event j
at bound c_j, the initial free coordinates are evaluated from

```text
q_i v_i - q_j(v_j-c_j)
---------------------- .
          q_i
```

The numerator is accumulated exactly before normalized division.
This avoids rounding lambda0 as one large physical number before
subtracting it from another. In particular, a vector of very large
identical values can still be projected to small equal shares.
An entering/leaving coordinate takes its original represented bound
exactly. A finite mass correction is distributed among the free
coordinates proportionally to their inverse metric weights; normalized
products preserve updates whose bare metric ratios would underflow.
Rounding-sensitive mass corrections are bounded by
`maximum_mass_corrections`. If a proportional update rounds away,
a single represented free-coordinate budget repair may be tried,
but only an independently passing post-repair certificate permits
success. No final numerical upper cap at the total mass changes
the stationarity test, which always uses the supplied original bounds.

There are at most 2n finite breakpoints and O(n) stack-free sweep
operations after O(n log n) sorting. Direct search makes O(log n)
mass-order evaluations of O(n) cost, plus a bounded number of
interval attempts. A fixed correction budget gives O(n log n)
work and O(n) storage apart from constant-size exact accumulator
operations; no dense Hessian or normal equations are formed.
The two interval-search routes have different constants and neither
is guaranteed to be faster on every fixture.

## Physical budget and KKT certificate

The finite returned box candidate must obey its original bounds
exactly. The exact sum residual must satisfy

```text
abs(sum_i x_i - b) <= mass_absolute_tolerance + mass_relative_tolerance*b .
```

The stationarity tolerance is in **variable units**, so each individual
dual interval uses `t_i = q_i*(stationarity_absolute_tolerance +
stationarity_relative_tolerance*b)`. In particular it does not
scale with a large unrelated v_i or shared multiplier offset that
could hide a wrong allocation of a small budget. Writing
`g_i=q_i(v_i-x_i)`, a common multiplier must belong to:

- `[g_i-t_i, g_i+t_i]` for an interior coordinate;
- `[g_i-t_i, +infinity)` at an original lower bound;
- `(-infinity, g_i+t_i]` at an original upper bound.

Fixed coordinates impose no multiplier restriction. The solver first
tries to prove these inequalities for one finite represented multiplier
using normal products with a conservative forward-error allowance.
Underflow, overflow, severe cancellation or near ties go through exact
endpoint comparison. The exact route compares the greatest lower
endpoint to the smallest upper endpoint using the expanded original
weighted products and tolerance terms. Thus a rounded common dual
offset cannot conceal a violation smaller than an ULP of that offset.
Both the budget and stationarity relative tolerances default to
64 binary64 machine epsilons and must be in [0,1); the absolute
tolerances are nonnegative and default to zero. A zero tolerance
requires the corresponding exact represented conditions, which
may not be attainable for a real-valued optimum in binary64.

`multiplier_fraction` and `multiplier_exponent` give an approximate
representative of the admissible numerical interval; the double
`multiplier` may overflow for a valid projection. This is not a
promise that the multiplier is unique, or that its rounded diagnostic
alone certifies stationarity. For example, with v=(7,4,8,-8),
q=(1,1,1/8,1/8), lower zero and caps (1,6,8,8), total mass b=1 gives
the unique projection (1,0,0,0), but the exact multipliers fill [4,6].
At that kink the one-sided slopes of the optimal value against b
are -6 and -4, rather than a unique marginal price. At b=3.5,
b=4 and b=4.5, the unique ordinary multipliers are 1.5, 1 and
17/18, respectively.

When `complete()` is true the represented original-coordinate budget
and stationarity criteria passed. A positive numerical tolerance
does not certify zero real-arithmetic error. A finite candidate on a
failed certificate can be useful for diagnosing convergence, but
`tolerance_not_met` must not be interpreted as a mathematically
infeasible box. For example, two equal free coordinates sharing one
minimum positive subnormal unit have no binary64 representation with
both exact sum and exact stationarity; a sufficiently relaxed user
stationarity tolerance may admit a represented single-coordinate repair.
The weighted distance is a separate diagnostic derived from exact
expanded weighted squares and a normalized square root. It can be
infinite when the true distance is out of the range of double even
though the projection itself is certified.

## Verification and paired performance

The dedicated tests exercise analytical weighted projections, fixed
coordinates and both active bounds, infeasible lower/upper sums,
a nonunique dual plateau and adjacent active-set changes, huge
common offsets, distinct hidden breakpoints, cancellation of a
dominant free-set slope, inverse metric ratios spanning 1,800 binary
exponents, subnormal mass repairs, and exact zero-tolerance criteria.
On 128 independent planted KKT solutions both sweep/direct returned
the exact coordinates. On 192 independent exhaustive 3^n box-face
references both routes had maximum coefficient difference 4.441e-16,
with maximum sweep sum-of-weighted-squares gap 1.936e-15.

An optional independently implemented Python Fraction oracle has
no third-party Python dependencies:

```sh
python tests/capped_simplex_exact_reference.py build/test_capped_simplex_projection
```

Use the test executable path for the chosen build configuration.
The oracle enumerates box faces with exact rational arithmetic (not
a breakpoint sweep), and independently checks the represented mass
and common multiplier inequalities. On 384 deterministic adversarial
dyadic cases with huge shared offsets, widely varying metric weights
and finite caps, the guarded sweep retried direct search 39 times.
Both routes matched 3,058 of 3,066 independently rounded coordinates
exactly; all others were within 1 ULP. Maximum mass-normalized
coordinate error was 1.110223e-16. No false successful budget/KKT
certificate or missed certifiable oracle fit was observed. This is
finite empirical verification, not a proof over all floating-point
inputs.

Build the optional paired benchmark using
`cmake --build build --config Release --target benchmark_capped_simplex_projection`.
It compares the robust sweep and robust direct routes on the same
16,384-dimensional bounded weighted fixture, plus an independent
ordinary-range long-double bisection. The solver routines include
physical certification and diagnostics; the simple independent
bisection does not. Seven alternating-order batches of three solves
are measured per run after warmup. Final GCC 14.2/Eigen 3.4.1 optimized
run medians were 11.794/11.013/13.176 ms for sweep, 11.633/10.949/11.768 ms
for robust direct search, and 2.901/2.927/3.316 ms for the ordinary
reference. Both robust routes produced identical represented
coordinates; maximum difference against the reference was 2.22045e-16,
weighted squared distance gap 3.15303e-14 against 3169.28694952, and
signed mass residual 2.84291e-14. The sweep examined 14,820 of 32,768
breakpoint groups and the direct method used 15 guarded mass comparisons
(no exact mass-order fallback on this fixture); both certified the
same single candidate by the conservative ordinary multiplier screen.
Earlier exact-heavy prototype run medians were 27.959/66.011 ms on
the same sweep/direct fixture with the same numerical outcome; the
final screen and comparator changes substantially reduced those
observed timings. This development comparison is not a controlled
cross-binary performance proof. The final robust direct route was
slightly faster than sweep on this fixture, and the simpler reference
was faster still. The verified range/certification guarantees and
different cost scaling are the relevant tradeoffs, not a universal
speed claim.

# Safeguarded Anderson acceleration for fixed points

`solve_fixed_point_anderson` seeks a solution of a deterministic map equation
`G(x) = x`, when the application supplies a map rather than an analytical
Jacobian. This is useful for slowly converging implicit numerical updates,
self-consistent model calculations or iterative model calibration. It
complements [analytic Newton root finding](nonlinear-system-newton.md); it
does not estimate parameters or solve a constrained optimization problem
automatically.

```cpp
#include <control_library/anderson_acceleration.hpp>
#include <cmath>

using namespace control_library;
const auto fit = solve_fixed_point_anderson([](const Vector& x) {
    return Vector::Constant(1,std::cos(x(0)));
},Vector::Constant(1,.5));
if (fit.complete()) {
    // fit.solution(0) is approximately 0.7390851332.
}
```

## Mathematical update

Let `F_k = G(x_k) - x_k`, and let positive component scales define
`S = diag(s_i)`. The fixed-point residual is not a step or an objective
gradient. For a fixed damping `0 < beta <= 1`, define the represented
relaxed map `P_k = (1-beta)x_k + beta G(x_k)`. Ordinary Picard iteration
proposes `x_(k+1) = P_k`.

Anderson uses the latest accepted secant history (at most
`min(history_depth, n)`), with each column of `D_F` the difference
`F_(j+1) - F_j` and the corresponding column of `D_P` the difference
`P_(j+1) - P_j`. The type-II multisecant proposal is

```text
gamma = argmin || S^-1 (F_k - D_F gamma) ||_2,
x_trial = P_k - D_P gamma.
```

A thin SVD of the normalized, small residual-history matrix computes the
minimum-norm coefficients over retained singular directions; there is no
normal matrix or full-dimensional Jacobian. The default relative singular
cutoff is `max(1e-12, 64 epsilon max(n,m))` for dimension `n` and
history length `m`; a user can set a relative cutoff in [0,1).
A rank-deficient system is not a root certificate. All-zero differences,
unusable range, or coefficients beyond `coefficient_limit` discard the
proposal rather than silently clipping it. History storage is O(n m), and
the small dense thin-SVD cost is O(n m^2) for m <= n.

The algorithm stores scaled residual components as signed binary
significands and exponents, so dividing a very large or very small residual
by its scale cannot silently overflow or underflow a quotient before
normalization. A normalized history that cannot represent a nonzero
component is discarded. Physical convex relaxation and extrapolation use
the ordinary fused arithmetic path, with signed binary accumulation in
cancellation-sensitive or out-of-range intermediates. Each iterate still
uses binary64 original coordinates and a finite represented map output.

## Globalization, budgets and status

Every proposed point is checked by a fresh map evaluation (or an identical,
already-evaluated rejected candidate is reused, since the map must be
deterministic). A non-root accelerated proposal must strictly decrease the
scaled infinity norm and satisfy the requested `acceptance_factor` fraction
of the current norm. An invalid, unchanged, excessive or inadequately
decreasing accelerated proposal resets the history; the solver then tries
the damped Picard map, halving damping on nondecrease or invalid output.
Picard itself also requires strict residual decrease unless it reaches a
certified root. Rounded norm ties use cross-multiplied original physical
residual inequalities, preserving decreases below an ULP in the displayed
norm. A failed trial with stricter acceleration acceptance may still be a
valid Picard step.

This safeguard is deliberately local: a general nonlinear map may have no
fixed point, several, divergent or oscillatory Picard iterates, or require
a temporarily increasing residual to reach a root. Monotone safeguards can
stall even when a solution exists. Neither existence, uniqueness,
contraction, nor global convergence is certified. For a known contraction
with factor q < 1 in the chosen scaled infinity norm, the usual residual
error bound is ||S^-1(x-x*)||_inf <= ||S^-1 F(x)||_inf/(1-q); the solver does
not infer q. An acceleration can increase calculation cost for inexpensive
maps, badly conditioned histories, or already fast Picard iterations. Set
`history_depth=0` for the same safeguarded Picard baseline.

Inspect `status`, not just the norm or last update size. Success requires
every original component to obey

```text
abs(G_i(x) - x_i) <= residual_tolerance * residual_scales(i).
```

Empty scales mean unit scales. At close boundaries this compares the
physical represented subtraction and product using exact binary accumulation,
not a rounded quotient. The exposed `scaled_residual_norm` is an approximate
double diagnostic, which may overflow or underflow for extreme physical
units; the direct physical test determines success. `map_value` is the
actual callback output at `solution`, and `residual` is its binary64
subtraction from the solution, possibly infinite if truly out of range.
If the initial evaluation fails, these vectors are empty. No candidate
failure is reclassified as infeasibility.

`maximum_iterations` limits accepted updates and can be zero.
`maximum_evaluations` includes the initial map call, all accepted updates
and rejected callback calls, including a nonfinite output or domain error.
It must be positive. `maximum_backtracking_trials` is a positive per-iteration
fallback proposal budget. Repeated identical coordinates are not evaluated
again within the same fallback. A strict evaluation/iteration budget can
terminate with `max_iterations`; stalling returns `tolerance_not_met`,
and failed evaluations without a valid trial can produce
`numerical_failure`. A successful initial or final evaluated point takes
precedence over the iteration limit. A wrong map dimension is invalid
input and throws; domain errors and `NonfiniteEvaluation` reject a trial,
and unrelated callback exceptions propagate. The map must return finite
values at acceptable points and not depend on prior callback order.

## Verification and paired performance

The dedicated test exercises the cosine fixed point, dependent residual
history, out-of-domain and finite-worse accelerated proposals, nonfinite
Picard backtracking, guarded coefficients, strict acceptance reuse at an
exact callback budget, divergent maps, rounded physical residual/merit ties,
subnormal thresholds and overflowing norms. It pairs accelerated and
unaccelerated solves on 128 independent dense affine contractions with
analytically known fixed points. With a 1e-11 criterion, the worst
root error was 1.27545e-11 and the largest accelerated residual 9.84837e-12;
callbacks totaled 1,748 and 4,127, respectively. A further 128 affine
contractions with damping and acceptance-factor variation and physical
units spanning 1,800 binary exponents returned maximum normalized root
error 1.22967e-11 and residual 9.9315e-12.

Build the optional paired benchmark using
`cmake --build build --config Release --target benchmark_anderson_acceleration`.
This fixture is a 128-dimensional symmetric affine contraction with four
distinct slow eigenvalues (0.94, 0.97, 0.99, 0.995), an independent
Hadamard-basis construction, and an analytically known fixed point. Both
routes use the same starting vector, map and 1e-10 actual-residual
criterion. The benchmark verifies the original residual and known solution
and reports seven alternating-order batches of five solves after warmup.
In isolated GCC 14.2/Eigen 3.4.1 optimized comparisons, three run medians
were 16.663/19.925/19.880 ms for Picard and 0.1574/0.2115/0.2092 ms for
Anderson. Median run medians give approximately 95-fold lower elapsed
time on this deliberately slow four-mode fixture. Callback counts were
2,960 vs 13 (227.69-fold fewer), with residuals 9.97912e-11 and 9.23771e-11
and true root errors 1.99582e-8 and 1.84113e-8. Anderson accepted nine
accelerated updates and restarted twice. Timing and improvement depend
strongly on map cost, spectrum, history conditioning, hardware and
convergence; this result is not a universal speed claim.

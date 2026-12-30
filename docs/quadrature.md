# Adaptive Gauss–Kronrod quadrature

`integrate_gauss_kronrod` in `control_library/quadrature.hpp` computes an
ordinary definite integral over finite bounds. A scalar callback returns
`double`; a vector callback returns a finite `Vector` with the supplied
component count. The latter computes independent output integrals while
sharing all sample coordinates and callback evaluations. The callback should
be deterministic for a given coordinate.

Each panel uses the embedded seven-point Gauss and fifteen-point Kronrod
rules. The Gauss nodes are a subset of the Kronrod nodes, so only fifteen
callback invocations per panel are required. The original represented half-rule weights and half-weight differences
are exactly binary values; their normalized binary scaling is precomputed
without changing sample normalization, signed reductions, callback
sequence, error estimates or refinement history. Constant components
retain their direct integral path. The
Kronrod integral is the estimate. The Gauss–Kronrod discrepancy, scaled using the mean absolute
deviation and a roundoff floor, gives a heuristic local absolute error
estimate. The adaptive driver bisects the interval with the largest local
error relative to a component's current global tolerance. Per-channel
heaps avoid rescanning the entire partition after each split; a pairwise
aggregation tree retains subinterval contributions. For each channel $j$
the acceptance test is

$$
\sum_i E_{i,j}\leq \text{absolute_tolerance} +
  \text{relative_tolerance}\,|I_j|.
$$

For normal represented integral/error quantities near a possible rounded
stopping boundary, the original absolute tolerance and relative-tolerance
product are compared against the computed heuristic error by exact signed
binary accumulation. This avoids a false success when the rounded sum of
tolerances merely aliases a strictly larger error. An exact tie remains
acceptable. If the precise target is missed, the ordinary refinement,
roundoff or budget path is taken; no additional integrand callbacks are used
for the threshold comparison itself. This is a more accurate test of the
existing error estimate, not a rigorous integral error bound.

Binary-scaled products avoid an overflowing width or weighted sum when the
integral itself is representable. Short compensated expansions reduce loss
of a small partition contribution during cancellation. This is not a
certified accuracy bound: an embedded estimator may miss a narrow peak,
oscillation or unresolved variation between sample coordinates. It does
not prove convergence of singular integrals. Use `breakpoints` for known
jumps, narrow pulses and other sharp features, and verify convergence with
independent refinement if needed. A continuous triangular pulse of unit
area centered at 3/32 with half-width 1/1024 can fall between every initial
7/15 rule node on [0,1]. Both embedded rules may report zero for that
component, even when a constant component is integrated exactly. Splitting
at the two pulse edges and center makes the integrand linear or constant
on each panel; both the constant and triangular channels then integrate
to one. The regression checks this segmented result, not a required miss
without breakpoints.

When a final partition aggregate has magnitude at or below its estimated
roundoff scale, the integral is replayed from the represented high/low
contributions of the active leaves. Their signed binary-scaled values are
summed before rounding, without additional integrand callbacks or wider
per-node storage. This can recover a small panel contribution that would
otherwise be lost before two larger bands cancel, even when individual
physical panel integrals lie outside binary64 range. The original local
estimates and error heuristics are retained: this is a correction to
partition aggregation, not a way to recover variation missed by sampling.
If a previously successful component no longer satisfies its error target
with the corrected represented integral, the result reports
`tolerance_not_met`. Existing failure/budget outcomes and callback counts
are preserved.

```cpp
#include <control_library/quadrature.hpp>
#include <cmath>
#include <iostream>

int main() {
    using namespace control_library;
    QuadratureOptions options;
    options.absolute_tolerance = 1e-10;
    const auto result = integrate_gauss_kronrod(
        [](double t) {
            return (Vector(2) << std::exp(t), t * t).finished();
        }, 0.0, 1.0, 2, options);
    if (!result.complete()) {
        std::cerr << result.message << '\n';
        return 1;
    }
    std::cout << result.integral.transpose() << '\n';
}
```

Reversed bounds negate the estimated integral but not its errors. Equal
bounds return zeros without invoking the callback. Interior breakpoints may
be supplied unsorted and with duplicates; a nonfinite or out-of-interval
breakpoint is invalid. All sampled coordinates remain strictly inside the
panel. On very narrow floating-point intervals several rule nodes can map
to the same interior coordinate; an interval with no representable interior
coordinate cannot be evaluated or refined.

`maximum_evaluations` counts attempted callback invocations, including a
failure. The initial partition must fit the budget, and each later split
requires enough budget for both complete children. A callback failure during
refinement retains the preceding complete partition, never a partial child.
`has_estimate` distinguishes an entire-interval estimate from an incomplete
initial partition. `complete()` indicates the stated heuristic tolerance
criterion was met. Failure can also report an unrepresentable output, an
invalid callback, a work limit, or a requested tolerance below the estimated
roundoff floor. No infinite-interval transformation or oscillatory-weight
specialized rule is provided by this solver.

Method reference: R. Piessens, E. de Doncker-Kapenga, C. W. Überhuber and
D. K. Kahaner, [QUADPACK: A Subroutine Package for Automatic Integration](https://doi.org/10.1007/978-3-642-61786-7), Springer, 1983 (embedded rule and error-rescaling strategy). This implementation uses a componentwise adaptive partition rather than QUADPACK's full extrapolation suite.

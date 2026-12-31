# Bracketed scalar root finding

For the textbook derivation, runnable public-only tutorial and separately labeled analytical/observed data, see `handbook/README.md` in the source checkout or source distribution. The exact historical standalone chapter PDF passed structural and all-page visual verification; the desktop library build and installed-package consumer remain separate evidence.

`solve_scalar_root_bracketed` solves a scalar equation `f(x)=0` on a finite interval, without derivatives. Applications include one-dimensional equilibrium and parameter calibration equations, locating a crossing of a continuous response, and computing scalar multipliers from monotone residual equations.

The initial endpoints must have opposite residual signs or include a sampled zero. The function must be deterministic and continuous on the interval. Continuity then guarantees that a retained sign-changing interval contains a root. Unlike an unsafeguarded Newton or secant iteration, no evaluation is allowed outside the original bounds.

```cpp
#include <control_library/scalar_root.hpp>
#include <cmath>

const auto result = control_library::solve_scalar_root_bracketed(
    [](double x) { return std::cos(x) - x; }, 0.0, 1.0);

if (result.complete()) {
    // result.estimate is near 0.7390851332.
    // The true root of a continuous function lies in the reported bracket.
}
```

The iteration uses inverse quadratic interpolation when three geometrically and numerically distinct points are available, otherwise a secant proposal, and falls back to bisection when interpolation is not admissible. After an interpolation step that removes less than one quarter of the bracket, the next step bisects. Bracketing compares signs directly rather than multiplying residuals; interpolation rescales values and coordinates when needed. This avoids unnecessary overflow, underflow, or loss of the sign bracket. If a secant fraction would be subnormal or zero, the bracket width and the original residual mantissas and exponents are combined before rounding the physical displacement. A tiny fractional weight across a wide interval can thus move by a representable coordinate amount, rather than incorrectly reducing to an adjacent-point probe. Ordinary secant fractions are unchanged; every proposal must still pass the original admissibility checks and be evaluated by the callback. This does not repair nonfinite values computed by the user's callback.

`ScalarRootOptions` specifies the absolute and relative bracket-width tolerances and maximum number of callback evaluations (128 by default). Success means an exactly sampled zero or a certified sign-changing bracket with width at most

`absolute_tolerance + relative_tolerance * max(abs(bracket_lower), abs(bracket_upper))`.

The estimated root is an evaluated endpoint with the smaller absolute residual in the final bracket. Its residual is the callback's actual value. A small residual alone does not establish accuracy in the location of a root. Tolerances are checked without falsely accepting rounded-up subnormal tolerances or overflowing widths. With a purely absolute tolerance and normal endpoints, absolute tolerance and rounded width, strict ordering of the rounded width against the represented tolerance can decide the exact inequality directly, as can an exact same-sign Sterbenz subtraction at equality. A mathematically out-of-range width that rounds to a finite maximum in a directed mode can still use the strict comparison; an ambiguous equality, a zero or subnormal endpoint or width, a width rounded to infinity, and a nonzero relative tolerance retain the guarded original comparison. This shortcut can avoid incidental floating-point exception flags raised by the original arithmetic. The numerical and callback-trace contract assumes deterministic continuous callbacks under standard nontrapping binary64 arithmetic, not callbacks that depend on those sticky flags.

- `infeasible`: endpoints did not establish a sign-changing bracket. This does **not** prove that the function has no zero within the interval (even-multiplicity zeros, for example, need not change sign).
- `max_iterations`: evaluation budget exhausted. A valid bracket, when already established, remains available.
- `tolerance_not_met`: no distinct interior binary64 point can shrink the bracket enough to meet the tolerance.
- `numerical_failure`: a callback produced a nonfinite value. An already established bracket is preserved. Callback exceptions propagate.

`bracketed` distinguishes a certified bracket from only an initial or partly sampled interval; `complete()` is true only on success. A zero returned by the callback is accepted as zero, so users must ensure that their callback's floating-point evaluations are meaningful; underflow, discontinuities, and noisy signs invalidate the ordinary mathematical guarantee. For repeated roots without a sign change use a method appropriate to that equation or a local residual minimization with an independent root check.

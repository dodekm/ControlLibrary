# Derivative-free simplex optimization

`solve_nelder_mead` implements classical Nelder–Mead reflection, expansion, contraction and shrink for deterministic scalar objectives over a real parameter vector. It needs no gradient or Hessian, and is useful for local calibration and parameter tuning when analytical derivatives are not readily available.

The method is intended for low- to moderate-dimensional problems: its simplex contains n+1 n-dimensional vertices, so storage grows quadratically with dimension.

The initial simplex and all geometric operations use normalized coordinates, with one positive step magnitude per parameter. By default each step is 5% of the larger of one and the magnitude of the initial parameter. Providing problem-specific scales is recommended when different parameters have very different physical units.

```cpp
#include <control_library/nelder_mead.hpp>

using namespace control_library;

Vector initial(2);
initial << 0.0, 0.0;
NelderMeadOptions options;
options.initial_steps = Vector::Ones(2);

auto result = solve_nelder_mead([](const Vector& x) {
    const double a = x(0) - 1.0;
    const double b = x(1) + 2.0;
    return a*a + 3.0*b*b;
}, initial, options);

if (result.complete()) {
    // result.solution is a local sampled optimum near (1,-2).
}
```

Termination requires both the normalized simplex distance from its best vertex and the absolute objective spread of the complete simplex to meet the configured tolerances. `success` is a local simplex stopping criterion, not a certificate of first-order stationarity or global optimality. Nelder–Mead may stall or converge to a suboptimal configuration; use independent optimality checks where needed.

The objective-spread check treats the configured tolerance as inclusive for the exact difference of the finite represented best and worst sampled objective values. If the rounded difference equals the tolerance, the stopping predicate resolves the exact comparison so that a slightly larger spread cannot be mistaken for an equality. The reported `objective_spread` remains the rounded floating-point difference; it may therefore equal the tolerance even when the exact spread is larger and the solver must continue, subject to its evaluation budget. This boundary handling does not alter the normalized geometry criterion or establish optimality or stationarity.

The evaluation budget counts every objective call, including incomplete initial or shrink steps and rejected nonfinite calls. An unrepresentable trial is never forwarded to the objective. Initial vertices must be finite and distinct; a step that cannot change its coordinate yields `tolerance_not_met`. If a positive initial vertex returns a nonfinite objective, the opposite coordinate direction is tried once if distinct and representable, within the same evaluation budget. A nonfinite starting-point objective still fails immediately. A nonfinite reflection or expansion can be rejected in favor of a finite contraction or shrink. If no valid complete initial simplex or shrink can be formed, the method returns `numerical_failure`. User callback exceptions propagate.

The result retains the best finite sampled parameters even when the evaluation budget is exhausted. Simplex diameter and objective spread describe the last complete simplex, not an incomplete attempted shrink.

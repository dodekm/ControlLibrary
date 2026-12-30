# Bounded scalar minimization

`minimize_scalar_bounded` is a derivative-free method for a continuous unimodal objective on a finite, closed interval. It uses golden-section updates to retain a minimizer bracket and accelerates them by safeguarded positive-curvature parabolic steps.

This method is useful for a one-dimensional calibration, line search, timing optimization, or a scalar tuning parameter when evaluating gradients is inconvenient. It does **not** solve general multimodal global optimization problems. The unimodality assumption means strictly decreasing toward the (possibly flat) minimum and strictly increasing afterward, allowing a minimum at either endpoint.

```cpp
#include <control_library/scalar_optimization.hpp>

auto result = control_library::minimize_scalar_bounded(
    [](double t) {
        const double error = t - 1.75;
        return error * error;
    }, 0.0, 4.0);

if (result.complete()) {
    // result.minimizer is close to 1.75.
    // result.bracket_lower and result.bracket_upper bound the remaining search.
}
```

Specify the objective-evaluation budget and bracket-width accuracy with `ScalarMinimizationOptions`.

- The default budget is 128 objective calls, including both endpoints. A fixed interval needs only one.
- Success indicates that the retained width is at most `absolute_tolerance + relative_tolerance * max(abs(bracket_lower), abs(bracket_upper))`.
- For `max_iterations`, the evaluation budget was exhausted. The result retains a finite sampled candidate when one was available.
- When no other represented interior point can be sampled, a sampled endpoint no worse than the interior sample proves a valid adjacent half under the stated **strict** decrease/increase assumption (flat minimum only). The method can retain that half without another objective call if it already meets the same requested width criterion. If both halves qualify, prefer the shorter, then the left on a tie. A strictly better interior leaves the half ambiguous; if no justified half meets tolerance, keep the incumbent and report `tolerance_not_met`. This implication does not hold for arbitrary nonstrict or noisy objectives outside the stated unimodality contract.
- For `numerical_failure`, a callback returned a nonfinite value; the last finite candidate, if any, is retained. Callback exceptions propagate.

Endpoints are sampled explicitly, so a constrained minimum at a bound can be returned exactly. The result reports the objective value of its sampled minimizer, not a backwards-inferred function value. Interval interpolation and tolerance comparisons also handle opposite-sign extreme finite bounds and subnormal widths without mistaking rounded arithmetic for convergence.

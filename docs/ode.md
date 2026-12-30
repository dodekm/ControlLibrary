# Timed ordinary differential equations

`ode.hpp` provides solvers for callbacks of the form `Vector f(double t, const Vector& x)`. `integrate_dormand_prince` is an explicit Dormand–Prince 5(4) adaptive Runge–Kutta method. Its embedded fourth-order estimate controls local error. When an ordinary weighted stage overflows before its complete state is formed, only the nonfinite components are recomputed by summing the products of the represented tableau coefficients, step, and finite derivatives together with the starting state in exact binary-exponent form, then rounding once. This can recover a finite stage even when an intermediate derivative sum or increment exceeds the floating-point range. Finite ordinary components retain their original expression and callback sequence; a genuinely nonfinite stage is still rejected before invoking the RHS. This is a scoped range correction, not an exact reduction for every finite stage. If both ordinary embedded-error expressions produce nonfinite components after finite trial states and derivatives, their centered tableau terms are summed in binary-exponent form and divided by the same requested tolerance scale before rounding the ratio. An absolute local error outside binary64 need not imply an out-of-range normalized error if the requested scale is also large. Finite error components retain the existing arithmetic and excessive normalized error still rejects the step. Invalid callbacks or genuinely nonfinite stage states are not repaired by this error normalization.

`TimedOdeOptions` configures absolute and relative tolerances, step limits, a work limit, requested times and events. An automatic initial step divides the finite interval length by 100 as usual, scaling before subtraction if the total span overflows and retaining one minimum positive binary64 tick if a nonzero span would otherwise round the proposal to zero. A finite clock interval whose total width exceeds the floating-point range is split into finite representable steps. An overflowed adaptive growth proposal can select at most the largest finite step (or the explicit cap); if rounding the endpoint would still overflow its actual width, an inward tick restores a finite legal interval. Explicit user bounds and the attempt budget continue to apply. The minimum and explicit maximum step bounds apply to the actual representable time interval used by the integrator, not only to its nominal proposal. Rounded clock endpoints are adjusted inward or outward to keep legal intervals; when no representable interval satisfies both bounds, the solver reports unmet tolerance rather than accepting an illegal step. A short tail can be merged only if the resulting interval is legal, or the preceding step shortened to leave a legal tail. This local adjustment is not an exhaustive search over all possible time partitions. A local-error or adaptive backward-Euler Newton-stage rejection constrains every subsequent retry from the unchanged starting point to a strictly smaller representable endpoint. If the nominal controller shrink already achieves this, it is retained; otherwise a smaller legal clock tick is selected. If no smaller legal tick exists, the next attempt reports unmet tolerance instead of reevaluating an identical rejected trial. Exhaustion of the attempt budget before another retry still reports the work limit. A truly shorter requested/final interval below the minimum still fails; without an explicit maximum, clock advancement by one representable tick can remain larger than the initial proposal. If the positive scale `atol + rtol*max(abs(x),abs(y))` overflows for a finite state, finite local errors and Newton residuals are divided by that same scale in binary-exponent form instead of treating it as infinity. This preserves the requested error and nonlinear residual criteria (including SDIRK2's stricter Newton fraction); ordinary finite scales retain their original arithmetic, and invalid error values or scales still fail. Events are scalar callbacks with `any`, `rising`, or `falling` direction and an optional terminal flag. Roots are bracketed on accepted steps and bisected against the continuous extension. Direction is defined in physical increasing-time coordinates, including when integrating backward. The result carries accepted/rejected counts, reached time, output samples, and event records. Callback exceptions, invalid callback dimensions, minimum-step exhaustion, and work-limit exhaustion produce a non-success status and diagnostic message.

`integrate_implicit_euler` uses backward Euler, an L-stable first-order method, with step doubling to estimate error and adapt the step size. The retained two-substep backward Euler result has a leading local error estimate equal to the full/half solution discrepancy for equal half steps. For unequal representable substeps of lengths h1 and h2, multiply that discrepancy by (h1^2+h2^2)/(2*h1*h2), evaluated using dimensionless ratios rather than squaring the step lengths directly. A factor that rounds to one retains the original error arithmetic. When the correction is nonunit, exceptional differences, products and tolerance scales are normalized in binary-exponent form if needed. These are local asymptotic estimates, not error guarantees. Each implicit solve uses Newton iteration and either the supplied `TimedJacobian(t,x)` or a scaled central-difference Jacobian. Both implicit methods use the actual separation of rounded finite probes, not twice the nominal perturbation. When these distances are unequal, the already evaluated nominal RHS is reused in the guarded [nonuniform three-point derivative](differentiation.md) without new RHS calls; at the floating-point range limit the existing one-sided inward derivative remains in use. Requested times clip the adaptive steps. Event roots are bisected on accepted intervals using cubic Hermite interpolation of the accepted endpoint states and endpoint RHS values; this is a continuous observation interpolant, not a higher-order integration formula. `newton_iterations` reports nonlinear work. A finite failed Newton stage rejects the whole backward-Euler trial and retries a strictly smaller legal interval, without committing provisional states or replacing the cached starting derivative. The retry proposal halves the step while respecting the explicit minimum; if no smaller legal representable interval exists, the Newton failure is returned as `numerical_failure`. An invalid analytical Jacobian or callback failure remains an immediate failure; rejected attempts consume the same work budget. If an interval has no representable interior clock tick, step doubling is unavailable. Instead, half the forward/backward Euler companion difference, `h*(f(t_end,y)-f(t_start,x))/2`, estimates the leading local error using the already evaluated endpoint derivatives. This is not a rigorous bound; endpoint rates alone cannot identify variations between representable times. Binary-exponent arithmetic handles exceptional underflow or overflow before comparing with the same requested tolerance scale. Failure of this estimate on the smallest interval returns unmet tolerance without accepting the trial state. Backward Euler is deliberately conservative for stiff decay, at the cost of first-order accuracy.


`integrate_sdirk2` adds Alexander's second-order, L-stable, stiffly accurate
singly diagonally implicit Runge–Kutta method. With $\gamma=1-1/\sqrt{2}$,
its two stages satisfy

$$
Y_1 = x + \gamma h f(t+\gamma h,Y_1),\qquad
Y_2 = x +(1-\gamma)h f(t+\gamma h,Y_1)+\gamma h f(t+h,Y_2).
$$

The step result is $Y_2$. For the scalar test equation $x'=\lambda x$,
$R(z)=[1+(1-2\gamma)z]/(1-\gamma z)^2$, where $z=h\lambda$. It is
A-stable and tends to zero as $z$ tends to negative infinity. This provides
second-order accuracy and stiff decay, but not a positivity guarantee.
The two stage equations reuse the Newton solver and its factorization
workspace; factors are reused only if the actual assembled matrices agree.
A failed factorization invalidates its cache label before any retry.

The adaptive controller compares a full step against two half steps, retains
the latter, and uses $(Y_{\mathrm{half}}-Y_{\mathrm{full}})/3$ as the
leading local error estimate for equal halves. Unequal halves caused by a
rounded midpoint use the corresponding cubic scaling. If no interior clock
value is representable, the first-order formula $x+h f(t+\gamma h,Y_1)$
gives a lower-order companion estimate. Local tolerances are not a
certified global error bound. Finite Newton failures reject the current
trial and shrink the step, while malformed Jacobians and throwing callbacks
stop with the last accepted prefix. A first-order backward Euler solve remains
available for conservative stiff integration. The SDIRK2 method is based on
R. Alexander, [Diagonally Implicit Runge–Kutta Methods for Stiff O.D.E.'s](https://doi.org/10.1137/0714068), SIAM Journal on Numerical Analysis, 1977.

## Sampled outputs and early termination

All three solvers shorten steps to reach the finite, strictly interior times in
`requested_times`; these samples are **integrator endpoints**, not evaluations
of a dense-output interpolant. Adding a fine output grid can increase the
step count and work. The returned `times[i]` and `states[i]` include the initial
state and every accepted endpoint, not just the requested times. Match by
timestamp rather than treating `states[i]` as the i-th requested sample.

Event localization is different: for a bracketed crossing inside a step,
the solver bisects representable physical times using cubic Hermite interpolation
at those same times. If intermediate Hermite arithmetic overflows in a component, its represented polynomial terms are summed in exact binary-exponent form before rounding, retaining ordinary finite components. A genuinely nonrepresentable interpolated state fails localization before invoking an event callback or committing the step. An exact callback zero is preferred. If sixty ordinary arithmetic subdivisions leave an unresolved bracket, localization bisects the ordered IEEE binary64 clock ranks (coalescing signed zero). Each rank refinement halves the interval's remaining tick distance, so at most 64 additional interior callback evaluations are needed. This prevents accidentally treating distinct clock-resolvable crossings as simultaneous simply because their times are small relative to the step. It does not improve the order of the state interpolant or detect unbracketed crossings. If the bracket has
no interior representable time and no exact zero was evaluated, the crossing
is reported at the bracket's opposite-sign endpoint in integration order, with
the state interpolated at that reported time. This avoids an inaccessible
fractional-time state being attached to a rounded clock value. Crossings at
the same reported time use their declaration order. A terminal event is a
**successful** stop, even before the final time. Use `reached_time` to decide
whether a full-horizon endpoint exists; later requested samples are absent.
The initial event value is a baseline, so a zero already present at the
start does not by itself trigger a stop. A tangency or two crossings inside
a step can be missed without a change at the endpoints. Choose a step cap
appropriate to the event time scale.

This complete example integrates `x' = 1` from zero. The measurement at
0.5 s is available; a rising event at `x = 0.625` ends integration before
the requested measurement at 0.75 s.

```cpp
#include <control_library/ode.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>

int main() {
    using namespace control_library;
    TimedOdeOptions settings;
    settings.initial_step = 0.25;
    settings.requested_times = {0.5, 0.75};
    settings.events.push_back({[](double, const Vector& x) { return x[0] - 0.625; },
                               ODEEventDirection::rising, true});
    const auto result = integrate_dormand_prince(
        [](double, const Vector&) { return Vector::Ones(1); },
        Vector::Zero(1), 0.0, 1.0, settings);
    if (!result.complete()) {
        std::cerr << result.message << '\n';
        return 1;
    }

    const auto sample = std::find(result.times.begin(), result.times.end(), 0.5);
    if (sample == result.times.end() || result.events.size() != 1)
        return 2;
    const auto i = static_cast<std::size_t>(sample - result.times.begin());
    std::cout << "x(0.5) = " << result.states[i][0]
              << "; stopped at t = " << result.reached_time << '\n';
    return std::abs(result.states[i][0] - 0.5) < 1e-10 &&
           std::abs(result.reached_time - 0.625) < 1e-10 &&
           result.times.back() == result.reached_time ? 0 : 3;
}
```

Primary method references: J. R. Dormand and P. J. Prince, “A family of embedded Runge-Kutta formulae,” *Journal of Computational and Applied Mathematics*, 6(1), 19–26, 1980, doi:10.1016/0771-050X(80)90013-3; E. Hairer and G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd ed., Springer, 1996, doi:10.1007/978-3-642-05221-7.

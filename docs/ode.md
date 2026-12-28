# Timed ordinary differential equations

`ode.hpp` provides solvers for callbacks of the form `Vector f(double t, const Vector& x)`. `integrate_dormand_prince` is an explicit Dormand–Prince 5(4) adaptive Runge–Kutta method. Its embedded fourth-order estimate controls local error; a cubic Hermite continuous extension (using endpoint derivatives) supplies requested-time output and event localization. Requested times are landed on by step clipping and included in `times`/`states`.

`TimedOdeOptions` configures absolute and relative tolerances, step limits, a work limit, requested times and events. Events are scalar callbacks with `any`, `rising`, or `falling` direction and an optional terminal flag. Roots are bracketed on accepted steps and bisected against the continuous extension. Direction is defined in physical increasing-time coordinates, including when integrating backward. The result carries accepted/rejected counts, reached time, output samples, and event records. Callback exceptions, invalid callback dimensions, minimum-step exhaustion, and work-limit exhaustion produce a non-success status and diagnostic message.

`integrate_implicit_euler` uses backward Euler, an L-stable first-order method, with step doubling to estimate error and adapt the step size. Each implicit solve uses Newton iteration and either the supplied `TimedJacobian(t,x)` or a scaled central-difference Jacobian. Requested times clip the adaptive steps. Event roots are bisected on accepted intervals using cubic Hermite interpolation of the accepted endpoint states and endpoint RHS values; this is a continuous observation interpolant, not a higher-order integration formula. `newton_iterations` reports nonlinear work; inability to converge is returned as `numerical_failure`. Backward Euler is deliberately conservative for stiff decay, at the cost of first-order accuracy.

```cpp
using namespace control_library;
Vector x0(1); x0 << 1.0;
TimedRhs rhs = [](double t, const Vector& x) { Vector dx(1); dx << t*x[0]; return dx; };
TimedOdeOptions options;
options.requested_times = {0.25, 0.5, 1.0};
auto result = integrate_dormand_prince(rhs, x0, 0.0, 1.0, options);
```

Primary method references: J. R. Dormand and P. J. Prince, “A family of embedded Runge-Kutta formulae,” *Journal of Computational and Applied Mathematics*, 6(1), 19–26, 1980, doi:10.1016/0771-050X(80)90013-3; E. Hairer and G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd ed., Springer, 1996, doi:10.1007/978-3-642-05221-7.

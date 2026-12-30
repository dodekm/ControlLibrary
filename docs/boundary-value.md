# Two-point boundary value problems

`solve_boundary_value` solves a smooth first-order ordinary differential equation
on an interval `[a,b]` with finite endpoints `a < b`. The total interval
width need not be representable as a single binary64 time difference: the
underlying timed integrator may cover it with multiple finite steps, subject
to the same explicit step restrictions and attempt limit. The user supplies a state derivative
`f(t,y)`, an initial-state guess `s`, and a boundary callback `g(y(a),y(b))`.
The callback returns one residual per state component. This formulation supports
separate endpoint conditions and conditions that couple the endpoints. Write
higher-order equations as a first-order system. For example, the state for a
second-order equation contains both the dependent variable and its first
derivative.

Single shooting integrates the initial-value problem starting from `s` and
computes the residual `r(s) = g(s,y(b;s))`. The solver applies damped Newton
iterations to `r(s) = 0`. It estimates the shooting Jacobian by central
differences with a relative perturbation of `difference_step * max(1,abs(s_j))`.
If a probe rounds back onto the center, use its next representable neighbor.
Use the actual probe spacing rather than the nominal perturbation, and scale
before subtraction when the spacing or residual difference overflows but
the quotient can be represented. If both valid probes have unequal rounded
distances, reuse the accepted shot's boundary residual in the guarded
[nonuniform three-point correction](differentiation.md), without another
integration. If only one finite perturbed integration
succeeds, use its one-sided difference. If neither succeeds, return a failure
and retain the best accepted shot.
It computes the Newton correction by singular value decomposition and halves
the step until the infinity norm of the boundary residual decreases. The
initial-state guess determines the local branch. See [Ascher, Mattheij, and
Russell, Chapter 4](https://doi.org/10.1137/1.9781611971231.ch4) for shooting and
[Chapter 8](https://doi.org/10.1137/1.9781611971231.ch8) for nonlinear equations.

The solver reports success when the infinity norm of the boundary residual is
within `residual_tolerance`. Scale residual components in the boundary callback
when the conditions have different units or require different tolerances.
`integration` configures Dormand–Prince integration and requested sample
times. Set its error tolerances low enough to resolve the required residual
and finite differences. Read the converged initial state from
`trajectory.states.front()` and the final state from `trajectory.state`.
Requested samples and internal accepted points are available through
`trajectory.times` and `trajectory.states`, following the [timed ODE
contract](ode.md). Events are outside the smooth two-point formulation. Requested times must lie
within the closed integration interval (including its endpoints); zero minimum
step is allowed, as in the timed integrator.

A singular shooting Jacobian, failed initial integration, exhausted iteration
budget, or failed backtracking produces an incomplete result. After a successful
initial evaluation, the result retains the best accepted trajectory and its
boundary residual. A small boundary residual can still coexist with a large
trajectory error when the endpoint map is ill-conditioned. Long intervals and
dynamics with strongly growing or stiff modes may require multiple shooting or
collocation. The status reports the outcome of the local solve. Representable
probes and a finite derivative do not ensure that the rank test will retain
all Jacobian directions. In particular very small (including subnormal)
slopes can still be rejected as numerically unresolved; scale the boundary
residuals and state coordinates when needed.

The CTest case `boundary_value` checks the sampled solution of `y'' = -y` with
fixed endpoint values and the nonlinear equation `y' = y²`, whose exact
solution under `y(1)=1` is `1/(2-t)`. The nonlinear test starts from a guess whose full
Newton step crosses a pole and exercises recovery by backtracking. The test
also checks failure with an inconsistent endpoint condition.

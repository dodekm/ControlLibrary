# Constrained steady-state targets

`PreparedSteadyStateTarget` selects **an equilibrium, not the next control move**.
For example, a heater may have a hard power limit, a constant heat loss and a
temperature request its available power cannot meet. A controller designed for
deviations from zero needs a consistent state and input about which to regulate.

## Model and objective

Use a discrete state-space model, with any known or estimated additive terms
held constant for this calculation:

\[
x^+=Ax+Bu+d_x,\qquad y=Cx+Du+d_y.
\]

For a reference \(r\), preferred input \(u_0\), and nonnegative diagonal
weights \(W_y,W_u\), minimize

\[
 \tfrac12(y-r)^T W_y(y-r) + \tfrac12(u-u_0)^T W_u(u-u_0)
\]

over \(z=[x;u;y]\), subject to componentwise bounds on all three and

\[
\begin{bmatrix} I-A & -B & 0\\ -C & -D & I\end{bmatrix}z
= \begin{bmatrix}d_x\\d_y\end{bmatrix}.
\]

The explicit output variable keeps the Hessian diagonal and avoids inverting
\(I-A\), which may be singular, e.g. for an integrator. The model must have
at least one output. An autonomous model may have zero input columns in
`B` and `D`; the equilibrium constraint is then \((I-A)x=d_x\), with no
input penalty or input bounds/preferences, and a successful target contains
an empty input vector. Nearest and exact reference modes and the original
physical equation verification apply unchanged; an incompatible reference
may be certified infeasible or remain unresolved at the QP iteration limit,
never a verified target on failure. Pass the diagonal entries,
not their square roots. At least one output weight must be positive. Empty input weights mean
no input penalty. Empty offsets and preferred inputs mean zero. Each empty
bound vector omits that side; individual bounds may use negative infinity
for a lower limit or positive infinity for an upper limit.

- `nearest` (default) minimizes the **combined** objective. With a nonzero
  input penalty, the optimizer can trade tracking accuracy for input cost even
  when exact tracking is possible. With no input penalty it projects onto
  achievable outputs in the specified weighted seminorm. Solutions need
  not be unique.
- `exact` also fixes **every** output to the reference, even if its weight
  is zero. Use it when an input preference should only allocate effort
  among exact solutions. An infeasible request is never silently relaxed.

The fixed Hessian and constraint matrix are prepared once by
[the dense QP solver](quadratic-programs.md). Changing references, mode,
preferred inputs or offsets updates only vectors. For \(n\) states, \(m\)
inputs, \(p\) outputs, the QP has \(s=n+m+p\) variables and \(n+p+s\)
constraint rows. Dense storage grows quadratically with \(s\); the initial
factorization is cubic. ADMM iterations reuse it, but iteration counts vary
and active-set polishing can require further factorizations. This is not a
fixed-memory or hard real-time solver.

## Using the existing regulator

This normalized example uses \(x^+=0.75x+0.5u+0.125\) and
\(y=x+0.2u+0.1\), with \(0\le u\le1\). The attainable steady outputs are
\([0.6,2.8]\). The requested 1.7 has equilibrium \(x_s=1.5,u_s=0.5\).

```cpp
#include <control_library/steady_state_target.hpp>
#include <control_library/mpc.hpp>
#include <optional>

using namespace control_library;

std::optional<Vector> first_heater_move(double temperature) {
    auto one = [](double x) -> Vector { return Vector::Constant(1, x); };
    const DiscreteStateSpace model{one(0.75), one(0.5), one(1.), one(0.2), 1.};
    SteadyStateBounds bounds;
    bounds.input_lower = one(0.);
    bounds.input_upper = one(1.);
    const PreparedSteadyStateTarget selector(model, one(1.), bounds);

    SteadyStateTargetRequest request;
    request.reference = one(1.7);
    request.state_offset = one(0.125);
    request.output_offset = one(0.1);
    request.mode = SteadyStateTargetMode::exact;
    const auto fit = selector.solve(request);
    if (!fit.target) {
        return std::nullopt;
    }
    const auto& t = *fit.target;
    const LinearMpc regulator(model, one(1.), one(0.1), one(2.), 5,
                              bounds.input_lower - t.input, bounds.input_upper - t.input);
    const auto du = regulator.plan(one(temperature) - t.state).first_input();
    if (!du) {
        return std::nullopt;
    }
    return Vector(t.input + *du);
}
```

For repeated use, retain the selector and only rebuild the regulator when
its model, weights, horizon or shifted bounds change. With the same constant
disturbance and exact equilibrium, \(e=x-x_s\) and \(v=u-u_s\) satisfy
\(e^+=Ae+Bv\). Shift the actuator bounds as well as the state. Do not send
the steady-state input as if it were the transient controller output.
`LinearMpc` constrains inputs only; steady-state state and output limits do
**not** enforce transient constraints. A compatible LQR can alternatively
use \(u_s-K(x-x_s)\), but this alone does not enforce actuator limits.

## Interpretation and limitations

Invalid dimensions, nonfinite data (except omitted bounds), invalid options,
negative weights or reversed bounds raise `std::invalid_argument`. A target
is present only after QP success. Small numerical deviations from state and
input boxes are projected back into those boxes; the physical equations and
output limits are rechecked componentwise with the solver's absolute plus
relative tolerances. Ordinary physical sums are guarded by a conservative roundoff bound on the
absolute tolerance scale and on each acceptance boundary. Uncertain ranges,
near-boundary decisions and substantially cancelling returned outputs use
signed exact binary sums of the original represented products. In particular, the balance is
expanded as `x-A*x-B*u-state_offset`, rather than treating a rounded
`I-A` as exact, and output terms and the compared target are accumulated
before rounding. This keeps small physical defects after large cancelling
products and prevents a rounded tie from masking an output-box violation.
Output is recomputed, **not clipped**. The equilibrium residual and physical
output tracking error are infinity norms. The latter
may be large for a successful nearest-mode solve. This post-check verifies
physical feasibility to tolerance, not a new optimality certificate.

An exact reference outside its output box or an impossible zero equation
gives `infeasible`. Other contradictions may instead yield `max_iterations`:
this is an unresolved solve, not proof of infeasibility. Arithmetic failures
give `numerical_failure`; a failed post-check yields `tolerance_not_met`.
Do not act on a failed solve. Choose tolerances in appropriately scaled units.

This layer neither estimates disturbances nor certifies stability, recursive
feasibility or offset-free tracking. Those require appropriate disturbance
modeling, estimation, reachability and a compatible controller. It does not
optimize the target and the transient trajectory jointly.

## Evidence and comparisons

- [Pannocchia and Rawlings (2003)](https://doi.org/10.1002/aic.690490213)
  derive offset-free MPC conditions; [Shead, Muske and Rossiter (2010)](https://doi.org/10.1016/j.jprocont.2010.09.001)
  analyze when a constrained target optimizer and estimator converge to the
  right feasible target.
- [do-mpc LQR](https://www.do-mpc.com/en/latest/api/do_mpc.controller.LQR.html)
  accepts state/input setpoints and [python-control](https://python-control.readthedocs.io/en/stable/generated/control.create_statefbk_iosystem.html)
  supports tracking with nominal states and inputs. This selector supplies
  such a pair from a physical output request.
- [acados](https://docs.acados.org/python_interface/) supports stage cost
  references and [MPT3](https://www.mpt3.org/pmwiki.php/UI/TrackingProblem)
  exposes time-varying reference filters. A steady-state calculation is not
  a time-varying tracking solver. [Embedded artificial-reference MPC (2026)](https://doi.org/10.1016/j.conengprac.2026.107032)
  is a distinct, integrated alternative.
- `tests/test_steady_state_target.cpp` checks an analytic projection sweep,
  input allocation, singular \(I-A\), coupled constraints with feedthrough,
  a constrained thermal closed loop, invalid data and failure paths.

The physical-certificate regressions include fixed targets with `H+1-H` for
`H=2^60`: false exact output and balance targets are rejected, while the
valid cancelling physical balance is accepted. These checks do not change
the prepared QP solver or turn its unresolved statuses into infeasibility proofs.

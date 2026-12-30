# Box-constrained nonlinear least squares

The `solve_box_nonlinear_least_squares` API fits a nonlinear residual
model with componentwise physical bounds:

\[
 \min_{l\le x\le u} F(x)=\tfrac12\|r(x)\|_2^2.
\]

Finite equal bounds fix a variable; finite or infinite unequal bounds
are supported. The initial parameter vector must be finite and feasible.
The supplied `LeastSquaresProblem` must include its analytic Jacobian
\(J=\partial r/\partial x\). An automatically differentiated Jacobian
can be furnished by the caller through the same callback. This method
does not estimate numerical differences at or beyond a bound. Every
residual and derivative evaluation is in the actual original physical
box, including rejected trials. The result always retains its last
accepted feasible physical parameters.

## Damped bounded Gauss–Newton

With \(D=\operatorname{diag}(d_j)\) containing positive physical
parameter changes per scaled step coordinate, write the step as
\(\delta x=Dz\). Empty scales select ones. The current accepted residual
and Jacobian define a local bounded linear least-squares model:

\[
 \min_{D^{-1}(l-x)\le z\le D^{-1}(u-x)}
 \tfrac12\|r+JDz\|_2^2+\tfrac{\lambda^2}{2}\|z\|_2^2,\qquad
 \lambda=\sqrt{\mu}\max_{\text{nonfixed }j,i}|J_{ij}d_j|.
\]

The damping multiplier \(\mu\) is dimensionless, positive, and
controlled between caller-specified minimum and maximum values. The
positive penalty row scale depends on the actual scaled Jacobian;
no arbitrary absolute floor replaces a small Jacobian. Fixed variables
have zero step. Rows with zero Jacobian in all nonfixed variables
contribute only a constant to the current *model* and are omitted from
the local solve. They are never omitted from the original objective or
trial residual evaluation.

The augmented design \([JD;\lambda I]\) and shifted right-hand side
\([-r;0]\) are passed to the existing [bounded-variable least-squares
solver](bounded-least-squares.md). Its feasible active-set corrections
use direct rank-aware QR/SVD and original linear-model KKT checks rather
than forming normal equations. Common exact binary shifts and scaled
products prevent avoidable intermediate overflow or underflow; if all
nonzero represented model entries cannot be materialized reversibly,
that model proposal is unresolved. Shifted finite bound differences are
computed before converting them to scaled step coordinates. An
unrepresentable shifted bound is not silently replaced by infinity.
The mapped physical candidate uses the original bounds, clipping any
rounding overshoot to the exact physical bound, and the actual
represented step is then used for trial/model evaluation.

A rejected step retains the same accepted residual and Jacobian. The
next damping trial may initialize its inner bounded solve with a
preceding feasible rejected step at that unchanged point. Setting
`warm_start_inner=false` selects cold inner starts for comparison;
callbacks must be deterministic and consistent with their provided
Jacobian during a solve.

## Acceptance and coordinate fallback

Acceptance requires a feasible represented physical trial and a
**strict actual decrease** in the objective. In particular the signed
difference

\[
 \Delta F=\tfrac12\sum_i
 \left(r_i(x)^2-r_i(x_{\rm trial})^2\right)
\]

is accumulated directly from the represented residual values before
either total cost is rounded. A huge constant residual can no longer
hide a genuine change in another residual just because the two totals
display identically or exceed binary64 range.

The predicted improvement of the undamped linearized model is evaluated
from the actual represented physical trial step, not the unrounded
scaled proposal:

\[
 \Delta F_{\rm model}=-r^TJ\delta x-\tfrac12\|J\delta x\|_2^2.
\]

Signed coordinate products and binary exponents avoid avoidable
subtraction/range errors in this damping diagnostic; it still has
finite precision. The actual-to-predicted reduction ratio adjusts
damping (decrease by a factor of three for a ratio at least 0.75,
increase by four below 0.25). An unresolved/nonpositive prediction
does not itself authorize a trial; a feasible actual strict decrease
can still be accepted with increased damping. Rejected trials
increase damping, never relax the convergence criterion.

The optional coordinate fallback is used when the bounded linear
model cannot produce a distinct feasible descent proposal or its
prediction is unresolved. With
\(g_j=J_j^T r\), choose the largest original box-violating
column-normalized gradient and propose a physical coordinate step

\[
 \delta x_j=-\frac{g_j}{\|J_j\|_2^2+\lambda^2/d_j^2}.
\]

The proposal is clipped to the actual bound and must pass exactly the
same actual objective acceptance check. This can recover small
meaningful gradients hidden by the linear subproblem's relative
certificate, or proceed when a linear subproblem budget is exhausted.
It does not bypass the nonlinear trial or callback caps. An
unrepresentable step that rounds back to the accepted coordinate is
not convergence.

## Original box stationarity

The original gradient \(g=J^Tr\) is evaluated from the accepted
physical Jacobian and residual using signed binary products. For a
nonfixed coordinate, KKT needs \(g_j=0\) in the interior, \(g_j\ge0\)
at the exact lower bound, and \(g_j\le0\) at the exact upper bound. Let
\(v_j\) be the magnitude of the violating part (zero for a valid sign
or fixed coordinate). The success criterion is

\[
 \max_j \frac{v_j}{\|J_j\|_2}
 \le \texttt{scaled_gradient_tolerance},
\]

where an exactly zero gradient contributes zero, including zero
Jacobian columns. The ratio has residual units and is unaffected
by positive changes of physical parameter units; the supplied
tolerance must be chosen for the residual units. A complementary
reported relative diagnostic is the maximum of
\(v_j/\sum_i|J_{ij}r_i|\). It is not used to waive the absolute
column-normalized criterion: very large opposing residual/gradient
terms cannot alone establish stationarity. Fixed variables and exact
bound signs are handled explicitly, with no tolerance-expanded box.

This is a numerical **first-order** certificate, not a local second-
order sufficiency test, uniqueness or global optimization guarantee.
A stationary maximum, saddle or flat point can satisfy it. Numerical
rank and parameter uncertainty are different concepts; this solver
does not infer identifiability or a covariance matrix. Very tight
requested tolerances, cancellation inside the user callback itself,
unrepresentable physical steps or numerical model range limitations
can leave an incomplete result.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;

LeastSquaresProblem problem;
problem.residual = [](const Vector& x) {
    return Vector::Constant(1, x(0)*x(0) - 4.);
};
problem.jacobian = [](const Vector& x) {
    return Matrix::Constant(1,1,2.*x(0));
};
Vector initial = Vector::Constant(1, 0.2);
Vector lower = Vector::Zero(1), upper = Vector::Constant(1,1.5);
const auto result = solve_box_nonlinear_least_squares(
    problem, initial, lower, upper);
if (result.complete()) {
    // At this initial point the fit reaches the active upper bound 1.5.
    const double coefficient = result.solution(0);
    (void)coefficient;
}
```

A trial residual with nonfinite values or a typed
`NonfiniteEvaluation` is rejected and counted, without becoming an
accepted point. An initial residual or accepted Jacobian with nonfinite
values produces numerical failure. Malformed callback dimensions and
other callback exceptions are not silently converted into trial
failures. Residual and Jacobian callback counts, actual trial attempts,
nonfinite trials, accepted steps, Jacobian reuse, bounded subproblem
calls, warm starts, passive solves and inner decompositions are
reported separately. Actual work caps and dense entry limits constrain
the operation. If all variables are fixed or the initial/accepted
residual is identically zero, no derivative is required to certify
first-order stationarity at that point. With no remaining derivative
budget the last accepted point remains available, but its previous
point's gradient is not reported as current. An unresolved
numerical model, exhausted work or stalling without verified
stationarity does not return success.

Actual half-squared-objective diagnostics retain a binary fraction
and exponent, so a rounded infinite display does not necessarily mean
the underlying numerical magnitude was unresolved.

## Verification and performance scope

The focused tests enumerate independent small linear active states
and solve their free coordinates by QR, check analytic constrained
nonlinear examples and a separable exponential transformation that
maps a nonlinear physical box bijectively to an independently solved
linear box. They also verify finite/nonfinite callback domains,
physical boundary feasibility, fixed coordinates, exact signed cost
improvements below the display precision, original KKT, extreme
parameter units, unrepresentable physical updates and real work caps.

The optional `benchmark_box_nonlinear_least_squares` target compares
warm and cold inner bounded solves with unchanged nonlinear tolerances,
actual work counters and matching objective/coefficients. The chosen
exponential fixture has an independent convex reduction to a linear
bounded model; its larger reference fit uses the existing BVLS
implementation on that transformed problem, not another nonlinear
solver. The small transformed test uses independent active-state
enumeration. The measured result concerns those reference problems,
not a universal nonlinear convergence or runtime guarantee.

When a violating Jacobian column has exactly one represented nonzero
entry in row `i`, its column-normalized gradient magnitude is exactly
`abs(residual(i))`, irrespective of that nonzero entry's magnitude or sign.
The termination diagnostic takes this represented residual magnitude directly
into the maximum, so rounding a separate product, column norm and quotient
cannot move this contribution across a strict tolerance. For a single
residual row this is the same existing shortcut for all violating columns.
Constant residual rows (zero derivatives) therefore do not change a singleton
column's score. Original bound-sign checks, relative gradient diagnostics and
raw coordinate proposal ordering are unchanged. Columns with two or more
represented nonzero entries retain the existing rounded gradient/norm
calculation; this is not an exact general dense stationarity certificate.

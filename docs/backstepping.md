# Nominal continuous strict-feedback backstepping

`backstepping_strict_feedback` designs one stateless, nominal continuous
control action for a two-state, single-input scalar strict-feedback cascade.
It is an analytical controller evaluation, not a trajectory solver,
observer, adaptive law or general nonlinear feedback-linearization compiler.
The existing generic modeling, differentiation and simulation APIs can
represent and simulate such a plant; they do not themselves supply this
specific backstepping law.

## Assumptions and input model

Use appropriately scaled state and input coordinates so that both error
coordinates in the Lyapunov sum have compatible numerical units;
the implementation does not infer a units transformation. The autonomous
plant is

    dx1/dt = f1(x1) + g1(x1)*x2
    dx2/dt = f2(x1,x2) + g2(x1,x2)*u.

The measured state is x1,x2. All six plant values
f1,g1,df1/dx1,dg1/dx1,f2,g2 must be supplied at that same state. The first
two functions are sufficiently differentiable and their supplied derivatives
are genuine state derivatives; f1 and g1 have no explicit unmodeled time
dependence. The reference r(t) is C2 with known r, rdot, rddot.
The signed input coefficients must be known, finite and nonzero throughout
the region of interest. Both positive and negative known signs are supported;
no switching or sign estimation is supplied. Optional nonnegative lower
bounds on |g1|, |g2| are in the corresponding gain units, and can reject a
near-singular inverse before evaluating the action. The bounds are user
constraints, not arbitrary dimensionless epsilon floors.

The function has no callbacks and no hidden derivative approximation.
A caller can obtain derivatives from an analytic model or the existing
differentiable-model APIs, provided they are evaluated consistently. The
backstepping identity requires the true derivatives for the nominal model;
checking a residual of supplied equations cannot validate whether those
values match an unknown physical plant. Smoothness, boundedness, forward
existence, valid model region, measurements and actuator capability must
be established separately. Global tracking, robustness to unmodeled
disturbances, actuator limits, state constraints, sampled convergence and
uncertain-parameter guarantees are not claimed.

## Exact continuous derivation

Choose positive damping constants c1,c2 and define

    z1 = x1-r
    alpha = (rdot-f1-c1*z1)/g1
    z2 = x2-alpha.

In the first stage, treating x2 as a virtual control,

    dz1/dt = f1+g1*x2-rdot = -c1*z1+g1*z2.

Because alpha depends on x1 and on r,rdot, its full along-trajectory
derivative is

    x1dot = f1+g1*x2
    alpha_dot =
        (rddot - f1' * x1dot - c1*(x1dot-rdot)
         - g1' * alpha * x1dot) / g1.

The product-rule last term is necessary when g1 varies with the state.
Dropping it generally breaks the nominal derivative relation.
The second control is

    u = (alpha_dot - f2 - c2*z2 - g1*z1)/g2.

Then in exact nominal continuous arithmetic,

    dz2/dt = f2+g2*u-alpha_dot = -c2*z2-g1*z1.

For V=(z1^2+z2^2)/2, the cross terms cancel:

    dV/dt = z1*(-c1*z1+g1*z2)+z2*(-c2*z2-g1*z1)
          = -c1*z1^2-c2*z2^2
          <= -2*min(c1,c2)*V.

This proves exponential error decay on the interval where the exact
continuous nominal law and assumptions hold. It is not a proof of
global existence or a global physical tracking theorem: singular gains,
unbounded trajectories or references, mismatched model/derivatives,
constraints and sampling can invalidate the reasoning. In particular
this exponential identity is not a finite-time claim.

## Independent physical and range checks

The implementation evaluates original represented signed sums and
products with the existing fixed-range accumulator. The quotient uses
a normalized rounded numerator mantissa/exponent and normalized nonzero
denominator, so an individual numerator may exceed binary64 while the
physical quotient remains finite. The final division is approximate,
not a general exactly rounded division of extended integers. The
derivative numerator is expanded as

    rddot - f1'*x1dot - c1*x1dot + c1*rdot - g1'*alpha*x1dot

before summing, avoiding an unnecessarily nonfinite intermediate slope or
state-rate difference. Exact signed **triple** products preserve relevant
cancellation. Physical state/error rates are evaluated as represented
signed sums and required to round finite. An otherwise finite-looking
input does not pass merely because its defining virtual-control
equations algebraically cancel.

The result includes diagnostics for z1, alpha, z2, alpha_dot, and the actual
evaluated x1dot, x2dot, z1dot,z2dot. The original-coordinate virtual gain,
virtual derivative and actual input gain equations and both physical error
relationships are independently checked as relative residuals. The
denominator is the sum of magnitudes of their evaluated represented
scalar/product contributors, without an artificial unit floor.
A zero exact residual has ratio zero even when all contributors vanish;
an unresolved ratio does not become an accepted zero.

A first decay diagnostic forms the evaluated rounded-rate balance

    Vdot_actual = z1*evaluated_z1dot + z2*evaluated_z2dot
    D = c1*z1^2+c2*z2^2.

The relative decay residual is

    |Vdot_actual + D| / (|Vdot_actual| + D),

using scaled values and the exact represented signed numerator. Notice
that the denominator uses the **net** evaluated derivative magnitude,
not the magnitudes of the individually cancelling cross terms.
This prevents large cross terms from hiding loss of the much smaller
intended damping. For nonzero represented errors, the exact represented
product-sum sign of Vdot_actual must also be negative. If a rounded
Vdot underflows to signed zero, or if V or Vdot cannot round finite, the
optional rounded diagnostics do not replace the exact represented sign
check. In particular a finite valid action need not be rejected merely
because squares of finite error values exceed the finite double range.

A second, independently gated decay diagnostic uses the original plant
contributors before rounding either physical state or error rate:

    Vdot_original = z1*f1 + z1*g1*x2 - z1*rdot
                  + z2*f2 + z2*g2*u - z2*alpha_dot.

The six products are accumulated exactly as represented. The reported
`original_component_lyapunov_derivative` (when finite) and
`original_component_lyapunov_derivative_sign` use this sum;
`original_component_decay_residual` uses the same net relative balance
with D. Both original-component and rounded-rate decay residuals must
meet the configured tolerance, and both exact product sums must have
negative sign at nonzero represented errors. The earlier rounded-rate
diagnostics retain their meanings.

This extra check is necessary even when the represented error coordinates
and virtual derivative are exact. For example, take c1=2^-53, c2=2^-100,
x1=1, x2=1-c1, r=rdot=0, rddot=16, f1=0, g1=1, f1'=-c1,
g1'=0, f2=0, g2=9. Then z1=z2=1, alpha=-c1, alpha_dot=16.
The finite represented input rounds to the binary64 value nearest 5/3,
for which the original product g2*u is 15+3*2^-52 but rounds to 15.
The rounded-rate Vdot is -c1, whereas Vdot_original is +5*c1.
The original-component check rejects that action rather than hiding
the sign reversal in rounded physical rates.

This is verification of the **evaluated represented** model terms, not an
interval proof or an all-range exact real controller. In particular,
the original-component sum still uses represented z1, z2 and alpha_dot,
not the ideal unrounded error-coordinate transformation or its exact
derivative. Ordinary rounded quotients and intermediate physical rates may
lose resolution, and
in that case the method fails rather than declaring the nominal proof
holds for the rounded realization. At tolerance zero the evaluated
signed residuals must vanish exactly; a numeric zero residual is not
a global dynamical certificate. No clipping follows the verification.
For example if dx1=f1+g1*x2 evaluates as DBL_MAX after adding a unit
term that is lost in rounding, and subtracting rdot=DBL_MAX then
produces zero instead of the expected unit error-rate contribution,
the local physical error check refuses that command.

## Academic scalar cascade examples and counterexamples

A dimensionless two-stage laboratory thermal or flow deviation
model can be written in the assumed strict-feedback coordinates.
For an elementary mathematical control, choose f1=f2=0, g1=g2=1,
r=rdot=rddot=0, c1=c2=1, x1=1, x2=0. Then z1=1,
alpha=-1, z2=1, alpha_dot=0, u=-2, V=1 and Vdot=-2.

```cpp
#include <control_library/backstepping.hpp>
using namespace control_library;

const BacksteppingOptions damping{1.,1.};
const StrictFeedbackCascadeEvaluation plant{0.,1.,0.,0.,0.,1.};
const auto design=backstepping_strict_feedback(damping,1.,0.,{},plant);
// Check design.complete() before dereferencing design.control.
```

This is a nominal dimensionless calculation, not a physical deployment.
A fixed sampled hold is a different dynamical system. In the example
above, if the stale u=-2 is held for h=2 on the exact double integrator,
the next state is x1=-3,x2=-4. At that node z1=-3,z2=-7 and V=29,
larger than the initial V=1 despite the negative continuous derivative
at the initial instant. A sufficiently large held step can invalidate
the continuous descent argument. Design and verify a sampled controller
separately instead of assuming discretization preserves this identity.

If the actual plant instead has input coefficient -1 while the
controller is given +1, the initial action -2 yields actual x2dot=+2
and Vdot=+2 at the same state. Known signed gains are essential.
Similarly, at x1=0,x2=1 in the unit cascade, the continuous law gives
u=-2 and alpha_dot=-1. Post hoc clipping u to zero yields actual
z2dot=1 and Vdot=+1. Therefore this API does not silently clip an action
and claim the Lyapunov proof still applies.

## Domains and diagnostics

Check `complete()` and the optional finite command. Invalid finite input
domains or singular/gain-guard violations throw `std::invalid_argument`
in supported arithmetic. Unresolved physical quantities produce
`numerical_failure`; excessive local/decay residual or nonnegative
represented derivative at a nonzero error produces
`tolerance_not_met`. Either net decay diagnostic can trigger this refusal.
No command is exposed when the top-level result
fails; intermediate diagnostics may be partial.

Nearest/gradual IEC 559 binary64 arithmetic is required. The precheck
rejects detected unsafe fast-math compilation, directed standard rounding
and rounding/subnormal probe mismatches. Standard exception flags from
the precheck are intended to be restored and exact flag equality is tested;
the implementation does not control unmasked traps or arbitrary compiler
semantics. Ordinary following arithmetic can set standard floating-point
flags. Native cross-compiler FENV validation remains required.

The method is a fixed-size analytical calculation with no online
optimization, callbacks, dynamic state storage or matrix solve. Exact
fixed-range accumulation adds work; actual latency has not yet been
measured. Independent rational references cover signed nonlinear gain
profiles, nonzero derivatives and time-varying references, physical
error relationships, exact Lyapunov identity, extended-range signed
cancellation, rounded-rate sign masking and sampled/constraint counterexamples.
C++ compile,
runtime and production registration are separate gates.

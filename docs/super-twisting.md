# Explicit sampled scalar super-twisting

`SampledSuperTwisting` implements a causal sampled version of the
classical super-twisting law for a **scalar normalized relative-degree-one**
sliding variable. It is intentionally distinct from the existing stateless
`first_order_sliding_mode` method, which builds a first-order surface
from position and velocity error. This new class receives s directly and
retains a second internal control term.

## Mathematical domain and limitations

For an ideal normalized scalar plant,

    ds/dt = u + d(t),

the classical continuous-time structure is

    u = -k1 * sqrt(|s|) * sign(s) + v,
    dv/dt = -k2 * sign(s),

with positive k1,k2. In the ideal continuous analysis a matched disturbance
with bounded derivative, a known positive normalized input direction, a
well-defined sliding variable of relative degree one, sufficiently chosen
gains for the particular disturbance/model bounds, and the absence of
saturation are important conditions. The sign at zero is treated
differential-inclusion/Filippov style in that idealized analysis.
This implementation does **not** solve gain inequalities, identify plant
normalization, certify continuous finite-time convergence, or provide a
sampled stability/chattering guarantee. It also does not automatically
compensate unknown input direction, changing relative degree, unmatched
uncertainty, delay or measurement noise.

An ordinary scalar laboratory temperature-deviation model could be locally
normalized to this form using its known input coefficient and nominal
drift. The supplied s and command must use that normalization. If the
actual normalized model instead has ds/dt=-u, the sign convention is wrong:
for s=1, v=0, k1=3, a one-second held command of -3 drives s to 4, not
toward zero. This is a mathematical counterexample, not a practical
plant tuning recipe.

## Exact causal sampling convention

At a sample k, the caller provides finite s[k]. With fixed h=sample_time,
the class evaluates

    q = sign(s[k]), with sign(0)=0
    raw = -k1 * sqrt(abs(s[k])) * q + v[k]
    u[k] = clip(raw, min_output, max_output)
    delta_v = -h * k2 * q

and retains

    v[k+1] = v[k] + delta_v

unless conditional anti-windup freezes the increment. The output command
uses **v[k]**, not the updated state. The caller applies u[k] for the
interval [k h,(k+1)h). Call exactly once per sample; this class does not
simulate the plant, read a measurement, schedule a timer, or acknowledge
external actuation. The caller is responsible for making the sequencing,
normalization and physical actuator constraints agree with its model.
`reset` changes the internal integral state only and does not project
it onto the command bounds: v alone is not the full command.

This is explicit Euler integration of the sign term under sampled
measurements, not a proof-preserving implicit discretization of the
continuous differential inclusion. In particular at s=0 the selected
single-valued sign is zero so v is retained; if v does not cancel the
matched disturbance then s can leave zero. A nonzero sampled limit cycle
can occur even with perfect observations and zero disturbance.

For example, the normalized exact zero-order-hold plant ds/dt=u with h=1,
k1=3, k2=2, s=1, v=1 has first command -2, next s=-1 and v=-1;
the next command +2 brings s=1 and v=1. The nonzero period-two orbit
is exact. Therefore a sampled super-twisting recurrence is not a
continuous finite-time convergence theorem.

For comparison only, consider the ideal continuous law with k1=3, k2=1,
d=0, s(0)=1 and v(0)=1. For 0<=t<=1 one exact trajectory is

    s(t)=(1-t)^2, v(t)=1-t,
    ds/dt=-2*(1-t), dv/dt=-1 for t<1.

It reaches s=v=0 at t=1 under the ideal model. A sampled first step with
h=1/4 instead holds u=-2 and produces s_next=1/2, different
from the ideal s(1/4)=9/16. This demonstrates the distinction without
claiming a general sampled convergence result.

## Saturation and conditional integration

The optional lower/upper command limits must be strictly ordered and
non-NaN; unbounded sides use the appropriate infinities. Saturation
flags mean the evaluated raw command is **strictly** beyond the
corresponding finite limit, before rounding. Exactly touching a limit
does not set a saturation flag.

Conditional anti-windup is enabled by default. It evaluates the prospective
unrounded command at the CURRENT measured surface using v+delta_v:

* For a positive increment, reject the entire increment if this prospective
  command exceeds the upper bound.
* For a negative increment, reject the entire increment if it falls below
  the lower bound.
* Do not reject merely because the currently issued command is saturated:
  an inward increment may be allowed even while remaining beyond the
  opposite bound.

If nearest rounding of a permitted retained integral state would itself
cross the directed bound, reject that increment too. This matters for
extreme cases where the prospective exact command equals the bound but
the retained state rounds across it. Equality of the actual prospective
command with a bound is permitted.

This is conservative directional conditional integration, not
back-calculation, partial increment or hard projection. A very large
would-be inward increment that crosses the opposite bound is rejected;
a small enough feasible step can behave differently. Anti-windup does
not guarantee the future command will be unsaturated because the next
measured s can change. If disabled, the full explicit increment is retained
even while the current output is clamped, provided its represented state
remains finite.

Saturation can make reaching physically impossible. For ds/dt=u+2
with |u|<=1, every admissible command gives ds/dt>=1; neither high gain
nor an anti-windup flag changes this fact. Extending ideal finite-time
claims to such an infeasible input constraint is invalid.

## Numeric range and failure

The ordinary binary64 square root of the represented |s| is evaluated
first. Exact signed represented product sums (existing internal
accumulator) form:

* v minus k1*root*q;
* exact represented current/prospective comparisons to finite bounds;
* v minus h*k2*q and its rounded retained state.

Neither a standalone switching term nor an Euler increment must be
representable as a double if the required result is finite. For instance
k1=DBL_MAX, s=4, v=DBL_MAX gives exact evaluated raw=-DBL_MAX even though
the separate switching term is outside binary64. A nonfinite rounded
raw command can be clamped if the corresponding finite bound exists;
`unclamped_control` is then empty and saturation diagnostics distinguish this
from a finite raw command. Finite rounded raw values are retained even
when the exact evaluated value lies infinitesimally beyond the largest
finite double but rounds back to it. Bounds are nevertheless compared
to the exact evaluated represented aggregate.

A genuinely nonfinite rounded required command or retained state throws
`std::overflow_error` and leaves integral memory unchanged. Invalid finite
domains throw `std::invalid_argument`. A tiny nonzero increment that rounds
back to the old state is indicated by `update_rounded_away`, distinct from
`integration_frozen`. This is a warning about representational resolution,
not a tuning or convergence diagnosis.

The guarantees concern exact products of the evaluated square root and
represented inputs, not an exact real irrational square root or a
complete exact-real trajectory. Nearest/gradual IEC 559 binary64 arithmetic
is required. The precheck rejects known unsafe fast-math macros, directed
standard rounding and probes actual positive/negative 3/4-ULP and half-ULP
rounding, subnormal input/exact output and an inexact subnormal tie, restoring
standard exception flags from these probes. Unsupported detected arithmetic
throws `std::runtime_error`; this does not control unmasked traps or
arbitrary unsafe compiler transformations. Ordinary subsequent operations
may set floating-point flags.

## Small academic API example

```cpp
#include <control_library/super_twisting.hpp>
using namespace control_library;

SuperTwistingOptions o;
o.square_root_gain = 3.;
o.integral_gain = 1.;
o.sample_time = .25;
SampledSuperTwisting controller(o,1.);
const auto sample = controller.step(1.);
// sample.control == -2; integral_after == .75.
// A normalized scalar test integrator starting at s=1 would advance to .5.
```

This is a scalar benchmark, not a real-world controller configuration.
The method is O(1) per sample, with fixed-size exact-product work and
no dynamic matrix allocation. Actual runtime latency has not yet been
measured. The staged regression tests independently verify 144 exact
rational steps, including saturation and conditional integration, an
irrational high-precision reference, finite-range and subnormal edge
conditions, transactional failures, and explicit sampled counterexamples.
C++ compilation/runtime and production registration are separate gates.

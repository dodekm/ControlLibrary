# Fixed-DC-gain first-order lead/lag local response design

`control_library/fixed_gain_compensator.hpp` designs a single continuous first-order, positive-DC-gain stage for a specified complex stage response at one positive frequency. It is complementary to the existing maximum-phase-centered local lead design, which selects a lead and gain from a target crossover/phase-margin condition. Here the DC gain is fixed explicitly; the requested complex stage response is known; both lead and lag, or a pure gain, are treated. It does not choose a crossover frequency or overall loop margin.

## Exact mathematical target domain

Let the desired stage be

```
C(s) = K*(1 + Tz*s)/(1 + Tp*s), K>0, Tz>0, Tp>0.
```

At specified `omega>0`, the target is `a + j*b`, all finite represented binary64. For the non-pure stage, solve the two real equations from

```
(a+j*b)*(1+j*omega*Tp) = K*(1+j*omega*Tz):

  a-K-b*omega*Tp       = 0
  b+a*omega*Tp-K*omega*Tz = 0.
```

A positive-gain stage with positive time constants always has positive real response. If `b=0`, only `a=K` is exactly possible: equal pole and zero time constants cancel to a pure gain. This API returns the explicit pure-gain kind with both time constants zero for that case (not a dynamic realization). A different real target or nonpositive real component is an exact target-domain refusal.

If `b!=0`, the unique ideal real-valued time constants are

```
Tp = (a-K)/(b*omega)
Tz = (a*a-a*K+b*b)/(K*b*omega).
```

Their mathematical existence requires `a>0`, `sign(a−K)=sign(b)` and `sign(a*a-a*K+b*b)=sign(b)`, all strict. A positive imaginary component gives a lead (`Tz>Tp`), a negative imaginary component a lag (`Tz<Tp`). For example, the lag domain can be written `0<a<K` and `b*b<a*(K-a)` with `b<0`, the strict lower half of a circle in the complex plane. The boundary with a zero numerator time constant is deliberately excluded. Signs of the original differences and products are checked exactly on represented operands, including cancellation or subnormal tails; they are not inferred from rounded complex angles or a rounded quadratic domain test. Tolerances do not make an exactly unrealizable target realizable in this API.

## Sequential represented solve and failure distinctions

The implementation correctly rounds the exact positive ideal pole time constant to nearest-even binary64 first. Then, on this **represented** pole time constant, solve the original imaginary equation for the zero time constant:

```
Tz_seq = (b+a*omega*represented_Tp)/(K*omega).
```

It correctly rounds this sequential expression using exact signed triple product sums. This explicitly preserves the original imaginary cross relation as closely as a represented Tz allows after Tp is committed to its binary64 value. It is not a claim that both independent ideal real-valued time constants were separately rounded. In an ill-scaled or near-boundary problem, an ideal positive Tz can become nonpositive in the sequential represented formula, or the two represented constants can become equal. The algorithm therefore checks strict required phase order and positive finite representation again; these are numerical failures, not exact mathematical infeasibility.

Each scalar time-constant quotient has an exact numerator sum and a denominator consisting of two original represented factors. Cache their exponent-separated leading values for an approximate start. The correctness criterion is an exact sign test of `N-denominator*q` and comparison with the exact midpoint between adjacent finite scalar candidates, using two original half-product contributions rather than forming an overflowing rounded midpoint. An exact tie selects the even binary64 significand. Returning a positive time constant also requires it not to round to zero. At the upper boundary, compare to the exact overflow midpoint `max_double+2^970` without forming it as one double; its tie rounds to infinity. Reject a correctly rounded zero or infinity as an unrepresentable required positive constant.

At most eight local rounding-cell checks per quotient are attempted (`maximum_local_rounding_cell_checks` from zero through eight). An independent exact positive finite-lattice bisection fallback can be selected explicitly with budget zero, or used after local exhaustion. It bisects the unsigned finite nonnegative binary64 representation keys until adjacent values bracket the exact quotient, then compares their exact midpoint. At most 64 midpoint checks are permitted. These are bounded mathematical work counts, not measured performance or a hardware real-time deadline. No independent approximate start is accepted without the exact rounding-cell decision.

A pure gain that exactly meets the real target is accepted directly. Original exact target-domain impossibility gives `target_not_realizable`/`infeasible`. Correctly rounded pole/zero outside finite positive range gives `unrepresentable_time_constant`; collapsed order or nonpositive sequential zero gives `rounded_phase_order_lost`. An unresolved represented computation gives numerical failure, not a mathematical infeasibility statement. A represented candidate failing the conservative response certificate below gives `response_error_limit`/`tolerance_not_met`. Only success holds an actionable optional `compensator`.

## Rigorous conservative certificate in physical complex-response units

Given represented `Tp,Tz`, compute the original signed cross residuals

```
r_real = a-K-b*omega*Tp
r_imag = b+a*omega*Tp-K*omega*Tz.
```

Each is evaluated by exact signed products of at most three represented operands. A diagnostic may round to zero/infinity; exact zero flags and certificate comparisons are independent. In exact arithmetic on the returned represented stage,

```
C(j*omega) - (a+j*b) = -(r_real+j*r_imag)/(1+j*omega*Tp).
```

Choose a conservative power-of-two lower bound for target magnitude: `t=floor(log2(max(abs(a),abs(b))))`, so `2^t <= abs(a+j*b)`. For positive omega and Tp, write each as `f*2^e` from `frexp`, with each fraction in `[0.5,1)`. Let `d=max(0, e_omega+e_Tp-2)`. Then `2^d <= max(1, omega*Tp) <= abs(1+j*omega*Tp)`. No rounded product or logarithmic estimate of their product is needed.

Let `A=absolute_response_tolerance>=0`, `R=relative_response_tolerance in [0,1)`. The implementation checks both exact represented conditions

```
abs(r_real) <= (A + R*2^t)*2^d / 2
abs(r_imag) <= (A + R*2^t)*2^d / 2.
```

The threshold is constructed as an exact sum of at most triple products: exponent of each tolerance and power-of-two scales is split over three finite represented factors, with a final exact half-product flag. This covers combined scale exponents beyond the capacity of a standalone double and tiny nonzero thresholds below the minimum subnormal. Each sign comparison uses the original exact cross residual, not its diagnostic rounded value. If both pass,

```
abs(C(j*omega)-(a+j*b))
  = hypot(r_real,r_imag)/abs(1+j*omega*Tp)
 <= (sqrt(2)/2)*(A+R*2^t)
 <= A+R*abs(a+j*b).
```

This is a rigorous sufficient local complex gain error criterion, conservative rather than necessary. It may decline a represented stage whose true local error meets the requested tolerance. It must not be interpreted as physical plant-model error or gain/phase resolution of an uncertain frequency-response estimate. Default absolute tolerance is zero, relative tolerance 128 binary64 epsilons. Tighten/relax the requested local tolerance deliberately; with both zero only exact original cross-equation satisfaction passes. The result exposes the chosen exponents and original cross diagnostics, and does not search alternate rounded pairs if this candidate fails.

## Independent exact academic examples

```cpp
#include <control_library/fixed_gain_compensator.hpp>
using namespace control_library;

// Unit DC gain, local desired complex gain at omega=1 rad/s.
const auto lead = design_fixed_dc_gain_compensator(1.,1.,{1.5,.5});
// Tp=1, Tz=2; C=(1+2j)/(1+j)=1.5+0.5j exactly.
const auto lag = design_fixed_dc_gain_compensator(1.,1.,{.75,-.25});
// Tp=1, Tz=0.5; C=(1+0.5j)/(1+j)=0.75-0.25j exactly.
```

These demonstrate local frequency response of a standalone stage, not stabilization of a plant or an actual thermal/mechanical system. If the optional result is present, one common continuous realization uses `xdot=(-x+u)/Tp`, `y=K*(1-Tz/Tp)*x+(K*Tz/Tp)*u` for a non-pure stage; those additional coefficients can themselves require a range-safe realization and are not produced or certified by this routine. Pure gain needs no state. If using a sampled controller, discretization and all actuation/feedback requirements are additional distinct steps.

A decisive near-subnormal representation counterexample: `K=nextafter(2,0), a=2, b=2^-52, omega=max_double`. In exact real arithmetic it is a strictly positive lead, but the represented `Tp` and sequential `Tz` both round to `2^-1024`, losing phase order. The algorithm rejects, rather than calling the exact target infeasible or falsely certifying a pure gain. Likewise a lag target can lie just inside the exact positive circle while rounded Tp causes a nonpositive sequential zero numerator; the independent exact fixtures include such cases.

## Scope and validation

This fixed-DC-gain local stage rule does not design a complete feedback controller, assert closed-loop or robust stability, certify all crossovers/phase margins, identify a plant, choose the nominal stage from finite noisy data, impose actuator limits or prove physical operational safety. The complete system and frequency range require separate domain verification. The implemented mathematical bound is tied solely to the exact represented local continuous stage and target.

Positive finite K and frequency, finite target components, finite absolute tolerance and valid relative tolerance/local-check budget are required. Detected unsupported ordinary IEC 559 binary64 layout/nearest rounding/gradual underflow or strict arithmetic returns no stage and does not force caller mode. The test probes materialize denormal, tiny exact/inexact result and midpoint/nearby results before restoring standard flags. This is not a universal detector for arbitrary implementation-specific modes or trapping environments; ordinary numerical work can set flags. Fixed-width exact accumulator scratch and bounded scalar lattice search are independent of array sizes.

Focused tests use independent exact rational domain and sequential nearest rounding, original exact cross-equation tolerance boundaries, exact physical norm checks without relying on rounded complex output, and a forced independent lattice path. They include pure gain, ordinary lead/lag, exact lag boundary, hidden tiny positive/negative domain signals, candidate phase collapse despite exact ideal feasibility, overflow and subnormal rounding midpoint, huge original product cancellation, hidden nonzero residual and inclusive/tighter tolerance. Actual native compiler and installed-consumer verification remain distinct from mathematical/source reference evidence.

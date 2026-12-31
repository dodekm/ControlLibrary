# Causal scalar interval state estimation with hard bounded errors

`ScalarIntervalStateEstimator` in `control_library/scalar_interval_state_estimator.hpp` computes a conservative interval for one real scalar state under a known sampled affine process, additive process disturbance within given hard bounds, and an optional bounded-error scalar observation at each next-state time. This differs from constant-parameter scalar set-membership estimation: a dynamical state moves on every committed transition, and its stored interval is outward rounded after each nonempty update. It is not a stochastic Kalman filter, a sliding-window parameter estimator, or moving horizon optimization.

## Exact one-step feasible set and chronological semantics

Given a previously stored represented interval `[L,U]` and a finite known input `u`, model the next state and optional next observation as

```
x_next = a*x + b*u + w,      w in [w_lower,w_upper]
y      = c*x_next + v,     v in [v_lower,v_upper].
```

All numerical inputs are the real values originally represented by their finite binary64 operands. Supply a fixed finite `a,b,c` and fixed finite closed process and observation error intervals. Negative or zero coefficients, asymmetric errors, zero-width intervals and singleton priors are allowed. The modeled combinations of current state and errors span the full supplied intervals without other coupling constraints; additional physical assumptions must be handled independently. The predicted real endpoints are

```
p_lower = a*(a>=0 ? L : U) + b*u + w_lower
p_upper = a*(a>=0 ? U : L) + b*u + w_upper.
```

This is the exact scalar affine image of the supplied real intervals. With no measurement, the prediction is the one-step candidate interval. If `c != 0`, the feasible measurement strip is the closed interval with endpoints `(y-v_upper)/c` and `(y-v_lower)/c`, ordered according to the sign of `c`. Intersect that interval with the prediction by taking the larger lower endpoint and smaller upper endpoint. For `c=0`, the measurement constrains only the error: if `y` is outside `[v_lower,v_upper]`, the intersection is empty, otherwise it does not tighten the prediction.

For exact final lower `ell` and upper `h`, `ell>h` is a real contradiction (not a rounded comparison). A real singleton and an exact nonempty interval containing no represented value remain feasible relative to this step's given prior. Empty is latched upon committing a valid inconsistent step. Later valid finite-input calls do not revise that evidence; `step()` still advances their sample count and reports `previously_inconsistent`, `preview()` leaves state unchanged. `first_conflicting_step()` records the zero-based index of the first committed contradiction until reset.

A supplied optional observation is at the **next** state, after the input transition. There is no implicit initial measurement, resampling, skipped step or treatment for unreliable data. Initialize with a finite outer interval at sample index zero and explicitly call `step(input, measurement)` or `step(input)` in chronological order. `preview` computes the same update but never advances. `reset(prior)` installs a new finite outer prior, discards the old count/contradiction and keeps the model fixed. If a valid nonempty update cannot be enclosed with two finite binary64 values, `step` reports `no_finite_enclosure`, sets `advanced=false` and preserves the prior/count; the caller must explicitly handle the unresolved transition (reformulate units/model or otherwise decide how to continue). It does not silently consume a physical time step or saturate bounds. A measurement can clip a prediction whose exact endpoints exceed finite range into a valid finite enclosure. A contradictory measurement is classified as contradiction before any range refusal.

## Exact comparisons and outward enclosure

Do not multiply large operands or subtract extreme measurement/error values in binary64 before comparing the bounds. A predicted endpoint numerator is three original signed products `a*x + b*u + w*1` with positive denominator 1. A measured endpoint numerator is two signed terms, normalized to positive represented denominator `abs(c)` without rounded subtraction. Comparing two bounds `(N1/D1)` and `(N2/D2)` with positive denominators uses the exact sign of `N1*D2 - N2*D1`. The private shared signed product accumulator covers at most six original three-factor products per comparison, each below `2^3072`, summed below `2^3075`; its lower end also includes the smallest finite triple product. No rounded intermediate prediction, measurement quotient, or tolerance decides contradiction or active-bound selection. Comparison of a bound to a finite represented number uses the same original operands with denominator multiplied by that candidate.

For a nonempty interval with `ell>=-M` and `h<=M` (`M` largest finite positive binary64), find the adjacent finite lattice values bracketing each exact endpoint by exact bound comparison in a numerically ordered, canonical-zero binary64 lattice. Each search uses at most 64 midpoint comparisons. Exact endpoint equality yields the same finite value as floor and ceiling. Otherwise their strict ordering and adjacency establish the minimal finite outer interval `[floor(ell),ceil(h)]`. If `ceil(ell)<=floor(h)`, `represented_points` is `[ceil(ell),floor(h)]`: all finite represented points of **this** exact local intersection. Otherwise that optional interval is absent while `enclosure` remains valid. Numeric zero is canonical +0. The source does not force directed rounding mode or use a nearest display rounded as a hard bound. If either exact endpoint extends beyond the required finite domain, no finite outer enclosure exists even when nearest binary64 rounding would display `M`; return the explicit refusal.

For example, `x=1`, `a=b=1`, `u=2^-1074`, `w=0` gives exact prediction `1+2^-1074`. A measured `y=1` with `c=1`, `v=0` is an exact contradiction though both numbers can round to 1. Without that measurement, the valid outer interval is `[1,nextafter(1,+inf)]` and the represented subset is empty. The next step uses that *outer interval*; it may subsequently admit `x=1` because outward rounding enlarged the earlier exact set. This distinction is essential.

### What the enclosure establishes, and what it does not

Conditionally on the previous true state belonging to `[L,U]`, the stated exact affine process, input chronology and hard-error coverage, every permitted next state lies in the exact predicted interval, and every true measured state also lies in the strip. Its outward represented enclosure therefore contains all such true next states. Induction over committed steps gives an outer enclosure for real histories under the stated assumptions. Exact contradiction of that conservatively enlarged set rules out a full valid history under those assumptions. A nonempty output, even a singleton or nonempty represented subset, does not certify a whole-history feasible trajectory because earlier outward rounding has relaxed it. No finite range refusal is a contradiction. No stochastically calibrated probability, confidence level, covariance, identifiability, state-dependent or time-varying input model, physical safety or stability assertion follows. The caller must justify prior bounds, process and measurement error coverage, actual sample timing and any intended application separately.

## Small generic thermal-process example

```cpp
#include <control_library/scalar_interval_state_estimator.hpp>
using namespace control_library;
ScalarIntervalModel model;
model.a=.5; model.b=1.; model.c=1.;
model.process_error={-.125,.125};
model.measurement_error={-.25,.25};
ScalarIntervalStateEstimator f({0.,2.},model);
const auto estimate=f.step(1.,1.5);
// Exact prediction [.875,2.125], measurement strip [1.25,1.75].
// Stored enclosure [1.25,1.75].
const auto next=f.preview(0.);
// Prediction [.5,1.0], no state/count mutation from preview.
```

This example is an abstract sampled scalar deviation model with chosen hard error bounds; it does not infer a real plant, tune a physical controller, or validate error bounds empirically.

## Numerical environment and validation

The implementation requires ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected gradual underflow and strict compiler arithmetic. It refuses detected unsupported environment before state changes. No caller mode is forced. Probe standard exception flags are restored on successful flag handling; normal exact arithmetic may raise flags. No universal detection claim for arbitrary implementation-specific controls. The object has constant storage, no dynamic allocation for a normal update, bounded finite-lattice work and independent plain copies. This is a work/storage property, not a measured real-time or latency guarantee.

Independent exact rational references enumerate all affine corner values and both measurement endpoint candidates rather than the C++ sign branch; they also propagate a full-history rational reachable interval to check the stated conditional outer property. A separate raw integer-unit cross-multiplication/lattice mirror independently derives adjacent endpoints and midpoint counts. Frozen focused tests include large-product and numerator range cancellation, a measurement that rescues an out-of-range prediction, negative slopes, zero-output constraints, subnormal and no-lattice-point intervals, exact conflict hidden by rounded equality, the outward-relaxation caveat, rollback on finite-range refusal or invalid samples, explicit chronology, latch/reset/copy isolation, and detected unsupported arithmetic.

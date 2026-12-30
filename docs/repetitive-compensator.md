# Sampled scalar repetitive phase-memory compensation

`SampledRepetitiveCompensator` in `control_library/repetitive_compensator.hpp` provides a bounded scalar repetitive compensation branch for a known integer sample period. It complements finite-trial iterative learning control, the Smith delay predictor, and reference prefilters: the object retains a continuously cycling phase memory and uses the caller's error at each phase to schedule a correction one complete period later. It does not derive a plant inverse or fit a model.

## Timing, memory and exact represented update

Let `N` be the positive number of samples in the repeating period and `c[0],...,c[N-1]` the explicit initial corrections, stored from phase zero first. At node `k`, read `current_correction()` and use the scheduled value in the caller's own compensation/controller workflow. After obtaining its associated scalar error `e[k]`, call `advance(e[k])`. The method computes

```
c[k+N] = clip(q*c[k] + ell*e[k], lower, upper).
```

Here `q` is a finite forgetting factor in `[0,1]`, `ell` is a finite signed learning gain, and both inclusive correction bounds are finite and ordered. The object returns the old correction `c[k]`, the unclipped diagnostic and the newly scheduled correction for the same phase next period, then advances the current phase. `preview` evaluates the same result without mutation or consuming the error. Both explicit first-period initialization and constant initial phase initialization are available. Reset replaces all phase values within the same period or fills them with a finite bounded constant; it also restores the sample and phase indices to zero. A zero period is invalid and a configured phase-entry cap is enforced before storing/copying phase memory. Allocation failures may still propagate.

All original binary64 values denote their exact represented real values. The products `q*c[k]` and `ell*e[k]` and their signed sum are accumulated exactly; the method compares this exact sum against both original represented bounds. If the exact sum is strictly below or above a bound, the selected finite bound is scheduled with its original bit representation. Otherwise the exact sum is rounded to nearest-even binary64 once. A sum exactly equal to a bound is not clipped. The separately reported `unconstrained_correction` is a rounded display and can overflow to infinity; `clip` is the exact pre-rounded classification, not a comparison of the rounded display. The scheduled correction remains finite. An exact unclipped zero is canonical `+0`; negative nonzero ideal sums rounding to zero produce `-0`. A selected zero bound or initial zero phase retains its supplied zero sign.

Examples illustrate why exact comparisons matter: with `q=1`, `ell=1`, current correction `1`, error `2^-54` and upper bound `1`, the rounded unclipped display is `1`, but the exact sum exceeds the bound and the clip is upper. With the largest positive finite binary64 `M`, current correction `-M`, `q=1`, `ell=2`, error `M`, the exact sum is `M`; forming `2*M` separately in binary64 would overflow despite the representable final sum. Two half-smallest-subnormal products can also combine into the smallest subnormal correction rather than rounding both terms to zero first.

A circular buffer of `N` finite doubles stores phase memory in O(N) space; each error requires a bounded constant count of exact product sums, sign checks and final rounding, independent of period length. The sample index is checked before advance to avoid counter overflow. A successful advance writes only the current phase slot, then advances the integer cursor. Failed computation or invalid inputs do not mutate memory or chronology. This is a work/storage property, not a measured real-time guarantee. Copies have independent phase memory. There is no internal tracking clock and there is no evidence that the actual applied correction equaled the scheduled value.

## Internal-model interpretation and limitations

For the nominal real-arithmetic, unclipped, zero-initial-memory case, shifting the recurrence by `N` samples gives the causal transfer from supplied error to scheduled correction

```
C(z)/E(z) = ell*z^(-N) / (1 - q*z^(-N)).
```

With `q=1`, the ideal period-memory branch has the familiar periodic internal-model denominator; replacing `q` by a value less than one forgets old phase corrections and generally introduces steady periodic bias. Actual clipping and binary64 rounding are not this linear real-arithmetic filter. The transfer is only the compensation branch, not the closed-loop plant dynamics. Other Q-filter architectures, phase advance, sensitivity shaping and lifted-model convergence checks are not supplied.

A small analytical example exposes the gain tradeoff without asserting general closed-loop stability. In a hypothetical static unity map whose output equals the supplied correction and error is `r[k]-c[k]` with a constant reference per phase, `q=1` and no clipping imply the next-period error is `(1-ell)` times the current error in exact real arithmetic. For `ell=1/2` and dyadic phase references `[1,-1,1/2]` starting at zero, the initial phase corrections are zero, then half the reference, then three quarters of it, and so on. With `q=1/2`, `ell=1/2`, static phase reference `2` and zero initial correction, the correction becomes `1` and stays there; nonunity forgetting sacrifices zero static phase error. With `q=1`, `ell=3` and the same static unity setup for reference `1`, the unbounded correction sequence is `0,3,-3,9,-15,...`, while the error doubles and changes sign each period. A finite correction clamp only bounds this branch; it is not a convergence or plant-output proof.

The caller must validate the period, sign, timing of the phase error, base-controller integration, learning gain and relevant physical constraints for the actual process. A wrong period, delay, nonrepeatable disturbance, changing plant, arbitrary gain or incorrect error timing can invalidate the intended compensation. This method does not establish stability, robust performance, convergence, actual disturbance rejection, output/total-actuation constraints, or physical safety. It is not a guarantee of valid closed-loop operation. No automatic period identification, plant model identification, online learning-gain tuning, or measured hardware action is implied.

## Minimal illustrative periodic process use

```cpp
#include <control_library/repetitive_compensator.hpp>
using namespace control_library;
RepetitiveCompensatorOptions o;
o.forgetting_factor=1.; o.learning_gain=.5;
o.lower_correction=-2.; o.upper_correction=2.;
auto rep=SampledRepetitiveCompensator::constant_initialization(3,0.,o);
const double scheduled=rep.current_correction(); // phase k, before advance
// Here a synthetic error is supplied; in a real experiment the caller must
// obtain a correctly phased measured error from its separately validated process.
const auto result=rep.advance(1.0);
// result.current_correction == scheduled (0), result.scheduled_correction == .5
// The .5 correction is scheduled for the same phase one complete period later.
(void)scheduled; (void)result;
```

## Arithmetic and verification

Constructor, preview/advance and reset require ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected gradual underflow and strict floating compiler semantics. Rejected unsupported arithmetic throws before state changes; the caller mode is not forced. Probe standard exception flags are restored on successful flag handling, while normal display computation may raise flags (including an out-of-range unclipped display). A valid state read does no floating arithmetic. The caller must not asynchronously change the floating environment during an arithmetic operation. No universal detection claim for arbitrary implementation-specific floating environments or real-time scheduling is made.

The focused tests use independent exact rational full chronological timelines rather than circular storage, original represented product factors, exact clip decisions before nearest-even display rounding, signed zero, subnormal products, range cancellation, and extreme diagnostic overflow. They exercise explicit initialization, fixed period, pure preview, per-phase chronology, invalid-input rollback and reset/copy independence, and standard arithmetic environment refusal. Analytical unity-map examples deliberately include both contraction and failure to converge under other gains/forgetting; they are illustrative model-conditioned controls, not physical tests.

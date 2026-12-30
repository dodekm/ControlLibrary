# Causal trailing-window scalar Hampel outlier replacement

`SampledHampelFilter` in `control_library/hampel_filter.hpp` implements a causal scalar median/MAD-based robust filtering heuristic. The odd trailing window includes the current raw sample and exactly `N-1` prior raw samples. It complements local polynomial fitting, offline smoothing splines, weighted total-variation denoising and robust regression: there is no polynomial/model fit, optimization, or future-centered window.

## Exact represented outlier rule

For odd `N>=3`, let `median` be the numeric median of the full raw window and `MAD` the median of the exact real absolute deviations `|x_i-median|`. Given finite nonnegative multiplier `k` and absolute floor `a`, the rule is

```
threshold = max(k * MAD, a)
replace   = |current_sample - median| > threshold
```

If replaced, return the represented median; otherwise retain the current raw sample bit-for-bit. The strict comparison retains equality even when the threshold is zero. The multiplier acts directly on raw MAD, not on some separately estimated variance. The default `k=3` means three raw MADs. A user who wants the conventional normal-reference scale `MAD*1.4826` multiplied by three can choose an approximately corresponding multiplier `4.4478`. No normality test, false-alarm rate, statistical confidence, or probability guarantee follows. Zero MAD is a valid outcome; with a zero floor it means every nonzero deviation from the median triggers the rule, which may be undesirable after prolonged repeated measurements. Choose any nonnegative floor explicitly in observation units.

The method sorts the finite raw window once in numeric order. Write `r=N/2`, with the median at sorted position `r`. The deviation of the median itself is zero. The remaining deviations on the sorted left and right sides are respectively nondecreasing as their indices move outward from the median. Merge the `r` additional smallest deviations to obtain the exact rank-r MAD; at each cross-side comparison, evaluate the exact sign of `2*median-left-right`, which is the sign of `(median-left)-(right-median)`. This uses the median and both original represented endpoints separately, not a rounded `2*median` or two rounded differences. Exact ties choose the left relative order, but that cannot alter the numeric MAD. There are exactly `r` cross-side comparison steps in the ordinary full odd-window merge (and at most `r` by the bounded algorithm).

The selected MAD is retained as its original sample/median pair for all threshold comparisons. Every input and option denotes its exact represented binary64 real value. The strict decision uses two exact original-coordinate signs, `deviation-floor > 0` and `deviation-k*MAD > 0`. Their conjunction is exactly the original `max` threshold rule. A separate exact sign determines whether the floor is strictly active. Physical raw units are unchanged. Only after these signs have been resolved does the method round the displayed deviation, MAD and threshold once to nearest-even binary64. It never uses the rounded MAD to compute the threshold or the rounded deviation/threshold to decide replacement.

This distinction is important at extreme scales. For example, with window `[-(1-2^-52),0,1]`, current raw sample `1`, multiplier `1+2^-52`, and floor zero, the exact `MAD` is `1-2^-52` and the exact threshold is `1-2^-104`. Both the deviation and the threshold display as `1`, but the exact threshold is smaller and the sample is replaced. As another example, for median `1`, the deviations of `-M` and `M` (largest finite positive binary64 `M`) are `M+1` and `M-1`; both rounded displays can equal `M`, even though the first is strictly greater than the second.

A deviation or scaled threshold can have an infinite rounded display; both may do so simultaneously. That does not cause an indeterminate comparison because the exact real signs were already obtained from original represented products. For instance, with sorted window `[-M,0,M/2,M,M]`, median `M/2`, `MAD=M/2` and current raw sample `-M`, the exact deviation is `1.5*M`. Multiplier `2.5` yields exact threshold `1.25*M`, so the sample is replaced even if both displays are infinity. Multiplier `3` gives exact equality (retained) and multiplier `4` a strictly larger threshold (also retained). In an odd finite window the MAD itself cannot exceed `M-|median|`: if the median is nonnegative, at least `r+1` samples lie at or above it with deviations at most `M-median`; the negative-median case uses the left side. Thus the exact MAD always has a finite rounded display. `finite_deviation`/`finite_threshold` report display range, not confidence in the input. All exact diagnostic zero magnitudes and numeric-zero median are canonical +0. An unreplaced raw zero retains its supplied sign bit.

The numeric sort has O(N log N) comparisons; the outward absolute-deviation merge uses at most `N/2` exact sign comparisons. The fixed-size exact accumulator readily covers the few original single-term and double-factor products in each sign/display computation (including differences beyond standalone finite range). Storage consists of a raw `N-1` ring and an `N` sort workspace allocated at initialization; the window entry cap and combined representable storage size are enforced before allocation, and actual allocation failures may propagate. There is no growing per-sample history, no future input, and no data-dependent unbounded search. These are algorithmic bounds, not a measured runtime guarantee.

## Raw chronological history and example

Initialization explicitly supplies `N-1` prior raw samples from oldest to newest; a constant prehistory convenience initializer is also available. `preview` reuses private sort scratch but does not mutate raw history/index. `step` evaluates then consumes one RAW sample, even if replaced or a diagnostic display overflows. It does not recursively insert the filtered replacement into the history. This distinction prevents a hidden recursive substitution of an estimated value for a measured sample. For an initial raw history `[0,0]`, a three-sample window, zero floor and ordinary positive multiplier, the next raw sample `1` is replaced by `0`. If the following raw sample is also `1`, the window is now `[0,1,1]`; its median is `1` and it is retained. Recursively storing the previous replacement instead would yield a different filter. Reset preserves fixed options/window and replaces the explicit raw prehistory, with sample index zero. Validation failures do not mutate history/index, and ordinary copies have independent history/workspace.

```cpp
#include <control_library/hampel_filter.hpp>
using namespace control_library;
HampelFilterOptions o;
o.window_samples=3;
o.threshold_multiplier=3.;
o.absolute_threshold_floor=.1;
auto f=SampledHampelFilter::constant_prehistory(0.,o);
const auto first=f.step(10.); // median=0, MAD=0: replaced by 0
const auto second=f.step(10.); // raw window [0,10,10]: median=10, retained
(void)first; (void)second;
```

The latter example also demonstrates a limitation: a real abrupt step or a majority of contaminated observations can shift the local median. Replacing a signal change can hide a legitimate transient, while retaining a sample does not prove it is correct. The user must validate window size, thresholds, noise behavior, time ordering and the cost of suppressing genuine changes for the intended process. This rule neither detects true physical sensor faults with certainty nor supplies uncertainty/confidence intervals, model identification, output bounds, real-time guarantees, general stability or safety. It is not a physical alarm/actuator limiter, and no hardware action or sensor fault conclusion follows from its result.

## Arithmetic and verification

Constructor, preview/step and resets require ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected gradual underflow and strict compiler arithmetic. Detected unsupported arithmetic throws before raw history changes; no rounding/flush mode is forced. Probe standard exception flags are restored on successful flag handling, while normal display computation may raise flags (including an out-of-range deviation/threshold display). The caller must not asynchronously alter its floating environment during an arithmetic operation. Copies of the filter are independent, but preview also reuses private mutable workspace and the object is not internally synchronized. No universal detection claim for arbitrary implementation-specific floating environments is made.

Independent exact rational fixtures sort the complete chronological windows and all exact absolute deviations directly, rather than relying on the C++ outward merge or reusing its product accumulator. Tests exercise rounded/equal threshold decisions, MAD zero, signed zeros, exact rank order under extreme offsets, subnormal products, simultaneous display overflow, raw history across replacement and diagnostic overflow, invalid-input rollback, reset/copy isolation, large odd windows and directed floating-mode refusal. Examples involving genuine step changes/majority contamination describe limitations of the local rule, not evidence of physical fault classification.

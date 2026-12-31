# Streaming two-sided tabular Page CUSUM

For the textbook chapter *Two-sided tabular Page CUSUM*, see `handbook/chapters/page-cusum/standalone.tex` in the source checkout or source distribution. The historical standalone chapter and silent one-scenario focused inline client passed their separate checks; no measured numerical trace was emitted.

`PageCusumDetector` in `control_library/page_cusum.hpp` provides first-threshold change detection for a caller-supplied scalar observation sequence, baseline, drift allowances and thresholds. It complements `analyze_recursive_residuals`, which forms one-step regression residuals and finite-horizon CUSUM/CUSUMSQ diagnostics; this method is the separate classical tabular Page recurrence, not a regression fit or calibrated fixed-horizon significance test.

## Exact represented recurrence and chronology

For an unchanged supplied reference level `mu`, nonnegative allowances `k_plus` and `k_minus`, and positive decision thresholds `h_plus` and `h_minus`, initialize both statistics at zero. At each finite observation `x` before the first alarm, use

```
S_plus  = max(0, S_plus  + x - mu - k_plus)
S_minus = max(0, S_minus + mu - x - k_minus)
```

All supplied binary64 values denote their exact represented real values. Each `x`, `mu` and allowance enters its signed exact accumulator separately: an intermediate residual, standalone subtraction outside finite range, or rounded display is never fed back as the old statistic. An exact nonpositive update resets just that excursion to zero. This maintains the classical mathematical recurrence for every consumed sample without cumulative floating rounding in the statistic itself.

The first exact inclusive threshold comparison `S_plus >= h_plus` or `S_minus >= h_minus` latches the upward or downward alarm. Because the previous two statistics were strictly below their respective positive thresholds, simultaneous first crossing would require both signed increments to be strictly positive. Their sum is `-(k_plus+k_minus)<=0`; simultaneous first crossing is impossible under the stated model. The implementation refuses an unexpected contradictory crossing before committing state.

After an alarm, a valid `step` reports the same latched state with `consumed=false` and the count and first-alarm index unchanged. Nonfinite observations are still rejected, even after an alarm. `reset` clears both exact sums, sample count and alarm but keeps all parameters. `snapshot` returns the last committed diagnostics with `consumed=false`, without arithmetic. Ordinary copies carry independent exact accumulators. No internal time base exists: each consumed sample represents one observation in the supplied order.

## Display values are not threshold decisions

The returned `PageCusumStatistic::value` is the nearest-even binary64 display of the nonnegative exact excursion, and `fraction`/`exponent` are an exponent-separated rounded display of the same quantity. The exact decision is `reaches_threshold`; the alarm is not derived by comparing either rounded display against the threshold. An exact positive excursion may round upward to the threshold before it reaches it, and an exact finite real alarm excursion may exceed the finite binary64 range. The latter can produce positive infinity in `value`; its normalized `fraction` and `exponent` remain available. Neither case alters the exact decision.

For example, with baseline and allowances zero and upward threshold `1`, observations `1-2^-53`, `2^-54`, `2^-54` give exact upward statistics `1-2^-53`, `1-2^-54`, and `1`. The rounded display at the second step is already `1` under ties-to-even, but the first alarm is at observation index 2, not index 1. The hidden exact tail is kept even when separate floating additions would lose it. A negative input and baseline of opposite finite extremes can generate a residual outside binary64 finite range; the accumulation and crossing comparison still use the finite original operands. The diagnostic display may overflow, not the exact real decision.

The bounded internal accumulation is sufficient for all possible consumed observations representable by the `size_t` counter: each direction has at most three single finite terms per sample, plus one threshold in a temporary comparison. The stored positive and negative magnitude totals are each less than `(3*n+1)*2^1024` for `n` consumed samples; the smallest nonzero summand is at least `2^-1074`. These ranges are well inside the library's shared exact triple-product accumulator. Display finalization consumes only copies. Resetting a nonpositive statistic discards its exact earlier terms, as required by the Page max recurrence. A counter exhaustion is rejected before mutation. The state uses fixed memory independent of past observation count and no additional allocation in a successful update; the initially allocated storage and explicit independent copies are constant-size. This is a work/storage property, not a measured real-time guarantee.

The equivalent partial-sum identity provides an independent reference: for increments `d_j=x_j-mu-k_plus`, let `T_0=0` and `T_n=sum(d_1,...,d_n)`. Then `S_plus(n)=T_n-min(T_0,...,T_n)`. The negative side uses its own increments `mu-x_j-k_minus`. This identity follows by induction from the max recurrence; it does not depend on default floating arithmetic. Focused fixtures use exact rational partial sums, prefix minima, earliest crossings, and independent rounded display values, including below-threshold rounded aliases, extreme cancellations, subnormals, exponent-separated overflow displays, and latched chronology. Long cancellation, copy/reset rollback and arithmetic environment controls are tested separately.

## Example: monitoring a supplied thermal-residual baseline

The following illustrative scalar residual sequence has a known supplied baseline of zero, with allowance `0.25` and decision threshold `1` in its units. These numerical settings demonstrate the algorithm; they are not statistically calibrated monitoring parameters.

```cpp
#include <control_library/page_cusum.hpp>
using namespace control_library;
PageCusumDetector detector({0.,0.25,0.25,1.,1.});
(void)detector.step(0.75); // S_plus = 0.5; no alarm
const auto r=detector.step(0.75); // S_plus = 1; upward first alarm
if(r.alarm==PageCusumAlarm::upward) {
    // Record/inspect the indication using the caller's own validated workflow.
}
```

The reference level must be chosen by the caller and remain applicable over the monitored interval. Positive allowances remove some small drift from each excursion, and threshold magnitude trades sensitivity against alarm frequency and delay. The library does not establish that the samples are independent, identically distributed, stationary, Gaussian, or generated by a known likelihood model. It does not choose statistically calibrated thresholds, infer a confidence level, compute an average run length, locate the actual change instant, adapt or estimate the baseline, identify a physical fault, or guarantee safety. An exact algorithmic crossing is not proof of a physical change, and no crossing is not proof that the process is unchanged. Thresholds and policy must be validated for the intended process and error costs outside this method.

## Arithmetic boundary

The parameter-setting constructor, update, and reset require ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected gradual underflow and strict compiler arithmetic. Detected unsupported arithmetic throws before state changes; no rounding/flush mode is forced. Probe standard exception flags are restored on successful flag handling, while normal display computation may raise flags. The snapshot is a copy of already committed data and performs no floating arithmetic. The caller must not modify the floating environment asynchronously during the operation. Invalid parameter/sample ranges throw explicitly; actual range overflow in a statistic's display is allowed and identified by the separate exponent-scaled diagnostic. No approximate fallback threshold decision is supplied.

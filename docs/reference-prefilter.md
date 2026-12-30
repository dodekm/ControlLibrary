# Sampled positive-weight reference prefilter and nominal discrete ZV/ZVD taps

`control_library/reference_prefilter.hpp` provides a causal, model-free scalar reference FIR with nonnegative factored weights, explicit input prehistory and correctly rounded normalized values. It is an online command prefilter, not the existing batch FIR identification/prediction API, a model-based reference governor, delay predictor or controller. The generic filter requires no plant model. An optional small classical input-shaper tap constructor expresses two nominal integer-delay algebraic filters without prematurely rounding their squared modal attenuation.

## Exact represented reference calculation

Each caller-provided tap has nonnegative integer delay `d_i`, and two finite nonnegative represented binary64 factors `w_i` and `f_i`. The exact raw weight is `W_i=w_i*f_i`, evaluated mathematically on the represented factors and **not** pre-rounded to binary64. For an ordinary positive weight use `factor=1`. Either factor zero disables the tap; negative/nonfinite factors are rejected. Duplicate lags are permitted and not combined by a rounding-prone coefficient addition. At least one strictly positive tap is required. The normalized reference value at sample `k` is

```
r_filtered[k] = RN( sum_i(w_i*f_i*r[k-d_i]) / sum_i(w_i*f_i) ).
```

`RN` means one correctly rounded nearest-even binary64 result on the supplied represented operands. A weight product may individually overflow or underflow standalone binary64 but its original factors remain valid. Positive weights guarantee the exact quotient lies between the smallest and largest active reference samples. Nearest rounding of a finite value between represented endpoints remains within those same endpoints. The implementation verifies the resulting finite hull membership. It preserves any constant numerical input exactly, using a fast constant-sample path; exact zero yields +0 and a negative nonzero ideal value that rounds to zero yields -0. This contract does not otherwise promise signed-zero bit identity. A truly monotone raw input sequence, including consistent prehistory, yields a numerically monotone output because the weighted mean and RN are monotone in each active sample.

The filter smooths a supplied command/reference only. A bounded or monotone command need not produce a bounded, monotone or stable physical trajectory, nor does it provide an actuator slew-rate or state/output constraint. It does not impose an engineering margin or delay trade-off, guarantee vibration reduction, or certify an external controller. For admissibility with a known state/reference set, see the distinct scalar reference governor concept. The caller implements appropriate clocking, controller design and any physical constraints.

## Explicit clock and history

Let `D` be the largest lag among positive taps. Initialize with exactly `D` finite raw input samples `r[-D], ..., r[-1]`, oldest first. `constant_prehistory(taps, initial_reference)` explicitly assumes that all prior raw samples equal the supplied constant; it does not infer a past command. Disabled taps do not enlarge actual history. Per-call tap and lag options cap all given taps/lags, including disabled ones. `preview(raw_reference)` evaluates the current sample without mutation. `step(raw_reference)` returns the same current-index value and only then appends that raw sample to a fixed-size ring, advances its cursor and increments the sample index. No shifting of all history and no per-step dense data allocation are needed. Repeated previews do not consume history. `reset(history)` and `reset_constant_prehistory(value)` reset sample index and history. Failed step/reset does not update observable index/history. Zero maximum positive lag is valid with empty explicit history. Sampling period is positive finite metadata; no asynchronous scheduling, fractional-lag interpolation or resampling occurs.

## Exact quotient and bounded search

The numerator is a signed sum of exact triple represented products `w_i*f_i*r[k-d_i]`; the denominator is a positive exact sum of `w_i*f_i`. Fixed-width signed binary accumulators preserve cancellation tails, subnormal products and terms individually outside standalone range. No normalized weights are rounded before calculating the output.

A cached exponent-separated denominator and the current exact numerator's exponent-separated rounded leading value give a scaled approximate quotient. It is not by itself a correctness criterion. For each candidate `q`, evaluate the exact sign of `N-Den*q` with the original factored tap weights. If the true quotient lies above `q`, let `s` be its next distinct representable neighbor toward the hull maximum (similarly toward the minimum when below). Compare

```
N - Den*(q+s)/2
```

using exact signed sums of the original triple products for both half endpoints. This never forms an overflowing or rounded physical midpoint first. Its sign determines which side of the nearest-even rounding-cell boundary contains the exact quotient. An exact tie selects the even binary64 significand. If the current cell cannot be accepted, move to its adjacent finite value, at most eight local cell checks by default. This is a bounded attempt, not a proof that the scaled approximation always starts in a particular cell.

If local checks are exhausted, the independent finite binary64 lattice fallback bisects the interval between the represented hull endpoints by their ordered unsigned encodings (complement negative bits, flip the sign bit of nonnegative representations). Exact sign of `N-Den*x` determines each half. The initial width is below `2^64`; each midpoint reduces the remaining integer width by at least ceiling halving, giving at most 64 lattice midpoint checks. Two sign-bracketing adjacent distinct values determine the rounding cell; exact midpoint comparison and even parity establish the final result. Exact numerator zero is handled directly, so the two signed-zero encodings do not cause an ambiguous strictly sign-bracketed final cell. Negative nonzero rounded zero is returned with its sign.

To exercise the independent lattice path directly, configure `maximum_local_rounding_cell_checks=0`; values 0 through 8 are supported. Constant sample hull or exact zero numerator bypasses either search. The diagnostic `rounding_cell_checks` counts local cells (each may require center and midpoint comparisons), `used_lattice_fallback` reports the independent bracket path, and `lattice_midpoints` counts its midpoint checks. Each comparison visits the original positive tap factors; the ordinary path uses a small bounded number, and the lattice path uses at most 64 plus endpoint/final comparisons. This is a bounded algorithm and storage description, not a measured runtime speedup or hard real-time guarantee. Fixed-size exact accumulator scratch, retained raw tap factors, scaled denominator metadata and the raw ring are the numerical structures; the caller sets tap and delay size caps.

## Discrete ZV/ZVD nominal algebraic tap helper

For a conceptual sampled flexible mode with a **caller-specified** positive integer half-period lag `L` and modal attenuation `K` over that lag, with finite represented `0<K<=1`, the ideal normalized scalar FIRs are

```
H_ZV(z)  = (1 + K*z^-L)/(1+K)
H_ZVD(z) = (1 + K*z^-L)^2/(1+K)^2.
```

The raw weights are `[1,K]` for two impulses at `[0,L]`, or `[1,2K,K*K]` for three impulses at `[0,L,2L]`. `discrete_reference_shaper_taps` returns the weights in factored form (for order two, the last weight is two factors each equal to K). This retains the exact tiny squared weight even when rounding `K*K` would give zero. In exact nominal mathematical algebra, at a nonzero complex modal pole `z` satisfying `z^L=-K` the first filter numerator vanishes; the second has the repeated zero. Neither root condition nor the attenuation/lag estimate is checked against an actual plant by this library. A real sampled mode might not have a half-period on an integer lag, might have unmodelled modes or nonlinear constraints, or could have a wrong attenuation; rounded sample evaluation also differs from an exact linear real-arithmetic system. No actual vibration suppression or stability certification is implied by these nominal polynomial identities.

```cpp
#include <control_library/reference_prefilter.hpp>
using namespace control_library;

// Illustrative algebraic teaching input, not a hardware tuning procedure.
const auto taps = discrete_reference_shaper_taps(2,.5,
    ReferenceShaperOrder::zero_vibration_derivative);
auto filter = SampledReferencePrefilter::constant_prehistory(taps,0.);
const auto first = filter.step(1.);  // RN(4/9)
const auto second = filter.step(1.); // RN(4/9)
// At index 2 and 3: RN(8/9); at 4 and later: 1.0.
```

This simple command-step sequence is exact relative to represented weights and clock. The extra delay intentionally changes the command shape; determine whether that trade-off fits an independent application. For a general model-free smoother, supply your own positive delayed weights rather than invoke a nominal mode interpretation.

## Validation and finite environment

- Finite factors and history, at least one positive pair, valid positive sampling period, bounded provided tap count and lags, exact effective history length, and delay index/byte representability are checked before retaining memory. For ZVD, the doubled lag must be representable. Size caps do not guarantee successful allocation. `step()` checks sample-index overflow. Nonfinite raw samples or reset state throw without accepting an update.
- Strict ordinary nontrapping IEEE binary64 with detected FE_TONEAREST/gradual underflow and expected bit layout required. A guarded probe tests denormal input, tiny exact/inexact result, midpoint tie and nearby rounding. Probe results are materialized before restoring standard flags, no forced ambient mode. Unsupported detected arithmetic throws; no universal detection claim for arbitrary implementation-specific modes. Normal numerical work may set flags. Ordinary copies own independent memory, moved-from objects are not usable, and external synchronization is required for simultaneous access.
- Focused cases use independently exact rational quotients and representable-rounding references, including signed zeros, small weighted midpoint tails, huge cancellation, standalone overflowing and underflowing factored weights, duplicate and disabled lags, ring/reset/copy, forced finite-lattice path, caps, exact nominal ZV/ZVD polynomial identities and monotone raw inputs. Independent mathematical source-reference evidence and actual native test/consumer results remain separate.

# Finite-window persistent excitation of input records

`analyze_persistent_excitation` diagnoses whether a sampled multichannel input contains sufficiently independent directions across a chosen lag order and finite window length. This is complementary to [local parameter information analysis](experiment-design.md): an informative input is useful, but it does not by itself establish the identifiability of a particular dynamic model or the statistical consistency of an estimator.

For `m` input channels, lag order `L`, and positive physical input scales `s_c`, construct the `mL`-dimensional regressor

\[
\phi_t=\begin{bmatrix}
\widetilde u_t\\\widetilde u_{t-1}\\\vdots\\\widetilde u_{t-L+1}
\end{bmatrix},\qquad \widetilde u_{c,t}=u_{c,t}/s_c.
\]

The first usable regressor is at zero-based sample `L-1`. The implementation uses the measured samples only (no invented prehistory or zero padding). It does not mean-center or detrend inputs: a DC component contributes exactly as supplied. Apply any desired operating-point removal before analysis. Empty `channel_scales` selects physical units exactly as recorded; automatic energy normalization could otherwise hide an input channel whose real amplitude is too weak.

For a window of `W` successive usable regressors, form `H` with rows `phi_t^T`. Its RMS singular spectrum is the spectrum of `H / sqrt(W)`. With singular values `sigma_j` of this normalized matrix,

\[
\frac{1}{W}\sum_{t\ \text{in window}}\phi_t\phi_t^T
=\frac{H^TH}{W},\qquad \lambda_j=\sigma_j^2.
\]

Consequently requiring `minimum_rms_singular_value = sqrt(alpha)` corresponds to the finite-window average excitation bound `H^T H/W >= alpha I`. This library does not explicitly form the Gram matrix or square the singular values, avoiding loss of accuracy and range from that operation. It reports the RMS singular values, which are square roots of the information-like eigenvalues, not eigenvalues themselves.

```cpp
#include <control_library/persistent_excitation.hpp>
using namespace control_library;

// One column per sample and one row per input channel, matching fit_arx.
Matrix inputs = Matrix::Zero(1,28);
for (Eigen::Index t=0;t<inputs.cols();t+=4) inputs(0,t)=1.;
PersistentExcitationOptions options;
options.lag_order=4;
options.window_samples=8;
options.minimum_rms_singular_value=.4;
const auto pe=analyze_persistent_excitation(inputs,options);
if (pe.complete() && pe.all_windows_meet_target) {
    // Every complete overlapping 8-regressor window has rank four and
    // minimum RMS singular value 1/2 for this periodic impulse sequence.
}
```

A zero `window_samples` selects the full usable record. `window_stride=1` checks every complete overlapping window; larger strides check only complete stride-aligned starts. Each window summary lists its first regressor sample, numerical rank, effective cutoff, largest/smallest RMS singular values and their logs, relative smallest value, and target result. The smallest value includes structural zeros when `W < mL`. The weakest evaluated window is selected by smallest RMS singular value (earliest numerical tie); its full spectrum and a unit weakest direction are supplied in the scaled lag coordinates, ordered by lag, then channel. In a wide window the direction is a structural null direction obtained with a thin orthogonal factor. The direction is checked against the reported spectrum in original window units after a common range scale.

## Numerical rank and range

A window meets the target only if all `mL` directions are resolved above the relative cutoff and the minimum RMS singular value is at least the requested nonnegative threshold. A zero amplitude threshold still requires full numerical column rank. For dense orthogonal factorizations the effective relative rank cutoff is the maximum of the requested cutoff and a standard dimension-dependent arithmetic floor `4 * epsilon * max(W,mL)`. Even if the requested cutoff is zero, a numerical near-zero dense singular value is not proof of an independently excited direction. Exact disjoint lag-column support uses independent compensated scaled column norms without that additional subspace roundoff floor; every nonzero direction can be represented separately in exponent form. This latter case matters for multichannel impulses with very different physical amplitude units.

Input-unit conversion and window scaling use exponent-separated values. For example, an RMS singular value can underflow to zero or overflow to infinity as an absolute binary64 diagnostic while its logarithm, rank and threshold comparison remain meaningful. A negative infinite log means a zero in the computed numerical spectrum; a finite log with absolute zero/infinity indicates range limitation of the absolute diagnostic. Dense coupled lag data whose scaled nonzero entries cannot be represented, or exceptionally severe unresolved numerical ranges at a very small cutoff, report numerical failure rather than a falsely resolved excitation diagnosis. A completed calculation with rank-deficient or weak windows is a *successful diagnosis* (`complete()` true, `all_windows_meet_target` false), not a solver failure.

## Overlapping-window computation

Direct windows use a singular-value decomposition of the lag matrix in common power-of-two units. For sufficiently tall overlapping windows, the implementation caches QR factors of aligned blocks. If a block matrix `B=Q R`, replacing its rows by `R` preserves singular values when stacked with other independently orthogonally reduced blocks and the uncovered raw boundary rows. This permits fewer rows in repeated SVDs without forming normal equations. Each block retains its local units; scaling into a window must preserve the data range. A near-zero mode, rank/absolute-threshold ambiguity, or unresolved cached scale triggers a direct-window SVD. `reuse_block_qr=false` selects the direct implementation for comparison, except for the exact disjoint-support norm path. The counters identify compressed, direct and fallback windows; the weakest-direction calculation is separate. This is a finite-precision numerical diagnostic, not symbolic rank determination or an interval-certified singular-value bound.

On exactly disjoint lag-column support, the RMS is formed from the mean squared amplitude; a fully occupied constant-magnitude column retains that represented magnitude exactly. Near a numerical decision boundary, rank uses the strict squared-energy comparison and the requested absolute RMS target uses an inclusive squared-energy comparison in the original sample and channel-scale units. The cross-products are decomposed into exact binary terms with reversible common scaling; unresolved comparisons return numerical failure, not a tolerance-expanded decision. The displayed RMS and ratio remain rounded diagnostics and can differ by an ulp from a threshold even when the exact boundary decision is resolved. Dense SVD thresholds and floors are unchanged.

The `maximum_workspace_entries` budget applies separately to a direct window matrix and the QR cache, before factorization workspace. A too-large direct window throws because it could not be used for a necessary fallback. A cache exceeding its budget just disables reuse; it does not prevent an otherwise valid window diagnosis. Input normalization and window summaries have additional work/storage proportional to record size/returned windows. Invalid dimensions, lags, window/stride, nonfinite data or nonpositive channel scales throw `std::invalid_argument`; dimension or matrix-budget limits throw `std::length_error`. If numerical failure occurs partway, already computed window summaries may remain in the result, but the diagnosis is incomplete. Only `complete()` plus `all_windows_meet_target` establishes that the evaluated finite windows meet the selected numerical target.

A finite record cannot prove persistent excitation for unobserved future windows, skipped stride starts or another lag order. Nor does an input-only test certify a particular model's Fisher rank, causal identification, residual whiteness, stability, correctness of disturbance modeling, or closed-loop identification consistency.

## Verification and performance

The dedicated test includes periodic multichannel impulse lags with known singular spectra, an exact relative-rank equality and a one-ULP absolute threshold test, constant and duplicate-channel inputs, structural wide-window nullspace, a quiet interval with an independently known first weak window, separate channel scales spanning 1800 binary exponents, normalized RMS overflow/underflow with finite logarithms, unresolved dense range, and explicit window/cache budgets. Direct reference tests construct the lag matrices independently and evaluate their SVDs. For 75 ordinary dense windows the maximum smallest-RMS difference was 4.996e-16 (4.285e-16 relative to the largest); 75 windows with varying block amplitudes over 200 binary exponents gave maximum error relative to the largest of 7.143e-16. Duplicate channels forced all 75 cached candidates back to direct SVD. The direction's norm and physical Rayleigh norm are checked against the independent reference.

Build the opt-in benchmark using `cmake --build build --config Release --target benchmark_persistent_excitation`. It compares the direct and cached paths on precisely the same 326 complete windows (two channels, lag order six, 768 regressors per window, stride five) with identical rank and amplitude thresholds. In isolated GCC 14.2/Eigen 3.4.1 optimized comparisons, all 326 windows used 35 cached block factors, with matching ranks, target decisions and maximum spectrum difference 2.554e-15. Three alternating-run median times (five trials per run) were 44.307/43.744/44.558 ms for direct and 20.161/21.275/20.238 ms for reuse. The median of run medians is approximately 44.31 vs 20.24 ms, a 2.19-fold lower elapsed time on this fixture, including cache preparation and weakest-direction diagnosis. This is a matched local workload comparison, not a universal speed guarantee. Short windows, sparse disjoint support, separated scales, and near-rank failure have different computational paths.

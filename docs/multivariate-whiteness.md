# Multivariate residual lag diagnostics and whiteness calibration

`analyze_multivariate_whiteness` tests multichannel temporal correlation rather than comparing independent scalar autocorrelation curves alone. For example, a residual channel can be nearly uncorrelated with its own past while still being strongly related to the previous value of another channel. The routine reports directed channel lag correlations, lag energies after contemporaneous sample whitening, and a multivariate portmanteau statistic with explicitly conditional reference probabilities. It leaves the existing scalar `residual_autocorrelation` and `ljung_box_*` APIs unchanged.

Input rows are equally spaced time samples; columns are residual channels. For residual vectors `e_t`, subtract the sample mean and define

\[
C_k=\frac{1}{N}\sum_{t=k}^{N-1}(e_t-\bar e)(e_{t-k}-\bar e)^T,\qquad k=0,\ldots,h.
\]

The common divisor is `N`, including the lost pairs at positive lag. The first coordinate of each matrix entry belongs to the **current** channel, the second to the **past** channel. At full contemporaneous covariance rank, let `W C_0 W^T = I` be a sample whitening transform and define `R_k=W C_k W^T`. The squared Frobenius energy does not depend on the choice of orthogonal coordinates within the whitened space. The reported statistic is the explicitly defined multivariate Ljung–Box-style extension

\[
Q=N(N+2)\sum_{k=1}^h \frac{\|R_k\|_F^2}{N-k}.
\]

For one nonconstant residual channel this is the existing scalar Ljung–Box statistic. The finite-sample multiplier is the Ljung–Box-style choice used here; it is not asserted to be identical to every multivariate portmanteau correction. The lag-zero matrix is reported but contributes zero to `Q`.

```cpp
#include <control_library/multivariate_whiteness.hpp>
using namespace control_library;

// residuals is N-by-d: a row is one synchronized residual vector.
MultivariateWhitenessOptions options;
options.maximum_lag=12;
const auto diagnostic=analyze_multivariate_whiteness(residuals,options);
if (diagnostic.complete() && diagnostic.asymptotic_reference_available) {
    // Inspect statistic, lag_contributions and asymptotic_p_value.
    // channel_lag_correlations[k](i,j) compares current i with past j.
}
```

## Whitening, rank and interpretation

Centering uses reversible binary input units and accurately accumulated shifted means; this preserves small representable residual changes around a large offset. Each variable channel is then centered and normalized to unit Euclidean norm. This yields original-channel lag matrices with entries `C_k(i,j)/sqrt(C_0(i,i)*C_0(j,j))`. Entries involving constant channels are zero placeholders, explicitly identified by `variable_channels`; their normalized correlations are mathematically undefined. Use `include_channel_correlations=false` to omit this supplementary matrix series when only whitened diagnostics are desired.

The implementation removes the constant sample direction by an orthogonal reflection, factors the centered, channel-equilibrated residual matrix with SVD, and reflects its retained orthonormal left singular vectors back to sample coordinates. These score columns have unit Euclidean norm; their positive-lag cross-products give the `R_k` above without computing the covariance inverse or squaring a design condition number. The centered covariance rank is therefore at most `N-1`. The effective relative cutoff is the maximum of the supplied cutoff and `4*epsilon*max(N,d)`; a near-zero dense singular direction is not declared resolved merely because a zero user cutoff was supplied. Retention is the strict comparison of each represented numerical singular value with the product of the effective cutoff and the largest represented singular value. If rounding the product creates equality, the original represented product gap is compared exactly; true equality remains excluded. This does not certify the underlying mathematical singular spectrum or the statistical assumptions. The `centered_singular_values` describe the dimensionless channel-equilibrated centered matrix after its constant direction is removed (length `min(N-1,d)`, not a list padded beyond that).

If the retained rank is `r<d` and `r>0`, the whitened lag matrices have shape `r x r`; the portmanteau statistic is a **retained-subspace diagnostic**. Its meaning is not that all original channels have a nonsingular covariance. Full-dimension asymptotic calibration is explicitly unavailable. An entirely constant/zero residual record has no variable direction and cannot yield a meaningful whiteness statistic; this reports numerical failure with rank zero instead of a deceptively favorable p-value. In either rank, the SVD whitening axes themselves have arbitrary orthogonal orientation. Use the channel-normalized matrices to interpret a particular original-channel pair and lag; use the whitened aggregate energies for the rotation-invariant multichannel statistic. Nonsingular channel reparameterization gives the same aggregate in an accurately resolved full-rank case, but numerical rank truncation need not be invariant under arbitrary ill-conditioned mixtures.

Extreme scales across different channels are handled individually. If a single channel's input range prevents a reversible working-unit change, or its whitening orthogonality check fails, the diagnosis is explicitly incomplete rather than quietly reporting a transformed residual sequence with lost values. This is a numerical diagnostic, not symbolic rank analysis.

## Two different reference probabilities

**Asymptotic chi-square.** For a fixed number of channels and positive lags, a correctly specified independent identically distributed zero-mean white residual sequence with nonsingular contemporaneous covariance and suitable finite moments has standardized positive-lag cross-products that asymptotically lead to a chi-square portmanteau reference. The finite-sample factor above has the same large-`N` limit. The nominal degrees of freedom are `d*d*h - fitted_degrees_of_freedom`; the latter is an explicitly user-supplied deduction, not an automatically justified adjustment for fitting a model. Different model structures, serial dependence, conditional heteroskedasticity, estimated parameters, data-dependent lag selection, small samples or a large channel/lag choice can invalidate or badly approximate that reference. `asymptotic_reference_available` indicates only that the full-rank nominal reference probability could be computed; it does not assert that the statistical assumptions hold. Use `compute_asymptotic_tail=false` to omit the approximation. Rank-deficient data never receive an automatic chi-square p-value for an inferred effective dimension.

**Permutation calibration.** For independent exchangeable residual vectors (for example held-out residuals from a fixed model, under an iid null), set `permutations` to a positive count and choose `permutation_seed`. The method uniformly permutes complete residual rows, not their channel components, preserving contemporaneous cross-channel relationships. Centering, sample covariance and the numerical column space are invariant under row permutation in exact arithmetic. It therefore reorders the fixed orthonormal sample scores, avoiding refactorization and preserving their chosen rank for every trial. With `B` random permutations and `T` statistic values at least as large as the observed value, the upper-tail estimate is

\[
p_{\mathrm{perm}}=\frac{1+T}{B+1}.
\]

Numerically indistinguishable statistic ties are included conservatively. This is a conditional Monte Carlo randomization calibration, with resolution `1/(B+1)`, valid only under row exchangeability of the input residual vectors under the null. The retained-subspace statistic of rank-deficient but nonconstant data can still undergo this conditional test, since the rank/whitening subspace and statistic are fixed under row permutations; it remains a subspace diagnostic, not a full-rank covariance test. Permutation calibration is not generally justified after fitting/adapting a model to the same observations or when the residual distribution changes over time. Options reject combining a positive fitted-degree deduction with permutations, but a zero deduction is not proof of exchangeability. The caller must justify the assumptions. Identical seed, record, ordering and computation route use a deterministic unbiased bounded selection from the standardized `mt19937_64` engine. The plus-one result never reports a zero Monte Carlo p-value.

A large p-value in either reference is not proof that the residuals are independent, Gaussian, homoscedastic or predictive-model adequate. In particular uncorrelated nonlinear dependencies can remain invisible to lag covariance statistics; testing several lag selections after observing the record changes interpretation. Report diagnostics from an independently specified validation interval where possible.

## Computation, resource limits and evidence

The direct route computes current/past matrix products on truncated row intervals. The accelerated route uses a zero-padded cross-FFT of length at least `N+h`; for the convention used here inverse transforming `F_i*conj(F_j)` yields current channel `i`, past channel `j` at positive lag. The reversed direction comes from the negative-lag index, so one inverse per unordered channel pair suffices after caching one forward spectrum per channel. This retains both directed correlations and avoids circular-wrap contamination even when `N+h` is exactly a power of two. Automatic method selection uses a conservative work/range heuristic. Select `ResidualCorrelationMethod::direct` or `::fft` explicitly for reproducible comparisons. Forced FFT beyond the explicit spectrum/scratch budget or supported transform length throws `std::length_error`; automatic mode chooses direct products instead. The combined returned lag-matrix budget is independent of the FFT workspace budget. Permutations reuse the same correlation plan but compute lag energies only. Increasing the number of permutations increases computation correspondingly; there is no internal reassignment of the reference test.

The dedicated test independently evaluates full-rank sample whitening with Cholesky on moderate-scale inputs and explicit directed time-lag sums. It checks scalar Ljung–Box reduction, even-degree chi-square upper-tail reference, delayed channel orientation, nonsingular mixing and extreme units, huge-offset within-spacing variation, rank-deficient/constant/short records, exact result/FFT budget limits and deterministic seeded permutations. In 64 seeded full-rank reference cases the maximum portmanteau difference was 5.685e-13, maximum lag-energy difference 1.288e-14, and maximum original-channel correlation errors 6.662e-16 for direct products and 8.882e-16 for FFT. Additional padding-boundary and last-lag directed checks gave maximum error 6.662e-16. Independent seeded row permutations gave 77 upper-tail cases out of 127 draws, both direct and FFT, so the plus-one p-value was exactly 78/128 = 0.609375 for that test fixture, not a claimed universal statistical calibration.

Build the opt-in benchmark using `cmake --build build --config Release --target benchmark_multivariate_whiteness`. It compares complete direct and cross-FFT diagnostics for the same 6-channel, 6144-sample record and 768 positive lags, excluding the optional asymptotic/permutation calibration in both paths. In isolated GCC 14.2/Eigen 3.4.1 optimized comparisons, three alternating-run medians (five trials per run) were 84.805/82.529/84.474 ms for direct and 6.539/5.445/6.953 ms for FFT. The median of run medians is approximately 84.47 vs 6.54 ms, a 12.92-fold lower elapsed time on this fixture, including centering, whitening and both lag series. Maximum paired matrix difference was 6.662e-16 and the portmanteau values agreed to the represented binary64 output (Q≈33740.4035). This is a matched local workload benchmark, not a universal FFT speed guarantee or a test of statistical power.

### Small variations after anchor centering

For original-channel lag diagnostics, a guarded replay detects when the subtraction of a large anchor has lost a variation that matters to a small recentered value. It then centers that channel from the represented original data using signed binary sums and a row-count division, retaining a representable small variation before normalization. The sample-whitened SVD basis, covariance rank, statistic and permutation calibration are computed from the unchanged numerical subspace; this correction is specific to the original-axis diagnostic. Very small cross-products may still be limited by lag arithmetic, especially FFT roundoff. No universal arbitrarily small whitening accuracy is implied.

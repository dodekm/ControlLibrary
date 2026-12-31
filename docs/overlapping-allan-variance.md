# Overlapping Allan variance and deviation

Use `overlapping_allan_variance` on a uniformly spaced sequence of scalar sample **values** (frequency values in the traditional application), with an integer averaging factor `m`. The basic sample interval is supplied by the experiment, not inferred by this routine; the averaging time is `m * sample_interval`. If measurements have units U, variance has U² and deviation has U.

For N samples with 1 ≤ m ≤ N/2, let W=N−2m+1. Define

- S_k = sum of y[k+m ... k+2m−1] minus sum of y[k ... k+m−1], k=0,...,W−1.
- V = sum(S_k²) / (2 m² W).
- A = sqrt(V).

This is the fully overlapping finite-record frequency-data estimator (Riley, NIST SP 1065, §5.2.4, equation 10, [official source](https://doi.org/10.6028/NIST.SP.1065)). Its adjacent blocks within each pair do not overlap; different pairs share observations. Do not equate W with a count of statistically independent observations. This is not a phase/timestamp input, modified/Hadamard estimator, confidence interval, equivalent degrees of freedom, drift removal, or noise classifier.

The differences slide by S_(k+1) = S_k + y[k] − 2*y[k+m] + y[k+2m]. Every input is an exact signed integer multiple of binary64 eta=2^−1074; integer arithmetic forms these differences, squares, and sum without rounding block means. Variance and deviation are rounded separately to nearest-even using exact threshold comparisons, never by taking the square root of the rounded variance. A positive variance that rounds to zero can still have a positive deviation; a variance that rounds to infinity can still have a finite deviation. The exact strict-excess flags detect mathematical values above maximum finite even if the display rounds to maximum finite. Exact-zero and exact representability flags distinguish mathematical zeros from display underflow.

## Public API and resource behavior

`#include <control_library/overlapping_allan_variance.hpp>`

`OverlappingAllanResult overlapping_allan_variance(const std::vector<double>& observations, std::size_t averaging_factor, const OverlappingAllanOptions& options={});`

- Invalid shape/factor throws `std::invalid_argument`. After shape validation, the caller observation limit (default 2^20, or the largest size_t if smaller) is checked before a distinct fixed arithmetic bound of 2^20. Admitted nonfinite values throw.
- The square-product budget defaults to 32,000,000 counted 32-bit multiplication terms. A zero cap permits only zero-window squares. A refusal reports completed pairs and work, not a partial estimate; both displays remain NaN. No data are changed.
- For a nonzero integer difference, let L be the inclusive span between first and last nonzero 32-bit words and J the number of nonzero words. The counted cost of one square is J L ≤ 67² = 4489. Thus the counter is bounded by 2^20·4489 < 2^33. Other integer scans, shifts, comparisons, bookkeeping and admission work are not included. The exact fixed local workspace does not grow with N or m, no dynamically allocated solver workspace; neither cap is a hard-real-time or measured latency guarantee.
- The initial 2m inputs and remaining rolling updates require linear work in N for a fixed binary64 layout; window-square work has the explicit cap. Each output uses at most 63 lattice-bracket decisions and 66 total exact threshold comparisons. Constant-sized arrays bound the integer ranges; no intermediate floating-point products or division.
- Requires supported IEC 559 binary64 storage and strict representation semantics. A detected fast-math build or unexpected layout throws `std::runtime_error`; integer paths do not depend on the active arithmetic rounding mode. Native target verification is separate.

Result fields include `status`, `computed()`, observation/factor/window counts, completed-window/product counts, the two displays, their respective exactness and strict range flags, `exact_zero`, and bracket/comparison counts.

## Worked example (analytical)

Take six uniformly spaced values (1,1,3,3,1,1). At m=1 the five differences are (0,2,0,−2,0), giving V=4/5. At m=2 the three differences are (4,0,−4), giving V=4/3. At m=3 both adjacent block sums equal 5, so V=0.

| m | W | exact V | exact A |
|---:|---:|---:|---:|
| 1 | 5 | 4/5 | sqrt(4/5) |
| 2 | 3 | 4/3 | sqrt(4/3) |
| 3 | 1 | 0 | 0 |

The example demonstrates that the estimate need not be monotone with averaging factor, and an exact zero at m=3 does not mean the underlying sequence is constant. For zero-offset stationary independent samples of common population variance σ², the expectation is σ²/m; no such probabilistic assumption is needed to evaluate a supplied finite record. A deterministic ramp y_k=a+bk yields V=b²m²/2. Neither result identifies the stochastic law of an observed experiment.

Run the public consumer `examples/overlapping_allan_variance_consumer.cpp` to compare exact expected raw bits and print the three records. The expected values and source fixtures are independent exact rational references, not an observed native run or accuracy guarantee for a physical transducer.

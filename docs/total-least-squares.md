# Total least squares and Deming regression

Ordinary least squares treats regressors as known and puts the residual in the
response. Total least squares (TLS) instead permits corrections in measured
predictors **and** the measured response. For example, two independently
calibrated sensors can both have substantial measurement errors. Classical
scalar-response TLS with independent channel errors is closely related to
Deming regression when there is one predictor.

ControlLibrary's `total_least_squares` minimizes the sum of squared, whitened
data corrections:

\[
 \min_{\beta,b,\Delta X,\Delta y}
     \|\Delta X D_x^{-1}\|_F^2+
     \|\Delta y/\sigma_y\|_2^2,
 \quad
 (X+\Delta X)\beta+b\mathbf{1}=y+\Delta y,
\]
where \(D_x=\operatorname{diag}(\sigma_1,\ldots,\sigma_n)\), all standard
deviations are positive, and \(b=0\) unless a free intercept is requested.
The measurement scales are common across observation rows. With a free
intercept, the uncertain channels are centered first: a constant column is
*not* treated as an additional noisy predictor.

For the centered or uncentered augmented matrix
\(A=[XD_x^{-1}\;y/\sigma_y]\), a singular value decomposition finds the
nearest matrix of rank at most \(n\). Let \(u,v\) denote the left and right
singular vectors of the smallest singular value \(s\). The optimum correction
in whitened coordinates is \(-suv^T\). If the last component \(v_{n+1}\) is
nonzero, the coefficients in the original coordinates are
\(\beta_j=-\sigma_y v_j/(\sigma_j v_{n+1})\). The free intercept is
\(b=\bar y-\bar X\beta\) in the original coordinates. For a physically range-lost centroid or a strongly cancelling intercept, the implementation recovers the original-data residual sum divided by the row count, rounding it only after the sum and quotient are formed. This preserves fractional-subnormal centroids and adjacent normal centroid differences for the computed (rounded) slope. It does not claim that the SVD itself or the physical slope is exact.

A finite and unique solution requires
\(\sigma_n(A_{:,1:n})>\sigma_{n+1}(A)\). The implementation checks this
gap relative to the largest augmented singular value against a user-selected
tolerance, and does not return an arbitrary slope for a tied, rank-deficient,
or vertical fit. The displayed relative separation involves separately
rounded subtraction and division and can move to either side of the exact
represented gap. The strict acceptance decision instead compares the fused
remainder `fma(-largest, tolerance, design_min)` with the represented
smallest augmented singular magnitude. Unequal represented values give the
correct sign of the exact represented gap; rounded equality is resolved
using exact signed accumulation of the represented singular values and
tolerance product. True ties and negative margins remain rejected, while
strictly positive margins pass this check even when the displayed quotient
rounds below or to the tolerance. The SVD, displayed diagnostic and physical
fit calculation are unchanged. This check is judged on the computed
represented singular values, not an exact real-arithmetic SVD. The computation uses SVD on the data, not eigendecomposition
of its normal matrix. A common binary scale is used to avoid overflowing
the whitened matrix; no independent arbitrary column normalization changes
the specified metric.

## Usage

```cpp
#include <control_library/total_least_squares.hpp>
using namespace control_library;

TotalLeastSquaresOptions options;
options.fit_intercept = true;
options.channel_standard_deviations = Eigen::Vector2d(0.15, 0.20);
const auto fit = total_least_squares(measured_x, measured_y, options);
if (fit.complete()) {
    // For one predictor, coefficients(0) is the slope.
    const Matrix corrected_x = measured_x + fit.design_correction;
    const Vector corrected_y = measured_y + fit.observation_correction;
}
```

For \(n\) predictors, give at least \(n+1\) observations and either leave the
error-scale vector empty for equal unit scales or supply \(n+1\) **standard
deviations**, with the response last. A common positive multiplier of all
scales does not alter the optimum. The uncertainty *ratio* between channels
matters; it is not automatically inferred from the data.

The result includes additive data corrections, a dimensionless relative
uniqueness margin, and the relative correction norm. The absolute whitened
correction norm can legitimately overflow to infinity or round to zero even
when the relative norm and the physical fit remain representable. Inspect
`complete()` before using coefficients; failure leaves the coefficients and
correction arrays empty. A fit without finite coefficients/corrections or with
unresolved uniqueness returns `NumericalStatus::numerical_failure` and an
explanatory message. Invalid input dimensions and nonfinite/invalid settings
throw `std::invalid_argument`.

This method is not general correlated or arbitrary heteroscedastic TLS: it
assumes a common per-channel metric and independent errors. It cannot
establish causality, resolve lack of excitation, or estimate an unknown noise
ratio without additional assumptions. It is also not a robust outlier loss or
a parameter-covariance estimator. Extremely ill-conditioned or out-of-range
coordinates may require better physical units or report numerical failure.

The [calibration example](../examples/total_least_squares.cpp) demonstrates
two noisy instruments. The focused source test `tests/test_total_least_squares.cpp`
compares one-predictor fits with the closed-form Deming slope, multivariate
fits with an independent moderate-scale scatter eigenproblem, and verifies
scale equivariance and degenerate cases. The source benchmark
`benchmarks/total_least_squares.cpp` times deterministic exact-relation fits of
varying sizes and checks recovered coefficients, intercept and corrected-data
relation; its timing is not a performance claim for all possible noisy and
ill-conditioned data.

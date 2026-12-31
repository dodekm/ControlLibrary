# Covariance-sequence Yule-Walker AR identification

For the textbook chapter *Covariance-based autoregressive prediction*, see `handbook/chapters/yule-walker/standalone.tex` in the source checkout or source distribution. The exact historical standalone chapter and six-case focused tutorial passed their separate checks; the 15 companion CSV rows are analytical, not observed numerical output.

`fit_yule_walker` in `control_library/yule_walker.hpp` fits a scalar autoregressive predictor from supplied real autocovariance lags `r[0]..r[p]`. It complements `fit_arx` (sample-by-sample one-step regression) and `residual_autocorrelation` (lag diagnostics). The caller supplies consecutive lags from a zero-mean stationary process, with positive finite variance `r[0]`; the method does not estimate those lags or select a model order.

## Model and recursion

The predictor sign agrees with the ARX model: `y[k] = sum(a[i] y[k-i], i=1..p) + e[k]`. The Yule-Walker system is `T a = v` with `T[i,j]=r[abs(i-j)]` and `v[i]=r[i]` (one-based i,j). The Levinson-Durbin recursion avoids constructing a dense Toeplitz matrix. Start with empty coefficients and normalized prediction error `E0=1` (error variance divided by r0). At order k:

```
n = r[k] - sum(a[j] * r[k-j], j=1..k-1)
reflection = n / (r[0] * E_previous)
a_new[j] = a[j] - reflection * a[k-j], j=1..k-1
a_new[k] = reflection
E_new = E_previous * (1 - reflection^2)
```

All outgoing previous coefficients are used simultaneously. The exact original represented covariance lags enter a signed binary sum rather than an already rounded normalized covariance sequence. For each computed prior represented coefficient vector and positive error, compare the exact numerator magnitude with the exact represented product `r0*E_previous`. If its computed magnitude is at least that product, report `nonpositive_innovation`; an original pair lag with `abs(r[k]) >= r0` also fails the strict positive-definite necessary bound. These checks are not a proof of exact positive definiteness of an arbitrary higher-order input Toeplitz matrix, because prior algorithmic coefficients and errors are stored rounded.

The reflection is correctly rounded to nearest-even binary64 for the exact represented numerator and denominator of that step. An exponent-separated quotient is only an initial guess. Compare its adjacent positive binary64 midpoint margins by exact signed products `n - sign(n)*r0*E*x - sign(n)*r0*E*(gap/2)`. The half is an exponent shift, including the midpoint between zero and the smallest subnormal. At most four local midpoint iterations are followed, if needed, by monotone binary search on the nonnegative binary64 lattice [0,1] (at most 62 iterations). The resulting reflection can be signed zero if the exact ratio rounds to zero. A reflection rounding to magnitude one is not accepted. The next coefficients use single-round fused multiply-add, and the next normalized innovation is rounded once from the exact represented expression `E - E*reflection^2`. Compare the exact expression to `applied_relative_innovation_floor=max(relative_innovation_floor,2^-46)` before rounding; a nonpositive margin returns `innovation_floor`. A rounded zero innovation or nonfinite coefficient cannot be used and returns `coefficient_range`.

An accepted prefix contains all completed stages. Failure leaves the previous complete prefix in the result and records the one-based `failed_order`. `normalized_innovation_variances` includes the initial 1. The default and minimum effective floor are 2^-46: a caller may request another finite value in [0,1), but cannot waive the intrinsic conditioning guard by requesting less. This deliberately rejects some mathematically valid near-singular covariance sequences rather than accepting a spurious rounded positive innovation at a singular boundary; it is a numerical safeguard, not an all-order SPD certificate. The requested order is limited by `max_order` (default 512, hard budget 4096). Lag-zero-only input is a valid order-zero model. Retained work is O(p) storage, O(p^2) signed products and scalar FMA, plus bounded reflection comparisons; no speed or real-time measurements are claimed. Each fixed accumulator's largest count is bounded by the order budget: at most roughly 2p+4 finite products/triple products per residual check, within the shared accumulator's established exponent/magnitude range. A finite source covariance in extreme physical units never needs to be normalized in place.

## Diagnostics and numerical scope

For the completed prefix, independently reduce the original represented Toeplitz equations. For row i define `residual_i = sum(T[i,j]*a[j]) - r[i]` and the positive original-unit scale `B_i = r0 + abs(r[i]) + sum(abs(T[i,j]*a[j]))`. The exact represented row margin is `abs(residual_i) - residual_tolerance*B_i`; `represented_equations_within_tolerance` requires every margin to be <=0. This measure is explicitly a scaled row residual, not an exact normwise forward-error or statistical error bound. `max_scaled_equation_residual` is an approximate exponent-separated displayed ratio; it does not determine the certificate. Compare the direct innovation numerator `r0 - sum(a[j]*r[j])` exactly for positivity. Its normalized diagnostic is a rounded exponent-separated approximate ratio, possibly signed infinity or zero at extreme range. `innovation_variance` is the nearest-even represented product `r0*E`; it may round to zero for a positive subnormal-scale mathematical value. The normalized recursion errors remain available.

A complete numerical success requires the requested order, the exact represented row certificate and positive direct innovation. If the full recurrence completed but either final check fails, status is `inaccurate_solution`. An earlier recurrence failure keeps its status and both diagnostics are still provided for the completed prefix. A zero residual tolerance demands exact represented equations; ordinary coefficient rounding can fail this intentionally. The method is a numerical fit, not a guarantee of exact positive definiteness, conditioning, forward accuracy, stability of the rounded coefficient polynomial, calibrated confidence, or suitability for any physical process. Statistical consistency of input covariances must be established separately.

Ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, gradual underflow under detected controls, and strict compiler arithmetic are required. The initial arithmetic probe evaluates volatile results before restoring successful standard exception flags; normal diagnostic computation may raise floating-point flags. No unsupported arithmetic fallback is used. Because the method builds a local result, invalid options/input or an exception exposes no partially modified caller object.

## Example

```cpp
#include <control_library/yule_walker.hpp>
using namespace control_library;
const auto fit = fit_yule_walker({1., .5, .4375});
// Completed AR(2), a[1]=.375, a[2]=.25, E2=.703125.
```

The supplied covariance satisfies the equations `.375 + .5*.25 = .5` and `.5*.375 + .25 = .4375`. The reflection coefficients are `.5`, `.25`; the innovation is `.703125`. The source-only independent reference solves the exact Toeplitz system via rational Gaussian elimination and checks the represented recursive arithmetic, extreme range and lattice rounding against raw-integer/fraction oracles. Native tests are a separate validation gate.

# Shape-preserving interpolation

`PchipInterpolator` in `control_library/interpolation.hpp` interpolates a
strictly increasing, possibly nonuniform coordinate grid. The sample matrix
has one row per grid point and one column per measured or modeled signal.
Each channel is handled independently. This is a local C1 interpolant, not
a smoother, estimator, or extrapolation method. In particular, monotonicity
is local to each pair of samples; contradictory or noisy measurements are not
corrected. Extrapolation is deliberately rejected rather than inventing data.

For weighted offline scalar curve fitting, see the [natural cubic smoothing
spline](natural-smoothing-spline.md). It minimizes weighted squared residuals
plus an explicit curvature penalty and is not a shape-preserving interpolant
or an extrapolation method.

For adjacent widths $h_i=x_{i+1}-x_i$ and slopes
$d_i=(y_{i+1}-y_i)/h_i$, the interior knot derivative is zero across a sign
change or a flat interval. Else it is the weighted harmonic mean

$$
m_i=\frac{w_1+w_2}{w_1/d_{i-1}+w_2/d_i},\quad
w_1=2h_i+h_{i-1},\quad w_2=h_i+2h_{i-1}.
$$

The first and last derivatives use the one-sided three-point rule. Near severe
cancellation of same-sign secants, the recovery requires exact finite represented
physical endpoint widths. For equal widths the original three sample values are
combined as a signed binary sum. For unequal widths `h,k`, combine the original
signed triple products of `k(2h+k)(y1-y0)-h²(y2-y1)` (with reflected orientation
at the right endpoint), then divide by the positive exponent-separated denominator
`h*k*(h+k)`. This avoids a false zero or wrong sign from rounded secants. Rounded
physical widths do not qualify; the existing equal-width path and ordinary rule
are otherwise unchanged. This is not a generally correctly rounded derivative
or a recovery for unrepresentable physical widths. The derivative is clipped
when necessary to preserve monotonicity. With only two knots the segment is
linear. If an interval is not flat, its normalized endpoint slopes
$\alpha=m_i/d_i$, $\beta=m_{i+1}/d_i$ lie in $[0,3]$. A cubic with normalized
Bernstein coefficients $0,\alpha/3,1-\beta/3,1$ produces the Hermite
interpolant and remains within the endpoint range. Its derivative is
nonnegative on the normalized interval: the derivative is affine in $\alpha$
and $\beta$, and all four corner polynomials of that square are nonnegative.
Thus the physical derivative has the segment's direction even in mixed
increasing, decreasing and flat signals.

Binary-scaled differences and slopes retain a representable value when an
intermediate width, secant or normalized coordinate is outside the ordinary
floating-point range. Near a wide interval midpoint, a centered Hermite
polynomial and retained midpoint-sum rounding residual avoid losing a small
representable response or changing the derivative under coordinate translation. For an affine
segment with opposite-sign endpoint values, the evaluation instead forms
the original-coordinate barycentric numerator
$(x_{i+1}-q)y_i+(q-x_i)y_{i+1}$ as an exact signed product sum before dividing
by its scaled width. A bounded floating expansion is used in the ordinary
range; a wide binary accumulator covers extreme values. Both evaluate the
same arithmetic expression across the whole affine interval (switching
only at a small-value threshold could introduce nonmonotone adjacent
queries). This retains small affine values even away from the midpoint,
without a general exact-evaluation guarantee for nonlinear cubic segments.
A derivative whose value is outside binary64 range is
reported with `std::overflow_error`; the interpolated values remain available.
Rounding may map extremely small derivatives to zero. Values at sample
coordinates exactly reproduce the stored sample, and endpoint derivatives
come from the corresponding one-sided interval. Evaluation outside the grid
throws `std::out_of_range`; nonfinite input or query values are invalid.

```cpp
#include <control_library/interpolation.hpp>
#include <iostream>

int main() {
    using namespace control_library;
    Vector time(3);
    time << 0., 1., 3.;
    Matrix measurements(3, 2);
    measurements << 0., 3.,
                    1., 0.,
                    5., -6.;
    const PchipInterpolator signal(time, measurements);
    std::cout << signal.evaluate(.5).transpose() << '\n';
    std::cout << signal.derivative(.5).transpose() << '\n';
}
```

Both methods also accept a `Vector` of query coordinates, returning one row
per query and preserving the input order. Construction is linear in knots
and channels; scalar queries use binary search for the knot interval. Batch
queries with recent local intervals first try the last interval and its two
immediate neighbors in constant time, falling back to the same binary search
for arbitrary order. A nonlocal jump skips speculative interval reads until
consecutive located intervals become neighbors again. Adjacent
identical represented coordinates reuse the previous completed output row.
No sorting, extrapolation or change of interpolation formulas is involved;
this benefits locally ordered or repeated queries without changing results.

Primary references: F. N. Fritsch and J. Butland,
[A Method for Constructing Local Monotone Piecewise Cubic Interpolants](https://doi.org/10.1137/0905021),
SIAM Journal on Scientific and Statistical Computing 5 (1984), 300–304;
F. N. Fritsch and R. E. Carlson,
[Monotone Piecewise Cubic Interpolation](https://doi.org/10.1137/0717021),
SIAM Journal on Numerical Analysis 17 (1980), 238–246.

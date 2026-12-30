# Causal uniform local polynomial endpoint filter and derivative

`SampledPolynomialEndpointFilter` in `control_library/polynomial_endpoint_filter.hpp` implements a sampled **causal endpoint** local polynomial least-squares filter (Savitzky-Golay type), returning the fitted value and first time derivative at the newest sample. It is not the library's offline natural smoothing spline or TV denoiser, FIR model identification, or convex reference prefilter. Unlike a centered polynomial smoother, it needs no future samples; its signed endpoint weights need not be nonnegative and may amplify noise or overshoot the input range.

## Uniform window and orthogonal basis

Let the full window contain `N` uniformly spaced raw scalar samples `y_i`, oldest first, `i=0,...,N-1`, with finite positive sample period `T`. Fit a degree-one or degree-two polynomial by ordinary unconstrained least squares and evaluate it at the **newest** sample node. The linear degree needs at least two samples, the quadratic degree at least three. The method caps `N` at 1024 so all integer functional coefficients and common denominators are exactly representable as binary64.

Define centered coordinates

```
t_i = 2*i - (N-1)
u_i = 3*t_i^2 - (N^2-1).
```

On the discrete uniform window, the basis columns `1,t,u` are orthogonal. In particular

```
sum_i t_i = sum_i u_i = sum_i t_i*u_i = 0
sum_i t_i^2 = N*(N^2-1)/3
sum_i u_i^2 = 4*N*(N^2-1)*(N^2-4)/5.
```

The quadratic basis norm formula is nonzero for `N>=3`. Linear fit uses `P(t)=A+B*t`; quadratic fit uses `P(t)=A+B*t+C*(3*t^2-(N^2-1))`, where `A=sum(y)/N`, `B=sum(t*y)/sum(t^2)`, `C=sum(u*y)/sum(u^2)`. Because t changes by two per sample, the physical time derivative at `t=N-1` is `2*(B+6*C*(N-1))/T` (omit the C term for linear degree).

Collect these into two rational linear functionals with integer numerator weights `w_i`, `v_i` and integer denominators `D`, `E`. With linear degree,

```
w_i = (N+1)+3*t_i                 D = N*(N+1)
v_i = 6*t_i                       E = N*(N^2-1).
```

With quadratic degree,

```
w_i = 2*(N+2)*((N+1)+3*t_i)+5*u_i
D   = 2*N*(N+1)*(N+2)
v_i = 6*t_i*(N^2-4)+15*(N-1)*u_i
E   = N*(N^2-1)*(N^2-4).
```

Both cases give the fitted endpoint value `sum(w_i*y_i)/D` and physical first derivative `sum(v_i*y_i)/(E*T)`. At degree one with two samples these are the current sample and backward difference, respectively. At degree two and three samples they are the current sample and three-point backward interpolation derivative. In exact arithmetic both functionals reproduce any sampled polynomial of at most the selected degree, including the corresponding fitted derivative. This follows from full-rank least squares on distinct uniform sample nodes. It does not imply a real signal between samples is polynomial or that a reconstructed derivative is the true noisy physical derivative.

## Exact represented arithmetic and range semantics

Each scalar raw sample and sampling period denotes its original represented binary64 real value. The precomputed weights are exact integers: for `N<=1024`, `E<N^5<=2^50` for the quadratic degree, other denominators are smaller, and signed weights are also well below the exact 53-bit integer precision. The implementation uses bounded signed exact product accumulation of `w_i*y_i` and `v_i*y_i`, without prematurely rounding each normalized fractional weight or large/very small product. In particular, a constant series at the largest finite positive binary64 has exact zero derivative; large common offsets must not create spurious slope through rounded cancellation.

The quotient comparison is based on the exact sign of `numerator - D*candidate` for the value, or `numerator - E*T*candidate` for the physical slope. The derivative denominator's two finite represented factors are not first multiplied in binary64, even when their product is outside finite range or tiny. For an adjacent rounding-cell midpoint, add the two half-denominator products separately. A scaled estimate only seeds local rounding checks; every accepted local result is certified against exact nearest-even midpoint signs. After at most the configured 0..8 local checks, use an independent ordered finite binary64 lattice bracket if needed, at most 64 midpoint comparisons. Exact ties choose the nearest-even representable number; an exact zero result is canonical +0 and a negative nonzero ideal value that rounds to zero uses -0. When the exact quotient lies outside a finite binary64 endpoint, compare it with the exact overflow rounding midpoint at `+/- (M + 2^970)`, where `M` is the maximum finite positive binary64, using separate original products. Thus a real quotient slightly beyond `M` can correctly display finite `M`; an overflow midpoint tie correctly displays signed infinity. The rounded display, not a separately rounded numerator or denominator, is the requested result.

`finite_value` and `finite_derivative` indicate whether the returned displays are finite, and each rounding diagnostic records whether its exact quotient crossed outside a finite endpoint. A signed infinite display is not a finite usable estimate but does not indicate the exact real quotient or update arithmetic was indeterminate. If a valid finite sample produces an infinite display, successful `step()` still consumes the raw sample, preserving chronological history for subsequent samples. Unsupported arithmetic or unresolved quotient-bracket consistency is rejected before committing state. Normal evaluation can raise floating-point exception flags, including overflow of a rounded display. No finite arbitrary-range output is fabricated or silently saturated.

The two functionals use at most `N` signed products each; each coefficient is below `2^53`, so the numerator magnitude sum is below `2^1087` over the supported windows. A finite quotient comparison uses one three-factor product, or two half products for a midpoint (or two products for the overflow boundary), inside the shared triple-product exact accumulator range. Memory is O(N) for two precomputed weight arrays in a record vector plus N-1 raw prior samples; the per-evaluation exact scratch and quotient searches are bounded. This is a mathematical work/storage property, not a measured real-time guarantee.

## Explicit causal startup and example

The caller supplies N-1 finite prior samples from the same uniform grid, oldest first; no variable-size startup window or resampling occurs. A convenience initializer assumes those prior sample values are all a supplied constant; this is a modeling choice, not fabricated observations or a guarantee of correct startup slope. `preview(sample)` leaves raw state and index unchanged. `step(sample)` evaluates the complete trailing window and then appends that raw sample once. `reset(history)` or `reset_constant(value)` restores the explicit startup convention at index zero with unchanged degree and sample period. Invalid samples or invalid reset history leave the previously stored raw history unchanged. Copies have independent history.

```cpp
#include <control_library/polynomial_endpoint_filter.hpp>
using namespace control_library;
PolynomialEndpointFilterOptions o;
o.window_samples=3;
o.degree=EndpointPolynomialDegree::quadratic;
o.sample_period=1.;
// Illustrative samples of a quadratic at consecutive unit-spaced nodes.
SampledPolynomialEndpointFilter f({1.,4.},o);
const auto estimate=f.step(9.);
// estimate.value == 9, estimate.derivative == 6 at the newest node.
```

The user must establish valid uniform sampling, units, measurement quality, suitable window length and local polynomial assumptions for the intended process. This fit can suppress some noise in certain situations, but its signed coefficients need not prevent input-range overshoot, and endpoint derivative noise amplification can be substantial. A fitted derivative is not a guarantee of actual physical derivative, no phase-lag/noise performance theorem is provided for arbitrary signals, and the method does not compute confidence levels, identify a physical model, validate actuator/output limits, certify closed-loop stability or physical safety. It is not an actuator or reference limiter. The caller must separately validate any use in a control loop.

## Arithmetic and verification

Constructor, preview/step and resets require ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected gradual underflow and strict compiler arithmetic. Detected unsupported arithmetic throws before state changes; no rounding/flush mode is forced. Probe standard exception flags are restored on successful flag handling, while normal exact rounding may raise flags. The caller must not asynchronously alter its floating environment during an arithmetic operation. No universal detection claim for arbitrary implementation-specific floating environments or real-time scheduling is made.

Independent fixtures form exact rational least-squares normal equations in endpoint-centered monomial coordinates, not the C++ orthogonal basis stencil, and reconstruct full chronological windows rather than circular storage. Tests include linear/quadratic polynomial reproduction, maximum supported window, signed zero, subnormal derivatives, large offsets, exact overflow/finite maximum boundaries, committed chronology across out-of-range displays, both local/forced-lattice rounding branches, invalid-input rollback and reset/copy isolation, and standard arithmetic environment refusal.

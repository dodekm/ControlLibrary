# Bounded scheduled state feedback

`ScheduledStateFeedback` is an immutable one-dimensional, piecewise-linear
table of finite state-feedback matrices and optional affine offsets. It is
usable with either continuous or discrete local designs. It deliberately does
not synthesize a gain from an interpolated Riccati equation, extrapolate
outside the known schedule, or assert stability of interpolation.

## Definition and coordinates

Supply finite, strictly increasing knots rho_i, fixed-size gains K_i (m-by-n)
and optionally bias_i (m-by-1). The sign convention is

    u = bias(rho) - K(rho) * x.

All table entries must be expressed in the same physical state and input
coordinates and use the same sign convention. If locally designed gains use
different normalized or transformed coordinates, map them back first.
Biases can be omitted (zero). A bias is just a scheduled affine offset;
it is not a synthesized steady-state reference map, equilibrium certificate,
or automatic tracking controller. For local operating-point models with
u=u0-K*(x-x0), the designer can precompute bias_i=u0_i+K_i*x0_i after
checking physical feasibility. Interpolating these biases does not by itself
make the blended operating point an equilibrium.

To make a table of LQR designs, check `care(...).complete()` or
`dlqr(...).complete()` at each operating point, then supply those
gains in common coordinates. Pole-placement or other user-calculated
gains can also be supplied. The constructor does not infer a dynamical
plant or silently replace a failed gain.

For rho in [a,b] between adjacent distinct knots, the mathematical rule is

    K(rho) = ((b-rho)*K_a + (rho-a)*K_b)/(b-a)
    bias(rho) = ((b-rho)*bias_a + (rho-a)*bias_b)/(b-a).

This is coefficientwise linear, continuous through the knots, and generally
not differentiable at them. An exact knot returns the exact supplied
represented coefficients; an equal pair of coefficients returns the left
represented entry, including signed zero. Each interpolated coefficient
is bounded by its two endpoint values.

The default `ScheduleBoundary::reject` refuses outside the closed knot
interval; `ScheduleBoundary::clamp` uses the nearest endpoint and marks the
returned point as clamped. It is not extrapolation. NaN and infinity are
always invalid, even with clamp. At least one knot is required: a single
knot is valid at exactly that parameter, or for all finite parameters
under explicit clamp. No scheduling-rate limitation, actuator limiting or
stateful hysteresis is implied.

## Example: laboratory thermal deviation

Three dimensionless local gains are associated with a measured operating
parameter. This simple scalar example illustrates the API, not an experimentally
validated plant:

```cpp
#include <control_library/scheduled_state_feedback.hpp>
using namespace control_library;

Vector rho(3); rho << -2., -.5, 3.;
std::vector<Matrix> K = {
    Matrix::Constant(1,1,1.), Matrix::Constant(1,1,-2.), Matrix::Constant(1,1,5.)
};
std::vector<Vector> b = {
    Vector::Constant(1,0.), Vector::Constant(1,4.), Vector::Constant(1,-3.)
};
const ScheduledStateFeedback table(rho,K,b);
const auto value = table.evaluate(1.); // K=1, bias=1
const Vector u = table.control(1.,Vector::Constant(1,3.)); // u=-2
```

`evaluate` returns the gain, offset, parameter actually used, lower/upper
knot indexes and whether explicit endpoint clamp occurred. Indices coincide
on exact knots and clamped endpoints. `control` returns the same
represented affine law applied to a finite n-vector state.

## Stability is not the convex hull of stable gains

Bounded coefficient interpolation must not be interpreted as a stability
certificate, even at a fixed intermediate parameter. For the fixed
continuous plant A=0, B=I, choose K_i=-F_i with

    F0 = [-1, 4; 0,-1]
    F1 = [-1, 0; 4,-1].

Each endpoint closed loop has both poles at -1. Yet halfway,

    Fmid = [-1,2;2,-1]

has poles +1 and -3, so it is unstable. The analogous discrete endpoints

    F0 = [.5,2;0,.5]
    F1 = [.5,0;2,.5]

both have eigenvalues 0.5, but the midpoint has eigenvalues 1.5 and -0.5.
These are exact regression controls demonstrating why the table never
promotes local stabilizing gains into a global stability statement.

### Frozen Schur stability does not certify varying schedules

Even if every interpolated frozen closed loop is stable, arbitrary schedule
variation need not be stable. Consider the discrete plant A=0, B=I with
u=-K*x, zero bias, and endpoint gains K_i=-M_i, where

    M0 = [1/2, 3/2; 0, 1/2]
    M1 = [1/2, 0; -3/2, 1/2].

For the interpolation fraction t in [0,1], the closed-loop matrix is

    M(t) = (1-t) M0 + t M1
         = [1/2, (3/2)(1-t); -(3/2)t, 1/2].

Its eigenvalues are 1/2 +/- (3/2)*i*sqrt(t*(1-t)). Thus its squared
spectral radius is 1/4 + (9/4)*t*(1-t) <= 13/16 < 1, and every frozen
interpolant is Schur stable with a uniform spectral-radius upper bound
sqrt(13)/4.

Nevertheless, alternating the two endpoint coordinates produces the
two-step state transition

    M1 M0 = [1/4, 3/4; -3/4, -2].

Its characteristic polynomial is lambda^2 + (7/4)*lambda + 1/16.
The eigenvalues are (-7 +/- 3*sqrt(5))/8; the spectral radius
(7 + 3*sqrt(5))/8 > 1. Along the dominant eigenvector, the state norm
grows every two steps. This is an analytical counterexample to inferring
time-varying stability from even a uniform frozen spectral-radius bound.

For a real scheduled dynamical system, evaluate the actual A(rho)-B(rho)K(rho)
through the relevant parameter range and account for parameter uncertainty.
Even frozen-parameter stability everywhere is not generally enough under
arbitrary time-varying schedules. Where appropriate, separately establish a
common Lyapunov certificate or a parameter-dependent Lyapunov argument with
the necessary rate assumptions. The schedule carries no such certificate and
makes no promise about stability, robust margins, admissible scheduling
rates, disturbance rejection, saturation, or tracking.

## Numerical evaluation

Knot validation and normalized interval widths are performed once.
Binary search locates adjacent knots in O(log(number of knots)). Interpolation
normally uses a same-sign coefficient and the smaller endpoint distance
divided by the stored positive width, anchored at that nearer coordinate.
FMA avoids separately rounding a product and the final addition. This path
avoids opposite-sign cancellation and subnormal results. The smaller
distance is formed independently (not by subtracting an already rounded
weight from one).

When an interval is wider than binary64, a strict interior weight underflows,
coefficients have opposing signs, or the ordinary result is in the tiny range,
the method accumulates the original four signed represented products in
the barycentric numerator before forming a scaled quotient. This reuses the
existing internal signed exact-product accumulator. No rounded t in [0,1]
is required for this exceptional calculation. For instance, knots
[-DBL_MAX, DBL_MAX] and equal-to-coordinate endpoint gains should give
a nonzero tiny interior gain when rho is tiny; ordinary t may round to 1/2
and incorrectly erase it. A similarly tiny nonzero contribution can survive
despite a dimensionless ratio that underflows to zero.

The accumulator exactly sums the represented numerator products, then returns
a normalized rounded mantissa/exponent; the positive denominator is stored
the same way. Their final quotient is approximate (not an exact general
binary64 division of the full integers or an interval error certificate).
The true coefficient lies between finite endpoints, so final rounding beyond
that interval is bounded at the endpoint. Exceptional arithmetic cannot
justify extrapolation or invent a gain outside the supplied coefficient hull.
Nearest/gradual IEC 559 binary64 arithmetic is required. The implementation
checks known unsafe fast-math flags, standard mode and actual positive/negative 3/4-ULP and half-ULP rounding probes, plus subnormal input, exact subnormal output and an inexact subnormal nearest-even tie; standard exception flags from probes are restored. This
does not control unmasked traps or arbitrary compiler transformations;
ordinary subsequent calculations can set standard floating-point flags.

`control` reuses the same coefficient interpolation logic without a temporary
m-by-n interpolated matrix. Each output row sums the exact represented
products -K_j*x_j and optional bias with one final nearest rounding, avoiding
intermediate product overflow and signed cancellation. It throws
`std::overflow_error` if that rounded result is nonfinite. It does not claim
exact application of the mathematically unrounded interpolating rational
coefficients or an all-range forward-error bound, and the sign of a cancellation
to exact zero is not a control contract.

The constructor takes O(knots * m*n) validation/storage work. Each query is
O(log(knots)+m*n), with fixed-range exact arithmetic on the exceptional
coefficient path and control row sums. The table stores the supplied matrices,
vectors and one scaled width per interval. No mutable interval cache,
temporal memory or external data source is used, so immutable concurrent
queries do not interfere. Actual throughput/latency depends on dimensions,
data and floating environment; no throughput or latency claim is made here.

## Validation

The registered `scheduled_state_feedback` CTest suite covers 80 seeded
exact rational nonuniform rectangular schedules, exact knot/clamp behavior,
invalid inputs, optional bias, zero/constant table, wide and tiny-scale
interpolation, represented control cancellation and nonfinite command
rejection, and both unstable midpoint examples. A public-interface
consumer also exercises the affine law and boundary policy. The stronger
alternating-endpoint example above is an analytical counterexample, not
an additional C++ test.

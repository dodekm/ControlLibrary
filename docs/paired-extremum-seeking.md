# Bounded paired experimental finite-difference extremum seeking

`PairedExtremumSeeker` in `control_library/paired_extremum_seeking.hpp` is a sampled, derivative-free **paired experimental** scalar minimization method. It requests two parameter perturbations, accepts caller-measured costs at those points, and updates a bounded parameter center using their secant. It is not a continuous sinusoidal dither/filter ESC architecture, a model-based adaptive controller, or the library's offline bounded scalar objective callback solver. This object starts no experiments and makes no plant/measurement calls.

## Exact represented experimental coordinates

Let the supplied finite inclusive parameter domain be `[L,U]`, the current represented center `c`, positive probe radius `r`, and nonnegative maximum center move `d`. The exact real probe neighborhood is

```
[max(L,c-r), min(U,c+r)].
```

The method chooses the least and greatest **represented finite binary64** parameters in that interval, `x_lo` and `x_hi`, rather than rounding both affine endpoints to nearest without checking the radius. The lower endpoint is rounded inward (ceiling) and the upper endpoint inward (floor); exact comparisons use original represented operands. A probe may equal the center, particularly at a domain boundary or limited floating-point resolution. When there are no two numerically distinct points, `available` is false and no update is possible. This is floating-point/domain resolution exhaustion, not a local optimum or zero gradient certificate. No probing outside the supplied domain or radius is silently introduced to force progress.

`probes()` is const and returns an explicit pair of coordinates, center, local reset generation and current iteration count. The caller must obtain two finite scalar cost measurements at those *actual requested* coordinates and pass them back with the pair to `advance`. The method rejects mismatching generation, index, coordinates or availability flag (current pairs are compared by their exact represented coordinate bits). Diagnostic search counts are recomputed by the implementation rather than trusted from the provided pair. Reset accepts a new finite center in the same domain, increments the local generation and sets the iteration count to zero. This rejects an old pair from a previous reset generation of the same instance even if the current coordinates happen to repeat. Matching numeric coordinates and generation cannot establish measurement authenticity or globally distinguish pairs from identical copies or separate instances. The caller remains responsible for obtaining the correct costs under comparable experimental conditions.

## Secant update with a separate exact move budget

For distinct probes and externally supplied finite costs `J_lo`, `J_hi`, the exact real ideal update uses

```
g_secant = (J_hi-J_lo)/(x_hi-x_lo)
c_star   = c - gain*g_secant.
```

The gain is a supplied finite nonnegative adaptation factor. The method minimizes costs; the secant gradient sign is returned exactly (negative, zero or positive). The ideal real secant or center proposal is not separately rounded or required to fit in binary64. Instead, to compare `c_star` against a finite represented candidate `v`, use the exact sign of

```
(c-v)*(x_hi-x_lo) - gain*(J_hi-J_lo).
```

Since `x_hi-x_lo>0` in exact real arithmetic, this sign is precisely the sign of `c_star-v`. Expanding into original products avoids standalone subtraction or product overflow/underflow and cancellation of tiny tails. At a rounding midpoint, it uses both adjacent endpoints with a factor of one half, without forming a rounded midpoint first.

The separate accepted center neighborhood is the finite binary64 lattice inside `[max(L,c-d),min(U,c+d)]`. As for the probe coordinates, its lower/upper endpoints are rounded inward to the least and greatest permitted represented centers. Project the exact ideal proposal onto the closed interval defined by **those represented endpoints**, then round an in-range result to nearest-even binary64. `projection` describes the ideal real proposal relative to this represented-endpoint interval, even if its rounded diagnostic would already equal an endpoint, or if the ideal proposal lies within the real move interval but outside its inward represented endpoint. This guarantees the resulting represented parameter and its exact move from the previous represented center obey the supplied numeric constraints. It does not ensure the user's physical process obeys analogous constraints.

A zero move budget is allowed. A no-motion result can also be caused by projection, small gain, equal measured costs or binary64 resolution. An exact zero proposed center is canonical `+0`; a negative nonzero interior ideal proposal rounded to zero uses `-0`. Inward neighborhood and projected zero endpoints are canonical `+0`. The initial/reset center retains its supplied signed-zero bit, but `center_changed` compares numerical values (signed zeros are equal).

The arithmetic uses the library's shared exact signed product-sum accumulator; the original radius signs and rational proposal signs are evaluated without rounded standalone differences. The monotone finite numeric binary64 lattice maps negative and positive magnitudes to unsigned ordered keys with one zero. Each lower/upper probe or move endpoint search needs at most 64 midpoint comparisons, as does the enclosure of an in-range center proposal; exact adjacent endpoints and nearest-even cell decision are checked. No iterative solver with an unbounded convergence loop is used. Retained state and exact accumulator scratch are fixed-size independent of previous iteration count. Failure in validation, exact bracket arithmetic, or iteration/generation counter capacity leaves the previous center and counters unchanged. These are mathematical arithmetic/work bounds, not measured execution times.

## Illustrative static cost and explicit failure modes

For the noiseless static quadratic `J(x)=(x-a)^2`, two symmetric probes at `c-r`, `c+r` give the exact real secant `2(c-a)`. If neither the probe geometry nor the center projection changes and arithmetic is exact, the next-center error is `(1-2*gain)*(c-a)`. With gain `1/4` the ideal static quadratic error halves per pair; with gain `1` it instead oscillates. This example does not apply to arbitrary cost functions or represented rounded operations.

Asymmetry is important. For example `J(x)=(x-1/4)^2` on domain `[0,2]`, center `0`, radius `1`, the requested probes are `0` and `1`. Their secant is positive, so minimization requests a negative step and projection keeps the center at zero, even though the minimizer is `1/4`. Thus a nonmoving center is not proof of optimality. Measurement noise, time-varying costs, experiments without adequate settling, a nonrepeatable response or a wrong parameter-cost association can likewise reverse the apparent direction. The supplied radius and move bounds only constrain requested numeric scalar parameters; they cannot establish actual experimental or closed-loop safety.

```cpp
#include <control_library/paired_extremum_seeking.hpp>
using namespace control_library;
PairedExtremumSeeker seek(0.,{-4.,4.,.5,.25,2.});
const auto p=seek.probes();
if(p.available) {
    // Illustrative synthetic costs, J(x)=(x-1)^2, at the exact requested probes.
    const double j_lo=2.25;  // lower probe x=-.5
    const double j_hi=.25;  // upper probe x=+.5
    const auto step=seek.advance(p,j_lo,j_hi);
    // step.next_center = 0.5 for this first static quadratic pair.
    (void)step;
}
```

The user must select domain/radius/gain/move limits and validate actual measurement chronology, repeatability, settling, noise handling and process constraints separately. The method does not choose adaptive dither frequencies, estimate uncertainty, tune gain, or certify convergence to a local/global optimum, stationarity, actual disturbance/signal rejection, robust stability, real-time scheduling or physical safety. It never initiates an experiment or issues an actuator command.

## Arithmetic and verification

Constructor, probe preparation, update and reset require ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected gradual underflow and strict compiler arithmetic. Detected unsupported arithmetic throws before state changes; no rounding/flush mode is forced. Probe standard exception flags are restored on successful flag handling, while normal exact computations may raise flags. Read-only center, counters and options require no floating arithmetic. No universal detection claim for arbitrary implementation-specific floating environments is made; the caller must not asynchronously change the environment during operations.

Focused tests use independent exact rational quotient reference values and directed neighboring binary64 enclosures, not the C++ cross-product sign calculation or integer lattice search. They include collapsed/one-sided probes, subnormal and huge probe denominators, exact midpoint ties (including signed zero), exact rounded-projection aliases, maximum move/window granularity, stale/mismatched coordinate/generation rejection, invalid-cost and invalid-reset rollback, copy independence, and standard arithmetic environment refusals. Independent static quadratic cases include both contraction and failure modes; they are illustrative model-conditioned checks, not physical tests.

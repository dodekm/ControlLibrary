# Nonlinear least-squares parameter profiles

Local sensitivity, Fisher information and covariance describe the fit near one
parameter vector. They can miss curved trade-offs, flat directions, asymmetric
uncertainty and different local basins. A sampled least-squares profile is a
complementary diagnostic: fix one physical parameter and reoptimize the others.

For residual model \(r(\theta)\) and fixed coordinate \(k\), consider

\[
 S_k(t)=\inf_{\theta:\,\theta_k=t}\|r(\theta)\|_2^2.
\]

`profile_nonlinear_least_squares` locally searches a supplied strictly
increasing finite grid for `t`, using the actual original-coordinate residual
and analytic Jacobian (the fixed column is removed from the local LM step).
Every evaluated parameter vector satisfies its fixed-coordinate equality
exactly. Unlike differentiating the objective with one parameter perturbed
and every other parameter held constant, the nuisance coordinates are fitted
again at each grid point. A one-coordinate problem has no nuisance variables;
it evaluates residuals directly without any Jacobian or iterative solver.

**The API returns sampled local search candidates, not proven global infima.**
An exact nuisance-gradient certificate is a first-order criterion; a stationary
point can still be a maximum or a saddle. A finite candidate is an upper bound
on the mathematical profile cost (subject to residual-model numerical accuracy),
not a lower bound or global optimality certificate. No automatic nonlinear
confidence interval or identifiability declaration is generated.

## Reference, grid and nuisance continuation

The supplied reference vector is evaluated **as given**, not silently refitted.
`sum_squares` is the candidate's actual residual sum of squares; the signed
`delta_sum_squares` is

\[
 \Delta S(t)=\sum_i\bigl(r_i(\hat\theta(t))^2-r_i(\theta_{\rm ref})^2\bigr).
\]

Negative differences are valid. They reveal a lower evaluated loss than the
supplied reference, which need not be a minimizer. Do not clamp negative values
to zero. With correctly specified, fixed known Gaussian covariance, residuals
consistently whitened by its fixed factor give
\(-2(\ell(\hat\theta(t))-\ell(\theta_{\rm ref}))=\Delta S(t)\)
using the same reference. A threshold-based confidence
region additionally needs a justified reference optimum, likelihood regularity,
appropriate degrees of freedom/coverage and global profiling, none of which
this finite local diagnostic establishes. Unknown, estimated or parameter-dependent
noise covariance or robust loss generally needs different likelihood treatment.

The grid must be finite, nonempty and strictly increasing. Its returned points
remain sorted exactly as supplied. The reference-coordinate grid value, if
present, is evaluated first. Then the method alternates lower and upper points
outward, each side independently. `warm_start` uses the last available stationary
candidate on that side. A failed warm search triggers a fresh attempt from the
original reference nuisance coordinates. `always_try_reference` additionally
tries that cold start even after successful warm continuation. A matrix of
`additional_starts` supplies full starting vectors by column; their fixed-coordinate
row is replaced by the grid value. Identical represented starts are deduplicated.
All additional distinct starts are attempted until a callback budget interrupts.
Single-start continuation may follow a local branch even where a different branch
has lower loss; use additional starts across plausible basins when warranted.

Each profiled slice uses the existing analytic-Jacobian Levenberg–Marquardt
solver without modifying it. A deterministic evaluation cache reuses the supplied
reference residual and the current/last residual/Jacobian rather than charging
fictitious model calls. Cache identities preserve represented arguments, including
signed zero. Actual finite trials are compared by signed squared-residual
difference, including trials that did not produce a stationary solution.
The selected candidate is the one with lowest directly evaluated actual residual
sum of squares; on exact ties a certified stationary candidate is preferred.
A lower **unresolved** candidate must not be hidden behind a worse stationary
one. Every result carries this distinction, including valid residuals with
invalid/unavailable derivative evidence.

## Range, stationarity and status

The signed square difference is accumulated from represented residuals before
rounding either RSS total. Identical squared terms cancel exactly. This means
a large fixed residual cannot erase a much smaller genuine profile difference;
even when both RSS totals overflow binary64, the signed difference may be
finite. Each `ProfileScaledSum` gives a correctly rounded `value` and a signed
normalized binary `fraction` and `exponent`. The fraction is zero exactly for
a zero sum; through the normalized representation, the sign and magnitude remain
available when `value` overflows or underflows. For example, a fixed residual
\(2^{800}\) makes the RSS total unrepresentable, but changing a second residual
from 1 to 2 still changes RSS by exactly 3. This recovers differences between
**represented** residuals, not information already lost inside the user's
residual callback.

The exact signed binary dot products of each original nuisance Jacobian column
with the actual residual certify

\[
 \left|\sum_i J_{ij}(\hat\theta)r_i(\hat\theta)\right|
 \leq \texttt{nuisance.gradient_tolerance},\quad j\ne k.
\]

This is the gradient of half RSS in original physical nuisance coordinates.
The rounded `nuisance_gradient_norm` accompanies the exact threshold comparison.
A fixed-coordinate derivative is not part of this test. The complete full
Jacobian callback must still be finite and have the correct shape. Rank-deficient
nuisance directions are allowed (unlike differentiating a changing-rank variable
projection); a zero nuisance gradient does not imply uniqueness. No implicit
gradient tolerance floor or profile cost threshold is applied. A model callback
whose residual values round differently at nearly equal costs can limit local
progress; such points remain unresolved if the gradient check fails.

- `has_evaluation`: the selected full parameter vector has a directly evaluated
  finite residual. Its RSS and signed delta are usable as a candidate, even if
  `stationary` is false.
- `stationary`: original nuisance-gradient criterion met, or no nuisance
  coordinates. It does not imply a minimum.
- `search_complete`: every prescribed start was attempted to a local termination
  (including possible invalid or nonconvergent starts); no callback budget blocked
  another required evaluation. `starts_stationary`, `starts_invalid` and
  `starts_unresolved` retain the different attempt outcomes.
- `complete()`: the point completed its start search and selected a stationary
  candidate. The aggregate result completes only if all grid points do.
- `budget_exhausted`: an actual callback cap prevented another evaluation, or
  the global cap prevented visiting this point. Finite previously evaluated
  candidates and stationarity diagnostics are retained. Empty/unvisited points
  do not have a usable RSS. An invalid reference residual prevents profiling.

`maximum_callback_evaluations` bounds total actual residual plus Jacobian
callbacks, including the reference residual. `maximum_point_callback_evaluations`
bounds actual residual plus Jacobian callbacks across all starts at a single
profile point, not just accepted iterations. Invalid domain evaluations
(`std::domain_error`, `NonfiniteEvaluation`, nonfinite outputs) and rejected
trials consume actual calls. A per-point exhaustion does not prevent other
points from being attempted within the global cap. Malformed dimensions and
unexpected callback exceptions are not hidden. If some points remain incomplete,
the profile result is incomplete even where other slices meet the criterion.

## Example: structurally confounded linear product

For observation residuals \(r=(ab-2,\,0.3(ab-2),\,1)\), the unfixed
parameter `b` can fit any nonzero fixed `a` exactly, yielding constant RSS 1.
At `a=0`, the product cannot match 2 and the RSS is 5.36 independent of `b`.
The profile reveals this trade-off, while the value of the nuisance variable
at the singular slice is not identifiable. In the example below, the reference
already fits the product, so the exact RSS difference is zero for every nonzero
`a` and 4.36 at zero.

```cpp
#include <control_library/profile_least_squares.hpp>
using namespace control_library;

LeastSquaresProblem problem;
problem.residual = [](const Vector& x) {
    const double r = x(0)*x(1)-2.;
    Vector y(3); y << r, .3*r, 1.; return y;
};
problem.jacobian = [](const Vector& x) {
    Matrix J(3,2);
    J << x(1), x(0), .3*x(1), .3*x(0), 0., 0.;
    return J;
};
Vector reference(2), grid(6);
reference << 1., 2.;
grid << -2., -1., 0., .5, 1., 2.;
LeastSquaresProfileOptions options;
options.maximum_callback_evaluations = 2000;
const auto profile = profile_nonlinear_least_squares(problem, reference, 0,
                                                      grid, {}, options);
for (const auto& point : profile.points) {
    if (point.complete()) {
        // Plot point.fixed_value versus point.delta_sum_squares.value.
        // Inspect the nuisance parameters and search diagnostics separately.
    }
}
```

## Verification

The tests exercise asymmetric analytically curved profiles with a cube-root
nuisance solution, both coordinate orderings, structurally flat and rank-loss
slices, two local basins and multistart selection, and a lower unresolved
candidate versus a higher stationary candidate. They also check signed RSS
changes with overflowing totals and sub-binary64 differences, a high fixed
residual in a genuine nuisance optimization, finite/invalid slices, actual
callback budgets, and malformed inputs. The 384 independently solved
conditional QR profiles on 96 coupled linear fixtures agree to `1.04e-8`
(maximum parameter error) and `8.89e-15` (maximum signed RSS difference error)
in a GCC 14.2/Eigen 3.4.1 optimized run. Independently reconstructed nuisance
gradient norms agree to `2.90e-19`; 369 satisfy the unchanged `1e-9` gradient
tolerance and 15 remain explicitly unresolved at that strict tolerance because
rounding-limited nonzero fitted residuals stop progress. In the curved example,
31 points in both coordinate orders completed with maximum nuisance errors
`1.82e-12` (warm) and `8.21e-12` (cold), with 486 versus 594 actual total
callbacks across the two orders.

The optional `benchmark_profile_least_squares` compares warm outward continuation
and separate cold starts on a deterministic 121-point grid with 12 nonlinear
nuisance parameters and 50 residuals. Both paths use the same physical nuisance
gradient tolerance and independently known cube-root nuisance solutions and
RSS/Delta RSS formulas; both must complete and match that reference. The
benchmark reports actual residual/Jacobian calls and elapsed medians. A smooth
single-basin continuation workload is deliberately chosen; warm starts are not
a universal speedup or a guarantee of finding a better basin. For difficult
nonlinear models the cost of multistart must be weighed against solution adequacy.

In three final local optimized benchmark runs, warm starts used 481 residual
and 481 Jacobian calls; cold starts each used 622 (22.7% fewer actual calls
with warm continuation). Both paths' maximum RSS and signed delta errors
were `5.56e-17`, and their rounded reported deltas agreed exactly at every
point. Maximum nuisance-solution errors were `1.89e-15` (warm) and
`5.92e-11` (cold). Per-run elapsed medians were 12.080/11.049/8.634 ms warm
and 22.258/13.968/10.159 ms cold, so the median of run medians was about
1.26 times lower with warm starts on this fixture. Timing varied with concurrent
load; the callback counts and numerical checks were identical across runs.

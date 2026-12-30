# Spectral projected-gradient box minimization

`solve_spectral_projected_gradient` minimizes a smooth differentiable scalar objective over a box, with one lower and upper limit per coordinate. It reuses the `ObjectiveEvaluation` value-and-gradient callback used by the general nonlinear-program solver. Unlike a dense constrained quasi-Newton method, it uses vector operations, O(n) coordinate storage (plus the chosen scalar objective-history window), and no constraint Jacobian or dense Hessian. It complements `solve_lbfgs` when the only constraints are variable bounds.

```cpp
#include <control_library/spectral_projected_gradient.hpp>
using namespace control_library;

Vector initial = Vector::Zero(2), lower(2), upper(2);
lower << 0.0, -1.0; upper << 1.0, 3.0;
auto fit = solve_spectral_projected_gradient([](const Vector& x) {
    Vector target(2); target << 2.0, 1.0;
    const Vector d = x-target;
    return ObjectiveEvaluation{0.5*d.squaredNorm(), d};
}, initial, lower, upper);
if (fit.complete()) {
    // fit.solution is near (1,1); the first upper bound is active.
}
```

Individual infinite bounds are permitted, empty lower/upper vectors mean no bound on that side, and equal finite bounds fix a variable. The initial point is projected before the first callback. Every trial is on a feasible segment between the current accepted point and a projected target. For a finite positive spectral step alpha and optional positive diagonal scaling D, the target is

\[
q=P_{[\ell,u]}(x-\alpha D\nabla f(x)).
\]

The line search tries the segment toward q and backtracks until its actual represented displacement s satisfies `g^T s < 0` and

\[
f(x+s)\leq f_{ref}+c_1 g^Ts.
\]

The default reference is the current objective (monotone). `nonmonotone_window` greater than one uses the maximum among that many recent accepted values, permitting controlled nonmonotone progress. The one-value reference needs no history queue, and nonmonotone history is allocated only when a line search is needed. Small windows retain chronological scans; larger windows maintain a chronological maximum queue with amortized constant-time updates and preserve the earliest equal maximum (including tied signed zero). Each retained large-window entry has its value and accepted-iterate index, so worst-case storage is still linear in the window but uses a larger entry. This changes neither the callback count nor the sufficient-decrease reference. The projection scale can grow when a step rounds entirely away, or shrink if a genuinely unbounded target cannot be represented. In round-to-nearest mode, if the whole projected target remains unchanged at the last available projection attempt (or maximum scale), a nonunit diagonal and normal rounded product can still conceal a representable move at a half-ULP boundary. The terminal target then replays the original three-factor displacement and clamps it, without introducing another projection attempt or callback. Integer exponent bounds first exclude displacements strictly smaller than half the minimum adjacent spacing; in the resolved normal-product range an exact FMA residual also excludes exact products and smaller original displacements. These sufficient no-motion checks do not relax any tolerance or certify convergence. Already-moving targets, true zero-motion ties, prior growth attempts, identity scaling, and other rounding modes retain their existing path. Exceptional projection products and ambiguous sufficient-decrease tests use signed binary sums: an intermediate overflow or underflow, including an overflowing raw displacement between finite endpoints, does not by itself establish failure or sufficient decrease.

For successive accepted points, the algorithm alternates safeguarded Barzilai–Borwein spectral steps with normalized secant differences. With `sbar=D^(-1/2)s` and `ybar=D^(1/2)y`, the two step estimates are `sbar^T sbar/(sbar^T ybar)` and `sbar^T ybar/(ybar^T ybar)`. Unsuitable curvature updates are skipped, and all step estimates are bounded by `minimum_step` and `maximum_step`. `use_spectral_step=false` starts from the fixed initial step on every iteration, retaining the identical line search and stopping criterion. A user-supplied positive diagonal inverse-curvature scale is useful for targets with different parameter units or anisotropy.

The result includes nonnegative lower multipliers `lambda_l` and upper multipliers `lambda_u`. Multipliers are only nonzero at their exact represented bound, and success requires the original-coordinate stationarity infinity norm

\[
\|\nabla f(x)-\lambda_l+\lambda_u\|_\infty \leq \text{stationarity_tolerance}.
\]

The box is feasible by construction; fixed-variable multipliers may cancel either sign of gradient. A rounded zero unit-step projection is **not** a success test: a large coordinate can remain unchanged by a representable gradient step even when its gradient violates stationarity. Success is a local first-order certificate, not a global or second-order minimum guarantee for nonconvex objectives.

- `maximum_iterations` bounds accepted projected updates; zero checks the projected initial point only. `maximum_evaluations` counts every combined callback call, including rejected nonfinite or domain-error calls. `maximum_line_search_trials` bounds target/segment attempts per update, including unrepresentable or otherwise unavailable proposals.
- `max_iterations` means that the outer or callback budget is exhausted. `tolerance_not_met` indicates a failed sufficient-decrease search or lack of representable motion at the requested step scales. `numerical_failure` indicates an invalid initial evaluation or a search with invalid proposals and no valid finite callback trial. An already accepted point and its actual derivatives are retained.
- A callback's `std::domain_error`, a returned nonfinite value/gradient, or the typed `NonfiniteEvaluation` emitted by the library's differentiation helpers rejects the trial. For example, an objective built using `evaluate_jacobian` may report a nonfinite derivative at an open-domain boundary; the line search can continue with a valid interior trial. Other callback exceptions propagate, including plain `std::invalid_argument` for malformed arguments or gradient dimensions.

A large constant objective offset may quantize away the true decrease even though the gradient remains nonzero. The solver cannot recover lost callback information: it refuses to claim successful decrease from that rounded equality, unless a configured nonmonotone reference independently permits sufficient decrease.

## Numerical verification and evaluation-count comparison

The dedicated test includes independently constructed strictly convex quadratic KKT problems with free, lower-active, upper-active and fixed variables, a smooth nonlinear example, exceptional floating-point products, and a paired 64-dimensional diagonal quadratic with condition number 100. In the paired fixture, the objective is expressed relative to its analytical constrained minimum (equivalent constant-shifted objective) to avoid a positive rounded offset hiding small decreases. Both methods start at the same point with initial step 0.01, use the same monotone Armijo tests, physical bounds and original-coordinate KKT tolerance 1e-8, and converge to the same analytically known constrained optimum. A GCC 14.2 / Eigen 3.4.1 run used 122 accepted updates and 162 objective-gradient evaluations with spectral updates, versus 1680 updates and 1681 evaluations with the fixed initial step (10.38 times fewer callback evaluations). These are evaluation counts on one reproducible fixture, **not elapsed-time or general speedup claims**.

# Weighted L1 proximal-gradient minimization

`solve_l1_proximal_gradient` minimizes a smooth differentiable scalar objective with a separable weighted L1 penalty,

\[
\min_x F(x)=f(x)+h(x),\qquad h(x)=\sum_i\lambda_i|x_i|,\quad \lambda_i\ge0.
\]

This supports sparse parameter estimation, LASSO-style model fitting and other smooth-plus-L1 objectives. The callback supplies **only** the smooth objective value and gradient through `ObjectiveEvaluation`. Individual zero weights leave coordinates unpenalized; a scalar overload applies the same penalty to all coordinates.

```cpp
#include <control_library/l1_proximal_gradient.hpp>
using namespace control_library;

Vector initial = Vector::Zero(2), target(2), weights(2);
target << 2.0, -0.3;
weights << 0.5, 0.5;
const auto fit = solve_l1_proximal_gradient([&](const Vector& x) {
    const Vector d=x-target;
    return ObjectiveEvaluation{0.5*d.squaredNorm(), d};
}, initial, weights);
if (fit.complete()) {
    // Closed-form reference: fit.solution=(1.5,0).
}
```

A proximal target uses componentwise soft thresholding

\[
q_i=\mathcal S_{\alpha D_i\lambda_i}(x_i-\alpha D_i\nabla_if(x)),
\quad\mathcal S_t(z)=\operatorname{sign}(z)\max(|z|-t,0).
\]

The diagonal inverse-curvature scale D is optional (identity by default). For numerical range robustness, the soft-threshold branches are expressed as `x_i-alpha*D_i*(g_i+lambda_i)` when positive, or `x_i-alpha*D_i*(g_i-lambda_i)` when negative. Exceptional range and near-cancellation cases use a signed binary accumulator so forming an overflowing/underflowing intermediate step scale or rounded threshold does not by itself discard a valid represented move.

Backtracking recomputes the proximal target at smaller step scales, accepting only monotone composite sufficient decrease. For the actual represented displacement `s=q-x`, let

\[
\Delta=\nabla f(x)^Ts+h(q)-h(x).
\]

An accepted step requires `Delta < 0` and `F(q)-F(x) <= armijo_coefficient*Delta`. Penalty and smooth objective changes are compared directly; ambiguous range/cancellation cases use exact signed sums of represented terms rather than separately rounding huge composite totals. A rounded-away proximal target first tries a larger projection scale when another proposal is available, and does not imply convergence. In nearest rounding, an otherwise terminal no-motion proposal in an untouched search replays the original signed branches before declaring a stall, since rounding the scale or derivative separately can hide a representable displacement even away from the zero threshold. The replay uses the same proposal and only evaluates a callback if it recovers finite movement. A conservative integer exponent comparison can prove that all exact displacements are strictly below the smallest half adjacent spacing, in which case replay is unnecessary. The unpenalized unit-step or unit-diagonal path already has an exact represented scale and derivative or its existing exact range fallback. Moving proposals, ordinary growth, genuine stalls, and directed rounding are unchanged.

The default spectral mode alternates safeguarded Barzilai–Borwein step estimates from smooth-gradient secants. In the metric D, these are computed from `sbar=D^(-1/2)s` and `ybar=D^(1/2)y` with normalized vectors. Nonpositive or unsuitable curvature updates are skipped; `minimum_step` and `maximum_step` bound the estimates. Setting `use_spectral_step=false` starts at the same fixed initial step for every update with the same line search.

## Stationarity certificate

The result includes the actual smooth gradient and the selected element of the weighted L1 subdifferential minimizing residual magnitude. For `x_i > 0`, that element is `lambda_i`; for `x_i < 0`, `-lambda_i`; at a zero coordinate it is `clamp(-g_i,-lambda_i,lambda_i)`. Success requires

\[
\|\nabla f(x)+z\|_\infty\leq \text{stationarity_tolerance},\qquad z\in\partial h(x).
\]

The test is in original coordinates and resolves exact represented sum ties at the tolerance boundary. A small or rounded-zero proximal displacement, a small objective change or a stalled search cannot certify stationarity. For convex f this subgradient condition is sufficient for global optimality, up to the numerical tolerance; for nonconvex f, the method provides only local first-order stationarity. The location of an optimum may still be poorly determined if the problem is ill-conditioned or nonunique.

The diagnostic `smooth_objective` is the actual callback value. `l1_penalty` and the composite `objective` are rounded from signed sums of the represented data and can be infinite if the original objective range is unrepresentable; such overflow is not itself a stationarity test. In particular, cancellation can give a representable composite objective even when the penalty alone exceeds binary64 range. Comparisons cannot recover genuine smooth-objective differences already rounded away inside the callback; a constant offset can still prevent sufficiently small decreases from being resolved.

- `maximum_iterations` bounds accepted updates (zero checks the initial stationarity only); `maximum_evaluations` counts every smooth callback, including rejected trials; `maximum_line_search_trials` bounds projected/soft-thresholded proposals per update, including unrepresentable proposals.
- `max_iterations` means an outer or callback budget is exhausted. `tolerance_not_met` means a sufficient-decrease step or representable movement could not be established. `numerical_failure` means the initial evaluation or all attempted finite-domain trials were invalid. The last accepted parameters and actual derivatives are retained.
- Nonfinite smooth values/gradients, `std::domain_error` and `NonfiniteEvaluation` reject an evaluation; other exceptions propagate. Incorrect dimensions, negative or nonfinite penalty weights, and invalid settings throw `std::invalid_argument`.

## Numerical verification and evaluation-count comparison

The dedicated test includes closed-form weighted soft-thresholding, strictly convex coupled sparse optima constructed by their analytical L1 subgradient conditions, extreme scale/threshold products, callback and iteration budgets, and a paired 64-dimensional sparse quadratic with condition number 100. In the paired fixture, the objective callback, initial point, initial step 0.01, monotone composite Armijo criterion, and absolute original-coordinate stationarity tolerance 1e-8 are identical; only spectral updates versus fixed initial step differ. Both converge to the analytically known optimum and the same exact zero support. An optimized GCC 14.2 / Eigen 3.4.1 run used 131 accepted updates and 184 value-gradient calls with spectral steps, compared with 1733 updates and 1734 calls with a fixed step (9.42 times fewer callback evaluations). These are evaluation counts on one reproducible fixture, **not an elapsed-time or general speedup claim**. A separate deterministic scaled stress family of 512 convex sparse problems (2–16 variables) passed all checks, preserving all 1532 analytically exact zero coefficients, with maximum normalized solution error 2.003e-8 and maximum normalized stationarity residual 1e-8 or less (9.99959e-9).

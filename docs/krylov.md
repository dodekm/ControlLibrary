# Matrix-free conjugate gradients

Use `conjugate_gradient` to solve a real system `A x = b` when you can apply a fixed,
symmetric positive-definite (SPD) operator more cheaply than assembling its matrix.
This is a linear solver, not a nonlinear conjugate-gradient optimizer. For a small dense
system or many solves with the same small matrix, consider reusing a factorization.

## Example: a condensed horizon without a dense Hessian

Let `s[0] = 0`, `s[k+1] = 0.5 s[k] + u[k]`. Stack the next states as `T u` and
minimize `(||T u||² + ||u||²)/2 - bᵀu`. The unique unconstrained minimum solves
`(I + TᵀT) u = b`. The forward pass applies `T`; the backward pass applies
`Tᵀ` and adds the input penalty. The whole product costs linear work in the
horizon length, despite the dense condensed matrix.

```cpp
#include <control_library/krylov.hpp>

control_library::ConjugateGradientResult solve_horizon(const control_library::Vector& b) {
    using namespace control_library;
    const auto hessian = [](const Vector& u, Vector& y) {
        double state = 0;
        for (Eigen::Index k = 0; k < u.size(); ++k) {
            state = 0.5 * state + u[k];
            y[k] = state;
        }
        double adjoint = 0;
        for (Eigen::Index k = u.size(); k-- > 0;) {
            adjoint = y[k] + 0.5 * adjoint;
            y[k] = u[k] + adjoint;
        }
    };
    return conjugate_gradient(hessian, b);
}
```

Check `result.complete()` before using `result.solution`. This example does not
enforce bounds or provide a stability guarantee. Do not apply CG directly to
an indefinite KKT matrix. Forming normal equations for an ill-conditioned
unregularized least-squares problem can square its condition number.

## Operator and numerical contract

- `KrylovOperator` writes into a distinct, pre-sized output. Replace all entries,
  keep its size and do not retain references. A sparse Eigen matrix can use
  `[&](const Vector& x, Vector& y) { y.noalias() = A * x; }`. The operator and
  any preconditioner must be deterministic and unchanged during the solve.
- `ConjugateGradientOptions::initial_guess` is a warm start (empty means zero).
  `inverse_preconditioner` applies a fixed SPD approximation to **the inverse**
  of `A`, not to `A`. It defaults to identity. For Jacobi, precompute the
  positive reciprocal diagonal `d` and use `y = d.cwiseProduct(x)`.
- With defaults `maximum_iterations = 100`, `relative_tolerance = 1e-8`,
  `absolute_tolerance = 0`, success requires a fresh evaluation satisfying
  `||b - A x||₂ <= max(absolute_tolerance, relative_tolerance * ||b||₂)`.
  When a stopping bound or RHS norm is subnormal, compare exponent-separated
  norms and bounds before rounding them into the diagnostic binary64 norm.
  Thus equal rounded diagnostics do not imply that the tolerance was met.
  A displayed positive absolute-tolerance tie on a freshly recomputed residual
  is also rejected when an exact sum of represented residual squares exceeds
  the squared absolute tolerance and the exact product of relative tolerance
  and the RHS L1 norm is no larger than that absolute tolerance (or the
  relative tolerance is zero). The L1 norm is a sufficient upper bound on the
  RHS L2 norm. An unresolved relative-dominated or near-boundary case keeps
  the ordinary numerical norm comparison. The guarded diagnostic remains
  rounded; neither this narrow exact check nor the scaled subnormal check
  provides an interval-certified exact-real residual bound in every case.
  The exact cold check uses linear work and existing fixed-size accumulator
  storage, with no change to callback budgets or ordinary recursive triggers.
  The absolute tolerance has the units of the right-hand side. Choose it
  explicitly for a zero or noisy right-hand side. A small residual is not a
  bound on relative solution error independent of conditioning.
- The recursive residual only triggers a check. If the check misses the target
  and budget remains, restart from the recomputed residual. For example, take
  `A = 1`, `b = 1` and `x₀ = 2^60`. In double precision the first iterate is
  zero and its recursive residual is zero, yet the true residual is one. The
  next step after restart reaches one. This is a simple restart policy, not
  a general error-bound estimator. Extreme inner products and step or recurrence
  coefficients use exponent-scaled fallbacks. A coefficient need not itself be
  representable as a nonzero finite double: scaled affine updates can recover
  finite vector entries when the separate coefficient or product overflows or
  underflows. For example, the focused range tests use step coefficients
  `2^1025` and `2^-1200`. Unresolved vector updates, recomputed residuals or
  nonfinite stopping bounds still report arithmetic failure.
- A zero iteration budget checks only the initial guess. Invalid options, missing
  operator, empty right-hand side, inconsistent dimensions or nonfinite input
  data throw `std::invalid_argument`. The budget must allow `2 * maximum_iterations + 1`
  to fit in `Eigen::Index`.
- `NumericalStatus::max_iterations` retains the last iterate and its recomputed
  residual norm. On `numerical_failure`, inspect `breakdown`: operator or
  preconditioner failure (exception, wrong size or nonfinite/incomplete output),
  a nonpositive search curvature or preconditioned inner product, or an arithmetic
  failure. A nonpositive product rejects that direction; positive products on
  visited directions do **not** prove symmetry or definiteness. On failure,
  `residual_norm` is NaN if no verified norm exists for the returned iterate.

## Work and references

For budget `m`, there are at most `1 + 2m` operator calls (including checks) and
`m` inverse-preconditioner calls. Attempted calls, completed updates and restarts
are counted separately. In addition to the solution there are four work vectors
of length `n`; no Krylov basis history or matrix is stored. The solve allocates
dynamic vectors, and callbacks may allocate separately. This is not a hard
real-time or heap-free API.

The recurrence follows [Hestenes & Stiefel](https://math.nist.gov/mcsd/Reports/2002/hestenes-steifel-52.pdf)
with an inverse-preconditioner action as in [PETSc KSPCG](https://petsc.org/release/manualpages/KSP/KSPCG/).
The operator and acceptance test are comparable to [SciPy LinearOperator](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html)
and [cg](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html).
[Eigen CG](https://libeigen.gitlab.io/eigen/docs-nightly/classEigen_1_1ConjugateGradient.html)
is a useful alternative for assembled systems. For the residual gap and more
advanced replacement strategies, see [van der Vorst & Ye](https://doi.org/10.1137/S1064827599353865).
[Pipelined variants](https://doi.org/10.1137/19M1276856) address synchronization
costs in parallel solves; this implementation uses ordinary PCG.

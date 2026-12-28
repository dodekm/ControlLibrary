# Repeated sparse quadratic programs

Use `PreparedSparseQuadraticProgram` when the Hessian and constraint matrix stay
fixed, the Hessian is positive definite, and the sparse normal matrix has little
fill. It minimizes `0.5*xᵀ P x + qᵀ x` under `lower ≤ A x ≤ upper`. A typical
example is smoothing a sequence with bounds on successive differences.

```cpp
#include <control_library/sparse_quadratic_program.hpp>
#include <stdexcept>

control_library::Vector smooth() {
    using namespace control_library;
    Eigen::SparseMatrix<double> P(3, 3), A(2, 3);
    P.setIdentity();
    A.insert(0, 0) = -1; A.insert(0, 1) = 1;
    A.insert(1, 1) = -1; A.insert(1, 2) = 1;
    const PreparedSparseQuadraticProgram problem(P, A);
    Vector q(3);
    q << 0, -3, 0; // Half squared distance to [0, 3, 0], up to a constant.
    const Vector limit = Vector::Ones(2);
    const auto first = problem.solve(q, -limit, limit);
    if (first.status != NumericalStatus::success) {
        throw std::runtime_error("Initial smoothing failed");
    }
    // Same P and A: reuse the factorization and pass both warm starts.
    q[1] = -3.1;
    const auto second = problem.solve(q, -limit, limit, first.primal, first.multipliers);
    if (second.status != NumericalStatus::success) {
        throw std::runtime_error("Updated smoothing failed");
    }
    return second.primal; // Approximately [0.7, 1.7, 0.7].
}
```

## Input and result contract

* Supply both triangles of the **exactly symmetric**, finite, numerically
  positive definite `P`. Supply a finite `A` with the same column count.
  Use an `A` of size `0 × n` for no constraints. A semidefinite Hessian with
  a null space is out of scope; use the dense `PreparedQuadraticProgram` for
  small such problems. The sparse backend is opt-in and does not change MPC.
* Use finite `q`, signed infinity for an absent bound (negative for lower,
  positive for upper), and equal finite limits for an equality. Empty warm
  starts mean zero. Multipliers are positive at upper bounds and negative at
  lower bounds; equality multipliers may have either sign. Warm-start dual
  components pointing toward a removed bound are reset to zero.
* Malformed inputs, nonpositive penalties, unusable curvature or matrix
  scaling, and invalid stopping parameters throw `std::invalid_argument`.
  Copies share immutable prepared data. Iterates are local to each solve.
* `success` means both residual tests pass, possibly at iteration zero.
  `primal_residual` is the maximum absolute entry of `A*x - z`, with `z` a
  box point in the normal-cone relation with the multipliers `y`.
  `dual_residual` is the maximum absolute entry of `P*x + q + Aᵀ*y`.
  Tests use original units and compare each component independently against
  `absolute_tolerance + relative_tolerance * scale`. The scale is the largest
  absolute term in that component of the respective residual.
* `infeasible` is reserved for a zero constraint row excluding zero.
  Otherwise contradictory bounds on different rows may lead to
  `max_iterations`, which is **not** a certificate. `numerical_failure`
  indicates unusable factors or arithmetic. Do not consume a solution unless
  its status is `success`.

## Method and limitations

Preparation sets `Dᵢᵢ = 1/sqrt(Pᵢᵢ)` and checks the sparse LDLᵀ pivots of
`D P D` before regularization. Pivots at or below `16 n ε` are rejected
conservatively. Rows of `A D` are normalized by their largest absolute entries
using a diagonal `E`, giving `B = E A D`. The proximal ADMM step uses a cached
sparse LDLᵀ factorization of

```text
D P D + sigma I + rho Bᵀ B.
```

The penalties are fixed; `sigma` regularizes the step, not the objective.
Rebuild to change a penalty or either matrix. There is no dense Hessian
conversion or dense active-set polishing. Forming `Bᵀ B` can nevertheless
cause substantial fill and loss of precision, especially for dense rows.
Each iteration uses sparse products, vector operations and triangular solves;
cost depends on the nonzeros of both matrices and the factor. Workspaces
allocate dynamically. A successful cross-compile does not establish a
microcontroller memory budget or real-time deadline.

## Comparison and references

* [Stellato et al., OSQP](https://web.stanford.edu/~boyd/papers/osqp.html)
  and its [solver equations](https://osqp.org/docs/solver/) motivate the
  fixed-matrix splitting and reuse. OSQP also supports semidefinite Hessians,
  adaptive penalties, polishing and general infeasibility detection.
* [Goulart and Chen, Clarabel](https://doi.org/10.1007/s12532-026-00320-7)
  use a homogeneous embedding for conic optimization. Prefer a dedicated
  conic solver when cones or general infeasibility certificates are central.
* [HPIPM](https://arxiv.org/abs/2003.02547) and
  [acados](https://docs.acados.org/features/index.html) exploit additional
  stage structure and offer partial condensing. This solver accepts general
  sparse matrices instead; it does not assemble or condense horizon models.

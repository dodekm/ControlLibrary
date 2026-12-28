# Explicit parametric quadratic programs

`ExplicitParametricQuadraticProgram` prepares an affine feedback law for each
critical region of a strictly convex dense quadratic program,

\[
\min_z \; \tfrac12 z^T H z + (g+G\theta)^T z
\quad\text{subject to}\quad Az\leq b+B\theta,
\]

where \(z\) is the decision vector and \(\theta\) is the parameter. For
condensed linear MPC, \(z\) can contain the free control moves and
\(\theta\) the measured state. The preparation uses fixed finite
coefficients and a symmetric positive-definite \(H\). Zero constraint rows
may describe restrictions on the parameter alone. For a problem without
inequalities, supply \(A\) and \(B\) with zero rows and the appropriate
number of columns. A parameter dimension of zero describes a fixed QP.

The following scalar example returns the reference \(\theta_1\) clipped
to the interval \([-1,1+\theta_2]\). For \(\theta_2<-2\) the interval is
empty.

```cpp
#include <control_library/parametric_quadratic_program.hpp>

using namespace control_library;

const Matrix H = Matrix::Ones(1, 1);
const Matrix G = (Matrix(1, 2) << -1.0, 0.0).finished();
const Matrix A = (Matrix(2, 1) << -1.0, 1.0).finished();
const Matrix B = (Matrix(2, 2) << 0.0, 0.0, 0.0, 1.0).finished();
const ExplicitParametricQuadraticProgram policy(
    {H, Vector::Zero(1), G, A, Vector::Ones(2), B});
const Vector parameter = (Vector(2) << 2.0, 0.25).finished();
const auto result = policy.evaluate(parameter);
// result.primal(0) is 1.25 when result.status == NumericalStatus::success.
```

## Preparation and evaluation

For each independent candidate active set \(I\), the solver computes
affine functions \(z(\theta)\) and \(y_I(\theta)\) from the KKT equations
\(Hz+g+G\theta+A_I^T y_I=0\) and \(A_Iz=b_I+B_I\theta\).
Cholesky factorization supplies the Hessian coordinates, and pivoted QR of
the transformed constraint normals yields the active-set solution without
forming the Schur normal equations. Primal feasibility for the remaining
rows and nonnegativity of \(y_I\) give the halfspaces of the critical
region. Any feasible optimum has a conic representation of its
stationarity vector using an independent subset of active normals.
Including such subsets therefore covers degenerate feasible points as
well as regions of full dimension. [Bemporad et al., 2002, §4, Theorem 2 and Eqs. (15)–(20)](https://doi.org/10.1016/S0005-1098(01)00174-1).

`regions()` exposes the halfspaces, the primal and dual offsets and gains,
and the active row indices. Each halfspace row has been divided by a
positive scale based on the constraint or objective coefficients. The dual
law returns the full multiplier vector in the units and row order of the
original problem. Candidate regions may be empty and closed regions may
overlap. A region can include only a boundary point or lower-dimensional
face. `evaluate()` checks the stored halfspaces and verifies the returned
law against the original feasibility and stationarity equations. Where
multiple regions meet, the first valid region in enumeration order supplies
the result. The primal optimum is unique. Multipliers at degenerate points
can depend on the selected region.

## Coverage and resource limits

Preparation examines the empty set and combinations up to
\(\min(\dim z,\operatorname{rows}(A))\). The candidate count is
\(\sum_k\binom{\operatorname{rows}(A)}{k}\), with one potential region per
candidate. For scalar parameters, preparation discards empty interval
envelopes and evaluation screens by cached interval bounds before checking
the original halfspaces and equations. In higher dimensions, evaluation
scans the stored regions. This approach targets
short condensed horizons where the region count remains manageable.

`preparation_status()` reports `success` when enumeration completes
without numerical problems. Each examined combination counts toward
`max_active_sets`, including a dependent one. A truncated enumeration
reports `max_iterations`. A subset whose rank depends on
`rank_tolerance` can leave preparation at `tolerance_not_met`.
`numerical_failure` indicates an arithmetic failure.

Evaluation can find a valid solution in the regions already stored after
an incomplete preparation. If no candidate passes, the result reports the
coverage or numerical status. With complete coverage and no matching
region, evaluation reports `infeasible` to the configured numerical
tolerance. Dimensions, nonfinite data, nonpositive-definite Hessians, and
invalid options are rejected with `std::invalid_argument`.

The checks cover the clipped affine law and shared boundaries, a coupled
two-input problem compared with direct QP solves, and degenerate and
truncated enumerations.

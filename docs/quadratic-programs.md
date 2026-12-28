# Dense convex quadratic programs

`PreparedQuadraticProgram` minimizes

\[
\tfrac12 x^T P x + q^T x, \qquad l \leq Ax \leq u,
\]

where \(P\) is symmetric positive semidefinite and each row of \(A\) defines
one affine constraint. Set \(l_i=u_i\) for an equality. A lower bound of
\(-\infty\) or an upper bound of \(+\infty\) omits that side of the
constraint. Use an \(A\) with zero rows and \(n\) columns for an
unconstrained problem with \(n\) variables.

```cpp
#include <control_library/quadratic_program.hpp>
#include <limits>

using namespace control_library;

const Matrix P = Matrix::Identity(2, 2);
Matrix A(1, 2);
A << 1.0, 1.0;
const Vector lower = Vector::Constant(1, -std::numeric_limits<double>::infinity());
const Vector upper = Vector::Ones(1);
const PreparedQuadraticProgram qp(P, A);
const auto first = qp.solve(Vector::Constant(2, -1.0), lower, upper);
if (first.status == NumericalStatus::success) {
    const auto second = qp.solve(Vector::Constant(2, -2.0), lower, upper, first.primal);
    // Check second.status before using second.primal.
}
```

In the first solve, \(x=(0.5,0.5)^T\) and the upper-bound multiplier is
\(0.5\). In the second solve, the same bound remains active and the multiplier
increases to \(1.5\). The stationarity convention is \(Px+q+A^Ty=0\).
Multipliers at lower bounds are nonpositive and multipliers at upper bounds
are nonnegative. Equality multipliers are unrestricted.

The prepared object owns the fixed problem matrices, diagonal scaling, and
Cholesky factorization. Each solve starts from the supplied primal vector or
zero and initializes the multiplier vector to zero. Reusing the prepared
object permits new linear terms and bounds, including changes to which rows
impose equalities.

## Convergence and accuracy

The solver uses the alternating direction method of multipliers (ADMM)
from Stellato et al., Algorithm 1 and equation (24), with a fixed scalar
penalty \(\rho\). Eliminating the constraint block gives the dense system
\(\bar P+\sigma I+\rho\bar A^T\bar A\), where the bars denote scaled matrices.
The proximal parameter \(\sigma\) regularizes that system without changing
the objective at a fixed point. Five symmetric Ruiz equilibration passes
on the fixed matrix blocks prepare the scaled system. A candidate active
set obtained from the split multipliers can also yield a more accurate
solution by solving the corresponding equality-constrained system.
The solver accepts that candidate only when it satisfies the multiplier
signs and convergence tests for the original problem.
[Stellato et al., 2020, §§3.1–3.4, 4 and 5.1](https://doi.org/10.1007/s12532-020-00179-2).

The diagnostics report infinity norms of \(Ax-z\) and \(Px+q+A^Ty\) in
original coordinates. The box point \(z\) and multiplier \(y\) satisfy the
box normal cone condition. Each residual component must meet the absolute
tolerance plus the relative tolerance times its local scale. The primal
scale is \(\max(|(Ax)_i|,|z_i|)\). The dual scale is
\(\max(|(Px)_j|,|q_j|,|(A^Ty)_j|)\).

Invalid dimensions, nonfinite matrix or vector data, invalid bounds, and
invalid options raise `std::invalid_argument`. A factorization or arithmetic
failure yields `numerical_failure`. A zero constraint row whose interval
excludes zero yields `infeasible`. Other inconsistent or unbounded problems
can exhaust the budget and return `max_iterations`. A returned candidate
meets the convergence tests when its status is `success`.

The numerical checks use independently specified primal and dual solutions
for mixed equalities and inequalities, a scaled rank-deficient equality
system, and an unconstrained quadratic. The mixed case changes the bounds
and linear term in a second solve with the same prepared matrices.

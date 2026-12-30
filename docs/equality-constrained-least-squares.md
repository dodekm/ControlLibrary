# Equality-constrained linear least squares

`solve_equality_constrained_least_squares` minimizes

\[
\tfrac12\|Ax-b\|_2^2 \quad\text{subject to } Cx=d.
\]

This specialized dense solver is useful for constrained parameter fitting, conservation or balance conditions, and minimum-norm linear inverse problems. Unlike a generic quadratic-programming formulation, it does not square the design's condition number by forming `A.transpose()*A`, and redundant equalities need not make a saddle-point KKT matrix singular.

```cpp
#include <control_library/equality_constrained_least_squares.hpp>
using namespace control_library;

Matrix A = Matrix::Identity(3,3);
Vector b(3); b << 1., 4., -2.;
Matrix C(1,3); C << 1., 1., 0.;
Vector d(1); d << 3.;
const auto fit = solve_equality_constrained_least_squares(A,b,C,d);
if (fit.complete()) {
    // coefficients = (0, 3, -2): the nearest point to b on x1+x2=3.
}
```

Use a matrix of shape `0 x n` and an empty vector to omit either set of rows. With no objective rows, the fit is the minimum Euclidean norm equality solution. With no equalities the method is a truncated-SVD least-squares solve. Both systems may have deficient numerical rank; that alone is not a failure, and `numerically_unique` distinguishes whether the *retained numerical systems* determine all parameters.

## Orthogonal elimination and numerical ranks

Nonzero equality rows are scaled by exact, reversible binary powers of two to reduce dependence on physical row units; the equality target is scaled with its row. The rank-revealing equality SVD gives the minimum-norm particular solution `x0` and an orthonormal basis `Z` of the retained constraint null space. A bounded refinement of the particular point reuses this decomposition with recomputed equality residuals and accepts only strict improvement in the original feasibility certificate. The objective becomes

\[
\min_y\| (AZ)y-(b-Ax_0)\|_2, \qquad x=x_0+Zy.
\]

A second SVD computes the minimum-norm solution in the free coordinates; because `Z` is orthonormal and `x0` lies in the retained row space, this convention selects the minimum Euclidean norm in the original parameter coordinates among minimizers of the retained numerical system. There is no penalty coefficient or iterative constrained optimizer. The equality cutoff is relative to the largest singular value of the equilibrated equality matrix. The objective cutoff is relative to the largest singular value after projection, with an additional projection-cancellation floor proportional to machine epsilon, parameter dimension, and the largest sum of absolute projected products. This avoids manufacturing a spurious free direction from the roundoff of an objective constant on the equality manifold. It is not a proof of exact rank. Reducing the cutoff cannot force a genuinely unresolved mode to become accurate. Both relative rank cutoffs compare strictly against the product of the represented tolerance and computed largest singular value. A positive rounded threshold that aliases a slightly larger represented singular value is resolved by exact signed binary arithmetic; true equality, zero modes, and equality to the separate projection-cancellation floor remain excluded. This does not certify the exact mathematical spectrum or weaken either physical acceptance test.

The projected matrix is scaled *after* forming its entries. A huge objective coefficient in an exactly fixed coordinate must not erase a weak but informative free coefficient. An exactly constant projected observation row is omitted from the projected right-hand side, but its original residual is still reported. In ordinary floating-point ranges the implementation uses dense matrix products for resolved projected entries, with a conservative roundoff allowance in the stationarity check. Severe cancellation, extreme scales and stricter certificate settings use exponent-separated signed-product accumulation. The certificate can retry with the more accurate projection when a roundoff allowance is too large. These paths preserve the same rank convention and physical acceptance criteria; they are not competing objective formulations.

## Success, range and limitations

For the returned represented `x`, feasibility is re-evaluated in the original data. In equality row `i`, the error is

\[
\frac{|C_i x-d_i|}{\max(\|C_i\|_\infty, |d_i|+\sum_k |C_{ik}x_k|)}.
\]

For each computed free direction `z_j`, projected stationarity is re-evaluated on the original observation residual `r=Ax-b`. Its error is

\[
\frac{|(Az_j)^T r|}{\sum_i\left(\sum_k|A_{ik}z_{kj}|\right)\max(\|A_i\|_\infty,|b_i|+\sum_k|A_{ik}x_k|)}.
\]

Zero numerator and denominator give zero error; no equalities or no free directions give a corresponding vacuous zero. `relative_feasibility` and `relative_stationarity` are the maximum componentwise errors (the latter includes a conservative roundoff allowance when fast projection is used). The row coefficient floor gives a unit-coordinate reference for near-zero targets, without letting an unrelated huge parameter mask a weak independent equation. Both errors must satisfy their configured tolerances. The residual is returned in physical observation units with sign `A*x-b`. Nonfinite coefficients/residuals, unrepresentable scale changes, an unresolved physical equality or projected-gradient check report numerical failure and expose no coefficient/residual vector.

An exactly zero equality row with a nonzero target is a structural infeasibility. If an equality check fails and two exactly proportional (binary row-scaled identical or opposite) equations have incompatible targets, the algorithm likewise reports `infeasible`. A general incompatible retained rank or unresolved ill-conditioned equality instead reports `numerical_failure`: a discarded weak singular direction may make an apparently inconsistent system mathematically feasible. `complete()` is a numerical feasibility/stationarity certificate, not an exact symbolic feasibility or rank proof. A successful rank-deficient fit is the numerical minimum-norm convention, not a guarantee of statistical identifiability. The solver uses dense orthogonal bases/SVDs; very large sparse constrained fits may need a different structure-aware method. It supports linear equalities only, not bounds, inequalities or nonlinear objectives.

## Verification and performance

The dedicated test includes unique and nonunique analytic solutions, wide unconstrained fits, minimum-norm equality-only problems, objective rows constant on the equality manifold, structural contradictions, unresolved rank cutoffs, isolated subnormal equality units, a weak retained equality requiring refinement, mixed objective directions of magnitude `2^900` and `2^-900`, and a representable residual formed by cancellation of individually overflowing terms. The 128 scaled orthogonal-family cases and 64 dense seeded cases have independently known minimum-norm/unique fits. Dense tests compare ordinary projection with a strict tolerance forcing the exact-product path; both satisfy the analytic solutions. The strict comparison is an accuracy check, not a matched-tolerance speed claim.

Build the opt-in benchmark using `cmake --build build --config Release --target benchmark_equality_constrained_least_squares`. It times complete dense fits (320 objective rows, 48 parameters, 12 equalities) while verifying an independently planted optimum from paired residual rows, numerical ranks and both physical error tolerances. Timing is per full solve, including factorization, projection and certification. Results depend on compiler, hardware and data.

In the isolated GCC 14.2/Eigen 3.4.1 optimized CPU6 comparison against the same implementation before ordinary-range projection acceleration, three alternating runs (each seven trials of four complete solves) gave run-median timings of 58.94/57.56/59.44 ms for the all-exact projection and 9.99/9.91/9.83 ms for the adaptive projection. Both used the same default tolerances `1e-10`, known-solution criterion `1e-10`, rank checks and identical data. Taking the median of those run medians gives about 5.95-fold lower full-solve elapsed time on this fixture, with maximum solution error 5.97e-15 versus 6.03e-15, feasibility 2.73e-16 versus 2.71e-16, and stationarity 2.35e-17 versus conservative bound 3.41e-13. This is a local matched fixture comparison, not a generic speedup guarantee or a comparison with another public solver. Severe cancellation and tighter tolerances take the more expensive exact path.

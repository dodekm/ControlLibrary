# Continuous Lyapunov equations

The solve_continuous_lyapunov function computes a symmetric solution of

$$A X+X A^T+Q=0$$

for a strictly Hurwitz finite real matrix A and a matching symmetric forcing matrix Q. Indefinite Q is allowed. A unique symmetric solution exists in exact arithmetic for Hurwitz A. In control applications, choosing Q equal to B B-transpose gives the infinite-horizon reachability Gramian. Using A-transpose and Q equal to C-transpose C gives the observability Gramian. The same equation also evaluates an accumulated quadratic energy in a stable system.

~~~cpp
#include <control_library/lyapunov.hpp>
using namespace control_library;

Matrix A(2,2);
A << -2.0, 1.0, 0.0, -1.0;
const Matrix Q = Matrix::Identity(2,2);
const auto result = solve_continuous_lyapunov(A, Q);
// Inspect result.solution, result.spectral_abscissa and result.relative_residual.
~~~

This API returns a numerical equation solution, not a robust stability certificate.

## Method

Exactly diagonal rates use the elementwise expression

$$X_{ij}=-Q_{ij}/(A_{ii}+A_{jj}).$$

Separate binary factors are used in each entry, including when both rates are large enough that their sum is unrepresentable. The diagonal result is checked componentwise.

Exactly upper triangular dynamics are solved directly in their original units. Since X is symmetric, descending columns and rows determine just its upper triangle:

$$X_{ij}=\frac{Q_{ij}+\sum_{k>i} A_{ik}X_{kj}+\sum_{k>j} X_{ik}A_{jk}}{-A_{ii}-A_{jj}},\qquad i\le j.$$

Ordinary conditioned coupling sums use direct arithmetic. When intermediate products underflow/overflow or the sum is cancellation-sensitive, signed exact binary sums retain the small surviving terms before division by separate binary rates. This can preserve finite solutions even when the complete A cannot be normalized reversibly. Lower triangular dynamics use reversed coordinates. For the triangular block, each independently recomputed effective right-hand side is compared with its diagonal action; their absolute difference divided by the sum of magnitudes is reported, not a global normwise residual that may hide an essential small entry.

For other coupled dynamics the algorithm uses the Bartels-Stewart approach: a unitary complex Schur decomposition A = U T U-adjoint with upper triangular T reduces the equation to T Y + Y T-adjoint + W = 0, where W = U-adjoint Q U. Back-substitution in descending columns and rows solves for Y. The denominator for entry (i,j) is T(ii) + conjugate(T(jj)). This uses cubic work and quadratic working storage, without constructing a Kronecker-sum system.

Exactly independent A/Q blocks are separated, so unrelated stiffness or forcing units need not share one numerical stability/solution scale. For nontriangular blocks, the solver scales matrix and forcing units by powers of two, screens numerical Schur stability separation, and restores the symmetric solution in the original coordinates. Coupled real two-state blocks additionally require the exact Hurwitz signs `trace(A)<0` and `det(A)>0` for the supplied binary64 coefficients. The trace sign uses a comparison without addition overflow; the determinant compares exponent-separated products, with error-free normalized FMA product remainders compared in a common binary exponent if their rounded products tie. This prevents a nearly defective marginal/unstable two-state system from passing merely because a backward-stable Schur decomposition perturbs the eigenvalues across the imaginary axis. The exact two-state sign screen does not replace the numerical Schur separation/solution checks, does not certify forward accuracy in a near-defective stable system, and provides no additional sign certificate for higher-order coupled blocks. The original-coordinate equation is independently checked in scaled units, using the standard normwise relative backward residual $\|AX+XA^T+Q\|_F/(2\|A\|_F\|X\|_F+\|Q\|_F)$; the normalization accounts for cancellation in stiff coupled systems. The largest block relative residual is reported; exact diagonal/triangular blocks instead use the largest componentwise equation discrepancy normalized by the two magnitudes. Very small numerical separation, non-reversible scaling, unrepresentable coefficients, or an unresolved residual give an explicit failure rather than a purported solution. Numerical separation and residual checks do not prove interval stability or small forward error for highly nonnormal or ill-conditioned systems.

Tests use exact diagonal and triangular solutions, a complex conjugate pair, dense rotated/stiff equations, physical time-unit rescaling, signed indefinite forcing, independent blocks, subnormal rates/solutions, unrepresentable coefficients, and instability/validation cases, and resolved versus numerically unresolved near-axis complex poles.

Additional triangular tests include exact large cancelling and overflowing coupling products, connected rates spanning 1200 binary exponents, subnormal products restored by division, overflowing rate sums, and independent blocks whose graph traversal changes the triangular index ordering.

## Discrete Lyapunov (Stein) equations

`solve_discrete_lyapunov(A,Q)` evaluates the symmetric solution of `X - A*X*A.transpose() = Q` for a strictly Schur-stable real matrix A. Q may be indefinite. Unlike the discrete Gramian-factor API, this function accepts a general signed symmetric forcing without forming a factorization of Q. A stationary covariance or quadratic accumulation may be obtained with an appropriate positive semidefinite forcing; indefinite forcing supports general quadratic analysis.

~~~cpp
Matrix A(2,2);
A << 0.4, 0.1, 0.0, -0.5;
const Matrix Q = Matrix::Identity(2,2);
const auto result = solve_discrete_lyapunov(A, Q);
// Inspect result.solution, result.spectral_radius and result.relative_residual.
~~~

A diagonal A admits `X(i,j)=Q(i,j)/(1-A(i,i)*A(j,j))`, with a fused multiply-add denominator retaining the small positive difference near the unit-circle boundary. Small real triangular systems (up to four states) use signed exact dyadic accumulation for the effective forcing, so cancelling or physically out-of-range triple products do not erase a representable solution; independent physical component residuals compare the effective diagonal action and forcing. Exactly independent A/Q blocks are separated; lower triangular systems reverse the state order. Larger triangular and general coupled systems use a complex Schur reduction `A=U*T*U.adjoint()`, `W=U.adjoint()*Q*U`, then solve `Y-T*Y*T.adjoint()=W`. For a given descending column j, the known columns l>j give `rhs=W.col(j)+T*sum_l(Y.col(l)*conj(T(j,l)))`, followed by the upper-triangular solve `(I-conj(T(j,j))*T)*Y.col(j)=rhs`. This uses cubic time and quadratic storage, instead of forming a dense Kronecker system. Near-cancelled triangular denominators use the exact represented Schur-factor products.

The diagonal/triangular spectral test is strict. A coupled real two-state block first requires the exact original represented Jury signs; generic dense Schur reduction additionally screens spectral separation and backward/orthogonality errors. None of these numerical checks is an interval certificate for arbitrary high-order nonnormal matrices. Exact-stable coupled systems with unresolved separation or incompatible binary scales may be refused. General coupled solutions are restored to real symmetric coordinates and independently checked by the scaled normwise backward residual `||X-AXA^T-Q||_F/(||X||_F+||A||_F^2||X||_F+||Q||_F)`. Small triangular/diagonal blocks report effective-action componentwise discrepancy; independent blocks report the maximum. A failure throws instead of returning a purportedly resolved solution; zero forcing still checks stability. Numerical backward residual does not guarantee small forward error in ill-conditioned systems.

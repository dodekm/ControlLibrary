# Continuous Sylvester equations

The real rectangular Sylvester equation is

$$A X + X B = Q,$$

where A is n-by-n, B is m-by-m, and Q and X are n-by-m. Neither A nor B is required to be stable; Q need not be symmetric or positive. In exact arithmetic a unique solution exists iff every sum of an eigenvalue of A and an eigenvalue of B is nonzero. Coupled equations, coordinate transformations, and sensitivity/linear matrix calculations often require this general form rather than a symmetric Lyapunov equation.

~~~cpp
#include <control_library/sylvester.hpp>
using namespace control_library;

Matrix A(2,2), B(3,3), Q(2,3);
A << -2., 1., 0., -4.;
B << 1., 2., -3., 0., 3., 1., 0., 0., 6.;
Q << 1., 2., -3., 4., 5., 6.;
const auto result = solve_sylvester(A,B,Q);
// Inspect result.solution, result.minimum_relative_modal_separation,
// and result.relative_residual.
~~~

Exactly diagonal operators use direct ordinary scalar sums/division when representable, and separate binary exponents for exceptional coefficients, so an overflowing sum or incompatible overall physical units do not erase a representable solution. A guarded moderate-range diagonal residual independently includes the exact TwoSum addition tail with fused multiply-add defect; when the conservative bound cannot resolve the requested accuracy, the original signed dyadic products are replayed. Small original real triangular problems (both dimensions at most four) use signed exact dyadic accumulation for the effective forcing. For upper triangular A and B the columns advance from left to right and the rows descend within a column:

$$X_{ij}=\frac{Q_{ij}-\sum_{k>i} A_{ik}X_{kj}-\sum_{k<j}X_{ik}B_{kj}}{A_{ii}+B_{jj}}.$$

A lower triangular input is reversed on its own coordinates. Exact zero diagonal sums cause an explicit nonunique failure even for zero forcing. An independent component error compares the effective forcing and diagonal action through their original represented products, rather than evaluating the already rounded scalar quotient. Out-of-range solution coefficients or unresolved component residuals are refused.

General coupled operators use two complex Schur decompositions, A = U T U-adjoint, B = V S V-adjoint, exact common binary matrix scaling, and transformed forcing W = U-adjoint Q V. Then T Y + Y S = W. In ascending column j, solve the triangular equation

`(T+S(j,j) I) Y(:,j) = W(:,j) - sum_{k<j} Y(:,k)*S(k,j)`.

This requires cubic work O(n³+m³+n²m+nm²) and O(n²+m²+nm) working storage, without constructing a dense nm-by-nm Kronecker-sum factorization. Triangular inputs skip the corresponding Schur factorization. The solver checks the Schur reduction backward/orthogonality errors, separation of all computed eigenvalue sums, and an absolute triangular inverse-growth estimate relative to the numerical Schur error. The latter is a conservative screening of nonnormal amplification, not a formal interval uniqueness certificate. Even exact separated but strongly nonnormal or incompatible-scale problems may be refused. General coupled solves are restored to real physical coordinates and independently checked with the scaled original-coordinate normwise equation residual

`||AX+XB-Q||_F / ((||A||_F+||B||_F)||X||_F + ||Q||_F)`.

The returned minimum relative modal separation is the smallest eigenvalue-sum magnitude divided by the combined operator Frobenius norms. It is not the least singular value of the Sylvester linear operator and may round to zero for exact separated diagonal problems of extreme scale. Numerical backward residual is not a forward-error guarantee for ill-conditioned equations. A zero forcing matrix still requires the separation screens; if successful its residual is zero. An unresolved solution throws rather than returning a purportedly unique coefficient matrix.

Tests cover rectangular and lower-oriented problems, general real/complex spectra, dense and large triangular systems, exact diagonal extreme units, cancelling overflowing products, subnormal and overflowing diagonal sums, independent known solutions, zero forcing, invalid arguments, nonuniqueness, and an exactly singular nonnormal operator whose floating Schur factors can appear separated.

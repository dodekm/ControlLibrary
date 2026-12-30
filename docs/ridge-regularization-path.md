# Scaled ridge regularization path and generalized cross-validation

For a finite linear model with physical coefficients \(x\), the
`ridge_regularization_path` API evaluates an ordered grid of nonnegative
ridge strengths with **one direct thin SVD**:

\[
 \min_x \|Ax-b\|_2^2+\lambda^2\|D^{-1}(x-x_0)\|_2^2,
 \quad D=\operatorname{diag}(d_j),\quad d_j>0.
\]

Here \(x_0\) is the supplied physical reference and \(d_j\) is the physical
coefficient change corresponding to one unit of regularized coordinate.
Empty reference/scales mean zero/ones. With \(z=D^{-1}(x-x_0)\),
\(B=AD\) and \(y=b-Ax_0\), this is ordinary ridge in the scaled coordinates.
A supplied strength is \(\lambda\), not its square. The penalty therefore
has a meaningful relative effect across parameters with different units.

For \(\lambda>0\) the exact problem is strictly convex, even with a
rank-deficient design. The method is a numerical solver, not a symbolic
guarantee that every physical coefficient is representable. At
\(\lambda=0\) only singular values strictly above
`relative_rank_tolerance * largest_singular_value` participate; the
comparison preserves the sign of the represented product difference.
The estimate minimizes the residual in the retained numerical right
singular subspace and selects the minimum regularized-coordinate change.
It need not be the minimum Euclidean norm in the original physical units.
The numerical rank cutoff is **not** a floor on the positive-strength
path: every represented positive singular value participates there. Rank
reported at zero strength is a numerical diagnostic, not knowledge of the
exact algebraic rank of a noisy dataset.

## Spectral path

With the thin factorization \(B=U\operatorname{diag}(s_i)V^T\), define
\(q_i=u_i^T y\). For positive strength the scaled-coordinate estimate is

\[
 z_\lambda = \sum_i v_i\,\frac{s_i}{s_i^2+\lambda^2}q_i.
\]

Zero strength uses the reciprocal on retained singular directions only.
The effective degrees of freedom of the numerical smoother and its
complement are

\[
 d_\lambda=\sum_i \frac{s_i^2}{s_i^2+\lambda^2},\qquad
 \nu_\lambda=n-k+\sum_i \frac{\lambda^2}{s_i^2+\lambda^2},
\]

where \(k=\min(n,p)\). For a zero singular direction the corresponding
complement weight is one; at zero strength the retained/dropped weights
are exactly zero/one. The latter expression computes \(n-d_\lambda\)
directly, without subtracting nearly equal floating-point numbers when
there is almost interpolation. Let

\[
 RSS_{\rm spectral} =
 \|(I-UU^T)y\|_2^2+
 \sum_i\left(\frac{\lambda^2}{s_i^2+\lambda^2}q_i\right)^2.
\]

The spectral GCV statistic is

\[
 \operatorname{GCV}(\lambda) =
 \frac{n\,RSS_{\rm spectral}}{\nu_\lambda^2}.
\]

The complement is identically zero for a complete left singular basis;
otherwise its residual is computed directly, not by subtracting two
squared norms. Zero strength uses the same retained/dropped weights
throughout. If \(\nu_\lambda=0\) (for example a full-row-rank interpolating
fit at zero strength), GCV is unavailable, rather than evaluating 0/0 or
choosing a fictitious best strength. The smallest resolved **scaled** GCV
among completed points is selected, preserving the first exact tie and
original grid order. The grid is caller-chosen, not a global scalar search.

The implementation does not repeatedly refactor the augmented design
\([B;\lambda I]\), form a dense hat matrix or solve dense normal equations.
It reuses the SVD, projections and column-curvature diagnostics across all
points. Adjusted spectral residuals, degree complements and ratios keep
binary exponents separate from their fractions. For example, with
\(A=I_2,b=(1,3)\), \(\lambda=2^{-600}\), both spectral RSS and its residual
degrees of freedom round to zero physically, but their GCV ratio is 5.
The represented physical estimate can be exactly the interpolating
vector; its *actual* residual is then zero. These are different diagnostics:
GCV represents the numerical spectral smoother before rounding the
physical coefficients, while the actual residual is evaluated from the
returned original-coordinate coefficient vector.

## Numerical range and original-data checks

The scaled design and centered observations use common binary shifts,
with nonzero represented entries required to survive their materialization
reversibly. Products of a coefficient scale and a design entry, shifted
singular filters and scaled mode components are not first squared or
materialized when they exceed ordinary range. Ordinary physical residuals
use a forward cancellation screen; risky rows use signed binary products
of the original represented observations, design and coefficients.
The scalar one-column case additionally evaluates the physical formula

\[
 x=\frac{d^2\sum_i A_i b_i+\lambda^2 x_0}
         {d^2\sum_i A_i^2+\lambda^2}
\]

with signed scaled products (or returns the reference for a dropped zero
strength column). An FMA head/tail expansion retains the four-factor
terms before reduction. In particular large opposing observations, or a
huge reference canceling a regularized update, do not manufacture a huge
scalar coefficient from a rounded intermediate. No such normal-equation
construction is used for a multicolumn design.

For a scalar path with at least 16 observations and at least four potentially
attempted/retained points requiring the scalar quotient, the invariant original
four-factor numerator and denominator products can be retained as exact signed
accumulators. No rounded partial sum is reused. Each point copies the
accumulators, inserts its own regularization term and uses the same original
rounding and quotient. Reuse is permitted only when the exponent span of all
original emitted terms certifies that the original reducer would select zero
rebase; wide-span terms use its unchanged per-point reduction. Single/small
paths, multicolumn designs, dropped zero-strength columns and budgets keep their
existing behavior and diagnostics. This is bounded exact work reuse, not a
change in the physical estimator or its rank/uncertainty criteria.

The physical estimate is checked using the actual original residual and
the regularized-coordinate gradient

\[
 g=D A^T(Ax-b)+\lambda^2 z.
\]

The componentwise relative gradient denominator is

\[
 w=|B|^T(|y|+|B||z|)+\lambda^2|z|.
\]

For positive strength the maximum \(|g_j|/w_j\) must respect the caller's
relative tolerance; a zero numerator passes even for zero denominator.
At zero strength the same test is applied to \(V_r^Tg\) with denominator
\(|V_r|^Tw\), where \(V_r\) contains the retained directions. Additionally,
the magnitude of a coordinate correction based on the diagonal Hessian,
divided by \(1+|z_j|\), is tested:

\[
 \frac{|g_j|}{(\|B_j\|_2^2+\lambda^2)(1+|z_j|)}.
\]

For zero strength the corresponding correction uses each retained singular
mode and curvature \(s_i^2\). This is a complementary local stationarity
screen, not a bound on the full inverse Hessian or on parameter error in
an ill-conditioned multicolumn problem. A huge response magnitude alone
must not make a remaining significant coordinate correction appear
stationary. If the ordinary score or its rounding risk is unresolved,
the original signed score is recomputed by expanding
\(\sum_i A_{ij}(\sum_l A_{il}x_l-b_i)\) before reducing opposing raw
residual terms. The original scaling and penalty are then restored.
A physical reference correction lost by coefficient rounding can
therefore return `tolerance_not_met` rather than false success. These
numerical certificates use finite SVD and arithmetic precision; they do
not establish exact optimality in arbitrary ill-conditioned problems.

The `RidgePathQuantity` fraction/exponent representation is available for
both actual and spectral nonnegative diagnostics. The physically rounded
value may be zero or infinite even when the scaled magnitude is resolved.
An unrepresentable nonzero physical coefficient instead fails that point.
The result includes the normalized singular values and common binary
design exponent, actual SVD attempts (at most one), attempted points and
completed estimates. Work limits bound actual attempted grid points and
aggregate retained coefficient entries. A separate caller-grid cap guards
per-point metadata allocation, and a per-matrix entry cap guards setup. Partial results distinguish numerical failures,
unresolved stationarity and exhausted budgets. A spectral GCV diagnostic
can exist for an incomplete physical point, but it does not participate
in best-point selection.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;

Matrix A(2,2);
A << 3., 0.,
     0., 4.;
Vector b(2);
b << 6., 8.;

const auto path = ridge_regularization_path(A, b, {0., 0.1, 1., 2.});
if (path.complete()) {
    // At lambda=2 the coefficient vector is (18/13, 1.6).
    const auto& regularized = path.points.back();
    const auto best_index = path.best_gcv_index;
    (void)regularized;
    (void)best_index;
}
```

GCV is a model-dependent prediction-error heuristic associated with linear
smoothers and is not an assurance of improved prediction, valid causal
inference or calibrated uncertainty. Correlated observations, model
selection and repeated measurements can require grouped or chronological
validation, with all tuning performed on the training data. The method does
not estimate observation noise, posterior covariance or an unknown
regularization distribution, and a selected grid value is not a guarantee
of physical identifiability.

The focused suite compares the path against independent augmented complete
orthogonal decomposition fits, including their hat-matrix traces, and
checks analytic diagonal and underdetermined cases, a truncated zero-strength
fit with a positive-strength companion, exponent-range cases, exact scalar
cancellation, work limits and the subnormal GCV ratio. The optional
`benchmark_ridge_regularization_path` compares a reused SVD against
independent single-point calls to the same API with identical full
diagnostics, reporting the actual decomposition counts and paired timing.
It also compares physical estimates with direct augmented QR; the QR
timing includes coefficients only, **not** full spectral GCV or stationarity
diagnostics. These measurements describe the chosen fixture, not a
universal acceleration claim.

The original-data residual diagnostics reuse one private row-sized workspace
across centering and the represented grid points. The invariant data-range
check is lazy: an exact zero-coefficient shortcut does not need it. A separate
workspace evaluates the orthogonal spectral residual so its normalized data
cannot reuse the original-data range decision. Each coefficient vector still
receives the original range and cancellation checks and exact fallback when
needed; the spectral diagnostics, point counters and budget exits are
unchanged. This avoids repeated range scans and allocations on long paths, at
the cost of retaining row-sized scratch buffers until the call completes.

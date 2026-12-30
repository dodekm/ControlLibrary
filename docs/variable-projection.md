# Separable nonlinear least squares (variable projection)

Many identification models are nonlinear in a small set of parameters but
linear in the remaining coefficients. For example, a sum of exponentials
is nonlinear in its decay rates and linear in its amplitudes. For a finite
observation vector `y`, solve

\[
 \min_{\theta,c}\; \tfrac12\|\Phi(\theta)c+h(\theta)-y\|_2^2.
\]

`evaluate_variable_projection` eliminates the linear parameters at one
nonlinear point. `solve_variable_projection` then minimizes the reduced
least-squares objective in the nonlinear parameters alone. The linear
coefficients are unrestricted; this is not a constrained-coefficient solver.

## Exact derivative of the reduced residual

Assume a differentiable design with resolved full numerical column rank.
The optimal coefficients solve the ordinary linear least-squares problem

\[
 c(\theta)=\Phi(\theta)^+\bigl(y-h(\theta)\bigr),\qquad
 r=\Phi c+h-y,\qquad \Phi^Tr=0.
\]

With \(v_j=\Phi_j c+h_j\), \(\Phi_j=\partial\Phi/\partial\theta_j\)
and \(h_j=\partial h/\partial\theta_j\), differentiation of the normal
orthogonality equation gives

\[
 \Phi^T\Phi\,\partial_j c=-\Phi^Tv_j-\Phi_j^Tr.
\]

Substituting in \(\partial_j r=v_j+\Phi\partial_j c\) yields the full
Golub–Pereyra variable-projection residual derivative

\[
 J_j=(I-\Phi\Phi^+)v_j-(\Phi^+)^T\Phi_j^Tr.
\]

Both terms are included in the implementation. Omitting the second term is
not generally the derivative of the reduced residual when the fit has a
nonzero residual, even though its exact contribution to \(J_j^Tr\) vanishes
at a linearly optimal solution.

The production implementation **does not form normal equations**. It finds
power-of-two column equilibrations \(A=\Phi D^{-1}\), checking every
scaled entry round-trips exactly (no silently dropped contribution). It uses
a screened full-rank column-pivoted QR \(A=QRP^T\) in ordinary well-resolved
cases, otherwise a thin SVD \(A=U\Sigma V^T\). Both routes reuse the same
factorization for the linear fit, projector and transpose-factor solves of
all derivative columns. The rank cutoff is relative to the singular scale of
the equilibrated design (QR is admitted only well away from its cutoff).
The SVD route retains a represented singular value only if it strictly
exceeds the relative tolerance times the largest represented singular
value. A positive singular value equal to the rounded cutoff is compared
with the exact represented product by a signed binary accumulator:
an exact positive margin retains the tied singular group, while exact
equality and a negative margin remain excluded. Other cutoff decisions
and the numerical spectrum itself are unchanged; this comparison does
not certify exact mathematical singular values.
Power-of-two columns preserve original coefficient units; they are not row
weights. Exponent-separated factor solves and guarded or exact binary product
accumulations handle exceptional range/cancellation without squared condition
numbers. Genuine loss of representability returns an incomplete status.

The original-data linear stationarity diagnostic uses the conservative ratio
\(|g_k|/d_k\) with

\[
 g_k=\sum_i\Phi_{ik}r_i,\qquad
 d_k=\sum_i |\Phi_{ik}|\bigl(|y_i|+|h_i|+\sum_\ell|\Phi_{i\ell}c_\ell|\bigr).
\]

A zero numerator satisfies the check even if its denominator vanishes. An
ordinary-range guard can certify the ratio away from the threshold; otherwise
the original signed products (including triple products) are accumulated
before rounding. If necessary, bounded corrections reuse the existing
factorization. `linear_stationarity_tolerance` is the maximum admitted ratio;
`linear_stationarity` reports the conservative numerical diagnostic, not an
absolute gradient. A finite, full-rank solution with this certificate is
required before any reduced Jacobian is accepted.

A design derivative whose columns (and offset derivative, if any) lie in the
original design's column space gives exactly zero reduced tangent. At severe
cancellation the code may attempt an exact binary reconstruction of these span
relations, with no arbitrary small-Jacobian threshold replacing the actual
result. Only a proven span relation is assigned an exact zero tangent.
The diagnostics `span_preserving_derivatives` and `span_proof_attempts`
count these outcomes and reconstruction attempts; a failed proof is not proof
of non-identifiability. Physical residual and reduced derivative entries must
be representable, and `partial_gradient_norm` is a conservative rounding
indicator for the gradient using represented partial derivatives and residuals,
not a rigorous uncertainty bound on an analytical model or its coefficients.

## Example: exponential plus constant offset coefficient

```cpp
#include <control_library/variable_projection.hpp>
#include <cmath>
using namespace control_library;

Vector t(5), y(5), initial(1);
t << 0., 1., 2., 3., 4.;
y = (1.3 * (-.7 * t.array()).exp() + .2).matrix();
initial << .5;
const auto model = [&](const Vector& theta) {
    VariableProjectionModel m;
    m.design.resize(t.size(), 2);
    m.design.col(0).setOnes();
    m.design.col(1) = (-theta(0) * t.array()).exp().matrix();
    m.design_derivatives = {Matrix::Zero(t.size(), 2)};
    m.design_derivatives[0].col(1) =
        (-t.array() * m.design.col(1).array()).matrix();
    return m;
};
VariableProjectionOptions options;
options.maximum_model_evaluations = 100;
const auto fit = solve_variable_projection(model, y, initial, options);
if (fit.complete()) {
    const Vector rates = fit.nonlinear_parameters;
    const Vector amplitudes = fit.evaluation.coefficients;
    // rates ~= [.7]; amplitudes ~= [.2, 1.3]
}
```

`VariableProjectionModel::design_derivatives[j]` must have the complete design
shape. An optional additive `offset` (not a fitted coefficient) is accompanied
by `offset_jacobian` with one column per nonlinear coordinate. For a standalone
linear-fit-only evaluation leave both derivative containers empty. The solver
callback must always return one design derivative per nonlinear coordinate,
with the offset derivative if an offset is supplied. For statistical weights or
correlated known noise, apply the same fixed whitening operator to observations,
design, offset **and their derivatives** before calling this method. If whitening
depends on the unknown parameters, its derivative and changed statistical
objective need explicit treatment by the caller.

## Termination and rank limits

The reduced solver uses the library's damped analytic-Jacobian
Levenberg–Marquardt solver. A deterministic two-point cache avoids evaluating
both residual and Jacobian separately or repeating the accepted evaluation
on damping retries. Every actual model invocation, including a rejected trial,
counts toward `maximum_model_evaluations`. Invalid or nonfinite trials (including
`std::domain_error` or `NonfiniteEvaluation` from a callback) and rank-deficient
trials are rejected; changing dimensions or other exceptions are not hidden.
On budget termination the last accepted full-rank evaluation is retained if
available, with actual model and factorization counters. Success requires the
linear certificate and represented reduced/partial nonlinear gradient criteria,
not simply a small step or small change in cost.

This API intentionally does not differentiate a truncated-rank pseudoinverse.
The derivatives of a full-rank profile need not remain valid at a rank loss,
even if the profile cost is continuous there. For example,

\[
 \Phi(t)=\begin{bmatrix}1&1\\0&t\\0&0\end{bmatrix},\qquad y=(1,z,1)^T.
\]

For nonzero \(t\) the fit has coefficients \((1-z/t,z/t)\), residual
\((0,0,-1)\) and cost 1/2. For \(z=1\) the cost at \(t=0\) jumps to 1;
for \(z=0\) the cost remains 1/2 but the minimum-norm coefficient convention
jumps from `(1,0)` to `(.5,.5)`. Both rank-loss centers are rejected. The
method does not silently substitute a rank-truncated derivative. The solver
is local, has no nonlinear bounds, and does not guarantee global optimality,
parameter identifiability or a unique nonlinear estimate. Use `rank_available`,
`rank`, status and diagnostics before interpreting an incomplete result.

## Verification and paired performance

The test suite checks independent analytical nonzero-residual and nonlinear-offset
Jacobians, agreement with independent centered finite differences on 96 coupled
full-rank fixtures, agreement between QR/SVD, 1800 binary exponents of independent
column units, exact span and non-span cases, rank-loss boundaries, invalid trials
and callback budgets. The planted two-rate exponential fit converges from
`(.35,1.4)` to rates `(.45,1.7)` with maximum nonlinear error `4.22e-11`,
maximum linear coefficient error `2.64e-11` and residual norm `2.99e-12` in six
actual model calls (five accepted updates) in a GCC 14.2/Eigen 3.4.1 optimized run.

Build `benchmark_variable_projection` to compare one full analytic evaluation
with central-difference reduced Jacobians on the same deterministic 192-row,
10-linear-coefficient, 8-nonlinear-coordinate problem with nonzero residual.
The independently computed ordinary-range reference requires the same fit and a
maximum Jacobian error below `2e-8` on both paths. Each analytic evaluation uses
one model invocation and one factorization; the central-difference reference
uses 17 of each including its center fit. In three local optimized repeated
runs, the analytic per-evaluation medians were 1.438, 1.386 and 1.383 ms; the
central-difference medians were 15.037, 8.184 and 7.934 ms (median of run medians
about 5.90 times lower elapsed time for the analytic route on this fixture).
The analytic and central-difference Jacobian errors against the independent
reference were `3.47e-17` and `4.50e-11`; their center coefficients and residuals
were identical. Actual timings depend on CPU, compiler, model-derivative cost,
and conditioning. This is a reduced-evaluation benchmark, not a universal
nonlinear fitting speedup or an end-to-end optimization guarantee.

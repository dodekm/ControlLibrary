# Local parameter/contrast estimability and conditional subsets

`analyze_parameter_estimability` complements [local parameter information](experiment-design.md) and [input persistent excitation](persistent-excitation.md). It distinguishes three different questions:

1. Which local linear parameter functionals are resolved simultaneously when all parameters can vary?
2. What local standard error does known observation noise imply for a resolved functional?
3. Which subset of parameter columns can represent the retained sensitivity directions if other parameters are fixed?

A selected conditional subset is **not** a list of parameters individually identifiable when every parameter is unknown. A local sensitivity calculation cannot certify global or nonlinear structural identifiability, a confidence region, correct noise/model assumptions, or uniqueness of a downstream decision.

## Numerical row space and physical contrasts

Let `J` be the stacked physical output Jacobian, `R=L L^T` a known positive-definite observation covariance (identity when omitted), and `S=diag(s)` the positive physical parameter scales. With physical perturbation `delta theta = S delta z`, analyze

\[
A=L^{-1}JS=U\Sigma V^T.
\]

The scales express characteristic physical changes, not additional information or regularization; changing them can change a *numerical* rank decision. The retained rank `r` counts computed singular values strictly above `effective_relative_rank_tolerance * sigma_max`. When a represented singular value ties the rounded exponent-separated cutoff, the strict decision resolves the sign of the original normalized represented product residual, rather than treating a rounded alias as exact equality. In general dense SVD this cutoff is at least `4*epsilon*max(m,n)` to avoid interpreting unresolved roundoff modes as rank. Exactly independent disjoint sensitivity columns instead have directly computable separate norms; they use the caller's relative threshold without this additional subspace roundoff floor. The full right basis is split into the retained `V_r` and discarded `V_w`. No Fisher Gram matrix is formed; singular values and their logs include structural zero padding to the parameter dimension.

For a physical scalar contrast `c^T theta`, the scaled covector is `a=S c`. Define

\[
\eta(c)=\frac{\|V_w^Ta\|_2}{\|a\|_2},\qquad
\sigma_c=\|\Sigma_r^{-1}V_r^Ta\|_2.
\]

The zero functional has zero unresolved fraction and zero standard error. A nonzero functional is numerically estimable under the configured tolerance only when `eta <= estimability_tolerance`. The standard error above is then the known-noise local linear covariance result in **physical functional units**, over the retained directions. In an exact linear model it is the variance square root for an estimable contrast; after a numerical cutoff it is explicitly a retained-space estimate. A nonzero discarded component cannot be identified without extra information: parameters/contrasts marked unresolved have infinite standard error rather than a misleading finite uncertainty of a minimum-norm representative. For an estimable functional a value of zero or infinity may also mean that the physical standard error exceeds binary64 range; its finite `log_standard_error` distinguishes that situation. No prior, penalty, variance estimation or confidence interval is inferred. Coordinate diagnostics use `c=e_j`, while custom contrast rows may express sums, differences or other local physical gradients.

```cpp
#include <control_library/parameter_estimability.hpp>
using namespace control_library;

Matrix J(1,2); J << 1.,1.;
ParameterEstimabilityOptions options;
options.contrasts.resize(2,2);
options.contrasts << 1.,1., 1.,-1.;
const auto fit=analyze_parameter_estimability(J,options);
if (fit.complete()) {
    // rank=1. Neither parameter is individually estimable.
    // Their sum IS estimable (standard error 1 for unit observation variance).
    // Their difference is not. A conditional subset can still select one column.
}
```

A more informative exact example has

\[
J=\begin{bmatrix}1&1&0\\1&1&1\\0&0&1\end{bmatrix},\qquad
R=\operatorname{diag}(1,4,1).
\]

The two observable combinations `q=(theta1+theta2,theta3)` have known covariance `[[5,-1],[-1,5]]/6`. Thus `theta1+theta2-theta3` and `theta1+theta2+theta3` have variances exactly `2` and `4/3`, respectively. The third parameter is individually estimable (variance `5/6`); the first two are not. A minimum-norm representative of the first parameter would have variance `5/24`, but this is **not** its unrestricted physical uncertainty. A nonsingular recoding of the observations together with their covariance must preserve these estimability conclusions; the dedicated test checks such a dense recoding.

This distinction can matter for later optimization. In a purely synthetic decision example, `theta_A=(1,2,0)` and `theta_B=(2,1,0)` generate the same output `(3,3,0)` above, but minimizing `(1.5-theta1) u` over `u in {0,1}` selects `u=0` and `u=1`, respectively. A criterion depending only on the observable sum instead is invariant to this particular ambiguity. A local rank diagnosis reveals unresolved directions that one should investigate; it does not certify decision equivalence for a nonlinear model or every downstream objective.

## Conditional parameter selection

Define the retained row-basis matrix `W=V_r^T`. Column-pivoted QR on `W` selects `r` original parameter indices. For the square retained block `C=W[:,selected]`, solve

\[
T=C^{-1}W.
\]

The selected columns of `T` are exact coordinate unit vectors in selection order. An unselected sensitivity column is locally represented in the retained row space by the corresponding coefficients of `T`. Replacing selected column `i` by unselected column `j` changes the absolute retained-block determinant by the factor `|T(i,j)|`. Bounded max-volume refinement swaps a column only when its coefficient exceeds the requested bound, and verifies a realized increase of log absolute determinant after refactorization. `maximum_subset_swaps=0` gives the initial pivoted selection. The target `maximum_dependency_coefficient` is at least one; a small numerical allowance applies to its comparison. A reached one-swap bound is not a globally optimal determinant guarantee, nor a guarantee that every selected parameter is individually estimable. The result explicitly indicates whether that target was reached, how many swaps occurred, and initial/final coefficient maximum and retained log-volume.

For the resulting physical selection, factor the *actual* whitened/scaled selected columns and count singular values against the same global absolute cutoff factors used for `A`, including the strict represented-product tie check. This may give `conditional_rank < rank` even when the retained-space dependency block is invertible: the conditional data can be weaker than the simultaneous sensitivity spectrum. `conditional_resolves_rank` is true only for a nonempty subset that meets that global rank target. The original whitened reconstruction residual `A - A_selected T` is reported per column relative to its own norm and relative to the full design's largest singular value. A zero-over-zero residual is zero; a nonzero residual over a zero column norm is infinite. These diagnostics expose neglected weak modes instead of treating retained-space algebra as an exact original sensitivity identity.

A full-rank case uses all parameters without an unnecessary second selected-design factorization. A zero-information case completes with an empty subset and unresolved individual coordinates. Successful calculation does not imply the dependency bound or conditional rank target was met; inspect the explicit flags. Failure to factor a design, validate its scale, or compute a reliable subset reconstruction indicates numerical failure, not proof of structural nonidentifiability.

## Scaling, numerical safeguards and resource settings

An independent diagonal covariance requires only row normalization. A correlated covariance is factored in correlation units with a local symmetry check and positive-definite Cholesky factor. When a Cholesky pivot is near numerical resolution, the represented covariance itself is revisited in reversible power-of-two units using the shared private covariance-boundary implementation also used by parameter information analysis. For two or three observations, exact leading principal determinants distinguish singular or indefinite covariance (invalid argument) from a positive small pivot. Exact expanded conditional sensitivity numerators and scaled determinant square roots whiten the latter without manufacturing a positive correlation pivot. Larger unresolved covariances yield numerical failure rather than a mathematically singular verdict or a spurious full-rank estimability result. The ordinary rank cutoff and retained-space estimability rules are unchanged. Standardized sensitivities use exponent-separated parameter/noise products and common binary units. Exactly disjoint columns with independent noise instead use compensated, exponent-separated column norms, preserving weak independent directions whose physical singular-value squares or ratios cannot be represented directly. Dense data whose common scale destroys nonzero entries are reported numerically unresolved rather than silently deleting a sensitivity. For ordinary correlated whitening, a checked triangular solve admits columns with acceptable componentwise backward error and no local cancellation/range warning. Affected columns use signed-product substitution with exponent-separated division. A guarded design near the numerical rank cutoff is recomputed with the exact whitening route before the rank decision. `use_guarded_whitening=false` forces signed-product substitution for all correlated-noise columns. Work counters report columns processed by each route, including additional exact rank confirmation. Contrast projections accumulate the original represented triple products `V_jk * c_j * s_j` directly; physical standard errors use scaled positive norms and ratios so that neither a large physical parameter scale nor a tiny singular value alone causes an unnecessary intermediate overflow.

`maximum_workspace_entries` bounds each required dense sensitivity/right-basis/contrast/correlated-covariance matrix, before factorization and other scratch storage. Invalid input, dimensions, scales, cutoff, covariance or subset settings throw `std::invalid_argument` as applicable; an oversized required matrix throws `std::length_error`. Otherwise the result distinguishes an incomplete numerical calculation from a complete but weakly identifiable or conditionally deficient local diagnosis.

## Verification and performance

Dedicated tests include analytic confounded and recoded known-noise examples, individually unresolved versus estimable contrast functionals, exact independent directions spanning 1800 binary exponents, out-of-range absolute singular values/standard errors with finite logs, zero information, explicitly unresolved coupled ranges, covariance validation, conditional global-rank limits, guarded cancellation/rank-boundary fallback, and known-noise reference comparisons. Sixty-four moderate full-rank cases are compared against independently Cholesky-whitened physical covariance references: maximum coordinate standard-error difference 3.220e-15, contrast difference 1.999e-15, guarded/exact difference 9.993e-16. The 144 independently enumerated small rank-size subset cases verify actual reconstruction (maximum error 1.999e-15), observable row-contrast uncertainty (maximum error 2.443e-15), and all single-swap determinant comparisons. The explicit integer fixture requires a genuine improvement: initial QR determinant magnitude 85 becomes 95 after one accepted swap, dependency maximum `19/17` becomes `17/19`, and the selected design condition number changes from 3.376 to 3.222. These are exact determinant/independent local selection checks, not a universal optimal-subset assertion.

Build the opt-in benchmark using `cmake --build build --config Release --target benchmark_parameter_estimability`. It compares forced signed-product and guarded correlated whitening on exactly the same 320-observation, 24-parameter, full-rank Jacobian, known covariance and six contrasts. Both paths check matching selection, rank, identifiability/contrast flags, singular spectrum and physical standard errors. In isolated GCC 14.2/Eigen 3.4.1 optimized comparisons, all 24 columns were admitted by the guard. Three alternating-run medians (five trials per run) were 44.643/42.902/40.942 ms for exact whitening and 4.160/4.228/4.232 ms for guarded whitening. The median of run medians is approximately 42.90 vs 4.23 ms, a 10.15-fold lower elapsed time on this fixture, including covariance processing, factorization and complete diagnostics. Maximum paired standard-error difference was 1.666e-16; maximum physical singular-value difference 3.020e-14. The same benchmark shows the determinant 85-to-95 conditional subset quality fixture. Severe cancellation, strict cutoffs, or threshold confirmation use the more expensive exact route; these are local matched numerical workload comparisons, not universal speed or identifiability claims.

Contrast tolerance decisions compare the computed exponent-separated unresolved norm fraction before materializing the reported `unresolved_fraction`. Near the subnormal range, a true numerical fraction above a positive tolerance can round to the same reported value (for example 1.25 minimum subnormal rounds to one minimum subnormal). Such a contrast remains unresolved, with infinite reported standard error; a fraction at or below the tolerance retains its computed estimable uncertainty. This preserves range-separated threshold ordering without changing the rank cutoff or claiming exact arbitrary-real SVD decisions.

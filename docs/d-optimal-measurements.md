# Greedy regularized D-optimal measurement selection

`select_d_optimal_measurements` selects a fixed number of **distinct** scalar candidate measurements from a supplied local sensitivity table. It is a finite design method, complementing [local Fisher information](experiment-design.md) and [parameter/contrast estimability](parameter-estimability.md). The candidate sensitivities and their independent noise units are assumed fixed during selection. This can compare candidate observations, excitation experiment summaries with independent scalar rows, or measurement times at a specified linearization. It does not choose a nonlinear dynamic trajectory, optimize measurement costs, estimate a model, or assert global identifiability.

Let `J_i` be the physical sensitivity row of candidate `i`, its positive independent noise standard deviation be `sigma_i`, and `S=diag(s)` the positive physical parameter scales in `delta theta=S delta z`. Define the scaled information vector and information matrix

\[
a_i=S J_i^T/\sigma_i,\qquad
F(T)=F_0+\sum_{i\in T}a_i a_i^T,\qquad F_0=R_0^T R_0\succ0.
\]

The prior input is an upper-triangular information **root**, with strictly positive diagonal in the scaled parameter coordinates; identity is the default. A common binary exponent may be supplied so the actual root is `2^prior_root_exponent * prior_information_root` (the exponent is bounded as documented in the options). The parameter scales fix both the interpretation of `J` and the prior's scaled coordinates. Changing the prior root or scales can change the design. This strictly positive prior regularizes the design objective even if the candidate pool is rank deficient; it is **not** evidence that the measurements alone resolve every parameter.

The objective is

\[
f(T)=\log\det F(T)-\log\det F_0.
\]

By the matrix determinant lemma, the marginal improvement is

\[
\Delta_i(T)=\log(1+q_i),\qquad q_i=a_i^TF(T)^{-1}a_i=\|R(T)^{-T}a_i\|_2^2.
\]

The greedy algorithm adds the remaining row with the largest marginal score and repeats until the measurement count is reached. Because `log(1+q)` is monotone, ranking by `q` avoids comparing two nearly equal computed log determinants. For a fixed SPD prior and independent additive positive semidefinite candidate information, the exact set objective is monotone submodular. This is the standard cardinality-constrained greedy construction, **not an exhaustive search or global optimum guarantee**. The represented numerical scores and relative tie tolerance further distinguish this implementation from a symbolic exact greedy algorithm. Ties are anchored at the largest represented score: among remaining scores within `relative_score_tolerance` of that maximum, choose the smallest original row index. Repeated row values may appear as distinct candidates, but no row index is ever selected twice.

```cpp
#include <control_library/d_optimal_measurements.hpp>
using namespace control_library;

Matrix J(4,2);
J << 4.,0., 3.,0., 0.,2., 0.,1.;
DOptimalMeasurementOptions options;
options.measurement_count=3;
const auto design=select_d_optimal_measurements(J,options);
if (design.complete()) {
    // Select indices 0,2,1. The second observation excites the other axis.
    // Final regularized information is diag(26,5), log gain log(130).
}
```

A small exact counterexample to global optimality uses rows `(-3,-3)`, `(-3,-2)`, `(-2,-3)`, unit prior and a budget of two. Greedy selects rows 0 and 1 (the last two marginal choices tie), giving determinant 41. Exhaustive enumeration gives determinant 52 for rows 1 and 2. Thus even the mathematically exact greedy order can differ from the globally best pair. Both determinants are explicitly checked in the test.

## Orthogonal information updates and candidate score reuse

The general route never constructs the dense information Gram matrix or its inverse. Each direct score solves `R^T x=a_i`; exponent-separated signed products preserve cancellation and can evaluate `log(1+q)` without physically representing `q` or the whole solution vector in binary64. Appending a selected measurement to the upper factor uses stable Givens rotations on `[R; a_i^T]`, with signed-product accumulation for the two updated row contributions. The realized diagonal log-determinant gain is checked against the selected direct score. A failed root update is not accepted. The accumulated marginal gains are reported separately from the subtraction of the final and prior log determinants, since extremely small improvements can be lost when subtracting two large log totals. For normal representable scores the reported gain uses `log1p(q)` directly; the original numerical root-update acceptance check retains its existing evaluation. The determinant diagnostics combine recentered diagonal mantissa logarithms and the signed binary exponents separately. Two- and three-diagonal products near unity use the dyadic product residual with `log1p`, avoiding cancellation of individually rounded logs. For a nonnegative computed prior log determinant the final diagnostic accumulates the accepted marginal gains with the prior; e.g., a single `2^-27` sensitivity with unit prior gives final log determinant `log1p(2^-54)` even if the reusable rounded root is still exactly one. For a negative prior log the final diagnostic continues to use the posterior-root expression, avoiding potentially catastrophic cancellation of large opposite log totals. These are numerical diagnostics, not interval certificates; the rounded reusable root and its individual diagonal logs can lose updates below root precision and need not reconstruct all accumulated gains exactly. Selection, tie handling, and factor-update acceptance are unchanged.

The greedy score acceleration reuses the actual orthogonal rotations of the information factor. If `z_i=R^{-T}a_i`, the selected row has whitened coordinate `z_s`. In exact arithmetic write

\[
Q\begin{bmatrix}R\\a_s^T\end{bmatrix}
=\begin{bmatrix}R_{\mathrm{new}}\\0\end{bmatrix},\qquad
Q\begin{bmatrix}I\\z_s^T\end{bmatrix}
=\begin{bmatrix}T\\0\end{bmatrix}
\quad\text{with }R_{\mathrm{new}}=T R,
\]

where the second right-hand side denotes the stacked square block `T` and a zero bottom row. If `M` is the upper-left `n x n` block of `Q`, orthogonality gives `M^T T=I`, hence

\[
z_i^{\mathrm{new}}=R_{\mathrm{new}}^{-T}a_i=M z_i.
\]

Apply the same `n` rotations to `[z_i;0]` and discard the last coordinate. This updates all remaining score vectors in linear work per candidate rather than re-solving a triangular system for each one. The norm is a contraction in exact arithmetic, consistent with diminishing marginal information gains. In finite arithmetic the code reuses only well-resolved representable score vectors, periodically refreshes the exact direct scores, uses a condition-dependent separation/cancellation guard, and directly verifies the winning score before selection. Ambiguous competitor/tie cases, large triangular condition bounds, projection disagreement or unresolved numerical ranges trigger a complete direct refresh. These are conservative numerical guards, not symbolic interval bounds. Set `reuse_projected_scores=false` for the eager route, which directly evaluates each remaining score at every step. `maximum_projection_steps` bounds the interval between complete refreshes. The reported work counters expose direct scores, full refreshes, accepted verified projected choices, and candidate-coordinate projection updates.

## Independent axes, scales and reusable root

If the prior is exactly diagonal and every candidate row has at most one nonzero entry, each information axis is independent. A compensated exponent-separated sum of squares per coordinate gives the diagonal information root, and independent scalar marginal scores can be compared without scaling every direction by the largest physical amplitude. This preserves even very weak nonzero scores next to enormous ones: `log_quadratic_scores` records the natural logarithm of `q` even when its actual marginal `log(1+q)` rounds to zero. The dense route uses a common reversible binary factor/candidate scale; if a coupled nonzero entry cannot be retained in that scale, or a solve/update loses its numerical range, it reports failure rather than silently deleting a candidate direction. No guarantee is claimed for arbitrary extreme coupled priors. Independent-axis factors use the full representable common exponent range when possible. With `reuse_projected_scores=true`, independent-axis scores are evaluated once, then only the remaining scores on the last updated axis are recalculated. Selecting a zero row changes no score. This reuse is exact for the represented calculation because no other coordinate information sum has changed: the same global maximum-anchored tie set is still searched at every selection, no approximate projection or periodic refresh is needed. The existing score workspace is reused, with no additional asymptotic memory; `direct_score_evaluations` records the actual initial and changed scores. The eager option retains the original full recomputation, and the dense route is unchanged. For candidates spread across many independent axes this reduces repeated scalar scoring, while all candidates concentrated on a single axis still require their changed scores and the global winner scan.

`information_root` and `information_root_exponent` encode the final factor in scaled coordinates, so `F=(2^e R)^T(2^e R)`. They can be used as the prior in another selection from a new candidate set, **provided the parameter coordinate scales are unchanged**. This supports sequential design with a previously accumulated prior. If independent axes cannot share a reversible representable factor within the permitted exponent range, the completed selection and logarithmic diagonal/determinant diagnostics remain available, but `information_root_available` is false and no reusable factor is returned. Natural logarithms, not base-ten logarithms, are used throughout.

The workspace budget bounds each dense candidate/score or square-root working matrix before factorization scratch; it does not cap the number of direct solves. A zero measurement count returns the given prior with zero gain and no candidate evaluations. Invalid dimensions, negative or excessive counts, nonpositive noise or parameter scales, invalid triangular prior, or invalid settings throw `std::invalid_argument`; excessive matrix workspace throws `std::length_error`. A numerical failure may return an accepted distinct prefix and the factor/gains of those accepted updates, but `complete()` is only true on the requested cardinality. A completed design says that greedy numerical selection succeeded, not that the unregularized candidate pool is full rank, the sensitivities are valid away from the linearization, or the nonlinear experiment is optimal.

## Verification and performance

The dedicated test includes scalar and two-axis analytic designs, deterministic ties and rank-deficient candidate pools with an SPD prior, the exact greedy-versus-exhaustive counterexample, zero/invalid budgets, invalid noise/prior, a poorly conditioned prior that triggers full refresh, huge positive and tiny negative quadratic log scores, exponent-separated reusable root chaining, no-common-root diagnostics, and explicit dense numerical-range failure. Ninety-six dense seeded cases are independently solved by fresh Cholesky information-matrix factorizations at every greedy step, with matching selected indices and original information roots. The reference forms a Gram/information matrix only in these moderate oracle fixtures. Maximum marginal gain error was 1.111e-15, maximum original root-information reconstruction error 1.422e-14, and eager/projected gain difference zero; 464 accepted projected winners were directly verified in these cases.

Build the opt-in benchmark using `cmake --build build --config Release --target benchmark_d_optimal_measurements`. It compares eager and guarded projected score reuse on the identical 384-candidate, 16-parameter, 28-measurement design, independently checking the selected order and each gain against a fresh physical Cholesky reference. In isolated GCC 14.2/Eigen 3.4.1 optimized comparisons, three alternating-run medians (five trials per run) were 94.065/82.996/85.261 ms for eager and 13.999/13.144/16.003 ms for projection reuse. The median of run medians is approximately 85.26 vs 14.00 ms, a 6.09-fold lower elapsed time for this fixture. Actual direct score evaluations fell from 10,374 to 1,512; 24 of 28 selections used verified projection and four full refreshes. Both routes returned identical marginal gains and the same selected sequence, total log gain 41.2655506, and maximum independent original root-information reconstruction error 1.066e-14. This is a matched local numerical workload measurement, not a universal speed or statistical design guarantee.

### Direct coupled triangular score work reuse

For a coupled design, when the current root has at least 16 parameters and
at least 75% of its strict-upper entries nonzero, the direct triangular
solve retains an `O(parameter_count)` scratch of the exact signed binary
factors of its already solved coordinates. The same scratch is overwritten
for every eligible candidate and direct projected-winner check. A nonzero solved coordinate is split once with
the same exponent adjustment previously repeated in every later triangular
row; a zero coordinate overwrites its prior factor with exact zero. Every
original root-entry factor, exponent-range check, signed-product accumulation,
scaled division, score/norm update and projection verification is unchanged.
Smaller or more sparsely coupled roots continue to use the original direct
solve without allocating new factor scratch. The independent-axis and
zero-selection paths still return before creating this coupled scratch. No logical direct-score or factor-update count, selection
tolerance, tie decision or final information root criterion changes. This is
reuse of exactly represented intermediate work and allocation lifetime, not a
new score approximation or numerical rank rule.

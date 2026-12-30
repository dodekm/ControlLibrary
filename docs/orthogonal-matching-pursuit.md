# Rank-aware orthogonal matching pursuit

A regression dictionary can contain many plausible candidate columns, only a
small number of which are desired for a compact model. The
`orthogonal_matching_pursuit` API builds the sequence of greedy subset fits
without replacing the cardinality limit by an L1 penalty. For example, an
experimenter can put candidate basis functions or delayed observations in
the design matrix, inspect each prefix, and validate the chosen prefix on
separate experiments.

Let `A` be the original finite m-by-n dictionary, `b` the observations
and S the included column indices. Initially S is empty and the residual is
r=b. At each step, among not-yet-included nonzero candidates, rank by

```text
score(j) = |A[:,j]^T r| / ||A[:,j]||_2 .
```

This is the normalized **orthogonal matching pursuit (OMP)** selection
rule, not orthogonal least squares selection (which would divide by the
norm of the part of the column outside the current span). After adding an
eligible column, solve the entire restricted least-squares problem

```text
minimize ||b - A[:,S] x_S||_2^2
x_j = 0 for j not in S .
```

All previously included coefficients can change during that refit. This
distinguishes OMP from a one-coordinate-only matching pursuit update.
The algorithmic foundation is Y. C. Pati, R. Rezaiifar and P. S.
Krishnaprasad, [Orthogonal Matching Pursuit: Recursive Function
Approximation with Applications to Wavelet
Decomposition](https://user.eng.umd.edu/~krishna/images/pati_reza_psk.pdf),
Asilomar 1993, pp. 40–44,
[DOI 10.1109/ACSSC.1993.342465](https://doi.org/10.1109/ACSSC.1993.342465).

## Units, rank and deterministic selection

The normalization removes column amplitude from the greedy score. In
exact arithmetic changing only the nonzero scale of a dictionary column
does not change its absolute normalized score. Coefficients and residuals
are always returned in the original physical units. No intercept is
inserted, no centering is performed, and observations are not silently
standardized. Include a column of ones if an intercept is appropriate;
that column is still subject to the same selection rule and cardinality.

Column norms use a signed-product accumulator for the sums of squares,
followed by a scaled square root. Original scores near a selection tie
or severe cancellation are recomputed by signed products directly from
the original data and represented physical coefficients. The numerator
is rounded once to a scaled binary64 significand. The norm and division
are still rounded numerical quantities, not exact comparisons of
irrational real values. The ordinary screen includes error allowances
for row and column rounding, summation and subnormal terms; its credible
contenders are rescored, not simply trusted because they ranked highest
in an ordinary matrix multiplication. Set `force_exact_scores=true`
to compute all candidate score numerators directly. It still uses the
same normalized definition and numerical tie convention.

Ties are anchored to the largest eligible represented score. Within
the configured relative tie tolerance, the lowest original index wins.
The inclusive relative boundary uses one fused operation in the largest
represented score's exponent units; if a represented score equals that
rounded boundary, exact signed binary products resolve inclusion before
selection. This avoids a rounded subtraction/product admitting a score
outside the configured tolerance or rejecting one inside it, without
claiming exact underlying irrational normalized scores. Zero tolerance
still selects only the largest represented score (lowest index for exact
equality). It is not a chain of adjacent nearly equal scores. A candidate is tested
by removing its projection onto the existing orthonormal basis twice.
If the norm of the remaining component of its unit-length column is
at most `relative_rank_tolerance`, it is rejected and excluded from
subsequent tests. The score set is reused to look for the next eligible
candidate. This is a sequential, scale-normalized **numerical** rank
criterion, not a symbolic rank statement, a pivoted full-dictionary
rank, or a bound on the final factorization condition number. Exact
zero columns are excluded at the start. If normalization erases a
nonzero component of a selected column, the solver reports an incomplete
numerical result instead of pretending that the normalized dictionary
is unchanged.

The incremental QR factors are extended only when a rank test passes.
They are formed using two projection passes, without constructing
normal equations. Joint refits solve a triangular correction using the
original residual and accumulate physical coefficients. Small projected
right-hand sides are checked by signed original products: a weak but
relevant row may be lost by a single response exponent even when each
input is finite. Physical residual rows are recomputed from all the
included columns rather than recursively subtracting approximations.
On bounded ordinary exponents a vectorized row refresh also computes
the forward absolute sum; the row error allowance is propagated to
each subsequent score interval. A small or cancelled row, extreme
exponent range, or ambiguous residual-tolerance boundary uses signed
original products. Set `force_exact_residuals=true` to skip this row
screen. The published final physical residual is evaluated by exact
signed products in either mode, with direct binary64 rounding (not
double rounding of a scaled residual near the subnormal boundary).
Intermediate path norms are guarded numerical original-data norms.
Near an equal displayed norm, the signed difference
(r_new-r_old)^T(r_new+r_old) is evaluated from exact row expansions. This
preserves a genuine small improvement beside unrelated large unchanged
rows and rejects a deterioration. Clearly separated norms can use the
roundoff-guarded scaled norm comparison; if the exact difference cannot
be resolved within the accumulator range, an unverified correction is
not accepted.

## Local fit certificate and stopping

For each included physical column j and represented coefficients x_S,
the joint-fit diagnostic uses the original-data residual and tests

```text
 |sum_i A[i,j] r[i]|
 ------------------------------ <= relative_fit_tolerance .
 sum_i |A[i,j]| (
       |b[i]| + sum_l |A[i,l] x[l]| )
```

where l ranges over the included columns. A zero numerator over a zero
local scale has zero defect; a nonzero numerator over zero is not a
certificate. The same positive column normalization can be divided out
of both parts. An outward rounding allowance is applied to the
numerical local ratio. This is a local componentwise backward-scaled
stationarity check, not an absolute error bound on ill-conditioned
coefficients. In particular it should not be read as a guarantee of
statistical identifiability. Corrective solves use the same QR factors.
Near an exact fit, a correction can remove the rounding error of a
large selected coefficient before a weak column is considered for the
next step. A certified step is not replaced by a correction without
the same stationarity and residual-improvement checks.

The stop conditions are distinct:

- `cardinality_limit`: the requested maximum number of distinct included
  columns was reached (including zero requested columns).
- `residual_tolerance`: the scaled physical residual norm is at most the
  absolute tolerance plus the relative tolerance times the original
  observation norm. Both defaults are zero; weak components are not
  automatically discarded merely because another observation is large.
- `correlation_tolerance`: the largest remaining eligible represented
  normalized score is at or below the absolute correlation tolerance in
  observation units. This does not mean the residual is zero.
- `rank_exhausted`: no eligible nonzero independent candidate remains,
  or the observation space has been exhausted. This can leave a
  nonzero residual.
- `work_limit` and `numerical_failure`: a required calculation could
  not produce a further certified prefix. These are incomplete.

The returned full vector and compact path always describe the last
accepted represented prefix, including on an incomplete result. A
failed trial extension is not published as a fitted step. Some earlier
included coefficients may become exactly zero after a later refit; the
support vector describes the included order, not a claim that every
coefficient remained nonzero.

The actual counters include ordinary screened and exact candidate
evaluations (rescoring consumes the candidate-score budget), rank
tests and rejections, QR extensions, triangular refit solves, additional
refinements and residual refreshes (including exact and screened row counts). QR extension and refit counters
can increase for a trial whose prefix was not accepted. The refit
budget limits actual triangular solves; a numerical result satisfying
the stated certificate does not become invalid just because another
optional refinement would exceed the budget. The maximum workspace
entry setting preflights the dense normalized design, QR factors,
compact prefix path and tracked work-vector bounds before allocating
them. It is not a process-wide allocator memory cap. Absolute ranges
of individual physical residuals or norms may exceed binary64, even
though the scaled magnitude and stop logic remain meaningful. For
example a nonzero magnitude whose binary64 value rounds to zero still
has its nonzero scaled fraction and exponent.

## Example

```cpp
#include <control_library/orthogonal_matching_pursuit.hpp>
using namespace control_library;

Matrix A(2,2);
A << 1., 1.,
     0., 1.;
Vector b(2);
b << 2., 1.;

OrthogonalMatchingPursuitOptions options;
options.relative_rank_tolerance = 1e-12;
const auto fit = orthogonal_matching_pursuit(A, b, 2, options);
if (!fit.complete()) {
    // The returned path is only the accepted prefix.
    return;
}
// First include column 1: x_1 = 1.5.
// Then include column 0: refit changes x_1 to 1 and x_0 to 1.
```

## Interpretation and limitations

OMP is a greedy cardinality-limited procedure, **not an exhaustive
subset solver** and not a guarantee of reconstructing the true sparse
support. A simple example is the three-column dictionary
(1,1,0.2), (1,0,0), (0,1,0) and observation (1,1,0). The first column
has the largest normalized score; the greedy two-column fit is
nonzero-residual, although the last two columns fit exactly. Closely
correlated candidates can also be interchangeable. Which one is
selected is not a causal or physical-identifiability conclusion.
The rank and coefficient diagnostic choices must be interpreted in
the intended units, with independent validation of the chosen model,
and with held-out groups or chronological splits as appropriate.
For a convex penalty rather than a hard support budget, use the
[group-sparse](group-sparse-least-squares.md) or
[L1 proximal](l1-proximal-gradient.md) methods.

## Tests and benchmark

The standalone test covers exact and near tie rules, orthogonal
units spanning approximately 2^±900, two-column joint refits,
an independent exhaustive cardinality counterexample, rank rejection
and continuation, resource caps, zero dictionary/observations,
physical range failures, and severe original signed cancellation.
The dense deterministic references independently refactor each
prefix using pivoted Householder QR and score unselected columns
using direct long-double sums. They check the original normal
equations independently of the QR extension and verify that guarded
and all-exact scoring select identical prefixes, and independently
compare the path to forcing exact original residual rows as well.

Build the optional `benchmark_orthogonal_matching_pursuit` target to time
guarded scoring versus forcing every score numerator into the exact
signed-product path of the **same algorithm**, and separately forcing
each residual row through its exact path while retaining guarded
candidate selection. It also times an independent ordinary direct-QR refactor comparator, which does not
perform the same original-data backward-error or range certification.
Every timed case checks matched support, prefix coefficients, residual
norms and original stationarity; report the actual exact-score,
residual-row, factorization and refit counts separately from elapsed
time. Ordinary unguarded dense QR can be substantially faster on
well-conditioned data; these guards are intended for explicit
range and cancellation handling, not a universal speed claim.

An illustrative local GCC 14.2/Eigen 3.4.1 optimized build with 384
rows, 128 columns, and 24 accepted columns matched the complete
sequence in all three modes and the independent ordinary QR reference.
Guarded selection used 24 exact score reductions instead of 2796
when every candidate numerator was forced exact; it also counted 2796
ordinary score evaluations. Guarded residual refreshes used 9585
ordinary rows and 399 exact rows (including the final published
residual), versus 9600 exact rows in the forced exact-row route.
The maximum relative coefficient discrepancy to independent QR was
4.86e-16 and the maximum residual norm discrepancy was 2.85e-14.
The seven alternating paired timings had local medians of 75.57 ms
(guarded), 548.32 ms (forced exact scores), 81.27 ms (forced exact
rows), and 1.12 ms (ordinary direct QR without the same certificates).
Thus the guard reduces the cost of the same robust scoring procedure;
the ordinary refactor comparator remains much faster on this
well-conditioned fixture. Individual exact-row timing pairs varied,
including a slower guarded pair, so the small median row gain is not a
general speed guarantee.

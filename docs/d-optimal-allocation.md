# Continuous approximate D-optimal experimental allocation

This local mathematical design allocates a continuous total budget among
repeatable independent scalar measurement types. It is not the existing
[greedy distinct measurement selection](d-optimal-measurements.md) or
A-optimal finite selection. Candidate sensitivities and known noise
standard deviations are fixed; the prior is a proper SPD information
matrix in scaled parameter coordinates. Correlated observations, discrete
counts, changing sensitivities and unmodeled costs are different problems.

For scaled/noise-whitened sensitivity columns a_i, prior R0^T R0 and total
budget B, the continuous model is
`F(w)=R0^T R0+B sum_i w_i a_i a_i^T`, w_i>=0, sum w_i=1. It maximizes
`phi=log det F-log det prior`. The exact derivative is
`g_i=B a_i^T F^-1 a_i`. Concavity gives the **exact-arithmetic** global
remaining log-determinant gain bound
`max(g)-sum(w*g)`; zero characterizes optimality on the continuous
simplex, not necessarily a unique set of weights. A proper prior does
not establish likelihood identifiability.

`optimize_d_optimal_allocation` keeps integer nonnegative masses summing
to 2^53. The corresponding binary64 weights are exactly feasible and
candidate transfers preserve the simplex without clipping/renormalization.
The finite representation does not replace the continuous gap target.
If its resolution or numerical uncertainty prevents progress, the solver
returns an unresolved or capped result, not success based on no movement.

The method chooses a maximum score and a minimum active score and performs
a pairwise exchange. In the prior-relative projected coordinates, the
determinant ratio for transfer t from i to j is
`1+t(p-q)-t^2 D`, where p=g_j, q=g_i, c is their projected inner product
and D=pq-c^2. The nonnegative squared-wedge identity avoids negative
roundoff from nearly collinear differences. The exact continuous line
maximum is clipped to the available mass. Adjacent integer mass candidates
are considered. The original Cauchy curvature envelope is tried first.
Only if all those analytic moves are unresolved, a cross-aware upper
curvature estimate uses the already computed projected-vector norm/solve
error and factor uncertainty estimates. It lowers the Cauchy estimate
when a nonzero cross magnitude is numerically resolved; the represented
score-product difference is accumulated before rounding. Any uncertain,
nonpositive or unresolved cross bound falls back to original Cauchy
arithmetic. One bounded conservative alternative is available when the
estimated positive directional envelope does not resolve that move.
No score/gap/acceptance criterion or tolerance is changed.

The prior-relative transformation uses exponent-separated candidate units,
reversible binary normalization of original prior rows and a triangular
solve check. The independently rebuilt weighted QR of the identity prior
and normalized weighted rows supplies the relative information root;
batched triangular solves compute candidate scores. Information Gram
products are used to verify the factor, not solve a normal equation.
Numerical source-transform, QR-factor and score residual/condition
envelopes guard the continuous numerical gap. The numerical score/gap
envelope is **not a rigorous outward-rounded interval certificate for
original floating inputs**. A valid but unresolved scale, too-tight gap,
direction, rank or factor is reported honestly. Ordinary numerical
envelopes require nearest rounding; exact zero increment routes need no
numerical factors. Positive directional estimated ascent and independently
reconstructed trial QR/score permit an equal rounded log gain near
optimality, but a material decrease inconsistent with numerical
uncertainty is rejected. Trial work caps/failure preserve only the last
verified incumbent.

The returned upper root and exponent describe the prior-relative
information matrix. Original-coordinate information roots may be out of
binary64 range. The numerical log information gain uses log ratios to
the prior scale; changes below numerical factor resolution can be
unresolved. No guarantee of exact last-bit gain or arbitrary extreme
conditioning. Reported workspace is a conservative named-entry cap,
not allocator or memory-usage measurement. Exact zero-work paths count
only their required output workspace, not unallocated QR buffers.

Example: sensitivities rows (2,0),(0,1), unit noise, prior identity,
budget 1. The determinant is (1+4w)(2-w), maximized at weights (7/8,1/8),
determinant 81/16. For coupled rows (5,0),(3,4),(3,-4), total information
trace 27 is fixed, so the exact solution weights (7/32,25/64,25/64)
give the isotropic posterior (27/2)I and determinant 729/4.
Duplicate measurement types may share weight without changing information.

See tests for independent direct original-unit Cholesky, exact analytic
water filling, large reversible dyadic unit recodes, caps and rollback.
The separate Fraction reference verifies exact determinant ratios,
continuous gap AM-GM inequalities and exhaustive small lattice exchanges,
not a floating implementation. The benchmark compares ordinary direct
information factorization at matched numerical targets; it has different
guards, and any timing is local to the measured fixtures.

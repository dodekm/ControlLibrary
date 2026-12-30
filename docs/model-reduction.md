# Discrete balanced truncation

For a strictly stable, sampled LTI model, decide which states matter to the
**input/output map** rather than just counting reachable and observable
directions. Use this dense, offline routine to reduce the cost of subsequent
simulation or design. It does not certify a controller or its closed loop.

For a finite-data coordinate basis without an existing dynamical model, see [scale-aware snapshot POD/PCA](snapshot-pod.md). Compact centered contrasts, guarded smaller-Gram eigensolvers and direct thin SVD produce a verified normalized snapshot projection with explicit physical origin and scale maps. Snapshot energy preservation is not an input/output bound or stability certificate for a reduced dynamic system.

For corresponding abstract X/Y snapshots, [projected snapshot DMD](snapshot-dmd.md) fits a homogeneous reduced one-step least-squares operator in that common fixed-origin normalized subspace. It distinguishes projected-fit, output-subspace and full one-step approximation errors and does not infer a sampling interval, compute dynamic eigenmodes, or certify stability or future prediction.

For a finite nonnegative matrix with a caller-provided initialization, [nonnegative matrix factorization](nonnegative-matrix-factorization.md) computes a local additive least-squares representation by alternating rank-one block updates. Feasibility, whole-sweep residual monotonicity and projected KKT diagnostics are explicit; neither factor uniqueness nor a global optimum is guaranteed.

For a large finite abstract matrix and a requested low rank, [seeded randomized SVD](randomized-svd.md) uses orthonormalized sketches and a compressed thin SVD, checks the original-data residual and numerical energy relationships, and accepts only when its computed residual upper estimate meets the caller budget. This is an approximate matrix decomposition, not a proof of globally optimal rank or a probabilistic success guarantee.

For a fixed matrix known through a supplied diagonal and selected original columns, [matrix-free pivoted Cholesky](pivoted-cholesky.md) produces a thin factor under the caller’s exactly symmetric positive semidefinite assumption. Exact represented pivot decisions, transactional checks and a conditional numerical spectral-error estimate are explicit; unseen data cannot be certified PSD. Exact verification incurs work, and this is not a dynamic model or stability guarantee.

For streams of abstract finite rows, [Frequent Directions](frequent-directions.md) produces a deterministic bounded-row covariance sketch without storing a dense covariance or the full original stream. Its exact-arithmetic directional shrink inequality is distinguished from the reported numerical compression and covariance allowances; it does not identify a full dynamical model or certify future prediction.

For a finite abstract matrix and an explicitly chosen sparse weight, [principal component pursuit](principal-component-pursuit.md) minimizes the convex nuclear-plus-entrywise-L1 objective under the reconstruction equality. Original-data primal and dual numerical bounds, raw and returned-pair feasibility estimates, and actual work caps distinguish a completed numerical convex certificate from a last evaluated incomplete candidate. These are not formal interval proofs or guarantees of unique or true latent components.

```cpp
#include <control_library/model_reduction.hpp>

using namespace control_library;

BalancedTruncationResult reduce_example() {
    DiscreteStateSpace m{Matrix::Zero(2, 2), Matrix::Zero(2, 1),
                         Matrix::Ones(1, 2), Matrix::Zero(1, 1), 0.02};
    m.A(0, 1) = m.B(1, 0) = 1.0; // transfer z^-1 + z^-2
    const Vector hsv = discrete_hankel_singular_values(m);
    // hsv = (phi, 1/phi), phi = (1 + sqrt(5))/2.
    return balanced_truncation(m, 1); // reduced pole 1/sqrt(5)
}
```

The result contains the reduced `model`, the full descending
`hankel_singular_values`, `numerical_rank`, `error_bound`, and the two
projection matrices. Map an initial state with `project * x` and reconstruct
an approximation with `lift * xr`. The transfer error bound assumes **zero
initial conditions**. A small input/output error does not imply a small state
reconstruction error, low estimation error, or preserved closed-loop margins.
`D` and `sample_time` are unchanged; DC gain is not explicitly matched.
Choose input/output units or weights **before** assessing the spectrum.

## Method and diagnostics

For the discrete model `x[k+1] = A x[k] + B u[k]`, `y[k] = C x[k] + D u[k]`,
`discrete_gramian_factors(m)` returns square factors `Zc = reachability`
and `Zo = observability`. They may have zero columns or be rank deficient:

- `P = Zc Zc^T = A P A^T + B B^T`
- `Q = Zo Zo^T = A^T Q A + C^T C`

Starting at one sample, stack the current reachability root and its propagation
as `[Zc, A^k Zc]`. A QR of the transpose compresses it to the next root,
covering twice as many samples. For observability use `(A^k)^T` instead.
Square the shared transition at each step. In the exceptional range where
ordinary powers could underflow or overflow, each transition entry carries its
own binary exponent. Signed dot products use the existing exact product-sum
accumulator with a locally aligned exponent window; input/output roots are
restored only after the propagated product is formed. A computed zero or
nonfinite ordinary square is rechecked before it is treated as decay or
failure. Thus a three-state delay with representable input/output signals is
not lost simply because its intermediate matrix power is outside binary64.
When all exceptional power entries admit a safe common binary exponent,
ordinary mantissa matrix multiplication is used, with independently scaled
root columns and exact recomputation of cancelling, underflow-sensitive or
borderline-restored dot products. Widely separated product exponent groups
are handled by exact leading sums, with provably below-roundoff lower groups omitted only after a nonzero
leading sum. Connected exponent spans beyond the accumulator's safe 6000-bit
window, or unrepresentable propagated factors, explicitly fail.
This needs no inverse Gramian or positive-definite Cholesky assumption, and
avoids an n²-by-n² Stein system.
QR compression normally uses a common scale. When the dynamic range would put
represented entries into the squared-underflow range, it scales each state
column independently by exact powers of two and restores the original factor
row scales. For extreme within-column ranges, an exponent-aware Givens
fallback keeps tiny rotation coefficients separate from the trailing products,
so an unrepresentably small rotation can still have a representable cross term.
Normal rotation coefficients permit independent output screens and exact
binary lifting of tiny products before a subnormal result is rounded.

The cross product `Zo^T Zc` normally uses ordinary matrix multiplication.
For suspicious cancellations or exceptional product/output ranges, its affected
entries are recomputed by exact signed products of the represented root
entries and rounded once. Structural zero columns and disjoint support avoid
unnecessary recomputation; exactly diagonal or monomial factors have at most
one product per cross entry and bypass the dense multiply. The SVD, the
conservative numerical-rank threshold and the unresolved-cluster rule are
unchanged. This is a more accurate cross product of the computed roots, not
a certificate of the original Gramian factors or HSVs under ill-conditioned
state transformations.

For `Zo^T Zc = U diag(s) V^T`, let `L = Zc V_r diag(s_r^-1/2)` and
`R = diag(s_r^-1/2) U_r^T Zo^T`. The returned `lift` and `project` are
`L` and `R` respectively. The reduced realization is `(R A L, R B, C L, D)`.
In exact arithmetic for stable, separated balanced truncation, the transfer
error in the H-infinity norm is bounded by `2 * sum(s_i, i > r)` using one-based
indices. `error_bound` evaluates that expression, **not** a certified norm or
a bound on roundoff. For example, an exact minimal realization can have a zero
tail even when computed matrices differ in their last digits.

- Stability check: require `n * max(abs(A^k)) <= 32 * machine_epsilon`
  elementwise in the maximum, with at most 48 squarings. This bounds the
  Frobenius norm of the power and tests unexcited modes too. When computing
  Gramian factors, retain at least n samples before using this cutoff, unless
  the represented transition power is exactly zero. This prevents a change of state units
  from hiding a delayed input/output direction before it has propagated. It is
  not a componentwise accuracy guarantee for ill-conditioned systems. Repeat the check
  on the reduced transition. Marginal/unstable, extremely slow or badly scaled
  models can fail. Matrix-power decay in floating point is not an interval proof. For a real two-state matrix in its original represented coordinates, the strict Jury conditions `1-tr(A)+det(A)>0`, `1+tr(A)+det(A)>0`, `1-det(A)>0` are additionally required before any squaring or reduction stability check. A strict row/column contraction, structurally exact trace-zero/matching-product nilpotency, or conservative ordinary rounding enclosure resolves clear signs cheaply; ambiguous or exceptional-scale signs use exact signed dyadic accumulation of the original coefficients, not rounded trace/determinant values. This prevents a nearly defective non-Schur system from being classified as stable solely because rounded powers decay. The exact two-state screen never replaces or relaxes the existing numerical decay criterion, is not a robust stability margin certificate, and provides no additional spectral certificate for higher-order coupled matrices.
- Use only positive orders up to the number of HSVs exceeding
  `16 * n * machine_epsilon * sum_k(||Zc.row(k)||_2 * ||Zo.row(k)||_2)`.
  The row products bound the Frobenius norm of `abs(Zo)^T abs(Zc)`,
  retaining a cancellation-sensitive multiplication-error allowance without
  combining unrelated large state-unit scales. Do not split adjacent HSVs
  separated by at most that tolerance. This is a conservative numerical rank
  diagnostic rather than a certified rank; poorly conditioned state transformations
  may still require normalization before retrying.
  A purely static map has no admissible positive order: inspect its zero
  spectrum and retain `D`. The library requires nonempty state matrices.
- Invalid models and unsupported orders throw `std::invalid_argument`.
  Unresolved stability, nonfinite numerical results, and projection defects
  `||R L - I||_F > 1e-8` throw `std::runtime_error`.
- For n states, m inputs, p outputs and j doublings the dense work is
  O((j+1)n³ + (m+p)n²), with O(n² + (m+p)n) working storage excluding
  model and feedthrough copies. This is a dynamically allocating host-side
  algorithm, not a real-time or allocation-free embedded kernel.

## Verification and comparison

`tests/test_model_reduction.cpp` uses nonorthogonally transformed independent
channels with exact `s_i = |b_i c_i|/(1-a_i²)`, the finite impulse example,
direct unit-circle responses, reciprocal extreme state scales, tiny Givens
rotation products, scaled pure delays whose intermediate powers lie outside
binary64, mixed extreme dynamics, exact cancellation of oversized power
products, cancelling finite/overflowing Hankel cross products, subnormal
single and summed products, and singular, repeated, near-unit and unstable cases. No external solver is needed for these checks.

- [SLICOT AB09AD](https://www.slicot.org/objects/software/shared/doc/AB09AD.html)
  supports both time domains, automatic order selection and balancing-free
  variants. Here the order is explicit and never silently decreased.
- [python-control](https://python-control.readthedocs.io/en/latest/generated/control.balanced_reduction.html)
  also offers DC matching and separation of unstable modes; neither operation
  is part of this implementation.
- [pyMOR](https://docs.pymor.org/2026-1-0/tutorial_bt.html) demonstrates
  tolerance-based reduction, projection bases and approximation errors
  on a heat-equation model.
- [Tombs and Postlethwaite (1987)](https://doi.org/10.1080/00207178708933971)
  treat non-minimal systems; [Poloni (2020)](https://arxiv.org/abs/2005.08903)
  reviews the doubling principle. The implementation uses Eigen only.
- [Padhi et al. (2025 preprint)](https://arxiv.org/abs/2509.12393) explore
  data-driven quadrature for quadratic outputs. That is a different research
  problem; do not transfer the linear HSV bound to it.

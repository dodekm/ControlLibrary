# Discrete balanced truncation

For a strictly stable, sampled LTI model, decide which states matter to the
**input/output map** rather than just counting reachable and observable
directions. Use this dense, offline routine to reduce the cost of subsequent
simulation or design. It does not certify a controller or its closed loop.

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
Square the shared transition at each step. This needs no inverse Gramian or
positive-definite Cholesky assumption, and avoids an n²-by-n² Stein system.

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
  Frobenius norm of the power and tests unexcited modes too. Repeat the check
  on the reduced transition. Marginal/unstable, extremely slow or badly scaled
  models can fail. Matrix-power decay in floating point is not an interval proof.
- Use only positive orders up to the number of HSVs exceeding
  `16 * n * machine_epsilon * ||Zc||_F * ||Zo||_F`. Do not split adjacent
  HSVs separated by at most that tolerance. This conservative numerical rank
  depends on state scaling. Normalize poorly scaled states before retrying.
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
direct unit-circle responses, and singular, repeated, near-unit and unstable
cases. No external solver is needed for these checks.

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

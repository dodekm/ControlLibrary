# Fixed-interval Kalman smoothing

Use `smooth_rts` to reconstruct a completed experiment. A filter at node `k` uses
measurements through `k`. A smoothed estimate at `k` also uses the rest of the record;
it must not be used as if it were available online. For state constraints or nonlinear
trajectory fits use [moving-horizon estimation](moving-horizon-estimation.md) instead.

## Record the forward pass

Supply `T >= 1` successful `EstimatorResult` snapshots and exactly `T-1` intervals in
chronological order. Snapshot `k` is the filtered state after all corrections at node
`k`. If a sample is missing, keep the prediction for that node. Each `RtsInterval`
describes the transition **out of** its node, including the known input:

\[
x_{k+1}=F_k x_k+b_k+w_k,\qquad w_k\sim\mathcal N(0,Q_k).
\]

The state dimension is fixed; matrices and offsets may change at every interval.
Use discrete process covariances, not continuous spectral densities. The model
assumes linear Gaussian measurements, an independent Gaussian initial state and
mutually independent white process and measurement noises. Provide `B*u[k]` as
the offset for held inputs. If the offset is empty it is zero.

```cpp
#include <control_library/kalman_smoother.hpp>
#include <cmath>

int main() {
    using namespace control_library;
    // x0 ~ N(0,1); x1 = x0 + 2 + w, Var(w) = 1.
    // Observing y1 = 5 with unit noise variance gives x1|y1 ~ N(4,2/3).
    const EstimatorResult x0{Vector::Zero(1), Matrix::Ones(1, 1),
                             NumericalStatus::success, {}};
    const EstimatorResult x1{Vector::Constant(1, 4.0), Matrix::Constant(1, 1, 2.0 / 3.0),
                             NumericalStatus::success, {}};
    const RtsInterval link{Matrix::Ones(1, 1), Matrix::Ones(1, 1), Vector::Constant(1, 2.0)};
    const auto result = smooth_rts({x0, x1}, {link});
    if (!result.complete()) {
        return 1;
    }
    const auto& first = result.smoothed.front();
    return std::abs(first.state(0) - 1.0) < 1e-12 &&
                   std::abs(first.covariance(0, 0) - 2.0 / 3.0) < 1e-12 &&
                   std::abs(result.lag_one_covariances[0](0, 0) - 1.0 / 3.0) < 1e-12
               ? 0
               : 2;
}
```

With `KalmanFilter`, save the result of `correct` when available and the result of
`predict` when no correction follows. Do not save an unsuccessful result or append
both moments as separate timestamps. The pass never mutates the filter or the input.

## Backward pass and diagnostics

With filtered moments \((m_k,P_k)\), the last smoothed moment equals the last
filtered moment. At each earlier interval the pass recomputes the forecast
\(a=F_k m_k+b_k,\ V=F_kP_kF_k^\top+Q_k\). Solve \(V G_k^\top=F_kP_k\)
by a diagonally equilibrated Cholesky solve, or by direct division for an exactly
diagonal forecast. No explicit matrix inverse is formed. Defining \(L=I-G_kF_k\),

\[
m_k^s=m_k+G_k(m_{k+1}^s-a),\qquad C_k=G_kP_{k+1}^s,\qquad
P_k^s=L P_k L^\top + G_k Q_k G_k^\top + C_k G_k^\top.
\]

This conditional covariance form avoids subtracting two nearly equal variances.
When \(Q_k=0\) and \(V\) is positive definite, the first two terms vanish exactly.
`lag_one_covariances[k]` is \(C_k=\mathrm{Cov}(x_k,x_{k+1}\mid y)\), not its
transpose and not the raw moment. To form the latter for identification, add
\(m_k^s(m_{k+1}^s)^\top\). With dense dimension \(n\), the serial pass takes
\(O(Tn^3)\) work, \(O(Tn^2)\) output and \(O(n^2)\) temporary storage. This is a
dynamic-memory offline routine, not a constant-memory real-time filter.

Malformed shapes, nonfinite inputs, unsuccessful forward estimates or invalid
covariances throw `std::invalid_argument`. Filtered and process covariances may
be semidefinite. Forecasts must be positive definite: a nonpositive variance,
failed factorization or normalized squared Cholesky pivot at most
\(64n\epsilon_{\rm double}\) fails rather than adding arbitrary noise. The pass
also checks \(V-P_{k+1}\succeq 0\) with minimum eigenvalue tolerance `-1e-10`
after scaling by forecast standard deviations. This necessary check cannot
identify a wrong input offset or prove that snapshots came from the same model.
A numerical failure returns `numerical_failure`, a zero-based `failed_interval`,
a message and no partial estimates. Inspect `complete()` before indexing.

## Verification and comparison

`tests/test_kalman_smoother.cpp` builds a joint ten-dimensional Gaussian from
independent initial and process noises. It conditions on observed prefixes to
obtain forward snapshots, then on all observations for an independent reference.
The test compares every mean, marginal covariance and oriented neighbor block,
including a missing sample and changing dynamics. Separate cases cover very
different units, small process noise, singular forecasts and inconsistent records.

- [Särkkä and Svensson, *Bayesian Filtering and Smoothing*, 2nd ed., section 12.2](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf#page=285)
  describes the linear Gaussian fixed-interval solution.
- [FilterPy](https://filterpy.readthedocs.io/en/latest/kalman/KalmanFilter.html#filterpy.kalman.KalmanFilter.rts_smoother)
  accepts filtered moments and time-varying transition/noise matrices. Here each
  link also carries the affine offset and the output includes centered lag blocks.
- [Dynamax](https://probml.github.io/dynamax/_modules/dynamax/linear_gaussian_ssm/inference.html)
  documents a cross product in its smoothed posterior. Use the conversion above
  before comparing it with a centered covariance.
- [Särkkä and García-Fernández, *Temporal Parallelization of Bayesian Smoothers*](https://arxiv.org/abs/1905.13002)
  develop a parallel scan alternative. This implementation uses a serial recursion,
  with no accelerator dependency or claim of parallel speedup.

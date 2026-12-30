# Delayed multi-input ARX identification

Use `<control_library/arx.hpp>` when the experiment provides uniformly sampled
input and output records, but no mechanistic state equations. For a known
nonlinear structure, use [sampled output sensitivities](dynamic-identification.md)
instead. The ARX fit minimizes one-step equation error, not free-run output error.

## Model and time alignment

For one output, input channels `j`, and integer sample index `k`:

```text
y[k] = sum(i=1..na) a[i] y[k-i]
     + sum(j) sum(l=0..nb[j]-1) b[j,l] u[j,k-d[j]-l] + e[k]
```

The coefficient vector starts with `a[1] ... a[na]`, then the taps in each input
row, newest first. The denominator in backward-shift notation is
`1 - a[1] q^-1 - ... - a[na] q^-na`. Each `ArxInput` specifies **{taps, delay}**.
A delay of zero uses the current input. A delay of one first uses the previous
input. Align recorded inputs with their application times before fitting;
data indexed by the end of a hold interval may already encode the delay.
Input matrix columns are samples, rows are channels. `sample_time` is in seconds;
the API cannot test uniform spacing from the arrays alone.

The first usable index is `H = max(na, max_j(d[j] + nb[j] - 1))`. The fit and
both forecasts return only the `N-H` scored samples. No padding or implicit
intercept is added. Use deviation variables around a fixed operating point,
and apply training offsets and scales unchanged to the validation record.
Never concatenate disjoint runs into one record: lags would cross the join.

An observation whose complete regressor row is exactly zero contributes the
constant squared response to the least-squares objective, irrespective of
regularization. Both the tall QR and direct (including short/wide) SVD paths
exclude that response from the coefficient projection before rounded basis
multiplication. The row still appears in the original-unit residual; the
regressor, singular values, rank and rank-deficiency status are unchanged.
No near-zero regressor or nonzero coefficient direction is discarded. A
measured response still contributes to subsequent lagged-output regressors
where applicable; only its own constant objective term is excluded from the
right-hand-side projection.

## Fit on one run and validate on a different run

```cpp
#include <control_library/arx.hpp>
#include <cmath>
#include <stdexcept>

using namespace control_library;

DiscreteStateSpace identify(const Matrix& train_u, const Vector& train_y,
                            const Matrix& test_u, const Vector& test_y,
                            double& one_step_rms, double& free_run_rms) {
    // Two output lags. Two current/previous taps on input 0;
    // two taps at lags 3 and 4 on input 1. Sampling at 40 Hz.
    const ArxStructure order{2, {{2, 0}, {2, 3}}, 0.025};
    const auto fit = fit_arx(order, train_u, train_y, {1e-6});
    if (!fit.complete() || !fit.full_column_rank())
        throw std::runtime_error("Review excitation and model order");
    const auto one = predict_arx_one_step(fit.model, test_u, test_y);
    const auto sim = simulate_arx(fit.model, test_u, test_y.head(fit.history));
    const auto target = test_y.tail(sim.size());
    const double n = static_cast<double>(sim.size());
    one_step_rms = (target - one).stableNorm() / std::sqrt(n);
    free_run_rms = (target - sim).stableNorm() / std::sqrt(n);
    return arx_state_space(fit.model);
}
```

`predict_arx_one_step` uses each new measured output in subsequent forecasts.
`simulate_arx` accepts **exactly** the initial `H` outputs; all later feedback is
recursive. Both predictors keep the lag chronology above. Ordinary samples use the
ordered binary64 reduction; if the sum is small relative to its products, a
nonzero product is subnormal or rounds to zero, or intermediate/final range is at
risk, an exact-product signed reduction is used and rounded once. This can
retain a finite tail such as `2^53 + 1 - 2^53 = 1` or a finite sum of individually
overflowing products. It is not a guarantee of correctly rounded ordinary
samples, and a truly out-of-range sample still raises `std::runtime_error`.
Recursive feedback uses the resulting binary64 predictions.
The two errors can therefore differ considerably. A strong one-step
score does not establish a stable simulation. Compare models on the same
time interval, excluding a common warm-up when orders differ. Select delays,
orders and ridge on validation data, then report results on untouched runs.
The [statistics](statistics.md) residual autocorrelation tools can help
diagnose remaining dynamics.

## What the diagnostics mean

* For `p = na + sum(nb)` parameters and `m = N-H` samples, the dense design
  `X` has shape `m x p`. A thin Jacobi SVD solves the problem without forming
  normal equations. Cost is approximately `O(m p min(m,p))` arithmetic and
  `O(m p)` workspace; direct prediction uses `O(m p)` arithmetic plus input
  validation, without materializing another regression matrix.
* The objective is `||y[H:] - X c||^2 + ridge ||c||^2`, **not** divided by
  `m`. Ridge is nonnegative, unit-sensitive and penalizes every coefficient.
  The reported residual is measured output minus the same guarded one-step
  prediction in output units, without regularization rows. This safeguards
  the diagnostic, not arbitrarily ill-conditioned identification. If an
  otherwise completed decomposition and nonzero column magnitudes both indicate
  a relative spread below `2^-511`, a tall or square design with at most one
  nonzero entry per row can recover its independent weak singular directions
  from scaled raw column square sums. Each retained coefficient uses its
  original scalar objective, including ridge in physical units; neighboring
  binary64 midpoint comparisons certify each norm and coefficient using exact
  represented products. The existing
  represented cutoff still determines raw rank. Overlapping columns and the
  underdetermined path retain the ordinary SVD/QR algorithm; this is not a
  general extreme-conditioning guarantee.
* `rank` counts raw singular values strictly above
  `relative_rank_tolerance * sigma_max`. The tolerance is in `[0,1)`.
  At zero ridge, unresolved directions are discarded. A deficient design
  returns a diagnostic minimum-norm fit and `numerical_failure`. A positive
  ridge uses the spectral filter `sigma / (sigma^2 + ridge)` on all modes.
  It can complete despite rank deficiency, but **does not restore excitation**.
  Inspect `full_column_rank()` and the singular spectrum independently.
* Full column rank concerns this finite record and model order only. It
  does not establish a correct noise model, persistent excitation for every
  order, consistency under feedback, stability, or causal identification.
  Colored disturbances and noisy output lags can bias the fitted dynamics.
* `arx_state_space` produces a zero-initial-state equivalent discrete model for
  [analysis](architecture.md), not the internal state of a running experiment.
  It uses a transposed companion with `max(1,H)` states and keeps any direct
  term in `D`. Each entry of `B` combines the lag coefficient and the direct
  product using fused multiply-add, so intermediate overflow or rounding need
  not lose a representable entry. This does not guarantee that all internal
  states or later matrix-vector operations are representable. The static case
  uses one dummy state. The realization is not
  guaranteed minimal; the default limit of 256 states bounds the state order,
  not total memory. These dense, dynamically allocated routines are not a
  fixed-memory real-time estimator.
* Invalid dimensions, lags, options, inputs or state budgets raise
  `std::invalid_argument`. Nonfinite computed results raise `std::runtime_error`.

## Comparison and checks

[ControlSystemIdentification.jl](https://baggepinnen.github.io/ControlSystemIdentification.jl/stable/api/)
supports per-input delay and L2-regularized MISO ARX, plus multi-record
estimation and alternative estimators outside this implementation.
[MathWorks ARX](https://www.mathworks.com/help/ident/ref/arx.html) also
covers multiple outputs and richer regularization. [SysIdentPy](https://sysidentpy.org/getting-started/quickstart-guide/)
distinguishes one-step from free-run evaluation and supports nonlinear
structure selection ([Lacerda et al., JOSS](https://joss.theoj.org/papers/10.21105/joss.02384)).
Those are capability comparisons, not speed or accuracy rankings.
Finite-sample ARX guarantees require additional assumptions about data
collection and dynamics; see [Lale et al.](https://arxiv.org/abs/2108.11959).
This implementation does not compute those bounds.

The deterministic tests (`tests/test_arx.cpp` in the source distribution) generate training chirps
and a separate pulse experiment by convolving the input with an analytic
two-pole response. They check parameter signs, one-step and recursive
predictions, the state-space output from rest, a corrupted observation,
collinear input channels, closed-form ridge cases, and cancellation, overflow
and subnormal product identities in both forecast modes and the realization.
These are synthetic
numerical checks, not real-plant validation.

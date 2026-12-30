# Sampled SISO Smith delay predictor

`control_library/smith_delay_predictor.hpp` adds a stateful, integer-output-delay Smith feedback predictor for a supplied strictly proper sampled SISO nominal model. It is an online mathematical component, distinct from the existing static IMC/SIMC time-delay PI/PID tuning rules, full-state feedback, and predictive optimization methods. It does not choose controller gains or identify a delay.

## Model and clock convention

Supply the nominal undelayed discrete model

```
x_m[k+1] = A*x_m[k] + B*u_applied[k]
y_m[k]   = C*x_m[k]
```

using `DiscreteStateSpace`, with finite square `A` (positive order), one-column `B`, one-row `C`, scalar `D` exactly zero and a positive finite sampling period. Choose the integer output delay `d` in complete sample periods. The predictor does not discretize the model or approximate fractional delays. It uses the library's existing sampled model *data type*, without an external solver, callback, or direct-feedthrough evaluation. A nominal model may be unstable mathematically; accepting it as a valid shape and finite model does not certify its suitability.

At sample `k`, the Smith compensated feedback is

```
y_feedback[k] = y_measured[k] + y_m[k] - y_m[k-d].
```

A model-consistent delayed measurement equal to the represented delayed nominal output cancels its discrepancy and gives the **current** nominal output numerically. For nonzero delay, an exact zero sum is returned as positive zero, so a rounded negative-zero nominal output need not be reproduced bit for bit; zero delay preserves the supplied measurement's bit pattern, including signed zero. In real arithmetic this is the classic Smith predictor separation for an output-delay model. In this implementation the arithmetic guarantee is only the represented recurrence described below. An actual sensor disturbance, noise, wrong model, incorrect delay, or inconsistent initialization remains as the discrepancy; it is not magically converted into an actual delay-free measurement. A pure input-delay LTI model can be treated as an output-delay form only with consistent past inputs/state/outputs and equivalent model assumptions; this API explicitly defines the output-delay convention. No model inversion, gain design, stabilizing filter, nominal delay cancellation proof for arbitrary models, or robust stability margin is provided.

## Explicit synchronous use

1. Initialize `SmithDelayPredictor` with the nominal state at sample zero and exactly `d` prior nominal output values, in chronological order `y_m[-d], ..., y_m[-1]`, oldest first. The history is not the measured history unless justified by your model. Caller-supplied values must be finite. `constant_prehistory()` explicitly assumes that all prior nominal outputs equal the nominal output at the supplied initial state; this is a convention, not a reconstruction of past states or a proof of equilibrium.
2. At the current sample call `feedback(measured_output)` to obtain the corrected scalar signal and model diagnostics. It is a read: repeated feedback evaluations at this sample do not consume history or change model memory.
3. Evaluate the external controller with the corrected feedback. Determine the actual applied input after any caller-managed saturation, limiter, constraints or other actuation handling. Call `advance(actual_applied_input)` exactly once for the interval from this sample to the next. The nominal model is propagated with that value, not with a hidden controller request or a stale previous command.
4. After the accepted update, the current nominal output is appended to the fixed-size delay ring and state/output/index advance by one. At the new sample the oldest ring value is exactly the previous chronological nominal output `d` samples old. Delay zero requires an empty history; `feedback()` returns the supplied measurement unchanged in that case, even if the diagnostic discrepancy overflows.

This split interface avoids an algebraic loop from a direct term (which is deliberately excluded) and distinguishes reading a feedback signal from committing one accepted actuator/model timing interval. The caller must enforce the configured clock and align measurements and actual inputs; no asynchronous scheduling or missed-sample inference is performed. The sample index begins at zero on initialization/reset and counts successful model advances only. Nominal period is metadata; no elapsed time multiplication or period resampling occurs inside the recurrence.

## Academic thermal example

A normalized scalar sampled teaching model can use `x_m[k+1]=0.5*x_m[k]+0.5*u[k]`, `y_m[k]=x_m[k]`, with an output delay of two samples. Start at state zero and nominal previous output history `[0,0]`. This small model illustrates the arithmetic and chronology of a delayed thermal measurement, with no hardware/real-process commissioning assumption.

```cpp
#include <control_library/smith_delay_predictor.hpp>
using namespace control_library;

DiscreteStateSpace nominal;
nominal.A = Matrix::Constant(1,1,.5);
nominal.B = Matrix::Constant(1,1,.5);
nominal.C = Matrix::Ones(1,1);
nominal.D = Matrix::Zero(1,1);
nominal.sample_time = .125;
SmithDelayPredictorOptions options;
options.delay_samples = 2;
SmithDelayPredictor predictor(nominal,Vector::Zero(1),Vector::Zero(2),options);

const auto f0 = predictor.feedback(0.); // corrected 0 at k=0
predictor.advance(1.);                 // interval k=0 -> k=1, actual input 1
const auto f1 = predictor.feedback(0.); // delayed nominal 0, corrected current .5
predictor.advance(1.);
const auto f2 = predictor.feedback(0.); // delayed nominal 0, corrected current .75
```

For this particular model and exact applied input sequence, represented current outputs are `0, .5, .75, .875, .9375, ...`; delayed outputs are `0, 0, 0, .5, .75, ...`. A matched delayed measurement reproduces the current nominal value. If measurement at sample 3 is `.625` rather than the nominal delayed `.5`, the discrepancy is `.125`, so corrected feedback is `1.0` instead of nominal `.875`. Thus even this nominally simple delayed example demonstrates why the predicted signal is not an actual recovered physical delay-free measurement under a mismatch.

Use the output in a separately chosen controller (for example a sampled PI or PID designed for a suitable nominal undelayed process). The predictor neither computes the controller action nor promises closed-loop stability; verify controller design and any delay/model mismatch before use in a physical system.

## Numerical contract

- `advance()` evaluates each state row `sum_j A_ij*x_j + B_i*u` as an exact signed sum of **represented** binary64 products before one nearest-even rounding. The resulting represented state is the input to the next model transition; no retained real-valued hidden residual guarantees exact long-term real model simulation.
- The nominal output is evaluated similarly from the candidate **represented** state, and must itself be finite. It is cached at initialization or accepted advance and stored in represented form in the delay ring. This preserves current/delayed model comparison consistency. A finite next state whose nominal output rounds out of range is also rejected.
- The three feedback scalar contributions are accumulated in exact signed form before final nearest rounding, not through a rounded difference or rounded intermediate sum. For example, with current and delayed nominal outputs equal to `M=max_double` and measured output `1`, the corrected feedback is exactly `1`; `(measurement + current) - delayed` would commonly lose the unit. With `current=delayed=-M` and measurement `M`, corrected feedback is `M` while the rounded diagnostic discrepancy is positive infinity. The diagnostic is allowed to be infinite on a successful feedback call.
- The fixed signed accumulator preserves cancellations of individual products outside ordinary range and aggregates tiny products that would separately underflow. A genuinely nonrepresentable required output or next state after correct rounding throws `std::overflow_error`; no partially updated observable state or history is exposed. `feedback()` is always const. Reset validates the candidate state/output/history before replacing memory. A failed advance leaves state, nominal output, ring and index unchanged; an internal scratch vector can be overwritten and safely reused without changing observable state.
- State, history, transition coefficients, input and measured output must be finite. Zero delay and empty history are valid. Nonzero `D` (including a subnormal value) and invalid shapes/periods throw `std::invalid_argument`. Size caps are checked before copying model data or allocating the delay ring; an index or byte-count overflow or exceeded cap throws `std::length_error`. Caps do not guarantee successful allocation. `advance()` also rejects a sample-index overflow.
- Supported arithmetic is strict ordinary nontrapping IEEE binary64 with detected FE_TONEAREST and gradual underflow. Guard probes denormal input, tiny exact and inexact output, midpoint tie and nearby rounding; results are materialized before restoring standard flags. Detected unsupported arithmetic throws without changing model/history or forcing ambient mode. Normal numerical work can raise flags. No universal detection claim for implementation-specific incoherent or trapping environments.

One model copy, current state, equally sized reusable initialized workspace, and `d` stored outputs are retained. `feedback()` uses a fixed number of scalar accumulator operations independent of model order and delay length. `advance()` uses O(n²) original model products, O(n) candidate output products and constant ring update; it does not shift the history or allocate a matrix per step. Reset copies state/history transactionally. This is a work/storage description, not a measured runtime or guaranteed scheduling deadline. Ordinary copies own independent memory. As with other sampled stateful algorithms, external synchronization is needed for simultaneous calls; moved-from objects are not usable for prediction.

## Verification scope

Focused tests use independent exact dyadic state-row/output calculations and full-history chronological reference, contrasted with a finite ring mirror. They cover matched and mismatched measurements, initial nonconstant history, wrap/reset/copy, zero delay and signed measurement zero, subnormal and overflowing original product cancellations, hidden small feedback tails, finite feedback despite an infinite discrepancy, rejected feedback/state/output, and immutable observable state after failed calls. Model shapes, size caps and ordinary detected arithmetic domains are tested. Exact mathematical/source-reference evidence is independent from actual native compiler/run or full installed-library validation.

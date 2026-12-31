# Fixed-size Eigen discrete LQR backward step (Arduino profile)

This source proposal extends the genuine Eigen fixed-size discrete modeling interface with **one** backward step of finite-horizon, unconstrained, discrete-time linear quadratic regulation. It uses actual Eigen fixed-size `Matrix<Real,Rows,Cols>`, LDLT and LLT, with the same `u=-K*x` sign as the desktop API. No alternative matrix implementation is introduced. The desktop `finite_horizon_dlqr`, `finite_horizon_tracking_lqr`, `dlqr` and `care` methods remain unchanged.

## Mathematical convention

Given a validated discrete model (x_+=Ax+Bu), a nonnegative quadratic state cost (Q), positive definite input cost (R), and next-stage value (P_+) assumed positive semidefinite, minimize
`x^T Q x + u^T R u + x_+^T P_+ x_+`. The step computes

- `S = R + B^T P_+ B`, `T = B^T P_+ A`;
- `S K = T` by Eigen LLT; choose `u=-K*x`;
- `P = Q + (A-BK)^T P_+ (A-BK) + K^T R K`.

When the policy equation holds exactly, the final expression is the Riccati Schur complement `Q + A^T P_+ A - T^T S^(-1) T`. It evaluates the attained quadratic cost without direct subtraction of the policy term. A positive control cost makes the exact solution unique when the other mathematical assumptions hold. No stability claim is made for a single finite-horizon stage.

The result reports the *native rounded* residual of the represented policy equation:
`maxabs(S*K - T) / max(maxabs(S*K), maxabs(T))`. The two matrices both zero yield zero by convention. This is neither an exact residual certificate nor a bound on the error in K or P. A finite, nonnegative tolerance is explicit; a finite negative value selects `64 * epsilon(Real) * max(States, Inputs)`. Equality is accepted.

## Example

```cpp
#include <ControlLibraryEigen.h>
#include <control_library/arduino/fixed_lqr_step.hpp>
using namespace control_library::arduino_profile;

FixedDiscreteStateSpace<float,1,1,1> model;
model.sample_time = 0.1f;
model.A(0,0) = 1.0f;
model.B(0,0) = 1.0f;
Eigen::Matrix<float,1,1> Q, R, terminal;
Q(0,0) = R(0,0) = terminal(0,0) = 1.0f;
FixedLqrStepResult<float,1,1> step;
auto status = fixed_lqr_backward_step(model, Q, R, terminal, -1.0f, step);
// On success, K is approximately 0.5 and P is approximately 1.5.
```

For a time-invariant model, the caller can then pass `step.value` as `Pnext` in another backward step, including when `step` is the output object. This intentional alias is safe because all candidate fields are computed independently before output publication. On failure, gain, value and diagnostics are unchanged. Repeating backward steps retains only the current value and earliest computed gain; it does not store a trajectory or gain schedule. A zero-input model uses an actual Eigen 0-by-n gain and 0-by-0 input weight, no empty factorization, and `P = Q + A^T P_+ A` with residual zero.

## Numerical and portability boundaries

- Validate the complete model, including its positive nominal period and finite C/D even when they are not used in the stage cost.
- Costs must be finite and symmetric in represented values; state-cost diagonal entries must be nonnegative and input-cost diagonal entries positive. Native Eigen LDLT signs, finite factor coefficients and positive LLT diagonal checks add numerical acceptance gates. They do **not** certify exact PSD/SPD for all floating-point inputs.
- Nonfinite computed products, a failed factorization, failed rounded residual check or rejected numerical value returns a numerical failure status. Finite cancellation, underflow, loss of a tiny term and ill-conditioning may remain unresolved even when native arithmetic returns finite values; there is no exceptional-range replay, exact coefficient certificate, or general monotonicity promise.
- Native float or double is used throughout. On AVR stock toolchains, double may also be binary32. Actual Eigen module availability, dimensions, intermediate and object sizes, Flash/SRAM/stack, execution time, compiler math options and runtime data determine feasibility. There is no board-family or arbitrary dimension cap. This method has several local fixed-size Eigen matrices and temporary factorization storage: the caller must measure target stack/peak memory, not just global object bytes.
- This is a pure-regulation stage only; cross weights, state/input reference, affine terms, active constraints, full-sequence storage and desktop exceptional-range/scaled certification are not duplicated. Use the existing desktop implementation when its complete dynamic interface and stronger numerical policies are needed.
- Cholesky is a genuine upstream Eigen module beyond Core/LU. The source hides/restores Arduino macros during its module parse. The common module gateway is a separate pending integration and can replace these private balanced guards only after exact verification. No physical actuator example is supplied.

## Evidence scope

Source-only work. The exact rational reference checks the mathematics (completed-square vs Schur complement, policy equation, unique optimum, autonomous case and backward chronology) and the C++ test specifies native acceptance cases for binary32/64 scalars. It is not a native floating-point execution, performance benchmark, resource measurement, firmware upload, or board runtime test. Check the actual V4/modern provider and the Cholesky module gateway before claiming target support.

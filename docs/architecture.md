# Framework contracts

Public headers live under `control_library/`. Individual headers keep dependencies local. The umbrella header `control_library/control_library.hpp` makes every module available. Models, design results, trajectories, and solver state own their data. Eigen vectors and matrices remain available directly for numerical work.

| Operation | Representation and result |
| --- | --- |
| Define a plant | Use the continuous or discrete state-space type for linear models, or supply nonlinear dynamics and measurements as callbacks with declared dimensions. |
| Derive a design model | `linearize` returns the perturbation model and operating-point values. Timed models expose separate derivatives for state, input, and parameters. Analytical, automatic, and central-difference derivatives use the same timed operating point. `discretize_zoh` assumes a held input. Discretize continuous process noise and quadratic costs explicitly when they belong to the estimation or design problem. |
| Design feedback | State feedback uses `u = -Kx`. Affine tracking uses `u = -K[k]x - feedforward[k]`. The dynamic H-infinity controller includes the feedback sign and connects as `u = K(s)y`. Finite-horizon quantities are ordered by stage. |
| Compose linear systems | Use cascade, parallel sum, or well-posed negative feedback in a common time domain. Discrete interconnections require compatible sample periods. |
| Estimate states or parameters | Prediction and correction are separate operations. The continuous-discrete EKF advances to a timestamp and reuses the timed model and Jacobian interfaces. Estimators own their covariance and estimate. Robust batch fitting reuses the least-squares problem, and recursive regression takes a new regressor and observation at each update. |
| Solve an optimization problem | Pass residuals and optional Jacobians to nonlinear least squares, or use a prepared box quadratic solver for repeated problems with the same Hessian and bounds. MPC prepares the prediction model once and returns a trajectory and convergence diagnostics for each call. Direct shooting uses nonlinear state transitions, user-provided cost derivatives, and a discrete adjoint for finite-horizon planning. |
| Simulate a sampled system | The measurement at a sample uses the preceding held input, the estimator corrects, the controller evaluates, the new input is held over one plant step, and the estimator predicts with the input actually applied. |
| Model a robot or actuator | The serial-chain geometry supplies the frame and joint conventions for kinematics and rigid dynamics. A scalar-generic actuator model can be used independently or included in a plant callback for simulation and differentiation. |

Constrained multiple shooting fixes the initial state and enforces the transition between shooting nodes. Continuous-time NMPC obtains a sampled transition by integrating each held-input interval together with its cost and derivatives. Eligible long-horizon problems use stage-local QP structure. Moving-horizon estimation uses an arrival distribution and process-noise covariance to estimate the states jointly. Both expose solver status and physical residuals. Iterative LQR uses a Riccati recursion for unconstrained control. Explicit and online linear MPC share the same prediction cost. [Continuous NMPC](continuous-nmpc.md) · [Constrained nonlinear optimal control](nonlinear-optimal-control.md)

Continuous stability uses the open left half-plane and discrete stability the open unit disk with the analysis routine's stated tolerance. Frequency responses use angular frequency in rad/s for both time domains, with discrete models evaluated at the corresponding unit-circle point. State and output coordinates should be consistent across models and measurements. Apply the operating point offsets when a perturbation model and a physical state use different coordinates.

Malformed dimensions or invalid options raise exceptions. Iterative and stateful algorithms expose their termination status. A trajectory returned at the iteration limit remains available for diagnosis. Real-time NMPC can accept a sampled-feasible candidate at that limit through an explicit acceptance policy. Continuous NMPC also applies any requested interior probes before committing a command and warm start. Applications own the fallback when the result contains no command.

The condensed linear MPC constructor caches the Hessian, spectral step size, and state-to-gradient map. Prepared sparse QP and structured shooting expose separate paths for larger structured problems. Recursive least squares uses a rank-structured covariance update. Direct shooting obtains the gradient with a forward trajectory pass and a backward adjoint pass. Keep separate controller and estimator objects for independent runs, and synchronize concurrent access to shared mutable objects.

Robust synthesis checks the recovered controller in the original closed-loop coordinates. The result carries the certificate and the solver status separately. Frequency analysis reports sampled loop measures. Use a strict bounded-real check with a supplied storage for an all-frequency robustness claim. [Robust control workflow](robust-control-workflow.md)

When embedded with `add_subdirectory`, the library does not register its tests, benchmark targets or CPack configuration into the parent. Examples are off by default in that mode. The shared target remains `ControlLibrary::ControlLibrary` for both an embedded and an installed package.

See the [numerical and integration audit](audit-2026-12-13.md) for numerical limits and regression evidence.

The [second audit](audit-2026-12-13-round2.md) covers scaled Kalman, LQR and regression cases, Welch analysis, interconnections, and source packaging.

The [third audit](audit-2026-12-13-round3.md) covers algorithmic complexity and microcontroller builds. The [STM32](stm32.md) and [ESP32](esp32.md) guides distinguish library builds, firmware links, and runtime validation.

The [ecosystem comparison](ecosystem-2026-12.md) explains the new independent design, identification and solver components and their limits. The thermal reduction and smoothing example composes existing Kalman filtering with online and offline estimation, rather than coupling the standalone modules.

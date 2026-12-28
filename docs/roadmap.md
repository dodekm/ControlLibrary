# Scope and verification

| Feature family | Public headers and methods | Reproducible coverage |
| --- | --- | --- |
| Modeling and analysis | `modeling.hpp`, `analysis.hpp`, and `simulation.hpp`. Continuous and discrete linear and nonlinear models, RK4 and adaptive Fehlberg integration, operating-point linearization, zero-order hold, exact noise and cost discretization, interconnections, stability, ranks, and frequency response. | `modeling`, `discretization`, `interconnections`, and `optimization` CTest cases. The pendulum runs the sampled control and estimation workflow. |
| State and parameter estimation | `estimation.hpp` provides discrete Luenberger, Kalman, and extended Kalman estimation. `optimization.hpp` provides batch, weighted, recursive, and nonlinear least squares. | `optimal` and `optimization` CTest cases. The identification example compares offline and online regression. |
| Control design | `optimal.hpp` provides continuous and discrete algebraic Riccati methods and finite-horizon continuous and discrete linear-quadratic design. `controllers.hpp` supplies classical, adaptive, and sliding-mode controllers. | `optimal` and `controllers` CTest cases. Riccati tests examine the equation and the stabilizing branch. |
| Numerical and trajectory optimization | `optimization.hpp` and `mpc.hpp` provide box quadratic optimization and constrained linear predictive feedback. `trajectory_optimization.hpp` provides nonlinear finite-horizon direct shooting with actuator bounds. | `optimization` and `trajectory_optimization` CTest cases, the pendulum comparison, and the nonlinear trajectory example. |
| Robotics | `robotics.hpp` provides serial-chain forward kinematics, a frame-explicit geometric Jacobian, and local pose inverse kinematics. | `robotics` CTest case and an inverse-kinematics example built against the public API. |
| Distribution | CMake exports `ControlLibrary::ControlLibrary` and locates Eigen for consumers. CI checks the installed package on supported platform jobs. | The downstream CMake consumer builds and runs the installed pendulum source. CPack creates source and binary archives. |

See the [framework contracts](architecture.md), [modeling](modeling.md), [optimal design and estimation](optimal-estimation.md), [discretization](discretization.md), [interconnections](interconnections.md), [optimization](optimization.md), [trajectory optimization](trajectory-optimization.md), and [robotics](robotics.md) notes for numerical and domain details. Supported scope evolves by adding an independently verifiable case and a public API exercise for each new problem class.

## 0.2 extension

| Added capability | Public headers | Verification |
| --- | --- | --- |
| Shared differentiation and linearization | [Derivatives](differentiation.md) in `differentiation.hpp` and `differentiable_models.hpp`. | Analytical rotating and time-dependent maps, parameter block conventions, and scaled perturbation tests. |
| Timed integration | [ODE solvers](ode.md) in `ode.hpp`. | Explicit and stiff integration, requested samples, terminal event order, and mixed-scale state and time tests. |
| DARE and time-varying LQ | [Optimal design](optimal-estimation.md) in `optimal.hpp`. | Scalar and MIMO Riccati cases, stabilizing checks, and affine tracking against an independent control calculation. |
| Continuous-discrete EKF | [Timed estimation](continuous-discrete-ekf.md) in `continuous_discrete_ekf.hpp`. | Exact sampled scalar filter, Gaussian innovation statistics, transactional failure, and timed robot encoder corrections. |
| Statistics and robust fitting | [Statistics](statistics.md) and [robust least squares](robust-least-squares.md). | Correlated Gaussian data, streaming moments, residual tests, Huber estimate, scale-aware rank, and held-out predictions. |
| Rigid dynamics and motors | [Rigid body dynamics](rigid-body-dynamics.md) and [mechatronics examples](mechatronics.md). | Analytical one-link and two-link equations, forward/inverse round trip, motor-driven robot tracking and identification, and a second-domain thermal example. |
| Constrained nonlinear MPC | `multiple_shooting.hpp` and [continuous NMPC](continuous-nmpc.md) in `continuous_nmpc.hpp`. | Structured SQP, one-update operation, active and infeasible constraints, integration refinement, and rejection of a between-node violation. |
| Robust predictive control | [Scenario NMPC](scenario-nmpc.md) and [nonlinear tube MPC](nonlinear-tube-mpc.md). | Analytical causal recourse, disturbed sampled trajectories, and recovery after rejected updates. |
| Robust synthesis and frequency analysis | `robust_state_feedback.hpp`, `robust_output_feedback.hpp`, and `frequency_robustness.hpp`. [Robust control workflow](robust-control-workflow.md) | Physical bounded-real and Gramian checks, independent scalar and MIMO optima, continuous and discrete frequency references, and a runnable servo design. |

The [benchmark notes](benchmarks.md) describe accuracy and computational-cost measurements. The exported CMake package installs the new headers, method documentation, and examples.

The [cross-domain assessment](extension-assessment.md) compares the numerical and control workflows with established libraries. The [NMPC verification report](nmpc-robust-validation.md) records the current integration and structured-solver cases.

## Control, estimation and optimization priorities

The [December ecosystem comparison](ecosystem-2026-12.md) benchmarks feature coverage
against specialist open-source and scientific projects. The delivered scope adds exact
sampled-data LQR and discrete LQI, constrained equilibrium target selection, RTS
smoothing, stable discrete balanced reduction, delayed ARX, prepared sparse convex QP,
and matrix-free preconditioned CG. Use the optional SciPy harness for independent
accuracy comparisons on its specified workloads.

The scoped multiple-shooting solver now exploits stage-local structure on eligible problems.
Broader sparse support for nonlinear control and estimation, stronger sparse QP diagnostics,
and measured real-time memory and timing remain directions for further work.

# Ecosystem benchmark and extension decisions (13 December 2026)

This is a focused engineering survey, not a systematic literature review or a claim that one library wins every workload. The comparison uses maintainer documentation and original papers; the acceptance numbers below test this implementation, not head-to-head runtime against other packages. The starting point was the [third audited revision](audit-2026-12-13-round3.md), which combined standalone C++17/Eigen models, simulation, control, estimation and optimization without a specialized solver dependency.

## What other packages do well

| Reference | Capability verified in the primary source | Implication for ControlLibrary |
| --- | --- | --- |
| [OSQP](https://osqp.org/docs/solver/) and [Clarabel](https://clarabel.org/stable/) | OSQP exposes warm starts, factorization reuse, residual diagnostics and infeasibility certificates for sparse convex QP. Clarabel uses a conic interior-point formulation with a homogeneous embedding. | The existing dense QP remains the broad local reference. A prepared sparse backend is valuable for repeated constrained problems, without claiming conic parity, certified infeasibility or automatic sparse NMPC. |
| [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html), [Eigen](https://libeigen.gitlab.io/eigen/docs-nightly/classEigen_1_1ConjugateGradient.html), and [PETSc](https://petsc.org/release/manualpages/KSP/KSPCG/) | Preconditioned CG is a practical standard for positive-definite systems and matrix-free operator interfaces. PETSc also documents distributed and communication-reducing variants. | Provide a small predictable matrix-free API with explicit residual/reliability diagnostics. Preserve the difference between mathematical SPD assumptions and what can be detected from iterations. MPI and pipelining stay out of scope. |
| [python-control](https://python-control.readthedocs.io/en/latest/generated/control.balanced_reduction.html), [SLICOT AB09AD](https://www.slicot.org/objects/software/shared/doc/AB09AD.html), and [pyMOR](https://docs.pymor.org/2026-1-0/tutorial_bt.html) | Balanced truncation has mature implementations from small state-space models to large operator-based reduction. python-control also documents unstable-mode separation and alternative reduction choices. | Add a stable discrete-time path using the existing state-space types, with Hankel singular values, projections and an error-bound diagnostic. Do not equate it with unstable/descriptor/frequency-weighted/large-scale reduction. |
| [Rauch, Tung and Striebel (1965)](https://doi.org/10.2514/3.3166), [FilterPy RTS](https://filterpy.readthedocs.io/en/latest/kalman/KalmanFilter.html), and [Dynamax linear-Gaussian inference](https://probml.github.io/dynamax/_modules/dynamax/linear_gaussian_ssm/inference.html) | Fixed-interval smoothing conditions earlier states on later measurements; parallel-scan [Bayesian smoothing](https://arxiv.org/abs/1905.13002) is a separate implementation strategy. | Add time-varying RTS smoothing that reuses the recorded public filter results and supplies lag-one covariances. This is offline inference, not an online state estimate. |
| [ControlSystemIdentification.jl](https://baggepinnen.github.io/ControlSystemIdentification.jl/stable/tf/) and [SysIdentPy](https://joss.theoj.org/papers/10.21105/joss.02384) | The Julia ecosystem and Python package emphasize data-driven identified models; SysIdentPy includes nonlinear input/output model construction and structure selection. | Add explicit delayed multi-input ARX with rank diagnostics and separate free-run validation. Keep colored-noise instrument variables, ARMAX, nonlinear sparse identification and state-space subspace identification as distinct extensions. |
| [Pannocchia and Rawlings (2003)](https://doi.org/10.1002/aic.690490213), [MPT3 tracking](https://www.mpt3.org/pmwiki.php/UI/TrackingProblem), and [do-mpc tracking and estimation](https://www.do-mpc.com/en/latest/api/do_mpc.controller.LQR.html) | Disturbance modeling and feasible target selection are separate stages in tracking design. Existing toolboxes expose different integration points for references, constraints and estimators. | Supply a reusable affine steady-state target selection step and expose failure. A steady-state solve does not establish observability, recursive feasibility, stability or zero offset without the rest of the design. |

## What is mature and what is emerging

The mature core choices are RTS, balanced truncation, delayed ARX, preconditioned CG, sparse operator splitting and constrained target selection. They were prioritized because there is an independent reference model for each, and their interfaces can reuse the existing standalone C++/Eigen and discrete-system conventions. The selection favors interoperability and reproducibility first, maintainable code and portable dependencies second, and only then feature count.

Several state-of-the-art directions deserve a separate benchmark rather than a hurried implementation in the core:

1. **Structured nonlinear OCP and MHE.** [acados](https://docs.acados.org/features/index.html) documents partial condensing, real-time iterations, and forward/adjoint solution sensitivities. The next local step is a sparse horizon Jacobian and an optional solver backend with matched feasibility and latency tests. Do not measure a standalone QP and report it as NMPC speedup.
2. **Differentiation through optimal-control solves and DAEs.** [CasADi](https://web.casadi.org/docs/) supports sparse algorithmic derivatives and ODE/DAE sensitivities. [SUNDIALS CVODES](https://sundials.readthedocs.io/en/latest/cvodes/Usage/FSA.html) gives a mature reference for time integration and parameter gradients. Active-set-sensitive gradients, DAE consistency and integration failure deserve independent contracts.
3. **GPU-first differentiable MPC.** The 2026 [TurboMPC preprint](https://arxiv.org/abs/2606.24039) illustrates combining structured SQP, GPU-oriented linear solves and differentiability. Its reported workload is not a fair comparison with an Eigen/C++17 CPU or small-MCU library; a GPU backend should be optional if ever adopted.
4. **Robust scenarios and statistically consistent identification.** [do-mpc](https://www.do-mpc.com/en/latest/theory_mpc.html) shows multi-stage uncertainty; system identification beyond ARX needs models of noise/noise bias and validation on held-out operating regimes. A scenario solve cannot be promoted to a worst-case certificate without assumptions and a separate verification layer.

## This release-candidate work

The library's primary remit is control, estimation and optimization. The supporting identification and numerical methods were added because they feed these workflows directly. All six parallel research strands contributed production modules; two further control-design functions compose the existing Riccati and exact-discretization kernels.

| Priority | Extension | Scope and local verification |
| --- | --- | --- |
| Control | [Sampled LQR and discrete LQI](tracking-design.md) | Exact held-input stage cost including induced cross weight; integral tracking includes the plant's direct feedthrough. Scalar exact DARE, independent servo simulation and unreachable-mode checks. |
| Control | [Prepared steady-state target selection](steady-state-target.md) | Constrained affine equilibrium with disturbance estimate and direct feedthrough, nearest or exact tracking. Reuses the existing prepared QP and pairs with deviation-form MPC. Tested by scalar projection and enumerating independent active-set optima. |
| Estimation | [RTS smoothing](kalman-smoother.md) | Time-varying affine intervals, forward-filter snapshots, no measurement required at every sample, smoothed state/covariance and lag-one covariance. Independent joint-Gaussian conditioning, singular/anisotropic and extreme-scale controls. |
| Optimization | [Prepared sparse QP](sparse-quadratic-programs.md) | Strictly positive-definite full symmetric sparse Hessian; fixed KKT factorization, change linear cost/bounds, optional warm starts. Independent two-dimensional face enumeration on 256 cases. No general infeasibility certificates, sparse NLP or claim of matching OSQP. |
| Control | [Balanced model reduction](model-reduction.md) | Stable discrete MIMO, Gramian factors, Hankel singular values, two-sided projection, discarded-tail diagnostic. Checked on 96 independent MIMO Stein-equation cases and 6,240 frequency samples; sampling is not certification of the H-infinity norm. |
| Identification | [Delayed ARX](arx.md) | Real multi-input/single-output sampled model, ridge option without hiding raw rank, separate one-step/free-run prediction, fixed-size state-space realization limit. Analytic chirp fit and different held-out pulse validation. Not an ARMAX or subspace model. |
| Optimization and numerics | [Matrix-free PCG](krylov.md) | Fixed SPD assumptions, inverse-preconditioner callback, residual recertification and breakdown/result diagnostics; O(n) algorithm workspace apart from caller/operator. Checked against 128 independent dense factorizations and matrix-free horizon examples. Not a general nonsymmetric or distributed Krylov solver. |

The shipped `thermal_reduction_smoothing` example combines 4-to-2-state reduction with online Kalman estimation and offline RTS smoothing. It compares with the known synthetic full-model output. It does not claim that offline information is available at run time, or that the synthetic improvement generalizes.

For an optional external numerical cross-check, configure the project natively with its usual Eigen dependency, then run:

```powershell
cmake --build build --target reference_ecosystem
& ./build/reference_ecosystem.exe | Set-Content -Encoding utf8 comparison.txt
py benchmarks/ecosystem_reference.py comparison.txt
```

For a multi-configuration generator, add `--config Release` and use the executable under `build/Release`. The external script uses SciPy/NumPy to recompute the residual of each PCG result and independently solve its CSR problem, directly solve the small discrete Lyapunov equations to cross-check the Hankel spectra, and batch-condition the complete Gaussian to cross-check RTS means and covariance blocks. Python is optional and is not included in the default C++ build or CTest dependencies.

### Integrated results

On Windows Release, GCC 16.2.0 passed 50/50 CTest entries and MSVC 19.50.35721 passed 49/49 (the synthetic Generic configuration check is GCC-only here). An independent CMake consumer linked the example from a physically relocated GCC installation. Both native builds use Eigen 3.4.1. Linux and macOS CI jobs are configured but were not run in this pass.

SciPy 1.18.1 with NumPy 2.5.3 passed 24 PCG, 16 Hankel spectrum and 20 batch RTS comparisons. The maximum true relative PCG residual was 9.83e-12; the worst scaled output differences were 2.09e-16, 1.12e-15 and 5.56e-16 respectively, with thresholds and fixtures explicit in the script. These comparisons establish agreement on the selected problems, not performance or superiority over SciPy. In the 160-point integrated thermal-like example, the model reduced from four to two states and the finite-record error gain was 0.000783 versus a Hankel-tail bound of 0.001362. The output RMSE on that specific record changed from 0.007127 online to 0.002952 offline; the algorithms use different information in time.

All 42 compiled implementation units, including the seven new ones, formed archives for STM32 Cortex-M4F, ESP32 Xtensa and ESP32-C3 RISC-V. Machine headers for every object and exact matches of the source/public-header trees were checked. This round did not link or run a new hardware image containing these methods. No physical device was accessed or used for timing, and there is no new real-time, memory-budget or deployment claim. Verification logs are under build/dot-wave4-root (and build/dot-wave2-platform/check-wave4.log for MSVC).


No package was published. Before making a comparative ranking, use the same problem set, tolerances, solver status interpretation, precision and machine, then report both accuracy and speed including setup, warm starts, peak memory and failed cases. Report stock and tuned configurations separately.

# NMPC and robust control verification

The measurements and independent replays recorded here refer to earlier,
specified runs. Filenames under `build/performance/results` identify the audit's
local raw measurements, archived drivers and scripts; those files are **not
included** in the distributed source or binary package. Use the public replay
commands at the end of this guide for the current revision, rather than treating
a reported historical timing ratio as a result of a fresh build.

## Numerical references

The continuous transcription tests check held-input state and cost quadrature, state, input and parameter derivatives, and a time-dependent forcing term. The stiff test compares backward Euler with its exact discrete recurrence and with the exact continuous trajectory. The constrained integrator has terminal state 1, first move at most 0.75, and initial applied input 0. The independent optimum uses inputs 0.75 and 1.25 with integrated cost 0.53125. A double integrator with feasible shooting nodes has a midpoint path violation of 0.05 and the controller withholds its command. A soft-path case verifies both the original deviation and feasibility under the predicted slack.

The discrete tests exercise hard terminal and input-move rows, soft path and terminal penalties, joint interval evaluation counts, and the sparse shooting path on a 32-interval problem. The one-update tests preserve the raw iteration-limit status and check the effect of the command-acceptance policy and a rejected call on the prepared state. The independent planted and redundant-active-row shooting oracles exercise nonlinear constraints, physical KKT residuals, and signed multipliers. The redundant-row test compares the combined multiplier.

The finite-scenario tests check an exact shared-prefix solution with objective 0.25 and a terminal-constrained recourse solution with objective 0.3125. The tube tests use an independently bounded sinusoidal state term, replay a disturbed sampled trajectory, and verify preservation after rejection. Continuous robust LQ, H-infinity and H2 tests independently check Lyapunov, bounded-real and output-energy conditions, including direct feedthrough where the formulation permits it. The numerical references follow the model and method assumptions described in the [continuous NMPC](continuous-nmpc.md), [scenario NMPC](scenario-nmpc.md), [nonlinear tube MPC](nonlinear-tube-mpc.md), and [robust state feedback](robust-state-feedback.md) notes.

## Measured workloads

The paired sparse-shooting benchmark uses the immediate archived structured-shooting executable and the same benchmark source rebuilt against the updated library. Cold changing-activity batches contain two solves of the four-state, two-input constrained problem. Nine alternating process pairs ran per logical CPU on a Windows x64 Ryzen 7 8840HS with GCC 16.2.0 Release and Eigen 3.4.1. The observed median paired speedups were 1.23–1.32× at horizon 32 and 1.76–1.78× at horizon 64. Both builds used 23 and 24 SQP iterations per respective batch, with 25 and 26 evaluations. One separate 64-interval process per build reported peak private commit of 4.12 MiB before the change and 2.73 MiB after it. These whole-process figures are diagnostic. CPU 6 pairs (`build/performance/results/nmpc-robust-shooting-cpu6/summary.csv`), CPU 8 pairs (`build/performance/results/nmpc-robust-shooting-cpu8/summary.csv`), [Windows process memory counters](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex)

The continuous benchmark uses a scalar plant with `decay × sample_time = 80`. Both integrators use the same physical KKT tolerances and are compared with the exact held-input LQ solution at a common absolute error limit of 0.002 on the command and 0.0005 on the objective. Across 12 repeated GCC solves after one warm-up, one measured run gave 6.60 ms median for RK4 with 96 substeps and 1.35 ms for backward Euler with 40 substeps. Maximum command errors were 0.00038 and 0.00182, respectively. Their derivative evaluation totals were 184,320 and 27,875. These are measurements at a common accuracy limit. The finer RK4 solve achieved the smaller error. The corresponding records include preparation, p95, and objective errors. Stiff NMPC benchmark (`build/performance/results/nmpc-robust-benchmark-continuous_nmpc.log`)

The scenario and nonlinear tube benchmark solves use independent trajectory and objective checks. Scenario tests exercise a one-scenario and a four-scenario tree. The nonlinear tube checks a contractive sinusoidal model with $\rho=0.375$, radius 0.2 and input margin 0.05. Its observed recurrence error was zero to reported precision. These workloads have different controller and guarantee semantics. The benchmark reports preparation and repeated solve or update time for each case. Scenario and tube benchmarks (`build/performance/results/nmpc-robust-benchmark-robust_nmpc.log`)

The continuous robust synthesis benchmark uses one- and two-vertex scalar plants and independently checks the recovered gains and certificates. Across five solves per case, median end-to-end times were 0.54–1.54 ms with a supplied certificate and 1.90–7.25 ms with Phase I initialization. The records include the Phase I and optimization iteration counts and the final bound gaps. Continuous synthesis benchmark (`build/performance/results/nmpc-robust-benchmark-continuous-state-feedback.log`)

## Release and independent checks

The Windows Release suites passed 59/59 tests on GCC and 58/58 on MSVC. Both relocated CMake packages built and ran 12/12 downstream checks, including the continuous joint-tracking and nonlinear tube examples. All 561 prior SciPy comparisons passed after a dependency check and replay. Independent C++ drivers on both compilers verified fourth-order RK4 refinement, backward Euler's discrete recurrence, constrained shooting, causal recourse, disturbed tube trajectories, and continuous robust synthesis against analytical references. The synthesis checks include exact common performance-output cancellation with $K=2$, $H_2=0$, and an $H_\infty$ bound within $10^{-7}$ of the unavoidable feedthrough norm 0.25. GCC reference replay (`build/performance/results/nmpc-robust-reference-corrected-gcc-recheck.log`), MSVC reference replay (`build/performance/results/nmpc-robust-reference-replay-corrected2-msvc-nmpc-robust-reference.log`), SciPy replay (`build/performance/results/nmpc-robust-prior-summary.json`)

The Cortex-M4F build produced 46 ARM objects. A relocated consumer solved the constrained continuous example in Unicorn and exited successfully after the analytical command, endpoint and cost checks. ESP32 and ESP32-C3 builds each produced 46 objects and passed Arduino SDK link checks. Embedded evidence consists of compile, link and emulator results. Cortex-M4F execution (`build/performance/results/nmpc-robust-final-m4f-emulation.log`), ESP32 SDK link (`build/performance/results/nmpc-robust-final-esp32-link.log`), ESP32-C3 SDK link (`build/performance/results/nmpc-robust-final-esp32c3-link.log`)

## Reproduce the public checks from source

From a source checkout or source archive (a binary installation contains the
library, headers and example sources but not the benchmark/test sources), use
the [build instructions](../README.md) to configure and build Release with tests
and examples enabled. Then run the focused verification:

```sh
ctest --test-dir build -C Release --output-on-failure --no-tests=error -R '^(continuous_nmpc|scenario_nmpc|tube_nonlinear_mpc|robust_state_feedback|multiple_shooting|example_continuous_joint_nmpc|example_nonlinear_tube_speed_control)$'
```

The two examples track a joint with interior path checks and regulate a
sampled contractive speed model under deterministic bounded disturbances.
The examples check their simulated state and input constraints.

Build the optional benchmark executables separately. Use the workload arguments
when **running** the executables, not as CMake target names.

```sh
cmake --build build --config Release --target benchmark_continuous_nmpc benchmark_robust_nmpc benchmark_robust_state_feedback benchmark_multiple_shooting --parallel 1
```

From the source root, for a single-configuration Unix build:

```sh
./build/benchmark_continuous_nmpc
./build/benchmark_robust_nmpc
./build/benchmark_robust_state_feedback --continuous
./build/benchmark_multiple_shooting --long-changing
```

For a Visual Studio multi-configuration build, use the executables in
`build/Release/` with the `.exe` extension and the same workload arguments.
Check the exit codes and each benchmark's reference errors and measured work.
These programs time and validate their own fixtures; their times are local to
the new compiler and hardware.

The historical paired runner `run_nmpc_robust_shooting_pairs.py` and independent
reference-replay script `nmpc-robust-reference-replay.ps1` refer to the unshipped
local audit records described above. Reproducing those exact before/after
ratios or additional reference comparisons requires their archived code,
binaries and configuration.

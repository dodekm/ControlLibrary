# Performance and numerical verification

This document records the workload inventory and acceptance criteria for performance changes. A reported speedup applies to its specified workload, compiler, build, and hardware. It does not imply a speedup for every input or algorithm.

## Reading and reproducing the results

The numerical and timing tables below report specific earlier revisions, not a
measurement of every release. The filenames under `build/performance/`, including
paired comparison scripts, baseline source trees, profiles, and raw logs, identify
local audit records from those runs. They are **not included** in the distributed
source or binary package. Commands using those historical build trees or paired
runners require the archived inputs; they cannot reproduce the before/after
ratios from a fresh checkout alone.

For a fresh build of the current code, follow the [build instructions](../README.md)
and run its Release CTest suite. Benchmark targets are excluded from the default
build: build the particular target listed below explicitly, then run its executable.
For example, the public [NMPC and robust-control verification](nmpc-robust-validation.md)
guide provides a concrete replay using shipped source files. A fresh replay can
check numerical results and characterize the current machine, but it does not
replace the historical paired comparison.

## Benchmark inventory

The registered performance benchmarks exercise selected workloads. The SciPy
comparison harness checks numerical results and is not a timing suite.

| Benchmark | Measured work | Correctness witness | Coverage limit |
| --------- | ------------- | ------------------- | -------------- |
| `benchmark_prepared_quadratic` | Rebuilt and reused box QPs at 8, 32, and 64 variables, plus `--dense` setup, cold repeated solves, and exact warm starts for 8–128 variables with twice as many coupled rows | Per-input box primal, dense primal and signed dual references, and original-coordinate KKT checks | The dense warm-start workload starts at the known solution and measures convergence checks without splitting iterations. |
| `benchmark_least_squares` | Ordinary and weighted linear SVD solves for four shapes, plus analytic and finite-difference LM at widths 4–32 and `--stiff-lm` at widths 8–64 | Planted solutions, minimum norm, rank, residual, and nonlinear stationarity, iteration and callback counts | Linear cases include a rank-deficient tall design. `--stiff-lm` uses a coupled tall design with singular values from 1 to 0.05 before nonlinear scaling. |
| `benchmark_model_numerics` | Six-variable automatic and central-difference Jacobians, one ODE stiffness case, and repeated Dormand–Prince integrations at state dimensions 2, 16, and 64 | Analytical Jacobian error and exact linear ODE endpoint error | Only diagonal linear dynamics are used for repeated ODE timing. The stiff methods use equal requested tolerances, with different realized errors. |
| `benchmark_differentiable_models` | Continuous model linearization using analytic, automatic, and central differences, plus generic finite-difference controls at 4, 16, and 64 states and an extreme-scale coupled check | Full state/input/parameter blocks, nominal values, exact coupled range fixture, and analytic Jacobian references | The timed ordinary models use fixed operating points. Callback costs in large sparse models and time-varying sequences remain unmeasured. |
| `benchmark_nonlinear_modeling` | Central-difference linearization of autonomous nonlinear continuous systems at 4, 16, and 64 states | Full dynamics/output Jacobians and operating-point drift/offset against analytical derivatives | One smooth nonlinear model family with nonzero input and output dimensions. |
| `benchmark_analysis` | Controllability and observability, SISO and nonnormal MIMO responses, and dense continuous and discrete resonance sweeps through 64 states, 8 inputs, 12 outputs and 128 frequencies | Exact rank and block references, an independent triangular MIMO solve, and analytic modal responses | Dense resonance timing uses an oscillator family with a fixed orthogonal mixing structure. |
| `benchmark_interconnections` | Continuous and discrete pair connections at 4, 16, and 64 states. Wider pairs reach 256 states and 48 plant inputs. Three-stage cascades reach 384 states. | Independently evaluated state updates and outputs, including an output-space feedback solve | The wider cases use deterministic feedthrough matrices of small norm and one chain topology. |
| `benchmark_sampled_simulation` | 512-step sampled feedback simulation at 4, 16, and 64 states with held-input RK4; input dimensions 128, 4, and 16 | State, measurement, estimate, input, and terminal state against an exact ZOH closed-loop recurrence | Linear stable plants with two outputs and full-state feedback; estimator callbacks and nonlinear plants need separate workload evidence. |
| `benchmark_direct_shooting` | Scalar and two-state nonlinear rollout/adjoint evaluations, and coupled projected-gradient solves through 24 states, eight inputs, and 80 intervals | Centered finite-difference control gradients, rollout defects and planted bounded equilibrium optima | Larger cases use one contractive nonlinear model family with heterogeneous input curvature. |
| `benchmark_iterative_lqr` | Finite-horizon LQ, nonlinear backtracking, and full nonlinear convergence with local and dense Jacobians through 64 states, 16 inputs, and 360 steps | Independent Riccati recursion, planted trajectories, objective replay, accepted step sizes, and finite-difference control-gradient checks | The rejection-heavy fixture measures a single regularized iteration. The long convergence fixture accepts all seven trial updates. |
| `benchmark_boundary_value` | Linear solves at 4–32 states and coupled nonlinear solves at 8, 16, and 24 states with two starting guesses | Analytical trajectory samples, terminal boundary residuals, and callback counts | The nonlinear benchmarks use one manufactured family. Difficult multiple-root and stiff cases need separate workload evidence. |
| `benchmark_cross_domain_methods` | Small convex QP, nonlinear equality-constrained NLP, GLS, and explicit/online MPC. The coupled mode measures setup and then queries a 625-state grid at horizons two and three. | Known scalar solutions plus coupled trajectory and adjoint checks, full control agreement, and region and bound coverage | The coupled workload uses one fixed two-state, two-input plant with input bounds. |
| `benchmark_diagonal_regression` | Generalized least squares and Bayesian regression with diagonal observation covariance at 128, 512, and 1,024 observations and 12 parameters | Analytical coefficients, covariance and observation residuals from an orthogonal design | One design family and one range of positive diagonal variances. |
| `benchmark_recursive_least_squares` | 192 scalar updates at 4, 16, 64, and 128 parameters, with a dense prior and forgetting factor 0.995 | Independent discounted batch information solution, covariance residual, symmetry, and positive definiteness | One deterministic regressor sequence and one forgetting factor. Extreme scales are covered separately in tests. |
| `benchmark_controllers` | PID, MRAC, and sliding-mode sequences of 100,000 updates, separate PID and MRAC construction batches, and SISO Ackermann pole placement at 4, 8, and 12 states | Independent controller recurrences, closed-form sliding law, reset/reversal and exact range checks, controllability rank, and achieved poles | The update workloads use fixed scalar configurations and input sequences. |
| `benchmark_experiment_design` | Fisher information and singular-value calculations with identity, diagonal, and correlated observation covariance at 8, 32, and 64 parameters | Orthogonal reference for rank, singular values, Fisher matrix, and log determinant | One planted regression family and fixed covariance structures. |
| `benchmark_hybrid_simulation` | Two-mode thermostat with 100 resets and 512 prescribed sample times | Exact event times, modes, reset-side states, requested samples, and terminal state | One deterministic event cycle with one guard per mode. |
| `benchmark_implicit_euler` | Backward Euler on constant, linearly time-dependent, and periodic linear models, plus coupled nonlinear nonautonomous models with analytic and finite-difference Jacobians | Exact modal endpoints or manufactured trajectories on requested grids, work counts, and rejection checks | The nonlinear model uses structured dense coupling. Generic dense and more expensive nonlinear RHS callbacks can have different cost distributions. |
| `benchmark_total_least_squares` | Centered exact linear relations with 200, 2000, 8000 rows and 4 or 16 predictors | Known coefficients, intercept, relative correction and corrected-relation residual | Deterministic exact-data fits; other noisy/range cases covered by regression. |
| `benchmark_square_root_recursive_least_squares` | 240 weighted samples at 4, 16, 64, and 128 parameters | Independent batch pivoted QR and relative information factor checks | One deterministic regressor sequence and lambda=.995, timing excludes construction and reference checks. |
| `benchmark_finite_horizon_gramians` | Identity-transition finite horizons at 8, 32, 64 states and N=1000 or INT64_MAX | Analytic Gramian identities and finite roots | Four input and three output channels; other dynamics are covered by regression, not this timing. |
| `benchmark_statistics` | Batch sample moments versus the online accumulator on two matrices, and nine autocorrelation cases at 3,071, 4,096, and 8,192 samples | Direct centered covariance and direct finite-sum autocorrelation references | Fixed matrix shapes and one deterministic large-offset signal family for the timing comparison. |
| `benchmark_arx_identification` | Full ARX fitting with 1,024–8,192 samples and 8–64 coefficients, and `--forecast` with 1,024–32,768 samples | Planted fit coefficients, rank, residual, and separate full-trajectory references for one-step and recursive forecasts | Forecast cases use three channels with asymmetric delays and specified output prefixes. Separate reference cases cover scaled and rank-deficient fits. |
| `benchmark_kalman_prediction` | Repeated diagonal Kalman prediction; affine and nonlinear continuous-discrete EKF prediction through 64 states with held-vector input profiles; dense correlated CDEKF correction sequences | Elementwise covariance recurrences, exact affine and manufactured nonlinear state/covariance propagation, held/callback equality, and independent Gaussian conditioning references | Nonlinear prediction timing uses one manufactured family. Correction timing uses linear output maps. |
| `benchmark_kalman_correction` | Repeated dense correlated `KalmanFilter::correct` calls at state/measurement sizes 8/4, 32/16, and 64/32 | Independent Gaussian conditional mean/covariance, finite covariance, symmetry, and PSD | One deterministic model and covariance family; no changing measurement map or failure workload. |
| `benchmark_welch_frequency_response` | Delayed-sine and broadband H1 estimates and `--lead` scalar frequency sweeps | Analytic tone gain and phase, all-bin direct DFT gain, coherence, excitation masks, and lead transfer-function values | Broadband timings cover lengths 256–1,024 and a fixed overlap family. Lead timings cover evaluation of already-designed stages. |
| `benchmark_multiple_shooting` | Dense multiple shooting for LQ and nonlinear path-constrained problems, plus warm and cold receding-horizon runs with changing path and state-bound activity | Finite-horizon Riccati reference, planted nonlinear trajectories, signed path and state-bound multipliers, objectives, bounds, defects, and warm/cold solution agreement | The changing-activity fixture has four states, two inputs, and a known optimum. Successive MHE windows and longer nonlinear MPC sequences have separate coverage gaps. |
| `benchmark_riccati` | Finite-horizon regulation and tracking, diagonal and coupled continuous finite-horizon LQ through 64 states, DARE through 32 states, and diagonal and coupled CARE through 64 states | Condensed batch-KKT reference, scalar and Hamiltonian-flow continuous Riccati references, DARE fixed-point checks, and scalar or planted full-matrix CARE references | Continuous finite-horizon timing uses a fixed stable plant family with narrow and wide input matrices. CARE timing covers separated spectra with stable open-loop dynamics. |
| `benchmark_kalman_smoother` | Diagonal fixed-interval RTS smoothing at three sizes and dense coupled linear-Gaussian smoothing at `n=4, 8, 16` over 16 or 32 nodes | Independent scalar RTS recurrences; full batch-Gaussian posterior for dense smoothed means, covariances, and lag-one covariances | Dense cases use linear dynamics, small state sizes, and deterministic observations; no nonlinear smoother or long dense horizon. |
| `benchmark_output_sensitivity` | Discrete linear sensitivities at 8–32 states and continuous nonlinear sensitivities at 4–32 states, with up to 512 samples | Independent discrete recurrences and closed-form continuous trajectories with two-size whole-experiment finite differences | Continuous timings use a two-state cascade repeated at increasing dimension, with analytic Jacobians and changing held inputs. Finite-difference model Jacobians and rejected step cases have separate correctness coverage. |
| `benchmark_parametric_quadratic_program` | Prepared box-QP setup and 128 repeated parameter queries for 4, 6, and 7 variables | Exact projection, primal and multiplier checks, and region enumeration counts | Separable box constraints only; general coupled critical regions remain unmeasured. |
| `benchmark_particle_filter` | Repeated weighted moment summaries over four particle-count and state-size pairs | Long-double weighted mean and centered-covariance reference, weights and ESS checks | Deterministic bounded particle states and one nonuniform likelihood family. |
| `benchmark_particle_filter_update` | Single-step transition, weighting, and resampling at four particle/state sizes, plus 12-update sequences with process noise and changing observations | Long-double moments and ESS, exact fixed-seed selected rows for single-step cases, and staged posterior and stored-support checks for sequences | The sequences use two dimensions and one deterministic noise and observation family. The default executable can also check in-place propagation. |
| `benchmark_moving_horizon_estimation` | Affine correlated-noise sliding windows, coupled nonlinear MHE, and warm and cold nonlinear sliding windows with changing bounds through 64 intervals | Independent batch Gaussian conditioning and coordinate-wise posterior solutions, plus planted nonlinear trajectories, objectives, stationarity, and signed bound multipliers | Sliding workloads have four states per node. The nonlinear cold control includes the windows that exposed projected-merit failures. |
| `benchmark_unscented_kalman_filter` | Repeated linear UKF and Kalman filter predict/correct calls at three state dimensions | UKF moments match the linear Kalman filter | Linear maps and one fixed measurement per batch. |
| `benchmark_nonlinear_ukf` | Diagonal nonlinear and coupled linear prediction and correction; dense covariance validation; coupled nonlinear sequences at 8, 16, 32 and 64 states with 4, 8, 16 and 24 outputs | Analytic transform moments, independent Kalman conditioning and direct nonlinear sigma-point references | The coupled nonlinear timing uses one smooth quadratic map family with ten updates per sequence. |
| `benchmark_robotics` | Repeated forward kinematics, geometric Jacobians, and inverse kinematics at 6, 12, 24, and 48 joints | Direct transform products, finite-difference Jacobian columns, and independently recomputed IK pose errors | One reachable target and one rejection-only fixture per IK size. |
| `benchmark_quadratic_program_scaling` | Repeated prepared QP solves with identity constraints, and dense rectangular constraints through 128 variables and 160 rows with up to 112 active rows | Planted primal and signed dual solutions, original-coordinate KKT residuals and splitting iteration counts | Timed Hessians are positive definite. Singular Hessians and redundant active equalities are covered by separate regression and reference cases. |
| `benchmark_robust_least_squares` | Huber fits with 8, 32, and 64 parameters and 32 rows per parameter | Planted solution, objective, full rank, and analytic/finite-difference Jacobian checks | One separable nonlinear model with deterministic outlier rows and a supplied analytic Jacobian. |
| `benchmark_robust_state_feedback` | End-to-end guaranteed-cost LQ and H-infinity design at one, two, and three states, including coupled two-vertex designs | Scalar Riccati/deadbeat references and independently evaluated dissipation or bounded-real certificates at vertices and sampled mixtures | The coupled benchmark uses small systems at a fixed barrier-gap tolerance. Near-marginal plants and wider signal dimensions need separate timing evidence. |
| `benchmark_semidefinite_program` | Dense matrix and scalar LMIs, plus two coupled noncommuting matrix LMIs at 8, 16, and 32 variables | Central-path coordinates, objective, positive minimum eigenvalue, Newton work counts, and barrier-gap checks | The coupled workload has a known optimum from a Schur complement. Independent mixed-scale references cover general noncommuting coefficient directions at fixed barrier parameters. |
| `benchmark_sparse_quadratic_program` | Banded interior QP solves through 16,384 variables, and irregular sparsity with changing active sets through 4,096 variables in cold and warm sequences | Planted primal and signed dual solutions, original-coordinate KKT residuals, iteration counts, and repeated checksums | The active benchmark uses local sparse coupling and well-conditioned Hessians. Mixed physical scales and dependent rows have separate verification cases. |
| `benchmark_steady_state_target` | Prepared thermal targets for 2–16 channels and coupled targets for 8–24 states, with setup and repeated queries timed separately | Exact reachable-output projections, planted coupled optima, equilibrium residuals, and output errors | Coupled batches alternate nearest and exact requests with one-sided and two-sided physical bounds. Singular equilibrium equations have separate regression and reference cases. |
| `benchmark_tracking_design` | Sampled LQR and LQI design with dense systems at 4, 8, and 16 states | Separate discretization and DARE references, including assembled LQI augmentation | Stable linear plants and quadratic costs; nonlinear tracking and constraints are not covered. |
| `benchmark_discretization` | Process-noise discretization for dense normal and stiff nonnormal systems at 4, 8, 16, 32, and 64 states, including rank-one noise | Exact spectral-basis and exponential-moment covariance references, with a symmetry check | Two dynamics families. The sampled-LQR benchmark exercises cost integration through the composed public design call. |
| `benchmark_model_reduction` | Gramian factors, Hankel singular values, and balanced truncation at 16–128 states, including narrow-port dense systems with clustered poles near one and nonnormal wide-port systems | Analytic modal or triangular-coordinate Gramian references, projection and discarded-tail checks, and sampled transfer errors | Nonnormal timing uses one family at 16–64 states. Public-call timings include their preceding work. |
| `benchmark_krylov` | Matrix-free PCG at 1,024, 8,192, and 32,768 states on a tridiagonal operator and an irregular weighted graph | Manufactured solution, independently recomputed residual, and operator/preconditioner application counts | The graph cases use one moderate scaling and compare identity and Jacobi preconditioning. |
| `benchmark_rigid_body_dynamics` | Public mass-matrix, inverse-dynamics, and forward-dynamics calls for mixed revolute/prismatic chains with 2, 8, 24, 32, 48, 64, and 128 joints | Mass columns against inverse-dynamics unit-acceleration responses, SPD checks, inverse/forward round trips, force decomposition, and an arbitrary-force solution and residual | One deterministic local inertial-chain family at fixed configurations. |
| `benchmark_continuous_nmpc` | Held-input continuous NMPC with RK4 and backward Euler at fixed substep counts. | Exact held-input LQ command and cost on the stiff scalar test plant, with common error limits. | One scalar decay and control problem, not an accuracy or speed ranking for arbitrary nonlinear models. |
| `benchmark_robust_nmpc` | One- and four-scenario constrained shooting and repeated sampled nonlinear tube updates, with setup times separated. | Analytical scenario command/objective; tube recurrence, input and state bounds and certified radius. | Short scalar synthetic problems only; scenario and tube guarantees are different. |
| `benchmark_robust_control_workflow` | Dynamic output feedback synthesis and gain search, mixed H2/H-infinity state feedback, CT/DT certificates and sampled scalar and 2x2 frequency grids. | Pole and analytical norm checks, certificate outcomes and analytical sensitivity at each tested frequency. | Small deterministic fixtures; grid checks alone do not establish all-frequency stability. |
| `benchmark_tube_linear_mpc` | Explicit versus prepared online QP setup and repeated queries, nominal and disturbed tube rollouts, and optional scaling/affine/reporting range workloads. | Analytical box-QP projections, affine region laws, Riccati and physical constraint checks. | Separate synthetic cases; do not infer general region-count or timing bounds. |
| `reference_ecosystem` | External numerical comparison for PCG, balanced reduction, and fixed-interval smoothing | SciPy 1.18.1 result comparisons | Correctness harness only. No timing or memory measurements. |

The current benchmark set gives measured cases for prepared QP, controllability/observability and matrix frequency response, scalar and batched nonnormal MIMO response, a lightly damped resonance sweep, state-space interconnections, sampled feedback simulation, timed-model and autonomous nonlinear linearization, sampled PID/MRAC/sliding control and SISO pole placement, ODE and hybrid integration, regression, explicit MPC, statistics, ARX fitting, Kalman prediction and smoothing, continuous-discrete EKF prediction and held-input allocation, finite-horizon discrete and continuous LQ/Riccati methods, linear and scalar nonlinear iLQR, matrix-free PCG, DARE doubling, diagonal CARE, particle-moment summarization and full updates, Welch estimation, linear and path-constrained nonlinear multiple shooting, receding-horizon nonlinear MPC with changing activity, scalar and coupled nonlinear direct shooting, linear and nonlinear MHE with active state bounds, linear and nonlinear UKF, dense PSD validation, serial-chain kinematics, sparse and parametric QP, semidefinite programming, robust LQ/H-infinity design, experiment design, output sensitivities, sampled tracking design, steady-state targets, discretization, boundary-value solves, balanced model reduction, and rigid-body dynamics. The cold nonlinear MHE cases also verify recovery when projection removes the predicted descent.

## Code and test inventory

The completed library-wide optimization baseline has 42 compiled implementation units, 46 public headers, 38 dedicated C++ test programs, and eleven runnable examples. The subsequent tube MPC extension adds one implementation unit, one public header, one dedicated test, one example, and one benchmark. Most implementation units have a matching dedicated test by name. Some shared units are exercised by composition tests or examples. [Tube MPC and measured setup crossover](tube-linear-mpc.md)

The [implementation inventory](performance-method-inventory.csv) lists every compiled source file alongside its closest dedicated test and currently registered benchmark coverage. A test name in that file identifies one source-to-test association and does not imply that the test only covers that translation unit.

The final GCC 16.2.0 and MSVC 19.50.35721 Release suites passed after the LM cancellation correction. Both ran all 38 C++ test programs and eleven examples. GCC ran three CMake integration checks and MSVC ran two, for totals of 52/52 and 51/51. The exact test commands are `ctest --test-dir build/performance/gcc-release-current -C Release --output-on-failure --no-tests=error` and `ctest --test-dir build/performance/msvc-release-current -C Release --output-on-failure --no-tests=error`. Captured outputs are `build/performance/results/platform-audit-gcc-ctest.log` and `build/performance/results/platform-audit-msvc-ctest.log`. Earlier profile entries retain the counts observed at the time of measurement.

The baseline source snapshot for this optimization effort is preserved under `build/performance/baseline-source`. Benchmark sources, CMake registrations, and the example/test harness inputs are mirrored into the snapshot so both libraries can be measured with the same harness and checked against the same numerical fixtures. The baseline is expected to fail the batch statistics regression on the large-offset mixed-scale covariance case. For the dense RTS comparison, the current `src/kalman_smoother.cpp` implementation is mirrored into the baseline tree while its pre-change `positive_semidefinite.hpp` is retained. For the affine continuous-discrete EKF PSD comparison, `src/estimation.cpp` and `src/ode.cpp` were mirrored at the time of that profile, again retaining the pre-change PSD helper. The held-input comparison uses the pre-specialization `src/estimation.cpp` in the baseline and the optimized implementation in the current build, with the same ODE implementation and benchmark harness. The Riccati profile mirrors the current CMake registrations and `benchmark_riccati` source while retaining the pre-workspace `src/optimal.cpp`. `build/performance/baseline-source-manifest.json` records hashes from the original snapshot before these benchmark and test overlays. The workspace does not have Git metadata, so the snapshot and overlay notes establish the before/after source state.

## Inventory status and remaining workload gaps

The 42 baseline source mappings were checked against the CMake source list, and the inventory also records the subsequently added tube MPC unit. Each listed test file exists, and each named timing target appears in CMake. The [public API index](reference/index.md) groups the installed interfaces by task. An empty benchmark entry means a dedicated numerical regression exists but a registered timing benchmark is not yet available. A source mapping identifies coverage at the translation-unit level. Claims about individual algorithms require matched before/after evidence for the relevant workload.

| Workload family | Implementation units | Representative retained result | Unchanged or reverted cases |
| --- | ---: | --- | --- |
| Modeling, analysis, and simulation | 13 | Lead response evaluation reached 2.39–3.51× speedups on the three measured stages. Dormand–Prince reuse saves one RHS callback per attempted step after the first. | Power-of-two Welch controls and wide-port reduction have separate workload limits. A real-Schur sweep variant was dropped after the discrete clustered comparison. |
| Control and trajectories | 10 | Six-state coupled H-infinity coefficient assembly ran 9.79× faster in the repeat setup profile. The coupled linear MPC case gives a separately measured explicit query gain. | A shifted-state nonlinear MPC cache and an early coupled iLQR workspace trial were reverted after timing comparisons. Coupled H-infinity end-to-end timings were mixed. |
| Estimation, identification, and statistics | 9 | The 2,048-by-96 batch statistics case reached 3.21×. The endpoint EKF comparison eliminated full trajectory storage. | ARX column-wise design assembly and split forecast lags were reverted. A UKF workspace trial was dropped. Particle update timings were mixed despite lower resampling storage and logarithm counts. |
| Optimization and numerical solvers | 8 | Active sparse QP improved 2.64–4.34× across the measured sizes. The 512-by-32 weighted least-squares tests improved 2.27–2.60×. | SQP row transfers, one warm-start alternative, looser stopping tolerances, and a sparse-QP residual cache were rejected. Dense cold repeated solves and the wide least-squares controls showed limited or mixed gains. |
| Robotics | 2 | Recursive forward dynamics improved 1.81× and 3.26× on the 64- and 128-joint chains. | The dense path remains for the smaller chains. The preliminary recursive trial had a higher cost below the measured crossover. |

| Method or workload | Evidence available | Evidence still needed |
| --- | --- | --- |
| Dense balanced model reduction | Paired narrow-port benchmarks show lower Gramian and full reduction times with clustered poles near one. A nonnormal wide-port benchmark checks Gramian forward errors and reports nested public-call timings. | Broader nonnormal workload coverage and exclusive timing of the root compression, Hankel decomposition, and projection stages. |
| Welch H1 frequency estimation | Broadband paired runs establish speedups at prime and twice-prime segment lengths. Direct-DFT and independent Welch references check gain, coherence, and excitation masks. | The power-of-two controls show overlapping timings, and no throughput claim is made for those lengths or low-power fallback cases. |
| Single-shooting boundary-value solve | Endpoint-only finite-difference probes reduce runtime in six matched nonlinear solves and eliminate at least 8,256 history entries per measured solve. | Workloads with multiple solutions, stiff intervals, or expensive dynamics and sparse sampling. |
| Coupled nonlinear MPC and MHE sequences | Receding-horizon MPC covers changing path and state-bound activity. Sliding MHE covers affine and nonlinear windows with correlated covariance, missing observations, and changing active bounds. Projected merit recovery resolves the reproduced cold-window failures. | Broader nonlinear MPC workloads and larger MHE state blocks. |
| Explicit and online linear MPC | The coupled benchmark verifies full control plans and shows a repeatable reduction in horizon-three explicit query time. Regressions cover shared-boundary order and overflow status. | Additional coupled plants, constraint structures, and higher-dimensional parameter spaces. |
| SISO controllers and experiment design | Measured gains cover Ackermann pole placement, sampled PID and MRAC updates, and diagonal Fisher whitening. Sliding-mode range recovery is verified separately. | Broader controller operating conditions and wider correlated-information problems. |
| State-space interconnections | Matched wide-port benchmarks cover cascade, parallel sum, and feedback. Independent exact references exercise attenuated scalar and MIMO feedback and preserve input-space rank rejection. | Broader coupled-network timing and numerical tests for loops that cannot use the output-space refinement. |
| Ordinary and weighted dense least squares | The dedicated benchmark covers tall, rank-deficient and wide designs. Regression cases check the singular cutoff, overflow in row weighting, and explicit rank decisions at subnormal scales. | Greater conditioning variation and problems whose informative design and observation entries exceed the span of a common binary normalization. |
| Nonlinear least squares | The dedicated benchmark profiles overdetermined coupled residuals with analytic and central-difference Jacobians. Range regressions check physical damping and gradient stopping after scaling. | More severely ill-conditioned Jacobians, cancellation across unresolved exponent ranges, and repeated damping rejections. |

The benchmark suite includes changing-activity receding-horizon runs for MPC and MHE. The coupled feedback regressions and nonnormal reduction workload now exercise two further numerical cases. The benchmark inventory records which model structures, dimensions, and numerical regimes each measured result covers.

## Measurement procedure

Use optimized release builds for throughput measurements. Record processor, operating system, compiler version, Eigen version, compiler flags, dimensions, data generation, tolerances, solver options, seed, warmup count, measured repetitions, and whether preparation, allocation, or output formatting is included. Alternate benchmark paths when cache and thermal effects could bias order. Report the individual repeated samples and median, and use dispersion or a percentile when latency matters.

For paired comparisons, each speed ratio is calculated within a matched process pair and the reported ratio is the median of those paired ratios. It can therefore differ from the quotient of the baseline and current marginal median times.

Compare identical deterministic input sequences and mathematical formulations. For prepared solvers, separate one-time setup from solve time and report the break-even query count where it can be calculated. Keep benchmark correctness checks independent of timing. Never make a timing assertion in a unit test.

## Reproduce the local baseline

The preserved source snapshot under `build/performance/baseline-source` predates the statistics and ODE optimizations. The two comparison builds used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, and Release. Substitute the absolute directories for Ninja, `g++.exe`, and `Eigen3Config.cmake` on another machine.

```powershell
cmake -S build/performance/baseline-source -B build/performance/gcc-release-baseline -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=C:/path/to/g++.exe -DEigen3_DIR=C:/path/to/eigen3/cmake -DBUILD_TESTING=ON -DCONTROLLIBRARY_BUILD_EXAMPLES=ON
cmake -S . -B build/performance/gcc-release-current -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=C:/path/to/g++.exe -DEigen3_DIR=C:/path/to/eigen3/cmake -DBUILD_TESTING=ON -DCONTROLLIBRARY_BUILD_EXAMPLES=ON
cmake --build build/performance/gcc-release-baseline --config Release --parallel 8
cmake --build build/performance/gcc-release-current --config Release --parallel 8
cmake --build build/performance/gcc-release-baseline --config Release --target benchmark_sparse_quadratic_program
cmake --build build/performance/gcc-release-current --config Release --target benchmark_sparse_quadratic_program
cmake --build build/performance/gcc-release-baseline --config Release --target benchmark_model_reduction
cmake --build build/performance/gcc-release-current --config Release --target benchmark_model_reduction
cmake --build build/performance/gcc-release-baseline --config Release --target benchmark_particle_filter_update
cmake --build build/performance/gcc-release-current --config Release --target benchmark_particle_filter_update
cmake --build build/performance/gcc-release-baseline --config Release --target benchmark_rigid_body_dynamics
cmake --build build/performance/gcc-release-current --config Release --target benchmark_rigid_body_dynamics
cmake --build build/performance/gcc-release-baseline --config Release --target benchmark_nonlinear_ukf
cmake --build build/performance/gcc-release-current --config Release --target benchmark_nonlinear_ukf
cmake --build build/performance/gcc-release-baseline --config Release --target benchmark_direct_shooting
cmake --build build/performance/gcc-release-current --config Release --target benchmark_direct_shooting
ctest --test-dir build/performance/gcc-release-current --output-on-failure --no-tests=error
build/performance/gcc-release-baseline/benchmark_statistics.exe autocorrelation
build/performance/gcc-release-current/benchmark_statistics.exe autocorrelation
build/performance/gcc-release-baseline/benchmark_model_numerics.exe
build/performance/gcc-release-current/benchmark_model_numerics.exe
build/performance/gcc-release-baseline/benchmark_sparse_quadratic_program.exe
build/performance/gcc-release-current/benchmark_sparse_quadratic_program.exe
build/performance/gcc-release-baseline/benchmark_model_reduction.exe
build/performance/gcc-release-current/benchmark_model_reduction.exe
build/performance/gcc-release-baseline/benchmark_particle_filter_update.exe
build/performance/gcc-release-current/benchmark_particle_filter_update.exe
build/performance/gcc-release-baseline/benchmark_rigid_body_dynamics.exe
build/performance/gcc-release-current/benchmark_rigid_body_dynamics.exe
build/performance/gcc-release-baseline/benchmark_nonlinear_ukf.exe
build/performance/gcc-release-current/benchmark_nonlinear_ukf.exe
build/performance/gcc-release-baseline/benchmark_direct_shooting.exe --nonlinear
build/performance/gcc-release-current/benchmark_direct_shooting.exe --nonlinear
```

The benchmark programs perform their correctness checks before printing timings. The committed summary tables report seven paired process runs in addition to the repetition statistics printed by each benchmark.

Each proposed change must have an independently justified correctness condition. Measure forward error separately from residual and feasibility. For iterative methods, report iterations and status with runtime. For estimators, also check covariance symmetry and positive semidefiniteness within scale-aware tolerances, and compare state or parameter error to a known case. For stochastic algorithms, fix the seed and validate statistical quantities using a predeclared interval.

## Initial priorities

The initial read-only audit identified five areas for baseline profiling.

1. **MHE and constrained multiple shooting**. Measure derivative evaluations, constraint assembly, solve time, maximum dynamics defect, feasibility, stationarity, RMSE, warm-start effects, and storage over increasing horizons. The unconstrained linear LQ benchmark shows dense solver time growing from roughly 5 ms at horizon 10 to roughly 160 ms at horizon 40 on the recorded host. Inspect whether local-in-time Jacobian structure is being converted into costly dense storage.
2. **ODE integration**. Measure accepted and rejected steps, callback counts, stage allocations, and time for state-size and stiffness sweeps. Compare methods against an exact or high-accuracy reference at declared error tolerances.
3. **Robotics and rigid-body dynamics**. The serial-chain and rigid-body benchmarks now profile kinematics, mass matrices, and forward/inverse dynamics over their declared sizes. Extend the rigid-body workload to alternative geometries and friction, and add articulated trajectories and contacts before drawing conclusions for other robotic models.
4. **Batch sample statistics**. Compare batch and streaming covariance over row and column scaling. Check means and each covariance entry against an analytical or independently accumulated fixture, including offsets large relative to the spread.
5. **Repeated estimator updates**. Measure initialization separately from repeated update work for the Kalman filter family and particle filter. Include state and measurement dimensions, dense and diagonal covariance cases, covariance validity, innovation statistics, deterministic seeds, and failure counts.

## Verified batch statistics change

The original `sample_statistics` fed every matrix row to `RunningStatistics::update`. Each update formed an observation difference and copied the full centered-scatter matrix, repeating dynamic work for every row. The batch routine now scales each coordinate by an exact power of two, centers relative to the first observation, calculates the centered cross-products with an Eigen matrix product, and restores each coordinate scale. The online accumulator is unchanged.

A first unscaled two-pass version failed the existing adjacent-value test around `2^53`, because forming a mean near the rounding midpoint loses the within-column deviations. The retained version keeps the covariance calculation in the scaled, offset-centered coordinates. Tests cover that large-offset case, a rank-deficient mixed-scale covariance with a `1e12` coordinate offset, tiny and large coordinate variances, symmetry, scaled positive semidefiniteness, single-sample zero covariance, and representable `1e300`-scale covariance.

The same optimized benchmark source was compiled against the preserved baseline library and the updated library with GCC 16.2.0, Eigen 3.4.1, Windows x64, Release, and an AMD Ryzen 7 8840HS. It uses deterministic inputs, validates both paths against a direct two-pass reference, warms up twice, then alternates the batch and streaming paths for nine timed runs. The following values are medians of seven paired benchmark-process medians.

| Rows by variables | Baseline batch median | Updated batch median | Median paired ratio | Baseline run range | Updated run range |
| ----------------- | --------------------: | -------------------: | ------------------: | ------------------: | -----------------: |
| 2048 by 96 | 11.5771 ms | 3.5962 ms | 3.21x | 10.8119–13.4638 ms | 3.4277–3.8802 ms |
| 4096 by 32 | 3.0231 ms | 1.6388 ms | 1.83x | 2.8508–3.5711 ms | 1.5490–1.8276 ms |

Both batch and streaming paths match the reference within the benchmark's documented norm tolerances. Each timing is itself the median of nine alternating measurements, and the reported medians and ranges summarize seven paired process runs. The old batch implementation also fails the new offset and mixed-scale covariance test. On the fixed 64-by-3 stress fixture, its variance at the offset coordinate and covariance with the large-scale third coordinate are low by about `6.7e-5` relative, with a spurious first-to-second cross covariance of about `-4.5e-16`. The scaled batch result meets each per-entry analytical tolerance. These results establish a speedup and an accuracy correction for the stated workloads.

## Verified long-lag autocorrelation

The first FFT implementation of `residual_autocorrelation` retained direct lag products for short records or a small requested lag range. It used a zero-padded Eigen FFT when the record had at least 2048 samples and the requested maximum lag reached one quarter of the record length, rounded down to an integer. It padded to at least `2*N-1` and normalized by the full centered sum of squares.

The same deterministic autocorrelation benchmark source was compiled against the preserved baseline and updated libraries with the GCC Release environment recorded above. It uses 4096 samples with an offset of (10^{12}), compares every coefficient against a direct finite sum, warms up twice, then alternates direct and public implementations for nine timed runs. The table gives medians of seven paired process runs.

| Maximum lag | Baseline median | Updated median | Median paired ratio |
| ----------: | --------------: | -------------: | ------------------: |
| 128 | 0.0855 ms | 0.0863 ms | 1.00x |
| 512 | 0.3179 ms | 0.3174 ms | 1.00x |
| 513 | 0.3175 ms | 0.3191 ms | 0.99x |
| 1024 | 0.5913 ms | 0.5002 ms | 1.18x |
| 2047 | 1.0138 ms | 0.4871 ms | 2.11x |
| 4095 | 1.3750 ms | 0.4831 ms | 2.85x |

The first three workloads keep the direct path and show no material change. The long-lag cases improve as the direct method's lag count grows. The unit test compares every lag against direct products for seeded white-noise data and a large-offset small-signal record, with a per-coefficient absolute tolerance of `2e-12`.

The FFT branch also guards that the padded transform length fits the integer size accepted by Eigen's backend. A nonfinite transform or result raises the same numerical overflow error used by the direct path. The unit tests pass all lags at two record lengths, compare the large-offset result with direct centered products including the final lag, and check scale invariance at amplitudes of `1e-200` and `1e200`.

### Real-spectrum transform and requested-lag padding

The FFT branch now stores the nonnegative frequency bins of the real input, replaces each bin with its squared magnitude, and transforms back into the real input buffer. For a record of length `N` and maximum requested lag `L`, the transform length `M` is the smallest power of two at least `N + L`. At any requested positive lag `k`, the wrapped term would use linear lag `M - k`, which is outside the nonzero support. The transform keeps the original normalization and the same condition for choosing FFT over direct products. At the same transform length, the two explicit transform buffers hold `16*M + 16` bytes of double-precision data, compared with `56*M` bytes across the four previous buffers. These counts exclude the centered input, result, and Eigen's internal work storage.

The benchmark uses the same deterministic signal formula and offset of `1e12` at each length. Both executables use the same benchmark object, linked with the archived full-spectrum implementation and the updated library, respectively. Eleven process pairs alternated execution order. Each process warmed up twice and timed nine calls per method. Times are GCC 16.2.0 Release (`-O3 -DNDEBUG`) with Eigen 3.4.1 on Windows x64, AMD Ryzen 7 8840HS. Each range covers the 11 process medians, in milliseconds.

| Samples | Maximum lag | Previous median [range] | Updated median [range] | Paired speedup | Faster pairs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 128 | 0.0863 [0.0854, 0.1225] | 0.0868 [0.0850, 0.0880] | 0.99× | 5/11 |
| 4,096 | 512 | 0.3193 [0.3156, 0.3351] | 0.3196 [0.3169, 0.3342] | 1.00× | 4/11 |
| 4,096 | 513 | 0.3194 [0.3159, 0.3406] | 0.3194 [0.3174, 0.3302] | 1.00× | 5/11 |
| 4,096 | 1,024 | 0.4458 [0.3837, 0.5010] | 0.2937 [0.2590, 0.3260] | 1.52× | 11/11 |
| 4,096 | 2,047 | 0.4219 [0.3907, 0.5137] | 0.2672 [0.2593, 0.3242] | 1.57× | 11/11 |
| 4,096 | 4,095 | 0.4557 [0.3993, 0.5545] | 0.3345 [0.2800, 0.4090] | 1.34× | 11/11 |
| 3,071 | 1,025 | 0.4249 [0.3847, 0.5101] | 0.1628 [0.1406, 0.1825] | 2.54× | 11/11 |
| 3,071 | 1,026 | 0.4445 [0.3825, 0.5324] | 0.2624 [0.2469, 0.3193] | 1.68× | 11/11 |
| 8,192 | 4,095 | 0.7925 [0.7109, 0.9683] | 0.5497 [0.5187, 0.6485] | 1.42× | 11/11 |

The first three rows use direct lag products in both binaries. At 3,071 samples and lag 1,025, the updated transform uses 4,096 points. One more lag requires 8,192 points. The maximum absolute coefficient difference from the direct finite-sum reference across the nine workloads was `2.79e-14`. New tests check the padding boundary with impulses at both endpoints, compare every coefficient of a 3,071-sample offset record to direct lag products within `2e-12`, and compare the Ljung–Box statistic with the reference computed from those products.

Reproduce the pairing with the archived pre-change `statistics.cpp`, the current benchmark object, and the saved driver.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_statistics
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_statistics.dir/benchmarks/statistics.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/autocorrelation-real-baseline.cpp" -o "$results/autocorrelation-real-baseline.obj"
g++ $harness "$results/autocorrelation-real-baseline.obj" "$build/libControlLibrary.a" -o "$results/autocorrelation-real-baseline.exe"
python "$results/compare_autocorrelation_real.py" "$results/autocorrelation-real-baseline.exe" "$build/benchmark_statistics.exe" "$results/autocorrelation-real-pairs"
```

In the endpoint-impulse check, the production code returned zero at lag 1,025. A local verification build using `N + L - 1` for the padding limit returned `-0.5` at that lag. Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The nine benchmark reference checks also passed on MSVC. The SciPy 1.18.1 ecosystem harness passed 60/60 independent PCG, balanced-reduction, and RTS cases. The raw timing data, verification logs, and file hashes are indexed in `build/performance/results/autocorrelation-real-provenance.json`.

## ARX design assembly profile

The new `benchmark_arx_identification` workload generates deterministic MISO records from planted ARX coefficients. It checks full rank, coefficient error below `2e-8`, and fit residual below `1e-8` before reporting nine-fit medians for three combinations of sample count and parameter count.

I tested assembling the design matrix by contiguous columns, while keeping row-wise recurrence generation and SVD unchanged. Seven paired process medians showed no repeatable speedup, and the change was reverted. The current row-wise implementation remains in `src/arx.cpp`.

### Projected SVD for tall ARX records

When there are at least four usable samples per coefficient, the fitter can factor the max-normalized design with column-pivoted Householder QR. For the original design $X$, column permutation $P$, and scale $s$, the factorization is $XP=sQ[R;0]$. The code computes the SVD of the square factor $R$. It applies the stored reflectors to the observation vector and projects the first coefficient-count entries onto the left singular vectors of $R$. This removes the tall left singular-vector matrix from the calculation. The permutation restores the original channel and lag order. The singular values return to the original units before the rank threshold and ridge filters are applied, and the residual is computed from the original design. The direct Jacobi SVD handles short or wide records, zero and subnormal design scales, and unusable projected decompositions. QR reduction of tall matrices also precedes the square reduction in LAPACK's SVD driver. [LAPACK DGESVDX implementation](https://www.netlib.org/lapack/explore-html/d4/d47/dgesvdx_8f_source.html)

The analytical test uses 1,024 samples from three orthogonal Walsh columns with weights $(1,8,4)$, a non-self-inverse column permutation, and a fourth Walsh component in the observation residual. It checks singular values, relative rank, original channel order, and scaled coefficients and residuals at design scales $2^{-200}$ and $2^{200}$. An unregularized fit truncates the weakest channel, and the positive-ridge fit retains its contribution while reporting the same raw rank.

Two rounds of 11 alternating process pairs used the same benchmark source, GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed nine fits per size, including benchmark checks on coefficient error, rank, and residual. Input record construction took place outside the timed interval.

| Samples | Coefficients | Baseline median, ms | Updated median, ms | First paired speedup | Repeat paired speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 8 | 0.2813 | 0.1349 | 1.93× | 2.01× |
| 4,096 | 32 | 11.5491 | 3.0984 | 3.58× | 3.95× |
| 8,192 | 64 | 86.5185 | 16.5021 | 5.24× | 5.40× |

The new path was faster in 21/22 pairs at 8 and 32 coefficients and in 22/22 at 64 coefficients. Absolute timings shifted between sessions. The ratios compare neighboring processes with alternating run order and apply to these records.

SciPy 1.18.1 with the LAPACK `gesvd` driver independently checked 72 conditioned, ill-conditioned, and rank-deficient fits with and without ridge and at three common scales. Both GCC and MSVC passed all 72 cases. Maximum relative differences in singular values, coefficients, and residuals were `6.24e-15`, `1.63e-11`, and `1.36e-13`, respectively.

The full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). MSVC passed all three benchmark correctness checks. The GCC build with Eigen assertions enabled for the changed translation unit passed the ARX test. All 293 previously recorded SciPy cases and batches passed with the updated library. Raw timing samples, source and binary hashes, and verification logs are indexed in `build/performance/results/arx-projection-provenance.json`.

Build `benchmark_arx_identification` and run the paired comparison against the archived pre-change executable. The reference harness takes a linked executable built from `arx_projection_reference.cpp` and the selected ControlLibrary build.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_arx_identification
$results = 'build/performance/results'
python "$results/compare_arx_projection.py" "$results/arx-projection-baseline.exe" build/performance/gcc-release-current/benchmark_arx_identification.exe "$results/arx-projection-new-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/arx_projection_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/arx_projection_reference_gcc.exe"
python "$results/arx_projection_reference.py" "$results/arx_projection_reference_gcc.exe"
```

| Samples | Terms | Baseline median | Column-fill trial median | Paired speed ratio |
| -------: | ----: | --------------: | -----------------------: | -----------------: |
| 1024 | 8 | 0.1726 ms | 0.1782 ms | 0.97x |
| 4096 | 32 | 6.3023 ms | 6.4640 ms | 0.98x |
| 8192 | 64 | 48.6353 ms | 48.3249 ms | 1.01x |

Observed baseline and trial timing ranges overlapped on all three cases. These measurements do not support changing design assembly for a performance claim.

## Diagonal Kalman prediction profile

The audited candidate detected diagonal prior and process covariances under a diagonal transition, then computed only diagonal covariance entries. Seven paired process runs showed slower results at 32 and 512 states, with no meaningful change at 128 states. Exact structure checks still scan both dense covariance inputs, and the public result owns a dense covariance matrix. The candidate kernel was reverted.

| State dimension | Baseline median | Diagonal-path trial median | Paired speed ratio |
| --------------: | --------------: | -------------------------: | -----------------: |
| 32 | 0.0221 ms | 0.0247 ms | 0.90x |
| 128 | 1.6422 ms | 1.6592 ms | 1.02x |
| 512 | 32.0320 ms | 37.1469 ms | 0.84x |

The current diagonal-transition kernel remains the measured baseline. The new benchmark and mixed-scale diagonal covariance regression test are retained so later structured representations or API changes can be assessed with the same numerical oracle.

## Verified independent-channel RTS path

The backward smoother now uses scalar covariance updates when the transition, filtered covariances, process covariance and next smoothed covariance are exactly diagonal. It avoids normalized dense forecast products and a per-interval symmetric eigensolve on this path. Dense and non-diagonal inputs continue through the existing implementation. Positive-semidefinite validation also recognizes exactly diagonal matrices and checks their diagonal entries directly.

The benchmark uses fixed independent scalar channels with positive process noise and constant filtered variances. It compares all smoothed means, variances and lag-one covariances with independently evaluated scalar RTS recurrences. Seven paired process runs each report the median of nine solves.

| States and nodes | Baseline median | Updated median | Median paired ratio | Baseline run range | Updated run range |
| ---------------: | --------------: | ------------: | -----------------: | -----------------: | ----------------: |
| 8 and 32 | 0.2220 ms | 0.0289 ms | 8.73x | 0.1789–0.2751 ms | 0.0177–0.0356 ms |
| 16 and 64 | 1.6003 ms | 0.1970 ms | 8.24x | 1.0371–2.0397 ms | 0.1259–0.2293 ms |
| 32 and 128 | 12.9177 ms | 1.5097 ms | 7.09x | 8.8846–16.8915 ms | 1.1698–2.7930 ms |

The unit test exercises five independent channels over twelve nodes with signed transitions and varying node variances. Existing mixed-scale, tiny-noise, deterministic, invalid-covariance and batch-conditioning tests continue to pass. Timing claims apply to exact diagonal structures measured here. The end-to-end benchmark includes input validation and dense result creation.

## Dense coupled RTS validation profile

This profile measures the dense linear-Gaussian path of `smooth_rts` with dense stable transitions, correlated positive-definite initial, process, and measurement covariances, and full-rank measurement maps. The cases use `(n, nodes) = (4,16), (8,32), (16,32)`; the output dimension is `min(4,n)`. A deterministic forward filter recurrence creates the filtered record. Fixture construction is outside timing. The timed call includes record validation, dense backward smoothing, output covariance checks, and result allocation.

The independent reference constructs the joint Gaussian distribution over the full state trajectory, stacks every measurement, and conditions the trajectory once using a batch innovation solve. Each result must be complete, and scaled errors in smoothed means, covariances, and lag-one covariances must each be below `2e-8`; covariance symmetry error must be below `1e-10`. Two warmups precede nine measured calls in each process. Seven GCC Release pairs alternate baseline/current order.

| States, nodes | Baseline median | Current median | Paired baseline/current | Baseline process range | Current process range | Paired processes favoring current |
| ------------: | --------------: | ------------: | ---------------------: | --------------------: | -------------------: | -------------------------------: |
| 4, 16 | 0.1099 ms | 0.0646 ms | 1.713x | 0.0772–0.1127 ms | 0.0410–0.0669 ms | 7/7 |
| 8, 32 | 0.3721 ms | 0.2479 ms | 1.698x | 0.3547–0.4705 ms | 0.2005–0.2776 ms | 7/7 |
| 16, 32 | 1.2386 ms | 0.5532 ms | 2.257x | 1.2208–1.7510 ms | 0.5442–0.5737 ms | 7/7 |

For this comparison, `src/kalman_smoother.cpp` is byte-identical in the two build trees; the called PSD helper is the changed implementation. The speedups apply to these dense RTS workloads. They do not establish faster runtime for diagonal smoothing or other APIs. GCC timings used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. The same dense RTS cases passed their batch-reference checks in MSVC Release; MSVC timings are not compared. Rebuild with `cmake --build build/performance/gcc-release-baseline --target benchmark_kalman_smoother` and `cmake --build build/performance/gcc-release-current --target benchmark_kalman_smoother`, then repeat seven alternating process pairs from the repository root:

```powershell
for ($pair = 1; $pair -le 7; $pair++) {
    if ($pair % 2 -eq 1) { $order = @('current', 'baseline') }
    else { $order = @('baseline', 'current') }
    foreach ($name in $order) {
        & "build/performance/gcc-release-$name/benchmark_kalman_smoother.exe" --dense
        if ($LASTEXITCODE -ne 0) { throw "RTS benchmark failed for $name" }
    }
}
```

Paired raw records and summaries are `build/performance/results/dense-rts-validator-paired-7-runs.txt` and `build/performance/results/dense-rts-validator-summary.log`.

## Verified blocked particle covariance accumulation

The particle summary now accumulates weighted centered outer products in blocks of at most 256 particles. This keeps scratch storage bounded by the state dimension and avoids one small rank update per particle. The weighted mean, normalized weights, covariance definition and failure/rollback behavior remain unchanged.

The benchmark fixes particle states and a nonuniform likelihood, then compares mean and covariance with a long-double weighted reference. Seven paired process runs report the median of nine estimate calls.

| Particles | State dimension | Baseline median | Updated median | Median paired ratio |
| --------: | --------------: | --------------: | ------------: | -----------------: |
| 1000 | 2 | 0.0112 ms | 0.0097 ms | 1.13x |
| 10000 | 8 | 0.3184 ms | 0.1317 ms | 2.11x |
| 10000 | 32 | 2.5476 ms | 1.0943 ms | 2.80x |
| 50000 | 8 | 1.6037 ms | 0.6955 ms | 2.11x |

The smallest case has overlapping per-process timing ranges. For the three larger workloads, each of the seven paired process ratios favored blocked accumulation. Existing tests for common likelihood offsets, rare weight on a large state, unrepresentable covariance rollback and resampling continue to pass.

## Welch frequency-response profile

The `benchmark_welch_frequency_response` workload uses a deterministic 65,536-sample sinusoid delayed by three samples with gain 0.8. It measures two Hann-window segment lengths with 50% overlap. Both versions match the analytic complex response within the reference tolerance and report coherence equal to one at the excited bin.

The following values are medians from seven paired processes, each of which measures nine runs.

| Segment length | Baseline median | Updated-tree median | Paired speed ratio |
| -------------: | --------------: | ------------------: | -----------------: |
| 512 | 1.2423 ms | 1.5257 ms | 0.91x |
| 2048 | 1.4121 ms | 1.4114 ms | 1.00x |

The timing ranges overlap at both sizes. No Welch implementation change is justified by these cases. The benchmark remains available for future record-length, overlap, and window comparisons.

### Convolution FFT for Welch segments with large prime factors

The default Eigen FFT backend uses a generic butterfly for large prime factors. For these lengths, the Welch estimator can use Bluestein's identity to compute the same segment DFT by convolution. It forms the chirp phase from the integer residue of $j^2$ modulo $2N$, corrects the DC and even Nyquist bins with real sums, and reuses a padded power-of-two convolution plan across segments and channels. Input and output transforms remain separate. The convolution changes the internal transform length. Welch still reports bins at the original frequencies and forms gain and coherence from the original segment statistics. [SciPy chirp z-transform reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.CZT.html)

The branch is eligible on default KissFFT builds when a segment has a prime factor of at least 127 and the input floor is at least `1e-12`. The padding must fit the backend's integer plan key. FFTW and MKL builds use their configured FFT strategy. If the convolution result places an input amplitude near its excitation threshold or has nearly cancelled output at an excited bin, the estimator recomputes the accumulators using the native transform. The amplitude margin is a dispatch heuristic. It does not certify forward error.

The broadband fixture uses a deterministic noisy delayed-input mixture, about half-segment overlap, and both window types. It compares every bin against direct DFT sums. Two rounds of seven alternating GCC 16.2.0 Release (`-O3 -DNDEBUG`) process pairs used Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed seven calls. Reference construction and checks were outside timing.

| Segment length | Segments | Baseline / updated median, ms | First / repeat paired speedup | Faster pairs |
| ---: | ---: | ---: | ---: | ---: |
| 257 | 22 | 5.0900 / 1.0626 | 5.14× / 4.68× | 14/14 |
| 509 | 22 | 19.0157 / 1.1390 | 20.61× / 20.79× | 14/14 |
| 1,009 | 22 | 88.6643 / 2.5687 | 33.10× / 24.43× | 14/14 |
| 1,018 | 23 | 49.4564 / 3.5161 | 13.21× / 12.04× | 14/14 |

Marginal medians are from the first round, and paired speedups use neighboring processes. The controls at 256, 512, and 1,024 samples produced paired ratios of 0.95×, 0.98×, and 1.05× with overlapping timings. The accelerated fixtures agreed with the direct DFT to within `1.40e-14` absolute gain error and `4.78e-15` absolute coherence error. Regression cases cover odd and even multitone delay, real Nyquist, weak output, the zero-floor native path, and both sides of the power threshold.

SciPy 1.18.1 Welch and cross-spectral density functions independently verified 28 cases with changing overlap, windows, detrending, and record scales. The archived and updated solver builds passed. The updated maximum normalized gain, coherence, and grid differences were `9.12e-15`, `2.65e-14`, and `3.56e-15 rad/s`. GCC and MSVC Release passed 52/52 and 51/51, and the assertions-enabled GCC frequency-response design test passed. Both compiler builds passed the delayed-tone control, and MSVC passed both broadband modes. All 497 earlier independent cases and batches passed with the updated library. Raw timing samples, reference code, and verification logs are indexed in `build/performance/results/welch-chirp-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_welch_frequency_response
$results = 'build/performance/results'
python "$results/compare_welch_chirp.py" "$results/welch-chirp-baseline.exe" build/performance/gcc-release-current/benchmark_welch_frequency_response.exe "$results/welch-chirp-new-pairs" prime
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/welch_chirp_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/welch_chirp_reference_gcc.exe"
python "$results/welch_chirp_reference.py" "$results/welch_chirp_reference_gcc.exe"
```

## Verified Dormand–Prince stage reuse

The adaptive Dormand–Prince loop previously materialized each Runge–Kutta input-stage vector on every attempted step. It now allocates its stage inputs and embedded solution work vectors once per integration and overwrites their contents on subsequent steps. The Butcher tableau, error estimator, acceptance logic, event localization, callback count for this stage-buffer-only comparison, and public result remained the same.

The benchmark runs the same diagonal linear systems against preserved baseline and updated libraries with GCC 16.2.0, Eigen 3.4.1, Windows x64, Release, and an AMD Ryzen 7 8840HS. Each process warms up twice and reports the median of nine batches of 16 solves. Seven paired processes alternate baseline and updated order. Model and initial-state construction and the exact-solution error check are outside the timed interval. Timed solves include integration, callback evaluation, accepted-state history, and result construction. Accepted steps are reported alongside elapsed time.

| State dimension | Baseline median | Updated median | Median paired ratio | Observed baseline range | Observed updated range |
| --------------: | --------------: | -------------: | ------------------: | ----------------------: | ---------------------: |
| 2 | 0.0569 ms | 0.0435 ms | 1.30x | 0.0565–0.0591 ms | 0.0433–0.0445 ms |
| 16 | 0.3939 ms | 0.3374 ms | 1.19x | 0.3905–0.4075 ms | 0.3245–0.5010 ms |
| 64 | 1.7217 ms | 1.6759 ms | 1.04x | 1.6939–2.8201 ms | 1.6206–1.7195 ms |

Each baseline and updated pair had identical accepted-step counts of 6, 26, and 26 respectively. Their maximum endpoint errors also matched at approximately `8.63e-10`, `3.62e-9`, and `5.86e-9`. The two smaller workloads show a repeatable reduction. Timing ranges overlap for dimension 64, so that case does not establish a speedup.

### FSAL endpoint derivative reuse

The Dormand–Prince 5(4) pair is FSAL: its seventh stage evaluates the derivative at the accepted fifth-order endpoint. The integrator now carries that derivative into the next step as `k1`. After a rejected step, the start time and state are unchanged, so the same `k1` is retained for the retry. A terminal event exits before the cached derivative can be used again; requested-time boundaries, reverse integration, and nonterminal events preserve the accepted endpoint.

The regression tests count RHS calls for fixed forward and reverse steps, a nonterminal event, a terminal event, and a forced-rejection problem that also lands on an exact requested time. A one-attempt budget check confirms that exhaustion preserves the last accepted state and prefix. For (A) attempts, the baseline evaluates `7*A` RHS callbacks. The FSAL path evaluates `6*A + 1`; this formula is checked in the rejection test as well as against the performance workload. Existing analytic endpoint, event-time, and requested-time checks remain in place.

The benchmark uses the same deterministic diagonal linear systems as the stage-buffer profile at 2, 16, and 64 states. It checks every endpoint against the analytic solution, reports accepted and rejected steps and RHS calls, performs two warmups, and times nine batches of 16 solves. Seven GCC Release process pairs alternate baseline/current order. Both binaries use the same `model_numerics.cpp`; the baseline build uses the saved pre-FSAL `src/ode.cpp` and the current build uses the updated source.

| State dimension | Accepted / rejected per solve | RHS calls, baseline / current | Baseline median | Updated median | Median paired ratio | Pairs favoring updated |
| --------------: | ----------------------------: | --------------------------: | --------------: | -------------: | ------------------: | ---------------------: |
| 2 | 6 / 0 | 42 / 37 | 0.0540 ms | 0.0504 ms | 1.069x | 6/7 |
| 16 | 26 / 0 | 182 / 157 | 0.4032 ms | 0.3703 ms | 1.088x | 6/7 |
| 64 | 26 / 0 | 182 / 157 | 2.1369 ms | 1.9283 ms | 1.114x | 7/7 |

Endpoint errors stayed at `8.63e-10`, `3.62e-9`, and `5.86e-9` for the three sizes; accepted-step counts were unchanged. Process ranges overlap at 2 and 16 states, while the 64-state ranges separate (`2.1232–2.2003 ms` baseline and `1.9081–1.9673 ms` updated). The observed runtime reductions are limited to these diagonal autonomous workloads. The callback count fell by one per attempted step after the first, which also applies when retries reject a step; the forced-rejection test verifies that case independently.

The profile used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, Release, and an AMD Ryzen 7 8840HS. Rebuild `benchmark_model_numerics` in `build/performance/gcc-release-baseline` and `build/performance/gcc-release-current`, then run `build/performance/results/run_dormand_prince_fsal_pairs.ps1` and `build/performance/results/summarize_dormand_prince_fsal_pairs.py`. The raw paired records, summary, saved pre-FSAL implementation, and source hashes are in `build/performance/results/dormand-prince-fsal-paired-7-runs.txt`, `build/performance/results/dormand-prince-fsal-summary.txt`, `build/performance/results/ode-pre-fsal.cpp`, and `build/performance/results/dormand-prince-fsal-provenance.json`. MSVC Release passed `test_ode`, the same benchmark correctness checks, and full CTest 50/50. GCC Release full CTest passed 51/51. The MSVC benchmark output and both CTest logs are in `build/performance/results/dormand-prince-fsal-msvc-release.txt`, `build/performance/results/dormand-prince-fsal-gcc-ctest.log`, and `build/performance/results/dormand-prince-fsal-msvc-ctest.log`; no cross-compiler timing claim is made.

These are candidates for measurement. Changes are selected only after the recorded baseline identifies a meaningful cost.

## Direct Dormand–Prince embedded error

Dormand–Prince now computes the error from the difference of the fifth- and fourth-order tableau weights. Computing the increment difference before adding it to the state preserves errors below the spacing of the rounded endpoint estimates. The weights sum to zero. Using differences relative to the final derivative therefore cancels a constant RHS exactly. If a stage difference overflows, the solver applies the small error weights to each derivative before adding the terms. The stage and endpoint formulas also form each fractional coefficient before multiplying by the derivative or step length, avoiding overflow in large integer numerators.

The regression with `x(0) = 2^53` and `x′ = t⁴` permits one unit-length trial. Its exact embedded difference is `71/270000`, above the absolute tolerance of `1e-4`. The two rounded endpoint estimates coincide at this offset. The updated solver rejects the trial and preserves the initial history. Other tests check unit integrals at step sizes `2^-1016` and `2^1023`, and the finite weighted increment for opposite-sign derivatives whose difference overflows.

Eleven alternating GCC Release process pairs used the existing diagonal workloads at dimensions 2, 16, and 64. Each process median summarizes nine batches of 16 solves after two warmups. The interval is `[0,1]`, with absolute tolerance `1e-9` and relative tolerance `1e-8`. All pairs matched accepted and rejected step counts and the FSAL call count. The largest measured endpoint errors were `8.63e-10`, `3.62e-9`, and `5.86e-9` in both builds at the printed precision.

| States | Baseline median (ms per batch) | Updated median (ms per batch) | Median paired ratio | Pairs faster | RHS calls per solve |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0545 | 0.0510 | 1.047× | 10/11 | 37 |
| 16 | 0.3947 | 0.3048 | 1.291× | 11/11 | 157 |
| 64 | 1.9724 | 1.6624 | 1.205× | 11/11 | 157 |

Process ranges separated at 16 states, from 0.3483–0.6635 ms at baseline to 0.2763–0.3434 ms after the change. Ranges overlapped at 2 and 64 states. The results apply to the combined tableau evaluation and error update on the measured workloads. The adaptive controller can make different step choices on other problems.

The timing build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Rebuild `benchmark_model_numerics` with `cmake --build build/performance/gcc-release-current --target benchmark_model_numerics`. The baseline and candidate executables and the prior ODE source are saved under `build/performance/results` with the prefix `dopri-error-`. Run `benchmarks/compare_dormand_prince.py` with the two executable paths and an output directory. The raw timing data and CSV summary are under `build/performance/results/dopri-error-pairs`. Source and executable hashes and verification logs are recorded in `build/performance/results/dopri-error-provenance.json`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC Release targets were rebuilt before CTest passed 51/51. All three Dormand–Prince benchmark cases passed their reference checks under MSVC. The GCC independent reference harness passed all 60 SciPy comparisons.

## Additional candidates from independent audits

The following paths still need benchmarks. None of the candidate directions below is a recorded optimization until the same workload passes its numerical checks and shows a repeatable reduction in cost.

| Area | Measured question | Numerical acceptance |
| ---- | ----------------- | -------------------- |
| Adaptive and implicit ODE solvers | FSAL is now measured on diagonal autonomous models; extend it to coupled, nonautonomous, and rejection-heavy workloads. Does reuse of implicit Euler Newton factorization reduce solve time after including setup? | Endpoint error against analytic solutions, requested-time equality, event-time and reset-side error, accepted and rejected steps, callback counts, and unchanged failure status. |
| Other estimator paths | UKF has diagonal nonlinear, dense-covariance coupled linear, and PSD-kernel profiles; continuous-discrete EKF now has affine dense-covariance prediction, held-input allocation, and dense correlated correction profiles; nonlinear MHE has a planted-trajectory profile. Extend UKF and continuous-discrete EKF to coupled nonlinear models, broaden correction state/measurement ratios, and extend MHE to noisy and active-bound windows. | Compare against linear Gaussian conditioning, analytic nonlinear moments, covariance invariants, fixed random seeds, and explicit status/failure checks. |
| Dense and sparse optimization | Multiple shooting allocates an `(H(n+p)) × (H(n+m))` dense constraint Jacobian even though fixed-size stage and path constraints have only `O(H)` nonzero blocks. A sparse nonlinear-constraint/QP route is a larger structural candidate than assembly-copy changes; the current callback and dense SQP backend do not preserve that sparsity. An opt-in phase profile at 11, 21, 41, and 81 nodes shows dense QP setup and ADMM solve dominate the measured end-to-end workload, while constraint and row assembly are much smaller. The current Hessian is dense BFGS, so sparse Jacobian storage alone cannot produce a sparse QP. | Compare setup and repeated-solve time, memory, original-coordinate objective, primal feasibility, stationarity, duality and complementarity diagnostics, iteration status, and active-set solutions on independent cases. Add irregular sparsity and warm-started changing objectives. |
| Nonlinear MPC and MHE | Coupled nonlinear MHE now covers deterministic nonzero measurement residuals and three active bounds per node. Coupled nonlinear MPC covers simultaneous upper and lower path constraints. Profile changing path activity, active state bounds in MPC, and successive warm-started MHE windows. | Dynamics defects, constraint violations, stationarity, objective, analytic or independent posterior references, warm-start validity, and failure counts. |
| Robotics and rigid-body dynamics | How do public validation, transient allocations, and dense matrix operations scale with chain size? Existing profiles cover serial-chain FK/Jacobians and mixed-joint mass, inverse, and forward dynamics from 2 to 128 joints. Other chain geometries and contacts remain unmeasured. | Independent transform products and finite-difference Jacobians, rigid-body equation residuals, mass symmetry and positive definiteness, and inverse/forward dynamics round trips. |
| ARX and output sensitivity | What costs dominate tall design-matrix assembly, SVD, repeated parameter sensitivities, and output storage? | Planted coefficients and held-out predictions, fit rank and residuals, plus whole-trajectory finite-difference sensitivities at multiple perturbation sizes. |
| Broader identification and sensitivity workloads | How do model order, record length, parameter count, and output count affect fitting and sensitivity cost? | Planted coefficients and held-out predictions, rank, residual, and whole-experiment finite differences. |

## Rejected SQP assembled-row move trial

`quadratic_step` assembles an exact dense QP row matrix and passes it by copy to the owning `PreparedQuadraticProgram` constructor. I tested transferring the one-shot row matrix by move construction. The relaxed fallback builds a separate matrix, so the trial did not change fallback behavior. A dedicated baseline source tree matched the measured build across 95 compilation files apart from `src/nonlinear_program.cpp`; the post-change implementation was tested against the same nonlinear multiple-shooting workload.

Seven paired GCC Release processes alternated baseline/current order. Each process median summarizes nine cold solves. The benchmark requires successful SQP termination at its feasibility, stationarity, and complementarity tolerances, and checks the planted trajectory, objective, bounds, active path multiplier, and dynamics defects. Reported mean iteration counts matched for each baseline/current process pair.

| Nodes | Baseline median | Trial median | Median paired baseline/trial | Pairs favoring trial |
| ----: | --------------: | ------------: | ---------------------------: | -------------------: |
| 11 | 7.348 ms | 7.409 ms | 0.960x | 2/7 |
| 21 | 27.395 ms | 29.875 ms | 0.945x | 2/7 |
| 41 | 156.120 ms | 165.329 ms | 0.988x | 2/7 |

Process ranges overlapped in all three cases. The trial did not reduce end-to-end solve time and was reverted. No speed claim is made. The raw measurements, summary, one-file source manifest, and provenance record are `build/performance/results/nlp-qps-row-copy-paired-7-runs.txt`, `build/performance/results/nlp-qps-row-copy-summary.txt`, `build/performance/results/nlp-qps-row-copy-source-manifest.json`, and `build/performance/results/nlp-qps-row-copy-trial-provenance.json`. Reproduce the paired profile with `powershell -File build/performance/results/run_nlp_qp_row_copy_pairs.ps1` and `powershell -File build/performance/results/summarize_nlp_qp_row_copy_pairs.ps1`.

## Opt-in multiple-shooting phase profile

`CONTROLLIBRARY_ENABLE_NLP_PROFILE` compiles internal timers for the multiple-shooting benchmark. The option defaults off; the normal library and tests do not include these timers. The profile separates multiple-shooting constraint-callback time and buffer initialization from exact-QP row/bound assembly, `PreparedQuadraticProgram` setup/factorization, and ADMM solve time. The existing constrained four-state, two-input workload runs at horizons 10, 20, 40, and 80 with one path constraint per interval. Its planted trajectory, bounds, defects, active multiplier, objective, solver status, and KKT convergence checks remain enabled.

For horizon `H`, the decision dimension is `D = H(n+m)` and the constraint count is `C = H(n+p)`, where `p=1`. The dense shooting Jacobian stores `C×D` doubles; the dense QP row matrix stores `(D+C)×D` doubles. Three independent GCC Release profiles ran two warmups and nine measured solves per horizon. End-to-end time is the median of those solves; phase times are the mean over the same nine solves, then summarized by the median across profiles. These instrumented phase times diagnose cost and are not compared as production-build timings.

| Nodes | Dense shooting Jacobian | Dense QP row matrix | End-to-end median (range) | Constraint callback mean | Buffer initialization mean | QP assembly mean | QP setup/factor mean | QP ADMM solve mean | Exact calls / ADMM iterations per solve | Outer iterations / function evaluations |
| ----: | ----------------------: | ------------------: | -----------------------: | -----------------------: | ------------------------: | ---------------: | ------------------: | -----------------: | --------------------------------------: | -------------------------------------: |
| 11 | 24.0 kB | 52.8 kB | 8.320 ms (7.534–12.801) | 0.148 ms | 0.113 ms | 0.170 ms | 3.233 ms | 4.379 ms | 8 / 425 | 8 / 9 |
| 21 | 96.0 kB | 211.2 kB | 34.207 ms (28.399–50.204) | 0.446 ms | 0.299 ms | 0.767 ms | 14.195 ms | 19.225 ms | 8 / 425 | 8 / 9 |
| 41 | 384.0 kB | 844.8 kB | 197.545 ms (153.141–266.256) | 1.283 ms | 0.985 ms | 1.410 ms | 71.833 ms | 115.424 ms | 9 / 450 | 9 / 10 |
| 81 | 1.536 MB | 3.379 MB | 1486.365 ms (1130.730–2005.831) | 2.947 ms | 0.188 ms | 7.134 ms | 613.153 ms | 912.346 ms | 9 / 450 | 9 / 10 |

The exact QP setup and ADMM solve times are much larger than constraint-callback and QP row assembly times in this fixture. The exact QP used 53.1 ADMM iterations per call at 11 and 21 nodes and 50 at 41 and 81 nodes; none exhausted its iteration budget. Constraint callback counts were one initial evaluation plus one candidate for each SQP iteration, so this workload did not reject line-search trials. Process timing ranges broaden at long horizons, especially at 81 nodes; the profiler supports phase-cost estimates, not a production speedup claim. Replacing the dense Jacobian alone would leave the main measured cost in the dense QP path. An end-to-end sparse route must also address the dense BFGS Hessian and compare sparse setup, factorization, iterations, memory, and convergence on the same workloads. The existing sparse QP backend accepts sparse positive-definite Hessians and sparse fixed constraint matrices, but this phase profile does not establish a sparse multiple-shooting speedup.

The profiling build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Reconfigure with `powershell -File build/performance/results/configure_multiple_shooting_phase_profile.ps1`, build `benchmark_multiple_shooting` in `build/performance/gcc-release-nlp-phase-profile`, and run `powershell -File build/performance/results/run_multiple_shooting_phase_profile.ps1` followed by `powershell -File build/performance/results/summarize_multiple_shooting_phase_profile.ps1`. Raw output, summary, and provenance are `build/performance/results/multiple-shooting-phase-profile-3-runs.txt`, `build/performance/results/multiple-shooting-phase-profile-summary.txt`, and `build/performance/results/multiple-shooting-phase-profile-provenance.json`.

## Dense QP Hessian validation with Cholesky

The prepared dense QP solver now tries Cholesky on the normalized, symmetrized Hessian after subtracting a diagonal margin of `8 n ε ||P_normalized||∞`. A successful factorization takes the fast path. Otherwise, the eigenvalue check uses the unshifted matrix and its existing threshold of `-8 n ε`. The margin applies only to the validation copy. The ADMM system, iteration budget, and original-coordinate residual checks use the same matrices and tolerances as before.

The regression uses a four-variable Hessian with an unrelated weight of `2^60`. The minimum eigenvalue of its normalized three-variable block is analytically `+8ε`, `0`, `-8ε`, or `-128ε`. The first three cases must remain admissible and return the unique feasible zero point with zero residuals. The fourth must be rejected. This checks both the curvature threshold and restoration of the unshifted diagonal.

Nine alternating GCC Release process pairs used the same four-state, two-input multiple-shooting benchmark at horizons 10, 20, and 40. Times include the entire solve and are medians of nine solves per process. The linear cases check the complete control trajectory, dynamics defects, and objective against a Riccati reference. The nonlinear cases use feasibility and optimality tolerances of `1e-7` and `1e-6` and check state and control errors, objective, defects, feasibility, and signed path multipliers against the planted solution. Both builds reported the same outer iteration counts.

| Workload | Horizon | Baseline median (ms) | Updated median (ms) | Median paired ratio | Pairs faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 10 | 4.643 | 4.148 | 1.119× | 8/9 |
| Linear | 20 | 19.961 | 15.126 | 1.233× | 8/9 |
| Linear | 40 | 83.755 | 72.889 | 1.138× | 9/9 |
| Nonlinear | 10 | 8.780 | 7.984 | 1.111× | 8/9 |
| Nonlinear | 20 | 33.623 | 29.676 | 1.122× | 9/9 |
| Nonlinear | 40 | 181.977 | 168.174 | 1.049× | 7/9 |

Process ranges overlap in all six cases. At horizon 40, the nonlinear process medians ranged from 173.350 to 446.482 ms at baseline and from 161.700 to 332.662 ms after the change. The observed benefit applies to these coupled workloads. Preparation for singular or nearly singular Hessians still incurs the spectral check.

The timing build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Build `benchmark_multiple_shooting` with `cmake --build build/performance/gcc-release-current --target benchmark_multiple_shooting`. The baseline source and both executables are saved as `dense-qp-curvature-baseline.cpp`, `dense-qp-curvature-baseline.exe`, and `dense-qp-curvature-candidate.exe` under `build/performance/results`. Run `benchmarks/compare_multiple_shooting.ps1` with the two executable paths and an output directory, adding `-Nonlinear` for the nonlinear cases. The raw measurements and summaries are in `build/performance/results/dense-qp-curvature-linear` and `build/performance/results/dense-qp-curvature-nonlinear`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC Release targets were rebuilt, the nonlinear shooting benchmark passed its reference checks, and CTest passed 51/51. The MSVC all-target build stalled and was stopped. The GCC independent reference harness passed 60 comparisons for PCG, balanced model reduction, and RTS smoothing with SciPy 1.18.1. Artifact hashes and verification logs are recorded in `build/performance/results/dense-qp-curvature-provenance.json`.

## Omitting unbounded rows from SQP subproblems

The SQP solver selects rows with at least one finite bound once per nonlinear solve. Each exact QP uses these rows and scatters the signed multipliers back into the original constraint and variable order, with zeros for omitted rows. This reduces the row count in equilibration, formation of the normal matrix, and ADMM matrix-vector products. The dense Hessian and factorization dimensions remain the same. Free rows affect the numerical path of ADMM, so an unsuccessful compact solve triggers the full exact QP before any relaxation. That retry can consume a second inner QP iteration budget.

The four-state, two-input benchmark keeps all dynamics equalities. With horizon `H`, the linear case uses `4H` rows instead of `10H`, and the nonlinear case with input and path bounds uses `7H` instead of `11H`. At 40 intervals this changes the coefficient storage for one dense QP row matrix from 768.0 to 307.2 kB and from 844.8 to 537.6 kB, respectively. These sizes count stored doubles and exclude copies, factorization storage, and the original shooting Jacobian.

Nine alternating GCC Release process pairs used the same deterministic workloads and validation described above. The nonlinear case used feasibility and optimality tolerances of `1e-7` and `1e-6`. Both versions matched the independent trajectories and reported the same outer iteration counts. The new unit tests verify signed multipliers in the original row order, successful full-QP retry with a one-iteration budget, retention of the accepted candidate on budget exhaustion, and elastic recovery from an inconsistent linearized equality.

| Workload | Horizon | Baseline median (ms) | Compact median (ms) | Median paired ratio | Pairs faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 10 | 4.219 | 3.309 | 1.378× | 8/9 |
| Linear | 20 | 16.809 | 14.978 | 1.383× | 7/9 |
| Linear | 40 | 84.439 | 54.473 | 1.460× | 8/9 |
| Nonlinear | 10 | 7.749 | 6.548 | 1.195× | 9/9 |
| Nonlinear | 20 | 29.914 | 25.153 | 1.197× | 8/9 |
| Nonlinear | 40 | 169.693 | 136.820 | 1.235× | 9/9 |

Process ranges overlap in every case. At horizon 40, the linear process medians ranged from 72.607 to 120.401 ms at baseline and from 48.399 to 95.295 ms with compact rows. The nonlinear ranges were 162.339–212.573 ms and 132.448–169.924 ms. Timings are end-to-end measurements for these fixtures. Cases that use the full retry may cost more.

The build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Build `benchmark_multiple_shooting` with `cmake --build build/performance/gcc-release-current --target benchmark_multiple_shooting`. The builds used the same harness in the same build tree, with only `src/nonlinear_program.cpp` changed in the library. Reproduce the pairs with `benchmarks/compare_multiple_shooting.ps1`, passing `sqp-compact-baseline.exe` and `sqp-compact-candidate.exe` from `build/performance/results` and an output directory. Add `-Nonlinear` for the nonlinear case. The archived baseline kernel, executable hashes and logs are recorded in `build/performance/results/sqp-compact-provenance.json`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC Release targets were rebuilt before running CTest, which passed 51/51. The nonlinear shooting benchmark passed all reference checks under MSVC. The GCC independent reference harness passed all 60 SciPy comparisons.

## Direct equality QP steps in SQP

The SQP solver tries a direct solve when every retained subproblem row is a finite equality. Eligibility uses the original bounds before shifting to step coordinates. Fixed variable bounds are equality rows, and omitted free rows still get zero multipliers in the public result.

For the local problem `min 0.5 pᵀ H p + gᵀ p` subject to `E p = b`, the solver scales each equality by the infinity norm of its row. With `H = L Lᵀ`, it forms `W = L⁻¹ E_scaledᵀ` through a triangular solve and factors the Schur matrix `Wᵀ W`. It solves for the equality multipliers and recovers the step through the transposed triangular factor. The Hessian and Schur factors must both report finite estimated reciprocal condition numbers above `sqrt(ε)`. The solver then checks componentwise feasibility and stationarity using the original coefficients, recovered multipliers, and the same QP tolerances as the existing splitting solver. Rank deficiency, excessive conditioning, and failed residual checks lead to the existing splitting and elastic paths.

The unit tests cover equality row scales of `2^-30`, `1`, and `2^30` with a fixed variable, signed multipliers, and a one-step splitting budget. They also check invalid QP options and a consistent set of dependent equalities with nonunique multipliers. The instrumented linear shooting run accepted all 54 direct attempts over nine measured solves at each horizon of 10, 20, and 40, with zero ADMM iterations. Outer SQP counts remained at six. All three horizons satisfied the Riccati control, trajectory defect, and objective checks.

Nine alternating GCC Release process pairs timed the four-state, two-input benchmark with profiling disabled. Each process median summarizes nine complete solves. The linear workload uses default SQP feasibility and optimality tolerances of `1e-6` and `1e-5`. The control error limit is `2e-4`, the maximum dynamics defect limit is `2e-7`, and the objective error limit is `1e-5`.

| Linear shooting horizon | Baseline median (ms) | Direct median (ms) | Median paired ratio | Pairs faster |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 3.077 | 0.758 | 3.924× | 9/9 |
| 20 | 11.857 | 3.615 | 3.175× | 9/9 |
| 40 | 53.939 | 17.184 | 3.165× | 9/9 |

Process ranges did not overlap at any linear horizon. At horizon 40 they were 49.808–61.689 ms at baseline and 15.129–19.092 ms with direct steps. The nonlinear control workload has path inequalities, so it remains on the splitting path. Its process ranges overlapped and its median paired ratios were 1.009×, 1.017×, and 1.021×. These results establish a speedup for the measured equality-only workloads. They leave performance on rank-deficient or ill-conditioned problems unquantified.

The timing build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Rebuild `benchmark_multiple_shooting` with `cmake --build build/performance/gcc-release-current --target benchmark_multiple_shooting`. Run `benchmarks/compare_multiple_shooting.ps1` with the archived `sqp-equality-baseline.exe` and `sqp-equality-candidate.exe` under `build/performance/results`, supplying an output directory. Add `-Nonlinear` for the control workload. The uninstrumented harness is identical in both builds. A build with `CONTROLLIBRARY_ENABLE_NLP_PROFILE=ON` reports direct-solve counts separately from splitting iterations. Exact source and executable hashes, raw timings, and validation logs are recorded in `build/performance/results/sqp-equality-provenance.json`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC Release targets were rebuilt before running CTest, which passed 51/51. The linear shooting benchmark passed all reference checks under MSVC. The GCC independent reference harness passed all 60 SciPy comparisons.

## Literature for structured optimal-control QPs

The structural next step follows optimal-control QP methods that preserve stage variables and local dynamics coupling. HPIPM distinguishes generic dense QPs from stage-structured OCP QPs and solves the latter with a Riccati factorization whose complexity is linear in horizon length when stage dimensions are fixed ([HPIPM paper](https://arxiv.org/abs/2003.02547)). acados uses multiple-shooting discretization and stage-structured SQP/QP components ([acados paper](https://arxiv.org/abs/1910.13753)). For least-squares objectives, acados also describes a stage-wise Gauss–Newton Hessian approximation; it avoids second-order sensitivities but has linear local convergence and can be semidefinite, so regularization and convergence checks remain necessary. The current multiple-shooting cost callback returns gradients but not residual Jacobians or Hessian blocks, so a Gauss–Newton route would require an explicit stage-curvature interface or a separate structured approximation. OSQP supports sparse convex QPs and factorization reuse when the coefficient matrix stays fixed ([OSQP paper](https://web.stanford.edu/~boyd/papers/osqp.html)); this SQP changes both the BFGS Hessian and constraint Jacobian between outer iterations, so that reuse would not directly apply across those iterations. A candidate implementation therefore needs a structure-preserving Hessian strategy as well as sparse constraint storage, and must be measured against the current dense path on identical problems.

## Rejected exact-QP primal warm start

The exact SQP QP now has measured setup and ADMM costs, so I tested using the predicted remainder of the previous accepted SQP step as its primal warm start. If that solve did not converge, the solver retried from the cold start before using the existing relaxed fallback. A 96-file manifest isolates `src/nonlinear_program.cpp` in the trial. The trial passed the nonlinear-program, multiple-shooting, and MHE tests.

Seven paired GCC Release processes compare the constrained nonlinear multiple-shooting workload at 11, 21, and 41 nodes. Each process median summarizes nine cold solves; baseline and trial reported the same outer iteration counts.

| Nodes | Baseline median | Trial median | Median paired ratio (baseline / trial) | Pairs favoring trial |
| ----: | --------------: | ------------: | ------------------------------------: | -------------------: |
| 11 | 10.880 ms | 11.295 ms | 0.887x | 2/7 |
| 21 | 45.852 ms | 43.752 ms | 0.987x | 3/7 |
| 41 | 237.385 ms | 253.153 ms | 1.082x | 5/7 |

Process ranges overlap at every horizon. In the profiled four-state, two-input workload, exact-QP ADMM iteration totals were unchanged between baseline and trial: 425 per solve at 11/21 nodes and 450 at 41/81 nodes. The trial did issue seven or eight warm-started QP calls per solve, but the accepted line searches took their first candidate, so the predicted remainder was zero. This workload therefore provides no evidence of a warm-start benefit. The change was reverted and no speed claim is made. `build/performance/results/nlp-qps-warmstart-trial-provenance.json` lists hashes for the archived baseline/trial sources and binaries, raw pairs, and profile outputs. Reproduce the end-to-end pairs with `powershell -File build/performance/results/run_nlp_qp_warmstart_end_to_end_pairs.ps1` and summarize with `powershell -File build/performance/results/summarize_nlp_qp_warmstart_end_to_end_pairs.ps1`.

## Rejected looser inner-QP tolerance trial

I tested changing the SQP inner-QP tolerance cap from 10% to 50% of the outer feasibility/optimality tolerances. The QP backend still checks primal and stationarity residuals in original coordinates, and the outer solver still applies its existing KKT and merit tests. A 96-file manifest isolates `src/nonlinear_program.cpp`; the factor-0.5 trial passed the nonlinear-program, multiple-shooting, and MHE tests.

Seven paired GCC Release processes used the same constrained nonlinear multiple-shooting workload. Each process median summarizes nine cold solves.

| Nodes | Baseline median | Trial median | Median paired ratio (baseline / trial) | Pairs favoring trial |
| ----: | --------------: | ------------: | ------------------------------------: | -------------------: |
| 11 | 14.086 ms | 14.282 ms | 0.990x | 3/7 |
| 21 | 50.214 ms | 62.509 ms | 0.932x | 2/7 |
| 41 | 309.622 ms | 300.801 ms | 1.058x | 6/7 |

Process ranges overlap widely at every horizon. The instrumented profiles kept the same ADMM iteration totals (425 per solve at 11/21 nodes; 450 at 41/81 nodes), with matching outer iterations and function evaluations. Those phase timings varied substantially between paired runs, so they do not establish a timing benefit. The trial was reverted and no speed claim is made. Raw pairs, summaries, profile outputs, exact trial source, baseline/trial binaries, and the 96-file manifest are catalogued in `build/performance/results/nlp-qps-tolerance-trial-provenance.json`.

Preserve decomposition methods such as SVD when they define rank decisions. Normal equations can reduce cost on some workloads while squaring the condition number, so only consider them for cases with justified conditioning and an independent error comparison.

## Multiple-shooting horizon profile

The benchmark uses a stable linear model with four states, two inputs and quadratic costs. The independent reference is the finite-horizon discrete Riccati recursion. Each timed solve includes dense SQP setup, objective and constraint evaluation, QP iterations and trajectory extraction. Two warmups precede nine measured solves in each process, with seven paired baseline/current process comparisons.

| Horizon | Baseline median | Current median | Paired speed ratio | Baseline run range | Current run range |
| -------: | --------------: | ------------: | -----------------: | -----------------: | ----------------: |
| 10 | 5.2743 ms | 5.4592 ms | 0.98x | 4.7857–7.5820 ms | 4.7531–6.2822 ms |
| 20 | 26.0764 ms | 26.6642 ms | 1.03x | 24.9523–38.3186 ms | 24.1014–29.9662 ms |
| 40 | 163.4935 ms | 161.2178 ms | 1.01x | 154.1613–198.0590 ms | 153.7523–223.2077 ms |

Both versions converged in six SQP iterations on every case. The largest control difference from Riccati, maximum dynamics defect, and objective difference stayed within the benchmark thresholds of `2e-4`, `2e-7`, and `1e-5`. Timings show horizon scaling, with overlapping ranges and no repeatable implementation speedup.

## Finite-horizon Riccati workspace reuse

The finite-horizon regulation and tracking recursions now reuse temporary matrices and the LLT workspace across backward stages. Each stage still computes a new factorization because the control Hessian `R + B' P B` changes with the Riccati value `P`; the implementation reuses its storage and solves the gain right-hand side in place. Tracking may change input dimension between stages, so the workspace resizes when dimensions change.

The benchmark uses dense stable LTI systems with `(states, inputs, horizon) = (4,2,20), (8,4,40), (16,8,80)`, positive-definite dense state/input weights, and terminal weight `Q_f = 2 Q`. The regulation result and zero-reference tracking result are both checked against an independent condensed batch-KKT solve. The KKT residual is below `1e-11`; relative control, state, and objective errors are below `2e-8`. Fixture and KKT construction are outside timing; each timed API call includes validation, stage work, output gains and value matrices. Two warmups precede nine measured solves in each process, and seven paired GCC Release processes alternate baseline/current order.

| States/inputs/horizon | Mode | Baseline median | Current median | Paired baseline/current | Paired processes favoring current |
| --------------------: | ---- | --------------: | ------------: | ---------------------: | -------------------------------: |
| 4/2/20 | Regulation | 0.0262 ms | 0.0120 ms | 2.148x | 7/7 |
| 4/2/20 | Tracking | 0.0480 ms | 0.0273 ms | 1.670x | 6/7 |
| 8/4/40 | Regulation | 0.1093 ms | 0.0592 ms | 1.446x | 6/7 |
| 8/4/40 | Tracking | 0.1653 ms | 0.1081 ms | 1.422x | 6/7 |
| 16/8/80 | Regulation | 0.4317 ms | 0.3731 ms | 1.206x | 5/7 |
| 16/8/80 | Tracking | 0.5987 ms | 0.5323 ms | 1.140x | 4/7 |

Process-median ranges were 0.0145–0.0313 ms baseline versus 0.0073–0.0143 ms current for regulation and 0.0305–0.0567 ms versus 0.0196–0.0351 ms for tracking at 4/2/20. At 8/4/40 the ranges were 0.0703–0.1396 ms versus 0.0491–0.0818 ms for regulation and 0.1136–0.2220 ms versus 0.0878–0.1364 ms for tracking. The 16/8/80 ranges overlap more. GCC used version 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. The same KKT checks passed in MSVC Release; MSVC timings are not compared. Rebuild with `cmake --build build/performance/gcc-release-baseline --target benchmark_riccati` and `cmake --build build/performance/gcc-release-current --target benchmark_riccati`, then run each with `--finite-horizon`. Paired records and summaries are `build/performance/results/riccati-dedicated-paired-7-runs.txt` and `build/performance/results/riccati-dedicated-summary.log`.

## Discrete algebraic Riccati workspace reuse

The structure-preserving DARE doubling loop reuses its `FullPivLU` object and fixed-size matrix buffers for `W`, `X`, solved `G`, and the next `A`, `G`, and `P` iterates. It refactors `W` on each doubling iteration because `G_k P_k` changes; it does not reuse a factorization for a different iterate. The shared stabilizability precheck also uses a Gershgorin sufficient condition to certify strictly stable `A` matrices; matrices that do not meet that bound retain the original eigenvalue/PBH fallback. The doubling recurrence and final gain, residual, and closed-loop stability checks are unchanged.

The benchmark uses dense stable systems with dense positive-definite `Q` and `R`, zero cross weight, and input dimension `max(1,n/4)`. It compares the doubling result with a separate fixed-point Riccati iteration, checking relative `P` and gain errors below `2e-8`, scaled DARE residual below `2e-8`, and closed-loop spectral radius below one. The doubling method took six iterations and the reference took 28 in all tested dimensions. Two warmups precede nine measured solves in each process; seven paired GCC Release processes alternate baseline/current order.

| State dimension | Baseline median | Current median | Paired baseline/current | Paired processes favoring current |
| --------------: | --------------: | ------------: | ---------------------: | -------------------------------: |
| 4 | 0.0207 ms | 0.0149 ms | 1.342x | 6/7 |
| 8 | 0.0497 ms | 0.0424 ms | 1.112x | 4/7 |
| 16 | 0.2173 ms | 0.1355 ms | 1.499x | 6/7 |
| 32 | 0.7289 ms | 0.6771 ms | 1.077x | 6/7 |

The Gershgorin fast path and DARE workspace are fastest in the four- and sixteen-state cases. The eight-state timing is mixed, and the 32-state process ranges overlap; no general DARE speedup is claimed. Rebuild with the `benchmark_riccati` commands above and run each executable with `--dare`. The raw paired record and summary are `build/performance/results/care-dare-gersh-paired-7-runs.txt` and `build/performance/results/care-dare-gersh-summary.log`. CARE/DARE correctness checks also passed under MSVC Release; output is `build/performance/results/care-dare-gersh-msvc-release.txt`, with no cross-compiler timing claim.

## CARE stability-precheck profile

The Gershgorin precheck also serves CARE. The benchmark uses dense-in-storage diagonal stable `A`, `B`, `Q`, and `R` matrices at state dimensions 4, 8, 16, and 32. The stable-subspace solution is compared with the analytic scalar CARE root for each channel; the benchmark also checks the CARE residual, spectral separation, and negative real parts of closed-loop poles. This workload exercises the certified-stable path. The eigenvalue/PBH fallback remains covered by the existing tests for matrices that cannot be certified by the row bounds.

| State dimension | Baseline median | Current median | Paired baseline/current | Paired processes favoring current |
| --------------: | --------------: | ------------: | ---------------------: | -------------------------------: |
| 4 | 0.0149 ms | 0.0132 ms | 1.083x | 5/7 |
| 8 | 0.0396 ms | 0.0378 ms | 1.038x | 6/7 |
| 16 | 0.2308 ms | 0.2174 ms | 1.062x | 5/7 |
| 32 | 1.2281 ms | 1.1855 ms | 1.045x | 5/7 |

All process ranges overlap, so the CARE reductions are modest and noise-sensitive; no broad CARE speedup claim is made. The same baseline/current order, warmups, repetitions, compiler, and hardware as the DARE profile were used. CARE correctness checks passed under MSVC Release as part of the shared Riccati benchmark; GCC paired results are in `build/performance/results/care-dare-gersh-paired-7-runs.txt` and `build/performance/results/care-dare-gersh-summary.log`.

## Real Hamiltonian subspace for continuous algebraic Riccati

The CARE solver now computes a real Hamiltonian eigendecomposition and extracts the real basis of the stable subspace. Real eigenvectors enter individually. Each stable conjugate pair contributes its real and imaginary vectors together, scaled by the joint norm and multiplied by `sqrt(2)`. This represents the normalized conjugate pair under a unitary change of basis and preserves the singular values used to assess the graph over the state coordinates. The graph solve and its rank check operate on real matrices. The closed-loop check accepts a strict Gershgorin stability certificate or computes the eigenvalues when needed. [Eigen 3.4 EigenSolver documentation](https://libeigen.gitlab.io/eigen/docs-3.4/classEigen_1_1EigenSolver.html)

For a separated spectrum with an unusable eigenvector graph, an unaccepted result, or a scaled residual above `1e-12`, a scaled matrix-sign iteration computes the stable spectral projector. The sign iteration tests convergence and the involution equation. A singular value decomposition extracts an orthonormal basis for the rank-`n` range, and a subspace-invariance check precedes the same graph solve. When both solutions pass the existing scaled CARE residual and closed-loop stability checks, the smaller residual determines the returned solution. [Roberts matrix-sign method and stable spectral projection](https://www.netlib.org/utk/papers/sign/node3.html)

The unit tests cover an exact defective stable Hamiltonian with a two-state Jordan block, zero input matrix and analytic value `P=I`. A three-state regression uses a nonzero state-input cross cost and both real and conjugate closed-loop eigenvalues. A poorly controlled, single-input five-state fixture checks the original Riccati equation with a tolerance of `5e-10` relative to the equation terms. A separate nearly marginal case exercises the Hamiltonian separation threshold.

The diagonal benchmark checks full matrices against independent scalar solutions. The coupled benchmark plants the closed-loop dynamics, value matrix and gain, then constructs the state cost from the CARE equation. It uses both real and conjugate closed-loop poles, half as many inputs as states, and a nonzero state-input cross cost. Each solve is checked for its full value and gain, scaled residual, scaled Hamiltonian separation, and closed-loop spectral abscissa. Both binaries use the same benchmark object with the archived complex solver and updated library. Eleven process pairs alternated order on Windows x64, with GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, and an AMD Ryzen 7 8840HS. Two warmups preceded nine timed public solver calls per process. Correctness checks ran outside the timed interval.

| States | Diagonal median, previous → updated | Diagonal paired speedup | Coupled median, previous → updated | Coupled paired speedup |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0130 → 0.0086 ms | 1.57× | 0.0318 → 0.0154 ms | 2.05× |
| 8 | 0.0370 → 0.0184 ms | 1.92× | 0.1728 → 0.0800 ms | 2.06× |
| 16 | 0.1931 → 0.0666 ms | 2.96× | 1.1866 → 0.4323 ms | 2.74× |
| 32 | 1.0554 → 0.4720 ms | 2.25× | 7.8841 → 2.5306 ms | 3.11× |
| 64 | 6.5419 → 2.6746 ms | 2.39× | 59.7762 → 21.7450 ms | 2.67× |

The four-state diagonal case favored the new solver in 9/11 pairs, with overlapping ranges. Each other workload favored it in all 11 pairs. The update's maximum relative value and gain errors across the benchmark were `2.52e-15` and `2.33e-15`, respectively. The previous kernel's maxima were `1.89e-15` and `1.78e-15`. These measurements cover the eigensolver path on separated spectra. The timing of the sign fallback has not been characterized.

SciPy 1.18.1 independently evaluated 24 coupled problems at 3, 5, 9, and 17 states. The cases include unstable open-loop dynamics, nonzero cross cost, and three relative state-cost scales. SciPy also checked the exact defective problem that the archived solver rejected. Across all 25 cases, the maximum scaled value and gain errors were `5.90e-11` and `5.56e-11`. The worst scaled Riccati residual was `2.20e-11`, and the largest real part of any closed-loop pole was `-0.201769`. In the separate rounded five-state test fixture, the scaled equation residual was `6.61e-9` with the archived kernel and `2.23e-11` with the updated kernel.

Reproduce the pairing and the reference comparison with the archived pre-change source and saved drivers.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_riccati
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_riccati.dir/benchmarks/riccati.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/real-care-baseline.cpp" -o "$results/real-care-baseline.obj"
g++ $harness "$results/real-care-baseline.obj" "$build/libControlLibrary.a" -o "$results/real-care-baseline.exe"
python "$results/compare_real_care.py" "$results/real-care-baseline.exe" "$build/benchmark_riccati.exe" "$results/real-care-verified-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/real_care_reference.cpp" "$build/libControlLibrary.a" -o "$results/real_care_reference.exe"
python "$results/real_care_reference.py" "$results/real_care_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The 25 SciPy CARE comparisons passed on both compilers. The existing SciPy comparisons for PCG, balanced reduction, RTS and process-noise discretization passed 84/84. The raw timing ranges, verification logs and file hashes are indexed in `build/performance/results/real-care-provenance.json`.

## Continuous finite-horizon Riccati workspace reuse

The continuous finite-horizon LQ routine now reuses RK4 stage matrices, right-hand-side work matrices, the next-value buffer, and the gain right-hand side across time steps. The running-cost and dynamics matrices are constant for the solve, so their precomputed transformations remain outside the step loop. The method still uses the same fixed-step RK4 scheme and returns every value matrix and gain on the requested grid.

The benchmark uses independent scalar channels with `a` in `[-0.2,-0.1]`, positive scalar `b`, `Q`, `R`, terminal weights, terminal time `2.0`, and 64, 128, or 256 RK4 steps at state dimensions 4, 8, and 16. The exact scalar Riccati solution supplies each grid-point `P` and `K` reference. Maximum relative `P` and gain errors were `4.0e-8`, `2.4e-9`, and `2.0e-10`, below the `2e-7` acceptance threshold. Two warmups precede nine measured solves in each process; seven paired GCC Release processes alternate baseline/current order.

| State dimension and steps | Baseline median | Current median | Paired baseline/current | Paired processes favoring current |
| ------------------------: | --------------: | ------------: | ---------------------: | -------------------------------: |
| 4 and 64 | 0.1364 ms | 0.0824 ms | 1.673x | 7/7 |
| 8 and 128 | 0.8498 ms | 0.7759 ms | 1.138x | 6/7 |
| 16 and 256 | 3.7441 ms | 3.5981 ms | 1.027x | 4/7 |

The improvement is repeatable at four states and modest at eight. At 16 states, process ranges overlap and the paired results favor current in only four of seven pairs, so no speedup is claimed for that case. These measurements cover independent channels only; dense coupled continuous LQ systems still need a separate workload. Rebuild with the `benchmark_riccati` commands in the finite-horizon Riccati section and run each executable with `--continuous-finite-horizon`. Raw paired records and summaries are `build/performance/results/clqr-paired-7-runs.txt` and `build/performance/results/clqr-summary.log`. The same exact-solution checks passed under MSVC Release; cross-compiler timings are not compared.

## Input-factor arithmetic for continuous finite-horizon LQ

The fixed-step backward Riccati integrator now factors the input weight as `R = L L^T` and computes `W = L^(-1) B^T` and `V = L^(-1) N^T` once. The completed dynamics and cost use `W^T V` and `V^T V`. At each symmetric Runge–Kutta stage, one product forms `P Abar`, and the nonlinear term is a symmetric rank update from `P W^T`. This avoids forming `B R^(-1) B^T`. The general stage costs `O(n³ + n² r)` in dense arithmetic, where `r` is the row count of the input factor used in the quadratic term. A one-time column-scaled QR factorization caps `r` at the state count when the input count is larger. The gain uses `L^(-T) (W P + V)`. [MIT Underactuated Robotics, Linear Quadratic Regulators](https://underactuated.mit.edu/lqr.html)

The independent-channel case evaluates the differential equation on the diagonals when the completed dynamics, completed cost, terminal cost, and input-factor support certify exact decoupling. Outputs retain their full matrix shapes and the fixed RK4 grid. A terminal weight with a small accepted skew component is preserved at the terminal sample and enters the full matrix products over the first backward interval. An unrepresentable zero step is rejected. For positive subnormal steps the implementation scales the derivatives before applying fractional RK4 weights, and an unrepresentable gain raises an error.

The unit tests compare a rotated two-channel solution with non-diagonal input weights, nonzero cross cost and four inputs against scalar closed forms. They check fourth-order grid refinement, the original terminal value and gain, and an uncontrolled scalar case. One stress case has `B = 1e200` and `Qf = 1e-200`, so the dense control product overflows while the Riccati trajectory and gain are finite. The test compares both with the analytic scalar solution. Other cases check an overflowing gain, a collapsed grid, a nonzero subnormal step, and a subnormal running state weight with a long interval.

The expanded benchmark checks the diagonal cases against exact scalar values. The coupled cases have full state and input weights, nonzero state-input cross cost, and between 2 and 32 inputs. A block Hamiltonian exponential propagates a reference graph independently of RK4. Each solve is checked at every grid point for the full value and gain, with a relative tolerance of `2e-7`. The reference work and correctness checks run outside the timed interval.

The same benchmark object was linked with the archived and current kernels. Eleven process pairs alternated execution order. Each process warmed up twice and timed nine solves. Measurements used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. The times below are medians of the process medians, in milliseconds. Paired speedup is calculated from the ratios within process pairs.

| Problem | States / inputs / steps | Previous median | Updated median | Paired speedup | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent channels | 4 / 4 / 64 | 0.0465 | 0.0149 | 3.12× | 11/11 |
| Independent channels | 8 / 8 / 128 | 0.4120 | 0.1052 | 3.87× | 11/11 |
| Independent channels | 16 / 16 / 256 | 4.6270 | 0.6780 | 5.16× | 11/11 |
| Coupled | 8 / 2 / 64 | 0.2484 | 0.0982 | 1.78× | 10/11 |
| Coupled | 16 / 3 / 96 | 1.5859 | 0.5635 | 1.80× | 11/11 |
| Coupled | 16 / 32 / 96 | 2.3760 | 1.7141 | 1.42× | 9/11 |
| Coupled | 32 / 4 / 96 | 8.7692 | 3.4380 | 2.39× | 11/11 |
| Coupled | 64 / 6 / 128 | 74.0771 | 27.4176 | 2.81× | 11/11 |

The previous and updated timing ranges overlapped in some small coupled and wide-input cases. The maximum relative value and gain errors in the coupled runs were `4.88e-10` and `2.20e-9`, respectively, matching the previous kernel to the reported precision. The coarse four-state independent case had the largest error at `4.01e-8` with both implementations. The grid remains fixed-step RK4.

An independent SciPy 1.18.1 DOP853 comparison passed 24 cases on both GCC and MSVC. It integrated the original differential equation on 3, 7, 13, and 21 states with narrow and wide input matrices and compared every grid point. Its maximum relative value and gain errors were `3.12e-9` and `1.81e-8`, respectively, with DOP853 tolerances `rtol=2e-13` and `atol=2e-14`. The archived kernel produced a nonfinite value on the large-`B` stress case. The updated initial gain was `0.9090909090911814` against the exact value `1/1.1`.

Reproduce the benchmark comparison and independent integration with the archived source and saved drivers.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_riccati
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_riccati.dir/benchmarks/riccati.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/low-rank-clqr-baseline.cpp" -o "$results/low-rank-clqr-baseline.obj"
g++ $harness "$results/low-rank-clqr-baseline.obj" "$build/libControlLibrary.a" -o "$results/low-rank-clqr-baseline.exe"
python "$results/compare_low_rank_clqr.py" "$results/low-rank-clqr-baseline.exe" "$build/benchmark_riccati.exe" "$results/low-rank-clqr-final-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/low_rank_clqr_reference.cpp" "$build/libControlLibrary.a" -o "$results/low_rank_clqr_reference.exe"
python "$results/low_rank_clqr_reference.py" "$results/low_rank_clqr_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The eight benchmark reference checks passed on MSVC. A separate GCC `-O2` build of `optimal.cpp` with Eigen assertions enabled passed the optimal-control test. The existing independent SciPy comparisons for PCG, balanced reduction, RTS, process-noise discretization and CARE passed 109/109. Timing ranges and file hashes are indexed in `build/performance/results/low-rank-clqr-provenance.json`.

## Constrained nonlinear multiple-shooting profile

The nonlinear workload uses four states and two inputs at horizons 10, 20, and 40 intervals. Its dynamics include sine and bilinear/quadratic terms. A path constraint at each interval start is `u_1 + 0.02 ||x||^2 <= 0.15`; the input box has a looser upper limit of 0.25, so the active limit comes from the nonlinear path callback. The stage cost targets `u_1 = 0.22`, while the planted reference uses `u_1 = 0.15` and the zero state trajectory. A deterministic feasible initial guess is propagated through the model before each solve. SQP uses 300 maximum iterations, feasibility tolerance `1e-7`, and optimality tolerance `1e-6`.

The planted trajectory and controls are the independent reference. The nonlinear path Jacobian is checked against centered finite differences with step `1e-6` and error at most `2e-10`. Each solve checks state/control errors below `2e-4`, dynamics defects below `1e-7`, path feasibility below `1e-7`, objective error below `1e-5`, and the positive signed path multiplier against its KKT value `0.042`. Both versions averaged 8, 8, and 9 SQP iterations for 11, 21, and 41 nodes, with objective error printed as zero at the recorded precision.

| Nodes | Baseline median | Current median | Median paired baseline/current ratio | Paired processes favoring current |
| ----: | --------------: | ------------: | ---------------------------------: | -------------------------------: |
| 11 | 9.0876 ms | 7.2042 ms | 1.351x | 7/7 |
| 21 | 45.0294 ms | 25.2545 ms | 1.728x | 7/7 |
| 41 | 326.0980 ms | 136.3760 ms | 2.391x | 7/7 |

The `multiple_shooting.cpp` files are identical in the current and preserved-baseline trees. These are end-to-end gains after changes in the shared QP backend, not a multiple-shooting kernel change. Process-median ranges were 8.63–14.14 ms baseline versus 6.18–13.50 ms current at 11 nodes; 43.64–74.42 ms versus 23.94–47.60 ms at 21 nodes; and 316.52–509.32 ms versus 134.96–185.31 ms at 41 nodes. The benchmark checks the nonlinear path Jacobian and its active signed multiplier. Reproduce the seven alternating pairs with `build/performance/results/run_constrained_shooting_pairs.ps1` and `python build/performance/results/summarize_constrained_shooting_pairs.py`. Raw measurements and summaries are in `build/performance/results/constrained-shooting-paired-7-runs.txt` and `build/performance/results/constrained-shooting-summary.log`. The same correctness workload passed in MSVC Release; see `build/performance/results/constrained-shooting-msvc-release.txt`. GCC and MSVC timings are not compared.

## Nonlinear MPC warm-start profile

The profile runs a four-state, two-input nonlinear shooting problem at horizons 10, 20, and 40 intervals. Each sequence contains five deterministic initial states `x_j = [0.003j, -0.002j, 0.001 sin(0.4j), -0.0015j]` for `j = 0,...,4`. The dynamics, stage cost, input bounds, and active path constraint are the same as in the path-constrained multiple-shooting profile. Each timed sequence measures five solves using a persistent `NonlinearMpc`, five manually shifted control guesses with an empty state guess, or five independent cold solves. The persistent controller and fixture construction are outside timing; the first solve in each warm sequence is cold-started.

Every result is checked for solver success, finite trajectories, the requested initial state, maximum dynamics defect below `1e-7`, input and path violations below `1e-7`, and stationarity residual below `1e-4`. Warm and cold trajectories must agree within `2e-4` in state and control norm, and their objectives within `1e-5`. The three routes produced the same SQP iteration and function-evaluation counts at each horizon. The `NonlinearMpc` and manually shifted-control times overlap; no wrapper-specific speedup is claimed. In the current build, the warm sequences used 450, 840, and 1,680 transition callback evaluations over five solves, versus 500, 1,040, and 2,000 for cold starts.

Seven paired GCC Release processes alternated baseline/current order. The benchmark has no separate process-level warm-up; it takes the median of nine five-solve sequences per route. The first call of each persistent-controller sequence is cold-started, and the next four calls use shifted controls. The baseline and current libraries use the same benchmark source, compiler, precision, build type, and hardware.

| Nodes | Baseline MPC warm | Current MPC warm | Paired baseline/current | Baseline cold | Current cold | Paired baseline/current | Current median cold/warm ratio |
| ----: | ----------------: | ---------------: | ----------------------: | ------------: | -----------: | ----------------------: | -----------------------: |
| 11 | 27.792 ms | 16.770 ms | 1.646x | 32.340 ms | 19.776 ms | 1.598x | 1.156x |
| 21 | 138.552 ms | 58.564 ms | 2.366x | 188.012 ms | 79.625 ms | 2.354x | 1.363x |
| 41 | 1,049.565 ms | 367.813 ms | 2.858x | 1,351.001 ms | 485.531 ms | 2.735x | 1.332x |

All seven paired baseline/current process ratios favored the current solver for both warm and cold solves. `src/multiple_shooting.cpp` is byte-identical between the source trees; these gains come from the shared QP backend, not a nonlinear MPC kernel change. For the current warm-start sequence, process medians ranged from 15.779 to 19.189 ms at 11 nodes, 54.484 to 66.192 ms at 21 nodes, and 354.625 to 376.953 ms at 41 nodes. The cold process ranges were 18.246–21.122 ms, 74.260–83.429 ms, and 474.755–529.227 ms, respectively. Reproduce one process with `cmake --build build/performance/gcc-release-current --target benchmark_multiple_shooting` followed by `build/performance/gcc-release-current/benchmark_multiple_shooting.exe --mpc-warm`. The seven-pair raw record and summary are in `build/performance/results/mpc-warm-final-paired-7-runs.txt` and `build/performance/results/mpc-warm-final-summary.log`. The benchmark also passed its correctness checks in MSVC Release; output is in `build/performance/results/mpc-warm-msvc-release.txt`. No cross-compiler timing claim is made.

A shifted-state cache was tested and reverted. In a single GCC Release process, the median of nine sequences was 71.519 ms with cached state guesses versus 61.962 ms with shifted controls only at 21 nodes, and 380.724 ms versus 344.428 ms at 41 nodes. Mean SQP iterations increased from 6.4 to 7.2 per solve; aggregate transition callback counts were equal at those horizons. At 11 nodes the state-cache median was 18.072 ms versus 18.448 ms, with overlapping ranges. This exploratory result did not establish an end-to-end benefit across horizons, so the additional state storage and initialization path were removed. The exploratory measurements are retained in `build/performance/results/mpc-state-cache-exploratory-gcc-release.txt`.

## Nonlinear direct-shooting profile

The direct-shooting workload uses `x[k+1] = 0.8 x[k] + 0.1 x[k]^2 + 0.05 u[k]`. The equilibrium state is `1 - sqrt(0.925)` for the constrained command `u = 0.15`. Stage cost is `0.05 (x - x*)^2 + 0.1 (u - 0.22)^2`, and terminal cost is `0.1 (x - x*)^2`; the input is bounded by `[-0.25, 0.15]`. The optimum is known: every input is at its upper bound and every state equals the equilibrium. Exact dynamics, cost, and adjoint derivatives are supplied.

For `evaluate_direct_shooting`, the benchmark checks the objective against an independent forward loop and checks every control-gradient component against centered finite differences with step `1e-6` and tolerance `2e-7`. For the optimizer, it checks success, bounds, trajectory, objective, and projected-gradient tolerance. Horizons are 10, 20, 40, and 80. The evaluation path uses nine batches of eight rollouts; the solver path uses nine cold solves. Both paths use two warmups.

| Horizon | Baseline rollout | Current rollout | Paired ratio | Baseline solve | Current solve | Paired ratio |
| ------: | --------------: | -------------: | -----------: | -------------: | ------------: | -----------: |
| 10 | 0.00365 ms | 0.00368 ms | 1.00x | 0.0265 ms | 0.0214 ms | 1.20x |
| 20 | 0.00663 ms | 0.00613 ms | 1.08x | 0.0449 ms | 0.0426 ms | 1.05x |
| 40 | 0.0122 ms | 0.0125 ms | 0.96x | 0.0840 ms | 0.0859 ms | 0.96x |
| 80 | 0.0247 ms | 0.0248 ms | 0.99x | 0.1646 ms | 0.1709 ms | 1.00x |

The seven paired GCC Release process ranges overlap, and `trajectory_optimization.cpp` is identical in the baseline and current source trees. These runs profile horizon scaling; they do not establish an implementation speedup. The GCC comparison used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Reproduce it with `build/performance/results/run_direct_shooting_pairs.ps1` and `python build/performance/results/summarize_direct_shooting_pairs.py`. The raw paired records and summary are in `build/performance/results/direct-shooting-paired-7-runs.txt` and `build/performance/results/direct-shooting-summary.log`. The workload also compiled and passed on MSVC Release; see `build/performance/results/direct-shooting-msvc-release.txt`, without cross-compiler timing claims. This fixture does not cover multi-state coupling, terminal constraints, or a changing plant.

## Coupled nonlinear direct-shooting profile

The coupled workload has two states and one input. Its transition is `x0+ = 0.8 x0 + 0.1 x1 + 0.02 sin(x0 x1) + 0.05 (u - 0.15)` and `x1+ = 0.75 x1 + 0.05 x0^2 + 0.04 (u - 0.15)`. The origin is an equilibrium at the active upper input bound `u=0.15`. The stage and terminal costs penalize deviation from this equilibrium, while the stage input cost is centered at the infeasible target `u=0.22`. The planted constrained optimum is therefore the equilibrium trajectory with each input at its upper bound.

The workload uses horizons 10, 20, 40, and 80. The evaluation path checks the adjoint gradient against centered finite differences with step `1e-6` and tolerance `2e-7`. The solve path checks state/control errors below `2e-5`, dynamics defects below `1e-8`, objective error below `1e-8`, input feasibility, and projected-gradient tolerance. Both use two warmups and nine repetitions. Seven paired GCC Release processes alternate baseline/current order.

| Horizon | Baseline rollout | Current rollout | Paired ratio | Baseline solve | Current solve | Paired ratio |
| ------: | --------------: | -------------: | -----------: | -------------: | ------------: | -----------: |
| 10 | 0.00234 ms | 0.00155 ms | 1.07x | 0.0151 ms | 0.0097 ms | 1.03x |
| 20 | 0.00526 ms | 0.00303 ms | 1.04x | 0.0217 ms | 0.0217 ms | 1.01x |
| 40 | 0.00571 ms | 0.00584 ms | 1.00x | 0.0441 ms | 0.0424 ms | 1.04x |
| 80 | 0.0120 ms | 0.0118 ms | 1.00x | 0.0875 ms | 0.0852 ms | 1.04x |

`trajectory_optimization.cpp` is identical in the baseline and current source trees; process ranges overlap and the small ratios do not support an implementation speedup claim. Reproduce the workload with `build/performance/results/run_coupled_direct_shooting_pairs.ps1` and `python build/performance/results/summarize_coupled_direct_shooting_pairs.py`. Raw measurements and summaries are in `build/performance/results/coupled-direct-shooting-paired-7-runs.txt` and `build/performance/results/coupled-direct-shooting-summary.log`. The coupled workload also compiled and passed on MSVC Release; see `build/performance/results/coupled-direct-shooting-msvc-release.txt`, without cross-compiler timing claims. This remains a small model and does not cover larger coupled systems or terminal/path constraints.

## Spectral step recovery in direct shooting

The solver still projects each trial onto the input box and uses the monotone Armijo test. After accepting the rollout and adjoint, it can use the Barzilai–Borwein step `sᵀs / (sᵀy)`, where `s` is the actual projected displacement and `y` is the difference of the accepted gradients. The next trial is bounded between one quarter and twice the accepted step, subject to the configured minimum and a finite ceiling. An unusable secant retains the accepted step. With a one-trial budget, the solver keeps the accepted step so it does not spend the only trial on a larger proposal. The projected-gradient convergence measure still uses a unit step. [Birgin, Martínez and Raydan, Nonmonotone Spectral Projected Gradient Methods on Convex Sets](https://epubs.siam.org/doi/abs/10.1137/S1052623497330963)

A returned nonfinite cost or correctly sized nonfinite state makes the candidate ineligible and allows a smaller trial. Wrong dimensions, thrown callbacks, and failed adjoints still terminate the solve with the last accepted result. Only finite, completed objective rollouts contribute to the evaluation count. Regression cases cover all four returned nonfinite conditions, a thrown callback, malformed state, exhaustion of the line-search budget, and the one-trial guard. In a separate anisotropic quadratic, a first step eliminates the stiff coordinate and the secant estimates recover a larger step for the other coordinate.

The larger nonlinear benchmarks use dense coupled dynamics with a planted zero-state equilibrium and heterogeneous quadratic input weights. A subset of the input targets lies above the upper bounds. The state-cost terms are nonnegative, and each bounded input cost attains its minimum at the planted sequence, giving an exact global objective reference. Every measured solve checks input feasibility, the final projected-gradient norm, the planted controls and objective, the rollout defects, and an independent centered finite-difference gradient.

Both binaries use the same benchmark object with the archived and updated solver. Each of two rounds used 11 alternating process pairs on GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed five solves. Correctness checks ran outside the timed interval.

| States / inputs / horizon | Previous median, ms | Updated median, ms | First paired speedup | Repeat paired speedup | Accepted iterations, previous → updated | Objective rollouts, previous → updated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 / 4 / 32 | 12.4755 | 8.8740 | 1.36× | 1.43× | 378 → 230 | 381 → 316 |
| 16 / 6 / 56 | 16.9669 | 10.9780 | 1.53× | 1.57× | 198 → 109 | 200 → 151 |
| 24 / 8 / 80 | 82.2311 | 53.8631 | 1.53× | 1.11× | 418 → 264 | 421 → 358 |

The trial step may spend extra evaluations on backtracking. The total number of rollouts still fell by 15–25% in all three fixtures, and the number of accepted iterations fell by 37–45%. Timing was most variable at 24 states. Its repeat paired ratio favored the update in 7/11 pairs, and its repeat marginal medians were 51.8398 ms for the previous solver and 57.6396 ms for the update. The 16-state case favored the update in 19/22 pairs across both rounds.

An independent SciPy 1.18.1 L-BFGS-B reference uses forward state sensitivities to evaluate the gradient on 20 separately generated coupled nonlinear problems with active input bounds. Both GCC and MSVC passed. The largest absolute differences in controls, gradients and objectives were `1.04e-7`, `1.34e-17` and `2.64e-15`, respectively.

Reproduce the benchmark pairing and independent reference checks using the archived solver and the shared benchmark object.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_direct_shooting
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_direct_shooting.dir/benchmarks/direct_shooting.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/direct-shooting-spectral-baseline.cpp" -o "$results/direct-shooting-spectral-baseline.obj"
g++ $harness "$results/direct-shooting-spectral-baseline.obj" "$build/libControlLibrary.a" -o "$results/direct-shooting-spectral-baseline.exe"
python "$results/compare_direct_shooting_spectral.py" "$results/direct-shooting-spectral-baseline.exe" "$build/benchmark_direct_shooting.exe" "$results/direct-shooting-spectral-final-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/direct_shooting_reference.cpp" "$build/libControlLibrary.a" -o "$results/direct_shooting_reference.exe"
python "$results/direct_shooting_reference.py" "$results/direct_shooting_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). GCC passed the earlier scalar and two-state benchmark checks, and MSVC passed all three heterogeneous benchmark checks. A separate GCC `-O2` build of `trajectory_optimization.cpp` with Eigen assertions enabled passed the direct-shooting test. The 239 earlier SciPy cases and batches passed again, including all 648 frequency-response comparisons. Raw timings, verification logs and file hashes are indexed in `build/performance/results/direct-shooting-spectral-provenance.json`.

## Serial-chain kinematics profile

The robotics benchmark measures repeated forward-kinematics and geometric-Jacobian calls for mixed revolute and prismatic chains. It checks each tool pose against an independent transform product and each Jacobian against centered finite differences. Seven paired processes report medians of nine calls batches.

| Degrees of freedom | Forward-kinematics baseline | Current | Paired speed ratio | Jacobian baseline | Current | Paired speed ratio |
| ------------------: | --------------------------: | ------: | -----------------: | ----------------: | ------: | -----------------: |
| 2 | 0.1688 ms | 0.1693 ms | 1.03x | 0.2074 ms | 0.2077 ms | 1.03x |
| 12 | 0.4473 ms | 0.4684 ms | 1.01x | 0.3078 ms | 0.3143 ms | 1.02x |
| 24 | 0.4377 ms | 0.4435 ms | 0.99x | 0.2980 ms | 0.2999 ms | 1.00x |
| 48 | 0.3556 ms | 0.3385 ms | 0.98x | 0.1927 ms | 0.1853 ms | 0.97x |

Baseline and current timing ranges overlap throughout. These cases do not establish an implementation speedup. They also show that validation and output cost are already a substantial part of the small-chain calls, which makes a prepared immutable model a separate API design question.

## Active-set prediction for coupled MPC and free-coordinate solves for MHE

The SQP solver can try a working set for mixed equality and inequality QP subproblems. It always includes the equality rows. For inequality rows it uses the signs of multipliers from the previous accepted SQP step, with current bound contacts as an initial guess. The existing direct equality solver computes the candidate, then the predictor checks every shifted bound, the sign of each selected multiplier, and stationarity before returning the direction. Invalid predictions go through the compact and full prepared QP routes with the usual elastic fallback available. A regression starts at a lower contact even though the upper side is active at the optimum, exercising rejection of an unsuitable prediction. This use of previous active-side information is related to online active-set methods for sequential QPs. [Ferreau, Bock and Diehl, An Online Active Set Strategy to Overcome the Limitations of Explicit MPC](https://doi.org/10.1002/rnc.1251)

In the bound-only subproblem path, when at least half the coordinates are active, the solver pins them to their bounds and solves the free principal Hessian system. This avoids forming and solving the larger Schur complement for the active coordinates. A poorly conditioned free system uses the existing factorization path. The full Hessian factorization still initializes the active set. Bound release, feasibility, and stationarity checks still use the original subproblem.

The new four-state, two-input MPC fixture has genuinely coupled nonlinear upper and lower path constraints with signed multipliers of `0.44` and `-0.37`, and a third path row with slack. Its zero-cost equilibrium is a known global optimum because the cost is a sum of squares plus nonnegative active-side slacks at feasible points. The four-state MHE fixture uses coupled nonlinear measurements, deterministic nonzero measurement residuals, and three active upper state bounds per node. The first three output components are nonpositive throughout the feasible box, which makes the zero-state trajectory minimize the measurement cost for the positive observations. Arrival and dynamics penalties also vanish there. The benchmark checks the trajectories, objectives, feasibility, stationarity, and signed multipliers.

Each timing round used 11 alternating process pairs on Windows x64, GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed seven cold solves. Both binaries use the same benchmark objects with the archived and current SQP kernels.

| Workload | Horizon | Previous median, ms | Updated median, ms | First paired speedup | Repeat paired speedup | SQP iterations / evaluations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coupled path MPC | 6 | 0.7109 | 0.5228 | 1.40× | 1.38× | 3 / 4 |
| Coupled path MPC | 12 | 3.2400 | 2.0651 | 1.59× | 1.30× | 3 / 4 |
| Coupled path MPC | 20 | 7.5411 | 6.0858 | 1.32× | 1.36× | 3 / 4 |
| Coupled bounded MHE | 8 | 0.5381 | 0.3247 | 1.66× | 1.62× | 17 / 28 |
| Coupled bounded MHE | 16 | 5.4172 | 1.2766 | 3.44× | 3.43× | 25 / 45 |
| Coupled bounded MHE | 28 | 26.2203 | 9.5367 | 2.70× | 2.97× | 38 / 74 |

Both kernels took identical numbers of SQP iterations and objective evaluations at each horizon. The 16- and 28-interval MHE cases favored the new kernel in all 22 pairs. MPC favored the new kernel in 19/22 or 20/22 pairs depending on horizon. The largest planted trajectory or multiplier error was `1.40e-7` with both versions, to the reported precision.

In a separate instrumented build, the MPC predictor accepted two QP steps per solve at each horizon. The MHE free-coordinate solve ran once per SQP iteration and reduced the principal system from 36, 68, or 116 coordinates to 9, 17, or 29, respectively. Timing runs used the uninstrumented kernels.

An independent SciPy 1.18.1 SLSQP reference solves 18 coupled nonlinear cases with mixed equality/inequality constraints or a dense box with many active bounds. Both GCC and MSVC passed all 18 cases. The largest differences in the solution, signed multipliers, and objective were `2.03e-7`, `3.90e-8`, and `3.91e-14`, respectively.

A subsequent regression solves five successive 16-interval MPC problems with changed path activity, both with the shifted controller warm start and from cold. Its scalar effective input is the sum of the raw input and a quadratic state term. The effective inputs can be chosen independently, so clipping the requested sequence to the two-sided path interval gives the optimal effective inputs, the signed multipliers, and the objective. Propagating the dynamics provides the reference states and raw inputs. Both warm and cold solves converged with the archived and current SQP kernels.

Full Release CTest, including the changing-activity regression, passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). Both compilers passed the new benchmark checks. GCC also passed the earlier nonlinear MPC and bounded MHE benchmark checks. An assertions-enabled GCC build of the changed translation unit passed the nonlinear-program, multiple-shooting, and MHE tests. The 275 previously recorded independent cases and batches passed again. The baseline, timing records, reference programs, verification logs, and SHA-256 hashes are indexed in `build/performance/results/sqp-path-active-provenance.json`.

Reproduce the two paired benchmarks with the archived SQP source and the shared benchmark objects.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_multiple_shooting benchmark_moving_horizon_estimation
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/sqp-path-active-baseline.cpp" -o "$results/sqp-path-active-baseline.obj"
foreach ($name in @('multiple_shooting', 'moving_horizon_estimation')) {
    $harness = "$build/CMakeFiles/benchmark_$name.dir/benchmarks/$name.cpp.obj"
    g++ $harness "$results/sqp-path-active-baseline.obj" "$build/libControlLibrary.a" -o "$results/sqp-path-baseline-$name.exe"
}
python "$results/compare_sqp_path_active.py" --coupled-path "$results/sqp-path-baseline-multiple_shooting.exe" "$build/benchmark_multiple_shooting.exe" "$results/sqp-coupled-path-final-pairs"
python "$results/compare_sqp_path_active.py" --coupled-bounds "$results/sqp-path-baseline-moving_horizon_estimation.exe" "$build/benchmark_moving_horizon_estimation.exe" "$results/sqp-coupled-bounds-final-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/coupled_sqp_reference.cpp" "$build/libControlLibrary.a" -o "$results/coupled_sqp_reference.exe"
python "$results/coupled_sqp_reference.py" "$results/coupled_sqp_reference.exe"
```

### Shifted working sets for changing-activity nonlinear MPC

The controller shifts the signs of its converged path and variable-bound multipliers by one interval for the first QP at the next scheduled sample. Its new tail begins without a predicted active bound. The current QP identifies the dynamics equalities directly. If a candidate with the imported signs has the wrong multiplier sign or misses a bound, the solver can remove the wrong side, add the violated side, and test the resulting working set once. The existing contact-based prediction, dense QP, and elastic fallback remain available. Acceptance uses the original-coordinate QP residual and sign checks. SQP initializes its convergence diagnostics independently of the imported hint. The input warm start and working-set cache are committed after a successful plan and cleared by reset. [Diehl, Real-Time Optimization for Large Scale Nonlinear Processes](https://cdn.syscop.de/publications/Diehl2001.pdf#page=80)

The new four-state, two-input benchmark follows twelve successive requests with a period of 0.125 and deterministic changes in the measured states. The affine input mixing is invertible. In effective input coordinates the cost is separable, the path bounds clip both input coordinates, and a state bound caps the second effective input at 0.26. The analytic solution clips each request and propagates the dynamics, giving reference states, controls, costs, and signed path and state-bound multipliers. Feasibility and optimality tolerances are `1e-8` and `1e-7`. Latency measurements exclude reset and reference checks. The cold comparison resets the controller before every request.

The one-iteration QP-budget regression checks a shifted working set that remains usable after an infeasible attempt. It exercises a skipped time, clearing the cache, and both inactive and newly active terminal sides. The predicted set is needed for convergence within the configured budget on the contiguous call.

| Horizon | Baseline / updated batch median, ms | First / repeat paired batch speedup | First / repeat paired call p50 | First / repeat paired call p95 | Faster batch pairs | SQP iterations / evaluations |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 7.5364 / 5.9721 | 1.14× / 1.16× | 1.00× / 1.13× | 0.97× / 0.99× | 10/14 | 105 / 117 |
| 12 | 29.2659 / 24.1268 | 1.19× / 1.31× | 1.23× / 1.26× | 1.01× / 1.10× | 10/14 | 109 / 121 |
| 20 | 96.0540 / 77.2747 | 1.18× / 1.12× | 1.29× / 1.16× | 1.02× / 1.01× | 12/14 | 109 / 121 |

Two rounds of seven alternating GCC 16.2.0 Release (`-O3 -DNDEBUG`) process pairs used Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed seven twelve-call batches per horizon. Marginal medians are from the first round, while the paired ratios use neighboring processes. The data support a batch speedup on the measured warm sequences. The p95 ratios are mostly close to one. The cold control round gave batch ratios of 0.94×, 0.98×, and 1.06× with matching SQP counts and mixed pair-level timings. The cold runs exercised the ordinary contact-based predictor.

Separate instrumentation recorded 99 imported first-QP predictions at each horizon. The shift alone passed 18 checks, a single repair recovered another 63, and 18 went through the existing fallback. The instrumented binary was excluded from timing.

GCC and MSVC passed both analytic benchmark modes and the full Release suites (52/52 and 51/51). The assertions-enabled SQP and shooting code passed the nonlinear-program, multiple-shooting, and moving-horizon estimation tests. All 479 earlier independent reference cases and batches passed with the updated library. The source archive contains the internal hint declaration. Raw timings, work counts, profile and verification logs, the identical timed harness source, and SHA-256 hashes are indexed in `build/performance/results/mpc-shifted-hint-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_multiple_shooting
$results = 'build/performance/results'
python "$results/compare_mpc_shifted_hint.py" "$results/mpc-shifted-hint-baseline.exe" build/performance/gcc-release-current/benchmark_multiple_shooting.exe "$results/mpc-shifted-hint-new-warm-pairs" warm
python "$results/compare_mpc_shifted_hint.py" "$results/mpc-shifted-hint-baseline.exe" build/performance/gcc-release-current/benchmark_multiple_shooting.exe "$results/mpc-shifted-hint-new-cold-pairs" cold
```

## Verified active-set QP polishing

The prepared dense QP solver now tries partial-pivot LU for the active-set KKT system. It checks the linear-system residual and multiplier signs, then retains full-pivot LU as a fallback. If the candidate fails the original-coordinate KKT checks, the solve retries polishing with full pivoting before it continues with the ADMM iterate.

The new benchmark holds preparation outside the timed interval and repeatedly solves 12 manufactured active-set cases per batch. For each case, the known primal and signed dual values generate the linear objective so the KKT equations hold exactly. It reports medians of nine batches over seven paired baseline/current processes.

| Variables and constraints | Baseline median | Updated median | Median paired ratio | Baseline range | Updated range |
| ------------------------: | --------------: | ------------: | -----------------: | -------------: | ------------: |
| 16 | 0.7007 ms | 0.4163 ms | 1.52x | 0.4384–0.7640 ms | 0.3791–0.6157 ms |
| 32 | 1.6176 ms | 1.1874 ms | 1.54x | 1.2202–2.1827 ms | 0.8003–1.4198 ms |
| 64 | 8.6070 ms | 4.7018 ms | 1.79x | 7.1419–10.0683 ms | 3.2216–5.5608 ms |

Every benchmark solve passed primal and dual KKT checks and matched the manufactured solution within the documented tolerances. The number of ADMM iterations remained 25 per QP in this fixture. The timings apply to these positive-definite Hessians and identity constraints.

## Reduced-space polishing for dense active sets

For dense candidate active sets with independent rows numbering between half and all of the variables, the prepared QP solver tries a reduced-space polishing step. Pivoted QR of the active constraint transpose gives constrained coordinates by a triangular solve. Only the free coordinates require a reduced Hessian solve. A second triangular solve recovers the signed multipliers. When the number of active rows equals the number of variables, the reduced system is empty. A singular full Hessian can still give a positive-definite reduced Hessian. [Conn and Gould, On the Solution of Equality Constrained Quadratic Programming Problems](https://www.numerical.rl.ac.uk/media/people/nick-gould/ConnGoul84_sinum.pdf)

The original-coordinate KKT checks govern acceptance. A rank-deficient or poorly resolved active system, a failed reduced factorization, or a candidate that fails the original acceptance comparison still reaches the augmented KKT solvers. Duplicate equalities can have nonunique multipliers, so their tests check the unique primal solution, equality feasibility and stationarity. The splitting loop also reuses its iterate, linear solve, projection and residual buffers within a call. [Stellato et al., OSQP: An Operator Splitting Solver for Quadratic Programs](https://arxiv.org/abs/1711.08013)

The dense benchmark uses deterministically rotated and scaled constraints. Each fixture has a planted solution with a mixture of upper, lower and equality bounds. Additional rows are slack. Its validation checks the full primal and signed dual against the planted values, independently verifies feasibility and stationarity, and runs outside the timing interval. Both binaries use the same benchmark object with the archived and current kernels. Two rounds of eleven alternating process pairs used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed seven batches of five prepared solves. Preparation time is outside these solve measurements.

| Variables / rows / active | Previous median, ms per batch | Updated median, ms per batch | First paired speedup | Repeat paired speedup | Faster pairs, first / repeat |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 / 20 / 14 | 0.2757 | 0.1713 | 1.62× | 1.55× | 10/11 / 11/11 |
| 32 / 40 / 28 | 0.5051 | 0.4137 | 1.52× | 1.63× | 10/11 / 11/11 |
| 64 / 80 / 56 | 1.7772 | 1.3126 | 1.39× | 1.40× | 10/11 / 10/11 |
| 64 / 80 / 64 | 1.7403 | 1.3496 | 1.46× | 1.71× | 11/11 / 11/11 |
| 128 / 160 / 112 | 7.6576 | 5.6433 | 1.34× | 1.35× | 11/11 / 10/11 |

Both versions executed 25 splitting iterations per solve. The largest original-coordinate KKT residual across the fixtures fell from `2.09e-14` to `1.78e-15`. An instrumented build accepted the reduced-space polish on all 45 checked solves at each size, including warm-ups. An ablation with reduced-space polishing alone favored the update particularly at the two 64-variable sizes, and the splitting workspace contributed its clearest gains at 16 and 32 variables. Timings for the isolated workspace effect at 128 variables overlapped.

The independent SciPy reference assembles and solves the active KKT equations for 16 further deterministic problems. Its cases include variable scales from `0.01` to `100`, full and partially active systems, singular Hessians with positive-definite reduced Hessians, and duplicate equalities. It compares unique multipliers directly and checks stationarity and feasibility when multipliers are nonunique. All cases passed on GCC and MSVC. The largest relative primal and unique multiplier differences were `2.56e-11` and `2.42e-14`, and the worst checked KKT residual was `4.02e-13`.

Reproduce the pairing and reference checks using the archived source and shared benchmark object.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_quadratic_program_scaling
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_quadratic_program_scaling.dir/benchmarks/quadratic_program_scaling.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/dense-qp-nullspace-baseline.cpp" -o "$results/dense-qp-nullspace-baseline.obj"
g++ $harness "$results/dense-qp-nullspace-baseline.obj" "$build/libControlLibrary.a" -o "$results/dense-qp-nullspace-baseline.exe"
python "$results/compare_dense_qp.py" "$results/dense-qp-nullspace-baseline.exe" "$build/benchmark_quadratic_program_scaling.exe" "$results/dense-qp-final-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/dense_qp_nullspace_reference.cpp" "$build/libControlLibrary.a" -o "$results/dense_qp_nullspace_reference.exe"
python "$results/dense_qp_nullspace_reference.py" "$results/dense_qp_nullspace_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The dense-active benchmark passed on MSVC, and the identity-constraint benchmark passed its original checks on GCC. A separate GCC `-O2` build of `quadratic_program.cpp` with Eigen assertions enabled passed the dense QP test. The previous 259 independent SciPy cases and batches passed again. Timing ranges, verification logs, route counts and file hashes are indexed in `build/performance/results/dense-qp-provenance.json`.

## Linear-Gaussian MHE horizon profile

The benchmark solves a four-state linear-Gaussian window with diagonal transitions and noise, measurements omitted at a fixed seven-sample pattern, and horizons of 10, 20, and 40 intervals. It uses 300 maximum SQP iterations and the default feasibility and optimality tolerances. The reference independently assembles and solves the full Gaussian batch precision system. Each process warms up twice and reports the median of nine cold MHE solves. Seven paired process runs alternate baseline and current order.

| Nodes | Baseline median | Current median | Median paired ratio | Baseline run range | Current run range |
| ----: | --------------: | ------------: | -----------------: | -----------------: | ----------------: |
| 11 | 11.8592 ms | 10.3869 ms | 1.13x | 11.0361–22.7336 ms | 9.9777–16.5359 ms |
| 21 | 84.0161 ms | 58.2627 ms | 1.30x | 69.3665–96.8473 ms | 56.1149–72.6064 ms |
| 41 | 505.5942 ms | 314.3122 ms | 1.60x | 442.1166–689.4318 ms | 306.4379–336.7298 ms |

Maximum trajectory differences from the batch Gaussian MAP reference were about 2.9e-7, 8.1e-7, and 1.9e-6, below the 2e-5 acceptance limit. The solves took 55, 97, and 127 SQP iterations. This is an end-to-end gain after QP polishing improved, not an MHE-specific kernel change. The horizon profile confirms that dense nonlinear optimization cost remains substantial as the window grows.

## Nonlinear MHE horizon profile

The nonlinear profile uses four states, one input, four measurements, a 0.05-second sample period, positive diagonal arrival/process/measurement covariances, and horizons of 10, 20, and 40 intervals. The transition and output maps include cross-state sine terms, bilinear terms, and time-dependent offsets; their analytic Jacobians are supplied. The reference trajectory begins at the arrival mean and is propagated with the same stated equations. Measurements are generated exactly from that trajectory, with every node satisfying `node % 11 == 5` omitted. The solver starts from a deterministic perturbed trajectory. It uses 300 maximum SQP iterations, feasibility tolerance `1e-7`, and optimality tolerance `1e-6`. Each timed call includes MHE validation, covariance whitening, analytic residual/Jacobian evaluations, and the dense SQP solve; fixture construction and result checks are outside timing.

Acceptance checks require status success, trajectory error below `2e-4`, objective below `1e-7`, feasibility residual below `1e-7`, and stationarity residual below `1e-5`. The observed maximum trajectory errors were `2.9e-9`, `6.2e-8`, and `6.3e-8`. Baseline/current used the same deterministic benchmark source, compiler, build type, precision, and hardware. Seven paired processes alternated order; each used two warmups and nine cold solves.

| Nodes | Baseline median | Current median | Median paired baseline/current ratio | Paired processes favoring current |
| ----: | --------------: | ------------: | ---------------------------------: | -------------------------------: |
| 11 | 11.6071 ms | 10.5211 ms | 1.102x | 6/7 |
| 21 | 72.3595 ms | 54.5200 ms | 1.329x | 7/7 |
| 41 | 320.0700 ms | 219.4240 ms | 1.462x | 7/7 |

Both source trees contain the same MHE implementation; these are composed-workflow gains after the shared nonlinear-program/QP backend changes, not MHE-specific kernel changes. At 41 nodes both versions took 92 SQP iterations and 515 objective/gradient evaluations, so the time difference occurs within the same solver workload. The environment was GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, Release, and an AMD Ryzen 7 8840HS. Reproduce the nonlinear profile with `build/performance/results/run_nonlinear_mhe_pairs.ps1` and `python build/performance/results/summarize_nonlinear_mhe_pairs.py`; raw records and summaries are in `build/performance/results/nonlinear-mhe-paired-7-runs.txt` and `build/performance/results/nonlinear-mhe-summary.log`. The same nonlinear benchmark passed its analytic checks in MSVC Release; output is in `build/performance/results/nonlinear-mhe-msvc-release.txt`, without cross-compiler timing claims.

### Gauss–Newton initialization for sliding MHE

MHE assembles the Gauss–Newton seed from the first projected objective evaluation. For a process residual $x_{k+1}-f(x_k,u_k)$, the adjacent whitened Jacobian blocks are $-L_Q^{-1}F_k$ and $L_Q^{-1}$, where $Q=L_QL_Q^T$. The arrival and available measurement residuals add to their own node diagonals. The resulting block-tridiagonal Gram matrix is certified by a block Cholesky Schur recurrence before it seeds the dense SQP iterations. Subsequent accepted iterations use the existing BFGS update and merit checks. An unusable matrix selects identity curvature. If the seeded direction fails the QP or line search, a single identity retry starts at the same iterate and counts any objective calls already made. [Gutekunst et al., Fast moving horizon estimation using multi-level iterations](https://publications.syscop.de/Gutekunst2020.pdf#page=4)

The new sliding benchmark uses ten overlapping windows of a four-state affine system, with correlated arrival, process, and measurement covariances, known held inputs, missing observations, and state limits. It uses prescribed arrival priors. Warm batches shift the preceding successful trajectory by one node and repeat its last node for the new tail. Cold batches start from the current arrival mean. The independent reference uses coordinate minimization of the assembled convex batch posterior and checks its projected gradient before it validates MHE states, objectives, signed multipliers, feasibility, and stationarity.

The benchmark uses `1e-8` feasibility and `1e-7` optimality tolerances. An exploratory baseline cold run reached the default 80-iteration budget. The matched harness permits up to 250 iterations for both binaries. The convergence checks and tolerances apply throughout.

Five alternating process pairs per mode ran on GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed five sliding batches. Timing includes covariance factorization and the public solve. The independent reference and its checks run outside the timed interval. The paired speedup is the median of neighboring baseline-to-updated process ratios. Each row favored the updated solver in all five pairs.

| Start | Horizon | Baseline / updated batch median, ms | Paired speedup | SQP iterations per batch | Objective evaluations per batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm | 8 | 36.1832 / 0.6425 | 53.26× | 379 → 10 | 877 → 20 |
| Warm | 16 | 262.1603 / 5.5477 | 52.27× | 553 → 10 | 1,436 → 20 |
| Warm | 28 | 1,349.6826 / 23.9330 | 54.05× | 606 → 10 | 1,689 → 20 |
| Cold | 8 | 33.7907 / 1.2044 | 28.50× | 402 → 10 | 867 → 20 |
| Cold | 16 | 310.1087 / 6.8265 | 45.43× | 648 → 10 | 1,544 → 20 |
| Cold | 28 | 1,969.9266 / 28.2275 | 69.50× | 796 → 10 | 2,083 → 20 |

With affine residuals, the Gauss–Newton matrix is the exact posterior Hessian. Every timed window therefore reached the verified posterior in one SQP iteration. The largest absolute deviation in any state coordinate or signed bound multiplier was `6.90e-8` before and `4.97e-13` after. The reported ratios apply to this class of windows and the specified tolerances.

The existing coupled nonlinear bounded fixture gives a separate measurement with nonzero residuals and three active upper bounds per node. Its five paired runs gave speedups of 7.67×, 9.35×, and 13.01× at horizons 8, 16, and 28, with 17 → 2, 25 → 2, and 38 → 3 SQP iterations. The updated state and multiplier errors on these fixtures were at most `1.25e-7`; both versions passed the declared reference tolerances. The nonlinear fixture used two warmups and seven timed calls per process.

The regression tests check a one-step solution against correlated Gaussian conditioning, a curvature entry that overflows while the gradient is finite, and a nonlinear problem whose Gauss–Newton trial is rejected. The last case verifies that the accepted identity retry starts at the same point and that the rejected objective evaluation remains in the diagnostics.

An independent SciPy 1.18.1 bounded least-squares reference checked 18 nonlinear cases with correlated residual covariances, finite bounds, and missing measurements. The archived and updated solver builds passed. Across the 18 cases, SQP iterations decreased from 377 to 88. The updated maximum absolute state, signed multiplier, and objective differences were `1.14e-8`, `9.00e-8`, and `2.23e-15`.

The GCC and MSVC Release suites passed 52/52 and 51/51. MSVC ran both sliding modes and the bounded and unbounded nonlinear checks. An assertions-enabled GCC build of the changed MHE and SQP translation units passed the MHE, nonlinear-program, and multiple-shooting tests. All 479 earlier independent cases and batches passed with the updated library. Raw timing samples, toolchain outputs, the reference harness, and SHA-256 hashes are indexed in `build/performance/results/mhe-gn-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_moving_horizon_estimation
$results = 'build/performance/results'
python "$results/compare_mhe_gn.py" "$results/mhe-gn-matched-baseline.exe" build/performance/gcc-release-current/benchmark_moving_horizon_estimation.exe "$results/mhe-gn-new-warm-pairs" warm
python "$results/compare_mhe_gn.py" "$results/mhe-gn-matched-baseline.exe" build/performance/gcc-release-current/benchmark_moving_horizon_estimation.exe "$results/mhe-gn-new-cold-pairs" cold
python "$results/compare_mhe_gn.py" "$results/mhe-gn-matched-baseline.exe" build/performance/gcc-release-current/benchmark_moving_horizon_estimation.exe "$results/mhe-gn-new-coupled-pairs" coupled
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/mhe_gn_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/mhe_gn_reference_gcc.exe"
python "$results/mhe_gn_reference.py" "$results/mhe_gn_reference_gcc.exe"
```

### Banded first QP for nonlinear sliding MHE

The initial Gauss–Newton Hessian has block-tridiagonal structure. For windows with at least 64 decision coordinates and eight nodes, the first box subproblem builds its sparse lower triangle in chronological node order and uses sparse Cholesky. An active coordinate receives its exact bound value. The free system includes the resulting Hessian product on the right-hand side. Replacing the masked diagonal entries with one and retaining zeroed couplings in storage keeps the symbolic pattern available as the active set changes. The QP checks its final stationarity and multiplier signs using the original Hessian. If the sparse attempt fails, the existing dense subproblem is tried with the same Hessian. The dense matrix remains available for checking and subsequent BFGS steps. [Eigen sparse factorization and symbolic reuse](https://libeigen.gitlab.io/eigen/docs-nightly/group__TopicSparseSystems.html)

The public benchmark adds ten overlapping nonlinear windows per horizon at 16, 32, and 64 intervals. Both process and measurement maps couple state coordinates. The arrival mean and held inputs vary with window time, some measurements are missing, and upper and lower bounds on two coordinates change with the sample. The reference trajectory has zero arrival and process residuals. In the first two measurement coordinates the feasible predicted output is nonpositive, the observations are positive, and the precision block has nonnegative entries. The reference minimizes that term and makes the remaining measurement residuals zero. This supplies independent states, objective values, and signed bound multipliers. Warm runs shift the previous estimate and repeat the tail. Default cold initialization is checked separately, including unsuccessful solves.

The active-release regression starts all coordinates at their predicted active sides. It verifies the release of one coordinate, the effect of its neighbor's nonzero bound on the new free solution, the neighbor's signed multiplier, and exact pinning in the suffix.

Two rounds of five alternating GCC 16.2.0 Release (`-O3 -DNDEBUG`) process pairs used Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed five ten-window batches. The nonlinear fixture uses `1e-8` feasibility and `5e-7` optimality tolerances. The archived and updated kernels use the same timed harness.

| Nonlinear warm horizon | Baseline / updated batch median, ms | First / repeat paired speedup | Faster pairs | SQP iterations / evaluations |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 5.9658 / 4.8146 | 1.23× / 1.34× | 8/10 | 15 / 25 |
| 32 | 91.8479 / 67.8639 | 1.33× / 1.48× | 10/10 | 19 / 29 |
| 64 | 637.9094 / 357.5758 | 1.74× / 1.96× | 10/10 | 19 / 29 |

Both versions used the same SQP work and matched the independent warm-window references within `1.81e-7` in the states and signed multipliers. On the existing affine warm controls, the horizon-16 and horizon-28 paired speedups were 2.87× and 5.53×, with ten SQP iterations and twenty objective evaluations per batch in each build. Horizon 8 exercised the dense path and gave a mixed 1.08× paired ratio.

In the GCC cold control, default initialization failed to converge on 1, 4, and 3 of ten windows at horizons 16, 32, and 64 with the archived kernel. The updated kernel failed on 1, 4, and 2, respectively, and MSVC reproduced those updated counts. The exploratory cold runs exposed merit-line-search failures. All completed cold solutions passed the independent reference checks.

SciPy 1.18.1 bounded nonlinear least squares independently checks 18 coupled cases with 31–51 intervals and missing measurements. The archived GCC and updated GCC and MSVC builds passed all cases with 91 total SQP iterations each. For the updated builds the largest absolute differences in states, signed multipliers, and objective were `2.60e-8`, `7.86e-8`, and `1.78e-14`. Both Release suites passed (52/52 GCC and 51/51 MSVC). The assertions-enabled SQP and MHE translation units passed the nonlinear-program, MHE, and multiple-shooting tests. All 543 earlier independent cases and batches passed with the updated library. Raw timing samples, benchmark binaries, test outputs, reference files and SHA-256 hashes are indexed in `build/performance/results/mhe-banded-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_moving_horizon_estimation
$results = 'build/performance/results'
python "$results/compare_mhe_banded.py" "$results/mhe-banded-baseline-final.exe" build/performance/gcc-release-current/benchmark_moving_horizon_estimation.exe "$results/mhe-banded-new-pairs" warm
build/performance/gcc-release-current/benchmark_moving_horizon_estimation.exe --nonlinear-sliding-cold
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/mhe_banded_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/mhe_banded_reference_gcc.exe"
python "$results/mhe_banded_reference.py" "$results/mhe_banded_reference_gcc.exe"
```

### Feasible merit prediction for cold nonlinear MHE

A dense QP candidate can satisfy its absolute residual tolerance with some components just outside the original variable bounds. On the reproduced cold MHE stalls, those excursions were below `1e-9` per component. Their combined contribution to the predicted decrease was substantial. For example, an archived 32-interval window predicted a decrease of `2.55e-9`, while the projected displacement had predicted ascent of `1.92e-9`.

The SQP solver now clips the QP displacement to the original variable-displacement bounds before evaluating its linearized merit decrease. If clipping removes descent in a box-only problem, the solver tries a projected, diagonally scaled negative gradient. Positive diagonal scaling preserves the descent property of this projected direction. The retry uses the existing backtracking budget. After accepting it, the solver computes signed multipliers from the gradient and active bounds at the accepted point.

The cold regression shares the nonlinear sliding fixture and evaluates the archived failing 16-interval window. The archived kernel fails the new convergence assertion. The updated kernel agrees with the analytic trajectory, objective, and signed multipliers. Both warm and cold cases use the published tolerances of `5e-7` for optimality and `1e-8` for feasibility.

| Cold horizon | Archived / updated failures per ten windows | Updated SQP iterations / evaluations | Maximum updated state or multiplier error |
| ---: | ---: | ---: | ---: |
| 16 | 1 / 0 | 40 / 50 | `3.15e-7` |
| 32 | 4 / 0 | 57 / 67 | `2.57e-7` |
| 64 | 2 / 0 | 56 / 66 | `1.98e-7` |

The unit-scaled recovery trial also completed all 30 cold windows. Diagonal scaling reduced its objective evaluations from 51, 191, and 223 to 50, 67, and 66 at the three horizons. The archived cold timings include failed solves, so the matched performance check uses the warm sequences, where both versions converge.

Five alternating GCC Release process pairs used the same warm benchmark, with two warmups and five timed ten-window batches per horizon. The paired median ratios were 1.00×, 1.05×, and 1.00× at 16, 32, and 64 intervals. Both versions used the same iterations and objective evaluations and matched the independent warm trajectories. The cold milestone addresses convergence.

GCC and MSVC each completed all 30 cold windows with matching work counts. Both Release suites passed (52/52 GCC and 51/51 MSVC). The assertions-enabled SQP passed the nonlinear-program, MHE, and multiple-shooting tests. GCC passed all 561 earlier independent reference cases and batches with the updated library. MSVC passed the 18 nonlinear MHE reference cases separately. The source archive includes the shared benchmark and regression fixture. Diagnostic traces, the baseline regression failure, benchmark binaries, verification logs, and SHA-256 hashes are indexed in `build/performance/results/mhe-merit-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_moving_horizon_estimation
$results = 'build/performance/results'
build/performance/gcc-release-current/benchmark_moving_horizon_estimation.exe --nonlinear-sliding-cold
python "$results/compare_mhe_banded.py" "$results/mhe-merit-baseline-matched.exe" build/performance/gcc-release-current/benchmark_moving_horizon_estimation.exe "$results/mhe-merit-new-warm-pairs" warm
```

## MHE callback operating-point workspace reuse

The MHE objective now creates one `TimedOperatingPoint` for the transition pass and one for the measurement pass, then updates their time, state, and input fields before each callback. It copies the fixed parameter vector once per pass. Missing measurements are still skipped, node zero still receives `initial_measurement_input`, and later measurements still receive the input from the preceding interval. No public API or residual, Jacobian, objective, or solver behavior changed.

The baseline built a temporary operating point for each transition and observed measurement. With horizon (H) and (M) observed nodes, the objective therefore constructed (H+M) owning points. The updated objective constructs at most two per evaluation when those passes are present. This is a source-derived count of operating-point and dynamic-vector construction, not a measured heap-allocation count. In the linear benchmark the counts are 19, 38, and 75 versus 2 for 11, 21, and 41 nodes. In the nonlinear benchmark they are 20, 39, and 77 versus 2. The nonlinear path also avoids constructing a temporary input vector for each observed node after node zero.

The regression `test_callback_workspace_values_with_missing_measurements` uses a four-node window, two consecutive missing observations, nonzero time, input, and parameter values, and a supplied state guess. With a zero SQP iteration budget it checks the exact callback sequence and each transition and measurement callback's time, state, held input, and parameter values. Existing MHE tests continue to compare linear Gaussian conditioning against a batch posterior, check an active bound, and solve a nonlinear transition and sensor case.

Seven alternating process pairs compared the saved pre-change executable with the updated executable. Each process warmed up twice and reported the median of nine cold solves at each horizon. The benchmark source, deterministic workloads, compiler, precision, build type, and host were identical. The table reports the median of paired baseline/current ratios; values above one favor the updated executable.

| Model | Nodes | Baseline median | Updated median | Median paired ratio | Pairs favoring updated |
| ----- | ----: | --------------: | -------------: | ------------------: | ---------------------: |
| Linear Gaussian | 11 | 12.9679 ms | 13.0213 ms | 1.002x | 4/7 |
| Linear Gaussian | 21 | 79.6427 ms | 74.6550 ms | 1.012x | 6/7 |
| Linear Gaussian | 41 | 421.2030 ms | 390.0440 ms | 1.091x | 5/7 |
| Nonlinear | 11 | 13.5395 ms | 13.9098 ms | 0.969x | 3/7 |
| Nonlinear | 21 | 77.1638 ms | 81.2016 ms | 0.999x | 3/7 |
| Nonlinear | 41 | 288.4270 ms | 299.7120 ms | 0.985x | 2/7 |

The process ranges overlap for all six cases. These measurements do not establish a repeatable runtime reduction, so no speedup is claimed. The workspace reuse is retained for its reduced per-objective owning-point and dynamic-vector construction count; the timing data show that this does not yield a consistent end-to-end gain for the tested nonlinear cases. Both benchmark modes passed their internal reference and convergence checks. GCC Release used GCC 16.2.0, Eigen 3.4.1, Ninja, `-O3 -DNDEBUG`, and an AMD Ryzen 7 8840HS. The changed MHE test and both benchmark modes also passed under MSVC Release; those results are correctness checks, not cross-compiler timing comparisons. The full GCC Release suite passed 51/51 and the changed MSVC MHE test passed 1/1.

Reproduce the GCC build with `cmake --build build/performance/gcc-release-current --target test_moving_horizon_estimation benchmark_moving_horizon_estimation --parallel 8`, then run `build/performance/results/run_mhe_workspace_pairs.ps1` and `build/performance/results/run_mhe_workspace_pairs.ps1 -Nonlinear`. Summarize the records with `python build/performance/results/summarize_mhe_workspace_pairs.py` and the same command with `--nonlinear`. Raw process records, summary output, GCC test log, MSVC correctness outputs, and source/executable hashes are in `build/performance/results/mhe-workspace-*.txt`, `build/performance/results/mhe-workspace-summary.txt`, `build/performance/results/mhe-workspace-gcc-ctest.log`, and `build/performance/results/mhe-workspace-provenance.json`.

## Direct solve for unconstrained SQP subproblems

`quadratic_step` previously created a general prepared QP for every SQP iteration, including when every variable bound and every linearized constraint side was infinite. In that case the subproblem has no active constraints and its minimizer satisfies `H * p = -g`. The solver now tries an LDLT solve for this case only. It accepts the step when the factorization succeeds with a positive diagonal, the solution is finite, and the original-coordinate stationarity residual satisfies the same componentwise absolute/relative tolerances used by the QP. Any failed check falls back to the existing prepared QP. Programs with nonlinear constraint rows retain the general QP path; programs with only finite variable bounds use the bound-only active-set path below.

The nonlinear-program regressions use an analytical diagonal quadratic with Hessian entries `1e-3` and `1e3`, a constraint callback whose row has no finite bound, and an ill-conditioned diagonal Hessian with condition number `1e12`. They check forward solution error separately from stationarity, zero feasibility and complementarity residuals, and zero multipliers. Existing equality, active inequality, active state-bound, iteration-limit, and invalid-bound tests exercise the constrained and failure paths. The MHE benchmark checks linear estimates against an independently assembled batch Gaussian posterior and nonlinear estimates against a planted trajectory, objective, feasibility, and stationarity bounds.

Seven alternating GCC Release pairs compare the saved pre-change MHE executable and the updated executable on the same benchmark source. Each process runs two warmups and reports the median of nine cold solves for 11, 21, and 41 nodes. Values above one in the ratio column favor the updated code.

| Model | Nodes | Baseline median | Updated median | Median paired ratio | Pairs favoring updated |
| ----- | ----: | --------------: | -------------: | ------------------: | ---------------------: |
| Linear Gaussian | 11 | 11.8748 ms | 1.9519 ms | 6.137x | 7/7 |
| Linear Gaussian | 21 | 68.2852 ms | 11.1908 ms | 6.068x | 7/7 |
| Linear Gaussian | 41 | 385.2910 ms | 42.1049 ms | 9.302x | 7/7 |
| Nonlinear | 11 | 16.6651 ms | 3.4468 ms | 4.482x | 7/7 |
| Nonlinear | 21 | 95.8172 ms | 16.4071 ms | 5.598x | 7/7 |
| Nonlinear | 41 | 456.8730 ms | 41.8895 ms | 8.215x | 7/7 |

Baseline and updated process ranges separate for all six workloads. The linear solves retained 55, 97, and 127 SQP iterations; the nonlinear solves retained 56, 95, and 92 iterations and 292, 515, and 515 objective/gradient evaluations. Linear maximum trajectory errors stayed below `1.91e-6`; nonlinear errors were `2.9e-9`, `6.2e-8`, and `6.27e-8`. The timing claim applies to these unconstrained four-state MHE fixtures; the next profile measures the separate bound-only SQP path.

The profile used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, Release, and an AMD Ryzen 7 8840HS. Rebuild `test_nonlinear_program` and `benchmark_moving_horizon_estimation`, then run `build/performance/results/run_mhe_unconstrained_qp_pairs.ps1` and the same script with `-Nonlinear`; summarize with `python build/performance/results/summarize_mhe_unconstrained_qp_pairs.py` and its `--nonlinear` form. Raw runs and summaries are `build/performance/results/mhe-unconstrained-qp-linear-paired-7-runs.txt`, `build/performance/results/mhe-unconstrained-qp-nonlinear-paired-7-runs.txt`, and `build/performance/results/mhe-unconstrained-qp-summary.txt`. The saved pre-change source and executable hashes, toolchain, and exact commands are in `build/performance/results/mhe-unconstrained-qp-provenance.json`. MSVC Release passed the changed nonlinear-program test and both MHE correctness modes; full CTest passed 50/50 under MSVC and 51/51 under GCC. Logs are `build/performance/results/mhe-unconstrained-qp-msvc-release-linear.txt`, `build/performance/results/mhe-unconstrained-qp-msvc-release-nonlinear.txt`, `build/performance/results/mhe-unconstrained-qp-gcc-ctest.log`, and `build/performance/results/mhe-unconstrained-qp-msvc-ctest.log`. MSVC timings are not compared with GCC.

## Bound-only SQP active-set solve

When a nonlinear program has no nonlinear constraint rows but has finite variable bounds, `quadratic_step` now tries a dedicated box-QP active-set solve. It factors the positive-definite BFGS Hessian once, solves the active-bound equality system through the Schur complement (E_A H^{-1}E_A^T), adds violated bounds, and releases bounds whose signed multiplier violates the KKT condition. Fixed variables remain in the active set with unrestricted multipliers. If an LDLT or Schur factorization fails, the original-coordinate KKT residual is outside QP tolerances, or the active-set loop reaches its limit, the existing prepared QP remains the fallback. Programs with nonlinear constraints continue to use the general QP path.

The unit tests check a coupled SPD quadratic with simultaneous active upper and lower bounds, multiplier signs, feasibility, stationarity, complementarity, and a fixed variable. A three-variable deterministic SPD case enumerates all (3^3) free/lower/upper patterns and selects an independent KKT solution with two active bounds. Additional unconstrained and box-constrained diagonal quadratics check forward error separately from residuals at condition number `1e12`. The bounded MHE benchmark has one-bound and two-bound cases. Their references use precision-matrix solves and closed-form projections onto active linear bounds; each run checks the full trajectory error, bound feasibility, free-coordinate stationarity, active multiplier signs and values, and termination status.

Seven alternating GCC Release pairs compare the saved pre-fast-path executable with the current implementation. Each process runs two warmups and nine timed cold solves per horizon. The iteration counts and active multiplier values match between versions in all pairs.

| Nodes | Baseline median | Updated median | Median paired ratio | Pairs favoring updated |
| ----: | --------------: | -------------: | ------------------: | ---------------------: |
| 11 | 11.4638 ms | 1.8747 ms | 6.240x | 7/7 |
| 21 | 64.0464 ms | 10.7236 ms | 6.158x | 7/7 |
| 41 | 510.8790 ms | 53.5224 ms | 9.462x | 7/7 |

Process ranges separate at every horizon: `11.2926–12.2027/1.6908–1.9614 ms`, `61.6910–72.2030/10.2623–11.6878 ms`, and `506.4560–518.2470/49.8158–55.3407 ms` for baseline/current. Both solutions had identical iteration counts (57, 105, and 197). Their active upper multipliers matched to the printed precision, and trajectory errors remained below `1.58e-6`. These speed results cover one active state bound in a four-state linear-Gaussian estimator without nonlinear constraint rows; they do not establish performance for multiple active bounds or nonlinear path constraints.

The one-bound profile used a saved pre-fast-path executable. A separate baseline source copy with the same current MHE model, QP backend, benchmark, and headers, but the pre-active-set SQP implementation, was built for the two-bound profile.

| Nodes | Baseline median | Updated median | Median paired ratio | Pairs favoring updated |
| ----: | --------------: | -------------: | ------------------: | ---------------------: |
| 11 | 14.6297 ms | 1.7296 ms | 6.869x | 7/7 |
| 21 | 85.6142 ms | 9.9147 ms | 6.605x | 7/7 |
| 41 | 519.7460 ms | 57.0939 ms | 9.524x | 7/7 |

The baseline/current process ranges are `10.5637–22.5115/1.6304–2.9273 ms`, `58.9349–124.8110/9.4892–16.2876 ms`, and `474.0610–720.9680/49.3500–80.7476 ms`. Both active multipliers and SQP iteration counts matched in every process pair. The two-bound fixture constrains terminal coordinate 0 and midpoint coordinate 1 in the full trajectory decision vector; it does not cover dense active sets or nonlinear path constraints.

Reproduce the one-bound profile with `build/performance/results/run_mhe_box_qp_pairs.ps1` and `python build/performance/results/summarize_mhe_box_qp_pairs.py`. Rebuild the isolated baseline from `build/performance/mhe-multiple-bound-baseline-source`, then run `build/performance/results/run_mhe_multi_box_qp_pairs.ps1` and `python build/performance/results/summarize_mhe_multi_box_qp_pairs.py` for the two-bound comparison. Raw records and summaries are `build/performance/results/mhe-box-qp-paired-7-runs.txt`, `build/performance/results/mhe-box-qp-summary.txt`, `build/performance/results/mhe-multi-box-qp-paired-7-runs.txt`, and `build/performance/results/mhe-multi-box-qp-summary.txt`; source and executable hashes are recorded in the provenance files, and `build/performance/results/mhe-multiple-bound-baseline-manifest.json` verifies the 95-file matched snapshot differs only in `src/nonlinear_program.cpp`. MSVC Release passed the coupled and ill-conditioned QP tests and the two-bound MHE correctness workload; full CTest passes 52/52 in GCC and 51/51 in MSVC. No cross-compiler timing claim is made.

## Linear UKF scaling profile

The benchmark compares the scaled unscented filter with a Kalman filter on identical linear transition and measurement maps, covariances, initial moments and observations. Each process warms up twice and reports nine alternating update batches. State and covariance results must match.

| State and output dimensions | Updates per batch | Baseline UKF median | Sigma-buffer trial median | Paired speed ratio |
| --------------------------: | ----------------: | ------------------: | ------------------------: | -----------------: |
| 2 and 1 | 32 | 0.1631 ms | 0.1520 ms | 1.02x |
| 8 and 4 | 8 | 0.1477 ms | 0.1256 ms | 1.06x |
| 32 and 16 | 2 | 0.4108 ms | 0.4200 ms | 0.95x |

Observed ranges overlap in every case. The attempted sigma-state buffer reuse did not produce a repeatable speedup across dimensions, so it was reverted. The benchmark remains available to compare nonlinear UKF workloads with linear Kalman filtering.

## Dense covariance validation and UKF profile

`detail::validate_positive_semidefinite` now uses a normalized Cholesky factorization to accept dense positive-definite matrices. If the factorization fails, the existing eigensolver path still decides rank-deficient and near-semidefinite cases using the normalized eigenvalue tolerance `1e-10`. Diagonal inputs retain their existing direct checks. This avoids an eigensolve for the common dense positive-definite case without changing the rank or tolerance policy.

The direct kernel benchmark constructs eight dense SPD matrices per dimension from deterministic lower-triangular factors. Each timed batch validates the matrices repeatedly, including allocation and factorization work. It checks the returned scale against the matrix maximum. Two warmups precede nine measured batches, and seven paired GCC Release processes alternate baseline/current order.

| Dimension | Baseline per validation | Current per validation | Paired baseline/current | Baseline process range | Current process range | Paired processes favoring current |
| --------: | ----------------------: | ---------------------: | ---------------------: | --------------------: | -------------------: | -------------------------------: |
| 16 | 7.631 µs | 1.676 µs | 4.553x | 7.567–9.464 µs | 0.994–1.761 µs | 7/7 |
| 32 | 28.933 µs | 4.249 µs | 6.809x | 28.389–35.825 µs | 4.163–6.199 µs | 7/7 |
| 64 | 134.864 µs | 47.908 µs | 2.743x | 127.140–179.312 µs | 37.592–59.652 µs | 7/7 |
| 128 | 622.500 µs | 172.167 µs | 3.655x | 610.350–822.583 µs | 166.983–188.467 µs | 7/7 |

The public UKF profile uses dense correlated covariances and coupled linear state and measurement maps, with the independent linear Kalman filter as its reference. Prediction and correction outputs met the same `2e-10` scaled state and covariance error bounds. The table shows selected public-call timings; the end-to-end result is less consistent than the isolated validator, since sigma-point transforms and other matrix operations remain in the timed path.

| State/output size | Predict baseline | Predict current | Paired ratio | Correct baseline | Correct current | Paired ratio |
| ---------------: | ---------------: | --------------: | -----------: | ---------------: | --------------: | -----------: |
| 16 | 0.0141 ms | 0.0102 ms | 1.912x | 0.0195 ms | 0.0171 ms | 1.556x |
| 32 | 0.0696 ms | 0.0407 ms | 1.767x | 0.1132 ms | 0.0870 ms | 1.268x |
| 64 | 0.3585 ms | 0.2792 ms | 1.274x | 0.5719 ms | 0.4849 ms | 1.181x |

At 16 states, six of seven process pairs favored the current implementation for both operations; at 32 states the counts were 7/7 for prediction and 6/7 for correction. At 64 states each operation favored current in 5/7 pairs and process ranges overlapped: prediction was 0.3243–0.4312 ms baseline versus 0.2531–0.3674 ms current; correction was 0.5491–0.8008 ms versus 0.4750–0.6757 ms. These measurements do not establish an end-to-end speedup at that size. The microbenchmark still favored the Cholesky validator in all seven pairs at every tested dimension, with non-overlapping baseline/current process ranges. The supported runtime claims are limited to the validator kernel and the workload-specific UKF, dense RTS, and affine continuous-discrete EKF predictions measured here. No performance claim is made for other APIs that share this helper.

`test_unscented_kalman_filter.cpp` exercises dense correlated SPD covariances against the linear Kalman filter, exact rank-one covariance, a covariance with a normalized eigenvalue of `-5e-11` that remains within tolerance, and one with `-2e-10` that must be rejected without changing filter state. Build the harness with `cmake --build build/performance/gcc-release-baseline --target benchmark_nonlinear_ukf` and `cmake --build build/performance/gcc-release-current --target benchmark_nonlinear_ukf`. Reproduce the direct kernel workload with `build/performance/gcc-release-current/benchmark_nonlinear_ukf.exe --psd` and the public UKF workload with `build/performance/gcc-release-current/benchmark_nonlinear_ukf.exe --dense`. Raw paired records and summaries are `build/performance/results/dense-psd-validator-paired-7-runs.txt`, `build/performance/results/dense-psd-validator-summary.log`, `build/performance/results/dense-ukf-psd-paired-7-runs.txt`, and `build/performance/results/dense-ukf-psd-summary.log`. The GCC environment was 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, AMD Ryzen 7 8840HS. The public dense UKF workload also passed under MSVC Release; no compiler-to-compiler timing claim is made.

## Continuous-discrete EKF affine dense-covariance profile

This profile measures public `ContinuousDiscreteEkf::predict_to` for `\dot{x} = -0.45 x` over `0.4` time units. The initial covariance and process spectral density are dense positive-definite matrices built deterministically from lower-triangular factors. The exact reference is `x(t) = exp(-0.45t) x_0` and `P(t) = exp(-0.9t) P_0 + (1 - exp(-0.9t)) Q_c / 0.9`. State dimensions are 4, 8, and 16. The output dimension is zero, so this measures prediction only.

The ODE tolerances are absolute `1e-10` and relative `1e-9`; initial and maximum step are `0.1`. Every run accepted five, five, and four steps at the three dimensions, with no rejected steps. The filter is constructed before timing. The timed interval includes Dormand–Prince propagation, callback evaluation, and final covariance validation. Each output must match the exact state and covariance within scaled error `2e-8`, and covariance symmetry within `1e-10`. Two warmups precede nine timed predictions per process. Seven GCC Release pairs alternate baseline/current order.

| State dimension | Baseline median | Current median | Paired baseline/current | Baseline process range | Current process range | Paired processes favoring current |
| --------------: | --------------: | ------------: | ---------------------: | --------------------: | -------------------: | -------------------------------: |
| 4 | 0.0168 ms | 0.0099 ms | 1.612x | 0.0104–0.0266 ms | 0.0097–0.0165 ms | 6/7 |
| 8 | 0.0347 ms | 0.0261 ms | 1.138x | 0.0269–0.0453 ms | 0.0256–0.0417 ms | 6/7 |
| 16 | 0.0832 ms | 0.0741 ms | 1.134x | 0.0571–0.0853 ms | 0.0501–0.0781 ms | 7/7 |

The baseline/current comparison uses the same timed EKF and ODE source files; only PSD validation differs. Paired process ratios favor current in all but one process at dimensions 4 and 8, and in all seven at dimension 16. Marginal process ranges overlap, so the small absolute-time differences remain noise-sensitive. The result supports a modest prediction-path improvement for these dense affine covariance workloads, not a general EKF speedup. Nonlinear dynamics and larger-state prediction remain unmeasured; dense correction is evaluated separately below. GCC timings used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, AMD Ryzen 7 8840HS. The same benchmark passed under MSVC Release; no cross-compiler timing claim is made. Rebuild both paths with `cmake --build build/performance/gcc-release-baseline --target benchmark_kalman_prediction` and `cmake --build build/performance/gcc-release-current --target benchmark_kalman_prediction`, then repeat seven alternating process pairs from the repository root:

```powershell
for ($pair = 1; $pair -le 7; $pair++) {
    if ($pair % 2 -eq 1) { $order = @('current', 'baseline') }
    else { $order = @('baseline', 'current') }
    foreach ($name in $order) {
        & "build/performance/gcc-release-$name/benchmark_kalman_prediction.exe" --continuous-discrete
        if ($LASTEXITCODE -ne 0) { throw "EKF benchmark failed for $name" }
    }
}
```

Raw paired records and summaries are `build/performance/results/cd-ekf-psd-paired-7-runs.txt` and `build/performance/results/cd-ekf-psd-summary.log`.

## Repeated dense continuous-discrete EKF correction

`ContinuousDiscreteEkf::correct` now keeps correction scratch matrices and its LLT object in the filter for state dimensions of at least 64. It reuses storage for the prior-measurement cross-covariance, innovation covariance, gain, Joseph covariance update, corrected state, and innovation whitening. The innovation covariance is still factorized for every measurement. Ordinary `KalmanFilter` and `ExtendedKalmanFilter` corrections and smaller continuous-discrete filters retain the original correction path.

The paired benchmark uses dense correlated covariances and measurement maps at state/output dimensions 8/4, 32/16, and 64/32. It applies eight sequential corrections per batch, checks each posterior against an independent LDLT Gaussian-conditioning and Joseph-update reference, and checks innovation covariance, NIS, log likelihood, symmetry, and positive semidefiniteness. Each process median summarizes nine batches. The same optimized benchmark source and harness were used against a preserved pre-workspace library and the current library; the 21 process pairs alternate baseline/current launch order. GCC was 16.2.0 with Eigen 3.4.1, Ninja, Windows x64 Release on an AMD Ryzen 7 8840HS.

| State/output | First correction baseline/current | Repeated correction baseline/current | Median paired ratio, repeated | Pairs favoring current, repeated |
| -----------: | --------------------------------: | ------------------------------------: | ----------------------------: | -------------------------------: |
| 8/4 | 1.600/1.700 µs | 1.514/1.571 µs | 0.964x | 2/21 |
| 32/16 | 12.800/13.200 µs | 12.600/12.871 µs | 0.982x | 7/21 |
| 64/32 | 124.800/100.400 µs | 134.043/84.300 µs | 1.542x | 21/21 |

For 64 states, the repeated-correction process medians ranged from 117.329 to 158.343 µs at baseline and from 78.643 to 92.829 µs with the workspace. The first call includes workspace allocation; its medians were 124.800 and 100.400 µs, with a paired ratio of 1.215x and 20/21 pairs favoring current. The complete eight-correction sequence had medians of 133.313 and 86.750 µs per correction, respectively, and favored current in all 21 pairs. The lower-dimensional results show no benefit. These results support a workload-specific claim for repeated dense corrections at 64 states and 32 measurements, not for other state sizes or correction APIs.

At 64/32, the retained workspace owns approximately 10,400 doubles (about 83.2 kB), including the LLT factorization storage and excluding Eigen object metadata and allocator overhead. This storage is additional to the filter's persistent state and covariance and can be material on embedded targets. The large-state regression test applies repeated dense correlated updates and checks posterior states, covariances, innovation covariance, residual, NIS, and log likelihood against independent references. It separately checks covariance symmetry and positive semidefiniteness. The test also forces a finite-input overflow in the innovation covariance, verifies failure leaves the estimate unchanged, and verifies a subsequent valid correction succeeds.

The separate `benchmark_kalman_correction` measures ordinary dense `KalmanFilter::correct`. Seven paired GCC Release processes alternate launch order; each timing is the median of nine batches of eight corrections. The comparison used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. The batch reference and covariance checks passed in every process.

| State/measurement | Baseline median | Current median | Paired baseline/current | Pairs favoring current |
| ---------------: | --------------: | -------------: | ---------------------: | ---------------------: |
| 8/4 | 1.138 µs | 1.200 µs | 0.958x | 0/7 |
| 32/16 | 12.488 µs | 12.663 µs | 0.968x | 2/7 |
| 64/32 | 111.713 µs | 111.588 µs | 0.973x | 2/7 |

These measurements do not support a speed claim for ordinary `KalmanFilter::correct`. The raw paired records and summary are `build/performance/results/dense-kalman-correction-paired-7-runs.txt` and `build/performance/results/dense-kalman-correction-summary.txt`; run them with `powershell -File build/performance/results/run_dense_kalman_correction_pairs.ps1` and summarize with `powershell -File build/performance/results/summarize_dense_kalman_correction_pairs.ps1`.

The raw continuous-discrete profile and summary are `build/performance/results/cd-ekf-correction-paired-21-runs.txt` and `build/performance/results/cd-ekf-correction-21-pair-summary.txt`. Its source manifest is `build/performance/results/kalman-correction-baseline-manifest.json`; at the time of that comparison it covered 95 files and recorded `src/estimation.cpp` as the only difference. A later CMake change added an opt-in phase-profiler definition that defaults off and does not change this EKF benchmark path. The provenance record is `build/performance/results/cd-ekf-correction-provenance.json`. Rebuild the baseline/current continuous-discrete harnesses with `cmake --build build/performance/gcc-release-kalman-correction-baseline --target benchmark_kalman_prediction` and `cmake --build build/performance/gcc-release-current --target benchmark_kalman_prediction`, repeat paired runs with `powershell -File build/performance/results/run_cd_ekf_correction_21_pairs.ps1`, and summarize with `powershell -File build/performance/results/summarize_cd_ekf_correction_21_pairs.ps1`.

## Held-input allocation path in continuous-discrete EKF

The held-vector overload of `ContinuousDiscreteEkf::predict_to` now passes a reference to the fixed input through the ODE stages. The previous overload wrapped that vector in `TimedInput`, returning an owning `Vector` at each dynamics evaluation. The benchmark compares the held-vector overload with that same constant-callback route. State/input dimensions are 4/4, 8/8, and 16/16, with dense affine dynamics, dense covariances, a 0.4 interval, and identical ODE tolerances. The filter is constructed outside timing. Two warmups precede nine predictions per route, and route order alternates within each process. Seven baseline/current process pairs alternate order.

Both routes match the exact affine state and covariance, take the same ODE step path, and invoke the dynamics callback 35, 35, and 28 times. The held-vector path removes one owning input-vector materialization per callback. The table reports callback/held median ratios; values above one favor the held-vector overload. The relative-effect column is the median across process pairs of `(current callback/held) / (baseline callback/held)`. The last column gives the number of current-build processes in which the callback route was slower.

| State/input | Baseline callback/held | Current callback/held | Median paired relative effect | Current callback slower |
| ----------: | ---------------------: | --------------------: | ---------------------------: | ----------------------: |
| 4/4 | 1.000x | 1.077x | 1.069x | 6/7 |
| 8/8 | 0.989x | 1.037x | 1.088x | 4/7 |
| 16/16 | 0.996x | 1.014x | 1.032x | 7/7 |

The 4-state case favored the held-vector overload in six of seven current processes, and the 16-state case favored it in all seven. Current callback/held process ratios ranged from 0.943 to 1.129, 0.930 to 1.144, and 1.010 to 1.031 at 4, 8, and 16 states. The 8-state timing is mixed, with overlapping ranges, so no speed claim is made for that case. These measurements do not support a universal EKF throughput claim; the retained change removes per-stage input-vector copies and shows a repeatable small benefit in the measured 4-state workload. The exact test compares held and constant callback predictions, including time, accepted/rejected steps, state, and covariance. GCC results and reproduction commands are in `build/performance/results/cd-ekf-held-input-final-paired-7-runs.txt` and `build/performance/results/cd-ekf-held-input-final-summary.log`. The corresponding MSVC Release correctness and timing smoke output is `build/performance/results/cd-ekf-held-input-msvc-release.txt`; no cross-compiler timing claim is made.

## Endpoint-only continuous-discrete EKF prediction

The continuous-discrete EKF integrates the nonlinear state and the covariance equation with the state Jacobian along the predicted trajectory. The new internal Dormand–Prince entry point uses the same step, error-control, and event-localization code and retains only the endpoint and termination diagnostics. Prediction still honors requested times as internal step boundaries and supplies the full augmented state to event callbacks. A terminal event before the requested time leaves the filter estimate intact. Completion at the requested time can commit the new state and covariance. [Särkkä and Sarmavuori, Gaussian filtering and smoothing for continuous-discrete dynamic systems](https://users.aalto.fi/~ssarkka/pub/cdgen-smooth.pdf)

The numerical derivative fallback now perturbs only state coordinates. The inputs and parameters supplied to the dynamics stay fixed at each ODE stage. The analytic and joint callbacks retain full block validation, and the public model Jacobian evaluator still computes all requested blocks. The prediction reuses its operating-point vectors and covariance product buffer across stages. The integrator swaps the two state buffers after an accepted step and reuses the saved endpoint derivative as the first stage of the next trial. [Dormand and Prince, A family of embedded Runge–Kutta formulae](https://doi.org/10.1016/0771-050X(80)90013-3)

The tests compare the public integrator and EKF prediction callback traces on a requested grid. They also cover early and exact-endpoint terminal events, an event failure after accepted steps, a successful retry, and fixed inputs and parameters that reject finite-difference perturbations. An invalid unused analytic Jacobian block still fails prediction through the common validator. The held-vector benchmark now checks the current FSAL identity of one initial derivative plus six per attempted step.

The nonlinear benchmark uses a manufactured sinusoidal state trajectory around which the Jacobian is a dense orthogonally transformed stable matrix. The covariance reference integrates each transformed covariance entry analytically with the corresponding pair of decay rates. It tests full covariance and state at the endpoint, the step counts, and the dynamics evaluation count. Both binaries use the same benchmark object with the archived and current kernels. Two rounds of 11 alternating process pairs used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Two warmups preceded nine timed predictions per process. Filter construction and correctness checks were outside the timed interval.

| States / inputs / parameters | Jacobian | Previous median, ms | Updated median, ms | First paired speedup | Repeat paired speedup | Dynamics evaluations, previous → updated |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 / 4 / 12 | Finite difference | 11.4981 | 3.1126 | 2.82× | 2.79× | 19,453 → 6,749 |
| 16 / 8 / 16 | Finite difference | 23.8710 | 10.5647 | 2.28× | 3.04× | 29,727 → 12,111 |
| 32 / 8 / 16 | Analytic | 4.2818 | 3.9506 | 1.09× | 1.33× | 355 → 355 |
| 64 / 16 / 32 | Analytic | 18.5360 | 17.0800 | 1.10× | 1.13× | 307 → 307 |

Both finite-difference cases were faster in all 22 pairs. The 32- and 64-state analytic cases favored the update in 20/22 and 18/22 pairs, respectively. Their timing ranges overlapped. All four cases had identical accepted and rejected step counts, and their maximum reference error was unchanged to the reported precision. At 64 states the previous prediction stored 49 accepted-history vectors, including the initial sample. Omitting these copies removes 1,630,720 bytes of augmented-state payload for that solve, apart from the storage of the current state and integrator workspace.

A separate seeded SciPy DOP853 check integrates 24 coupled nonlinear problems with analytic, joint, and finite-difference dynamics. It compares state and covariance at two successive prediction times with a changing input and correlated process noise. The maximum scaled state error was `7.92e-11`, and the maximum relative covariance error was `3.12e-9`.

Reproduce the timing and reference checks using the archived source and shared benchmark object.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_kalman_prediction
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_kalman_prediction.dir/benchmarks/kalman_prediction.cpp.obj"
$objects = foreach ($name in @('ode', 'estimation', 'differentiable_models')) {
    g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/ekf-endpoint-baseline-$name.cpp" -o "$results/ekf-endpoint-baseline-$name.obj"
    "$results/ekf-endpoint-baseline-$name.obj"
}
g++ $harness @objects "$build/libControlLibrary.a" -o "$results/ekf-endpoint-baseline.exe"
python "$results/compare_ekf_endpoint.py" "$results/ekf-endpoint-baseline.exe" "$build/benchmark_kalman_prediction.exe" "$results/ekf-endpoint-final-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/nonlinear_ekf_reference.cpp" "$build/libControlLibrary.a" -o "$results/nonlinear_ekf_reference.exe"
python "$results/nonlinear_ekf_reference.py" "$results/nonlinear_ekf_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). Both compilers passed the nonlinear and held-input benchmark checks and all 24 SciPy prediction cases. Separate GCC `-O2` builds of the changed translation units with Eigen assertions enabled passed the ODE, differentiation and continuous-discrete EKF tests. The packaged source ZIP contains both internal headers. The previous 191 independent SciPy cases passed again. Raw timings, verification logs and file hashes are indexed in `build/performance/results/ekf-endpoint-provenance.json`.

## Nonlinear UKF profile

The new nonlinear workload separates public `predict` and `correct` calls at state/output dimensions 2, 8, 32, and 64. Both maps are diagonal except for one quadratic coordinate. The remaining coordinates are linear. Process and measurement covariances are diagonal; `alpha = 1`, `beta = 2`, and `kappa = 0`. Filters are reset outside each timed interval. Two warmups precede nine measured calls; seven paired GCC Release processes alternate baseline/current order.

The reference derives prediction and correction moments from the scaled unscented transform equations. For the quadratic coordinate, the transformed variance contains the `n + 1` coefficient on the squared prior variance under these options. This is the transform’s quadrature result; it is not substituted with the exact Gaussian fourth moment. The benchmark checks state and covariance errors to `2e-10` times their reference norms and covariance symmetry to `2e-12` times its norm. `test_unscented_kalman_filter.cpp` also checks the multivariate quadratic moment formula independently.

| State/output size | Predict baseline | Predict current | Paired baseline/current | Correct baseline | Correct current | Paired baseline/current |
| ---------------: | --------------: | -------------: | ---------------------: | --------------: | -------------: | ---------------------: |
| 2 | 0.0010 ms | 0.0012 ms | 1.385x | 0.0016 ms | 0.0024 ms | 0.882x |
| 8 | 0.0036 ms | 0.0052 ms | 0.712x | 0.0051 ms | 0.0080 ms | 0.638x |
| 32 | 0.0466 ms | 0.0601 ms | 0.945x | 0.0646 ms | 0.1037 ms | 0.822x |
| 64 | 0.2624 ms | 0.2931 ms | 0.985x | 0.5300 ms | 0.5102 ms | 1.049x |

Baseline and current source lines are identical for this method, and process ranges overlap broadly. The ratios do not support a speed claim or an implementation change; they identify callback mapping and dense transform work as costs to examine on representative nonlinear models. Reproduce the profile with `build/performance/results/run_nonlinear_ukf_pairs.ps1` and `python build/performance/results/summarize_nonlinear_ukf_pairs.py`. Raw process records and summaries are in `build/performance/results/nonlinear-ukf-before-buffer-trial-paired-7-runs.txt` and `build/performance/results/nonlinear-ukf-before-buffer-trial-summary.log`.

A sigma-input-buffer trial moved the positive and negative state vectors out of the transform loop. Its nonlinear profile did not show a consistent benefit across prediction, correction, and state size: at 32 states the median baseline/trial ratios were 1.117x for prediction and 0.913x for correction; at 64 they were 0.810x and 1.006x. Timing ranges overlapped, and lower-dimensional measurements were close to timer resolution. I reverted the trial and restored the current implementation to the baseline source contents. The candidate is archived in `build/performance/results/unscented_kalman_filter_sigma_buffer_trial.cpp` (SHA-256 `00851C897C1487B83AEC0B6B75BF04F7DEDB773BB17FD705F2C0040F01E963CC`), with paired results in `build/performance/results/nonlinear-ukf-sigma-buffer-trial-paired-7-runs.txt` and the summary in `build/performance/results/nonlinear-ukf-sigma-buffer-trial-summary.log`.

## Coupled nonlinear UKF covariance updates

The UKF forms the scatter of the transformed sigma points with symmetric rank updates on one triangle. The same operation applies the signed central covariance adjustment. Diagonal positive-definite priors obtain their root directly by taking square roots of their variances. Factorization of dense priors still scales by coordinate, with the spectral root available for semidefinite priors. Symmetrization preserves identical entries and the diagonal, including subnormal variances. [Julier and Uhlmann, Unscented Filtering and Nonlinear Estimation](https://ieeexplore.ieee.org/document/1271397)

For correction, write the prior as $P=LL^\top$ and the innovation covariance as $S=JJ^\top$. With cross covariance $C$, the triangular solves give $B=CJ^{-\top}$ and $K=BJ^{-1}$. When the prior has a sufficiently well-conditioned row-normalized triangular root, the implementation estimates the size of the relative downdate $W=L^{-1}B$. Requiring $\|W\|_1\|W\|_\infty<0.5$ bounds the squared spectral norm of $W$. In exact arithmetic, $P-BB^\top=L(I-WW^\top)L^\top$ then retains at least half the factored prior in every direction. If the bound fails, the correction forms the posterior from transformed residual offsets and measurement noise. A candidate that fails covariance validation also goes through that residual calculation before returning a status. Near-exact observations, where subtraction can erase the posterior variance, exercise the residual path.

The coupled nonlinear benchmark includes reset and ten alternating predict/correct cycles with dense correlated prior, process, and measurement covariances. It checks every estimate with an independent sigma-point loop and a direct conditional covariance calculation. The benchmark separately times reset, reset followed by one prediction, and reset followed by the full sequence. Reference calculations run outside the timed interval.

An instrumented build confirmed 108 of 120 corrections used the downdate at each benchmark size. In the first guard trial, all 120 corrections at 64 states used the residual path. The final row criterion requires each diagonal of the prior root to exceed two thirds of the row absolute sum. After dividing each row by its diagonal, the off-diagonal row sum is then below one half. This bounds the infinity-norm condition number of the row-normalized factor by three. Trials of a persistent covariance-root cache gave inconsistent sequence improvements in the ablation rounds. The final implementation uses call-local factors.

Two rounds of eleven alternating process pairs used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed nine sequences. The table gives first-round process medians in milliseconds and the median of the paired speedups from each round.

| States / outputs | Previous median, ms | Updated median, ms | First paired speedup | Repeat paired speedup | Faster pairs, first / repeat |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 / 4 | 0.1499 | 0.1452 | 1.08× | 1.08× | 7/11 / 7/11 |
| 16 / 8 | 0.3258 | 0.3374 | 1.01× | 1.29× | 7/11 / 8/11 |
| 32 / 16 | 1.1298 | 1.1251 | 1.11× | 1.33× | 7/11 / 9/11 |
| 64 / 24 | 7.3826 | 6.4605 | 1.13× | 1.24× | 11/11 / 9/11 |

Reset and reset-plus-first-prediction ranges overlapped. The 64-state sequence gives the most consistent timing evidence. Its first-round ranges were `6.1101–8.3654` ms for the previous implementation and `4.3769–7.8254` ms for the update. The 32-state result varied more between rounds, and the 8- and 16-state results remain sensitive to process timing.

Unit tests check the sigma-point basis and order, retries after failed covariance updates and reset, transitions to a rank-one covariance, mixed-scale correlations, subnormal variance, and negative central covariance adjustments. Analytical conditioning checks cover both a modest covariance reduction and a near-exact measurement with a correlated posterior. An independent NumPy and SciPy reference evaluated all predictions and corrections on 24 further nonlinear cases with dense correlations, multiple sigma-point weight choices, and rectangular measurement maps. Both compilers passed, with worst scaled state error `4.33e-16`, relative covariance error `1.37e-15`, and minimum covariance eigenvalue `0.0019821` across those cases.

Reproduce the benchmark pairing and independent reference from the archived pre-change UKF source and the current benchmark object.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_nonlinear_ukf
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$snapshot = "$results/ukf-root-baseline-source"
$harness = "$build/CMakeFiles/benchmark_nonlinear_ukf.dir/benchmarks/nonlinear_ukf.cpp.obj"
g++ -O3 -DNDEBUG -I"$snapshot/include" -Iinclude -isystem $eigen -c "$snapshot/src/unscented_kalman_filter.cpp" -o "$results/ukf-root-baseline.obj"
g++ $harness "$results/ukf-root-baseline.obj" "$build/libControlLibrary.a" -o "$results/ukf-sequence-baseline.exe"
python "$results/compare_ukf_root.py" "$results/ukf-sequence-baseline.exe" "$build/benchmark_nonlinear_ukf.exe" "$results/ukf-sequence-final-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/coupled_ukf_reference.cpp" "$build/libControlLibrary.a" -o "$results/coupled_ukf_reference.exe"
python "$results/coupled_ukf_reference.py" "$results/coupled_ukf_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The coupled nonlinear benchmark passed its sequence checks on MSVC. A separate GCC `-O2` build of `unscented_kalman_filter.cpp` with Eigen assertions enabled passed the UKF test. The 149 previously recorded SciPy comparisons also passed. Raw timings, branch counts, verification logs and file hashes are indexed in `build/performance/results/coupled-ukf-provenance.json`.

## Independent reference check

The current Release build's `reference_ecosystem` output passed the Python/SciPy 1.18.1 and NumPy 2.5.3 comparison for 24 PCG cases, 16 balanced-reduction cases, and 20 fixed-interval smoothing cases. The largest scaled differences were `2.1e-16`, `1.2e-15`, and `5.6e-16`, respectively. PCG's maximum relative true residual was `9.83e-12`, with at most 16 iterations.

The reference executable can be rebuilt with `cmake --build build/performance/gcc-release-current --config Release --target reference_ecosystem`. On this Windows setup, the comparison was run with the locally installed Python 3.14 environment using `python benchmarks/ecosystem_reference.py build/performance/results/ecosystem-current.txt` after saving the executable output to that file.

## High-degree chi-square tail stability

The regularized-gamma series used for chi-square survival probabilities did not converge within its 10,000-iteration limit at `degrees_of_freedom = 100000000` and `statistic = degrees_of_freedom`. The implementation now uses the uniform large-shape expansion of the upper incomplete gamma ratio for shape `a >= 1e7`, retaining the complementary-error-function term and the leading correction described in [NIST DLMF §8.12](https://dlmf.nist.gov/8.12). The existing series and continued-fraction paths remain for smaller shapes.

`test_statistics` now checks finite, bounded, monotonically decreasing probabilities over offsets from `-4` to `+8` standard deviations at degrees of freedom `1e8`, `1e9`, and `1e10`. At the branch threshold (`df = 2e7`), it checks the central value (`0.4999579477912763`), the `+2` standard-deviation value (`0.022767202690697624`), and the `+4` value (`3.1883350517950344e-5`) against SciPy 1.18.1 `special.gammaincc(df / 2, statistic / 2)`. It repeats these three reference checks at `df = 1e8` with values `0.4999811936805463`, `0.02275776688392221`, and `3.176597495002537e-5`. The respective absolute test tolerances are `1e-12`, `1e-12`, and `1e-15`. The GCC Release statistics test command is `ctest --test-dir build/performance/gcc-release-current -R '^statistics$' --output-on-failure`.

The preserved GCC baseline fails to converge at the central `1e8` case. Its probe source and failure output are `build/performance/results/chi_square_baseline_probe.cpp` and `build/performance/results/chi-square-baseline-probe.log`. The benchmark workload uses `df = 1e8` and `statistic = df + 2*sqrt(2*df)`, for which both implementations return a probability. Each process warms up twice and records nine times for 1,024 evaluations; seven paired processes alternate baseline and updated order. The baseline library is the preserved GCC Release snapshot, and both harnesses are compiled with GCC 16.2.0 using `-O3 -std=c++17` on Windows x64 with Eigen 3.4.1 and an AMD Ryzen 7 8840HS.

| Workload | Baseline median | Updated median | Median paired ratio | Process-median range, baseline | Process-median range, updated |
| -------: | --------------: | ------------: | -----------------: | ----------------------------: | ---------------------------: |
| 1,024 chi-square survival evaluations, `df = 1e8`, `z = +2` | 0.6407 ms | 0.0514 ms | 12.55x | 0.6250–0.6660 ms | 0.0499–0.0669 ms |

SciPy 1.18.1 gives `0.022757766883922212` for this input. The baseline’s absolute error is `9.19e-10`; the updated result’s error is `1.16e-14`. The source and reproducibility scripts are `build/performance/results/chi_square_tail_benchmark.cpp`, `build/performance/results/build_chi_square_tail_benchmarks.ps1`, `build/performance/results/run_chi_square_tail_pairs.ps1`, and `build/performance/results/summarize_chi_square_tail.py`. Raw paired output is in `build/performance/results/chi-square-tail-paired-7-runs.txt`; the summary is in `build/performance/results/chi-square-tail-summary.log`. The paired speed ratio is specific to this workload. One inner baseline sample reached `0.7785 ms`; medians were used to reduce timing noise.

After the latest numerical changes, the full GCC Release suite passed 51/51 and the MSVC Release suite passed 50/50. The modeling, simulation, and analysis targets changed in this optimization effort were built and exercised on both compilers. Current suite logs are `build/performance/results/final-gcc-ctest-performance.log` and `build/performance/results/final-msvc-ctest-performance.log`.

After the final source change, the independent SciPy 1.18.1 / NumPy 2.5.3 comparison also passed again: 24 PCG, 16 balanced-reduction and 20 RTS cases. The largest scaled differences were `2.08e-16`, `1.11e-15` and `5.55e-16`; the maximum PCG true relative residual was `9.82e-12` over at most 16 iterations. The final comparison output is in `build/performance/results/final-scipy-reference.log`.

## Sparse prepared QP profile and rejected residual-cache trial

The new sparse QP benchmark separates constructor setup from repeated cold solves. It uses a tridiagonal Hessian with diagonal 3 and off-diagonal `-0.5`, a lower-bidiagonal first-difference constraint matrix, and box bounds `[-0.5, 0.5]`. Twelve planted interior solutions form each batch at `n = m = 256`, `1,024`, `4,096`, and `16,384`; each run uses `absolute_tolerance = relative_tolerance = 1e-8` and `max_iterations = 2000`. The benchmark validates the primal against the planted KKT solution, checks public original-coordinate residuals and verifies an unchanged checksum. Every case averaged ten ADMM iterations, with maximum primal error `4.7e-9`.

An implementation trial reused the scaled constraint product `B*x = E*A*D*x` to avoid recomputing `A*primal` during the next residual assessment. It passed the sparse QP tests, including a mixed-scale planted-KKT case. The test uses that analytical KKT pair as its forward-error reference: a dense QP solve with the same absolute tolerance can accept zero in the `1e-12`-curvature coordinate because its stationarity residual is already below the configured absolute tolerance.

The trial did not produce a repeatable solve-time reduction and was reverted. Each process warmed up twice and measured nine batches of twelve cold solves; seven paired processes alternated baseline and trial order. Setup was measured separately over nine constructions. Both implementations used the same deterministic workloads and GCC Release environment.

| Variables and constraints | Baseline setup median | Trial setup median | Baseline solve-batch median | Trial solve-batch median | Median paired baseline/trial ratio |
| -------------------------: | --------------------: | -----------------: | --------------------------: | -----------------------: | --------------------------------: |
| 256 | 0.1078 ms | 0.1224 ms | 0.8365 ms | 0.8906 ms | 0.977x |
| 1,024 | 0.4307 ms | 0.4726 ms | 3.2099 ms | 3.2459 ms | 0.998x |
| 4,096 | 2.6475 ms | 2.4730 ms | 17.3977 ms | 15.9353 ms | 1.048x |
| 16,384 | 9.5996 ms | 10.2907 ms | 78.0272 ms | 80.6059 ms | 0.941x |

The process-median ranges overlapped. At 4,096 variables the trial’s apparent 1.048x gain was small and did not separate the timing ranges; at 16,384 it was slower. No sparse-QP kernel change is retained. The candidate source is archived at `build/performance/results/sparse_quadratic_program_scaled_ax_trial.cpp`; paired samples and summaries are in `build/performance/results/sparse-qp-scaled-ax-trial-paired-7-runs.txt`, `build/performance/results/sparse-qp-scaled-ax-trial-summary.log`, and the corresponding `sparse-qp-scaled-ax-trial-large-*` files. The trial source hash is `6DDC4E8FCCC75B8710B964D459B74977B1CF7C0B4A684C1930CD10342F0170D5`.

The post-trial and preserved-baseline `src/sparse_quadratic_program.cpp` files were byte-identical after this trial was reverted. Their paired profile had wide, overlapping process ranges. The following profile measures a separate solver change. Reproduce the earlier banded baseline/current profile with `build/performance/results/run_sparse_qp_pairs.ps1`, then summarize it with `python build/performance/results/summarize_sparse_qp_pairs.py`.

### Sparse active-set correction with a matrix-free Schur solve

The prepared sparse QP can reuse the normalized Hessian factor from its curvature check to predict a solution at fixed ADMM checkpoints. Finite equality rows and rows with nonzero signed multipliers define the working set. For the normalized Hessian $H$ and active scaled rows $B_a$, the solver eliminates the primal variables and solves the Schur system with operator $B_aH^{-1}B_a^T$. Preconditioned conjugate gradients apply $H^{-1}$ by triangular solves and use squared scaled row norms as a diagonal preconditioner. The implementation uses at most 32 Krylov iterations per attempt at ADMM iterations 25 and 100. It retains the extra factor only for problems eligible for the correction. Active-set polishing in operator splitting similarly uses an estimated working set and a second linear solve. [Stellato et al., OSQP operator splitting](https://osqp.org/docs/solver/index.html)

The candidate is accepted only if its multipliers have valid signs on the selected inequalities and the original-coordinate feasibility, stationarity, and normal-cone tests pass. Dependent rows can produce a singular Schur operator. Rejected candidates leave the ADMM iterate available for continuation. Tests exercise successive changes among lower, upper, equality, and unbounded rows, together with consistent and contradictory dependent equalities.

The active benchmark uses fixed irregular sparsity with changing objectives and bounds. Each eight-solve batch plants feasible primals and signed multipliers, including both active inequality sides, equality rows, and slack or unbounded rows. Warm-mode batches reuse the preceding primal and signed dual after the first request. Cold-mode batches start every solve from zero. The solver uses `rho=0.2`, absolute and relative tolerances of `1e-8`, and the default 4,000-iteration budget. The same workloads check forward error and original-coordinate KKT residuals outside the timed interval. The original banded control workloads finish in ten ADMM iterations and never reach the first correction checkpoint.

Two rounds of seven alternating process pairs per mode used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed seven eight-solve batches. Setup was timed separately over nine repetitions. The first round ran during a slower host period, and all pairs remain in the timing record.

| Start | Variables / constraints | Baseline batch median, ms | Updated batch median, ms | First paired speedup | Repeat paired speedup | Faster pairs | Baseline → updated ADMM iterations per batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm | 256 / 192 | 35.8185 | 13.1827 | 2.64× | 3.26× | 13/14 | 896 → 200 |
| Warm | 1,024 / 768 | 113.9824 | 42.4075 | 3.18× | 3.44× | 14/14 | 919 → 200 |
| Warm | 4,096 / 3,072 | 633.1451 | 214.1689 | 2.85× | 3.41× | 13/14 | 939 → 200 |
| Cold | 256 / 192 | 42.6690 | 12.7654 | 3.35× | 3.51× | 14/14 | 924 → 200 |
| Cold | 1,024 / 768 | 165.8913 | 48.7697 | 3.40× | 4.34× | 14/14 | 951 → 200 |
| Cold | 4,096 / 3,072 | 712.2438 | 208.7849 | 3.39× | 3.19× | 14/14 | 969 → 200 |

Across the active fixtures, the maximum absolute primal or signed dual error against the planted solution was `4.98e-8` in the archived solver and `1.07e-12` in the revised solver. Separate instrumentation recorded one correction at iteration 25 per solve, with 15–16 PCG iterations and 17–18 applications of the Schur operator. Setup timing ratios varied. The prepared objects retain an extra sparse Hessian factor when eligible. At 4,096 variables the retained factor stored 22,189 lower-triangular coefficients plus its diagonal, indices, and permutations.

SciPy 1.18.1 SLSQP independently solved 24 mixed-scale cases with repeated changes in active sides. The C++ reference harness uses `rho=0.25` and absolute and relative tolerances of `1e-10`. The archived GCC solver and both updated C++ builds matched all 24 cases. The updated solver's largest errors against the planted primal and multipliers were `3.83e-13` and `5.37e-13` in normalized coordinates, and its largest original-coordinate physical residual was `2.86e-12`. The independent SLSQP primal differed by up to `1.63e-7` in normalized coordinates, with a maximum objective difference of `6.89e-14` for the updated solver.

The full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The active warm, active cold, and banded interior benchmark checks passed on both compilers. An assertions-enabled GCC build of the changed translation unit passed the sparse QP tests. All 413 earlier independent reference cases and batches passed with the updated library. Raw timing samples, Schur work counts, source and binary hashes, and verification logs are indexed in `build/performance/results/sparse-qp-schur-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_sparse_quadratic_program
$results = 'build/performance/results'
python "$results/compare_sparse_qp_schur.py" "$results/sparse-qp-schur-baseline.exe" build/performance/gcc-release-current/benchmark_sparse_quadratic_program.exe "$results/sparse-qp-schur-new-warm-pairs" warm
python "$results/compare_sparse_qp_schur.py" "$results/sparse-qp-schur-baseline.exe" build/performance/gcc-release-current/benchmark_sparse_quadratic_program.exe "$results/sparse-qp-schur-new-cold-pairs" cold
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/sparse_qp_schur_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/sparse_qp_schur_reference_gcc.exe"
python "$results/sparse_qp_schur_reference.py" "$results/sparse_qp_schur_reference_gcc.exe"
```

## Balanced model-reduction profile

The model-reduction benchmark constructs a dense, orthogonally transformed stable system from known diagonal poles and channel gains. Its analytic references give the exact reachability and observability Gramians, Hankel singular values, and retained-channel frequency response. It checks these references outside the measured interval for Gramian-factor generation, singular-value-only analysis, and complete order-`n/2` reduction. Every case had full resolved rank and passed its response and discarded-tail checks.

The benchmark runs two warmups and nine measured calls per process; seven paired GCC Release processes alternate the preserved baseline and current libraries. The table reports the medians across the seven process medians. Current stage times include calls at each dimension. `model_reduction.cpp` is byte-identical in both source trees, so differences between baseline and current do not indicate an optimization.

| States | Current Gramian factors | Current Hankel singular values | Baseline full reduction | Current full reduction | Median paired baseline/current ratio |
| -----: | -----------------------: | -----------------------------: | ----------------------: | ---------------------: | -----------------------------------: |
| 16 | 0.1323 ms | 0.1954 ms | 0.2171 ms | 0.2348 ms | 1.125x |
| 32 | 0.7931 ms | 1.0499 ms | 1.1766 ms | 1.0604 ms | 0.972x |
| 64 | 6.5298 ms | 8.0307 ms | 8.9938 ms | 9.4368 ms | 0.940x |
| 128 | 26.3633 ms | 39.9586 ms | 45.9240 ms | 46.8478 ms | 0.980x |

Process ranges overlap at every dimension and the larger cases show substantial timing spread. No speedup is established, so no model-reduction code change is retained. The profile uses GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, Release, and an AMD Ryzen 7 8840HS. The target was also built and run in MSVC Release with `cmake --build build/performance/msvc-release-current --config Release --target benchmark_model_reduction` and `build/performance/msvc-release-current/Release/benchmark_model_reduction.exe`; its correctness smoke output is `build/performance/results/model-reduction-msvc-release.log`. Those MSVC timings are not compared with GCC. Reproduce the alternating GCC runs with `build/performance/results/run_model_reduction_pairs.ps1`; summarize with `python build/performance/results/summarize_model_reduction_pairs.py`. Raw per-call and process measurements are in `build/performance/results/model-reduction-paired-7-runs.txt`.

### Rectangular Gramian roots before QR compression

The reachability doubling step forms $[F,A^kF]$. The observability step forms $[S,(A^k)^T S]$. The product of each concatenated factor and its transpose gives the corresponding partial Gramian over twice as many samples. When the concatenated width fits the state count, the implementation retains those rectangular columns directly. At larger widths it compresses the transpose with scaled Householder QR in the existing scratch matrix. It restores the public square output by zero padding when the final width is smaller than the state count. The transition-power decay test still runs for models with zero input or output ports. [Eigen 3.4 HouseholderQR reference](https://libeigen.gitlab.io/eigen/docs-3.4/classEigen_1_1HouseholderQR.html)

The new phase benchmark uses 32, 64, and 128 states with 1/3, 2/4, and 3/5 input/output channels, respectively. A dense orthogonal similarity mixes the states in all three problems. Four poles lie between $1-2^{-8}$ and $1-2^{-11}$, and the remaining poles are farther inside the unit disk. The modal Stein equations give the individual Gramian entries by elementwise division and support an independent Hankel reference. The benchmark checks the two Gramian products and the spectrum, then reduces to four states and verifies the projection, tail bound, and transfer-error bound at eight frequencies. The original wide-port benchmark remains a control.

The nilpotent regression compares both factor products against three explicitly accumulated samples in a five-state nonsymmetric model. The same test exercises both rectangular padding and QR compression, and repeats with no sensors to check the zero observability factor.

The rectangular phase avoids five reachability QR factorizations at each benchmark size. It also avoids three, four, and four observability factorizations, respectively. Once both factors are square, the compressed stack has $2n^2$ entries. Factoring its existing scratch storage in place removes the full-stack argument copy and the QR object's owning copy. The power iteration reuses one product buffer.

Two rounds of seven alternating GCC Release process pairs used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process establishes a checked reference, warms up twice, and times nine calls per public operation. The table gives the median of neighboring baseline-to-updated process ratios for each round.

| States | Input/output channels | Gramian factors, first / repeat | Hankel singular values, first / repeat | Full reduction, first / repeat | Faster full-reduction pairs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1 / 3 | 1.58× / 1.70× | 1.66× / 1.37× | 1.72× / 1.28× | 14/14 |
| 64 | 2 / 4 | 2.07× / 2.19× | 1.51× / 1.18× | 1.58× / 1.37× | 12/14 |
| 128 | 3 / 5 | 1.39× / 1.54× | 1.38× / 1.31× | 1.36× / 1.30× | 14/14 |

At 128 states the median full reduction took 53.77 ms before and 39.03 ms after in the first round, and 71.06 ms before and 49.62 ms after in the repeat. These are separate process medians. The paired ratios account for neighboring run order. The wide-port control gave full reduction ratios of 1.06×, 1.04×, 1.19×, and 1.09× over 16–128 states, with only four or five of seven faster pairs per size. Those measurements have insufficient separation for a general wide-port speed claim.

The independent reference uses SciPy 1.18.1 direct discrete Lyapunov solves on 24 systems, including nonnormal triangular dynamics, near-unit poles of both signs, finite decay, absent inputs, and wide ports. The archived and updated solver builds passed. The updated maximum scaled reachability and observability errors were `3.40e-14` and `7.90e-15`, the maximum scaled Hankel error was `2.02e-10`, and the two Lyapunov residuals stayed below `1.30e-15`. [SciPy discrete Lyapunov solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_discrete_lyapunov.html)

The complete GCC 16.2.0 and MSVC 19.50.35721 Release suites passed 52/52 and 51/51. Both compiler builds passed the narrow and wide benchmark checks. The archived kernel and the assertions-enabled updated kernel passed the model-reduction behavior regressions. All 455 earlier independent reference cases and batches passed with the updated library. Raw timing samples, source and binary hashes, and verification logs are indexed in `build/performance/results/gramian-thin-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_model_reduction
$results = 'build/performance/results'
python "$results/compare_gramian_thin.py" "$results/gramian-thin-baseline.exe" build/performance/gcc-release-current/benchmark_model_reduction.exe "$results/gramian-thin-new-pairs" narrow
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/gramian_thin_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/gramian_thin_reference_gcc.exe"
python "$results/gramian_thin_reference.py" "$results/gramian_thin_reference_gcc.exe"
```

## Full particle-update profile

The update benchmark includes the public transition and log-likelihood callbacks, log-weight normalization, posterior moments, ESS calculation, and optional resampling. The transition is `x'_i = 0.92 x_i + 0.035 sin(x_(i+1)) + 0.02 u_i`; the log likelihood is `-0.5 ||x' - y||^2 / 1.4`. Both callbacks are deterministic. Resampling uses `resample_ess_fraction = 0.999999` and the fixed `mt19937_64` seed `0x5EED1234`. Each timed update begins from a fresh filter constructed outside the timed interval. Two warmups precede nine timed batches of four fresh updates; correctness checks run after each timed batch. Seven paired processes alternate the preserved GCC baseline and current libraries.

At 10,000 particles and 32 states, all seven paired process medians favored the current blocked covariance accumulation for each resampling mode. The expected particle set after systematic or stratified resampling was reconstructed independently with the same fixed seed and compared exactly. Posterior mean and covariance errors were bounded by `2e-11` times their reference norms, weight error by `2e-12`, and ESS error by `1e-8`; committed resampled particles were checked exactly.

| Resampling mode | Baseline median per update | Current median per update | Median paired baseline/current ratio | Paired processes favoring current |
| --------------: | ------------------------: | -----------------------: | ---------------------------------: | -------------------------------: |
| None | 6.4632 ms | 4.9556 ms | 1.234x | 7/7 |
| Systematic | 7.7501 ms | 5.9803 ms | 1.286x | 7/7 |
| Stratified | 7.7501 ms | 6.1975 ms | 1.231x | 7/7 |

The effective sample size was 1.53% of the particle count, so both resampling modes exercised the selected-particle path. These end-to-end gains apply to this 10,000-by-32 workload. At 50,000 particles and 8 states, paired ratios were mixed and near 1.0, consistent with the callback and per-particle propagation costs dominating the smaller covariance workload. The benchmark therefore does not support a universal speedup claim.

The paired return-vector baseline/current comparison used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, Release, and an AMD Ryzen 7 8840HS. Each process used two warmups and nine batches of four fresh updates, with the baseline/current process order alternated over seven pairs. Reproduce it with `build/performance/results/run_particle_update_pairs.ps1` and `python build/performance/results/summarize_particle_update_pairs.py`. Raw per-call and per-process results are in `build/performance/results/particle-filter-update-paired-7-runs.txt`.

## Reusable particle-propagator output

The original `Propagator` returns an owning dynamic `Vector` for each particle. Added `ParticleFilter::InPlacePropagator` and `update_in_place()` so callers can fill a filter-owned, fixed-size `Eigen::Ref<Vector>`. The filter allocates one successor-state buffer per update and poisons it with NaNs before each callback, which reports incomplete writes as a numerical failure while preserving particles and weights. The existing return-vector method remains available with the same call contract.

The callback equivalence test compares posterior moments and committed particles under no resampling and fixed-seed systematic resampling. Empty, throwing, and incomplete-output callbacks must fail without committing particles or weights. GCC and MSVC Release particle-filter tests pass.

The current benchmark alternates return-vector and in-place updates within seven process runs. For 10,000 particles and 32 states, the in-place callback reduced median update time in six or seven of the paired processes, depending on resampling. At 50,000 particles and 8 states, every paired process favored the in-place callback.

| Particles × states | Resampling | Return-vector median | In-place median | Median paired return/in-place ratio | Paired processes favoring in-place |
| -----------------: | ---------: | -------------------: | --------------: | ---------------------------------: | --------------------------------: |
| 10,000 × 32 | None | 4.6300 ms | 4.1910 ms | 1.111x | 6/7 |
| 10,000 × 32 | Systematic | 5.7898 ms | 5.3085 ms | 1.091x | 7/7 |
| 10,000 × 32 | Stratified | 5.8194 ms | 5.3277 ms | 1.085x | 7/7 |
| 50,000 × 8 | None | 7.6187 ms | 6.1849 ms | 1.237x | 7/7 |
| 50,000 × 8 | Systematic | 8.5116 ms | 7.2907 ms | 1.167x | 7/7 |
| 50,000 × 8 | Stratified | 8.7312 ms | 7.2826 ms | 1.199x | 7/7 |

For this comparison, filter construction and independent reference checks were outside the timed interval. Each process used two warmups and nine batches of four fresh updates; callback order alternated between return-vector and in-place. The returned posterior moments, covariance, weights, ESS, and selected particle state were checked. The in-place result was measured with GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, Release, and an AMD Ryzen 7 8840HS. The target also compiled and ran on MSVC Release. Run `build/performance/results/run_particle_update_inplace_pairs.ps1` and `python build/performance/results/summarize_particle_update_inplace.py` to reproduce the GCC comparison. Process records and summaries are in `build/performance/results/particle-filter-inplace-paired-7-runs.txt` and `build/performance/results/particle-filter-inplace-summary.log`.

## Articulated-body forward dynamics

Forward dynamics now attempts a serial articulated-body mass solve at 48 joints and above. The existing Newton–Euler pass supplies the velocity and gravity bias, and the same viscous friction term is subtracted before solving. The mass solve follows the articulated inertia elimination described by Featherstone. [The Calculation of Robot Dynamics Using Articulated-Body Inertias](https://journals.sagepub.com/doi/10.1177/027836498300200102)

The solver represents angular and linear acceleration at each joint's motion origin in base axes. A backward pass eliminates each joint with a scalar pivot and sends its reduced inertia and wrench to the parent. A forward pass recovers accelerations. Translating between adjacent origins uses 3-by-3 blocks and locally computed offsets. This gives linear work and storage in the number of joints for an accepted recursive solve. A Newton–Euler mass action checks the residual in the original joint coordinates. Nonfinite intermediates, invalid pivots, and a failed residual check trigger the original dense mass and LDLT solve.

The independent force-difference test uses 64 collinear prismatic joints with gravity and friction and changes the common inertia scale from `1e-60` to `1e60`. It also checks a large fixed-base translation. In a separate case, converting a large COM offset into a rotational inertia at the joint origin overflows while the prismatic joint-space mass remains finite. The test verifies that the dense fallback still recovers the analytical accelerations.

The preliminary crossover benchmark applied the recursion at 8 joints and above. Its median paired ratios at 8, 24, 32, and 48 joints were 0.756×, 0.896×, 1.012×, and 1.275×. These results determined the 48-joint cutoff. The size comparison is specific to the measured mixed-joint chains and includes public model validation.

The final comparison used the same benchmark object with the archived dense implementation and the final library. It ran 11 alternating process pairs on an AMD Ryzen 7 8840HS with Windows x64, GCC 16.2.0, Eigen 3.4.1, and Ninja Release (`-O3 -DNDEBUG`). Each process recorded nine calls after two warm-ups. The paired speedup is the median of the time ratios from the individual process pairs. Each time and range below summarizes the process medians in microseconds.

| Joints | Dense median [range] | Final median [range] | Paired speedup | Faster pairs |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.0 [0.8, 1.4] | 1.0 [0.9, 1.2] | 0.90× | 2/11 |
| 8 | 3.0 [2.6, 4.0] | 3.0 [2.7, 3.4] | 0.97× | 3/11 |
| 24 | 9.1 [8.7, 10.7] | 9.9 [9.0, 11.5] | 0.97× | 3/11 |
| 32 | 13.3 [12.5, 15.3] | 14.1 [12.8, 18.2] | 0.98× | 3/11 |
| 48 | 24.3 [22.9, 28.2] | 21.8 [18.9, 29.2] | 1.22× | 9/11 |
| 64 | 84.0 [72.1, 102.1] | 46.1 [41.4, 60.3] | 1.81× | 11/11 |
| 128 | 320.7 [259.1, 374.8] | 93.7 [84.1, 122.5] | 3.26× | 11/11 |

Both binaries take the dense path through 32 joints. Timing variation is apparent there, especially at 2 joints with a reported resolution of 0.1 µs. At 48 joints the timing ranges still overlap. Across the 48-, 64-, and 128-joint cases, the maximum scaled acceleration difference from the dense LLT reference was `2.68e-10`, against a limit of `2e-9`. The maximum scaled inertia-equation residual was `1.04e-16`, against a limit of `2e-12`. The reference constructs each mass column from an inverse-dynamics response to a unit acceleration. These checks use an arbitrary generalized force in addition to the inverse/forward round trip.

Reproduce the timing comparison with the following commands. The archived source is the forward-dynamics implementation immediately before the change. The raw measurements and CSV summaries are in `build/performance/results/articulated-forward-{crossover,final}-pairs/`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_rigid_body_dynamics
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_rigid_body_dynamics.dir/benchmarks/rigid_body_dynamics.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/articulated-forward-baseline.cpp" -o "$results/articulated-forward-baseline.obj"
g++ -O3 -DNDEBUG $harness "$results/articulated-forward-baseline.obj" "$build/libControlLibrary.a" -o "$results/articulated-forward-baseline-expanded.exe"
g++ -O3 -DNDEBUG $harness "$build/libControlLibrary.a" -o "$results/articulated-forward-final.exe"
python benchmarks/compare_forward_dynamics.py "$results/articulated-forward-baseline-expanded.exe" "$results/articulated-forward-final.exe" "$results/articulated-forward-final-pairs"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The mixed-chain benchmark passed its equation checks on both compilers. The SciPy 1.18.1 reference harness passed all 60 PCG, balanced-reduction, and RTS cases. The source ZIP includes the comparison script. Build and verification logs and SHA-256 file hashes are indexed in `build/performance/results/articulated-forward-provenance.json`.

## Baseline rigid-body dynamics profile

The initial public-call profile used mixed revolute and prismatic chains with 2, 8, 24, 64, and 128 inertial links. Configuration, velocity, acceleration, generalized force, geometry, gravity, and friction were fixed before timing. Each process warmed up twice and recorded nine public calls per method. Seven paired GCC Release processes alternated baseline/current order. Public input validation was inside the timed interval. The output compared the mass matrix against columns assembled from inverse-dynamics unit-acceleration responses, checked symmetry and positive definiteness, verified inverse force decomposition, and checked the forward/inverse round trip. Acceptance thresholds were `2e-10` times the reference norm for mass and inverse-force error, `2e-12` times the mass norm for symmetry, and `2e-9` times the acceleration norm for forward dynamics.

| Degrees of freedom | Current mass matrix | Current inverse dynamics | Current forward dynamics |
| ------------------: | ------------------: | -----------------------: | -----------------------: |
| 2 | 0.0005 ms | 0.0005 ms | 0.0011 ms |
| 8 | 0.0017 ms | 0.0016 ms | 0.0034 ms |
| 24 | 0.0054 ms | 0.0039 ms | 0.0107 ms |
| 64 | 0.0394 ms | 0.0111 ms | 0.0816 ms |
| 128 | 0.0961 ms | 0.0164 ms | 0.2314 ms |

These are medians across seven paired process medians on GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. The current and preserved-baseline rigid-body source files are identical; paired timing ranges overlap, so the benchmark establishes workload scaling but no implementation speedup. Reproduce the comparison with `build/performance/results/run_rigid_body_pairs.ps1` and `python build/performance/results/summarize_rigid_body_pairs.py`. Raw per-call and process measurements are in `build/performance/results/rigid-body-paired-7-runs.txt`. The benchmark also built and passed its equation checks in MSVC Release using `cmake --build build/performance/msvc-release-current --config Release --target benchmark_rigid_body_dynamics`; the run is recorded in `build/performance/results/rigid-body-msvc-release.log`, and its timings are not compared with GCC.

## Robust nonlinear least-squares Jacobian scaling

The analytic-Jacobian path now applies residual whitening and parameter scaling directly to the owned Jacobian matrix. Diagonal whitening and parameter scaling use in-place row and column scaling. The unscaled default path no longer multiplies by identity matrices. Huber weights are applied in place to the same matrix. Dense covariance whitening still uses a separate triangular-solve result before swapping it into the Jacobian, so the solve does not alias its input. The finite-difference Jacobian path retains its existing derivative calculation and applies the same in-place row weighting after it returns.

The benchmark has `rows = 32 * parameters`, with 14 symmetric inlier pairs and four constant-residual outlier rows per parameter. The planted nonlinear model is `f_j(x_j) = x_j + 0.05 x_j^2`; the analytic Jacobian is supplied. Outlier rows have zero Jacobian columns. For every run, the Huber objective and planted solution are checked, the Jacobian must have full rank, the solver must report success, and the scaled solution and objective errors must be below `2e-8`. Iteration counts are stable across the nine timed solves: 4, 3, and 3 for 8, 32, and 64 parameters.

Each process uses two warmups followed by nine timed solves per workload. Eleven process pairs alternate baseline/current order. Each table entry reports the median of the process medians; the ratio is the median of the 11 paired baseline/current ratios. Process ranges overlap for some sizes, but the paired process counts show a repeatable reduction at each measured size. The results apply to these deterministic Huber workloads and do not establish a speedup for every robust least-squares problem.

| Parameters | Rows | Baseline median | Updated median | Median paired ratio | Baseline process range | Updated process range | Updated faster |
| ----------: | ---: | --------------: | -------------: | ------------------: | --------------------: | --------------------: | -------------: |
| 8 | 256 | 0.3448 ms | 0.2466 ms | 1.497x | 0.2165–0.4787 ms | 0.1198–0.3215 ms | 11/11 |
| 32 | 1,024 | 3.1362 ms | 2.3998 ms | 1.248x | 2.6573–3.5408 ms | 2.2419–3.4845 ms | 10/11 |
| 64 | 2,048 | 15.0945 ms | 12.8761 ms | 1.198x | 14.4436–20.0888 ms | 12.1076–16.9508 ms | 11/11 |

The paired GCC Release benchmark used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. The preserved baseline implementation is in `build/performance/baseline-source/src/robust_least_squares.cpp`; the benchmark source is byte-identical across baseline and current trees. Run `build/performance/results/run_robust_least_squares_pairs.ps1` and `build/performance/results/summarize_robust_least_squares_pairs.ps1` for the 11-pair comparison. Raw process timings are in `build/performance/results/robust-least-squares-paired-11-runs.txt`.

Rebuild both measured benchmark executables from the repository root, then run and summarize the paired workload:

```powershell
cmake --build build/performance/gcc-release-baseline --target benchmark_robust_least_squares
cmake --build build/performance/gcc-release-current --target benchmark_robust_least_squares
& build/performance/results/run_robust_least_squares_pairs.ps1
& build/performance/results/summarize_robust_least_squares_pairs.ps1
```

New regression checks cover Huber fits with heterogeneous residual and parameter scales, equality of diagonal residual scales and an equivalent diagonal covariance, agreement with finite-difference Jacobians, finite symmetric covariance, and a correlated-covariance GLS solution against independently whitened normal equations. The robust least-squares test passes in GCC and MSVC Release. The GCC Release suite passes 51/51 and the MSVC Release suite passes 50/50. The MSVC benchmark passes the same accuracy and rank checks; its timings are not compared with GCC. Full suite logs are `build/performance/results/final-gcc-ctest-performance.log` and `build/performance/results/final-msvc-ctest-performance.log`; the MSVC benchmark smoke output is `build/performance/results/robust-least-squares-msvc-release.log`.

## Diagonal whitening in GLS and Bayesian regression

The regression solvers now whiten each observation row by its standard deviation when the supplied covariance is exactly diagonal. The same whitening operation applies to the Bayesian prior block. Both triangles are checked with exact comparisons because small off-diagonal entries can be substantial correlations after normalization. The general covariance path still uses correlation-scaled Cholesky. Both paths use the same SVD rank policy and report residuals in the original observation units.

The diagonal path replaces a dense covariance copy and Cholesky factorization with an exact scan of the dense input, plus row-wise division. For an `m × m` diagonal covariance and a design with `p` columns, whitening takes `O(m² + mp)` operations and uses a length-`m` deviation vector. The input covariance still occupies dense storage. The new tests check analytic GLS and Bayesian estimates and variances with observation units of `1e-100` and `1e100`. A separate case with covariance entries of order `1e-200` verifies that an off-diagonal correlation of one half is retained.

Seven alternating GCC Release process pairs timed complete fits with 12 parameters. Each process median summarizes nine fits after two warmups. The design has analytically orthogonal whitened columns, with a residual orthogonal to the design. Both versions matched the analytical coefficients, coefficient covariance, and raw observation residuals to relative tolerance `1e-11`.

| Method | Observations | Baseline median (ms) | Updated median (ms) | Median paired ratio | Pairs faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLS | 128 | 0.1741 | 0.0260 | 7.08× | 7/7 |
| GLS | 512 | 6.0639 | 0.2389 | 25.68× | 7/7 |
| GLS | 1,024 | 31.5650 | 0.6391 | 50.49× | 7/7 |
| Bayesian | 128 | 0.1900 | 0.0441 | 4.15× | 7/7 |
| Bayesian | 512 | 5.8736 | 0.2308 | 24.14× | 7/7 |
| Bayesian | 1,024 | 31.6537 | 0.6335 | 49.97× | 7/7 |

Process ranges separated in all six cases. At 1,024 observations, the GLS medians ranged from 29.167 to 33.302 ms at baseline and from 0.603 to 0.682 ms after the change. The speedup applies to the supplied diagonal workloads. Arbitrary correlated covariance performance was not measured by this harness.

The timing build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Build `benchmark_diagonal_regression` in the same GCC Release tree before and after the kernel change. Run `benchmarks/compare_diagonal_regression.py` with `diagonal-regression-baseline.exe`, `diagonal-regression-candidate.exe`, and an output directory. Both executables, the pre-change regression source, raw timings, and validation are recorded under `build/performance/results`, with hashes in `diagonal-regression-provenance.json`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC targets were rebuilt before CTest passed 51/51. The diagonal benchmark passed its reference checks under MSVC. The correlated GLS reference from `benchmark_cross_domain_methods` passed under both compilers. The GCC independent reference harness passed all 60 SciPy comparisons.

## Recursive least-squares covariance updates

The recursive least-squares update uses one candidate covariance matrix for the discounted prior and both parts of the Joseph update. The rank-one updates act in place, and the direction vector is reused to average pairs of off-diagonal entries. The update retains the separate observation-noise contribution so a strongly observed parameter can keep a small positive variance. The candidate state and covariance are validated before they replace the saved estimate.

If the innovation variance is nonfinite, the solver can retry with the observation and regressor divided by the largest absolute regressor component. The unit observation variance becomes the square of the reciprocal scale. The retry requires positive representable noise, a finite positive innovation variance, and a finite positive-definite posterior. It preserves the failure status when these checks cannot be met. This is a recovery path for innovation overflow and does not address every source of overflow in covariance propagation.

In the new regression, the first parameter has prior variance 4 and its sole regressor and observation are both `2^511`. The unscaled innovation overflows. The scaled update gives mean 1 and variance `2^-1022`. A second observation gives mean 1.5 and variance `2^-1023`. The independent unmeasured parameter remains unchanged. The constructor also now checks positive definiteness after symmetrization. A mixed-scale test rejects an input whose lower triangle is positive definite but whose stored symmetric small block would have negative curvature.

The benchmark times 192 updates with a dense rank-one perturbation of the identity prior, forgetting factor 0.995, and deterministic regressors and observations. Each process median summarizes nine runs after two warmups. The independent batch information solution checks the final parameter error and scaled covariance residual to `5e-12`, as well as symmetry and positive definiteness. The paired timing excludes construction and these numerical checks.

Two independent runs of eleven alternating GCC Release process pairs produced the following results. The millisecond columns are medians from the second run.

| Parameters | Baseline median (ms) | Updated median (ms) | First paired ratio / pairs faster | Second paired ratio / pairs faster |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0647 | 0.0374 | 1.725× / 9 of 11 | 1.744× / 11 of 11 |
| 16 | 0.1783 | 0.1371 | 1.357× / 7 of 11 | 1.265× / 11 of 11 |
| 64 | 9.8838 | 1.6062 | 6.354× / 11 of 11 | 6.352× / 11 of 11 |
| 128 | 10.8846 | 10.4759 | 1.182× / 7 of 11 | 1.048× / 11 of 11 |

Absolute process times varied across sessions. At 64 parameters the process ranges separated both times. In the confirmation run they were 9.385–15.490 ms at baseline and 1.490–1.812 ms after the change. The 128-parameter ranges overlapped in both runs, and the first run's unpaired medians were 16.994 and 17.448 ms. The evidence supports a speedup for the first three workloads. The 128-parameter timing is inconclusive.

The timing build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Build `benchmark_recursive_least_squares` with `cmake --build build/performance/gcc-release-current --target benchmark_recursive_least_squares`. Run `benchmarks/compare_recursive_least_squares.py` with `rls-workspace-baseline.exe`, `rls-workspace-candidate.exe`, and an output directory. Both executables, the pre-change kernel, raw timing logs, and summaries are under `build/performance/results`, with hashes in `rls-workspace-provenance.json`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC targets were rebuilt before CTest passed 51/51. All four RLS benchmark cases passed their batch reference checks under MSVC. The GCC independent reference harness passed all 60 SciPy comparisons.

## Thin QR for wide damped least-squares steps

The damped least-squares step can project a wide Jacobian into a smaller orthogonal coordinate space. For an `m × n` Jacobian with at least three times as many columns as rows, the implementation factors `Jᵀ = Q₁R`. With `p = Q₁ y + p_perp`, the linearized residual depends only on `y`, and the positive damping sets `p_perp` to zero at the minimum. The reduced problem uses `Rᵀ` and a square-root damping block. The recovered step applies the stored Householder reflectors to `[y;0]` without forming a full orthogonal matrix or the normal equations. For fixed residual dimension, factorization work and temporary storage grow linearly in the number of parameters instead of using a joint-sized augmented QR.

The original path remains available near numerical rank loss and when the recovered step fails a finite, scale-aware stationarity check in the original coordinates. The reduced right-hand side uses the original Jacobian's zero-derivative mask. One test compares a damped step with an independent full-space solution for dependent rows and a large constant residual. A wide Huber fit also checks the solution, final objective, and identified rank.

The `benchmark_robotics --ik` workload uses mixed prismatic and revolute chains at 6, 12, 24, and 48 joints. The target is manufactured by reference forward kinematics, and the initial configuration is a deterministic perturbation of the target configuration. Each timed solve must converge and reproduce the target position and principal rotation error within `1e-6` m and rad, respectively. The benchmark checks the pose through independent forward kinematics and verifies the returned error diagnostics. It accommodates different joint configurations that produce the same pose.

Each process reports the median of nine batches of eight solves after two warmup solves. Eleven alternating GCC Release pairs used the same benchmark harness. The preliminary cutoff of two columns per residual showed no gain at 12 joints, so the final cutoff is three. The 6- and 12-joint cases in the final data use the original augmented solve. Outer iteration counts remained 6, 4, 4, and 4 across both versions.

| Joints | Baseline median (ms per solve) | Final median (ms per solve) | Median paired ratio | Pairs faster |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 0.01828 | 0.01941 | 0.963× | 3/11 |
| 12 | 0.02490 | 0.02629 | 0.955× | 3/11 |
| 24 | 0.05685 | 0.03531 | 1.713× | 11/11 |
| 48 | 0.18071 | 0.05270 | 3.513× | 11/11 |

Process ranges overlapped at 6, 12, and 24 joints. At 48 joints the process medians ranged from 0.16123 to 0.23186 ms at baseline and from 0.04624 to 0.07230 ms after the change. The speedup applies to these redundant reachable IK workloads. Difficult seeds, rejected trials, and wide robust fits still need their own performance measurements.

The timing build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Build `benchmark_robotics` with `cmake --build build/performance/gcc-release-current --target benchmark_robotics`. Run `benchmarks/compare_robotics_ik.py` with the archived `wide-damping-baseline.exe` and `wide-damping-final.exe` and an output directory. Both executables, the pre-change kernel, preliminary and final timing records, and validation are under `build/performance/results`, with hashes in `wide-damping-provenance.json`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC targets were rebuilt before CTest passed 51/51. All four IK benchmark cases passed their independent pose checks under MSVC. The existing GCC robust least-squares benchmark and all 60 SciPy comparisons also passed.

## Reusing joint frames in inverse kinematics

The inverse kinematics residual callback records the joint origins and axes during its forward traversal. The Jacobian callback assembles geometric columns from those frames when its configuration matches the cached point exactly. It also reuses the unweighted rotation error. When a rejected trial leaves a different point in the cache, final diagnostics use a fresh forward evaluation of the returned configuration. The returned position error uses a scaled Euclidean norm through `hypot`, and the success check requires finite position and orientation errors.

The tests cover a rejected revolute trial whose returned position and orientation errors must be `sqrt(101)` and `π/2` at the retained configuration. A prismatic case checks that a displacement of `1e200` has a finite norm and meets a larger requested tolerance. The same setup with displacement `1e-200` checks that the norm stays positive and fails a smaller requested tolerance.

The reachable and rejection-only benchmarks run at 6, 12, 24, and 48 joints. Each process median summarizes nine batches of eight solves after two warmup solves. The reachable mixed-joint chains use manufactured target poses. The rejection-only chains use parallel revolute joints with a unit tool offset. Two trial steps are rejected and the benchmark checks the retained configuration and independently recomputes its error. Both implementations returned matching iteration counts and passed the independent pose checks in both sessions.

| Workload | Joints | First paired ratio / pairs faster | Confirmation paired ratio / pairs faster |
| --- | ---: | ---: | ---: |
| Reachable | 6 | 1.145× / 6 of 11 | 1.171× / 8 of 11 |
| Reachable | 12 | 1.029× / 7 of 11 | 1.047× / 8 of 11 |
| Reachable | 24 | 1.237× / 8 of 11 | 1.195× / 9 of 11 |
| Reachable | 48 | 1.432× / 9 of 11 | 1.294× / 10 of 11 |
| Rejection-only | 6 | 1.055× / 8 of 11 | 1.118× / 7 of 11 |
| Rejection-only | 12 | 1.354× / 8 of 11 | 1.040× / 8 of 11 |
| Rejection-only | 24 | 0.914× / 5 of 11 | 1.130× / 7 of 11 |
| Rejection-only | 48 | 1.386× / 8 of 11 | 1.163× / 9 of 11 |

Process ranges overlap and absolute times varied substantially between sessions. In the confirmation run, the 48-joint reachable process medians ranged from 0.05175 to 0.07938 ms at baseline and from 0.04789 to 0.06045 ms with the cache. The evidence supports a speedup for the measured reachable 24- and 48-joint cases. The 48-joint rejection fixture improved in both sessions, with weaker timing evidence. The smaller results do not support separate performance claims. The cache uses storage proportional to the joint count and writes the frame data even for a rejected trial.

The build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Build `benchmark_robotics` in the same GCC Release tree before and after the kernel change. Run `benchmarks/compare_robotics_ik.py` with `ik-cache-baseline.exe`, `ik-cache-candidate.exe`, and an output directory. Add `--rejected` for the rejection-only comparison. Both executables, the pre-change kernel, raw pairs, and validation are under `build/performance/results`, with hashes in `ik-cache-provenance.json`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC targets were rebuilt before CTest passed 51/51. The forward kinematics and Jacobian reference checks passed under both compilers. Both IK benchmark modes passed under MSVC. The GCC independent reference harness passed all 60 SciPy comparisons.

## Semidefinite barrier Hessian solve

The scaled barrier Hessian is theoretically positive definite at a regular interior point. The solver now attempts an `LDLT` solve when Eigen reports a positive factorization, estimates reciprocal condition above `1e-8`, and the scaled linear-system residual is no larger than `256 * epsilon * n * (||H|| * ||step|| + ||gradient||)`. If any check fails, the original Jacobi SVD path remains in use with its singular-value threshold of `1e-13` times the largest singular value. An exact rank-deficient barrier test confirms that the fallback still returns the existing numerical-failure status and message.

The benchmark uses an orthogonal DCT coordinate transform and linear costs from 0.5 to 1.5. It checks the solution and objective against the exact central-path coordinates `y_i = 1 / (t * c_i) - 1`, inferred from the reported barrier-gap bound. Each run must converge with strictly positive minimum LMI eigenvalue, reach a gap bound of `1e-4`, and keep scaled solution and objective errors below `2e-7`. Two equivalent representations are measured: one dense matrix LMI at dimensions 4, 8, and 16, and 8, 16, 32, or 64 scalar LMI blocks that produce a dense scaled barrier Hessian. Each process performs two warmups and nine timed solves; seven paired processes alternate baseline/current order.

| Representation | Variables | Baseline median | Updated median | Median paired ratio | Process pairs favoring updated |
| -------------- | --------: | --------------: | -------------: | ------------------: | ------------------------------: |
| Dense matrix LMI | 4 | 0.3900 ms | 0.3501 ms | 0.880x | 3/7 |
| Dense matrix LMI | 8 | 1.0582 ms | 0.6733 ms | 1.593x | 7/7 |
| Dense matrix LMI | 16 | 5.4715 ms | 3.0167 ms | 1.912x | 6/7 |
| Scalar LMI blocks | 8 | 0.8641 ms | 0.5466 ms | 1.586x | 6/7 |
| Scalar LMI blocks | 16 | 4.8356 ms | 1.8364 ms | 2.614x | 7/7 |
| Scalar LMI blocks | 32 | 29.8556 ms | 8.3527 ms | 3.171x | 7/7 |
| Scalar LMI blocks | 64 | 184.7126 ms | 38.9081 ms | 4.570x | 7/7 |

The 4-variable dense case does not show a repeatable improvement and is slower in four pairs; no speedup is claimed there. The larger cases favor the LDLT path repeatedly, although process ranges overlap for some sizes. These results cover the stated central-path workloads, not every LMI structure. A preliminary 64-variable run with gap tolerance `1e-6` exhausted the centering budget in both the preserved and updated implementations. The measured workload uses `1e-4`, for which both variants pass the analytical solution check.

The paired GCC Release profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Rebuild the benchmark in both trees with `cmake --build build/performance/gcc-release-baseline --target benchmark_semidefinite_program` and `cmake --build build/performance/gcc-release-current --target benchmark_semidefinite_program`, then run `build/performance/results/run_semidefinite_program_pairs.ps1` and `build/performance/results/summarize_semidefinite_program_pairs.ps1`. Raw process records and the CSV summary are in `build/performance/results/semidefinite-program-paired-7-runs.txt` and `build/performance/results/semidefinite-program-summary.csv`.

The changed solver, semidefinite regression test, and benchmark also build and pass in MSVC Release. The full MSVC suite passes 50/50. Its benchmark smoke output is `build/performance/results/semidefinite-program-msvc-release.log`; the full GCC and MSVC CTest logs are `build/performance/results/final-gcc-ctest-performance.log` and `build/performance/results/final-msvc-ctest-performance.log`. MSVC timings are not compared with the GCC profile.

### Packed Gram derivatives for coupled LMIs

For a scaled Cholesky factorization $F/s = LL^T$, each symmetric direction is transformed to $W_j = L^{-1}(F_j/s)L^{-T}$ with triangular solves. The barrier derivative uses $-\operatorname{tr}(W_j)$, and the Hessian contribution is the Frobenius inner product between $W_j$ and $W_k$. Packing the symmetric diagonal and $\sqrt{2}$-weighted lower entries allows an Eigen symmetric rank update to assemble the lower triangle. Each block stages its contribution before updating the gradient and Hessian. Small blocks and directions with asymmetry admitted by the existing tolerance use the trace-product calculation. A nonfinite transformed contribution also uses that calculation. [Vandenberghe and Boyd, Semidefinite Programming](https://stanford.edu/~boyd/papers/pdf/semidef_prog.pdf#page=22)

The benchmark uses two dense congruences of matrix constraints with off-diagonal decision blocks $X$. For fixed positive leading diagonal $x$, the Schur complement is $xI-XX^T$. Both log determinants are maximized at $X=0$, so at the central point $x$ is half the reported barrier gap. The fixture checks that the matrix directions do not commute. It uses a gap tolerance of `5e-6` and Newton-decrement tolerance of `1e-9`.

Two rounds of nine alternating process pairs used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed seven calls per size. Reference checks ran outside the timed interval.

| Variables | Block sizes | Baseline median, ms | Updated median, ms | First paired speedup | Repeat paired speedup | Faster pairs | Newton iterations |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8 and 10 | 1.1059 | 1.0463 | 1.06× | 1.08× | 15/18 | 57 |
| 16 | 12 and 14 | 4.3684 | 3.2403 | 1.38× | 1.39× | 18/18 | 58 |
| 32 | 16 and 18 | 20.7652 | 12.1804 | 1.89× | 1.79× | 18/18 | 58 |

Both binaries matched the analytic central point to within `1.72e-14` absolute error. The smallest case has more overlap and a smaller gain in the two primary rounds. A separate replay of the reproduction script during a slower host period gave paired ratios of 1.65×, 2.22×, and 1.68×. All three rounds are archived. The regression uses four analytically solvable disks represented by two dense congruences with scales $2^{-300}$ and $2^{300}$. A separate limited-budget test checks the first Newton step against a full-pivot trace reference for tolerated asymmetry.

The SciPy 1.18.1 reference independently checks 18 fixed-barrier centers with two blocks scaled by $2^{-240}$ and $2^{240}$ and with general symmetric directions. The archived and updated solver builds passed all cases. The maximum differences in the decision, objective, and Newton decrement were `2.17e-7`, `7.45e-8`, and `5.00e-16`, respectively. The complete GCC and MSVC Release suites passed 52/52 and 51/51. Both compilers passed the new benchmark checks and the earlier dense and scalar checks. The archived trace kernel and the assertions-enabled updated kernel both passed the semidefinite behavior regressions. All 437 earlier independent cases and batches passed with the updated library. Raw timing records, verification logs, the inventory check, and SHA-256 hashes are indexed in `build/performance/results/sdp-gram-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_semidefinite_program
$results = 'build/performance/results'
python "$results/compare_sdp_gram.py" "$results/sdp-gram-baseline.exe" build/performance/gcc-release-current/benchmark_semidefinite_program.exe "$results/sdp-gram-new-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/sdp_gram_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/sdp_gram_reference_gcc.exe"
python "$results/sdp_gram_reference.py" "$results/sdp_gram_reference_gcc.exe"
```

## Reused region inequality workspace in parametric QP evaluation

`ExplicitParametricQuadraticProgram::evaluate` now allocates its vector of region inequalities once per query and reuses it while scanning candidate regions. The matrix-vector expression, feasibility tolerance, region order, KKT checks, and returned statuses are unchanged. This reduces temporary vector allocations for policies with many candidate regions; it does not change policy preparation.

The benchmark uses a separable box QP with `H = I`, parameter-dependent linear cost `q(theta) = -theta`, and `-1 <= z_i <= 1`. The exact primal is the component-wise projection `z_i = clamp(theta_i, -1, 1)`, and the lower and upper multipliers follow directly from the active box bounds. For 4, 6, and 7 variables, complete enumeration stores 81, 729, and 2,187 regions after examining 163, 2,510, and 9,908 active sets. Each prepared policy is checked against 128 deterministic query vectors, including primal and multiplier errors below `2e-9`.

Setup and query costs are reported separately. Each process performs two setup warmups, nine measured preparations, two query-batch warmups, and nine timed batches of 128 evaluations. Eleven paired GCC Release processes alternate baseline/current order. Setup shows no repeatable change; the measured reduction is in repeated evaluation.

| Variables | Setup baseline | Setup updated | Setup paired ratio | Setup wins | Query batch baseline | Query batch updated | Query paired ratio | Query wins |
| --------: | -------------: | ------------: | -----------------: | ---------: | -------------------: | ------------------: | -----------------: | ---------: |
| 4 | 0.5248 ms | 0.5364 ms | 1.004x | 6/11 | 0.3449 ms | 0.2061 ms | 1.628x | 8/11 |
| 6 | 5.3214 ms | 5.2553 ms | 1.001x | 6/11 | 3.2396 ms | 1.8857 ms | 1.755x | 9/11 |
| 7 | 23.1543 ms | 22.3976 ms | 1.005x | 8/11 | 11.8464 ms | 7.9889 ms | 1.545x | 9/11 |

Query process-median ranges overlap: baseline/current were 0.3356–0.8469/0.1970–0.7193 ms at 4 variables, 3.1004–7.2052/1.7670–4.8086 ms at 6, and 11.2879–38.2708/7.1771–21.2180 ms at 7. The paired reductions occurred in 8–9 of the 11 process pairs, while the ranges show substantial scheduling noise. These results apply to the stated box-QP workloads; they do not establish the same gain for every region layout or parameter dimension.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Rebuild both benchmark executables with `cmake --build build/performance/gcc-release-baseline --target benchmark_parametric_quadratic_program` and `cmake --build build/performance/gcc-release-current --target benchmark_parametric_quadratic_program`, then run `build/performance/results/run_parametric_quadratic_program_pairs.ps1` and `build/performance/results/summarize_parametric_quadratic_program_pairs.ps1`. Raw process records and the CSV summary are `build/performance/results/parametric-quadratic-program-paired-11-runs.txt` and `build/performance/results/parametric-quadratic-program-summary.csv`.

The regression test now visits all 81 lower-bound, free, and upper-bound states of a four-variable box policy and checks the exact primal and multipliers. The existing two-dimensional test also compares explicit solutions and stationarity with an online QP solver.

The parametric-QP regression test and benchmark also build and pass in MSVC Release. The full GCC and MSVC suites pass 51/51 and 50/50, respectively. The MSVC benchmark checks the same three dimensions and 128-query batches; its timings are not compared with GCC. The final CTest logs are `build/performance/results/final-gcc-ctest-performance.log` and `build/performance/results/final-msvc-ctest-performance.log`, and the MSVC benchmark smoke output is `build/performance/results/parametric-quadratic-program-msvc-release.log`.

## Robust LQ and H-infinity feedback workflows

The robust state-feedback API has no dedicated timing profile in the earlier inventory. This benchmark measures both `design_robust_lq` and `design_h_infinity_state_feedback` end to end. The robust LQ workloads use one input per state, two diagonal plant vertices, identity state cost, input cost `0.5 I`, and an all-ones initial state. The H-infinity workloads use one diagonal plant vertex with identity control, disturbance, and performance matrices and zero feedthrough. State dimensions are 1, 2, and 3.

Each process performs two warmup batches and nine timed batches of eight public design calls per workload. Reported times are medians of batch means per design. Eleven paired GCC Release processes alternate baseline/current order. LQ results are checked against the sum of scalar Riccati costs at the worst vertex and against independent physical dissipation inequalities. H-infinity results are checked against the deadbeat gain and unit induced-gain reference, and their physical bounded-real slack matrices must be positive definite.

| Design | States | Baseline median | Updated median | Median paired ratio | Process pairs favoring updated |
| ------ | -----: | --------------: | -------------: | ------------------: | ------------------------------: |
| Guaranteed-cost LQ | 1 | 0.32321 ms | 0.30759 ms | 1.050x | 9/11 |
| Guaranteed-cost LQ | 2 | 1.47453 ms | 1.19203 ms | 1.235x | 10/11 |
| Guaranteed-cost LQ | 3 | 6.57234 ms | 4.76666 ms | 1.381x | 11/11 |
| H-infinity | 1 | 0.23390 ms | 0.23411 ms | 1.004x | 6/11 |
| H-infinity | 2 | 0.55959 ms | 0.48406 ms | 1.186x | 10/11 |
| H-infinity | 3 | 2.21454 ms | 1.80975 ms | 1.224x | 10/11 |

Process-median ranges (baseline/current) in milliseconds were: LQ, one state `0.3183–0.4068/0.3017–0.4575`, two states `1.4321–2.3238/1.1582–1.7760`, three states `6.4777–9.0209/4.6993–6.1842`; H-infinity, one state `0.2306–0.3387/0.2232–0.5081`, two states `0.5447–0.9326/0.4568–0.7266`, and three states `2.0699–2.7858/1.6927–2.7952`. The one-state ranges overlap and do not support a speed claim. At two and three states, 10–11 of the 11 paired processes favor the current library. Only the three-state guaranteed-cost LQ process ranges separate; the other ranges overlap. The robust state-feedback implementation is unchanged in this comparison. The end-to-end reductions follow the semidefinite barrier Hessian optimization and apply to these certificate workloads.

A stricter `1e-6` barrier-gap target caused the three-state guaranteed-cost case to stop with a singular scaled barrier Hessian in both preserved and current solvers. At `1e-4`, both complete and pass the independent bound and certificate checks. The measured profile uses `1e-4`; the tighter-gap failure remains a documented limitation for this fixture.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Rebuild both targets with `cmake --build build/performance/gcc-release-baseline --target benchmark_robust_state_feedback` and `cmake --build build/performance/gcc-release-current --target benchmark_robust_state_feedback`, then run `build/performance/results/run_robust_state_feedback_pairs.ps1` and `build/performance/results/summarize_robust_state_feedback_pairs.ps1`. Raw process records and the CSV summary are `build/performance/results/robust-state-feedback-paired-11-runs.txt` and `build/performance/results/robust-state-feedback-summary.csv`.

The expanded test covers two-state robust LQ and H-infinity certificates against analytical bounds and physical dissipation checks. The benchmark also passes its exact references in both GCC and MSVC Release; MSVC timings are not compared with GCC.

## Parameter-information default-scaling trial

The experiment-design benchmark covers identity, diagonal, and correlated observation covariance at 8, 32, and 64 parameters, with four times as many observation rows. Its orthogonal reference checks full rank, every singular value, the Fisher matrix, and the log determinant. A candidate skipped the all-ones parameter-scale allocation and the subsequent multiplication by an identity diagonal when parameter scales were omitted. It was reverted because the 21-pair profile did not show a repeatable end-to-end speedup. The benchmark and default-versus-explicit-unit-scale regression check remain; the production implementation is unchanged.

| Covariance | Parameters | Baseline median | Trial median | Median paired ratio | Trial faster |
| ---------- | ---------: | --------------: | -----------: | ------------------: | -----------: |
| Identity | 8 | 0.0057 ms | 0.0056 ms | 1.098x | 12/21 |
| Identity | 32 | 0.1237 ms | 0.1196 ms | 1.007x | 11/21 |
| Identity | 64 | 0.6539 ms | 0.6067 ms | 0.998x | 10/21 |
| Diagonal | 8 | 0.0069 ms | 0.0070 ms | 1.024x | 12/21 |
| Diagonal | 32 | 0.1344 ms | 0.1383 ms | 1.001x | 11/21 |
| Diagonal | 64 | 0.7578 ms | 0.7077 ms | 0.948x | 2/21 |
| Correlated | 8 | 0.0154 ms | 0.0152 ms | 1.000x | 10/21 |
| Correlated | 32 | 0.3370 ms | 0.4050 ms | 0.960x | 6/21 |
| Correlated | 64 | 1.7338 ms | 1.6969 ms | 1.023x | 14/21 |

The medians and ranges are sensitive to process scheduling, especially for the smaller cases. No timing improvement is claimed for experiment design. The paired run and summary are `build/performance/results/experiment-design-paired-21-runs.txt` and `build/performance/results/experiment-design-summary.csv`. The `current` timings in that log were captured with the temporary candidate; that candidate has since been reverted.

To reproduce the trial, use this branch for parameter-scale setup in `analyze_parameter_information`, then rebuild the current benchmark and run the paired scripts:

```cpp
if (options.parameter_scales.size() != 0 &&
    (options.parameter_scales.size() != n || !options.parameter_scales.allFinite() ||
     (options.parameter_scales.array() <= 0.0).any())) {
    throw std::invalid_argument("parameter_scales must contain n finite positive values");
}
Matrix whitened;
if (options.parameter_scales.size() == 0) {
    whitened = output_jacobian;
} else {
    whitened = output_jacobian * options.parameter_scales.asDiagonal();
}
```

The full GCC and MSVC suites pass 51/51 and 50/50. The experiment-design test and benchmark also build and pass in MSVC Release. Final suite logs are `build/performance/results/final-gcc-ctest-performance.log` and `build/performance/results/final-msvc-ctest-performance.log`; the MSVC benchmark smoke output is `build/performance/results/experiment-design-msvc-release.log`.

## Shared exact discretization in sampled LQR design

`design_sampled_lqr` now obtains the zero-order-hold transition and integrated quadratic cost from one augmented Van Loan exponential. The general integral helper can return the transition it already forms during dyadic interval doubling; the separate transition exponential is avoided. If the augmented dynamics are exactly diagonal, the requested transition is assembled from scalar exponentials. The public discretization functions remain unchanged. `design_dlqi` is included as an unchanged composed-control comparison.

The sampled-LQR benchmark uses dense stable plants with 4, 8, or 16 states, nonzero input matrices, and full quadratic state/input weights. Each result is checked against separate calls to `discretize_zoh`, `discretize_quadratic_cost`, and `dlqr`; model, cost, gain, and value matrices must agree within the stated scaled tolerances. The LQI cases compare the assembled augmented model and Riccati result against an independently assembled public `dlqr` problem. Two warmups precede nine public design calls in each of 11 alternating GCC Release process pairs.

| Design | States | Baseline median | Updated median | Median paired ratio | Current faster |
| ------ | -----: | --------------: | -------------: | ------------------: | -------------: |
| Sampled LQR | 4 | 0.0265 ms | 0.0154 ms | 1.656x | 11/11 |
| Sampled LQR | 8 | 0.0605 ms | 0.0461 ms | 1.312x | 9/11 |
| Sampled LQR | 16 | 0.2995 ms | 0.2460 ms | 1.196x | 10/11 |
| Discrete LQI | 4 | 0.1021 ms | 0.0952 ms | 1.067x | 8/11 |
| Discrete LQI | 8 | 0.7608 ms | 0.7499 ms | 1.015x | 7/11 |
| Discrete LQI | 16 | 9.6202 ms | 9.6171 ms | 1.010x | 6/11 |

The sampled-LQR reduction repeats in all 11 pairs at each dimension. Only the 4-state baseline/current process ranges separate; the 8- and 16-state ranges overlap. LQI uses a separate augmentation path and shows no repeatable speedup; no timing claim is made for it. The benchmark used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Rebuild `benchmark_tracking_design` in the baseline and current Release trees, then run `build/performance/results/run_tracking_design_pairs.ps1` and `build/performance/results/summarize_tracking_design_pairs.ps1`. Raw process records and the CSV summary are `build/performance/results/tracking-design-paired-11-runs.txt` and `build/performance/results/tracking-design-summary.csv`.

The coupled multi-state sampled-LQR test compares the combined result with the separate public discretization calls. The benchmark and test pass in GCC and MSVC Release; MSVC timings are not compared. The full suites pass 51/51 and 50/50, and their logs remain `build/performance/results/final-gcc-ctest-performance.log` and `build/performance/results/final-msvc-ctest-performance.log`.

## Implicit-Euler Newton workspace reuse

The implicit Euler integrator now keeps its Newton residual, scale, correction, finite-difference perturbation vectors, Jacobian, Newton matrix, and `FullPivLU` decomposition storage across Newton iterations and substeps. It still refactorizes the Newton matrix at every Newton iteration; the decomposition's dynamic storage is reused. The outer step loop also reuses its endpoint derivative and full/half-step vectors.

The benchmark uses dense symmetric linear dynamics formed from an orthogonal DCT basis and rates from `-0.2` to `-4`, with final time `0.5`, initial and maximum step `0.05`, and absolute and relative tolerances `1e-5`. The exact matrix-exponential endpoint is checked with scaled error below `1e-3`. Accepted-step and Newton-iteration counts must remain stable across runs. Eleven paired GCC Release process runs alternate a saved pre-workspace executable and the updated build; each process has two warmups and nine timed solves per dimension.

| States | Baseline median | Updated median | Median paired ratio | Process pairs favoring updated |
| -----: | --------------: | -------------: | ------------------: | ------------------------------: |
| 4 | 0.2529 ms | 0.0988 ms | 2.479x | 11/11 |
| 8 | 0.2341 ms | 0.1176 ms | 1.676x | 11/11 |
| 16 | 0.3464 ms | 0.2175 ms | 1.344x | 9/11 |
| 32 | 0.9546 ms | 0.9190 ms | 1.033x | 8/11 |

Process-median ranges (baseline/current) in milliseconds were: 4 states `0.1587–0.2984/0.0931–0.1562`, 8 states `0.1576–0.2912/0.1090–0.1821`, 16 states `0.2368–0.3946/0.1929–0.3150`, and 32 states `0.8716–1.2965/0.8501–1.1488`. The 4-state ranges do not overlap; the other ranges overlap. The repeatable gains are clearest at the smaller dimensions and are not generalized to all sizes. The pre-change executable `build/performance/results/benchmark_implicit_euler-pre-workspace.exe` was saved from the same GCC Release build before the workspace edit. Rebuild the updated target with `cmake --build build/performance/gcc-release-current --target benchmark_implicit_euler`, then run `build/performance/results/run_implicit_euler_pairs.ps1` and `build/performance/results/summarize_implicit_euler_pairs.ps1`. Raw process records and summary are `build/performance/results/implicit-euler-paired-11-runs.txt` and `build/performance/results/implicit-euler-summary.csv`.

The existing ODE regression suite passes in GCC and MSVC Release. The full suites pass 51/51 and 50/50, respectively; the benchmark also builds and passes its analytic endpoint check in MSVC Release. The MSVC smoke output is `build/performance/results/implicit-euler-msvc-release.log`.

## Exact reuse of implicit Euler Newton factors

The solver keeps the latest finite, full-rank Newton matrix and its `FullPivLU` factorization. It assembles `I − hJ` at each Newton correction and refactorizes when any entry changes. This covers Jacobians that vary with time or state and step sizes that differ after rounding or clipping to an output time. A new matrix must pass a finiteness check before factorization. The saved coefficient matrix adds one dense allocation per solve once Newton needs a factorization, corresponding to 8 KiB at 32 states.

The regression tests use a scalar time-dependent affine equation whose two equal-length backward Euler half steps return `476/1485`. They also check that a singular Newton matrix after an accepted step preserves the trajectory prefix and that finite Jacobian and step inputs which overflow `I − hJ` produce a numerical failure.

Eleven alternating GCC Release process pairs used the same deterministic benchmark harness. The constant and time-dependent cases use the same orthogonal eigenbasis and decay rates from `-0.2` to `-4`. The time-dependent case multiplies the constant dynamics matrix by `1+t`, so its exact endpoint uses the integrated scale `t+t²/2`. Both cases integrate to `0.5` with initial and maximum step `0.05` and absolute and relative tolerances `1e-5`. Each process runs two warmups and nine timed solves. Paired outputs agreed on accepted steps, Newton iterations, and scaled endpoint error at the printed precision. Every endpoint met the `1e-3` scaled error limit.

| States | Constant baseline median (ms) | Constant candidate median (ms) | Constant paired ratio | Pairs faster | Time-dependent paired ratio | Pairs faster |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0679 | 0.0676 | 1.009× | 6/11 | 1.000× | 5/11 |
| 8 | 0.0773 | 0.0765 | 1.012× | 6/11 | 0.981× | 5/11 |
| 16 | 0.1495 | 0.1309 | 1.129× | 9/11 | 0.988× | 3/11 |
| 32 | 0.6139 | 0.5141 | 1.184× | 10/11 | 0.987× | 3/11 |

Process ranges overlap. At 32 states, the constant-Jacobian process medians ranged from 0.579 to 0.662 ms at baseline and from 0.484 to 0.711 ms after the change. The pairs support a constant-Jacobian speedup at 16 and 32 states. The time-dependent checks show the comparison and storage cost when exact reuse is limited. Larger systems and time-varying nonlinear workloads still need separate performance data.

The timing build used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Both executables use the same `benchmark_implicit_euler` harness object. The baseline links the archived `ode.cpp` object before the current static library, so the baseline ODE symbols satisfy the harness without extracting the current ODE object from the archive. Run `benchmarks/compare_implicit_euler.ps1` with the archived `implicit-euler-factor-baseline.exe` and `implicit-euler-factor-candidate.exe` under `build/performance/results`, supplying an output directory. Add `-TimeDependent` for the varying Jacobian. Build commands, hashes, raw timings, and validation are recorded in `build/performance/results/implicit-euler-factor-provenance.json`.

The GCC Release all-target build passed and CTest passed 52/52. The affected MSVC targets were rebuilt before CTest passed 51/51. Both implicit Euler benchmark modes passed their endpoint checks under MSVC. The GCC independent reference harness passed all 60 SciPy comparisons.

## Backward Euler endpoint reuse and certified partial pivoting

The implicit Euler solver now retains the derivative from the final Newton residual evaluation at a successful endpoint. After a step is accepted, the verified endpoint derivative is available for Hermite event interpolation and as the derivative at the next start. A rejected trial retains the derivative at the last accepted state. When the midpoint rounds to one of the endpoints, the full-step derivative supplies the endpoint value. The initial evaluation and event callbacks remain checked for finiteness. Repeated evaluations of the right-hand side at identical time and state may be elided.

The Newton matrix still reuses its factorization when all assembled coefficients match. When a matrix changes, a positive row-diagonal-dominance margin $m=\min_i(|M_{ii}|-\sum_{j\ne i}|M_{ij}|)$ gives $\|M^{-1}\|_\infty\le 1/m$. The partial-pivot path requires $m>\sqrt{\epsilon}\|M\|_\infty$, a well-scaled matrix norm, and finite factors with nonzero pivots. Other matrices use complete pivoting and the original rank test. A nonfinite partial-pivot correction also triggers the complete-pivot solve. Newton step acceptance still uses the residual in the original equation. [Varah, A lower bound for the smallest singular value of a matrix](https://www.sciencedirect.com/science/article/pii/0024379575901123)

Tests check a rejected-step trace against the accepted two-half-step trajectory, count evaluations across retries, and check Hermite interpolation with a one-iteration Newton limit. They also check a collapsed midpoint and preservation of the accepted prefix when event evaluation fails. Direct triangular equations verify the accepted state with and without diagonal dominance, and a nearly singular diagonal Newton matrix still fails its rank test.

The rejection-heavy benchmark uses a dense, orthogonally transformed stable linear system with coefficient $a(t)=1+12[(1-\cos(24\pi t))/2]^4$. It spans six periods in $0.5$ s. The exact endpoint is evaluated in the modal coordinates from $\int_0^T a(t)\,dt=T(1+12\cdot35/128)$. The harness requires at least eight rejections and an endpoint error below $10^{-3}$. Both versions use the same initial conditions, $10^{-5}$ absolute and relative tolerances, $0.05$ s initial and maximum step, and identical benchmark objects. Validation runs outside the timing interval.

Eleven process pairs ran in alternating order with GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed nine solves. The two versions took the same number of accepted steps, rejected steps and Newton iterations throughout the periodic benchmark.

| States | Accepted / rejected | RHS calls, previous → updated | Previous median, ms | Updated median, ms | Paired speedup | Faster pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 446 / 72 | 4,072 → 3,109 | 0.7495 | 0.9617 | 1.11× | 7/11 |
| 8 | 412 / 74 | 3,814 → 2,917 | 1.6972 | 1.1347 | 1.43× | 8/11 |
| 16 | 390 / 68 | 3,596 → 2,749 | 4.4132 | 2.4879 | 1.68× | 10/11 |
| 32 | 387 / 71 | 3,593 → 2,749 | 24.7789 | 12.3179 | 2.26× | 11/11 |
| 64 | 383 / 72 | 3,568 → 2,731 | 147.6272 | 56.1294 | 2.71× | 11/11 |

The four-state case had overlapping process ranges and a higher updated marginal median. Its median paired ratio was 1.11× because the ratios are calculated within each pair. The two larger cases were faster in all pairs across both measurement rounds. Their first-round paired speedups were 1.87× and 3.00× at 32 and 64 states. Absolute times varied substantially between rounds. The ratios cover the combined changes. The maximum change in scaled endpoint error over the periodic cases was below $10^{-12}$. In the second round, the constant and linearly time-dependent matrix cases gave ratios of 1.23×–2.29× across four sizes, with 9/11 to 11/11 pairs favoring the update.

An independent SciPy 1.18.1 check replays every accepted step with two direct backward-Euler half steps and compares the endpoint to a matrix exponential. It covers forward and reverse time, with either analytic or finite-difference Jacobians. All 16 cases passed on both GCC and MSVC. The largest relative discrepancy from the numerical half-step reference was $7.95\times10^{-13}$. The largest relative error from the exact continuous endpoint was $2.77\times10^{-3}$, which includes the backward Euler integration error.

Reproduce the timing and reference checks using the archived source and benchmark drivers.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_implicit_euler
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_implicit_euler.dir/benchmarks/implicit_euler.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/implicit-ode-baseline.cpp" -o "$results/implicit-ode-baseline.obj"
g++ $harness "$results/implicit-ode-baseline.obj" "$build/libControlLibrary.a" -o "$results/implicit-ode-baseline-final.exe"
benchmarks/compare_implicit_euler.ps1 "$results/implicit-ode-baseline-final.exe" "$build/benchmark_implicit_euler.exe" "$results/implicit-ode-periodic-final-pairs" -RejectionHeavy
benchmarks/compare_implicit_euler.ps1 "$results/implicit-ode-baseline-final.exe" "$build/benchmark_implicit_euler.exe" "$results/implicit-ode-constant-final-pairs"
benchmarks/compare_implicit_euler.ps1 "$results/implicit-ode-baseline-final.exe" "$build/benchmark_implicit_euler.exe" "$results/implicit-ode-varying-final-pairs" -TimeDependent
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/implicit_ode_reference.cpp" "$build/libControlLibrary.a" -o "$results/implicit_ode_reference.exe"
python "$results/implicit_ode_reference.py" "$results/implicit_ode_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The 16 SciPy backward Euler cases passed on both compilers, and the five periodic benchmarks passed their reference checks on MSVC. A separate GCC `-O2` build of `ode.cpp` with Eigen assertions enabled passed the ODE test. The 133 earlier SciPy comparisons for PCG, balanced reduction, RTS, covariance discretization, CARE and finite-horizon LQ also passed. Raw timings, verification logs and file hashes are indexed in `build/performance/results/implicit-ode-provenance.json`.

## Discrete output-sensitivity workspace reuse

Discrete sampled-output evaluation now reuses a single state-sensitivity work matrix across transitions and writes each output-parameter Jacobian block in place. The former transition expression explicitly evaluated `A*S + E` into a temporary matrix at each sample. The candidate writes the product into the reusable workspace, adds the parameter Jacobian, and swaps the workspace with the retained sensitivity. Output sensitivity uses a direct no-alias product followed by the direct parameter term. The continuous propagation path is unchanged.

The benchmark uses a stable dense linear transition, analytic transition and output Jacobians, nonzero initial parameter sensitivity, no input channels, and 128–512 prescribed samples. Independent recurrences generate every state, output, and output-parameter Jacobian; all scaled errors must remain below `2e-11`. Eleven paired GCC Release process runs alternate a saved pre-change executable and the updated build. Each process uses two warmups and nine timed public calls per workload.

| States | Parameters | Outputs | Samples | Baseline median | Updated median | Median paired ratio | Updated faster |
| -----: | ---------: | ------: | ------: | --------------: | -------------: | ------------------: | -------------: |
| 8 | 4 | 4 | 512 | 0.6122 ms | 0.5623 ms | 1.092x | 15/21 |
| 16 | 8 | 8 | 256 | 0.4408 ms | 0.5684 ms | 0.798x | 6/21 |
| 32 | 16 | 8 | 256 | 1.1306 ms | 1.1779 ms | 1.006x | 12/21 |

Process-median ranges (baseline/current) are `0.3729–0.7636/0.3361–0.7300 ms` at 8 states, `0.4175–0.7669/0.4193–0.8038 ms` at 16, and `1.0874–1.9592/1.0444–1.9011 ms` at 32. The 8-state paired results favor the updated code in 15/21 processes, but the ranges overlap; the larger cases show no repeatable runtime gain. The workspace change is retained for its reduced temporary-matrix construction, with runtime claims limited to the 8-state workload.

The paired profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Rebuild the updated target with `cmake --build build/performance/gcc-release-current --target benchmark_output_sensitivity`, then run `build/performance/results/run_output_sensitivity_pairs.ps1` and `build/performance/results/summarize_output_sensitivity_pairs.ps1`. The pre-change executable is `build/performance/results/benchmark_output_sensitivity-pre-workspace.exe`; raw records and summary are `build/performance/results/output-sensitivity-paired-21-runs.txt` and `build/performance/results/output-sensitivity-summary.csv`.

The new four-state-region coverage test is `multistate_discrete_sensitivity` in `tests/test_output_sensitivity.cpp`. GCC and MSVC Release suites pass 51/51 and 50/50. The modified target and benchmark also pass in MSVC Release; MSVC smoke output is `build/performance/results/output-sensitivity-msvc-release.log`. Full test logs are `build/performance/results/final-gcc-ctest-performance.log` and `build/performance/results/final-msvc-ctest-performance.log`.

### Endpoint integration for continuous output sensitivities

Continuous output sensitivities now use the existing endpoint-only Dormand–Prince implementation for each sample interval. The integrator previously recorded a copy of the initial augmented state and a copy at every accepted step, even though the experiment only reads the interval endpoint. Each interval still starts a fresh integration with its own step budget and held input. The experiment reuses the augmented initial vector and the model operating point. Within the right-hand side, the two distinct mapped blocks let Eigen write the product $f_x S$ directly into the derivative buffer before adding $f_p$.

The new continuous benchmark uses two-state cascades with $\dot x=u-\lambda x$ and $\dot z=-2\lambda z+0.6x^2$. The held-input solution for $x$ is exponential. Integrating its square against the second state's exponential kernel gives a closed-form recurrence for $z$. The benchmark checks the states and nonlinear outputs against that recurrence and the output-parameter Jacobian against whole-experiment centered differences at parameter perturbations of $2\times10^{-5}$ and $4\times10^{-5}$. Both model parameters and parameter-dependent initial states are perturbed. The accepted and rejected step counts match across the timed builds.

Two rounds of 11 alternating process pairs used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed nine calls per size. Reference checks ran outside the timed interval. The relative state, output, and sensitivity error limits were `2e-9`.

| States / parameters | Samples | Accepted / rejected | Baseline median, ms | Updated median, ms | First paired speedup | Repeat paired speedup | Faster pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 2 | 240 | 596 / 0 | 2.5918 | 1.8916 | 1.47× | 1.46× | 19/22 |
| 16 / 8 | 144 | 336 / 0 | 4.0687 | 5.1983 | 1.13× | 1.11× | 18/22 |
| 32 / 16 | 96 | 226 / 0 | 8.6423 | 11.1560 | 1.02× | 1.08× | 14/22 |

The marginal medians and paired ratios describe different summaries. Timing variation is substantial at 16 and 32 states. The two rounds establish a speedup for the four-state workload. The 16-state paired results suggest a smaller benefit, and the 32-state result is inconclusive. The change eliminates 835, 479, and 321 history-state copies per call at the respective sizes. The corresponding payloads are 80,160, 551,808, and 1,396,992 bytes of copied double elements, calculated from the number of intervals, accepted steps, and augmented state dimensions. These figures describe historical trajectory writes and exclude other allocation and memory traffic.

The analytical regression propagates a coupled polynomial two-state, two-parameter model with a dense initial sensitivity. With a one-step interval budget, the second interval accepts one internal step and then fails. The result retains two valid samples and counts both accepted steps. The test verifies the exact state and sensitivity prefix and the first derivative evaluation with the next held input. A separate parameter-free regression verifies the Jacobian shape and direct callback path with both sensitivity options.

The 24 independent SciPy 1.18.1 comparisons use DOP853 and finite differences of full experiments with a coupled nonlinear model, nonuniform intervals, and variable held inputs. Half of the C++ cases use analytic Jacobians, and half use finite-difference model Jacobians. [SciPy DOP853 documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html)

Both compilers passed all 24 cases, with 323 rejected steps across each run. Maximum absolute differences in states, outputs, and sensitivities were `6.59e-13`, `7.53e-13`, and `8.95e-11`, respectively. Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). Both compilers passed the discrete and continuous benchmark checks. The archived kernel and an assertions-enabled GCC build of the updated translation unit also passed the new behavior regressions. All 365 earlier independent cases and batches passed with the updated library. Raw timing samples, source and binary hashes, and verification logs are indexed in `build/performance/results/continuous-sensitivity-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_output_sensitivity
$results = 'build/performance/results'
python "$results/compare_continuous_sensitivity.py" "$results/continuous-sensitivity-baseline.exe" build/performance/gcc-release-current/benchmark_output_sensitivity.exe "$results/continuous-sensitivity-new-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/continuous_sensitivity_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/continuous_sensitivity_reference_gcc.exe"
python "$results/continuous_sensitivity_reference.py" "$results/continuous_sensitivity_reference_gcc.exe"
```

## Prepared steady-state target query profile

The prepared steady-state target API now has a repeated-query benchmark for 2, 4, 8, and 16 decoupled thermal channels. The exact nearest target is the component-wise projection onto the reachable output interval, with the corresponding equilibrium state and input. Each batch contains 128 deterministic requests and checks the target, equilibrium residual, and output error against that analytical reference. Setup and query batches are timed separately; eleven process pairs alternate baseline/current order.

A trial replaced the post-QP physical-equation expressions with in-place accumulation. It was reverted because the paired query results showed no repeatable gain. The benchmark remains registered for later work.

The trial code was:

```cpp
Vector next = model_.A * point.state;
next.noalias() += model_.B * point.input;
next += lower.head(n);
point.output = model_.C * point.state;
point.output.noalias() += model_.D * point.input;
point.output += lower.segment(n, p);
```

| Dimensions | Setup ratio | Query baseline | Query trial | Median paired ratio | Trial faster |
| ---------: | ----------: | -------------: | ----------: | ------------------: | -----------: |
| 2 | 0.889x | 4.1315 ms | 3.5770 ms | 1.091x | 7/11 |
| 4 | 1.009x | 5.9495 ms | 6.2737 ms | 0.977x | 3/11 |
| 8 | 0.936x | 14.5794 ms | 13.8113 ms | 1.005x | 6/11 |
| 16 | 0.991x | 91.9732 ms | 76.7628 ms | 0.941x | 5/11 |

Query process-median ranges overlap substantially: baseline/trial were `3.3077–7.7563/3.3109–6.5277 ms` at 2 channels, `5.6060–12.2689/5.7391–11.8023 ms` at 4, `12.9178–22.8315/12.8490–20.8460 ms` at 8, and `67.7084–117.1308/70.3279–108.0740 ms` at 16. No speed claim is made. The measured workload shows the online QP dominates these small physical reconstruction expressions.

The benchmark used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. The runner compares the saved pre-trial executable `build/performance/results/benchmark_steady_state_target-pre-noalias.exe` against `build/performance/results/benchmark_steady_state_target-noalias-trial.exe`. Raw records and summary are `build/performance/results/steady-state-target-paired-11-runs.txt` and `build/performance/results/steady-state-target-summary.csv`.

### Implicit unbounded rows in steady-state target QPs

The prepared target keeps the equilibrium equations, output equations, physical state and input bounds, and every output row that can become an equality in exact mode. A state or input identity row with both bounds infinite can be implicit. Its scaled coefficient $d_i$ still contributes to column equilibration. In the relaxed splitting iteration, the projection leaves its multiplier at zero and its auxiliary value at $d_i x_i$ in exact arithmetic. Consequently the code adds $\rho d_i^2$ to the factorization diagonal and $\rho d_i^2 x_i$ to the primal right-hand side. The original-coordinate checks still use the physical equations and boxes. Roundoff can change termination near a tolerance boundary. [Stellato et al., OSQP operator splitting](https://web.stanford.edu/~boyd/papers/osqp.html)

An initial trial removed the unconstrained rows and their splitting contributions. It ran the 8-state coupled batch 2.29× faster, but increased the 16-state batch from 1,200 to 1,650 iterations and slowed it to a paired ratio of 0.858. The revised solver retains the original splitting contribution. A new one-iteration regression detects the missing contribution. Another regression alternates nearest, feasible exact, and infeasible exact requests on one object with gaps in its state and input boxes.

The coupled benchmark uses 48 requests per size, changing offsets and input preferences, with 36 nearest and 12 exact requests. It plants primal solutions and signed multipliers by using known condensed equilibrium maps. A positive input penalty gives a unique optimum in input coordinates. The decoupled benchmark retains 128 analytically checked requests per size. Both timing modes use identical fixtures and report setup and solve time separately.

Two rounds of 11 alternating process pairs used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process checked nine timed setup calls and nine timed batches after warmups. The table shows ratios of neighboring process medians and the number of faster batches across both rounds.

| Workload | States | First setup ratio | Repeat setup ratio | First query speedup | Repeat query speedup | Faster pairs | QP iterations per batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coupled | 8 | 1.07× | 0.99× | 1.01× | 1.09× | 14/22 | 3,000 |
| Coupled | 16 | 1.04× | 1.07× | 1.08× | 1.18× | 14/22 | 1,200 |
| Coupled | 24 | 1.04× | 1.00× | 1.01× | 1.07× | 14/22 | 1,200 |
| Decoupled | 2 | 1.03× | 1.03× | 1.12× | 1.15× | 15/22 | 3,471 |
| Decoupled | 4 | 0.95× | 0.95× | 1.07× | 1.08× | 14/22 | 4,312 |
| Decoupled | 8 | 1.05× | 1.03× | 1.06× | 1.12× | 14/22 | 5,450 |
| Decoupled | 16 | 1.06× | 1.14× | 1.09× | 1.07× | 18/22 | 10,570 |

Iteration counts match the baseline at every size. The clearest query benefit was at 16 decoupled states. The paired medians also favored the revised solver in both rounds of the other queries, with overlapping timings. Setup times varied by size and did not show a consistent reduction. The first decoupled run included abrupt host timing shifts between adjacent processes. Both rounds and all pairs remain in the record.

The implicit representation reduces the number of dense rows from 32 to 22, 64 to 42, and 96 to 62 on the coupled cases. At 24 states this removes 2,040 coefficients from each of the original and equilibrated matrices, saving 32,640 bytes across the two matrices. The implicit penalty vector stores one coefficient per decision coordinate. Query iterations also operate on fewer constraint entries.

The independent SciPy 1.18.1 SLSQP reference uses the original physical coordinates and checks target error, equilibrium and box feasibility, and objective separately. It includes both target modes and cases with singular $I-A$. At requested absolute and relative tolerances of `1e-9`, the archived and updated solver both exhausted the 4,000-iteration budget on the same two fixtures and returned no targets. With `rho=0.4` and a budget of 12,000, both completed all 24 cases. The largest target, physical-residual, and objective differences were `3.09e-7`, `2.78e-16`, and `2.60e-14`, respectively.

The full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). MSVC passed both benchmark correctness modes. Assertions-enabled GCC builds of the two changed translation units passed the dense QP and steady-state target tests. All 389 earlier independent cases and batches passed with the updated library. Raw timing samples, source and binary hashes, and verification logs are indexed in `build/performance/results/steady-target-rows-provenance.json`.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_steady_state_target
$results = 'build/performance/results'
python "$results/compare_steady_target_rows.py" "$results/steady-target-rows-baseline.exe" build/performance/gcc-release-current/benchmark_steady_state_target.exe "$results/steady-target-rows-new-coupled-pairs" coupled
python "$results/compare_steady_target_rows.py" "$results/steady-target-rows-baseline.exe" build/performance/gcc-release-current/benchmark_steady_state_target.exe "$results/steady-target-rows-new-decoupled-pairs" decoupled
g++ -O3 -DNDEBUG -Iinclude -isystem build/performance/dependencies/eigen/cmeel.prefix/include/eigen3 "$results/steady_target_rows_reference.cpp" build/performance/gcc-release-current/libControlLibrary.a -o "$results/steady_target_rows_reference_gcc.exe"
python "$results/steady_target_rows_reference.py" "$results/steady_target_rows_reference_gcc.exe" --higher-rho
```

## In-place unit restoration in general discretization

The general Van Loan path now restores the physical units directly into its averaged integral matrix. The previous helper returned a second dense matrix for the coefficient-wise `frexp`/`ldexp` restoration. The in-place form removes one temporary `n x n` matrix allocation and its output write per general integral, reducing peak temporary storage by `8 n^2` bytes in double precision. The exact scalar operations, symmetry restoration, finite-result checks, and public outputs are unchanged. Exactly diagonal dynamics continue to use their separate scalar-integral path.

The benchmark measures process-noise discretization with dense symmetric stable dynamics `A = U diag(a) U^T` and a dense positive-definite spectral density `W = U W_tilde U^T`, at four dimensions and sample time `0.35`. Its independent reference integrates each spectral-basis entry as `W_tilde(i,j) * expm1((a_i+a_j)T) / (a_i+a_j)` and transforms the result back. Scaled covariance error must remain below `2e-10`, with symmetry error below `2e-12`. Quadratic-cost discretization uses the same general integral helper but was not separately timed here. Two warmups precede nine calls per process; eleven process pairs alternate a saved pre-change executable and the updated build.

| States | Baseline median | Updated median | Median paired ratio | Process pairs favoring updated | Temporary storage removed |
| -----: | --------------: | -------------: | ------------------: | ------------------------------: | -------------------------: |
| 4 | 0.0046 ms | 0.0046 ms | 0.956x | 2/11 | 128 B |
| 8 | 0.0121 ms | 0.0121 ms | 1.000x | 4/11 | 512 B |
| 16 | 0.0811 ms | 0.0828 ms | 0.990x | 5/11 | 2 KiB |
| 32 | 0.4946 ms | 0.4900 ms | 1.029x | 7/11 | 8 KiB |

The timing ranges overlap, so no speedup is claimed. The change is retained for the explicit allocation and peak-temporary reduction; the profile did not show a reliable runtime reduction at these dimensions. The pre-change executable `build/performance/results/benchmark_discretization-pre-inplace.exe` was saved from the current GCC Release build before the edit so the paired comparison isolates this kernel from the earlier PSD-helper change. Rebuild the updated target with `cmake --build build/performance/gcc-release-current --target benchmark_discretization`, then run `build/performance/results/run_discretization_pairs.ps1` and `build/performance/results/summarize_discretization_pairs.ps1`. Raw process records and the summary are `build/performance/results/discretization-paired-11-runs.txt` and `build/performance/results/discretization-summary.csv`.

Existing scalar, coupled, stiff and extreme-scale discretization tests pass with the in-place rescaling. The full GCC and MSVC suites pass 51/51 and 50/50, respectively; the benchmark also builds and passes its analytical reference in MSVC Release. The final CTest logs are `build/performance/results/final-gcc-ctest-performance.log` and `build/performance/results/final-msvc-ctest-performance.log`, and the MSVC benchmark smoke output is `build/performance/results/discretization-msvc-release.log`. MSVC timings are not compared with GCC.

## Short-interval Lyapunov series for dense discretization

The general process-noise and held-input cost integrals now select a short interval using the actual matrix one-norm in place of the previous dimension-times-largest-entry bound. Each integral still uses dyadic interval doubling. For a sufficiently positive-definite normalized weight, a Taylor series integrates the short-interval Lyapunov operator with products of the original dimension. A separate transition exponential of that dimension is evaluated when doubling or the caller needs it. The block exponential remains the short-interval method for weights that fail the positive-definiteness margin. This margin is checked by Gershgorin bounds or a Cholesky factorization after subtracting `I/64` from the normalized weight. The diagonal and zero-weight paths retain their existing handling. The block method follows the original matrix-exponential formulation. [Van Loan, Computing Integrals Involving the Matrix Exponential](https://ecommons.cornell.edu/entities/publication/cba38b2e-6ad4-45e6-8109-0a019fe5114c)

With dimensionless dynamics `F`, the term of order `k` is the previous term acted on by `F^T X + X F` and divided by `k+1`. Its bound in the maximum-entry norm is `(2 ||F||_1)^k / (k+1)!` times the maximum absolute entry of the normalized weight. The short interval limits `2 ||F||_1` to one. The implementation stops before the next term when its bound is at most machine epsilon divided by 16. The following terms have a geometric tail with ratio at most one third. This estimate covers truncation of the short-interval series. Floating-point products, interval doubling and unit restoration add separate error. Dense integration still uses a shared weight normalization, which can underflow individual entries when the physical units span an extreme range. Using the tighter norm reduces unnecessary doublings. Related effects of overscaling in matrix exponentiation are discussed by Al-Mohy and Higham. [A New Scaling and Squaring Algorithm for the Matrix Exponential](https://epubs.siam.org/doi/10.1137/09074721X)

The normal benchmark family uses dense orthogonally transformed independent decay rates. The stiff nonnormal family uses rotated two-state Jordan blocks with decay rates from 8 to 1,000 per second and shear rates twice the decay rates. The reference integrates the zeroth, first, and second exponential moments for each pair of Jordan blocks, including the rank-one noise cases. The benchmark checks each result within `2e-10` relative covariance error and `2e-12` absolute symmetry error. Both binaries use the same benchmark object with the archived and updated kernels. Eleven process pairs alternated execution order. Each process warmed up twice and timed nine calls. Measurements used GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. The methods include public validation in the timings.

| States | Normal median, previous → updated | Normal speedup | Stiff median, previous → updated | Stiff speedup | Stiff rank-one speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0044 → 0.0025 ms | 1.68× | 0.0063 → 0.0048 ms | 1.30× | 0.96× |
| 8 | 0.0117 → 0.0065 ms | 1.80× | 0.0214 → 0.0147 ms | 1.46× | 1.21× |
| 16 | 0.0776 → 0.0219 ms | 3.54× | 0.1031 → 0.0502 ms | 2.04× | 1.00× |
| 32 | 0.4518 → 0.1441 ms | 3.24× | 0.5969 → 0.2894 ms | 2.12× | 1.11× |
| 64 | 2.7998 → 0.9329 ms | 3.01× | 3.3914 → 1.9752 ms | 1.75× | 1.09× |

The normal and positive-definite stiff workloads were faster in all 11 pairs at each size. The four-state rank-one workload was faster in only 2/11 pairs and its measured median increased from 0.0067 to 0.0071 ms. The 16- and 32-state rank-one results favored the updated version in 6/11 pairs. The eight- and 64-state rank-one workloads were faster in all 11 pairs. Across all covariance workloads, the maximum relative reference error fell from `3.31e-12` to `4.42e-13`. At four states with a positive-definite stiff weight, the error increased from `2.61e-13` to `4.42e-13`.

The sampled-LQR benchmark measured paired speedups of 1.09×, 1.15×, and 1.66× at 4, 8, and 16 states, respectively, each in 11/11 pairs. The 16-state median decreased from 0.2513 to 0.1556 ms. The discrete LQI timing ranges overlapped and its paired speedups were within 2% of one. Both workloads retained their Riccati iteration counts and passed the transition, cost or augmentation, and controller reference checks.

The analytic unit test uses a two-state nonnormal plant, both correlated and rank-one weights, and two intervals that exercise the short integral and repeated doubling. It checks the complete covariance within `3e-13` relative error and verifies symmetry and positive definiteness when dynamics spread a rank-one excitation. Scaling the dynamics and density together by `2^(-900)` or `2^900` and scaling the interval inversely preserves the reference. An external check uses SciPy 1.18.1 with the stationary Lyapunov solution `X` and `X - exp(A*T) X exp(A*T)^T` on 24 separately generated stable nonnormal problems. Maximum relative forward error was `3.82e-14`, the maximum scaled covariance-equation residual was `1.13e-15`, and the lowest scaled covariance eigenvalue was `-6.82e-17`.

Reproduce the measured comparison using the archived kernel, the current benchmark objects, and the saved driver.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_discretization benchmark_tracking_design
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/short-lyapunov-baseline.cpp" -o "$results/short-lyapunov-baseline.obj"
foreach ($name in @('discretization', 'tracking_design')) {
    $harness = "$build/CMakeFiles/benchmark_$name.dir/benchmarks/$name.cpp.obj"
    g++ $harness "$results/short-lyapunov-baseline.obj" "$build/libControlLibrary.a" -o "$results/short-lyapunov-baseline-$name.exe"
    $mode = @()
    if ($name -eq 'tracking_design') { $mode = @('tracking') }
    python "$results/compare_short_lyapunov.py" "$results/short-lyapunov-baseline-$name.exe" "$build/benchmark_$name.exe" "$results/short-lyapunov-$name-pairs" @mode
}
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/short_lyapunov_reference.cpp" "$build/libControlLibrary.a" -o "$results/short_lyapunov_reference.exe"
python "$results/short_lyapunov_reference.py" "$results/short_lyapunov_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). Both benchmark programs passed their reference checks on MSVC. The existing independent SciPy cases for PCG, balanced reduction, and RTS passed 60/60. The raw timing ranges, verification logs, and checksums are indexed in `build/performance/results/short-lyapunov-provenance.json`.

## Single-shooting boundary-value allocation trial

The boundary-value benchmark measures linear shooting solves at 4, 8, 16, and 32 states. The exact solution is constructed from an orthogonal transform of stable diagonal dynamics. Each run must recover the initial state, reach the prescribed endpoint, and satisfy the boundary residual; Newton and accepted ODE-step counts must remain stable.

A trial reused the plus/minus finite-difference vectors and line-search trial vector across shooting iterations. It removed per-column vector construction but did not improve solve time consistently, so the change was reverted. The benchmark remains registered for later work.

| States | Baseline median | Trial median | Median paired ratio | Trial faster |
| -----: | --------------: | -----------: | ------------------: | -----------: |
| 4 | 0.0402 ms | 0.0713 ms | 0.936x | 2/11 |
| 8 | 0.1226 ms | 0.1264 ms | 0.947x | 5/11 |
| 16 | 0.3285 ms | 0.3578 ms | 0.873x | 5/11 |
| 32 | 0.9581 ms | 0.9550 ms | 1.005x | 6/11 |

The baseline/current process ranges overlap at every dimension. These runs do not support a runtime gain despite fewer temporary vector constructions. The profile used two warmups and nine solves per process in eleven alternating GCC Release pairs. It used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. The saved pre-workspace and trial executables are `build/performance/results/benchmark_boundary_value-pre-workspace.exe` and `build/performance/results/benchmark_boundary_value-workspace-trial.exe`; raw measurements and summary are `build/performance/results/boundary-value-paired-11-runs.txt` and `build/performance/results/boundary-value-summary.csv`.

## Reused ODE options across hybrid segments

Hybrid simulation now copies the base ODE options once per simulation and reuses the event vector across mode segments. The per-segment integration still receives the current mode's guards, and each call builds its own ODE `TimeGrid` as before. No guard ordering, reset timing, sample output, or failure behavior is changed.

The benchmark runs a deterministic two-mode thermostat cycle with 100 resets and 512 requested sample times. It checks every reset time, mode transition, both reset-side states, each requested time and sampled mode/state, the final mode and state, and the total reset count. Eleven paired GCC Release processes alternate a saved pre-change executable and the updated build; each process uses two warmups and nine simulations.

| Resets / requested samples | Baseline median | Updated median | Median paired ratio | Process pairs favoring updated |
| -------------------------: | --------------: | -------------: | ------------------: | ------------------------------: |
| 100 / 512 | 1.0445 ms | 0.9066 ms | 1.055x | 7/11 |

The process ranges overlap (`0.8088–1.1194 ms` baseline and `0.7665–1.1954 ms` updated), so no speedup is claimed. The copy reduction is explicit: for 101 integrated segments, the previous loop copied 512 requested-time doubles into a temporary ODE-options vector at each segment. Reusing the options removes 100 vector-copy allocations and about 400 KiB of requested-time payload copying per simulation, plus repeated event-vector allocation.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. The pre-change executable is `build/performance/results/benchmark_hybrid_simulation-pre-options.exe`. Rebuild `benchmark_hybrid_simulation` and run `build/performance/results/run_hybrid_simulation_pairs.ps1` and `build/performance/results/summarize_hybrid_simulation_pairs.ps1`. Raw process records and the summary are `build/performance/results/hybrid-simulation-paired-11-runs.txt` and `build/performance/results/hybrid-simulation-summary.csv`.

## Iterative LQR rollout vector reuse

The iLQR rollout now allocates its state and input callback vectors once per rollout and assigns each trajectory column into that storage. The former loop constructed two new dynamic vectors at every stage. This changes neither callback types nor their evaluation order. The existing nonlinear backtracking and nonfinite-trial tests still exercise the callback path. The exact coupled-LQ test now uses a 32-step horizon and compares its solution with an independently condensed quadratic problem.

The deterministic benchmark uses an analytic finite-horizon Riccati recursion as a reference. It checks the full state and control trajectories, objective, and control-gradient norm before timing. Each workload takes one iLQR iteration and accepts a full-step rollout. Eleven alternating GCC Release process pairs used the same benchmark executable source and build settings. Each process reports the median of nine batches of three solves.

| State / input dimensions | Horizon | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| ------------------------: | ------: | --------------: | -------------: | ---------------------------------------: | -------------: |
| 8 / 2 | 80 | 1.0319 ms | 0.9714 ms | 1.007x | 6/11 |
| 16 / 4 | 160 | 4.4567 ms | 4.1858 ms | 1.022x | 6/11 |

Process-median ranges overlap: `0.7303–1.1792/0.7185–1.2058 ms` at 8 states and `3.0051–5.2003/3.6496–5.0166 ms` at 16 states, baseline/current respectively. The paired counts and ranges do not support a runtime speedup claim. The allocation reduction is explicit: two vector allocations per stage become two per rollout. Since the benchmark accepts one trial after its initial rollout, it removes 316 dynamic-vector allocations per 80-step solve and 636 per 160-step solve. Other solver allocations are unchanged.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Build the current benchmark with `cmake --build build/performance/gcc-release-current --target benchmark_iterative_lqr`, then run `build/performance/results/run_iterative_lqr_pairs.ps1` and `build/performance/results/summarize_iterative_lqr_pairs.ps1`. The saved pre-change executable is `build/performance/results/benchmark_iterative_lqr-baseline-matched.exe`; raw measurements and summary are `build/performance/results/iterative-lqr-paired-11-runs.txt` and `build/performance/results/iterative-lqr-summary.csv`.

The full GCC Release suite passes 51/51, including every example and both CMake packaging checks. The modified iLQR library, test, and benchmark targets also build and pass in MSVC Release; the full MSVC CTest suite passes 50/50, including examples and source packaging. The MSVC benchmark is a compile and analytical-correctness smoke check; its timings are not compared with GCC. Outputs are `build/performance/results/iterative-lqr-msvc-release.log` and `build/performance/results/iterative-lqr-nonlinear-msvc-release.log`.

## Nonlinear scalar iLQR profile

The nonlinear benchmark uses one state, one input, a 16-step horizon, an analytic transition Jacobian, and nonlinear trigonometric dynamics. Each result must converge, have a strictly decreasing accepted-objective history, reproduce its objective by direct rollout, satisfy every dynamics defect below `1e-12`, and match centered finite-difference control gradients within `1e-8`; the control-gradient norm must be below `2e-7`. The benchmark does not record rejected-trial counts or accepted step sizes, so it does not establish timing for rejected line-search trials. The separate `test_backtracking_after_nonfinite_trial` test covers nonfinite full-step recovery.

Twenty-one alternating GCC Release process pairs compare executables built with the same nonlinear benchmark source and options. Each process reports the median of nine batches of three solves.

| Workload | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| -------- | --------------: | -------------: | ---------------------------------------: | -------------: |
| Scalar nonlinear iLQR, horizon 16 | 0.2052 ms | 0.1767 ms | 1.094x | 15/21 |

Process-median ranges overlap (`0.17933–0.33133 ms` baseline and `0.16947–0.29900 ms` updated). The paired median favors the updated code in 15/21 pairs. This is modest workload-specific timing evidence; it does not establish a speedup for coupled or longer nonlinear problems.

Rebuild `benchmark_iterative_lqr` with `cmake --build build/performance/gcc-release-current --target benchmark_iterative_lqr`, then run `build/performance/results/run_iterative_lqr_nonlinear_pairs.ps1` and `build/performance/results/summarize_iterative_lqr_nonlinear_pairs.ps1`. The matched pre-change executable is `build/performance/results/benchmark_iterative_lqr-nonlinear-baseline.exe`; raw results and summary are `build/performance/results/iterative-lqr-nonlinear-paired-21-runs.txt` and `build/performance/results/iterative-lqr-nonlinear-summary.csv`. `build/performance/results/iterative-lqr-nonlinear-provenance.json` records the source, benchmark, and executable hashes and build settings.

## Coupled nonlinear iLQR rollout workspace trial

The new `--nonlinear-coupled` mode covers a deterministic four-state, two-input nonlinear system at horizons 16, 40, and 80. The stage and terminal costs have a planted zero-cost trajectory. Each run checks the state and control trajectories, objective, rollout defects, decreasing accepted-objective history, and a centered finite-difference directional gradient. The benchmark takes two accepted updates at each horizon. Transition and stage-cost callback counts are identical between baseline and trial; rejected line-search attempts are not exercised by this fixture. `test_coupled_high_horizon_nonlinear_rollout` adds the horizon-40 solution and gradient checks to CTest.

Twenty-one alternating GCC Release process pairs compare the same benchmark source and build settings. Each process median summarizes nine batches of three solves.

| Horizon | Baseline median | Trial median | Median paired ratio (baseline / trial) | Pairs favoring trial |
| ------: | --------------: | ------------: | ------------------------------------: | -------------------: |
| 16 | 0.103000 ms | 0.075667 ms | 1.064x | 14/21 |
| 40 | 0.209700 ms | 0.245600 ms | 0.959x | 8/21 |
| 80 | 0.634233 ms | 0.653333 ms | 0.948x | 6/21 |

The trial reused trajectory state/control storage, stage-vector capacity, and callback state/input vectors across line-search calls. Process ranges overlap at every horizon, and the 21-pair results do not show a repeatable reduction. The workspace change was reverted. No speed claim is made. The profile used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64 Release, and an AMD Ryzen 7 8840HS. Its 95-file source manifest records `src/iterative_lqr.cpp` as the only difference between the paired libraries. Exact baseline and trial source files are archived under `build/performance/ilqr-coupled-baseline-source` and `build/performance/ilqr-coupled-trial-source`. Raw runs, summary, manifest, and trial provenance are `build/performance/results/ilqr-coupled-paired-21-runs.txt`, `build/performance/results/ilqr-coupled-summary-21-pair.txt`, `build/performance/results/ilqr-coupled-source-manifest.json`, and `build/performance/results/ilqr-coupled-workspace-trial-provenance.json`. Rebuild both harnesses with `cmake --build build/performance/gcc-release-ilqr-coupled-baseline --target benchmark_iterative_lqr` and `cmake --build build/performance/gcc-release-ilqr-coupled-trial --target benchmark_iterative_lqr`, then run `powershell -File build/performance/results/run_ilqr_coupled_profile_21_pairs.ps1` and `powershell -File build/performance/results/summarize_ilqr_coupled_profile_21_pairs.ps1`.

## Backward-sweep line-search slope in iLQR

The backward sweep now accumulates the directional derivative of the nonlinear feedback rollout at zero trial step. At stage $i$, the regularized control block $H_i$ gives $H_i k_i=-q_{u,i}$ and $H_i K_i=-q_{ux,i}$ for the feedforward and feedback directions. Since $H_i$ is symmetric, $q_{ux,i}^T k_i=K_i^T q_{u,i}$. With fixed initial state, the first variation along the feedback rollout telescopes to the sum of $q_{u,i}^T k_i$ across stages. This removes the separate forward sensitivity sweep. The strict objective-decrease and Armijo tests still use a finite negative slope. The open-loop adjoint still supplies the reported control gradient. Floating-point changes in the accumulation can affect trials close to the Armijo threshold. [Li and Todorov, Iterative Linear Quadratic Regulator Design](https://www.scitepress.org/PublishedPapers/2004/11439/)

The backward pass reuses its work matrices and Cholesky storage, forms one triangle of the reduced curvature, and mirrors it. The solver transfers the accepted trajectory and gradient to the result on exit. At a validated rollout node, analytic and central-difference Jacobian evaluation reuse the known nominal transition value and dimension. A joint callback still supplies and validates its own value. State, input and parameter Jacobian blocks retain dimension and finiteness checks in all three modes.

The new backtracking workload has dense coupled trigonometric dynamics, a nonzero state-input cross cost, and a planted reference trajectory. One regularized iteration rejects the full and half steps and accepts the quarter step. Each solve is checked against an independently replayed objective, an independent first-control displacement from a full-step reference, and a centered finite-difference gradient. Both builds use the same benchmark object. Each of two rounds used eleven alternating GCC 16.2.0 Release process pairs, Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed nine solves.

| States / inputs / horizon | Derivative | Previous median, ms | Updated median, ms | First paired speedup | Repeat paired speedup | Transition calls, previous → updated |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 / 2 / 40 | Analytic | 0.5801 | 0.4970 | 1.15× | 1.36× | 240 → 160 |
| 8 / 2 / 40 | Finite difference | 1.2612 | 1.2150 | 1.00× | 0.98× | 2,000 → 1,920 |
| 16 / 4 / 80 | Analytic | 2.1759 | 2.1245 | 1.06× | 1.16× | 480 → 320 |
| 32 / 8 / 120 | Analytic | 10.9442 | 10.3453 | 1.04× | 1.11× | 720 → 480 |

Process timing ranges overlap at every size. The analytic cases consistently reduced transition calls by one third, with paired timings favoring the update in 6/11 to 9/11 pairs. The finite-difference cases were inconclusive for runtime. The matched cases agreed on the accepted step and objective at every size. The largest verified directional control-gradient error was `1.33e-11`.

A two-stage regression independently condenses the linearized problem, verifies the policy slope by central differences, and checks that the full and half steps fail Armijo while the quarter step passes. It also checks the analytic, joint and finite-difference callback precedence and counts. A SciPy 1.18.1 reference separately condenses each suffix of the local quadratic problem. Its 18 cases cover both analytic and finite-difference Jacobians and six accepted steps at each of one, one half, and one quarter. On GCC, the maximum absolute difference in the result was `3.33e-12`; the largest difference between the condensed and numerically differentiated policy slopes was `5.87e-12`.

Reproduce the timing and condensed-reference checks using the archived source files and shared benchmark object.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_iterative_lqr
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_iterative_lqr.dir/benchmarks/iterative_lqr.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/ilqr-backward-baseline.cpp" -o "$results/ilqr-backward-baseline.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/ilqr-model-baseline.cpp" -o "$results/ilqr-model-baseline.obj"
g++ $harness "$results/ilqr-backward-baseline.obj" "$results/ilqr-model-baseline.obj" "$build/libControlLibrary.a" -o "$results/ilqr-backtracking-baseline.exe"
python "$results/compare_ilqr_backtracking.py" "$results/ilqr-backtracking-baseline.exe" "$build/benchmark_iterative_lqr.exe" "$results/ilqr-backtracking-final-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/ilqr_backtracking_reference.cpp" "$build/libControlLibrary.a" -o "$results/ilqr_backtracking_reference.exe"
python "$results/ilqr_backtracking_reference.py" "$results/ilqr_backtracking_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The backtracking benchmark and all 18 SciPy comparisons passed on MSVC. A separate GCC `-O2` build of `iterative_lqr.cpp` with Eigen assertions enabled passed the iLQR test. The source ZIP contains the internal differentiation header. The 173 previously recorded SciPy comparisons also passed. Raw timings, verification logs and file hashes are indexed in `build/performance/results/ilqr-backtracking-provenance.json`.

### Exact sparse Jacobians in long-horizon iLQR

The backward sweep can exploit exact zeros in the state Jacobian for systems with at least 48 states and no more than one fifth of the entries present. The solver prepares the sparse representations only when a validated trajectory needs a backward pass. Regularization retries on that trajectory can reuse the representations. The open-loop adjoint and the control blocks still use their dense derivatives. The sparse products use all nonzero coefficients returned by the model.

For symmetric value curvature $V$, the state contribution is $A^TVA = (VA)^TA$. After forming $VA$, the solver accumulates the required column tails of this symmetric result rather than multiplying into a full dense result. If the sparse multiplication encounters a nonfinite intermediate before that update, the sweep uses the corresponding dense product. The dense and sparse sweep dispatches put the sparse workspace outside the dense inner loop. [Eigen sparse matrix products](https://libeigen.gitlab.io/eigen/docs-master/group__TutorialSparse.html#TutorialSparse_MatrixProducts)

The new nonlinear workload tracks a planted zero-cost trajectory with dense state curvature, a nonzero state-input cross cost, and quartic control penalties. It checks convergence, objective history, dynamics defects, state and input error, and finite differences of the open-loop control gradient. Local Jacobians have up to five entries per column, while the dense controls add weak long-range couplings. The 120-, 240-, and 360-step problems converge in seven accepted updates. They exercise complete convergence over long horizons in addition to the earlier one-iteration backtracking workloads.

An initial full mixed-product trial gave small local-model speedups and dense-control paired ratios of 0.87× and 0.81×. It was superseded by direct triangular accumulation and separate sweep dispatch. The first direct-triangle trial at 32 states gave paired ratios of 0.96× and 0.92×, which informed the final large-state cutoff.

Separate instrumentation put the baseline backward sweep at 89.70 ms of a 147.03 ms solve for 48 states and 266.02 ms of a 424.05 ms solve for 64 states. The updated backward medians in those instrumented runs were 68.85 ms and 202.75 ms. The differentiation phase includes sparse preparation in the updated build. The phase runs were collected separately from the paired timing runs and quantify where work is spent.

The regression condenses a 48-state quadratic problem with a nonsymmetric weighted shift, asymmetric input channels, and dense cost matrices. Both the analytic and finite-difference Jacobian modes match the batch solution. SciPy 1.18.1 separately condenses 18 time-varying quadratic cases with local, dense, and stage-varying Jacobian support. The archived and updated solver builds passed. Maximum absolute control, objective and gradient differences on the updated builds were `2.43e-16`, `8.89e-16`, and `2.78e-16`. Both compiler suites passed (52/52 GCC and 51/51 MSVC). The MSVC benchmarks passed both long-horizon modes and the earlier backtracking checks. GCC also passed the assertions-enabled iLQR test and all 525 earlier reference cases and batches.

Five final-build alternating process pairs per mode ran on GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed five complete solves. The two large local models favored the update in all five pairs, with identical iteration and callback counts.

| States / inputs / horizon | Baseline / updated median, ms | Paired speedup | Accepted updates | Transition evaluations |
| ---: | ---: | ---: | ---: | ---: |
| 48 / 12 / 240 | 167.1895 / 122.6727 | 1.42× | 7 | 1,920 |
| 64 / 16 / 360 | 437.4833 / 312.6769 | 1.26× | 7 | 2,880 |

The earlier direct-triangle runs, with the same sparse arithmetic at these two sizes, gave 1.04–1.16× at 48 states and 1.20–1.21× at 64. The final separate-process dense controls gave 0.79× and 0.97× at 32 and 64 states, while the preceding dense-control round gave 1.01× at both sizes. The 32-state local control also moved between rounds despite using the dense sweep at the final cutoff.

A separate nine-pair replay alternated solves from the archived and final kernels within one executable. The paired median ratios were 1.09× at 48 local states and 1.30× at 64 local states, with seven and nine faster pairs, respectively. The 32-state local and dense controls were both near 1.0× (1.02× and 1.01×). The 64-state dense control gave 1.17× in that replay. The variation in the dense controls limits the runtime claim to the two measured large local models. The extra sparse data stores up to five entries per state and stage in the local benchmark, alongside the retained dense derivatives.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_iterative_lqr
$results = 'build/performance/results'
python "$results/compare_ilqr_sparse_sweep.py" "$results/ilqr-sparse-sweep-baseline.exe" build/performance/gcc-release-current/benchmark_iterative_lqr.exe "$results/ilqr-sparse-sweep-new-pairs" local
& "$results/run_ilqr_sparse_in_process.ps1"
```

Raw timings, phase profiles, reference scripts, test outputs, and SHA-256 hashes are indexed in `build/performance/results/ilqr-sparse-sweep-provenance.json`.

## PCG fast path for residual norms

Matrix-free PCG now uses a vectorized sum of squares and square root for ordinary finite magnitudes. It falls back to Eigen's scaled `stableNorm()` when the squared norm is nonfinite or is too small to bound accumulated subnormal-square error below machine precision. The fast path is used for the right-hand-side tolerance scale, the explicitly recomputed residual, and the recursive residual estimate. This preserves the existing true-residual convergence check and its extreme-scale fallback.

The regression suite checks identity solves at scales `1e-210`, `1e-100`, `1e100`, and `1e210`, in addition to the existing residual-restart, callback-failure, breakdown, and analytical SPD cases. It also checks the Euclidean norm of 1,024 components of magnitude `1e-155`, whose squared components are subnormal even though their sum is normal. The benchmark uses the matrix-free operator `D * tridiag(-1, 4, -1) * D`, its Jacobi inverse preconditioner, and the manufactured exact solution `x[i] = 1 / D[i]`, where `D[i] = 1 + (i mod 16)`. The symmetrically preconditioned spectrum is bounded in `[0.5, 1.5]` independently of dimension. Each result is checked against the exact vector and a separately recomputed residual, with operator and preconditioner application counts also checked.

Twenty-one alternating GCC Release process pairs compare executables built with the same benchmark source and flags. Each process reports the median of nine batches of five solves. All workloads used the same deterministic operator and converged in 15–17 iterations in both builds.

| Dimension | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --------: | --------------: | -------------: | ---------------------------------------: | -------------: |
| 1,024 | 0.12272 ms | 0.10614 ms | 1.128x | 17/21 |
| 8,192 | 1.03044 ms | 0.95778 ms | 1.100x | 14/21 |
| 32,768 | 4.08090 ms | 3.78526 ms | 1.068x | 16/21 |

The median paired ratios favor the fast path at each dimension. Baseline/current process-median ranges overlap (`0.08474–0.16972/0.08070–0.13372 ms`, `0.82922–1.33574/0.78384–1.22840 ms`, and `3.43824–8.19684/3.02758–4.68274 ms`), so the observed improvement is limited to these matrix-free Jacobi-PCG workloads and dimensions. Application counts and iteration counts were unchanged.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Build the benchmark with `cmake --build build/performance/gcc-release-current --target benchmark_krylov`, then run `build/performance/results/run_krylov_pairs.ps1` and `build/performance/results/summarize_krylov_pairs.ps1`. The matched pre-change executable is `build/performance/results/benchmark_krylov-baseline-matched.exe`; the raw 21-pair record and summary are `build/performance/results/krylov-paired-21-runs.txt` and `build/performance/results/krylov-summary.csv`.

After the norm change, the full GCC Release suite passes 51/51. The modified Krylov library, test, and benchmark targets build and pass in MSVC Release, followed by 50/50 full CTest tests. The independent Python/SciPy 1.18.1 comparison still passes 24 PCG, 16 balanced-reduction, and 20 RTS cases; the maximum PCG true relative residual is `9.82e-12` over at most 16 iterations.

## Direct-block finite-difference linearization

When a timed model map has no analytic Jacobian or joint evaluator, linearization now perturbs reusable state, input, and parameter vectors directly. It writes each finite-difference column into the final state, input, or parameter Jacobian block. The previous path concatenated the operating point, passed three block expressions through a callback that accepts owning vectors, formed one combined dense Jacobian, and copied its column views into three owning result matrices. Callback order, central steps, representable-interval checks, output-dimension checks, and nonfinite-result handling are preserved.

The focused test compares scaled central differences with the analytic state, input, and parameter blocks. It also checks empty input/parameter/output blocks, changing callback output dimensions, and nonfinite perturbation values. The benchmark times `linearize` with analytic, automatic, and central-difference maps on the same nonlinear model family. For all three methods it verifies the complete state/input/parameter Jacobians, nominal dynamics, and nominal output against closed-form analytical expressions.

Twenty-one alternating GCC Release process pairs compare the same benchmark source and deterministic workloads. Each process reports the median of nine batches of five calls. Only the central-difference route changed:

| State / input / parameter / output dimensions | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| ---------------------------------------------: | --------------: | -------------: | ---------------------------------------: | -------------: |
| 4 / 1 / 1 / 2 | 0.00366 ms | 0.00230 ms | 2.017x | 21/21 |
| 16 / 4 / 4 / 8 | 0.01848 ms | 0.01302 ms | 1.638x | 21/21 |
| 64 / 16 / 16 / 32 | 0.17300 ms | 0.14098 ms | 1.238x | 19/21 |

Process-median ranges (baseline/current) are `0.00334–0.00690/0.00140–0.00252 ms`, `0.01628–0.02656/0.00970–0.01498 ms`, and `0.15848–0.21172/0.12654–0.19802 ms`, respectively. The ranges do not overlap at the two smaller sizes and overlap at 64 states. Analytic and automatic-differentiation routes were also timed as controls; they were unchanged and did not show a repeatable improvement, so no timing claim applies to those routes.

For each timed model and output map, the old finite-difference callback materialized state, input, and parameter vectors at the nominal point and for both perturbations of each coordinate. With two maps, the revised route removes `6 + 12(n + m + p)` such vector allocations per linearization: 78 at 4 states, 294 at 16, and 1,158 at 64 for these dimensions. It also removes the two intermediate combined Jacobian allocations, totaling `(n + y)(n + m + p)` doubles per linearization. Result-block storage, callback-returned values, and the number of callback evaluations are unchanged.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Build the current benchmark with `cmake --build build/performance/gcc-release-current --target benchmark_differentiable_models`, then run `build/performance/results/run_differentiable_models_pairs.ps1` and `build/performance/results/summarize_differentiable_models_pairs.ps1`. The matched pre-change executable is `build/performance/results/benchmark_differentiable_models-baseline.exe`; raw records and summary are `build/performance/results/differentiable-models-paired-21-runs.txt` and `build/performance/results/differentiable-models-summary.csv`.

The full GCC Release suite passes 51/51. The modified library, differentiation test, benchmark, and dependent model tests and examples also build and pass in MSVC Release, followed by 50/50 full CTest tests. The MSVC benchmark is an analytical-correctness smoke check; its timings are not compared with GCC. Its output is `build/performance/results/differentiable-models-msvc-release.log`.

## Pole-placement workspace reuse

SISO pole placement now reuses a vector buffer while assembling the controllability matrix and skips the unused final `A^n B` product. Desired characteristic coefficients are built in one pre-sized vector, and Horner evaluation reuses one dense matrix workspace instead of evaluating a fresh product-plus-identity matrix at each pole. The rank check, LU solve, gain formula, pole diagnostic, and returned statuses are unchanged.

The benchmark uses a controllable nilpotent shift with `B = e_n` and distinct real desired poles `-0.1 - 0.07 i` for state dimensions 4, 8, and 12. The controllability matrix has condition number one. Each design must report full rank and place the poles within `1e-6`; the 12-state measured pole error is `1.51e-7`. The same executable also checks 100,000-sample saturated/reversing PID, MRAC, and sliding-mode sequences against independent recurrences or closed-form references. The default executable reports single-process timings for those update sequences, but the paired comparison isolates pole placement; no speed claim is made for PID, MRAC, or sliding mode.

Twenty-one alternating GCC Release process pairs used the same deterministic workloads and executable source. Each process reports the median of nine batches of five designs. The reported timing covers complete SISO pole-placement calls, including controllability SVD, coefficient construction, Ackermann solve, and achieved-pole calculation.

| States | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| -----: | --------------: | -------------: | ---------------------------------------: | -------------: |
| 4 | 0.00376 ms | 0.00316 ms | 1.182x | 21/21 |
| 8 | 0.01326 ms | 0.01060 ms | 1.264x | 21/21 |
| 12 | 0.02766 ms | 0.02278 ms | 1.209x | 20/21 |

Baseline/current process-median ranges are `0.00362–0.00582/0.00304–0.00350 ms`, `0.01288–0.02078/0.01016–0.01136 ms`, and `0.02472–0.04028/0.02216–0.03304 ms`. The ranges separate at 4 and 8 states and overlap at 12. The paired median favors the updated implementation at each measured dimension; the claim is limited to this fixture and host.

The MRAC reference propagation also uses `expm1(pole * sample_time)` to retain the input integral at very small sample times. A regression test checks the `1e-20` sample-time limit against the first-order reference response; the previous `exp(z) - 1` expression rounded this contribution to zero. This change is for numerical accuracy; no MRAC timing claim is made.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Build the benchmark with `cmake --build build/performance/gcc-release-current --target benchmark_controllers`, then run `build/performance/results/run_controllers_pairs.ps1` and `build/performance/results/summarize_controllers_pairs.ps1`. The runner invokes each executable with `--pole-placement`, isolating the timed design workload. The matched pre-change executable is `build/performance/results/benchmark_controllers-baseline-matched.exe`; raw measurements and summary are `build/performance/results/controllers-paired-21-runs.txt` and `build/performance/results/controllers-summary.csv`.

The higher-order pole-placement regression and small-step MRAC test pass in GCC and MSVC Release. The full suites pass 51/51 and 50/50, respectively. The full controller benchmark smoke output is `build/performance/results/controllers-msvc-release.log`; MSVC timings are not compared with GCC.

## Reused perturbation vectors in nonlinear linearization

`linearize(const NonlinearContinuousSystem&, ...)` now copies the nominal state and input into one reusable perturbation vector each. Each central-difference coordinate updates the relevant entry, evaluates the positive and negative perturbations, and restores the nominal value. The former loop copied the full state or input vector twice for every coordinate. Finite-difference step sizes, plus/minus callback arguments, Jacobian columns, and public results remain the same.

The regression adds a two-state, two-input nonlinear fixture with coupled state and input terms, then checks every `A`, `B`, `C`, and `D` entry against analytical derivatives. It also checks the unforced, zero-output case and its empty matrix shapes. The deterministic benchmark uses the same class of smooth nonlinear dynamics and measurements at 4/1/2, 16/4/8, and 64/16/32 state/input/output dimensions. It checks all four Jacobian blocks, state drift, and output offset against closed-form references before timing.

Twenty-one alternating GCC Release process pairs compare the same executable source. Each process reports the median of nine batches of five linearizations.

| States | Inputs | Outputs | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| -----: | ------: | ------: | --------------: | -------------: | ---------------------------------------: | -------------: |
| 4 | 1 | 2 | 0.00124 ms | 0.00104 ms | 1.196x | 19/21 |
| 16 | 4 | 8 | 0.00742 ms | 0.00634 ms | 1.155x | 20/21 |
| 64 | 16 | 32 | 0.10344 ms | 0.09756 ms | 1.044x | 17/21 |

Baseline/current process-median ranges overlap at each dimension: `0.00118–0.00158/0.00100–0.00174 ms`, `0.00702–0.01136/0.00606–0.00984 ms`, and `0.09330–0.11724/0.09094–0.11880 ms`. The paired median favors the reused-vector path for these fixtures, while the overlapping ranges limit the runtime claim to these dimensions and this host. The code removes `2(n + m) - 2` dynamic perturbation-vector copy allocations per call: 8, 38, and 158 at the measured sizes.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Build with `cmake --build build/performance/gcc-release-current --target benchmark_nonlinear_modeling`, then run `build/performance/results/run_nonlinear_modeling_pairs.ps1` and `build/performance/results/summarize_nonlinear_modeling_pairs.ps1`. The matched pre-change executable is `build/performance/results/benchmark_nonlinear_modeling-baseline.exe`; raw measurements and summary are `build/performance/results/nonlinear-modeling-paired-21-runs.txt` and `build/performance/results/nonlinear-modeling-summary.csv`.

The expanded nonlinear-modeling regression and benchmark pass in GCC and MSVC Release. Full CTest passes 51/51 in GCC and 50/50 in MSVC. The MSVC smoke output is `build/performance/results/nonlinear-modeling-msvc-release.log`; MSVC timings are not compared with GCC.

## Analysis baseline profile

The analysis benchmark uses a nilpotent shift with `A(i,i+1)=1`, `B=e_n`, `C=e_1^T`, and `D=0.15`. Its controllability matrix is a reversed identity, its observability matrix is identity, and both ranks are exactly n. For 16 frequencies from 1.2 to 2.25 rad/s, the continuous and discrete transfer responses are checked against `D + (jω)^(-n)` and `D + exp(-jωT_s n)`. This fixture isolates the dense rank and shifted-system solves; it does not represent every state-space realization.

Eleven GCC Release processes measured the current implementation. Each timing is the median of nine batches of eight calls. Matrix construction and rank checks include their output allocations; each frequency-response call is one batch of 16 continuous plus 16 discrete frequencies.

| Operation | States | Median per call | Process-median range |
| --------- | -----: | --------------: | -------------------: |
| Controllability matrix | 4 | 0.0001375 ms | 0.0000625–0.0001875 ms |
| Controllability matrix | 16 | 0.0010875 ms | 0.000775–0.002075 ms |
| Controllability matrix | 64 | 0.0399125 ms | 0.0328–0.0681125 ms |
| Observability matrix | 4 | 0.0001625 ms | 0.0001–0.0002625 ms |
| Observability matrix | 16 | 0.0019875 ms | 0.0015125–0.0035875 ms |
| Observability matrix | 64 | 0.0569 ms | 0.044675–0.0944375 ms |
| Controllability and observability ranks | 4 | 0.0008375 ms | 0.0005875–0.0014375 ms |
| Controllability and observability ranks | 16 | 0.005475 ms | 0.0043625–0.0107625 ms |
| Controllability and observability ranks | 64 | 0.12815 ms | 0.0822625–0.3111125 ms |
| Continuous and discrete frequency-response batch | 4 | 0.03185 ms | 0.0282875–0.0731625 ms |
| Continuous and discrete frequency-response batch | 16 | 0.30915 ms | 0.2783125–0.5899875 ms |
| Continuous and discrete frequency-response batch | 64 | 14.4919125 ms | 12.061425–23.8891875 ms |

This baseline profile did not change the analysis kernels. Controllability and observability construction already writes adjacent powers directly into the result matrix. Frequency response retains full-pivot LU to detect singular or numerically rank-deficient shifts; the batch API reuses factorization storage but recomputes the numerical factorization at every frequency. Rank calculation retains its robust SVD until a benchmarked replacement meets the same rank-boundary tests.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Build with `cmake --build build/performance/gcc-release-current --target benchmark_analysis`, then run `build/performance/results/run_analysis_baseline.ps1` and `build/performance/results/summarize_analysis_baseline.ps1`. The 11-process records and summary are `build/performance/results/analysis-baseline-11-runs.txt` and `build/performance/results/analysis-baseline-summary.csv`.

The analysis benchmark builds and passes its references in GCC and MSVC Release. The MSVC smoke output is `build/performance/results/analysis-msvc-release.log`; MSVC timings are not compared with GCC. Full test suites pass 51/51 in GCC and 50/50 in MSVC.

## Reusable MIMO frequency-response batches

The public `frequency_response(model, angular_frequencies)` overload evaluates a continuous or discrete model at a vector of frequencies and returns transfer matrices in the same order. It converts the model matrices once, then reuses the shifted-state matrix and `FullPivLU` storage across the batch. The shifted matrix changes at every frequency, so the numerical factorization is recomputed for each response. The scalar overload keeps its existing input and output types and uses the same workspace kernel for one frequency.

The MIMO timing workload uses a stable, upper-triangular but nonnormal state matrix, two inputs, three outputs, and sixteen frequencies. The reference solves each upper-triangular system by backward substitution and checks every transfer matrix before timing. Two warmups precede nine alternating scalar/batch timing pairs per process; seven processes were measured. Timing includes response result storage and excludes reference validation.

| States | Scalar median | Batch median | Median paired scalar/batch ratio | Processes favoring batch |
| -----: | ------------: | -----------: | -------------------------------: | -----------------------: |
| 4 | 0.0146 ms | 0.0098 ms | 1.520x | 7/7 |
| 16 | 0.1542 ms | 0.1387 ms | 1.087x | 7/7 |
| 64 | 6.4580 ms | 5.3390 ms | 1.205x | 7/7 |

The scalar and batch process ranges overlap at each size: `0.0131–0.0252/0.0092–0.0157 ms`, `0.1387–0.2162/0.1278–0.1923 ms`, and `6.3721–7.3015/5.2417–6.0808 ms`, respectively. All seven process-level paired ratios favor the batch overload, but overlapping ranges limit the claim to these matched batches and this host. The state-space tests compare nonnormal MIMO responses with an independent triangular solve and check scalar/batch equality, empty batches, exact singularity, finite near-resonance responses, nonfinite frequencies, and overflow. The discrete batch test also checks periodic frequency evaluation.

The profile used GCC 16.2.0, Eigen 3.4.1, Ninja, Windows x64, Release, and an AMD Ryzen 7 8840HS. Rebuild `test_modeling`, `benchmark_analysis`, and `example_frequency_response_batch`, then run `build/performance/results/run_mimo_response_workspace_profiles.ps1` and `python build/performance/results/summarize_mimo_response_workspace_profiles.py`. The raw records, summary, and source/executable hashes are in `build/performance/results/mimo-response-workspace-7-processes.txt`, `build/performance/results/mimo-response-workspace-summary.txt`, and `build/performance/results/mimo-response-batch-provenance.json`. The example prints a checked gain-magnitude sweep for a small nonnormal plant. The test, example, and MIMO benchmark correctness checks also pass under MSVC Release; output is `build/performance/results/mimo-response-workspace-msvc-release.txt`. Full CTest passes 52/52 in GCC and 51/51 in MSVC. No cross-compiler timing claim is made.

## Near-resonance frequency-response batch profile

The near-resonance workload is a continuous 2-state oscillator with damping `1e-8`, natural frequency `2.3 rad/s`, identity input/output matrices, and zero direct feedthrough. Sixteen sample frequencies span ten damping widths on either side of the natural frequency. The exact transfer matrix is

\[
H(j\omega)=\frac{1}{(\delta+j\omega)^2+\omega_0^2}
\begin{bmatrix}
\delta+j\omega & -\omega_0\\
\omega_0 & \delta+j\omega
\end{bmatrix},
\]

where `delta` is the damping and `omega0` is the natural frequency. This analytic inverse provides an independent forward-error reference. The benchmark also checks the scaled solve residual `||M X - I|| / (||M|| ||X|| + ||I||)` separately, with a limit of `2e-14`; the response forward-error limit is `2e-8` relative. All sample points remain above the LU singularity threshold and produce finite responses.

Seven GCC Release processes compare sixteen scalar calls with one batch call. Each route is warmed twice, then measured in nine alternating within-process pairs.

| State dimension | Scalar median | Batch median | Median paired scalar/batch ratio | Processes favoring batch |
| --------------: | ------------: | -----------: | -------------------------------: | -----------------------: |
| 2 | 0.0093 ms | 0.0056 ms | 1.745x | 7/7 |

The scalar process range was `0.0087–0.0174 ms`; the batch range was `0.0051–0.0092 ms`. The paired gain applies to this 16-frequency, two-input/two-output near-resonance sweep. It does not characterize larger resonant systems or other damping ratios. Reproduce it with `build/performance/results/run_near_resonance_response_profiles.ps1` and `python build/performance/results/summarize_near_resonance_response_profiles.py`. Raw measurements, summary, and provenance are `build/performance/results/near-resonance-response-7-processes.txt`, `build/performance/results/near-resonance-response-summary.txt`, and `build/performance/results/near-resonance-response-provenance.json`. MSVC Release passed the same analytical and residual checks; its smoke output is `build/performance/results/near-resonance-response-msvc-release.txt`, without cross-compiler timing claims.

## Schur reuse for dense resonant frequency sweeps

The continuous and discrete batch overloads can now use a single complex Schur reduction. The unitary similarity $A U=U T$ gives a triangular solve with $zI-T$ and projected ports $U^*B$ and $CU$ at each frequency. The implementation checks the reduction residual and orthogonality before using the basis. An exactly upper-triangular state matrix can reuse its structure directly. Batches require at least eight states, 16 points, and nonempty ports to try the reduction. Small batches and scalar evaluation use an original-coordinate full-pivot solve. This approach follows the use of a shared orthogonal reduction for frequency sweeps, with a triangular form in this implementation. [Laub, Efficient Multivariable Frequency Response Computations](https://doi.org/10.1109/TAC.1981.1102602)

A back-substitution on absolute triangular coefficients bounds the shifted system's inverse infinity norm in exact arithmetic. The implementation uses this bound and the measured reduction defects with a floating-point safety allowance to screen each shift. Points with a loose bound, an extreme scale, or a nonfinite intermediate result use the original-coordinate full-pivot solve. This screening also avoids interpreting a poorly conditioned Schur shift as a resolved pole. Tests cover rectangular and empty ports and confirm that discrete angle validation precedes every shifted solve in the batch.

The benchmark uses dense realizations of nonnormal two-state oscillator blocks mixed by a Sylvester–Hadamard matrix. Dyadic coefficients preserve the benchmark poles and port transformations in binary64, and the reference evaluates each modal response from its factored two-by-two determinant. The continuous sweep uses both signs of frequency near the modal peaks. The discrete sweep samples near conjugate poles just inside the unit circle. Numerical tests check signed and repeated frequencies, dense rectangular responses against the modal reference, equality with the scalar solve at a very near pole, and singular shifts with nonempty and empty ports.

An independent SciPy 1.18.1 reference compares 648 complex responses over 24 dense batches, with continuous and discrete realizations, mixed port sizes, and several damping scales. The maximum scaled error for shifts with condition number below $10^8$ was `1.05e-10` across the GCC and MSVC checks. The worst scaled error overall was `2.46e-6` at a shift with condition number about `3.74e10`. Every one of the 32 shifts with condition number above $10^9$ matched the archived original-coordinate solver exactly on the same GCC build. The larger numerical difference there was between the two independent LU implementations.

A trial with real Schur followed by local conversion of two-state blocks had paired speedups of 1.04× to 1.15× over the complex Schur implementation on the three continuous workloads. Its closely clustered discrete case took about 2.8 times as long as the complex Schur implementation and gave the same responses as the original-coordinate solver. The retained implementation uses complex Schur for both domains.

The paired measurements used the same benchmark object with the archived per-frequency LU kernel and the updated library. Each of two rounds ran 11 alternating process pairs on GCC 16.2.0 Release (`-O3 -DNDEBUG`), Eigen 3.4.1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process warmed up twice and timed nine batch calls. These times include decomposition setup and public input validation. The oracle checks run outside the timed interval.

| Domain | States / inputs / outputs / frequencies | Previous median, ms | Updated median, ms | First paired speedup | Repeat paired speedup | Faster pairs, first / repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuous | 16 / 3 / 4 / 32 | 0.4362 | 0.2258 | 1.56× | 1.16× | 10/11 / 9/11 |
| Continuous | 32 / 6 / 8 / 64 | 6.0374 | 2.4859 | 2.05× | 1.66× | 11/11 / 10/11 |
| Continuous | 64 / 8 / 12 / 128 | 58.9407 | 34.4778 | 1.78× | 1.58× | 11/11 / 10/11 |
| Discrete | 64 / 8 / 12 / 128 | 61.8404 | 33.1951 | 1.87× | 1.83× | 11/11 / 10/11 |

Process times varied between rounds. For the 64-state discrete case, the second-round medians were 61.3779 ms and 33.0067 ms, and the range of process medians was 59.9380–131.7595 ms and 31.7388–137.6767 ms for the previous and updated versions, respectively. All shifts in the four timed benchmarks took the Schur path in the instrumented build. The maximum scaled modal reference error across those cases was `2.33e-10` with the update and `1.21e-11` with the archived implementation. Both were within the benchmark's `2e-8` tolerance.

Reproduce the pairing and SciPy checks using the archived source and shared benchmark object.

```powershell
cmake --build build/performance/gcc-release-current --config Release --target benchmark_analysis
$build = 'build/performance/gcc-release-current'
$results = 'build/performance/results'
$eigen = 'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
$harness = "$build/CMakeFiles/benchmark_analysis.dir/benchmarks/analysis.cpp.obj"
g++ -O3 -DNDEBUG -Iinclude -Isrc -isystem $eigen -c "$results/frequency-schur-baseline.cpp" -o "$results/frequency-schur-baseline.obj"
g++ $harness "$results/frequency-schur-baseline.obj" "$build/libControlLibrary.a" -o "$results/frequency-schur-baseline.exe"
python "$results/compare_frequency_schur.py" "$results/frequency-schur-baseline.exe" "$build/benchmark_analysis.exe" "$results/frequency-complex-final-pairs"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/frequency_schur_reference.cpp" "$build/libControlLibrary.a" -o "$results/frequency_schur_reference.exe"
g++ -O3 -DNDEBUG -Iinclude -isystem $eigen "$results/frequency_schur_reference.cpp" "$results/frequency-schur-baseline.obj" "$build/libControlLibrary.a" -o "$results/frequency_schur_baseline_reference.exe"
python "$results/frequency_schur_reference.py" "$results/frequency_schur_reference.exe" "$results/frequency_schur_baseline_reference.exe"
```

Full Release builds and CTest passed on GCC 16.2.0 (52/52) and MSVC 19.50.35721 (51/51). The dense resonance benchmarks passed their reference checks on MSVC. A separate GCC `-O2` build of `analysis.cpp` with Eigen assertions enabled passed the modeling test. The source ZIP contains the shared resonance fixture, and the previous 215 independent SciPy cases passed again. Raw timings, verification logs and file hashes are indexed in `build/performance/results/frequency-schur-provenance.json`.

## Reused RK4 intermediate state

The classical RK4 step now allocates one intermediate state vector and updates it for the second, third, and fourth stages. The former implementation materialized a new state-vector expression for each of those three callback calls. The stage equations and callback inputs are unchanged. Each sampled feedback interval invokes RK4 once while holding the sample input.

The benchmark runs 512 sampled feedback intervals for stable linear plants with state/input/output dimensions 4/128/2, 16/4/2, and 64/16/2 under deterministic full-state feedback. The public sampled simulator records each state, measurement, estimate, and input. An independent exact-ZOH recurrence checks every sample and the terminal state; normalized trajectory error must stay below `2e-9`. Twenty-one alternating GCC Release process pairs use the same deterministic workloads. Each process reports the median of nine batches of three simulations.

| States / inputs | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --------------: | --------------: | -------------: | ---------------------------------------: | -------------: |
| 4 / 128 | 0.87393 ms | 0.81070 ms | 1.054x | 14/21 |
| 16 / 4 | 0.61613 ms | 0.51497 ms | 1.067x | 14/21 |
| 64 / 16 | 2.20103 ms | 2.29030 ms | 1.062x | 12/21 |

Baseline/current process-median ranges are `0.73717–1.24510/0.69587–1.07890 ms`, `0.44770–1.10467/0.41920–0.70967 ms`, and `1.86863–3.16917/1.88077–2.94183 ms`. The ranges overlap and the updated version wins only 12–14 of 21 pairs; no broad speedup claim is made. The workspace change is retained for its explicit allocation reduction: it removes two temporary state-vector allocations per RK4 step, or 1,024 per 512-sample simulation.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Build with `cmake --build build/performance/gcc-release-current --target benchmark_sampled_simulation`, then run `build/performance/results/run_sampled_rk4_pairs.ps1` and `build/performance/results/summarize_sampled_rk4_pairs.ps1`. The matched pre-change executable is `build/performance/results/benchmark_sampled_simulation-rk4-baseline.exe`; raw measurements and summary are `build/performance/results/sampled-rk4-paired-21-runs.txt` and `build/performance/results/sampled-rk4-summary.csv`.

## Avoided preceding-input copy in sampled feedback

For samples after the first, the sampled simulator now reads the preceding input from the previous `FeedbackSample`, which is already retained in the reserved trajectory. It no longer copies that vector back into a separate `previous` workspace after every step. When a nonempty preceding input is supplied, the simulator also reads it directly on the first step instead of making an initial copy.

The same exact-ZOH benchmark used for RK4 checks all state, measurement, estimate, input, and terminal values. Twenty-one paired GCC Release processes use the same compiler, build, and fixtures; each records the median of nine batches of three simulations.

| States / inputs | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --------------: | --------------: | -------------: | ---------------------------------------: | -------------: |
| 4 / 128 | 0.80280 ms | 0.82787 ms | 1.021x | 14/21 |
| 16 / 4 | 0.48823 ms | 0.45957 ms | 1.027x | 12/21 |
| 64 / 16 | 2.32997 ms | 2.21030 ms | 1.037x | 13/21 |

The process ranges overlap broadly: `0.69237–1.20327/0.67700–1.28517 ms`, `0.41410–1.08437/0.41670–0.76023 ms`, and `1.74280–3.11153/1.68493–2.95680 ms`, respectively. These results do not support a runtime speedup claim. With the supplied nonempty preceding input, the copy reduction is `513 * input_dimension` doubles per simulation: 65,664 doubles at 4 states, 2,052 at 16 states, and 8,208 at 64 states. It also removes one vector copy allocation per simulation.

This comparison used `build/performance/results/benchmark_sampled_simulation-baseline-matched.exe`, built with the RK4 workspace change but before the preceding-input copy removal. Rebuild the benchmark and run `build/performance/results/run_sampled_simulation_pairs.ps1` and `build/performance/results/summarize_sampled_simulation_pairs.ps1`. Raw measurements and the CSV summary are `build/performance/results/sampled-simulation-paired-21-runs.txt` and `build/performance/results/sampled-simulation-summary.csv`.

The RK4 and preceding-input paths pass `test_modeling` and `test_optimization` in GCC and MSVC Release. The 512-sample benchmark passes its analytical trajectory checks in both configurations. Full CTest passes 51/51 in GCC and 50/50 in MSVC. The MSVC smoke output is `build/performance/results/sampled-simulation-msvc-release.log`.

## Interconnection baseline profile

The interconnection benchmark combines pairs of dense two-input/two-output subsystems. Each subsystem pair has four, sixteen, or sixty-four total states. It times continuous and discrete cascade, parallel sum, and negative feedback with both direct-feedthrough and strictly proper controllers. Every output is checked against independently evaluated state-transition and output equations; all fixtures use a nonsingular feedback loop.

Eleven GCC Release processes measured the current implementation. Each process reports the median of nine batches of five connection calls. These values are baselines only; no production interconnection code was changed.

| Connection | Domain | 4 states | 16 states | 64 states |
| ---------- | ------ | -------: | --------: | --------: |
| Cascade | Continuous | 0.00110 ms | 0.00190 ms | 0.03070 ms |
| Parallel sum | Continuous | 0.00052 ms | 0.00120 ms | 0.02712 ms |
| Negative feedback, direct feedthrough | Continuous | 0.00186 ms | 0.00434 ms | 0.03864 ms |
| Negative feedback, strict controller | Continuous | 0.00058 ms | 0.00174 ms | 0.03236 ms |
| Cascade | Discrete | 0.00084 ms | 0.00196 ms | 0.03074 ms |
| Parallel sum | Discrete | 0.00046 ms | 0.00116 ms | 0.02430 ms |
| Negative feedback, direct feedthrough | Discrete | 0.00240 ms | 0.00442 ms | 0.03362 ms |
| Negative feedback, strict controller | Discrete | 0.00064 ms | 0.00180 ms | 0.03254 ms |

At 64 states the process ranges are broad: continuous cascade `0.01866–0.03538 ms`, parallel sum `0.01684–0.02888 ms`, direct feedback `0.02342–0.04382 ms`, and strict feedback `0.01936–0.03702 ms`; discrete ranges are recorded in the summary CSV. No change was selected. The pair operations already assemble their dense blocks directly, and direct-feedthrough feedback factors its small 2-by-2 algebraic loop once. Larger subsystem ports and repeated multi-block composition are the next evidence needed to determine whether a new composition path would outperform these pair operations.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Build with `cmake --build build/performance/gcc-release-current --target benchmark_interconnections`, then run `build/performance/results/run_interconnections_baseline.ps1` and `build/performance/results/summarize_interconnections_baseline.ps1`. The 11-process raw record and summary are `build/performance/results/interconnections-baseline-11-runs.txt` and `build/performance/results/interconnections-baseline-summary.csv`.

## Reused callback vectors in multiple shooting

The multiple-shooting initial-guess loop now reuses its input vector. The objective callback reuses state and input vectors across stages, and the constraint callback reuses a `TimedOperatingPoint` with fixed state, input, and parameter storage across defect and path-constraint evaluations. The objective values, defects, Jacobian blocks, path callbacks, and solver stopping behavior are unchanged.

The new `callback_workspace_values` test uses a two-interval supplied guess and zero SQP iterations to check the time, state, and input delivered to stage and dynamics callbacks at every interval, plus the terminal state. Existing tests continue to check equality defects, active path constraints, nonfinite trial rejection, and warm-start persistence.

Seven alternating GCC Release process pairs compare the same LQ, constrained nonlinear, and nonlinear MPC benchmark source. Each process performs the benchmark’s two warmups and nine timed solves or sequences. Paired process medians show no repeatable runtime gain:

| Workload | Horizon / nodes | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| -------- | --------------: | --------------: | -------------: | ---------------------------------------: | -------------: |
| LQ multiple shooting | 10 | 4.7477 ms | 4.8184 ms | 0.851x | 3/7 |
| LQ multiple shooting | 20 | 17.9725 ms | 17.9283 ms | 0.903x | 3/7 |
| LQ multiple shooting | 40 | 78.2163 ms | 77.2842 ms | 1.023x | 5/7 |
| Constrained nonlinear shooting | 11 nodes | 7.9190 ms | 8.0918 ms | 1.007x | 4/7 |
| Constrained nonlinear shooting | 21 nodes | 32.1839 ms | 31.3033 ms | 1.035x | 5/7 |
| Constrained nonlinear shooting | 41 nodes | 183.5046 ms | 186.1855 ms | 1.019x | 4/7 |

The process ranges overlap for every case, and the updated version wins only 3–5 of seven pairs. The change is retained for the explicit allocation reduction: per objective callback it removes `2(horizon - 1)` stage state/input vector allocations. Per constraint callback with zero model parameters, it removes `4 * horizon - 2` local and operating-point vector copies; initial rollout saves `horizon - 1` input-vector allocations with either a zero or supplied control guess. These counts do not establish faster runtime, so the report makes no speedup claim.

The profile used GCC 16.2.0, Eigen 3.4.1, CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Rebuild `benchmark_multiple_shooting` with `cmake --build build/performance/gcc-release-current --target benchmark_multiple_shooting`, then run `build/performance/results/run_multiple_shooting_workspace_pairs.ps1` and `build/performance/results/summarize_multiple_shooting_workspace_pairs.ps1`. The saved pre-change executable is `build/performance/results/benchmark_multiple_shooting-pre-callback-workspace.exe`; raw measurements and summary are `build/performance/results/multiple-shooting-workspace-paired-7-runs.txt` and `build/performance/results/multiple-shooting-workspace-summary.csv`. The source and executable hashes are recorded in `build/performance/results/multiple-shooting-workspace-provenance.json`.

## Endpoint-only Jacobian probes for nonlinear boundary-value problems

Each finite-difference probe uses the final state to evaluate the boundary residual. The boundary-value solver now calls the endpoint-only Dormand–Prince integrator for these probes. It uses the same adaptive stepper and requested time grid. The initial shot and the line-search trials still collect full trajectories so that the retained shot can be returned with its history from the original integration.

The nonlinear benchmark couples pairs of logistic states through a linear coordinate transformation and couples the boundary residuals through their neighboring initial states and local quadratic terms. It solves over `[0.25, 1.5]` from two deterministic initial guesses, with 8, 16, and 24 states. The three requested time grids include both endpoints and are supplied in reverse order. The boundary residual tolerance is `1e-8` in the infinity norm. The integration uses absolute and relative tolerances of `1e-11` and `1e-10`. Every requested time must appear exactly in the returned trajectory. Its state is compared with the analytical logistic solution in the coupled coordinates, with a maximum permitted absolute component error of `2e-8`.

Fifteen alternating process pairs ran the same benchmark source and used the same deterministic workloads. Each process performed two warmups and five timed solves per case. Reference checks and output formatting were outside the timed interval. The comparison used GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS.

| States / samples | Initial guess | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| ---------------- | ------------- | --------------: | -------------: | ---------------------------------------: | -------------: |
| 8 / 129 | 1 | 3.4946 ms | 2.9441 ms | 1.200x | 14/15 |
| 8 / 129 | 2 | 3.4698 ms | 2.9998 ms | 1.158x | 12/15 |
| 16 / 257 | 1 | 17.0654 ms | 14.5212 ms | 1.169x | 13/15 |
| 16 / 257 | 2 | 16.4503 ms | 14.7973 ms | 1.142x | 14/15 |
| 24 / 513 | 1 | 58.4015 ms | 55.0054 ms | 1.090x | 13/15 |
| 24 / 513 | 2 | 60.1348 ms | 56.6976 ms | 1.091x | 11/15 |

The process ranges overlap at each size and initial guess, with individual process medians as high as 93.99 ms for the baseline and 88.47 ms for the updated solver. The median paired reductions in solve time range from 8% to 17%. Both binaries reported the same four Newton iterations, right-hand-side and boundary callback counts, accepted steps of the retained shot, and sampled trajectory errors for every case. The largest sampled state error was `3.73e-13`. At these dimensions, the probes omit at least 8,256, 32,896, and 98,496 time/state history entries per solve, calculated from the number of successful finite-difference probes and the number of requested times per integration. Four linear cases also passed the analytical checks in both binaries and showed the same integration and Newton step counts.

The regression tests force one probe to fail in the model callback and check that the other probe supplies a valid one-sided derivative. A second solve makes both probes fail and checks that the solver reports numerical failure while returning the original valid shot. The tests also check preserved sample times supplied out of order and with duplicates. The tests pass with the archived kernel, confirming that they protect existing behavior. The API documentation now identifies the infinity norm already used for the residual tolerance.

Build the benchmark with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_boundary_value` and run each build with `--nonlinear`. The pre-change source and executable are saved as `build/performance/results/bvp-endpoint-baseline.cpp` and `build/performance/results/bvp-endpoint-baseline.exe`. The pairing script, raw timings, and full ranges are recorded in `build/performance/results/run_bvp_endpoint_pairs.py`, `build/performance/results/bvp-endpoint-pairs.txt`, and `build/performance/results/bvp-endpoint-summary.csv`.

The full Release suites passed on GCC (52/52) and MSVC (51/51). MSVC passed both benchmark correctness modes. A separate GCC `-O2` build of the boundary-value solver and ODE integrator with Eigen assertions enabled passed the boundary-value and ODE tests. All 561 existing SciPy 1.18.1 reference cases and batches passed after relinking against the updated library. Source, binary, and verification artifact hashes are recorded in `build/performance/results/bvp-endpoint-provenance.json`.

## Wide-port state-space interconnections

The cascade and parallel-sum builders now zero only the structural zero blocks in the state matrix. Cascade products write directly into the destination blocks. The inputs have already been checked for finite coefficients and consistent dimensions, so the builders check the arithmetic results for nonfinite values. In negative feedback, a plant with zero direct feedthrough has zero controller-state and reference terms in the plant output. The controller's state matrix can therefore be copied without multiplying it by an output correction, and the controller's reference-input block can be set directly to zero. At 128 controller states, 25 plant outputs, and 48 plant inputs, this skips two dense products with a combined 563,200 scalar product terms.

The scalar direct-feedback case solves the plant-state output term from `(1 + Dp Dc) y = Cp xp`. In one regression, `Dp = 1e160`, `Dc = 1`, `Cp = 2` and `Bc = 1e160`. The previous subtraction returned zero for the output term. A direct division gives approximately `2e-160`, which produces a controller-state coefficient of approximately two. The scalar assembly also chooses the multiplication and division order for the plant-state input coefficient. Two analytical fixtures produce `-2^1022`. Multiplying `Dc Cp` first would overflow in one fixture, and dividing `Dc` by the loop denominator first would overflow in the other. The tests compare the coefficients in scaled coordinates. Other regressions check a cascade with an empty internal port and overflow in each of the four computed cascade blocks and in the parallel feedthrough sum.

The wide-port benchmark uses 48, 128, and 256 total states in two-model connections, with plant input/output dimensions 8/5, 24/13, and 48/25. The corresponding cascades with a third subsystem have 72, 192, and 384 states. Each constructed connection is checked against the individual state and output equations with a scaled error tolerance of `2e-12` for two-model cascade and parallel sum and `4e-12` for feedback and three-stage cascade. The feedback check uses an independent output-space factorization and verifies the recovered plant output from the original equations. The narrow-port controls cover both time domains and both controller feedthrough configurations.

Fifteen alternating process pairs used GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), CMake 4.1.1-msvc1, Ninja, Windows x64, and an AMD Ryzen 7 8840HS. Each process performs two warmups and reports the median of nine batches of five calls. Only construction of the connected system is timed. The benchmark checks the model and computes a checksum after each batch.

| Workload | States | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cascade | 48 | 0.01258 ms | 0.01020 ms | 1.233x | 11/15 |
| Cascade | 128 | 0.08322 ms | 0.08854 ms | 0.952x | 5/15 |
| Cascade | 256 | 0.30178 ms | 0.31118 ms | 0.994x | 7/15 |
| Parallel sum | 128 | 0.06630 ms | 0.05562 ms | 1.159x | 10/15 |
| Parallel sum | 256 | 0.19500 ms | 0.18706 ms | 1.042x | 9/15 |
| Strict-plant feedback | 128 | 0.09650 ms | 0.08768 ms | 1.129x | 9/15 |
| Strict-plant feedback | 256 | 0.47442 ms | 0.41332 ms | 1.176x | 11/15 |
| Three-stage cascade | 72 | 0.03582 ms | 0.03204 ms | 1.149x | 11/15 |
| Three-stage cascade | 192 | 0.24296 ms | 0.21846 ms | 1.089x | 10/15 |
| Three-stage cascade | 384 | 1.00922 ms | 0.91540 ms | 1.054x | 9/15 |

The process ranges overlap at every size. The 48-state cascade and the 256-state strict-plant feedback case had paired median time reductions of 19% and 15%, respectively, and each was faster in 11 of 15 pairs. The larger pair cascades produced mixed timing results. The 256-state direct-feedthrough control gave a paired ratio of 0.963x, with process ranges of 0.656–1.144 ms at baseline and 0.653–1.098 ms after the change. The measured effects are workload-specific. For a cascade of state sizes `n1` and `n2`, the assembly zeros only `n1*n2` state-matrix entries and excludes the copied state, input, and output blocks from its finiteness checks. Parallel sum excludes the entire state, input, and output matrices from that second scan.

The archived MIMO path lost a strongly attenuated output term by subtraction. In the coupled two-port case with `Dc = [[1,1],[1,-1]]` and `Dp = 2^59 Dc`, the normalized plant-state output and the resulting controller-state coefficient were both zero. Their analytical normalized values are approximately one, and the normalized residual of the archived output-space equation is one. See `build/performance/results/interconnections_mimo_limit.cpp` and `build/performance/results/interconnections-wide-mimo-limit.log` for the archived discrepancy and the MIMO refinement section below for its verification.

Build with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_interconnections` and run the executable with `--wide`. The baseline source and matched executable are saved as `build/performance/results/interconnections-wide-baseline.cpp` and `build/performance/results/interconnections-wide-baseline.exe`. The pairing script, raw timings, and full ranges are `build/performance/results/run_interconnections_wide_pairs.py`, `build/performance/results/interconnections-wide-pairs.txt`, and `build/performance/results/interconnections-wide-summary.csv`.

The GCC and MSVC Release suites passed 52/52 and 51/51. Both compiler builds also passed the 25-case exact rational scalar reference, including negative loop denominators, strongly attenuated outputs, and arithmetic range stress. A separate GCC `-O2` build with Eigen assertions enabled passed the interconnection tests. The 561 existing SciPy reference cases and batches passed after relinking with the updated library.

## Coupled explicit and online MPC benchmark

The `--coupled-mpc` mode of `benchmark_cross_domain_methods` compares the two public controller implementations on the same dense two-state, two-input problem. The initial states form a 25-by-25 grid from `-6` to `6` in each coordinate, with step `0.5`. The two horizons are two and three. The two input channels have limits of `[-0.5, 0.5]` and `[-0.4, 0.4]`. Constructing each controller is timed separately. Each query batch plans over the entire grid from cold starts for the online controller.

The check replays the dynamics and objective and computes the input gradient with an uncondensed adjoint. It verifies the bound signs and the gradient at interior controls, then compares the full coupled plans. The GCC Release smoke run visited 21 of 81 stored regions at horizon two and 29 of 729 at horizon three. Every input at every stage reached both bounds. The greatest control and objective differences were below `9.7e-9` and `8.6e-14`, respectively. The two horizons examined 163 and 2,510 candidate active sets. See `build/performance/results/coupled-mpc-smoke.log` for the detailed counts.

The explicit region query now checks finiteness and halfspace containment in one pass over the matrix-vector result. After the first violated finite halfspace, it checks the remaining entries only for nonfinite values. This preserves the numerical failure status when a later row overflows and no region qualifies. The matrix-vector product, halfspace tolerance, region order, and KKT check are shared with the baseline. A two-parameter regression checks the first selected region and the exact multipliers at shared boundaries. Another regression places an overflowing row after a finite rejecting row and verifies the returned status.

Each process measured nine batches of 625 plans per controller after a warmup. The paired binaries use the same compiled benchmark workload and the same static library, with the candidate object supplying only the updated parametric QP implementation. Fifteen process pairs alternated run order. In a separate set of fifteen alternating pairs, the launcher and its child processes were pinned to Windows logical CPU 8. Both sets used GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), Windows x64, and the same AMD Ryzen 7 8840HS. Coverage, bound counts, checksums, and reported plan differences matched in each pair.

| Pinned workload | Horizon | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explicit queries | 2 | 0.9780 ms | 0.9523 ms | 1.030x | 12/15 |
| Explicit queries | 3 | 5.6838 ms | 4.9940 ms | 1.136x | 15/15 |
| Online QP queries | 2 | 0.5480 ms | 0.5426 ms | 1.007x | 9/15 |
| Online QP queries | 3 | 0.6337 ms | 0.6393 ms | 0.985x | 4/15 |

The pinned horizon-three comparison shows a 12% median paired reduction in explicit query time. The baseline process range was 5.5963–5.9696 ms and the updated range was 4.9388–5.1076 ms. With affinity unrestricted, the horizon-three paired ratio was 1.101x and the updated version was faster in 10 of 15 pairs. The horizon-two ranges overlap, and the unrestricted horizon-two online control varied by a similar amount to the explicit path. The explicit setup measurements also overlap. The repeatable effect is established for horizon-three queries on the pinned workload.

Build the public benchmark with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_cross_domain_methods` and run it with `--coupled-mpc`. The two paired executables, `coupled_mpc_ab_baseline.exe` and `coupled_mpc_ab_candidate.exe`, and the pairing and affinity scripts, `pair_coupled_mpc_region_ab.py` and `pin_coupled_mpc_benchmark.py`, are under `build/performance/results`. The raw process output is in `coupled-mpc-region-pairs` and `coupled-mpc-region-pinned-pairs` under that directory.

The original and updated solvers passed the new boundary and overflow regressions. The final implementation passed both benchmark modes and the full GCC and MSVC Release suites, plus an assertions-enabled GCC test of the parametric QP translation unit. All 561 SciPy reference cases and batches passed after relinking with the final GCC library. The source archive includes the changed sources, benchmarks, regression tests, and this report. Source, binary, and verification artifact hashes are recorded in `build/performance/results/coupled-mpc-interconnections-provenance.json`.

## MIMO feedback with strongly attenuated output coefficients

The established input-space solve still decides whether `I + Dc Dp` has adequate numerical rank. After assembling and validating the model, the solver checks for strong cancellation in the plant-state output coefficients. It estimates the componentwise residual of `Y + Dp(Dc Y) = Cp` in the original coordinates and uses a row-scaled output-space solve only when the residual exceeds its roundoff allowance. The auxiliary solve is screened for poor conditioning and cancellation in forming `I + Dp Dc`. A residual correction retains the explicit identity term even when adding it to a much larger diagonal rounded it away. Replacement requires finite output and controller-state terms and residuals within the chosen allowance. This is a backward-residual check. Forward accuracy depends on the system and on the rounding in forming the auxiliary loop.

When `Dc` is exactly diagonal and the inverse input-loop matrix has small entries, the solver forms the closed direct gain from `Dc Dclosed = I - inverse(I + Dc Dp)`. The off-diagonal entries come directly from the inverse input-loop matrix. This preserves a small reference-to-output term that a product with `Dp` can lose. The solver commits the resulting direct gain and controller-state input contribution together when both are finite.

The regressions exercise two dense square loops, both rectangular orientations, the exact nonnormal shear case, and the original numerical rank rejection. They check the output and the controller-state coupling separately. In the non-diagonally-dominant square case, the archived solver returned zero for an attenuated direct term. Multiplication by the controller gain makes that term contribute approximately `0.4` to the state input matrix. The refreshed tests also resolve the second plant-state output coefficient on this power-of-two fixture. The exact-rational bridge assembles the coupled equations independently and compares all state-space coefficients. Algebraic singularity and numerical rank rejection have separate expectations.

The exact-rational bridge passed 25 MIMO cases with both GCC and MSVC Release. The archived implementation had 12 coefficient discrepancies across four cases. The separate scalar bridge passed 25 cases on both compilers. GCC also passed the interconnection regression with Eigen assertions enabled. The ordinary two-port and wide-port timing workload checks the cost of the new cancellation screen. It does not activate the auxiliary output solve. Fifteen alternating pinned process pairs gave these direct-feedback medians.

| States / plant inputs / plant outputs | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --- | ---: | ---: | ---: | ---: |
| 48 / 8 / 5 | 0.01592 ms | 0.01818 ms | 0.968x | 3/15 |
| 128 / 24 / 13 | 0.14854 ms | 0.15182 ms | 0.998x | 6/15 |
| 256 / 48 / 25 | 0.73730 ms | 0.72706 ms | 1.002x | 9/15 |

The timing ranges overlap at each size. The smallest case favors the archived implementation in most pairs. The larger cases have paired ratios near one. The change addresses numerical accuracy. The reference bridge and its Python driver are `build/performance/results/mimo_feedback_reference.cpp` and `build/performance/results/mimo_feedback_reference.py`. The timing artifacts are `interconnections-mimo-pairs.txt` and `interconnections-mimo-summary.csv` under the same directory.

## Nonnormal balanced reduction workload

The `--nonnormal` mode of `benchmark_model_reduction` uses stable triangular systems with irregular signed poles and a dense orthogonal change of coordinates at 16, 32, and 64 states. An independent Lyapunov recurrence computes the two reference Gramians in triangular coordinates. The observability calculation reverses the transposed transition so both recurrences can use descending triangular solves. The benchmark transforms the root products to the same coordinates for comparison. It also checks the Lyapunov residuals and balanced projections and samples the transfer error at 65 frequencies. The sampled comparison covers those frequencies. Public factor, Hankel-spectrum, and reduction timings are nested totals.

In the pinned GCC Release runs, the independent relative Gramian forward errors remained below `8.8e-16` and the scaled Lyapunov residuals remained below `3.5e-16`. Reduced orders were 9, 8, and 17. The largest sampled singular values of the transfer errors were `1.526`, `1.181`, and `0.747`, against discarded-Hankel bounds of `9.926`, `19.889`, and `12.511`.

A trial skipped the normalization and restoration around QR when the stacked root had a maximum coefficient between one and two. The pinned 15-pair median full-reduction ratios for the nonnormal workload were 1.008x, 1.006x, and 0.999x. The narrow-port full-reduction ratios were 0.991x, 0.993x, and 1.003x. These overlapping measurements give insufficient evidence for retaining the additional QR branch. The trial source and results are `build/performance/results/model_reduction_qr_trial.cpp` and `build/performance/results/model-reduction-qr-pinned-pairs/summary.csv`.

The retained change uses the triangular structure of a root produced by QR compression. Its transpose forms the upper block of the next tall QR input and multiplies the transposed transition to form the lower block. Once the root is known to be triangular, the product has `n²(n+1)/2` scalar multiplication terms, compared with `n³` for the dense product. The reduction applies to the product that forms the lower block. Initially square roots can be dense, so the structured product starts only after QR compression has established the triangular form. A new square-root-shape regression checks both Gramians for dense square input and output roots against the exact geometric-series solution.

The measured arms used one benchmark object with GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), and Windows x64 on the same AMD Ryzen 7 8840HS. Each process ran two warmups and reported a median over nine repetitions. The launch process and its children were pinned to logical CPU 8. The 15 process pairs alternated arm order, and all numerical checks were outside the timed interval.

| Workload | Public call | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 states, wide ports | Gramian factors | 11.1673 ms | 10.5583 ms | 1.069x | 13/15 |
| 128 states, wide ports | Full reduction | 23.4697 ms | 22.5813 ms | 1.041x | 14/15 |
| 128 states, 3 inputs and 5 outputs | Gramian factors | 20.5690 ms | 19.1373 ms | 1.072x | 13/15 |
| 128 states, 3 inputs and 5 outputs | Full reduction | 27.3226 ms | 26.0550 ms | 1.048x | 13/15 |
| 64 states, nonnormal | Full reduction | 4.1739 ms | 4.3460 ms | 1.009x | 8/15 |

The two 128-state configurations showed paired time reductions of about 6–7% for Gramian factors and 4–5% for full reduction. The baseline and updated full-reduction process ranges overlap at `23.06–28.89 ms` and `22.20–26.07 ms` for wide ports and at `26.62–29.61 ms` and `25.65–30.35 ms` for narrow ports. The nonnormal full-reduction timings are mixed. The largest relative Gramian forward error in the nonnormal comparison was `9.05e-16`, and the selected reduction orders and sampled error bounds agreed across the two binaries.

Build the benchmark with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_model_reduction`. The no-argument, `--narrow`, and `--nonnormal` modes reproduce the workloads. The matched binaries and runner are `build/performance/results/model_reduction_nonnormal_matched.exe`, `build/performance/results/model_reduction_triangular_candidate.exe`, and `build/performance/results/run_model_reduction_qr_pairs.py`. Complete pinned process outputs and the summary are in `build/performance/results/model-reduction-triangular-pinned-pairs`.

The final GCC and MSVC Release suites passed 52/52 and 51/51. Both compiler builds passed the nonnormal benchmark checks. The GCC model reduction and interconnection regressions also passed with Eigen assertions enabled. All 561 prior SciPy reference cases and batches passed after relinking with the retained implementation, including the independent Gramian and Hankel comparisons. The source archive includes the changed source files, tests, benchmark and report. The verification artifacts and SHA-256 digests are indexed in `build/performance/results/mimo-reduction-provenance.json`.

## Finite-difference Jacobians in backward Euler

The implicit solver now copies the checked Newton iterate into its two perturbation vectors once per numerical Jacobian. It restores each changed coordinate by assigning the original value after the corresponding pair of probes. This reduces the sequence of full-state copies from `2n²` to `2n` scalar elements per Jacobian. The unchanged entries and the evaluation time have already been checked at the base iterate, so the probes validate only the changed coordinate before invoking the RHS. The checks on the returned RHS dimension and finiteness still apply to every probe.

An outward perturbation can exceed the finite floating-point range even though the inward perturbation and the RHS are well defined. In that case the solver uses the inward probe and the already validated base RHS with the actual representable separation. A different range problem occurs when two finite, opposite-signed RHS values overflow on subtraction while the divided difference is representable. The solver halves the two values and the separation for the affected entries. These fallbacks leave the ordinary centered formula in place.

The archived solver failed before the first accepted step at both signs of the largest finite state for a constant inward derivative of magnitude `2^972`. The updated solver accepts the step and reaches the exact representable endpoint in both directions. A separate binary-power fixture has two finite RHS probe values whose difference reaches `2^1024`. Its full step moves nine representable spacings from the starting state, and the two half steps move ten. The updated solver accepts the exact two-half result with a scaled error estimate of `0.5`. The probe-trace test also checks that only the target coordinate changes and that an invalid callback leaves the last accepted state and time intact.

For an independent check of the discrete equations, a SciPy reference solves each backward Euler half step at the actual accepted times. It compares accepted states and scaled discrete defects in forward and backward nonlinear integrations, using both the analytic and library finite-difference Jacobians. The standalone source and corresponding driver are `build/performance/results/nonlinear_implicit_reference.cpp` and `build/performance/results/nonlinear_implicit_reference.py`. The archived and updated exact-range replays use `build/performance/results/implicit_fd_range_replay.cpp`.

The `--nonlinear` benchmark runs to 0.3 seconds with nine requested intermediate endpoints, absolute and relative tolerances of `1e-5`, and an initial and maximum step of `0.05`. The exact state is the sum of a phase-shifted sinusoid and a decaying transient. The RHS has a diagonal linear term, two time-dependent rank-one couplings, and a cubic term with coefficient 20. Subtracting the cubic evaluated on the manufactured trajectory preserves the exact solution and produces a state-dependent Jacobian along it. The benchmark caches the time-only quantities at the most recently evaluated time. Its Jacobian is dense, and each RHS evaluation uses two dot products and vector operations.

The 16-, 32-, and 64-state cases accepted 346, 375, and 392 steps and rejected three at each size. The analytic path evaluated 1,054, 1,141, and 1,194 Jacobians. Those totals exceed one Jacobian per full-step and two half-step solves by seven, seven, and nine evaluations. The finite-difference path makes exactly `2n` additional RHS calls per Jacobian. At 64 states it evaluates 152,832 probes per integration. The archived code copied the entire base state for each probe, moving 9,781,248 values per integration. The updated implementation copies 152,832 values and restores one coordinate per probe. It also checks one coordinate per probe for finiteness, with the RHS output checks still in place.

The paired executables link the same benchmark object to the archived and current libraries. Each process runs two warmups and reports a median over five repetitions. Fifteen process pairs alternated order on Windows logical CPU 6, using GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), and an AMD Ryzen 7 8840HS. Both arms recorded the same accepted steps, rejected steps, Newton iterations, RHS evaluations, and maximum grid errors.

| States | Jacobian | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Analytic | 2.4220 ms | 2.6187 ms | 0.987x | 7/15 |
| 16 | Central difference | 5.5386 ms | 6.2603 ms | 0.946x | 7/15 |
| 32 | Analytic | 8.4771 ms | 9.7247 ms | 0.893x | 6/15 |
| 32 | Central difference | 18.3751 ms | 18.3412 ms | 1.005x | 8/15 |
| 64 | Analytic | 37.3332 ms | 40.9557 ms | 0.978x | 6/15 |
| 64 | Central difference | 68.9402 ms | 63.6984 ms | 1.082x | 9/15 |

Process ranges overlap in every case. The finite-difference ratio ranges from 0.946x at 16 states to 1.082x at 64 states. The analytic controls also vary, including a 0.893x ratio at 32 states. The elapsed-time evidence from these process pairs is mixed. The reduction in copying and coordinate checks follows directly from the Jacobian assembly and the measured work counts.

Fifteen further pairs ran both implementations in each pinned process, alternating which ran first. The harness compiles the archived ODE implementation with renamed symbols and dispatches both arms through the same benchmark code. Work counts and printed grid errors matched.

| States | Central-difference baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 6.1945 ms | 6.8742 ms | 0.940x | 5/15 |
| 32 | 22.4965 ms | 19.5288 ms | 1.143x | 12/15 |
| 64 | 78.2059 ms | 69.5967 ms | 1.119x | 12/15 |

At 64 states, the updated finite-difference solve took approximately 8% less time by the median paired ratio in separate processes and 11% less when both arms shared a process. At 16 states it took approximately 6% more time in both experiments. The 32-state result varied more with the measurement arrangement. The same-process analytic controls gave paired ratios of 0.974x, 1.061x, and 0.985x. Timing ranges and run counts are specific to this workload.

Build the public workload with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_implicit_euler` and run it with `--nonlinear`. The matched object, executables, runner, and raw timings are under `build/performance/results`, with the summary in `implicit-fd-final-pinned-pairs/summary.csv`.

The same-process comparison uses `implicit-fd-inprocess.cpp` and its archived ODE object. Its raw outputs and summary are in `build/performance/results/implicit-fd-inprocess-pinned-pairs`. The final Release suites passed on GCC (52/52) and MSVC (51/51), and the GCC assertions-enabled ODE test passed. Both compiler builds passed all eight nonlinear SciPy reference runs and 18 accepted-step checks. All 561 prior SciPy cases and batches passed after relinking with the retained implementation. The source archive and verification artifacts are recorded in `build/performance/results/implicit-fd-provenance.json`.

The same subtraction-overflow pattern was reproduced separately in the archived generic `evaluate_central_jacobian` and timed `evaluate_model_jacobian` APIs. Both probes are finite and the exact derivative is `-2^91`. The archived APIs reported a nonfinite Jacobian. The reproduction is `build/performance/results/model_fd_range_baseline.cpp`.

## Range and probe spacing in model Jacobians

The generic and timed model Jacobians and the autonomous linearization use the same internal interval and quotient arithmetic. They form the probe positions first and use their actual separation. If either position rounds back to the differentiation point, the corresponding probe moves to the adjacent representable coordinate. A nonfinite coordinate still rejects the two-sided interval before calling either probe. The generic and timed routines retain lower-before-upper order. Autonomous linearization retains upper-before-lower order for both the dynamics and output, and keeps any supplied operating-point output as the returned offset.

For an ordinary width, the helper evaluates the usual quotient. If the subtraction of finite callback values overflows and the width is greater than one, it halves the ordinates and the width for the affected entries. If the endpoint separation itself overflows, the helper forms half the width from the finite endpoints and works with half the ordinates. These quotients remain subject to rounding of the callback values and the arithmetic. Backward Euler uses the same finite-width quotient arithmetic and keeps its existing one-sided handling when one coordinate cannot be represented.

The exact tests cover a derivative of `-2^91` whose finite probe values differ by `2^1024`, and intervals with width `2^1024` that give derivatives of `1`, `2^-1022`, and the smallest positive subnormal in separate output rows. At the autonomous operating point `x=u=1`, the identity map gives unity derivatives with both a rounded-away upper probe and an already distinct, asymmetrically rounded pair. The archived nominal denominators gave different slopes in those two cases. The tests also check nonfinite endpoint rejection, a truly unrepresentable derivative, preserved callback order, and the supplied output offset.

The generic path now reuses a single probe vector for both evaluations. For a nonempty point this removes one working-vector allocation and one copy of the input vector per Jacobian. The benchmark controls use independently derived Jacobians at 4, 16, and 64 states for the generic, timed, and autonomous APIs. The timed range-stress mode compares both public model Jacobian paths with an exact coupled matrix. The standalone `model_fd_reference.cpp` and `model_fd_reference.py` files in `build/performance/results` provide an independent exact-rational reference and record the status and probe sequence.

The archived reference run had nine discrepancies in 26 records. Both the GCC and MSVC candidates passed all 26 records. In the coupled range benchmark, both archived APIs reported a nonfinite Jacobian, while the updated APIs returned the exact reference to the printed precision. The timed sections use ordinary coordinate scales and independent analytic Jacobian checks. The two arms use the same compiled harness object for each benchmark and alternate process order. Each process reports a median over nine batches of five calls. The two series ran with GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), and Windows x64 on an AMD Ryzen 7 8840HS. Each series has 15 pairs, pinned to logical CPU 6 and 8 respectively.

| Ordinary workload | States | CPU 6 median paired ratio (baseline / updated) | Updated faster | CPU 8 median paired ratio | Updated faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generic central Jacobian | 4 | 1.059x | 9/15 | 1.069x | 12/15 |
| Generic central Jacobian | 16 | 1.000x | 6/15 | 1.014x | 8/15 |
| Generic central Jacobian | 64 | 0.906x | 5/15 | 1.030x | 9/15 |
| Timed linearization | 4 | 0.973x | 4/15 | 1.000x | 6/15 |
| Timed linearization | 16 | 0.998x | 4/15 | 1.000x | 7/15 |
| Timed linearization | 64 | 1.009x | 8/15 | 0.996x | 6/15 |
| Autonomous linearization | 4 | 0.956x | 2/15 | 0.941x | 6/15 |
| Autonomous linearization | 16 | 0.964x | 3/15 | 0.956x | 5/15 |
| Autonomous linearization | 64 | 0.935x | 3/15 | 0.923x | 4/15 |

The process ranges overlap at each size and on both logical CPUs. The four-state generic case shows about 6% lower paired latency in both series. The other generic cases are mixed, and both timed series remain near parity. The autonomous cases show higher paired latencies, including about 7–8% at 64 states. The CPU 6 medians for that case were `0.08464 ms` and `0.09070 ms`. The updated path measures the probe widths and checks the resulting matrices. The benchmark does not isolate the cost of each safeguard.

Build the public benchmarks with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_differentiable_models benchmark_nonlinear_modeling`. Use `--range-stress` and `--generic` for the differentiable-model benchmark and the default mode for autonomous linearization. Matched objects, executables, and `run_model_fd_pairs.py` are in `build/performance/results`. The raw process logs and timing summaries are in `model-fd-pinned-pairs` and `model-fd-repeat-pinned-pairs` under that directory.

The final GCC and MSVC Release suites passed 52/52 and 51/51. The assertions-enabled GCC differentiation and modeling tests passed, and the MSVC range, generic, and legacy benchmarks passed their correctness checks. All 561 prior SciPy cases and batches passed after relinking with the retained implementation. The source archive includes the private finite-difference header, the changed sources, and the new tests and benchmarks. Verification artifacts and source hashes are in `build/performance/results/model-fd-provenance.json`.

## Sampled controller range and coefficient preparation

The PID derivative filter uses the weights `tau/(tau + Ts)` and `Ts/(tau + Ts)` on its previous and measured rates. Both weights are computed at construction. The small second weight remains available when the first weight rounds to one. If the time sum overflows, the constructor scales both times by their larger value before taking the ratios. When a measurement difference or its raw rate overflows, or the input weight is subnormal, the update forms the divided difference over `tau + Ts` directly, scaling the operands when necessary. The previous saturation flags still decide whether the integrator advances. The step computes the output after that decision and uses strict comparisons for the next saturation flags.

The first-order MRAC constructor prepares the exponential decay and the held-input coefficient. For a pole–sample product that rounds to zero or a subnormal value, the held-input integral rounds to the sample time. If multiplying by the reference input gain would take the coefficient outside the normal range, the constructor retains its significand and exponent separately. The step combines them with the held reference input, then advances the reference state. Its returned state and adaptive parameters remain the pre-update values. The ordinary update no longer evaluates either exponential or the integral division.

The sliding controller uses fused multiply-add when the direct surface or command calculation becomes nonfinite with finite difference inputs. When the acceleration and switching terms can cancel first, the command also tries that grouping. The ordinary equations remain the same, and a genuinely unrepresentable command retains its nonfinite result in the tested case.

The exact tests cover a slow PID filter whose complementary weight previously rounded to zero, an overflowing filter-period sum, an overflowing raw rate and measurement difference, and a reversal at the saturation boundary. The MRAC tests include tiny and overflowing pole–sample products and held inputs that bring cached coefficients back into range. Sliding tests cover the overflowing product in the surface and both tested orderings of command cancellation. These targeted fallbacks address range loss in the stated intermediate terms. Other state, adaptation, and command operations still have binary64 range limits.

The private layouts of `SampledPid` and `FirstOrderMrac` include cached values. Rebuild dependent C++ objects with the current headers. The paired harness uses the same source and flags with the matching archived or current header and archive for each arm.

The update benchmark times one controller construction and 100,000 updates per PID or MRAC trajectory, with output storage included. The sliding controller performs 100,000 stateless updates. The separate `--setup` mode times emplacement of 10,000 controllers per batch after reserving vector storage. It checks each first command after timing. The measured setup therefore includes construction and writing the cached state. Both arms use GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), and Windows x64 on an AMD Ryzen 7 8840HS. Fifteen process pairs alternated order on logical CPU 6. The update benchmarks use nine batches of five runs and report a per-trajectory median. The setup medians summarize nine batches.

| Workload | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --- | ---: | ---: | ---: | ---: |
| PID, 100,000 updates | 0.78796 ms | 0.68554 ms | 1.095x | 12/15 |
| MRAC, 100,000 updates | 2.09986 ms | 1.25062 ms | 1.628x | 15/15 |
| Sliding mode, 100,000 updates | 1.35596 ms | 1.34054 ms | 0.973x | 6/15 |
| PID setup, 10,000 constructors | 0.04140 ms | 0.28130 ms | 0.169x | 0/15 |
| MRAC setup, 10,000 constructors | 0.05200 ms | 0.27130 ms | 0.190x | 0/15 |

The MRAC update workload took 39% less time by the paired median, with separated process ranges of 1.82048–2.78808 ms and 1.08086–1.53622 ms. The PID update workload took about 9% less time by the paired median, with overlapping ranges of 0.67128–1.10688 ms and 0.65296–0.87604 ms. Setup was slower for both controllers. The setup and update workloads use different storage arrangements, so their times give separate costs at those workload sizes.

An inline sliding-range trial increased median paired update time by 11% relative to the original archive. Moving the recovery arithmetic to an out-of-line function lowered median paired time by 8.5% relative to that trial, with the out-of-line version faster in 11 of 15 pairs. This path is retained for range recovery. Against the original archive, the final ranges overlap and the paired results show no repeatable speed difference. The exact large-value cases and reset/reversal checks passed, and the ordinary update errors printed as zero at benchmark precision.

Build the public benchmark with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_controllers`. The no-argument, `--setup`, and `--range-stress` modes exercise the update, setup, and numerical checks. The archived and matched controller objects, `run_controller_update_pairs.py`, and raw measurements are under `build/performance/results`, with the retained comparison in `controller-cold-pinned-pairs/summary.csv` and the inline-to-out-of-line comparison in `controller-sliding-direct-vs-cold-pairs/summary.csv`.

The independent controller reference uses exact rational PID and sliding-mode arithmetic and high-precision decimal reference propagation for MRAC. It checked 442 records per compiler, including saturation, reset, held-input, and pre-update diagnostics. The archived run produced 34 field discrepancies on the range fixtures. The final GCC and MSVC runs passed every record, the Release suites passed 52/52 and 51/51, and the assertions-enabled GCC controller test passed. All 561 prior SciPy cases and batches passed after relinking with the retained implementation. The source archive includes the changed controllers, tests, and benchmark. Verification artifacts and source hashes are in `build/performance/results/controller-update-provenance.json`.

## Coupled robust state feedback and physical cost units

The guaranteed-cost LQ wrapper forms an epigraph for `x₀ᵀPx₀`. A strictly feasible storage matrix can give a finite seed cost while the margin used to initialize the epigraph overflows. Even at smaller costs, the squared reciprocal of the epigraph slack can underflow in the Newton Hessian. For large initial states, the wrapper now scales the state by an exact power of two before forming the epigraph. It uses this path when the largest coordinate is at least `2^256` and every coordinate survives the round trip. Inputs that cannot be scaled exactly keep the ordinary formulation.

The solver uses the scaled request with a working gap floor of the smaller of the requested tolerance and the default tolerance in solver coordinates. The wrapper verifies the storage cost in those coordinates and returns the bound, objective, decision bound, and gap in physical units. If the normalized solve succeeds while the recovered gap exceeds the requested absolute physical gap, it returns `tolerance_not_met`. A separately verified feasible certificate can still be present. When the bound is outside the public floating-point range, the result records numerical failure and leaves the physical decision vector empty.

The exact two-vertex regression has two states and one input. At the tested initial-state exponents 300, 510, and 511, the returned gain and storage agree with the moderate-scale design. The normalized bound maps to a finite physical value, including at the scale where the seed's own cost would overflow. The test verifies both original plant dissipation inequalities and checks the physical gap and bound fields. Additional cases exercise attainable physical tolerances, a deliberately capped barrier budget, and a genuinely unrepresentable bound. The optimization margin describes the normalized LMI blocks. The top-level certificate margin also includes the physical dissipation margins. The archived reproduction and exact seed slack determinants are in `build/performance/results/robust_lq_coupled_seed_baseline.log`.

The LQ and H-infinity wrappers now assemble the affine coefficient matrices by writing the columns selected by each symmetric storage and column-major gain basis entry. The dense SDP layout is unchanged. For a state basis entry, at most two product columns are written. A gain basis entry selects one column. This removes the dense products on otherwise zero basis matrices and avoids unpacking a new pair of basis matrices for every coefficient. Each wrapper also transfers the assembled blocks to the SDP rather than copying the coefficient matrices. An independent rectangular H-infinity test verifies the returned physical bounded-real inequality with nonzero control and disturbance feedthrough.

The `--coupled` mode of `benchmark_robust_state_feedback` uses noncommuting two-vertex plants at two and three states. It checks the seed storage, returned storage, physical slacks at both vertices and three interior mixtures, and the reported gap and cost. It exercises the coupled cases at a gap tolerance of `1e-4`. The no-argument mode retains the diagonal controls.

The separate assembly profiler replaces the optimizer call with a diagnostic stub. It compares all entries in the packed objective, initial vector, and LMI constants and coefficients using exact binary64 values with zeros canonicalized. All four archived and updated cases match exactly. The timer includes coefficient preparation, seed processing, allocation, and destruction. The stub supplies no Newton iterations or certificate recovery. For each fixture and arm, the process reports the median of nine batches of 80 preparations.

The archived and updated GCC Release binaries used the same compiler, build flags, Eigen 3.4.1, and AMD Ryzen 7 8840HS on Windows x64. Each series has 15 alternating process pairs. The repeat series on logical CPU 8 gave the following preparation times.

| Setup fixture (states / control / disturbance / performance) | Baseline median | Updated median | Median paired ratio (baseline / updated) | Updated faster |
| --- | ---: | ---: | ---: | ---: |
| LQ (2 / 1) | 9.333 μs | 3.300 μs | 2.57x | 15/15 |
| LQ (6 / 3) | 326.750 μs | 141.675 μs | 2.33x | 15/15 |
| H-infinity (2 / 1 / 2 / 3) | 6.683 μs | 1.996 μs | 3.56x | 15/15 |
| H-infinity (6 / 3 / 2 / 4) | 87.078 μs | 10.108 μs | 9.79x | 15/15 |

The initial series on logical CPU 6 gave ratios of 2.78x, 2.03x, 3.05x, and 9.53x in the same order, with the update faster in 14–15 pairs. That series contained large upper outliers, including a 2242 μs process median for the updated six-state LQ case. All four process ranges separated in the CPU 8 repeat. This supports a repeatable reduction in LMI preparation cost on these fixtures.

The end-to-end coupled designs used the same iteration counts in both arms. LQ took 58 iterations at each dimension and H-infinity took 50 and 49 at two and three states. The status, reported gap, and bound matched at printed precision. The coupled process ratios ranged from `1.017x` to `1.087x` on CPU 6 and from `0.944x` to `1.063x` on CPU 8, with overlapping ranges and mixed wins. The full timings establish the ordinary coupled workload and physical certificates. They give no repeatable end-to-end speedup claim.

Build the public benchmark with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_robust_state_feedback`. Use `--coupled` for the two-vertex workload. The matched harness, `robust_coupled_assembly_profile.cpp`, the archived exact capture, and the `run_robust_assembly_pairs.py` and `run_robust_coupled_pairs.py` scripts are under `build/performance/results`, alongside both pinned series for each measurement.

The final Release suites passed on GCC (52/52) and MSVC (51/51), and the GCC assertions-enabled robust-feedback test passed. Both compiler builds passed all seven independent exact-rational certificate cases, including physical bounds and gap diagnostics on the three large-state inputs. The 561 prior SciPy cases and batches passed after fresh relinking against the final GCC archive. The source archive includes the changed wrapper, tests, and coupled benchmark. Verification and timing artifact hashes are recorded in `build/performance/results/robust-coupled-provenance.json`.

## Matrix-free PCG at large and small scales

The PCG iteration uses the usual vector updates when its step length and direction coefficient are normal binary64 numbers. When either coefficient falls outside that range, the solver retains its fraction and power-of-two exponent and applies it to each component. The exceptional affine update aligns the product and addend before rescaling, so a product that would overflow can still contribute to a finite sum. Restarting with a supplied preconditioner swaps the preconditioned residual buffer into the direction instead of copying the vector.

The exact range regressions produce a step length of `2^1025` and another of `2^-1200`. Both updates fit in binary64 and reach zero true residual after one iteration. In the coupled two-step regression, the first step length is finite and the second direction coefficient is `2^1026`. The updated direction and final solution are finite. A separate cancellation case has a correction of `2^1024` and a finite iterate after adding it to the old state.

The finite scalar path also retries a nonfinite iterate component with fused multiply-add. If the recursive residual is nonfinite after an otherwise finite update, PCG checks the candidate directly with the operator before committing it. A finite verified residual can start a new Krylov sequence within the remaining budget. If that check fails, the previous finite iterate is still returned. Recovery uses one verification product and keeps that result as the verified residual for the update.

Zero relative tolerance bypasses the norm of the right-hand side. With positive relative tolerance, the solver can form a finite tolerance from a scaled RHS norm even when the norm itself exceeds binary64 range. The tests check an exact warm start at `DBL_MAX` and a zero-budget result with a finite residual and a smaller finite threshold. The result still requires a representable verified residual norm and a representable requested tolerance.

The `--irregular` benchmark uses a positive diagonal between 1 and 4 plus an undirected weighted graph Laplacian. Every edge contributes `w(eᵢ−eⱼ)(eᵢ−eⱼ)ᵀ` with `w>0`, so the positive diagonal makes the complete operator strictly positive definite. The benchmark manufactures a sinusoidal solution, builds its RHS by edge accumulation, and independently accumulates the returned residual. The no-preconditioner runs took 21 or 22 iterations and 23 or 24 operator calls. Jacobi took ten iterations, 12 operator calls, and ten preconditioner calls at each size. The graph cases had zero residual restarts, so each Jacobi solve removes one full-vector copy during the initial direction setup. Those counts and the reported residuals and checksums matched the archive.

The paired runs used the same benchmark object with GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), and Windows x64 on an AMD Ryzen 7 8840HS. Each series has 15 alternating process pairs, pinned to logical CPU 6 and 8 respectively. The tridiagonal process medians summarize nine batches of five solves. The irregular medians summarize seven solves after two warmups. Independent accuracy checks lie outside the timed intervals.

| Operator | States | Preconditioner | CPU 6 paired ratio (baseline / updated) | Updated faster | CPU 8 paired ratio | Updated faster |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Tridiagonal | 1,024 | Jacobi | 0.956x | 6/15 | 0.931x | 5/15 |
| Tridiagonal | 8,192 | Jacobi | 1.000x | 7/15 | 0.959x | 4/15 |
| Tridiagonal | 32,768 | Jacobi | 1.056x | 12/15 | 1.022x | 13/15 |
| Irregular graph | 1,024 | None | 0.954x | 5/15 | 1.118x | 11/15 |
| Irregular graph | 1,024 | Jacobi | 0.929x | 5/15 | 1.062x | 8/15 |
| Irregular graph | 8,192 | None | 0.838x | 3/15 | 1.051x | 11/15 |
| Irregular graph | 8,192 | Jacobi | 0.973x | 6/15 | 0.985x | 5/15 |
| Irregular graph | 32,768 | None | 0.972x | 5/15 | 1.067x | 12/15 |
| Irregular graph | 32,768 | Jacobi | 0.958x | 7/15 | 1.057x | 10/15 |

Elapsed times were mixed for the irregular workloads and the smaller tridiagonal cases. The 32,768-state tridiagonal case favored the update in both rounds. Its process medians were `2.769 → 2.580 ms` and `3.099 → 3.008 ms`, with overlapping process ranges. The measured buffer-copy reduction occurs at each preconditioned start or restart, and forming the candidate iterate still writes the full solution vector.

Build the public benchmark with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_krylov`. Run with no arguments for the tridiagonal reference or `--irregular` for the graph cases. The common harness, archived and updated executables, `run_krylov_update_pairs.py`, and both pinned timing series are under `build/performance/results`.

The final GCC and MSVC Release suites passed 52/52 and 51/51. Both compiler builds passed all 15 independent exact-rational PCG cases, and the archived run reproduced seven range failures. GCC also passed the assertions-enabled Krylov tests. The final ordinary and irregular benchmark programs verified their residual and solution criteria under MSVC.

All 561 prior SciPy cases and batches passed across the 22 reference harnesses. The GCC archive audit found 41 identical object members and one changed member, `krylov.cpp.obj`. Only the ecosystem and sparse-QP Schur comparison executables linked the changed PCG symbol. Those two were rebuilt against the updated library. The other 20 executables were rerun after the byte comparison established that their code paths used unchanged objects. The source archive includes the changed solver, tests, and benchmark. Verification artifact hashes are recorded in `build/performance/results/krylov-update-provenance.json`.

## Sequential particle updates and extreme weighted moments

The covariance uses a square-root-weighted centered column for each particle. At extreme offsets, a raw difference can overflow even if its weighted value fits. The updater omits zero-mass columns in that range, and for overflowing positive-mass differences it halves the endpoints before subtracting and compensates in the square-root weight. For large mean coordinates, it also recomputes the supported mean in power-of-two coordinates around a supported anchor. This preserves identical supported coordinates exactly, including values whose rounding bias would otherwise produce an overflowing artificial variance.

The exact regressions use opposite states at `±2^1023` with both zero and tiny positive mass on one endpoint, and repeated coordinates at `2^600` and `DBL_MAX`. They check the mean, the representable weighted variance, and zero cross covariance for a constant coordinate. At the resampling boundary, a deterministic CDF scan checks leading, interior, and trailing zero masses and the existing tie rule at a positive mass. A failed noisy update also verifies unchanged stored particles and weights and retention of the random draws already consumed.

When the prior weights are exactly equal and positive, the shifted log posterior has a known maximum equal to the common log prior. That path evaluates one logarithm and keeps the original addition and subtraction grouping. It removes the remaining prior logarithms and the second maximum pass. The resampler streams positions into its monotone scan and removes the separate position-vector allocation, writes, and reads. It draws offsets in the original order on successful updates. Selected storage is allocated before the draws, so an allocation failure can consume fewer random values. The update still reports moments and weights from before resampling.

The sequence benchmark runs twelve updates at 512 particles with four states and at 2,048 particles with eight states. It varies the observations and derives process noise from fixed bits of a seeded `mt19937_64` stream. An untimed replay computes weights, moments, and ESS independently from the staged proposals and verifies stored weights and support after resampling. The two systematic cases resample four and six times, while their no-resampling controls never resample. The exact standalone oracle also checks both propagation APIs, the independent random sequence, and failure immutability.

The paired sequence and single-step binaries use the same return-vector benchmark object on both arms. The process medians summarize seven twelve-update solves in the sequence mode and nine batches of four updates in the single-step mode. The estimate-only control uses one shared object and reports a median over nine summary calls. The update benchmarks and the estimate-only control keep their accuracy checks outside the timed interval. Two series of 15 alternating process pairs ran with GCC 16.2.0, Eigen 3.4.1, Release (`-O3 -DNDEBUG`), and Windows x64 on an AMD Ryzen 7 8840HS, pinned to logical CPUs 6 and 8. Reported resampling counts, checksums, and ESS markers match across the two arms.

| Workload | CPU 6 paired ratio (baseline / updated) | Updated faster | CPU 8 paired ratio | Updated faster |
| --- | ---: | ---: | ---: | ---: |
| Sequence, 512 × 4, none | 1.030x | 10/15 | 0.982x | 7/15 |
| Sequence, 512 × 4, systematic | 1.068x | 12/15 | 0.976x | 7/15 |
| Sequence, 2,048 × 8, none | 1.031x | 11/15 | 1.035x | 10/15 |
| Sequence, 2,048 × 8, systematic | 1.023x | 10/15 | 1.026x | 8/15 |
| Single update, 1,000 × 2, systematic | 1.143x | 12/15 | 1.175x | 9/15 |
| Single update, 50,000 × 8, systematic | 0.906x | 5/15 | 1.018x | 8/15 |
| Moments only, 50,000 × 8 | 0.954x | 4/15 | 0.883x | 3/15 |

The noisy sequences show mixed elapsed results across the two series. The 2,048-particle controls favor the updated path modestly in both, with overlapping ranges. Single-step results also vary with the size and resampling mode. The 50,000-particle estimate-only case took more time by the paired median in both series. A separate trial moved extreme-moment handling out of the ordinary column loop. It had mixed wins and overlapping ranges in the sequence and estimate tests, so the trial remains an archived alternative.

Build the public benchmarks with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_particle_filter_update benchmark_particle_filter`. Run the update program with `--sequence` or no argument. The common harnesses, archived and updated binaries, `run_particle_sequence_pairs.py`, `run_particle_estimate_pairs.py`, and the two pinned series are under `build/performance/results`, alongside the archived moment trial.

The final GCC and MSVC Release suites passed 52/52 and 51/51. The assertions-enabled GCC particle-filter test passed. Both compilers passed all 29 independent particle-filter cases, and the archived binary reproduced three extreme-covariance failures. The 22 existing SciPy harnesses passed all 561 cases and batches. The archive dependency check found 41 identical object members and one changed member, `particle_filter.cpp.obj`. The existing harnesses use no symbols from that member, so their verified executables were rerun without relinking. The source archive includes the private resampling header. Source, binary, and verification artifact hashes are recorded in `build/performance/results/particle-sequence-provenance.json`.

## Dense prepared QP setup and repeated solves

Preparation now reuses the scaling vectors across the five equilibration passes and scales both matrices in place. The Gram update writes only the lower triangle used by the Cholesky factorization. On a repeated solve, a fixed row can certify infeasibility only if its updated interval excludes zero. Checking that condition first avoids reading the matrix coefficients of every row whose interval contains zero. For the centered exact warm-start workload this removes the entire zero-row scan. The constraint products and original-coordinate residual checks still run.

A large finite lower or upper limit can overflow outward during equilibration. Such a limit imposes no restriction on finite projections in scaled coordinates, so the solver can continue with the corresponding infinite scaled limit. The final feasibility and sign checks still use the finite original limit. A scalar regression with `A = 1e-8` and endpoints `±DBL_MAX` checks both signs, an exact initial point, and a nonzero interior optimum. The archived run reproduced the failure at the exact initial point. A separate check verifies the failure status and retained warm start when a limit overflows inward.

The dense benchmark uses `P = 2I`, twice as many coupled rows as variables, and four parameter updates with independently supplied primal and signed dual solutions. It constructs the linear term from stationarity. Three updates activate different lower and upper rows, and the fourth has an interior solution. Before timing, the benchmark checks the two solution vectors, feasibility, stationarity, and the active side for each nonzero multiplier to `2e-6`. The splitting tolerances are both `1e-7`. The setup measurement is the median of seven batches of eight constructions, reported per construction. The cold and exact warm-start measurements use seven batches of 20 and 200 solves respectively. The warm-start result must pass the initial KKT check in zero iterations.

Both timing arms use the same compiled harness. Each series has 15 alternating process pairs, pinned to logical CPUs 6 and 8 respectively. The machine is a Windows x64 AMD Ryzen 7 8840HS with GCC 16.2.0, Eigen 3.4.1 and `-O3 -DNDEBUG`. Checksums and verification iteration counts matched in every pair. Ratios divide the archived time by the updated time, so values above one favor the update.

| Variables | Setup ratio, CPUs 6 / 8 | Cold repeated ratio, CPUs 6 / 8 | Exact warm ratio, CPUs 6 / 8 |
| ---: | ---: | ---: | ---: |
| 8 | 1.358x / 1.490x | 0.723x / 1.047x | 0.776x / 1.053x |
| 32 | 1.321x / 1.597x | 1.008x / 1.064x | 1.362x / 1.372x |
| 64 | 1.080x / 1.179x | 1.043x / 0.999x | 2.500x / 2.259x |
| 128 | 1.306x / 1.326x | 1.035x / 1.052x | 3.652x / 4.671x |

Setup favored the update at all sizes by the paired medians. At 128 variables it was faster in 14 and 15 pairs, with overlapping ranges in the first series. Exact warm starts at 64 and 128 variables were faster in all pairs across both series, with disjoint ranges. Cold repeated-solve ranges overlapped throughout. The eight-variable cold and warm batches were slower in the first series and slightly faster in the second.

Build with `cmake --build build/performance/gcc-release-current --config Release --target benchmark_prepared_quadratic`. Run `benchmark_prepared_quadratic.exe --dense` for the table or omit the option to compare reused and rebuilt box solvers, with separate setup measurements. The paired harness, archives, `run_prepared_reuse_pairs.py`, and per-process results are in `build/performance/results`. The box benchmark keeps the original dimension-32 objective coefficients and adds two dimensions and asymmetric bounds, with an independently certified solution for each distinct term.

A separate exact-rational active-set enumeration checks 12 parameter updates with three variables and five rows. All tight row sets are independent. The GCC archive, current GCC, and current MSVC each passed the 12 cases in cold and warm runs with a `2e-6` comparison tolerance. The largest primal and signed dual errors were `4.44e-16` and `1.11e-15`. The full GCC and MSVC Release suites passed 52/52 and 51/51, and the assertions-enabled GCC QP tests passed. Both compilers passed the dense and box benchmark checks. The GCC archive audit identified `quadratic_program.cpp.obj` as the sole changed member. Five of the 22 prior SciPy harnesses used symbols from that member and were relinked. The other 17 were verified by hash and rerun. All 561 cases and batches passed under SciPy 1.18.1. Source package checks and the evidence hashes are indexed in `build/performance/results/prepared-reuse-provenance.json`.

## Lead frequency response and ARX forecast coverage

For lead evaluation, the complex division is replaced by real and imaginary component formulas in the normalized frequency coordinate `x = w * Tp` or its reciprocal. The calculation weights the correction before applying the second factor of `x`. If the frequency coordinate or its reciprocal is subnormal, the corresponding correction combines the exponents before rounding. This retains a representable imaginary component after `w * Tp` would round to zero or infinity. When the time constants are close, the gain increment is obtained directly from their difference, avoiding subtraction of two rounded gains. The ordinary gain calculation uses a direct ratio and multiplication, with exponent scaling near the endpoints of the representable range.

Build `benchmark_welch_frequency_response` and run with `--lead`. Its three cases each check 16,384 signed frequencies against the direct transfer function, with a relative complex error threshold of `4e-15`. The matched executables use the same compiled harness with GCC 16.2.0, Eigen 3.4.1 and `-O3 -DNDEBUG` on a Windows x64 Ryzen 7 8840HS. Each process runs two warmups and measures nine batches per stage. Two series of 15 alternating process pairs ran on logical CPUs 6 and 8. The ratios below divide the archived time by the updated time.

| Stage | CPU 6 paired ratio | CPU 8 paired ratio |
| --- | ---: | ---: |
| Ordinary | 3.512x | 3.046x |
| Nearby pole and zero | 2.864x | 3.066x |
| Pure gain | 2.411x | 2.394x |

The update was faster in every pair, with disjoint timing ranges for the six comparisons. The sweep measures response evaluation with a fixed stage. It excludes stage design and state-space realization.

The ARX `--forecast` profile plants full trajectories with a nonzero output prefix and three input channels. Two delayed channels have delays of 7 and 113 samples. A deterministic perturbation of the supplied measurements produces a distinct one-step reference, while the free run continues from its prefix. Both full trajectories agree with their respective references to `1e-10`. Each process warms up each mode twice and reports the median of nine three-call batches, normalized per call. The retained regression also tests an exact cancellation and the transition from measured to generated history.

The trial split the measured and generated lag contributions into two loops, preserving coefficient order and using a common accumulator before the input terms. The two paired rounds used the same compiler, machine, and process order as the lead comparison. One-step ratios were mixed. The free-run ratios were 0.779x / 0.884x at 1,024 samples, 0.932x / 0.927x at 8,192, and 0.976x / 1.000x at 32,768. The original loop remains in use. Build `benchmark_arx_identification` and run with `--forecast` to exercise the two forecast modes. Raw process timings and `run_lead_arx_pairs.py` are under `build/performance/results`.

An independent exact-rational lead reference passed all 28 cases on both updated compilers, with a maximum error of one ULP. The archived GCC reference had ten component failures. The full GCC and MSVC Release suites passed 52/52 and 51/51. Both compilers also passed the lead sweep, prime and smooth Welch checks, and ARX forecast checks. The GCC build with assertions enabled passed the lead and Welch regressions. The archive comparison found 41 byte-identical object members. The Welch reference driver alone was relinked, and all 561 prior SciPy cases and batches passed on rerun. Both source archives now include the method inventory CSV referenced above. The proof and artifact hashes are indexed in `build/performance/results/lead-arx-provenance.json`.

## Tall linear least squares and nonlinear solver measurements

Batch least squares shares the compact QR/SVD reduction used by ARX. For at least four rows per column, pivoted Householder QR reduces the max-normalized design to a square triangular factor. The solver applies the reflectors to the single observation vector and computes the SVD of that factor. It restores the singular values and column order, then evaluates the residual in the input coordinates. This avoids forming the tall left singular-vector matrix. For the tall path, the default relative cutoff is the column count times machine epsilon. The absolute floor and the rule that retains a singular value at the cutoff match the local Eigen SVD. Wide designs use the original direct SVD. Tests check the rank on both sides of an exact cutoff and the minimum-norm solution after pivoting a deficient design.

Weighted least squares uses the ordinary row-scaling path when the scaled entries are finite. If a weighted entry overflows, the solver rebuilds the weighted system with a common binary scale and restores the residual norm to the original weighted units. Each weighted entry combines the two exponents before rounding. Zero-weight rows remain suppressed. The regression uses a weighted design entry above the double range and checks an exact coefficient of one and a weighted residual norm of `2^400`. The independent scalar oracle reproduces the archived rejection and checks a zero residual for the corrected solve. A common scale still requires the retained data and reported norm to be representable.

Build `benchmark_least_squares` and run without arguments. The ordinary and weighted cases check planted minimum-norm coefficients, numerical rank, and residual norms against a `2e-8` tolerance. The benchmark reports the median per solve over seven three-solve batches after two warmup solves. Both arms use the same compiled harness. Each paired series comprises 15 alternating processes on logical CPU 6 or 8, using GCC 16.2.0, Eigen 3.4.1, Release `-O3 -DNDEBUG`, and an AMD Ryzen 7 8840HS on Windows x64.

| Design | Ordinary ratio, CPUs 6 / 8 | Weighted ratio, CPUs 6 / 8 |
| --- | ---: | ---: |
| 128 × 8 | 1.207x / 1.259x | 1.408x / 1.397x |
| 512 × 32 | 1.901x / 2.395x | 2.265x / 2.604x |
| 256 × 32, rank 31 | 1.977x / 2.031x | 1.739x / 1.837x |
| 16 × 64 | 1.030x / 1.054x | 0.923x / 1.098x |

Ratios divide the archived time by the updated time. Each 32-column tall case favored the update in at least 29 of 30 pairs. The smallest cases and the wide controls have overlapping process ranges. The wide weighted case varies between series.

The nonlinear benchmark exercises analytic and central-difference Jacobians at 4, 16, and 32 parameters, with three residuals per parameter. All cases take four iterations and check forward error, residual norm, and analytic stationarity to `2e-7`. The Levenberg–Marquardt kernel was left unchanged in this comparison. Timing variation in those controls gives the baseline for subsequent nonlinear work. Per-process results and the paired runner `run_dense_ls_pairs.py` are under `build/performance/results`.

A separate exact-rational reference passes 15 linear cases, three nonlinear steps, and the weighted overflow fixture on both compilers. The largest scaled coefficient and norm differences in the ordinary reference run were `4.52e-16` and `1.23e-16`. The full GCC and MSVC suites pass 52/52 and 51/51, and the assertions-enabled GCC optimization and ARX tests pass. The GCC archive comparison found two changed object members and 40 identical. The ARX comparison driver was relinked, the other 21 prior drivers were verified by hash, and all 561 prior SciPy comparisons passed. Source, package, and verification artifact hashes are indexed in `build/performance/results/dense-ls-provenance.json`.

The pre-change probes in `build/performance/results/dense-ls-range-followup.log` identified three further range failures. With explicit relative cutoff zero, scalar and weighted designs at `2^-1070` and `2^-1200` returned rank zero and coefficient zero, although the exact rank and coefficient were one. The nonlinear residual `2^600 (x - 1)` at `x = 0` returned numerical failure before its first step. The subsequent range work addresses these fixtures.

## Least-squares range recovery and LM workspace reuse

When a user specifies a relative cutoff, the batch solver normalizes extremely small designs before SVD. The weighted branch also checks whether row scaling formed a subnormal value or rounded a nonzero product to zero. It can rebuild the system from the separated coefficient and weight exponents, dropping only the rows with zero weight. Coefficients and rank are determined in the common scaled units, and the reported residual norm is mapped back to the original observation units. A range check reports a failure if the common scale would erase nonzero values or the solved coefficients or reported norm are out of range.

The nonlinear solver compares a scaled column dot product to the original absolute gradient tolerance when a raw gradient overflows or the stopping tolerance is extremely small. The rare path keeps product exponents separately and includes a bound for contributions lost during scaling. This allows it to distinguish a confirmed nonstationary point from an unresolved comparison. The augmented QR uses separate binary scales for the Jacobian with its square-root damping and for the informative residual. The recovered step, accepted-point residual, and trial comparisons remain in physical units. A zero-Jacobian row still contributes to the actual residual norm and can affect trial acceptance, while its size cannot trigger QR normalization.

The ordinary augmented QR path reuses its matrix, right-hand side, and decomposition workspace between trials of a single solve. Iterations on a fixed-size problem no longer reconstruct these buffers for each trial. The wide reduced-space path is unchanged. The `--stiff-lm` workload uses four residuals per parameter and exercises analytic and central-difference Jacobians at 8, 16, 32, and 64 parameters. The benchmark checks the whole solution, residual norm, and analytic stationarity within `2e-6`, `2e-7`, and `2e-9` respectively. The two timing arms use the same seven batches of three solves after two warmup solves. Both report matching iteration counts, residual calls, Jacobian calls, and checksums.

| Parameters | Central differences ratio, CPUs 6 / 8 | Analytic ratio, CPUs 6 / 8 |
| ---: | ---: | ---: |
| 8 | 1.053x / 0.909x | 1.053x / 1.101x |
| 16 | 1.020x / 0.973x | 1.005x / 1.036x |
| 32 | 1.186x / 1.381x | 1.279x / 1.337x |
| 64 | 1.160x / 1.083x | 1.176x / 1.012x |

Ratios divide archived time by updated time. Each series has 15 alternating process pairs using the same linked harness and GCC 16.2.0, Eigen 3.4.1, and Release `-O3 -DNDEBUG` on a Windows x64 Ryzen 7 8840HS. The process ranges overlap at every width. The 32-parameter workload favors the update in both rounds for both Jacobian methods. Timings are mixed for smaller cases and for the ordinary benchmark. Build `benchmark_least_squares` and run with `--stiff-lm` for the table or without arguments for the ordinary controls. `run_ls_range_pairs.py` and the raw pinned timings are in `build/performance/results`.

Both compilers passed 28 independent checks each, including the previous 19 linear and nonlinear checks and nine new range checks. The original three range probes now return rank one and the exact coefficient or minimizer. Tests also verify a physical damping step of `32/17` when each term of a significant gradient would round to zero, and retain the full residual norm for a large constant row. The full GCC and MSVC suites passed 52/52 and 51/51, and the assertions-enabled optimization test passed under GCC. The archive comparison found changes in `optimization.cpp.obj` and `robust_least_squares.cpp.obj`. One of the 22 prior SciPy harnesses was relinked and 21 were verified by hash. All 561 cases and batches passed on rerun. The package checks and evidence hashes are recorded in `build/performance/results/ls-range-provenance.json`.

## LM stopping under product cancellation

The scaled stopping check now splits each product of normalized fractions into its rounded value and a fused multiply-add remainder. Their sum retains the information needed when leading products cancel. The accumulation tracks the roundoff of both components and bounds contributions that become subnormal after scaling. It compares the resulting interval against the tolerance in exponent form. If the error interval crosses the stopping threshold and the other columns cannot establish nonstationarity, the solver reports numerical failure at the last accepted point. The same check applies when large finite gradient products risk cancellation.

The exact regression constructs products at scale `2^1200` whose difference is `-2^1096`. Rounded products alone previously led to success at the initial point. A second fixture scales the Jacobian and residual down so both products are finite. The exact-cancellation control has a zero initial gradient and still returns success at iteration zero. The independent binary-rational oracle also checks sign, row permutation, and tolerance equality and separation at subnormal gradient scales. It reported seven false initial successes in the archived binary and zero in both updated compilers across its 14 cases. All 561 earlier SciPy checks passed again. The only changed GCC archive object was `optimization.cpp.obj`, and the ARX driver was the only prior comparison requiring relinking.

## Final build and package verification

The native Release checks use GCC 16.2.0 and MSVC 19.50.35721 with Eigen 3.4.1 on Windows x64. Both installations were physically moved before configuring a downstream CMake project. Each consumer resolved the package configuration, imported archive, and example sources inside the moved prefix, then ran nine installed examples successfully. The consumer commands are `build/performance/results/platform-audit-relocate.ps1 -Compiler gcc` and the same command with `-Compiler msvc`. The assertions-enabled GCC optimization test passed. The Doxygen verification passed after registering the batched frequency-response example in the public example index.

The Cortex-M4F MinSizeRel archive compiled all 42 sources with GNU Arm xPack 14.2.1 using the commands in [the STM32 build guide](stm32.md). The installed-package smoke produced an ARMv7E-M ELF with EABI5 hard-float and VFP register arguments. Unicorn 2.1.4 started the ELF through its generic C runtime, observed eight controller steps and recorded exit status zero. A separate run changed only the expected value in emulator memory and recorded exit status one after eight steps. The verification script is `build/performance/results/platform-audit-m4f-emulation.py`. This establishes the behavior of that synthetic program in emulation.

Classic ESP32 and ESP32-C3 both built all 42 sources in MinSizeRel and linked the [SDK smoke example](esp32.md). The SDK was Arduino-ESP32 3.3.12 with Arduino CLI 1.5.1 and Espressif GCC 14.2.0. All archive objects and both ELF32 executable headers match the respective Xtensa and RISC-V targets. `build/performance/results/platform-audit-esp.ps1` records the build and link commands. ESP verification covers build and link. Linux and macOS jobs remain defined in CI and had no local runner in this verification. Physical microcontroller execution and timing remain outside these measurements.

All 45 registered timing targets built and ran on the final GCC Release library. `build/performance/results/platform-audit-benchmarks-run.ps1` builds the targets listed in CMake and runs `benchmark_direct_shooting --nonlinear` and the default mode of every other executable. The final smoke log records each exit code. The comparison tables retain the earlier controlled timing runs, since the final smoke ran alongside other builds.

The paired executable archives and results preserve the measured baselines. Reconstructing the initial full baseline byte for byte from the source snapshot alone remains unverified because later benchmark and test overlays were applied. The final suite, source archive, relocated consumer, reference, benchmark, and cross-target evidence is indexed in `build/performance/results/platform-audit-provenance.json`.

## Explicit and tube MPC extension

After the library-wide baseline, explicit MPC and tube MPC began sharing the bounded nominal formulation. The new prepared affine-parametric QP path reuses its fixed factorization, and the tube controller supports this online path and offline explicit policies. The new 43rd implementation unit and its tests are in the method inventory. [Tube derivation, verified workloads, and measured setup crossover](tube-linear-mpc.md)

## Vector-parameter region screening and tube rollout

The comparison baseline is the verified 43-unit tube MPC archive. The scalar region-envelope path and the reused full-region workspace were already present. The vector search now records inequalities that depend on exactly one parameter coordinate. These inexpensive products can exclude a candidate before its full region product. A single-coordinate condition from a zero decision-normal row is common to every region, so the evaluator can test it once. Applicable queries retain the original enumeration order, full halfspace comparison for survivors, and KKT verification before returning a solution.

Before enabling screening, an exponent bound certifies that all region dot products have room to remain finite, including every term that would be skipped. Queries outside that bound run the original full region checks. This preserves the numerical-failure status when an early inequality rejects a region but a later row overflows. Tests also check the first verified law next to a shared boundary and preservation of an incomplete-enumeration status when a common parameter constraint rejects all prepared laws.

Tube MPC uses nominal trajectories for feasibility and command selection. It does not report a quadratic objective. The rollout now computes only the state trajectory, using the same two state-transition products per stage that the cost-reporting linear and explicit planners use. This removes one state-weight product and dot product per state column and one input-weight product and dot product per held input. The public tests use an initial state of `2^600` with an exact zero optimum to reproduce the archived rejection from the constant stage cost. A separate fixture still rejects nonfinite actual or nominal propagation and verifies that the controller does not advance on failure. Both fixtures cover online and explicit nominal planners.

Build `benchmark_tube_linear_mpc` and use `--region-scaling` or `--tube-rollout`. The region cases cover 81, 243, and 729 regions, with 97 interior and saturated queries across early and late regions. Each query batch contains three passes over those inputs. The dense parameter map uses the same analytically clipped decision but mixes the parameter coordinates. It also has a parameter-only inequality and records an infeasible 100-query batch separately. The rollout profiles use 16 or 64 states, one input, horizon eight, and 32 plant updates under bounded disturbances. The first nominal input is compared with scalar Riccati recursion. The benchmarks check region and trajectory equations outside the timed workloads.

The paired runs use GCC 16.2.0, Eigen 3.4.1, and Release `-O3 -DNDEBUG` on a Windows x64 Ryzen 7 8840HS. Each process summarizes seven samples after a warmup. There are 15 alternating process pairs on each of logical CPUs 6 and 8. The same benchmark source is compiled against the corresponding archive and header, since the internal policy layout changes. Ratios divide the archived time by the updated time within a pair.

| Workload | Batch | CPU 6 paired ratio | CPU 8 paired ratio |
| --- | --- | ---: | ---: |
| Diagonal parameter map, 81 regions | Feasible queries | 2.562× | 2.464× |
| Diagonal parameter map, 243 regions | Feasible queries | 4.060× | 4.178× |
| Diagonal parameter map, 729 regions | Feasible queries | 7.603× | 7.370× |
| Dense parameter map, 81 regions | Feasible queries | 0.947× | 0.935× |
| Dense parameter map, 243 regions | Feasible queries | 1.016× | 0.978× |
| Dense parameter map, 729 regions | Feasible queries | 0.957× | 0.899× |
| Dense map, 81 / 243 / 729 regions | Common constraint rejects query | 20.8× / 68.4× / 208.2× | 21.4× / 73.9× / 246.0× |
| Tube MPC with 16 states | Rollout and update sequence | 1.253× | 1.226× |
| Tube MPC with 64 states | Rollout and update sequence | 1.783× | 1.599× |

The diagonal query batches and the common-constraint infeasible batches favored the update in all pairs. Dense feasible ranges overlap and several cases slow down by the paired median. The 729-region diagonal preparation also took longer in the CPU 8 series, with a paired ratio of 0.881×. The screen adds at most one axis index and two scalars per candidate row, with shared tests stored once and region offsets stored separately. An alternative that moved the per-region dispatch outside the loop did not consistently recover the dense feasible slowdown, so the simpler implementation was kept. The 64-state rollout ranges separated in both series. Setup for the rollout cases showed mixed timing. The raw samples and `run_mpqp_search_pairs.py` are in `build/performance/results`.

The exact-rational explicit QP oracle passed 175 queries on each compiler, covering 99 verified plans, 27 budget-limited queries, and 49 infeasible queries. Maximum primal and KKT errors were `9.67e-16` and `7.32e-15`. All 561 prior SciPy cases passed after the replay checked the hashes and link dependencies of all 22 executables. The four modified GCC archive members were `explicit_linear_mpc.cpp.obj`, `mpc.cpp.obj`, `parametric_quadratic_program.cpp.obj`, and `tube_linear_mpc.cpp.obj`. The final GCC archive hash matched the measured candidate.

The final GCC and MSVC Release suites passed 54/54 and 53/53. Each relocated installation ran ten consumer examples, and the assertions-enabled GCC build passed all three affected test programs. The affected objects were rebuilt for STM32 Cortex-M4F, ESP32, and ESP32-C3 against each target's verified feature archive. Each 43-object archive passed architecture inspection and linked its package smoke. An additional Cortex-M4F consumer used both nominal MPC backends in Unicorn: it accepted the zero command at `2^600`, verified the next disturbance, and rejected the unrepresentable transition at `2^1023` while preserving the previous controller state. Both targets beyond the Cortex-M emulation were checked at build and link time. Current verification and artifact hashes are recorded in `build/performance/results/mpqp-search-provenance.json`.

## Prepared affine QP validation and range recovery

The prepared online solver requires a strictly positive-definite Hessian. An exactly symmetric matrix with a positive diagonal and a well-separated Gershgorin lower bound can meet that requirement without a separate Cholesky test. The shortcut leaves a margin of `32 n ε` times the largest diagonal entry before accepting the row-sum comparison. Matrices that the shortcut cannot certify take the existing normalized Cholesky path. The downstream dense QP validator and ADMM factorization still run. The explicit region preparer still computes its Cholesky factor for whitening, so its preparation is unchanged.

The online affine evaluation retains the matrix-vector path for ordinary queries. A nonfinite result or severe cancellation against the affine offset triggers a per-row recomputation. The fallback scales both scalar and vector products. It splits the bounded binary64 fractions into exact products with at most 53 significant bits and sums them in a common binary scale. Direct and scaled `std::fma` trials failed separate range and cancellation checks in the Cortex-M4F emulation environment. The retained split avoids a dependency on the target's FMA accuracy. If the common scale cannot retain a product contribution or the result remains nonfinite, the solver reports numerical failure with infinite residual diagnostics. The fallback covers the tested cancellation against the affine offset and overflowing intermediates. Finite cancellation entirely within an ordinary dot product can still limit its accuracy.

The archived solver could report success for a zero constraint row whose exact upper bound was negative after cancellation. It could also discard a finite linear coefficient or change a finite upper limit from `-1` to `0`. The independent binary-rational oracle checks the resulting feasibility status, solution and KKT conditions. The 70-query corpus includes 56 ordinary cold and warm cases, ten feasible stress solves with representable affine results, and four infeasible stress cases. The archive had eight incorrect successes and six conservative numerical failures. The regressions also retain failure diagnostics for a genuinely unrepresentable affine bound and test a positive-definite non-dominant Hessian on the original validation path.

Build `benchmark_tube_linear_mpc` and run `--prepared-scaling`. The constrained and unconstrained cases use dense positive-definite Hessians at 8, 32, and 64 variables. The 32-variable non-dominant control uses the normalized Cholesky check. Cold and warm batches use twelve planted parameter values and record iteration counts. Separate untimed checks verify primal solutions and KKT conditions. The paired comparison uses the same GCC 16.2.0 Release harness object with both archives, Eigen 3.4.1, and an AMD Ryzen 7 8840HS on Windows x64. There are fifteen alternating process pairs on each of logical CPUs 6 and 8. Each process takes seven timed samples after one warm-up. Ratios divide archived by updated times within a pair.

| Workload | Setup ratio, CPUs 6 / 8 | Cold batch ratio, CPUs 6 / 8 | Warm batch ratio, CPUs 6 / 8 |
| --- | ---: | ---: | ---: |
| 8 variables, constrained | 1.024× / 1.189× | 0.949× / 1.022× | 0.995× / 1.076× |
| 8 variables, unconstrained | 1.240× / 1.304× | 0.999× / 1.051× | 1.016× / 1.020× |
| 32 variables, constrained | 1.074× / 1.015× | 1.062× / 1.065× | 1.071× / 0.994× |
| 32 variables, unconstrained | 1.052× / 1.000× | 1.058× / 0.974× | 1.007× / 1.006× |
| 64 variables, constrained | 1.127× / 1.026× | 1.158× / 0.981× | 1.041× / 0.997× |
| 64 variables, unconstrained | 1.276× / 1.279× | 1.043× / 1.016× | 1.040× / 1.113× |
| 32 variables, non-dominant | 1.216× / 1.097× | 0.989× / 1.073× | 0.973× / 0.994× |

The 64-variable unconstrained setup favored the shortcut in 13 and 14 pairs and had overlapping process ranges. Smaller setup cases and the non-dominant control show more variation. The repeated-solve batches are mixed and retain identical iteration counts on this workload. The final portable runs are under `build/performance/results/prepared-affine-portable-cpu{6,8}`. The earlier unscaled FMA timing trial is archived separately. Use `run_prepared_affine_pairs.py` to reproduce the pinned comparisons.

Both compilers passed all 70 independent queries, including recovery of the ten feasible stress cases. Maximum primal and KKT errors were `2e-10` and `6.88e-12`. The final GCC and MSVC Release suites passed 54/54 and 53/53. Each relocated installation ran ten consumer examples, and the assertions-enabled GCC parametric QP test passed. The archive comparison found `parametric_quadratic_program.cpp.obj` to be the only changed GCC member. The replay verified all 22 prior executable hashes and passed all 561 prior SciPy comparisons.

Cortex-M4F, ESP32, and ESP32-C3 builds each produced a 43-member target archive. The two ESP SDK link checks passed. In Cortex-M4F emulation, an installed-package consumer recovered the optimizer `x = 2` after an overflowing intermediate product, and returned infeasibility with residual `2^-104` for the nearly cancelling zero-row bound. Both checks passed in the same bounded run. The earlier target-runtime probes and the final compiler, package, timing, and reference evidence are indexed in `build/performance/results/prepared-affine-provenance.json`.

Both compilers passed all 70 independent queries, including ten recovered feasible stress solves and four rejected infeasible stress cases. Maximum primal and KKT errors were `2e-10` and `6.88e-12`. GCC passed 54/54 Release tests and MSVC passed 53/53. Each relocated installation ran ten consumer examples. An assertions-enabled GCC test passed. The archive comparison found `parametric_quadratic_program.cpp.obj` to be the only changed GCC member. The 22 previous SciPy drivers were hash-verified and rerun, with all 561 cases passing.

The final archives and smoke links passed for Cortex-M4F, ESP32, and ESP32-C3. In a separate Cortex-M4F installed-package consumer, Unicorn executed both exact scalar recovery cases and exited zero. The large-product check returned the optimum `x = 2`. The zero-row cancellation check returned infeasibility with residual `2^-104`. The direct-FMA trials and the final target run are retained alongside the native timing data. Source, package, and verification hashes are in `build/performance/results/prepared-affine-provenance.json`.

## Disturbance-support-aware tube preparation

Tube MPC now follows structurally nonzero paths from the physically disturbed coordinates through $A$ and through $K$ followed by $B$. Every possible coupling from those coordinates is retained even if the corresponding computed entry of $A+BK$ rounds to zero. The disturbance-supported subspace is then closed under the exact closed-loop dynamics. Its complement keeps exact zero design width and state support, and the returned generator matrix uses only the supported columns of each power. The disturbance check on the original physical box and the sequence of controller state writes are unchanged.

The full closed-loop contraction proof still includes the undisturbed coordinates. With structurally diagonal columns on the undisturbed block, the search computes powers on the supported block and advances the scalar powers and their error bounds on the remaining axes. Their maximum row bound gives the full-system contraction. A coupled undisturbed block uses the dense power calculation, while source and feedback support sums still use only reachable generators. Regressions cover an unstable undisturbed diagonal, a coupled undisturbed block whose initial norm exceeds one, delayed propagation through $A$ and $K$–$B$, and a coupling of `-2^-104` that can disappear in the rounded $A+BK$ matrix.

Use `benchmark_tube_linear_mpc --tube-support-scaling` for the setup and update comparison. The scalar-input models have 16 or 64 states, $F=0.4I$, horizon three, and either two or all physically disturbed coordinates. The complete trajectory, analytic support of the diagonal design box, input and state-error bounds, and inferred disturbance are checked separately from timing. Each update batch has 16 samples. Both arms use the same compiled GCC 16.2.0 Release harness object with Eigen 3.4.1 on a Windows x64 Ryzen 7 8840HS. Each process takes seven timed samples after a warmup. There are 15 alternating process pairs on each of logical CPUs 6 and 8. Ratios divide archived by updated times within a pair.

| Workload | Generator columns, baseline / updated | Setup ratio, CPUs 6 / 8 | Update sequence ratio, CPUs 6 / 8 |
| --- | ---: | ---: | ---: |
| 16 states, two disturbed | 32 / 4 | 1.121× / 1.214× | 0.961× / 1.073× |
| 16 states, all disturbed | 32 / 32 | 0.894× / 1.098× | 0.957× / 1.073× |
| 64 states, two disturbed | 128 / 4 | 1.937× / 1.648× | 1.064× / 0.908× |
| 64 states, all disturbed | 128 / 128 | 0.998× / 1.059× | 0.995× / 1.051× |

All 30 paired setup times favored the updated 64-state sparse case, and the setup ranges separated in both series. Its generator payload fell from 64 KiB to 2 KiB. The smaller and fully disturbed cases have overlapping ranges, and repeated-update timings vary between series. The scripts and raw measurements are under `build/performance/results/tube-support-cpu{6,8}` and `run_tube_support_pairs.py`.

Each native compiler passed the independent reference for three tube geometries, 15 support directions, and ten updates. The archived tube rejected the exact zero-width equality; the retained implementation accepts the feasible plan, rejects an unexpected disturbance, and recovers after a corrected measurement. The full GCC and MSVC Release suites passed 54/54 and 53/53. Each relocated installation ran ten consumer examples. All 561 prior SciPy cases passed again after hash and dependency verification of all 22 executables. `tube_linear_mpc.cpp.obj` was the only changed GCC archive member.

The Cortex-M4F, ESP32, and ESP32-C3 archives rebuilt all affected objects and linked their smoke programs. A Cortex-M4F installed-library consumer in bounded Unicorn emulation verified the zero-width equality, the rejection without advancing state, and recovery. The final source, package, timing, and verification hashes are in `build/performance/results/tube-support-provenance.json`.

A separate Cortex-M4F probe reproduced a remaining nonlinear least-squares issue. For the finite inputs with exact gradient `-2^1096`, the scaled-gradient fallback reported success at iteration zero. The same probe confirmed success for exact cancellation. This reproduces the effect of the target runtime's fused-product rounding on the nonlinear stopping check. Evidence is in `build/performance/results/tube-support-lm-probe-emulation.log`.

## Portable nonlinear least-squares stopping test

The scaled gradient test now shares the exact binary product split used by affine QP recovery. It accumulates the separate product contributions with the existing compensated sum and outward bounds for summation and scaling roundoff. Stopping compares those bounds against the tolerance in physical units. An interval crossing the threshold leaves the stopping test unresolved unless another column establishes nonstationarity. The solver preserves the last accepted iterate on numerical failure.

The ordinary matrix-vector gradient still selects most iterations. When its magnitude appears small enough to stop, a roundoff bound based on the row count and maximum absolute Jacobian and residual entries checks whether the ordinary calculation can certify convergence. If the bound could change that decision, the scaled test evaluates it. This covers the demonstrated false success with large finite products as well as a moderate-scale case whose exact gradient is `-2^-104`. An equality-at-tolerance case and the next smaller tolerance verify the stopping decision on either side of the threshold.

The scaled path skips the raw gradient product when the input range already requires normalization. It computes the residual fractions and exponents once for each gradient check and retains the nonzero normalized products for each column. This avoids repeating exponent extraction and normalization across the two column passes. Portable product splitting still carries up to five exact contributions per nonzero product, and can cost more than the previous fused-product version.

Use `benchmark_least_squares --range-lm` for scaled cases and `--stiff-lm` for the ordinary-scale controls. The scaled cases use paired residuals with opposite signed offsets, one nonlinear update, and a known optimum. The dense control uses a full symmetric parameter transform and the same analytic optimum. GCC 16.2.0 Release compares the same compiled harness object with the archived and updated libraries. Measurements use Eigen 3.4.1 on a Windows x64 Ryzen 7 8840HS, with 15 alternating process pairs on each of logical CPUs 6 and 8. Each process runs seven batches of three solves after two warmup batches. The iterations, callback counts, and checksums were identical across paired runs.

| Scaled workload | Columns | Scale exponent | CPU 6 ratio | CPU 8 ratio |
| --- | ---: | ---: | ---: | ---: |
| Paired rows | 4 | 460 | 1.013× | 0.911× |
| Paired rows | 16 | 460 | 0.954× | 0.984× |
| Paired rows | 32 | 460 | 1.042× | 0.919× |
| Paired rows | 4 | 600 | 0.978× | 0.945× |
| Paired rows | 16 | 600 | 0.930× | 0.941× |
| Paired rows | 32 | 600 | 0.984× | 0.922× |
| Dense Jacobian | 16 | 600 | 0.925× | 0.830× |

Ratios divide archived by updated times. All process ranges overlap. The dense scaled case costs up to about 20% more time by the paired median. The ordinary controls were mostly near parity, with paired ratios from 0.940× to 1.094×. The portable split and stopping guard are retained for correctness. The script `run_lm_split_pairs.py` and raw measurements are under `build/performance/results/lm-split-{range,stiff}-cpu{6,8}`.

Both compilers passed the 59-case exact-rational oracle, including six deliberately unresolved range cases that must return a conservative numerical status. The archived GCC run had eight false initial successes on this corpus. The 70 prepared affine QP references also matched their previous results exactly on each compiler after moving the binary split into the shared helper. GCC and MSVC Release passed 54/54 and 53/53 tests, each relocated package ran ten consumer examples, and the assertions-enabled GCC optimization test passed. The previous SciPy replay passed 561/561 after relinking the ARX driver and checking the other 21 executable hashes.

STM32 Cortex-M4F, ESP32, and ESP32-C3 rebuilt their affected objects and linked their smoke programs. In bounded Unicorn emulation, the Cortex-M4F nonlinear least-squares probe now exits zero for both the nonstationary cancellation case and the exact-stationarity control. The original probe exited one. No physical target was used for the numerical test. Source, package, timing, and verification hashes are in `build/performance/results/lm-split-provenance.json`.

An independent prepared-QP probe reproduced a separate false feasibility decision when the affine offset is zero and cancellation occurs entirely within the row product. The archived solver returned success after rounding the exact zero-normal bound `-2^-104` to zero. Probe output (`build/performance/results/lm-split-affine-probe.log`)

## Cancellation inside prepared affine QP dot products

The prepared solver now caches the largest absolute gain in each row. One row-wise screening pass compares each affine result with a roundoff bound for the offset and dot product, with room for gradual underflow. An ambiguous row first uses the largest actual product to tighten the bound. If it is still ambiguous, the solver uses the portable product split and compensated summation. Fully constant gains bypass the matrix-vector multiply. When an entire exponent band cancels exactly, recovery can move to a smaller band that the first scale could not represent. An unresolved combination of exponent bands, or a nonzero result rounded to zero, returns `numerical_failure` with infinite residuals and preserves the supplied warm iterate. The search applies to both linear objective coefficients and upper bounds in prepared QPs.

The fixed regressions cover the negative `-2^-104` zero-normal bound, its positive and exact-zero controls, and an active bound where cancellation changes the optimizer to `-4` and its multiplier to `4`. They also cover cancellation in an unconstrained objective, a subnormal parameter with a large gain, two cancelling exponent bands above a `-2^-1000` remainder, and a negative result below binary64 range. The independent Python oracle derives scalar solutions and feasibility from exact dyadic products. Its 366 queries permute terms, mix ordinary and extreme scales, verify exact representable infeasibility residuals, and check failure diagnostics. The frozen GCC archive failed 176 queries. The updated GCC archive returned 320 valid solutions, 40 exact infeasibility results, and six conservative below-range failures. The 162-query initial corpus is retained as a separate regression record.

Build `benchmark_tube_linear_mpc` and run `--affine-dot`. Both versions solve the same deterministic QPs with dense affine objectives, 16 distinct parameter vectors, and constant or dense affine bounds. Parameter dimensions are 16 and 64 for the 8- and 32-variable cases. Three quarters of the constraint rows have zero normals. All bounds are inactive, so the analytic solution is `-G*theta`, with positive slack and zero multipliers. Each timed sample takes 48 cold queries or 192 queries with the analytic solution as a warm start. The latter exits at zero ADMM iterations and measures the early-exit path. Cold verification totaled 256 iterations for the 8-variable case and 238 for the 32-variable case on both versions. The harness also measures setup and retains `--prepared-scaling` for the established active-set and unconstrained controls.

The same harness source and GCC 16.2.0 Release options `-O3 -DNDEBUG` were used with each revision's header and static archive, with Eigen 3.4.1 on Windows x64 on a Ryzen 7 8840HS. Each process takes seven timed samples after a warmup. There are 15 alternating process pairs per logical CPU, with affinity inherited by the benchmark processes. Ratios divide archived by updated times within each pair. The CSVs preserve the median, minimum, and maximum of the process samples and the count of faster pairs.

| Workload | Setup ratio, CPUs 6 / 8 | Cold ratio, CPUs 6 / 8 | Warm ratio, CPUs 6 / 8 |
| --- | ---: | ---: | ---: |
| 8 variables, 64 constant bounds | 0.965× / 0.945× | 1.000× / 1.038× | 1.093× / 1.270× |
| 32 variables, 256 constant bounds | 1.037× / 0.960× | 1.073× / 1.091× | 1.407× / 1.535× |
| 8 variables, 64 affine bounds | 0.944× / 1.053× | 0.870× / 0.974× | 0.947× / 0.935× |
| 32 variables, 256 affine bounds | 1.005× / 0.874× | 1.020× / 1.084× | 1.015× / 0.963× |

The 32-variable constant-bound warm cases favored the update in 29 of 30 pairs. Median times for 192 queries were 1.760 versus 1.187 ms on CPU 6 and 1.836 versus 1.311 ms on CPU 8. The respective process ranges were 1.357–4.190 versus 0.986–1.677 ms and 1.396–6.458 versus 1.000–1.491 ms. Cold-query and setup effects were smaller or mixed. The 8-variable dense cold batch slowed by about 15% in the CPU 6 series and about 3% in CPU 8. The existing `--prepared-scaling` controls also showed mixed timings with unchanged iterations. The dense screening cost is retained for numerical reliability.

The local audit records were written under `build/performance/results`. The historical timing script `run_affine_dot_pairs.py` was run with 15 pairs on logical CPUs 6 and 8. The oracle `affine-dot-oracle-bands.py` used an executable built from `affine-dot-oracle-bands-driver.cpp` and the matching baseline header from `affine-dot-baseline-include`. CPU 6 timings (`build/performance/results/affine-dot-pairs-cpu6/summary.csv`), CPU 8 timings (`build/performance/results/affine-dot-pairs-cpu8/summary.csv`)

GCC and MSVC each passed the 366-case and 162-case exact references, the earlier 70 prepared affine QP references, and the 59 nonlinear least-squares references. The frozen MSVC archive also failed 176 of the 366 queries. Release CTest passed 54/54 with GCC and 53/53 with MSVC. An assertions-enabled GCC test passed. The archive comparison found 41 identical members out of 43. The changed members were `parametric_quadratic_program.cpp.obj` and `tube_linear_mpc.cpp.obj`. All 561 prior SciPy cases passed after verifying the hashes and link dependencies of all 22 executables.

Each relocated Release installation ran ten consumer examples. Cortex-M4F, ESP32, and ESP32-C3 rebuilt their affected objects, retained 43 members per archive, and passed the standard SDK smoke links. A separate Cortex-M4F consumer used the relocated archive and made five prepared QP calls in bounded Unicorn emulation. It verified the negative exact bound, its positive control, an exact `-1` bound remaining after overflowing products cancel, a below-range failure with the warm iterate preserved, and reuse after failure. The run exited zero after 222,474 instructions. No physical target was used. Reproduction scripts and artifact hashes are indexed in `build/performance/results/affine-dot-provenance.json`.

At that revision, a separate probe found that explicit region evaluation accepted a plan for the exact zero-normal bound `-4`, while the prepared solver reported infeasibility with residual `4`. Both accepted the corresponding positive control. Explicit probe (`build/performance/results/affine-dot-explicit-probe.log`)

## Explicit QP affine recovery and active-set preparation

The explicit evaluator now recovers cancellation in the original affine objective and bounds with the same arithmetic as the prepared solver. An exact zero constraint normal with a negative bound blocks success regardless of row scaling. When recovery changes an affine value, the solver uses its prepared Hessian factor and reconstructs candidates for the stored active sets in enumeration order. The same whitened QR projection used for offline preparation applies to the recovered right-hand sides. The evaluator checks the resulting candidate against the original feasibility, stationarity, and complementarity conditions. If no reconstructed solution verifies, numerical limitations and incomplete enumeration remain visible. In particular, unrecoverable overflow in the stored region search takes precedence over an unresolved feasibility decision.

The exact scalar cases recover a bound of `-4`, its active solution and multiplier `(-4, 4)`, and an objective whose optimum changes active set in the two-state coupled test. Exact ties retain the first verified law. Other regressions check the positive and zero feasibility controls, cancellation of products that overflow binary64, and the precedence of genuine overflow in both original coefficients and stored regions. On the independent 61-query corpus, the archived GCC evaluator failed 24 cases. The updated GCC evaluator returned 53 verified solutions, six exact infeasibility outcomes, and two expected overflow outcomes. The earlier 175-query explicit-region corpus and the 366-query prepared-affine corpus reproduced their archived output rows exactly on GCC.

During setup, zero-normal and rank-rejected sets are discarded before allocating the primal and multiplier law matrices. The enumeration budget and the counts of candidate sets and stored regions are preserved. During evaluation, a shared single-coordinate zero-normal bound can reject an infeasible query before forming the original affine products. This shortcut certifies the physical bound's negative sign and checks exponent headroom for both original affine data and stored halfspaces. Queries outside that guard retain the full numerical checks.

Run `benchmark_tube_linear_mpc --explicit-dot` for three- and five-variable coupled affine policies with 27 and 243 regions. Each workload uses 48 deterministic parameter vectors with interior and saturated solutions. The parameter-only variant adds two zero-normal rows and includes queries on their boundary. An independent clipped solution and KKT check runs outside the timing loop. A timed batch makes 144 queries. The established `--region-scaling` mode supplies 81-, 243-, and 729-region controls and a separate batch of 100 queries rejected by a shared condition. The measured binaries use the same source with each revision's header and archive, GCC 16.2.0 `-O3 -DNDEBUG`, and Eigen 3.4.1 on Windows x64 on a Ryzen 7 8840HS. Fifteen alternating process pairs ran on each of logical CPUs 6 and 8. Each process takes seven timed samples after a warmup. Ratios divide archived by updated times within a pair.

| Workload | Setup ratio, CPUs 6 / 8 | Feasible query ratio, CPUs 6 / 8 | Shared rejection ratio, CPUs 6 / 8 |
| --- | ---: | ---: | ---: |
| Coupled, 3 variables | 1.108× / 0.980× | 0.889× / 0.909× | |
| Parameter-only rows, 3 variables | 1.045× / 1.067× | 0.901× / 0.908× | |
| Coupled, 5 variables | 1.155× / 1.055× | 0.885× / 0.949× | |
| Parameter-only rows, 5 variables | 1.227× / 1.147× | 1.112× / 1.000× | |
| Dense parameter map, 81 regions | 1.084× / 1.099× | 0.972× / 0.943× | 7.833× / 7.167× |
| Dense parameter map, 243 regions | 1.075× / 1.195× | 0.996× / 1.116× | 7.692× / 8.474× |
| Dense parameter map, 729 regions | 1.029× / 1.171× | 0.967× / 1.040× | 7.692× / 8.083× |

Setup for the five-variable policy with parameter-only rows was faster in 27 of 30 pairs. The process ranges overlap. The shared-rejection batches were faster in all 90 pairs across the three region counts. Median process times for 100 rejected queries were 0.0092–0.0156 ms before the change and 0.0012–0.0013 ms afterward. The process ranges across the series were 0.0085–0.0204 ms and 0.0012–0.0028 ms respectively. Feasible query timings were mixed. The coupled five-variable case took up to 13% longer by paired median. The four coupled workloads retained their analytical solutions, region counts, and checksums. The historical timing command used `run_explicit_dot_pairs.py --cpu 6 --pairs 15 --out <new-directory>`, repeated with CPU 8. CPU 6 timings (`build/performance/results/explicit-dot-final-cpu6/summary.csv`), CPU 8 timings (`build/performance/results/explicit-dot-final-cpu8/summary.csv`)

GCC and MSVC each passed the 61 exact explicit queries. Both frozen archives failed the same 24 cases. Each final compiler reproduced its previous outputs for the 175 explicit-region and 366 prepared-affine queries. Release CTest passed 54/54 with GCC and 53/53 with MSVC, including the previous boundary-order and numerical precedence tests. Each relocated installation ran ten consumer examples. An assertions-enabled GCC test passed. The archive comparison found three changed members out of 43. All 561 prior SciPy cases passed across 22 hash-verified drivers.

Cortex-M4F, ESP32, and ESP32-C3 rebuilt their affected objects and linked their standard smoke programs. A Cortex-M4F installed-package consumer completed seven explicit policy calls in bounded Unicorn emulation, covering zero-normal feasibility, an active bound, cancellation after intermediate overflow, and genuine overflow. It exited zero after 186,114 instructions. Both targeted ESP firmware images passed architecture inspection and contain the public explicit evaluator symbol. The ESP checks were link-only. Reproduction scripts and artifact hashes are indexed in `build/performance/results/explicit-dot-provenance.json`.

Two further range gaps were reproduced at this revision. Linear and explicit MPC both returned numerical failure for the one-stage scalar problem with exact cost `2^1023`, because the unhalved quadratic overflowed. At `x=2^511` both returned the expected finite cost, and `x=2^513` gave a genuinely unrepresentable cost. Additional rank-one penalties reproduced failure when the exact objective was zero or retained a finite term after cancellation. Robust nonlinear least squares with squared or Huber loss rejected a raw gradient outside binary64 while the starting objective was exactly `2^899` and the minimizer was `2^-150`. Range probe source (`build/performance/results/explicit-dot-followup-probe.cpp`), Range probe output (`build/performance/results/explicit-dot-followup-probe.log`)

## MPC objective range and robust least-squares gradients

The reporting MPC rollout reuses one weighted state/input workspace across the horizon. It retains the ordinary stage order and state propagation. If the reported objective is nonfinite while the predicted states and inputs are finite, it evaluates the half-quadratic objective from the existing trajectory. The fallback accumulates exact signed binary triple products across the stage and terminal terms, then rounds the sum once to binary64. This recovers intermediates outside binary64 and cancellations between widely separated scales. Genuine overflow still withholds the command. Symmetrization preserves already symmetric weights, including subnormal entries whose halves would round to zero.

Robust nonlinear least squares evaluates its existing normalized gradient without gating it on the raw gradient. After an improving trial, an overflowing predicted reduction is recomputed from the equilibrated weighted model with power-of-two scaling. This changes damping prediction while the actual loss decrease still governs acceptance. The squared-loss objective can also recover a finite half-square when its unhalved norm overflows. Tests exercise squared and Huber loss, a mixed clipped case, exact stationarity, and preservation of the accepted point on genuine failure.

The combined independent oracle has 16 MPC fixtures run through both controllers and 22 robust least-squares fixtures. It checks full trajectories, commands, exact dyadic costs, analytic fits, and the normalized gradient. The updated GCC and MSVC versions each passed all 54 checks, with 50 solutions and four expected range failures. Both frozen archives failed 32 checks. The standalone accumulator also matched all 480 exact-rational results on both compilers, including subnormal rounding, ties at the finite range boundary, cancellation, and a 1,601-term sum.

`benchmark_tube_linear_mpc --mpc-reporting` measures setup and repeated queries separately for 4 states and horizon 8, and for 16 states and horizon 32. Each explicit policy has one region. The verifier uses an independent scalar Riccati recursion for the actuated coordinate and direct propagation and cost summation for the remaining states. A measured batch contains three passes over 16 states. Archived and updated outputs agreed on checksums and online iteration totals of 1,322 and 2,177 across the validation queries. `benchmark_robust_least_squares` checks moderate Huber fits with 8, 32, and 64 parameters. The robust benchmark compares solution, objective, rank, uncertainty, and iteration count. It measures the complete solve without a separately prepared object.

The two variants link the same GCC 16.2.0 Release harness object with Eigen 3.4.1 on Windows x64 on a Ryzen 7 8840HS. Fifteen alternating process pairs ran on each of logical CPUs 6 and 8. Each MPC process takes seven timed samples per batch after a warmup. Each robust process takes nine timed solves after two warmups. Ratios divide archived by updated times within a pair.

| Workload | Setup ratio, CPUs 6 / 8 | Query or solve ratio, CPUs 6 / 8 |
| --- | ---: | ---: |
| Online MPC, 4 states | 1.063× / 0.964× | 1.100× / 1.125× |
| Explicit MPC, 4 states | 1.013× / 0.901× | 1.390× / 1.231× |
| Online MPC, 16 states | 0.969× / 1.005× | 1.042× / 1.040× |
| Explicit MPC, 16 states | 0.988× / 1.024× | 1.459× / 1.346× |
| Robust Huber, 8 parameters | | 0.896× / 1.074× |
| Robust Huber, 32 parameters | | 1.016× / 1.024× |
| Robust Huber, 64 parameters | | 1.038× / 1.079× |

The 16-state explicit query batch favored the update in 23 of 30 pairs. The process ranges overlap. The archived and updated medians were 0.262 and 0.193 ms on CPU 6, with ranges 0.238–0.476 and 0.173–0.349 ms. On CPU 8 they were 0.332 and 0.256 ms, with ranges 0.269–0.563 and 0.187–0.374 ms. Setup was mixed. The 8-parameter Huber solve took about 12% longer in the CPU 6 series and was faster in the CPU 8 series. The benchmark measures ordinary operating ranges. The exact fallback and scaled prediction are retained for numerical reliability. The historical comparison used `run_range_pair_timing.py --cpu 6 --pairs 15 --out <new-directory>` and a second run on logical CPU 8. CPU 6 timings (`build/performance/results/range-pair-timings-cpu6/summary.csv`), CPU 8 timings (`build/performance/results/range-pair-timings-cpu8/summary.csv`)

Release CTest passed 54/54 with GCC and 53/53 with MSVC. Each relocated Release package ran ten consumer examples, and the assertions-enabled MPC test passed. The measured GCC archive was byte-identical to the final GCC archive. Archive comparison found changes in `mpc.cpp.obj` and `robust_least_squares.cpp.obj`. All 561 prior SciPy comparisons passed after verifying the hashes and symbol dependencies of all 22 executables. MSVC also passed the 61 explicit-dot, 175 explicit-region, and 366 prepared-affine reference checks.

A Cortex-M4F installed-package consumer completed eight targeted calls in bounded Unicorn emulation. Both MPC planners recovered finite costs and rejected a genuinely unrepresentable cost. Squared and Huber least squares also converged on the overflowing raw-gradient example. The Cortex-M4F run exited zero after 1,142,072 instructions. The ESP32 and ESP32-C3 builds retained 43 members per archive and linked their standard smoke programs. Source, package, timing, and verification hashes are indexed in `build/performance/results/range-pair-provenance.json`.

Two distinct finite-path failures were reproducible at this revision. Both MPC planners returned a finite objective of `0x1p958` for a rank-one cost whose exact value is `0x1.2p958`, an 11.1% underestimate. The overflow-triggered fallback was inactive. The robust solver returned a numerical failure when a weighted Jacobian column norm was `2^1024`, even though the residuals and subnormal optimizer were representable. Follow-up range probes (`build/performance/results/range-pair-followup-probe.log`)

## Finite MPC cancellation and subnormal robust fits

The reporting MPC planners prepare weight metadata once. A conservative Gershgorin bound on the weighted support and an allowance for subnormal roundoff let well-conditioned policies use the ordinary cost sum directly. Otherwise the screen uses maximum stage state and input magnitudes and maximum weight entries to bound roundoff in the matrix-vector products, dot products, and horizon sum. The relative test uses `1e-8` of the computed objective and includes an additive allowance for subnormal operations. A finite result that fails this test is recomputed by the exact accumulator using the already calculated trajectory. The screen also handles weight matrices with small negative eigenvalues within the existing validation tolerance. It checks the objective of the computed trajectory, with propagation and optimization errors governed by their own checks.

Robust least squares now associates an exponent with an exceptionally large or small column norm. It equilibrates the weighted column and restores the physical step without forming the overflowing norm. A common binary shift for the uncertainty factorization retains rank and conditioning in user-scaled parameter coordinates. Standard errors can remain representable after the squared covariance entries have rounded to zero. Huber square-root weights are also recovered when the quotient would underflow. For a tiny actual reduction, the signed loss difference is accumulated before rounding, allowing verified progress even when both reported losses round to zero. The robust damping calculation uses that same scaled reduction. The ordinary residual, acceptance, and covariance formulas retain their usual arithmetic at ordinary scales.

Independent native references check 16 MPC outcomes and 15 robust fits. The GCC update returned 27 correct solutions and four expected limitations, including genuinely unrepresentable optima or objectives. The archived GCC build failed 13 of these checks. A separate 12-case Huber corpus checks extreme thresholds, positive and negative subnormal solutions, a zero column, and stationary or partially clipped cases. All 12 pass on updated GCC. The standalone accumulator agrees bitwise with a Fraction reference for 502 cases with both physical and exponent-separated rounding, including cases with a physical loss below binary64 range.

The immediate baseline is the verified range-pair revision. Use `benchmark_tube_linear_mpc --mpc-reporting` for the established setup and 48-query controls, `--mpc-semidefinite` for strict analytical validation, and `--mpc-semidefinite-timing` to record 128-query batches while retaining baseline status and objectives for comparison. The semidefinite control has exact cost `0.1875`. The near-null fixture has $Q=vv^T+e_3e_3^T$ with $v=(1,3,0)^T$ and $x=(3\cdot2^{50}+1,-2^{50},1)^T$. Its exact cost is 1. The archived benchmark returned approximately `-5.6295e14`; the updated benchmark returns 1 for both planners. Those batches measure different numerical work. Median times for 128 corrected near-null queries were 0.107–0.124 ms online and 0.133 ms with the explicit policy. Raw old times are kept in the CSV without a speedup ratio. The ordinary Huber control is `benchmark_robust_least_squares`.

Measurements used the same GCC 16.2.0 Release options `-O3 -DNDEBUG` and Eigen 3.4.1 on Windows x64 on a Ryzen 7 8840HS. MPC uses the same benchmark source and the matching header for each archive because the prepared controller now stores weight metadata. The robust benchmark links the same compiled harness object against both archives. Fifteen alternating process pairs ran per logical CPU, with seven measured MPC samples per batch after a warmup and nine timed robust solves after two warmups. Checksums, iterations, and solution checks agree on the equivalent workloads. Ratios divide archived by updated times within a pair.

| Workload | Setup ratio, CPUs 6 / 8 | Query or solve ratio, CPUs 6 / 8 |
| --- | ---: | ---: |
| Online MPC, 4 states | 1.090× / 1.021× | 1.060× / 1.014× |
| Explicit MPC, 4 states | 1.062× / 0.965× | 1.000× / 0.981× |
| Online MPC, 16 states | 0.936× / 1.012× | 0.973× / 0.980× |
| Explicit MPC, 16 states | 1.004× / 0.984× | 0.896× / 0.961× |
| Ordinary semidefinite online MPC | | 1.045× / 0.998× |
| Ordinary semidefinite explicit MPC | | 1.002× / 0.971× |
| Robust Huber, 8 parameters | | 0.994× / 0.992× |
| Robust Huber, 32 parameters | | 0.983× / 0.977× |
| Robust Huber, 64 parameters | | 0.953× / 1.027× |

Timings on equivalent workloads were mixed. The 16-state explicit query batch took up to about 12% longer by paired median. On CPU 6 its process ranges were 0.179–0.291 ms before the change and 0.179–0.335 ms afterward. The 64-parameter Huber solve had a paired ratio of 0.953× on CPU 6 and 1.027× on CPU 8. The changes are retained for numerical reliability. The historical comparison used `run_finite_path_timing.py --cpu 6 --pairs 15 --out <new-directory>` and a second run on logical CPU 8. CPU 6 timings (`build/performance/results/finite-path-final-cpu6/summary.csv`), CPU 8 timings (`build/performance/results/finite-path-final-cpu8/summary.csv`)

GCC and MSVC each passed the 31 combined checks, the 12 Huber cases, and all 502 bitwise accumulator cases. Both frozen archives failed 13 of the combined checks and all 12 extreme Huber checks. GCC passed 54/54 Release tests and MSVC passed 53/53. Each relocated Release installation ran ten consumer examples. All 561 prior SciPy cases passed across 22 hash-verified drivers. The changed GCC archive members were `mpc.cpp.obj`, `explicit_linear_mpc.cpp.obj`, and `robust_least_squares.cpp.obj`.

The Cortex-M4F consumer used the relocated package and made two calls to each MPC planner and four robust-fit calls. It verified the exact finite rank-one cost, a zero-cost semidefinite control, exponent-safe columns for both losses, and the two small-threshold Huber cases. Bounded Unicorn execution exited zero after 966,234 instructions. ESP32 and ESP32-C3 rebuilt their affected objects and linked their standard smoke programs. Source, package, timing, and verification hashes are indexed in `build/performance/results/finite-path-provenance.json`.

At that revision, bounded moving-horizon estimation returned to dense factorization after its initial banded SQP step. The existing multiple-shooting measurements separately show the cost of the dense path on longer horizons. [Multiple-shooting phase profile](#opt-in-multiple-shooting-phase-profile)

## Banded BFGS updates for bounded MHE

The estimator assembles and certifies its initial Gauss–Newton curvature in diagonal and lower off-diagonal blocks. The large bounded-window solver retains this seed together with up to four accepted damped BFGS updates. Each update adds one positive and one negative outer product and the existing diagonal shift. A sparse Cholesky factorization of the masked banded base supports the free-coordinate solve. The retained updates enter through a small symmetric correction. Its inertia and conditioning are checked before using the result, and the QP is verified in the original coordinates. A rejected correction or the update cap causes the original dense solver to take over with the same curvature terms. The solver also retains the original identity retry for a rejected initial seed. The unbounded estimator retains its banded first step.

Let $n$ be the state dimension and $H$ the number of intervals. The curvature seed uses $(2H+1)n^2$ stored doubles. The update storage uses at most $8n(H+1)$ more. For the eight-state, 128-interval window, the compact seed uses 131,584 bytes instead of 8,520,192 bytes for the dense seed. Its update array has capacity for 66,048 bytes. These are coefficient-storage counts. Sparse factorization storage, working vectors, and eventual dense fallback have separate costs. With fixed state width and retained rank, storage and factorization work grow linearly in $H$ per free-coordinate solve. The count of active-set changes and SQP iterations still determines total solve time.

Run `benchmark_moving_horizon_estimation --large-bounded` to reproduce the six matched workloads. The discrete transition combines a local quadratic term, nearest-neighbor state coupling, and a known held input. The inputs place each process residual at zero along the planted trajectory to floating-point accuracy. With measurement covariance $R=I+0.125\mathbf{1}\mathbf{1}^T$, observations are chosen as $y=x-Rs$, where $s$ has the stationary gradient signs for the alternating lower and upper bounds. The measurement objective and signed bound multipliers then follow independently from $s$. Both versions start from the same cold state guess and use feasibility and optimality tolerances of `1e-8` and `1e-7`. The harness checks the full trajectory, objective, multipliers, feasibility, and stationarity. Every sample used three SQP iterations and four objective evaluations on both versions.

The same benchmark object was linked to the archived and updated GCC 16.2.0 Release static libraries. Both use `-O3 -DNDEBUG` and Eigen 3.4.1 on Windows x64 on a Ryzen 7 8840HS. Fifteen alternating process pairs ran per logical CPU, with one warmup and three measured complete solves per case in each process. The timings include seed assembly and solver setup. The ratio is the median of the archived time divided by the updated time in each pair.

| State dimension | Intervals | CPU 6 paired ratio | CPU 8 paired ratio |
| ---: | ---: | ---: | ---: |
| 4 | 32 | 2.860× | 2.794× |
| 4 | 64 | 4.561× | 4.599× |
| 4 | 128 | 15.987× | 15.954× |
| 8 | 32 | 3.546× | 3.597× |
| 8 | 64 | 11.921× | 11.733× |
| 8 | 128 | 36.568× | 39.079× |

All 180 workload pairs favored the banded implementation. The eight-state, 128-interval medians were 97.63 and 2.82 ms on CPU 6 and 89.13 and 2.34 ms on CPU 8. The respective process ranges were 89.93–116.67 and 2.29–3.57 ms, and 85.69–111.43 and 2.20–2.57 ms. The historical comparison used `run_banded_updates_timing.py --cpu 6 --pairs 15 --out <new-directory>` and repeat with CPU 8. CPU 6 timings (`build/performance/results/banded-updates-final-cpu6/summary.csv`), CPU 8 timings (`build/performance/results/banded-updates-final-cpu8/summary.csv`)

Separate instrumented runs verified six sparse numeric factorizations per solve on all six fixtures. Each solve used three banded QPs, two with the low-rank correction. None materialized the dense Hessian. On the largest window, sparse setup averaged 0.282 ms and the banded QPs averaged 1.272 ms per solve over four instrumented solves. Those phase times exclude seed assembly and are independent of the paired production timings. The worst planted state and multiplier errors across the instrumented workloads were `2.02e-8` and `2.71e-8`. A separate nonlinear 65-node fixture reached four updates, took a dense fallback, and converged in six iterations with a `3.06e-9` maximum state error. Instrumented work counts (`build/performance/results/banded-updates-route.log`)

A separate Windows process-memory check ran the eight-state, 128-interval workload once per archive, with the same warmup and three solves inside each process. Peak working set decreased from 24.61 to 7.14 MiB and peak commit decreased from 20.17 to 2.57 MiB. These are whole-process operating-system measurements. The paired timing results use their own runs. [Windows memory counters](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex), Archived memory check (`build/performance/results/banded-updates-memory-baseline.log`), Updated memory check (`build/performance/results/banded-updates-memory-candidate.log`)

The separate exact-rational operating-tolerance replay checks nonlinear process terms, correlated observations, fixed and active bounds, and cold and perturbed warm starts. All nine MHE cases met their independent reference on both revisions under GCC. The generic dense SQP comparator met the reference in seven cases. Its two highly correlated cases returned `tolerance_not_met` well away from the reference on both revisions. The strict replay at `1e-9` feasibility and `1e-8` optimality recorded the same near-target and far-target limitations on the two GCC versions. These non-successes are retained in the evidence. Operating replay (`build/performance/results/banded-updates-oracle-operating-gcc.log`), Strict diagnostics (`build/performance/results/banded-updates-oracle-gcc-diagnostics.log`)

MSVC reproduced the operating-tolerance outcomes and the strict limitations. GCC passed 54/54 Release tests and MSVC passed 53/53. Each relocated Release package ran ten consumer examples. The assertions-enabled MHE test passed. The archive comparison found three changed members, `moving_horizon_estimation.cpp.obj`, `multiple_shooting.cpp.obj`, and `nonlinear_program.cpp.obj`. All 561 prior SciPy cases passed with seven relinked and 15 hash-verified reference drivers. The earlier 18-case banded MHE reference retained its total of 91 SQP iterations.

Cortex-M4F, ESP32, and ESP32-C3 rebuilt their affected objects and linked their standard smoke programs. A Cortex-M4F installed-package consumer passed an independent bounded 35-interval MHE case in Unicorn emulation. The instrumented emulation entered the banded solve ten times and exited zero after 29,036,576 instructions. Both targeted ESP firmware images passed architecture inspection and contain the public MHE symbol. The ESP checks were link-only. Source, package, timing, and verification hashes are indexed in `build/performance/results/banded-updates-provenance.json`.

## Stage-local QP solves for constrained multiple shooting

Each linearized shooting defect touches the current state and input and the next state. A path constraint touches the current state and input. The structured solver gathers these rows and the finite variable bounds in stage order. With identity initial curvature, the Powell-damped BFGS approximation has the form $\beta I+UDU^T$, where $D$ contains alternating `+1` and `−1` signs and each accepted update adds two columns to $U$. The selected-row Schur solve uses sparse factorization and a small signed correction restricted to the equality nullspace. The correction's inertia and conditioning are checked before using it. A bounded working-set repair can release a row with an incorrect signed multiplier or add a violated bound.

When prediction misses, the solver can reuse the local sparse rows in the relaxed proximal splitting recurrence. The scaled sparse factor and signed correction are fixed during the attempt. The solver tries sparse active-set polishing at iterations 10, 25, and 100. It checks feasibility, signed complementarity, and stationarity in physical coordinates before returning a step. An unusable factorization, unresolved QP, or rejected structured line search falls back to the existing dense route. The solver can retain the compact curvature after a working-set miss, up to 12 BFGS updates. The dense constraint callback and fallback still require dense storage. Fixed stage width and retained rank bound the sparse QP work per working-set pass or splitting iteration. Total work depends on convergence and whether a dense fallback is needed.

Use `benchmark_multiple_shooting --long-changing` for cold runs of the four-state, two-input nonlinear path-constrained problem with horizons 32 and 64. Each batch contains two successive planted instances with changing path and state-bound activity. The benchmark checks the full trajectory, first command, objective, signed path and state-bound multipliers, dynamic feasibility, and stationarity. Both versions use the same tolerances. The per-batch SQP iteration and function-evaluation counts were 23 and 25 for horizon 32, and 24 and 26 for horizon 64. The maximum independent reference errors were `1.36e-7` and `2.30e-8`, respectively.

The paired runs link the same benchmark object to the immediate banded-updates baseline and the updated archive, using GCC 16.2.0 Release `-O3 -DNDEBUG` and Eigen 3.4.1 on Windows x64 on a Ryzen 7 8840HS. Seven alternating process pairs ran per logical CPU, with one warmup batch per process and three measured two-solve batches. Times include trajectory initialization and solver setup. Ratios divide archived by updated times within each pair.

| Horizon | CPU 6 archived / updated median batch | CPU 6 paired ratio | CPU 8 archived / updated median batch | CPU 8 paired ratio |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 163.19 / 13.87 ms | 12.19× | 166.00 / 14.15 ms | 10.74× |
| 64 | 1079.41 / 27.79 ms | 38.77× | 1077.19 / 28.97 ms | 34.27× |

All 28 workload pairs favored the update. At horizon 64, process ranges were 1063.88–1268.65 ms versus 26.83–34.92 ms on CPU 6, and 894.57–1898.87 ms versus 25.71–226.74 ms on CPU 8. The latter series includes a high updated sample, which is retained in the raw results. The historical comparison used `run_structured_shooting_pairs.py --cpu 6 --pairs 7 --out <new-directory>` and a second run on logical CPU 8. CPU 6 timings (`build/performance/results/structured-shooting-final-cpu6/summary.csv`), CPU 8 timings (`build/performance/results/structured-shooting-final-cpu8/summary.csv`)

Separate instrumented runs counted 96 QPs per horizon across the warmup and the three measured batches. The archived path reached its dense splitting solver 16 times. An active-only trial left eight dense misses at each horizon. The final path used sparse splitting and polishing for those eight misses, at 100 splitting iterations each. All 96 QPs used the structured path, with 88 using added BFGS curvature and zero materializing the dense Hessian. At horizon 64 the archived dense splitting setup and solve phases took 158.90 ms and 3097.03 ms in total. The updated structured phase took 71.34 ms, including 18.95 ms in sparse splitting and polishing. These aggregate phase times are from separate instrumented runs. Archived profile (`build/performance/results/structured-shooting-profile-baseline.log`), Active-only trial (`build/performance/results/structured-shooting-profile-active-only.log`), Final profile (`build/performance/results/structured-shooting-profile-final.log`)

Independent planted references exercise affine and nonlinear multiple shooting, inconsistent warm nodes, and zero-budget and infeasible-initial-state outcomes. A separate redundant-row test uses an identical active path row and input bound. It checks full physical KKT and the sum of the two signed multipliers, since their individual split is nonunique. Both GCC archives passed eight planted solves and their two failure checks, plus four redundant-row solves and two budget checks. The final GCC redundant-row maximum primal and stationarity errors were `1.78e-15`, and the combined-dual error was `3.33e-16`.

GCC and MSVC reproduced the independent results on all 16 records, including the expected failure statuses. The Release suites passed 54/54 and 53/53 respectively. Each relocated Release package ran ten consumer examples, and the assertions-enabled multiple-shooting test passed. The archive comparison found three changed members, `multiple_shooting.cpp.obj`, `nonlinear_program.cpp.obj`, and `moving_horizon_estimation.cpp.obj`, the latter calling the shared internal SQP function. All 561 prior SciPy cases passed after relinking seven affected drivers and checking the other 15 executable hashes. The replay matched the preceding numerical output byte for byte.

The Cortex-M4F consumer used an installed package to solve a 32-interval nonlinear shooting problem with alternating active input and path bounds. Bounded Unicorn emulation verified the first input, planted trajectory, objective, and signed multipliers, and recorded three structured QP calls before exiting zero after 8,574,434 instructions. ESP32 and ESP32-C3 rebuilt their affected objects and linked their standard smoke programs. Both targeted firmware images passed architecture inspection and contain the public multiple-shooting symbol. These two targeted ESP checks were link-only. Reproduction scripts and artifact hashes are indexed in `build/performance/results/structured-shooting-provenance.json`.

## Final optimization coverage audit

The final GCC archive contains the 43 implementation units in the method inventory. Each maps to a registered test executable and a benchmark workload. All 46 registered benchmark executables passed the final smoke run, which verifies that their checks still execute on the current library. These smoke times are separate from the archived, matched-process comparisons for the individual changes. The final source archive checks require the structured QP header and compare each packaged file with the workspace. [Method inventory](performance-method-inventory.csv), Benchmark smoke results (`build/performance/results/structured-shooting-closeout-benchmarks-summary.csv`)

The numerical evidence includes the explicit-region, prepared affine QP, and tube MPC reference cases from the earlier milestones, the final 561-case replay, and the direct bounded MHE and constrained-shooting checks. Local convergence limits, the dense nonlinear callback storage, and the numerical and rank conditions for taking a structured path remain documented alongside each result. The timings apply to the stated fixtures and toolchains.

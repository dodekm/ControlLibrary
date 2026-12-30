# Numerical benchmarks

Build the optional model benchmark with `cmake --build build --config Release --target benchmark_model_numerics`. It compares automatic and central-difference Jacobians for a six-variable nonlinear vector function with a known analytical Jacobian. The program reports the median of three batches of 10,000 evaluations for each method and the error on a fixed point. Each batch exercises slightly different inputs.

The same program integrates a linear pair with rates −1 and −1000 using Dormand–Prince and implicit Euler at the same requested tolerances. It reports accepted and rejected steps, elapsed time, and endpoint error against the exact solution. Different method orders and error estimators lead to different observed errors. The test case helps assess a choice for the specified model and tolerance.

Build `benchmark_iterative_lqr` in Release to compare finite-horizon LQ solves against an independent Riccati recursion. It checks the complete state and control trajectories, objective, and gradient before reporting solve time for deterministic 8-state/2-input and 16-state/4-input workloads. The optional `--nonlinear` mode profiles a 16-step scalar nonlinear problem, checks its rollout and decreasing objective history, and compares control gradients with centered finite differences. A separate unit test covers nonfinite full-step recovery; the benchmark does not measure rejected-trial fallback. Paired baselines and allocation counts are recorded in the [performance report](performance-optimization.md#iterative-lqr-rollout-vector-reuse) and [nonlinear scalar iLQR profile](performance-optimization.md#nonlinear-scalar-ilqr-profile).

Build `benchmark_differentiable_models` in Release to profile continuous model linearization with analytic, automatic, and central-difference Jacobians at 4, 16, and 64 states. It compares all state, input, and parameter blocks with the analytic reference before timing. The finite-difference workspace change and paired results are recorded in [the performance report](performance-optimization.md#direct-block-finite-difference-linearization).

Build `benchmark_krylov` in Release for a matrix-free Jacobi-preconditioned conjugate-gradient solve with a manufactured solution. It checks the solution, explicitly recomputed residual, iteration count, and callback counts at dimensions 1,024, 8,192, and 32,768. The preconditioned spectrum is bounded independently of the dimension. The paired baseline and timing procedure are documented in [the performance report](performance-optimization.md#pcg-fast-path-for-residual-norms).

Build `benchmark_controllers` in Release to profile 100,000-sample PID, MRAC, and sliding-mode sequences and SISO pole placement at 4, 8, and 12 states. It checks the online controller recurrences and assigned poles before reporting timings. The pole-placement workspace changes and paired results are recorded in [the performance report](performance-optimization.md#pole-placement-workspace-reuse).

Build `benchmark_nonlinear_modeling` in Release to profile autonomous nonlinear continuous-system linearization at 4, 16, and 64 states. It compares all dynamics and output Jacobian blocks and operating-point values against analytical references. The perturbation-vector workspace change and paired results are in [the performance report](performance-optimization.md#reused-perturbation-vectors-in-nonlinear-linearization).

Build `benchmark_analysis` in Release to profile controllability and observability matrix assembly, SVD rank checks, and batches of continuous/discrete frequency responses at 4, 16, and 64 states. It checks exact nilpotent-system block matrices, full rank, and the analytic transfer response before timing. Current baseline measurements and their coverage limits are in [the performance report](performance-optimization.md#analysis-baseline-profile).

Build `benchmark_interconnections` in Release to profile continuous and discrete cascade, parallel sum, and negative-feedback connections with direct and strict controller feedthrough. It validates each composed state update and output against independent equations at 4, 16, and 64 total states. Baseline process measurements and coverage limits are recorded in [the performance report](performance-optimization.md#interconnection-baseline-profile).

Build `benchmark_sampled_simulation` in Release to profile a 512-sample held-input RK4 feedback loop at 4, 16, and 64 states. It compares all state, measurement, estimate, and input samples with an exact ZOH closed-loop recurrence. The paired workspace comparison is documented in [the performance report](performance-optimization.md#reused-rk4-intermediate-state).

The [quadratic optimization benchmark](optimization.md#measure-repeated-solves) covers repeated solves with cached Hessian data. Record compiler, build configuration, Eigen version, and machine when comparing timings.

## Linear Gaussian noise covariance estimation

Build `benchmark_linear_gaussian_noise_em` in Release. The optional executable
profiles three accepted covariance updates and four actual E steps on nine
synthetic fixtures: scalar trajectories from 32 to 1,024 nodes and coupled
models from 4 to 32 states, with whole-node missingness and fixed full Q or R
or simultaneous diagonal estimates. Before timing each fixture, an independent
dense joint observed Gaussian checks initial/final likelihood; direct
conditioning of the independent latent process/measurement noises also checks
posterior residual moments on six fixtures. It verifies actual work, unchanged
fixed blocks and numerically nondecreasing observed likelihood. Nine calibrated
batches report complete EM elapsed times, with the independent reference
excluded from those batches. Tracked workspace entries are not process RSS.
The benchmark is synthetic and method/fixture-specific, not evidence of
statistical identifiability or a general speedup. See the [method guide](linear-gaussian-noise-em.md).

## Constrained optimization, regression, and explicit MPC

Build `benchmark_cross_domain_methods` in Release. The executable checks three fixed problems against analytical solutions and prints the solutions and numerical diagnostics. The same problem data were evaluated in MATLAB R2025b Update 2. A separate C++ case compares online and explicit linear MPC at the same horizon, weights, bounds, and sampled states. The benchmark reports explicit preparation time, largest input difference, and elapsed time for 10,000 complete plans per method.

| Problem | ControlLibrary | MATLAB R2025b Update 2 |
| --- | --- | --- |
| Two-variable convex QP with one equality and finite variable bounds | Solution `(0.3, 1.2)`, objective `−3.72`. Primal and stationarity residuals less than `5e-16`. | `quadprog` solution `(0.300000000004, 1.199999999996)`, objective `−3.719999999997`. |
| Squared distance to a point on a nonlinear equality | Solution `(0.500000034049, 0.250000034034)`, objective `0.124999999993`, feasibility residual `1.47e-11`. | `fmincon` solution `(0.499999992857, 0.249999992857)`, objective `0.125000000000`. |
| GLS with three observations and correlated noise | Coefficients `(1.083333333333, 0.929166666667)`. | `lscov` returned the same coefficients to the digits shown. |

The C++ reference was built with GCC 16.2.0 and Eigen 3.4.1 on Windows x64. The NLP used the default C++ feasibility and stationarity tolerances `1e-6` and `1e-5`. The MATLAB SQP solve requested constraint and optimality tolerances of `1e-10`. The figures establish agreement on the specified fixtures. [MATLAB `quadprog`](https://www.mathworks.com/help/optim/ug/quadprog.html) · [MATLAB `fmincon`](https://www.mathworks.com/help/optim/ug/fmincon.html) · [MATLAB `lscov`](https://www.mathworks.com/help/matlab/ref/lscov.html)

In the scalar, four-step MPC case, the largest input difference across 201 states was `2.94e-8`. The explicit solver examined 163 active sets and stored nine regions after screening empty scalar intervals. One run on an AMD Ryzen 7 8840HS took 0.37 ms to prepare the regions. The median time over three batches of 10,000 complete plans was 10.48 ms for explicit evaluation and 11.23 ms for online MPC. These timings characterize this small problem on that machine. Explicit preparation grows combinatorially with the candidate active sets.

```matlab
H = [4 1; 1 2]; q = [-3; -4];
[x_qp,f_qp] = quadprog(H,q,[],[],[1 1],1.5,[0;0],[0.7;1.2],[], ...
    optimoptions('quadprog','Display','off'));
f = @(x) (x(1)-0.75)^2 + x(2)^2;
g = @(x) deal([],x(2)-x(1)^2);
options = optimoptions('fmincon','Algorithm','sqp','Display','off', ...
    'OptimalityTolerance',1e-10,'ConstraintTolerance',1e-10,'StepTolerance',1e-12);
[x_nlp,f_nlp] = fmincon(f,[0.9;0.1],[],[],[],[],[0.1;0],[2;3],g,options);
A = [1 0; 1 1; 1 2]; y = [1;2.2;2.9];
R = [0.4 0.1 0; 0.1 0.3 0.05; 0 0.05 0.2];
x_gls = lscov(A,y,R);
```

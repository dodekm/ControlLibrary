# Tube-based robust linear MPC

`TubeLinearMpc` regulates the state of a time-invariant discrete plant subject to a bounded additive disturbance. The nominal center $z$ and the nominal input $v$ obey the disturbance-free model. The applied input uses signed ancillary feedback $K$.

$$
x^+ = A x+B u+w, \qquad z^+=Az+Bv,
\qquad u=v+K(x-z).
$$

Supply `feedback` as the matrix $K$ in this equation, including its sign. The controller measures the full state, and disturbance half-widths are in its coordinates. Input bounds apply to every held input. The supplied physical state box is optional.

## Invariant tube and nominal constraints

The error dynamics are $e^+=F e+w$ with $F=A+BK$. The offline search uses a centered box $\overline{W}$ that encloses the user’s disturbance box. The search starts with axes of positive physical disturbance width and follows all structurally nonzero paths through $A$ and through $K$ followed by $B$. A small positive design floor applies only to reachable axes. The remaining axes have exact zero design width and state support. Measurement updates check the original componentwise disturbance limits and permit roundoff only within the design enclosure.

For a verified power $F^s\overline{W}\subseteq\alpha\overline{W}$ with $0\leq\alpha<1$, the controller uses the outer tube

$$
E=\frac{1}{1-\alpha}\bigoplus_{i=0}^{s-1} F^i\overline{W}.
$$

In exact arithmetic, $FE\oplus\overline{W}\subseteq E$. The search tests the closed-loop power in normalized box coordinates and adds a roundoff allowance to power and support evaluations. Constraints on nominal states and inputs use bounds on the coordinate support of $E$ and $KE$, respectively. The input support uses the projected generators directly. Access `tube_terms()`, `tube_contraction()`, `state_margin()`, and `input_margin()` to inspect this preparation. `tube_generators()` exposes the computed generators, and the padded margins give the tightening. This construction follows the finite-sum invariant-set approximation of Raković and colleagues. [Invariant approximations of the minimal robust positively invariant set](https://doi.org/10.1109/TAC.2005.843854)

Each term contributes one generator column per reachable disturbance axis, ordered by state index. The contraction bound still covers the full closed-loop system. When the columns of the unreachable block are structurally diagonal, the search uses reduced matrix powers on the reachable block and scalar powers on the independent axes. A coupled unreachable block keeps the dense contraction check. Exact nonzero paths are determined from the supplied matrices, so rounding or cancellation in the computed $A+BK$ cannot remove an axis from consideration. [Support scaling benchmark and exact equality checks](performance-optimization.md#disturbance-support-aware-tube-preparation)

The nominal planner minimizes the same stage and terminal costs as `ExplicitLinearMpc`. Tightened state bounds apply to $z[1]\ldots z[N]$. The current measured state is checked against the physical box. The default planner evaluates an affine-parametric QP with a reusable factorization and shifts the previous successful input sequence for its next warm start. Set `options.explicit_solver` to prepare an explicit nominal policy for a small horizon. Both paths use the same condensed cost and constraints. The controller fixes the nominal center between samples. Formulations that optimize this center and enforce an invariant terminal set can establish stronger recursive properties. [Mayne, Seron and Raković, Robust MPC with bounded disturbances](https://doi.org/10.1016/j.automatica.2004.08.019)

## Sampled use and failure behavior

Call `update(measurement)` and apply `result.command` when `result.complete()` is true. The first successful call starts the center at the measurement. Each successful call verifies the tightened nominal trajectory and applied input, then advances the center and stores the prediction from the returned command. On the next call the difference from that prediction is the inferred additive disturbance. Supply the measurement for that next sample after applying the returned command.

The nominal planner uses the configured quadratic weights during optimization. The returned update reports the trajectories and command. Runtime rollout checks the finite states and hard constraints directly, so an unreported initial-state cost outside floating-point range cannot suppress an otherwise valid command. [Trajectory rollout checks and measurements](performance-optimization.md#vector-parameter-region-screening-and-tube-rollout)

An unsuccessful call leaves the stored center, prediction, and warm start intact. Retry with a corrected measurement for the same sample, or call `reset()` to reinitialize from a later measurement if the plant advanced under a fallback input. A disturbance outside its assumed limits or an empty tightened interval reports `infeasible`. An exhausted search for a strictly contractive power reports `tolerance_not_met`. Unrepresentable preparation or rollout reports `numerical_failure`. A nominal candidate that fails the hard-box check returns `tolerance_not_met` without a command. Invalid dimensions, coefficients, or options throw `std::invalid_argument`.

With a successful nominal plan at each step, the disturbance assumption and the invariant-error tube imply satisfaction of the physical bounds. This finite-horizon implementation uses a terminal cost. A certified terminal set or a separate feasible fallback policy is required for guarantees of recursive feasibility. The application owns that fallback and any stability claim for the overall closed loop.

Build and run `example_explicit_and_tube_mpc` for a sampled position actuator driven by a deterministic sequence of disturbance vertices. The example verifies a direct parametric QP, computes a plain explicit MPC plan, and runs the online and explicit tube planners on separate instances of the same plant.

## Setup and repeated updates

Build `benchmark_tube_linear_mpc` to compare the prepared online and explicit backends. The QP cases have two or three decisions with affine box limits and 48 queries. The scalar tube cases use horizons one through three. The coupled case uses two states, two inputs, and a two-step horizon. Each tube sequence has 32 updates. The scalar cases check the nominal input against a Riccati calculation. The coupled case checks the two trajectories, physical limits, error coordinates, and inferred disturbance. The QP cases check the analytic clipped solution and the returned affine region law.

The table reports two series of eleven pinned GCC 16.2.0 Release processes on a Windows x64 Ryzen 7 8840HS with Eigen 3.4.1. Each process records seven samples after one warm-up. Method execution order alternates across processes. Setup is timed separately. The time ratio divides the prepared online batch time by the explicit batch time, using the warm-started solve for the direct QPs. The setup crossover estimates the number of repeated queries or control updates needed to recover the extra preparation time for these workloads.

| Workload | Online / explicit time, CPUs 6 / 8 | Setup crossover, CPUs 6 / 8 |
| --- | ---: | ---: |
| Parametric QP, two decisions | 10.84× / 10.89× | 4 / 4 queries |
| Parametric QP, three decisions | 10.09× / 10.07× | 14 / 14 queries |
| Scalar tube, horizon 1 | 2.97× / 2.96× | 5 / 5 updates |
| Scalar tube, horizon 2 | 2.82× / 2.82× | 34 / 34 updates |
| Scalar tube, horizon 3 | 2.94× / 2.92× | 251 / 263 updates |
| Coupled tube, horizon 2 | 2.59× / 2.55× | 2,812 / 3,018 updates |

The two direct QPs prepare nine and 27 regions from 11 and 42 examined active sets, respectively. The coupled fixture uses a single explicit region in its measured sequence. Its explicit setup medians were 4.10 and 4.47 ms, while its online setup medians were 0.0105 and 0.0106 ms. The explicit setup scales with the active-set search, and the query cost depends on the number of regions examined. These crossover estimates apply to the stated fixtures. The per-process logs, process ranges, and `run_tube_mpc_benchmark.py` are in `build/performance/results`.

## Numerical verification

The dedicated tests cover exact scalar support radii and saturation, a partially enumerated explicit policy, a coupled disturbance-vertex sequence, subnormal and zero disturbances, and transaction recovery after a rejected sample or reset. The tests also include an empty tightened box, an unstable ancillary gain, and condensed cost data that overflow or round to a singular Hessian. The prepared parametric QP tests exercise signed multipliers, active sides, warm starts, zero-dimensional parameters, and changing constraints and objectives.

An independent exact-rational horizon-two reference checks 60 coupled plans per compiler, including active changes, and six directions against a nonnormal disturbance support series. GCC and MSVC both passed with maximum absolute plan error `6.41e-12`. The full GCC and MSVC Release suites passed 54/54 and 53/53. Each relocated installation built and ran ten examples against the exported `ControlLibrary::ControlLibrary` target. All 561 earlier SciPy checks passed again. Their 22 executable hashes and archive dependencies were checked before reuse.

The Cortex-M4F MinSizeRel build compiled all 43 library units with GNU Arm xPack 14.2.1. A separate public-header program from the installed archive ran in Unicorn. It checked the direct prepared QP primal and dual solutions, two tube MPC commands, and the inferred disturbance, then exited with status zero. The emulator checked the generic Cortex-M4F binary without hardware timing or peripherals. Reproduction inputs and outputs are `build/performance/results/tube-mpc-arm-feature*`.

ESP32 and ESP32-C3 also built all 43 library units in MinSizeRel with Espressif GCC 14.2.0 and linked the existing Arduino-ESP32 SDK smoke for each architecture. These two checks cover static-library compilation and firmware linkage. The final package, test, reference, benchmark, and cross-target evidence is indexed in `build/performance/results/tube-mpc-provenance.json`.

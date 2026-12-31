# ControlLibrary

ControlLibrary is an open-source C++17 library for modeling, estimation, optimization, and control of dynamical systems. It uses Eigen and provides composable numerical methods for research and engineering, with runnable examples in robotics and mechatronics. Use one plant model to design a controller or estimator and simulate the resulting closed loop.

**ControlLibrary connects modeling, identification, numerical optimization, estimation and control in one C++17/Eigen toolkit.** It is designed for reproducible scientific computing and engineering prototyping, with explicit method assumptions, diagnostics, numerical tests and installable CMake targets.

[Build from source](#build-from-source) · [Examples](#runnable-examples) · [API overview](docs/reference/index.md) · [Method and test map](docs/roadmap.md) · [GitHub Actions](https://github.com/dodekm/ControlLibrary/actions)

## At a glance

| Area | Highlights |
| --- | --- |
| Modeling and simulation | State-space models, discretization, ODE integration, linearization, interpolation, quadrature and frequency-domain analysis. |
| Control design | PI/PID tuning, Riccati/LQ control, robust synthesis, constrained MPC/NMPC, gain scheduling, nonlinear feedback, reference governing and delay compensation. |
| Estimation and identification | Kalman-family and particle filters, least squares and robust regression, ARX/FIR/subspace realization, set-membership identification and change detection. |
| Numerical optimization | QP, nonlinear least squares, root finding, convex projections, proximal methods, scalar and derivative-free optimization. |
| Model reduction and statistics | PCA/POD, DMD, randomized factorizations, covariance sketches, residual diagnostics and optimal experiment design. |

**Development snapshot (31 December 2026):** 129 library implementation units, 127 CMake test programs, 35 runnable examples and 133 public headers. These are counts of the current registered source lists and public header files, not counts of tests executed. The 30 December native Release configuration registered 160 CTest entries, including examples and package checks; the binary install-filter and source-package checks passed for that earlier snapshot. Focused tests are not a substitute for the complete build and CTest suite. Consult [GitHub Actions](https://github.com/dodekm/ControlLibrary/actions) for the current CI outcome. The configured project version remains 0.2.0; this is ongoing development on `main`, not a new tagged release.

### Recent method additions

- **Classical and nonlinear feedback:** [PI/PID tuning](docs/pid-tuning.md), [scheduled state feedback](docs/scheduled-state-feedback.md), [sampled super-twisting](docs/super-twisting.md), [strict-feedback backstepping](docs/backstepping.md), [input-output feedback linearization](docs/feedback-linearization.md), and [passivity-based damping injection](docs/passivity-damping-injection.md).
- **Reference, delay and periodic control:** [scalar reference governor](docs/scalar-reference-governor.md), [Smith predictor](docs/smith-delay-predictor.md), [reference prefilter](docs/reference-prefilter.md), [fixed-gain lead/lag compensator](docs/fixed-gain-compensator.md), [repetitive compensator](docs/repetitive-compensator.md), and [paired experimental extremum seeking](docs/paired-extremum-seeking.md).
- **Scalar Gaussian chance constraints:** [one-sided scalar mean tightening](docs/gaussian-chance-constraint.md) tests exact represented margins and selects the greatest admissible finite mean for a supplied variance and standardized quantile; no quantile calculation, joint probability or physical guarantee.
- **Streaming estimation and filtering:** [scalar set-membership identification](docs/scalar-set-membership.md), [Page CUSUM](docs/page-cusum.md), [Yule-Walker AR identification](docs/yule-walker.md), [causal polynomial endpoint filtering](docs/polynomial-endpoint-filter.md) for value and derivative estimation, [Hampel filtering](docs/hampel-filter.md) for trailing-window median/MAD outlier replacement, [overlapping Allan variance and deviation](docs/overlapping-allan-variance.md) for finite-record scale diagnostics, and [scalar interval state estimation](docs/scalar-interval-state-estimator.md) for hard-bounded affine processes.
- **Matrix-free iterative linear solves:** [preconditioned conjugate gradients](docs/krylov.md) for a fixed symmetric positive-definite operator, with optional inverse-preconditioner action, residual verification and breakdown diagnostics. This is a linear solver, not a nonlinear optimization method.
- **Numerical robustness and research workflows:** [isotonic regression](docs/isotonic-regression.md), [weighted total variation](docs/weighted-total-variation.md), [streaming Frequent Directions](docs/frequent-directions.md), [clustered residual covariance](docs/cluster-sandwich-covariance.md), and [continuous D-optimal allocation](docs/d-optimal-allocation.md).

Read each method guide for its mathematical assumptions, numerical environment, diagnostics and limitations. A numerical certificate or heuristic in a method is not a blanket guarantee for a physical closed loop.

## Detailed method catalog

<details>
<summary>Expand all workflows and method guides</summary>

| Workflow | Methods and guide |
| --- | --- |
| Model, simulate, and analyze a plant | Continuous and discrete models, automatic differentiation, linearization, discretization, ODE solvers, and frequency response. [Modeling](docs/modeling.md) · [First-order hold](docs/first-order-hold.md) · [Finite-horizon Gramians](docs/finite-horizon-gramians.md) · [Shape-preserving interpolation](docs/interpolation.md) · [Weighted natural cubic smoothing spline](docs/natural-smoothing-spline.md) · [ODE solvers](docs/ode.md) · [Continuous Lyapunov](docs/continuous-lyapunov.md) · [Sylvester equations](docs/sylvester.md) · [Adaptive quadrature](docs/quadrature.md) · [PBH analysis](docs/pbh-analysis.md) |
| Design feedback and predictive control | IMC/direct-synthesis and SIMC PI/PID tuning for stable time-delay models, LQ and Riccati methods, bounded scheduled affine state feedback, explicit sampled scalar super-twisting, nominal continuous strict-feedback backstepping, pointwise SISO input-output feedback linearization, matched-gradient passivity-based damping injection, exact represented scalar reference governing, sampled SISO Smith output-delay prediction, exact causal normalized reference FIR and nominal discrete ZV/ZVD taps, fixed-DC-gain lead/lag design at one prescribed complex response, sampled scalar repetitive compensation with bounded phase memory, bounded paired experimental finite-difference extremum seeking, constrained linear and nonlinear MPC, explicit linear MPC, prepared parametric QP, and real-time SQP updates. [Optimal design](docs/optimal-estimation.md) · [Continuous NMPC](docs/continuous-nmpc.md) · [Explicit MPC](docs/explicit-linear-mpc.md) · [PI/PID tuning](docs/pid-tuning.md) · [Scheduled state feedback](docs/scheduled-state-feedback.md) · [Sampled super-twisting](docs/super-twisting.md) · [Strict-feedback backstepping](docs/backstepping.md) · [Input-output feedback linearization](docs/feedback-linearization.md) · [Passivity-based damping injection](docs/passivity-damping-injection.md) · [Scalar reference governor](docs/scalar-reference-governor.md) · [Smith delay predictor](docs/smith-delay-predictor.md) · [Reference prefilter](docs/reference-prefilter.md) · [Fixed DC gain compensator](docs/fixed-gain-compensator.md) · [Repetitive compensator](docs/repetitive-compensator.md) · [Paired extremum seeking](docs/paired-extremum-seeking.md) |
| Design for uncertainty | Guaranteed-cost LQ, H-infinity state feedback and continuous dynamic output feedback, mixed H2/H-infinity state feedback, sensitivity and stability margins, scenario NMPC, linear and nonlinear tube MPC, and scalar Gaussian chance-constraint mean tightening with given moments and quantile. [Robust control](docs/robust-control-workflow.md) · [Scenario NMPC](docs/scenario-nmpc.md) · [Nonlinear tube MPC](docs/nonlinear-tube-mpc.md) · [Gaussian chance constraint](docs/gaussian-chance-constraint.md) |
| Estimate states and identify models | Kalman, extended and unscented Kalman, and particle filters, diagonal linear Gaussian noise-covariance EM, covariance intersection, conditional Gaussian imputation of partially observed vectors, Gaussian OAS and fixed covariance shrinkage, moving-horizon estimation, least squares, nonnegative and bounded-variable least squares, box-constrained Huber linear regression, scaled ridge regularization paths and GCV, weighted linear quantile and LAD regression, group-sparse linear regression, rank-aware orthogonal matching pursuit, scale-aware snapshot POD/PCA, projected paired-snapshot DMD operators, nonnegative matrix factorization, seeded randomized low-rank SVD, matrix-free pivoted Cholesky for caller-assumed PSD matrices, streaming Frequent Directions covariance sketches, convex principal component pursuit, rank-aware paired canonical correlation analysis, multivariate SIMPLS partial least squares regression, separable nonlinear least squares, nonlinear parameter profiles, heteroskedasticity and HAC residual covariance, one-way clustered residual covariance (CR0/CR1), recursive residual stability diagnostics, leave-group-out regression cross-validation, weighted isotonic regression, offline weighted one-dimensional total variation denoising, RANSAC consensus regression, instrumental-variable two-stage least squares, recursive estimation, streaming scalar bounded-error set-membership identification, fixed-baseline two-sided Page CUSUM change detection with exact threshold comparisons, covariance-sequence Yule-Walker AR identification with exact represented reflection rounding and residual checks, causal sampled degree-one and degree-two polynomial endpoint value/derivative filtering, causal trailing-window scalar Hampel median/MAD outlier replacement with exact represented threshold decisions, overlapping Allan variance and deviation of uniformly spaced represented samples with independent nearest-even displays, scalar bounded-error interval state estimation with exact local intersection and outward enclosure, ARX, deterministic input/output subspace realization, finite-window persistent excitation, multivariate residual whiteness, parameter/contrast estimability, continuous approximate D-optimal experiment allocation, and D-optimal and contrast-weighted A-optimal finite experiment selection. [Estimation](docs/optimal-estimation.md) · [Noise covariance EM](docs/linear-gaussian-noise-em.md) · [Covariance intersection](docs/covariance-intersection.md) · [Gaussian imputation](docs/gaussian-imputation.md) · [Covariance shrinkage](docs/covariance-shrinkage.md) · [Square-root RLS](docs/square-root-recursive-least-squares.md) · [Scalar set membership](docs/scalar-set-membership.md) · [Page CUSUM](docs/page-cusum.md) · [Yule-Walker](docs/yule-walker.md) · [Polynomial endpoint filter](docs/polynomial-endpoint-filter.md) · [Hampel filter](docs/hampel-filter.md) · [Overlapping Allan variance](docs/overlapping-allan-variance.md) · [Scalar interval state estimator](docs/scalar-interval-state-estimator.md) · [ERA](docs/era.md) · [MIMO FIR](docs/fir.md) · [Deterministic subspace realization](docs/deterministic-subspace-realization.md) · [Total least squares](docs/total-least-squares.md) · [Nonnegative least squares](docs/nonnegative-least-squares.md) · [Bounded least squares](docs/bounded-least-squares.md) · [Bounded Huber regression](docs/bounded-huber-regression.md) · [Ridge regularization path](docs/ridge-regularization-path.md) · [Linear quantile regression](docs/linear-quantile-regression.md) · [Group-sparse least squares](docs/group-sparse-least-squares.md) · [Orthogonal matching pursuit](docs/orthogonal-matching-pursuit.md) · [Snapshot POD/PCA](docs/snapshot-pod.md) · [Projected snapshot DMD](docs/snapshot-dmd.md) · [Nonnegative matrix factorization](docs/nonnegative-matrix-factorization.md) · [Randomized low-rank SVD](docs/randomized-svd.md) · [Matrix-free pivoted Cholesky](docs/pivoted-cholesky.md) · [Streaming Frequent Directions](docs/frequent-directions.md) · [Principal component pursuit](docs/principal-component-pursuit.md) · [Canonical correlation analysis](docs/canonical-correlation.md) · [SIMPLS regression](docs/simpls-regression.md) · [Variable projection](docs/variable-projection.md) · [Nonlinear parameter profiles](docs/profile-least-squares.md) · [Residual sandwich covariance](docs/sandwich-covariance.md) · [Cluster sandwich covariance](docs/cluster-sandwich-covariance.md) · [Recursive residual diagnostics](docs/recursive-residual-diagnostics.md) · [Leave-group-out cross-validation](docs/leave-group-out-least-squares.md) · [Isotonic regression](docs/isotonic-regression.md) · [Weighted total variation denoising](docs/weighted-total-variation.md) · [RANSAC regression](docs/ransac-regression.md) · [Persistent excitation](docs/persistent-excitation.md) · [Multivariate residual whiteness](docs/multivariate-whiteness.md) · [Parameter estimability](docs/parameter-estimability.md) · [D-optimal measurements](docs/d-optimal-measurements.md) · [Continuous D-optimal allocation](docs/d-optimal-allocation.md) · [A-optimal measurements](docs/a-optimal-measurements.md) · [Identification example](examples/identification.cpp) |
| Solve numerical and robotics problems | Dense and sparse quadratic programming, unconstrained and box-constrained nonlinear least squares, square nonlinear-system root finding, Jacobian-free Anderson fixed-point acceleration, bounded scalar and Nelder–Mead simplex minimization, spectral projected-gradient box minimization, weighted capped-simplex projection, weighted L1 proximal minimization, equality augmented Lagrangian, equality-constrained least squares, trajectory optimization, serial-chain kinematics, rigid-body dynamics, and inverse kinematics. [Optimization](docs/optimization.md) · [Box nonlinear least squares](docs/box-nonlinear-least-squares.md) · [Scalar minimization](docs/scalar-optimization.md) · [Bracketed root solving](docs/scalar-root.md) · [Nelder–Mead](docs/nelder-mead.md) · [Trust-region subproblem](docs/trust-region.md) · [L-BFGS](docs/lbfgs.md) · [Spectral projected gradient](docs/spectral-projected-gradient.md) · [Capped simplex projection](docs/capped-simplex-projection.md) · [Newton system roots](docs/nonlinear-system-newton.md) · [Anderson fixed points](docs/anderson-acceleration.md) · [L1 proximal gradient](docs/l1-proximal-gradient.md) · [Equality augmented Lagrangian](docs/equality-augmented-lagrangian.md) · [Equality-constrained least squares](docs/equality-constrained-least-squares.md) · [Robotics](docs/robotics.md) |

</details>

## Build from source

You need a C++17 compiler, CMake 3.20 or newer, and Eigen 3.4 or newer. If CMake cannot find Eigen, set `Eigen3_DIR` to the directory containing `Eigen3Config.cmake`.

```sh
git clone https://github.com/dodekm/ControlLibrary.git
cd ControlLibrary
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
cmake --install build --config Release --prefix install
```

Set `BUILD_TESTING=OFF` or `CONTROLLIBRARY_BUILD_EXAMPLES=OFF` at configure time to disable the respective targets. To keep the source checkout small, configure with an external build directory (for example `-B ../ControlLibrary-build`) and use that same directory for the build, test and install commands. Choose build parallelism to fit available memory.

## ControlLibrary for Arduino

Install the self-contained **ControlLibrary Arduino 0.2.0** ZIP through Arduino IDE **Add .ZIP Library**, then use one main include (`ControlLibrary.h`) and the 17 supplied examples. It includes genuine pinned Eigen 3.4.1, preserving all 530 original Eigen header/signature files byte-for-byte, with an explicit external AVR compatibility profile or the native standard-library profile chosen by the actual compiler. No separate Eigen/AVRSTL installation, Python, custom include path or manual compiler flags are needed for the ordinary user build. See the [Arduino installation and verification guide](docs/arduino-eigen-provider.md#canonical-controllibrary-arduino-020).

The exact canonical 0.2.0 archive (SHA-256 `46ba6b445dfb632b4962e93b90cf023e4c0470f76dd07d4e69bc1f3db38901ca`) passed **51/51** actual normal stock Linux Arduino CLI 1.6.1 compile/link checks: all 17 examples each on Arduino Uno, STM32 Nucleo F446RE and ESP32 Dev Module. The earlier AVR-only 0.1.0 ZIP remains a separate rollback option; do not install both as the normal workflow. These tests do not establish Windows graphical IDE behavior, numerical runtime, stack/heap peaks, physical upload, every Eigen module or every desktop ControlLibrary method. The canonical source recipe is `arduino/control-library/generate.py`; exact historical inputs and compression runtimes are documented. The desktop CMake build is unchanged; no Arduino Library Manager release is implied.

## Use ControlLibrary in a CMake project

Add the installation prefix to `CMAKE_PREFIX_PATH` and make Eigen available to the consumer. Use a compiler and ABI compatible with the installed library. Release keeps its traditional library path; co-installed configurations use separate subdirectories (e.g. `lib/debug`, or `lib/noconfig` without a build type).

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyController LANGUAGES CXX)

find_package(ControlLibrary CONFIG REQUIRED)
add_executable(my_controller main.cpp)
target_link_libraries(my_controller PRIVATE ControlLibrary::ControlLibrary)
```

This `main.cpp` samples a double integrator at 10 ms and computes the LQR command for a unit position error.

```cpp
#include <control_library/optimal.hpp>
#include <iostream>

int main() {
    using namespace control_library;

    ContinuousStateSpace plant;
    plant.A = (Matrix(2, 2) << 0.0, 1.0, 0.0, 0.0).finished();
    plant.B = (Matrix(2, 1) << 0.0, 1.0).finished();
    plant.C = (Matrix(1, 2) << 1.0, 0.0).finished();
    plant.D = Matrix::Zero(1, 1);

    const auto sampled = discretize_zoh(plant, 0.01);
    const auto design = dlqr(sampled, Matrix::Identity(2, 2), Matrix::Ones(1, 1));
    if (!design.complete()) {
        std::cerr << design.message << '\n';
        return 1;
    }

    const Vector state = (Vector(2) << 1.0, 0.0).finished();
    const Vector command = -design.K * state;
    std::cout << command.transpose() << '\n';
}
```

## Runnable examples

| Example | What it exercises |
| --- | --- |
| [Pendulum](examples/pendulum.cpp) | Compares LQR and constrained linear MPC on a nonlinear plant using the same Kalman filter and simulation. |
| [Continuous joint tracking](examples/continuous_joint_nmpc.cpp) | Tracks a torque-driven joint with nonlinear constraints and interior path checks. |
| [Explicit and tube MPC](examples/explicit_and_tube_mpc.cpp) | Compares an explicit policy with its prepared online counterpart and runs robust tube MPC on a disturbed actuator. |
| [Nonlinear tube speed control](examples/nonlinear_tube_speed_control.cpp) | Applies a certified sampled tube to a contractive speed model under bounded disturbance. |
| [Robust servo design](examples/robust_servo_design.cpp) | Designs measured-output feedback, analyzes loop sensitivity, and solves a mixed H2/H-infinity design. |
| [Motor-driven robot](examples/robot_drive.cpp) | Combines linearization, finite-horizon LQ, continuous-discrete EKF, and identification. |
| [Sampled reference governor](examples/scalar_reference_governor_consumer.cpp) | Computes a bounded scalar reference update under represented constraints. |
| [Gaussian chance constraint](examples/gaussian_chance_constraint_consumer.cpp) | Tightens a supplied scalar Gaussian upper bound and verifies the adjacent represented mean. |
| [Repetitive compensator](examples/repetitive_compensator_consumer.cpp) | Exercises bounded phase memory for periodic compensation. |
| [Page CUSUM](examples/page_cusum_consumer.cpp) | Detects a threshold crossing against a fixed supplied baseline. |
| [Polynomial endpoint filter](examples/polynomial_endpoint_filter_consumer.cpp) | Estimates a causal polynomial endpoint and physical-time slope. |
| [Hampel filter](examples/hampel_filter_consumer.cpp) | Exercises median/MAD decisions and unmodified raw-sample history. |
| [Overlapping Allan variance](examples/overlapping_allan_variance_consumer.cpp) | Verifies independently rounded variance and deviation at three averaging factors. |
| [Scalar interval state estimator](examples/scalar_interval_state_estimator_consumer.cpp) | Exercises exact local prediction/intersection and outward finite interval propagation. |

CTest runs the registered examples. Installed consumers can find their source files through `ControlLibrary_EXAMPLE_DIR`.

## Documentation and verification

The modular ControlLibrary Handbook (`handbook/README.md` in the source tree and source archive) provides English textbook chapters, derivations, public API examples and explicit verification provenance. Four standalone chapters have accepted historical PDF and all-page visual records: *Safeguarded scalar root finding* (11 pages), *Embedded Arduino profiles* (6), *Covariance-based autoregressive prediction* (10), and *Two-sided tabular Page CUSUM* (8). Their reusable LaTeX sources, exact examples/data and compact verification records are in the source distribution; the standalone PDFs themselves, raster renders and build products are not included. The handbook sources are not included in the binary installation. The unified four-chapter master is source-only pending its own build and visual acceptance.

Start with the [API overview](docs/reference/index.md), [framework contracts](docs/architecture.md), or [method and test map](docs/roadmap.md). The [robust-control](docs/robust-control-workflow.md) and [NMPC verification](docs/nmpc-robust-validation.md) guides record assumptions, numerical checks, and benchmark workloads.

Build the HTML reference with Doxygen 1.9.4 or newer.

```sh
cmake -S cmake/documentation -B build/doxygen
cmake --build build/doxygen --target docs
```

Open `build/doxygen/html/index.html`. Set `DOXYGEN_EXECUTABLE` during configuration if CMake needs the path to Doxygen. The documentation job also builds the reference in [GitHub Actions](https://github.com/dodekm/ControlLibrary/actions).

## Contributing and license

See the [contribution guide](CONTRIBUTING.md) for the numerical test and review workflow. ControlLibrary is distributed under the [MIT License](LICENSE). Eigen is distributed under its own license.

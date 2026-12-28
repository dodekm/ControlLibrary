# ControlLibrary

ControlLibrary is an open-source C++17 library for modeling, estimation, optimization, and control of dynamical systems. It uses Eigen and provides composable numerical methods for research and engineering, with runnable examples in robotics and mechatronics. Use one plant model to design a controller or estimator and simulate the resulting closed loop.

## What you can do

| Workflow | Methods and guide |
| --- | --- |
| Model, simulate, and analyze a plant | Continuous and discrete models, automatic differentiation, linearization, discretization, ODE solvers, and frequency response. [Modeling](docs/modeling.md) · [ODE solvers](docs/ode.md) |
| Design feedback and predictive control | LQ and Riccati methods, constrained linear and nonlinear MPC, explicit linear MPC, prepared parametric QP, and real-time SQP updates. [Optimal design](docs/optimal-estimation.md) · [Continuous NMPC](docs/continuous-nmpc.md) · [Explicit MPC](docs/explicit-linear-mpc.md) |
| Design for uncertainty | Guaranteed-cost LQ, H-infinity state feedback and continuous dynamic output feedback, mixed H2/H-infinity state feedback, sensitivity and stability margins, scenario NMPC, and linear and nonlinear tube MPC. [Robust control](docs/robust-control-workflow.md) · [Scenario NMPC](docs/scenario-nmpc.md) · [Nonlinear tube MPC](docs/nonlinear-tube-mpc.md) |
| Estimate states and identify models | Kalman, extended and unscented Kalman, and particle filters, moving-horizon estimation, least squares and recursive estimation, ARX, and experiment design. [Estimation](docs/optimal-estimation.md) · [Identification example](examples/identification.cpp) |
| Solve numerical and robotics problems | Dense and sparse quadratic programming, nonlinear least squares, trajectory optimization, serial-chain kinematics, rigid-body dynamics, and inverse kinematics. [Optimization](docs/optimization.md) · [Robotics](docs/robotics.md) |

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

Set `BUILD_TESTING=OFF` or `CONTROLLIBRARY_BUILD_EXAMPLES=OFF` at configure time to disable the respective targets.

## Use ControlLibrary in a CMake project

Add the installation prefix to `CMAKE_PREFIX_PATH` and make Eigen available to the consumer. Use a compiler and ABI compatible with the installed library.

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

CTest runs the registered examples. Installed consumers can find their source files through `ControlLibrary_EXAMPLE_DIR`.

## Documentation and verification

Start with the [API overview](docs/reference/index.md), [framework contracts](docs/architecture.md), or [method and test map](docs/roadmap.md). The [robust-control](docs/robust-control-workflow.md) and [NMPC verification](docs/nmpc-robust-validation.md) guides record assumptions, numerical checks, and benchmark workloads.

Build the HTML reference with Doxygen 1.9.4 or newer.

```sh
cmake -S cmake/documentation -B build/doxygen
cmake --build build/doxygen --target docs
```

Open `build/doxygen/html/index.html`. Set `DOXYGEN_EXECUTABLE` during configuration if CMake needs the path to Doxygen. The documentation job also builds the reference in [GitHub Actions](https://github.com/dodekm/ControlLibrary/actions).

## Contributing and license

See the [contribution guide](CONTRIBUTING.md) for the numerical test and review workflow. ControlLibrary is distributed under the [MIT License](LICENSE). Eigen is distributed under its own license.

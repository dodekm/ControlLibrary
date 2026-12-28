# ControlLibrary

ControlLibrary is a C++17 library for modeling, simulation, estimation,
optimization, and control. Its public matrices and vectors use Eigen. Start
with the header for the task at hand, or include
`<control_library/control_library.hpp>` to access the full library.

## Find an API by task

| Task | Reference |
| ---- | --------- |
| Build a plant, linearize it, or analyze an interconnected system | @ref cl_modeling |
| Integrate an ODE, solve a boundary-value problem, or simulate a sampled loop | @ref cl_simulation |
| Design feedback, reference tracking, or predictive control | @ref cl_control |
| Analyze loop sensitivity and robustness margins | @ref control_library::analyze_frequency_robustness |
| Estimate states from measurements, online or after an experiment | @ref cl_estimation |
| Estimate parameters, check excitation, or recover frequency response data | @ref cl_identification |
| Fit a model or solve a constrained numerical problem | @ref cl_optimization |
| Model a serial robot, solve inverse kinematics, or model an actuator | @ref cl_robotics |

Each module links to public headers. Use the header page to find the declarations,
then open the type or function for its dimensions, assumptions, and diagnostics.

## Design and test a controller

1. Define the nonlinear dynamics and measurements with
   @ref control_library::NonlinearContinuousSystem. Keep this model for
   closed-loop simulation.
2. Linearize at an operating point and discretize with a positive sample
   period in seconds. A perturbation model describes deviations from the
   operating point. For a nonzero operating point, subtract the state
   and input offsets when evaluating the perturbation model and add them
   back when mapping the result to physical coordinates.
3. Use @ref control_library::dlqr to obtain the gain for `u = -Kx`.
   Check its result before using the gain. For input constraints see
   @ref control_library::LinearMpc and the @ref cl_control module.
4. Simulate around the nonlinear plant with @ref control_library::simulate_sampled.
   At each sample the measurement uses the preceding held input, the
   estimator corrects, the controller computes a new input, and that input
   is used for plant integration and estimator prediction.

The @ref pendulum.cpp "pendulum example" runs both designs with a Kalman filter.
For Jacobians obtained by automatic differentiation and estimation from
measurements, see the @ref robot_drive.cpp "motor-driven robot example".

For constraints on a continuous model, start with @ref control_library::ContinuousShootingProblem
and the @ref continuous_joint_nmpc.cpp "joint tracking example". A measured-output
robust design starts with @ref control_library::HInfinityOutputFeedbackPlant.
The @ref robust_servo_design.cpp "servo example" exercises that synthesis, mixed
state feedback, and sampled loop sensitivity.

## Data and results

- Eigen column vectors represent states, inputs, and outputs. A Jacobian's
  rows correspond to outputs and its columns to the coordinates being
  differentiated. The timed model keeps state, input, and parameter
  derivatives in separate blocks.
- Time is expressed in seconds in sampled workflows. Frequency response
  routines use angular frequency in rad/s. In discrete time, the sample
  period maps this frequency to an angle on the unit circle.
- Check the public result's status before using a numerical solution. When a
  solver returns a candidate on failure, it may be useful for diagnosing
  convergence. Use the controller's command accessor when provided and
  handle an absent command in the application.
- Keep each stateful filter, estimator, or controller with the loop that
  owns its state. Synchronize concurrent updates when sharing one instance.

## Example programs

| Topic | Runnable example |
| ----- | ---------------- |
| Local linearization, Kalman filtering, LQR, and linear MPC | @ref pendulum.cpp "Pendulum" |
| Batch and recursive least squares | @ref identification.cpp "Dynamical parameter estimation" |
| Bootstrap particle filtering and systematic resampling | @ref particle_filter.cpp "Particle filter" |
| Serial-chain pose tracking | @ref inverse_kinematics.cpp "Inverse kinematics" |
| State-space frequency response evaluated over an angular-frequency grid | @ref frequency_response_batch.cpp "Batched frequency response" |
| Bounded direct shooting | @ref nonlinear_trajectory.cpp "Nonlinear trajectory optimization" |
| Motor and robot models, automatic differentiation, and continuous-discrete EKF | @ref robot_drive.cpp "Motor-driven robot" |
| Nonlinear parameter estimation and uncertainty | @ref thermal_identification.cpp "Thermal identification" |
| Unscented filtering and nonlinear MPC | @ref joint_nonlinear_mpc.cpp "Voltage-driven joint" |
| Prepared parametric QP, explicit regulation, and robust tube MPC | @ref explicit_and_tube_mpc.cpp "Explicit and tube MPC" |
| Output sensitivity and information from a transient experiment | @ref thermal_experiment.cpp "Thermal experiment design" |
| Balanced reduction and offline state smoothing | @ref thermal_reduction_smoothing.cpp "Thermal model reduction and smoothing" |
| Continuous nonlinear tracking with interior path checks | @ref continuous_joint_nmpc.cpp "Continuous joint NMPC" |
| Bounded disturbances with sampled nonlinear tube MPC | @ref nonlinear_tube_speed_control.cpp "Nonlinear tube speed control" |
| Dynamic output feedback, mixed synthesis, and frequency-domain robustness | @ref robust_servo_design.cpp "Robust servo design" |

ControlLibrary is distributed under the MIT License. Eigen is distributed
separately under its own license.

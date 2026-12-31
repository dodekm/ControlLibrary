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
| Tune model-based PI/PID for a stable time-delay process | @ref control_library::tune_pid_time_delay |
| Interpolate scheduled affine state feedback within a bounded parameter domain | @ref control_library::ScheduledStateFeedback |
| Evaluate an explicitly sampled scalar super-twisting law | @ref control_library::SampledSuperTwisting |
| Evaluate one nominal continuous strict-feedback backstepping action | @ref control_library::backstepping_strict_feedback |
| Evaluate pointwise SISO input-output cancellation or continuous ideal tracking | @ref control_library::input_output_feedback_linearize, @ref control_library::feedback_linearization_track |
| Evaluate supplied matched-gradient shaping and diagonal damping injection | @ref control_library::evaluate_passivity_damping_injection |
| Select the farthest admissible represented scalar reference along a feasible segment | @ref control_library::govern_scalar_reference |
| Read a sampled SISO Smith corrected feedback signal from a supplied delayed nominal model | @ref control_library::SmithDelayPredictor |
| Filter a scalar reference causally with fixed positive factored taps and explicit raw history | @ref control_library::SampledReferencePrefilter |
| Update a bounded scalar repetitive correction at a caller-supplied sample phase | @ref control_library::SampledRepetitiveCompensator |
| Request bounded scalar experimental probes and consume caller-measured finite costs | @ref control_library::PairedExtremumSeeker |
| Design a stable-pole-zero fixed-DC-gain lead/lag response at one supplied complex target | @ref control_library::design_fixed_dc_gain_compensator |
| Analyze loop sensitivity and robustness margins | @ref control_library::analyze_frequency_robustness |
| Check a supplied scalar Gaussian upper chance margin and find the greatest admissible finite represented mean | @ref control_library::gaussian_upper_chance_feasible, @ref control_library::gaussian_upper_chance_mean_bound |
| Estimate states from measurements, online or after an experiment | @ref cl_estimation |
| Estimate parameters, check excitation, or recover frequency response data | @ref cl_identification |
| Intersect scalar affine hard-bounded observations with a finite prior | @ref control_library::ScalarSetMembershipEstimator |
| Detect a fixed-baseline scalar change with exact first-threshold crossing | @ref control_library::PageCusumDetector |
| Fit a numerical scalar AR predictor from supplied covariance lags | @ref control_library::fit_yule_walker |
| Fit a causal scalar degree-one or degree-two polynomial at the newest uniform sample and read its slope | @ref control_library::SampledPolynomialEndpointFilter |
| Apply a causal scalar trailing-window median/MAD outlier heuristic with exact represented threshold comparisons | @ref control_library::SampledHampelFilter |
| Evaluate overlapping Allan variance and deviation of uniformly spaced scalar sample values | @ref control_library::overlapping_allan_variance |
| Propagate a scalar bounded-error affine state with exact local interval intersection and finite outward enclosure | @ref control_library::ScalarIntervalStateEstimator |
| Fit a model or solve a constrained numerical problem | @ref cl_optimization |
| Solve a scalar equation inside a safeguarded sign-changing bracket | @ref control_library::solve_scalar_root_bracketed |
| Model a serial robot, solve inverse kinematics, or model an actuator | @ref cl_robotics |

Each module links to public headers. Use the header page to find the declarations,
then open the type or function for its dimensions, assumptions, and diagnostics.
The English modular handbook source provides four independently checked
standalone chapter records, with mathematical derivations, public API examples
and verification provenance, in the source distribution under
`handbook/README.md`. LaTeX generation is separate from this HTML reference;
standalone PDFs and the handbook source are not binary-install artifacts.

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
| Model-based PI tuning of a stable time-delay process | @ref pid_tuning.cpp "PI/PID tuning" |
| Pointwise input-output feedback linearization of a normalized laboratory scalar model | @ref feedback_linearization_consumer.cpp "Feedback linearization" |
| Scalar reference governor for a supplied normalized thermal-process admissibility set | @ref scalar_reference_governor_consumer.cpp "Scalar reference governor" |
| Sampled Smith output-delay correction for a normalized laboratory scalar model | @ref smith_delay_predictor_consumer.cpp "Smith delay predictor" |
| Causal normalized scalar reference FIR with nominal ZVD tap factors | @ref reference_prefilter_consumer.cpp "Reference prefilter" |
| Fixed DC gain lead and lag designs for two supplied normalized complex responses | @ref fixed_gain_compensator_consumer.cpp "Fixed DC gain compensator" |
| Bounded phase-memory repetitive compensation | @ref repetitive_compensator_consumer.cpp "Repetitive compensator" |
| Bounded paired experimental finite-difference extremum seeking | @ref paired_extremum_seeking_consumer.cpp "Paired extremum seeking" |
| One-sided scalar Gaussian chance margin and greatest admissible represented mean | @ref gaussian_chance_constraint_consumer.cpp "Gaussian chance constraint" |
| Batch and recursive least squares | @ref identification.cpp "Dynamical parameter estimation" |
| Calibration with uncertainty in both measured predictor and response | @ref total_least_squares.cpp "Total least squares" |
| Weighted sequential square-root information calibration | @ref square_root_recursive_least_squares.cpp "Square-root RLS" |
| Streaming scalar gain calibration with hard observation bounds | @ref scalar_set_membership_consumer.cpp "Scalar set membership" |
| Two-sided fixed-baseline Page CUSUM detector | @ref page_cusum_consumer.cpp "Page CUSUM" |
| Covariance-sequence Yule-Walker AR identification | @ref yule_walker_consumer.cpp "Yule-Walker" |
| Causal sampled polynomial endpoint value and derivative | @ref polynomial_endpoint_filter_consumer.cpp "Polynomial endpoint filter" |
| Causal trailing-window scalar median/MAD outlier replacement | @ref hampel_filter_consumer.cpp "Hampel filter" |
| Overlapping Allan variance/deviation at several averaging factors | @ref overlapping_allan_variance_consumer.cpp "Overlapping Allan variance" |
| Scalar affine process interval estimation under hard error bounds | @ref scalar_interval_state_estimator_consumer.cpp "Scalar interval state estimator" |
| Bootstrap particle filtering and systematic resampling | @ref particle_filter.cpp "Particle filter" |
| Serial-chain pose tracking | @ref inverse_kinematics.cpp "Inverse kinematics" |
| Finite-window reachability and observability | @ref finite_horizon_gramians.cpp "Finite-horizon Gramians" |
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

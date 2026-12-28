/// @file
/// @brief Centralized continuous-time H-infinity dynamic output feedback.
/// @ingroup cl_control

#pragma once

#include <control_library/modeling.hpp>
#include <control_library/semidefinite_program.hpp>

#include <limits>
#include <optional>

namespace control_library {

/// @brief Continuous generalized plant with inputs (w, u) and outputs (z, y).
///
/// The equations are xdot = A*x + B_disturbance*w + B_control*u,
/// z = C_performance*x + D_disturbance*w + D_control*u, and
/// y = C_measurement*x + D_measurement*w. The control-to-measurement feedthrough
/// D22 must be zero and is omitted. The remaining feedthrough matrices may be rank deficient.
struct HInfinityOutputFeedbackPlant {
    Matrix A; ///< Plant drift.
    Matrix B_control; ///< Actuator-to-state matrix.
    Matrix B_disturbance; ///< Disturbance-to-state matrix.
    Matrix C_performance; ///< State-to-performance matrix.
    Matrix C_measurement; ///< State-to-measurement matrix.
    Matrix D_control; ///< Actuator-to-performance feedthrough.
    Matrix D_disturbance; ///< Disturbance-to-performance feedthrough.
    Matrix D_measurement; ///< Disturbance-to-measurement feedthrough.
};

/// @brief Dense synthesis and gain search settings for small generalized plants.
struct HInfinityOutputFeedbackOptions {
    /// Dense log-determinant solver settings for the strict feasibility search.
    SemidefiniteProgramOptions sdp;
    /// Absolute box bound on each transformed decision coordinate in the feasibility search.
    double decision_radius{128.};
    /// Strict threshold for the minimum eigenvalue after diagonal equilibration of
    /// the storage and bounded-real inequalities. Also guards controller recovery.
    double certificate_tolerance{1e-10};
    /// Positive relative width at which the gain search stops.
    double relative_gain_tolerance{1e-3};
    /// Maximum number of additional gain tests after the initial upper-bound test.
    int max_search_iterations{20};
};

/// @brief Controller, physical bounded-real certificate, and search diagnostics.
struct HInfinityOutputFeedbackResult {
    /// Full-order controller with input y and output u, connected with a positive sign.
    /// With controller state xi, xidot = A*xi + B*y and u = C*xi + D*y, using these
    /// controller matrices. The order equals the plant order and D is unrestricted.
    ContinuousStateSpace controller;
    /// Disturbance-to-performance system in stacked (plant, controller) state order.
    ContinuousStateSpace closed_loop;
    /// Positive storage P in stacked coordinates, with V = [x; xi]'*P*[x; xi].
    /// The physical dissipation inequality uses dV/dt + z'*z - gamma^2*w'*w.
    Matrix storage;
    /// Strictly certified upper bound on the induced L2 gain, or infinity if uncertified.
    double performance_bound{std::numeric_limits<double>::infinity()};
    /// Lower bound on the best achievable gain from rows and columns of the
    /// direct feedthrough that no controller can change.
    double lower_bound{};
    /// Smaller endpoint of the numerical search interval. An unsuccessful test can advance
    /// this endpoint without proving infeasibility.
    double search_floor{};
    /// Number of additional gain tests after testing the supplied upper bound.
    int search_iterations{};
    /// Minimum scaled eigenvalue across the verified physical certificate inequalities.
    double minimum_certificate_eigenvalue{};
    /// True when the returned controller and storage strictly satisfy the certificate.
    bool certified{};
    /// Outcome of the requested operation. Infeasible means the supplied gain lies
    /// below the analytic lower bound. An unsuccessful SDP alone carries no such claim.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// SDP diagnostics corresponding to the returned design or initial unsuccessful test.
    std::optional<SemidefiniteProgramResult> initialization;
    /// Human-readable termination reason.
    std::string message;
    /// @return Whether the requested operation succeeded and the controller is certified.
    bool complete() const noexcept { return certified && status == NumericalStatus::success; }
};

/// @brief Find an internally stabilizing output-feedback controller at a specified gain bound.
///
/// Uses the full-order change of variables of Scherer, Gahinet, and Chilali (1997),
/// DOI 10.1109/9.599969, Sec. IV-B/C and Sec. V-A, equations (34)-(42).
/// The SDP is restricted to a finite decision box. An unsuccessful numerical search
/// does not establish infeasibility. A certified result bounds the induced L2 gain
/// from w to z for zero initial state.
/// @param plant Generalized plant with positive state and signal dimensions and zero D22.
/// @param gamma Positive finite strict gain bound.
/// @param options Feasibility and certificate settings.
/// @return Candidate and diagnostics. Inspect certified before using the controller.
/// @throws std::invalid_argument If the problem data or settings are invalid.
HInfinityOutputFeedbackResult design_continuous_h_infinity_output_feedback(
    const HInfinityOutputFeedbackPlant& plant, double gamma,
    const HInfinityOutputFeedbackOptions& options = {});

/// @brief Search for a smaller certified gain below a supplied upper bound.
///
/// Tests the upper bound first. Subsequent unsuccessful tests update the numerical
/// search interval while lower_bound remains the analytic lower bound. On iteration
/// exhaustion a previously certified controller remains available.
/// @param plant Generalized plant with positive state and signal dimensions and zero D22.
/// @param upper_gamma Positive finite starting gain bound.
/// @param options Feasibility, certificate, and gain search settings.
/// @return Best certified controller found and search diagnostics.
/// @throws std::invalid_argument If the problem data or settings are invalid.
HInfinityOutputFeedbackResult search_continuous_h_infinity_output_feedback(
    const HInfinityOutputFeedbackPlant& plant, double upper_gamma,
    const HInfinityOutputFeedbackOptions& options = {});

} // namespace control_library

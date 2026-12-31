/// @file
/// @brief Continuous nominal backstepping for a two-state scalar strict-feedback cascade.
/// @ingroup cl_control
#pragma once

#include <control_library/types.hpp>
#include <limits>
#include <optional>
#include <string>

namespace control_library {

/// Values of the autonomous strict-feedback plant
/// x1dot=f1(x1)+g1(x1)*x2, x2dot=f2(x1,x2)+g2(x1,x2)*u.
/// Evaluate all six entries at the same actual state. The first-stage
/// derivatives must be analytic/correct partials with respect to x1;
/// no time-varying f1,g1, unmodeled actuator dynamics or missing terms.
struct StrictFeedbackCascadeEvaluation {
    double f1{0.}; ///< First-stage drift evaluated at x1.
    double g1{1.}; ///< First-stage signed virtual-input coefficient evaluated at x1.
    double df1_dx1{0.}; ///< Correct state derivative of f1 with respect to x1.
    double dg1_dx1{0.}; ///< Correct state derivative of g1 with respect to x1.
    double f2{0.}; ///< Second-stage drift evaluated at the actual state.
    double g2{1.}; ///< Second-stage signed input coefficient evaluated at the actual state.
};

/// C2 reference r(t) and its first two time derivatives at the evaluation instant.
struct BacksteppingReference {
    double value{0.}; ///< Desired first state at the evaluation instant.
    double rate{0.}; ///< First time derivative of the reference.
    double acceleration{0.}; ///< Second time derivative of the reference.
};

/// @brief Positive nominal error damping rates and local numerical acceptance limits.
struct BacksteppingOptions {
    double first_gain{1.}; ///< Strictly positive first-error damping rate.
    double second_gain{1.}; ///< Strictly positive second-error damping rate.
    /// Nonnegative lower bound in physical virtual-input gain units.
    /// Actual gain must also be nonzero; equality to a positive bound is accepted.
    double minimum_abs_virtual_gain{0.};
    /// Nonnegative lower bound in physical input gain units.
    /// Actual gain must also be nonzero; equality to a positive bound is accepted.
    double minimum_abs_input_gain{0.};
    /// Maximum relative, local contributor residual; finite in [0,1).
    /// Also used for the independent net Lyapunov derivative balance.
    double relative_residual_tolerance{1e-8};
};

/// @brief Represented intermediate values and independently checked local nominal residuals.
struct BacksteppingDiagnostics {
    double first_error{std::numeric_limits<double>::quiet_NaN()}; ///< z1=x1-r.
    double virtual_control{std::numeric_limits<double>::quiet_NaN()}; ///< alpha.
    double second_error{std::numeric_limits<double>::quiet_NaN()}; ///< z2=x2-alpha.
    double virtual_rate{std::numeric_limits<double>::quiet_NaN()}; ///< d(alpha)/dt.
    double first_state_rate{std::numeric_limits<double>::quiet_NaN()}; ///< Evaluated nominal x1dot.
    double second_state_rate{std::numeric_limits<double>::quiet_NaN()}; ///< Evaluated nominal x2dot.
    double first_error_rate{std::numeric_limits<double>::quiet_NaN()}; ///< Evaluated z1dot.
    double second_error_rate{std::numeric_limits<double>::quiet_NaN()}; ///< Evaluated z2dot.
    double virtual_gain_residual{std::numeric_limits<double>::infinity()}; ///< Relative residual of the virtual-control equation.
    double virtual_rate_residual{std::numeric_limits<double>::infinity()}; ///< Relative residual of the virtual-control rate equation.
    double control_gain_residual{std::numeric_limits<double>::infinity()}; ///< Relative residual of the nominal control equation.
    double first_error_residual{std::numeric_limits<double>::infinity()}; ///< Relative residual of the represented first-error rate balance.
    double second_error_residual{std::numeric_limits<double>::infinity()}; ///< Relative residual of the represented second-error rate balance.
    double lyapunov_decay_residual{std::numeric_limits<double>::infinity()}; ///< Relative net decay residual from the rounded represented error rates.
    std::optional<double> lyapunov_value; ///< Rounded 0.5*(z1^2+z2^2), absent if nonfinite.
    std::optional<double> lyapunov_derivative; ///< Rounded evaluated z1*z1dot+z2*z2dot.
    std::optional<int> lyapunov_derivative_sign; ///< Sign of exact products of the rounded error rates.
    /// Net decay residual using original plant products before rounding rates.
    double original_component_decay_residual{std::numeric_limits<double>::infinity()};
    /// Rounded original-component derivative; absent when nonfinite.
    std::optional<double> original_component_lyapunov_derivative;
    /// Sign of exact original-component product sum using represented errors and alpha_dot.
    std::optional<int> original_component_lyapunov_derivative_sign;
};

/// @brief Numerical result of one nominal continuous evaluation; not a trajectory or stability certificate.
struct BacksteppingResult {
    std::optional<double> control; ///< Accepted finite nominal continuous action, absent on failure.
    BacksteppingDiagnostics diagnostics; ///< Intermediate represented values and local residual diagnostics.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical acceptance status.
    std::string message; ///< Diagnostic explanation of status.
    /// @return True only when the represented nominal evaluation passes the numerical checks.
    bool complete() const noexcept { return status==NumericalStatus::success; }
};

/// Nominal continuous backstepping action for a two-state, single-input strict
/// feedback cascade. Requires measured state, correct model values/derivatives,
/// known nonzero signed g1,g2, appropriately scaled plant/error coordinates,
/// and C2 reference. In exact nominal continuous
/// arithmetic the chosen law yields Vdot=-c1*z1^2-c2*z2^2 for
/// V=0.5*(z1^2+z2^2). This is not a robust, sampled, saturated, or global
/// existence certificate. No clipping is performed.
/// Exact represented signed sums and scaled quotient evaluations avoid
/// intermediate cancellation/range loss where resolved; physical state/error
/// rates and both rounded-rate and original-component net decay are checked
/// independently. The latter uses represented errors and virtual rate, not
/// the ideal unrounded coordinates. The final quotient and
/// matrix-free represented intermediate evaluations are not all-range exact.
/// Unsupported nearest/gradual IEC 559 arithmetic or unresolved finite
/// physical quantities return failure. Other invalid input domains throw
/// std::invalid_argument. Always check complete() before applying the action.
/// @param options Positive error damping rates and numerical acceptance limits.
/// @param x1 Finite first physical state at the evaluation instant.
/// @param x2 Finite second physical state at the evaluation instant.
/// @param reference Finite C2 reference value and its first two time derivatives.
/// @param plant Finite nominal plant terms and consistent correct first-stage partial derivatives at the actual state.
/// @return Accepted finite nominal action or explicit numerical failure with local diagnostics.
BacksteppingResult backstepping_strict_feedback(const BacksteppingOptions& options,
    double x1,double x2,const BacksteppingReference& reference,
    const StrictFeedbackCascadeEvaluation& plant);

} // namespace control_library

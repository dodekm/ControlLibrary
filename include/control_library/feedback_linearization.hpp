/// @file
/// @brief Pointwise input-output feedback linearization of SISO input-affine models.
/// @ingroup cl_control
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>

namespace control_library {

/// @brief Smooth single-input/single-output input-affine continuous model.
///
/// xdot=f(x)+g(x)u, y=h(x). State dimension may exceed one or two.
/// The supplied analytic gradients must correspond to this same model.
struct InputAffineSisoModel {
    Eigen::Index state_dimension{0}; ///< Positive state dimension.
    std::function<Vector(const Vector&)> drift; ///< f(x).
    std::function<Vector(const Vector&)> input_field; ///< g(x).
    std::function<double(const Vector&)> output; ///< h(x).
    std::function<Vector(const Vector&)> output_gradient; ///< Column gradient of h.
    /// Column gradient of L_f h = gradient(h)^T f(x); needed for degree two.
    std::function<Vector(const Vector&)> lie_drift_gradient;
};

/// @brief Desired input-output relative degree of the scalar output.
enum class InputOutputRelativeDegree {
    one, ///< ydot=a(x)+b(x)u.
    two ///< yddot=a(x)+b(x)u under the structural relative-degree assumptions.
};

/// @brief Pointwise decoupling/command checks.
struct FeedbackLinearizationOptions {
    /// Requested scalar output relative degree.
    InputOutputRelativeDegree relative_degree{InputOutputRelativeDegree::one};
    /// Finite nonnegative strict lower bound on |b(x)| in caller units.
    /// Zero still requires exact nonzero decoupling on represented operands.
    double minimum_decoupling_gain{0.};
    /// Lower allowed represented input, optionally negative infinity.
    double minimum_input{-std::numeric_limits<double>::infinity()};
    /// Upper allowed represented input, strictly above minimum.
    double maximum_input{std::numeric_limits<double>::infinity()};
    /// Nonnegative exact absolute tolerance on represented-model
    /// |a+b*u-v| in virtual-input units. Positive infinity requests only
    /// the residual diagnostic (no finite residual acceptance requirement).
    double maximum_virtual_residual{std::numeric_limits<double>::infinity()};
    /// Maximum state dimension admitted before invoking any callback.
    /// This does not bound callback allocations or runtime.
    std::size_t maximum_state_dimension{1024U*1024U};
};

/// @brief Reference values at the currently evaluated continuous-time instant.
struct FeedbackLinearizationReference {
    double output{0.}; ///< r(t).
    double first_derivative{0.}; ///< rdot(t).
    double second_derivative{0.}; ///< rddot(t), used for degree two.
};

/// @brief Continuous ideal output error dynamics gains.
struct FeedbackLinearizationTrackingGains {
    /// Positive gain k for degree one (e_dot=-k e), k_p for degree two.
    double output_error_gain{1.};
    /// Positive gain k_d for degree two (e_ddot=-k_d*e_dot-k_p*e).
    /// Ignored for degree one; must still be finite.
    double output_rate_error_gain{1.};
};

/// @brief Noncomplete outcome of pointwise feedback linearization.
enum class FeedbackLinearizationReason {
    none, ///< All configured pointwise checks passed.
    first_input_lie_nonzero, ///< Degree two requires exact represented L_g h=0.
    decoupling_gain_too_small, ///< Exact |b| did not exceed the specified threshold.
    unrepresentable_input, ///< Rounded ideal unconstrained input is out of range.
    input_limit, ///< Represented ideal input exceeds an allowed input bound.
    virtual_residual_limit, ///< Exact represented-model virtual residual exceeds tolerance.
    state_dimension_limit, ///< Declared state dimension exceeds the allowed cap.
    unsupported_floating_environment, ///< Detected unsupported floating-point environment.
    numerical_failure ///< Other numerical computation or bounded rounding-check failure.
};

/// @brief Pointwise output derivatives, candidate input and residual diagnostics.
struct FeedbackLinearizationResult {
    /// Output h(x) from the callback.
    double output{std::numeric_limits<double>::quiet_NaN()};
    /// Rounded L_f h. May overflow even when a finite command is recoverable.
    double lie_f_h{std::numeric_limits<double>::quiet_NaN()};
    /// Rounded L_g h. Can round to zero despite a nonzero exact represented dot.
    double lie_g_h{std::numeric_limits<double>::quiet_NaN()};
    /// True only if represented L_g h is exactly zero at this state.
    bool first_input_lie_exact_zero{false};
    /// Rounded drift a=L_f h (degree one) or L_f^2 h (degree two).
    double drift_lie{std::numeric_limits<double>::quiet_NaN()};
    /// Rounded b=L_g h (degree one) or L_g L_f h (degree two).
    double decoupling_gain{std::numeric_limits<double>::quiet_NaN()};
    /// Exact represented b is nonzero.
    bool decoupling_nonzero_exact{false};
    /// Exact represented |b| exceeds the configured threshold.
    bool decoupling_above_threshold{false};
    /// Rounded requested virtual input v. May overflow, even if cancellation
    /// with a permits a finite unconstrained command.
    double virtual_input{std::numeric_limits<double>::quiet_NaN()};
    /// Correctly rounded ideal unconstrained command, if available.
    /// Diagnostic only if complete() is false.
    double unconstrained_input{std::numeric_limits<double>::quiet_NaN()};
    /// Accepted represented input. NaN unless complete() is true.
    double input{std::numeric_limits<double>::quiet_NaN()};
    /// Rounded absolute |a+b*unconstrained_input-v| on represented callbacks.
    /// May round to zero or infinity; exact zero/tolerance checks are separate.
    double virtual_residual{std::numeric_limits<double>::quiet_NaN()};
    /// Whether that residual is exactly zero on the represented operands.
    bool residual_exact_zero{false};
    /// Number of exact quotient rounding-cell checks attempted (at most eight).
    std::size_t quotient_checks{0};
    /// Numerical completion status.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Specific pointwise outcome.
    FeedbackLinearizationReason reason{FeedbackLinearizationReason::numerical_failure};
    /// Diagnostic message.
    std::string message;
    /// @return True only if the pointwise represented input passed all checks.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Evaluate pointwise feedback linearization for a given finite virtual input.
/// @details Degree one uses a=L_f h, b=L_g h. Degree two requires exactly
/// zero represented L_g h at the evaluated state, then a=L_f(L_f h),
/// b=L_g(L_f h), using the supplied analytic gradient of L_f h.
/// The zero test at one state is NOT proof that L_g h vanishes in a neighborhood
/// or that a smooth relative-degree-two model/coordinate transform exists.
/// The caller supplies the model consistency and structural relative-degree
/// assumptions. The method is pointwise cancellation, not a proof of
/// closed-loop or internal/zero-dynamics stability, robust performance,
/// sampled implementability, or safe physical actuation. It does not silently
/// clamp a command outside the configured input bounds.
///
/// Accepts ordinary IEEE binary64 nearest-even with gradual underflow.
/// Detected unsupported environments fail closed; nonstandard unmasked
/// floating exceptions/traps or undetected inconsistent hardware controls
/// are outside the supported domain. The supported environment is checked after
/// each callback; detected callback-induced unsupported modes return no input
/// without forcing a different mode. Callback side effects, including flags,
/// are not rolled back. Lie products and virtual residual comparisons are
/// exact on the represented inputs; the unconstrained
/// quotient is accepted only after bounded exact nearest-even midpoint checks.
/// @param model Analytic input-affine SISO model.
/// @param state Finite state at the current instant.
/// @param virtual_input Finite desired first or second output derivative.
/// @param options Relative degree, gain/input/residual and dimension checks.
/// @return Pointwise input and diagnostics; check complete().
/// @throws std::invalid_argument For invalid arguments or nonfinite/mismatched
/// callback outputs under a supported floating environment. Callback
/// exceptions propagate.
FeedbackLinearizationResult input_output_feedback_linearize(
    const InputAffineSisoModel& model,const Vector& state,double virtual_input,
    const FeedbackLinearizationOptions& options={});

/// @brief Evaluate the continuous ideal output-tracking feedback law.
/// @details Let e=y-r. Degree one requests v=rdot-k*e. Degree two requests
/// v=rddot-k_p*e-k_d*(L_f h-rdot). Positive gains define Hurwitz
/// continuous ideal output-error dynamics, only if the assumed structural
/// relative degree is valid and the ideal cancellation is realized. No
/// conclusion is made about zero dynamics (especially when n exceeds
/// relative degree), model uncertainty, sampled/held-input behavior, or
/// actuator feasibility beyond the explicitly configured pointwise bounds.
/// Uses represented analytic products directly in the requested virtual
/// input expression, without first rounding all intermediate Lie terms.
/// @param model Analytic input-affine SISO model.
/// @param state Finite current state.
/// @param reference Finite desired output, first and second derivatives.
/// @param gains Positive gains for the active degree.
/// @param options Same pointwise checks as input_output_feedback_linearize().
/// @return Pointwise input and diagnostics; check complete().
/// @throws std::invalid_argument For invalid arguments or invalid callback outputs
/// under a supported floating environment. Callback exceptions propagate.
FeedbackLinearizationResult feedback_linearization_track(
    const InputAffineSisoModel& model,const Vector& state,
    const FeedbackLinearizationReference& reference,
    const FeedbackLinearizationTrackingGains& gains={},
    const FeedbackLinearizationOptions& options={});

} // namespace control_library

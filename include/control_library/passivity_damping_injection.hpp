#pragma once

/// @file
/// @brief Pointwise matched energy shaping and passivity-based damping injection.
/// @ingroup cl_control

#include <control_library/types.hpp>
#include <string>

namespace control_library {

/// A rounded binary mantissa/exponent diagnostic for a signed exact-term sum.
/// The sign and zero/nonzero classification are exact for the represented input
/// terms, but the mantissa is rounded. Reconstructing it as a double can lose
/// range (including round to zero); decisions do not use that reconstruction.
struct PassivityScaledValue {
    double fraction{}; ///< Signed mantissa, zero or magnitude in [0.5,1).
    int exponent{}; ///< Scale by 2^exponent.
};

/// Pointwise original matching residual bounds.
struct PassivityDampingOptions {
    /// Nonnegative finite absolute allowance for each matching defect.
    double matching_absolute_tolerance{0.};
    /// Nonnegative finite relative allowance, less than one, multiplying the
    /// sum of absolute original matching terms in each equation.
    double matching_relative_tolerance{1e-12};
};

/// Candidate command and independent original-equation diagnostics at one state.
struct PassivityDampingResult {
    Vector command; ///< Finite represented candidate u. Empty on numerical failure.
    bool has_candidate{false}; ///< Distinguishes a valid zero-port command from failure.
    bool unsupported_floating_environment{false}; ///< Detected arithmetic environment does not meet the numerical contract.
    bool exact_shaping_match{false}; ///< Every original matching defect is exactly zero.
    bool shaping_matched{false}; ///< Every original defect satisfies its exact term bound.
    bool nonincreasing_energy{false}; ///< Exact sign of the represented instantaneous rate <=0.
    bool strictly_decreasing_energy{false}; ///< Exact sign of the represented instantaneous rate <0.
    PassivityScaledValue maximum_matching_defect; ///< Rounded maximum absolute component diagnostic.
    PassivityScaledValue energy_rate; ///< Signed rounded magnitude diagnostic; sign is exact.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical matching and instantaneous energy-sign acceptance status.
    std::string message; ///< Diagnostic explanation of status.
    /// @return True when a represented candidate exists and both pointwise numerical checks succeeded.
    bool complete() const noexcept {return has_candidate&&status==NumericalStatus::success;}
};

/// @brief Evaluate a supplied matched-gradient shaping input and diagonal damping injection.
/// @param interconnection Exactly skew-symmetric, finite, nonempty square J.
/// @param state_damping Finite nonnegative diagonal of R, one per state.
/// @param input_map Finite G with one row per state; zero ports are permitted.
/// @param plant_gradient Supplied g = grad H, one per state.
/// @param desired_gradient Supplied gd = grad Hd, one per state.
/// @param shaping_input Supplied u_shape, one per port; this routine DOES NOT solve a matching PDE.
/// @param port_damping Finite nonnegative diagonal of D, one per port.
/// @param options Original componentwise matching allowances.
/// @return Pointwise represented candidate and matching/energy-rate diagnostics; check complete() for acceptance.
/// @details Model xdot=(J-diag(R))*g+G*u. Form u=RN(u_shape-diag(D)*G^T*gd)
/// in one exact signed-product sum per port, without rounding intermediate port
/// output or damping. Independently test (J-diag(R))*(g-gd)+G*u_shape=0 using
/// original terms and exact componentwise allowances. Certify the sign of
/// gd^T*((J-diag(R))*g+G*u) for the returned represented command, not the
/// ideal unrounded command. Success requires matching within bounds AND a
/// nonpositive exact instantaneous rate. Unmatched or energy-increasing finite
/// candidates have tolerance_not_met; they are not certified commands.
/// @note This is pointwise simple PBC, not general IDA-PBC, a matching-PDE
/// solver, an integrability test, trajectory/global stability or sampled/clamped
/// passivity guarantee. The caller supplies real time-independent storage
/// gradients and an actual model if interpreting the rate as energy derivative.
/// No saturation is performed. Requires detected nearest-even gradual binary64
/// arithmetic with floating exceptions masked. True command magnitude beyond
/// finite binary64 or nonzero exact command rounding to zero is refused.
/// @throws std::invalid_argument In a supported floating environment, for bad
/// dimensions, nonfinite values, non-skew J, negative damping or bad allowances.
PassivityDampingResult evaluate_passivity_damping_injection(
    const Matrix& interconnection,const Vector& state_damping,const Matrix& input_map,
    const Vector& plant_gradient,const Vector& desired_gradient,const Vector& shaping_input,
    const Vector& port_damping,const PassivityDampingOptions& options={});

/// @brief Classical collocated damping injection with no energy shaping.
/// Equivalent to desired_gradient=plant_gradient and zero shaping input, with default matching allowances.
/// @param interconnection Exactly skew-symmetric, finite, nonempty square J.
/// @param state_damping Finite nonnegative diagonal of R, one per state.
/// @param input_map Finite G with one row per state; zero ports are permitted.
/// @param energy_gradient Supplied instantaneous storage gradient, one per state.
/// @param port_damping Finite nonnegative diagonal damping, one per port.
/// @return Pointwise represented candidate and matching/energy-rate diagnostics; check complete() for acceptance.
PassivityDampingResult evaluate_passivity_damping_injection(
    const Matrix& interconnection,const Vector& state_damping,const Matrix& input_map,
    const Vector& energy_gradient,const Vector& port_damping);

} // namespace control_library

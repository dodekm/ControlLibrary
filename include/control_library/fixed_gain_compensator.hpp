/// @file
/// @brief Fixed-DC-gain first-order lead/lag local complex response design.
/// @ingroup cl_control
#pragma once

#include <control_library/types.hpp>
#include <complex>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>

namespace control_library {

/// @brief Shape of the represented continuous first-order stage.
enum class FixedDcGainCompensatorKind { pure_gain, lead, lag };

/// @brief Continuous compensator C(s)=dc_gain*(1+Tz*s)/(1+Tp*s).
/// Pure gain uses zero time constants. Other stages have strictly positive
/// finite represented time constants and the indicated strict relative order.
struct FixedDcGainCompensator {
    double dc_gain{1.}; ///< Positive finite continuous DC gain.
    double zero_time_constant{0.}; ///< Tz, seconds (zero for a pure gain).
    double pole_time_constant{0.}; ///< Tp, seconds (zero for a pure gain).
    FixedDcGainCompensatorKind kind{FixedDcGainCompensatorKind::pure_gain}; ///< Stage shape.
};

/// @brief Exact local response error certificate settings.
struct FixedDcGainDesignOptions {
    /// Finite nonnegative absolute complex-response error tolerance, in gain units.
    double absolute_response_tolerance{0.};
    /// Relative complex-response tolerance in [0,1), relative to the magnitude
    /// of the supplied complex target. A conservative exact sufficient check
    /// is used, not a numerically rounded evaluation of a complex norm.
    double relative_response_tolerance{128.*std::numeric_limits<double>::epsilon()};
    /// Local exact rounding-cell checks per time constant before independent
    /// bounded finite-lattice fallback (0 to 8, zero selects the lattice directly).
    std::size_t maximum_local_rounding_cell_checks{8};
};

/// @brief Work diagnostics for one correctly rounded scalar time-constant quotient.
struct FixedDcGainRoundingWork {
    std::size_t local_cells{0}; ///< Local exact rounding-cell checks (at most eight).
    bool used_lattice{false}; ///< Independent finite-lattice fallback was used.
    std::size_t lattice_midpoints{0}; ///< Fallback midpoint checks (at most 64).
};

/// @brief Outcome of exact domain checks, represented time constants and local response certification.
enum class FixedDcGainDesignReason {
    none, ///< Finite represented stage with exact sufficient error check.
    target_not_realizable, ///< Exact real positive-time-constant model cannot meet target.
    unrepresentable_time_constant, ///< Required correctly rounded positive time constant is zero or infinite.
    rounded_phase_order_lost, ///< Sequential represented solution cannot retain required strict lead/lag order.
    response_error_limit, ///< Candidate failed conservative exact local response tolerance check.
    unsupported_floating_environment, ///< Detected arithmetic/domain or binary64 layout unsupported.
    numerical_failure ///< Unexpected exact computation or bounded rounding search failure.
};

/// @brief Design outcome and original cross-equation diagnostics.
struct FixedDcGainDesignResult {
    /// Actionable represented stage only on successful response certification.
    std::optional<FixedDcGainCompensator> compensator;
    /// Exact positive-real stage target feasible (or pure gain), before rounding.
    bool exact_target_realizable{false};
    /// True only if the rigorous original-component sufficient test for the
    /// stated local complex-response error bound passed.
    bool local_response_error_certified{false};
    /// Computed sequential represented Tp, diagnostic only on failure; may be zero/infinite.
    double candidate_pole_time_constant{std::numeric_limits<double>::quiet_NaN()};
    /// Computed sequential represented Tz, diagnostic only on failure; may be zero/infinite.
    double candidate_zero_time_constant{std::numeric_limits<double>::quiet_NaN()};
    /// Rounded real cross-equation residual a-K-b*omega*Tp; may be zero or infinite
    /// despite nonzero finite/unrepresentable exact represented magnitude.
    double real_cross_residual{std::numeric_limits<double>::quiet_NaN()};
    /// Rounded imaginary cross-equation residual b+a*omega*Tp-K*omega*Tz.
    double imaginary_cross_residual{std::numeric_limits<double>::quiet_NaN()};
    bool real_cross_residual_exact_zero{false}; ///< Exact represented real cross residual is zero.
    bool imaginary_cross_residual_exact_zero{false}; ///< Exact represented imaginary cross residual is zero.
    /// t=floor(log2(max(abs(a),abs(b)))) used for the conservative target scale 2^t.
    int target_scale_exponent{0};
    /// d>=0 such that 2^d <= abs(1+j*omega*Tp), used in the original residual certificate.
    int denominator_scale_exponent{0};
    FixedDcGainRoundingWork pole_rounding; ///< Work for Tp.
    FixedDcGainRoundingWork zero_rounding; ///< Work for sequential Tz.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical completion classification.
    FixedDcGainDesignReason reason{FixedDcGainDesignReason::numerical_failure}; ///< Specific outcome.
    std::string message; ///< Diagnostic message.
    /// @return True only when a certified represented local response stage is available.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Design a first-order positive-DC-gain stage for a specified complex response at one frequency.
/// @details Unlike maximum-phase-centered lead design, DC gain K is fixed by the
/// caller and the target complex stage response a+jb at angular frequency omega
/// is prescribed directly. The mathematical domain is positive finite K, omega,
/// and finite target. If b=0, only a=K is exactly realizable (pure gain).
/// Otherwise strict positive Tp=(a-K)/(b*omega) and ideal positive
/// Tz=(a*a-a*K+b*b)/(K*b*omega) are required, with a>0; b>0 denotes lead,
/// b<0 lag. These domain signs are checked on original represented inputs.
/// Tp is correctly rounded to binary64 first, then Tz is correctly rounded from
/// (b+a*omega*represented_Tp)/(K*omega), retaining the original imaginary cross
/// relation as closely as represented Tz allows. This is intentionally a
/// sequential represented solve, not an assertion that both independent
/// ideal-real time constants were separately rounded.
///
/// Success requires strictly ordered finite positive represented time constants
/// for the indicated phase and a conservative exact sufficient check of
/// abs(C(j*omega)-(a+jb)) <= absolute_response_tolerance +
/// relative_response_tolerance*abs(a+jb), in exact real arithmetic on the
/// represented output stage parameters. Uses exact signed products in the
/// original cross equations, not an overflow-prone complex division nor a
/// measured achieved response. A conservative check may reject a usable
/// approximate stage; it does not search for another pair of rounded constants.
/// Only exact mathematical domain failure reports target_not_realizable.
///
/// This is a local frequency-response interpolation rule for one continuous
/// first-order stage, not a proof of loop stability, robust margins, absence of
/// other crossovers, controller realizability at a sample period, physical
/// gain/actuator limits, or safe operation. Caller verifies its overall design.
/// Ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, gradual
/// underflow under detected controls and strict compiler arithmetic required.
/// Unsupported detected arithmetic returns no stage and does not force caller
/// mode. Successful guard restores standard probe flags; normal computation
/// may set flags. No universal detection claim for arbitrary nonstandard modes.
/// @param dc_gain Positive finite K in gain units.
/// @param angular_frequency Positive finite omega in rad/s.
/// @param target_response Finite desired stage complex response a+jb.
/// @param options Local response error tolerances and bounded rounding strategy.
/// @return Certified represented stage or detailed refusal with diagnostics.
/// @throws std::invalid_argument On invalid input domain/settings (in supported environment).
FixedDcGainDesignResult design_fixed_dc_gain_compensator(double dc_gain,double angular_frequency,
    std::complex<double> target_response,const FixedDcGainDesignOptions& options={});

} // namespace control_library

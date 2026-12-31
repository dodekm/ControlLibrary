/// @file
/// @brief Explicitly sampled scalar relative-degree-one super-twisting law.
/// @ingroup cl_control
#pragma once

#include <limits>
#include <optional>

namespace control_library {

/// Scalar normalized surface model ds/dt = u + d(t), known positive
/// input direction. The caller supplies the measured surface, not position
/// and velocity; this is distinct from first_order_sliding_mode().
struct SuperTwistingOptions {
    double square_root_gain{1.}; ///< k1>0, normalized control/sqrt(surface) units.
    double integral_gain{1.}; ///< k2>0, normalized control/time units.
    double sample_time{0.01}; ///< Positive sample interval h.
    double minimum_output{-std::numeric_limits<double>::infinity()}; ///< Lower output bound; negative infinity means unbounded below.
    double maximum_output{std::numeric_limits<double>::infinity()}; ///< Upper output bound; positive infinity means unbounded above.
    /// Conservative directional conditional integration. At the SAME sampled
    /// surface, reject a positive increment if the exact represented prospective
    /// raw command exceeds the upper bound, or a negative one below the lower.
    /// Also reject if nearest rounding of the retained state alone would cross that bound.
    /// No projection, partial increment or back-calculation.
    bool conditional_anti_windup{true};
};

/// @brief Current represented command and transactional sampled integral-update diagnostics.
struct SuperTwistingStepResult {
    double control{0.}; ///< Finite command to hold until the next sample.
    std::optional<double> unclamped_control; ///< Rounded raw command if finite; otherwise empty.
    double surface{0.}; ///< Finite measured scalar surface at this sample.
    double integral_before{0.}; ///< v[k], used for the current command.
    double integral_after{0.};  ///< v[k+1], committed only upon successful step.
    bool saturated_low{false};  ///< Exact evaluated raw command below finite lower bound.
    bool saturated_high{false}; ///< Exact evaluated raw command above finite upper bound.
    bool integration_frozen{false}; ///< Prospective exact or rounded-state bound check rejected the increment.
    bool update_rounded_away{false}; ///< Nonzero signed increment rounded back to old state, not frozen.
};

/// Explicit forward-Euler sampled implementation:
/// q[k]=sign(s[k]), sign(0)=0;
/// u_raw[k]=-k1*sqrt(abs(s[k]))*q[k]+v[k];
/// u[k]=clip(u_raw[k]); v[k+1]=v[k]-h*k2*q[k] (unless frozen).
/// Current command uses v[k], not the updated state. Integrator is retained
/// in control units and caller applies any physical input normalization.
/// For the ideal continuous super-twisting differential inclusion, matched
/// disturbances with bounded derivative, sufficient gains, correct input
/// direction and no saturation are important assumptions. This sampled class
/// does not certify continuous finite-time or sampled convergence, absence of
/// chattering, robustness under unmatched uncertainty, or feasible saturation.
/// Requires nearest/gradual IEC 559 binary64 arithmetic.
class SampledSuperTwisting {
  public:
    /// Validate finite positive gains/time and strictly ordered non-NaN limits.
    /// Initial integral state is finite. Invalid domains throw std::invalid_argument;
    /// unsupported detected arithmetic throws std::runtime_error.
    /// @param options Positive finite gains, sample interval, output bounds and integration policy.
    /// @param integral_state Finite initial integral term in control units.
    explicit SampledSuperTwisting(SuperTwistingOptions options, double integral_state = 0.);

    /// Advance exactly one sample from finite measured surface. Square root is
    /// the ordinary evaluated double; exact represented product sums determine
    /// raw finite rounding, saturation and the state update. Throws
    /// std::overflow_error if the required rounded command or retained state is
    /// nonfinite. Failed calls leave integral memory unchanged.
    /// @param surface Finite measured scalar surface in normalized coordinates.
    /// @return Current held command and diagnostic state after a successful transactional update.
    SuperTwistingStepResult step(double surface);

    /// Assign a finite integral state; no implicit output projection.
    /// The integral is an internal control term, not the complete raw command.
    /// @param integral_state Finite replacement integral term in control units.
    void reset(double integral_state = 0.);
    /// @return Current retained integral term in control units.
    double integral_state() const noexcept { return integral_; }
    /// @return Borrow the configured immutable gain, timing, bounds and integration settings.
    const SuperTwistingOptions& options() const noexcept { return options_; }

  private:
    SuperTwistingOptions options_;
    double integral_{0.};
};

} // namespace control_library

/// @file
/// @brief Bounded paired experimental finite-difference extremum seeking for a scalar parameter.
/// @ingroup cl_control
#pragma once

#include <cstddef>

namespace control_library {

/// @brief Fixed scalar minimization domain, perturbation radius and adaptation limits.
/// All entries must be finite; lower<=upper, radius>0, gain>=0, maximum_center_move>=0.
struct PairedExtremumSeekingOptions {
    double lower_parameter{-1.}; ///< Inclusive finite lower parameter bound.
    double upper_parameter{1.}; ///< Inclusive finite upper parameter bound.
    double probe_radius{.1}; ///< Positive maximum exact distance of either experiment from the center.
    double adaptation_gain{.1}; ///< Nonnegative gradient-step gain (parameter squared per cost unit).
    double maximum_center_move{.1}; ///< Nonnegative maximum exact distance of the updated center from the old center.
};

/// @brief Explicit paired experiment requests at the current center.
/// Numeric-zero probe endpoints are canonical +0. available=false means no two
/// distinct represented points fit within the requested domain and probe radius;
/// it is not an optimum, stationarity or experimental failure certificate.
struct PairedExtremumProbes {
    std::size_t generation{0}; ///< Reset generation of this seeker instance.
    std::size_t iteration{0}; ///< Number of consumed pairs since most recent reset.
    double center{0.}; ///< Exact represented current center (signed zero bit retained).
    double lower_probe{0.}; ///< Least represented point in the closed probe-radius/domain intersection.
    double upper_probe{0.}; ///< Greatest represented point in the closed probe-radius/domain intersection.
    bool available{false}; ///< True exactly when lower_probe and upper_probe differ numerically.
    std::size_t lower_lattice_midpoints{0}; ///< Number of exact lower-endpoint midpoint tests, at most 64.
    std::size_t upper_lattice_midpoints{0}; ///< Number of exact upper-endpoint midpoint tests, at most 64.
};

/// @brief Exact unprojected center relative to the represented admissible center-move interval.
enum class PairedExtremumProjection {
    none, ///< Exact real center proposal belongs to the inclusive represented-endpoint interval.
    lower, ///< Exact real proposal lies strictly below the least admissible represented center.
    upper ///< Exact real proposal lies strictly above the greatest admissible represented center.
};

/// @brief Consumed experiment and committed bounded next center.
struct PairedExtremumSeekingStep {
    PairedExtremumProbes probes; ///< Actual current pair (including source diagnostic work counts).
    /// Sign of J(upper_probe)-J(lower_probe), i.e. sign of exact secant gradient, -1, 0 or +1.
    int secant_gradient_sign{0};
    double least_allowed_center{0.}; ///< Least represented center within domain and exact maximum move.
    double greatest_allowed_center{0.}; ///< Greatest represented center within domain and exact maximum move.
    double next_center{0.}; ///< Projected and nearest-even rounded new center, finite and admissible.
    PairedExtremumProjection projection{PairedExtremumProjection::none}; ///< Exact comparison before rounding the center proposal.
    bool center_changed{false}; ///< Whether the center changed numerically; signed zeros compare equal.
    std::size_t lower_move_lattice_midpoints{0}; ///< Exact midpoint tests to find least allowed center, at most 64.
    std::size_t upper_move_lattice_midpoints{0}; ///< Exact midpoint tests to find greatest allowed center, at most 64.
    std::size_t proposal_lattice_midpoints{0}; ///< Exact midpoint tests to enclose unprojected center, at most 64 (excluding final cell test).
};

/// @brief Sampled paired-experiment finite-difference scalar extremum seeker (minimization).
/// @details Request two distinct represented parameters within a supplied finite
/// domain and exact radius of the current center c. Use the farthest admissible
/// represented point on each side (one probe may equal c, for example at a bound).
/// The user independently measures finite scalar costs J_lo and J_hi at those
/// parameters. After receiving a valid matching pair, use the ideal real proposal
/// c_star = c - gain*(J_hi-J_lo)/(x_hi-x_lo).
/// The denominator is strictly positive in exact real arithmetic. The exact
/// proposal is compared against the least/greatest REPRESENTED center permitted
/// by the domain and exact maximum move from c; then projected to those endpoints
/// or rounded once to nearest-even binary64 inside that interval. No difference,
/// quotient, or product is first rounded to binary64. No hidden relaxation of
/// either radius/move bound; if the probe endpoints coincide, no update is possible.
/// Exact zero proposals use +0; a negative nonzero interior ideal proposal rounded
/// to zero uses -0; projected/representable-neighborhood zero endpoints use +0.
///
/// This is a derivative-free, paired experimental finite-difference variant of
/// sampled extremum seeking, not a classical continuous sinusoidal dither/filter
/// design, offline objective-function solver, adaptive plant identification, or
/// convergence certificate. It takes no objective callback and initiates no
/// experiment. The caller must implement the experiments, associate both costs
/// with their requested parameters and valid current reset/iteration, allow any
/// necessary settling, and validate safe domain, timing, repeatability, gains and
/// use of the resulting center externally. Numeric pair matching detects stale
/// or altered coordinates/index in the instance, not measurement authenticity or
/// a pair from another identical copy. The mathematical secant is not necessarily
/// a true gradient at c, especially with asymmetric probes, dynamic/time-varying
/// costs, disturbances or measurement noise. No claim of stationary/global optimum,
/// convergence rate, robust stability, true-model/physical constraint or safety
/// follows. A no-motion result can arise from clipping, granularity or zero gain.
///
/// Requires ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected
/// gradual underflow and strict compiler arithmetic for construction, probes,
/// advance and reset. No caller mode is forced. Probe standard flags are restored
/// on successful flag handling; normal exact arithmetic may raise flags. On
/// failure no state is mutated. Bounded fixed-size exact arithmetic scratch,
/// bounded finite-lattice searches, no per-iteration growing storage. Copies
/// have independent state (generation is a local counter, not a unique identifier).
/// Caller owns chronological experimental process; not internally synchronized.
class PairedExtremumSeeker {
  public:
    /// @brief Initialize with a finite center within the inclusive specified domain.
    /// @param initial_center Finite parameter within the domain.
    /// @param options Fixed domain, exact probe radius and move/adaptation limits.
    /// @throws std::invalid_argument On invalid parameters or initial center.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    explicit PairedExtremumSeeker(double initial_center,const PairedExtremumSeekingOptions& options={});
    /// @brief Request representable lower/upper probes without changing state.
    /// @return Explicit pair, ready flag, generation/iteration and search diagnostics.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved bracket consistency.
    PairedExtremumProbes probes() const;
    /// @brief Consume externally measured finite costs for the exact current distinct probe pair and update center.
    /// @param issued_pair Previously requested pair, matching current instance generation, iteration and coordinates.
    /// @param lower_cost Finite measured scalar cost associated with lower_probe.
    /// @param upper_cost Finite measured scalar cost associated with upper_probe.
    /// @return Exact classified bounded center step and pre-update pair.
    /// @throws std::invalid_argument If costs are nonfinite or pair coordinates/generation/iteration do not match.
    /// @throws std::logic_error If the current pair has no distinct represented probes.
    /// @throws std::overflow_error If iteration cannot be incremented.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved exact bracket.
    PairedExtremumSeekingStep advance(const PairedExtremumProbes& issued_pair,double lower_cost,double upper_cost);
    /// @brief Reset center, invalidate the old generation of probe pairs, and reset iteration to zero.
    /// @param center New finite center within the same inclusive domain.
    /// @throws std::invalid_argument If center is invalid.
    /// @throws std::overflow_error If generation cannot be incremented.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset(double center);
    /// @return Current stored center; no arithmetic is performed.
    double center() const noexcept {return center_;}
    /// @return Number of successfully consumed cost pairs since initialization/reset.
    std::size_t iteration() const noexcept {return iteration_;}
    /// @return Current local reset generation.
    std::size_t generation() const noexcept {return generation_;}
    /// @return Fixed options as supplied.
    PairedExtremumSeekingOptions options() const noexcept {return options_;}
  private:
    PairedExtremumProbes evaluate_probes() const;
    PairedExtremumSeekingOptions options_;
    double center_{0.};
    std::size_t iteration_{0},generation_{0};
};

} // namespace control_library

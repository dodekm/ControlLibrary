/// @file
/// @brief Sampled scalar period-memory repetitive compensation with bounded correction.
/// @ingroup cl_control
#pragma once

#include <cstddef>
#include <limits>
#include <vector>

namespace control_library {

/// @brief Fixed scalar repetitive compensator settings.
/// All scalar values must be finite; q must be in [0,1] and lower<=upper.
struct RepetitiveCompensatorOptions {
    double forgetting_factor{1.}; ///< q, multiplicative memory factor over one complete period.
    double learning_gain{0.}; ///< ell, signed gain applied to the supplied scalar error.
    double lower_correction{-std::numeric_limits<double>::max()}; ///< Inclusive finite lower correction bound.
    double upper_correction{std::numeric_limits<double>::max()}; ///< Inclusive finite upper correction bound.
    std::size_t maximum_period_samples{1024U*1024U}; ///< Cap on stored phase entries before allocating/copying memory.
};

/// @brief Exact unclipped update's relationship to the configured inclusive correction interval.
enum class RepetitiveCorrectionClip {
    none, ///< The exact real update is within the inclusive interval.
    lower, ///< The exact real update is strictly below the lower bound.
    upper ///< The exact real update is strictly above the upper bound.
};

/// @brief Current phase and the evaluated future same-phase correction.
struct RepetitiveCompensatorStep {
    std::size_t sample_index{0}; ///< Index k of the current sampled phase, prior to advance.
    std::size_t phase_index{0}; ///< k modulo period_samples().
    double current_correction{0.}; ///< Stored correction c[k] available to the caller at node k.
    /// Nearest-even binary64 display of the exact *unclipped* future update; may be infinite.
    double unconstrained_correction{0.};
    /// Finite bound-limited correction to be stored for node k+N after successful advance.
    double scheduled_correction{0.};
    /// Exact pre-rounded clip classification. A rounded diagnostic equal to a bound
    /// does not imply the exact update was within that inclusive bound.
    RepetitiveCorrectionClip clip{RepetitiveCorrectionClip::none};
};

/// @brief Causal scalar repetitive compensation with one-period phase memory.
/// @details The object stores N corrections in explicit initial phase order
/// c[0],...,c[N-1]. At node k, current_correction() reads c[k] before mutation.
/// After the caller has obtained the error e[k] associated with that phase,
/// advance(e[k]) schedules the correction
/// c[k+N] = clip(q*c[k] + ell*e[k], lower, upper).
/// It returns the pre-update phase, current correction and scheduled correction,
/// then moves to the next phase. No future error or plant output is used. Each
/// finite input and option denotes its exact represented binary64 real value.
/// Form the two products and sum exactly, compare against inclusive bounds in
/// exact real arithmetic, then round the unclipped in-range update once to
/// nearest-even or use the selected bound exactly. The standalone unclipped
/// diagnostic may overflow, even though the scheduled correction remains finite.
/// A selected bound retains its supplied signed-zero bit; an exact unclipped
/// sum of zero uses +0, and a negative nonzero ideal sum rounded to zero uses -0.
/// Initial phase entries retain their bits. preview(error) evaluates without commit.
///
/// This is the period-memory branch of a sampled scalar repetitive controller,
/// with a scalar forgetting factor, fixed learning gain and optional bounded
/// correction. It is not a plant controller synthesis, identification, timing
/// synchronization, prediction, multi-phase zero-phase Q-filter, or model-based
/// finite-trial ILC. The caller supplies correctly phased errors, sampling clock,
/// any base feedback controller, and the actual correction application. The
/// current correction returned here is a scheduled value, not evidence that an
/// actuator applied it. Clipping a correction does not certify total input,
/// physical output limits, stability, convergence, actual disturbance rejection,
/// robustness, or safe operation. q=1 supplies an ideal period-memory recurrence,
/// not a general stability guarantee. Actual represented rounded updates are
/// not in general a real-linear filter or exact real-arithmetic closed loop.
///
/// Requires ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST,
/// detected gradual underflow and strict compiler arithmetic for construction,
/// preview/advance and reset. No caller mode is forced. Probe standard flags
/// are restored on successful flag handling; normal diagnostics may raise flags.
/// Failures before commit leave phase memory/index unchanged. Memory is O(N)
/// doubles with bounded fixed-size exact arithmetic scratch, no per-step growth.
/// Copying gives independent memory; moved-from objects are not usable except
/// destruction/assignment. No internal synchronization or time base.
class SampledRepetitiveCompensator {
  public:
    /// @brief Initialize with explicit correction for each first-period phase, ordered from phase zero.
    /// @param initial_phase_corrections Nonempty finite bounded vector of N initial phase corrections.
    /// @param options Fixed period-memory settings and phase-entry cap.
    /// @throws std::invalid_argument On invalid parameters or out-of-bound phase values.
    /// @throws std::length_error On period cap or allocation-size representability violation.
    /// @throws std::bad_alloc If the bounded phase memory cannot be allocated.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    explicit SampledRepetitiveCompensator(const std::vector<double>& initial_phase_corrections,
                                          const RepetitiveCompensatorOptions& options={});
    /// @brief Initialize all N first-period phases to the same explicitly supplied correction.
    /// @param period_samples Positive number of phases in a complete repetitive period.
    /// @param initial_correction Finite value within the inclusive correction bounds.
    /// @param options Fixed period-memory settings and phase-entry cap.
    /// @return Repetitive compensator with the specified constant initial phase memory.
    /// @throws std::invalid_argument On zero period, invalid parameters or invalid initial value.
    /// @throws std::length_error On period cap or allocation-size representability violation.
    /// @throws std::bad_alloc If the bounded phase memory cannot be allocated.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    static SampledRepetitiveCompensator constant_initialization(std::size_t period_samples,double initial_correction,
                                               const RepetitiveCompensatorOptions& options={});
    /// @brief Read the current phase correction without advancing or doing floating arithmetic.
    /// @return Scheduled finite correction c[k], in the caller's correction units.
    double current_correction() const;
    /// @brief Evaluate an error sample's future same-phase update without changing memory or index.
    /// @param error Finite scalar error associated with the current phase k.
    /// @return Current and candidate future same-phase corrections, with exact clip diagnostics.
    /// @throws std::invalid_argument If the supplied error is nonfinite.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved numerical consistency.
    RepetitiveCompensatorStep preview(double error) const;
    /// @brief Evaluate the current error, commit the same-phase correction for k+N, and advance one phase.
    /// @param error Finite scalar error associated with the current phase k.
    /// @return Pre-advance result containing c[k], newly scheduled c[k+N], index and clip diagnostics.
    /// @throws std::invalid_argument If the supplied error is nonfinite.
    /// @throws std::overflow_error If the sample count cannot be incremented.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved numerical consistency.
    RepetitiveCompensatorStep advance(double error);
    /// @brief Replace memory for the same N phases and return to sample/phase index zero.
    /// @param initial_phase_corrections N finite bounded entries in phase-zero-first order.
    /// @throws std::invalid_argument On invalid size or values.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset(const std::vector<double>& initial_phase_corrections);
    /// @brief Restore every phase to a supplied constant and return to sample/phase index zero.
    /// @param initial_correction Finite value within inclusive correction bounds.
    /// @throws std::invalid_argument On invalid value.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset_constant(double initial_correction);
    /// @return Number of stored phases in a complete repetitive period.
    std::size_t period_samples() const noexcept {return memory_.size();}
    /// @return Number of completed sample advances since initialization/reset.
    std::size_t sample_index() const noexcept {return sample_index_;}
    /// @return Current phase index, in [0,period_samples()) for a usable object.
    std::size_t phase_index() const noexcept {return phase_index_;}
    /// @return Fixed settings as supplied.
    RepetitiveCompensatorOptions options() const noexcept {return options_;}
  private:
    struct ConstantInitializationTag{};
    SampledRepetitiveCompensator(std::size_t period,double value,const RepetitiveCompensatorOptions& options,
                                 ConstantInitializationTag);
    void require_ready() const;
    RepetitiveCompensatorStep evaluate(double error) const;
    RepetitiveCompensatorOptions options_;
    std::vector<double> memory_;
    std::size_t sample_index_{0},phase_index_{0};
};

} // namespace control_library

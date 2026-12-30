/// @file
/// @brief Exact accumulated two-sided tabular Page CUSUM for a supplied scalar baseline.
/// @ingroup cl_identification
#pragma once

#include <cstddef>
#include <memory>
#include <optional>

namespace control_library {

/// @brief Fixed baseline, allowances and decision thresholds in the observed scalar units.
/// All values must be finite; allowances must be nonnegative and thresholds strictly positive.
struct PageCusumOptions {
    double baseline{0.}; ///< Supplied unchanged in-control reference level mu.
    double upward_allowance{0.}; ///< Nonnegative k+ subtracted from the upward residual.
    double downward_allowance{0.}; ///< Nonnegative k- subtracted from the downward residual.
    double upward_threshold{1.}; ///< Strictly positive h+; crossing rule is exact S+ >= h+.
    double downward_threshold{1.}; ///< Strictly positive h-; crossing rule is exact S- >= h-.
};

/// @brief First exact threshold-crossing direction (latched until explicit reset).
enum class PageCusumAlarm {
    none, ///< Neither statistic has yet reached its threshold.
    upward, ///< Positive excursion statistic reached its threshold.
    downward ///< Negative excursion statistic reached its threshold.
};

/// @brief Display of one nonnegative exact accumulated excursion.
/// The exact threshold comparison is separate from the rounded diagnostic values.
struct PageCusumStatistic {
    double value{0.}; ///< Nearest-even binary64 display, possibly +infinity beyond range.
    double fraction{0.}; ///< Normalized rounded mantissa, in [0.5,1) if nonzero; zero otherwise.
    int exponent{0}; ///< Display scale: fraction * 2^exponent approximates the exact statistic.
    bool reaches_threshold{false}; ///< Exact threshold comparison, not a comparison of value or fraction.
};

/// @brief Completed or last latched detector state, with exact decision and chronology.
struct PageCusumResult {
    std::size_t observations{0}; ///< Count of consumed observations since reset.
    bool consumed{false}; ///< True only for a step that actually consumed its supplied observation.
    PageCusumStatistic upward; ///< Current positive excursion, measured from its own running minimum.
    PageCusumStatistic downward; ///< Current negative excursion, measured from its own running minimum.
    PageCusumAlarm alarm{PageCusumAlarm::none}; ///< First exact threshold crossing, if any.
    std::optional<std::size_t> first_alarm_observation; ///< Zero-based index of first crossing.
};

/// @brief Fixed-baseline, first-alarm two-sided Page tabular cumulative sum.
/// @details Before an alarm, one finite sample x updates the exact real statistics
/// S+ = max(0, S+ + x - baseline - upward_allowance), and
/// S- = max(0, S- + baseline - x - downward_allowance), initialized to zero.
/// Inputs and parameters denote their original represented binary64 real values.
/// No intermediate subtraction or sum is rounded to binary64 between steps;
/// both exact excursions are retained in bounded internal integer-product sums.
/// Zero excursions reset their exact accumulator. Compare each exact positive
/// statistic against its own finite threshold using inclusive >=. Rounded
/// display values may equal a threshold below an actual exact crossing, and the
/// first alarm's exact finite real statistic can exceed the binary64 finite range.
/// With nonnegative allowances both directions cannot first cross simultaneously.
/// Either first alarm latches the state. Later valid calls return the same state
/// without consuming the new observation until reset; invalid inputs still throw.
/// snapshot() is a read of the last result (consumed=false) and changes no state.
///
/// This is the classical tabular Page change-detection recurrence with a supplied
/// fixed baseline, allowance and threshold. It is not the regression recursive
/// residual CUSUM/CUSUMSQ test, a baseline estimator, a variance estimator, a
/// calibrated likelihood-ratio test for arbitrary distributions, or a physical
/// alarm/safety system. Thresholds, target shifts and false-alarm/detection-delay
/// tradeoffs depend on the caller's statistical process assumptions and must be
/// selected and validated separately. No independence, distribution, stationarity,
/// probability, detection certainty, or actuator action is asserted here. No clock
/// is used; each accepted step represents one observation in caller order.
///
/// Ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, gradual underflow
/// under detected controls, and strict compiler arithmetic required for the initial
/// parameter-setting constructor, step, and reset. No caller mode is forced. Probe standard flags are restored
/// when successful; normal diagnostic evaluation may raise flags. Failure before
/// commit leaves previous state intact. Fixed memory independent of past sample
/// count (one bounded allocation at construction, no per-step allocation for
/// successful updates). Copies have independent exact state; moved-from objects
/// support only destruction or assignment. Not internally synchronized.
class PageCusumDetector {
  public:
    /// @brief Initialize both excursions at zero using the given fixed parameters.
    /// @param options Finite baseline, nonnegative allowances and positive thresholds.
    /// @throws std::invalid_argument On invalid parameters.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    explicit PageCusumDetector(const PageCusumOptions& options={});
    /// @brief Destroy stored detector state.
    ~PageCusumDetector();
    /// @brief Copy exact state and parameters independently.
    /// @param other Detector whose exact state and parameters are independently copied.
    PageCusumDetector(const PageCusumDetector& other);
    /// @brief Replace with independent copy of exact state and parameters.
    /// @param other Detector whose exact state and parameters replace this object.
    /// @return Reference to this detector after assignment.
    PageCusumDetector& operator=(const PageCusumDetector& other);
    /// @brief Move detector ownership.
    /// @param other Detector from which ownership is transferred.
    PageCusumDetector(PageCusumDetector&& other) noexcept;
    /// @brief Move detector ownership into this object.
    /// @param other Detector from which ownership is transferred.
    /// @return Reference to this detector after assignment.
    PageCusumDetector& operator=(PageCusumDetector&& other) noexcept;
    /// @brief Consume a finite observation, or return the already latched result without consuming it.
    /// @param observation Finite scalar observation in baseline/threshold units.
    /// @return Exact decision and current rounded/exponent-separated displays.
    /// @throws std::invalid_argument On nonfinite observation.
    /// @throws std::overflow_error If an unlatched sample count cannot be incremented.
    /// @throws std::runtime_error On detected unsupported arithmetic or unexpected exact-state inconsistency.
    PageCusumResult step(double observation);
    /// @brief Read the most recent state, without consuming a sample (no arithmetic performed).
    /// @return Last committed statistics, decision and count with consumed=false.
    PageCusumResult snapshot() const;
    /// @brief Clear excursions, latched alarm and count, preserving fixed parameters.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset();
    /// @return Fixed detector parameters as supplied.
    PageCusumOptions options() const noexcept {return options_;}
  private:
    struct State;
    void require_ready() const;
    PageCusumOptions options_;
    std::unique_ptr<State> state_;
};

} // namespace control_library

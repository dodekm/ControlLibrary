/// @file
/// @brief Causal trailing-window scalar Hampel median/MAD outlier replacement.
/// @ingroup cl_identification
#pragma once

#include <cstddef>
#include <vector>

namespace control_library {

/// @brief Fixed odd-window raw median-absolute-deviation filtering options.
struct HampelFilterOptions {
    std::size_t window_samples{7}; ///< Complete odd trailing window N>=3, including the current raw sample.
    double threshold_multiplier{3.}; ///< Finite nonnegative multiplier of raw MAD (no hidden Gaussian normalization).
    double absolute_threshold_floor{0.}; ///< Finite nonnegative minimum threshold in the raw observation units.
    std::size_t maximum_window_samples{65535}; ///< Cap on complete window entries before allocating history/workspace.
};

/// @brief Current causal Hampel evaluation and exact decision diagnostics.
struct HampelFilterStep {
    std::size_t sample_index{0}; ///< Index of the evaluated new raw sample since initialization/reset.
    double median{0.}; ///< Numeric odd-window median (numeric zero canonical +0).
    /// Nearest-even binary64 display of the exact median absolute deviation from that median.
    double median_absolute_deviation{0.};
    /// Nearest-even binary64 display of exact |raw sample - median| (may be +infinity).
    double absolute_deviation{0.};
    /// Nearest-even binary64 display of exact max(multiplier*MAD, absolute floor) (may be +infinity).
    double threshold{0.};
    /// Original raw sample if retained (bits preserved) or represented median if replaced.
    double filtered_sample{0.};
    /// True exactly when the original real deviation strictly exceeds the exact threshold.
    /// Equality is retained even when one or both diagnostics have rounded or overflowed.
    bool replaced{false};
    /// True iff the supplied floor strictly exceeds the exact scaled raw MAD threshold.
    bool floor_active{false};
    /// True iff the absolute_deviation display is finite.
    bool finite_deviation{true};
    /// True iff the threshold display is finite.
    bool finite_threshold{true};
    /// Number of exact left/right absolute deviation comparisons in the median merge (at most N/2).
    std::size_t deviation_merge_comparisons{0};
};

/// @brief Causal odd-window trailing scalar Hampel robust outlier replacement.
/// @details Form the complete window consisting of the N-1 prior RAW samples
/// and the current finite raw sample; take the numeric odd-window median m and
/// exact real median absolute deviation d=median_i |x_i-m|. Replace the current
/// sample with m only when its EXACT represented-input real absolute deviation
/// strictly exceeds max(threshold_multiplier*d,absolute_threshold_floor).
/// Equality, including zero threshold and zero deviation, retains the raw sample.
/// Zero MAD is not a failure and there is no hidden scale floor/normalization.
/// The user may choose a conventionally scaled multiplier separately, e.g.
/// 4.4478 for approximately three times the normal-reference MAD scale factor.
/// No statistical threshold calibration follows from that setting.
///
/// All supplied binary64 operands denote their exact represented real values.
/// Sort the finite window numerically once; order the deviations on either side
/// of the median by merging their monotone outward sequences. Cross-side order
/// uses the exact sign of 2*m-left-right, not rounded absolute deviations or
/// overflowing standalone differences. Retain the selected exact deviation as
/// its original sample/median pair; evaluate the exact threshold and strict
/// replacement comparison by original signed products, before producing rounded
/// diagnostics. Individual deviation/threshold displays can overflow to positive
/// infinity or round to equal values without losing the exact decision. For an
/// odd finite window the median absolute deviation is always within finite range.
/// Numeric-zero median and exact-zero diagnostic magnitudes use canonical +0;
/// an unreplaced zero raw sample retains its original sign bit.
///
/// Explicit history contains N-1 prior raw values, oldest first; no partial-window
/// startup, centered/noncausal future samples, or recursive substitution of
/// filtered outputs into history. preview() reuses private scratch but does not
/// change raw history/index. step() evaluates then consumes one valid raw sample
/// even when it is replaced or a diagnostic display overflows. Reset replaces
/// raw history and resets index, preserving fixed options and window length.
///
/// This is a causal robust local outlier heuristic, not a physical sensor fault
/// classifier, uncertainty/confidence interval, stochastic calibration, causal
/// model identification or actuator/safety filter. An abrupt legitimate change
/// may be flagged, and a long run or majority of corrupted samples can shift the
/// median itself. Values retained or replaced by this local rule do not prove
/// sensor correctness, signal fidelity, actual physical limits, stability or
/// safety. The caller must validate observation ordering, window size, thresholds,
/// process dynamics and the consequences of suppressing genuine changes separately.
///
/// Requires ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected
/// gradual underflow and strict compiler arithmetic for construction, preview/step
/// and reset. No caller mode is forced. Probe standard flags are restored on
/// successful flag handling; normal diagnostic computation may raise flags.
/// Failure before commit leaves raw history/index unchanged. Memory O(N) for
/// preallocated raw ring and sort workspace, O(N log N) sort comparisons plus
/// at most N/2 outward deviation comparisons; no per-sample growing storage.
/// Copies have independent history/workspace. Moved-from objects are not usable
/// except destruction/assignment. No internal synchronization (including preview).
class SampledHampelFilter {
  public:
    /// @brief Initialize with N-1 explicit prior raw values, oldest first.
    /// @param history Exactly window_samples-1 finite prior samples.
    /// @param options Fixed odd window, raw MAD multiplier, floor and entry cap.
    /// @throws std::invalid_argument On invalid parameters or history.
    /// @throws std::length_error On cap or representable storage-size violation.
    /// @throws std::bad_alloc If bounded history/workspace cannot be allocated.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    explicit SampledHampelFilter(const std::vector<double>& history,const HampelFilterOptions& options={});
    /// @brief Initialize all N-1 prior raw samples to one finite scalar.
    /// @param initial_sample Explicit assumed constant prior raw sample value.
    /// @param options Fixed odd window, raw MAD multiplier, floor and entry cap.
    /// @return Hampel filter using constant raw prehistory.
    /// @throws std::invalid_argument On invalid parameters or sample.
    /// @throws std::length_error On cap or representable storage-size violation.
    /// @throws std::bad_alloc If bounded history/workspace cannot be allocated.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    static SampledHampelFilter constant_prehistory(double initial_sample,const HampelFilterOptions& options={});
    /// @brief Evaluate a finite current raw sample without changing raw history/index.
    /// @param sample Finite current raw sample in threshold units.
    /// @return Median, rounded diagnostics and exact replacement decision at current index.
    /// @throws std::invalid_argument On nonfinite sample.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved numerical consistency.
    HampelFilterStep preview(double sample) const;
    /// @brief Evaluate and consume one finite current RAW sample, even if replaced.
    /// @param sample Finite next raw sample.
    /// @return Evaluated result at pre-update sample index.
    /// @throws std::invalid_argument On nonfinite sample.
    /// @throws std::overflow_error If sample count cannot be incremented.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved numerical consistency.
    HampelFilterStep step(double sample);
    /// @brief Replace prior raw history in the same fixed window and reset sample index.
    /// @param history Exact-length N-1 finite raw history, oldest first.
    /// @throws std::invalid_argument On invalid size or values.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset(const std::vector<double>& history);
    /// @brief Restore constant raw prior history and reset sample index.
    /// @param initial_sample Finite explicitly assumed prior raw sample value.
    /// @throws std::invalid_argument On nonfinite value.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset_constant(double initial_sample);
    /// @return Complete fixed window length, including the current raw sample.
    std::size_t window_samples() const noexcept {return options_.window_samples;}
    /// @return Completed sample transitions since initialization/reset.
    std::size_t sample_index() const noexcept {return sample_index_;}
    /// @return Fixed filter options as supplied.
    HampelFilterOptions options() const noexcept {return options_;}
  private:
    struct ConstantHistoryTag{};
    SampledHampelFilter(double initial,const HampelFilterOptions& options,ConstantHistoryTag);
    void require_ready() const;
    HampelFilterStep evaluate(double sample) const;
    HampelFilterOptions options_;
    std::vector<double> history_;
    mutable std::vector<double> scratch_;
    std::size_t cursor_{0},sample_index_{0};
};

} // namespace control_library

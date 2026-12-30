/// @file
/// @brief Finite-window multichannel persistent-excitation diagnostics.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Lag embedding, window coverage and numerical excitation settings.
struct PersistentExcitationOptions {
    /// Number of successive input samples stacked in each regressor, at least one.
    Eigen::Index lag_order{1};
    /// Number of usable regressors per complete window; zero selects the full record.
    Eigen::Index window_samples{};
    /// Advance between evaluated window starts, in samples (one checks every complete window).
    Eigen::Index window_stride{1};
    /// Optional positive physical input scale per channel; empty selects unit scales.
    Vector channel_scales;
    /// Relative singular-value cutoff in [0,1); dense SVD also has a roundoff floor.
    double relative_rank_tolerance{1e-10};
    /// Required minimum singular value of the window regressor divided by sqrt(window_samples).
    /// A zero threshold still requires full numerical column rank.
    double minimum_rms_singular_value{};
    /// Reuse orthogonal block QR factors across sufficiently tall overlapping windows.
    /// Direct SVD is used for unresolved/threshold-sensitive windows.
    bool reuse_block_qr{true};
    /// Maximum scalar entries in a direct window matrix and, separately, in a reusable QR cache.
    /// An oversized window is an input budget error; an oversized cache just disables reuse.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief Numerical excitation summary for one complete evaluated window.
struct PersistentExcitationWindow {
    /// Zero-based sample index of the first usable lag regressor in the original record.
    Eigen::Index first_sample{};
    /// Number of numerically resolved regressor directions.
    Eigen::Index rank{};
    /// Effective relative rank cutoff (requested value or dense roundoff floor, whichever is larger).
    double effective_relative_rank_tolerance{};
    /// Largest RMS singular value in the input-scaled coordinates (infinity on absolute overflow).
    double largest_rms_singular_value{};
    /// Smallest RMS singular value including structural zeros (zero on absolute underflow).
    double smallest_rms_singular_value{};
    /// Logarithm of largest RMS singular value, -infinity for numerical zero.
    double log_largest_rms_singular_value{-std::numeric_limits<double>::infinity()};
    /// Logarithm of smallest RMS singular value, -infinity for numerical zero.
    double log_smallest_rms_singular_value{-std::numeric_limits<double>::infinity()};
    /// Ratio of smallest to largest RMS singular value (zero for a zero matrix).
    double relative_smallest{};
    /// Full numerical rank and requested minimum RMS singular value both hold.
    bool meets_target{};
};

/// @brief Finite-record excitation diagnosis, location and weakest lag direction.
struct PersistentExcitationResult {
    /// Number of channels times lag_order (column dimension of the regressor matrix).
    Eigen::Index regressor_dimension{};
    /// Complete windows evaluated in chronological order; may be a partial list on numerical failure.
    std::vector<PersistentExcitationWindow> windows;
    /// Index into windows of the smallest RMS singular value; earliest tie. -1 if unavailable.
    Eigen::Index weakest_window{-1};
    /// Unit weakest right-singular direction in the scaled lag coordinates, empty on failure.
    Vector weakest_direction;
    /// Descending RMS singular values (including structural zeros) for the weakest window.
    Vector weakest_window_spectrum;
    /// Natural logs of the weakest window spectrum, retaining the scale when physical values overflow/underflow.
    Vector weakest_window_log_spectrum;
    /// True only after a complete diagnosis in which every evaluated window meets the target.
    bool all_windows_meet_target{};
    /// Number of windows evaluated by direct SVD (including range/rank/threshold fallbacks).
    Eigen::Index direct_svd_windows{};
    /// Number of windows evaluated through reused orthogonal block factors.
    Eigen::Index compressed_svd_windows{};
    /// Number of attempted compressed windows recomputed directly.
    Eigen::Index fallback_windows{};
    /// Number of windows with exactly disjoint lag-column support, including zero data.
    Eigen::Index disjoint_windows{};
    /// Number of valid cached tall-block QR factors.
    Eigen::Index cached_blocks{};
    /// Outcome of the calculation; success does not mean the input meets the excitation target.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation if the diagnosis is incomplete or numerically unresolved.
    std::string message;
    /// @brief Check whether the analysis completed over all requested windows.
    /// @return True on successful calculation, even if some windows fail the excitation test.
    bool complete() const noexcept { return status==NumericalStatus::success; }
};

/// @brief Diagnose finite-window persistent excitation of a sampled multichannel input.
/// @details Stack each input channel's scaled sample at lag zero, then lag one,
/// and so on. On exactly disjoint column support, near-boundary rank and RMS target
/// decisions compare original squared energies and channel scales if exact reversible
/// binary normalization is possible. The displayed RMS and ratio remain rounded.
/// In each complete window the squared singular spectrum of the
/// regressor matrix divided by sqrt(window_samples) is the average outer-product
/// spectrum. This checks only the chosen finite record, lags, window starts, units
/// and numerical thresholds, not infinite-time PE, parameter identifiability,
/// output-noise statistics or closed-loop consistency. No dense Gram matrix is formed.
/// @param inputs Finite nonempty matrix with channels in rows and successive equally spaced samples in columns.
/// @param options Lag embedding, complete window length/stride, scale, rank and workspace settings.
/// @return Window summaries, weakest-window spectrum/direction and diagnostic work counts.
/// @throws std::invalid_argument On invalid dimensions or options.
/// @throws std::length_error If the lag dimension or window workspace exceeds the configured budget.
PersistentExcitationResult analyze_persistent_excitation(
    const Matrix& inputs,const PersistentExcitationOptions& options={});

} // namespace control_library

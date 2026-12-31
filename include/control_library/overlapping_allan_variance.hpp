#pragma once
/// @file
/// @brief Exact finite-record overlapping Allan variance and deviation.
/// @ingroup cl_identification

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace control_library {

/// @brief Explicit resource limits for one averaging factor.
struct OverlappingAllanOptions {
    std::size_t maximum_observations{
        std::numeric_limits<std::size_t>::max()<1048576ULL?
        std::numeric_limits<std::size_t>::max():static_cast<std::size_t>(1048576ULL)
    }; ///< Observation scan limit; the exact arithmetic also has an independent 2^20 capacity.
    std::uint64_t maximum_square_word_products{32000000ULL}; ///< Counted 32-bit multiplication cap for the accumulated window squares; zero permits only zero-window squares.
};

/// @brief Complete or resource-refused finite-record result.
enum class OverlappingAllanStatus {
    computed, ///< All window squares were summed exactly; both rounded displays available, possibly positive infinity.
    observation_limit, ///< Caller observation cap exceeded before scanning values.
    arithmetic_capacity, ///< The record exceeds the fixed integer capacity (2^20 observations).
    square_work_limit ///< Next window square would exceed the explicit product budget; no partial estimate returned.
};

/// @brief One exact finite-record estimate displayed in binary64.
struct OverlappingAllanResult {
    OverlappingAllanStatus status{OverlappingAllanStatus::observation_limit}; ///< Outcome.
    std::size_t observations{}; ///< Number of input values.
    std::size_t averaging_factor{}; ///< Requested adjacent block length.
    std::size_t window_pairs{}; ///< Number of possible overlapping adjacent block pairs.
    std::size_t completed_window_pairs{}; ///< Number of exactly accumulated squares, even on work refusal.
    std::uint64_t square_word_products{}; ///< Executed 32-bit product terms in window-square accumulation (not all integer work).
    double variance{std::numeric_limits<double>::quiet_NaN()}; ///< Nearest-even exact finite-record Allan variance (NaN on refusal).
    double deviation{std::numeric_limits<double>::quiet_NaN()}; ///< Independently nearest-even square root of the exact variance (NaN on refusal).
    bool variance_exact{}; ///< Exact finite mathematical variance equals its binary64 display.
    bool deviation_exact{}; ///< Exact finite mathematical deviation equals its binary64 display.
    bool variance_exceeds_finite_range{}; ///< Exact variance is strictly larger than the largest finite binary64 value, even if display rounds to maximum finite.
    bool deviation_exceeds_finite_range{}; ///< Exact deviation is strictly larger than the largest finite binary64 value, even if display rounds to maximum finite.
    bool exact_zero{}; ///< All exact adjacent block differences are zero.
    std::size_t variance_lattice_midpoints{}; ///< Number of variance bracket midpoint tests, at most 63.
    std::size_t deviation_lattice_midpoints{}; ///< Number of deviation bracket midpoint tests, at most 63.
    std::size_t variance_exact_comparisons{}; ///< Number of exact variance threshold comparisons, at most 66.
    std::size_t deviation_exact_comparisons{}; ///< Number of exact deviation threshold comparisons, at most 66.

    /// @return Whether both displays describe the complete finite-record statistic.
    bool computed() const noexcept {return status==OverlappingAllanStatus::computed;}
};

/// @brief Evaluate the overlapping Allan variance and its deviation at one averaging factor.
/// @details For N equally spaced finite scalar observations, m>=1 and 2m<=N,
/// W=N-2m+1. For each k=0,...,W-1 the exact difference S_k of adjacent
/// length-m block sums is formed. The mathematical variance is
/// sum_k S_k^2 / (2*m*m*W), and the deviation is its square root.
/// All sums and products use the original represented values as exact integer
/// multiples of the smallest positive binary64 number. Sliding differences
/// are updated exactly; neither block means nor variance are rounded before
/// the independent final nearest-even displays. Strict range excess is recorded
/// separately from rounded overflow. Positive results may round to +0; exact
/// zero is separately identified. No arithmetic dependence on ambient rounding
/// mode or FTZ/DAZ is intended under supported strict IEC 559 binary64 storage.
/// Work is bounded by the observation capacity and explicit window-square
/// product cap; the fixed local integer workspace is independent of N and m.
/// The cap is not a wall-clock, total-instruction or hard-real-time guarantee.
/// The statistic summarizes supplied uniformly spaced values, not missing
/// data, phase timestamps, confidence/EDF, drift removal, noise classification,
/// stochastic calibration, causal or physical decision-making.
/// @param observations Ordered, equally spaced finite sample values when admitted.
/// @param averaging_factor Positive block length m with 2m<=N.
/// @param options Explicit observation and counted square-product limits.
/// @return Complete finite-record statistic or explicit refusal (no partial estimate).
/// @throws std::invalid_argument For invalid shape/factor or admitted nonfinite samples.
/// @throws std::runtime_error For detected unsupported binary64 layout/build or internal integer capacity failure.
OverlappingAllanResult overlapping_allan_variance(
    const std::vector<double>& observations,std::size_t averaging_factor,
    const OverlappingAllanOptions& options={});

} // namespace control_library

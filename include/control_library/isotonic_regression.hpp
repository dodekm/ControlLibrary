/// @file
/// @brief Weighted monotone least-squares fitting by adjacent-block pooling.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <vector>

namespace control_library {

/// @brief A common range and numerical certificate tolerances for isotonic fitting.
/// @ingroup cl_identification
struct IsotonicRegressionOptions {
    /// True for a nondecreasing fit; false for nonincreasing.
    bool increasing{true};
    /// Common lower bound for all fitted values (may be negative infinity).
    double lower_bound{-std::numeric_limits<double>::infinity()};
    /// Common upper bound for all fitted values (may be positive infinity).
    double upper_bound{std::numeric_limits<double>::infinity()};
    /// Nonnegative absolute directional-KKT tolerance in observation units.
    double absolute_tolerance{0.};
    /// Relative directional-KKT tolerance in [0,1), multiplying the
    /// largest observation/fitted magnitude in the tested prefix or suffix.
    double relative_tolerance{64.*std::numeric_limits<double>::epsilon()};
    /// Use exact mergeable weighted sums throughout the pooling process,
    /// instead of guarded scaled moments with an exact final certificate.
    bool force_exact_block_sums{false};
};

/// @brief A maximal contiguous range of equal represented fitted values.
/// @ingroup cl_identification
struct IsotonicBlock {
    /// Inclusive index in the supplied observation order.
    Eigen::Index begin{0};
    /// Exclusive index in the supplied observation order.
    Eigen::Index end{0};
    /// Fitted value throughout this block.
    double level{0.};
};

/// @brief Fitted values, block partition and original-data feasibility diagnostics.
/// @ingroup cl_identification
struct IsotonicRegressionResult {
    /// Last finite feasible fitted vector, if available.
    Vector fitted;
    /// Maximal contiguous runs of equal represented fitted levels.
    std::vector<IsotonicBlock> blocks;
    /// Weighted residual Euclidean norm; may be infinite if the true norm is
    /// outside double range. The fit itself does not depend on this diagnostic.
    double weighted_residual_norm{std::numeric_limits<double>::infinity()};
    /// Largest positive directional-KKT violation divided by the sum of
    /// weights over the tested direction, in observation units. Rounded
    /// diagnostic; the physical inequality determines success.
    double maximum_directional_violation{std::numeric_limits<double>::infinity()};
    /// Adjacent pools merged by the ordinary scaled route.
    std::size_t scaled_merges{0};
    /// Adjacent pools merged by the exact weighted-sum route.
    std::size_t exact_merges{0};
    /// Whether exact block pooling was used, by request or after a guard.
    bool used_exact_blocks{false};
    /// Whether the ordinary route was retried using exact block sums.
    bool used_exact_fallback{false};
    /// Success only when the represented monotone/range fit passes the
    /// original-data directional KKT conditions to requested tolerances.
    NumericalStatus status{NumericalStatus::numerical_failure};

    /// @return True only for a feasible fit with a passing KKT certificate.
    bool complete() const noexcept { return status==NumericalStatus::success; }
};

/// @brief Fit an ordered sequence by minimizing sum_i w_i (x_i-y_i)^2/2
/// subject to monotonicity and a common optional lower/upper range.
/// @details All weights must be strictly positive; they are objective
/// weights, not standard deviations. Pool-adjacent-violators maintains
/// contiguous constant blocks and merges decreasing adjacent levels
/// for the increasing case (negation handles decreasing fits). Order and
/// range are enforced exactly in represented coordinates, not by an
/// epsilon. Extreme/cancellation-sensitive block sums use mergeable exact
/// binary accumulation. The result is checked in original data units.
/// The method does not sort predictors or infer causality or statistical
/// uncertainty.
/// @param observations Finite nonempty observations in the desired order.
/// @param weights Positive finite objective weights; empty selects unit weights.
/// @param options Direction, common range, tolerance and block-sum strategy.
/// @return Fitted values, block ranges and certificate information.
/// @throws std::invalid_argument For invalid observations, weights or options.
/// @ingroup cl_identification
IsotonicRegressionResult solve_isotonic_regression(
    const Vector& observations,const Vector& weights = {},
    const IsotonicRegressionOptions& options = {});

} // namespace control_library

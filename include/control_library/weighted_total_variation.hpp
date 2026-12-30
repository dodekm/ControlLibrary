/// @file
/// @brief Offline weighted one-dimensional total variation denoising.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>

namespace control_library {

/// Original-coordinate backward-error tolerances and dynamic workspace cap.
struct WeightedTotalVariationOptions {
    /// Nonnegative allowed absolute change in each observation.
    double absolute_observation_tolerance{0.};
    /// Nonnegative relative change, multiplied by max(|x_i|,|y_i|), < 1.
    double relative_observation_tolerance{16.*std::numeric_limits<double>::epsilon()};
    /// Cap on named dynamic vector payload bytes, not allocator overhead or RSS.
    std::size_t maximum_workspace_bytes{64U*1024U*1024U};
};

/// Fitted values and original-coordinate optimality diagnostics.
struct WeightedTotalVariationResult {
    /// Finite candidate, empty if no fit was formed. Do not ignore status.
    Vector fitted;
    /// Exactly feasible represented dual (one per adjacent edge), if available.
    Vector edge_dual;
    /// Rounded estimate max_i |w_i*(x_i-y_i)+u_(i-1)-u_i|/w_i.
    double maximum_observation_perturbation_estimate{std::numeric_limits<double>::infinity()};
    /// Actual number of scaled root computations.
    std::size_t root_evaluations{0};
    /// Actual number of discarded derivative pieces.
    std::size_t discarded_segments{0};
    /// Whether a second, exact-moment block-level correction was attempted.
    bool refined_blocks{false};
    /// True if the named workspace cap was insufficient before allocation.
    bool workspace_limit_reached{false};
    /// True if the binary64 arithmetic/environment precheck rejected the call.
    bool unsupported_floating_environment{false};
    /// Success only when all checked original-data inequalities pass.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// @return True only after passing the supported-environment and original-data checks.
    bool complete() const noexcept { return status==NumericalStatus::success; }
};

/// @brief Minimize 1/2 sum_i w_i(x_i-y_i)^2 + sum_i a_i |x_(i+1)-x_i|.
/// @details All observation weights are positive objective weights, not standard
/// deviations. Edge costs are finite/nonnegative; zero decouples adjacent runs.
/// This is an offline fit, not a causal estimate. The returned dual is feasible
/// and complementary to represented differences. Exact binary accumulation
/// checks the stationarity inequality in original observation units:
/// |w_i(x_i-y_i)+u_(i-1)-u_i| <= w_i(atol+rtol*max(|x_i|,|y_i|)).
/// Thus success certifies an exact minimizer for some observations within these
/// backward-error bounds (real-number interpretation of represented inputs).
/// It does not assert exact stationarity at nonzero tolerance or a correctly
/// rounded solution. The reported perturbation is only a rounded diagnostic.
/// This implementation requires IEC 559 binary64 in round-to-nearest mode,
/// gradual underflow and no unsafe floating-point compiler transformations.
/// Unsupported detected environments return numerical_failure before input
/// validation, setting unsupported_floating_environment. The precheck restores
/// standard exception flags; it does not change rounding mode or force hardware
/// modes. Nonstandard unmasked traps are outside this guarantee.
/// @param observations Finite nonempty ordered observations.
/// @param edge_costs Finite nonnegative edge weights of length n-1.
/// @param observation_weights Positive finite weights; empty selects unit weights.
/// @param options Backward-error tolerances and named dynamic workspace cap.
/// @return A fitted candidate, feasible dual when available, numerical status and diagnostics.
/// @throws std::invalid_argument For invalid dimensions, values, or tolerances in the supported environment.
/// @ingroup cl_identification
WeightedTotalVariationResult solve_weighted_total_variation(
    const Vector& observations,const Vector& edge_costs,
    const Vector& observation_weights = {},
    const WeightedTotalVariationOptions& options = {});

} // namespace control_library

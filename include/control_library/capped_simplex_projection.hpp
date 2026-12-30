/// @file
/// @brief Diagonally weighted projection onto a nonnegative box with fixed mass.
/// @ingroup cl_optimization
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Physical budget and projected-stationarity tolerances.
/// @ingroup cl_optimization
struct CappedSimplexProjectionOptions {
    /// Absolute permitted sum residual, in mass units.
    double mass_absolute_tolerance{0.};
    /// Relative permitted sum residual, in [0,1), multiplying the requested mass.
    double mass_relative_tolerance{64.*std::numeric_limits<double>::epsilon()};
    /// Absolute stationarity tolerance in variable units (dual error divided
    /// by the corresponding positive objective weight).
    double stationarity_absolute_tolerance{0.};
    /// Relative stationarity tolerance in [0,1), multiplying the requested mass, not
    /// an unrelated large input/dual offset.
    double stationarity_relative_tolerance{64.*std::numeric_limits<double>::epsilon()};
    /// Maximum additional represented mass corrections per proposed interval.
    std::size_t maximum_mass_corrections{4};
    /// Skip the linear breakpoint sweep after sorting and use direct
    /// mass evaluations at sorted breakpoints with binary search instead.
    bool force_direct_search{false};
};

/// @brief Candidate, exact feasibility/certificate flags and solver diagnostics.
/// @ingroup cl_optimization
struct CappedSimplexProjectionResult {
    /// Last finite box-feasible candidate; empty when infeasibility is proven
    /// or no numerical candidate could be formed. Inspect mass_met and status.
    Vector projection;
    /// Signed physical sum residual sum(projection)-mass, rounded to double.
    double mass_residual{std::numeric_limits<double>::infinity()};
    /// Weighted distance ||projection-v||_q, possibly infinite if truly
    /// outside double range, unrelated to the success certificate.
    double weighted_distance{std::numeric_limits<double>::infinity()};
    /// Approximate signed exponent-scaled representative of the admissible
    /// numerical equality multiplier interval, when stationarity_met.
    double multiplier_fraction{0.};
    /// Binary exponent of multiplier_fraction.
    int multiplier_exponent{0};
    /// Rounded multiplier representative, possibly infinite.
    double multiplier{std::numeric_limits<double>::quiet_NaN()};
    /// Original mass within requested exact represented tolerance.
    bool mass_met{false};
    /// Whether a conservative ordinary-arithmetic common-multiplier screen
    /// proved the last candidate before invoking exact interval endpoints.
    bool used_fast_stationarity{false};
    /// Exact common-multiplier interval checks attempted.
    std::size_t exact_stationarity_checks{0};
    /// Existence of a common dual multiplier satisfying original-coordinate
    /// box stationarity tolerances, proved by a conservative ordinary
    /// screen or exact endpoint comparisons.
    bool stationarity_met{false};
    /// Number of finite non-fixed-variable dual breakpoints.
    std::size_t breakpoints{0};
    /// Number of distinct exact breakpoint groups.
    std::size_t breakpoint_groups{0};
    /// Sweep intervals examined after sorting.
    std::size_t sweep_intervals{0};
    /// Direct breakpoint mass-order evaluations, excluding candidate builds.
    std::size_t direct_evaluations{0};
    /// Uncertain direct mass-order screens requiring an exact anchor evaluation.
    std::size_t direct_exact_evaluations{0};
    /// Number of interval candidates constructed.
    std::size_t attempted_intervals{0};
    /// Number of additional attempted mass corrections.
    std::size_t mass_corrections{0};
    /// Whether direct breakpoint search was used.
    bool used_direct_search{false};
    /// Whether direct search retried an unusable or uncertified sweep.
    bool used_direct_fallback{false};
    /// Success iff finite box-feasible projection passes both physical tests.
    NumericalStatus status{NumericalStatus::numerical_failure};

    /// @return True only for a projection with passing mass and KKT tests.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Minimize sum_i q_i (x_i-v_i)^2/2 with sum_i x_i = mass and
///        0 <= lower_i <= x_i <= upper_i.
/// @details All q_i are strictly positive. Sorted scalar dual breakpoints
/// and a slope sweep (with direct bracketed fallback) locate the active
/// interval without forming a dense Hessian or generic QP. Anchor products
/// and budget/KKT tests preserve represented physical differences even
/// when common offsets or intermediate weighted products overflow.
/// @param v Finite nonempty vector to project.
/// @param mass Finite nonnegative target sum.
/// @param weights Positive finite objective metric; empty selects unit weights.
/// @param lower Finite nonnegative lower bounds; empty selects zero.
/// @param upper Finite upper bounds or positive infinity; empty selects infinity.
/// @param options Physical tolerances and numerical strategy.
/// @return Candidate and certificate information. Proven infeasibility has
/// no candidate. Numerical inability is not proof of infeasibility.
/// @throws std::invalid_argument For invalid inputs/options.
/// @ingroup cl_optimization
CappedSimplexProjectionResult project_weighted_capped_simplex(
    const Vector& v,double mass,const Vector& weights={},const Vector& lower={},
    const Vector& upper={},const CappedSimplexProjectionOptions& options={});

} // namespace control_library

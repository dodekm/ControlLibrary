/// @file
/// @brief Weighted linear quantile regression and least absolute deviations path.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Nonnegative diagnostic with retained binary exponent.
struct QuantileRegressionQuantity {
    /// Rounded binary64 value, possibly zero or infinity outside the display range.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Normalized binary fraction, NaN if unavailable.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent; fraction * 2^exponent represents the computed magnitude.
    int exponent{};
};

/// @brief Quantile-path numerical and actual-work settings.
struct QuantileRegressionOptions {
    /// Nonnegative observation weights; empty selects all ones.
    Vector weights;
    /// Relative singular cutoff in binary column-equilibrated design; -1 selects eps*max(n,p).
    double relative_rank_tolerance{-1.};
    /// Absolute tolerance for normalized dual score and variable Fenchel gap.
    double absolute_tolerance{1e-8};
    /// Relative tolerance for normalized dual score and variable Fenchel gap.
    double relative_tolerance{1e-7};
    /// Initial ADMM penalty in normalized observation/weight units.
    double rho{1.};
    /// Over-relaxation parameter in [1,2).
    double relaxation{1.6};
    /// Adapt the splitting penalty from normalized residual balance in a finite window.
    bool adaptive_rho{true};
    /// Initial ADMM iterations during which penalty adaptation is permitted.
    /// Then the initial penalty is restored and held fixed.
    std::size_t rho_adaptation_iterations{500};
    /// Use the previous completed point's fitted-space state and clipped dual as warm start.
    bool warm_start{true};
    /// Maximum active-vertex polish attempts per dense quantile; zero disables polishing.
    std::size_t maximum_polish_attempts{32};
    /// Initial spacing between polish attempts (doubles after every fourth attempt); zero disables polishing.
    std::size_t polish_interval{25};
    /// Maximum splitting iterations per quantile.
    std::size_t maximum_iterations{20000};
    /// Maximum total splitting iterations across the path.
    std::size_t maximum_total_iterations{1000000};
    /// Maximum actual attempted quantiles (including failed/zero-iteration points).
    std::size_t maximum_points{1000};
    /// Maximum caller grid length (guards retained point metadata).
    std::size_t maximum_grid_points{10000};
    /// Maximum entries in each required dense matrix.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
    /// Aggregate retained coefficient and variable-dual entries across points.
    std::size_t maximum_retained_entries{8U*1024U*1024U};
};

/// @brief One weighted quantile fit and numerical KKT diagnostics.
struct QuantileRegressionPoint {
    /// Requested quantile level in (0,1).
    double quantile{};
    /// Actual physical coefficient estimate when representable (may be incomplete).
    Vector coefficients;
    /// Variable-row dual candidate in binary weight units, indexed by result.variable_rows.
    Vector normalized_dual;
    /// Original weighted check loss, including constant positive-weight rows.
    QuantileRegressionQuantity loss;
    /// Original loss of variable positive-weight rows only.
    QuantileRegressionQuantity variable_loss;
    /// Nonnegative variable-row Fenchel complementarity gap (not by itself a duality gap).
    QuantileRegressionQuantity fenchel_gap;
    /// Maximum retained-space absolute dual score in normalized units.
    double retained_score{std::numeric_limits<double>::infinity()};
    /// Maximum original binary-equilibrated design absolute dual score.
    double original_score{std::numeric_limits<double>::infinity()};
    /// Maximum variable dual box violation; zero for a resolved inward-box candidate.
    double dual_box_violation{std::numeric_limits<double>::infinity()};
    /// Actual ADMM splitting iterations.
    std::size_t iterations{};
    /// Actual adaptive penalty changes.
    std::size_t rho_updates{};
    /// Actual bounded active-vertex polish attempts.
    std::size_t polish_attempts{};
    /// True if an active-vertex proposal passed the same original certificate.
    bool polished{};
    /// Whether a previous completed splitting state supplied the initialization.
    bool warm_started{};
    /// Point outcome; unattempted points have max_iterations status.
    NumericalStatus status{NumericalStatus::max_iterations};
    /// Explanation of an incomplete result.
    std::string message;
    /// @return True when the actual represented estimates pass numerical checks.
    bool complete()const noexcept{return status==NumericalStatus::success;}
};

/// @brief Weighted quantile fits and reusable numerical factorization diagnostics.
struct QuantileRegressionResult {
    /// Points in the original requested order.
    std::vector<QuantileRegressionPoint> points;
    /// Original row indices entering the variable positive-weight objective.
    std::vector<Eigen::Index> variable_rows;
    /// Count of positive-weight exactly zero-design rows.
    std::size_t constant_rows{};
    /// Count of ignored zero-weight rows.
    std::size_t zero_weight_rows{};
    /// Binary exponent for converting normalized variable duals to physical weight units.
    int weight_binary_exponent{};
    /// Numerical rank of the variable-row design.
    Eigen::Index numerical_rank{};
    /// Actual relative numerical rank cutoff.
    double relative_rank_tolerance{};
    /// Normalized singular values of the binary-column-equilibrated design, when factored.
    Vector normalized_singular_values;
    /// Actual thin SVD attempts (at most one; scalar path uses sorting instead).
    std::size_t decompositions{};
    /// Actual scalar breakpoint orderings (at most one).
    std::size_t scalar_sorts{};
    /// Actual attempted grid points.
    std::size_t points_attempted{};
    /// Actual splitting iterations across all points.
    std::size_t total_iterations{};
    /// Total actual active-vertex polish attempts.
    std::size_t total_polish_attempts{};
    /// Completed point count.
    std::size_t completed_points{};
    /// Overall status; success requires every point complete.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of incomplete setup/path.
    std::string message;
    /// @return True when all requested estimates are numerically complete.
    bool complete()const noexcept{return status==NumericalStatus::success;}
};

/// @brief Fit an ordered weighted linear quantile (or LAD) regression path.
/// @details Minimizes sum_i w_i rho_tau(b_i-A_i x), where rho_tau(r)=tau*r
/// for r>=0 and (tau-1)*r otherwise. The dense numerical method reuses a
/// fitted-subspace projection and applies asymmetric residual shrinkage.
/// A scalar design uses exact ordered breakpoint/slope comparisons; a
/// tied optimum interval selects its lower endpoint. Rank-deficient dense
/// fits use a retained binary column-equilibrated singular subspace.
/// Certificates check actual represented residuals, dual box, stationarity
/// and Fenchel complementarity, not a rigorous global LP gap at an
/// approximately feasible dual. Quantile regression is not itself a
/// guarantee of calibrated conditional quantiles or uniqueness.
/// @param design Finite n-by-p original regressor matrix.
/// @param observations Finite n-vector of original observations.
/// @param quantiles Nonempty ordered grid with all finite values in (0,1).
/// @param options Weights, numerical tolerances and actual work settings.
/// @return Physical candidates, scaled losses, dual/KKT diagnostics and statuses.
/// @throws std::invalid_argument For invalid dimensions, weights, quantiles or settings.
/// @throws std::length_error If a required workspace/grid exceeds its cap.
/// @ingroup cl_identification
QuantileRegressionResult linear_quantile_regression(const Matrix& design,const Vector& observations,
    const std::vector<double>& quantiles,const QuantileRegressionOptions& options={});

} // namespace control_library

/// @file
/// @brief Chronological one-step recursive residuals and finite-horizon stability diagnostics.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace control_library {

/// @brief Rounded and exponent-separated value of a recursive residual statistic.
/// @ingroup cl_identification
struct RecursiveResidualValue {
    /// Rounded binary64 value; can be zero/infinite beyond physical range.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Signed normalized binary fraction, NaN if not evaluated.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent: fraction * 2^exponent represents the computed value.
    int exponent{0};
};

/// @brief Rank, actual row budget and optional fixed-horizon statistical calibration.
/// @ingroup cl_identification
struct RecursiveResidualOptions {
    /// Relative numerical rank cutoff on the initial column-equilibrated design;
    /// numerical decomposition also uses a dimension-dependent roundoff floor.
    /// A represented singular value must strictly exceed the product of the
    /// effective cutoff and largest represented singular value; a rounded
    /// product alias is resolved from the exact represented factors.
    double relative_rank_tolerance{1e-12};
    /// Known positive observation noise standard deviation. Without it, cumulative
    /// residual statistics are descriptive in the supplied observation units.
    std::optional<double> known_noise_standard_deviation;
    /// Combined finite-horizon familywise bound, when known noise is supplied.
    /// Valid only under the fixed-design, correct model and iid Gaussian null.
    double familywise_alpha{.05};
    /// Maximum bounded corrective training-only response-centering refinements
    /// (0 to 64; the initial centering replay is always performed).
    std::size_t maximum_centering_refinements{48};
    /// Maximum number of actual post-training rows attempted. Zero permits
    /// training only; a reached cap preserves the completed prefix.
    std::size_t maximum_recursive_rows{1000000};
    /// Entry cap for initial training factorization and p-by-p working factor.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief One chronological post-training residual and its prefix diagnostics.
/// @ingroup cl_identification
struct RecursiveResidualSample {
    /// Zero-based row index in the original ordered data.
    Eigen::Index row{0};
    /// One-step recursive residual, in original observation units.
    RecursiveResidualValue residual;
    /// Recursive residual divided by known sigma, unavailable if sigma was not supplied.
    RecursiveResidualValue standardized_residual;
    /// Prefix sum of standardized residuals if sigma is known, otherwise raw residuals.
    RecursiveResidualValue cumulative_sum;
    /// Prefix sum of squared standardized residuals, otherwise raw residual squares.
    RecursiveResidualValue cumulative_energy;
    /// Conservative simultaneous absolute CUSUM boundary, unavailable without known sigma.
    double absolute_sum_boundary{std::numeric_limits<double>::quiet_NaN()};
    /// Conservative simultaneous upper CUSUMSQ boundary, unavailable without known sigma.
    double upper_energy_boundary{std::numeric_limits<double>::quiet_NaN()};
    /// Absolute prefix sum exceeds its conditional Gaussian-null boundary.
    bool sum_exceeds_boundary{false};
    /// Whether a known-noise energy comparison was numerically resolved.
    /// A near-boundary unresolved comparison is never treated as an affirmative crossing.
    bool energy_boundary_resolved{false};
    /// Prefix squared-residual energy exceeds its conditional Gaussian-null boundary.
    bool energy_exceeds_boundary{false};
};

/// @brief Initial rank and chronological residual prefix with numerical/work status.
/// @ingroup cl_identification
struct RecursiveResidualResult {
    /// Initial numerical column rank, before any post-training row is considered.
    Eigen::Index initial_rank{0};
    /// Whether numerical rank was obtained from the initial factorization.
    bool rank_available{false};
    /// Actual numerical rank cutoff on the initial equilibrated design.
    double effective_relative_rank_tolerance{0.};
    /// Number of successfully processed initial training rows.
    std::size_t training_rows_processed{0};
    /// Actual additional complete or attempted training-only square-root
    /// response-centering replays (not future monitored row attempts).
    std::size_t training_centering_replays{0};
    /// Number of accepted response-centering refinements reducing the initial residual scale.
    std::size_t centering_refinements{0};
    /// Maximum centered initial training observation magnitude after the accepted refinements.
    RecursiveResidualValue centered_training_magnitude;
    /// Number of post-training rows attempted (including a failing row).
    std::size_t recursive_rows_attempted{0};
    /// Number of accepted post-training causal column scale changes.
    std::size_t column_rescalings{0};
    /// Completed samples in original chronological order; unvisited rows are not included.
    std::vector<RecursiveResidualSample> samples;
    /// Number of post-training rows in the prescribed horizon (also the simultaneous test horizon).
    std::size_t horizon{0};
    /// True if conditional known-noise Gaussian-null boundaries were requested;
    /// the routine does not test the underlying assumptions.
    bool known_noise_boundaries{false};
    /// First exceedance row of either conditional boundary, if one was observed.
    std::optional<Eigen::Index> first_boundary_exceedance;
    /// Actual row of a numerical failure, if one was attempted.
    std::optional<Eigen::Index> failed_row;
    /// Computation status: success means the entire requested data horizon was processed.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of an unresolved initial fit, row or exhausted budget.
    std::string message;
    /// @return True when every chronological post-training row was processed.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Compute one-step recursive residuals and optionally finite-horizon CUSUM/CUSUMSQ bounds.
/// @details Initial full-rank least-squares training design is equilibrated using
/// the training rows only. Subsequent rows are appended by square-root Givens
/// rotations, producing the orthogonal residual of a new row after fitting all
/// earlier rows (not the residual of a fit that already used the new observation).
/// No future observation/design values influence a prior sample. Known-noise
/// simultaneous boundaries assume a deterministic fixed design, unchanged
/// correctly specified linear coefficients and iid Gaussian errors with known
/// standard deviation. They are conservative finite-horizon bounds, not a
/// calibrated test for stochastic autoregressive regressors or unknown sigma.
/// @param design Ordered finite design rows (future rows are validated when attempted).
/// @param observations Ordered scalar observations.
/// @param training_rows Number of initial rows, at least p and less than n.
/// @param options Initial rank, actual row budget and optional known-noise calibration.
/// @return Chronological recursive residual prefix, diagnostics and numerical/work outcome.
/// @throws std::invalid_argument On invalid input shape, options or initial training values.
/// @throws std::length_error If the initial factorization exceeds its entry budget.
/// @ingroup cl_identification
RecursiveResidualResult analyze_recursive_residuals(const Matrix& design,const Vector& observations,
    Eigen::Index training_rows,const RecursiveResidualOptions& options={});

} // namespace control_library

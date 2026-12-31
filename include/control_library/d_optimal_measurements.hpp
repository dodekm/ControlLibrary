/// @file
/// @brief Greedy regularized D-optimal selection of independent candidate measurements.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Noise/parameter units, prior root and numerical score-reuse settings.
struct DOptimalMeasurementOptions {
    /// Number of distinct candidate measurements to select, from zero through the number of rows.
    Eigen::Index measurement_count{};
    /// Positive noise standard deviation for each independent measurement; empty means unit noise.
    Vector standard_deviations;
    /// Positive physical parameter change per unit scaled change; empty means unit scales.
    Vector parameter_scales;
    /// Upper-triangular prior information root R0 in the scaled parameter coordinates, with positive diagonal.
    /// Empty selects identity. Actual prior information in scaled coordinates is
    /// (2^prior_root_exponent R0)^T(2^prior_root_exponent R0).
    Matrix prior_information_root;
    /// Common binary exponent of the supplied root, in [-1048576,1048576], allowing reuse of a returned factor.
    int prior_root_exponent{};
    /// Relative tolerance on quadratic marginal scores for deterministic tie selection; choose the smallest index.
    /// Zero compares represented scores exactly.
    double relative_score_tolerance{1e-12};
    /// Allow guarded reuse of projected candidate score vectors under orthogonal information-root updates,
    /// or exact reuse of unaffected independent-axis scores for a diagonal prior and disjoint candidates.
    /// False recomputes every remaining score at each greedy selection (eager reference route).
    bool reuse_projected_scores{true};
    /// Maximum consecutive projected-score steps before a full exact score refresh; positive.
    int maximum_projection_steps{8};
    /// Maximum scalar entries in each dense candidate-score matrix or square information-root workspace.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief Greedy selected measurements, marginal information gains and resulting prior-update factor.
struct DOptimalMeasurementResult {
    /// Accepted distinct zero-based candidate row indices in greedy order; possible prefix on failure.
    std::vector<Eigen::Index> selected_indices;
    /// Log-determinant gain log(1+q) for each accepted candidate (zero can indicate absolute underflow).
    Vector marginal_log_gains;
    /// Natural log of each nonnegative quadratic marginal score q (negative infinity for exact zero).
    /// Preserves the ordering of very small scores even when log(1+q) underflows.
    Vector log_quadratic_scores;
    /// Cumulative log-determinant gain after each accepted measurement.
    Vector cumulative_log_gains;
    /// Sum of accepted marginal gains (computed without subtracting two potentially large log determinants).
    double total_log_gain{};
    double prior_log_determinant{}; ///< Numerical natural log determinant of the prior information matrix.
    /// Numerical natural log determinant of the final accepted information matrix.
    /// A nonnegative prior log plus accepted gains avoids losing sub-ULP information in the rounded root.
    /// For a negative prior log, the posterior root avoids subtracting potentially large rounded log totals.
    double final_log_determinant{};
    /// Upper-triangular final root in common binary units; F=(2^information_root_exponent R)^T(2^information_root_exponent R).
    /// Empty when no common representable root is available (possible for exact disjoint extreme axes).
    Matrix information_root;
    /// Common binary exponent of information_root, when available.
    int information_root_exponent{};
    /// Natural log of each rounded final physical information-root diagonal, even if a common root cannot be returned.
    /// Their doubled sum can differ from final_log_determinant when tiny updates round away in the root.
    Vector log_information_root_diagonal;
    /// True if the returned root/exponent may be passed as a subsequent prior in the same scaled coordinates.
    bool information_root_available{};
    /// Actual candidate-score evaluations by direct solve (or exact independent scalar calculation).
    /// Independent-axis reuse counts only calculations of new or changed scores.
    std::uint64_t direct_score_evaluations{};
    /// Number of complete direct score refreshes on the general dense route.
    Eigen::Index full_score_refreshes{};
    Eigen::Index factor_updates{}; ///< Number of accepted dense root updates.
    Eigen::Index verified_projected_selections{}; ///< Number of verified selections made using guarded projected scoring.
    /// Number of remaining candidate vectors updated with the orthogonal score projection.
    std::uint64_t projected_candidate_updates{};
    /// True when prior and all candidate rows admit independent coordinate information updates.
    bool exact_disjoint_path{};
    /// Result status; success requires the requested number of accepted distinct greedy selections.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Diagnostic for incomplete design or range limitations of the returned factor.
    std::string message;
    /// @brief Check whether the numerical greedy selection completed its budget.
    /// @return True on success, not a certificate of global combinatorial optimality.
    bool complete() const noexcept { return status==NumericalStatus::success; }
};

/// @brief Greedily choose independent scalar measurement candidates to maximize regularized log-determinant information.
/// @details Each candidate's physical sensitivity row is scaled by parameter units and divided by its noise
/// standard deviation. Starting from the given positive-definite prior information root, choose the remaining
/// row with largest marginal log(1+a^T F^{-1}a), and add its information aa^T by an orthogonal root update.
/// The exact set objective is monotone submodular with independent fixed candidates and a positive-definite
/// prior; greedy numerical selection is not an exhaustive/global optimizer. Prior regularization does not
/// establish likelihood identifiability. The design is local at the supplied sensitivities and assumes
/// independent measurement errors and equal per-candidate cost. Correlated candidates or multifidelity costs
/// need a different design problem.
/// @param sensitivities Finite matrix with one scalar candidate sensitivity per row and one physical parameter per column.
/// @param options Measurement count, units, prior information root, numerical and workspace settings.
/// @return Greedy selection, log-determinant gains, factor and work diagnostics.
/// @throws std::invalid_argument On invalid dimensions, scales, prior root or options.
/// @throws std::length_error If a required dense candidate/root workspace exceeds the configured budget.
DOptimalMeasurementResult select_d_optimal_measurements(
    const Matrix& sensitivities,const DOptimalMeasurementOptions& options={});

} // namespace control_library

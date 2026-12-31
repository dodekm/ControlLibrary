/// @file
/// @brief Greedy A-optimal selection of independent candidate measurements.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief A nonnegative trace quantity with its binary scale retained.
/// @ingroup cl_identification
struct AOptimalTraceQuantity {
    /// Rounded binary64 value (0/Inf may reflect physical range).
    double value{};
    /// Zero or a normalized positive significand in [0.5,1).
    double fraction{};
    /// Binary exponent of the represented quantity.
    int exponent{};
    /// Natural log; minus infinity for represented exact zero.
    double log_value{-std::numeric_limits<double>::infinity()};
};

/// @brief Prior, noise, contrast weights and actual-work controls.
/// @ingroup cl_identification
struct AOptimalMeasurementOptions {
    /// Number of distinct candidate rows to include, in [0,n].
    Eigen::Index measurement_count{};
    /// Independent measurement noise standard deviations (empty = ones).
    Vector standard_deviations;
    /// Positive physical parameter change per unit scaled change (empty = ones).
    Vector parameter_scales;
    /// Upper-triangular information root with positive diagonal in the
    /// scaled parameter coordinates. Empty means identity. Prior information
    /// is (2^prior_root_exponent R0)^T(2^prior_root_exponent R0).
    Matrix prior_information_root;
    /// Common exponent of the supplied prior information root.
    int prior_root_exponent{};
    /// Optional finite contrast matrix C in scaled parameter coordinates.
    /// Empty selects identity. Objective is trace(C P C^T), where P is the
    /// regularized posterior covariance in those coordinates.
    Matrix contrasts;
    /// Relative tolerance on represented trace reductions, anchored to
    /// the largest remaining score; choose the smallest original index.
    double relative_score_tolerance{1e-12};
    /// Use batched triangular candidate solves instead of per-candidate solves
    /// on the coupled route. Both calculate the same numerical marginal formula.
    bool batch_scores{true};
    /// Cache unchanged independent-axis scores in the diagonal route.
    bool reuse_disjoint_scores{true};
    /// Maximum accepted Frobenius root/inverse condition estimate on the
    /// coupled path (>=1). Unresolved coupled metrics return incomplete.
    double maximum_root_condition{1e10};
    /// Relative normwise information-root verification tolerance (0,1).
    double root_verification_tolerance{1e-10};
    /// Actual candidate-score evaluation budget.
    std::size_t maximum_score_evaluations{10000000};
    /// Actual nonzero accepted information update budget.
    std::size_t maximum_factor_updates{1000000};
    /// Preflight cap on tracked dense workspace entries, not process RSS.
    std::size_t maximum_workspace_entries{12000000};
};

/// @brief Greedy selected measurements and trace/covariance-factor diagnostics.
/// @ingroup cl_identification
struct AOptimalMeasurementResult {
    /// Accepted distinct candidate rows in order (possibly a prefix).
    std::vector<Eigen::Index> selected_indices;
    /// Nonnegative marginal weighted trace reductions in scaled parameter units.
    std::vector<AOptimalTraceQuantity> marginal_trace_reductions;
    /// Cumulative reduction after each accepted selection, accumulated directly.
    std::vector<AOptimalTraceQuantity> cumulative_trace_reductions;
    AOptimalTraceQuantity prior_trace; ///< Prior weighted covariance trace in scaled parameter coordinates.
    AOptimalTraceQuantity final_trace; ///< Final accepted weighted posterior covariance trace in scaled parameter coordinates.
    /// False if a coupled prior metric could not be established; in
    /// that case default trace quantities are not computed zero traces.
    bool trace_available{};
    /// Sum of accepted marginal reductions, not subtraction of two displayed traces.
    AOptimalTraceQuantity total_trace_reduction;
    /// Available final information root (upper triangular).
    /// Empty if independent-axis roots have no common representable scale.
    Matrix information_root;
    /// Common exponent of the returned information root.
    int information_root_exponent{};
    /// Natural logarithm of each final information-root diagonal.
    Vector log_information_root_diagonal;
    /// A returned root/exponent may be reused with the same parameter units.
    bool information_root_available{};
    /// Indicates an independent diagonal prior and one-axis candidate route.
    bool exact_disjoint_path{};
    /// Actual candidate-score evaluations, including zero scores.
    std::size_t score_evaluations{};
    /// Actual complete coupled score refreshes (batched or scalar).
    std::size_t full_score_refreshes{};
    /// Candidate triangular-pair solve calls (one pair per batch or candidate).
    std::size_t candidate_solve_pairs{};
    /// Actual accepted nonzero information updates.
    std::size_t factor_updates{};
    /// Actual coupled condition/trace factor checks on candidate roots.
    std::size_t root_checks{};
    /// Actual original-information reconstruction checks (trial/final).
    std::size_t information_verifications{};
    /// Largest accepted relative marginal trace consistency discrepancy
    /// on the coupled route, scaled by the prior/posterior trace magnitudes.
    double maximum_trace_consistency_error{};
    /// Largest Frobenius root/inverse condition estimate on coupled path.
    double maximum_observed_root_condition{};
    /// Relative normwise original-information root reconstruction defect,
    /// for the final accepted coupled root. Diagonal path uses scalar information sums.
    double relative_information_error{};
    /// Conservatively preflighted dense workspace entries.
    std::size_t tracked_workspace_entries{};
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Completion state of the greedy calculation.
    std::string message; ///< Diagnostic explanation of completion or incomplete work.
    /// @return True only when the requested distinct greedy count completed.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Choose a greedy A-optimal set of independent fixed scalar measurements.
/// @details With a scaled/noise-whitened sensitivity row a, prior regularized
/// covariance P=F^(-1), and contrast metric C, the exact marginal reduction
/// in trace(C P C^T) from adding aa^T to F is
/// ||C P a||_2^2/(1+a^T P a). Select the largest represented remaining
/// reduction and update the upper information root orthogonally.
/// This is distinct from log-determinant D-optimality. Numerical greedy
/// selection is not exhaustive, does not imply a globally optimal subset
/// or a general submodularity guarantee, and depends on fixed local
/// sensitivities, equal costs, positive prior and independent noise.
/// @param sensitivities Finite matrix with one candidate per row.
/// @param options Prior, count, units, contrast and numerical work settings.
/// @return Greedy design or incomplete certified prefix with diagnostics.
/// @throws std::invalid_argument For invalid dimensions/options/root/scales.
/// @throws std::length_error If tracked dense workspace exceeds its cap.
/// @ingroup cl_identification
AOptimalMeasurementResult select_a_optimal_measurements(
    const Matrix& sensitivities,const AOptimalMeasurementOptions& options={});

} // namespace control_library

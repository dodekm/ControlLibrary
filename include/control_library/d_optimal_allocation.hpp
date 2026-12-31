/// @file
/// @brief Continuous approximate D-optimal allocation of independent repeatable measurements.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Physical units, regularization prior, gap target and actual work limits.
struct DOptimalAllocationOptions {
    /// Nonnegative finite total continuous measurement allocation.
    double total_budget{1.};
    /// Positive noise standard deviation per candidate; empty means unit noise.
    Vector standard_deviations;
    /// Positive physical parameter change per unit scaled change; empty means ones.
    Vector parameter_scales;
    /// Finite upper-triangular information root R0 in scaled parameter coordinates,
    /// with positive diagonal. Empty selects identity. Prior information is R0^T R0.
    Matrix prior_information_root;
    /// Positive finite absolute log-determinant global gap target, assessed with
    /// a conservative numerical estimate/envelope, not a formal interval proof.
    double absolute_log_gap_tolerance{1e-8};
    /// Maximum accepted pairwise simplex exchanges.
    std::size_t maximum_exchange_steps{1000};
    /// Maximum actual weighted QR attempts, including trials that fail.
    std::size_t maximum_factorizations{4000};
    /// Maximum actual candidate-score row evaluations, including trials.
    std::size_t maximum_score_evaluations{10000000};
    /// Maximum actual factor/score numerical verification passes, including trials.
    std::size_t maximum_verification_passes{4000};
    /// Preflight cap on conservative named dense workspace entries, not process RSS.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief Exact represented simplex weights, information factor and numerical gap diagnostics.
struct DOptimalAllocationResult {
    /// Nonnegative weights on the binary 2^-53 mass lattice, summing exactly to one.
    /// Empty when no verified incumbent is available. Actual allocation is B*weights.
    Vector weights;
    /// Upper information root in prior-relative normalized coordinates.
    /// The actual relative root is 2^information_root_exponent times this matrix;
    /// physical scaled-coordinate prior information is R0^T R0.
    Matrix prior_relative_information_root;
    /// Common binary exponent of the returned prior-relative root.
    int information_root_exponent{};
    /// Numerical log(det F/det prior), with no exact sub-ULP gain guarantee.
    double log_information_gain{std::numeric_limits<double>::quiet_NaN()};
    /// Numerical gradient of the log-determinant objective for each simplex weight.
    Vector scores;
    Vector score_lower_estimates; ///< Computed lower endpoints of the numerical score uncertainty envelope; not formal interval bounds.
    Vector score_upper_estimates; ///< Computed upper endpoints of the same numerical score uncertainty envelope; not formal interval bounds.
    /// Numerical continuous simplex gap max(g)-sum(w*g), not merely lattice stationarity.
    double numerical_gap{std::numeric_limits<double>::quiet_NaN()};
    /// Conservative estimated upper gap including factor, solve and source-transform
    /// numerical uncertainty. The exact-arithmetic gap theorem is global; this
    /// finite estimate is not a rigorously outward-rounded certificate.
    double numerical_gap_upper_estimate{std::numeric_limits<double>::quiet_NaN()};
    /// Numerical log determinant resolution estimate at the last verified factor.
    double log_gain_resolution{std::numeric_limits<double>::quiet_NaN()};
    /// Maximum source-transform row norm-error estimate in normalized units.
    double maximum_source_transform_error{std::numeric_limits<double>::quiet_NaN()};
    /// Estimated scaled information-factor uncertainty relative to the prior floor.
    double relative_factor_uncertainty{std::numeric_limits<double>::quiet_NaN()};
    bool verified_incumbent{false}; ///< Incumbent factor and feasible allocation passed numerical verification.
    bool gap_resolved{false}; ///< Incumbent numerical gap uncertainty envelope was resolved.
    std::size_t accepted_exchanges{}; ///< Actual accepted pairwise simplex exchanges.
    std::size_t factorizations{}; ///< Actual attempted weighted QR factorizations.
    std::size_t score_evaluations{}; ///< Actual candidate-score row evaluations.
    std::size_t verification_passes{}; ///< Actual factor and score numerical verification passes.
    /// Conservative preflight named dense workspace entries.
    std::size_t tracked_workspace_entries{};
    /// Outcome; success requires the verified numerical continuous gap target.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of success, actual exhausted budget or unresolved arithmetic.
    std::string message;
    /// @return True only when the numerical gap criterion was met.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Maximize regularized local information log determinant over fractional allocation weights.
/// @details F(w)=R0^T R0+B sum w_i a_i a_i^T, a_i scaled sensitivity/noise,
/// w>=0 and sum(w)=1. Pairwise exchanges use the rank-two determinant lemma,
/// exact represented integer simplex masses and independently rebuilt weighted
/// QR. Exact concavity gives global objective gap <=max(g)-sum(w*g);
/// numerical success additionally requires a resolved uncertainty estimate
/// under nearest binary64 rounding (exact zero increments are mode-independent).
/// No claim of rigorous finite-precision global bounds, unique allocation,
/// integer design, likelihood identifiability or prediction performance.
/// @param sensitivities Finite matrix, one physical scalar candidate per row.
/// @param options Budget, noise/parameter units, SPD prior and work/tolerance settings.
/// @return Verified feasible incumbent if available, factor, diagnostics and status.
/// @throws std::invalid_argument On invalid inputs, parameter units, prior or options.
/// @throws std::length_error If checked dimensions exceed the workspace cap.
DOptimalAllocationResult optimize_d_optimal_allocation(
    const Matrix& sensitivities,const DOptimalAllocationOptions& options={});

} // namespace control_library

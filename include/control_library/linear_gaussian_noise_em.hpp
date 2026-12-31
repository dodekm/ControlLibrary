/// @file
/// @brief Diagonal process/measurement noise covariance EM for a known linear Gaussian model.
/// @ingroup cl_estimation
#pragma once

#include <control_library/modeling.hpp>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace control_library {

/// @brief Explicit physical variance floors and numerical iteration/work limits.
struct LinearGaussianNoiseEmOptions {
    bool estimate_process{true}; ///< Fit the diagonal of Q; false keeps the supplied Q unchanged.
    bool estimate_measurement{true}; ///< Fit the diagonal of R; false keeps supplied R unchanged.
    Vector process_variance_floor; ///< Strictly positive finite n-vector when Q is estimated; empty otherwise.
    Vector measurement_variance_floor; ///< Strictly positive finite p-vector when R is estimated; empty otherwise.
    std::size_t maximum_iterations{100}; ///< Maximum accepted covariance updates; zero evaluates the initial pair only.
    std::size_t maximum_e_steps{101}; ///< Maximum attempted filtering/smoothing passes, including the initial pass.
    double relative_parameter_tolerance{1e-6}; ///< Maximum relative constrained M-step fixed-point change.
    double relative_likelihood_tolerance{1e-8}; ///< Relative change in verified observed log likelihood.
    std::size_t maximum_workspace_entries{8U*1024U*1024U}; ///< Preflight cap on tracked dense entries and moment/history storage, not RSS.
};

/// @brief Last verified covariance pair and actual work of all attempted E steps.
struct LinearGaussianNoiseEmResult {
    Matrix process_covariance; ///< Last verified Q; empty if no E step verified.
    Matrix measurement_covariance; ///< Last verified R; empty if no E step verified.
    Vector process_second_moments; ///< Average posterior process residual squares at returned Q,R; empty for fixed Q.
    Vector measurement_second_moments; ///< Average posterior observed residual squares at returned Q,R; empty for fixed R.
    double log_likelihood{std::numeric_limits<double>::quiet_NaN()}; ///< Observed-data log likelihood of the last verified pair.
    std::vector<double> likelihood_history; ///< Initial and every accepted update, numerically nondecreasing.
    double relative_fixed_point_change{std::numeric_limits<double>::quiet_NaN()}; ///< Current constrained M-step gap, per-coordinate relative units.
    bool verified_estimate{}; ///< A complete successful E step verified the published pair.
    std::size_t observed_count{}; ///< Count of whole observed nodes.
    std::size_t accepted_iterations{}; ///< Verified committed covariance updates.
    std::size_t attempted_e_steps{}; ///< All E-step attempts, including failed/unaccepted trials.
    std::size_t predictions{}; ///< Actual KF prediction calls.
    std::size_t corrections{}; ///< Actual KF correction calls.
    std::size_t likelihood_factorizations{}; ///< Actual extra likelihood Cholesky attempts, not KF internal factors.
    std::size_t smoother_calls{}; ///< Actual RTS calls.
    std::size_t exact_likelihood_covariance_replays{}; ///< Exceptional original signed-product innovation covariance entries.
    std::size_t exact_covariance_moment_replays{}; ///< Exceptional original signed-product moment reductions.
    std::size_t workspace_entries{}; ///< Conservative estimate of tracked workspace, compared with cap before allocating history.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical completion status of the EM calculation.
    std::string message; ///< Diagnostic explanation of status or incomplete work.
    std::optional<std::size_t> failed_node; ///< Failed zero-based forecast/observation node, when available.
    std::optional<std::size_t> failed_interval; ///< Failed zero-based smoothing/process-moment interval, when available.
    /// @return True only when the last verified covariance pair satisfies the numerical EM completion criterion.
    bool complete() const noexcept { return verified_estimate && status==NumericalStatus::success; }
};

/// @brief Estimate one or both diagonal noise covariance blocks by constrained EM.
/// @details Known fixed A,B,C,D and independent zero-mean Gaussian process/measurement noises.
/// x[k+1]=A*x[k]+B*u[k]+w[k], y[k]=C*x[k]+D*u[k]+v[k]. The fixed prior is at node 0.
/// Inputs have m rows and N columns (empty 0x0 also permitted for m=0). Column k
/// acts on interval k->k+1 and measurement k; last input serves only direct feedthrough.
/// Measurements have p>0 rows and N>=1 columns. Empty mask means all complete;
/// false entries mark whole missing nodes and their measurement values are never used.
/// At least one observed node is required; Q estimation requires N>=2. Estimated
/// initial blocks must be exactly diagonal and comply with explicit positive floors.
/// Fixed full Q (possibly singular PSD) and fixed full SPD R are permitted. All
/// covariance inputs must be exactly symmetric, and use existing numerical PSD/SPD
/// validation; full fixed R additionally requires strict positive leading minors
/// for size two/three, or a well-resolved reversible normalized factor otherwise.
/// The existing KF raw SPD check also remains required; numerically unresolved
/// mathematical SPD inputs may be rejected. Fixed blocks are returned unchanged.
/// No hidden jitter. Positive floors and moments are in discrete sample variance
/// units (Q per process increment, R per observed node), not continuous intensities.
/// A valid update is accepted only after computing its actual observed likelihood
/// and posterior moments; loss of numerical range, unresolved covariance checks or
/// decreasing computed likelihood preserve the last verified estimate. Success is
/// a numerical EM fixed-point criterion, not a global maximum or identifiable model.
/// @param model Known fixed discrete linear state-space model.
/// @param inputs Finite m-by-N input record, or empty for an autonomous model.
/// @param measurements p-by-N measurement record; only values at observed nodes must be finite.
/// @param observed_mask Whole-node observation mask; empty means all nodes observed.
/// @param prior_state Finite prior state mean at node zero.
/// @param prior_covariance Prior state covariance at node zero, with the documented covariance requirements.
/// @param initial_process_covariance Initial discrete process covariance Q.
/// @param initial_measurement_covariance Initial measurement covariance R.
/// @param options Which blocks to estimate, variance floors, numerical tolerances and work caps.
/// @return Last verified covariance pair or incomplete diagnostic, with actual attempted work.
/// @throws std::invalid_argument For invalid data, covariance, mask, floor or options.
/// @throws std::length_error If checked tracked-workspace or counter bounds are exceeded.
LinearGaussianNoiseEmResult fit_linear_gaussian_noise_em(
    const DiscreteStateSpace& model, const Matrix& inputs, const Matrix& measurements,
    const std::vector<bool>& observed_mask, const Vector& prior_state,
    const Matrix& prior_covariance, const Matrix& initial_process_covariance,
    const Matrix& initial_measurement_covariance, const LinearGaussianNoiseEmOptions& options);

} // namespace control_library

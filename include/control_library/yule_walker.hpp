/// @file
/// @brief Covariance-sequence autoregressive identification by Levinson-Durbin recursion.
/// @ingroup cl_identification
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace control_library {

/// @brief Numerical outcome of a covariance-sequence AR fit.
enum class YuleWalkerStatus {
    success, ///< Requested order completed and the returned equations passed the specified residual check.
    nonpositive_innovation, ///< A strict covariance/reflection bound failed on the represented numerical recurrence.
    innovation_floor, ///< The next represented-recurrence error did not exceed the selected conditioning floor.
    coefficient_range, ///< The next reflection, error display or coefficient update cannot be retained in the required finite range.
    inaccurate_solution ///< Requested order completed, but its direct innovation/residual certificate failed.
};

/// @brief Conditioning and represented-equation checks for the requested recursion.
struct YuleWalkerOptions {
    double relative_innovation_floor{0x1p-46}; ///< Requested floor in [0,1); effective floor is max(requested,2^-46), not a waivable stability certificate.
    double residual_tolerance{1e-10}; ///< Require each exact represented residual <= this nonnegative scaled row tolerance (0 <= tolerance <= 1).
    std::size_t max_order{512}; ///< Maximum requested AR order; hard upper implementation budget is 4096.
};

/// @brief AR coefficients and numerical diagnostics for the completed prefix.
struct YuleWalkerResult {
    std::size_t requested_order{}; ///< covariance.size()-1.
    std::size_t completed_order{}; ///< Number of completely accepted recursion stages.
    std::optional<std::size_t> failed_order; ///< One-based first unaccepted stage, absent if all stages completed.
    std::vector<double> coefficients; ///< a[1] through a[p], positive predictor sign: y[k] = sum a[i] y[k-i] + e[k].
    std::vector<double> reflection_coefficients; ///< Accepted predictor-sign reflection coefficients, oldest stage first.
    std::vector<double> normalized_innovation_variances; ///< Includes E[0]/r0=1 then every accepted normalized error; computed from rounded prior reflections.
    double applied_relative_innovation_floor{}; ///< Actual conditioning floor max(requested,2^-46); exact computed error must exceed it.
    double innovation_variance{}; ///< Rounded r0 times final normalized recursion error; may underflow to zero.
    double normalized_direct_innovation{}; ///< Exponent-separated approximate ratio (r0 - sum a[i]r[i])/r0 using original covariance and returned represented coefficients; may overflow/underflow.
    bool direct_innovation_positive{}; ///< Exact sign of the preceding represented direct innovation numerator.
    double max_scaled_equation_residual{}; ///< Approximate rounded display of max |row residual|/(r0+|r[i]|+sum |T[i,j]a[j]|).
    bool represented_equations_within_tolerance{}; ///< Exact represented row comparison against residual_tolerance times that positive row scale.
    YuleWalkerStatus status{YuleWalkerStatus::success}; ///< Success requires full requested order, exact residual pass and positive represented direct innovation.
    /// @return True only for a complete accepted numerical fit.
    bool complete() const noexcept { return status==YuleWalkerStatus::success; }
};

/// @brief Identify an AR model from supplied zero-mean stationary covariance lags r[0]..r[p].
/// @details Uses the symmetric Toeplitz Yule-Walker equations with predictor-sign coefficients.
/// Each reflection numerator uses original represented covariance terms, rather than a rounded normalized covariance sequence.
/// The reflection is rounded to binary64 nearest-even against exact original-product midpoint comparisons for the computed prior coefficients and error.
/// Coefficients use one fused multiply-add per pair; the normalized error update retains exact represented triple products until rounding.
/// A strict pair bound and exact computed reflection/floor comparisons prevent accepting a rounded false boundary for these represented calculations.
/// The intrinsic numerical conditioning floor 2^-46 cannot be waived; larger caller-requested floors are allowed.
/// Failure returns the last completely accepted prefix; the final residual and direct innovation use original represented covariance and returned coefficients.
/// This is a numerical Levinson-Durbin fit, not a proof of exact positive definiteness of an arbitrary input Toeplitz matrix or the stability of rounded AR coefficients.
/// No covariance estimator, order selection, statistical confidence, or deployment guarantee is supplied. Lag zero must be positive, all lags finite.
/// Ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, gradual underflow under detected controls and strict compiler arithmetic required.
/// The successful probe restores its standard exception flags; normal diagnostics can raise floating-point flags.
/// @param covariance Finite supplied autocovariance at consecutive nonnegative integer lags, beginning with positive r[0].
/// @param options Conditioning, exact represented residual tolerance and order budget.
/// @return Accepted prefix, prediction-sign coefficients, reflection and error sequence, and original-unit diagnostics.
/// @throws std::invalid_argument If input or options are invalid.
/// @throws std::length_error If the requested order exceeds the budget.
/// @throws std::runtime_error On detected unsupported arithmetic.
YuleWalkerResult fit_yule_walker(const std::vector<double>& covariance,
                                 const YuleWalkerOptions& options={});

} // namespace control_library

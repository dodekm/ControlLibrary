/// @file
/// @brief Multi-input, multi-output finite impulse-response identification.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace control_library {

/// @brief Tap count and nonnegative delay for one sampled input channel.
struct FirInput {
    Eigen::Index taps{1};  ///< Positive number of fitted coefficients.
    Eigen::Index delay{};  ///< Samples before the first fitted coefficient (zero allows feedthrough).
};

/// @brief Sampled FIR structure common to all measured output channels.
struct FirStructure {
    std::vector<FirInput> inputs; ///< One specification per input channel in record row order.
    double sample_time{1.0};     ///< Positive sampling interval.
};

/// @brief Finite impulse response with coefficients grouped by input, recent to oldest.
/// The coefficient matrix has one row per output. Operating-point offsets must
/// be removed externally; input history before a record is not inferred.
struct FirModel {
    FirStructure structure; ///< Input tap counts, delays and sampling interval.
    Matrix coefficients; ///< Outputs by concatenated channel taps, in channel order.
};

/// @brief Penalties and resource/rank settings for MIMO FIR estimation.
/// Each output minimizes its own squared residual plus ridge times coefficient
/// norm squared and smoothness times the sum of squared within-channel differences.
struct FirFitOptions {
    double ridge{};                         ///< Nonnegative coefficient squared-norm multiplier.
    double smoothness{};                    ///< Nonnegative within-channel difference multiplier.
    Eigen::Index difference_order{2};       ///< First or second discrete difference; no cross-input coupling.
    /// SVD cutoff relative to largest represented singular value of each system separately.
    /// A retained positive mode strictly exceeds the exact product of these represented factors;
    /// rounded cutoff aliases are resolved without relaxing true threshold equality.
    double relative_rank_tolerance{1e-10};
    std::size_t max_design_entries{8U*1024U*1024U}; ///< Per design/RHS matrix element budget, not a total memory limit.
};

/// @brief Shared regressor diagnostics and per-output FIR estimates.
struct FirFitResult {
    FirModel model; ///< Estimated model in the supplied channel order.
    Eigen::Index history{};                 ///< First usable sample index; all lagged inputs available.
    Vector singular_values;                 ///< Unregularized design singular values in original input units.
    Eigen::Index rank{};                    ///< Raw regressor numerical rank (data identifiability).
    Eigen::Index penalized_rank{};          ///< Numerical rank including regularization rows.
    Matrix residual;                        ///< Outputs minus prediction, columns aligned to usable samples.
    NumericalStatus status{NumericalStatus::success}; ///< Termination status of the penalized fit.
    std::string message; ///< Diagnostic accompanying termination.
    /// @return True when the fit has success status.
    bool complete() const noexcept { return status == NumericalStatus::success; }
    /// @return True when the unregularized design has resolved full column rank.
    bool full_column_rank() const noexcept { return rank > 0 && rank == model.coefficients.cols(); }
};

/// @brief Estimate all output impulse responses from one aligned sampled record.
/// Columns are samples, rows are input or output channels. Uses one shared
/// orthogonal factorization/SVD; no normal equations. A rank-deficient penalized
/// fit returns a truncated minimum-norm estimate and numerical failure. Ridge
/// or smoothness can resolve penalized directions but cannot improve raw rank.
/// @param structure Shared input tap counts, delays and sampling period.
/// @param inputs Measured input channels in rows, time samples in columns.
/// @param outputs Measured output channels in rows, aligned time samples in columns.
/// @param options Ridge, within-channel smoothness, rank tolerance and allocation limits.
/// @return Estimated FIR model, raw and penalized rank, aligned residuals and status.
/// @throws std::invalid_argument On invalid dimensions, parameters or exceeded matrix entry budget.
/// @throws std::runtime_error On unrepresentable or failed numerical computations.
FirFitResult fit_fir(const FirStructure& structure, const Matrix& inputs, const Matrix& outputs,
                     const FirFitOptions& options = {});

/// @brief Predict outputs where all required input history is present (columns [H,N)).
/// No measured outputs are used and no pre-record input values are assumed.
/// @param model FIR model and its input-channel history requirements.
/// @param inputs Input channels in rows and time samples in columns.
/// @return Predicted outputs in columns aligned to usable samples after history.
Matrix predict_fir(const FirModel& model, const Matrix& inputs);

/// @brief Form dense Markov lag matrices G[0] through G[H], with explicit zero gaps.
/// The convention is y[k] = sum_l G[l] u[k-l]; G[0] is direct feedthrough.
/// @param model FIR model in its original input and output channel order.
/// @param max_entries Budget for total scalar entries across all lag matrices.
/// @return Output-by-input coefficient matrices for each lag, including zero gaps.
std::vector<Matrix> fir_markov_parameters(const FirModel& model,
                                           std::size_t max_entries = 8U*1024U*1024U);

} // namespace control_library

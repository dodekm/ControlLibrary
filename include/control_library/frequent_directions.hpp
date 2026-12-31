/// @file
/// @brief Bounded-workspace deterministic streaming covariance sketch.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>

namespace control_library {

/// @brief Frequent Directions buffer, scale, work and verification options.
/// @ingroup cl_identification
struct FrequentDirectionsOptions {
    /// Maximum retained sketch rows, positive and no larger than the
    /// column count; internal row buffer has twice this size.
    Eigen::Index sketch_rows{8};
    /// Common binary data exponent. Streaming defaults to zero; batch
    /// convenience infers this exponent if absent. Every normalized
    /// original entry must be exactly representable and have magnitude <= 1.
    std::optional<int> data_exponent;
    /// Maximum attempted SVD compressions, including final compression.
    std::size_t maximum_compressions{std::numeric_limits<std::size_t>::max()};
    /// Numerical relative verification tolerance for local decompositions,
    /// represented shrink conversion and trace consistency, in (0,1).
    double verification_tolerance{1e-8};
    /// Tracked dense workspace entry cap, independent of streamed row count.
    std::size_t maximum_workspace_entries{16000000};
};

/// @brief Status of an append call; earlier accepted rows are retained.
/// @ingroup cl_identification
struct FrequentDirectionsAppendResult {
    std::size_t accepted_rows{}; ///< Rows accepted from this batch.
    std::size_t total_rows{}; ///< Total accepted rows since construction.
    NumericalStatus status{NumericalStatus::success}; ///< Batch completion state.
    std::string message; ///< Diagnostic explanation.
    /// @return True when the entire batch was accepted.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Final bounded sketch and covariance/energy diagnostics.
/// @ingroup cl_identification
struct FrequentDirectionsResult {
    /// Normalized sketch B: compare B^T B with normalized original A^T A.
    /// Multiply B by 2^data_exponent for the mathematical physical sketch.
    Matrix sketch;
    int data_exponent{}; ///< Exact common scale of accepted original data.
    Eigen::Index columns{}; ///< Number of physical variables (columns) per input row.
    Eigen::Index requested_sketch_rows{}; ///< Requested maximum retained sketch rows.
    Eigen::Index buffer_capacity{}; ///< Allocated internal row-buffer capacity.
    Eigen::Index peak_buffer_rows{}; ///< Largest number of buffered rows observed.
    std::size_t accepted_rows{}; ///< Number of original rows accepted before termination.
    std::size_t svd_factorizations{}; ///< Actual attempted SVD factorizations, counted against the compression budget.
    std::size_t compressions{}; ///< Completed buffer compressions, including zero-buffer collapse without SVD.
    std::size_t tracked_workspace_entries{}; ///< Tracked dense entry cap use, not RSS.
    double scaled_input_norm{}; ///< Frobenius norm of accepted original data in normalized units.
    double scaled_sketch_norm{}; ///< Frobenius norm of the represented final sketch in normalized units.
    /// Root of the sum of removed squared singular thresholds, in
    /// normalized units. Its square is the exact-arithmetic directional
    /// covariance shrink bound for the ideal algorithm.
    double shrinkage_root{};
    /// Root of the computed covariance upper error estimate, including ideal shrinkage and numerical allowances.
    /// This is a numerical estimate, not a formal interval certificate.
    double covariance_error_upper_root{};
    /// Root of the computed negative-side numerical covariance allowance, including local decomposition and conversion defects.
    /// This is a numerical estimate, not a formal interval certificate.
    double covariance_negative_allowance_root{};
    /// Signed original squared-energy loss divided by original input energy,
    /// using separately accumulated represented original/sketch squares.
    double energy_loss_fraction{};
    /// Root of positive signed energy loss in normalized units, preserving tiny values whose squared fraction may round to zero.
    double scaled_energy_loss_root{};
    /// Root of numerical energy gain in normalized units when signed energy loss is negative.
    double scaled_energy_gain_root{};
    double shrinkage_fraction{}; ///< Sum of squared shrink thresholds relative to original input energy.
    double roundoff_fraction{}; ///< Computed numerical covariance allowance relative to original input energy.
    double maximum_reconstruction_error{}; ///< Largest accepted local relative decomposition reconstruction defect.
    double maximum_orthogonality_error{}; ///< Largest accepted local orthogonality defect.
    double maximum_conversion_error{}; ///< Largest accepted local represented shrink conversion defect.
    bool verified_sketch{}; ///< Final numerical verification completed.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Final status.
    std::string message; ///< Diagnostic explanation.
    /// @return True when all requested work completed with a verified sketch.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Streaming deterministic covariance sketch, with fixed common scale.
/// @details Append row batches in their intended order. Compression occurs
/// at a fixed buffer threshold independent of batch boundaries. Finishing
/// is explicit and idempotent. No full input or dense covariance is retained.
/// A failed/budgeted append reports the accepted prefix immediately.
/// @ingroup cl_identification
class FrequentDirectionsAccumulator {
public:
    /// @param columns Number of finite variables per snapshot row.
    /// @param options Sketch size, fixed scale, work and workspace settings.
    /// @throws std::invalid_argument For invalid dimensions/options.
    /// @throws std::length_error If tracked workspace cap is exceeded.
    explicit FrequentDirectionsAccumulator(Eigen::Index columns,const FrequentDirectionsOptions& options={});
    ~FrequentDirectionsAccumulator();
    /// @brief Transfer ownership of the accumulator state without copying the input history.
    /// @param other Accumulator whose state is transferred; a moved-from accumulator is not usable for append or finish.
    FrequentDirectionsAccumulator(FrequentDirectionsAccumulator&& other) noexcept;
    /// @brief Replace this accumulator by transferring another accumulator state.
    /// @param other Accumulator whose state is transferred.
    /// @return Reference to this accumulator.
    FrequentDirectionsAccumulator& operator=(FrequentDirectionsAccumulator&& other) noexcept;
    FrequentDirectionsAccumulator(const FrequentDirectionsAccumulator&)=delete;
    FrequentDirectionsAccumulator& operator=(const FrequentDirectionsAccumulator&)=delete;
    /// @brief Append finite row batch to the current accepted prefix.
    /// @param rows Matrix with the configured number of columns.
    /// @return Actual accepted prefix and status.
    /// @throws std::invalid_argument For invalid matrix dimensions/nonfinite inputs.
    /// @throws std::logic_error After finish or on a moved-from accumulator.
    FrequentDirectionsAppendResult append(const Matrix& rows);
    /// @brief Finalize the bounded sketch; repeated calls return the same result.
    /// @return Verified accepted-prefix sketch if available, with explicit work status.
    FrequentDirectionsResult finish();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// @brief Batch convenience using a streaming sketch without storing another data matrix.
/// @param matrix Finite matrix with positive column count (zero rows allowed).
/// @param options Sketch options; infer exponent if absent.
/// @return Verified sketch or partial/incomplete status; accepted_rows identifies prefix.
/// @ingroup cl_identification
FrequentDirectionsResult frequent_directions(const Matrix& matrix,const FrequentDirectionsOptions& options={});

} // namespace control_library

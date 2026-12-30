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
    /// Physical variable count, target sketch rows, allocated and peak buffered rows.
    Eigen::Index columns{},requested_sketch_rows{},buffer_capacity{},peak_buffer_rows{};
    std::size_t accepted_rows{},svd_factorizations{},compressions{}; ///< Actual prefix/work counts.
    std::size_t tracked_workspace_entries{}; ///< Tracked dense entry cap use, not RSS.
    /// Norms of accepted original data and represented final sketch.
    double scaled_input_norm{},scaled_sketch_norm{};
    /// Root of the sum of removed squared singular thresholds, in
    /// normalized units. Its square is the exact-arithmetic directional
    /// covariance shrink bound for the ideal algorithm.
    double shrinkage_root{};
    /// Roots of computed numerical covariance upper and negative-side
    /// allowances, including local decomposition and conversion defects.
    /// These are numerical estimates, not formal interval certificates.
    double covariance_error_upper_root{},covariance_negative_allowance_root{};
    /// Signed original squared-energy loss divided by original input energy,
    /// using separately accumulated represented original/sketch squares.
    double energy_loss_fraction{};
    /// Roots of positive signed energy loss or numerical energy gain,
    /// preserving tiny values whose squared fraction may round to zero.
    double scaled_energy_loss_root{},scaled_energy_gain_root{};
    /// Corresponding fractional sum of shrink thresholds and computed
    /// numerical covariance allowance, both relative to input energy.
    double shrinkage_fraction{},roundoff_fraction{};
    /// Largest local relative decomposition, orthogonality and conversion defects.
    double maximum_reconstruction_error{},maximum_orthogonality_error{},maximum_conversion_error{};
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
    FrequentDirectionsAccumulator(FrequentDirectionsAccumulator&&) noexcept;
    FrequentDirectionsAccumulator& operator=(FrequentDirectionsAccumulator&&) noexcept;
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

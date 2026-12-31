/// @file
/// @brief Seeded randomized low-rank SVD with measured original-data residual.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace control_library {

/// @brief Randomized range approximation, accuracy and explicit work budget.
/// @ingroup cl_identification
struct RandomizedSVDOptions {
    /// Target rank, in [1,min(rows,columns)] for nonempty input.
    Eigen::Index order{1};
    /// Additional sketch columns, capped by the smaller matrix dimension.
    std::size_t oversampling{8};
    /// Number of orthonormalized A^T/A power pairs.
    std::size_t power_iterations{2};
    /// Seed for Gaussian sketch generation (repeatable on the same numeric stack).
    std::uint64_t seed{0x5ca1ab1eULL};
    /// Relative numerical rank threshold for the sketch and compressed SVD.
    /// A reported dense roundoff floor also applies.
    double relative_rank_tolerance{1e-10};
    /// Numerical verification tolerance for orthogonality and retained
    /// spectral/energy relations, strictly in (0,1).
    double verification_tolerance{1e-8};
    /// Accept only when the computed original-data relative Frobenius
    /// residual upper estimate is at most this value, in [0,1].
    double maximum_relative_frobenius_error{1.};
    /// Budget for products/passes involving the full normalized matrix:
    /// sketch, twice per power pair, compression, two verification products,
    /// and one direct residual scan. Not a process I/O counter.
    std::size_t maximum_matrix_passes{10};
    /// Cap on tracked dense workspace entries, not process RSS.
    std::size_t maximum_workspace_entries{16000000};
};

/// @brief Approximate thin singular factors and a posteriori diagnostics.
/// @ingroup cl_identification
struct RandomizedSVDResult {
    /// Left retained orthonormal columns in original matrix orientation.
    /// A approximated by 2^data_exponent * left * diag(scaled_singular_values) * right^T.
    Matrix left;
    /// Right retained orthonormal columns in original matrix orientation.
    Matrix right;
    /// Nonnegative retained singular values of the scaled approximation.
    Vector scaled_singular_values;
    /// Physical singular values, empty if any computed positive magnitude
    /// cannot survive finite binary64 conversion. An out-of-range magnitude
    /// is unavailable even if directed rounding saturates it at DBL_MAX.
    Vector singular_values;
    int data_exponent{}; ///< Common exact binary scale of the represented input.
    bool singular_values_available{}; ///< Whether physical values are populated.
    bool verified_approximation{}; ///< Original-data numerical checks completed.
    Eigen::Index requested_order{}; ///< Requested approximation rank.
    Eigen::Index sketch_width{}; ///< Actual initial sketch width after capping oversampling.
    Eigen::Index sketch_rank{}; ///< Numerical rank of the last resolved sample range.
    Eigen::Index compressed_rank{}; ///< Numerical rank of the compressed singular spectrum.
    Eigen::Index retained_order{}; ///< Number of retained singular factors returned.
    /// Actual numerical rank cutoff used for this matrix shape.
    double effective_relative_rank_tolerance{};
    double scaled_input_norm{}; ///< Frobenius norm of the scaled input matrix.
    double scaled_residual_norm{std::numeric_limits<double>::infinity()}; ///< Directly computed Frobenius residual in scaled input units.
    /// Directly computed relative Frobenius residual of the approximation.
    double relative_frobenius_error{std::numeric_limits<double>::infinity()};
    /// Conservative computed relative Frobenius upper estimate including a floating arithmetic envelope; not a formal interval certificate.
    double relative_frobenius_error_upper{std::numeric_limits<double>::infinity()};
    /// Computed absolute Frobenius upper estimate in scaled input units. The corresponding exact Frobenius norm bounds spectral residual;
    /// the computed estimate is not a formal interval certificate.
    double scaled_frobenius_error_upper{std::numeric_limits<double>::infinity()};
    double retained_energy_fraction{}; ///< Fraction of normalized input squared energy in the retained spectrum.
    double energy_consistency_error{std::numeric_limits<double>::infinity()}; ///< Direct residual/spectrum energy consistency defect.
    /// Frobenius orthogonality defect of the original-orientation left basis.
    double left_orthogonality_error{std::numeric_limits<double>::infinity()};
    /// Frobenius orthogonality defect of the original-orientation right basis.
    double right_orthogonality_error{std::numeric_limits<double>::infinity()};
    /// Actual relative forward singular relation residual. If not constrained by compression, this is descriptive, not a small-residual guarantee.
    double forward_relation_error{std::numeric_limits<double>::infinity()};
    /// Actual relative adjoint singular relation residual. If not constrained by compression, this is descriptive, not a small-residual guarantee.
    double adjoint_relation_error{std::numeric_limits<double>::infinity()};
    bool transposed_working_matrix{}; ///< Whether the longer side was used for the sample basis.
    std::size_t matrix_passes{}; ///< Actual full-matrix pass budget consumption.
    std::size_t qr_factorizations{}; ///< Actual attempted QR orthonormalizations.
    std::size_t compressed_svd_factorizations{}; ///< Actual attempted compressed SVD factorizations.
    std::size_t completed_power_iterations{}; ///< Number of completed orthonormalized power pairs.
    std::size_t exact_residual_entries{}; ///< Ambiguous original product reductions.
    std::size_t tracked_workspace_entries{}; ///< Checked dense entry count.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Termination status.
    std::string message; ///< Diagnostic explanation.
    /// @return True only if verification and user residual budget both passed.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Approximate a generic finite matrix by a seeded low-rank SVD.
/// @details Uses a Gaussian range sketch, rank-aware orthonormalized power
/// pairs, and direct thin SVD of the compressed matrix. Verification includes
/// an actual original-data residual scan. The result is a numerical
/// approximation, not an optimal-rank or probabilistic success guarantee.
/// @param matrix Finite nonempty matrix.
/// @param options Rank, oversampling, seed, error and work settings.
/// @return Verified approximation if available, with explicit target status;
/// unverified factors are empty. A verified result may miss the error budget.
/// @throws std::invalid_argument For invalid dimensions/options/finite inputs.
/// @throws std::length_error If the tracked workspace entry cap is exceeded.
/// @ingroup cl_identification
RandomizedSVDResult randomized_svd(const Matrix& matrix,const RandomizedSVDOptions& options={});

} // namespace control_library

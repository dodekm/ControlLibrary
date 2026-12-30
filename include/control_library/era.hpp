/// @file
/// @brief Eigensystem realization from discrete Markov parameters.
/// @ingroup cl_identification
#pragma once

#include <control_library/modeling.hpp>

#include <cstddef>
#include <optional>
#include <vector>

namespace control_library {

/// @brief Hankel construction and order selection for eigensystem realization (ERA).
struct EraOptions {
    /// @brief Number of block rows of the two Hankel matrices. Zero selects an automatic count.
    Eigen::Index block_rows{};
    /// @brief Number of block columns of the two Hankel matrices. Zero selects an automatic count.
    Eigen::Index block_columns{};
    /// @brief Positive target realization order, or zero to retain the resolved numerical Hankel rank.
    Eigen::Index order{};
    /// @brief Relative cutoff for the SVD of the first Hankel matrix, in [0,1).
    /// Rank counts represented singular values strictly above the represented
    /// tolerance times the largest represented singular value, including exact
    /// disambiguation when their rounded products tie.
    double relative_rank_tolerance{1e-10};
    /// @brief Maximum number of scalar entries in each Hankel matrix, before SVD workspace.
    std::size_t max_hankel_entries{4U * 1024U * 1024U};
};

/// @brief Discrete ERA model and impulse-response reconstruction diagnostics.
struct EraResult {
    /// @brief Realization, with the supplied direct feedthrough and sample period.
    DiscreteStateSpace model;
    /// @brief Hankel singular values in original Markov-parameter units, descending.
    Vector hankel_singular_values;
    /// @brief Number of resolved Hankel singular values at the numerical cutoff.
    Eigen::Index numerical_rank{};
    /// @brief Retained dynamic order. Zero denotes a static model represented by one dummy zero state.
    Eigen::Index retained_order{};
    /// @brief Number of block rows used for fitting.
    Eigen::Index block_rows{};
    /// @brief Number of block columns used for fitting.
    Eigen::Index block_columns{};
    /// @brief Discarded singular-value norm divided by the full Hankel singular-value norm.
    double relative_hankel_truncation_error{};
    /// @brief Number of consecutive non-feedthrough Markov lags successfully reconstructed.
    Eigen::Index reconstructed_lags{};
    /// @brief Relative Frobenius reconstruction error for lags 1 through block_rows+block_columns.
    std::optional<double> relative_fitting_error;
    /// @brief Relative Frobenius reconstruction error on additional, unused Markov lags.
    std::optional<double> relative_validation_error;
};

/// @brief Realize a discrete state-space model from an impulse-response sequence using ERA.
/// Supply G[0]=D and G[k]=C A^(k-1) B for k>=1, or measured estimates of those matrices.
/// The method builds H0(i,j)=G[i+j+1], H1(i,j)=G[i+j+2], takes a truncated SVD
/// of H0 and forms a balanced-coordinate realization using the shifted Hankel matrix.
/// This is a finite-data numerical realization; order selection is not a proof of
/// system identifiability or stability. Optional relative errors are absent when
/// the relevant reconstruction is incomplete, the reference has zero norm but
/// nonzero error, the finite ratio is not representable, or no validation lags
/// are available. An all-zero reference with zero error has relative error zero.
/// @param markov_parameters At least three finite, equally sized output-by-input matrices.
/// @param sample_time Finite positive discrete-time sample period.
/// @param options Hankel dimensions, order, tolerance and entry budget. If both block
///        counts are zero, choose the split maximizing the smaller scalar Hankel dimension
///        (ties nearest the equal-block split). If only one is zero, use the remaining
///        lags. Explicit counts may reserve validation data.
/// @return Finite realization and rank, truncation and reconstruction diagnostics.
/// @throws std::invalid_argument If the data, dimensions, order or options are invalid.
/// @throws std::length_error If the Hankel dimensions or entry budget are exceeded.
/// @throws std::runtime_error If the numerical realization cannot be represented.
EraResult eigensystem_realization(const std::vector<Matrix>& markov_parameters,
                                  double sample_time, const EraOptions& options = {});

} // namespace control_library

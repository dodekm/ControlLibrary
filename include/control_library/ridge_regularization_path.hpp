/// @file
/// @brief Rank-aware scaled ridge regularization path and GCV.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace control_library {

/// @brief Nonnegative diagnostic with a retained binary exponent.
struct RidgePathQuantity {
    /// Rounded binary64 value, possibly zero or infinity outside the display range.
    double value{std::numeric_limits<double>::quiet_NaN()};
    /// Normalized binary fraction, NaN if unavailable.
    double fraction{std::numeric_limits<double>::quiet_NaN()};
    /// Binary exponent; fraction * 2^exponent represents the computed magnitude.
    int exponent{};
};

/// @brief Physical coordinates, numerical rank and work settings.
struct RidgePathOptions {
    /// Positive physical coefficient changes for unit regularized-coordinate changes; empty = ones.
    Vector parameter_scales;
    /// Finite physical reference for penalized changes; empty = zero.
    Vector reference;
    /// Relative singular cutoff used for lambda = 0 and rank diagnostics; -1 selects eps*max(n,p).
    double relative_rank_tolerance{-1.};
    /// Relative stationarity tolerance on the actual represented coefficients.
    double relative_stationarity_tolerance{1e-9};
    /// Complementary tolerance on a scaled coordinate/mode gradient correction.
    double scaled_correction_tolerance{1e-8};
    /// Maximum actual grid points attempted (including numerical failures).
    std::size_t maximum_points{100000};
    /// Maximum caller grid length (guards allocation of per-point metadata).
    std::size_t maximum_grid_points{100000};
    /// Entry cap for each dense matrix (including thin SVD factors).
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
    /// Aggregate retained physical coefficient entries across path points.
    std::size_t maximum_retained_coefficient_entries{8U*1024U*1024U};
};

/// @brief One ridge estimate and spectral/actual residual diagnostics.
struct RidgePathPoint {
    /// Regularization strength, not its square.
    double lambda{};
    /// Actual finite physical coefficient vector if representable.
    Vector coefficients;
    /// Actual original-data residual squared norm of the represented coefficients.
    RidgePathQuantity residual_squared;
    /// Actual squared norm of the represented coefficient changes in regularized coordinates.
    RidgePathQuantity penalty_squared;
    /// Actual original objective (residual_squared + lambda^2 * penalty_squared).
    RidgePathQuantity objective;
    /// Spectral smoother residual squared norm before physical coefficient rounding.
    RidgePathQuantity spectral_residual_squared;
    /// Trace of the numerical ridge smoother.
    double effective_degrees_of_freedom{std::numeric_limits<double>::quiet_NaN()};
    /// n - effective degrees of freedom, computed directly from complement weights.
    RidgePathQuantity residual_degrees_of_freedom;
    /// n * spectral_residual_squared / residual_degrees_of_freedom^2.
    RidgePathQuantity generalized_cross_validation;
    /// True if the spectral GCV denominator is positive and its scaled value is resolved.
    bool gcv_available{};
    /// Relative original-data stationarity residual (retained-subspace for lambda=0).
    double relative_stationarity{std::numeric_limits<double>::infinity()};
    /// Maximum coordinate/mode gradient correction divided by 1+the coordinate's magnitude.
    double scaled_correction{std::numeric_limits<double>::infinity()};
    /// Point outcome; unattempted points have max_iterations status.
    NumericalStatus status{NumericalStatus::max_iterations};
    /// Explanation of an incomplete solution.
    std::string message;
    /// @return True when the physical estimate and its numerical certificate are available.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Path diagnostics with one reused thin SVD.
struct RidgePathResult {
    /// One point per caller-supplied lambda, in original order.
    std::vector<RidgePathPoint> points;
    /// Singular values of the design in common binary numerical units.
    Vector normalized_singular_values;
    /// Physical scaled-design singular values equal the normalized values times 2^this exponent.
    int design_binary_exponent{};
    /// Numerical rank for lambda=0.
    Eigen::Index numerical_rank{};
    /// Relative singular cutoff actually used.
    double relative_rank_tolerance{};
    /// Actual SVD attempts (at most one).
    std::size_t decompositions{};
    /// Number of grid points attempted.
    std::size_t points_attempted{};
    /// Number of completed physical estimates.
    std::size_t completed_points{};
    /// Index of smallest available scaled GCV among completed points; first tie wins.
    std::size_t best_gcv_index{std::numeric_limits<std::size_t>::max()};
    /// Overall status; success requires every grid point to complete.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation of an unresolved setup or incomplete path.
    std::string message;
    /// @return True when every requested estimate is numerically complete.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Fit a ridge path using one direct thin SVD, with stable spectral GCV.
/// @details For physical coefficient vector x, minimizes
/// @f$|Ax-b|_2^2+lambda^2|D^{-1}(x-x_0)|_2^2@f$,
/// where D is diagonal with positive parameter scales. At lambda=0 the
/// declared cutoff retains a numerical singular subspace and selects the
/// minimum scaled-coordinate change in that subspace. At positive lambda
/// all represented singular values contribute, without using that cutoff
/// as a regularization floor. GCV is a spectral numerical diagnostic, not
/// a guarantee of prediction performance or a covariance estimator.
/// @param design Finite n-by-p original regressor matrix.
/// @param observations Finite n-vector of original observations.
/// @param lambdas Nonempty ordered grid of finite nonnegative strengths.
/// @param options Physical scales/reference, rank and actual-work settings.
/// @return Physical estimates, actual/numerical spectral diagnostics and statuses.
/// @throws std::invalid_argument For invalid dimensions, strengths, scales/reference or tolerances.
/// @throws std::length_error If a required dense workspace exceeds its cap.
/// @ingroup cl_identification
RidgePathResult ridge_regularization_path(const Matrix& design,const Vector& observations,
    const std::vector<double>& lambdas,const RidgePathOptions& options={});

} // namespace control_library

/// @file
/// @brief Scale-aware multivariate SIMPLS partial least squares regression.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Explicit reason for terminating the supervised component path.
/// @ingroup cl_identification
enum class SIMPLSStop {
    component_limit, ///< Requested component limit reached.
    cross_tolerance, ///< No resolved remaining predictor-response cross-covariance direction.
    rank_exhausted, ///< No further numerically independent predictor score/loading.
    tied_direction, ///< Dominant deflated cross singular cluster is unresolved.
    work_limit, ///< Actual cross-factorization budget exhausted.
    numerical_failure ///< Proposed component or coefficient map could not be verified.
};

/// @brief Scale, centering, rank and component work settings.
/// @ingroup cl_identification
struct SIMPLSOptions {
    /// Remove separate sample means (true) or fit through physical zero.
    bool center{true};
    /// Positive physical scales for predictor variables; empty selects ones.
    Vector predictor_scales;
    /// Positive physical scales for response variables; empty selects ones.
    Vector response_scales;
    /// Maximum supervised components, from zero to predictor dimension.
    Eigen::Index maximum_components{1};
    /// Relative predictor score/loading rank cutoff, in [0,1).
    /// A reported dense numerical floor also applies.
    double relative_rank_tolerance{1e-10};
    /// Relative threshold against the initial leading cross singular score.
    /// A reported dense numerical floor also applies.
    double relative_cross_tolerance{1e-10};
    /// Relative gap to the current largest deflated cross singular value.
    /// A tied dominant direction is reported incomplete.
    double relative_tie_tolerance{1e-10};
    /// Actual numerical verification tolerance for score orthogonality,
    /// weight-map consistency and response projection.
    double verification_tolerance{1e-8};
    /// Maximum actual multivariate cross SVDs; single-response uses
    /// normalized vector directions without an SVD.
    std::size_t maximum_cross_factorizations{1000000};
    /// Return training scores and normalized centered fitted responses
    /// in original sample order.
    bool include_training_scores{true};
    /// Preflight cap on tracked dense workspace entries, not process RSS.
    std::size_t maximum_workspace_entries{16000000};
};

/// @brief Physical origin and scaled units for one observation block.
/// @ingroup cl_identification
struct SIMPLSCoordinateMap {
    Eigen::Index dimension{}; ///< Number of variables (columns) in this observation block.
    /// Positive physical variable scales (always expanded).
    Vector variable_scales;
    /// High physical origin (sample mean or zero).
    Vector center;
    /// Remaining origin displacement in scaled normalized coordinates:
    /// origin = center + diag(variable_scales)*2^data_exponent*scaled_center_offset.
    Vector scaled_center_offset;
    /// Common binary exponent in normalized centered data.
    int data_exponent{};
    /// Sample-mean columns evaluated by exact signed products.
    std::size_t exact_center_columns{};
    /// Nonzero data or center terms lost by the common scale.
    std::size_t lost_scaled_entries{};
};

/// @brief Accepted SIMPLS path, affine coefficient map and numerical diagnostics.
/// @ingroup cl_identification
struct SIMPLSResult {
    /// Original paired observation row count.
    Eigen::Index sample_count{};
    /// Effective working rows: sample_count minus one when centered, otherwise sample_count.
    Eigen::Index working_rows{};
    bool centered{}; ///< Whether separate predictor and response sample means were removed.
    SIMPLSCoordinateMap predictors; ///< Predictor-block physical origin and scaling map.
    SIMPLSCoordinateMap responses; ///< Response-block physical origin and scaling map.
    /// Actual accepted score count.
    Eigen::Index components{};
    /// Predictor rank threshold after the explicit finite-precision floor.
    double effective_relative_rank_tolerance{};
    /// Cross-covariance direction threshold after the explicit finite-precision floor.
    double effective_relative_cross_tolerance{};
    /// Maximum accepted deflated cross singular score per component,
    /// expressed in scaled cross-matrix units.
    Vector scaled_cross_strengths;
    /// Common binary exponent of the initial cross matrix of the scaled blocks.
    /// Original normalized covariance-product strengths also carry the two
    /// data exponents separately.
    int cross_exponent{};
    /// Relative response projection error of each accepted prefix (unitless).
    Vector path_relative_response_errors;
    /// Predictor score-direction weights in normalized scaled data units, one column per component.
    Matrix predictor_weights;
    /// Predictor loadings in normalized scaled data units, one column per component.
    Matrix predictor_loadings;
    /// Response loadings in normalized scaled data units, one column per component.
    Matrix response_loadings;
    /// Joint predictor-by-response coefficient matrix in scaled normalized units.
    Matrix normalized_coefficients;
    /// Physical predictor-by-response coefficients, where representable.
    Matrix physical_coefficients;
    /// Whether physical coefficients are representable without erasing a nonzero.
    bool physical_coefficients_available{};
    /// Optional latent predictor scores in original sample order.
    Matrix training_scores;
    /// Optional fitted normalized responses in original sample order (centered when requested).
    Matrix training_fitted_responses;
    /// Actual retained score scatter orthogonality defect.
    double score_orthogonality_error{std::numeric_limits<double>::infinity()};
    /// Frobenius discrepancy of the actual coefficient-map response
    /// prediction from the retained score projection, relative to response norm.
    double coefficient_map_error{std::numeric_limits<double>::infinity()};
    /// Relative actual response residual norm on training data.
    double relative_response_error{std::numeric_limits<double>::infinity()};
    /// Retained response projection energy fraction (zero for zero response energy).
    double explained_response_energy{};
    /// Initial cross-matrix entries computed by the ordinary screened path.
    std::size_t screened_cross_entries{};
    /// Initial cross-matrix entries computed by exact signed products.
    std::size_t exact_cross_entries{};
    /// Actual multivariate cross SVD count (not attempted direction count).
    std::size_t cross_factorizations{};
    /// Number of attempted component directions, including rejected attempts.
    std::size_t component_trials{};
    /// Number of nonzero cross entries erased by the common cross scale.
    std::size_t lost_cross_entries{};
    /// Conservatively preflighted tracked dense entry count.
    std::size_t tracked_workspace_entries{};
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Overall numerical completion status.
    SIMPLSStop stop{SIMPLSStop::numerical_failure}; ///< Reason the supervised component path ended.
    std::string message; ///< Diagnostic explanation of the returned status and stop.
    /// @return True when the component, cross or numerical-rank stop was
    /// reached with a verified coefficient map (not a statistical claim).
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Fit a multivariate SIMPLS partial least squares predictor.
/// @details Rows correspond to paired observations; columns are predictors
/// and responses. Separate explicit physical scales and optional sample means
/// define normalized centered units. Successive dominant left directions of
/// the deflated predictor-response cross matrix are mapped to orthonormal
/// predictor scores, and the response projection is represented jointly in
/// predictor coordinates. This is SIMPLS, not a claim that different
/// multivariate PLS2 deflation conventions are equivalent. The path is a
/// supervised finite-sample fit, not a causal or held-out prediction guarantee.
/// @param predictors Finite nonempty observation-by-predictor matrix.
/// @param responses Finite nonempty paired observation-by-response matrix.
/// @param options Center, scales, component/rank and work settings.
/// @return Verified complete fit or incomplete diagnostic prefix.
/// @throws std::invalid_argument For invalid dimensions/options.
/// @throws std::length_error If tracked workspace exceeds its cap.
/// @ingroup cl_identification
SIMPLSResult fit_simpls_regression(
    const Matrix& predictors,const Matrix& responses,const SIMPLSOptions& options={});

/// @brief Predict physical response variables using a completed SIMPLS fit.
/// @param fit Successfully fitted affine predictor.
/// @param predictors Finite physical predictor vector.
/// @return Physical response prediction.
/// @throws std::invalid_argument For invalid fit or input.
/// @throws std::overflow_error If normalized prediction or physical lift cannot be represented.
/// @ingroup cl_identification
Vector predict_simpls(const SIMPLSResult& fit,const Vector& predictors);

} // namespace control_library

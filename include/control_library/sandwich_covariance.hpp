/// @file
/// @brief Heteroskedasticity and autocorrelation-consistent residual covariance diagnostics.
/// @ingroup cl_identification
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Residual-score covariance estimator for a full-rank least-squares fit.
/// @ingroup cl_identification
enum class SandwichCovarianceKind {
    hc0,          ///< Heteroskedasticity-consistent, independent row scores.
    hc1,          ///< HC0 multiplied by n/(n-p), requiring n>p.
    bartlett_hac  ///< Bartlett/Newey-West lag weighting of ordered row scores.
};

/// @brief Rank, lag, finite-sample and workspace settings.
/// @ingroup cl_identification
struct SandwichCovarianceOptions {
    /// Type of residual-score covariance estimate.
    SandwichCovarianceKind kind{SandwichCovarianceKind::hc0};
    /// Maximum lag for Bartlett HAC, in [0,n-1]. Must be zero for HC0/HC1.
    std::size_t maximum_lag{0};
    /// Also apply n/(n-p) finite-sample factor to HAC; requires n>p.
    bool hac_degrees_of_freedom_correction{false};
    /// Relative rank cutoff on power-of-two column-equilibrated design;
    /// dense numerical decompositions also use a dimension-dependent floor.
    /// A represented computed norm/singular value is retained strictly above
    /// the exact product of the represented maximum and effective tolerance;
    /// rounded cutoff aliases are disambiguated without changing the spectrum.
    double relative_rank_tolerance{1e-12};
    /// Use thin SVD instead of screened full-rank QR (exact disjoint route unchanged).
    bool force_svd{false};
    /// Allow guarded dense Gram products; false replays exact represented score-window products.
    /// On disjoint support, windows carry the column-equilibrated score
    /// numerator; shared normal-energy denominators are applied to the
    /// completed covariance pair rather than rounding every row quotient.
    bool use_guarded_gram{true};
    /// Maximum exact overlap-component products visited across cancellation
    /// replay passes (range scan and accumulation). Zero permits only guarded
    /// Gram pairs and exact structural zeros. A reached cap returns an
    /// incomplete result rather than approximating the unresolved pair.
    std::size_t maximum_exact_replay_products{50U*1000U*1000U};
    /// Entry budget for each dense matrix, including the zero-padded score windows.
    std::size_t maximum_workspace_entries{8U*1024U*1024U};
};

/// @brief Full-rank local residual sandwich and physical range diagnostics.
/// @ingroup cl_identification
struct SandwichCovarianceResult {
    /// Residual-based coefficient covariance in supplied parameter coordinates;
    /// nonzero entries can overflow/underflow; inspect covariance_representable.
    Matrix covariance;
    /// Signed normalized fractions of the computed physical covariance entries.
    Matrix covariance_fractions;
    /// Their binary exponents: C(i,j)=fraction(i,j)*2^exponent(i,j).
    Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic> covariance_exponents;
    /// Standard errors (square roots of the computed diagonal covariance).
    Vector standard_errors;
    /// Log standard errors; -infinity for a computed zero variance.
    Vector log_standard_errors;
    /// All computed covariance entries are finite and nonzero entries did not round to zero.
    bool covariance_representable{false};
    /// All computed standard errors are finite and nonzero errors did not round to zero.
    bool standard_errors_representable{false};
    /// Resolved numerical rank of the column-equilibrated Jacobian.
    Eigen::Index rank{0};
    /// Whether numerical rank was determined.
    bool rank_available{false};
    /// Actual relative numerical rank cutoff used.
    double effective_relative_rank_tolerance{0.};
    /// Used exact disjoint-support scalar factors instead of dense factorization.
    bool disjoint_support{false};
    /// Attempted pivoted QR factorizations.
    std::size_t qr_factorizations{0};
    /// Attempted thin SVD factorizations.
    std::size_t svd_factorizations{0};
    /// Exceptionally small original dense design rows replayed through the
    /// existing factors in exponent-separated form.
    std::size_t replayed_influence_rows{0};
    /// Number of Bartlett windows (n+lag) or HC0/HC1 score rows (n).
    std::size_t score_windows{0};
    /// Number of upper-triangle covariance pairs using guarded dense products.
    std::size_t guarded_gram_pairs{0};
    /// Number of upper-triangle pairs using exact replay including score-window tails.
    std::size_t exact_gram_pairs{0};
    /// Actual component-product visits during exact exponent-range and
    /// signed-accumulation overlap replays.
    std::size_t exact_replay_products{0};
    /// Applied small-sample multiplier (1 or n/(n-p)).
    double degrees_of_freedom_factor{1.};
    /// Computation status: success means full-rank scaled covariance resolved;
    /// physical binary64 materialization may still be out of range.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Explanation when the calculation is unresolved.
    std::string message;
    /// @return True when the full-rank exponent-separated diagnostic completed.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};

/// @brief Compute HC0, HC1 or Bartlett HAC residual sandwich covariance.
/// @details Uses finite original least-squares Jacobian J and residual vector r
/// from the supplied fit in the same row units. For linear OLS the score
/// contribution is (J^+)_i r_i, and the Bartlett estimator uses a Gram of
/// zero-padded score windows of width lag+1 divided by that width. Dense
/// normal equations are not formed; numerical full column rank is required.
/// Statistical interpretation assumes an appropriate unregularized squared-
/// loss fit and the relevant moment/exogeneity and dependence conditions;
/// for nonlinear least squares this is a local linearization diagnostic,
/// not a general robust-loss sandwich or automatic confidence interval.
/// @param jacobian Finite nonempty n-by-p fitted residual Jacobian in physical parameter units.
/// @param residual Finite n-vector of actual fitted residuals in its row units, time ordered for HAC.
/// @param options Covariance kind, lag, rank cutoff, correction and workspace cap.
/// @return Exponent-separated covariance, physical matrix and standard errors where representable.
/// @throws std::invalid_argument On invalid input or settings.
/// @throws std::length_error If a required workspace exceeds the entry cap.
/// @ingroup cl_identification
SandwichCovarianceResult estimate_sandwich_covariance(const Matrix& jacobian,const Vector& residual,
    const SandwichCovarianceOptions& options={});

} // namespace control_library

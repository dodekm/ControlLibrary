/// @file
/// @brief One-way clustered residual-score covariance in physical parameter units.
/// @ingroup cl_identification
#pragma once
#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>
namespace control_library {
/// @brief Clustered covariance scaling convention.
enum class ClusterSandwichKind {
    cr0, ///< Unadjusted clustered score Gram.
    cr1  ///< Explicit G/(G-1)*(n-1)/(n-p) finite-sample multiplier.
};
/// @brief Numerical rank and bounded score-component/replay resources.
struct ClusterSandwichOptions {
    ClusterSandwichKind kind{ClusterSandwichKind::cr0}; ///< Requested scaling.
    double relative_rank_tolerance{1e-12}; ///< Equilibrated numerical rank cutoff in [0,1).
    bool force_svd{false}; ///< Use direct SVD instead of screened QR (disjoint route unchanged).
    bool use_guarded_gram{true}; ///< Allow guarded ordinary single-component Gram pairs.
    std::size_t maximum_workspace_entries{8U*1024U*1024U}; ///< Per explicit dense array/index table cap; not a total-byte cap.
    std::size_t maximum_expansion_components{8U*1024U*1024U}; ///< Simultaneously live stored score expansion components, excluding unused vector capacity.
    std::size_t maximum_exact_products{50U*1000U*1000U}; ///< Counted disjoint-energy/raw-score visits and exact component-product range/accumulation visits, including dense score-factor projections.
};
/// @brief Clustered coefficient covariance and numerical/work diagnostics.
struct ClusterSandwichResult {
    Matrix covariance; ///< Physical binary64 covariance; overflow may be infinite and nonzero underflow may round to zero; uncomputed entries are NaN if allocated.
    Matrix covariance_fractions; ///< Signed normalized fractions of computed covariance.
    Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic> covariance_exponents; ///< C= fraction * 2^exponent.
    Vector standard_errors; ///< Square roots of computed scaled diagonal, in physical units.
    Vector log_standard_errors; ///< Natural log standard errors; -Inf for computed zero variance.
    bool covariance_representable{false}; ///< On success, all physical entries finite, no nonzero scaled entry rounded to zero.
    bool standard_errors_representable{false}; ///< On success, same range condition for standard errors.
    Eigen::Index rank{0}; ///< Numerical design rank in power-of-two column-equilibrated coordinates.
    bool rank_available{false}; ///< Numerical design rank was resolved.
    bool disjoint_support{false}; ///< Used structural disjoint-column route.
    double effective_relative_rank_tolerance{0.}; ///< Actual rank cutoff; dense route uses a numerical floor.
    double degrees_of_freedom_factor{1.}; ///< Requested correction factor (CR0=1).
    std::size_t observations{0}; ///< Number of supplied observation rows.
    std::size_t groups{0}; ///< Number of distinct cluster labels.
    std::vector<std::size_t> group_labels; ///< Cluster labels in first-appearance order.
    std::vector<std::size_t> group_sizes; ///< Cluster sizes in corresponding first-appearance order.
    std::size_t qr_factorizations{0}; ///< Actual attempted dense QR factorizations.
    std::size_t svd_factorizations{0}; ///< Actual attempted dense SVD factorizations.
    std::size_t groups_completed{0}; ///< Number of fully resolved group scores.
    std::size_t completed_covariance_pairs{0}; ///< Number of completed covariance triangle pairs.
    std::size_t guarded_gram_pairs{0}; ///< Number of completed ordinary guarded Gram pairs.
    std::size_t exact_gram_pairs{0}; ///< Number of completed exact Gram pairs, including structural zero pairs.
    std::size_t exact_products{0}; ///< Actual charged exact-term product visits.
    std::size_t peak_expansion_components{0}; ///< Peak number of simultaneously live stored score expansion components.
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Success requires all groups and pairs resolved.
    std::string message; ///< Explanation of incomplete numerical calculation.
    /// @return True when all group scores and covariance pairs are resolved in scaled units.
    bool complete() const noexcept {return status==NumericalStatus::success;}
};
/// @brief Estimate one-way CR0 or explicit CR1 clustered coefficient covariance.
/// @details Uses original finite Jacobian and fitted residuals in consistent row units,
/// arbitrary group labels and a full numerical column rank design. Group scores
/// retain exact represented signed products and tails. A numerical square-root
/// bread factor (QR/SVD) avoids forming normal equations. CR0 with a single cluster
/// is algebraic/descriptive only; CR1 requires n>p and more than one group.
/// Statistical interpretation requires an appropriate squared-loss fit, exogeneity,
/// moments and appropriate independence/asymptotics across clusters. No automatic
/// calibration or global nonlinear inference. Round-to-nearest binary64 required.
/// @param jacobian Finite nonempty n-by-p fitted residual Jacobian/design.
/// @param residual Finite residual vector aligned with rows.
/// @param groups Exactly n arbitrary group IDs; order need not be contiguous.
/// @param options Scaling, rank and resource limits.
/// @return Scaled covariance with physical entries where representable and work diagnostics.
/// @throws std::invalid_argument On invalid inputs, settings, CR1 degrees of freedom or rounding mode.
/// @throws std::length_error On required workspace outside the configured or addressable size limit.
ClusterSandwichResult estimate_cluster_sandwich_covariance(const Matrix& jacobian,const Vector& residual,
    const std::vector<std::size_t>& groups,const ClusterSandwichOptions& options={});
} // namespace control_library

#pragma once
/// @file
/// @brief One-sided scalar Gaussian chance-constraint mean tightening.
/// @ingroup cl_optimization

#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Classification of the finite binary64 admissible-mean set.
enum class GaussianChanceBoundStatus {
    finite_mean_bound, ///< At least one admissible finite represented mean.
    no_finite_mean    ///< Even -DBL_MAX violates the represented inequality.
};

/// @brief Tightest admissible finite represented upper mean and exact-search diagnostics.
struct GaussianChanceMeanBound {
    GaussianChanceBoundStatus status{GaussianChanceBoundStatus::no_finite_mean}; ///< Finite-mean domain status.
    double maximum_mean{std::numeric_limits<double>::quiet_NaN()}; ///< Largest admissible binary64 mean, or NaN if none.
    bool exact_boundary{}; ///< True when the returned value equals the exact real tightening for the represented data.
    std::size_t lattice_midpoints{}; ///< At most 64 finite-lattice midpoint decisions.
    std::size_t comparisons{}; ///< At most 67 original-operand comparisons, including final adjacency checks.
    /// @return True only if a finite admissible maximum mean was found.
    bool complete() const noexcept {return status==GaussianChanceBoundStatus::finite_mean_bound;}
};

/// @brief Test one represented scalar Gaussian upper chance-constraint margin.
/// @details For Y Gaussian with mean mu and variance v>0 and finite supplied
/// standardized quantile k>=0, the target confidence Phi(k) is equivalent to
/// mu+k*sqrt(v)<=b. Test this exact real inequality on the represented
/// operands without materializing either the square root or margin:
/// require mu<=b, then (b-mu)^2>=k^2*v. For v=0 a deterministic value lies
/// within the closed upper bound iff mu<=b. k=0 is the median case.
/// Caller chooses k (including any conservative conversion from a desired
/// confidence) and supplies a valid scalar distribution's moments. No
/// normal-quantile/CDF evaluation, model/variance estimation, joint or
/// multi-stage probability calculation, physical or safety certificate.
/// Exact signs concern the supplied finite binary64 data only, not errors
/// in earlier mean/variance/quantile modeling or numerical propagation.
/// Ordinary nontrapping nearest-even IEC 559 binary64 arithmetic, gradual
/// underflow and strict compiler arithmetic required; detected unsupported
/// modes throw. Successful environment probes restore standard sticky flags;
/// actual work may raise flags.
/// @param mean Finite scalar mean, in output units.
/// @param upper_limit Finite closed upper output bound b, same units.
/// @param variance Finite nonnegative variance v, squared output units.
/// @param quantile Finite nonnegative standardized quantile k.
/// @return True iff the represented scalar inequality holds.
/// @throws std::invalid_argument On invalid or nonfinite arguments.
/// @throws std::runtime_error On detected unsupported arithmetic.
bool gaussian_upper_chance_feasible(double mean,double upper_limit,double variance,double quantile);

/// @brief Find the greatest admissible finite represented scalar mean.
/// @details For the same one-sided Gaussian condition, every finite represented
/// mean no greater than the returned maximum_mean satisfies the represented
/// inequality; the next larger finite value (if one exists) violates it.
/// No outward-rounded tightening, even when b-k*sqrt(v) lies just below a
/// lattice number or the positive margin is below the smallest subnormal.
/// The bound is canonical +0 when numerically zero. If the exact real bound
/// lies below -DBL_MAX, report no_finite_mean (not infeasibility over all real
/// numbers). No materialization of a possibly unrepresentable intermediate.
/// For v=0 or k=0 the bound is exactly b. The deterministic and positive
/// variance cases use the same domain and modeling assumptions as
/// gaussian_upper_chance_feasible. Ordinary gradual nearest-even binary64
/// required; no physical, distributional or multi-step certificate.
/// @param upper_limit Finite closed upper scalar output bound b.
/// @param variance Finite nonnegative scalar variance v.
/// @param quantile Finite nonnegative standardized quantile k.
/// @return Exact finite-lattice upper mean or explicit no_finite_mean status.
/// @throws std::invalid_argument On invalid or nonfinite arguments.
/// @throws std::runtime_error On detected unsupported arithmetic or unresolved exact bracket.
GaussianChanceMeanBound gaussian_upper_chance_mean_bound(double upper_limit,double variance,double quantile);

} // namespace control_library

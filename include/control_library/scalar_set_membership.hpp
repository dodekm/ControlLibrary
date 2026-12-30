/// @file
/// @brief Streaming exact represented scalar bounded-error parameter set membership.
/// @ingroup cl_identification
#pragma once

#include <cstddef>
#include <optional>

namespace control_library {

/// @brief One closed interval of observations of a constant scalar affine parameter.
/// Every field must be finite and observed_lower<=observed_upper. Zero (including
/// signed zero) coefficient is permitted and constrains only the given intercept.
struct ScalarMembershipObservation {
    double coefficient{0.}; ///< a in observed_lower <= a*theta + intercept <= observed_upper.
    double intercept{0.}; ///< b, exact represented affine offset.
    double observed_lower{0.}; ///< Inclusive lower observed value.
    double observed_upper{0.}; ///< Inclusive upper observed value.
};

/// @brief Reason the real parameter set has become empty.
enum class ScalarMembershipConflict {
    none, ///< All supplied intervals have a common real parameter within the prior.
    constant_observation, ///< A zero-coefficient observation excludes its intercept.
    incompatible_bounds ///< The exact real lower bound exceeds the upper bound.
};

/// @brief Adjacent finite binary64 enclosure of one exact real parameter endpoint.
/// floor<=endpoint<=ceiling. If unequal, these are numerically distinct adjacent
/// finite values, and both inequalities are strict. Numeric zero is canonical +0.
struct ScalarMembershipEndpoint {
    double floor{0.}; ///< Greatest represented value not exceeding the real endpoint.
    double ceiling{0.}; ///< Least represented value not below the real endpoint.
    /// Zero-based observation which supplied the endpoint; no value means the original prior.
    /// Exact ties retain the original prior or earliest supplying observation.
    std::optional<std::size_t> source_observation;
};

/// @brief Closed finite binary64 parameter interval, on the numerically ordered lattice.
struct ScalarMembershipRepresentedInterval {
    double lower{0.}; ///< Least represented parameter satisfying all observations and prior.
    double upper{0.}; ///< Greatest represented parameter satisfying all observations and prior.
};

/// @brief Certified intersection snapshot on exact real represented input operands.
struct ScalarMembershipSnapshot {
    std::size_t observations{0}; ///< Count of valid observations consumed since reset.
    ScalarMembershipConflict conflict{ScalarMembershipConflict::none}; ///< First conflict, if any.
    std::optional<std::size_t> first_conflicting_observation; ///< Index at which the real set first became empty.
    /// Current exact real lower-bound enclosure; present exactly when real_feasible().
    std::optional<ScalarMembershipEndpoint> lower;
    /// Current exact real upper-bound enclosure; present exactly when real_feasible().
    std::optional<ScalarMembershipEndpoint> upper;
    /// All represented admissible parameters in one inclusive interval, if any.
    /// Absent for real inconsistency OR when a nonempty real interval contains no binary64 value.
    std::optional<ScalarMembershipRepresentedInterval> represented;
    /// Observation supplying the exact active lower bound (null means prior), retained
    /// at first real conflict for a bound-pair witness; for a constant conflict it is
    /// merely the last active lower bound.
    std::optional<std::size_t> active_lower_source;
    /// Observation supplying the exact active upper bound (null means prior), retained
    /// at first real conflict for a bound-pair witness; for a constant conflict it is
    /// merely the last active upper bound.
    std::optional<std::size_t> active_upper_source;
    /// Number of exact midpoint sign checks during lower-endpoint enclosure, at most 64.
    std::size_t lower_lattice_midpoints{0};
    /// Number of exact midpoint sign checks during upper-endpoint enclosure, at most 64.
    std::size_t upper_lattice_midpoints{0};
    /// @return True iff the exact real intersection is nonempty, even without a represented parameter.
    bool real_feasible() const noexcept {return conflict==ScalarMembershipConflict::none;}
};

/// @brief Committed streaming intersection update; no binary64 endpoint search is performed.
struct ScalarMembershipUpdate {
    std::size_t observation_index{0}; ///< Zero-based index of consumed valid observation.
    bool tightened_lower{false}; ///< Active exact real lower bound strictly increased on this observation.
    bool tightened_upper{false}; ///< Active exact real upper bound strictly decreased on this observation.
    ScalarMembershipConflict conflict{ScalarMembershipConflict::none}; ///< First conflict, persisting until reset.
    /// @return True iff the exact real parameter intersection remains nonempty.
    bool real_feasible() const noexcept {return conflict==ScalarMembershipConflict::none;}
};

/// @brief Constant-memory scalar bounded-error/set-membership parameter estimator.
/// @details Intersect a finite closed prior with every supplied closed affine
/// measurement strip l_i<=a_i*theta+b_i<=u_i. The unknown theta is one constant
/// REAL scalar, while every supplied binary64 coefficient denotes its exact
/// represented real value. The algorithm retains at most two exact rational
/// active bounds, never rounds them between observations, and uses signed sums
/// of original products for all comparisons (including zero-coefficient rows).
/// Valid zero-width intervals and singleton priors are allowed. A real-empty
/// result is absorbing until reset; later valid samples are counted but cannot
/// remove previous evidence. Invalid input or detected unsupported arithmetic
/// throws before mutating state. snapshot() is const and separately encloses the
/// real boundaries on the canonical-zero finite binary64 lattice. A nonempty
/// real interval with no represented feasible value is not a real contradiction.
///
/// This is exact only for the supplied scalar affine observation model and hard
/// bounds. The user must establish parameter constancy, model/measurement-error
/// coverage and prior validity. Neither full-rank identifiability, uncertainty
/// probabilities, robust stability, stochastic outlier rejection nor physical
/// model correctness follows. Tight intervals can be false when assumptions
/// fail, and interval widths are not confidence levels or Fisher information.
/// No internal forgetting, time weighting, state-dependent prediction,
/// multidimensional set approximation, or hidden relaxation is performed.
///
/// Requires ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, gradual
/// underflow under detected controls, and strict compiler arithmetic. Probe flags
/// are restored when successful; normal arithmetic may raise flags. No universal
/// detector claim for arbitrary implementation-specific floating environments.
/// No time stamps or sampling assumptions; each observe consumes one observation.
/// Plain copies retain independent state. Not internally synchronized.
class ScalarSetMembershipEstimator {
  public:
    /// @brief Initialize with a finite inclusive prior lower<=upper, including equality.
    /// @param prior_lower Finite inclusive lower bound of the real scalar prior.
    /// @param prior_upper Finite inclusive upper bound of the real scalar prior; must be >= prior_lower.
    /// @throws std::invalid_argument For nonfinite or unordered prior bounds.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    ScalarSetMembershipEstimator(double prior_lower,double prior_upper);
    /// @brief Intersect one observation, consuming it exactly once even if the set is already empty.
    /// @param observation Finite scalar affine coefficient, offset and ordered observed bounds.
    /// @return Update showing whether each active exact real boundary tightened and whether conflict exists.
    /// @throws std::invalid_argument For nonfinite or unordered observation bounds.
    /// @throws std::overflow_error If the observation count cannot be incremented.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    ScalarMembershipUpdate observe(const ScalarMembershipObservation& observation);
    /// @brief Replace prior and discard all observations; failure leaves the old state intact.
    /// @param prior_lower Finite inclusive lower bound of the real scalar prior.
    /// @param prior_upper Finite inclusive upper bound of the real scalar prior; must be >= prior_lower.
    /// @throws std::invalid_argument For nonfinite or unordered prior bounds.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset(double prior_lower,double prior_upper);
    /// @brief Certify active real boundaries and represented interval, without changing state.
    /// @return Exact classified intersection, adjacent endpoint enclosures and search diagnostics.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved bracket consistency.
    ScalarMembershipSnapshot snapshot() const;
    /// @return Number of valid observations consumed since initialization/reset.
    std::size_t observations() const noexcept {return observations_;}
    /// @return First exact real conflict reason, or none; no floating operation is performed.
    ScalarMembershipConflict conflict() const noexcept {return conflict_;}
  private:
    struct Bound {
        double first{0.},second{0.},denominator{1.}; // exact (first-second)/positive denominator
        std::optional<std::size_t> source;
    };
    static int compare(const Bound& a,const Bound& b);
    static int compare(const Bound& a,double b);
    ScalarMembershipEndpoint enclose(const Bound& bound,std::size_t& midpoint_count) const;
    double prior_lower_{0.},prior_upper_{0.};
    Bound lower_,upper_;
    std::size_t observations_{0};
    ScalarMembershipConflict conflict_{ScalarMembershipConflict::none};
    std::optional<std::size_t> first_conflict_;
};

} // namespace control_library

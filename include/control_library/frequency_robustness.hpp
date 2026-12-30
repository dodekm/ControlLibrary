/// @file
/// @brief Sampled return difference and negative-feedback robustness measures.
/// @ingroup cl_modeling

#pragma once

#include <control_library/analysis.hpp>

#include <limits>
#include <vector>

namespace control_library {

/// @brief Singular-value measures at one sampled frequency.
struct FrequencyRobustnessPoint {
    /// @brief Angular frequency in rad/s.
    double angular_frequency{0};
    /// @brief Smallest singular value of I + L.
    double return_difference_min{0};
    /// @brief Largest singular value of I + L.
    double return_difference_max{0};
    /// @brief Largest singular value of S = (I + L)^(-1).
    double sensitivity_max{std::numeric_limits<double>::infinity()};
    /// @brief Largest singular value of T = L (I + L)^(-1).
    double complementary_sensitivity_max{std::numeric_limits<double>::infinity()};
    /// @brief True when the return difference fails the numerical rank test.
    bool singular{false};
};

/// @brief A crossover interpolated between adjacent samples.
struct FrequencyCrossover {
    /// @brief Interpolated angular frequency in rad/s.
    double angular_frequency{0};
    /// @brief Phase margin in radians at a gain crossover, or gain margin as a linear factor at a
    /// phase crossover. Phase margin is the principal signed angle from -1 to the loop phase.
    double margin{0};
};

/// @brief Finite-grid robustness diagnostics for a square loop transfer matrix.
struct FrequencyRobustnessResult {
    /// @brief Measures in the same order as the supplied frequencies.
    std::vector<FrequencyRobustnessPoint> points;
    /// @brief Largest sampled sensitivity singular value, including infinity at singular points.
    double peak_sensitivity{0};
    /// @brief Largest sampled complementary sensitivity singular value.
    double peak_complementary_sensitivity{0};
    /// @brief Smallest sampled return-difference singular value.
    double minimum_return_difference{std::numeric_limits<double>::infinity()};
    /// @brief SISO unity-gain crossings. Empty for MIMO loops or absent crossings.
    std::vector<FrequencyCrossover> gain_crossovers;
    /// @brief SISO negative-real-axis crossings. Empty for MIMO loops or absent crossings.
    std::vector<FrequencyCrossover> phase_crossovers;
};

/// @brief Analyze sampled square loop gains under negative feedback.
///
/// Frequencies must be finite, nonnegative and strictly increasing. S and T use the output-loop
/// convention L supplied by the caller. Rectangular plant and controller responses can be
/// multiplied in the desired order before calling this function. Singular values depend on
/// channel scaling. A singular point reports infinite S and T peaks as an undefined inverse.
/// SISO crossings use linear interpolation of magnitude and locally unwrapped phase in frequency.
/// For a complex sample near unit magnitude, the exact represented sign of
/// |L|²-1 distinguishes a true unity endpoint from a rounded hypot of one.
/// Scaled magnitude gaps also preserve tiny strict interpolation brackets.
/// Intervals with a zero endpoint are skipped because both margin calculations require phase.
/// Constant intervals on a crossover level are omitted because the crossing is not unique.
/// The grid may miss crossings and peaks. These results do not establish closed-loop stability.
/// @param angular_frequencies Nonempty grid in rad/s.
/// @param loop_response One finite square complex loop matrix per grid point.
/// @param relative_singular_tolerance Nonnegative multiplier of 1 + ||L||_F for the
/// return-difference rank test. A negative value selects epsilon times the channel count.
/// For a real scalar loop, ambiguous rounded comparisons are resolved using
/// the exact represented inequality |1+L| <= tolerance*(1+|L|); equality is
/// still singular. Complex scalar and MIMO measures retain their numerical tests.
/// @return Sampled measures and SISO crossover estimates.
/// @throws std::invalid_argument If the grid, matrices or tolerance are invalid.
/// @throws std::overflow_error If a required numerical result cannot be represented.
FrequencyRobustnessResult analyze_frequency_robustness(
    const Vector& angular_frequencies, const std::vector<ComplexMatrix>& loop_response,
    double relative_singular_tolerance = -1.0);

/// @brief Evaluate and analyze a continuous square loop model.
/// @param loop Continuous loop state-space model.
/// @param angular_frequencies Strictly increasing nonnegative frequencies in rad/s.
/// @param relative_singular_tolerance Rank threshold multiplier as in the sampled overload.
/// @return Sampled robustness diagnostics.
/// @throws std::invalid_argument If the grid or model dimensions are invalid.
/// @throws std::runtime_error If a model frequency response cannot be evaluated.
FrequencyRobustnessResult analyze_frequency_robustness(
    const ContinuousStateSpace& loop, const Vector& angular_frequencies,
    double relative_singular_tolerance = -1.0);

/// @brief Evaluate and analyze a discrete square loop model.
/// @param loop Discrete loop state-space model with sample period Ts.
/// @param angular_frequencies Strictly increasing frequencies in [0, pi/Ts] in rad/s.
/// @param relative_singular_tolerance Rank threshold multiplier as in the sampled overload.
/// @return Sampled robustness diagnostics.
/// @throws std::invalid_argument If the grid or model dimensions are invalid.
/// @throws std::runtime_error If a model frequency response cannot be evaluated.
FrequencyRobustnessResult analyze_frequency_robustness(
    const DiscreteStateSpace& loop, const Vector& angular_frequencies,
    double relative_singular_tolerance = -1.0);

/// Where a stable norm-bounded perturbation is inserted in the nominal negative-feedback loop.
enum class LoopPerturbation {
    additive, ///< L + Delta uses the sensitivity S.
    output_multiplicative ///< (I + Delta)*L uses the complementary sensitivity T.
};

/// All-frequency small-gain certificate for the modeled loop realization.
struct LoopRobustnessCertificate {
    NumericalStatus status{NumericalStatus::tolerance_not_met}; ///< Result of the well-posedness and storage checks.
    double perturbation_radius{}; ///< Certified radius for a strict perturbation norm bound.
    double minimum_scaled_eigenvalue{}; ///< Smallest normalized slack over the verified inequalities.
    /// @return True when the loop and the selected uncertainty channel were certified.
    bool complete() const noexcept { return status == NumericalStatus::success; }
};

/// Verify an all-frequency robustness radius for a continuous negative-feedback loop.
/// @details Checks well-posedness and a strict bounded-real inequality for S or T on the
/// nominal closed-loop realization. The supplied storage uses the states of the loop model.
/// Small gain guarantees stability for stable perturbations with induced L2 norm strictly
/// below the reported radius. Include internal states of interconnected components in the
/// loop realization when they must be certified.
/// Severe feedback cancellation may require exact represented realization/solve checks;
/// unresolved cancellation returns numerical_failure and no radius.
/// @param loop Square continuous loop transfer realization L.
/// @param storage Candidate symmetric positive definite quadratic storage.
/// @param gain_bound Strict positive bound to test for S or T.
/// @param perturbation Additive or output-multiplicative uncertainty.
/// @return Verified radius and diagnostic slack if successful, or a zero radius on failure.
/// @throws std::invalid_argument If the loop, storage dimensions, or gain bound are invalid.
LoopRobustnessCertificate certify_loop_robustness(
    const ContinuousStateSpace& loop, const Matrix& storage, double gain_bound,
    LoopPerturbation perturbation = LoopPerturbation::additive);

/// Verify an all-frequency robustness radius for a discrete negative-feedback loop.
/// @details Severe feedback cancellation uses the same conservative checks as the continuous overload.
/// @param loop Square discrete loop transfer realization L.
/// @param storage Candidate symmetric positive definite quadratic storage in loop coordinates.
/// @param gain_bound Strict positive bound to test for the induced l2 gain of S or T.
/// @param perturbation Additive or output-multiplicative uncertainty.
/// @return Verified radius for stable perturbations with norm strictly below it, or a zero radius on failure.
/// @throws std::invalid_argument If the loop, storage dimensions, or gain bound are invalid.
LoopRobustnessCertificate certify_loop_robustness(
    const DiscreteStateSpace& loop, const Matrix& storage, double gain_bound,
    LoopPerturbation perturbation = LoopPerturbation::additive);

}


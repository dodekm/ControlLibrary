/// @file
/// @brief Derivative-free unconstrained local simplex optimization.
/// @ingroup cl_optimization

#pragma once

#include <control_library/types.hpp>

#include <cstddef>
#include <functional>
#include <limits>

namespace control_library {

/// @brief Initial simplex scale and termination settings for Nelder-Mead.
/// @ingroup cl_optimization
struct NelderMeadOptions {
    /// Positive coordinate step magnitudes. Empty selects 0.05*max(1,|initial|)
    /// componentwise. The solver uses these as its internal coordinate scales.
    Vector initial_steps;
    /// Maximum simplex distance from its best vertex, measured in units of
    /// initial_steps with the infinity norm.
    double simplex_tolerance{1e-8};
    /// Maximum absolute objective spread between the best and worst vertices.
    double objective_tolerance{1e-10};
    /// Maximum number of objective calls, including the initial simplex.
    std::size_t maximum_evaluations{2000};
};

/// @brief Best sampled parameters and local simplex diagnostics.
/// @ingroup cl_optimization
struct NelderMeadResult {
    /// Best finite sample, or an empty vector if no sample was finite.
    Vector solution;
    /// Objective value of solution.
    double objective{std::numeric_limits<double>::infinity()};
    /// Normalized infinity-norm diameter about the best vertex of the
    /// last complete simplex. Infinity indicates no complete simplex.
    double simplex_diameter{std::numeric_limits<double>::infinity()};
    /// Objective spread of the last complete simplex.
    double objective_spread{std::numeric_limits<double>::infinity()};
    /// Local simplex convergence, evaluation-budget exhaustion, stalling,
    /// or numerical failure.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Number of calls to the objective, including rejected nonfinite calls.
    std::size_t evaluations{0};
    /// Number of completed simplex transformations.
    std::size_t iterations{0};

    /// @return True if both simplex and objective spread tolerances were met.
    /// This is a local stopping heuristic, not a proof of stationarity.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Minimize a deterministic, derivative-free scalar objective in R^n.
/// @details Classical reflection, expansion, contraction and shrink steps use
/// coordinates scaled by initial_steps. The supplied initial simplex uses
/// one coordinate direction per vertex. If the positive initial vertex is
/// nonfinite, one distinct representable opposite direction may be tried
/// within the objective-call budget. A nonfinite starting-point objective or
/// incomplete initial simplex or shrink owing to nonfinite values returns numerical_failure;
/// nonfinite reflection, expansion or contraction trials may be rejected in
/// favor of a finite contraction or shrink. Exceptions from the callback
/// propagate. Objective calls and geometry are bounded by the reported
/// evaluation budget. Convergence is local; in particular a collapsed
/// simplex does not establish a global or first-order optimality guarantee.
/// @param objective Deterministic finite scalar objective at valid points.
/// @param initial Finite nonempty initial decision vector.
/// @param options Initial simplex scales and termination criteria.
/// @return Best available sample and diagnostics; check status before use.
/// @throws std::invalid_argument If the problem or options are malformed.
/// @ingroup cl_optimization
NelderMeadResult solve_nelder_mead(const std::function<double(const Vector&)>& objective,
                                  const Vector& initial, const NelderMeadOptions& options = {});

} // namespace control_library

/// @file
/// @brief Spectral projected-gradient minimization of smooth functions over a box.
/// @ingroup cl_optimization
#pragma once

#include <control_library/nonlinear_program.hpp>

#include <cstddef>
#include <limits>

namespace control_library {

/// @brief Step, stopping, and line-search settings for spectral projected gradient.
/// @ingroup cl_optimization
struct SpectralProjectedGradientOptions {
    /// Maximum accepted iterations (zero checks the projected initial point).
    std::size_t maximum_iterations{1000};
    /// Maximum combined value/gradient calls, including the initial point.
    std::size_t maximum_evaluations{6000};
    /// Maximum projected-target and segment-trial attempts per accepted update.
    std::size_t maximum_line_search_trials{64};
    /// Absolute original-coordinate infinity-norm KKT stationarity tolerance.
    double stationarity_tolerance{1e-8};
    /// Positive initial projection step, within the configured step interval.
    double initial_step{1.};
    /// Smallest positive projection scale and spectral estimate.
    double minimum_step{1e-20};
    /// Largest finite projection scale and spectral estimate.
    double maximum_step{1e20};
    /// Sufficient-decrease fraction strictly between zero and one.
    double armijo_coefficient{1e-4};
    /// One is monotone Armijo; larger values use the maximum of this many
    /// recent accepted objective values for a nonmonotone sufficient decrease.
    std::size_t nonmonotone_window{1};
    /// Alternate safeguarded Barzilai-Borwein steps after accepted iterates.
    /// False starts each iteration from initial_step, with the same line search.
    bool use_spectral_step{true};
    /// Optional positive finite diagonal inverse-curvature scale. Empty is
    /// the identity. Bounds and stationarity are always in original units.
    Vector inverse_hessian_diagonal;
};

/// @brief Last accepted feasible point and original-coordinate KKT diagnostics.
/// @ingroup cl_optimization
struct SpectralProjectedGradientResult {
    /// Last accepted feasible decision; the projected initial point if invalid.
    Vector solution;
    /// Actual objective gradient at the last accepted point, if evaluated.
    Vector gradient;
    /// Nonnegative lower/upper multipliers, with gradient-lower+upper=0 at KKT.
    Vector lower_multipliers;
    /// Nonnegative upper-bound multipliers.
    Vector upper_multipliers;
    /// Actual objective value at the last accepted point, if evaluated.
    double objective{std::numeric_limits<double>::quiet_NaN()};
    /// Original-coordinate infinity norm of gradient-lower+upper.
    double stationarity_residual{std::numeric_limits<double>::infinity()};
    /// Success, budget exhaustion, stalling, or numerical failure.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Accepted projected updates after the initial point.
    std::size_t iterations{0};
    /// Combined callback calls including rejected evaluations.
    std::size_t evaluations{0};
    /// Number of accepted finite spectral step estimates.
    std::size_t spectral_updates{0};
    /// Number of unsuitable secant pairs skipped when spectral mode is enabled.
    std::size_t skipped_spectral_updates{0};

    /// @return True only when the original-coordinate KKT test was satisfied.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Minimize a smooth real scalar objective subject to lower <= x <= upper.
/// @details Empty bound vectors indicate an absent side; finite equal bounds
/// fix a coordinate, and individual infinities may omit bounds. The initial
/// point is projected before the first callback. Every trial is feasible in
/// the supplied box. Projected steps and spectral scaling are safeguarded
/// by a sufficient-decrease line search on the feasible segment.
/// Success requires an original-coordinate KKT stationarity certificate;
/// a small or rounded-zero projected displacement does not indicate success.
/// This is a local first-order method, not a global nonconvex optimizer.
/// Callback std::domain_error, NonfiniteEvaluation (including from Jacobian
/// helpers), and nonfinite values/gradients reject a trial. Other callback
/// exceptions propagate. Wrong gradient shapes throw.
/// @param objective Deterministic differentiable objective and gradient callback.
/// @param initial Finite nonempty initial decision vector, projected into the box.
/// @param lower Lower limits (empty or negative infinity for an absent limit).
/// @param upper Upper limits (empty or positive infinity for an absent limit).
/// @param options Accuracy, scaling, spectral and line-search settings.
/// @return Last accepted feasible point and diagnostics. Inspect status before use.
/// @throws std::invalid_argument For invalid dimensions, bounds, or options.
/// @ingroup cl_optimization
SpectralProjectedGradientResult solve_spectral_projected_gradient(
    const std::function<ObjectiveEvaluation(const Vector&)>& objective,
    const Vector& initial, const Vector& lower, const Vector& upper,
    const SpectralProjectedGradientOptions& options = {});

} // namespace control_library

/// @file
/// @brief Causal scalar hard-bounded affine interval state estimation.
/// @ingroup cl_estimation
#pragma once

#include <cstddef>
#include <optional>

namespace control_library {

/// @brief Finite closed scalar real interval; both bounds are inclusive.
struct ScalarStateInterval {
    double lower{0.}; ///< Finite lower bound.
    double upper{0.}; ///< Finite upper bound, not below the lower bound.
};

/// @brief Known sampled scalar affine process and hard error bounds.
/// At a step, x_next=a*x+b*u+w, followed by optional y=c*x_next+v.
/// The user supplies a known finite input u; w and v lie in the stated intervals.
struct ScalarIntervalModel {
    double a{1.}; ///< Finite state-transition coefficient.
    double b{1.}; ///< Finite known-input coefficient.
    double c{1.}; ///< Finite output coefficient, including zero.
    ScalarStateInterval process_error; ///< Finite inclusive interval for each additive process error w.
    ScalarStateInterval measurement_error; ///< Finite inclusive interval for each additive measurement error v.
};

/// @brief Exact classification of one step from the stored represented outer prior.
enum class ScalarIntervalStatus {
    enclosed, ///< Nonempty exact one-step real interval with a finite represented outer enclosure.
    inconsistent, ///< Exact real one-step intersection is empty, or already latched empty.
    no_finite_enclosure ///< Nonempty real interval extends beyond the finite binary64 endpoints; no step is committed.
};

/// @brief One-step prediction and optional measurement intersection result.
struct ScalarIntervalUpdate {
    std::size_t sample_index{0}; ///< Index of the new transition, before any advancement.
    ScalarIntervalStatus status{ScalarIntervalStatus::enclosed}; ///< Exact status relative to the stored prior enclosure.
    bool advanced{false}; ///< True only for a successful step() that consumed this transition (never preview()).
    bool previously_inconsistent{false}; ///< Prior was already latched inconsistent; this valid transition does not restore feasibility.
    bool measurement_used{false}; ///< A measurement was supplied and evaluated for a non-latched prior.
    bool tightened_lower{false}; ///< Measurement intersection strictly raised the exact predicted lower bound (nonzero c only).
    bool tightened_upper{false}; ///< Measurement intersection strictly lowered the exact predicted upper bound (nonzero c only).
    /// Minimal finite binary64 outer interval enclosing the exact one-step real intersection, if status is enclosed.
    std::optional<ScalarStateInterval> enclosure;
    /// All finite represented points in the exact one-step real intersection, if nonempty and status is enclosed.
    /// Absence here is not a real contradiction and need not imply absence of a consistent real trajectory.
    std::optional<ScalarStateInterval> represented_points;
    std::size_t lower_lattice_midpoints{0}; ///< Exact finite-lattice midpoint comparisons for the lower endpoint, at most 64.
    std::size_t upper_lattice_midpoints{0}; ///< Exact finite-lattice midpoint comparisons for the upper endpoint, at most 64.
};

/// @brief Constant-memory scalar sampled interval state estimator with outward-rounded set propagation.
/// @details Uses the finite represented interval [L,U] for the current state,
/// the known model x_next=a*x+b*u+w, and optionally y=c*x_next+v. For each step,
/// form the exact real predicted interval from the preceding stored outer interval
/// and process disturbance bounds. If a measurement is supplied, intersect this
/// interval with its exact real feasible strip (or constant-row test for c=0).
/// All coefficients/measurements/noise/interval endpoints denote the ORIGINAL
/// represented binary64 real values; exact signed product sums compare original
/// bound numerators by positive denominators without intermediate rounding.
/// Detect exact empty intersection before computing any display endpoint. A
/// nonempty interval is enclosed by directed finite lattice endpoints, not nearest
/// rounding. A finite represented subset is reported separately when present.
/// Nonempty real intervals without finite-lattice points are valid results.
///
/// On success step() stores the outer enclosure and advances the sample count.
/// Hence each computed set is exact relative to its represented preceding outer
/// interval, but accumulated outward relaxation can admit inconsistent histories.
/// Under the stated finite exact model, true prior inclusion and hard error
/// coverage, induction gives a conservative enclosure of all possible real states.
/// A detected real contradiction thus rules out a trajectory under those stated
/// assumptions; nonempty output does NOT prove a full-history feasible trajectory.
/// A real-empty result latches until reset; later finite valid steps are counted,
/// but ignored for inference. If the exact final nonempty interval extends beyond
/// finite binary64, return no_finite_enclosure and leave stored state/index intact;
/// a measurement may bring an otherwise unrepresentable prediction into range.
/// No implicit time skipping, saturation, process model identification, parameter
/// drift inference, statistical confidence, disturbance probability, physical
/// stability, safety, or plant guarantee is implied. Verify modeling error bounds,
/// synchronization and intended use independently. This is not a constant-parameter
/// intersection, Kalman filter, moving horizon estimator, or multidimensional
/// interval approximation. No process hardware or clinical decision is inferred.
///
/// Initialization, preview/step and reset require ordinary nontrapping IEC 559
/// binary64 layout, FE_TONEAREST, detected gradual underflow and strict compiler
/// arithmetic. Detected unsupported environment or invalid data throws before state
/// changes. Probe flags are restored on successful flag handling; normal exact
/// arithmetic may raise flags. No universal detection claim for arbitrary floating
/// controls. Numeric interval zero is canonical +0. Fixed storage and bounded
/// lattice work; copies are independent, no internal synchronization.
class ScalarIntervalStateEstimator {
  public:
    /// @brief Initialize a finite outer state prior at time index zero.
    /// @param prior Finite inclusive outer interval for the initial real state.
    /// @param model Finite fixed coefficients and ordered finite hard error intervals.
    /// @throws std::invalid_argument On invalid prior or model.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    ScalarIntervalStateEstimator(const ScalarStateInterval& prior,const ScalarIntervalModel& model);
    /// @brief Evaluate the next transition without committing its interval or sample count.
    /// @param input Known finite scalar u for x_next=a*x+b*u+w.
    /// @param measurement Optional finite y at the NEXT state, after the transition.
    /// @return Exact classified one-step intersection and finite enclosure diagnostics when available.
    /// @throws std::invalid_argument On nonfinite input or supplied measurement.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved exact bracket.
    ScalarIntervalUpdate preview(double input,std::optional<double> measurement=std::nullopt) const;
    /// @brief Evaluate then commit an enclosed or inconsistent valid transition exactly once.
    /// @param input Known finite scalar u for x_next=a*x+b*u+w.
    /// @param measurement Optional finite y at the NEXT state, after the transition.
    /// @return Classified update, with advanced=false on finite-enclosure range refusal.
    /// @throws std::invalid_argument On nonfinite input or supplied measurement.
    /// @throws std::overflow_error If sample count cannot be incremented.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved exact bracket.
    ScalarIntervalUpdate step(double input,std::optional<double> measurement=std::nullopt);
    /// @brief Replace prior, clear any contradiction, and reset transition count at fixed model.
    /// @param prior Finite inclusive outer interval for the new initial state.
    /// @throws std::invalid_argument On nonfinite or unordered prior bounds.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset(const ScalarStateInterval& prior);
    /// @return Stored represented outer state interval, absent if latched inconsistent.
    std::optional<ScalarStateInterval> interval() const noexcept {return interval_;}
    /// @return Completed transitions since initialization/reset; range refusals not consumed.
    std::size_t sample_index() const noexcept {return sample_index_;}
    /// @return Index of first committed real contradiction, absent until one occurs or after reset.
    std::optional<std::size_t> first_conflicting_step() const noexcept {return first_conflict_;}
    /// @return Fixed model as supplied, including asymmetric hard error bounds.
    ScalarIntervalModel model() const noexcept {return model_;}
  private:
    ScalarIntervalModel model_;
    std::optional<ScalarStateInterval> interval_;
    std::size_t sample_index_{0};
    std::optional<std::size_t> first_conflict_;
};

} // namespace control_library

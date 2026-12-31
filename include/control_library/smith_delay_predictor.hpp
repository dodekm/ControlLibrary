/// @file
/// @brief Sampled strictly proper SISO Smith output-delay predictor.
/// @ingroup cl_control
#pragma once

#include <control_library/modeling.hpp>
#include <cstddef>

namespace control_library {

/// @brief Integer sampled output delay and input size limits.
struct SmithDelayPredictorOptions {
    /// Number of complete sample intervals of nominal output delay; zero is allowed.
    std::size_t delay_samples{0};
    /// Maximum permitted nominal state dimension.
    std::size_t maximum_state_dimension{1024};
    /// Maximum permitted entries in the nominal square state transition matrix.
    std::size_t maximum_state_matrix_entries{1024U*1024U};
    /// Maximum permitted stored delayed nominal output samples.
    std::size_t maximum_delay_samples{1024U*1024U};
};

/// @brief Pointwise Smith feedback signal and diagnostic model outputs.
struct SmithDelayFeedback {
    /// Index of the current sampled model state; starts at zero after initialization/reset.
    std::size_t sample_index{0};
    /// Supplied finite measured delayed output.
    double measurement{0.};
    /// Finite represented nominal output at the current sample.
    double nominal_current{0.};
    /// Finite represented nominal output delayed by the configured integer sample count.
    double nominal_delayed{0.};
    /// Rounded measurement minus delayed nominal output. May be infinite even
    /// when the corrected feedback is finite; diagnostic only.
    double model_discrepancy{0.};
    /// Corrected feedback: one final nearest rounding of the exact signed sum
    /// measurement + nominal_current - nominal_delayed of represented values.
    /// At zero delay this is the supplied measurement unchanged.
    double feedback_measurement{0.};
};

/// @brief Stateful sampled Smith predictor for a supplied strictly proper nominal SISO model.
/// @details Model x_m[k+1]=A*x_m[k]+B*u_applied[k], y_m[k]=C*x_m[k], D=0.
/// Integer output delay d means the delayed nominal sample at k is y_m[k-d].
/// Call feedback() at the current sample, use the result in a separate controller,
/// then advance() once with the input actually applied over the next interval
/// (after any caller-controlled rate/magnitude/saturation handling). This avoids
/// direct-feedthrough algebraic loops and ambiguous previous-input chronology.
/// Multiple feedback() reads do not advance memory or consume history. No
/// timestamps, fractional-delay interpolation, controller gains, time-delay
/// identification or synchronization are synthesized by this object.
///
/// Internally, each state row and nominal output uses exact signed products
/// of the original represented coefficients and operands followed by one
/// nearest-even binary64 rounding; nominal outputs stored in the history are
/// those represented values. This is a per-update represented recurrence, not
/// exact-real simulation across arbitrarily many steps. feedback() similarly
/// uses the exact signed sum of the three represented scalar outputs, before one
/// final rounding; a large rounded discrepancy cannot corrupt finite feedback.
/// Unrepresentable retained state, nominal output or required corrected output
/// throws. Failed advance/reset preserves all observable predictor memory.
///
/// For a matching nominal sampled model, applied-input sequence and consistent
/// initial state/history, a measurement equal to that represented delayed nominal
/// output yields the represented undelayed nominal feedback. With disturbance,
/// sensor noise, parameter/delay mismatch or inconsistent history, the model
/// discrepancy enters the corrected feedback; the predictor does not turn it
/// into an actual delay-free measurement. No stability, performance, robustness,
/// actuator-safety, clinical/hardware or sampled commissioning guarantee follows.
/// All timing, model suitability and the external controller are caller choices.
///
/// Requires ordinary nontrapping IEC 559 binary64 arithmetic, nearest rounding,
/// gradual underflow and strict compiler floating-point semantics. Detected
/// unsupported environments throw without changing predictor memory; no mode is
/// forced. A guard restores standard probe flags when successful, but ordinary
/// numerical work can raise flags. No universal detection claim for arbitrary
/// implementation-specific modes. Not internally synchronized; ordinary copies
/// hold independent states. Moved-from objects are not usable for prediction.
class SmithDelayPredictor {
  public:
    /// @brief Initialize with explicit chronological history y_m[-d],...,y_m[-1].
    /// @param nominal Finite discrete strictly proper SISO model, n>0,
    /// square A, n-by-1 B, 1-by-n C, 1-by-1 D exactly zero, positive period.
    /// @param initial_state Finite nominal state at sample zero.
    /// @param nominal_history Exactly d finite prior nominal output samples,
    /// oldest first; empty for zero delay. Caller establishes consistency with nominal prehistory.
    /// @param options Delay length and model/history size caps; checked before copying model data.
    /// @throws std::invalid_argument On invalid dimensions, values, nominal sample time or D.
    /// @throws std::length_error If configured caps or index representation are exceeded.
    /// @throws std::overflow_error If the initial nominal output cannot be represented.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    SmithDelayPredictor(const DiscreteStateSpace& nominal,const Vector& initial_state,
                        const Vector& nominal_history,const SmithDelayPredictorOptions& options={});

    /// @brief Initialize with every prior nominal output assumed equal to y_m[0].
    /// Explicit constant-prehistory convention, not a reconstruction of past model states.
    /// Same model, caps, arithmetic and range requirements as the explicit-history constructor.
    /// @param nominal Finite discrete strictly proper SISO model with positive sample period.
    /// @param initial_state Finite nominal state at sample zero.
    /// @param options Delay length and model/history size caps.
    /// @return Predictor at sample zero with the specified constant nominal output history.
    static SmithDelayPredictor constant_prehistory(const DiscreteStateSpace& nominal,
                        const Vector& initial_state,const SmithDelayPredictorOptions& options={});

    /// @brief Evaluate corrected feedback from a finite measured output without changing memory.
    /// @param measured_output Finite measured delayed output at the current sample.
    /// @throws std::invalid_argument If the measurement is not finite.
    /// @throws std::overflow_error If the corrected feedback cannot be represented.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    /// @return Current-sample prediction and compensated scalar feedback.
    SmithDelayFeedback feedback(double measured_output) const;

    /// @brief Commit one nominal model transition with the actual applied finite input.
    /// The current nominal output is appended to the delay history; next state and
    /// its nominal output are checked before either state or history is committed.
    /// A finite candidate state with an unrepresentable nominal output is rejected.
    /// @param applied_input Finite input actually applied over the next sample interval.
    /// @throws std::invalid_argument If the applied input is nonfinite.
    /// @throws std::overflow_error On sample-index, next-state or next-output range failure.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void advance(double applied_input);

    /// @brief Reset sample index, nominal state and explicit chronological output history.
    /// Same initial-state/history requirements as construction. Failure is transactional.
    /// @param initial_state Finite nominal state at the new sample zero.
    /// @param nominal_history Exactly delay_samples() finite previous nominal outputs, oldest first; empty at zero delay.
    void reset(const Vector& initial_state,const Vector& nominal_history);
    /// @brief Reset to the new state and a constant nominal-output prehistory assumption.
    /// Same initial-state requirements as construction. Failure is transactional.
    /// @param initial_state Finite nominal state at the new sample zero; its nominal output fills the prehistory.
    void reset_constant_prehistory(const Vector& initial_state);

    /// @return Borrow the represented current nominal state.
    const Vector& nominal_state() const noexcept {return state_;}
    /// @return Number of completed sample transitions since initialization/reset.
    std::size_t sample_index() const noexcept {return sample_index_;}
    /// @return Configured integer number of delayed output samples.
    std::size_t delay_samples() const noexcept {return delay_;}
    /// @return Sampling period of the supplied nominal model in seconds.
    double sample_time() const noexcept {return sample_time_;}
    /// @return Finite represented nominal output at the current state.
    double nominal_output() const noexcept {return current_output_;}

  private:
    struct ConstantHistoryTag {};
    SmithDelayPredictor(const DiscreteStateSpace& nominal,const Vector& initial_state,
                         const SmithDelayPredictorOptions& options,ConstantHistoryTag);
    void initialize(const DiscreteStateSpace& nominal,const Vector& initial_state,
                    const Vector* history,const SmithDelayPredictorOptions& options);
    void reset_impl(const Vector& initial_state,const Vector* history);
    void require_ready() const;
    double output_of(const Vector& state) const;
    Matrix A_;
    Vector B_,C_,state_,workspace_,history_;
    std::size_t delay_{0},cursor_{0},sample_index_{0};
    double sample_time_{0.},current_output_{0.};
};

} // namespace control_library

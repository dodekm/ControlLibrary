#pragma once

/** @file
 *  @brief Sampled feedback around a continuous nonlinear plant.
 *  @ingroup cl_simulation
 */

#include <control_library/modeling.hpp>
#include <cstddef>
#include <functional>
#include <vector>

namespace control_library {

/// Callbacks for an estimator whose state is maintained by the caller.
struct SampledEstimator {
    /// At sample k, return the corrected estimate using the measurement and preceding input.
    std::function<Vector(const Vector& measurement, const Vector& measurement_input)> correct;
    /// Predict to sample k+1 using the control applied over the interval.
    std::function<void(const Vector& applied_input)> predict;
};

/// Control law evaluated at the sample time with the current state estimate.
using SampledControl = std::function<Vector(double time, const Vector& state_estimate)>;
/// Additive output noise as a function of the zero-based sample index.
using MeasurementNoise = std::function<Vector(std::size_t sample)>;

/// Signal record at one feedback sample.
struct FeedbackSample {
    /// Time of measurement in seconds, relative to the start.
    double time;
    /// Plant state before propagation.
    Vector state;
    /// Plant measurement including supplied noise.
    Vector measurement;
    /// Corrected estimate or full plant state.
    Vector estimate;
    /// Input computed for the interval that begins at this sample.
    Vector input;
};

/// Sequence of feedback samples and the separate terminal plant state.
struct FeedbackTrajectory {
    /// Recorded control intervals in chronological order.
    std::vector<FeedbackSample> samples;
    /// Plant state after the last interval.
    Vector final_state;
    /// Terminal time in seconds.
    double final_time;
};

/** @brief Simulate measurement, correction, control, held-input RK4, and prediction.
 *  @param plant Autonomous continuous plant.
 *  @param initial_state Plant state at time zero.
 *  @param sample_time Finite positive duration of each interval in seconds.
 *  @param sample_count Number of measurement and control intervals.
 *  @param control Required callback for the input at each sample.
 *  @param estimator Correction and prediction callbacks. Supply both, or leave both
 *                   empty for full-state feedback.
 *  @param noise Optional additive output noise callback.
 *  @param preceding_input Input used by the first measurement. An empty vector selects zero.
 *  @return Sample records followed by a separate terminal state and time.
 */
FeedbackTrajectory simulate_sampled(const NonlinearContinuousSystem& plant,
                                    const Vector& initial_state, double sample_time,
                                    std::size_t sample_count, const SampledControl& control,
                                    const SampledEstimator& estimator = {},
                                    const MeasurementNoise& noise = {},
                                    const Vector& preceding_input = {});

} // namespace control_library

#include <control_library/simulation.hpp>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void require_vector(const Vector& vector, Eigen::Index size, const char* message) {
    if (vector.size() != size || !vector.allFinite()) {
        throw std::invalid_argument(message);
    }
}

} // namespace

FeedbackTrajectory simulate_sampled(const NonlinearContinuousSystem& plant,
                                    const Vector& initial_state, double sample_time,
                                    std::size_t sample_count, const SampledControl& control,
                                    const SampledEstimator& estimator,
                                    const MeasurementNoise& noise, const Vector& preceding_input) {
    plant.validate();
    require_vector(initial_state, plant.state_dimension, "Invalid sampled initial state");
    const double final_time = sample_time * static_cast<double>(sample_count);
    if (!control || !std::isfinite(sample_time) || sample_time <= 0 || !std::isfinite(final_time) ||
        static_cast<bool>(estimator.correct) != static_cast<bool>(estimator.predict)) {
        throw std::invalid_argument("Invalid controller, estimator pair or sampling interval");
    }
    Vector zero_input;
    const Vector* initial_input = &preceding_input;
    if (preceding_input.size() == 0) {
        zero_input = Vector::Zero(plant.input_dimension);
        initial_input = &zero_input;
    }
    require_vector(*initial_input, plant.input_dimension, "Invalid preceding actuator input");
    Vector state = initial_state;
    FeedbackTrajectory result{{}, {}, final_time};
    result.samples.reserve(sample_count);
    for (std::size_t k = 0; k < sample_count; ++k) {
        const double time = sample_time * static_cast<double>(k);
        const Vector& previous_input = k == 0 ? *initial_input : result.samples.back().input;
        Vector measurement = plant.h ? plant.h(state, previous_input) : Vector{};
        require_vector(measurement, plant.output_dimension, "Invalid plant measurement");
        if (noise) {
            const Vector disturbance = noise(k);
            require_vector(disturbance, plant.output_dimension, "Invalid measurement noise");
            measurement += disturbance;
            require_vector(measurement, plant.output_dimension, "Nonfinite perturbed measurement");
        }
        Vector estimate = estimator.correct ? estimator.correct(measurement, previous_input) : state;
        require_vector(estimate, plant.state_dimension, "Invalid state estimate");
        Vector input = control(time, estimate);
        require_vector(input, plant.input_dimension, "Invalid controller input");
        Vector next = rk4_step(plant, state, input, sample_time);
        if (estimator.predict) {
            estimator.predict(input);
        }
        result.samples.push_back({time, std::move(state), std::move(measurement),
                                  std::move(estimate), std::move(input)});
        state = std::move(next);
    }
    result.final_state = std::move(state);
    return result;
}

} // namespace control_library

/// @file
/// @brief Series, parallel and negative feedback connections of linear state-space models.
/// @ingroup cl_modeling

#pragma once

#include <control_library/modeling.hpp>

namespace control_library {

/// @brief Connect the first continuous model's output to the second model's input.
/// @param first Upstream model.
/// @param second Downstream model with input dimension equal to the first model's output dimension.
/// @return Series model from the first input to the second output with states ordered [first,
/// second].
/// @throws std::invalid_argument If a model or the connection is invalid.
ContinuousStateSpace cascade(const ContinuousStateSpace& first, const ContinuousStateSpace& second);
/// @brief Form a series connection at a common sample time.
/// @param first Upstream discrete model.
/// @param second Downstream discrete model with input dimension equal to the first model's output
/// dimension.
/// @return Series model from the first input to the second output with states ordered [first,
/// second].
/// @throws std::invalid_argument If a model or the connection is invalid or sample times are
/// incompatible.
DiscreteStateSpace cascade(const DiscreteStateSpace& first, const DiscreteStateSpace& second);

/// @brief Feed both continuous-time models from the same input and sum their outputs.
/// @param first First model.
/// @param second Second model with matching input and output dimensions.
/// @return Parallel model with states ordered [first, second].
/// @throws std::invalid_argument If either model or the connection is invalid.
ContinuousStateSpace parallel_sum(const ContinuousStateSpace& first,
                                  const ContinuousStateSpace& second);
/// @brief Feed both discrete-time models from the same input and sum their outputs.
/// @param first First model.
/// @param second Second model with matching input and output dimensions. Sample times must be
/// compatible.
/// @return Parallel model with states ordered [first, second].
/// @throws std::invalid_argument If either model or the connection is invalid.
DiscreteStateSpace parallel_sum(const DiscreteStateSpace& first, const DiscreteStateSpace& second);

/// @brief Form the continuous-time negative unity feedback connection.
///
/// The plant input is r minus the controller output. The controller measures the plant output. The
/// direct-feedthrough loop solves (I + D_controller D_plant)u = rhs.
/// @param plant Forward model. Its input dimension is the controller output dimension.
/// @param controller Feedback model. Its input dimension is the plant output dimension.
/// @return Model from r to plant output with states ordered [plant, controller].
/// @throws std::invalid_argument For invalid models or incompatible connections.
/// @throws std::runtime_error If the feedthrough loop cannot be solved reliably.
ContinuousStateSpace negative_feedback(const ContinuousStateSpace& plant,
                                       const ContinuousStateSpace& controller);
/// @brief Form the discrete-time negative unity feedback connection.
///
/// The plant input is r minus the controller output. The controller measures the plant output. The
/// direct-feedthrough loop solves (I + D_controller D_plant)u = rhs.
/// @param plant Forward model. Its input dimension is the controller output dimension.
/// @param controller Feedback model. Its input dimension is the plant output dimension. Sample
/// times must be compatible.
/// @return Model from r to plant output with states ordered [plant, controller].
/// @throws std::invalid_argument For invalid models or incompatible connections.
/// @throws std::runtime_error If the feedthrough loop cannot be solved reliably.
DiscreteStateSpace negative_feedback(const DiscreteStateSpace& plant,
                                     const DiscreteStateSpace& controller);

}

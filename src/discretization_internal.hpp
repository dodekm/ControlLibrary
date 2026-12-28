#pragma once

#include <control_library/discretization.hpp>

namespace control_library::detail {

struct SampledLqrData {
    DiscreteStateSpace model;
    DiscreteQuadraticCost cost;
};

SampledLqrData discretize_zoh_and_cost(const ContinuousStateSpace& model,
                                       const ContinuousQuadraticCost& cost, double sample_time);

} // namespace control_library::detail

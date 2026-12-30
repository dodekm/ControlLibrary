#pragma once

/// @file
/// @brief Exact sampled dynamics for piecewise linearly interpolated inputs.
/// @ingroup cl_modeling

#include <control_library/modeling.hpp>

namespace control_library {

/// A sampled linear plant preserving the original continuous state coordinates.
/// The state update uses both endpoints of a linearly interpolated input:
/// x[k+1] = A*x[k] + B_start*u[k] + B_end*u[k+1].
/// The point-sampled output is y[k] = C*x[k] + D*u[k].
struct FirstOrderHoldStateSpace {
    Matrix A;       ///< Exact state transition.
    Matrix B_start; ///< Input coefficient for the left endpoint of the interval.
    Matrix B_end;   ///< Input coefficient for the right endpoint of the interval.
    Matrix C;       ///< Original point-sampled output state map.
    Matrix D;       ///< Original point-sampled output feedthrough.
    double sample_time{0.0}; ///< Positive interval duration in seconds.
};

/// @brief Convert a continuous LTI plant under exactly linear input interpolation
/// between prescribed knots, preserving the original state coordinates.
/// @param model Continuous state-space plant, including its original output map.
/// @param sample_time Positive finite knot interval in seconds.
/// @return Transition and independent left/right input coefficient matrices.
/// @note This is not a causal one-input ZOH realization: u[k+1] must be known
/// or chosen as a decision variable to propagate the interval.
/// @throws std::invalid_argument If the model or interval is invalid.
/// @note Initial input columns may be split into disjoint exponent bands if
/// a common binary normalization would discard entries. Other detected
/// extreme scaling losses still reject.
/// @throws std::overflow_error If matrix coefficients exceed numerical range,
/// or required extreme scaling would discard nonzero entries.
/// @throws std::runtime_error If the coupled moment series cannot be resolved.
FirstOrderHoldStateSpace discretize_foh(const ContinuousStateSpace& model,
                                        double sample_time);

} // namespace control_library

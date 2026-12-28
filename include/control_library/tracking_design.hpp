/// @file
/// @brief Sampled LQR and discrete integral tracking design.
/// @ingroup cl_control

#pragma once

#include <control_library/discretization.hpp>
#include <control_library/optimal.hpp>

namespace control_library {

/// @brief Discrete model, exact discrete cost and compatible state-feedback design.
struct SampledLqrDesign {
    /// @brief Plant under zero-order hold.
    DiscreteStateSpace model;
    /// @brief Cost integrated exactly over each hold interval.
    DiscreteQuadraticCost cost;
    /// @brief Riccati result for u[k] = -controller.K * x[k].
    LqrResult controller;
};

/// @brief Discretize a continuous linear quadratic problem and solve the resulting DARE.
///
/// Integrates the full continuous cost under held inputs and retains the induced state-input cross
/// term.
/// @param model Continuous-time linear plant.
/// @param cost Continuous quadratic running cost.
/// @param sample_time Positive hold interval in seconds.
/// @param options Discrete Riccati convergence settings.
/// @return Discrete model, integrated cost and Riccati diagnostics. Check the controller status
/// before using its gain.
SampledLqrDesign design_sampled_lqr(const ContinuousStateSpace& model,
                                   const ContinuousQuadraticCost& cost,
                                   double sample_time, const RiccatiOptions& options = {});

/// @brief Augmented design for regulating the plant and integrated output error.
struct DiscreteLqiDesign {
    /// @brief Discrete model with plant states followed by integrator states.
    DiscreteStateSpace augmented_model;
    /// @brief Matrix multiplying r[k] in the augmented state update, in addition to the model input
    /// term.
    Matrix reference_input;
    /// @brief Riccati result for u[k] = -controller.K * [x[k]; integral[k]].
    LqrResult controller;
};

/// @brief Design discrete linear quadratic integral feedback for all plant outputs.
///
/// The integrator advances as z[k+1] = z[k] + Ts*(r[k] - C*x[k] - D*u[k]). The design assumes
/// unconstrained full-state feedback. The caller implements reference injection and any actuator or
/// anti-windup logic.
/// @param model Discrete-time linear plant with period Ts.
/// @param Qx Symmetric positive semidefinite plant state weight.
/// @param Qi Symmetric positive semidefinite integral state weight, one integrator per output.
/// @param R Symmetric positive definite input weight.
/// @param options Discrete Riccati convergence settings.
/// @return The augmented model, reference input matrix and Riccati outcome. Check the controller
/// status before using its gain.
DiscreteLqiDesign design_dlqi(const DiscreteStateSpace& model, const Matrix& Qx,
                              const Matrix& Qi, const Matrix& R,
                              const RiccatiOptions& options = {});

}

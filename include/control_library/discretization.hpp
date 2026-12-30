#pragma once

/** @file
 *  @brief Sampled equivalents of continuous process noise and quadratic costs.
 *  @ingroup cl_modeling
 */

#include <control_library/modeling.hpp>

namespace control_library {

/// Running cost `x^T Q x + 2 x^T N u + u^T R u`.
struct ContinuousQuadraticCost {
    Matrix Q; ///< State weight.
    Matrix N; ///< State-input cross weight.
    Matrix R; ///< Input weight.
};
/// Cost for one interval as a function of its initial state and its held input.
struct DiscreteQuadraticCost {
    Matrix Q; ///< Discrete state weight.
    Matrix N; ///< Discrete state-input cross weight.
    Matrix R; ///< Discrete input weight.
};

/** @brief Integrate continuous white process noise over a sample interval.
 *  @param model Continuous linear model providing the state dynamics A.
 *  @param spectral_density State-space intensity satisfying `E[dw dw^T] = spectral_density * dt`.
 *  @param sample_time Finite positive interval in seconds.
 *  @return Covariance of the sampled state increment under `dx = A*x*dt + dw`.
 *  @note Supply a symmetric positive semidefinite intensity in units of state covariance per second.
 */
Matrix discretize_process_noise_covariance(const ContinuousStateSpace& model,
                                           const Matrix& spectral_density, double sample_time);

/** @brief Integrate the quadratic running cost along a zero-order-held linear trajectory.
 *  @param model Continuous plant governing state evolution.
 *  @param cost Continuous weights with `Q` n-by-n, `N` n-by-m, and `R` m-by-m.
 *  @param sample_time Finite positive hold interval in seconds.
 *  @return Equivalent discrete weights, including the state-input cross term
 *          induced by state evolution even when the continuous cross term vanishes.
 */
DiscreteQuadraticCost discretize_quadratic_cost(const ContinuousStateSpace& model,
                                                const ContinuousQuadraticCost& cost,
                                                double sample_time);

} // namespace control_library

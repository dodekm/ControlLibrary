#pragma once

/** @file
 *  @brief Square-root finite-horizon reachability and observability Gramians.
 *  @ingroup cl_modeling
 */

#include <control_library/modeling.hpp>

#include <cstdint>

namespace control_library {

/// Factors of the finite-horizon discrete Gramians, in the original state units.
struct FiniteHorizonGramianFactors {
    /// F_r such that W_r = F_r F_r^T, with n rows and at most n columns.
    Matrix reachability;
    /// F_o such that W_o = F_o F_o^T, with n rows and at most n columns.
    Matrix observability;
};

/** @brief Compute finite-horizon reachability and observability square roots.
 *  @param model Discrete linear state-space model; the direct feedthrough D is not part
 *               of these state Gramians.
 *  @param samples Nonnegative integer horizon N, including zero.
 *  @return Factors of @f$W_r=\sum_{k=0}^{N-1}A^k BB^T(A^T)^k@f$ and
 *          @f$W_o=\sum_{k=0}^{N-1}(A^T)^k C^TC A^k@f$.
 *          The zero horizon and zero factors use matrices with n rows and zero columns.
 *  @note No Schur-stability requirement. These are sample sums, not time integrals;
 *        inputs and outputs use the Euclidean metric in their supplied units.
 *        Binary block composition needs logarithmically many matrix powers/QR
 *        compressions and does not form the full horizon's Krylov matrices.
 *        A factor's width is not a numerical rank certificate.
 *  @throws std::invalid_argument If the model or horizon is invalid.
 *  @throws std::overflow_error If the internal exponent range or propagated/compressed
 *          factors exceed the numerical range. Exceptional powers can exceed double's
 *          ordinary magnitude range while their propagated factors remain representable.
 */
FiniteHorizonGramianFactors finite_horizon_gramian_factors(const DiscreteStateSpace& model,
                                                          std::int64_t samples);

} // namespace control_library

/// @file
/// @brief Matrix-free preconditioned conjugate gradients.
/// @ingroup cl_optimization

#pragma once

#include <control_library/types.hpp>

#include <functional>
#include <limits>

namespace control_library {

/// @brief Apply a fixed linear map, writing the complete image into the pre-sized output.
/// @details Input and output storage are distinct. The callback must keep the output dimensions
/// fixed and must not retain either reference.
/// @ingroup cl_optimization
using KrylovOperator = std::function<void(const Vector& in, Vector& out)>;

/// @brief Work budget, tolerances, and optional initial guess and preconditioner.
/// @ingroup cl_optimization
struct ConjugateGradientOptions {
    /// Maximum number of Krylov updates. Zero checks the initial guess only.
    Eigen::Index maximum_iterations{100};
    /// Residual tolerance relative to the Euclidean norm of the right-hand side.
    double relative_tolerance{1e-8};
    /// Absolute Euclidean residual tolerance.
    double absolute_tolerance{0};
    /// Optional finite initial iterate. Empty selects zero.
    Vector initial_guess;
    /// Application of a fixed symmetric positive-definite inverse preconditioner. Empty selects the
    /// identity.
    KrylovOperator inverse_preconditioner;
};

/// @brief Reason why a Krylov solve could not proceed.
/// @ingroup cl_optimization
enum class ConjugateGradientBreakdown {
    /// No breakdown.
    none,
    /// The operator threw an exception or returned an invalid image.
    operator_failure,
    /// The inverse preconditioner threw an exception or returned an invalid image.
    preconditioner_failure,
    /// The direction inner product with its image under the operator was nonpositive.
    nonpositive_curvature,
    /// The residual inner product with the preconditioned residual was nonpositive.
    nonpositive_preconditioner,
    /// A recurrence, tolerance, or residual could not be represented.
    arithmetic_failure
};

/// @brief Final finite iterate and residual and work diagnostics.
/// @ingroup cl_optimization
struct ConjugateGradientResult {
    /// Last finite iterate, which may have failed the requested residual tolerance.
    Vector solution;
    /// Overall solver status.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// Specific breakdown reason, if applicable.
    ConjugateGradientBreakdown breakdown{ConjugateGradientBreakdown::none};
    /// Number of completed Krylov updates, including those before restarts.
    Eigen::Index iterations{0};
    /// Number of attempted operator applications, including residual recomputations.
    Eigen::Index operator_applications{0};
    /// Number of attempted applications of the supplied inverse preconditioner.
    Eigen::Index preconditioner_applications{0};
    /// Number of restarts after recomputing an optimistic or nonfinite recursive residual.
    Eigen::Index residual_restarts{0};
    /// Euclidean norm of the explicitly recomputed residual, or NaN if unavailable.
    double residual_norm{std::numeric_limits<double>::quiet_NaN()};

    /// @brief Check convergence.
    /// @return True if the explicitly recomputed residual met the requested tolerance.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Solve \f$Ax=b\f$ for a fixed real symmetric positive-definite operator.
/// @details Success requires
/// \f$\|b-Ax\|_2\le\max(\varepsilon_{\mathrm{abs}},\varepsilon_{\mathrm{rel}}\|b\|_2)\f$ with the
/// residual explicitly recomputed. The residual components and stopping norms
/// are floating-point quantities. A displayed positive absolute-bound tie is
/// rejected if an exact sum of represented residual squares proves an excess
/// and an exact RHS L1 upper bound proves the relative tolerance cannot
/// permit it. Other cases retain the numerical norm comparison; this is
/// not an interval-certified exact-real residual or solution-error bound.
/// @param apply_operator Callback that applies A to a vector.
/// @param right_hand_side Finite, nonempty vector b.
/// @param options Work budget, tolerances, initial guess, and optional inverse preconditioner.
/// @return Last finite iterate and termination diagnostics, including callback failures.
/// @throws std::invalid_argument If the operator, vectors, tolerances, or iteration budget are
/// invalid.
/// @ingroup cl_optimization
ConjugateGradientResult conjugate_gradient(const KrylovOperator& apply_operator,
                                           const Vector& right_hand_side,
                                           const ConjugateGradientOptions& options = {});

} // namespace control_library

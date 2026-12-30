/// @file
/// @brief Prepared online solves and offline active-set enumeration of parametric quadratic programs.
/// @ingroup cl_optimization

#pragma once

#include <control_library/quadratic_program.hpp>

#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace control_library {

/// @brief Strictly convex dense QP with affine parameter dependence.
/// @details Minimize \f$\tfrac12 z^T H z + (g+G\theta)^T z\f$ subject to \f$Az\le b+B\theta\f$.
/// @ingroup cl_optimization
struct ParametricQuadraticProgram {
    /// Fixed finite symmetric positive-definite Hessian.
    Matrix H;
    /// Constant part of the linear objective coefficients.
    Vector g;
    /// Coefficient of the parameter in the linear objective. One column per parameter.
    Matrix G;
    /// Fixed constraint normals, with zero rows for an unconstrained problem.
    Matrix A;
    /// Constant part of the upper bound. One entry per constraint.
    Vector b;
    /// Coefficient of the parameter in the upper bound. One column per parameter.
    Matrix B;
};

/// @brief Solve affine-parametric QPs online with a fixed dense factorization.
/// @ingroup cl_optimization
class PreparedParametricQuadraticProgram {
  public:
    /// @brief Prepare the fixed Hessian and constraint normals.
    /// @param problem Fixed affine QP coefficients. A zero-dimensional parameter is permitted.
    /// @param options Splitting and stopping settings.
    /// @throws std::invalid_argument If the coefficients or options are invalid.
    explicit PreparedParametricQuadraticProgram(ParametricQuadraticProgram problem,
                                                QuadraticProgramOptions options = {});

    /// @brief Solve at one parameter using the prepared factorization.
    /// @param parameter Finite vector in the parameter coordinates used to prepare the QP.
    /// @param primal_warm_start Optional finite primal guess. An empty vector selects zero.
    /// @return Dense QP diagnostics, with nonnegative multipliers for upper bounds on success.
    /// Affine results that cannot be represented or recovered return numerical_failure
    /// with infinite residuals.
    /// @throws std::invalid_argument If the parameter or warm start has invalid size or data.
    QuadraticProgramResult solve(const Vector& parameter,
                                 const Vector& primal_warm_start = Vector{}) const;

  private:
    PreparedQuadraticProgram solver_;
    Vector g_;
    Matrix G_;
    Vector b_;
    Matrix B_;
    Vector lower_;
    Vector linear_gain_maximum_;
    Vector bound_gain_maximum_;
};

/// @brief Controls for offline enumeration and online verification.
/// @ingroup cl_optimization
struct ParametricQuadraticProgramOptions {
    /// Budget for examined combinations, including dependent sets and the empty set.
    std::size_t max_active_sets{10000};
    /// Relative cutoff for discarding dependent active sets.
    double rank_tolerance{1e-12};
    /// Tolerance for numerical verification of regions and candidates.
    double feasibility_tolerance{1e-9};
};

/// @brief Closed region of parameter space with affine primal and dual laws.
/// @ingroup cl_optimization
struct ParametricQuadraticRegion {
    /// Halfspace normals in parameter coordinates.
    Matrix parameter_matrix;
    /// Limits for the region inequalities parameter_matrix times parameter at most parameter_upper.
    Vector parameter_upper;
    /// Constant term of the affine optimal decision law.
    Vector primal_offset;
    /// Coefficient of the parameter in the optimal decision law.
    Matrix primal_gain;
    /// Constant term of the full multiplier law, in original constraint order.
    Vector multiplier_offset;
    /// Coefficient of the parameter in the multiplier law.
    Matrix multiplier_gain;
    /// Original row indices used to construct the law.
    std::vector<Eigen::Index> active_constraints;
};

/// @brief Outcome of evaluating the prepared policy at one parameter.
/// @ingroup cl_optimization
struct ParametricQuadraticEvaluation {
    /// Unique minimizing decision on success. Empty when a region has not been verified.
    Vector primal;
    /// Nonnegative multipliers in original row order on success. A candidate dual is
    /// projected onto the upper-bound cone before verifying componentwise stationarity.
    /// Degenerate boundaries can admit several multiplier
    /// vectors.
    Vector multipliers;
    /// Success, an infeasible parameter, incomplete enumeration, or a numerical limitation.
    NumericalStatus status;
    /// Index of the first verified region for a successful evaluation.
    std::optional<std::size_t> region_index;
};

/// @brief Prepare a piecewise affine policy by enumerating independent active sets.
/// @details Use for small dense problems. Enumeration can grow combinatorially with the number of
/// constraints.
/// Closed regions can overlap and may be empty or have zero interior.
/// @ingroup cl_optimization
class ExplicitParametricQuadraticProgram {
  public:
    /// @brief Enumerate affine laws and their candidate critical regions.
    /// @param problem Fixed affine QP coefficients. A zero-dimensional parameter is permitted.
    /// @param options Enumeration budget and rank and verification tolerances.
    /// @throws std::invalid_argument If the coefficients or options are invalid.
    explicit ExplicitParametricQuadraticProgram(ParametricQuadraticProgram problem,
                                                ParametricQuadraticProgramOptions options = {});

    /// @brief Access the prepared candidate regions.
    /// @return Candidate regions in enumeration order by const reference.
    const std::vector<ParametricQuadraticRegion>& regions() const noexcept {
        return regions_;
    }
    /// @brief Check offline preparation.
    /// @return The offline enumeration status. Success indicates complete numerical coverage.
    NumericalStatus preparation_status() const noexcept {
        return preparation_status_;
    }
    /// @brief Inspect the effort spent on active-set enumeration.
    /// @return The number of combinations visited during preparation.
    std::size_t active_sets_examined() const noexcept {
        return active_sets_examined_;
    }
    /// @brief Search the prepared regions and check the candidate against the original optimality
    /// conditions.
    /// @param parameter Finite vector in the parameter coordinates used to prepare the QP.
    /// @return First verified primal and dual candidate. If the search fails, the status reflects
    /// numerical or coverage limits before claiming infeasibility.
    /// Bounds on exact zero constraint normals are checked by sign. When recovering an affine
    /// input changes its computed value, candidate laws are rebuilt from the stored active sets.
    /// @throws std::invalid_argument If the parameter has invalid size or data.
    ParametricQuadraticEvaluation evaluate(const Vector& parameter) const;

  private:
    struct AxisProbe {
        Eigen::Index axis;
        double coefficient;
        double upper;
    };

    struct SharedAxisProbe {
        AxisProbe constraint;
        Eigen::Index row;
    };

    friend class ExplicitLinearMpc;
    // A wrapper may add original-coordinate feasibility checks before an
    // otherwise valid region is selected. The ordinary QP query has no filter.
    using CandidateVerifier = std::function<NumericalStatus(const Vector&)>;
    ParametricQuadraticEvaluation evaluate_with_verifier(const Vector& parameter,
                                                         const CandidateVerifier& verifier) const;

    void prepare_axis_screen();
    ParametricQuadraticEvaluation evaluate_recovered(const Vector& linear,
                                                     const Vector& bounds,
                                                     const CandidateVerifier& verifier) const;
    NumericalStatus verify_candidate(const ParametricQuadraticRegion& region, const Vector& linear,
                                     const Vector& bounds, const Vector& primal,
                                     Vector& multipliers) const;

    ParametricQuadraticProgram problem_;
    ParametricQuadraticProgramOptions options_;
    Vector constraint_scales_;
    double hessian_scale_;
    Matrix hessian_factor_;
    Vector linear_gain_maximum_;
    Vector bound_gain_maximum_;
    std::vector<Eigen::Index> zero_constraint_rows_;
    std::vector<ParametricQuadraticRegion> regions_;
    std::vector<std::pair<double, double>> scalar_domains_;
    std::vector<SharedAxisProbe> shared_axis_probes_;
    std::vector<AxisProbe> region_axis_probes_;
    std::vector<std::size_t> axis_offsets_;
    int safe_parameter_exponent_{};
    int safe_affine_exponent_{std::numeric_limits<int>::min()};
    NumericalStatus preparation_status_{NumericalStatus::success};
    std::size_t active_sets_examined_{0};
};

} // namespace control_library

/// @file
/// @brief Exact represented scalar reference admissibility update over a supplied polytope.
/// @ingroup cl_control
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <limits>
#include <string>

namespace control_library {

/// @brief Caller-supplied scalar-reference admissibility inequalities H*x+b*v <= h.
/// All entries must be finite. H has one row per constraint and one column per
/// state component; b and h have the same number of rows. Zero rows represent
/// an unconstrained set; zero state columns permit purely scalar constraints.
/// No maximal admissible/invariant set is synthesized or certified here.
struct ScalarReferencePolytope {
    Matrix state_coefficients; ///< H, constraint-by-state matrix.
    Vector reference_coefficients; ///< b, one scalar coefficient per row.
    Vector upper_bounds; ///< h, finite inclusive upper bound per row.
};

/// @brief Input size caps, checked before reading all coefficient values.
/// The method uses bounded exact-accumulator scratch independent of these caps;
/// it does not allocate a row-by-lattice trial matrix.
struct ScalarReferenceGovernorOptions {
    /// Maximum allowed number of supplied inequalities (including zero rows).
    std::size_t maximum_constraints{1024U*1024U};
    /// Maximum allowed state dimension (including zero).
    std::size_t maximum_state_dimension{1024U*1024U};
    /// Maximum number of entries in H, not a byte or exact-product work limit.
    std::size_t maximum_state_coefficients{16U*1024U*1024U};
};

/// @brief Outcome of the scalar reference admissibility query.
enum class ScalarReferenceGovernorReason {
    none, ///< Farthest feasible represented reference established.
    previous_reference_infeasible, ///< Supplied segment anchor does not satisfy every row.
    size_limit, ///< At least one configured input size cap was exceeded.
    unsupported_floating_environment, ///< Detected unsupported binary64 arithmetic/domain.
    numerical_failure ///< Unexpected arithmetic/search consistency failure.
};

/// @brief Reference update and original-constraint diagnostics.
struct ScalarReferenceGovernorResult {
    /// Accepted farthest feasible represented reference, NaN unless complete().
    double reference{std::numeric_limits<double>::quiet_NaN()};
    /// True only after every original row has passed at the previous reference.
    bool previous_reference_feasible{false};
    /// True only when complete() and the requested reference itself is admissible.
    bool reached_requested_reference{false};
    /// True only when the successful represented reference differs numerically
    /// from the supplied previous reference (signed zero is numerically equal).
    bool changed{false};
    /// First encountered original inequality violated by the previous reference;
    /// -1 if not observed. Not a proof that all alternative references are infeasible.
    Eigen::Index violated_previous_row{-1};
    /// Zero-based row defining the most restrictive exact-real segment boundary
    /// among rows blocking the request, with first-row tie breaking. -1 when
    /// no such row was selected. Diagnostic only on failed queries.
    Eigen::Index limiting_row{-1};
    /// Number of original rows checked at the previous reference.
    std::size_t previous_rows_checked{0};
    /// Number of original rows checked at the requested reference.
    std::size_t requested_rows_checked{0};
    /// Number of checked rows violated by the requested reference.
    std::size_t blocking_rows{0};
    /// Number of exact rational-boundary comparisons between blocking rows.
    std::size_t limiting_comparisons{0};
    /// Number of midpoint checks on the ordered binary64 reference lattice
    /// using the selected limiting row; at most 64.
    std::size_t lattice_checks{0};
    /// Number of rows checked at the accepted represented reference. If the
    /// request is reachable, reused exact request checks count here.
    std::size_t accepted_rows_verified{0};
    /// True for a successful constrained query after verifying that the next
    /// numerically distinct binary64 reference toward the request violates
    /// the original limiting inequality. False for an already admissible request.
    bool next_reference_infeasible_verified{false};
    /// @return True only if a finite farthest feasible represented reference was established.
    bool complete() const noexcept {return status==NumericalStatus::success;}
    NumericalStatus status{NumericalStatus::numerical_failure}; ///< Numerical completion classification.
    ScalarReferenceGovernorReason reason{ScalarReferenceGovernorReason::numerical_failure}; ///< Detailed outcome.
    std::string message; ///< Diagnostic message.
};

/// @brief Move toward a desired scalar reference along a segment from a feasible anchor.
/// @details At the supplied state x, find the furthest finite binary64 value v
/// toward requested_reference on the closed segment from previous_reference,
/// satisfying every represented inequality H*x+b*v<=h in exact real
/// arithmetic on the supplied binary64 operands. If the request itself is
/// feasible, return it unchanged. Otherwise select the limiting half-space
/// with exact cross products, search the ordered scalar lattice and verify
/// the original inequalities and the next distinct reference witness. An
/// insufficiently safe previous reference is rejected, not silently projected
/// from outside the segment; an independent feasible recovery must be chosen
/// by the caller. A successful no-motion result is normal at a bound.
///
/// This is the scalar online admissibility update of a reference governor,
/// not a plant controller, set builder, or proof of closed-loop invariance.
/// A supplied set must already encode any desired prediction horizon,
/// equilibrium/invariance, actuator/output constraints, uncertainty margins,
/// hold assumptions and model validity. Exactness for represented coefficients
/// cannot prove recursive feasibility, stability, true-model trajectory safety,
/// robustness, sampled implementability, or real-time scheduling. No hidden
/// tolerance, relaxed row or forced ambient arithmetic mode is used.
///
/// Supported arithmetic: IEC 559 binary64 layout, FE_TONEAREST and gradual
/// underflow under detected controls, ordinary nontrapping environment and
/// strict floating compiler semantics. Probe standard exception flags are
/// restored when the check succeeds; normal operation can raise flags.
/// Unsupported detected arithmetic returns no reference. No universal detection
/// claim for arbitrary implementation-specific floating environments.
///
/// @param polytope Supplied finite represented inequalities H*x+b*v<=h.
/// @param state Finite measured/model state with H.cols() components.
/// @param previous_reference Finite previous scalar reference (segment anchor).
/// @param requested_reference Finite desired scalar reference (segment endpoint).
/// @param options Input size limits; zero caps permit only empty corresponding inputs.
/// @return Pointwise represented admissibility result and diagnostics.
/// @throws std::invalid_argument For inconsistent shapes or nonfinite values
/// when the size caps admit the data. Oversize or unsupported arithmetic fails
/// closed before inspecting every coefficient; no large internal allocation.
ScalarReferenceGovernorResult govern_scalar_reference(
    const ScalarReferencePolytope& polytope,const Vector& state,
    double previous_reference,double requested_reference,
    const ScalarReferenceGovernorOptions& options={});

} // namespace control_library

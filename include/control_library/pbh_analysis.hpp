#pragma once

/// @file
/// @brief Modal Popov-Belevitch-Hautus controllability/observability diagnostics.
/// @ingroup cl_modeling

#include <control_library/modeling.hpp>

#include <complex>
#include <vector>

namespace control_library {

/// Numerical location of a mode relative to the strict stability region.
enum class PBHStability {
    strictly_stable,       ///< Inside the stability region.
    not_strictly_stable,   ///< Outside it, or exactly on its boundary for triangular A.
    unresolved             ///< Dense Schur boundary uncertainty or exact two-state global contradiction.
};

/// Modal conclusion under the chosen numerical rank tolerance.
enum class PBHConclusion {
    satisfied,    ///< Numerical modal and invariant-subspace checks agree.
    violated,     ///< A numerically non-stable mode failed the rank test.
    inconclusive  ///< Boundary uncertainty or disagreement with the independent subspace check.
};

/// PBH rank and stability estimates at one computed eigenvalue; multiplicity is retained.
struct PBHMode {
    std::complex<double> pole; ///< Eigenvalue of the original state matrix in its original units.
    PBHStability stability{}; ///< Numerical location relative to the strict stability region.
    Eigen::Index controllability_rank{}; ///< Rank of [lambda I - A, B].
    Eigen::Index observability_rank{};   ///< Rank of [lambda I - A; C].
    double controllability_smallest_ratio{}; ///< Smallest/largest singular value after block scaling.
    double observability_smallest_ratio{};   ///< Smallest/largest singular value after block scaling.
};

/// @brief Modal and independent subspace rank and stability diagnostics.
struct PBHAnalysisResult {
    std::vector<PBHMode> modes; ///< All n eigenvalues, including multiplicity.
    bool controllable{}; ///< Both modal and independent subspace checks resolve full rank.
    bool observable{};   ///< Both modal and independent subspace checks resolve full rank.
    Eigen::Index reachable_subspace_dimension{};  ///< Independent orthogonal staircase rank.
    Eigen::Index observable_subspace_dimension{}; ///< Independent dual staircase rank.
    PBHConclusion modal_stabilizability{}; ///< Stabilizability conclusion based on modal rank tests.
    PBHConclusion modal_detectability{}; ///< Detectability conclusion based on modal rank tests.
    PBHConclusion subspace_stabilizability{}; ///< Spectrum of the orthogonal unreachable complement.
    PBHConclusion subspace_detectability{};   ///< Spectrum of the orthogonal unobservable complement.
    PBHConclusion stabilizability{}; ///< Combined numerical conclusion; disagreements are inconclusive.
    PBHConclusion detectability{}; ///< Combined numerical conclusion; disagreements are inconclusive.
    double controllability_relative_tolerance{}; ///< Actual relative SVD rank threshold.
    double observability_relative_tolerance{};   ///< Actual relative SVD rank threshold.
};

/// @brief Analyze continuous-time modal controllability, observability, stabilizability and detectability.
/// @param model Finite real state-space system, including possibly empty input/output channels.
/// @param relative_tolerance Relative singular-value threshold in [0,1); any negative value
/// selects 64 * machine epsilon times the larger PBH matrix dimension, separately for B and C.
/// @return Per-mode numerical ranks, stability classification and aggregate conclusions.
/// @note State, input and output blocks are separately dyadically scaled. Exactly diagonal A
/// with disjoint input-column and output-row state supports has an analytic orthogonal-norm
/// path, including virtual scales outside binary64. A reported smallest singular ratio may
/// round to zero even at full numerical rank with zero tolerance. If both computed
/// poles of a dense real 2-by-2 matrix are stable but its exact represented
/// Hurwitz or Jury signs disagree, their individual stability attribution
/// is unresolved. A completely hidden non-stable matrix is a violation;
/// partly hidden dynamics require an independent numerical check and cannot
/// receive an unsupported satisfied conclusion from the contradictory
/// spectrum. Full numerical port rank and rank diagnostics are unchanged.
/// Ranks are structural
/// numerical diagnostics, not measures of required actuation effort/sensor noise, nor exact
/// certificates under arbitrary coordinate changes or highly nonnormal spectra.
/// @throws std::invalid_argument For invalid model or unsupported/nonfinite tolerance.
/// @throws std::runtime_error If the numerical reduction or SVD fails.
/// @throws std::overflow_error If necessary scaling would discard represented data or overflow.
PBHAnalysisResult analyze_pbh(const ContinuousStateSpace& model,
                              double relative_tolerance = -1.0);

/// @brief Same diagnostic for a sampled system, with strict stability |lambda| < 1.
/// @param model Discrete model with positive finite sample period.
/// @param relative_tolerance Same semantics as for the continuous-time overload.
/// @return Per-mode numerical ranks, stability classification and aggregate conclusions.
PBHAnalysisResult analyze_pbh(const DiscreteStateSpace& model,
                              double relative_tolerance = -1.0);

} // namespace control_library

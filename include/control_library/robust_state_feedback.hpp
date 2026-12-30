/// @file
/// @brief Guaranteed-cost and H-infinity state feedback for polytopic systems.
/// @ingroup cl_control

#pragma once

#include <control_library/semidefinite_program.hpp>

#include <optional>

namespace control_library {

/// @brief One vertex of the plant polytope for robust LQ design.
struct StateFeedbackVertex {
    /// @brief State-transition matrix in discrete time or drift matrix in continuous time.
    Matrix A;
    /// @brief Control-input matrix.
    Matrix B;
};

/// @brief Strictly feasible full-state feedback gain and common storage certificate.
struct FeedbackCertificateSeed {
    /// @brief Seed gain for u = -gain * x.
    Matrix gain;
    /// @brief Symmetric positive definite P for V(x) = x^T P x.
    Matrix storage;
};

/// @brief Common stage penalties and initial state for guaranteed-cost synthesis.
struct RobustLqProblem {
    /// @brief Plant vertices with common state and input dimensions.
    std::vector<StateFeedbackVertex> vertices;
    /// @brief Symmetric positive semidefinite Q in x^T Q x.
    Matrix state_cost;
    /// @brief Symmetric positive definite R in u^T R u.
    Matrix input_cost;
    /// @brief Initial state at which the design minimizes the guaranteed cost bound.
    Vector initial_state;
};

/// @struct HInfinityVertex
/// @brief One vertex of the disturbance-to-performance generalized plant.

/// @var HInfinityVertex::A
/// State-transition matrix in discrete time or drift matrix in continuous time.

/// @var HInfinityVertex::B_control
/// Control-input matrix in the state equation.

/// @var HInfinityVertex::B_disturbance
/// Disturbance-input matrix in the state equation.

/// @var HInfinityVertex::C_performance
/// State-to-performance-output matrix.

/// @var HInfinityVertex::D_control
/// Control-to-performance-output feedthrough.

/// @var HInfinityVertex::D_disturbance
/// Disturbance-to-performance-output feedthrough.
struct HInfinityVertex {
    Matrix A, B_control, B_disturbance;
    Matrix C_performance, D_control, D_disturbance;
};

/// @brief Independently verified squared-performance gap for a common exact output cancellation.
struct StateFeedbackAnalyticOptimality {
    /// @brief Lower bound on the squared gain or H2 energy.
    double lower_squared_bound{};
    /// @brief Upper bound on the gap between the verified squared performance and the lower bound.
    double squared_gap_bound{};
};

/// @brief Synthesized feedback, common storage and numerical certificate checks.
struct StateFeedbackDesignResult {
    /// @brief Candidate full-state gain for u = -gain * x.
    Matrix gain;
    /// @brief Candidate common quadratic storage P in the physical state coordinates.
    Matrix storage;
    /// @brief Guaranteed LQ cost or induced disturbance-to-performance gain.
    double performance_bound{0.};
    /// @brief Minimum slack eigenvalue across the transformed and checked physical inequalities.
    double minimum_certificate_eigenvalue{0.};
    /// @brief True if the transformed constraints and recovered physical dissipation inequalities
    /// passed numerical checks. Unresolved severe cancellation in a physical feedback
    /// matrix (or a corrected realization not verified by the selected certificate path)
    /// leaves this flag false independently of the optimizer termination status.
    bool certified{false};
    /// @brief Termination and diagnostics from the SDP solver when it ran.
    /// An analytic certificate leaves the decision empty and explains why no SDP ran.
    SemidefiniteProgramResult optimization;
    /// @brief Auxiliary strict-certificate search diagnostics when Phase I was needed.
    std::optional<SemidefiniteProgramResult> initialization;
    /// @brief Present only when an analytic cancellation certificate meets the requested gap.
    std::optional<StateFeedbackAnalyticOptimality> analytic_optimality;
    /// @return Overall termination status, including verified analytic success.
    NumericalStatus status() const noexcept {
        return certified && analytic_optimality ? NumericalStatus::success : optimization.status;
    }
    /// @brief Check acceptance of the feedback design.
    /// @return True if the certificate checks and the SDP or analytic optimality checks succeeded.
    bool complete() const noexcept {
        return certified && status() == NumericalStatus::success;
    }
};

/// @brief Synthesize small dense polytopic discrete guaranteed-cost state feedback.
///
/// A common storage certificate bounds the infinite sum of stage costs from the prescribed initial
/// state for convex combinations of the plant vertices.
/// A large initial state may be normalized exactly by a power of two for the cost epigraph.
/// The returned cost, objective, decision bound and gap are in physical cost units. Optimization
/// margins and centrality describe the solver's coordinates. If the physical bound is outside the
/// floating-point range, the available gain and storage are diagnostic and the decision vector
/// is empty.
/// @param problem Vertex plants, common quadratic penalties and initial state.
/// @param seed Gain and positive definite storage strictly satisfying the dissipation inequality at
/// each vertex.
/// @param options Dense semidefinite solver settings.
/// @return Candidate feedback and verification diagnostics. Inspect complete() before accepting the
/// design. A certified candidate can have status tolerance_not_met when the physical cost gap
/// exceeds the requested absolute tolerance.
StateFeedbackDesignResult design_robust_lq(const RobustLqProblem& problem,
                                           const FeedbackCertificateSeed& seed,
                                           const SemidefiniteProgramOptions& options = {});

/// @brief Design discrete guaranteed-cost feedback with automatic strict-certificate initialization.
/// Failure to initialize leaves the design uncertified and does not prove infeasibility.
/// @param problem Discrete plant vertices, common stage penalties, and prescribed initial state.
/// @param options Dense semidefinite solver settings.
/// @return Candidate feedback, cost bound, and certificate initialization diagnostics.
StateFeedbackDesignResult design_robust_lq(const RobustLqProblem& problem,
                                          const SemidefiniteProgramOptions& options = {});

/// @brief Synthesize small dense discrete H-infinity full-state feedback.
///
/// With zero initial state, a common storage certificate bounds the induced l2 gain from the
/// disturbance to the performance output for convex combinations of the vertices.
/// @param vertices Generalized plants with common signal dimensions.
/// @param seed Gain and positive definite storage strictly satisfying the bounded-real dissipation
/// inequality at every vertex.
/// @param strict_initial_gain_bound Positive finite gain bound for the feasible seed.
/// @param options Dense semidefinite solver settings.
/// @return Candidate gain, storage and certified performance bound when complete() holds.
StateFeedbackDesignResult design_h_infinity_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed& seed,
    double strict_initial_gain_bound, const SemidefiniteProgramOptions& options = {});

/// @brief Design discrete H-infinity feedback with automatic strict-certificate initialization.
/// @param vertices Discrete generalized plants with common signal dimensions.
/// @param options Dense semidefinite solver settings.
/// @return Candidate feedback, induced gain bound, and certificate initialization diagnostics.
StateFeedbackDesignResult design_h_infinity_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const SemidefiniteProgramOptions& options = {});

/// @brief Synthesize small dense polytopic continuous guaranteed-cost state feedback.
///
/// The plant obeys ẋ = A*x + B*u, with u = -gain*x. A common positive storage
/// certifies Hurwitz closed-loop dynamics and bounds the integral of the quadratic
/// stage cost from the prescribed initial state for convex combinations of the vertices.
/// @param problem Continuous plant drift/input matrices, penalties and initial state.
/// @param seed Gain and positive definite storage strictly satisfying continuous dissipation.
/// @param options Dense semidefinite solver settings.
/// @return Candidate gain, storage, physical cost bound and numerical certificate checks.
StateFeedbackDesignResult design_continuous_robust_lq(
    const RobustLqProblem& problem, const FeedbackCertificateSeed& seed,
    const SemidefiniteProgramOptions& options = {});

/// @brief Design continuous guaranteed-cost feedback with automatic strict-certificate initialization.
/// @param problem Continuous plant vertices, common stage penalties, and prescribed initial state.
/// @param options Dense semidefinite solver settings.
/// @return Candidate feedback, physical cost bound, and certificate initialization diagnostics.
StateFeedbackDesignResult design_continuous_robust_lq(
    const RobustLqProblem& problem, const SemidefiniteProgramOptions& options = {});

/// @brief Synthesize small dense polytopic continuous H-infinity full-state feedback.
///
/// With zero initial state, a common storage certificate bounds the induced L2 gain
/// from the disturbance to the performance output under u = -gain*x.
/// The recovered storage and bounded-real inequality are checked at each vertex.
/// A gain that exactly cancels the state-dependent performance output at every vertex
/// may instead be accepted against a direct-feedthrough lower bound on squared gain.
/// @param vertices Continuous generalized plants with common signal dimensions.
/// @param seed Gain and positive storage strictly satisfying continuous bounded-real dissipation.
/// @param strict_initial_gain_bound Positive finite gain bound for the feasible seed.
/// @param options Dense semidefinite solver settings.
/// @return Candidate gain, storage and certified performance bound when complete() holds.
StateFeedbackDesignResult design_continuous_h_infinity_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed& seed,
    double strict_initial_gain_bound, const SemidefiniteProgramOptions& options = {});

/// @brief Design continuous H-infinity feedback with automatic strict-certificate initialization.
/// @param vertices Continuous generalized plants with common signal dimensions.
/// @param options Dense semidefinite solver settings.
/// @return Candidate feedback, induced gain bound, and certificate diagnostics.
StateFeedbackDesignResult design_continuous_h_infinity_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const SemidefiniteProgramOptions& options = {});

/// @brief Synthesize continuous polytopic H2 full-state feedback.
///
/// Every vertex must have exactly zero disturbance-to-performance feedthrough.
/// The returned storage is the inverse of a common upper bound on the controllability
/// Gramian. The SDP objective bounds the squared H2 norm of every fixed convex
/// plant mixture, and performance_bound is its square root.
/// An exact common output cancellation can establish the zero optimum without an SDP.
/// @param vertices Continuous generalized plants with common signal dimensions.
/// @param seed Gain and positive storage whose inverse strictly upper-bounds the
/// closed-loop controllability Gramian through the Lyapunov inequality.
/// @param options Dense semidefinite solver settings.
/// @return Candidate feedback and independently checked Gramian and output-energy bound.
StateFeedbackDesignResult design_continuous_h2_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed& seed,
    const SemidefiniteProgramOptions& options = {});

/// @brief Design continuous H2 feedback with automatic strict-certificate initialization.
/// @param vertices Continuous generalized plants with zero disturbance-to-output feedthrough.
/// @param options Dense semidefinite solver settings.
/// @return Candidate feedback, H2 bound, and certificate initialization diagnostics.
StateFeedbackDesignResult design_continuous_h2_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const SemidefiniteProgramOptions& options = {});

/// One strictly proper disturbance-to-performance channel for a mixed H2 design.
struct H2PerformanceChannel {
    Matrix B_disturbance; ///< Disturbance input to the state equation.
    Matrix C_performance; ///< State contribution to the H2 performance output.
    Matrix D_control; ///< Control contribution to the H2 performance output.
};

/// One disturbance-to-performance channel for a mixed H-infinity design.
struct HInfinityPerformanceChannel {
    Matrix B_disturbance; ///< Disturbance input to the state equation.
    Matrix C_performance; ///< State contribution to the H-infinity performance output.
    Matrix D_control; ///< Control contribution to the H-infinity performance output.
    Matrix D_disturbance; ///< Direct disturbance contribution to the H-infinity output.
};

/// Continuous plant vertex with separate disturbance and performance signals for each objective.
struct MixedH2HInfinityVertex {
    Matrix A; ///< Open-loop plant drift.
    Matrix B_control; ///< Shared control input to the state equation.
    H2PerformanceChannel h2; ///< Channel whose H2 norm is minimized.
    HInfinityPerformanceChannel h_infinity; ///< Channel whose induced L2 gain is constrained.
};

/// Mixed state-feedback design and its common certificate.
struct MixedStateFeedbackDesignResult {
    Matrix gain; ///< Gain K in the law u = -K*x.
    Matrix storage; ///< Common positive P. Its inverse bounds the H2 controllability Gramian.
    double h2_bound{}; ///< Upper bound on the H2 norm of each fixed plant mixture when certified.
    double h_infinity_bound{}; ///< Requested strict upper bound on the induced L2 gain.
    int h2_output_scale_exponent{}; ///< H2 output used by the SDP is the physical output times 2 to the negative exponent.
    SemidefiniteProgramResult optimization; ///< Termination status and diagnostics of the mixed SDP.
    std::optional<SemidefiniteProgramResult> initialization; ///< Optional Phase I diagnostics.
    bool certified{false}; ///< Whether the recovered gain and both physical inequalities were verified.
    /// @return True when the SDP converged and both performance certificates were verified.
    bool complete() const noexcept { return certified && optimization.complete(); }
};

/// Minimize a common H2 bound subject to a strict H-infinity bound using one state-feedback gain.
/// @details The H2 energy bound applies to each fixed convex combination of the vertices.
/// The H-infinity bound follows from a common storage inequality and zero initial state.
/// A shared certificate restricts the feasible controller set. A Phase I failure leaves
/// feasibility unresolved. The SDP objective bounds the squared H2 norm in its normalized units.
/// @param vertices Continuous plant vertices with common dimensions within each channel.
/// @param h_infinity_bound Positive finite gain limit for the H-infinity channel.
/// @param options Dense semidefinite solver tolerances and budgets.
/// @return Gain, H2 upper bound, numerical status and independently checked common certificate.
MixedStateFeedbackDesignResult design_continuous_mixed_h2_h_infinity_state_feedback(
    const std::vector<MixedH2HInfinityVertex>& vertices, double h_infinity_bound,
    const SemidefiniteProgramOptions& options = {});

/// Minimize the mixed performance bound from a strictly feasible common certificate.
/// @param vertices Continuous plant vertices with common dimensions within each channel.
/// @param h_infinity_bound Positive finite gain limit for the H-infinity channel.
/// @param seed Gain and positive storage satisfying the strict H-infinity inequality;
/// the inverse storage must strictly upper-bound the H2 controllability Gramian at every vertex.
/// @param options Dense semidefinite solver tolerances and budgets.
/// @return Gain, H2 upper bound, numerical status and independently checked common certificate.
/// @throws std::invalid_argument If the seed fails the strict mixed inequalities.
MixedStateFeedbackDesignResult design_continuous_mixed_h2_h_infinity_state_feedback(
    const std::vector<MixedH2HInfinityVertex>& vertices, double h_infinity_bound,
    const FeedbackCertificateSeed& seed, const SemidefiniteProgramOptions& options = {});

}

/// @file
/// @brief Causal convex sampled reference prefilter and factored discrete ZV/ZVD taps.
/// @ingroup cl_control
#pragma once

#include <control_library/types.hpp>
#include <cstddef>
#include <vector>

namespace control_library {

/// @brief One nonnegative delayed reference contribution.
/// The exact raw weight is weight*factor on represented binary64 operands,
/// without pre-rounding that product. For an ordinary tap use factor=1.
/// Both factors must be finite and nonnegative; either zero disables the tap.
/// Multiple taps at the same lag are valid and retain their exact separate weights.
struct ReferencePrefilterTap {
    std::size_t delay_samples{0}; ///< Complete sample intervals of causal delay.
    double weight{1.}; ///< First nonnegative represented weight factor.
    double factor{1.}; ///< Second nonnegative represented weight factor.
};

/// @brief Prefilter timing metadata, input size limits and exact rounding search policy.
struct ReferencePrefilterOptions {
    double sample_time{1.}; ///< Finite positive sampling period; no resampling is performed.
    std::size_t maximum_taps{65536}; ///< Cap on all provided taps, including disabled taps.
    std::size_t maximum_delay_samples{1024U*1024U}; ///< Cap on every provided lag.
    /// Number of local exact rounding-cell checks before the independent
    /// finite lattice fallback (0 to 8). Zero requests the lattice directly.
    std::size_t maximum_local_rounding_cell_checks{8};
};

/// @brief Classical discrete nominal input-shaper numerator order.
enum class ReferenceShaperOrder { zero_vibration, zero_vibration_derivative };

/// @brief Produce nonnegative factored ZV or ZVD reference taps.
/// @details Caller supplies the positive integer half-period lag L and represented
/// positive modal attenuation K<=1 over that lag. The ideal exact normalized
/// linear-filter numerators are (1+K*z^-L) for ZV and (1+K*z^-L)^2 for ZVD.
/// The respective taps are [1,K] at [0,L] and [1,2K,K*K] at [0,L,2L], with
/// factors retained instead of prematurely rounding K*K. The ideal numerator
/// vanishes (double zero for order two) at nonzero z satisfying z^L=-K.
/// This is only an algebraic nominal filter construction: it does not identify
/// a plant, choose a rounded lag/attenuation, account for other modes, certify
/// vibration suppression, closed-loop stability or physical implementability.
/// Actual rounded sample outputs are not an exact real-arithmetic linear system.
/// @param half_period_samples Positive integer lag L.
/// @param attenuation Finite K in (0,1].
/// @param order Select nominal zero or repeated-zero numerator.
/// @return Raw nonnegative factored taps for SampledReferencePrefilter.
/// @throws std::invalid_argument For invalid lag, attenuation, or order.
/// @throws std::length_error If doubled lag for ZVD is not representable.
/// @throws std::runtime_error On detected unsupported arithmetic.
std::vector<ReferencePrefilterTap> discrete_reference_shaper_taps(
    std::size_t half_period_samples,double attenuation,ReferenceShaperOrder order);

/// @brief Evaluated finite reference value and exact-rounding/convexity diagnostics.
struct ReferencePrefilterStep {
    std::size_t sample_index{0}; ///< Index of the evaluated raw input sample.
    double reference{0.}; ///< Correctly rounded normalized reference on represented inputs.
    double minimum_active_input{0.}; ///< Smallest sample used by a positive tap.
    double maximum_active_input{0.}; ///< Largest sample used by a positive tap.
    std::size_t rounding_cell_checks{0}; ///< Number of local exact quotient-cell checks (at most eight).
    bool used_lattice_fallback{false}; ///< Whether bounded binary64 bracket search was needed.
    std::size_t lattice_midpoints{0}; ///< Number of fallback lattice midpoint checks (at most 64).
};

/// @brief Stateful positive-weight causal normalized reference FIR.
/// @details With the caller's fixed nonnegative factored tap weights, output at
/// sample k is one nearest-even rounding of
///
/// sum_i(weight_i*factor_i*r[k-delay_i])/sum_i(weight_i*factor_i)
///
/// on the original represented operands, including exact factored products
/// outside standalone binary64 range. At least one strictly positive tap is
/// required. The exact quotient and its rounded result lie in the convex hull
/// of the active finite input samples. A constant numerical input is preserved;
/// exact-zero cancellation uses +0, and a negative nonzero ideal value that
/// rounds to zero uses -0. This contract does not otherwise promise signed-zero
/// bit identity. Nonnegative taps preserve numerical monotonicity of a truly
/// monotone full input sequence with consistent prehistory.
///
/// This is a causal command/reference filter, not an estimator, trajectory
/// optimizer, actuator limiter or model of plant behavior. Smooth/convex
/// reference values do not prove physical output bounds, derivative limits,
/// actuator safety, stability, uncertainty margins or vibration cancellation.
/// The caller controls the clock and any external closed-loop controller.
///
/// Ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, gradual
/// underflow under detected controls and strict compiler arithmetic required.
/// Detected unsupported environments throw, with no forced caller mode, and
/// failed step/reset leaves observable memory unchanged. Probe standard flags
/// are restored when successful; normal evaluation may raise flags. No general
/// detector claim for arbitrary implementation-specific arithmetic. Ordinary
/// copies have independent state; moved-from objects are not usable. Not
/// internally synchronized.
class SampledReferencePrefilter {
  public:
    /// @brief Initialize with explicit raw-input prehistory, oldest first.
    /// @param taps Finite nonnegative factors (at least one positive pair).
    /// @param history Exactly D finite prior samples r[-D],...,r[-1], where
    /// D is the largest lag of a positive tap; empty if D=0.
    /// @param options Sample period and provided tap/delay caps.
    /// @throws std::invalid_argument On invalid factors, period or history.
    /// @throws std::length_error On cap or index/byte representability failure.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved exact computation.
    SampledReferencePrefilter(const std::vector<ReferencePrefilterTap>& taps,const Vector& history,
                               const ReferencePrefilterOptions& options={});
    /// @brief Initialize with all prior raw inputs assumed equal to initial_reference.
    /// @param taps Finite nonnegative factors (at least one positive pair).
    /// @param initial_reference Finite constant raw-input prehistory value.
    /// @param options Sample period and provided tap/delay caps.
    /// @return Prefilter using that explicit constant-prehistory convention.
    static SampledReferencePrefilter constant_prehistory(const std::vector<ReferencePrefilterTap>& taps,
                               double initial_reference,const ReferencePrefilterOptions& options={});
    /// @brief Evaluate the value for a finite raw reference without changing history or index.
    /// @param raw_reference Finite raw reference at the current sample index.
    /// @return Exact represented normalized value and diagnostics at current index.
    ReferencePrefilterStep preview(double raw_reference) const;
    /// @brief Evaluate finite raw reference and then append it to history once.
    /// @param raw_reference Finite raw reference at the current sample index.
    /// @throws std::invalid_argument If raw_reference is nonfinite.
    /// @throws std::overflow_error On sample-index overflow.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved computation.
    /// @return Exact represented normalized value and diagnostics at pre-update index.
    ReferencePrefilterStep step(double raw_reference);
    /// @brief Replace chronological raw-input history and reset index to zero.
    /// Failure preserves prior memory.
    /// @param history Exactly history_length() finite prior raw samples, oldest first; empty for zero delay.
    void reset(const Vector& history);
    /// @brief Fill history with an explicit finite constant and reset index to zero.
    /// @param initial_reference Finite replacement constant raw-input prehistory value.
    void reset_constant_prehistory(double initial_reference);
    /// @return Number of positive taps retained (including duplicate lags).
    std::size_t active_taps() const noexcept {return taps_.size();}
    /// @return Largest retained positive lag; explicit history length.
    std::size_t history_length() const noexcept {return delay_;}
    /// @return Number of completed sample transitions since initialization/reset.
    std::size_t sample_index() const noexcept {return sample_index_;}
    /// @return Configured sampling period.
    double sample_time() const noexcept {return sample_time_;}
  private:
    struct ConstantHistoryTag{};
    SampledReferencePrefilter(const std::vector<ReferencePrefilterTap>& taps,double initial_reference,
                              const ReferencePrefilterOptions& options,ConstantHistoryTag);
    void initialize(const std::vector<ReferencePrefilterTap>& taps,const Vector* history,double initial_reference,
                    const ReferencePrefilterOptions& options);
    void require_ready() const;
    double sample(std::size_t lag,double current) const;
    ReferencePrefilterStep evaluate(double current) const;
    std::vector<ReferencePrefilterTap> taps_;
    Vector history_;
    std::size_t delay_{0},cursor_{0},sample_index_{0},local_checks_{8};
    double sample_time_{1.},denominator_fraction_{0.};
    int denominator_exponent_{0};
};

} // namespace control_library

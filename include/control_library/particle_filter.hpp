/// @file
/// @brief Bootstrap particle filtering and resampling.
/// @ingroup cl_estimation
#pragma once

#include <control_library/types.hpp>

#include <functional>
#include <random>
#include <string>

namespace control_library {

/// @brief Resampling methods for normalized particle weights.
enum class ParticleResampling {
    none,       ///< Keep the weighted particles.
    systematic, ///< Use a uniform lattice with one random offset.
    stratified  ///< Draw one independent offset per stratum.
};

/// @brief Particle moments and diagnostics at the end of a weighting step or an estimate query.
struct ParticleFilterResult {
    /// @brief Weighted mean of the particles.
    Vector state;
    /// @brief Weighted population covariance about the weighted mean (before rounding the reported state).
    /// Finite rare log masses are multiplied with centered state products before rounding,
    /// so the moments need not be reconstructible from rounded linear display weights.
    Matrix covariance;
    /// @brief Normalized linear display weights.
    /// A finite very small log weight may round to zero or a subnormal value
    /// here but still contribute to the reported moments through its log mass.
    Vector weights;
    /// @brief Squared sum of displayed weights divided by their squared norm.
    /// Equal finite log masses give the exact count of supported particles.
    /// The diagnostic is bounded by the finite support despite weight rounding.
    double effective_sample_size{};
    /// @brief Outcome of the operation.
    NumericalStatus status{NumericalStatus::success};
    /// @brief Failure diagnostic.
    std::string message;
    /// @brief Whether the filter replaced its particle set and reset its weights after this estimate.
    bool resampled{};
    /// @brief Report success.
    /// @return True when this operation has success status.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};

/// @brief Bootstrap filter which propagates particles through a transition sampler and reweights them at the next node.
/// The caller supplies the observation likelihood and owns the random engine.
/// update() returns posterior moments before resampling. estimate() uses the currently stored set, which may have changed through resampling.
/// Until resampling, finite relative log weights retain support even when displayed linear
/// weights round to zero. Extreme shifted log scores also retain a compensated low part
/// so later evidence can distinguish rare masses that share the same rounded high part.
/// A negative-infinite likelihood instead removes support. A finite relative score whose
/// high part cannot be represented fails the update without commit.
class ParticleFilter {
  public:
    /// @brief Callback from a current state, held input and random engine to a sampled successor state.
    using Propagator = std::function<Vector(const Vector&, const Vector&, std::mt19937_64&)>;
    /// @brief Callback which writes a sampled successor into a filter-owned, fixed-size state view.
    /// Every output coordinate must be assigned on each call. The view is valid only for the callback.
    using InPlacePropagator =
        std::function<void(const Vector&, const Vector&, std::mt19937_64&, Eigen::Ref<Vector>)>;
    /// @brief Callback from successor state and measurement to log likelihood. Negative infinity assigns zero likelihood.
    using LogLikelihood = std::function<double(const Vector&, const Vector&)>;

    /// @brief Initialize a particle set with uniform weights.
    /// @param particles Finite matrix with one particle per row and one state coordinate per column.
    /// @param resample_ess_fraction Resample when effective sample size is strictly below this fraction of the count. Must be in [0, 1].
    /// @param resampling Resampling method.
    /// @throws std::invalid_argument For invalid particles or threshold.
    explicit ParticleFilter(Matrix particles, double resample_ess_fraction = 0.5,
                            ParticleResampling resampling = ParticleResampling::systematic);

    /// @brief Propagate from k to k+1, normalize posterior weights and optionally resample.
    /// The stored particles and weights are retained on failure. Consumed random numbers are not restored.
    /// @param held_input Input for the transition.
    /// @param measurement Observation at k+1.
    /// @param propagate Transition sampler.
    /// @param log_likelihood Log likelihood function for the observation given a successor state.
    /// @param random Caller-owned engine used for both propagation and resampling.
    /// @return Posterior moments before resampling, or the retained estimate with failure diagnostics.
    ParticleFilterResult update(const Vector& held_input, const Vector& measurement,
                                const Propagator& propagate, const LogLikelihood& log_likelihood,
                                std::mt19937_64& random);

    /// @brief Propagate and reweight using a callback that writes into reusable filter-owned storage.
    /// The output view is pre-sized to the particle state dimension. The callback must write every
    /// coordinate. Failure retains the stored particles and weights, as in update().
    /// @param held_input Input for the transition.
    /// @param measurement Observation at k+1.
    /// @param propagate Callback that writes the successor state into the supplied view.
    /// @param log_likelihood Observation log likelihood.
    /// @param random Caller-owned engine used for both propagation and resampling.
    /// @return Posterior moments before resampling, or retained moments with failure diagnostics.
    ParticleFilterResult update_in_place(const Vector& held_input, const Vector& measurement,
                                         const InPlacePropagator& propagate,
                                         const LogLikelihood& log_likelihood,
                                         std::mt19937_64& random);

    /// @brief Borrow the stored set with one particle per row until the next successful update.
    /// @return Reference to the stored particle matrix.
    const Matrix& particles() const noexcept {
        return particles_;
    }
    /// @brief Borrow the stored normalized linear weights until the next successful update.
    /// A zero may be either impossible support or a finite log weight rounded to zero.
    /// @return Reference to the stored normalized weights.
    const Vector& weights() const noexcept {
        return weights_;
    }
    /// @brief Return moments of the currently stored particle set without consuming random numbers.
    /// @return Current weighted moments and effective sample size.
    ParticleFilterResult estimate() const;

  private:
    ParticleFilterResult update_impl(const Vector& held_input, const Vector& measurement,
                                     const Propagator* propagate,
                                     const InPlacePropagator* propagate_in_place,
                                     const LogLikelihood& log_likelihood,
                                     std::mt19937_64& random);

    Matrix particles_;
    Vector weights_;
    Vector relative_log_weights_; // High part, relative to the largest retained log weight.
    Vector relative_log_tails_;   // Compensated low part for extreme scores, otherwise zero.
    bool compensated_log_weights_{false};
    double resample_ess_fraction_;
    ParticleResampling resampling_;
};

} // namespace control_library

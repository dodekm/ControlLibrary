#include <control_library/particle_filter.hpp>

#include "particle_resampling_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
void refine_large_means(const Matrix& particles, const Vector& weights, double large_offset,
                       Vector& mean) {
    Eigen::Index anchor_index;
    weights.maxCoeff(&anchor_index);
    const double weight_sum = weights.sum();
    for (Eigen::Index col = 0; col < particles.cols(); ++col) {
        if (std::abs(mean(col)) < large_offset)
            continue;
        double lower = particles(anchor_index, col), upper = lower;
        for (Eigen::Index row = 0; row < particles.rows(); ++row) {
            if (weights(row) > 0.0) {
                lower = std::min(lower, particles(row, col));
                upper = std::max(upper, particles(row, col));
            }
        }
        if (lower == upper) {
            mean(col) = lower;
            continue;
        }
        const int exponent = std::ilogb(std::max(std::abs(lower), std::abs(upper)));
        const double anchor = std::scalbn(particles(anchor_index, col), -exponent);
        double offset = 0.0;
        for (Eigen::Index row = 0; row < particles.rows(); ++row) {
            if (weights(row) > 0.0)
                offset += weights(row) * (std::scalbn(particles(row, col), -exponent) - anchor);
        }
        const double scaled_mean = std::clamp(anchor + offset / weight_sum,
                                             std::scalbn(lower, -exponent),
                                             std::scalbn(upper, -exponent));
        mean(col) = std::clamp(std::scalbn(scaled_mean, exponent), lower, upper);
    }
}

ParticleFilterResult summarize(const Matrix& particles, const Vector& weights) {
    ParticleFilterResult result;
    result.weights = weights;
    result.state = Vector::Zero(particles.cols());
    for (Eigen::Index i = 0; i < particles.rows(); ++i)
        result.state.noalias() += weights(i) * particles.row(i).transpose();
    const double large_offset = std::sqrt(std::numeric_limits<double>::max());
    if (!result.state.allFinite() || result.state.cwiseAbs().maxCoeff() >= large_offset)
        refine_large_means(particles, weights, large_offset, result.state);

    // At half of the spacing at DBL_MAX, subtracting an opposite endpoint
    // can exceed binary64 range even if the weighted difference fits.
    const bool wide_center = result.state.cwiseAbs().maxCoeff() >= 0x1p970;
    result.covariance = Matrix::Zero(particles.cols(), particles.cols());
    constexpr Eigen::Index block_size = 256;
    Matrix weighted_block(particles.cols(), std::min(block_size, particles.rows()));
    for (Eigen::Index start = 0; start < particles.rows(); start += block_size) {
        const Eigen::Index count = std::min(block_size, particles.rows() - start);
        for (Eigen::Index column = 0; column < count; ++column) {
            const Eigen::Index particle = start + column;
            const double weight = weights(particle);
            const double root_weight = std::sqrt(weight);
            // Scale before the outer product; an unweighted square can overflow.
            if (!wide_center) {
                weighted_block.col(column) =
                    root_weight * (particles.row(particle).transpose() - result.state);
            } else if (weight == 0.0) {
                weighted_block.col(column).setZero();
            } else {
                for (Eigen::Index row = 0; row < particles.cols(); ++row) {
                    const double value = particles(particle, row);
                    const double center = result.state(row);
                    const double difference = value - center;
                    weighted_block(row, column) = std::isfinite(difference)
                        ? root_weight * difference
                        : (2.0 * root_weight) * (0.5 * value - 0.5 * center);
                }
            }
        }
        result.covariance.selfadjointView<Eigen::Lower>().rankUpdate(
            weighted_block.leftCols(count));
    }
    result.covariance = Matrix(result.covariance.selfadjointView<Eigen::Lower>());
    result.effective_sample_size = 1.0 / weights.squaredNorm();
    if (!result.state.allFinite() || !result.covariance.allFinite()) {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Nonfinite particle estimate";
    }
    return result;
}
} // namespace

ParticleFilter::ParticleFilter(Matrix particles, double resample_ess_fraction,
                               ParticleResampling resampling)
    : particles_(std::move(particles)), resample_ess_fraction_(resample_ess_fraction),
      resampling_(resampling) {
    if (particles_.rows() < 1 || particles_.cols() < 1 || !particles_.allFinite())
        throw std::invalid_argument("Particle set must be nonempty and finite");
    if (!std::isfinite(resample_ess_fraction_) || resample_ess_fraction_ < 0.0 ||
        resample_ess_fraction_ > 1.0)
        throw std::invalid_argument("ESS resampling fraction must be in [0,1]");
    weights_ = Vector::Constant(particles_.rows(), 1.0 / static_cast<double>(particles_.rows()));
}

ParticleFilterResult ParticleFilter::estimate() const {
    return summarize(particles_, weights_);
}

ParticleFilterResult ParticleFilter::update(const Vector& held_input, const Vector& measurement,
                                            const Propagator& propagate,
                                            const LogLikelihood& log_likelihood,
                                            std::mt19937_64& random) {
    return update_impl(held_input, measurement, &propagate, nullptr, log_likelihood, random);
}

ParticleFilterResult ParticleFilter::update_in_place(const Vector& held_input,
                                                     const Vector& measurement,
                                                     const InPlacePropagator& propagate,
                                                     const LogLikelihood& log_likelihood,
                                                     std::mt19937_64& random) {
    return update_impl(held_input, measurement, nullptr, &propagate, log_likelihood, random);
}

ParticleFilterResult ParticleFilter::update_impl(const Vector& held_input, const Vector& measurement,
                                                 const Propagator* propagate,
                                                 const InPlacePropagator* propagate_in_place,
                                                 const LogLikelihood& log_likelihood,
                                                 std::mt19937_64& random) {
    // Reconstruct the prior moments only on failure, before committing any changes.
    const auto failure = [this](const char* message) {
        ParticleFilterResult result = estimate();
        result.status = NumericalStatus::numerical_failure;
        result.message = message;
        return result;
    };
    if ((!propagate && !propagate_in_place) || (propagate && !*propagate) ||
        (propagate_in_place && !*propagate_in_place) || !log_likelihood)
        return failure("Propagation and log-likelihood callbacks are required");
    try {
        const Eigen::Index count = particles_.rows();
        Matrix proposed(count, particles_.cols());
        Vector posterior(count);
        const auto process_next = [&](Eigen::Index i, const Vector& next) -> const char* {
            if (next.size() != particles_.cols() || !next.allFinite())
                return "Propagator returned an invalid state";
            proposed.row(i) = next.transpose();
            const double log_value = log_likelihood(next, measurement);
            if (std::isnan(log_value) || log_value == INFINITY)
                return "Log-likelihood returned NaN or positive infinity";
            posterior(i) = weights_(i) > 0.0 ? log_value : -INFINITY;
            return nullptr;
        };
        if (propagate_in_place) {
            Vector next(particles_.cols());
            for (Eigen::Index i = 0; i < count; ++i) {
                next.setConstant(std::numeric_limits<double>::quiet_NaN());
                (*propagate_in_place)(particles_.row(i).transpose(), held_input, random,
                                      Eigen::Ref<Vector>(next));
                if (const char* error = process_next(i, next))
                    return failure(error);
            }
        } else {
            for (Eigen::Index i = 0; i < count; ++i) {
                Vector next = (*propagate)(particles_.row(i).transpose(), held_input, random);
                if (const char* error = process_next(i, next))
                    return failure(error);
            }
        }

        // Remove the common offset on prior support before adding log weights:
        // at large magnitudes, log(w_i) can be smaller than one likelihood ULP.
        const double max_log_likelihood = posterior.maxCoeff();
        if (!std::isfinite(max_log_likelihood))
            return failure("All particles have zero likelihood");
        if (weights_(0) > 0.0 && (weights_.array() == weights_(0)).all()) {
            // The largest shifted log posterior is the common log prior.
            // Keep the two shifts in the same order as the general path.
            const double common = std::log(weights_(0));
            for (Eigen::Index i = 0; i < count; ++i) {
                const double shifted = (posterior(i) - max_log_likelihood) + common;
                posterior(i) = std::exp(shifted - common);
            }
        } else {
            for (Eigen::Index i = 0; i < count; ++i) {
                if (std::isfinite(posterior(i)))
                    posterior(i) = (posterior(i) - max_log_likelihood) + std::log(weights_(i));
            }
            const double maximum = posterior.maxCoeff();
            for (Eigen::Index i = 0; i < count; ++i)
                posterior(i) = std::exp(posterior(i) - maximum);
        }
        const double sum = posterior.sum();
        if (!(sum > 0.0) || !std::isfinite(sum))
            return failure("Could not normalize particle weights");
        posterior /= sum;
        ParticleFilterResult result = summarize(proposed, posterior);
        if (!result.complete())
            return failure(result.message.c_str());

        if (resampling_ != ParticleResampling::none &&
            result.effective_sample_size < resample_ess_fraction_ * static_cast<double>(count)) {
            Matrix selected(count, particles_.cols());
            detail::ParticleResamplingCdf cdf(posterior);
            std::uniform_real_distribution<double> uniform(0.0, 1.0);
            const bool systematic = resampling_ == ParticleResampling::systematic;
            const double offset = systematic ? uniform(random) / static_cast<double>(count) : 0.0;
            for (Eigen::Index j = 0; j < count; ++j) {
                const double position = systematic ? offset + static_cast<double>(j) / count
                    : (static_cast<double>(j) + uniform(random)) / count;
                selected.row(j) = proposed.row(cdf.select(position));
            }
            particles_.swap(selected);
            weights_.setConstant(1.0 / static_cast<double>(count));
            result.resampled = true;
        } else {
            particles_ = std::move(proposed);
            weights_ = std::move(posterior);
        }
        return result;
    } catch (const std::exception& e) {
        return failure(e.what());
    } catch (...) {
        return failure("Particle update callback failed");
    }
}

} // namespace control_library

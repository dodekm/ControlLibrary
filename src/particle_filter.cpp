#include <control_library/particle_filter.hpp>

#include "particle_resampling_internal.hpp"
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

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

// Keep the low part of a translated mean for covariance. Choosing the most
// heavily weighted particle as origin lets rare, distant support contribute a
// small *weighted* offset without destroying the main cloud's precision.
void refine_coordinate(const Eigen::Ref<const Vector>& x, const Vector& weights, Eigen::Index pivot,
                       double mass, double& mean, double& tail) {
    const double a = x(pivot);
    double d = (weights.array() * (x.array() - a)).sum() / mass;
    if (!std::isfinite(d)) {
        // An unsupported opposite extreme may produce 0*inf; a positive
        // rare weight may make even an overflowing difference representable.
        double sum = 0.0;
        for (Eigen::Index i = 0; i < x.size(); ++i) {
            if (weights(i) == 0.0) continue;
            const double dx = x(i) - a;
            sum += std::isfinite(dx) ? weights(i) * dx
                                     : (2.0 * weights(i)) * (0.5 * x(i) - 0.5 * a);
        }
        d = sum / mass;
    }

    const double s = a + d;
    if (!std::isfinite(s) || (std::signbit(a) != std::signbit(d) &&
                              std::abs(s) < 0.5 * std::abs(a)) ||
        std::abs(s) < (weights.array() * (0.5 * x.array().abs())).sum() / mass) {
        // Widely spread coordinates can put the mean near zero. Summing
        // directly avoids cancellation against a distant anchor.
        double sum = 0.0, residual = 0.0;
        for (Eigen::Index i = 0; i < x.size(); ++i) {
            const double v = weights(i) * x(i);
            const double next = sum + v;
            residual += std::abs(sum) >= std::abs(v) ? (sum - next) + v : (v - next) + sum;
            sum = next;
        }
        mean = (sum + residual) / mass;
        tail = 0.0;
    } else {
        mean = s;
        // FastTwoSum, arranged by magnitude; covariance uses both parts.
        tail = std::abs(a) >= std::abs(d) ? (a - s) + d : (d - s) + a;
    }
}

using LinearMomentSum = detail::QuadraticCostAccumulator;

// Dividing a rounded scaled significand and then rounding a subnormal can
// double-round a value just above or below a half-subnormal midpoint. Recheck
// the rare quotient's rounding boundary against the exact accumulator, with
// the divisor as a finite binary factor and half a subnormal expressed by the
// accumulator's exact half flag (not a separately rounded floating value).
double average_linear_moment(const LinearMomentSum& sum, double mass) {
    auto copy = sum;
    if (mass == 1.0) return copy.finish();
    const auto scaled = copy.finish_scaled();
    double value = std::scalbn(scaled.fraction / mass, scaled.exponent);
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    constexpr double boundary = 2.0 * std::numeric_limits<double>::min();
    if (!std::isfinite(value) || std::abs(value) >= boundary) return value;
    const auto divisor = LinearMomentSum::split(mass);
    const auto quantum = LinearMomentSum::split(tiny);
    for (int attempt = 0; attempt < 8 && std::abs(value) < boundary; ++attempt) {
        const bool odd = (static_cast<std::uint64_t>(std::abs(value) / tiny) & 1U) != 0;
        const auto compare_midpoint = [&](double half_sign) {
            auto difference = sum;
            if (value != 0.0)
                difference.add(LinearMomentSum::split(value), divisor, -1.0, false);
            difference.add(quantum, divisor, half_sign, true);
            return difference.finish_scaled().fraction;
        };
        const double above = compare_midpoint(-1.0);
        if (above > 0.0 || (above == 0.0 && odd)) {
            value = std::nextafter(value, std::numeric_limits<double>::infinity());
            continue;
        }
        const double below = compare_midpoint(1.0);
        if (below < 0.0 || (below == 0.0 && odd)) {
            value = std::nextafter(value, -std::numeric_limits<double>::infinity());
            continue;
        }
        break;
    }
    return value;
}

// A square-root weighted coordinate can itself become subnormal before the
// Gram product, and individual weighted squares can round away or round up
// despite a representable aggregate covariance. Keep ordinary block updates
// for regular variances, then repair the affected small-variance rows and
// nonzero subnormal cross entries directly from the original displayed masses.
void refine_small_linear_moments(const Matrix& particles, const Vector& weights,
                                 ParticleFilterResult& result) {
    constexpr double normal_min = std::numeric_limits<double>::min();
    const Eigen::Index dimensions = particles.cols();
    const bool tiny_variance = (result.covariance.diagonal().array() < normal_min).any();
    const bool tiny_entry = ((result.covariance.array().abs() < normal_min) &&
                             (result.covariance.array() != 0.0)).any();
    if ((!tiny_variance && !tiny_entry) || !result.state.allFinite() || !result.covariance.allFinite())
        return;

    Eigen::Index first = -1, supported = 0;
    bool equal_weights = true;
    for (Eigen::Index i = 0; i < weights.size(); ++i) {
        if (weights(i) == 0.0) continue;
        if (first < 0) first = i;
        else equal_weights = equal_weights && weights(i) == weights(first);
        ++supported;
    }
    if (first < 0) return; // Normalized ordinary mass is nonempty by construction.
    const auto weight_at = [&](Eigen::Index i) {
        return equal_weights && weights(i) > 0.0 ? 1.0 : weights(i);
    };
    // Equal displayed masses may be nonrepresentable as 1/N. Use unit masses
    // and exact support count in this rare path instead of rounding 1/N first.
    double mass = static_cast<double>(supported);
    const auto one = LinearMomentSum::split(1.0);
    if (!equal_weights) {
        LinearMomentSum sum;
        for (Eigen::Index i = 0; i < weights.size(); ++i)
            if (weights(i) != 0.0) sum.add(LinearMomentSum::split(weights(i)), one, 1.0, false);
        mass = sum.finish();
    }
    const auto average = [mass](const LinearMomentSum& sum) {
        return average_linear_moment(sum, mass);
    };
    std::vector<bool> repair(static_cast<std::size_t>(dimensions), false);
    std::vector<bool> constant(static_cast<std::size_t>(dimensions), false);
    for (Eigen::Index j = 0; j < dimensions; ++j) {
        if (result.covariance(j, j) >= normal_min) continue;
        double lower = particles(first, j), upper = lower;
        for (Eigen::Index i = 0; i < weights.size(); ++i) {
            if (weights(i) == 0.0) continue;
            lower = std::min(lower, particles(i, j));
            upper = std::max(upper, particles(i, j));
        }
        if (lower == upper) {
            constant[static_cast<std::size_t>(j)] = true;
            result.state(j) = lower;
            result.covariance.row(j).setZero();
            result.covariance.col(j).setZero();
            continue;
        }
        repair[static_cast<std::size_t>(j)] = true;
        LinearMomentSum mean;
        for (Eigen::Index i = 0; i < weights.size(); ++i)
            if (weights(i) != 0.0 && particles(i, j) != 0.0)
                mean.add(LinearMomentSum::split(particles(i, j)), one, weight_at(i), false);
        // The precise weighted mean lies within the coordinate support hull.
        result.state(j) = std::clamp(average(mean), lower, upper);
    }

    // The rounded center need not be the exact mean, especially for subnormal
    // coordinates. Correct its weighted central moment by the product of the
    // *unrounded* centered first moments before rounding the covariance.
    std::vector<LinearMomentSum::Factor> shifts(static_cast<std::size_t>(dimensions));
    std::vector<bool> have_shift(static_cast<std::size_t>(dimensions), false);
    const auto centered_shift = [&](Eigen::Index j) -> const LinearMomentSum::Factor& {
        const std::size_t index = static_cast<std::size_t>(j);
        if (!have_shift[index]) {
            LinearMomentSum sum;
            for (Eigen::Index i = 0; i < weights.size(); ++i) {
                if (weights(i) == 0.0) continue;
                const double w = weight_at(i);
                if (particles(i, j) != 0.0)
                    sum.add(LinearMomentSum::split(particles(i, j)), one, w, false);
                if (result.state(j) != 0.0)
                    sum.add(LinearMomentSum::split(result.state(j)), one, -w, false);
            }
            const auto scaled = sum.finish_scaled();
            shifts[index] = LinearMomentSum::split(scaled.fraction);
            shifts[index].exponent += scaled.exponent;
            have_shift[index] = true;
        }
        return shifts[index];
    };
    const auto nonzero_factor = [](const LinearMomentSum::Factor& f) {
        return f.digits[0] != 0 || f.digits[1] != 0;
    };
    for (Eigen::Index j = 0; j < dimensions; ++j) {
        if (constant[static_cast<std::size_t>(j)]) continue;
        for (Eigen::Index k = j; k < dimensions; ++k) {
            if (constant[static_cast<std::size_t>(k)]) continue;
            const double ordinary = result.covariance(j, k);
            if (!repair[static_cast<std::size_t>(j)] && !repair[static_cast<std::size_t>(k)] &&
                !(ordinary != 0.0 && std::abs(ordinary) < normal_min)) continue;
            LinearMomentSum sum;
            for (Eigen::Index i = 0; i < weights.size(); ++i) {
                if (weights(i) == 0.0) continue;
                // Expand both centered differences exactly: subtraction can
                // overflow on opposite finite extremes; square-root-weighted
                // coordinates can underflow even if their cross product fits.
                const std::array<double, 2> left{particles(i, j), -result.state(j)};
                const std::array<double, 2> right{particles(i, k), -result.state(k)};
                for (double a : left)
                    for (double b : right)
                        if (a != 0.0 && b != 0.0)
                            sum.add(LinearMomentSum::split(a), LinearMomentSum::split(b), weight_at(i), false);
            }
            const auto& a = centered_shift(j);
            const auto& b = centered_shift(k);
            // Below this factor exponent, even the largest significands and
            // normalization by positive mass cannot affect binary64 output.
            if (nonzero_factor(a) && nonzero_factor(b) && a.exponent + b.exponent >= -2900)
                sum.add(a, b, -1.0 / mass, false);
            const double value = average(sum);
            result.covariance(j, k) = result.covariance(k, j) = value;
        }
    }
}

ParticleFilterResult summarize_linear(const Matrix& particles, const Vector& weights) {
    ParticleFilterResult result;
    result.weights = weights;
    result.state = Vector::Zero(particles.cols());
    for (Eigen::Index i = 0; i < particles.rows(); ++i)
        result.state.noalias() += weights(i) * particles.row(i).transpose();
    const double large_offset = std::sqrt(std::numeric_limits<double>::max());
    if (!result.state.allFinite() || result.state.cwiseAbs().maxCoeff() >= large_offset)
        refine_large_means(particles, weights, large_offset, result.state);

    result.covariance.resize(particles.cols(), particles.cols());
    constexpr Eigen::Index block_size = 256;
    Matrix weighted_block(particles.cols(), std::min(block_size, particles.rows()));
    Vector mean_tail;
    const auto covariance = [&](auto corrected) {
        // An opposite endpoint can overflow an unweighted difference even
        // when the weighted difference fits in binary64.
        const bool wide_center = result.state.cwiseAbs().maxCoeff() >= 0x1p970;
        result.covariance.setZero();
        for (Eigen::Index start = 0; start < particles.rows(); start += block_size) {
            const Eigen::Index count = std::min(block_size, particles.rows() - start);
            for (Eigen::Index column = 0; column < count; ++column) {
                const Eigen::Index particle = start + column;
                const double weight = weights(particle);
                const double root_weight = std::sqrt(weight);
                // Scale before the outer product; an unweighted square can overflow.
                if (!wide_center) {
                    if constexpr (decltype(corrected)::value)
                        weighted_block.col(column) = root_weight *
                            ((particles.row(particle).transpose() - result.state) - mean_tail);
                    else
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
                            ? root_weight * (corrected ? difference - mean_tail(row) : difference)
                            : (2.0 * root_weight) * (0.5 * value - 0.5 * center);
                    }
                }
            }
            result.covariance.selfadjointView<Eigen::Lower>().rankUpdate(
                weighted_block.leftCols(count));
        }
    };
    covariance(std::false_type{});

    // A rough mean can carry up to O(n*epsilon) of the absolute origin
    // into the apparent spread; conversely a nearly cancelling mean may lose
    // all its digits. Use the measured spread, not the range of the support:
    // a negligible nonzero outlier is not a reason to bypass refinement.
    const double root_eps = std::sqrt(std::numeric_limits<double>::epsilon());
    const double compact = std::min(0.125, (static_cast<double>(particles.rows()) + 4.0) * root_eps);
    Eigen::Index pivot = -1;
    double mass = 0.0;
    bool recenter = false;
    for (Eigen::Index col = 0; col < particles.cols(); ++col) {
        const double magnitude = std::abs(result.state(col));
        const double spread = std::sqrt(result.covariance(col, col));
        const bool tight = !std::isfinite(spread) || spread <= compact * magnitude;
        // A mean below 1/1024 of the spread has lost at least ten bits of
        // relative scale; refine the mean independently of the covariance.
        if (!tight && magnitude > 0x1p-10 * spread) continue;
        if (pivot < 0) {
            weights.maxCoeff(&pivot);
            mass = weights.sum();
            mean_tail = Vector::Zero(particles.cols());
        }
        const double previous = result.state(col);
        refine_coordinate(particles.col(col), weights, pivot, mass, result.state(col), mean_tail(col));
        const double change = std::abs(result.state(col) - previous) + std::abs(mean_tail(col));
        // A center shift small compared with the spread changes a central
        // second moment quadratically. Reuse it if below relative roundoff.
        recenter = recenter || (change != 0.0 && (tight || change > root_eps * spread));
    }
    if (recenter) covariance(std::true_type{});
    result.covariance = Matrix(result.covariance.selfadjointView<Eigen::Lower>());
    refine_small_linear_moments(particles, weights, result);
    if (!result.state.allFinite() || !result.covariance.allFinite() ||
        (result.covariance.diagonal().array() < 0.0).any()) {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Nonfinite particle estimate";
    }
    return result;
}
// Linear display weights can be zero or inaccurately rounded in the subnormal
// range even when their products with large states or state products matter.
// Retain a scaled binary representation of these rare probabilities, without
// materializing the tiny probability or the potentially overflowing product.
using MomentSum = detail::QuadraticCostAccumulator;
struct RareMass {
    Eigen::Index particle;
    MomentSum::Factor factor;
};

bool nonzero(const MomentSum::Factor& factor) {
    return factor.digits[0] != 0 || factor.digits[1] != 0;
}

MomentSum::Factor scaled_factor(const MomentSum::Scaled& value) {
    auto factor = MomentSum::split(value.fraction);
    factor.exponent += value.exponent;
    return factor;
}

MomentSum::Factor log_mass_factor(double relative_log, double relative_tail, double largest_weight) {
    // Even the largest finite squared coordinate, summed over every possible
    // Eigen::Index row, cannot make exp(-8192) contribute a binary64 moment.
    if (relative_log < -8192.0)
        return {};
    constexpr double log2e = 1.4426950408889634074;
    constexpr double ln2_high = 0x1.62e42fefa39efp-1;
    constexpr double ln2_low = 2.3190468138462995584e-17;
    const int exponent = static_cast<int>(std::floor(relative_log * log2e));
    const double remainder =
        std::fma(-static_cast<double>(exponent), ln2_high, relative_log) -
        static_cast<double>(exponent) * ln2_low + relative_tail;
    auto factor = MomentSum::split(std::exp(remainder) * largest_weight);
    factor.exponent += exponent;
    return factor;
}

void add_weighted_product(MomentSum& sum, const MomentSum::Factor& mass,
                          double a, double b, double sign = 1.0) {
    if (a == 0.0 || b == 0.0 || !nonzero(mass))
        return;
    const auto left = MomentSum::split(a);
    const auto right = MomentSum::split(b);
    // Each factor has at most 53 significant bits. A product with this low
    // base exponent is far below the smallest representable binary64 number,
    // even accumulated over all addressable rows. It is also below the
    // exact accumulator's designed range for ordinary binary64 operands.
    if (mass.exponent + left.exponent + right.exponent < -3000)
        return;
    sum.add(mass, left, sign * b, false);
}

void add_shift_product(MomentSum& sum, const MomentSum::Factor& a,
                       const MomentSum::Factor& b) {
    if (nonzero(a) && nonzero(b) && a.exponent + b.exponent >= -2900)
        sum.add(a, b, -1.0, false);
}

// ESS is invariant under a common weight scaling. Linear display weights
// are rounded individually and need not sum to exactly one. In particular,
// equal finite log masses have an exact ESS equal to their support count,
// not a rounded reciprocal that can cross a strict resampling threshold.
double effective_sample_size(const Vector& weights, const Vector& relative_log_weights,
                             const Vector& relative_log_tails) {
    Eigen::Index supported = 0;
    bool uniform = true;
    for (Eigen::Index i = 0; i < relative_log_weights.size(); ++i) {
        const double log_weight = relative_log_weights(i);
        if (log_weight == -INFINITY) continue;
        ++supported;
        uniform = uniform && log_weight == 0.0 && relative_log_tails(i) == 0.0;
    }
    if (uniform) return static_cast<double>(supported);
    const double mass = weights.sum();
    const double ess = (mass * mass) / weights.squaredNorm();
    // Roundoff cannot create effective particles beyond the finite support.
    return std::clamp(ess, 1.0, static_cast<double>(supported));
}

ParticleFilterResult summarize(const Matrix& particles, const Vector& weights,
                               const Vector& relative_log_weights, const Vector& relative_log_tails) {
    const double ess = effective_sample_size(weights, relative_log_weights, relative_log_tails);
    const auto ordinary_moments = [&] {
        ParticleFilterResult result = summarize_linear(particles, weights);
        result.effective_sample_size = ess;
        return result;
    };
    constexpr double normal_min = std::numeric_limits<double>::min();
    // Fast path: existing block rank updates and moment refinement.
    if (!(weights.array() < normal_min).any())
        return ordinary_moments();
    std::vector<RareMass> rare;
    const double largest_weight = weights.maxCoeff();
    int coordinate_exponent = 0;
    bool have_bound = false;
    for (Eigen::Index i = 0; i < weights.size(); ++i) {
        if (weights(i) >= normal_min || !std::isfinite(relative_log_weights(i)))
            continue;
        if (!have_bound) {
            std::frexp(particles.cwiseAbs().maxCoeff(), &coordinate_exponent);
            have_bound = true;
        }
        // Twice the global coordinate bound covers every centered difference.
        // A log-coordinate prefilter has four bits of conservative slack;
        // it does not depend on first materializing a rare mass. Below 2^-1200
        // even the sum over all addressable rows (<=2^64) rounds to zero.
        const int difference_exponent = std::max(0, coordinate_exponent + 1);
        if (relative_log_weights(i) * 1.4426950408889634074 +
                2.0 * difference_exponent < -1204.0)
            continue;
        const auto factor = log_mass_factor(relative_log_weights(i), relative_log_tails(i), largest_weight);
        // Replace subnormal display masses with their scaled log-coordinate
        // masses unless they provably cannot contribute a representable moment.
        if (!nonzero(factor) || factor.exponent + 53 + 2 * difference_exponent < -1200)
            continue;
        rare.push_back({i, factor});
    }
    if (rare.empty())
        return ordinary_moments();

    Vector ordinary_weights = weights;
    for (const auto& mass : rare)
        ordinary_weights(mass.particle) = 0.0;
    ParticleFilterResult result = summarize_linear(particles, ordinary_weights);
    result.weights = weights; // ESS uses the full displayed masses/log support.
    result.effective_sample_size = ess;
    if (!result.complete())
        return result;

    // The total rare mass is << machine precision for any addressable particle
    // count. The ordinary group's normalized mass is therefore one in binary64.
    // Use its robust center and covariance, then add rare centered moments:
    // delta = sum p_i (x_i - ordinary_mean);
    // mean = ordinary_mean + delta;
    // cov = ordinary_cov + sum p_i (x_i-ordinary_mean)(x_i-ordinary_mean)^T
    //       - delta delta^T.
    // In particular, do not add a rounded-away probability times an infinite
    // centered square, or square a separately rounded root-weighted entry.
    const Vector center = result.state;
    const Eigen::Index dimensions = particles.cols();
    std::vector<MomentSum::Factor> shifts(static_cast<std::size_t>(dimensions));
    const auto one = MomentSum::split(1.0);
    for (Eigen::Index j = 0; j < dimensions; ++j) {
        MomentSum delta;
        for (const auto& mass : rare) {
            add_weighted_product(delta, mass.factor, particles(mass.particle, j), 1.0);
            add_weighted_product(delta, mass.factor, center(j), 1.0, -1.0);
        }
        MomentSum total = delta;
        if (center(j) != 0.0)
            total.add(MomentSum::split(center(j)), one, 1.0, false);
        result.state(j) = total.finish();
        shifts[static_cast<std::size_t>(j)] = scaled_factor(delta.finish_scaled());
    }
    for (Eigen::Index j = 0; j < dimensions; ++j) {
        for (Eigen::Index k = j; k < dimensions; ++k) {
            MomentSum sum;
            if (result.covariance(j, k) != 0.0)
                sum.add(MomentSum::split(result.covariance(j, k)), one, 1.0, false);
            for (const auto& mass : rare) {
                const double a = particles(mass.particle, j);
                const double b = particles(mass.particle, k);
                // Expand both centered differences exactly; either a-b,
                // or an unweighted cross product, may overflow before scaling.
                add_weighted_product(sum, mass.factor, a, b);
                add_weighted_product(sum, mass.factor, a, center(k), -1.0);
                add_weighted_product(sum, mass.factor, center(j), b, -1.0);
                add_weighted_product(sum, mass.factor, center(j), center(k));
            }
            add_shift_product(sum, shifts[static_cast<std::size_t>(j)],
                              shifts[static_cast<std::size_t>(k)]);
            const double value = sum.finish();
            result.covariance(j, k) = result.covariance(k, j) = value;
        }
    }
    if (!result.state.allFinite() || !result.covariance.allFinite() ||
        (result.covariance.diagonal().array() < 0.0).any()) {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Unrepresentable particle moments including finite rare log weights";
    }
    return result;
}

// Compare unnormalized scores without forming a potentially overflowing or
// near-cancelling difference. Each finite score consists of its incoming log
// weight (high and compensated low parts) and log likelihood; the exact
// six-term signed sum is small in work relative to the rare range/cancellation
// case that needs this path.
using LogScoreSum = detail::QuadraticCostAccumulator;

LogScoreSum log_score_difference(const Vector& likelihoods, const Vector& prior,
                                const Vector& tails, Eigen::Index i, Eigen::Index j) {
    LogScoreSum sum;
    const auto one = LogScoreSum::split(1.0);
    const auto add = [&](double value, double sign) {
        if (value != 0.0)
            sum.add(LogScoreSum::split(value), one, sign, false);
    };
    add(likelihoods(i), 1.0);
    add(prior(i), 1.0);
    add(tails(i), 1.0);
    add(likelihoods(j), -1.0);
    add(prior(j), -1.0);
    add(tails(j), -1.0);
    return sum;
}

bool exact_relative_log_weights(const Vector& likelihoods, const Vector& prior,
                                const Vector& prior_tails, Vector& relative, Vector& relative_tails) {
    Eigen::Index best = -1;
    for (Eigen::Index i = 0; i < likelihoods.size(); ++i) {
        if (!std::isfinite(likelihoods(i))) continue;
        if (best < 0 ||
            log_score_difference(likelihoods, prior, prior_tails, i, best).finish_scaled().fraction > 0.0)
            best = i;
    }
    if (best < 0) return false;
    relative_tails.resize(relative.size());
    const auto one = LogScoreSum::split(1.0);
    for (Eigen::Index i = 0; i < likelihoods.size(); ++i) {
        if (!std::isfinite(likelihoods(i))) {
            relative(i) = -INFINITY;
            relative_tails(i) = 0.0;
            continue;
        }
        if (i == best) {
            relative(i) = relative_tails(i) = 0.0;
            continue;
        }
        // Keep the exact score difference's residual after rounding its high
        // part. A unit change at -2^54, for example, is invisible in that high
        // part but can determine the posterior after later counterevidence.
        auto exact = log_score_difference(likelihoods, prior, prior_tails, i, best);
        auto rounded = exact;
        const double high = rounded.finish();
        if (!std::isfinite(high) || high > 0.0) return false;
        if (high != 0.0) exact.add(LogScoreSum::split(high), one, -1.0, false);
        const double tail = exact.finish();
        if (!std::isfinite(tail) || (high == 0.0 && tail > 0.0)) return false;
        relative(i) = high;
        relative_tails(i) = tail;
    }
    return true;
}

double compensated_linear_weight(double high, double tail) {
    if (high == -INFINITY || high < -8192.0) return 0.0;
    if (tail == 0.0) return std::exp(high);
    if (high > -700.0) return std::exp(high) * std::exp(tail);
    // Near the subnormal probability range, round the mass only after the
    // low log part has been included in the reduced exponential argument.
    constexpr double log2e = 1.4426950408889634074;
    constexpr double ln2_high = 0x1.62e42fefa39efp-1;
    constexpr double ln2_low = 2.3190468138462995584e-17;
    const int exponent = static_cast<int>(std::floor(high * log2e));
    const double remainder = std::fma(-static_cast<double>(exponent), ln2_high, high) -
                             static_cast<double>(exponent) * ln2_low + tail;
    return std::scalbn(std::exp(remainder), exponent);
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
    relative_log_weights_ = Vector::Zero(particles_.rows());
    relative_log_tails_ = Vector::Zero(particles_.rows());
}

ParticleFilterResult ParticleFilter::estimate() const {
    return summarize(particles_, weights_, relative_log_weights_, relative_log_tails_);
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
            posterior(i) = relative_log_weights_(i) != -INFINITY ? log_value : -INFINITY;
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

        // A displayed linear weight can round to zero despite finite log
        // support. Keep the relative log scores themselves until resampling,
        // so later observations can restore a strongly disfavored particle.
        const double max_log_likelihood = posterior.maxCoeff();
        if (!std::isfinite(max_log_likelihood))
            return failure("All particles have zero likelihood");

        // Both log arrays contain finite values or negative infinity. Since
        // max_log_likelihood is finite, vectorized subtraction/addition cannot
        // produce NaN or positive infinity.
        Vector next_relative_logs =
            ((posterior.array() - max_log_likelihood) + relative_log_weights_.array()).matrix();
        const double maximum = next_relative_logs.maxCoeff();
        const bool require_exact = compensated_log_weights_ || maximum < -0x1p20 ||
            ((posterior.array() != -INFINITY) && (next_relative_logs.array() < -0x1p20)).any();
        // Guard either a widely displaced score (including a rare score while
        // the dominant score is near zero) or a previously retained low part.
        // Preserve the residual so later evidence does not erase small
        // relative differences between strongly disfavored particles.
        Vector next_relative_tails;
        if (require_exact) {
            if (!exact_relative_log_weights(posterior, relative_log_weights_, relative_log_tails_,
                                            next_relative_logs, next_relative_tails))
                return failure("Finite relative particle log weight exceeds representable range");
            for (Eigen::Index i = 0; i < count; ++i)
                posterior(i) = compensated_linear_weight(next_relative_logs(i), next_relative_tails(i));
        } else {
            for (Eigen::Index i = 0; i < count; ++i) {
                next_relative_logs(i) -= maximum;
                posterior(i) = std::exp(next_relative_logs(i));
            }
        }
        const double sum = posterior.sum();
        if (!(sum > 0.0) || !std::isfinite(sum))
            return failure("Could not normalize particle weights");
        posterior /= sum;
        const Vector& posterior_tails = require_exact ? next_relative_tails : relative_log_tails_;
        ParticleFilterResult result = summarize(proposed, posterior, next_relative_logs, posterior_tails);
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
            relative_log_weights_.setZero();
            relative_log_tails_.setZero();
            compensated_log_weights_ = false;
            result.resampled = true;
        } else {
            particles_ = std::move(proposed);
            weights_ = std::move(posterior);
            relative_log_weights_ = std::move(next_relative_logs);
            if (require_exact) {
                compensated_log_weights_ = (next_relative_tails.array() != 0.0).any();
                relative_log_tails_ = std::move(next_relative_tails);
            }
        }
        return result;
    } catch (const std::exception& e) {
        return failure(e.what());
    } catch (...) {
        return failure("Particle update callback failed");
    }
}

} // namespace control_library

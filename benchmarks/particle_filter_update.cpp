#include <control_library/particle_filter.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    Matrix particles;
    Vector input;
    Vector measurement;
    double likelihood_variance{1.4};
};

struct Reference {
    Matrix proposed;
    Vector weights;
    Vector mean;
    Matrix covariance;
    Vector stored_weights;
    double effective_sample_size{0.0};
    bool resampled{false};
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Matrix make_particles(Eigen::Index count, Eigen::Index dimension) {
    Matrix particles(count, dimension);
    for (Eigen::Index row = 0; row < count; ++row) {
        for (Eigen::Index column = 0; column < dimension; ++column) {
            const double i = static_cast<double>(row + 1);
            const double j = static_cast<double>(column + 1);
            particles(row, column) = std::sin(0.003 * i * j) + std::cos(0.017 * i + 0.02 * j);
        }
    }
    return particles;
}

Workload make_workload(Eigen::Index count, Eigen::Index dimension) {
    Workload workload;
    workload.particles = make_particles(count, dimension);
    workload.input.resize(dimension);
    workload.measurement.resize(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        workload.input[i] = 0.1 * std::sin(0.07 * static_cast<double>(i + 1));
        workload.measurement[i] = 0.25 * std::cos(0.11 * static_cast<double>(i + 1));
    }
    return workload;
}

Vector deterministic_transition(const Vector& state, const Vector& input) {
    Vector next(state.size());
    for (Eigen::Index i = 0; i < state.size(); ++i) {
        const Eigen::Index neighbor = (i + 1) % state.size();
        next[i] = 0.92 * state[i] + 0.035 * std::sin(state[neighbor]) + 0.02 * input[i];
    }
    return next;
}

double deterministic_log_likelihood(const Vector& state, const Vector& measurement,
                                    double variance) {
    double squared_error = 0.0;
    for (Eigen::Index i = 0; i < state.size(); ++i) {
        const double residual = state[i] - measurement[i];
        squared_error += residual * residual;
    }
    return -0.5 * squared_error / variance;
}

Reference make_reference(const Workload& workload, ParticleResampling resampling,
                         double resample_fraction) {
    const Eigen::Index count = workload.particles.rows();
    const Eigen::Index dimension = workload.particles.cols();
    Reference reference{Matrix(count, dimension), Vector(count), Vector(dimension),
                        Matrix::Zero(dimension, dimension), Vector::Zero(count)};

    Vector log_likelihoods(count);
    double largest = -std::numeric_limits<double>::infinity();
    for (Eigen::Index i = 0; i < count; ++i) {
        const Vector next = deterministic_transition(workload.particles.row(i).transpose(),
                                                     workload.input);
        reference.proposed.row(i) = next.transpose();
        log_likelihoods[i] =
            deterministic_log_likelihood(next, workload.measurement, workload.likelihood_variance);
        largest = std::max(largest, log_likelihoods[i]);
    }
    long double weight_sum = 0.0L;
    for (Eigen::Index i = 0; i < count; ++i) {
        const long double unnormalized = std::exp(log_likelihoods[i] - largest);
        reference.weights[i] = static_cast<double>(unnormalized);
        weight_sum += unnormalized;
    }
    for (Eigen::Index i = 0; i < count; ++i)
        reference.weights[i] = static_cast<double>(reference.weights[i] / weight_sum);

    std::vector<long double> mean(static_cast<std::size_t>(dimension), 0.0L);
    for (Eigen::Index particle = 0; particle < count; ++particle) {
        for (Eigen::Index coordinate = 0; coordinate < dimension; ++coordinate) {
            mean[static_cast<std::size_t>(coordinate)] +=
                static_cast<long double>(reference.weights[particle]) *
                reference.proposed(particle, coordinate);
        }
    }
    for (Eigen::Index coordinate = 0; coordinate < dimension; ++coordinate)
        reference.mean[coordinate] = static_cast<double>(mean[static_cast<std::size_t>(coordinate)]);

    std::vector<long double> covariance(static_cast<std::size_t>(dimension * dimension), 0.0L);
    long double squared_weight_sum = 0.0L;
    for (Eigen::Index particle = 0; particle < count; ++particle) {
        const long double weight = reference.weights[particle];
        squared_weight_sum += weight * weight;
        for (Eigen::Index row = 0; row < dimension; ++row) {
            const long double left = reference.proposed(particle, row) - reference.mean[row];
            for (Eigen::Index column = 0; column < dimension; ++column) {
                const long double right =
                    reference.proposed(particle, column) - reference.mean[column];
                covariance[static_cast<std::size_t>(row * dimension + column)] +=
                    weight * left * right;
            }
        }
    }
    for (Eigen::Index row = 0; row < dimension; ++row) {
        for (Eigen::Index column = 0; column < dimension; ++column) {
            reference.covariance(row, column) =
                static_cast<double>(covariance[static_cast<std::size_t>(row * dimension + column)]);
        }
    }
    reference.effective_sample_size = static_cast<double>(1.0L / squared_weight_sum);
    reference.resampled = resampling != ParticleResampling::none &&
                          reference.effective_sample_size < resample_fraction * count;
    reference.stored_weights = reference.resampled
                                   ? Vector::Constant(count, 1.0 / static_cast<double>(count))
                                   : reference.weights;
    return reference;
}

Matrix resampled_particles(const Matrix& proposed, const Vector& weights,
                           ParticleResampling resampling, std::uint64_t seed) {
    const Eigen::Index count = proposed.rows();
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Matrix selected(count, proposed.cols());
    Eigen::Index index = 0;
    double cumulative = weights[0];
    const double systematic_offset = resampling == ParticleResampling::systematic
                                         ? uniform(random) / static_cast<double>(count)
                                         : 0.0;
    for (Eigen::Index sample = 0; sample < count; ++sample) {
        const double position = resampling == ParticleResampling::systematic
                                    ? systematic_offset + static_cast<double>(sample) / count
                                    : (static_cast<double>(sample) + uniform(random)) /
                                          static_cast<double>(count);
        while (index + 1 < count && position > cumulative)
            cumulative += weights[++index];
        selected.row(sample) = proposed.row(index);
    }
    return selected;
}

void validate_result(const ParticleFilterResult& result, const ParticleFilter& filter,
                     const Reference& reference, ParticleResampling resampling,
                     std::uint64_t seed) {
    const double mean_scale = std::max(1.0, reference.mean.stableNorm());
    const double covariance_scale = std::max(1.0, reference.covariance.stableNorm());
    const Matrix expected_stored_particles =
        reference.resampled
            ? resampled_particles(reference.proposed, result.weights, resampling, seed)
            : reference.proposed;
    const double mean_error = (result.state - reference.mean).stableNorm();
    const double covariance_error = (result.covariance - reference.covariance).stableNorm();
    const double weight_error = (result.weights - reference.weights).stableNorm();
    const double ess_error = std::abs(result.effective_sample_size - reference.effective_sample_size);
    const double stored_particle_error =
        (filter.particles() - expected_stored_particles).stableNorm();
    const double stored_weight_error = (filter.weights() - reference.stored_weights).stableNorm();
    if (!result.complete() || result.resampled != reference.resampled ||
        mean_error > 2e-11 * mean_scale || covariance_error > 2e-11 * covariance_scale ||
        weight_error > 2e-12 || ess_error > 1e-8 || stored_particle_error != 0.0 ||
        stored_weight_error > 2e-12) {
        std::ostringstream message;
        message << std::setprecision(17) << "Particle update reference errors: mean=" << mean_error
                << ", covariance=" << covariance_error << ", weights=" << weight_error
                << ", ESS=" << ess_error << ", selected=" << stored_particle_error
                << ", stored_weights=" << stored_weight_error << ", complete=" << result.complete()
                << ", resampled=" << result.resampled << '/' << reference.resampled;
        throw std::runtime_error(message.str());
    }
}

void benchmark_case(const Workload& workload, ParticleResampling resampling,
                    const char* resampling_name, double resample_fraction,
                    bool include_in_place) {
    constexpr std::uint64_t seed = 0x5EED1234ULL;
    const Reference reference = make_reference(workload, resampling, resample_fraction);
    const ParticleFilter::Propagator propagator =
        [](const Vector& state, const Vector& input, std::mt19937_64&) {
            return deterministic_transition(state, input);
        };
    const ParticleFilter::LogLikelihood likelihood =
        [&workload](const Vector& state, const Vector& measurement) {
            return deterministic_log_likelihood(state, measurement, workload.likelihood_variance);
        };
#if defined(CONTROLLIBRARY_HAS_IN_PLACE_PARTICLE_PROPAGATOR)
    const ParticleFilter::InPlacePropagator in_place_propagator =
        [](const Vector& state, const Vector& input, std::mt19937_64&, Eigen::Ref<Vector> next) {
            for (Eigen::Index i = 0; i < state.size(); ++i) {
                const Eigen::Index neighbor = (i + 1) % state.size();
                next[i] = 0.92 * state[i] + 0.035 * std::sin(state[neighbor]) + 0.02 * input[i];
            }
        };
#endif
    constexpr int repetitions = 9;
    constexpr int updates_per_batch = 4;
    std::vector<double> returned_timings;
    returned_timings.reserve(repetitions);
#if defined(CONTROLLIBRARY_HAS_IN_PLACE_PARTICLE_PROPAGATOR)
    std::vector<double> in_place_timings;
    in_place_timings.reserve(repetitions);
#else
    (void)include_in_place;
#endif
    const auto run_batch = [&](bool use_in_place) {
        std::vector<ParticleFilter> filters;
        std::vector<std::mt19937_64> random_engines;
        std::vector<ParticleFilterResult> results;
        filters.reserve(updates_per_batch);
        random_engines.reserve(updates_per_batch);
        results.reserve(updates_per_batch);
        for (int update = 0; update < updates_per_batch; ++update) {
            filters.emplace_back(workload.particles, resample_fraction, resampling);
            random_engines.emplace_back(seed);
        }
        const auto start = Clock::now();
        for (int update = 0; update < updates_per_batch; ++update) {
#if defined(CONTROLLIBRARY_HAS_IN_PLACE_PARTICLE_PROPAGATOR)
            if (use_in_place) {
                results.push_back(filters[static_cast<std::size_t>(update)].update_in_place(
                    workload.input, workload.measurement, in_place_propagator, likelihood,
                    random_engines[static_cast<std::size_t>(update)]));
            } else
#else
            (void)use_in_place;
#endif
            {
                results.push_back(filters[static_cast<std::size_t>(update)].update(
                    workload.input, workload.measurement, propagator, likelihood,
                    random_engines[static_cast<std::size_t>(update)]));
            }
        }
        const double elapsed =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        for (int update = 0; update < updates_per_batch; ++update)
            validate_result(results[static_cast<std::size_t>(update)],
                            filters[static_cast<std::size_t>(update)], reference, resampling, seed);
        return elapsed / static_cast<double>(updates_per_batch);
    };
    for (int warmup = 0; warmup < 2; ++warmup) {
#if defined(CONTROLLIBRARY_HAS_IN_PLACE_PARTICLE_PROPAGATOR)
        if (!include_in_place) {
            (void)run_batch(false);
        } else if (warmup % 2 == 0) {
            (void)run_batch(false);
            (void)run_batch(true);
        } else {
            (void)run_batch(true);
            (void)run_batch(false);
        }
#else
        (void)run_batch(false);
#endif
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
#if defined(CONTROLLIBRARY_HAS_IN_PLACE_PARTICLE_PROPAGATOR)
        if (!include_in_place) {
            returned_timings.push_back(run_batch(false));
        } else if (repetition % 2 == 0) {
            returned_timings.push_back(run_batch(false));
            in_place_timings.push_back(run_batch(true));
        } else {
            in_place_timings.push_back(run_batch(true));
            returned_timings.push_back(run_batch(false));
        }
#else
        returned_timings.push_back(run_batch(false));
#endif
    }
    const double ess_fraction = reference.effective_sample_size /
                                static_cast<double>(workload.particles.rows());
    std::cout << "Particle filter update, particles=" << workload.particles.rows()
              << ", state dimension=" << workload.particles.cols() << ", resampling="
              << resampling_name << ", median of 9 batches of 4 updates after two warmups\n"
              << std::setprecision(10) << "callback=return-vector median " << median(returned_timings)
              << " ms, range " << *std::min_element(returned_timings.begin(), returned_timings.end())
              << " to " << *std::max_element(returned_timings.begin(), returned_timings.end())
              << " ms\n";
#if defined(CONTROLLIBRARY_HAS_IN_PLACE_PARTICLE_PROPAGATOR)
    if (include_in_place) {
        std::cout << "callback=in-place median " << median(in_place_timings) << " ms, range "
                  << *std::min_element(in_place_timings.begin(), in_place_timings.end()) << " to "
                  << *std::max_element(in_place_timings.begin(), in_place_timings.end()) << " ms\n";
    }
#endif
    std::cout << "ESS fraction " << ess_fraction << ", resampled "
              << (reference.resampled ? "yes" : "no") << ", posterior checksum "
              << reference.mean.sum() + reference.covariance.trace() << '\n';
}

void benchmark_dimension(Eigen::Index count, Eigen::Index dimension, bool include_in_place) {
    const Workload workload = make_workload(count, dimension);
    benchmark_case(workload, ParticleResampling::none, "none", 0.0, include_in_place);
    benchmark_case(workload, ParticleResampling::systematic, "systematic", 0.999999,
                   include_in_place);
    benchmark_case(workload, ParticleResampling::stratified, "stratified", 0.999999,
                   include_in_place);
}

void benchmark_sequence(Eigen::Index count, Eigen::Index dimension, bool resampling) {
    constexpr int steps = 12;
    constexpr double fraction = 0.8;
    const Matrix initial = make_particles(count, dimension);
    const auto run = [&](bool verify) {
        ParticleFilter filter(initial, fraction,
                              resampling ? ParticleResampling::systematic : ParticleResampling::none);
        std::mt19937_64 random(0x73019ULL);
        int resampled_count = 0;
        double checksum = 0.0;
        for (int step = 0; step < steps; ++step) {
            Vector input(dimension), measurement(dimension);
            for (Eigen::Index j = 0; j < dimension; ++j) {
                input(j) = 0.1 * std::sin(0.13 * step + 0.07 * j);
                measurement(j) = 0.4 * std::cos(0.21 * step + 0.11 * j);
            }
            Vector prior;
            Matrix proposed;
            Eigen::Index row = 0;
            if (verify) { prior = filter.weights(); proposed.resize(count, dimension); }
            const ParticleFilter::Propagator propagate = [&](const Vector& state, const Vector& held,
                                                              std::mt19937_64& rng) -> Vector {
                Vector next = deterministic_transition(state, held);
                for (Eigen::Index j = 0; j < dimension; ++j) {
                    // Fixed random-bit mapping avoids implementation-specific normal distributions.
                    const double uniform = static_cast<double>(rng() >> 11) * 0x1p-53;
                    next(j) += 0.04 * (2.0 * uniform - 1.0);
                }
                if (verify) proposed.row(row++) = next.transpose();
                return next;
            };
            const ParticleFilter::LogLikelihood likelihood = [](const Vector& x, const Vector& y) {
                return deterministic_log_likelihood(x, y, 0.7);
            };
            const auto result = filter.update(input, measurement, propagate, likelihood, random);
            if (!result.complete() || !result.state.allFinite() || !result.covariance.allFinite() ||
                !result.weights.allFinite() || !std::isfinite(result.effective_sample_size))
                throw std::runtime_error("Particle sequence update failed");
            if (verify) {
                if (row != count) throw std::runtime_error("Particle propagation count mismatch");
                Vector log_weight(count);
                for (Eigen::Index i = 0; i < count; ++i)
                    log_weight(i) = std::log(prior(i)) +
                        deterministic_log_likelihood(proposed.row(i).transpose(), measurement, 0.7);
                const double maximum = log_weight.maxCoeff();
                Vector weights = (log_weight.array() - maximum).exp();
                weights /= weights.sum();
                std::vector<long double> sums(static_cast<std::size_t>(dimension), 0.0L);
                long double squares = 0.0L;
                for (Eigen::Index i = 0; i < count; ++i) {
                    squares += static_cast<long double>(weights(i)) * weights(i);
                    for (Eigen::Index j = 0; j < dimension; ++j)
                        sums[static_cast<std::size_t>(j)] += static_cast<long double>(weights(i)) * proposed(i, j);
                }
                Vector mean(dimension);
                for (Eigen::Index j = 0; j < dimension; ++j) mean(j) = static_cast<double>(sums[static_cast<std::size_t>(j)]);
                Matrix covariance = Matrix::Zero(dimension, dimension);
                for (Eigen::Index i = 0; i < count; ++i) {
                    const Vector delta = proposed.row(i).transpose() - mean;
                    covariance.noalias() += weights(i) * delta * delta.transpose();
                }
                const double ess = static_cast<double>(1.0L / squares);
                const bool expected_resample = resampling && ess < fraction * count;
                if ((result.weights - weights).norm() > 2e-11 ||
                    (result.state - mean).norm() > 2e-10 * (1.0 + mean.norm()) ||
                    (result.covariance - covariance).norm() > 2e-10 * (1.0 + covariance.norm()) ||
                    std::abs(result.effective_sample_size - ess) > 1e-8 * count ||
                    result.resampled != expected_resample)
                    throw std::runtime_error("Particle sequence posterior reference mismatch");
                if (expected_resample) {
                    if ((filter.weights().array() - 1.0 / count).abs().maxCoeff() > 1e-14)
                        throw std::runtime_error("Resampled weights are not uniform");
                    std::vector<std::pair<double, Eigen::Index>> keys;
                    keys.reserve(static_cast<std::size_t>(count));
                    for (Eigen::Index i = 0; i < count; ++i) keys.emplace_back(proposed(i, 0), i);
                    std::sort(keys.begin(), keys.end());
                    for (Eigen::Index i = 0; i < count; ++i) {
                        const double key = filter.particles()(i, 0);
                        auto found = std::lower_bound(keys.begin(), keys.end(),
                                                      std::make_pair(key, Eigen::Index{0}));
                        bool match = false;
                        for (; found != keys.end() && found->first == key; ++found)
                            match |= (filter.particles().row(i) - proposed.row(found->second)).isZero(0.0);
                        if (!match)
                            throw std::runtime_error("Resampled particle not in proposal set");
                    }
                } else if ((filter.particles() - proposed).norm() != 0.0 ||
                           (filter.weights() - weights).norm() > 2e-11) {
                    throw std::runtime_error("Unresampled particle state differs");
                }
            }
            resampled_count += result.resampled;
            checksum += result.state.sum() + result.covariance.trace() + result.effective_sample_size;
        }
        if (resampling && resampled_count == 0)
            throw std::runtime_error("Sequence did not exercise resampling");
        return std::pair<int, double>{resampled_count, checksum};
    };
    const auto reference = run(true);
    for (int warmup = 0; warmup < 2; ++warmup) (void)run(false);
    std::vector<double> times;
    for (int repetition = 0; repetition < 7; ++repetition) {
        const auto start = Clock::now();
        const auto result = run(false);
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        if (result.first != reference.first ||
            std::abs(result.second - reference.second) > 1e-10 * (1.0 + std::abs(reference.second)))
            throw std::runtime_error("Particle sequence repeat differs");
    }
    std::cout << "Particle sequence, particles=" << count << ", dimension=" << dimension
              << ", resampling=" << (resampling ? "systematic" : "none")
              << ", median ms=" << median(times) << ", range="
              << *std::min_element(times.begin(), times.end()) << ".."
              << *std::max_element(times.begin(), times.end()) << ", resampled=" << reference.first
              << ", checksum=" << std::setprecision(12) << reference.second << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc == 2 && std::string(argv[1]) == "--sequence") {
            benchmark_sequence(512, 4, false);
            benchmark_sequence(512, 4, true);
            benchmark_sequence(2048, 8, false);
            benchmark_sequence(2048, 8, true);
            return 0;
        }
        if (argc == 3) {
            benchmark_dimension(static_cast<Eigen::Index>(std::stoll(argv[1])),
                                static_cast<Eigen::Index>(std::stoll(argv[2])), true);
            return 0;
        }
        if (argc == 4 && std::string(argv[3]) == "--return-only") {
            benchmark_dimension(static_cast<Eigen::Index>(std::stoll(argv[1])),
                                static_cast<Eigen::Index>(std::stoll(argv[2])), false);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--return-only") {
            benchmark_dimension(1000, 2, false);
            benchmark_dimension(10000, 8, false);
            benchmark_dimension(10000, 32, false);
            benchmark_dimension(50000, 8, false);
            return 0;
        }
        benchmark_dimension(1000, 2, true);
        benchmark_dimension(10000, 8, true);
        benchmark_dimension(10000, 32, true);
        benchmark_dimension(50000, 8, true);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

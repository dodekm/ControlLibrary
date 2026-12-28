#include <control_library/boundary_value.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Workload {
    BoundaryValueProblem problem;
    Vector expected_initial;
    Vector expected_final;
    Vector initial_guess;
    BoundaryValueOptions options;
};

Workload make_workload(Eigen::Index states) {
    constexpr double pi = 3.14159265358979323846;
    constexpr double final_time = 0.6;
    Matrix basis(states, states);
    const double normalization = std::sqrt(2.0 / static_cast<double>(states));
    for (Eigen::Index row = 0; row < states; ++row) {
        basis(row, 0) = 1.0 / std::sqrt(static_cast<double>(states));
        for (Eigen::Index column = 1; column < states; ++column) {
            basis(row, column) =
                normalization * std::cos(pi * (static_cast<double>(row) + 0.5) *
                                         static_cast<double>(column) /
                                         static_cast<double>(states));
        }
    }
    const Vector rates = Vector::LinSpaced(states, -0.1, -1.5);
    const Matrix dynamics = basis * rates.asDiagonal() * basis.transpose();
    Workload workload;
    workload.problem.dynamics = [dynamics](double, const Vector& state) {
        return dynamics * state;
    };
    workload.expected_initial = Vector::LinSpaced(states, 0.5, 1.5);
    workload.expected_final =
        basis * ((rates * final_time).array().exp() *
                 (basis.transpose() * workload.expected_initial).array())
                 .matrix();
    workload.initial_guess = workload.expected_initial.array() + 0.1;
    workload.problem.boundary_residual = [target = workload.expected_final](const Vector&,
                                                                             const Vector& final) {
        return (final - target).eval();
    };
    workload.problem.initial_time = 0.0;
    workload.problem.final_time = final_time;
    workload.options.integration.absolute_tolerance = 1e-10;
    workload.options.integration.relative_tolerance = 1e-9;
    workload.options.integration.initial_step = 0.1;
    workload.options.integration.maximum_step = 0.1;
    workload.options.residual_tolerance = 1e-8;
    workload.options.difference_step = 1e-5;
    return workload;
}

void benchmark(Eigen::Index states) {
    const auto workload = make_workload(states);
    const auto solve = [&] {
        return solve_boundary_value(workload.problem, workload.initial_guess, workload.options);
    };
    const auto validate = [&](const BoundaryValueResult& result) {
        if (!result.complete() || result.trajectory.states.empty() ||
            result.trajectory.reached_time != workload.problem.final_time ||
            (result.trajectory.states.front() - workload.expected_initial).stableNorm() > 2e-6 ||
            (result.trajectory.state - workload.expected_final).stableNorm() > 2e-8 ||
            result.boundary_residual.stableNorm() > workload.options.residual_tolerance) {
            throw std::runtime_error(
                "Boundary-value benchmark missed its linear shooting reference");
        }
    };

    constexpr int repetitions = 9;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(solve());
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    int shooting_iterations = 0;
    Eigen::Index accepted_steps = 0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result);
        if (repetition == 0) {
            shooting_iterations = result.iterations;
            accepted_steps = result.trajectory.accepted_steps;
        } else if (result.iterations != shooting_iterations ||
                   result.trajectory.accepted_steps != accepted_steps) {
            throw std::runtime_error("Boundary-value work count changed across repeats");
        }
    }
    std::cout << "Single-shooting boundary-value solve, states=" << states
              << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Shooting Newton iterations " << shooting_iterations << ", accepted ODE steps "
              << accepted_steps << ", initial/final errors below 2e-6/2e-8\n";
}

void benchmark_nonlinear(Eigen::Index states, Eigen::Index samples, int guess_number) {
    constexpr double t0 = 0.25, tf = 1.5;
    const Vector rates = Vector::LinSpaced(states, 0.45, 1.6);
    const Vector initial_modes = Vector::LinSpaced(states, 0.31, 0.59);
    const auto mix = [states](Vector modes) {
        for (Eigen::Index i = 0; i + 1 < states; i += 2) {
            modes(i) += 0.3 * modes(i + 1);
        }
        return modes;
    };
    const auto exact = [&](double t) {
        const Vector exponential = ((t - t0) * rates.array()).exp();
        return mix((initial_modes.array() * exponential.array() /
                    (1.0 + initial_modes.array() * (exponential.array() - 1.0))).matrix());
    };
    const Vector expected_initial = exact(t0);
    const Vector expected_final = exact(tf);
    Vector guess = expected_initial;
    for (Eigen::Index i = 0; i < states; ++i) {
        guess(i) += (guess_number == 1 ? 0.17 : -0.21) * std::cos(0.13 * (i + 1));
    }

    BoundaryValueProblem problem;
    problem.initial_time = t0;
    problem.final_time = tf;
    std::size_t rhs_calls = 0, boundary_calls = 0;
    problem.dynamics = [&](double, const Vector& state) {
        ++rhs_calls;
        Vector derivative(states);
        for (Eigen::Index i = 0; i < states; ++i) {
            const double mode = i % 2 == 0 && i + 1 < states ? state(i) - 0.3 * state(i + 1) : state(i);
            derivative(i) = rates(i) * mode * (1.0 - mode);
        }
        return mix(std::move(derivative));
    };
    problem.boundary_residual = [&](const Vector& initial, const Vector& final) {
        ++boundary_calls;
        const Vector error = initial - expected_initial;
        Vector residual = final - expected_final + 0.2 * error + 0.06 * error.cwiseProduct(error);
        for (Eigen::Index i = 0; i < states; ++i) {
            residual(i) += 0.05 * error((i + 1) % states);
        }
        return residual;
    };
    BoundaryValueOptions options;
    options.residual_tolerance = 1e-8;
    options.integration.absolute_tolerance = 1e-11;
    options.integration.relative_tolerance = 1e-10;
    for (Eigen::Index k = samples - 1; k >= 0; --k) {
        options.integration.requested_times.push_back(t0 + (tf - t0) * k / (samples - 1));
    }

    std::vector<double> timings;
    int iterations = 0;
    std::size_t expected_rhs = 0, expected_boundary = 0;
    Eigen::Index accepted_steps = 0;
    double worst_error = 0.0;
    for (int repeat = -2; repeat < 5; ++repeat) {
        rhs_calls = 0;
        boundary_calls = 0;
        const auto start = Clock::now();
        const auto result = solve_boundary_value(problem, guess, options);
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (!result.complete() || result.trajectory.reached_time != tf ||
            result.boundary_residual.lpNorm<Eigen::Infinity>() > options.residual_tolerance) {
            throw std::runtime_error("Nonlinear BVP missed its prescribed terminal problem");
        }
        const auto& trajectory = result.trajectory;
        if (trajectory.times.size() != trajectory.states.size() ||
            trajectory.states.size() != static_cast<std::size_t>(trajectory.accepted_steps + 1)) {
            throw std::runtime_error("Nonlinear BVP retained an inconsistent trajectory");
        }
        for (const double time : options.integration.requested_times) {
            const auto entry = std::lower_bound(trajectory.times.begin(), trajectory.times.end(), time);
            if (entry == trajectory.times.end() || *entry != time) {
                throw std::runtime_error("Nonlinear BVP dropped a requested sample");
            }
            const double error = (trajectory.states[entry - trajectory.times.begin()] - exact(time))
                                     .lpNorm<Eigen::Infinity>();
            if (!(error < 2e-8)) {
                throw std::runtime_error("Nonlinear BVP changed the analytic sampled solution");
            }
            worst_error = std::max(worst_error, error);
        }
        if (repeat == 0) {
            iterations = result.iterations;
            expected_rhs = rhs_calls;
            expected_boundary = boundary_calls;
            accepted_steps = trajectory.accepted_steps;
        }
        if (repeat >= 0) {
            if (iterations != result.iterations || expected_rhs != rhs_calls ||
                expected_boundary != boundary_calls || accepted_steps != trajectory.accepted_steps) {
                throw std::runtime_error("Nonlinear BVP work counts changed across repeats");
            }
            timings.push_back(elapsed);
        }
    }
    std::cout << "Nonlinear BVP, states=" << states << ", samples=" << samples << ", guess=" << guess_number
              << '\n' << std::setprecision(10) << "Median " << median(timings)
              << " ms, iterations " << iterations << ", RHS " << expected_rhs << ", boundary "
              << expected_boundary << ", accepted steps " << accepted_steps << ", maximum error "
              << std::scientific << worst_error << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--nonlinear") {
        for (int guess : {1, 2}) {
            benchmark_nonlinear(8, 129, guess);
            benchmark_nonlinear(16, 257, guess);
            benchmark_nonlinear(24, 513, guess);
        }
        return 0;
    }
    if (argc != 1) {
        throw std::invalid_argument("Expected no arguments or --nonlinear");
    }
    benchmark(4);
    benchmark(8);
    benchmark(16);
    benchmark(32);
}

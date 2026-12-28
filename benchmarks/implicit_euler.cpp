#include <control_library/ode.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Workload {
    Matrix dynamics;
    Vector initial;
    Vector expected;
    TimedRhs rhs;
    TimedJacobian jacobian;
    TimedOdeOptions options;
    double final_time{0.5};
};

enum class WorkloadKind { constant, time_dependent, rejection_heavy };

Workload make_workload(Eigen::Index dimension, WorkloadKind kind, std::uint64_t& rhs_calls) {
    static constexpr double pi = 3.14159265358979323846;
    Matrix basis(dimension, dimension);
    const double normalization = std::sqrt(2.0 / static_cast<double>(dimension));
    for (Eigen::Index row = 0; row < dimension; ++row) {
        basis(row, 0) = 1.0 / std::sqrt(static_cast<double>(dimension));
        for (Eigen::Index column = 1; column < dimension; ++column) {
            basis(row, column) =
                normalization * std::cos(pi * (static_cast<double>(row) + 0.5) *
                                          static_cast<double>(column) /
                                          static_cast<double>(dimension));
        }
    }
    const Vector rates = Vector::LinSpaced(dimension, -0.2, -4.0);
    Workload workload;
    workload.dynamics = basis * rates.asDiagonal() * basis.transpose();
    workload.initial = Vector::LinSpaced(dimension, 0.5, 1.5);
    const double t = workload.final_time;
    static constexpr double pulse_amplitude = 12.0;
    const bool rejection_heavy = kind == WorkloadKind::rejection_heavy;
    const auto coefficient = [kind](double time) {
        if (kind == WorkloadKind::rejection_heavy) {
            const double pulse = 0.5 * (1.0 - std::cos(24.0 * pi * time));
            const double squared = pulse * pulse;
            return 1.0 + pulse_amplitude * squared * squared;
        }
        return kind == WorkloadKind::time_dependent ? 1.0 + time : 1.0;
    };
    // At 12 Hz the endpoint covers exactly six periods. The mean of
    // ((1 - cos(theta))/2)^4 over a period is 35/128.
    const double integrated_scale = rejection_heavy ? t * (1.0 + pulse_amplitude * 35.0 / 128.0)
                                                    : (kind == WorkloadKind::time_dependent
                                                           ? t + 0.5 * t * t
                                                           : t);
    workload.expected =
        basis * ((rates * integrated_scale).array().exp() *
                 (basis.transpose() * workload.initial).array())
                 .matrix();
    workload.rhs = [dynamics = workload.dynamics, coefficient, &rhs_calls](double time, const Vector& state) -> Vector {
        ++rhs_calls;
        return coefficient(time) * (dynamics * state);
    };
    workload.jacobian = [dynamics = workload.dynamics, coefficient](double time, const Vector&) -> Matrix {
        return coefficient(time) * dynamics;
    };
    workload.options.absolute_tolerance = 1e-5;
    workload.options.relative_tolerance = 1e-5;
    workload.options.initial_step = 0.05;
    workload.options.maximum_step = 0.05;
    workload.options.maximum_steps = 10000;
    workload.options.maximum_newton_iterations = 12;
    return workload;
}

void benchmark(Eigen::Index dimension, WorkloadKind kind) {
    std::uint64_t rhs_calls = 0;
    const auto workload = make_workload(dimension, kind, rhs_calls);
    const auto solve = [&] {
        return integrate_implicit_euler(workload.rhs, workload.jacobian, workload.initial, 0.0,
                                        workload.final_time, workload.options);
    };
    const auto validate = [&](const TimedOdeResult& result) {
        const double endpoint_error =
            (result.state - workload.expected).stableNorm() /
            std::max(1.0, workload.expected.stableNorm());
        if (!result.complete() || result.reached_time != workload.final_time ||
            !result.state.allFinite() || endpoint_error > 1e-3 ||
            (kind == WorkloadKind::rejection_heavy && result.rejected_steps < 8)) {
            std::cerr << "Implicit Euler states=" << dimension
                      << ", status=" << static_cast<int>(result.status)
                      << ", reached=" << result.reached_time << ", error="
                      << endpoint_error
                      << ", message=" << result.message << '\n';
            throw std::runtime_error("Implicit-Euler benchmark missed its exact linear solution");
        }
    };

    constexpr int repetitions = 9;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(solve());
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    Eigen::Index accepted_steps = 0;
    Eigen::Index rejected_steps = 0;
    Eigen::Index newton_iterations = 0;
    std::uint64_t evaluations = 0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start_evaluations = rhs_calls;
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result);
        if (repetition == 0) {
            accepted_steps = result.accepted_steps;
            rejected_steps = result.rejected_steps;
            newton_iterations = result.newton_iterations;
            evaluations = rhs_calls - start_evaluations;
        } else if (result.accepted_steps != accepted_steps ||
                   result.rejected_steps != rejected_steps ||
                   result.newton_iterations != newton_iterations ||
                   rhs_calls - start_evaluations != evaluations) {
            throw std::runtime_error("Implicit-Euler work count changed across repeats");
        }
    }
    const char* label = "Implicit Euler with dense linear dynamics";
    if (kind == WorkloadKind::time_dependent)
        label = "Implicit Euler with time-dependent dense linear dynamics";
    if (kind == WorkloadKind::rejection_heavy)
        label = "Implicit Euler with periodic dense linear dynamics";
    std::cout << label
              << ", states=" << dimension
              << ", final time=" << workload.final_time
              << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Accepted steps " << accepted_steps << ", Newton iterations "
              << newton_iterations << ", scaled endpoint error "
              << (solve().state - workload.expected).stableNorm() /
                     std::max(1.0, workload.expected.stableNorm())
              << ", rejected steps " << rejected_steps << ", RHS evaluations " << evaluations << '\n';
}

void benchmark_nonlinear(Eigen::Index dimension, bool finite_difference) {
    constexpr double final_time = 0.3;
    constexpr double beta = 20.0;
    Vector phase(dimension), amplitude(dimension), diagonal(dimension);
    Vector u(dimension), v(dimension), p(dimension), r(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        phase(i) = 0.17 * static_cast<double>(i);
        amplitude(i) = 0.5 + 0.01 * static_cast<double>(i);
        diagonal(i) = -1.0 - 0.02 * i;
        u(i) = 0.12 * std::cos(0.13 * (i + 1)) / dimension;
        v(i) = std::sin(0.21 * (i + 1));
        p(i) = 0.2 * std::sin(0.19 * (i + 1)) / dimension;
        r(i) = std::cos(0.23 * (i + 1));
    }
    const auto base = [phase, amplitude](double t) -> Vector {
        return (amplitude.array() * (12.0 * t + phase.array()).sin()).matrix();
    };
    const auto transient = [phase](double t) -> Vector {
        return (0.4 * std::exp(-2.0 * t) * (1.0 + 0.2 * phase.array().sin())).matrix();
    };
    const auto exact = [base, transient](double t) -> Vector { return base(t) + transient(t); };
    const auto derivative = [phase, amplitude, transient](double t) -> Vector {
        return (12.0 * amplitude.array() * (12.0 * t + phase.array()).cos()).matrix() -
               2.0 * transient(t);
    };
    std::uint64_t rhs_calls = 0, jacobian_calls = 0;
    double cached_time = std::numeric_limits<double>::quiet_NaN(), coefficient = 0.0;
    Vector cached_base, cached_exact, cached_derivative, cached_cube;
    const auto refresh = [&](double t) {
        if (t != cached_time) {
            cached_time = t;
            cached_base = base(t);
            const Vector z = transient(t);
            cached_exact = cached_base + z;
            cached_derivative = derivative(t);
            cached_cube = z.array().cube().matrix();
            coefficient = std::sin(5.0 * t);
        }
    };
    const TimedRhs rhs = [&](double t, const Vector& y) -> Vector {
        ++rhs_calls;
        refresh(t);
        const Vector error = y - cached_exact;
        return cached_derivative + (diagonal.array() * error.array()).matrix() +
               u * v.dot(error) + coefficient * p * r.dot(error) - beta *
               ((y - cached_base).array().cube() - cached_cube.array()).matrix();
    };
    TimedJacobian jacobian;
    if (!finite_difference) {
        jacobian = [&](double t, const Vector& y) -> Matrix {
            ++jacobian_calls;
            refresh(t);
            Matrix result = u * v.transpose() + coefficient * p * r.transpose();
            result.diagonal().array() += diagonal.array() - 3.0 * beta * (y - cached_base).array().square();
            return result;
        };
    }
    TimedOdeOptions options;
    options.absolute_tolerance = 1e-5;
    options.relative_tolerance = 1e-5;
    options.initial_step = 0.05;
    options.maximum_step = 0.05;
    options.maximum_steps = 10000;
    options.maximum_newton_iterations = 12;
    for (int k = 1; k < 10; ++k) options.requested_times.push_back(final_time * k / 10.0);
    const auto solve = [&] {
        return integrate_implicit_euler(rhs, jacobian, exact(0.0), 0.0, final_time, options);
    };
    const auto validate = [&](const TimedOdeResult& result) {
        if (!result.complete() || result.reached_time != final_time || !result.state.allFinite() ||
            result.rejected_steps == 0 ||
            result.times.size() != result.states.size())
            throw std::runtime_error("Nonlinear implicit Euler failed or did not reject a step");
        double maximum_error = 0.0;
        for (double t : options.requested_times) {
            const auto found = std::find(result.times.begin(), result.times.end(), t);
            if (found == result.times.end()) throw std::runtime_error("Missing requested time");
            const auto index = static_cast<std::size_t>(found - result.times.begin());
            if (!result.states[index].allFinite()) throw std::runtime_error("Nonfinite requested state");
            const Vector reference = exact(t);
            maximum_error = std::max(maximum_error, (result.states[index] - reference).norm() /
                                                       std::max(1.0, reference.norm()));
        }
        const Vector reference = exact(final_time);
        maximum_error = std::max(maximum_error, (result.state - reference).norm() /
                                                   std::max(1.0, reference.norm()));
        if (!std::isfinite(maximum_error) || maximum_error > 6e-3) {
            std::cerr << "Nonlinear implicit Euler n=" << dimension << " grid error="
                      << maximum_error << '\n';
            throw std::runtime_error("Nonlinear implicit Euler missed manufactured solution");
        }
        return maximum_error;
    };
    if (!finite_difference) {
        bool have_previous = false, relinearized = false;
        double previous_time = 0.0;
        Vector previous_state;
        const TimedJacobian tracing = [&](double t, const Vector& y) -> Matrix {
            if (have_previous && t == previous_time && !y.isApprox(previous_state, 1e-14))
                relinearized = true;
            previous_time = t;
            previous_state = y;
            have_previous = true;
            return jacobian(t, y);
        };
        const auto traced = integrate_implicit_euler(rhs, tracing, exact(0.0), 0.0, final_time, options);
        validate(traced);
        if (!relinearized)
            std::cout << "No distinct consecutive same-time Jacobian evaluations at n=" << dimension << '\n';
        else
            std::cout << "Distinct consecutive same-time Jacobian evaluations at n=" << dimension << '\n';
    }
    for (int i = 0; i < 2; ++i) validate(solve());
    std::vector<double> timings;
    Eigen::Index accepted = 0, rejected = 0, newton = 0;
    std::uint64_t rhs_count = 0, jac_count = 0;
    double error = 0.0;
    for (int i = 0; i < 5; ++i) {
        const auto old_rhs = rhs_calls, old_jac = jacobian_calls;
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const double current_error = validate(result);
        if (!finite_difference && jacobian_calls - old_jac <=
                static_cast<std::uint64_t>(3 * (result.accepted_steps + result.rejected_steps)))
            throw std::runtime_error("Nonlinear Newton solve did not relinearize");
        if (i == 0) {
            accepted = result.accepted_steps; rejected = result.rejected_steps;
            newton = result.newton_iterations; rhs_count = rhs_calls - old_rhs;
            jac_count = jacobian_calls - old_jac; error = current_error;
        } else if (accepted != result.accepted_steps || rejected != result.rejected_steps ||
                   newton != result.newton_iterations || rhs_count != rhs_calls - old_rhs ||
                   jac_count != jacobian_calls - old_jac) {
            throw std::runtime_error("Nonlinear implicit Euler work counts changed");
        }
    }
    std::cout << "Nonlinear implicit Euler, states=" << dimension
              << ", Jacobian=" << (finite_difference ? "central finite difference" : "analytic")
              << ", median ms=" << median(timings) << ", range="
              << *std::min_element(timings.begin(), timings.end()) << ".."
              << *std::max_element(timings.begin(), timings.end()) << ", accepted=" << accepted
              << ", rejected=" << rejected << ", Newton=" << newton << ", RHS=" << rhs_count
              << ", analytic Jacobians=" << jac_count << ", max grid error=" << error << '\n';
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc == 2 ? argv[1] : "";
    if (argc == 2 && mode == "--nonlinear") {
        for (Eigen::Index states : {16, 32, 64}) {
            benchmark_nonlinear(states, false);
            benchmark_nonlinear(states, true);
        }
        return 0;
    }
    if (argc != 1 && mode != "--time-dependent" && mode != "--rejection-heavy") {
        std::cerr << "Expected no arguments, --time-dependent, --rejection-heavy or --nonlinear\n";
        return 2;
    }
    const auto kind = mode == "--rejection-heavy" ? WorkloadKind::rejection_heavy
                      : mode == "--time-dependent" ? WorkloadKind::time_dependent
                                                   : WorkloadKind::constant;
    for (Eigen::Index states : {4, 8, 16, 32}) {
        benchmark(states, kind);
    }
    if (kind == WorkloadKind::rejection_heavy) {
        benchmark(64, kind);
    }
}

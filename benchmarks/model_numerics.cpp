#include <control_library/differentiation.hpp>
#include <control_library/ode.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct DerivativeRun {
    double milliseconds;
    double checksum;
};

template <typename Evaluate> DerivativeRun measure(Evaluate evaluate, const Vector& initial) {
    Vector point = initial;
    double checksum = 0;
    const auto start = Clock::now();
    for (int k = 0; k < 10000; ++k) {
        point(0) = initial(0) + 1e-5 * k;
        checksum += evaluate(point).jacobian.sum();
    }
    const auto elapsed = Clock::now() - start;
    return {std::chrono::duration<double, std::milli>(elapsed).count(), checksum};
}

double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    return times.at(times.size() / 2);
}

struct CoupledSineModel {
    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(const Eigen::VectorX<Scalar>& x) const {
        using std::sin;
        Eigen::VectorX<Scalar> y(x.size());
        for (Eigen::Index i = 0; i < x.size(); ++i) {
            y(i) = sin(x(i)) + 0.2 * x(i) * x((i + 1) % x.size());
        }
        return y;
    }
};

void derivatives() {
    const auto model = make_automatic_vector_map(CoupledSineModel{});
    const Vector point = Vector::LinSpaced(6, -0.5, 0.7);
    Matrix expected = Matrix::Zero(6, 6);
    for (Eigen::Index i = 0; i < 6; ++i) {
        expected(i, i) = std::cos(point(i)) + 0.2 * point((i + 1) % 6);
        expected(i, (i + 1) % 6) = 0.2 * point(i);
    }
    const auto ad = [&](const Vector& x) { return evaluate_jacobian(model, x); };
    const auto central = [&](const Vector& x) { return evaluate_central_jacobian(model.value, x); };
    const double ad_error = (ad(point).jacobian - expected).norm();
    const double fd_error = (central(point).jacobian - expected).norm();
    if (ad_error > 1e-13 || fd_error > 1e-8) {
        throw std::runtime_error("Derivative benchmark failed its analytical check");
    }
    std::vector<double> ad_time;
    std::vector<double> fd_time;
    for (int round = 0; round < 3; ++round) {
        const auto first = round % 2 == 0 ? measure(ad, point) : measure(central, point);
        const auto second = round % 2 == 0 ? measure(central, point) : measure(ad, point);
        if (std::abs(first.checksum - second.checksum) > 1e-5) {
            throw std::runtime_error("Derivative results disagree");
        }
        ad_time.push_back(round % 2 == 0 ? first.milliseconds : second.milliseconds);
        fd_time.push_back(round % 2 == 0 ? second.milliseconds : first.milliseconds);
    }
    std::cout << "6-variable Jacobians, 10,000 calls, median of three runs\n"
              << "Eigen AD: " << median(ad_time) << " ms, error " << ad_error << '\n'
              << "Central differences: " << median(fd_time) << " ms, error " << fd_error << '\n';
}

void stiff_system() {
    Matrix A = Matrix::Zero(2, 2);
    A.diagonal() << -1.0, -1000.0;
    const TimedRhs rhs = [&](double, const Vector& x) { return Vector(A * x); };
    const TimedJacobian jac = [&](double, const Vector&) { return A; };
    const Vector initial = Vector::Ones(2);
    const Vector exact = (Vector(2) << std::exp(-0.4), std::exp(-400.0)).finished();
    TimedOdeOptions options;
    options.relative_tolerance = 1e-4;
    options.absolute_tolerance = 1e-8;
    const auto start = Clock::now();
    const auto explicit_run = integrate_dormand_prince(rhs, initial, 0, 0.4, options);
    const auto midpoint = Clock::now();
    const auto implicit_run = integrate_implicit_euler(rhs, jac, initial, 0, 0.4, options);
    const auto end = Clock::now();
    if (!explicit_run.complete() || !implicit_run.complete() ||
        (explicit_run.state - exact).norm() > 5e-3 || (implicit_run.state - exact).norm() > 5e-3) {
        throw std::runtime_error("ODE benchmark failed its analytical check");
    }
    const auto report = [&](const char* name, const TimedOdeResult& output,
                            Clock::duration duration) {
        std::cout << name << ": " << std::chrono::duration<double, std::milli>(duration).count()
                  << " ms, " << output.accepted_steps << " accepted, " << output.rejected_steps
                  << " rejected, error " << (output.state - exact).norm() << '\n';
    };
    report("Dormand-Prince, stiff pair", explicit_run, midpoint - start);
    report("Implicit Euler, stiff pair", implicit_run, end - midpoint);
}

void dormand_prince_scaling(Eigen::Index dimension) {
    Matrix dynamics = Matrix::Zero(dimension, dimension);
    Vector initial(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        dynamics(i, i) = -0.1 - 0.3 * static_cast<double>(i % 11);
        initial(i) = 1.0 + std::sin(0.17 * static_cast<double>(i));
    }
    std::uint64_t rhs_evaluations = 0;
    const TimedRhs rhs = [&dynamics, &rhs_evaluations](double, const Vector& state) {
        ++rhs_evaluations;
        return dynamics * state;
    };
    TimedOdeOptions options;
    options.absolute_tolerance = 1e-9;
    options.relative_tolerance = 1e-8;
    Vector exact(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) {
        exact(i) = initial(i) * std::exp(dynamics(i, i));
    }
    const auto validation = integrate_dormand_prince(rhs, initial, 0.0, 1.0, options);
    if (!validation.complete()) {
        throw std::runtime_error("ODE scaling benchmark did not complete");
    }
    double maximum_error = 0.0;
    for (Eigen::Index i = 0; i < dimension; ++i) {
        maximum_error = std::hypot(maximum_error, validation.state(i) - exact(i));
    }
    if (maximum_error > 5e-7) {
        throw std::runtime_error("ODE scaling benchmark exceeded its endpoint-error bound");
    }
    constexpr int solves_per_batch = 16;
    constexpr int measured_batches = 9;
    std::vector<double> times;
    double checksum = 0.0;
    Eigen::Index accepted_steps = 0;
    Eigen::Index rejected_steps = 0;
    std::uint64_t rhs_calls = 0;

    const auto run_batch = [&] {
        const auto start = Clock::now();
        Eigen::Index steps = 0;
        Eigen::Index rejections = 0;
        const auto calls_before = rhs_evaluations;
        for (int solve = 0; solve < solves_per_batch; ++solve) {
            const auto result = integrate_dormand_prince(rhs, initial, 0.0, 1.0, options);
            if (!result.complete()) {
                throw std::runtime_error("ODE scaling benchmark did not complete");
            }
            steps += result.accepted_steps;
            rejections += result.rejected_steps;
            if ((result.state - exact).stableNorm() > 5e-7) {
                throw std::runtime_error("ODE scaling batch exceeded its endpoint-error bound");
            }
            checksum += result.state.sum();
        }
        const double milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return std::tuple<double, Eigen::Index, Eigen::Index, std::uint64_t>(
            milliseconds, steps, rejections, rhs_evaluations - calls_before);
    };

    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)run_batch();
    }
    for (int batch = 0; batch < measured_batches; ++batch) {
        const auto [milliseconds, steps, rejections, calls] = run_batch();
        times.push_back(milliseconds);
        accepted_steps = steps;
        rejected_steps = rejections;
        rhs_calls = calls;
    }
    if (accepted_steps % solves_per_batch != 0 || rejected_steps % solves_per_batch != 0 ||
        rhs_calls % solves_per_batch != 0) {
        throw std::runtime_error("ODE scaling batch did not repeat an identical integration workload");
    }
    std::cout << "Dormand-Prince, dimension " << dimension << ", 16 solves per batch, median of 9\n"
              << "Elapsed: " << median(times) << " ms, accepted steps per solve "
              << static_cast<double>(accepted_steps) / solves_per_batch << ", rejected steps per solve "
              << static_cast<double>(rejected_steps) / solves_per_batch << ", RHS calls per solve "
              << rhs_calls / solves_per_batch << ", max endpoint error " << maximum_error
              << ", checksum " << checksum << '\n'
              << "Batch timing range: " << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--dormand-prince") {
        dormand_prince_scaling(2);
        dormand_prince_scaling(16);
        dormand_prince_scaling(64);
        return 0;
    }
    derivatives();
    stiff_system();
    dormand_prince_scaling(2);
    dormand_prince_scaling(16);
    dormand_prince_scaling(64);
}

#include <control_library/continuous_nmpc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

constexpr double decay = 2000.0, period = 0.04, input_weight = 0.2, terminal_weight = 0.75;
constexpr Eigen::Index horizon = 8;
using Clock = std::chrono::steady_clock;

Vector scalar(double value) { return Vector::Constant(1, value); }
Matrix coefficient(double value) { return Matrix::Constant(1, 1, value); }

struct Work {
    std::size_t dynamics_values{0};
    std::size_t dynamics_with_derivatives{0};
    std::size_t running_costs{0};
};

ContinuousShootingProblem fixture(const std::shared_ptr<Work>& work) {
    ContinuousShootingProblem p;
    p.system.state_dimension = p.system.input_dimension = 1;
    p.system.dynamics.value = [work](double, const Vector& state, const Vector& input,
                                    const Vector&) -> Vector {
        ++work->dynamics_values;
        return decay * (input - state);
    };
    p.system.dynamics.joint = [work](double, const Vector& state, const Vector& input,
                                    const Vector&) {
        ++work->dynamics_with_derivatives;
        return ModelEvaluation{decay * (input - state),
                               {coefficient(-decay), coefficient(decay), Matrix(1, 0)}};
    };
    p.sample_time = period;
    p.horizon = horizon;
    p.lower_input = scalar(-2.0);
    p.upper_input = scalar(2.0);
    p.running_cost = [work](double, const Vector& state, const Vector& input) {
        ++work->running_costs;
        return StageObjectiveEvaluation{0.5 * (state.squaredNorm() + input_weight * input.squaredNorm()),
                                        state, input_weight * input};
    };
    p.terminal_cost = [](double, const Vector& state) {
        return ObjectiveEvaluation{0.5 * terminal_weight * state.squaredNorm(), terminal_weight * state};
    };
    return p;
}

// For x'=lambda(u-x) the held solution is x(t)=u+(x-u)exp(-lambda*t).
// Integrate this expression analytically and solve the resulting scalar LQ problem.
std::pair<double, double> reference_gain_and_cost() {
    const double a = std::exp(-decay * period), b = 1.0 - a;
    const double i1 = b / decay, i2 = (1.0 - a * a) / (2.0 * decay);
    const double Q = i2, N = i1 - i2, R = (1.0 + input_weight) * period - 2.0 * i1 + i2;
    double P = terminal_weight, gain = 0.0;
    for (Eigen::Index k = horizon; k-- > 0;) {
        const double mixed = N + a * P * b;
        gain = mixed / (R + b * b * P);
        P = Q + a * a * P - gain * mixed;
    }
    return {gain, P};
}

void benchmark(const char* label, HeldInputIntegrator method, Eigen::Index substeps) {
    const auto work = std::make_shared<Work>();
    auto problem = fixture(work);
    const auto [gain, cost] = reference_gain_and_cost();
    ContinuousShootingOptions integration;
    integration.integration_substeps = substeps;
    integration.stepper.method = method;
    const auto before_setup = Clock::now();
    ContinuousNonlinearMpc controller(std::move(problem), {}, integration);
    const double setup = std::chrono::duration<double, std::milli>(Clock::now() - before_setup).count();

    std::vector<double> times;
    double maximum_control_error = 0.0, maximum_cost_error = 0.0;
    Eigen::Index iterations = 0, evaluations = 0;
    for (int k = 0; k < 13; ++k) {
        const double initial = 0.20 + 0.04 * k;
        const auto start = Clock::now();
        const auto result = controller.solve(k * period, scalar(initial));
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto command = result.first_input();
        if (!command) {
            throw std::runtime_error("Stiff continuous NMPC benchmark failed to produce a command");
        }
        maximum_control_error = std::max(maximum_control_error, std::abs((*command)(0) + gain * initial));
        maximum_cost_error = std::max(maximum_cost_error,
                                      std::abs(result.plan.optimization.objective - 0.5 * cost * initial * initial));
        if (k == 0) {
            *work = {};
        } else {
            times.push_back(elapsed);
            iterations += result.plan.optimization.iterations;
            evaluations += result.plan.optimization.function_evaluations;
        }
    }
    if (maximum_control_error > 2e-3 || maximum_cost_error > 5e-4) {
        std::cerr << label << ": control error " << maximum_control_error << ", cost error "
                  << maximum_cost_error << '\n';
        throw std::runtime_error("Stiff continuous NMPC benchmark missed the analytical error limits");
    }
    std::sort(times.begin(), times.end());
    std::cout << std::setprecision(9) << label << ",substeps=" << substeps << ",setup_ms=" << setup
              << ",median_ms=" << 0.5 * (times[5] + times[6]) << ",p95_ms=" << times.back()
              << ",min_ms=" << times.front() << ",iterations=" << iterations
              << ",evaluations=" << evaluations << ",value_calls=" << work->dynamics_values
              << ",derivative_calls=" << work->dynamics_with_derivatives
              << ",cost_calls=" << work->running_costs << ",control_error=" << maximum_control_error
              << ",cost_error=" << maximum_cost_error << '\n';
}

} // namespace

int main() {
    benchmark("RK4", HeldInputIntegrator::rk4, 96);
    benchmark("Backward Euler", HeldInputIntegrator::backward_euler, 40);
}

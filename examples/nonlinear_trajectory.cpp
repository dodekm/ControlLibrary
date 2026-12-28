#include <control_library/trajectory_optimization.hpp>

#include <cmath>
#include <iostream>

using namespace control_library;
int main() {
    constexpr double dt = 0.05;
    constexpr Eigen::Index horizon = 40;
    DirectShootingProblem p;
    p.system.state_dimension = 2;
    p.system.input_dimension = 1;
    p.system.sample_time = dt;
    p.system.g = [dt](const Vector& x, const Vector& u) {
        return (Vector(2) << x(0) + dt * x(1), x(1) + dt * (-std::sin(x(0)) + u(0))).finished();
    };
    p.initial_state = (Vector(2) << 0.6, 0.0).finished();
    p.horizon = horizon;
    p.stage_cost = [](const Vector& x, const Vector& u) {
        return 0.5 * (4.0 * x(0) * x(0) + x(1) * x(1) + 0.1 * u.squaredNorm());
    };
    p.stage_state_gradient = [](const Vector& x, const Vector&) {
        return (Vector(2) << 4.0 * x(0), x(1)).finished();
    };
    p.stage_input_gradient = [](const Vector&, const Vector& u) { return 0.1 * u; };
    p.terminal_cost = [](const Vector& x) { return 0.5 * (8.0 * x(0) * x(0) + 2.0 * x(1) * x(1)); };
    p.terminal_gradient = [](const Vector& x) {
        return (Vector(2) << 8.0 * x(0), 2.0 * x(1)).finished();
    };
    p.dynamics_state_jacobian = [dt](const Vector& x, const Vector&) {
        Matrix A(2, 2);
        A << 1.0, dt, -dt * std::cos(x(0)), 1.0;
        return A;
    };
    p.dynamics_input_jacobian = [dt](const Vector&, const Vector&) {
        return (Matrix(2, 1) << 0.0, dt).finished();
    };
    p.lower_input = Vector::Constant(1, -2.0);
    p.upper_input = Vector::Constant(1, 2.0);
    DirectShootingOptions options;
    options.maximum_iterations = 1500;
    options.gradient_tolerance = 1e-6;
    auto result = solve_direct_shooting(p, Matrix::Zero(1, horizon), options);
    if (!result.complete()) {
        std::cerr << "Trajectory solve failed: " << result.message << "\n";
        return 1;
    }
    double baseline = 0.0;
    Vector baseline_state = p.initial_state;
    Vector zero_input = Vector::Zero(1);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        baseline += p.stage_cost(baseline_state, zero_input);
        baseline_state = p.system.g(baseline_state, zero_input);
    }
    baseline += p.terminal_cost(baseline_state);
    auto command = result.first_input();
    if (!command || !command->allFinite() || result.objective >= baseline)
        return 2;
    std::cout << "objective=" << result.objective << " first_input=" << (*command)(0)
              << " projected_gradient=" << result.projected_gradient_norm << "\n";
    return 0;
}

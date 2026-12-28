#include <control_library/robust_output_feedback.hpp>
#include <control_library/robust_state_feedback.hpp>
#include <control_library/frequency_robustness.hpp>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace control_library;
namespace {
Matrix scalar(double value) {
    return Matrix::Constant(1, 1, value);
}

HInfinityOutputFeedbackPlant servo() {
    // Normalized unstable velocity mode: xdot = x + u + load, y = x + noise.
    // z = [velocity; 0.2 * actuator], w = [load; noise/0.2].
    HInfinityOutputFeedbackPlant p;
    p.A = scalar(1);
    p.B_control = scalar(1);
    p.B_disturbance = (Matrix(1, 2) << 1.0, 0.0).finished();
    p.C_performance = (Matrix(2, 1) << 1.0, 0.0).finished();
    p.C_measurement = scalar(1);
    p.D_control = (Matrix(2, 1) << 0.0, 0.2).finished();
    p.D_disturbance = Matrix::Zero(2, 2);
    p.D_measurement = (Matrix(1, 2) << 0.0, 0.2).finished();
    return p;
}
} // namespace
int main() {
    try {
        const auto p = servo();
        const auto result = design_continuous_h_infinity_output_feedback(p, 2.0);
        if (!result.complete()) {
            throw std::runtime_error("Output-feedback design was not certified");
        }
        const Eigen::EigenSolver<Matrix> eig(result.closed_loop.A, false);
        if (eig.info() != Eigen::Success || eig.eigenvalues().real().maxCoeff() >= 0.0) {
            throw std::runtime_error("Independent closed-loop pole check failed");
        }
        const auto& controller = result.controller;
        // Negative-feedback loop L=-P*K because the returned controller is connected as u=K*y.
        const Vector grid = Vector::LinSpaced(200, std::log(0.01), std::log(100.0)).array().exp();
        const ContinuousStateSpace actuator{p.A, p.B_control, p.C_measurement, Matrix::Zero(1, 1)};
        const auto actuator_response = frequency_response(actuator, grid);
        auto loop_response = frequency_response(controller, grid);
        for (std::size_t i = 0; i < loop_response.size(); ++i) {
            loop_response[i] = (-actuator_response[i] * loop_response[i]).eval();
        }
        const auto robustness = analyze_frequency_robustness(grid, loop_response);
        if (!std::isfinite(robustness.peak_sensitivity)) {
            throw std::runtime_error("Sampled return difference is singular");
        }
        // Full-state design for a separate, stable actuator mode.
        const MixedH2HInfinityVertex mixed{
            scalar(-1), scalar(1), {scalar(1), p.C_performance, p.D_control},
            {scalar(1), p.C_performance, p.D_control, Matrix::Zero(2, 1)}};
        const FeedbackCertificateSeed seed{scalar(0), scalar(1)};
        const auto mixed_design = design_continuous_mixed_h2_h_infinity_state_feedback({mixed}, 2.0, seed);
        if (!mixed_design.complete() || mixed.A(0, 0) - mixed_design.gain(0, 0) >= 0.0) {
            throw std::runtime_error("Mixed feedback certificate or pole check failed");
        }
        Vector controller_state = Vector::Zero(controller.A.rows());
        double x = 0.0, input_energy = 0.0, output_energy = 0.0, peak_command = 0.0;
        constexpr double dt = 0.0005;
        constexpr int steps = 20000;
        for (int k = 0; k < steps; ++k) {
            const double time = dt * k;
            const double load = time < 5.0 ? 0.1 * std::sin(2.0 * time) : 0.0;
            const double noise = 0.01 * std::sin(17.0 * time);
            const Vector w = (Vector(2) << load, noise / 0.2).finished();
            const Vector y = p.C_measurement.col(0) * x + p.D_measurement * w;
            const Vector u = controller.C * controller_state + controller.D * y;
            const Vector z = p.C_performance.col(0) * x + p.D_control * u + p.D_disturbance * w;
            const double dx = p.A(0, 0) * x + (p.B_control * u)(0) + (p.B_disturbance * w)(0);
            const Vector controller_rate = controller.A * controller_state + controller.B * y;
            input_energy += dt * w.squaredNorm();
            output_energy += dt * z.squaredNorm();
            peak_command = std::max(peak_command, std::abs(u(0)));
            x += dt * dx;
            controller_state += dt * controller_rate;
            if (!std::isfinite(x) || !controller_state.allFinite() || !std::isfinite(output_energy)) {
                throw std::runtime_error("Simulation produced a nonfinite value");
            }
        }
        const double observed_gain = std::sqrt(output_energy / input_energy);
        if (observed_gain > 2.02) {
            throw std::runtime_error("Finite simulation exceeded the requested gain");
        }
        std::cout << std::setprecision(8) << "Normalized servo, continuous output feedback\n"
                  << "Certified gain bound: " << result.performance_bound << "\n"
                  << "Maximum real closed-loop pole: " << eig.eigenvalues().real().maxCoeff() << "\n"
                  << "Sampled peak sensitivity (0.01 to 100 rad/s): " << robustness.peak_sensitivity << "\n"
                  << "Separate stable-mode mixed gain " << mixed_design.gain(0, 0)
                  << ", H2 bound " << mixed_design.h2_bound << "\n"
                  << "Simulated energy ratio " << observed_gain << ", peak command " << peak_command << "\n"
                  << "The simulation uses Euler integration and an unconstrained actuator.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Robust servo example failed with " << e.what() << '\n';
        return 1;
    }
}


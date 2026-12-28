#pragma once

#include <control_library/moving_horizon_estimation.hpp>

#include <Eigen/Cholesky>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace mhe_test_fixture {

using namespace control_library;
struct SlidingWindow {
    MovingHorizonEstimationProblem problem;
    Matrix states;
    Vector multipliers;
    double objective;
};

inline std::vector<SlidingWindow> nonlinear_sliding_windows(Eigen::Index horizon, Eigen::Index first_window = 0, Eigen::Index window_count = 10) {
    static constexpr Eigen::Index n = 4;
    static constexpr double dt = 0.125;
    const double inf = std::numeric_limits<double>::infinity();
    const Matrix a = (Matrix(n, n) << 0.63, 0.12, -0.02, 0.05, 0.02, 0.59, 0.11, -0.07,
                      -0.07, 0.02, 0.65, 0.13, 0.03, -0.08, 0.06, 0.69).finished();
    const Matrix c = (Matrix(n, n) << 0.83, 0.23, 0.0, 0.0, 0.15, 0.74, 0.0, 0.0,
                      0.0, 0.0, 0.70, 0.12, 0.0, 0.0, -0.06, 0.88).finished();
    const Vector b = (Vector(n) << 0.16, -0.09, 0.17, 0.07).finished();
    const auto target = [](double t) -> Vector {
        return (Vector(n) << 0.22 * std::sin(1.7 * t), 0.18 * std::cos(2.1 * t),
                             0.10 * std::sin(0.9 * t + 0.4), -0.15 * std::cos(1.2 * t)).finished();
    };
    const auto input = [](double t) { return 0.4 * std::sin(1.4 * t + 0.2); };
    const auto sign = [](double t) -> Vector {
        const auto k = std::llround(t / dt);
        return (Vector(n) << (k % 5 < 3 ? 1.0 : -1.0), (k % 6 < 2 ? -1.0 : 1.0), 1.0, 1.0).finished();
    };
    const auto covariance = [](double base, const Vector& direction) -> Matrix {
        return base * Matrix::Identity(n, n) + direction * direction.transpose();
    };
    MovingHorizonEstimationProblem prototype;
    prototype.system = {n, 1, 0, n, dt, {}, {}};
    prototype.system.transition.value = [a, b, target, input](double t, const Vector& x,
                                                               const Vector& u, const Vector&) -> Vector {
        const Vector delta = x - target(t);
        return target(t + dt) + a * delta + 0.11 * delta.array().sin().matrix() + b * (u(0) - input(t));
    };
    prototype.system.transition.jacobian = [a, b, target](double t, const Vector& x,
                                                            const Vector&, const Vector&) {
        Matrix state = a;
        state.diagonal().array() += 0.11 * (x - target(t)).array().cos();
        return ModelJacobian{std::move(state), b, Matrix(n, 0)};
    };
    prototype.system.output.value = [c, b, target, input, sign](double t, const Vector& x,
                                                                const Vector& u, const Vector&) -> Vector {
        const Vector projected = c * sign(t).cwiseProduct(x - target(t));
        return projected.array().tanh().matrix() + b * (u(0) - input(t - dt));
    };
    prototype.system.output.jacobian = [c, b, target, sign](double t, const Vector& x,
                                                            const Vector&, const Vector&) {
        const Vector s = sign(t);
        const Vector projected = c * s.cwiseProduct(x - target(t));
        const Vector slope = (1.0 - projected.array().tanh().square()).matrix();
        return ModelJacobian{slope.asDiagonal() * c * s.asDiagonal(), b, Matrix(n, 0)};
    };
    prototype.arrival_covariance = covariance(0.45, (Vector(n) << 0.23, -0.19, 0.12, 0.07).finished());
    prototype.process_covariance = covariance(0.22, (Vector(n) << 0.13, 0.12, -0.18, 0.15).finished());
    prototype.measurement_covariance = Matrix::Identity(n, n);
    prototype.measurement_covariance.topLeftCorner<2, 2>() << 0.5, -0.08, -0.08, 0.65;
    const Eigen::LLT<Matrix> measurement_factor(prototype.measurement_covariance);

    std::vector<SlidingWindow> windows;
    for (Eigen::Index first = first_window; first < first_window + window_count; ++first) {
        auto problem = prototype;
        problem.initial_time = dt * first;
        problem.arrival_mean = target(problem.initial_time);
        problem.initial_measurement_input = Vector::Constant(1, input(problem.initial_time - dt));
        problem.inputs.resize(1, horizon);
        problem.lower_state = Matrix::Constant(n, horizon + 1, -inf);
        problem.upper_state = Matrix::Constant(n, horizon + 1, inf);
        Matrix states(n, horizon + 1);
        Matrix multipliers = Matrix::Zero(n, horizon + 1);
        double objective = 0.0;
        for (Eigen::Index k = 0; k <= horizon; ++k) {
            const auto time = dt * (first + k);
            const Vector s = sign(time);
            states.col(k) = target(time);
            if (k < horizon) {
                problem.inputs(0, k) = input(time);
            }
            for (Eigen::Index i = 0; i < 2; ++i) {
                if (s(i) > 0.0) {
                    problem.upper_state(i, k) = states(i, k);
                } else {
                    problem.lower_state(i, k) = states(i, k);
                }
            }
            if ((first + k) % 7 == 3) {
                problem.measurements.emplace_back(std::nullopt);
                continue;
            }
            Vector sample(n);
            sample << 0.19 + 0.04 * std::cos(time), 0.24 - 0.025 * std::sin(1.4 * time), 0.0, 0.0;
            const Vector weighted = measurement_factor.solve(sample);
            objective += 0.5 * sample.dot(weighted);
            multipliers.col(k) = s.asDiagonal() * c.transpose() * weighted;
            problem.measurements.emplace_back(std::move(sample));
        }
        // The constrained measurement directions are nonpositive throughout
        // the box. Their precision has nonnegative entries. At the reference
        // trajectory their residual cost is minimal and all other costs vanish.
        windows.push_back({std::move(problem), std::move(states), multipliers.reshaped(), objective});
    }
    return windows;
}

} // namespace mhe_test_fixture

#include <control_library/estimation.hpp>
#include <control_library/mpc.hpp>
#include <control_library/optimal.hpp>
#include <control_library/simulation.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    using namespace control_library;
    const NonlinearContinuousSystem plant{
        2, 1, 1,
        [](const Vector& x, const Vector& u) {
            Vector derivative(2);
            derivative << x(1), 9.81 * std::sin(x(0)) + u(0);
            return derivative;
        },
        [](const Vector& x, const Vector&) { return Vector::Constant(1, x(0)); }};
    const OperatingPoint upright{Vector::Zero(2), Vector::Zero(1), {}};
    const auto linear = linearize(plant, upright);
    const auto model = discretize_zoh(linear.model, 0.02);

    Matrix Q(2, 2);
    Q << 20, 0, 0, 1;
    const Matrix R = Matrix::Constant(1, 1, 0.5);
    const auto design = dlqr(model, Q, R);
    if (!design.complete()) {
        std::cerr << design.message << '\n';
        return 1;
    }

    Vector initial(2);
    initial << 0.11, 0.02;
    const auto run = [&](const SampledControl& controller) {
        Matrix process(2, 2);
        process << 1e-8, 0, 0, 5e-6;
        KalmanFilter filter(model, process, Matrix::Constant(1, 1, 2.5e-5), Vector::Zero(2),
                            0.1 * Matrix::Identity(2, 2));
        const SampledEstimator estimator{[&](const Vector& y, const Vector& u) {
                                             const auto corrected = filter.correct(y, u);
                                             if (!corrected.complete()) {
                                                 throw std::runtime_error(corrected.message);
                                             }
                                             return corrected.state;
                                         },
                                         [&](const Vector& u) {
                                             const auto predicted = filter.predict(u);
                                             if (!predicted.complete()) {
                                                 throw std::runtime_error(predicted.message);
                                             }
                                         }};
        return simulate_sampled(
            plant, initial, model.sample_time, 300, controller, estimator,
            [](std::size_t k) { return Vector::Constant(1, 0.002 * std::sin(1.7 * double(k))); });
    };

    const auto lqr = run([&](double, const Vector& x) { return Vector(-design.K * x); });
    const auto lower = Vector::Constant(1, -3.5);
    const auto upper = Vector::Constant(1, 3.5);
    const LinearMpc predictive(model, Q, R, design.P, 32, lower, upper);
    Vector warm_start;
    double peak_mpc_input = 0;
    const auto mpc = run([&](double, const Vector& x) {
        const auto trajectory = predictive.plan(x, warm_start);
        const auto command = trajectory.first_input();
        if (!command) {
            throw std::runtime_error("MPC returned no admissible command");
        }
        peak_mpc_input = std::max(peak_mpc_input, std::abs((*command)(0)));
        warm_start.resize(predictive.horizon());
        warm_start.head(predictive.horizon() - 1) =
            trajectory.inputs.row(0).tail(predictive.horizon() - 1).transpose();
        warm_start.tail(1) = trajectory.inputs.rightCols(1);
        return *command;
    });

    std::cout << "Final state with LQR: " << lqr.final_state.transpose() << '\n'
              << "Final state with MPC: " << mpc.final_state.transpose() << '\n'
              << "Peak MPC torque: " << peak_mpc_input << " N m\n";
    return (lqr.final_state.norm() < 0.02 && mpc.final_state.norm() < 0.02 &&
            peak_mpc_input <= upper(0))
               ? 0
               : 1;
}

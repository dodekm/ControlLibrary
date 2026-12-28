#include <control_library/actuators.hpp>
#include <control_library/multiple_shooting.hpp>
#include <control_library/unscented_kalman_filter.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>

using namespace control_library;

namespace {

constexpr double period = 0.07;
constexpr double position_target = 0.4;
constexpr double gravity_torque = 0.7;

template <typename Scalar> using State = Eigen::VectorX<Scalar>;

struct JointStep {
    DcMotor motor{DcMotorParameters{2.0, 0.12, 0.08, 0.08, 12.0}};

    template <typename Scalar>
    State<Scalar> rate(const State<Scalar>& x, const Scalar& voltage) const {
        using std::sin;
        State<Scalar> derivative(3);
        derivative(0) = x(1);
        derivative(1) = (motor.joint_torque(x(2)) - 0.2 * x(1) - gravity_torque * sin(x(0))) / 0.12;
        derivative(2) = motor.current_derivative(voltage, x(2), x(1));
        return derivative;
    }

    template <typename Scalar>
    State<Scalar> operator()(double, const State<Scalar>& x, const State<Scalar>& u,
                             const State<Scalar>&) const {
        const auto first = rate(x, u(0));
        const auto second = rate((x + 0.5 * period * first).eval(), u(0));
        const auto third = rate((x + 0.5 * period * second).eval(), u(0));
        const auto fourth = rate((x + period * third).eval(), u(0));
        return x + (period / 6.) * (first + 2. * second + 2. * third + fourth);
    }
};

Vector scalar(double value) {
    return Vector::Constant(1, value);
}

MultipleShootingProblem controller_problem(const JointStep& joint) {
    MultipleShootingProblem problem;
    problem.horizon = 6;
    problem.system = {3, 1, 0, 0, period, make_automatic_model_map(joint), {}};
    const double current =
        gravity_torque * std::sin(position_target) / joint.motor.joint_torque(1.0);
    const double holding_voltage = joint.motor.parameters().resistance * current;
    const Eigen::Vector3d target(position_target, 0., current);
    const Eigen::Vector3d weight(16., 0.6, 0.1);
    problem.stage_cost = [target, weight, holding_voltage](double, const Vector& state,
                                                           const Vector& input) {
        const Vector error = state - target;
        const Vector gradient = weight.cwiseProduct(error);
        const double voltage_error = input(0) - holding_voltage;
        return StageObjectiveEvaluation{0.5 * error.dot(gradient) +
                                            0.04 * voltage_error * voltage_error,
                                        gradient, scalar(0.08 * voltage_error)};
    };
    problem.terminal_cost = [target, weight](double, const Vector& state) {
        const Vector error = state - target;
        const Vector gradient = 8. * weight.cwiseProduct(error);
        return ObjectiveEvaluation{0.5 * error.dot(gradient), gradient};
    };
    problem.lower_input = scalar(-4.);
    problem.upper_input = scalar(4.);
    problem.lower_state = Eigen::Vector3d(-0.2, -2.0, -2.2).replicate(1, problem.horizon + 1);
    problem.upper_state = Eigen::Vector3d(0.55, 2.0, 2.2).replicate(1, problem.horizon + 1);
    return problem;
}

} // namespace

int main() {
    const JointStep joint;
    const auto problem = controller_problem(joint);
    NonlinearProgramOptions config;
    config.optimality_tolerance = 1e-4;
    NonlinearMpc controller(problem, config);

    NonlinearDiscreteSystem sensor_model;
    sensor_model.state_dimension = 3;
    sensor_model.input_dimension = 1;
    sensor_model.output_dimension = 1;
    sensor_model.sample_time = period;
    sensor_model.g = [&joint](const Vector& x, const Vector& u) {
        return joint(0., x, u, Vector{});
    };
    sensor_model.h = [](const Vector& x, const Vector&) { return scalar(std::sin(x(0))); };

    Vector physical = Eigen::Vector3d(0.08, 0., 0.);
    UnscentedKalmanFilter estimator(sensor_model, 5e-6 * Matrix::Identity(3, 3),
                                    1e-5 * Matrix::Identity(1, 1), Vector::Zero(3),
                                    0.002 * Matrix::Identity(3, 3));
    Vector held = scalar(0.);
    double worst_voltage = 0.;
    double worst_defect = 0.;
    for (int k = 0; k < 10; ++k) {
        const Vector measurement = scalar(std::sin(physical(0)) + 0.001 * std::sin(2. * k));
        const auto corrected = estimator.correct(measurement, held);
        if (corrected.status != NumericalStatus::success) {
            return 1;
        }
        const auto plan = controller.solve(k * period, estimator.state());
        const auto command = plan.first_input();
        if (!command) {
            std::cerr << "Could not plan at sample " << k << " (" << plan.optimization.message
                      << ", feasibility " << plan.optimization.feasibility_residual
                      << ", stationarity " << plan.optimization.stationarity_residual << ")\n";
            return 1;
        }
        held = *command;
        worst_voltage = std::max(worst_voltage, held.cwiseAbs().maxCoeff());
        worst_defect = std::max(worst_defect, plan.optimization.feasibility_residual);
        physical = sensor_model.g(physical, held);
        if (estimator.predict(held).status != NumericalStatus::success) {
            return 1;
        }
        if (physical(0) < -0.2 || physical(0) > 0.55 || std::abs(physical(1)) > 2.0) {
            return 1;
        }
    }
    const double position_error = std::abs(physical(0) - position_target);
    std::cout << "Joint position error (rad) " << position_error << '\n'
              << "Largest applied voltage (V) " << worst_voltage << '\n'
              << "Largest plan feasibility residual " << worst_defect << '\n';
    return position_error < 0.08 && worst_voltage <= 4.0 &&
                   worst_defect <= config.feasibility_tolerance
               ? 0
               : 1;
}

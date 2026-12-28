#include <control_library/continuous_nmpc.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace control_library;

namespace {
Vector one(double value) { return Vector::Constant(1, value); }

TimedContinuousSystem joint_model() {
    TimedContinuousSystem joint;
    joint.state_dimension = 2;
    joint.input_dimension = 1;
    joint.dynamics.value = [](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return (Vector(2) << x(1), -std::sin(x(0)) - .3*x(1) + u(0)).finished();
    };
    joint.dynamics.jacobian = [](double, const Vector& x, const Vector&, const Vector&) {
        Matrix A(2,2), B(2,1);
        A << 0, 1, -std::cos(x(0)), -.3;
        B << 0, 1;
        return ModelJacobian{A, B, Matrix(2,0)};
    };
    return joint;
}
} // namespace

int main() {
    try {
        constexpr double reference = .35;
        constexpr double sample_time = .2;
        const double equilibrium_torque = std::sin(reference);
        ContinuousShootingProblem problem;
        problem.system = joint_model();
        problem.sample_time = sample_time;
        problem.horizon = 8;
        problem.initial_state = Vector::Zero(2);
        problem.running_cost = [equilibrium_torque, reference](double, const Vector& x, const Vector& u) {
            const double position_error = x(0) - reference;
            const double torque_error = u(0) - equilibrium_torque;
            Vector gx(2);
            gx << 4*position_error, .4*x(1);
            return StageObjectiveEvaluation{2*position_error*position_error + .2*x(1)*x(1) +
                                               .1*torque_error*torque_error,
                                           gx, one(.2*torque_error)};
        };
        problem.terminal_cost = [reference](double, const Vector& x) {
            const double position_error = x(0) - reference;
            Vector gradient(2);
            gradient << 12*position_error, 2*x(1);
            return ObjectiveEvaluation{6*position_error*position_error + x(1)*x(1), gradient};
        };
        problem.lower_input = one(-2);
        problem.upper_input = one(2);
        problem.input_rate.lower = one(-.4);
        problem.input_rate.upper = one(.4);
        problem.path_constraint.lower = one(-1.4);
        problem.path_constraint.upper = one(1.4);
        problem.path_constraint.evaluate = [](double, const Vector& x, const Vector&) {
            Matrix jacobian(1,3);
            jacobian << 0, 1, 0;
            return ValueJacobian{one(x(1)), jacobian};
        };
        NonlinearProgramOptions solver;
        solver.maximum_iterations = 100;
        solver.feasibility_tolerance = 1e-7;
        solver.optimality_tolerance = 1e-6;
        ContinuousShootingOptions integration;
        integration.integration_substeps = 4;
        integration.verification_substeps = 8;
        ContinuousNonlinearMpc controller(problem, solver, integration);

        Vector state = Vector::Zero(2);
        Vector previous = one(0);
        std::cout << "time,position,velocity,torque,observed_path_violation\n";
        std::cout << std::fixed << std::setprecision(6);
        for (int k = 0; k < 20; ++k) {
            const double time = sample_time*k;
            const auto result = controller.solve(time, state, previous);
            const auto command = result.first_input();
            if (!result.complete() || !result.sampled_feasible || !command || !command->allFinite() ||
                result.intersample.status != IntersampleStatus::no_observed_violation ||
                result.intersample.evaluations == 0 || result.intersample.maximum_violation > 1e-7 ||
                std::abs((*command)(0)) > 2 + 1e-7 ||
                std::abs((*command)(0)-previous(0)) > .4 + 1e-6) {
                throw std::runtime_error("The controller did not return an admissible command");
            }
            std::cout << time << ',' << state(0) << ',' << state(1) << ',' << (*command)(0)
                      << ',' << result.intersample.maximum_violation << '\n';
            // Apply the accepted torque to a finer ZOH RK4 plant simulation.
            const TimedOperatingPoint plant_point{time, state, *command, Vector{}};
            state = integrate_held_interval(problem.system, plant_point, sample_time, 12).transition.value;
            if (!state.allFinite() || std::abs(state(1)) > 1.4 + 1e-5)
                throw std::runtime_error("The simulated joint left the velocity limit");
            previous = *command;
        }
        if (std::abs(state(0)-reference) >= reference)
            throw std::runtime_error("The joint did not reduce its position error");
        std::cout << "Final position " << state(0) << ", velocity " << state(1)
                  << ", absolute position error " << std::abs(state(0)-reference) << '\n';
        std::cout << "Path checks are finite observations, not an intersample certificate.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Continuous joint NMPC example failed: " << error.what() << '\n';
        return 1;
    }
}

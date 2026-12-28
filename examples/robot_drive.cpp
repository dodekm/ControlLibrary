#include <control_library/actuators.hpp>
#include <control_library/continuous_discrete_ekf.hpp>
#include <control_library/optimal.hpp>
#include <control_library/rigid_body_dynamics.hpp>
#include <control_library/robust_least_squares.hpp>
#include <control_library/statistics.hpp>

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

constexpr double sample_time = 0.02;
constexpr int horizon = 50;
constexpr double gravity = 9.81;
constexpr double length = 0.8;
constexpr double mass1 = 2.0;
constexpr double mass2 = 1.5;
constexpr double center1 = 0.4;
constexpr double center2 = 0.3;
constexpr double inertia1 = 0.17;
constexpr double inertia2 = 0.09;

template <typename Scalar> using State = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

struct RobotDrive {
    DcMotor motor{DcMotorParameters{2.0, 0.035, 0.08, 0.08, 50.0}};

    template <typename Scalar>
    State<Scalar> operator()(double, const State<Scalar>& x, const State<Scalar>& u,
                             const State<Scalar>& friction) const {
        using std::cos;
        using std::sin;
        const Scalar coupling = (mass2 * length * center2) * cos(x(1));
        const Scalar sine_coupling = (mass2 * length * center2) * sin(x(1));
        const double m22 = inertia2 + mass2 * center2 * center2;
        const Scalar m11 =
            inertia1 + m22 + mass1 * center1 * center1 + mass2 * length * length + 2 * coupling;
        const Scalar m12 = m22 + coupling;
        const Scalar g2 = (mass2 * center2 * gravity) * cos(x(0) + x(1));
        const Scalar g1 = (gravity * (mass1 * center1 + mass2 * length)) * cos(x(0)) + g2;
        const Scalar torque1 = motor.joint_torque(x(4)) - friction(0) * x(2) - g1 +
                               sine_coupling * (2 * x(2) * x(3) + x(3) * x(3));
        const Scalar torque2 =
            motor.joint_torque(x(5)) - friction(1) * x(3) - g2 - sine_coupling * x(2) * x(2);
        // Keep the 2-by-2 SPD solve scalar-generic for differentiation.
        const Scalar pivot = m22 - m12 * (m12 / m11);
        const Scalar acceleration2 = (torque2 - (m12 / m11) * torque1) / pivot;
        const Scalar acceleration1 = (torque1 - m12 * acceleration2) / m11;
        State<Scalar> result(6);
        result << x(2), x(3), acceleration1, acceleration2,
            motor.current_derivative(u(0), x(4), x(2)), motor.current_derivative(u(1), x(5), x(3));
        return result;
    }

    template <typename Scalar>
    State<Scalar> sampled(double time, State<Scalar> x, const State<Scalar>& u,
                          const State<Scalar>& friction) const {
        constexpr int subdivisions = 4;
        constexpr double h = sample_time / subdivisions;
        for (int k = 0; k < subdivisions; ++k) {
            const State<Scalar> a = (*this)(time, x, u, friction);
            const State<Scalar> b = (*this)(time + 0.5 * h, (x + 0.5 * h * a).eval(), u, friction);
            const State<Scalar> c = (*this)(time + 0.5 * h, (x + 0.5 * h * b).eval(), u, friction);
            const State<Scalar> d = (*this)(time + h, (x + h * c).eval(), u, friction);
            x += (h / 6) * (a + 2 * b + 2 * c + d);
            time += h;
        }
        return x;
    }
};

struct EncoderOutput {
    template <typename Scalar>
    State<Scalar> operator()(double, const State<Scalar>& x, const State<Scalar>&,
                             const State<Scalar>&) const {
        return x.head(2);
    }
};

struct SampledDrive {
    RobotDrive drive;

    template <typename Scalar>
    State<Scalar> operator()(double time, const State<Scalar>& x, const State<Scalar>& u,
                             const State<Scalar>& friction) const {
        return drive.sampled(time, x, u, friction);
    }
};

Vector pair(double a, double b) {
    return (Vector(2) << a, b).finished();
}

RigidBodyChain rigid_model(const Vector& friction) {
    RigidBodyChain model;
    model.chain.joints.resize(2);
    model.chain.joints[1].parent_to_joint.translation().x() = length;
    model.links = {{mass1, Eigen::Vector3d(center1, 0, 0), inertia1 * Eigen::Matrix3d::Identity()},
                   {mass2, Eigen::Vector3d(center2, 0, 0), inertia2 * Eigen::Matrix3d::Identity()}};
    model.gravity_base = Eigen::Vector3d(0, -gravity, 0);
    model.viscous_friction = friction;
    return model;
}

Vector initial_equilibrium(const RobotDrive& drive, const RigidBodyChain& rigid) {
    Vector x = Vector::Zero(6);
    x.head(2) = pair(0.25, -0.35);
    const auto torque = rigid_body_gravity_torques(rigid, x.head(2));
    const auto& motor = drive.motor.parameters();
    x.tail(2) = torque / (motor.torque_constant * motor.gear_ratio);
    return x;
}

FiniteHorizonTrackingProblem tracking_problem(const TimedDiscreteSystem& model,
                                              const Vector& initial, const Vector& voltage,
                                              const Vector& friction) {
    FiniteHorizonTrackingProblem problem;
    const Matrix weight = (Vector(6) << 150.0, 120.0, 5.0, 4.0, 0.03, 0.03).finished().asDiagonal();
    const Matrix input_weight = 0.15 * Matrix::Identity(2, 2);
    Vector state = initial;
    for (int k = 0; k < horizon; ++k) {
        const double t = k * sample_time;
        const Vector reference_voltage =
            voltage + pair(0.18 * std::sin(7 * t), 0.13 * std::sin(4 * t));
        const auto local_model = linearize(model, {t, state, reference_voltage, friction});
        problem.A.push_back(local_model.model.A);
        problem.B.push_back(local_model.model.B);
        problem.affine.push_back(local_model.next_state - local_model.model.A * state -
                                 local_model.model.B * reference_voltage);
        problem.state_reference.push_back(state);
        problem.input_reference.push_back(reference_voltage);
        problem.Q.push_back(weight);
        problem.R.push_back(input_weight);
        state = local_model.next_state;
    }
    problem.terminal_cost = 4 * weight;
    problem.terminal_state_reference = state;
    return problem;
}

double uniform_centered(std::mt19937_64& engine) {
    return 2.0 * static_cast<double>(engine() >> 11) / 9007199254740992.0 - 1.0;
}

struct TrackingResult {
    double final_position_error;
    double mean_innovation_squared;
};

TrackingResult track(const TimedContinuousSystem& model,
                     const FiniteHorizonTrackingProblem& problem, const Vector& friction) {
    const auto design = finite_horizon_tracking_lqr(problem);
    const Vector initial = problem.state_reference.front();
    Vector plant = initial;
    plant.head(2) += pair(0.035, -0.025);
    constexpr double noise_bound = 2e-4;
    ContinuousDiscreteEkf filter(model, 1e-6 * Matrix::Identity(6, 6),
                                 (noise_bound * noise_bound / 3.0) * Matrix::Identity(2, 2), 0.0,
                                 initial, 0.02 * Matrix::Identity(6, 6), friction);
    Vector applied = problem.input_reference.front();
    double innovation_squared = 0;
    std::mt19937_64 noise(618);
    for (int k = 0; k < horizon; ++k) {
        const double t = k * sample_time;
        const Vector y = model.output.value(t, plant, applied, friction) +
                         noise_bound * pair(uniform_centered(noise), uniform_centered(noise));
        const auto corrected = filter.correct(t, y, applied);
        if (!corrected.complete() || !corrected.innovation) {
            throw std::runtime_error("Robot measurement update failed");
        }
        innovation_squared += corrected.innovation->normalized_squared;
        applied = -design.K[k] * filter.state() - design.feedforward[k];
        applied = applied.cwiseMax(-24.0).cwiseMin(24.0);
        const double next = (k + 1) * sample_time;
        const auto integrated = integrate_dormand_prince(
            [&](double time, const Vector& state) {
                return model.dynamics.value(time, state, applied, friction);
            },
            plant, t, next);
        if (!integrated.complete() || !filter.predict_to(next, applied).complete()) {
            throw std::runtime_error("Robot propagation failed");
        }
        plant = integrated.state;
    }
    return {(plant.head(2) - problem.terminal_state_reference.head(2)).norm(),
            innovation_squared / horizon};
}

struct Observation {
    Vector state, input, next_velocity;
};

std::vector<Observation> collect_data(const RobotDrive& drive, const Vector& friction,
                                      const Vector& equilibrium, const Vector& voltage, int count,
                                      std::mt19937_64& noise, bool outlier) {
    std::vector<Observation> data;
    for (int j = 0; j < count; ++j) {
        Vector x = equilibrium;
        x(0) += 0.06 * uniform_centered(noise);
        x(1) += 0.06 * uniform_centered(noise);
        x.segment(2, 2) = 0.7 * pair(uniform_centered(noise), uniform_centered(noise));
        const Vector u = voltage + pair(uniform_centered(noise), uniform_centered(noise));
        Vector observed = drive.sampled(0, x, u, friction).segment(2, 2);
        observed += 5e-5 * pair(uniform_centered(noise), uniform_centered(noise));
        if (outlier && j == 3) {
            observed(0) += 0.02;
        }
        data.push_back({x, u, observed});
    }
    return data;
}

double held_out_velocity_rmse(const RobotDrive& drive, const std::vector<Observation>& data,
                              const Vector& estimate) {
    double error = 0;
    for (const auto& row : data) {
        error +=
            (drive.sampled(0, row.state, row.input, estimate).segment(2, 2) - row.next_velocity)
                .squaredNorm();
    }
    return std::sqrt(error / (2 * data.size()));
}

const Vector& constant_vector(const Vector& value, double) {
    return value;
}

ActiveVector constant_vector(const Vector& value, const ActiveScalar& reference) {
    ActiveVector result(value.size());
    for (Eigen::Index j = 0; j < value.size(); ++j) {
        result(j) = ActiveScalar(value(j), Vector::Zero(reference.derivatives().size()));
    }
    return result;
}

struct DriveResiduals {
    const RobotDrive& drive;
    const std::vector<Observation>& data;

    template <typename Scalar> State<Scalar> operator()(const State<Scalar>& parameters) const {
        State<Scalar> residual(2 * static_cast<Eigen::Index>(data.size()));
        for (std::size_t k = 0; k < data.size(); ++k) {
            const auto& row = data[k];
            // RK stages mix measured constants and active trajectory components.
            // Give both the same derivative width for nested Eigen expressions.
            const auto state = constant_vector(row.state, parameters(0));
            const auto input = constant_vector(row.input, parameters(0));
            const auto next = drive.sampled(0, state, input, parameters);
            const Eigen::Index i = 2 * static_cast<Eigen::Index>(k);
            residual(i) = next(2) - row.next_velocity(0);
            residual(i + 1) = next(3) - row.next_velocity(1);
        }
        return residual;
    }
};

RobustLeastSquaresResult identify(const RobotDrive& drive, const std::vector<Observation>& data,
                                  const Vector& initial) {
    const auto residuals = make_automatic_vector_map(DriveResiduals{drive, data});
    const LeastSquaresProblem problem{residuals.value, [&](const Vector& parameters) {
                                          return evaluate_jacobian(residuals, parameters).jacobian;
                                      }};
    RobustLeastSquaresOptions options;
    options.loss = RobustLoss::huber;
    options.scale = Vector::Constant(2 * static_cast<Eigen::Index>(data.size()), 5e-5);
    options.solver.gradient_tolerance = 1e-4;
    return robust_nonlinear_least_squares(problem, initial, options);
}

} // namespace

int main() {
    const RobotDrive drive;
    const Vector friction = pair(0.19, 0.11);
    const auto rigid = rigid_model(friction);
    const Vector initial = initial_equilibrium(drive, rigid);
    const Vector voltage = drive.motor.parameters().resistance * initial.tail(2);
    const State<double> static_derivative = drive(0, initial, voltage, friction);
    if (static_derivative.norm() > 1e-9) {
        std::cerr << "Scalar-generic actuator model disagrees with the rigid-chain equilibrium\n";
        return 1;
    }
    Vector moving = initial;
    moving.head(2) += pair(0.05, -0.07);
    moving.segment(2, 2) = pair(-0.2, 0.4);
    moving.tail(2) += pair(0.09, -0.12);
    const Vector torque = drive.motor.joint_torque(1.0) * moving.tail(2);
    const Vector rigid_acceleration =
        rigid_body_forward_dynamics(rigid, moving.head(2), moving.segment(2, 2), torque);
    const Vector moving_derivative = drive(0, moving, voltage, friction);
    if (!moving_derivative.segment(2, 2).isApprox(rigid_acceleration, 1e-12)) {
        std::cerr << "Scalar-generic actuator model disagrees with rigid-chain acceleration\n";
        return 1;
    }

    const auto observation = make_automatic_model_map(EncoderOutput{});
    const TimedContinuousSystem model{6, 2, 2, 2, make_automatic_model_map(drive), observation};
    const auto transition = make_automatic_model_map(SampledDrive{drive});
    const TimedDiscreteSystem sampled{6, 2, 2, 2, sample_time, transition, observation};
    const auto problem = tracking_problem(sampled, initial, voltage, friction);
    const auto tracked = track(model, problem, friction);

    std::mt19937_64 noise(217);
    const auto training = collect_data(drive, friction, initial, voltage, 24, noise, true);
    const auto held_out = collect_data(drive, friction, initial, voltage, 10, noise, false);
    const Vector guess = pair(0.27, 0.17);
    const auto fit = identify(drive, training, guess);
    const double baseline = held_out_velocity_rmse(drive, held_out, guess);
    const double predicted = held_out_velocity_rmse(drive, held_out, fit.solution);
    std::cout << "Robot final joint error (rad): " << tracked.final_position_error
              << "\nMean normalized innovation squared: " << tracked.mean_innovation_squared
              << "\nIdentified friction (N m s/rad): " << fit.solution.transpose()
              << "\nHeld-out joint speed RMSE (rad/s): " << predicted << " (initial " << baseline
              << ")\n";
    return tracked.final_position_error < 0.025 && std::isfinite(tracked.mean_innovation_squared) &&
                   fit.status == NumericalStatus::success && fit.rank == 2 &&
                   (fit.solution - friction).norm() < 0.025 && predicted < 0.5 * baseline
               ? 0
               : 1;
}

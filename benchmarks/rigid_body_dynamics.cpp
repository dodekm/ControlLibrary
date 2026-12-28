#include <control_library/rigid_body_dynamics.hpp>

#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    RigidBodyChain model;
    Vector configuration;
    Vector velocity;
    Vector acceleration;
    Vector generalized_force;
    Vector bias_force;
    Matrix reference_mass;
};

struct Timing {
    double median_ms;
    double minimum_ms;
    double maximum_ms;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Workload make_workload(Eigen::Index n) {
    Workload workload;
    workload.model.chain.joints.resize(static_cast<std::size_t>(n));
    workload.model.links.resize(static_cast<std::size_t>(n));
    workload.model.viscous_friction = Vector::Constant(n, 0.015);
    for (Eigen::Index i = 0; i < n; ++i) {
        auto& joint = workload.model.chain.joints[static_cast<std::size_t>(i)];
        const double index = static_cast<double>(i + 1);
        Eigen::Vector3d axis(1.0 + 0.03 * std::sin(index), 0.4 + 0.02 * index,
                             0.7 + 0.05 * std::cos(index));
        axis.normalize();
        joint.type = i % 3 == 1 ? JointType::prismatic : JointType::revolute;
        joint.axis = axis;
        joint.parent_to_joint.translation() << 0.16 + 0.005 * index,
            0.025 * std::sin(0.3 * index), 0.02 * std::cos(0.2 * index);
        joint.parent_to_joint.linear() =
            Eigen::AngleAxisd(0.025 * index, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        joint.joint_to_child.translation() << 0.14 + 0.003 * index, -0.015 * std::cos(index),
            0.01 * std::sin(0.4 * index);
        joint.joint_to_child.linear() =
            Eigen::AngleAxisd(0.018 * index, Eigen::Vector3d::UnitX()).toRotationMatrix();

        auto& link = workload.model.links[static_cast<std::size_t>(i)];
        link.mass = 1.0 + 0.015 * index;
        link.center_of_mass << 0.04 + 0.001 * index, -0.02 * std::sin(index), 0.015;
        link.inertia_com =
            Eigen::Vector3d(0.042, 0.051, 0.067).asDiagonal() * (1.0 + 0.01 * index);
    }
    workload.configuration.resize(n);
    workload.velocity.resize(n);
    workload.acceleration.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double index = static_cast<double>(i + 1);
        workload.configuration[i] = 0.15 * std::sin(0.13 * index);
        workload.velocity[i] = 0.22 * std::cos(0.09 * index);
        workload.acceleration[i] = 0.18 * std::sin(0.07 * index + 0.2);
    }
    workload.model.validate();

    const Vector zero = Vector::Zero(n);
    const Vector gravity = rigid_body_gravity_torques(workload.model, workload.configuration);
    workload.reference_mass.resize(n, n);
    for (Eigen::Index column = 0; column < n; ++column) {
        const Vector unit = Vector::Unit(n, column);
        workload.reference_mass.col(column) =
            rigid_body_inverse_dynamics(workload.model, workload.configuration, zero, unit) - gravity;
    }
    workload.reference_mass =
        (0.5 * (workload.reference_mass + workload.reference_mass.transpose())).eval();
    const Vector bias = rigid_body_velocity_bias(workload.model, workload.configuration,
                                                 workload.velocity);
    workload.bias_force = bias + gravity +
                          workload.model.viscous_friction.cwiseProduct(workload.velocity);
    workload.generalized_force = workload.reference_mass * workload.acceleration +
                                 workload.bias_force;
    return workload;
}

template <typename Calculate, typename Validate>
Timing measure(Calculate calculate, Validate validate) {
    constexpr int repetitions = 9;
    const double expected = validate(calculate());
    for (int warmup = 0; warmup < 2; ++warmup) {
        if (std::abs(validate(calculate()) - expected) > 1e-10 * std::max(1.0, std::abs(expected)))
            throw std::runtime_error("Rigid-body warmup changed its reference witness");
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        auto result = calculate();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        timings.push_back(elapsed);
        const double witness = validate(result);
        if (std::abs(witness - expected) > 1e-10 * std::max(1.0, std::abs(expected)))
            throw std::runtime_error("Repeated rigid-body calculation changed its witness");
    }
    return {median(timings), *std::min_element(timings.begin(), timings.end()),
            *std::max_element(timings.begin(), timings.end())};
}

void benchmark_dimension(Eigen::Index n) {
    const Workload workload = make_workload(n);
    const double mass_scale = std::max(1.0, workload.reference_mass.stableNorm());
    const double force_scale = std::max(1.0, workload.generalized_force.stableNorm());
    const double acceleration_scale = std::max(1.0, workload.acceleration.stableNorm());

    const auto validate_mass = [&](const Matrix& mass) {
        if (mass.rows() != n || mass.cols() != n || !mass.allFinite() ||
            (mass - workload.reference_mass).stableNorm() > 2e-10 * mass_scale ||
            (mass - mass.transpose()).stableNorm() > 2e-12 * mass_scale ||
            Eigen::LLT<Matrix>(mass).info() != Eigen::Success) {
            throw std::runtime_error("Mass matrix disagrees with inverse-dynamics columns");
        }
        return mass.trace();
    };
    const auto validate_inverse = [&](const Vector& force) {
        if (force.size() != n || !force.allFinite() ||
            (force - workload.generalized_force).stableNorm() > 2e-10 * force_scale) {
            throw std::runtime_error("Inverse dynamics disagrees with M*a + bias + gravity + friction");
        }
        return force.sum();
    };
    const auto validate_forward = [&](const Vector& acceleration) {
        if (acceleration.size() != n || !acceleration.allFinite() ||
            (acceleration - workload.acceleration).stableNorm() > 2e-9 * acceleration_scale) {
            throw std::runtime_error("Forward dynamics disagrees with the inverse-dynamics round trip");
        }
        return acceleration.sum();
    };

    const Vector applied_force = Vector::LinSpaced(n, -0.75, 0.6);
    const Vector arbitrary_rhs = applied_force - workload.bias_force;
    const Vector expected = workload.reference_mass.llt().solve(arbitrary_rhs);
    const Vector actual = rigid_body_forward_dynamics(
        workload.model, workload.configuration, workload.velocity, applied_force);
    const double forward_error = (actual - expected).stableNorm() / std::max(1., expected.stableNorm());
    const double residual = (workload.reference_mass * actual - arbitrary_rhs).stableNorm() /
                            (mass_scale * actual.stableNorm() + arbitrary_rhs.stableNorm());
    if (!(forward_error < 2e-9 && residual < 2e-12)) {
        throw std::runtime_error("Forward dynamics failed the arbitrary-force dense reference");
    }

    const Timing mass = measure(
        [&] { return rigid_body_mass_matrix(workload.model, workload.configuration); }, validate_mass);
    const Timing inverse = measure(
        [&] {
            return rigid_body_inverse_dynamics(workload.model, workload.configuration,
                                               workload.velocity, workload.acceleration);
        },
        validate_inverse);
    const Timing forward = measure(
        [&] {
            return rigid_body_forward_dynamics(workload.model, workload.configuration,
                                               workload.velocity, workload.generalized_force);
        },
        validate_forward);

    std::cout << "Rigid-body dynamics, dof=" << n << ", joint types=revolute/prismatic mix, "
              << "median of 9 public calls after two warmups\n"
              << std::setprecision(10) << "Mass matrix " << mass.median_ms << " ms ["
              << mass.minimum_ms << ", " << mass.maximum_ms << "]\n"
              << "Inverse dynamics " << inverse.median_ms << " ms [" << inverse.minimum_ms << ", "
              << inverse.maximum_ms << "]\n"
              << "Forward dynamics " << forward.median_ms << " ms [" << forward.minimum_ms << ", "
              << forward.maximum_ms << "]\n"
              << "Arbitrary-force forward error " << std::scientific << forward_error
              << ", scaled residual " << residual << std::fixed << '\n';
}

} // namespace

int main() {
    std::cout << std::fixed;
    benchmark_dimension(2);
    benchmark_dimension(8);
    benchmark_dimension(24);
    benchmark_dimension(32);
    benchmark_dimension(48);
    benchmark_dimension(64);
    benchmark_dimension(128);
}

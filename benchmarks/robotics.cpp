#include <control_library/robotics.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;
constexpr double pi = 3.14159265358979323846;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

SerialChain make_chain(Eigen::Index degrees_of_freedom) {
    SerialChain chain;
    chain.joints.reserve(static_cast<std::size_t>(degrees_of_freedom));
    for (Eigen::Index i = 0; i < degrees_of_freedom; ++i) {
        const Eigen::Vector3d raw_axis(1.0 + 0.1 * static_cast<double>(i % 3),
                                       0.4 + 0.07 * static_cast<double>(i % 5),
                                       0.7 + 0.03 * static_cast<double>(i % 7));
        const Eigen::Vector3d axis = raw_axis.normalized();
        SerialJoint joint;
        joint.type = i % 4 == 1 ? JointType::prismatic : JointType::revolute;
        joint.axis = axis;
        joint.parent_to_joint.linear() =
            Eigen::AngleAxisd(0.04 * static_cast<double>(i % 7), Eigen::Vector3d::UnitZ())
                .toRotationMatrix();
        joint.parent_to_joint.translation() =
            Eigen::Vector3d(0.1 + 0.01 * i, -0.02 * (i % 3), 0.03 * (i % 4));
        joint.joint_to_child.linear() =
            Eigen::AngleAxisd(-0.025 * static_cast<double>(i % 5), Eigen::Vector3d::UnitY())
                .toRotationMatrix();
        joint.joint_to_child.translation() =
            Eigen::Vector3d(0.2, 0.01 * static_cast<double>(i % 2), 0.03);
        chain.joints.push_back(joint);
    }
    chain.tool_transform.translation() = Eigen::Vector3d(0.15, -0.04, 0.08);
    chain.validate();
    return chain;
}

Vector make_configuration(const SerialChain& chain) {
    Vector configuration(chain.dof());
    for (Eigen::Index i = 0; i < chain.dof(); ++i) {
        configuration(i) = 0.2 * std::sin(0.13 * static_cast<double>(i + 1));
    }
    return configuration;
}

Eigen::Isometry3d reference_forward_kinematics(const SerialChain& chain, const Vector& q) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    for (Eigen::Index i = 0; i < chain.dof(); ++i) {
        const auto& joint = chain.joints[static_cast<std::size_t>(i)];
        Eigen::Isometry3d motion = Eigen::Isometry3d::Identity();
        if (joint.type == JointType::revolute) {
            motion.linear() = Eigen::AngleAxisd(q(i), joint.axis).toRotationMatrix();
        } else {
            motion.translation() = q(i) * joint.axis;
        }
        pose = pose * joint.parent_to_joint * motion * joint.joint_to_child;
    }
    return pose * chain.tool_transform;
}

Matrix reference_geometric_jacobian(const SerialChain& chain, const Vector& q) {
    constexpr double step = 1e-6;
    Matrix jacobian(6, chain.dof());
    for (Eigen::Index column = 0; column < chain.dof(); ++column) {
        Vector plus = q, minus = q;
        plus(column) += step;
        minus(column) -= step;
        const auto pose_plus = reference_forward_kinematics(chain, plus);
        const auto pose_minus = reference_forward_kinematics(chain, minus);
        jacobian.block<3, 1>(0, column) =
            (pose_plus.translation() - pose_minus.translation()) / (2.0 * step);
        const Eigen::AngleAxisd delta(pose_plus.linear() * pose_minus.linear().transpose());
        jacobian.block<3, 1>(3, column) = delta.angle() * delta.axis() / (2.0 * step);
    }
    return jacobian;
}

template <typename Calculate> double measure(Calculate calculate, const Vector& q, int calls) {
    double checksum = 0.0;
    const auto start = Clock::now();
    for (int call = 0; call < calls; ++call) {
        checksum += calculate(q);
    }
    if (!std::isfinite(checksum)) {
        throw std::runtime_error("Robotics benchmark returned a nonfinite checksum");
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void benchmark_chain(Eigen::Index degrees_of_freedom, int fk_calls, int jacobian_calls) {
    const SerialChain chain = make_chain(degrees_of_freedom);
    const Vector q = make_configuration(chain);
    const auto expected_pose = reference_forward_kinematics(chain, q);
    const auto expected_jacobian = reference_geometric_jacobian(chain, q);
    const auto pose = forward_kinematics(chain, q);
    const auto jacobian = geometric_jacobian_base(chain, q);
    const double pose_error = (pose.translation() - expected_pose.translation()).norm() +
                              (pose.linear() - expected_pose.linear()).norm();
    const double jacobian_error = (jacobian - expected_jacobian).stableNorm();
    if (pose_error > 2e-12 || jacobian_error > 2e-7) {
        throw std::runtime_error("Robotics benchmark failed its independent transform check");
    }

    constexpr int repetitions = 9;
    std::vector<double> fk_times, jacobian_times;
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)measure(
            [&](const Vector& value) {
                return forward_kinematics(chain, value).translation().sum();
            },
            q, fk_calls);
        (void)measure(
            [&](const Vector& value) { return geometric_jacobian_base(chain, value).sum(); }, q,
            jacobian_calls);
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto first =
            repetition % 2 == 0
                ? measure(
                      [&](const Vector& value) {
                          return forward_kinematics(chain, value).translation().sum();
                      },
                      q, fk_calls)
                : measure(
                      [&](const Vector& value) {
                          return geometric_jacobian_base(chain, value).sum();
                      },
                      q, jacobian_calls);
        const auto second =
            repetition % 2 == 0
                ? measure(
                      [&](const Vector& value) {
                          return geometric_jacobian_base(chain, value).sum();
                      },
                      q, jacobian_calls)
                : measure(
                      [&](const Vector& value) {
                          return forward_kinematics(chain, value).translation().sum();
                      },
                      q, fk_calls);
        fk_times.push_back(repetition % 2 == 0 ? first : second);
        jacobian_times.push_back(repetition % 2 == 0 ? second : first);
    }

    std::cout << "Serial chain, dof " << degrees_of_freedom << ", FK calls/batch " << fk_calls
              << ", Jacobian calls/batch " << jacobian_calls << ", median of 9\n"
              << std::setprecision(10) << "FK " << median(fk_times) << " ms, range "
              << *std::min_element(fk_times.begin(), fk_times.end()) << " to "
              << *std::max_element(fk_times.begin(), fk_times.end()) << " ms\n"
              << "Jacobian " << median(jacobian_times) << " ms, range "
              << *std::min_element(jacobian_times.begin(), jacobian_times.end()) << " to "
              << *std::max_element(jacobian_times.begin(), jacobian_times.end()) << " ms\n"
              << "Pose error " << pose_error << ", Jacobian error " << jacobian_error << '\n';
}

void benchmark_inverse_kinematics(Eigen::Index dof, bool rejected) {
    SerialChain chain;
    Eigen::Isometry3d target = Eigen::Isometry3d::Identity();
    Vector initial(dof);
    InverseKinematicsOptions options;
    if (rejected) {
        SerialJoint joint;
        joint.type = JointType::revolute;
        joint.axis = Eigen::Vector3d::UnitZ();
        chain.joints.assign(static_cast<std::size_t>(dof), joint);
        chain.tool_transform.translation() = Eigen::Vector3d::UnitX();
        target.translation() = Eigen::Vector3d(3., 0.1, 0.);
        initial.setZero();
        options.orientation_weight = 0.1;
        options.optimizer.max_iterations = 2;
    } else {
        chain = make_chain(dof);
        const Vector goal = make_configuration(chain);
        target = reference_forward_kinematics(chain, goal);
        initial = goal;
        for (Eigen::Index i = 0; i < dof; ++i) {
            initial(i) += 0.06 * std::cos(0.27 * static_cast<double>(i + 1));
        }
        options.optimizer.gradient_tolerance = 1e-10;
    }
    const auto validate = [&](const InverseKinematicsResult& result) {
        const bool valid_result = rejected
                                      ? result.status == NumericalStatus::max_iterations &&
                                            result.configuration.isZero(0.) && result.iterations == 2
                                      : result.complete() && result.configuration.allFinite();
        if (!valid_result) {
            throw std::runtime_error("Inverse kinematics missed its manufactured target");
        }
        const auto actual = reference_forward_kinematics(chain, result.configuration);
        const double position_error = (actual.translation() - target.translation()).stableNorm();
        const double angle = Eigen::AngleAxisd(target.linear() * actual.linear().transpose()).angle();
        const bool target_met = position_error <= options.pose_tolerance &&
                                angle <= options.pose_tolerance;
        if (!((rejected || target_met) &&
              std::abs(position_error - result.position_error) <= 1e-12 &&
              std::abs(angle - result.orientation_error) <= 1e-12)) {
            throw std::runtime_error("Inverse kinematics result failed its independent pose check");
        }
    };
    constexpr int solves = 8;
    std::array<InverseKinematicsResult, solves> results;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(inverse_kinematics(chain, target, initial, options));
    }

    std::vector<double> timings;
    double max_position_error = 0., max_angle = 0.;
    Eigen::Index iterations = 0;
    for (int batch = 0; batch < 9; ++batch) {
        const auto start = Clock::now();
        for (auto& result : results) {
            result = inverse_kinematics(chain, target, initial, options);
        }
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                          solves);
        for (const auto& result : results) {
            validate(result);
            max_position_error = std::max(max_position_error, result.position_error);
            max_angle = std::max(max_angle, result.orientation_error);
            iterations = result.iterations;
        }
    }
    std::cout << std::setprecision(10) << "IK, dof=" << dof << ", median_ms=" << median(timings)
              << ", iterations=" << iterations << ", position_error=" << max_position_error
              << ", orientation_error=" << max_angle << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc == 2 && (std::string(argv[1]) == "--ik" || std::string(argv[1]) == "--ik-rejected")) {
        const bool rejected = std::string(argv[1]) == "--ik-rejected";
        for (Eigen::Index dof : {6, 12, 24, 48}) {
            benchmark_inverse_kinematics(dof, rejected);
        }
        return 0;
    }
    if (argc != 1) {
        return 2;
    }
    benchmark_chain(2, 1000, 1000);
    benchmark_chain(12, 500, 300);
    benchmark_chain(24, 250, 150);
    benchmark_chain(48, 100, 50);
}

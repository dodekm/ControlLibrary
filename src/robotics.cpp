#include <control_library/robotics.hpp>

#include "robotics_detail.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void validate_transform(const Eigen::Isometry3d& transform, const char* message) {
    const Eigen::Matrix3d rotation = transform.linear();
    require(transform.matrix().allFinite() &&
                transform.matrix().row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-12) &&
                (rotation.transpose() * rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-8) &&
                std::abs(rotation.determinant() - 1) < 1e-8,
            message);
}

Eigen::Isometry3d evaluate_chain(const SerialChain& chain, const Vector& configuration,
                                 Matrix* joint_frames = nullptr) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    for (Eigen::Index i = 0; i < chain.dof(); ++i) {
        const auto& joint = chain.joints[static_cast<std::size_t>(i)];
        pose = pose * joint.parent_to_joint;
        if (joint_frames) {
            joint_frames->block<3, 1>(0, i) = pose.translation();
            joint_frames->block<3, 1>(3, i) = pose.linear() * joint.axis;
        }
        pose = pose * detail::joint_motion(joint, configuration(i)) * joint.joint_to_child;
    }
    return pose * chain.tool_transform;
}

void assemble_geometric_jacobian(const SerialChain& chain, const Eigen::Vector3d& tool_origin,
                                 Matrix& jacobian) {
    for (Eigen::Index i = 0; i < chain.dof(); ++i) {
        const auto& joint = chain.joints[static_cast<std::size_t>(i)];
        const Eigen::Vector3d axis = jacobian.block<3, 1>(3, i);
        auto linear = jacobian.block<3, 1>(0, i);
        if (joint.type == JointType::revolute) {
            linear = axis.cross(tool_origin - linear);
        } else {
            linear = axis;
            jacobian.block<3, 1>(3, i).setZero();
        }
    }
}

Eigen::Vector3d rotation_error(const Eigen::Matrix3d& target, const Eigen::Matrix3d& current) {
    const Eigen::AngleAxisd principal(target * current.transpose());
    return principal.angle() * principal.axis();
}

Eigen::Matrix3d inverse_right_jacobian(const Eigen::Vector3d& rotation) {
    const double angle = rotation.norm();
    const double squared_angle = angle * angle;
    const double coefficient = angle < 1e-3
                                   ? 1.0 / 12 + squared_angle / 720
                                   : (1 - 0.5 * angle / std::tan(0.5 * angle)) / squared_angle;
    Eigen::Matrix3d cross;
    cross << 0, -rotation.z(), rotation.y(), rotation.z(), 0, -rotation.x(), -rotation.y(),
        rotation.x(), 0;
    return Eigen::Matrix3d::Identity() + 0.5 * cross + coefficient * cross * cross;
}

} // namespace

void SerialChain::validate() const {
    validate_transform(tool_transform, "Tool transform must be a finite rigid transform");
    for (const auto& joint : joints) {
        require(joint.type == JointType::revolute || joint.type == JointType::prismatic,
                "Unsupported joint type");
        require(joint.axis.allFinite() && std::abs(joint.axis.norm() - 1) < 1e-10,
                "Joint axis must be a unit vector");
        validate_transform(joint.parent_to_joint, "Parent-to-joint transform is invalid");
        validate_transform(joint.joint_to_child, "Joint-to-child transform is invalid");
    }
}

void validate_configuration(const SerialChain& chain, const Vector& configuration) {
    chain.validate();
    require(configuration.size() == chain.dof(), "Configuration dimensions do not match the chain");
    require(configuration.allFinite(), "Configuration contains nonfinite values");
}

Eigen::Isometry3d forward_kinematics(const SerialChain& chain, const Vector& configuration) {
    validate_configuration(chain, configuration);
    return evaluate_chain(chain, configuration);
}

Matrix geometric_jacobian_base(const SerialChain& chain, const Vector& configuration) {
    validate_configuration(chain, configuration);
    Matrix jacobian(6, chain.dof());
    const auto pose = evaluate_chain(chain, configuration, &jacobian);
    assemble_geometric_jacobian(chain, pose.translation(), jacobian);
    return jacobian;
}

InverseKinematicsResult inverse_kinematics(const SerialChain& chain,
                                           const Eigen::Isometry3d& target, const Vector& initial,
                                           const InverseKinematicsOptions& options) {
    validate_configuration(chain, initial);
    validate_transform(target, "Target must be a finite rigid transform");
    require(options.position_weight > 0 && std::isfinite(options.position_weight),
            "Position weight must be finite and positive");
    require(options.orientation_weight > 0 && std::isfinite(options.orientation_weight),
            "Orientation weight must be finite and positive");
    require(options.pose_tolerance > 0 && std::isfinite(options.pose_tolerance),
            "Pose tolerance must be finite and positive");

    // The optimizer evaluates the residual before requesting its Jacobian.
    // Save joint frames during that traversal and only assemble the Jacobian
    // when it is needed. A rejected trial can leave a different point cached.
    Vector cached_configuration;
    Matrix joint_frames(6, chain.dof());
    Eigen::Vector3d tool_origin, translation_error, angular_error;
    const auto matches = [&](const Vector& configuration) {
        return cached_configuration.size() == configuration.size() &&
               (cached_configuration.array() == configuration.array()).all();
    };
    const auto refresh = [&](const Vector& configuration) {
        const auto pose = evaluate_chain(chain, configuration, &joint_frames);
        tool_origin = pose.translation();
        translation_error = target.translation() - tool_origin;
        angular_error = rotation_error(target.linear(), pose.linear());
        cached_configuration = configuration;
    };
    const LeastSquaresProblem problem{
        [&](const Vector& configuration) {
            refresh(configuration);
            Vector error(6);
            error.head<3>() = options.position_weight * translation_error;
            error.tail<3>() = options.orientation_weight * angular_error;
            return error;
        },
        [&](const Vector& configuration) {
            if (!matches(configuration)) {
                refresh(configuration);
            }
            Matrix jacobian = joint_frames;
            assemble_geometric_jacobian(chain, tool_origin, jacobian);
            jacobian.topRows<3>() *= -options.position_weight;
            // Under a base-frame rotation, target * current^T is perturbed on the right.
            jacobian.bottomRows<3>() = (-options.orientation_weight *
                                        inverse_right_jacobian(angular_error) * jacobian.bottomRows<3>())
                                           .eval();
            return jacobian;
        }};
    auto solved = solve_nonlinear_least_squares(problem, initial, options.optimizer);
    if (!matches(solved.solution)) {
        const auto pose = evaluate_chain(chain, solved.solution);
        translation_error = target.translation() - pose.translation();
        angular_error = rotation_error(target.linear(), pose.linear());
    }
    const double position_error =
        std::hypot(translation_error.x(), translation_error.y(), translation_error.z());
    const double orientation_error = angular_error.norm();
    if (solved.status == NumericalStatus::success) {
        if (!std::isfinite(position_error) || !std::isfinite(orientation_error)) {
            solved.status = NumericalStatus::numerical_failure;
        } else if (position_error > options.pose_tolerance ||
                   orientation_error > options.pose_tolerance) {
            solved.status = NumericalStatus::tolerance_not_met;
        }
    }
    return {std::move(solved.solution), solved.status, solved.iterations, position_error,
            orientation_error};
}

} // namespace control_library

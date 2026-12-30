#include <control_library/robotics.hpp>

#include "robotics_detail.hpp"

#include <cmath>
#include <limits>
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

// A cached column stores three consecutive world-frame displacement pieces
// (joint motion, child offset, and next parent/tool offset), followed by the
// world-frame joint axis. Keep the pieces separate from absolute positions
// so a large common base translation cannot erase a genuine lever arm.
constexpr Eigen::Index segment_rows = 12;

Eigen::Isometry3d evaluate_chain(const SerialChain& chain, const Vector& configuration,
                                 Matrix* joint_segments = nullptr) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    for (Eigen::Index i = 0; i < chain.dof(); ++i) {
        const auto& joint = chain.joints[static_cast<std::size_t>(i)];
        if (joint_segments && i > 0) {
            joint_segments->block<3, 1>(6, i - 1).noalias() =
                pose.linear() * joint.parent_to_joint.translation();
        }
        pose = pose * joint.parent_to_joint;
        const auto motion = detail::joint_motion(joint, configuration(i));
        if (joint_segments) {
            joint_segments->block<3, 1>(9, i).noalias() = pose.linear() * joint.axis;
            joint_segments->block<3, 1>(0, i).noalias() =
                pose.linear() * motion.translation();
        }
        pose = pose * motion;
        if (joint_segments) {
            joint_segments->block<3, 1>(3, i).noalias() =
                pose.linear() * joint.joint_to_child.translation();
        }
        pose = pose * joint.joint_to_child;
    }
    if (joint_segments && chain.dof() != 0) {
        joint_segments->block<3, 1>(6, chain.dof() - 1).noalias() =
            pose.linear() * chain.tool_transform.translation();
    }
    return pose * chain.tool_transform;
}

Matrix assemble_geometric_jacobian(const SerialChain& chain, const Matrix& segments) {
    Matrix jacobian(6, chain.dof());
    Eigen::Vector3d sum = Eigen::Vector3d::Zero(), correction = Eigen::Vector3d::Zero();
    const auto accumulate = [&](const Eigen::Vector3d& displacement) {
        // Neumaier compensation also keeps a short downstream offset when
        // earlier large link displacements cancel in the lever arm.
        for (Eigen::Index k = 0; k < 3; ++k) {
            const double before = sum(k), term = displacement(k), next = before + term;
            correction(k) += std::abs(before) >= std::abs(term) ? (before - next) + term
                                                               : (term - next) + before;
            sum(k) = next;
        }
    };
    for (Eigen::Index i = chain.dof(); i-- > 0;) {
        const auto& joint = chain.joints[static_cast<std::size_t>(i)];
        accumulate(segments.block<3, 1>(6, i));
        accumulate(segments.block<3, 1>(3, i));
        accumulate(segments.block<3, 1>(0, i));
        const Eigen::Vector3d axis = segments.block<3, 1>(9, i);
        const Eigen::Vector3d lever = sum + correction;
        if (joint.type == JointType::revolute) {
            jacobian.block<3, 1>(0, i) = axis.cross(lever);
            jacobian.block<3, 1>(3, i) = axis;
        } else {
            jacobian.block<3, 1>(0, i) = axis;
            jacobian.block<3, 1>(3, i).setZero();
        }
    }
    return jacobian;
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
    Matrix segments(segment_rows, chain.dof());
    (void)evaluate_chain(chain, configuration, &segments);
    return assemble_geometric_jacobian(chain, segments);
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

    if (chain.dof() == 0) {
        // The fixed tool is the only possible configuration. There is no
        // variable or gradient to optimize, but still validate the supplied
        // optimizer settings, just as on the positive-dimensional path.
        const auto& solver = options.optimizer;
        const auto positive = [](double value) { return std::isfinite(value) && value > 0.0; };
        require(solver.max_iterations >= 1 && positive(solver.gradient_tolerance) &&
                    positive(solver.step_tolerance) && positive(solver.initial_damping) &&
                    positive(solver.difference_step),
                "Invalid nonlinear least-squares problem or options");
        const auto& pose = chain.tool_transform;
        const Eigen::Vector3d translation = target.translation() - pose.translation();
        // A difference of finite translations can overflow. Its norm
        // is then genuinely unrepresentable, not an indeterminate NaN.
        const double position_error = translation.allFinite()
                                          ? std::hypot(translation.x(), translation.y(), translation.z())
                                          : std::numeric_limits<double>::infinity();
        const double orientation_error = rotation_error(target.linear(), pose.linear()).norm();
        const NumericalStatus status =
            !std::isfinite(position_error) || !std::isfinite(orientation_error)
                ? NumericalStatus::numerical_failure
                : position_error <= options.pose_tolerance && orientation_error <= options.pose_tolerance
                      ? NumericalStatus::success
                      : NumericalStatus::tolerance_not_met;
        return {initial, status, 0, position_error, orientation_error};
    }

    // The optimizer evaluates the residual before requesting its Jacobian.
    // Save relative joint segments during that traversal and only assemble the Jacobian
    // when it is needed. A rejected trial can leave a different point cached.
    Vector cached_configuration;
    Matrix joint_segments(segment_rows, chain.dof());
    Eigen::Vector3d translation_error, angular_error;
    const auto matches = [&](const Vector& configuration) {
        return cached_configuration.size() == configuration.size() &&
               (cached_configuration.array() == configuration.array()).all();
    };
    const auto refresh = [&](const Vector& configuration) {
        const auto pose = evaluate_chain(chain, configuration, &joint_segments);
        translation_error = target.translation() - pose.translation();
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
            Matrix jacobian = assemble_geometric_jacobian(chain, joint_segments);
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

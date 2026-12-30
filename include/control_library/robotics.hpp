/// @file
/// @brief Fixed-base serial-chain kinematics and local inverse kinematics.
/// @ingroup cl_robotics

#pragma once

#include <control_library/optimization.hpp>

#include <Eigen/Geometry>
#include <vector>

namespace control_library {

/// @enum JointType
/// @brief Motion of a one-degree-of-freedom joint about or along its local axis.

/// @var JointType::revolute
/// Right-handed rotation, with position measured in radians.

/// @var JointType::prismatic
/// Translation along the positive axis, with position measured in metres.
enum class JointType { revolute, prismatic };

/// @brief Joint frame and motion type in a right-handed serial chain.
///
/// The transform from child coordinates to parent coordinates is parent_to_joint * motion(q) *
/// joint_to_child.
struct SerialJoint {
    /// @brief Revolute or prismatic joint motion.
    JointType type{JointType::revolute};
    /// @brief Unit motion axis expressed in the joint frame.
    Eigen::Vector3d axis{Eigen::Vector3d::UnitZ()};
    /// @brief Pose of the joint frame in the parent link frame.
    Eigen::Isometry3d parent_to_joint{Eigen::Isometry3d::Identity()};
    /// @brief Pose of the child link in the moving joint frame.
    Eigen::Isometry3d joint_to_child{Eigen::Isometry3d::Identity()};
};
/// @brief Fixed-base sequence of scalar joints terminated by a rigid tool transform.
struct SerialChain {
    /// @brief Joints in order from base to tool.
    std::vector<SerialJoint> joints;
    /// @brief Pose of the tool frame expressed in the last child frame, or in the base frame for an
    /// empty chain.
    Eigen::Isometry3d tool_transform{Eigen::Isometry3d::Identity()};
    /// @brief Check that joint types, unit axes and rigid transforms are valid.
    /// @throws std::invalid_argument If a joint or tool setting is invalid.
    void validate() const;
    /// @brief Access the chain dimension.
    /// @return Number of scalar joint coordinates.
    Eigen::Index dof() const noexcept {
        return static_cast<Eigen::Index>(joints.size());
    }
};

/// @brief Check the model and the size and finiteness of its configuration.
/// @param chain Serial kinematic model.
/// @param configuration Joint positions in chain order with units specified by the joint type.
/// @throws std::invalid_argument If the model or the configuration is invalid.
void validate_configuration(const SerialChain& chain, const Vector& configuration);
/// @brief Compute the rigid pose of the tool frame.
/// @param chain Model with fixed poses and joint axes.
/// @param configuration Joint positions in chain order, in radians or metres as specified by each
/// joint.
/// @return Tool pose expressed in the chain base frame.
Eigen::Isometry3d forward_kinematics(const SerialChain& chain, const Vector& configuration);

/// @brief Compute the geometric Jacobian at the tool origin.
/// @param chain Model with fixed poses and joint axes.
/// @param configuration Joint positions in chain order.
/// @return 6-by-dof matrix mapping joint rates to linear velocity in its first three rows and
/// angular velocity in its last three rows, both expressed in the base frame.
Matrix geometric_jacobian_base(const SerialChain& chain, const Vector& configuration);

/// @brief Residual scaling and convergence settings for local pose fitting.
struct InverseKinematicsOptions {
    /// @brief Settings for the local nonlinear least-squares solve.
    NonlinearLeastSquaresOptions optimizer{};
    /// @brief Positive multiplier of the translation residual before squaring.
    double position_weight{1.0};
    /// @brief Positive multiplier of the rotation-vector residual before squaring.
    double orientation_weight{1.0};
    /// @brief Threshold applied separately to the unweighted position (m) and orientation (rad)
    /// error norms.
    double pose_tolerance{1e-6};
};
/// @brief Configuration candidate and final pose errors.
struct InverseKinematicsResult {
    /// @brief Computed joint coordinates in chain order.
    Vector configuration;
    /// @brief Solve status, including tolerance_not_met if the optimizer succeeds but either pose
    /// error exceeds the target.
    NumericalStatus status{NumericalStatus::numerical_failure};
    /// @brief Number of optimizer iterations.
    Eigen::Index iterations{0};
    /// @brief Euclidean translation error in metres.
    double position_error{0.0};
    /// @brief Principal relative rotation angle in radians.
    double orientation_error{0.0};
    /// @brief Check acceptance of the candidate configuration.
    /// @return True if the optimizer and pose checks both succeeded.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
};
/// @brief Fit a target tool pose by unconstrained local nonlinear least squares.
///
/// Rotation uses the principal logarithm of R_target * R_current^T in the base frame. Its branch at
/// an error of pi and local minima can affect convergence. The optimization has no joint limits.
/// An empty chain has one fixed tool pose; its empty configuration is checked
/// directly against both pose tolerances, with zero iterations.
/// @param chain Serial kinematic model.
/// @param target Desired pose of the tool frame expressed in the base frame.
/// @param initial_configuration Seed with one position per joint.
/// @param options Optimization, residual scaling and pose tolerance settings.
/// @return Candidate configuration and unweighted pose errors.
InverseKinematicsResult inverse_kinematics(const SerialChain& chain,
                                           const Eigen::Isometry3d& target,
                                           const Vector& initial_configuration,
                                           const InverseKinematicsOptions& options = {});

}

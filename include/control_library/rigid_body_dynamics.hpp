/// @file
/// @brief Rigid serial-chain dynamics for revolute and prismatic joints.
/// @ingroup cl_robotics

#pragma once

#include <control_library/robotics.hpp>

namespace control_library {

/// @brief Inertial properties expressed in the associated child link frame.
struct RigidLinkInertia {
    /// @brief Positive mass in kg.
    double mass{};
    /// @brief Center of mass position in the child frame in metres.
    Eigen::Vector3d center_of_mass{Eigen::Vector3d::Zero()};
    /// @brief Inertia tensor about the center of mass in kg·m², aligned with the child frame axes.
    Eigen::Matrix3d inertia_com{Eigen::Matrix3d::Identity()};
};

/// @brief Fixed-base open chain with one inertial link per joint.
///
/// The joint coordinates inherit the units and order of SerialChain. Generalized forces are torque
/// in N·m for revolute coordinates and force in N for prismatic coordinates.
struct RigidBodyChain {
    /// @brief Kinematic chain from base to tool. The massless tool transform does not add another
    /// inertial link.
    SerialChain chain;
    /// @brief Link inertias indexed in joint order.
    std::vector<RigidLinkInertia> links;
    /// @brief Optional nonnegative coefficients b in the generalized force term b*qdot.
    Vector viscous_friction;
    /// @brief Gravitational acceleration expressed in the base frame in m/s².
    Eigen::Vector3d gravity_base{0.0, 0.0, -9.80665};
    /// @brief Check the model, physical inertia conditions and optional friction dimensions.
    /// @throws std::invalid_argument If the chain is empty, the data are invalid or the inertia
    /// tensors violate positive definiteness or the principal moment triangle inequality.
    void validate() const;
};

/// @brief Assemble the symmetric joint-space inertia matrix M(q).
/// @param model Valid fixed-base rigid chain.
/// @param configuration Joint positions in chain order.
/// @return Dense matrix mapping generalized acceleration to inertial force. Assembly uses quadratic
/// work in the joint count.
Matrix rigid_body_mass_matrix(const RigidBodyChain& model, const Vector& configuration);
/// @brief Compute the generalized force required to hold the chain still against gravity.
/// @param model Rigid chain including base-frame gravity.
/// @param configuration Joint positions in chain order.
/// @return Gravity compensation term g(q) under the inverse dynamics convention.
Vector rigid_body_gravity_torques(const RigidBodyChain& model, const Vector& configuration);
/// @brief Compute the Coriolis and centrifugal contribution using Newton-Euler recursion.
/// @param model Rigid chain and link inertias.
/// @param configuration Joint positions in chain order.
/// @param velocity Joint velocities in chain order.
/// @return Bias from motion with zero gravity and acceleration, excluding friction.
Vector rigid_body_velocity_bias(const RigidBodyChain& model, const Vector& configuration,
                                const Vector& velocity);
/// @brief Evaluate required generalized force by Newton-Euler recursion.
/// @param model Rigid chain including gravity and optional viscous friction.
/// @param configuration Joint positions in chain order.
/// @param velocity Joint velocities in chain order.
/// @param acceleration Joint accelerations in chain order.
/// @return Sum of inertia, Coriolis and centrifugal effects, gravity compensation and viscous
/// friction.
Vector rigid_body_inverse_dynamics(const RigidBodyChain& model, const Vector& configuration,
                                   const Vector& velocity, const Vector& acceleration);
/// @brief Solve the joint-space inertia equation for joint accelerations.
/// @param model Rigid chain including gravity and optional viscous friction.
/// @param configuration Joint positions in chain order.
/// @param velocity Joint velocities in chain order.
/// @param generalized_force Applied torques or forces in joint order.
/// @return Acceleration after subtracting the motion, gravity and friction bias from the applied
/// force.
/// @throws std::runtime_error If the mass solve fails.
Vector rigid_body_forward_dynamics(const RigidBodyChain& model, const Vector& configuration,
                                   const Vector& velocity, const Vector& generalized_force);

}

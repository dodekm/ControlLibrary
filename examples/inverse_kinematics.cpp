#include <control_library/robotics.hpp>

#include <cmath>
#include <iostream>

using namespace control_library;
int main() {
    SerialChain arm;
    SerialJoint shoulder;
    shoulder.type = JointType::revolute;
    SerialJoint elbow;
    elbow.type = JointType::revolute;
    elbow.parent_to_joint.translation() = Eigen::Vector3d(1, 0, 0);
    arm.joints = {shoulder, elbow};
    arm.tool_transform.translation() = Eigen::Vector3d(1, 0, 0);
    Vector desired(2);
    desired << 0.5, -0.4;
    const Eigen::Isometry3d target = forward_kinematics(arm, desired);
    Vector initial(2);
    initial << 0.1, 0.1;
    InverseKinematicsOptions options;
    options.pose_tolerance = 1e-7;
    const auto result = inverse_kinematics(arm, target, initial, options);
    std::cout << "status=" << (result.complete() ? "success" : "incomplete")
              << " q=" << result.configuration.transpose()
              << " position_error=" << result.position_error
              << " orientation_error=" << result.orientation_error << '\n';
    return result.complete() ? 0 : 1;
}

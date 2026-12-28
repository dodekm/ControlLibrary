#pragma once

#include <control_library/robotics.hpp>

namespace control_library::detail {

inline Eigen::Isometry3d joint_motion(const SerialJoint& joint, double displacement) {
    Eigen::Isometry3d motion = Eigen::Isometry3d::Identity();
    if (joint.type == JointType::revolute) {
        motion.linear() = Eigen::AngleAxisd(displacement, joint.axis).toRotationMatrix();
    } else {
        motion.translation() = displacement * joint.axis;
    }
    return motion;
}

} // namespace control_library::detail

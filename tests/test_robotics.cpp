#include <control_library/robotics.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace control_library;
namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
SerialJoint joint(JointType type, const Eigen::Vector3d& axis,
                  const Eigen::Vector3d& offset = Eigen::Vector3d::Zero()) {
    SerialJoint j;
    j.type = type;
    j.axis = axis;
    j.parent_to_joint.translation() = offset;
    return j;
}
void forward_and_jacobian() {
    SerialChain chain;
    chain.joints = {joint(JointType::revolute, Eigen::Vector3d::UnitZ()),
                    joint(JointType::revolute, Eigen::Vector3d::UnitZ(), Eigen::Vector3d(1, 0, 0))};
    chain.tool_transform.translation() = Eigen::Vector3d(1, 0, 0);
    Vector q(2);
    q << 0, 0;
    auto p = forward_kinematics(chain, q);
    check((p.translation() - Eigen::Vector3d(2, 0, 0)).norm() < 1e-12, "known home pose");
    const Matrix j = geometric_jacobian_base(chain, q);
    check((j.block<3, 2>(0, 0) - (Eigen::Matrix<double, 3, 2>() << 0, 0, 2, 1, 0, 0).finished())
                  .norm() < 1e-12,
          "base-frame geometric Jacobian");
    const double eps = 1e-7;
    for (Eigen::Index i = 0; i < 2; ++i) {
        Vector qp = q, qm = q;
        qp[i] += eps;
        qm[i] -= eps;
        const auto pp = forward_kinematics(chain, qp), pm = forward_kinematics(chain, qm);
        check(((pp.translation() - pm.translation()) / (2 * eps) - j.block<3, 1>(0, i)).norm() <
                  1e-7,
              "Jacobian directional derivative");
    }
    for (Eigen::Index i = 0; i < 2; ++i) {
        Vector qp = q, qm = q;
        qp[i] += eps;
        qm[i] -= eps;
        const auto pp = forward_kinematics(chain, qp), pm = forward_kinematics(chain, qm);
        const Eigen::AngleAxisd da(pp.linear() * pm.linear().transpose());
        check(((da.angle() * da.axis() / (2 * eps)) - j.block<3, 1>(3, i)).norm() < 1e-7,
              "angular Jacobian direction in base frame");
    }
}
void prismatic_and_inverse_kinematics() {
    SerialChain chain;
    chain.joints = {joint(JointType::prismatic, Eigen::Vector3d::UnitX()),
                    joint(JointType::prismatic, Eigen::Vector3d::UnitY()),
                    joint(JointType::prismatic, Eigen::Vector3d::UnitZ())};
    Vector q0 = Vector::Zero(3);
    Eigen::Isometry3d target = Eigen::Isometry3d::Identity();
    target.translation() = Eigen::Vector3d(.4, -.2, .7);
    const Matrix jac = geometric_jacobian_base(chain, q0);
    check((jac.topRows(3) - Eigen::Matrix3d::Identity()).norm() < 1e-12 &&
              jac.bottomRows(3).norm() < 1e-12,
          "prismatic Jacobian axes");
    auto solved = inverse_kinematics(chain, target, q0);
    check(solved.complete(), "reachable IK status");
    check((solved.configuration - target.translation()).norm() < 1e-6,
          "reachable IK configuration");
    check(solved.position_error < 1e-6 && solved.orientation_error < 1e-6,
          "reachable IK pose error");
}
void noncommuting_pose() {
    SerialChain chain;
    chain.joints = {joint(JointType::revolute, Eigen::Vector3d::UnitX()),
                    joint(JointType::revolute, Eigen::Vector3d::UnitY(), Eigen::Vector3d(0, 0, 1)),
                    joint(JointType::revolute, Eigen::Vector3d::UnitZ(), Eigen::Vector3d(1, 0, 0))};
    chain.tool_transform.translation() = Eigen::Vector3d(0.5, 0, 0);
    Vector goal(3);
    goal << 0.65, -0.55, 0.35;
    Vector initial(3);
    initial << -0.2, 0.1, -0.15;
    const auto target = forward_kinematics(chain, goal);
    const auto result = inverse_kinematics(chain, target, initial);
    check(result.complete(), "Noncommuting-axis IK converged");
    check(result.position_error < 1e-7 && result.orientation_error < 1e-7,
          "Noncommuting-axis IK pose residual");
    check((result.configuration - goal).norm() < 1e-6, "Noncommuting-axis IK configuration");
}

void unreachable_and_validation() {
    SerialChain chain;
    chain.joints = {joint(JointType::revolute, Eigen::Vector3d::UnitZ())};
    chain.tool_transform.translation() = Eigen::Vector3d(1, 0, 0);
    Vector q0 = Vector::Zero(1);
    Eigen::Isometry3d target = Eigen::Isometry3d::Identity();
    target.translation() = Eigen::Vector3d(2, 0, 0);
    auto result = inverse_kinematics(chain, target, q0);
    check(!result.complete(), "unreachable one-joint target must not report success");
    bool threw = false;
    try {
        Vector wrong = Vector::Zero(2);
        (void)forward_kinematics(chain, wrong);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "configuration dimension validation");
    threw = false;
    try {
        SerialChain bad;
        SerialJoint j;
        j.axis = Eigen::Vector3d(0, 0, 2);
        bad.joints.push_back(j);
        bad.validate();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "unit axis validation");
}

void rejected_trial_diagnostics() {
    SerialChain chain;
    chain.joints = {joint(JointType::revolute, Eigen::Vector3d::UnitZ())};
    chain.tool_transform.translation() = Eigen::Vector3d::UnitX();
    const double half_pi = std::acos(-1.0) / 2.0;
    const Vector initial = Vector::Constant(1, half_pi);
    auto target = Eigen::Isometry3d::Identity();
    target.translation() = Eigen::Vector3d(10., 0., 0.);
    InverseKinematicsOptions options;
    options.orientation_weight = 0.01;
    options.optimizer.max_iterations = 1;
    const auto result = inverse_kinematics(chain, target, initial, options);
    check(result.status == NumericalStatus::max_iterations && result.iterations == 1 &&
              result.configuration(0) == half_pi,
          "Rejected IK trial must preserve the initial configuration");
    check(std::abs(result.position_error - std::sqrt(101.)) < 1e-13 &&
              std::abs(result.orientation_error - half_pi) < 1e-13,
          "IK result reports pose errors at the retained configuration");
}

void extreme_position_error_norms() {
    SerialChain chain;
    chain.joints = {joint(JointType::prismatic, Eigen::Vector3d::UnitX())};
    auto target = Eigen::Isometry3d::Identity();
    const Vector initial = Vector::Zero(1);
    InverseKinematicsOptions options;
    options.position_weight = 1e-200;
    options.pose_tolerance = 2e200;
    target.translation().y() = 1e200;
    const auto large = inverse_kinematics(chain, target, initial, options);
    check(large.complete() && large.configuration.isZero(0.) &&
              std::abs(large.position_error / 1e200 - 1.) < 1e-14,
          "A large representable IK error must not overflow during the norm");

    options.position_weight = 1.;
    options.pose_tolerance = 5e-201;
    target.translation().y() = 1e-200;
    const auto small = inverse_kinematics(chain, target, initial, options);
    check(small.status == NumericalStatus::tolerance_not_met && small.configuration.isZero(0.) &&
              std::abs(small.position_error / 1e-200 - 1.) < 1e-14,
          "A nonzero IK position error must survive underflow in squared magnitudes");
}
} // namespace
int main() {
    try {
        forward_and_jacobian();
        prismatic_and_inverse_kinematics();
        noncommuting_pose();
        unreachable_and_validation();
        rejected_trial_diagnostics();
        extreme_position_error_norms();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}

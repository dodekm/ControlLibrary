#include <control_library/actuators.hpp>
#include <control_library/differentiation.hpp>
#include <control_library/robotics.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>

using namespace control_library;
namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
void actuator_scalar_contract() {
    const DcMotor motor({0.5, 2.0, 0.125, 0.25, 2.0});
    static_assert(std::is_same_v<decltype(motor.joint_torque(1)), double>);
    static_assert(std::is_same_v<decltype(motor.current_derivative(0u, 1u, 1u)), double>);
    static_assert(std::is_same_v<decltype(motor.joint_torque(1.0f)), float>);
    static_assert(std::is_same_v<decltype(motor.current_derivative(0.0f,1.0f,1.0f)), float>);
    check(motor.joint_torque(1) == 0.25 && motor.current_derivative(0u, 1u, 1u) == -0.5,
          "Integer actuator samples must preserve fractional torque and signed derivative");

    const ActiveScalar current(1.0, Vector::Ones(1)), voltage(0.0, Vector::Zero(1)),
        speed(1.0, Vector::Zero(1));
    const auto torque = motor.joint_torque(current);
    const auto di = motor.current_derivative(voltage, current, speed);
    static_assert(std::is_same_v<decltype(di), const ActiveScalar>);
    check(torque.value() == 0.25 && torque.derivatives()(0) == 0.25 &&
              di.value() == -0.5 && di.derivatives()(0) == -0.25,
          "Automatic differentiation must retain both actuator derivatives");

    // All values are finite exact binary64 inputs. Their represented
    // products may cancel or exceed the physical double range before the
    // final division/multiplication, although the final answer is finite.
    const double u=0x1p-27;
    const DcMotor resistive({1.+u,1.,1.,1.,1.});
    check(resistive.current_derivative(1.,1.-u,0.)==u*u&&
          resistive.current_derivative(2.,1.-u,1.)==u*u,
          "Keep the exact small resistive residual after cancellation");
    const DcMotor emf({1.,1.,1.,1.+u,1.-u});
    check(emf.current_derivative(1.,0.,1.)==u*u,"Keep a small back-EMF triple-product residual");
    const DcMotor wide({1.,1.,0x1p700,0x1p700,0x1p700});
    check(wide.current_derivative(0.,0.,0x1p-1000)==-0x1p400&&wide.joint_torque(0x1p-1000)==0x1p400,
          "An excessive gear product can still give a finite current derivative and torque");
    check(wide.current_derivative(1.,0.,0.)==1.&&wide.joint_torque(0.)==0.,
          "Zero speed/current is exact even when the intermediate gear gain exceeds range");
    const DcMotor tiny({0x1p-900,0x1p-900,1.,1.,1.});
    check(tiny.current_derivative(0.,0x1p-900,0.)==-0x1p-900,
          "Inductance can restore an underflowing intermediate voltage drop");
    const DcMotor large({0x1p700,0x1p700,1.,1.,1.});
    check(large.current_derivative(0.,0x1p700,0.)==-0x1p700,
          "Inductance can restore an overflowing intermediate voltage drop");
    const DcMotor cancel({0x1p700,1.,1.,0x1p700,0x1p700});
    check(cancel.current_derivative(1.,0x1p700,-1.)==1.,
          "Cancelling two products above double range retains the independent voltage term");
    const DcMotor torque_tiny({1.,1.,0x1p-700,1.,0x1p-700});
    check(torque_tiny.joint_torque(0x1p1000)==0x1p-400,
          "Current can restore an underflowing intermediate torque gain");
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
void translation_invariant_geometric_jacobian() {
    SerialChain one;
    one.joints = {joint(JointType::revolute, Eigen::Vector3d::UnitZ(),
                        Eigen::Vector3d(0x1p60, 0, 0))};
    one.tool_transform.translation() = Eigen::Vector3d::UnitX();
    const Matrix unit_reference =
        (Matrix(6, 1) << 0.0, 1.0, 0.0, 0.0, 0.0, 1.0).finished();
    check(geometric_jacobian_base(one, Vector::Zero(1)) == unit_reference,
          "One-metre lever must survive a common base translation of 2^60 metres");

    // General mixed chain, including rotated fixed transforms, nonzero joint
    // displacements, child offsets and a tool offset. A forward-pose finite
    // difference in local coordinates independently checks the Jacobian.
    SerialChain local;
    local.joints = {joint(JointType::revolute, Eigen::Vector3d::UnitZ(), Eigen::Vector3d(.5, -.4, .2)),
                    joint(JointType::prismatic, Eigen::Vector3d::UnitX(), Eigen::Vector3d(-.2, .3, .4)),
                    joint(JointType::revolute, Eigen::Vector3d::UnitY(), Eigen::Vector3d(.1, .2, -.3))};
    local.joints[0].parent_to_joint.linear() =
        Eigen::AngleAxisd(.21, Eigen::Vector3d::UnitY()).toRotationMatrix();
    local.joints[0].joint_to_child.translation() = Eigen::Vector3d(.7, 0., .2);
    local.joints[0].joint_to_child.linear() =
        Eigen::AngleAxisd(.15, Eigen::Vector3d::UnitX()).toRotationMatrix();
    local.joints[1].parent_to_joint.linear() =
        Eigen::AngleAxisd(-.31, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    local.joints[2].joint_to_child.translation() = Eigen::Vector3d(.2, -.3, .4);
    local.tool_transform.translation() = Eigen::Vector3d(-.25, .6, .3);
    const Vector q = (Vector(3) << .35, .2, -.4).finished();
    auto shifted = local;
    shifted.joints.front().parent_to_joint.translation() +=
        Eigen::Vector3d(0x1p60, -0x1p60, 0x1p59);
    const Matrix original = geometric_jacobian_base(local, q);
    const Matrix translated = geometric_jacobian_base(shifted, q);
    check((translated - original).norm() < 2e-14,
          "Mixed-chain Jacobian is invariant to a common base translation");
    constexpr double eps = 1e-6;
    for (Eigen::Index j = 0; j < q.size(); ++j) {
        Vector qp = q, qm = q;
        qp(j) += eps;
        qm(j) -= eps;
        const auto pp = forward_kinematics(local, qp), pm = forward_kinematics(local, qm);
        const Eigen::Vector3d velocity = (pp.translation() - pm.translation()) / (2 * eps);
        const Eigen::AngleAxisd angle(pp.linear() * pm.linear().transpose());
        check((velocity - translated.block<3, 1>(0, j)).norm() < 1e-8 &&
                  (angle.angle() * angle.axis() / (2 * eps) -
                   translated.block<3, 1>(3, j)).norm() < 1e-8,
              "Translated manipulator rates still match independent local pose differences");
    }

    // The true lever is 1 + 2^60 - 2^60 + 2 = 3. Preserve the separate
    // contributions and their small residual when the large parts cancel.
    SerialChain cancellation;
    cancellation.joints = {joint(JointType::revolute, Eigen::Vector3d::UnitZ()),
                           joint(JointType::prismatic, Eigen::Vector3d::UnitX(), Eigen::Vector3d(0x1p60, 0, 0)),
                           joint(JointType::prismatic, Eigen::Vector3d::UnitX(), Eigen::Vector3d(-0x1p60, 0, 0))};
    cancellation.joints.front().joint_to_child.translation() = Eigen::Vector3d::UnitX();
    cancellation.tool_transform.translation() = 2.0 * Eigen::Vector3d::UnitX();
    Matrix cancellation_reference(6, 3);
    cancellation_reference << 0., 1., 1.,
                              3., 0., 0.,
                              0., 0., 0.,
                              0., 0., 0.,
                              0., 0., 0.,
                              1., 0., 0.;
    check(geometric_jacobian_base(cancellation, Vector::Zero(3)) == cancellation_reference,
          "Compensated link displacements preserve small lever after two large offsets cancel");
    const auto empty = geometric_jacobian_base(SerialChain{}, Vector(0));
    check(empty.rows() == 6 && empty.cols() == 0, "Empty serial chain has a 6-by-0 Jacobian");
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

void empty_chain_inverse_kinematics() {
    // The documented empty chain represents a fixed tool pose. Its zero
    // dimensional Jacobian and only possible configuration are valid.
    for (int mode = 0; mode < 7; ++mode) {
        SerialChain chain;
        Eigen::Isometry3d target = Eigen::Isometry3d::Identity();
        InverseKinematicsOptions options;
        if (mode == 0) {
            chain.tool_transform.translation() << .25, -.5, .75;
            chain.tool_transform.linear() << 0, -1, 0, 1, 0, 0, 0, 0, 1;
            target = chain.tool_transform;
        }
        if (mode == 1 || mode == 2) {
            target.translation().x() = mode == 1 ? .125 : std::nextafter(.125, 1.);
            options.pose_tolerance = .125;
        }
        if (mode == 3 || mode == 4) {
            target.linear() = Eigen::AngleAxisd(.5, Eigen::Vector3d::UnitY()).toRotationMatrix();
            options.pose_tolerance = mode == 3 ? .6 : .4;
        }
        if (mode == 5) {
            chain.tool_transform.translation().x() = -std::numeric_limits<double>::max();
            target.translation().x() = std::numeric_limits<double>::max();
        }
        if (mode == 6) {
            target.translation() << 3., 4., 0.;
            options.pose_tolerance = 5.;
        }
        const auto jac = geometric_jacobian_base(chain, Vector{});
        const auto pose = forward_kinematics(chain, Vector{});
        const auto result = inverse_kinematics(chain, target, Vector{}, options);
        check(jac.rows() == 6 && jac.cols() == 0 && pose.matrix() == chain.tool_transform.matrix() &&
                  result.configuration.size() == 0 && result.iterations == 0,
              "Fixed empty chain has one configuration and no optimization work");
        if (mode == 0) {
            check(result.complete() && result.position_error == 0. && result.orientation_error == 0.,
                  "Exact fixed pose must succeed");
        } else if (mode == 1 || mode == 2) {
            check(result.status == (mode == 1 ? NumericalStatus::success : NumericalStatus::tolerance_not_met) &&
                      result.position_error == target.translation().x() && result.orientation_error == 0.,
                  "Fixed translation tolerance equality and nextafter must be distinguished");
        } else if (mode == 3 || mode == 4) {
            check(result.status == (mode == 3 ? NumericalStatus::success : NumericalStatus::tolerance_not_met) &&
                      result.position_error == 0. && std::abs(result.orientation_error - .5) < 1e-14,
                  "Fixed orientation must obey the same independent pose tolerance");
        } else if (mode == 5) {
            check(result.status == NumericalStatus::numerical_failure &&
                      std::isinf(result.position_error) && result.orientation_error == 0.,
                  "A genuinely unrepresentable fixed-pose separation cannot succeed");
        } else {
            check(result.complete() && result.position_error == 5. && result.orientation_error == 0.,
                  "Fixed pose certificate uses Euclidean, not componentwise translation error");
        }
    }

    for (int mode = 0; mode < 12; ++mode) {
        SerialChain chain;
        Eigen::Isometry3d target = Eigen::Isometry3d::Identity();
        Vector initial;
        InverseKinematicsOptions options;
        if (mode == 0) initial = Vector::Ones(1);
        if (mode == 1) target.linear().setZero();
        if (mode == 2) chain.tool_transform.translation().x() = std::numeric_limits<double>::infinity();
        if (mode == 3) options.position_weight = 0.;
        if (mode == 4) options.orientation_weight = std::numeric_limits<double>::quiet_NaN();
        if (mode == 5) options.pose_tolerance = 0.;
        if (mode == 6) options.optimizer.max_iterations = 0;
        if (mode == 7) options.optimizer.gradient_tolerance = 0.;
        if (mode == 8) options.optimizer.step_tolerance = -1.;
        if (mode == 9) options.optimizer.initial_damping = 0.;
        if (mode == 10) options.optimizer.difference_step = std::numeric_limits<double>::infinity();
        if (mode == 11) options.optimizer.gradient_tolerance = std::numeric_limits<double>::quiet_NaN();
        bool rejected = false;
        try {
            (void)inverse_kinematics(chain, target, initial, options);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "Zero DOF must not bypass model, target or optimizer settings validation");
    }
}

} // namespace
int main() {
    try {
        actuator_scalar_contract();
        forward_and_jacobian();
        translation_invariant_geometric_jacobian();
        prismatic_and_inverse_kinematics();
        noncommuting_pose();
        unreachable_and_validation();
        rejected_trial_diagnostics();
        extreme_position_error_norms();
        empty_chain_inverse_kinematics();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}

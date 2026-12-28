#include <control_library/rigid_body_dynamics.hpp>

#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>

using namespace control_library;

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) < tolerance, message);
}

RigidBodyChain planar_arm() {
    RigidBodyChain model;
    model.chain.joints.resize(2);
    model.chain.joints[1].parent_to_joint.translation().x() = 0.8;
    model.links = {{2.0, Eigen::Vector3d(0.4, 0, 0), 0.17 * Eigen::Matrix3d::Identity()},
                   {1.5, Eigen::Vector3d(0.3, 0, 0), 0.09 * Eigen::Matrix3d::Identity()}};
    model.gravity_base = Eigen::Vector3d(0, -9.81, 0);
    return model;
}

void test_planar_reference() {
    auto model = planar_arm();
    const Eigen::Vector2d q(0.3, -0.4), v(0.2, -0.1), a(0.4, 0.5);
    // Independent Lagrangian evaluation with link masses, COM positions, and inertias above.
    Eigen::Matrix2d expected_mass;
    expected_mass << 2.3381639156820775, 0.5565819578410386, 0.5565819578410386, 0.225;
    const Eigen::Vector2d expected_gravity(23.136147804264233, 4.392445887619844);
    const Eigen::Vector2d expected_bias(-0.004205718096933426, -0.0056076241292445685);
    const Eigen::Vector2d expected_torque(24.34549863136065, 4.721971046627014);
    const Matrix mass = rigid_body_mass_matrix(model, q);
    check(mass.isApprox(expected_mass, 1e-13) && Eigen::LLT<Matrix>(mass).info() == Eigen::Success,
          "Planar arm mass matrix");
    check(rigid_body_gravity_torques(model, q).isApprox(expected_gravity, 1e-13),
          "Planar arm gravity torques");
    check(rigid_body_velocity_bias(model, q, v).isApprox(expected_bias, 1e-13),
          "Planar arm velocity bias");
    check(rigid_body_inverse_dynamics(model, q, v, a).isApprox(expected_torque, 1e-13),
          "Planar arm inverse dynamics");

    model.viscous_friction = Eigen::Vector2d(0.2, 0.3);
    const Vector torque = expected_torque + model.viscous_friction.cwiseProduct(v);
    check(rigid_body_inverse_dynamics(model, q, v, a).isApprox(torque, 1e-13),
          "Viscous friction adds the specified generalized torque");
    check(rigid_body_forward_dynamics(model, q, v, torque).isApprox(a, 1e-12),
          "Forward dynamics accounts for viscous friction once");
}

void test_single_joints() {
    auto model = planar_arm();
    model.chain.joints.resize(1);
    model.links.resize(1);
    const Vector q = Vector::Zero(1);
    near(rigid_body_mass_matrix(model, q)(0, 0), 0.49, 1e-13, "Revolute mass matrix");
    near(rigid_body_gravity_torques(model, q)(0), 0.8 * 9.81, 1e-13, "Revolute gravity");

    model.chain.joints[0].type = JointType::prismatic;
    model.chain.joints[0].axis = Eigen::Vector3d::UnitY();
    near(rigid_body_mass_matrix(model, q)(0, 0), 2, 1e-13, "Prismatic mass matrix");
    near(rigid_body_gravity_torques(model, q)(0), 19.62, 1e-13, "Prismatic gravity");
}

void test_mixed_joints() {
    auto model = planar_arm();
    model.chain.joints[1].type = JointType::prismatic;
    model.chain.joints[1].axis = Eigen::Vector3d::UnitY();
    model.chain.joints[1].joint_to_child.translation().x() = 0.2;
    model.chain.joints[1].joint_to_child.linear() =
        Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitX()).toRotationMatrix();
    const Eigen::Vector2d q(0.1, 0.3), v(0.2, -0.1), a(-0.3, 0.5);
    const Matrix mass = rigid_body_mass_matrix(model, q);
    const Vector torque = rigid_body_inverse_dynamics(model, q, v, a);
    const Vector bias = rigid_body_velocity_bias(model, q, v);
    const Vector gravity = rigid_body_gravity_torques(model, q);
    check(torque.isApprox(mass * a + bias + gravity, 1e-13), "Mixed joint force decomposition");
    check(rigid_body_forward_dynamics(model, q, v, torque).isApprox(a, 1e-12),
          "Mixed joint forward/inverse round trip");

    const Eigen::Vector2d q_plus = q + 1e-5 * v;
    const Eigen::Vector2d q_minus = q - 1e-5 * v;
    const Matrix mass_rate =
        (rigid_body_mass_matrix(model, q_plus) - rigid_body_mass_matrix(model, q_minus)) / 2e-5;
    near(v.dot(bias), 0.5 * v.dot(mass_rate * v), 1e-10, "Velocity bias power identity");
}

void test_spatial_mass_columns() {
    // All four joint combinations, non-collinear axes, two staggered centres
    // and both fixed transforms. At rest each column is M*e_i from Newton-Euler.
    auto model = planar_arm();
    model.gravity_base.setZero();
    model.chain.joints[0].axis = Eigen::Vector3d(1, -2, 1).normalized();
    model.chain.joints[1].axis = Eigen::Vector3d(2, 1, 0).normalized();
    model.chain.joints[0].joint_to_child.translation() << 0.1, 0.2, -0.3;
    model.chain.joints[0].joint_to_child.linear() =
        Eigen::AngleAxisd(0.5, Eigen::Vector3d::UnitX()).toRotationMatrix();
    model.chain.joints[1].parent_to_joint.linear() =
        Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()).toRotationMatrix();
    model.links[1].center_of_mass << 0.2, -0.15, 0.3;
    model.links[1].inertia_com = Eigen::Vector3d(0.2, 0.25, 0.31).asDiagonal();
    const Vector q = Eigen::Vector2d(0.35, -0.2);
    const Vector zero = Vector::Zero(2);
    const Vector v = Eigen::Vector2d(-0.6, 0.45);
    const Vector a = Eigen::Vector2d(0.8, -0.15);
    for (const auto first : {JointType::revolute, JointType::prismatic}) {
        for (const auto second : {JointType::revolute, JointType::prismatic}) {
            model.chain.joints[0].type = first;
            model.chain.joints[1].type = second;
            auto& base = model.chain.joints[0].parent_to_joint;
            base.translation().setZero();
            const Matrix mass = rigid_body_mass_matrix(model, q);
            check(mass.isApprox(mass.transpose(), 0) &&
                      Eigen::LLT<Matrix>(mass).info() == Eigen::Success,
                  "Spatial mass matrix is symmetric positive definite");
            for (Eigen::Index i = 0; i < q.size(); ++i) {
                const Vector unit = Vector::Unit(2, i);
                check(mass.col(i).isApprox(rigid_body_inverse_dynamics(model, q, zero, unit), 1e-12),
                      "Mass column matches unit-acceleration inverse dynamics");
            }
            const Vector tau = rigid_body_inverse_dynamics(model, q, v, a);
            // A fixed-base offset does not change velocities, accelerations or torques.
            base.translation() << 0x1p55, -0x1p54, 0x1p56;
            check(rigid_body_mass_matrix(model, q).isApprox(mass, 1e-13),
                  "Mass is independent of the base translation");
            check(rigid_body_inverse_dynamics(model, q, v, a).isApprox(tau, 1e-13),
                  "Torque is independent of the base translation");
            check(rigid_body_forward_dynamics(model, q, v, tau).isApprox(a, 1e-12),
                  "Translated spatial chain forward/inverse round trip");
        }
    }
}

void test_long_prismatic_forward_reference() {
    constexpr Eigen::Index n = 64;
    RigidBodyChain model;
    model.chain.joints.resize(n);
    model.links.resize(n);
    model.gravity_base = Eigen::Vector3d(-3.2, 0., 0.);
    model.viscous_friction.resize(n);
    const Vector q = Vector::LinSpaced(n, -0.2, 0.6);
    const Vector v = Vector::LinSpaced(n, 0.3, -0.1);
    const Vector inertial_force = Vector::LinSpaced(n, -0.5, 0.6);
    const Vector masses = Vector::LinSpaced(n, 0.7, 1.5);
    Vector expected(n);
    double previous_link_acceleration = 0.;
    for (Eigen::Index i = 0; i < n; ++i) {
        model.chain.joints[i].type = JointType::prismatic;
        model.chain.joints[i].axis = Eigen::Vector3d::UnitX();
        model.chain.joints[i].parent_to_joint.translation().y() = 0.05 * i;
        model.links[i].center_of_mass = Eigen::Vector3d(0.1, 0.2, -0.15);
        // The difference between consecutive cumulative forces is the net
        // force on one link. Joint acceleration is the relative acceleration.
        const double next_force = i + 1 == n ? 0. : inertial_force(i + 1);
        const double link_acceleration = (inertial_force(i) - next_force) / masses(i);
        expected(i) = link_acceleration - previous_link_acceleration;
        previous_link_acceleration = link_acceleration;
    }

    model.chain.joints.front().parent_to_joint.translation() << 0x1p55, -0x1p54, 0x1p56;
    for (double scale : {1e-60, 1., 1e60}) {
        Vector force(n);
        double downstream_mass = 0.;
        for (Eigen::Index i = n; i-- > 0;) {
            model.links[i].mass = scale * masses(i);
            model.links[i].inertia_com = (0.25 * scale) * Eigen::Matrix3d::Identity();
            model.viscous_friction(i) = 0.15 * scale;
            downstream_mass += masses(i);
            force(i) = scale * (inertial_force(i) + 3.2 * downstream_mass + 0.15 * v(i));
        }
        const Vector actual = rigid_body_forward_dynamics(model, q, v, force);
        check((actual - expected).stableNorm() < 5e-12,
              "Long prismatic forward dynamics matches link-force differences at three scales");
    }

    // At this centre offset a joint-origin rotational inertia overflows.
    // The joint-space mass of a prismatic-only chain remains finite.
    Vector force(n);
    double downstream_mass = 0.;
    for (Eigen::Index i = n; i-- > 0;) {
        model.links[i].mass = masses(i);
        model.links[i].inertia_com = 0.25 * Eigen::Matrix3d::Identity();
        model.links[i].center_of_mass.y() = 1e155;
        model.viscous_friction(i) = 0.15;
        downstream_mass += masses(i);
        force(i) = inertial_force(i) + 3.2 * downstream_mass + 0.15 * v(i);
    }
    const Vector recovered = rigid_body_forward_dynamics(model, q, v, force);
    check((recovered - expected).stableNorm() < 5e-12,
          "Dense fallback recovers a finite prismatic solve after spatial inertia overflow");
}

void test_inertia_validation() {
    auto model = planar_arm();
    auto& inertia = model.links[0].inertia_com;
    inertia = Eigen::Vector3d(1, 1, 2).asDiagonal();
    model.validate();
    inertia(2, 2) = 3;
    bool rejected = false;
    try {
        model.validate();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Nonphysical inertia is rejected");
}

} // namespace

int main() {
    test_planar_reference();
    test_single_joints();
    test_mixed_joints();
    test_spatial_mass_columns();
    test_long_prismatic_forward_reference();
    test_inertia_validation();
}

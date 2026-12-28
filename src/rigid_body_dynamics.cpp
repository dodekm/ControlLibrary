#include <control_library/rigid_body_dynamics.hpp>

#include "robotics_detail.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void validate_configuration(const RigidBodyChain& model, const Vector& configuration) {
    model.validate();
    require(configuration.size() == model.chain.dof() && configuration.allFinite(),
            "Invalid rigid-body configuration");
}

void validate_joint_vector(const Vector& value, Eigen::Index dof, const char* message) {
    require(value.size() == dof && value.allFinite(), message);
}

// Relative offsets in base axes. Subtracting accumulated world positions can
// discard a short link when the whole chain is far from the base-frame origin.
struct JointPlacement {
    Eigen::Vector3d axis;
    Eigen::Vector3d parent_to_motion;
    Eigen::Vector3d motion_to_child;
    Eigen::Matrix3d child_rotation;
};

JointPlacement place_joint(const SerialJoint& joint, double q, const Eigen::Matrix3d& parent) {
    const Eigen::Matrix3d pre = parent * joint.parent_to_joint.linear();
    const Eigen::Isometry3d motion = detail::joint_motion(joint, q);
    const Eigen::Matrix3d moved = pre * motion.linear();
    return {pre * joint.axis,
            parent * joint.parent_to_joint.translation() + pre * motion.translation(),
            moved * joint.joint_to_child.translation(), moved * joint.joint_to_child.linear()};
}

struct MassLink {
    Eigen::Vector3d axis;
    Eigen::Vector3d from_previous;
    Eigen::Vector3d to_center;
    Eigen::Matrix3d inertia;
    Eigen::Vector3d lever;
};

Matrix mass_matrix(const RigidBodyChain& model, const Vector& q) {
    const Eigen::Index n = q.size();
    std::vector<MassLink> links;
    links.reserve(model.links.size());
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d previous_child = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto& link = model.links[i];
        const auto pose = place_joint(model.chain.joints[i], q(i), rotation);
        rotation = pose.child_rotation;
        const Eigen::Vector3d center = pose.motion_to_child + rotation * link.center_of_mass;
        const Eigen::Matrix3d inertia = rotation * link.inertia_com * rotation.transpose();
        links.push_back({pose.axis, previous_child + pose.parent_to_motion, center,
                         0.5 * inertia + 0.5 * inertia.transpose(), center});
        previous_child = pose.motion_to_child;
    }

    // Column i is the inverse dynamics response to unit acceleration of
    // joint i at rest. Descendants alone determine rows j >= i. Reuse each
    // COM lever from the next column, then project the accumulated wrench.
    Matrix mass(n, n);
    for (Eigen::Index i = n; i-- > 0;) {
        const bool rotating = model.chain.joints[i].type == JointType::revolute;
        const auto& axis = links[i].axis;
        Eigen::Vector3d force = Eigen::Vector3d::Zero();
        Eigen::Vector3d moment = Eigen::Vector3d::Zero();
        for (Eigen::Index j = n; j-- > i;) {
            auto& link = links[j];
            if (j > i)
                link.lever += links[i + 1].from_previous;
            const Eigen::Vector3d linear = rotating ? axis.cross(link.lever) : axis;
            const Eigen::Vector3d load = model.links[j].mass * linear;
            force += load;
            moment += link.to_center.cross(load);
            if (rotating)
                moment.noalias() += link.inertia * axis;
            const auto& wrench = model.chain.joints[j].type == JointType::revolute ? moment : force;
            mass(i, j) = mass(j, i) = link.axis.dot(wrench);
            if (j > i)
                moment += link.from_previous.cross(force);
        }
    }
    if (!mass.allFinite()) {
        throw std::runtime_error("Nonfinite rigid-body mass matrix");
    }
    return mass;
}

struct LinkWrench {
    Eigen::Vector3d axis;
    Eigen::Vector3d parent_to_motion;
    Eigen::Vector3d motion_to_child;
    Eigen::Vector3d force;
    Eigen::Vector3d moment;
};

Vector newton_euler(const RigidBodyChain& model, const Vector& q, const Vector& v, const Vector& a,
                    const Eigen::Vector3d& gravity) {
    std::vector<LinkWrench> wrenches;
    wrenches.reserve(model.links.size());
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d omega = Eigen::Vector3d::Zero();
    Eigen::Vector3d alpha = Eigen::Vector3d::Zero();
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 0; i < q.size(); ++i) {
        const auto& joint = model.chain.joints[i];
        const auto& link = model.links[i];
        const auto pose = place_joint(joint, q(i), rotation);
        rotation = pose.child_rotation;
        const auto& axis = pose.axis;
        if (i > 0)
            acceleration += alpha.cross(pose.parent_to_motion) +
                            omega.cross(omega.cross(pose.parent_to_motion));
        if (joint.type == JointType::revolute) {
            alpha += axis * a(i) + omega.cross(axis * v(i));
            omega += axis * v(i);
        } else {
            acceleration += axis * a(i) + 2.0 * omega.cross(axis * v(i));
        }

        const Eigen::Vector3d center_offset = rotation * link.center_of_mass;
        acceleration += alpha.cross(pose.motion_to_child) +
                        omega.cross(omega.cross(pose.motion_to_child));
        const Eigen::Vector3d center_acceleration =
            acceleration + alpha.cross(center_offset) + omega.cross(omega.cross(center_offset));
        const Eigen::Matrix3d inertia = rotation * link.inertia_com * rotation.transpose();
        const Eigen::Vector3d force = link.mass * (center_acceleration - gravity);
        const Eigen::Vector3d moment =
            inertia * alpha + omega.cross(inertia * omega) + center_offset.cross(force);
        wrenches.push_back({axis, pose.parent_to_motion, pose.motion_to_child, force, moment});
    }

    Vector generalized_force(q.size());
    for (Eigen::Index i = q.size(); i-- > 0;) {
        const auto& [axis, parent_offset, child_offset, force, moment] = wrenches[i];
        const Eigen::Vector3d at_joint = moment + child_offset.cross(force);
        generalized_force(i) = model.chain.joints[i].type == JointType::revolute
                                   ? axis.dot(at_joint)
                                   : axis.dot(force);
        if (i > 0) {
            auto& previous = wrenches[i - 1];
            previous.moment += at_joint + parent_offset.cross(force);
            previous.force += force;
        }
    }
    if (!generalized_force.allFinite()) {
        throw std::runtime_error("Nonfinite generalized rigid-body force");
    }
    return generalized_force;
}

void add_friction(const RigidBodyChain& model, const Vector& velocity, Vector& force) {
    if (model.viscous_friction.size() != 0) {
        force += model.viscous_friction.cwiseProduct(velocity);
        if (!force.allFinite()) {
            throw std::runtime_error("Nonfinite rigid-body force with friction");
        }
    }
}

using SpatialVector = Eigen::Matrix<double, 6, 1>;
using SpatialMatrix = Eigen::Matrix<double, 6, 6>;

Eigen::Matrix3d cross_matrix(const Eigen::Vector3d& r) {
    Eigen::Matrix3d skew;
    skew << 0., -r.z(), r.y(), r.z(), 0., -r.x(), -r.y(), r.x(), 0.;
    return skew;
}

struct ArticulatedLink {
    Eigen::Vector3d offset;
    SpatialVector motion;
    SpatialMatrix inertia;
    SpatialVector bias;
    SpatialVector projected_inertia;
    double local_pivot;
    double pivot;
    double drive;
};

void accumulate_at_parent(ArticulatedLink& parent, const Eigen::Vector3d& offset,
                          const SpatialMatrix& inertia, const SpatialVector& bias) {
    // Apply Xᵀ I X and Xᵀ p in 3×3 blocks, where X shifts the
    // acceleration origin by offset and has identity diagonal blocks.
    const Eigen::Matrix3d cross = cross_matrix(offset);
    const Eigen::Matrix3d coupling = inertia.topRightCorner<3, 3>();
    const Eigen::Matrix3d mass = inertia.bottomRightCorner<3, 3>();
    const Eigen::Matrix3d correction = coupling * cross;
    const Eigen::Matrix3d translated_moment = inertia.topLeftCorner<3, 3>() - correction -
                                             correction.transpose() +
                                             cross.transpose() * mass * cross;
    const Eigen::Matrix3d translated_coupling = coupling + cross * mass;
    parent.inertia.topLeftCorner<3, 3>() +=
        0.5 * translated_moment + 0.5 * translated_moment.transpose();
    parent.inertia.topRightCorner<3, 3>() += translated_coupling;
    parent.inertia.bottomLeftCorner<3, 3>() += translated_coupling.transpose();
    parent.inertia.bottomRightCorner<3, 3>() += mass;
    parent.bias.head<3>() += bias.head<3>() + offset.cross(bias.tail<3>());
    parent.bias.tail<3>() += bias.tail<3>();
}

// Articulated-body elimination for M(q)*a = rhs. The spatial quantities use
// base axes, ordered angular then linear, about each joint's motion origin.
// The velocity, gravity, and friction terms have already been subtracted.
std::optional<Vector> articulated_mass_solve(const RigidBodyChain& model, const Vector& q,
                                              const Vector& rhs) {
    const Eigen::Index n = q.size();
    if (!rhs.allFinite()) {
        return std::nullopt;
    }
    std::vector<ArticulatedLink> links(static_cast<std::size_t>(n));
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d previous_child = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto& joint = model.chain.joints[i];
        const auto& body = model.links[i];
        auto& link = links[i];
        const auto pose = place_joint(joint, q(i), rotation);
        rotation = pose.child_rotation;
        link.offset.setZero();
        if (i > 0) {
            link.offset = previous_child + pose.parent_to_motion;
        }
        previous_child = pose.motion_to_child;
        link.motion.setZero();
        if (joint.type == JointType::revolute) {
            link.motion.head<3>() = pose.axis;
        } else {
            link.motion.tail<3>() = pose.axis;
        }
        const Eigen::Vector3d center = pose.motion_to_child + rotation * body.center_of_mass;
        const Eigen::Matrix3d cross = cross_matrix(center);
        const Eigen::Matrix3d cross_mass = body.mass * cross;
        const Eigen::Matrix3d moment = rotation * body.inertia_com * rotation.transpose() +
                                      cross_mass * cross.transpose();
        link.inertia.topLeftCorner<3, 3>() = 0.5 * moment + 0.5 * moment.transpose();
        link.inertia.topRightCorner<3, 3>() = cross_mass;
        link.inertia.bottomLeftCorner<3, 3>() = cross_mass.transpose();
        link.inertia.bottomRightCorner<3, 3>() = body.mass * Eigen::Matrix3d::Identity();
        link.bias.setZero();
        link.local_pivot = link.motion.dot(link.inertia * link.motion);
        if (!link.offset.allFinite() || !link.inertia.allFinite() ||
            !(std::isfinite(link.local_pivot) && link.local_pivot > 0.)) {
            return std::nullopt;
        }
    }

    // Eliminate each joint acceleration and pass the reduced inertia and
    // wrench to its parent. The child's contribution is semidefinite, so a
    // pivot far below the link's own inertia indicates loss of precision.
    for (Eigen::Index i = n; i-- > 0;) {
        auto& link = links[i];
        link.projected_inertia.noalias() = link.inertia * link.motion;
        link.pivot = link.motion.dot(link.projected_inertia);
        link.drive = rhs(i) - link.motion.dot(link.bias);
        if (!(std::isfinite(link.pivot) && link.pivot > 0. &&
              link.pivot >= 0.5 * link.local_pivot && std::isfinite(link.drive))) {
            return std::nullopt;
        }
        if (i > 0) {
            const double root_pivot = std::sqrt(link.pivot);
            const SpatialVector normalized = link.projected_inertia / root_pivot;
            const SpatialMatrix reduced = link.inertia - normalized * normalized.transpose();
            auto& parent = links[i - 1];
            const SpatialVector bias = link.bias + normalized * (link.drive / root_pivot);
            accumulate_at_parent(parent, link.offset, reduced, bias);
            if (!parent.inertia.allFinite() || !parent.bias.allFinite()) {
                return std::nullopt;
            }
        }
    }

    SpatialVector spatial_acceleration = SpatialVector::Zero();
    Vector acceleration(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto& link = links[i];
        spatial_acceleration.tail<3>() += spatial_acceleration.head<3>().cross(link.offset);
        acceleration(i) =
            (link.drive - link.projected_inertia.dot(spatial_acceleration)) / link.pivot;
        spatial_acceleration += link.motion * acceleration(i);
        if (!std::isfinite(acceleration(i)) || !spatial_acceleration.allFinite()) {
            return std::nullopt;
        }
    }

    // Verify the acceleration in joint coordinates with the independent
    // Newton–Euler mass action, without forming the joint-space mass matrix.
    try {
        const Vector calculated =
            newton_euler(model, q, Vector::Zero(n), acceleration, Eigen::Vector3d::Zero());
        const double scale = std::max(calculated.cwiseAbs().maxCoeff(), rhs.cwiseAbs().maxCoeff());
        const double error = (calculated - rhs).cwiseAbs().maxCoeff();
        const double relative_tolerance =
            256. * std::numeric_limits<double>::epsilon() * static_cast<double>(n);
        if (std::isfinite(error) && error <= relative_tolerance * scale) {
            return acceleration;
        }
    } catch (const std::runtime_error&) {
        // A nonfinite recursive mass action leaves the dense recovery available.
    }
    return std::nullopt;
}

} // namespace

void RigidBodyChain::validate() const {
    chain.validate();
    const Eigen::Index n = chain.dof();
    require(n > 0 && links.size() == chain.joints.size(),
            "One inertial link is required per joint");
    require(gravity_base.allFinite(), "Gravity must be finite");
    require(viscous_friction.size() == 0 ||
                (viscous_friction.size() == n && viscous_friction.allFinite() &&
                 (viscous_friction.array() >= 0).all()),
            "Viscous friction must be nonnegative and match the joint count");
    for (const auto& link : links) {
        require(std::isfinite(link.mass) && link.mass > 0, "Link mass must be positive and finite");
        require(link.center_of_mass.allFinite(), "Center of mass must be finite");
        const double scale = link.inertia_com.cwiseAbs().maxCoeff();
        require(link.inertia_com.allFinite() && scale > 0,
                "Inertia tensor must be finite and nonzero");
        const Eigen::Matrix3d normalized = link.inertia_com / scale;
        require(normalized.isApprox(normalized.transpose(), 1e-12),
                "Inertia tensor must be symmetric");
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(normalized,
                                                                    Eigen::EigenvaluesOnly);
        const Eigen::Vector3d moments = solver.eigenvalues();
        require(solver.info() == Eigen::Success && moments(0) > 0,
                "Inertia tensor must be positive definite");
        require(moments(0) + moments(1) >= moments(2) - 16 * std::numeric_limits<double>::epsilon(),
                "Principal moments must satisfy the rigid-body triangle inequality");
    }
}

Matrix rigid_body_mass_matrix(const RigidBodyChain& model, const Vector& q) {
    validate_configuration(model, q);
    return mass_matrix(model, q);
}

Vector rigid_body_gravity_torques(const RigidBodyChain& model, const Vector& q) {
    validate_configuration(model, q);
    const Vector zero = Vector::Zero(q.size());
    return newton_euler(model, q, zero, zero, model.gravity_base);
}

Vector rigid_body_velocity_bias(const RigidBodyChain& model, const Vector& q, const Vector& v) {
    validate_configuration(model, q);
    validate_joint_vector(v, q.size(), "Invalid rigid-body velocity");
    return newton_euler(model, q, v, Vector::Zero(q.size()), Eigen::Vector3d::Zero());
}

Vector rigid_body_inverse_dynamics(const RigidBodyChain& model, const Vector& q, const Vector& v,
                                   const Vector& a) {
    validate_configuration(model, q);
    validate_joint_vector(v, q.size(), "Invalid rigid-body velocity");
    validate_joint_vector(a, q.size(), "Invalid rigid-body acceleration");
    Vector force = newton_euler(model, q, v, a, model.gravity_base);
    add_friction(model, v, force);
    return force;
}

Vector rigid_body_forward_dynamics(const RigidBodyChain& model, const Vector& q, const Vector& v,
                                   const Vector& tau) {
    validate_configuration(model, q);
    validate_joint_vector(v, q.size(), "Invalid rigid-body velocity");
    validate_joint_vector(tau, q.size(), "Invalid rigid-body generalized force");
    Vector bias = newton_euler(model, q, v, Vector::Zero(q.size()), model.gravity_base);
    add_friction(model, v, bias);
    const Vector rhs = tau - bias;

    constexpr Eigen::Index minimum_articulated_joints = 48;
    if (q.size() >= minimum_articulated_joints) {
        if (auto acceleration = articulated_mass_solve(model, q, rhs)) {
            return std::move(*acceleration);
        }
    }

    const Eigen::LDLT<Matrix> factor(mass_matrix(model, q));
    if (factor.info() != Eigen::Success || !factor.isPositive() ||
        factor.vectorD().minCoeff() <= 0) {
        throw std::runtime_error("Rigid-body mass matrix factorization failed");
    }
    Vector acceleration = factor.solve(rhs);
    if (!acceleration.allFinite()) {
        throw std::runtime_error("Rigid-body forward dynamics solve failed");
    }
    return acceleration;
}

} // namespace control_library

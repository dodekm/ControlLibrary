#pragma once

#include <control_library/types.hpp>

#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>

namespace control_library::detail {

// A row with zero derivative adds only a constant to the linearized cost.
// Keep it out of QR's right-hand side: a reflector can otherwise mix a
// large constant with an informative observation when rows are reordered.
// The full residual is still used for trial acceptance and diagnostics.
inline void informative_rhs(const Matrix& jacobian, const Vector& residual,
                            Eigen::Ref<Vector> rhs) {
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        if (!jacobian.row(i).isZero(0.)) {
            rhs(i) = -residual(i);
        }
    }
}

inline Vector wide_damped_step(const Matrix& jacobian, const Vector& residual, double damping,
                               double root_damping) {
    const Eigen::Index m = jacobian.rows();
    const Eigen::Index n = jacobian.cols();
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double scale = jacobian.cwiseAbs().maxCoeff();
    // Close to the rank cutoff the original pivoted QR determines which
    // directions are retained. Apply the reduction only with resolved damping.
    if (!std::isfinite(root_damping) ||
        !(root_damping > std::sqrt(epsilon * static_cast<double>(m)) * scale)) {
        return {};
    }

    // Jᵀ = Q₁R. In orthogonal coordinates Jp = Rᵀy, and the damping
    // assigns zero to the complementary coordinates at the minimum.
    const Eigen::HouseholderQR<Matrix> factor(jacobian.transpose());
    if (!factor.matrixQR().allFinite()) {
        return {};
    }
    Matrix augmented(2 * m, m);
    augmented.topRows(m) =
        factor.matrixQR().topLeftCorner(m, m).triangularView<Eigen::Upper>().transpose();
    augmented.bottomRows(m) = root_damping * Matrix::Identity(m, m);
    Vector rhs = Vector::Zero(2 * m);
    informative_rhs(jacobian, residual, rhs.head(m));
    const Eigen::ColPivHouseholderQR<Matrix> reduced(augmented);
    if (reduced.rank() != m) {
        return {};
    }
    Vector coordinates = Vector::Zero(n);
    coordinates.head(m) = reduced.solve(rhs);
    Vector step = factor.householderQ() * coordinates;

    // Check stationarity in the original coordinates without forming JᵀJ.
    const Vector projected = jacobian * step;
    const Vector regularization = damping * step;
    const Vector stationarity = jacobian.transpose() * (projected - rhs.head(m)) + regularization;
    const Vector error_scale =
        jacobian.cwiseAbs().transpose() * (projected.cwiseAbs() + rhs.head(m).cwiseAbs()) +
        regularization.cwiseAbs();
    const double tolerance = 64. * epsilon * static_cast<double>(n + m);
    if (!step.allFinite() || !stationarity.allFinite() || !error_scale.allFinite() ||
        (stationarity.cwiseAbs().array() > tolerance * error_scale.array()).any()) {
        return {};
    }
    return step;
}

struct DampedStepWorkspace {
    Matrix augmented;
    Vector rhs;
    Eigen::ColPivHouseholderQR<Matrix> factorization;

    Vector solve(const Matrix& jacobian, const Vector& residual, double root_damping) {
        const Eigen::Index m = residual.size();
        const Eigen::Index n = jacobian.cols();
        augmented.resize(m + n, n);
        augmented.topRows(m) = jacobian;
        augmented.bottomRows(n) = root_damping * Matrix::Identity(n, n);
        rhs.setZero(m + n);
        informative_rhs(jacobian, residual, rhs.head(m));
        factorization.compute(augmented);
        return factorization.solve(rhs);
    }
};

inline Vector damped_step(const Matrix& jacobian, const Vector& residual, double damping,
                          DampedStepWorkspace& workspace) {
    const Eigen::Index m = residual.size();
    const Eigen::Index n = jacobian.cols();
    const double root_damping = std::sqrt(damping);
    if (m <= n / 3) {
        Vector step = wide_damped_step(jacobian, residual, damping, root_damping);
        if (step.size()) {
            return step;
        }
    }
    return workspace.solve(jacobian, residual, root_damping);
}

inline Vector damped_step(const Matrix& jacobian, const Vector& residual, double damping) {
    DampedStepWorkspace workspace;
    return damped_step(jacobian, residual, damping, workspace);
}

// Near a tie, subtracting two rounded norms or losses can erase an entire
// improving step. Recompute the reduction before summing over observations.
inline bool close_totals(double before, double after, Eigen::Index rows) {
    return std::abs(before - after) <=
           (8. * std::numeric_limits<double>::epsilon() * rows) * std::max(before, after);
}

// Integrated Huber score between |after| and |before|. Infinite threshold
// gives the quadratic loss. For a sign-only comparison, scale the coordinates
// by the largest changing residual so even extreme units remain usable.
inline double loss_reduction(const Vector& before, const Vector& after, double threshold,
                             double scale = 1.) {
    double sum = 0., correction = 0.;
    for (Eigen::Index i = 0; i < before.size(); ++i) {
        const double a = std::abs(before(i));
        const double b = std::abs(after(i));
        if (a == b) {
            continue;
        }
        const double u = std::min(a, threshold);
        const double v = std::min(b, threshold);
        double change = ((u - v) / scale) * (0.5 * (u / scale) + 0.5 * (v / scale));
        if (a > threshold || b > threshold) {
            const double tail = std::max(a, threshold) - std::max(b, threshold);
            change += (threshold / scale) * (tail / scale);
        }
        const double next = sum + change;
        correction += std::abs(sum) >= std::abs(change) ? (sum - next) + change
                                                       : (change - next) + sum;
        sum = next;
    }
    return sum + correction;
}

inline bool norm_decreased(const Vector& before, const Vector& after, double norm,
                           double candidate_norm) {
    if (!std::isfinite(candidate_norm)) {
        return false;
    }
    if (!close_totals(norm, candidate_norm, before.size())) {
        return candidate_norm < norm;
    }
    double scale = 0.;
    for (Eigen::Index i = 0; i < before.size(); ++i) {
        if (std::abs(before(i)) != std::abs(after(i))) {
            scale = std::max({scale, std::abs(before(i)), std::abs(after(i))});
        }
    }
    return scale > 0. &&
           loss_reduction(before, after, std::numeric_limits<double>::infinity(), scale) > 0.;
}

} // namespace control_library::detail

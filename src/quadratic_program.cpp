#include <control_library/quadratic_program.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

double infinity_norm(const Vector& value) {
    return value.size() == 0 ? 0.0 : value.cwiseAbs().maxCoeff();
}

bool positive_finite(double value) {
    return value > 0.0 && std::isfinite(value);
}

Vector project(const Vector& value, const Vector& lower, const Vector& upper) {
    return value.cwiseMax(lower).cwiseMin(upper);
}

struct Iterate {
    Vector x;
    Vector z;
    Vector y;
};

struct ActiveBound {
    Eigen::Index row;
    double value;
};

std::vector<ActiveBound> active_bounds(const Vector& lower, const Vector& upper, const Vector& y) {
    std::vector<ActiveBound> active;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        if (lower(row) == upper(row) || y(row) < 0.0) {
            active.push_back({row, lower(row)});
        } else if (y(row) > 0.0) {
            active.push_back({row, upper(row)});
        }
    }
    return active;
}

Iterate polished_iterate(const Matrix& A, const Vector& lower, const Vector& upper,
                         const std::vector<ActiveBound>& active, Vector x, const Vector& y_active) {
    if (!x.allFinite() || !y_active.allFinite()) {
        return {};
    }
    Iterate candidate{std::move(x), Vector{}, Vector::Zero(A.rows())};
    candidate.z = project(A * candidate.x, lower, upper);
    for (Eigen::Index i = 0; i < y_active.size(); ++i) {
        const auto bound = active[static_cast<std::size_t>(i)];
        const double multiplier = y_active(i);
        if ((multiplier < 0.0 && bound.value != lower(bound.row)) ||
            (multiplier > 0.0 && bound.value != upper(bound.row))) {
            return {};
        }
        candidate.z(bound.row) = bound.value;
        candidate.y(bound.row) = multiplier;
    }
    return candidate;
}

Iterate polish_in_null_space(const Matrix& P, const Matrix& A, const Vector& q,
                             const Vector& lower, const Vector& upper,
                             const std::vector<ActiveBound>& active) {
    const Eigen::Index n = P.rows();
    const Eigen::Index count = static_cast<Eigen::Index>(active.size());
    const Eigen::Index free = n - count;
    Matrix transpose(n, count);
    Vector targets(count);
    for (Eigen::Index i = 0; i < count; ++i) {
        const auto bound = active[static_cast<std::size_t>(i)];
        transpose.col(i) = A.row(bound.row).transpose();
        targets(i) = bound.value;
    }
    if (!targets.allFinite()) {
        return {};
    }
    // A_active^T * permutation = Q1 * R. The constrained coordinates
    // solve R^T * u = permutation^T * targets, with the remaining free.
    const Eigen::ColPivHouseholderQR<Matrix> qr(transpose);
    const auto R = qr.matrixR().topLeftCorner(count, count);
    const auto diagonal = R.diagonal().cwiseAbs();
    if (qr.rank() != count ||
        !(diagonal.minCoeff() > std::sqrt(std::numeric_limits<double>::epsilon()) * diagonal.maxCoeff())) {
        return {};
    }
    Vector coordinates = Vector::Zero(n);
    auto constrained = coordinates.head(count);
    constrained = qr.colsPermutation().transpose() * targets;
    R.transpose().triangularView<Eigen::Lower>().solveInPlace(constrained);
    Vector x = qr.householderQ() * coordinates;
    if (free > 0) {
        Matrix selector = Matrix::Zero(n, free);
        selector.bottomRows(free).setIdentity();
        const Matrix null_basis = qr.householderQ() * selector;
        const Matrix reduced = null_basis.transpose() * (P * null_basis);
        const Matrix symmetric = 0.5 * reduced + 0.5 * reduced.transpose();
        if (!symmetric.allFinite()) {
            return {};
        }
        const Eigen::LLT<Matrix> factor(symmetric);
        if (factor.info() != Eigen::Success) {
            return {};
        }
        const Vector reduced_gradient = null_basis.transpose() * (P * x + q);
        const Vector correction = factor.solve(-reduced_gradient);
        x.noalias() += null_basis * correction;
    }
    coordinates = qr.householderQ().adjoint() * (-q - P * x);
    auto dual_coordinates = coordinates.head(count);
    R.triangularView<Eigen::Upper>().solveInPlace(dual_coordinates);
    const Vector y_active = qr.colsPermutation() * dual_coordinates;
    return polished_iterate(A, lower, upper, active, std::move(x), y_active);
}

Iterate polish_with_kkt(const Matrix& P, const Matrix& A, const Vector& q, const Vector& lower,
                        const Vector& upper, const std::vector<ActiveBound>& active,
                        bool force_full_pivot = false) {
    const Eigen::Index n = P.rows();
    const Eigen::Index count = static_cast<Eigen::Index>(active.size());
    Matrix kkt = Matrix::Zero(n + count, n + count);
    kkt.topLeftCorner(n, n) = P;
    Vector rhs(n + count);
    rhs.head(n) = -q;
    for (Eigen::Index i = 0; i < count; ++i) {
        const auto bound = active[static_cast<std::size_t>(i)];
        kkt.row(n + i).head(n) = A.row(bound.row);
        kkt.col(n + i).head(n) = A.row(bound.row).transpose();
        rhs(n + i) = bound.value;
    }

    const auto candidate_from = [&](const Vector& solution) {
        if (solution.size() != n + count || !solution.allFinite()) {
            return Iterate{};
        }
        return polished_iterate(A, lower, upper, active, solution.head(n), solution.tail(count));
    };

    if (!force_full_pivot) {
        const Vector partial_solution = kkt.partialPivLu().solve(rhs);
        if (partial_solution.allFinite()) {
            const Vector residual = kkt * partial_solution - rhs;
            const double scale =
                kkt.stableNorm() * partial_solution.stableNorm() + rhs.stableNorm();
            const double tolerance = 128.0 * std::numeric_limits<double>::epsilon() *
                                     static_cast<double>(n + count) * std::max(1.0, scale);
            if (residual.allFinite() && std::isfinite(tolerance) &&
                residual.stableNorm() <= tolerance) {
                const Iterate candidate = candidate_from(partial_solution);
                if (candidate.x.size() != 0) {
                    return candidate;
                }
            }
        }
    }

    return candidate_from(kkt.fullPivLu().solve(rhs));
}

} // namespace

PreparedQuadraticProgram::PreparedQuadraticProgram(Matrix P, Matrix A,
                                                   QuadraticProgramOptions options)
    : PreparedQuadraticProgram(std::move(P), std::move(A), options, {}) {}

PreparedQuadraticProgram::PreparedQuadraticProgram(Matrix P, Matrix A,
                                                   QuadraticProgramOptions options,
                                                   Vector unbounded_identity)
    : P_(std::move(P)), A_(std::move(A)), options_(options) {
    if (P_.rows() == 0 || P_.rows() != P_.cols() || A_.cols() != P_.cols() || !P_.allFinite() ||
        !A_.allFinite()) {
        throw std::invalid_argument("Invalid quadratic program matrices");
    }
    if (!positive_finite(options_.rho) || !positive_finite(options_.sigma) ||
        !std::isfinite(options_.absolute_tolerance) || options_.absolute_tolerance < 0.0 ||
        !std::isfinite(options_.relative_tolerance) || options_.relative_tolerance < 0.0 ||
        (options_.absolute_tolerance == 0.0 && options_.relative_tolerance == 0.0) ||
        options_.max_iterations == 0) {
        throw std::invalid_argument("Invalid quadratic program options");
    }

    if (P_.cwiseAbs().maxCoeff() > 0.0) {
        // Test curvature after a diagonal congruence: a large unrelated
        // variable must not hide negative curvature in a smaller block.
        // For a PSD matrix, a zero diagonal implies a zero row and column.
        Vector scale(P_.rows());
        for (Eigen::Index i = 0; i < P_.rows(); ++i) {
            const double diagonal = P_(i, i);
            if (diagonal < 0.0 ||
                (diagonal == 0.0 && (!P_.row(i).isZero(0.0) || !P_.col(i).isZero(0.0)))) {
                throw std::invalid_argument("Quadratic program Hessian must be positive semidefinite");
            }
            scale(i) = diagonal == 0.0 ? 1.0 : 1.0 / std::sqrt(diagonal);
        }
        const Matrix normalized = scale.asDiagonal() * P_ * scale.asDiagonal();
        const double roundoff =
            std::numeric_limits<double>::epsilon() * static_cast<double>(P_.rows()) * 8.0;
        if (!normalized.allFinite() || normalized.cwiseAbs().maxCoeff() > 1.0 + roundoff) {
            throw std::invalid_argument("Quadratic program Hessian must be positive semidefinite");
        }
        if ((normalized - normalized.transpose()).cwiseAbs().maxCoeff() > roundoff) {
            throw std::invalid_argument("Quadratic program Hessian must be symmetric");
        }
        Matrix symmetric = (normalized + normalized.transpose()) * 0.5;
        if (!(P_.array() == P_.transpose().array()).all()) {
            P_ = (0.5 * P_ + 0.5 * P_.transpose()).eval();
        }
        // Require a margin above zero before using Cholesky as a certificate.
        // The shifted matrix is used only for validation. If it does not
        // factor, apply the existing eigenvalue tolerance to the unshifted one.
        const double margin = roundoff * symmetric.cwiseAbs().rowwise().sum().maxCoeff();
        symmetric.diagonal().array() -= margin;
        if (Eigen::LLT<Matrix>(symmetric).info() != Eigen::Success) {
            symmetric.diagonal() = normalized.diagonal();
            const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(symmetric, Eigen::EigenvaluesOnly);
            if (spectrum.info() != Eigen::Success) {
                return;
            }
            if (spectrum.eigenvalues().minCoeff() < -roundoff) {
                throw std::invalid_argument(
                    "Quadratic program Hessian must be positive semidefinite");
            }
        }
    }

    scaled_P_ = P_;
    scaled_A_ = A_;
    column_scale_ = Vector::Ones(P_.cols());
    row_scale_ = Vector::Ones(A_.rows());

    // Equilibrate the [P A^T; A 0] blocks by diagonal congruence.
    Vector columns(P_.cols());
    Vector rows(A_.rows());
    for (int pass = 0; pass < 5; ++pass) {
        const auto inverse_sqrt = [](double norm) {
            return norm == 0.0 ? 1.0 : 1.0 / std::sqrt(std::clamp(norm, 1e-8, 1e8));
        };
        for (Eigen::Index i = 0; i < columns.size(); ++i) {
            double constraint_norm =
                A_.rows() == 0 ? 0.0 : scaled_A_.col(i).cwiseAbs().maxCoeff();
            if (unbounded_identity.size() != 0) {
                constraint_norm = std::max(constraint_norm, unbounded_identity(i));
            }
            columns(i) =
                inverse_sqrt(std::max(scaled_P_.col(i).cwiseAbs().maxCoeff(), constraint_norm));
        }
        for (Eigen::Index i = 0; i < rows.size(); ++i) {
            rows(i) = inverse_sqrt(scaled_A_.row(i).cwiseAbs().maxCoeff());
        }
        for (Eigen::Index i = 0; i < columns.size(); ++i) {
            scaled_P_.col(i).array() = (columns.array() * scaled_P_.col(i).array()) * columns(i);
            scaled_A_.col(i).array() = (rows.array() * scaled_A_.col(i).array()) * columns(i);
        }
        for (Eigen::Index i = 0; i < unbounded_identity.size(); ++i) {
            double& weight = unbounded_identity(i);
            weight = (inverse_sqrt(weight) * weight) * columns(i);
        }
        column_scale_.array() *= columns.array();
        row_scale_.array() *= rows.array();
    }

    Matrix system = scaled_P_;
    if (scaled_A_.rows() != 0) {
        // The Cholesky factorization reads only the lower triangle.
        system.selfadjointView<Eigen::Lower>().rankUpdate(scaled_A_.transpose(), options_.rho);
    }
    if (unbounded_identity.size() != 0) {
        unbounded_identity_penalty_ = options_.rho * unbounded_identity.array().square().matrix();
        system.diagonal() += unbounded_identity_penalty_;
    }
    system.diagonal().array() += options_.sigma;
    if (system.allFinite()) {
        factorization_.compute(system);
    }
}

QuadraticProgramResult PreparedQuadraticProgram::solve(const Vector& q, const Vector& lower,
                                                       const Vector& upper,
                                                       const Vector& primal_warm_start) const {
    const Eigen::Index n = P_.rows();
    const Eigen::Index m = A_.rows();
    if (q.size() != n || lower.size() != m || upper.size() != m || !q.allFinite() ||
        (primal_warm_start.size() != 0 && primal_warm_start.size() != n) ||
        !primal_warm_start.allFinite()) {
        throw std::invalid_argument("Invalid quadratic program vectors");
    }
    for (Eigen::Index i = 0; i < m; ++i) {
        if (!(lower(i) <= upper(i)) || lower(i) == infinity || upper(i) == -infinity) {
            throw std::invalid_argument("Invalid quadratic program bounds");
        }
    }

    const Vector initial =
        primal_warm_start.size() == 0 ? Vector::Zero(n).eval() : primal_warm_start;
    QuadraticProgramResult result{initial, Vector::Zero(m), NumericalStatus::numerical_failure,
                                  0,       infinity,        infinity};
    if (column_scale_.size() == 0 || factorization_.rows() == 0 ||
        factorization_.info() != Eigen::Success) {
        return result;
    }

    const Vector scaled_q = column_scale_.cwiseProduct(q);
    const Vector scaled_lower = row_scale_.cwiseProduct(lower);
    const Vector scaled_upper = row_scale_.cwiseProduct(upper);
    if (!scaled_q.allFinite()) {
        return result;
    }
    for (Eigen::Index i = 0; i < m; ++i) {
        // Outward infinities leave finite scaled projections admissible.
        // The final residual check still uses the original bounds.
        if (scaled_lower(i) == infinity || scaled_upper(i) == -infinity) {
            return result;
        }
    }

    // Measure both residuals in original coordinates. The componentwise
    // tolerances keep a large row or gradient component from masking a small one.
    Vector z(m), ax(m), px(n), aty(n), primal_error(m), dual_error(n);
    const auto assess = [&](const Iterate& point, std::size_t iterations,
                            QuadraticProgramResult& checked) {
        checked.status = NumericalStatus::numerical_failure;
        checked.iterations = iterations;
        checked.primal_residual = infinity;
        checked.dual_residual = infinity;
        if (point.x.size() == 0 || !point.x.allFinite() || !point.y.allFinite() ||
            !point.z.allFinite()) {
            checked.primal = initial;
            checked.multipliers.setZero();
            return;
        }
        checked.primal = column_scale_.cwiseProduct(point.x);
        checked.multipliers = row_scale_.cwiseProduct(point.y);
        z = point.z.cwiseQuotient(row_scale_).cwiseMax(lower).cwiseMin(upper);
        for (Eigen::Index i = 0; i < m; ++i) {
            if (checked.multipliers(i) < 0.0) {
                z(i) = lower(i);
            } else if (checked.multipliers(i) > 0.0) {
                z(i) = upper(i);
            }
        }
        ax.noalias() = A_ * checked.primal;
        px.noalias() = P_ * checked.primal;
        aty.noalias() = A_.transpose() * checked.multipliers;
        primal_error = (ax - z).cwiseAbs();
        dual_error = (px + q + aty).cwiseAbs();
        if (!primal_error.allFinite() || !dual_error.allFinite()) {
            return;
        }
        checked.primal_residual = infinity_norm(primal_error);
        checked.dual_residual = infinity_norm(dual_error);
        const auto primal_scale = ax.cwiseAbs().cwiseMax(z.cwiseAbs());
        const auto dual_scale = px.cwiseAbs().cwiseMax(q.cwiseAbs()).cwiseMax(aty.cwiseAbs());
        const auto within_tolerance = [&](const Vector& error, const auto& scale) {
            return (error.array() <=
                    options_.absolute_tolerance + options_.relative_tolerance * scale.array())
                .all();
        };
        checked.status =
            within_tolerance(primal_error, primal_scale) && within_tolerance(dual_error, dual_scale)
                ? NumericalStatus::success
                : NumericalStatus::max_iterations;
    };

    Iterate point{initial.cwiseQuotient(column_scale_), Vector{}, Vector::Zero(m)};
    point.z = project(scaled_A_ * point.x, scaled_lower, scaled_upper);
    assess(point, 0, result);
    for (Eigen::Index i = 0; i < m; ++i) {
        if ((lower(i) > 0.0 || upper(i) < 0.0) && A_.row(i).cwiseAbs().maxCoeff() == 0.0) {
            result.status = NumericalStatus::infeasible;
            return result;
        }
    }
    if (result.status != NumericalStatus::max_iterations) {
        return result;
    }

    // OSQP's relaxed splitting with the constraint block eliminated from
    // the linear system. The projection preserves the box normal cone.
    constexpr double relaxation = 1.6;
    Vector x_step(n), projection_argument(m);
    Iterate next{Vector(n), Vector(m), Vector(m)};
    QuadraticProgramResult checked{Vector(n), Vector(m), NumericalStatus::numerical_failure,
                                   0, infinity, infinity};
    QuadraticProgramResult polished{Vector(n), Vector(m), NumericalStatus::numerical_failure,
                                    0, infinity, infinity};
    for (std::size_t k = 0; k < options_.max_iterations; ++k) {
        projection_argument = options_.rho * point.z - point.y;
        x_step = options_.sigma * point.x - scaled_q;
        x_step.noalias() += scaled_A_.transpose() * projection_argument;
        if (unbounded_identity_penalty_.size() != 0) {
            // An unbounded row projects onto itself and has zero multiplier.
            // Its relaxed auxiliary value equals its scaled coefficient times x.
            x_step.array() += unbounded_identity_penalty_.array() * point.x.array();
        }
        factorization_.solveInPlace(x_step);
        projection_argument.noalias() = relaxation * (scaled_A_ * x_step);
        projection_argument += (1.0 - relaxation) * point.z;
        projection_argument += point.y / options_.rho;
        next.x = relaxation * x_step + (1.0 - relaxation) * point.x;
        next.z = projection_argument.cwiseMax(scaled_lower).cwiseMin(scaled_upper);
        next.y = options_.rho * (projection_argument - next.z);
        assess(next, k + 1, checked);
        if (checked.status == NumericalStatus::numerical_failure) {
            result.status = checked.status;
            result.iterations = checked.iterations;
            return result;
        }
        if (checked.status == NumericalStatus::success || k == 24 || k == 249) {
            const auto active = active_bounds(scaled_lower, scaled_upper, next.y);
            const auto acceptable = [&](const QuadraticProgramResult& polished) {
                return polished.status == NumericalStatus::success &&
                       (checked.status != NumericalStatus::success ||
                        (polished.primal_residual <= checked.primal_residual &&
                         polished.dual_residual <= checked.dual_residual));
            };
            const auto count = static_cast<Eigen::Index>(active.size());
            if (n >= 8 && count >= n - n / 2 && count <= n) {
                assess(
                    polish_in_null_space(scaled_P_, scaled_A_, scaled_q, scaled_lower, scaled_upper, active),
                    k + 1, polished);
                if (acceptable(polished)) {
                    return polished;
                }
            }
            assess(
                polish_with_kkt(scaled_P_, scaled_A_, scaled_q, scaled_lower, scaled_upper, active),
                k + 1, polished);
            if (polished.status != NumericalStatus::success) {
                // Ill-conditioned active systems can pass a linear residual
                // check while producing a candidate that fails original KKT
                // tolerances. Retain the full-pivot path as a convergence fallback.
                assess(
                    polish_with_kkt(scaled_P_, scaled_A_, scaled_q, scaled_lower, scaled_upper, active, true),
                    k + 1, polished);
            }
            if (acceptable(polished)) {
                return polished;
            }
        }
        if (checked.status == NumericalStatus::success) {
            return checked;
        }
        std::swap(result, checked);
        std::swap(point, next);
    }
    return result;
}

} // namespace control_library

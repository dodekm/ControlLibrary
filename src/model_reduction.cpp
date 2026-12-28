#include <control_library/model_reduction.hpp>

#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();

void require_finite(const Matrix& value) {
    if (!value.allFinite())
        throw std::runtime_error("model reduction produced a non-finite intermediate");
}

// Compress the rows of X to R without forming X^T X or factoring a possibly
// singular Gramian. The resulting root is R^T. Scaling before Householder QR
// avoids squaring the absolute scale of the physical units.
Matrix qr_root(Matrix& rows) {
    const Eigen::Index n = rows.cols();
    require_finite(rows);
    const double scale = rows.cwiseAbs().maxCoeff();
    if (scale == 0.0)
        return Matrix::Zero(n, n);
    rows /= scale;
    const Eigen::HouseholderQR<Eigen::Ref<Matrix>> qr(rows);
    Matrix root = qr.matrixQR().topRows(n).transpose().triangularView<Eigen::Lower>();
    root *= scale;
    require_finite(root);
    return root;
}

template <typename Initial>
Matrix initial_root(const Eigen::MatrixBase<Initial>& root) {
    if (root.cols() <= root.rows())
        return root;
    Matrix rows = root.transpose();
    return qr_root(rows);
}

Matrix square_root(Matrix root) {
    if (root.cols() == root.rows())
        return root;
    Matrix square = Matrix::Zero(root.rows(), root.rows());
    square.leftCols(root.cols()) = root;
    return square;
}

template <typename Transition>
void double_root(Matrix& root, const Eigen::MatrixBase<Transition>& transition, Matrix& rows,
                 bool& triangular) {
    const Eigen::Index n = root.rows(), width = root.cols();
    if (width == 0)
        return;
    if (width <= n / 2) {
        // F F^T + A^k F F^T (A^k)^T is represented by [F, A^k F].
        Matrix expanded(n, 2 * width);
        expanded.leftCols(width) = root;
        expanded.rightCols(width).noalias() = transition * root;
        require_finite(expanded);
        root.swap(expanded);
        triangular = false;
        return;
    }
    rows.resize(2 * width, n);
    rows.topRows(width) = root.transpose();
    if (triangular)
        rows.bottomRows(width).noalias() =
            root.transpose().triangularView<Eigen::Upper>() * transition.transpose();
    else
        rows.bottomRows(width).noalias() = rows.topRows(width) * transition.transpose();
    root = qr_root(rows);
    triangular = true;
}

// At entry to an iteration, power = A^k and both roots contain the first k
// samples. Doubling concatenates the next k contributions. Use the transition
// itself for the stop test: a zero input/output must not hide an unstable mode.
void double_until_decay(Matrix power, DiscreteGramianFactors* factors,
                        bool reachability_triangular = false, bool observability_triangular = false) {
    const Eigen::Index n = power.rows();
    const double cutoff = 32.0 * eps / static_cast<double>(n);
    const double safe = std::sqrt(std::numeric_limits<double>::max() / static_cast<double>(n));
    Matrix rows, next_power;
    for (int step = 0; step <= 48; ++step) {
        const double magnitude = power.cwiseAbs().maxCoeff();
        if (magnitude <= cutoff)
            return;
        if (step == 48 || magnitude >= safe)
            break;
        if (factors) {
            double_root(factors->reachability, power, rows, reachability_triangular);
            double_root(factors->observability, power.transpose(), rows, observability_triangular);
        }
        next_power.noalias() = power * power;
        require_finite(next_power);
        power.swap(next_power);
    }
    throw std::runtime_error("strict Schur stability not established by matrix-power decay");
}

using Spectrum = Eigen::JacobiSVD<Matrix, Eigen::NoQRPreconditioner>;

Spectrum decompose(const DiscreteGramianFactors& factors, unsigned int options) {
    Matrix cross = factors.observability.transpose() * factors.reachability;
    require_finite(cross);
    Spectrum svd(cross, options);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("Hankel singular value decomposition failed");
    return svd;
}
} // namespace

DiscreteGramianFactors discrete_gramian_factors(const DiscreteStateSpace& model) {
    validate(model);
    DiscreteGramianFactors factors{initial_root(model.B), initial_root(model.C.transpose())};
    double_until_decay(model.A, &factors, model.B.cols() > model.B.rows(),
                       model.C.rows() > model.C.cols());
    return {square_root(std::move(factors.reachability)),
            square_root(std::move(factors.observability))};
}

Vector discrete_hankel_singular_values(const DiscreteStateSpace& model) {
    return decompose(discrete_gramian_factors(model), 0).singularValues();
}

BalancedTruncationResult balanced_truncation(const DiscreteStateSpace& model, Eigen::Index order) {
    const Eigen::Index n = model.A.rows();
    if (order < 1 || order > n)
        throw std::invalid_argument("balanced truncation requires an order in [1, n]");
    const auto factors = discrete_gramian_factors(model);
    const auto svd = decompose(factors, Eigen::ComputeFullU | Eigen::ComputeFullV);
    BalancedTruncationResult result;
    result.hankel_singular_values = svd.singularValues();
    const Vector& hsv = result.hankel_singular_values;

    // Include roundoff in the product of the two roots, even if its exact
    // value is zero by cancellation. Multiply the larger norm by epsilon first.
    const double a = factors.observability.stableNorm();
    const double b = factors.reachability.stableNorm();
    const double tolerance = 16.0 * eps * static_cast<double>(n) * std::max(a, b) * std::min(a, b);
    if (!std::isfinite(tolerance))
        throw std::runtime_error("Hankel rank threshold overflow");
    result.numerical_rank = (hsv.array() > tolerance).count();
    if (order > result.numerical_rank)
        throw std::invalid_argument("requested order exceeds the resolved Hankel rank");
    if (order < n && hsv(order - 1) - hsv(order) <= tolerance)
        throw std::invalid_argument("requested order splits an unresolved Hankel cluster");

    const Vector inverse_roots = hsv.head(order).cwiseSqrt().cwiseInverse();
    result.lift = factors.reachability * svd.matrixV().leftCols(order) * inverse_roots.asDiagonal();
    result.project = inverse_roots.asDiagonal() * svd.matrixU().leftCols(order).transpose() *
                     factors.observability.transpose();
    require_finite(result.lift);
    require_finite(result.project);
    const Matrix defect = result.project * result.lift - Matrix::Identity(order, order);
    if (!defect.allFinite() || defect.norm() > 1e-8)
        throw std::runtime_error("balanced projections lost biorthogonality");

    result.model = {result.project * model.A * result.lift, result.project * model.B,
                    model.C * result.lift, model.D, model.sample_time};
    require_finite(result.model.A);
    require_finite(result.model.B);
    require_finite(result.model.C);
    double_until_decay(result.model.A, nullptr);
    result.error_bound = 2.0 * hsv.tail(n - order).sum();
    if (!std::isfinite(result.error_bound))
        throw std::runtime_error("balanced truncation error bound overflow");
    return result;
}

} // namespace control_library

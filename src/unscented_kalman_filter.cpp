#include <control_library/unscented_kalman_filter.hpp>

#include "positive_semidefinite.hpp"
#include <Eigen/Cholesky>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void symmetrize(Matrix& value) {
    for (Eigen::Index j = 0; j < value.cols(); ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            const double lower = value(j, i), upper = value(i, j);
            if (lower != upper) {
                const double mean = 0.5 * lower + 0.5 * upper;
                value(i, j) = value(j, i) = mean;
            }
        }
    }
}

void check_vector(const Vector& value, Eigen::Index size, const char* message) {
    if (value.size() != size || !value.allFinite()) {
        throw std::invalid_argument(message);
    }
}

void check_covariance(const Matrix& covariance, Eigen::Index size, const char* name) {
    if (covariance.rows() != size || covariance.cols() != size) {
        throw std::invalid_argument(std::string(name) + " dimension does not match the model");
    }
    detail::validate_positive_semidefinite(covariance, name);
}

struct CovarianceRoot {
    Matrix factor;
    bool triangular{false};
};

// Use a triangular root when available and a spectral root for rank-deficient P.
CovarianceRoot covariance_root(const Matrix& covariance) {
    if (covariance.isZero(0.0)) {
        return {covariance, true};
    }
    if (covariance.isDiagonal(0.0) && (covariance.diagonal().array() > 0.0).all()) {
        return {covariance.diagonal().cwiseSqrt().asDiagonal(), true};
    }
    const auto scaled = detail::scale_psd(covariance, "UKF state covariance");
    const Matrix& normalized = scaled.normalized;
    const Eigen::LLT<Matrix> cholesky(normalized);
    if (cholesky.info() == Eigen::Success) {
        return {scaled.diagonal.asDiagonal() * Matrix(cholesky.matrixL()), true};
    }
    const Eigen::SelfAdjointEigenSolver<Matrix> eigen(normalized);
    if (eigen.info() != Eigen::Success) {
        return {};
    }
    return {scaled.diagonal.asDiagonal() * eigen.eigenvectors() *
                eigen.eigenvalues().cwiseMax(0).cwiseSqrt().asDiagonal(),
            false};
}

EstimatorResult numerical_failure(const Vector& state, const Matrix& covariance,
                                  const char* message) {
    return {state, covariance, NumericalStatus::numerical_failure, message};
}

struct Transform {
    Vector center;
    Vector mean_offset;
    Matrix weighted_offsets;
};

// The equal-weight outer points are stored as weighted offsets from the
// transformed center. This avoids summing large signed multiples of the center.
bool transform(const std::function<Vector(const Vector&, const Vector&)>& map, const Vector& state,
               const Vector& input, const Matrix& offsets, Eigen::Index dimension, double spread,
               Transform& result) {
    const Eigen::Index n = offsets.cols();
    const double sqrt_weight = std::sqrt(0.5) / spread;
    // If even the largest offset of a coordinate cannot be represented on
    // both sides, an identity map can silently turn uncertainty into zero.
    // Zero-variance coordinates and individual zero columns remain valid.
    for (Eigen::Index i = 0; i < n; ++i) {
        const double radius = offsets.row(i).cwiseAbs().maxCoeff();
        if (radius > 0 && (state(i) + radius == state(i) || state(i) - radius == state(i))) {
            return false;
        }
    }
    result.center = map(state, input);
    check_vector(result.center, dimension, "UKF callback returned invalid dimension or values");
    result.weighted_offsets.resize(dimension, 2 * n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Vector positive = state + offsets.col(i);
        const Vector negative = state - offsets.col(i);
        if (!positive.allFinite() || !negative.allFinite()) {
            return false;
        }
        const Vector upper = map(positive, input);
        const Vector lower = map(negative, input);
        check_vector(upper, dimension, "UKF callback returned invalid dimension or values");
        check_vector(lower, dimension, "UKF callback returned invalid dimension or values");
        result.weighted_offsets.col(i) = sqrt_weight * (upper - result.center);
        result.weighted_offsets.col(n + i) = sqrt_weight * (lower - result.center);
    }
    result.mean_offset =
        sqrt_weight * (result.weighted_offsets.leftCols(n) + result.weighted_offsets.rightCols(n))
                          .rowwise()
                          .sum();
    return result.weighted_offsets.allFinite() && result.mean_offset.allFinite();
}

void complete_symmetry(Matrix& covariance) {
    for (Eigen::Index j = 1; j < covariance.cols(); ++j) {
        covariance.col(j).head(j) = covariance.row(j).head(j).transpose();
    }
}

Matrix transformed_covariance(const Matrix& weighted_offsets, const Vector& mean_offset,
                              double adjustment) {
    Matrix covariance = Matrix::Zero(weighted_offsets.rows(), weighted_offsets.rows());
    auto triangle = covariance.selfadjointView<Eigen::Lower>();
    triangle.rankUpdate(weighted_offsets);
    if (adjustment != 0) {
        const Vector scaled_offset = std::sqrt(std::abs(adjustment)) * mean_offset;
        triangle.rankUpdate(scaled_offset, std::copysign(1.0, adjustment));
    }
    complete_symmetry(covariance);
    return covariance;
}

bool moderate_covariance_update(const CovarianceRoot& root, const Matrix& whitened_cross) {
    if (!root.triangular || (root.factor.diagonal().array() <= 0.0).any()) {
        return false;
    }
    // After scaling each row to unit diagonal, the off-diagonal row sum
    // is below one half. This bounds the scaled factor's condition number
    // in the infinity norm by three.
    const Vector row_sums = root.factor.cwiseAbs().rowwise().sum();
    if ((root.factor.diagonal().array() <= (2.0 / 3.0) * row_sums.array()).any()) {
        return false;
    }
    const Matrix relative = root.factor.triangularView<Eigen::Lower>().solve(whitened_cross.transpose());
    if (!relative.allFinite()) {
        return false;
    }
    const double column_norm = relative.cwiseAbs().colwise().sum().maxCoeff();
    const double row_norm = relative.cwiseAbs().rowwise().sum().maxCoeff();
    // In exact arithmetic this bounds the squared spectral norm of the
    // downdate and retains at least half the factored prior in every direction.
    return column_norm * row_norm < 0.5;
}

} // namespace

UnscentedKalmanFilter::UnscentedKalmanFilter(NonlinearDiscreteSystem system,
                                             Matrix process_covariance,
                                             Matrix measurement_covariance, Vector initial_state,
                                             Matrix initial_covariance,
                                             UnscentedKalmanFilterOptions options)
    : system_(std::move(system)) {
    system_.validate();
    const double dimension = static_cast<double>(system_.state_dimension);
    const double spread_dimension = dimension + options.kappa;
    if (!(options.alpha > 0 && options.alpha <= 1) || !(spread_dimension > 0) ||
        !std::isfinite(spread_dimension) || !(options.beta >= 0) || !std::isfinite(options.beta)) {
        throw std::invalid_argument("Invalid scaled unscented transform parameters");
    }
    spread_ = options.alpha * std::sqrt(spread_dimension);
    covariance_adjustment_ = options.beta - options.alpha * options.alpha;
    if (!(spread_ > 0)) {
        throw std::invalid_argument("Unscented transform spread underflow");
    }
    const double sqrt_weight = std::sqrt(0.5) / spread_;
    if (!std::isfinite(sqrt_weight * sqrt_weight)) {
        throw std::invalid_argument("Nonfinite scaled unscented transform weight");
    }
    check_covariance(process_covariance, system_.state_dimension, "Process covariance");
    check_covariance(measurement_covariance, system_.output_dimension, "Measurement covariance");
    symmetrize(process_covariance);
    symmetrize(measurement_covariance);
    process_covariance_ = std::move(process_covariance);
    measurement_covariance_ = std::move(measurement_covariance);
    reset(std::move(initial_state), std::move(initial_covariance));
}

EstimatorResult UnscentedKalmanFilter::predict(const Vector& input) {
    check_vector(input, system_.input_dimension, "UKF input dimension or values invalid");
    const Matrix root = covariance_root(covariance_).factor;
    Transform prediction;
    if (root.size() == 0 || !root.allFinite() ||
        !transform(system_.g, state_, input, spread_ * root, state_.size(), spread_, prediction)) {
        return numerical_failure(state_, covariance_, "Invalid UKF prediction sigma points");
    }
    return commit_estimate(prediction.center + prediction.mean_offset,
                           transformed_covariance(prediction.weighted_offsets,
                                                  prediction.mean_offset, covariance_adjustment_) +
                               process_covariance_);
}

EstimatorResult UnscentedKalmanFilter::correct(const Vector& measurement, const Vector& input) {
    check_vector(input, system_.input_dimension, "UKF input dimension or values invalid");
    check_vector(measurement, system_.output_dimension,
                 "UKF measurement dimension or values invalid");
    if (measurement.size() == 0) {
        return {state_, covariance_, NumericalStatus::success, {}};
    }
    const CovarianceRoot root = covariance_root(covariance_);
    Transform output;
    if (root.factor.size() == 0 || !root.factor.allFinite() ||
        !transform(system_.h, state_, input, spread_ * root.factor, measurement.size(), spread_, output)) {
        return numerical_failure(state_, covariance_, "Invalid UKF measurement sigma points");
    }
    Matrix innovation_covariance = transformed_covariance(output.weighted_offsets, output.mean_offset,
                                                          covariance_adjustment_) +
                                   measurement_covariance_;
    symmetrize(innovation_covariance);
    if (!innovation_covariance.allFinite()) {
        return numerical_failure(state_, covariance_, "Nonfinite UKF innovation covariance");
    }
    const Eigen::LLT<Matrix> innovation_factor(innovation_covariance);
    if (innovation_factor.info() != Eigen::Success) {
        return numerical_failure(state_, covariance_,
                                 "UKF innovation covariance is not positive definite");
    }
    const Eigen::Index n = state_.size();
    const Matrix state_offsets = std::sqrt(0.5) * root.factor;
    const Matrix differences =
        (output.weighted_offsets.leftCols(n) - output.weighted_offsets.rightCols(n)).transpose();
    Matrix cross_covariance(n, measurement.size());
    if (root.triangular) {
        cross_covariance.noalias() = state_offsets.triangularView<Eigen::Lower>() * differences;
    } else {
        cross_covariance.noalias() = state_offsets * differences;
    }
    const Matrix whitened_cross = innovation_factor.matrixL().solve(cross_covariance.transpose());
    const Matrix gain = innovation_factor.matrixU().solve(whitened_cross).transpose();
    const Vector innovation = (measurement - output.center) - output.mean_offset;
    Vector estimate = state_ + gain * innovation;

    if (moderate_covariance_update(root, whitened_cross)) {
        Matrix posterior = covariance_;
        posterior.selfadjointView<Eigen::Lower>().rankUpdate(whitened_cross.transpose(), -1.0);
        complete_symmetry(posterior);
        auto result = commit_estimate(estimate, std::move(posterior));
        if (result.complete()) {
            return result;
        }
    }

    // Take the covariance of the corrected sigma-point deviations and measurement noise.
    // This is algebraically P - K S K^T and avoids subtracting two state covariances.
    Matrix residual_offsets = -gain * output.weighted_offsets;
    residual_offsets.leftCols(n) += state_offsets;
    residual_offsets.rightCols(n) -= state_offsets;
    const Vector residual_mean_offset = -gain * output.mean_offset;
    return commit_estimate(
        std::move(estimate),
        transformed_covariance(residual_offsets, residual_mean_offset, covariance_adjustment_) +
            gain * measurement_covariance_ * gain.transpose());
}

void UnscentedKalmanFilter::reset(Vector state, Matrix covariance) {
    check_vector(state, system_.state_dimension, "UKF state dimension or values invalid");
    check_covariance(covariance, state.size(), "UKF state covariance");
    symmetrize(covariance);
    state_ = std::move(state);
    covariance_ = std::move(covariance);
}

EstimatorResult UnscentedKalmanFilter::commit_estimate(Vector state, Matrix covariance) {
    if (!state.allFinite() || !covariance.allFinite()) {
        return numerical_failure(state_, covariance_, "Nonfinite UKF estimate");
    }
    symmetrize(covariance);
    try {
        detail::validate_positive_semidefinite(covariance, "UKF state covariance");
    } catch (const std::invalid_argument&) {
        return numerical_failure(state_, covariance_, "Invalid UKF estimate covariance");
    }
    state_ = std::move(state);
    covariance_ = std::move(covariance);
    return {state_, covariance_, NumericalStatus::success, {}};
}

} // namespace control_library

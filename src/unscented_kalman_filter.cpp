#include <control_library/unscented_kalman_filter.hpp>

#include "positive_semidefinite.hpp"
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <limits>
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
    // Used only when the central mean weight is exactly zero: outer offsets
    // are already centered, and the central covariance term is separate.
    Vector weighted_central_deviation;
    Matrix paired_differences;
};

using ExactSum = detail::QuadraticCostAccumulator;

bool zero_central_mean_weight(double alpha, double kappa, double dimension) {
    // Compare actual binary inputs, not the rounded n+kappa or spread^2.
    // Tiny nonzero kappa may disappear even from that first sum but still
    // produce a real signed covariance contribution.
    ExactSum sum;
    const auto a = ExactSum::split(alpha);
    sum.add(a, a, dimension, false);
    if (kappa != 0.0)
        sum.add(a, a, kappa, false);
    sum.add(ExactSum::split(dimension), ExactSum::split(1.0), -1.0, false);
    return sum.finish_scaled().fraction == 0.0;
}

double exact_outer_mean(const Eigen::Ref<const Vector>& values) {
    ExactSum sum;
    const auto one = ExactSum::split(1.0);
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        if (values(i) != 0.0)
            sum.add(ExactSum::split(values(i)), one, 1.0, false);
    }
    const auto mean = sum.finish_scaled();
    return std::scalbn(mean.fraction / static_cast<double>(values.size()), mean.exponent);
}

double scaled_centered_difference(double value, double reference, double shift, double weight) {
    if (weight == 0.0)
        return 0.0;
    const double difference = (value - reference) - shift;
    const double ordinary = weight * difference;
    const double magnitude = std::max({std::abs(value), std::abs(reference), std::abs(shift)});
    if (std::isfinite(ordinary) &&
        (shift == 0.0 || value == reference ||
         std::abs(difference) > 8.0 * std::numeric_limits<double>::epsilon() * magnitude))
        return ordinary;
    // Between opposite finite extremes the difference itself can overflow
    // even though multiplying it by the covariance-weight root is finite.
    // Also recover the small third term after cancellation.
    ExactSum sum;
    const auto root = ExactSum::split(weight);
    const auto add = [&](double term, double sign) {
        if (term != 0.0)
            sum.add(root, ExactSum::split(term), sign, false);
    };
    add(value, 1.0);
    add(reference, -1.0);
    add(shift, -1.0);
    return sum.finish();
}

// At c=n, all outer points have equal mean weight and the central mean
// weight is exactly zero. Do not anchor their differences to the potentially
// very different central image. This also keeps their *cross covariance*
// independent of the central image, since the central state deviation is 0.
bool transform_equal_outer(const std::function<Vector(const Vector&, const Vector&)>& map,
                           const Vector& state, const Vector& input, const Matrix& offsets,
                           Eigen::Index dimension, double central_root, bool need_cross,
                           Transform& result) {
    const Eigen::Index n = offsets.cols();
    const Eigen::Index count = 2 * n;
    const double sqrt_weight = std::sqrt(0.5 / static_cast<double>(n));
    const Vector central = map(state, input);
    check_vector(central, dimension, "UKF callback returned invalid dimension or values");
    // Preserve the established callback order. Store unshifted outer outputs
    // until their independent centroid and paired differences are known.
    result.weighted_offsets.resize(dimension, count);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Vector positive = state + offsets.col(i);
        const Vector negative = state - offsets.col(i);
        if (!positive.allFinite() || !negative.allFinite())
            return false;
        const Vector upper = map(positive, input);
        const Vector lower = map(negative, input);
        check_vector(upper, dimension, "UKF callback returned invalid dimension or values");
        check_vector(lower, dimension, "UKF callback returned invalid dimension or values");
        result.weighted_offsets.col(i) = upper;
        result.weighted_offsets.col(n + i) = lower;
    }

    result.center.resize(dimension);
    result.mean_offset.resize(dimension);
    if (central_root > 0.0)
        result.weighted_central_deviation.resize(dimension);
    bool paired_finite = true;
    if (need_cross) {
        // The paired offset has no third subtraction. Use the same ordinary
        // subtract-then-scale expression as the scalar helper in a matrix
        // kernel, and replay precisely the rare nonfinite entries before the
        // raw outer outputs are overwritten.
        result.paired_differences = sqrt_weight *
            (result.weighted_offsets.leftCols(n) - result.weighted_offsets.rightCols(n)).transpose();
        if (!result.paired_differences.allFinite()) {
            for (Eigen::Index j = 0; j < dimension; ++j) {
                for (Eigen::Index i = 0; i < n; ++i) {
                    if (!std::isfinite(result.paired_differences(i, j)))
                        result.paired_differences(i, j) = scaled_centered_difference(
                            result.weighted_offsets(j, i), result.weighted_offsets(j, n + i),
                            0.0, sqrt_weight);
                }
            }
            paired_finite = result.paired_differences.allFinite();
        }
    }
    for (Eigen::Index j = 0; j < dimension; ++j) {
        auto row = result.weighted_offsets.row(j);
        double anchor = row(0);
        const double peak = row.cwiseAbs().maxCoeff();
        double sum = 0.0;
        for (Eigen::Index i = 0; i < count; ++i)
            sum += row(i) - anchor;
        if (!std::isfinite(sum))
            return false;
        double delta = sum / static_cast<double>(count);
        const double mean = anchor + delta;
        // A near-zero mean of large signed outer values may be lost by a
        // rounded anchor offset. Recover directly from the actual outer images
        // and choose that mean as a better local reference in this case.
        if (!std::isfinite(mean) ||
            (peak != 0.0 && std::abs(mean) <=
                8.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(count) * peak)) {
            bool opposite_pairs = true;
            for (Eigen::Index i = 0; i < n; ++i) {
                if (row(i) != -row(n + i)) {
                    opposite_pairs = false;
                    break;
                }
            }
            if (opposite_pairs) {
                anchor = 0.0;
            } else {
                const Vector values = row.transpose();
                anchor = exact_outer_mean(values);
            }
            delta = 0.0;
        }
        result.center(j) = anchor;
        result.mean_offset(j) = delta;
        // The row peak was needed for the centroid guard. Reuse it to
        // bound the two subtractions and the original per-element cancellation
        // threshold. The conservative bound can only send additional cases
        // to the original checked helper, never skip one it would repair.
        const double magnitude = std::max({peak, std::abs(anchor), std::abs(delta)});
        if (magnitude <= 0.25 * std::numeric_limits<double>::max()) {
            if (delta == 0.0) {
                // No third-term cancellation and all differences are finite;
                // sqrt_weight <= 1, so ordinary scaling is safe.
                row.array() = sqrt_weight * ((row.array() - anchor) - delta);
            } else {
                const double threshold = 8.0 * std::numeric_limits<double>::epsilon() * magnitude;
                for (Eigen::Index i = 0; i < count; ++i) {
                    const double value = row(i);
                    const double difference = (value - anchor) - delta;
                    if (value == anchor || std::abs(difference) > threshold)
                        row(i) = sqrt_weight * difference;
                    else
                        row(i) = scaled_centered_difference(value, anchor, delta, sqrt_weight);
                }
            }
        } else {
            for (Eigen::Index i = 0; i < count; ++i)
                row(i) = scaled_centered_difference(row(i), anchor, delta, sqrt_weight);
        }
        if (central_root > 0.0)
            result.weighted_central_deviation(j) =
                scaled_centered_difference(central(j), anchor, delta, central_root);
    }
    return result.center.allFinite() && result.mean_offset.allFinite() &&
           result.weighted_offsets.allFinite() && result.weighted_central_deviation.allFinite() &&
           paired_finite;
}

// The equal-weight outer points are stored as weighted offsets from the
// transformed center. This avoids summing large signed multiples of the center.
bool transform(const std::function<Vector(const Vector&, const Vector&)>& map, const Vector& state,
               const Vector& input, const Matrix& offsets, Eigen::Index dimension, double spread,
               bool zero_center_mean, double central_root, bool need_cross, Transform& result) {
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
    if (zero_center_mean)
        return transform_equal_outer(map, state, input, offsets, dimension, central_root,
                                     need_cross, result);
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

Matrix equal_outer_covariance(const Matrix& centered_offsets, const Vector& weighted_central) {
    Matrix covariance = Matrix::Zero(centered_offsets.rows(), centered_offsets.rows());
    auto triangle = covariance.selfadjointView<Eigen::Lower>();
    triangle.rankUpdate(centered_offsets);
    if (weighted_central.size())
        triangle.rankUpdate(weighted_central);
    // A subnormal positive variance can disappear if the rank update rounds
    // individual squares before summation. Recover only the unusual diagonal
    // in the exact accumulator; the common matrix-kernel path is unchanged.
    for (Eigen::Index j = 0; j < covariance.rows(); ++j) {
        if (covariance(j, j) >= std::numeric_limits<double>::min() ||
            ((centered_offsets.row(j).array() == 0.0).all() &&
             (!weighted_central.size() || weighted_central(j) == 0.0)))
            continue;
        ExactSum sum;
        for (Eigen::Index i = 0; i < centered_offsets.cols(); ++i) {
            const double value = centered_offsets(j, i);
            if (value != 0.0) {
                const auto factor = ExactSum::split(value);
                sum.add(factor, factor, 1.0, false);
            }
        }
        if (weighted_central.size() && weighted_central(j) != 0.0) {
            const auto factor = ExactSum::split(weighted_central(j));
            sum.add(factor, factor, 1.0, false);
        }
        covariance(j, j) = sum.finish();
    }
    complete_symmetry(covariance);
    return covariance;
}

// Negative covariance adjustments are best evaluated in the orthogonal
// decomposition into centered outer offsets and their common mean direction.
// If m=2n, that direction has eigenvalue
// lambda = (beta*n + alpha^2*kappa)/(alpha^2*(n+kappa)).
// Cache signed sqrt(m*abs(lambda)). Compute the numerator with exact binary
// products: beta can be tiny enough to disappear in beta-alpha^2, or can
// nearly cancel alpha^2*kappa. Do not clip a genuinely negative coefficient.
double centered_mean_scale(double alpha, double beta, double kappa,
                           double dimension, double spread_dimension) {
    using ExactSum = detail::QuadraticCostAccumulator;
    ExactSum sum;
    if (beta != 0.0) {
        sum.add(ExactSum::split(beta), ExactSum::split(dimension), 1.0, false);
    }
    if (kappa != 0.0) {
        const auto factor = ExactSum::split(alpha);
        sum.add(factor, factor, kappa, false);
    }
    const auto numerator = sum.finish_scaled();
    if (numerator.fraction == 0.0) {
        return 0.0;
    }
    int alpha_exponent = 0, dimension_exponent = 0;
    const double a = std::frexp(alpha, &alpha_exponent);
    const double d = std::frexp(spread_dimension, &dimension_exponent);
    double fraction = (2.0 * dimension * std::abs(numerator.fraction)) / (a * a * d);
    int exponent = numerator.exponent - 2 * alpha_exponent - dimension_exponent;
    if (exponent % 2 != 0) {
        fraction *= 2.0;
        --exponent;
    }
    const double scale = std::scalbn(std::sqrt(fraction), exponent / 2);
    // Keep the previous signed formula if the derived nonzero scale itself
    // cannot be represented, rather than silently dropping a signed term.
    if (!(scale > 0.0) || !std::isfinite(scale)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::copysign(scale, numerator.fraction);
}

Matrix transformed_covariance(const Matrix& weighted_offsets, const Vector& mean_offset,
                              double adjustment, double centered_scale) {
    Matrix covariance = Matrix::Zero(weighted_offsets.rows(), weighted_offsets.rows());
    auto triangle = covariance.selfadjointView<Eigen::Lower>();
    if (adjustment < 0.0 && std::isfinite(centered_scale)) {
        // Center relative to the first column so identical transformed outer
        // points give exactly zero centered variance, even at very large scales.
        Matrix centered = weighted_offsets.colwise() - weighted_offsets.col(0);
        const Vector mean_delta = centered.rowwise().mean();
        centered.colwise() -= mean_delta;
        triangle.rankUpdate(centered);
        if (centered_scale != 0.0) {
            const Vector scaled_mean =
                std::abs(centered_scale) * (weighted_offsets.col(0) + mean_delta);
            triangle.rankUpdate(scaled_mean, std::copysign(1.0, centered_scale));
        }
    } else {
        // Unchanged common path for a nonnegative adjustment.
        triangle.rankUpdate(weighted_offsets);
        if (adjustment != 0.0) {
            const Vector scaled_offset = std::sqrt(std::abs(adjustment)) * mean_offset;
            triangle.rankUpdate(scaled_offset, std::copysign(1.0, adjustment));
        }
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
    zero_center_mean_ = zero_central_mean_weight(options.alpha, options.kappa, dimension);
    if (zero_center_mean_) {
        // At c=n, central covariance weight is 1-alpha^2+beta. Evaluate
        // 1-alpha^2 directly to preserve a tiny beta when alpha is one.
        central_covariance_root_ =
            std::sqrt(std::fma(-options.alpha, options.alpha, 1.0) + options.beta);
    } else if (covariance_adjustment_ < 0.0) {
        centered_mean_scale_ =
            centered_mean_scale(options.alpha, options.beta, options.kappa, dimension,
                                spread_dimension);
    }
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
        !transform(system_.g, state_, input, spread_ * root, state_.size(), spread_,
                   zero_center_mean_, central_covariance_root_, false, prediction)) {
        return numerical_failure(state_, covariance_, "Invalid UKF prediction sigma points");
    }
    Matrix predicted_covariance =
        zero_center_mean_
            ? equal_outer_covariance(prediction.weighted_offsets,
                                     prediction.weighted_central_deviation)
            : transformed_covariance(prediction.weighted_offsets, prediction.mean_offset,
                                     covariance_adjustment_, centered_mean_scale_);
    return commit_estimate(prediction.center + prediction.mean_offset,
                           predicted_covariance + process_covariance_);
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
        !transform(system_.h, state_, input, spread_ * root.factor, measurement.size(), spread_,
                   zero_center_mean_, central_covariance_root_, true, output)) {
        return numerical_failure(state_, covariance_, "Invalid UKF measurement sigma points");
    }
    Matrix innovation_covariance =
        zero_center_mean_
            ? equal_outer_covariance(output.weighted_offsets, output.weighted_central_deviation)
            : transformed_covariance(output.weighted_offsets, output.mean_offset,
                                     covariance_adjustment_, centered_mean_scale_);
    innovation_covariance += measurement_covariance_;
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
    Matrix differences;
    if (zero_center_mean_)
        differences = std::move(output.paired_differences);
    else
        differences =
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
    Matrix posterior;
    if (zero_center_mean_) {
        Vector central;
        if (output.weighted_central_deviation.size())
            central = -gain * output.weighted_central_deviation;
        posterior = equal_outer_covariance(residual_offsets, central);
    } else {
        const Vector residual_mean_offset = -gain * output.mean_offset;
        posterior = transformed_covariance(residual_offsets, residual_mean_offset,
                                          covariance_adjustment_, centered_mean_scale_);
    }
    return commit_estimate(std::move(estimate),
                           posterior + gain * measurement_covariance_ * gain.transpose());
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

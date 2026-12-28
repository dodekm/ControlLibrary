#include <control_library/differentiation.hpp>
#include <control_library/robust_least_squares.hpp>

#include "least_squares_detail.hpp"
#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {

bool positive_finite(double x) {
    return std::isfinite(x) && x > 0;
}

struct Whitening {
    Vector inverse_scale;
    Matrix lower;

    explicit Whitening(const RobustLeastSquaresOptions& options, Eigen::Index rows) {
        if (options.covariance.size()) {
            const auto& covariance = options.covariance;
            if (options.scale.size() || covariance.rows() != rows || covariance.cols() != rows ||
                !covariance.allFinite()) {
                throw std::invalid_argument(
                    "Invalid or conflicting covariance and residual scales");
            }
            const double scale = covariance.cwiseAbs().maxCoeff();
            if (!(scale > 0) ||
                ((covariance / scale) - (covariance.transpose() / scale)).cwiseAbs().maxCoeff() >
                    1e-12) {
                throw std::invalid_argument(
                    "Residual covariance must be symmetric and positive definite");
            }
            const Eigen::LLT<Matrix> factorization(covariance);
            if (factorization.info() != Eigen::Success) {
                throw std::invalid_argument("Residual covariance must be positive definite");
            }
            lower = factorization.matrixL();
        } else {
            if (options.scale.size() &&
                (options.scale.size() != rows || !options.scale.allFinite() ||
                 (options.scale.array() <= 0).any())) {
                throw std::invalid_argument(
                    "Residual scales must be finite, positive and correctly sized");
            }
            inverse_scale = options.scale.size() ? options.scale.cwiseInverse().eval()
                                                 : Vector::Ones(rows).eval();
            if (!inverse_scale.allFinite()) {
                throw std::invalid_argument("Residual scale is too small to whiten");
            }
        }
    }

    Vector apply(const Vector& value) const {
        if (lower.size()) {
            return lower.triangularView<Eigen::Lower>().solve(value);
        }
        return inverse_scale.cwiseProduct(value);
    }

    Matrix apply(const Matrix& value) const {
        if (lower.size()) {
            return lower.triangularView<Eigen::Lower>().solve(value);
        }
        return inverse_scale.asDiagonal() * value;
    }
};

double ordinary_objective(const Vector& residual, RobustLoss loss, double delta) {
    if (loss == RobustLoss::squared) {
        const double value = 0.5 * residual.squaredNorm();
        if (std::isfinite(value) || !residual.allFinite()) {
            return value;
        }
        const double norm = residual.stableNorm();
        return (0.5 * norm) * norm;
    }
    double result = 0;
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        const double magnitude = std::abs(residual(i));
        result +=
            magnitude <= delta ? 0.5 * magnitude * magnitude : delta * (magnitude - 0.5 * delta);
    }
    return result;
}

void add_loss(detail::QuadraticCostAccumulator& sum, double magnitude, RobustLoss loss,
              double delta, double sign) {
    if (magnitude == 0.0) {
        return;
    }
    const auto value = detail::QuadraticCostAccumulator::split(magnitude);
    if (loss == RobustLoss::squared || magnitude <= delta) {
        sum.add(value, value, sign, true);
    } else {
        const auto threshold = detail::QuadraticCostAccumulator::split(delta);
        sum.add(threshold, value, sign, false);
        sum.add(threshold, threshold, -sign, true);
    }
}

double objective(const Vector& residual, RobustLoss loss, double delta) {
    const double value = ordinary_objective(residual, loss, delta);
    if (!(value <= std::numeric_limits<double>::min()) || (residual.array() == 0.0).all()) {
        return value;
    }
    detail::QuadraticCostAccumulator sum;
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        add_loss(sum, std::abs(residual(i)), loss, delta, 1.0);
    }
    return sum.finish();
}

using ScaledReduction = detail::QuadraticCostAccumulator::Scaled;

ScaledReduction exact_loss_reduction(const Vector& before, const Vector& after, RobustLoss loss,
                                     double delta) {
    detail::QuadraticCostAccumulator sum;
    for (Eigen::Index i = 0; i < before.size(); ++i) {
        const double a = std::abs(before(i));
        const double b = std::abs(after(i));
        if (a != b) {
            add_loss(sum, a, loss, delta, 1.0);
            add_loss(sum, b, loss, delta, -1.0);
        }
    }
    return sum.finish_scaled();
}

double normalized_prediction_ratio(const Matrix& equilibrated, const Vector& weighted_residual,
                                   const Vector& scaled_step, ScaledReduction reduction) {
    // The change in the linearized residual can be formed without the raw gradient.
    const Vector displacement = equilibrated * scaled_step;
    if (!displacement.allFinite()) {
        return 0.0;
    }
    double magnitude = displacement.cwiseAbs().maxCoeff();
    for (Eigen::Index i = 0; i < displacement.size(); ++i) {
        if (displacement(i) != 0.0) {
            magnitude = std::max(magnitude, std::abs(weighted_residual(i)));
        }
    }
    if (magnitude == 0.0) {
        return 0.0;
    }
    const int exponent = std::ilogb(magnitude);
    const Vector scaled_displacement = displacement.unaryExpr(
        [exponent](double value) { return std::scalbn(value, -exponent); });
    const Vector scaled_residual = scaled_displacement.binaryExpr(
        weighted_residual, [exponent](double change, double value) {
            return change == 0.0 ? 0.0 : std::scalbn(value, -exponent);
        });
    const double prediction = -scaled_displacement.dot(scaled_residual) -
                              0.5 * scaled_displacement.squaredNorm();
    if (!(prediction > 0.0) || !std::isfinite(prediction)) {
        return 0.0;
    }
    int prediction_exponent = 0;
    const double predicted = std::frexp(prediction, &prediction_exponent);
    return std::scalbn(reduction.fraction / predicted,
                       reduction.exponent - prediction_exponent - 2 * exponent);
}

Vector square_root_weights(const Vector& residual, RobustLoss loss, double delta) {
    Vector weights = Vector::Ones(residual.size());
    if (loss == RobustLoss::huber) {
        for (Eigen::Index i = 0; i < residual.size(); ++i) {
            const double magnitude = std::abs(residual(i));
            if (magnitude > delta) {
                const double ratio = delta / magnitude;
                weights(i) = ratio >= std::numeric_limits<double>::min()
                                 ? std::sqrt(ratio)
                                 : std::sqrt(delta) / std::sqrt(magnitude);
            }
        }
    }
    return weights;
}

Vector parameter_scale(const RobustLeastSquaresOptions& options, Eigen::Index n) {
    if (options.parameter_scale.size()) {
        const auto& scale = options.parameter_scale;
        if (scale.size() != n || !scale.allFinite() || (scale.array() <= 0).any()) {
            throw std::invalid_argument("Invalid parameter scales");
        }
        return scale;
    }
    return Vector::Ones(n);
}

double divide_by_scaled_norm(double value, double norm, int norm_exponent) {
    int exponent = 0;
    const double fraction = std::frexp(value, &exponent);
    return std::scalbn(fraction / norm, exponent - norm_exponent);
}

void evaluate_uncertainty(RobustLeastSquaresResult& result, const Matrix& weighted_jacobian,
                          const Vector& residual, const Vector& scales,
                          const RobustLeastSquaresOptions& options) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Eigen::Index n = scales.size();
    result.parameter_covariance = Matrix::Constant(n, n, nan);
    result.standard_errors = Vector::Constant(n, inf);
    result.condition_estimate = inf;
    result.residual_variance = nan;
    if (!weighted_jacobian.allFinite() || !residual.allFinite()) {
        return;
    }
    Eigen::JacobiSVD<Matrix> svd;
    const double maximum = weighted_jacobian.cwiseAbs().maxCoeff();
    int jacobian_exponent = 0;
    if (maximum > 0x1p500) {
        jacobian_exponent = std::ilogb(maximum);
        const Matrix normalized = weighted_jacobian.unaryExpr([jacobian_exponent](double value) {
            return std::scalbn(value, -jacobian_exponent);
        });
        if (options.rank_tolerance == 0.0 &&
            ((normalized.array() == 0.0) && (weighted_jacobian.array() != 0.0)).any()) {
            return;
        }
        svd.compute(normalized, Eigen::ComputeFullV);
    } else {
        svd.compute(weighted_jacobian, Eigen::ComputeFullV);
    }
    if (svd.info() != Eigen::Success) {
        return;
    }
    svd.setThreshold(options.rank_tolerance);
    const auto& singular_values = svd.singularValues();
    if (jacobian_exponent == 0) {
        result.rank = svd.rank();
    } else {
        const double cutoff = std::max(options.rank_tolerance * singular_values(0),
                                       std::scalbn(std::numeric_limits<double>::min(),
                                                   -jacobian_exponent));
        result.rank = ((singular_values.array() > 0.0) &&
                       (singular_values.array() >= cutoff)).count();
    }
    if (result.rank == n) {
        result.condition_estimate = singular_values(0) / singular_values(n - 1);
    }
    const Eigen::Index dof = residual.size() - result.rank;
    result.residual_variance =
        options.estimate_residual_variance
            ? (dof > 0 ? residual.squaredNorm() / static_cast<double>(dof) : nan)
            : 1.0;
    if (!std::isfinite(result.residual_variance)) {
        return;
    }

    const auto basis_vectors = svd.matrixV().leftCols(result.rank);
    Matrix factor = scales.asDiagonal() * basis_vectors;
    const double standard_deviation = std::sqrt(result.residual_variance);
    if (jacobian_exponent == 0) {
        for (Eigen::Index j = 0; j < result.rank; ++j) {
            factor.col(j) *= standard_deviation / singular_values(j);
        }
    } else {
        int deviation_exponent = 0;
        const double deviation_fraction = std::frexp(standard_deviation, &deviation_exponent);
        for (Eigen::Index j = 0; j < result.rank; ++j) {
            int singular_exponent = 0;
            const double singular_fraction = std::frexp(singular_values(j), &singular_exponent);
            for (Eigen::Index i = 0; i < n; ++i) {
                int scale_exponent = 0, basis_exponent = 0;
                const double scale_fraction = std::frexp(scales(i), &scale_exponent);
                const double basis_fraction = std::frexp(basis_vectors(i, j), &basis_exponent);
                factor(i, j) = std::scalbn(
                    scale_fraction * basis_fraction * deviation_fraction / singular_fraction,
                    scale_exponent + basis_exponent + deviation_exponent - singular_exponent -
                        jacobian_exponent);
            }
        }
    }
    if (!factor.allFinite()) {
        return;
    }
    Matrix covariance = factor * factor.transpose();
    const bool covariance_available = covariance.allFinite();
    if (covariance_available) {
        result.parameter_covariance = std::move(covariance);
    }
    const auto standard_error = [&](Eigen::Index i) {
        const double variance = result.parameter_covariance(i, i);
        return covariance_available && variance >= std::numeric_limits<double>::min()
                   ? std::sqrt(variance)
                   : factor.row(i).stableNorm();
    };
    const Eigen::Index nullity = n - result.rank;
    if (!nullity) {
        for (Eigen::Index i = 0; i < n; ++i) {
            result.standard_errors(i) = standard_error(i);
        }
        return;
    }
    Matrix physical_nullspace = scales.asDiagonal() * svd.matrixV().rightCols(nullity);
    for (Eigen::Index j = 0; j < nullity; ++j) {
        const double max_entry = physical_nullspace.col(j).cwiseAbs().maxCoeff();
        if (!positive_finite(max_entry)) {
            return;
        }
        physical_nullspace.col(j) /= max_entry;
    }
    const Eigen::ColPivHouseholderQR<Matrix> nullspace_factorization(physical_nullspace);
    if (nullspace_factorization.rank() != nullity) {
        return;
    }
    const Matrix basis = nullspace_factorization.householderQ() * Matrix::Identity(n, nullity);
    const double zero_tolerance = 64 * std::numeric_limits<double>::epsilon();
    for (Eigen::Index i = 0; i < n; ++i) {
        if (basis.row(i).norm() <= zero_tolerance) {
            result.standard_errors(i) = standard_error(i);
        }
    }
}

} // namespace

RobustLeastSquaresResult robust_nonlinear_least_squares(const LeastSquaresProblem& problem,
                                                        const Vector& initial,
                                                        const RobustLeastSquaresOptions& options) {
    const auto& cfg = options.solver;
    if (!problem.residual || !initial.size() || !initial.allFinite() || cfg.max_iterations < 1 ||
        !positive_finite(cfg.difference_step) || !positive_finite(cfg.gradient_tolerance) ||
        !positive_finite(cfg.step_tolerance) || !positive_finite(cfg.initial_damping) ||
        !positive_finite(options.huber_delta) || !std::isfinite(options.rank_tolerance) ||
        options.rank_tolerance < 0 || options.rank_tolerance >= 1 ||
        (options.loss != RobustLoss::squared && options.loss != RobustLoss::huber)) {
        throw std::invalid_argument("Invalid robust least-squares problem or options");
    }
    const Vector scales = parameter_scale(options, initial.size());
    const Vector raw = problem.residual(initial);
    if (!raw.size() || !raw.allFinite()) {
        throw std::invalid_argument("Initial residual must be finite and nonempty");
    }
    const Whitening whitening(options, raw.size());
    const VectorMap residual_at = [&](const Vector& scaled_point) {
        const Vector parameters = scales.cwiseProduct(scaled_point);
        if (!parameters.allFinite()) {
            return Vector::Constant(raw.size(), std::numeric_limits<double>::quiet_NaN()).eval();
        }
        const Vector residual = problem.residual(parameters);
        if (residual.size() != raw.size()) {
            throw std::invalid_argument("Residual callback changed its output dimension");
        }
        return whitening.apply(residual);
    };
    const auto jacobian_at = [&](const Vector& scaled_point) {
        if (problem.jacobian) {
            Matrix external = problem.jacobian(scales.cwiseProduct(scaled_point));
            if (external.rows() != raw.size() || external.cols() != initial.size() ||
                !external.allFinite()) {
                throw std::invalid_argument("Invalid analytical residual Jacobian");
            }
            if (whitening.lower.size()) {
                Matrix whitened = whitening.lower.triangularView<Eigen::Lower>().solve(external);
                external.swap(whitened);
            } else if (options.scale.size()) {
                external.array().colwise() *= whitening.inverse_scale.array();
            }
            if (options.parameter_scale.size()) {
                external.array().rowwise() *= scales.transpose().array();
            }
            return external;
        }
        return evaluate_central_jacobian(residual_at, scaled_point, {cfg.difference_step, {}})
            .jacobian;
    };

    Vector z = initial.cwiseQuotient(scales);
    if (!z.allFinite()) {
        throw std::invalid_argument("Initial parameters overflowed after scaling");
    }
    Vector residual = whitening.apply(raw);
    double value = objective(residual, options.loss, options.huber_delta);
    double damping = cfg.initial_damping;
    const double initial_residual_scale =
        square_root_weights(residual, options.loss, options.huber_delta)
            .cwiseProduct(residual)
            .stableNorm();
    Matrix weighted_jacobian;
    RobustLeastSquaresResult result{};
    result.status = NumericalStatus::max_iterations;
    for (int iteration = 0;; ++iteration) {
        result.iterations = iteration;
        if (!std::isfinite(value) || !std::isfinite(damping)) {
            result.status = NumericalStatus::numerical_failure;
            break;
        }
        const Vector weights = square_root_weights(residual, options.loss, options.huber_delta);
        weighted_jacobian = jacobian_at(z);
        weighted_jacobian.array().colwise() *= weights.array();
        const Vector weighted_residual = weights.cwiseProduct(residual);
        if (!weighted_jacobian.allFinite() || !weighted_residual.allFinite()) {
            result.status = NumericalStatus::numerical_failure;
            break;
        }
        Matrix equilibrated = weighted_jacobian;
        Vector column_norm(equilibrated.cols());
        std::vector<int> column_exponents;
        bool representable_columns = true;
        for (Eigen::Index j = 0; j < column_norm.size(); ++j) {
            auto column = equilibrated.col(j);
            double length = column.stableNorm();
            if (!std::isfinite(length) || length < std::numeric_limits<double>::min()) {
                const double maximum = column.cwiseAbs().maxCoeff();
                if (maximum > 0.0) {
                    if (column_exponents.empty()) {
                        column_exponents.resize(static_cast<std::size_t>(column_norm.size()));
                    }
                    const int exponent = std::ilogb(maximum);
                    column_exponents[static_cast<std::size_t>(j)] = exponent;
                    column = column.unaryExpr([exponent](double value) {
                        return std::scalbn(value, -exponent);
                    });
                    if (((column.array() == 0.0) &&
                         (weighted_jacobian.col(j).array() != 0.0)).any()) {
                        representable_columns = false;
                        break;
                    }
                    length = column.stableNorm();
                }
            }
            column_norm(j) = length > 0 ? length : 1;
            column /= column_norm(j);
        }
        if (!representable_columns || !column_norm.allFinite()) {
            result.status = NumericalStatus::numerical_failure;
            break;
        }
        const double residual_scale =
            std::max(initial_residual_scale, weighted_residual.stableNorm());
        const Vector normalized_gradient =
            residual_scale > 0
                ? (equilibrated.transpose() * (weighted_residual / residual_scale)).eval()
                : Vector::Zero(z.size()).eval();
        result.gradient_norm = normalized_gradient.lpNorm<Eigen::Infinity>();
        if (!normalized_gradient.allFinite()) {
            result.status = NumericalStatus::numerical_failure;
            break;
        }
        if (result.gradient_norm <= cfg.gradient_tolerance) {
            result.status = NumericalStatus::success;
            break;
        }
        if (iteration == cfg.max_iterations) {
            break;
        }

        const Eigen::Index m = residual.size();
        const Vector scaled_step = detail::damped_step(equilibrated, weighted_residual, damping);
        Vector step = scaled_step.cwiseQuotient(column_norm);
        for (std::size_t j = 0; j < column_exponents.size(); ++j) {
            if (column_exponents[j] != 0) {
                const auto index = static_cast<Eigen::Index>(j);
                step(index) = divide_by_scaled_norm(scaled_step(index), column_norm(index),
                                                     column_exponents[j]);
            }
        }
        const Vector trial = z + step;
        if (!step.allFinite() || !trial.allFinite()) {
            damping *= 10;
            continue;
        }
        Vector candidate = residual_at(trial);
        const double trial_value = objective(candidate, options.loss, options.huber_delta);
        double reduction = value - trial_value;
        if (std::isfinite(trial_value) && detail::close_totals(value, trial_value, m)) {
            const double threshold = options.loss == RobustLoss::huber
                                         ? options.huber_delta
                                         : std::numeric_limits<double>::infinity();
            reduction = detail::loss_reduction(residual, candidate, threshold);
        }
        const bool tiny_reduction = std::abs(reduction) <= std::numeric_limits<double>::min() &&
                                    (residual.cwiseAbs().array() != candidate.cwiseAbs().array())
                                        .any();
        const ScaledReduction exact = tiny_reduction
                                          ? exact_loss_reduction(residual, candidate, options.loss,
                                                                 options.huber_delta)
                                          : ScaledReduction{};
        if (tiny_reduction ? exact.fraction > 0.0 : std::isfinite(reduction) && reduction > 0.0) {
            double ratio = 0.0;
            if (tiny_reduction) {
                ratio = normalized_prediction_ratio(equilibrated, weighted_residual, scaled_step,
                                                    exact);
            } else {
                const Vector gradient = weighted_jacobian.transpose() * weighted_residual;
                const double predicted =
                    -gradient.dot(step) - 0.5 * (weighted_jacobian * step).squaredNorm();
                if (std::isfinite(predicted)) {
                    ratio = predicted > 0.0 ? reduction / predicted : 0.0;
                } else {
                    int exponent = 0;
                    const double fraction = std::frexp(reduction, &exponent);
                    ratio = normalized_prediction_ratio(equilibrated, weighted_residual,
                                                        scaled_step, {fraction, exponent});
                }
            }
            if (ratio > 0.75) {
                damping = std::max(1e-16, damping / 3);
            } else if (ratio < 0.25) {
                damping *= 2;
            }
            z = trial;
            residual = std::move(candidate);
            value = trial_value;
        } else if (step.stableNorm() <= cfg.step_tolerance * std::max(1.0, z.stableNorm())) {
            result.status = NumericalStatus::tolerance_not_met;
            break;
        } else {
            damping *= 10;
        }
    }
    result.solution = scales.cwiseProduct(z);
    result.objective = value;
    if (weighted_jacobian.size()) {
        evaluate_uncertainty(result, weighted_jacobian, residual, scales, options);
    }
    return result;
}

} // namespace control_library

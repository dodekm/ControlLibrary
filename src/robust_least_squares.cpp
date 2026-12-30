#include <control_library/differentiation.hpp>
#include <control_library/robust_least_squares.hpp>

#include "differentiation_internal.hpp"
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

// A combined column scale and row standard deviation can be representable
// even if first whitening the analytical derivative would overflow or round
// it to zero. Retain the binary exponents until the final product.
double scaled_product_quotient(double value, double multiplier, double divisor) {
    if (value == 0.0)
        return 0.0;
    int ev = 0, em = 0, ed = 0;
    const double v = std::frexp(value, &ev);
    const double m = std::frexp(multiplier, &em);
    const double d = std::frexp(divisor, &ed);
    return std::scalbn((v * m) / d, ev + em - ed);
}

double covariance_correlation(double value, double a, double b) {
    const double first = value / a;
    if (value == 0.0 ||
        (std::isfinite(first) && std::abs(first) >= std::numeric_limits<double>::min()))
        return first / b;
    int ev = 0, ea = 0, eb = 0;
    const double v = std::frexp(value, &ev);
    const double fa = std::frexp(a, &ea);
    const double fb = std::frexp(b, &eb);
    return std::scalbn(v / (fa * fb), ev - ea - eb);
}

struct Whitening {
    Vector standard_deviations;
    Vector inverse_scale;
    Matrix lower; // Cholesky factor of the correlation matrix, not raw covariance.
    bool regular_inverse{true};

    explicit Whitening(const RobustLeastSquaresOptions& options, Eigen::Index rows) {
        if (options.covariance.size()) {
            const auto& covariance = options.covariance;
            if (options.scale.size() || covariance.rows() != rows || covariance.cols() != rows ||
                !covariance.allFinite() || (covariance.diagonal().array() <= 0.0).any()) {
                throw std::invalid_argument(
                    "Invalid or conflicting covariance and residual scales");
            }
            // Covariance = D C D, where D contains the physical standard
            // deviations. Validate symmetry in correlation units, otherwise
            // a single large channel can hide asymmetry in all smaller ones.
            standard_deviations = covariance.diagonal().cwiseSqrt();
            Matrix correlation = Matrix::Identity(rows, rows);
            for (Eigen::Index j = 0; j < rows; ++j) {
                for (Eigen::Index i = 0; i < j; ++i) {
                    const double a = covariance_correlation(
                        covariance(i, j), standard_deviations(i), standard_deviations(j));
                    const double b = covariance_correlation(
                        covariance(j, i), standard_deviations(i), standard_deviations(j));
                    if (!std::isfinite(a) || !std::isfinite(b) ||
                        std::abs(a) > 1.0 + 1e-12 || std::abs(b) > 1.0 + 1e-12 ||
                        std::abs(a - b) > 1e-12) {
                        throw std::invalid_argument(
                            "Residual covariance must be symmetric and positive definite");
                    }
                    correlation(i, j) = correlation(j, i) = 0.5 * a + 0.5 * b;
                }
            }
            const Eigen::LLT<Matrix> factorization(correlation);
            if (factorization.info() != Eigen::Success) {
                throw std::invalid_argument("Residual covariance must be positive definite");
            }
            lower = factorization.matrixL();
        } else if (options.scale.size()) {
            if (options.scale.size() != rows || !options.scale.allFinite() ||
                (options.scale.array() <= 0).any()) {
                throw std::invalid_argument(
                    "Residual scales must be finite, positive and correctly sized");
            }
            standard_deviations = options.scale;
        }

        if (standard_deviations.size()) {
            inverse_scale = standard_deviations.cwiseInverse();
            regular_inverse = inverse_scale.allFinite() &&
                               (inverse_scale.array() >= std::numeric_limits<double>::min()).all();
        }
    }

    Vector apply(const Vector& value) const {
        if (!standard_deviations.size())
            return value;
        Vector standardized(value.size());
        if (regular_inverse) {
            standardized = inverse_scale.cwiseProduct(value);
        } else {
            // A legal subnormal positive sigma may have an infinite reciprocal.
            // Divide each actual datum instead of materializing that reciprocal.
            for (Eigen::Index i = 0; i < value.size(); ++i)
                standardized(i) = value(i) / standard_deviations(i);
        }
        if (lower.size())
            lower.triangularView<Eigen::Lower>().solveInPlace(standardized);
        return standardized;
    }

    Matrix apply_jacobian(Matrix value, const Vector& parameter_scales,
                          bool parameter_scaling) const {
        if (!standard_deviations.size()) {
            if (parameter_scaling)
                value.array().rowwise() *= parameter_scales.transpose().array();
            return value;
        }
        if (!parameter_scaling && regular_inverse) {
            value.array().colwise() *= inverse_scale.array();
        } else if (!parameter_scaling) {
            for (Eigen::Index j = 0; j < value.cols(); ++j)
                for (Eigen::Index i = 0; i < value.rows(); ++i)
                    value(i, j) /= standard_deviations(i);
        } else {
            Vector multiplier(value.rows());
            for (Eigen::Index j = 0; j < value.cols(); ++j) {
                const double parameter_scale = parameter_scales(j);
                if (regular_inverse) {
                    multiplier = parameter_scale * inverse_scale;
                } else {
                    for (Eigen::Index i = 0; i < value.rows(); ++i)
                        multiplier(i) = parameter_scale / standard_deviations(i);
                }
                constexpr double normal_min = std::numeric_limits<double>::min();
                if (multiplier.allFinite() && (multiplier.array() >= normal_min).all()) {
                    value.col(j).array() *= multiplier.array();
                } else {
                    for (Eigen::Index i = 0; i < value.rows(); ++i) {
                        const double m = multiplier(i);
                        value(i, j) = std::isfinite(m) && m >= normal_min
                                          ? value(i, j) * m
                                          : scaled_product_quotient(
                                                value(i, j), parameter_scale,
                                                standard_deviations(i));
                    }
                }
            }
        }
        // D^{-1} J P is formed in one step above, then C^{-1/2} is applied:
        // with covariance=D L L^T D the full whitened Jacobian is L^{-1}D^{-1}JP.
        if (lower.size())
            lower.triangularView<Eigen::Lower>().solveInPlace(value);
        return value;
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

// Keep the variance and its standard deviation separately when the residual
// energy or its degrees-of-freedom quotient lies outside the normal range.
// Even a variance that rounds to zero can have a representable square root.
struct VarianceEstimate {
    double variance;
    double deviation;
};

VarianceEstimate residual_variance_estimate(const Vector& residual, Eigen::Index dof) {
    const double count = static_cast<double>(dof);
    const double energy = residual.squaredNorm();
    const double variance = energy / count;
    if (std::isfinite(energy) && variance >= std::numeric_limits<double>::min())
        return {variance, std::sqrt(variance)};
    if (energy == 0.0 && residual.isZero(0.0))
        return {0.0, 0.0};
    detail::QuadraticCostAccumulator sum;
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        if (residual(i) != 0.0) {
            const auto term = detail::QuadraticCostAccumulator::split(residual(i));
            sum.add(term, term, 1.0, false);
        }
    }
    const auto scaled = sum.finish_scaled();
    const double fraction = scaled.fraction / count;
    // Remove an even exponent before taking the square root, so a rounded
    // subnormal/zero variance does not destroy its representable deviation.
    const int half_exponent = scaled.exponent / 2;
    const int remainder = scaled.exponent - 2 * half_exponent;
    return {std::scalbn(fraction, scaled.exponent),
            std::scalbn(std::sqrt(std::scalbn(fraction, remainder)), half_exponent)};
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
    double standard_deviation = 1.0;
    if (options.estimate_residual_variance) {
        if (dof <= 0)
            return;
        const auto variance = residual_variance_estimate(residual, dof);
        result.residual_variance = variance.variance;
        standard_deviation = variance.deviation;
    } else {
        result.residual_variance = 1.0;
    }
    if (!std::isfinite(result.residual_variance)) {
        return;
    }

    const auto basis_vectors = svd.matrixV().leftCols(result.rank);
    Matrix factor = scales.asDiagonal() * basis_vectors;
    constexpr double normal_min = std::numeric_limits<double>::min();
    for (Eigen::Index j = 0; j < result.rank; ++j) {
        const double ratio = jacobian_exponent == 0
                                 ? standard_deviation / singular_values(j)
                                 : 0.0;
        const bool regular_ratio = jacobian_exponent == 0 && std::isfinite(ratio) &&
                                   ratio >= normal_min;
        if (jacobian_exponent == 0 && standard_deviation == 0.0) {
            factor.col(j) *= ratio;
            continue;
        }
        // Preserve the usual Eigen multiplication when both intermediates
        // are normal or structurally zero. A rounded subnormal/zero scale
        // times a nonzero basis coefficient may still be recoverable.
        if (regular_ratio &&
            !((factor.col(j).cwiseAbs().array() < normal_min) &&
              (basis_vectors.col(j).array() != 0.0)).any()) {
            factor.col(j) *= ratio;
            continue;
        }
        // Transform the factor into physical units as one exponent-combined
        // product. The ratio or scale times basis may independently overflow
        // or underflow while the final covariance factor is representable.
        int deviation_exponent = 0, singular_exponent = 0;
        const double deviation_fraction = std::frexp(standard_deviation, &deviation_exponent);
        const double singular_fraction = std::frexp(singular_values(j), &singular_exponent);
        for (Eigen::Index i = 0; i < n; ++i) {
            if (regular_ratio &&
                (std::abs(factor(i, j)) >= normal_min || basis_vectors(i, j) == 0.0)) {
                factor(i, j) *= ratio;
                continue;
            }
            int scale_exponent = 0, basis_exponent = 0;
            const double scale_fraction = std::frexp(scales(i), &scale_exponent);
            const double basis_fraction = std::frexp(basis_vectors(i, j), &basis_exponent);
            factor(i, j) = std::scalbn(
                scale_fraction * basis_fraction * deviation_fraction / singular_fraction,
                scale_exponent + basis_exponent + deviation_exponent - singular_exponent -
                    jacobian_exponent);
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
    Vector z = initial.cwiseQuotient(scales);
    if (!z.allFinite()) {
        throw std::invalid_argument("Initial parameters overflowed after scaling");
    }
    // A scaled coordinate may not round-trip to the supplied physical point.
    // Preserve that point by supplying a fixed affine offset only for affected
    // coordinates. Fused arithmetic also recovers a finite physical point
    // when the rounded product scales(i)*z(i) would overflow.
    Vector rounding_offset;
    if (options.parameter_scale.size()) {
        const Vector reconstructed = scales.cwiseProduct(z);
        if ((reconstructed.array() != initial.array()).any()) {
            rounding_offset = Vector::Zero(initial.size());
            for (Eigen::Index i = 0; i < initial.size(); ++i) {
                if (reconstructed(i) != initial(i)) {
                    const double offset = std::fma(-scales(i), z(i), initial(i));
                    if (std::fma(scales(i), z(i), offset) != initial(i)) {
                        throw std::invalid_argument(
                            "Cannot preserve the initial physical parameter after scaling");
                    }
                    rounding_offset(i) = offset;
                }
            }
        }
    }
    const auto physical_at = [&](const Vector& scaled_point) -> Vector {
        if (!rounding_offset.size()) {
            return scales.cwiseProduct(scaled_point);
        }
        Vector physical(scaled_point.size());
        for (Eigen::Index i = 0; i < physical.size(); ++i) {
            physical(i) = rounding_offset(i) == 0.0
                              ? scales(i) * scaled_point(i)
                              : std::fma(scales(i), scaled_point(i), rounding_offset(i));
        }
        return physical;
    };
    const Vector raw = problem.residual(physical_at(z));
    if (!raw.size() || !raw.allFinite()) {
        throw std::invalid_argument("Initial residual must be finite and nonempty");
    }
    const Whitening whitening(options, raw.size());
    const VectorMap residual_at = [&](const Vector& scaled_point) {
        const Vector parameters = physical_at(scaled_point);
        if (!parameters.allFinite()) {
            return Vector::Constant(raw.size(), std::numeric_limits<double>::quiet_NaN()).eval();
        }
        const Vector residual = problem.residual(parameters);
        if (residual.size() != raw.size()) {
            throw std::invalid_argument("Residual callback changed its output dimension");
        }
        return whitening.apply(residual);
    };
    const auto jacobian_at = [&](const Vector& scaled_point, const Vector& accepted_residual) {
        if (problem.jacobian) {
            Matrix external = problem.jacobian(physical_at(scaled_point));
            if (external.rows() != raw.size() || external.cols() != initial.size() ||
                !external.allFinite()) {
                throw std::invalid_argument("Invalid analytical residual Jacobian");
            }
            return whitening.apply_jacobian(std::move(external), scales,
                                             options.parameter_scale.size() != 0);
        }
        // The accepted residual already includes the identical physical
        // coordinate reconstruction and whitening used for every probe.
        // Reuse it as the nominal value, including for nonuniform probes.
        return detail::central_jacobian_at_known_value(residual_at, scaled_point, accepted_residual,
                                                        {cfg.difference_step, {}});
    };

    Vector residual = whitening.apply(raw);
    double value = objective(residual, options.loss, options.huber_delta);
    double damping = cfg.initial_damping;
    double initial_active_residual_scale = 0.0;
    bool initial_active_scale_set = false;
    Matrix weighted_jacobian, equilibrated;
    Vector weighted_residual, column_norm;
    std::vector<int> column_exponents;
    detail::DampedStepWorkspace step_workspace;
    bool needs_linearization = true;
    bool jacobian_is_current = false;
    RobustLeastSquaresResult result{};
    result.status = NumericalStatus::max_iterations;
    for (int iteration = 0;; ++iteration) {
        result.iterations = iteration;
        if (!std::isfinite(value) || !std::isfinite(damping)) {
            result.status = NumericalStatus::numerical_failure;
            break;
        }
        // A rejected damping trial leaves both the residual and the physical
        // linearization point unchanged. Retain the whitened/equilibrated
        // linearization until a trial is accepted.
        if (needs_linearization) {
            const Vector weights = square_root_weights(residual, options.loss, options.huber_delta);
            weighted_jacobian = jacobian_at(z, residual);
            weighted_jacobian.array().colwise() *= weights.array();
            jacobian_is_current = true;
            weighted_residual = weights.cwiseProduct(residual);
            if (!weighted_jacobian.allFinite() || !weighted_residual.allFinite()) {
                result.status = NumericalStatus::numerical_failure;
                break;
            }
            // An exactly zero weighted Jacobian row is constant in the
            // linearized subproblem. Including its potentially huge residual
            // in the stationarity scale can hide a nonzero gradient from
            // another, fitted observation. Keep the actual residual intact
            // for loss acceptance/reporting and uncertainty diagnostics.
            weighted_residual.array() =
                (weighted_jacobian.cwiseAbs().rowwise().maxCoeff().array() == 0.0)
                    .select(0.0, weighted_residual.array());
            equilibrated = weighted_jacobian;
            column_norm.resize(equilibrated.cols());
            column_exponents.clear();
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
            const double active_residual_scale = weighted_residual.stableNorm();
            if (!initial_active_scale_set) {
                initial_active_residual_scale = active_residual_scale;
                initial_active_scale_set = true;
            }
            const double residual_scale =
                std::max(initial_active_residual_scale, active_residual_scale);
            const Vector normalized_gradient =
                residual_scale > 0
                    ? (equilibrated.transpose() * (weighted_residual / residual_scale)).eval()
                    : Vector::Zero(z.size()).eval();
            result.gradient_norm = normalized_gradient.lpNorm<Eigen::Infinity>();
            if (!normalized_gradient.allFinite()) {
                result.status = NumericalStatus::numerical_failure;
                break;
            }
            needs_linearization = false;
        }
        if (result.gradient_norm <= cfg.gradient_tolerance) {
            result.status = NumericalStatus::success;
            break;
        }
        if (iteration == cfg.max_iterations) {
            break;
        }

        const Eigen::Index m = residual.size();
        const Vector scaled_step =
            detail::damped_step(equilibrated, weighted_residual, damping, step_workspace);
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
        Vector candidate;
        try {
            candidate = residual_at(trial);
        } catch (const NonfiniteEvaluation&) {
            // Match the existing nonfinite-residual rejection path. Only
            // the provisional trial is recoverable; initial residual and
            // accepted-point Jacobian/probe errors retain their semantics.
            candidate = Vector::Constant(m, std::numeric_limits<double>::quiet_NaN());
        }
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
            needs_linearization = true;
            // Do not publish a stale covariance if a subsequent numerical
            // failure prevents evaluating the newly accepted point.
            jacobian_is_current = false;
        } else if (step.stableNorm() <= cfg.step_tolerance * std::max(1.0, z.stableNorm())) {
            result.status = NumericalStatus::tolerance_not_met;
            break;
        } else {
            damping *= 10;
        }
    }
    result.solution = physical_at(z);
    result.objective = value;
    if (jacobian_is_current && weighted_jacobian.size()) {
        evaluate_uncertainty(result, weighted_jacobian, residual, scales, options);
    }
    return result;
}

} // namespace control_library

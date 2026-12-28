#include <control_library/optimization.hpp>

#include "binary_fraction_product.hpp"
#include "least_squares_detail.hpp"
#include "projected_svd.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

bool positive_finite(double value) {
    return std::isfinite(value) && value > 0;
}

void validate_design(const Matrix& design, const Vector& observations) {
    if (!design.rows() || !design.cols() || observations.size() != design.rows() ||
        !design.allFinite() || !observations.allFinite()) {
        throw std::invalid_argument("Invalid least-squares design or observations");
    }
}

void validate_rank_tolerance(double tolerance) {
    if (tolerance != -1.0 && (!std::isfinite(tolerance) || tolerance < 0 || tolerance >= 1)) {
        throw std::invalid_argument("Invalid relative singular-value cutoff");
    }
}

LeastSquaresResult least_squares(const Matrix& design, const Vector& observations,
                                 double rank_tolerance) {
    if (const auto projected = detail::decompose_tall_design(design, observations)) {
        const auto& singular = projected->singular_values;
        const double default_tolerance =
            static_cast<double>(design.cols()) * std::numeric_limits<double>::epsilon();
        const double relative = rank_tolerance >= 0.0 ? rank_tolerance : default_tolerance;
        // Match Eigen's default tolerance, minimum threshold and equality rule.
        const double cutoff = std::max(singular(0) * relative, std::numeric_limits<double>::min());
        const Eigen::Index rank = (singular.array() >= cutoff).count();
        const auto coordinates =
            projected->projected_observations.head(rank).cwiseQuotient(singular.head(rank));
        Vector solution = projected->right_vectors.leftCols(rank) * coordinates;
        const double residual_norm = (design * solution - observations).stableNorm();
        if (solution.allFinite() && std::isfinite(residual_norm)) {
            return {std::move(solution), rank, residual_norm};
        }
    }

    Eigen::JacobiSVD<Matrix> svd(design, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (rank_tolerance >= 0) {
        svd.setThreshold(rank_tolerance);
    }
    Vector solution = svd.solve(observations);
    const double residual_norm = (design * solution - observations).stableNorm();
    if (svd.info() != Eigen::Success || !solution.allFinite() || !std::isfinite(residual_norm)) {
        throw std::runtime_error("Least-squares decomposition failed");
    }
    return {std::move(solution), svd.rank(), residual_norm};
}

int normalize_weighted_design(const Matrix& design, const Vector& observations, const Vector& scale,
                              Matrix& weighted_design, Vector& weighted_observations) {
    // Reserve room for orthogonal transformations of the scaled data. Use
    // the same power of two for every weighted observation and design entry.
    int exponent = std::numeric_limits<int>::min();
    for (Eigen::Index i = 0; i < design.rows(); ++i) {
        const double magnitude =
            std::max(design.row(i).cwiseAbs().maxCoeff(), std::abs(observations(i)));
        if (scale(i) != 0.0 && magnitude != 0.0) {
            exponent = std::max(exponent, std::ilogb(scale(i)) + std::ilogb(magnitude));
        }
    }
    if (exponent == std::numeric_limits<int>::min()) {
        return 0;
    }
    const int shift = exponent - 450;
    for (Eigen::Index i = 0; i < design.rows(); ++i) {
        if (scale(i) == 0.0) {
            continue;
        }
        int row_exponent = 0;
        const double row_fraction = std::frexp(scale(i), &row_exponent);
        const auto weighted = [&](double value) {
            int value_exponent = 0;
            const double fraction = std::frexp(value, &value_exponent);
            const double result =
                std::scalbn(row_fraction * fraction, row_exponent + value_exponent - shift);
            if (value != 0.0 && result == 0.0) {
                throw std::runtime_error("Weighted least-squares data exceed the common scale range");
            }
            return result;
        };
        for (Eigen::Index j = 0; j < design.cols(); ++j) {
            weighted_design(i, j) = weighted(design(i, j));
        }
        weighted_observations(i) = weighted(observations(i));
    }
    return shift;
}

LeastSquaresResult normalized_least_squares(const Matrix& design, const Vector& observations,
                                            const Vector& scale, Matrix& weighted_design,
                                            Vector& weighted_observations, double rank_tolerance) {
    const int shift = normalize_weighted_design(design, observations, scale, weighted_design,
                                               weighted_observations);
    auto result = least_squares(weighted_design, weighted_observations, rank_tolerance);
    result.residual_norm = std::scalbn(result.residual_norm, shift);
    if (!std::isfinite(result.residual_norm)) {
        throw std::runtime_error("Least-squares residual is out of range");
    }
    return result;
}

bool needs_weighted_range_recovery(const Matrix& design, const Vector& observations,
                                   const Vector& scale, const Matrix& weighted_design,
                                   const Vector& weighted_observations) {
    // A user-specified relative cutoff may retain subnormal or rounded-away
    // weighted directions. Rows with zero weight never supply a direction.
    const auto positive = scale.array() > 0.0;
    constexpr double normal_min = std::numeric_limits<double>::min();
    for (Eigen::Index j = 0; j < design.cols(); ++j) {
        if ((positive && (design.col(j).array() != 0.0) &&
             (weighted_design.col(j).array().abs() < normal_min)).any()) {
            return true;
        }
    }
    return (positive && (observations.array() != 0.0) &&
            (weighted_observations.array().abs() < normal_min)).any();
}

bool is_symmetric(const Matrix& matrix) {
    return matrix.isApprox(matrix.transpose(), 1e-12);
}

Matrix symmetrize(const Matrix& matrix) {
    return 0.5 * matrix + 0.5 * matrix.transpose();
}

Vector evaluate_residual(const LeastSquaresProblem& problem, const Vector& x,
                         Eigen::Index expected_size) {
    Vector residual = problem.residual(x);
    if (!residual.size() || (expected_size > 0 && residual.size() != expected_size)) {
        throw std::invalid_argument("The residual dimension must remain constant and positive");
    }
    return residual;
}

Matrix evaluate_jacobian(const LeastSquaresProblem& problem, const Vector& x,
                         Eigen::Index residual_size, double step) {
    if (problem.jacobian) {
        Matrix jacobian = problem.jacobian(x);
        if (jacobian.rows() != residual_size || jacobian.cols() != x.size()) {
            throw std::invalid_argument("Invalid residual Jacobian dimensions");
        }
        return jacobian;
    }
    Matrix jacobian(residual_size, x.size());
    Vector hi = x;
    Vector lo = x;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        const double delta = step * std::max(1.0, std::abs(x(i)));
        hi(i) += delta;
        lo(i) -= delta;
        const double width = hi(i) - lo(i);
        if (!positive_finite(width)) {
            throw std::domain_error("Unrepresentable finite-difference perturbation");
        }
        jacobian.col(i) = (evaluate_residual(problem, hi, residual_size) -
                           evaluate_residual(problem, lo, residual_size)) /
                          width;
        hi(i) = lo(i) = x(i);
    }
    return jacobian;
}

double addition_roundoff(double left, double right, double sum) {
    return std::abs(left) >= std::abs(right) ? (left - sum) + right : (right - sum) + left;
}

bool ordinary_gradient_certifies_convergence(double magnitude, double jacobian_max,
                                              const Vector& residual, double tolerance) {
    const double residual_max = residual.cwiseAbs().maxCoeff();
    if (jacobian_max == 0.0 || residual_max == 0.0) {
        return true;
    }
    const double rows = static_cast<double>(residual.size());
    const double relative = rows * std::numeric_limits<double>::epsilon();
    if (relative >= 0.125) {
        return false;
    }
    // Bound the absolute dot-product sum by rows times the two maxima.
    // The margin covers products, additions, and rounded subnormal terms.
    const double error = 8.0 * relative * rows * (jacobian_max * residual_max) +
                         4.0 * rows * std::numeric_limits<double>::denorm_min();
    return std::nextafter(magnitude + error, std::numeric_limits<double>::infinity()) <= tolerance;
}

std::optional<bool> scaled_gradient_within_tolerance(const Matrix& jacobian, const Vector& residual,
                                                      double tolerance) {
    struct Fraction {
        double value{};
        int exponent{};
    };
    struct GradientTerm {
        double derivative;
        double residual;
        int exponent;
    };
    std::vector<Fraction> scaled_residual(static_cast<std::size_t>(residual.size()));
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        auto& row = scaled_residual[static_cast<std::size_t>(i)];
        row.value = std::frexp(residual(i), &row.exponent);
    }
    std::vector<GradientTerm> terms;
    terms.reserve(scaled_residual.size());
    int tolerance_exponent = 0;
    const double tolerance_fraction = std::frexp(tolerance, &tolerance_exponent);
    bool uncertain = false;
    for (Eigen::Index j = 0; j < jacobian.cols(); ++j) {
        terms.clear();
        int exponent = std::numeric_limits<int>::min();
        for (Eigen::Index i = 0; i < residual.size(); ++i) {
            const auto& row = scaled_residual[static_cast<std::size_t>(i)];
            if (jacobian(i, j) != 0.0 && row.value != 0.0) {
                int shift = 0;
                const double derivative = std::frexp(jacobian(i, j), &shift);
                const int product_exponent = shift + row.exponent;
                terms.push_back({derivative, row.value, product_exponent});
                exponent = std::max(exponent, product_exponent - 2);
            }
        }
        if (terms.empty()) {
            continue;
        }
        double sum = 0.0, correction = 0.0, error_bound = 0.0;
        const double infinity = std::numeric_limits<double>::infinity();
        const auto add_error = [&](double error) {
            if (error != 0.0) {
                error_bound = std::nextafter(error_bound + std::abs(error), infinity);
            }
        };
        const auto accumulate = [&](double part, int shift) {
            if (part == 0.0) {
                return;
            }
            const double term = std::scalbn(part, shift);
            if (std::abs(term) <= std::numeric_limits<double>::min()) {
                add_error(std::numeric_limits<double>::denorm_min());
            }
            const double next = sum + term;
            const double roundoff = addition_roundoff(sum, term, next);
            const double corrected = correction + roundoff;
            add_error(addition_roundoff(correction, roundoff, corrected));
            sum = next;
            correction = corrected;
        };
        for (const auto& term : terms) {
            for (double part : detail::binary_fraction_products(term.derivative, term.residual)) {
                accumulate(part, term.exponent - exponent);
            }
        }
        const double corrected = sum + correction;
        add_error(addition_roundoff(sum, correction, corrected));
        const double magnitude = std::abs(corrected);
        // Compare in physical units without rounding a scaled tolerance to zero.
        const auto above_tolerance = [&](double scaled) {
            if (scaled <= 0.0) {
                return false;
            }
            int scaled_exponent = 0;
            const double fraction = std::frexp(scaled, &scaled_exponent);
            const int physical_exponent = scaled_exponent + exponent;
            return physical_exponent > tolerance_exponent ||
                   (physical_exponent == tolerance_exponent && fraction > tolerance_fraction);
        };
        const double lower = error_bound == 0.0 ? magnitude
                                                : std::nextafter(magnitude - error_bound, -infinity);
        if (above_tolerance(lower)) {
            return false;
        }
        if (error_bound != 0.0) {
            uncertain = uncertain || above_tolerance(std::nextafter(magnitude + error_bound, infinity));
        }
    }
    return uncertain ? std::nullopt : std::optional<bool>{true};
}

bool has_large_informative_residual(const Matrix& jacobian, const Vector& residual) {
    for (Eigen::Index i = 0; i < residual.size(); ++i) {
        if (std::abs(residual(i)) > 0x1p450 && !jacobian.row(i).isZero(0.0)) {
            return true;
        }
    }
    return false;
}

Vector scaled_damped_step(const Matrix& jacobian, const Vector& residual, double jacobian_max,
                          double damping, detail::DampedStepWorkspace& workspace) {
    const double root_damping = std::sqrt(damping);
    const int matrix_exponent = std::ilogb(std::max(jacobian_max, root_damping));
    const auto normalize_matrix = [matrix_exponent](double value) {
        return std::scalbn(value, -matrix_exponent);
    };
    const Matrix scaled_jacobian = jacobian.unaryExpr(normalize_matrix);
    const double scaled_root = normalize_matrix(root_damping);
    if (scaled_root == 0.0 ||
        ((scaled_jacobian.array() == 0.0) && (jacobian.array() != 0.0)).any()) {
        return {};
    }

    Vector informative = Vector::Zero(residual.size());
    detail::informative_rhs(jacobian, residual, informative);
    const double rhs_max = informative.cwiseAbs().maxCoeff();
    if (rhs_max == 0.0) {
        return Vector::Zero(jacobian.cols());
    }
    const int rhs_exponent = std::ilogb(rhs_max);
    const Vector scaled_residual = informative.unaryExpr([rhs_exponent](double value) {
        return std::scalbn(-value, -rhs_exponent);
    });
    if (((scaled_residual.array() == 0.0) && (informative.array() != 0.0)).any()) {
        return {};
    }
    const Vector step = workspace.solve(scaled_jacobian, scaled_residual, scaled_root);
    return step.unaryExpr([exponent = rhs_exponent - matrix_exponent](double value) {
        return std::scalbn(value, exponent);
    });
}

} // namespace

LeastSquaresResult solve_least_squares(const Matrix& design, const Vector& observations,
                                       double rank_tolerance) {
    validate_design(design, observations);
    validate_rank_tolerance(rank_tolerance);
    if (rank_tolerance >= 0.0) {
        const double magnitude = design.cwiseAbs().maxCoeff();
        if (magnitude > 0.0 && magnitude < 0x1p-900) {
            Matrix scaled_design = design;
            Vector scaled_observations = observations;
            return normalized_least_squares(design, observations, Vector::Ones(design.rows()),
                                            scaled_design, scaled_observations, rank_tolerance);
        }
    }
    return least_squares(design, observations, rank_tolerance);
}

LeastSquaresResult solve_weighted_least_squares(const Matrix& design, const Vector& observations,
                                                const Vector& weights, double rank_tolerance) {
    validate_design(design, observations);
    if (weights.size() != observations.size() || !weights.allFinite() ||
        (weights.array() < 0).any()) {
        throw std::invalid_argument("Least-squares weights must be finite and nonnegative");
    }
    validate_rank_tolerance(rank_tolerance);
    const Vector scale = weights.cwiseSqrt();
    Matrix weighted_design = scale.asDiagonal() * design;
    Vector weighted_observations = scale.cwiseProduct(observations);
    if (weighted_design.allFinite() && weighted_observations.allFinite() &&
        (rank_tolerance < 0.0 ||
         !needs_weighted_range_recovery(design, observations, scale, weighted_design,
                                        weighted_observations))) {
        return least_squares(weighted_design, weighted_observations, rank_tolerance);
    }
    return normalized_least_squares(design, observations, scale, weighted_design,
                                    weighted_observations, rank_tolerance);
}

RecursiveLeastSquares::RecursiveLeastSquares(Vector parameters, Matrix covariance,
                                             double forgetting_factor)
    : parameters_(std::move(parameters)), covariance_(std::move(covariance)),
      forgetting_factor_(forgetting_factor) {
    const Eigen::Index n = parameters_.size();
    if (!n || !parameters_.allFinite() || covariance_.rows() != n || covariance_.cols() != n ||
        !covariance_.allFinite() || !is_symmetric(covariance_) ||
        !positive_finite(forgetting_factor_) || forgetting_factor_ > 1) {
        throw std::invalid_argument(
            "Invalid initial recursive least-squares estimate or covariance");
    }
    covariance_ = symmetrize(covariance_);
    if (Eigen::LLT<Matrix>(covariance_).info() != Eigen::Success) {
        throw std::invalid_argument(
            "Initial recursive least-squares covariance must be positive definite");
    }
}

NumericalStatus RecursiveLeastSquares::update(const Vector& regressor, double observation) {
    if (regressor.size() != parameters_.size() || !regressor.allFinite() ||
        !std::isfinite(observation)) {
        throw std::invalid_argument("Invalid recursive least-squares observation");
    }
    Matrix next_covariance = covariance_ / forgetting_factor_;
    Vector direction = next_covariance * regressor;
    double innovation_variance = 1.0 + regressor.dot(direction);
    double noise_variance = 1.0;
    Vector scaled_regressor;
    const Vector* feature = &regressor;
    if (!std::isfinite(innovation_variance)) {
        // The same scalar observation in smaller units can have a finite
        // innovation. Keep the positive observation noise in those units.
        const double scale = regressor.cwiseAbs().maxCoeff();
        if (!(scale > 1.0)) {
            return NumericalStatus::numerical_failure;
        }
        const double inverse_scale = 1.0 / scale;
        noise_variance = inverse_scale * inverse_scale;
        if (noise_variance == 0.0) {
            return NumericalStatus::numerical_failure;
        }
        scaled_regressor = regressor / scale;
        feature = &scaled_regressor;
        observation /= scale;
        direction.noalias() = next_covariance * (*feature);
        innovation_variance = noise_variance + feature->dot(direction);
    }
    if (!positive_finite(innovation_variance)) {
        return NumericalStatus::numerical_failure;
    }
    const Vector gain = direction / innovation_variance;
    Vector next_parameters = parameters_ + gain * (observation - feature->dot(parameters_));
    if (!next_parameters.allFinite()) {
        return NumericalStatus::numerical_failure;
    }

    // Apply both sides of the Joseph update in the candidate covariance
    // buffer. Keep the observation-noise term when the prior cancels.
    next_covariance.noalias() -= gain * direction.transpose();
    direction.noalias() = next_covariance * (*feature);
    direction = noise_variance * gain - direction;
    next_covariance.noalias() += direction * gain.transpose();
    for (Eigen::Index col = 1; col < next_covariance.cols(); ++col) {
        direction.head(col).noalias() = 0.5 * next_covariance.col(col).head(col) +
                                         0.5 * next_covariance.row(col).head(col).transpose();
        next_covariance.col(col).head(col) = direction.head(col);
        next_covariance.row(col).head(col) = direction.head(col).transpose();
    }
    if (!next_covariance.allFinite() || (next_covariance.diagonal().array() < 0).any() ||
        (scaled_regressor.size() != 0 &&
         Eigen::LLT<Matrix>(next_covariance).info() != Eigen::Success)) {
        return NumericalStatus::numerical_failure;
    }
    parameters_ = std::move(next_parameters);
    covariance_ = std::move(next_covariance);
    return NumericalStatus::success;
}

NonlinearLeastSquaresResult
solve_nonlinear_least_squares(const LeastSquaresProblem& problem, const Vector& initial,
                              const NonlinearLeastSquaresOptions& options) {
    if (!problem.residual || !initial.size() || !initial.allFinite() ||
        options.max_iterations < 1 || !positive_finite(options.gradient_tolerance) ||
        !positive_finite(options.step_tolerance) || !positive_finite(options.initial_damping) ||
        !positive_finite(options.difference_step)) {
        throw std::invalid_argument("Invalid nonlinear least-squares problem or options");
    }
    Vector x = initial;
    Vector residual = evaluate_residual(problem, x, 0);
    double norm = residual.stableNorm();
    double damping = options.initial_damping;
    const Eigen::Index m = residual.size();
    Matrix jacobian;
    double jacobian_max = 0.0;
    bool normalize_data = false;
    detail::DampedStepWorkspace workspace;
    for (int iteration = 0; iteration <= options.max_iterations; ++iteration) {
        if (!std::isfinite(norm) || !std::isfinite(damping)) {
            return {x, NumericalStatus::numerical_failure, iteration, norm};
        }
        // A rejected step changes damping, not the linearization point.
        if (!jacobian.size()) {
            try {
                jacobian = evaluate_jacobian(problem, x, m, options.difference_step);
            } catch (const std::domain_error&) {
                return {x, NumericalStatus::numerical_failure, iteration, norm};
            }
            if (!jacobian.allFinite()) {
                return {x, NumericalStatus::numerical_failure, iteration, norm};
            }
            jacobian_max = jacobian.cwiseAbs().maxCoeff();
            std::optional<bool> converged;
            if (options.gradient_tolerance >= 0x1p-900 && jacobian_max <= 0x1p450 &&
                norm <= 0x1p450) {
                const Vector gradient = jacobian.transpose() * residual;
                if (gradient.allFinite()) {
                    const double magnitude = gradient.lpNorm<Eigen::Infinity>();
                    if (magnitude > options.gradient_tolerance) {
                        converged = false;
                    } else if (ordinary_gradient_certifies_convergence(
                                   magnitude, jacobian_max, residual, options.gradient_tolerance)) {
                        converged = true;
                    }
                }
            }
            if (!converged.has_value()) {
                converged = scaled_gradient_within_tolerance(jacobian, residual,
                                                             options.gradient_tolerance);
            }
            if (!converged.has_value()) {
                return {x, NumericalStatus::numerical_failure, iteration, norm};
            }
            if (*converged) {
                return {x, NumericalStatus::success, iteration, norm};
            }
            // A constant residual row participates in the loss but not the QR solve.
            normalize_data = jacobian_max > 0x1p450 || jacobian_max < 0x1p-450 || norm < 0x1p-450 ||
                             (norm > 0x1p450 && has_large_informative_residual(jacobian, residual));
        }
        if (iteration == options.max_iterations) {
            return {x, NumericalStatus::max_iterations, iteration, norm};
        }
        // Even a finite gradient can accompany a Jacobian whose column-norm
        // calculation would overflow. Keep the range check for the step separate.
        const bool normalize = normalize_data || damping > 0x1p900;
        const Vector step = normalize
                                ? scaled_damped_step(jacobian, residual, jacobian_max, damping, workspace)
                                : detail::damped_step(jacobian, residual, damping, workspace);
        if (step.size() != x.size()) {
            return {x, NumericalStatus::numerical_failure, iteration, norm};
        }
        const Vector trial = x + step;
        if (!step.allFinite() || !trial.allFinite()) {
            damping *= 10;
            continue;
        }
        Vector candidate = evaluate_residual(problem, trial, m);
        const double candidate_norm = candidate.stableNorm();
        if (candidate.allFinite() &&
            detail::norm_decreased(residual, candidate, norm, candidate_norm)) {
            jacobian.resize(0, 0);
            x = trial;
            residual = std::move(candidate);
            norm = candidate_norm;
            damping = std::max(1e-16, damping / 3);
        } else {
            if (step.stableNorm() <= options.step_tolerance * std::max(1.0, x.stableNorm())) {
                return {x, NumericalStatus::tolerance_not_met, iteration, norm};
            }
            damping *= 10;
        }
    }
    return {x, NumericalStatus::max_iterations, options.max_iterations, norm};
}

BoxQuadraticSolver::BoxQuadraticSolver(Matrix hessian, Vector lower, Vector upper)
    : hessian_(std::move(hessian)), lower_(std::move(lower)), upper_(std::move(upper)),
      inverse_step_(0) {
    const Eigen::Index n = hessian_.cols();
    const double inf = std::numeric_limits<double>::infinity();
    if (!n || hessian_.rows() != n || !hessian_.allFinite() || lower_.size() != n ||
        upper_.size() != n || lower_.array().isNaN().any() || upper_.array().isNaN().any() ||
        (lower_.array() > upper_.array()).any() || (lower_.array() == inf).any() ||
        (upper_.array() == -inf).any() || !is_symmetric(hessian_)) {
        throw std::invalid_argument("Invalid box quadratic Hessian or bounds");
    }
    hessian_ = symmetrize(hessian_);
    const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(hessian_, Eigen::EigenvaluesOnly);
    if (spectrum.info() != Eigen::Success || !spectrum.eigenvalues().allFinite()) {
        throw std::runtime_error("Box quadratic spectral factorization failed");
    }
    if (!positive_finite(spectrum.eigenvalues().minCoeff())) {
        throw std::invalid_argument("The box quadratic Hessian must be positive definite");
    }
    inverse_step_ =
        0.5 * spectrum.eigenvalues().maxCoeff() + 0.5 * spectrum.eigenvalues().minCoeff();
    if (!positive_finite(1 / inverse_step_)) {
        throw std::runtime_error("Box quadratic step size is unrepresentable");
    }
}

BoxQuadraticResult BoxQuadraticSolver::solve(const Vector& linear_term, const Vector& initial,
                                             const BoxQuadraticOptions& options) const {
    const Eigen::Index n = hessian_.cols();
    if (linear_term.size() != n || !linear_term.allFinite() ||
        (initial.size() && (initial.size() != n || !initial.allFinite())) ||
        options.max_iterations < 1 || !positive_finite(options.gradient_tolerance)) {
        throw std::invalid_argument("Invalid box quadratic linear term, initial point or options");
    }
    Vector x = initial.size() ? initial : Vector::Zero(n).eval();
    x = x.cwiseMax(lower_).cwiseMin(upper_);
    Vector gradient(n);
    Vector next(n);
    for (int iteration = 0;; ++iteration) {
        gradient.noalias() = hessian_ * x;
        gradient += linear_term;
        next = (x - gradient / inverse_step_).cwiseMax(lower_).cwiseMin(upper_);
        // The clipped gradient mapping, evaluated without subtracting nearly
        // equal iterates when projection leaves the step unconstrained.
        double norm = 0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double distance = gradient(i) >= 0 ? x(i) - lower_(i) : upper_(i) - x(i);
            norm = std::max(norm, std::min(std::abs(gradient(i)), inverse_step_ * distance));
        }
        const bool valid = gradient.allFinite() && next.allFinite() && std::isfinite(norm);
        if (!valid || norm <= options.gradient_tolerance || iteration == options.max_iterations) {
            const double objective = x.dot(0.5 * gradient + 0.5 * linear_term);
            if (!valid || !std::isfinite(objective)) {
                return {x, NumericalStatus::numerical_failure, iteration, objective, norm};
            }
            const auto status = norm <= options.gradient_tolerance
                                    ? NumericalStatus::success
                                    : NumericalStatus::max_iterations;
            return {x, status, iteration, objective, norm};
        }
        x.swap(next);
    }
}

BoxQuadraticResult solve_box_quadratic(const BoxQuadraticProblem& problem, const Vector& initial,
                                       const BoxQuadraticOptions& options) {
    return BoxQuadraticSolver(problem.H, problem.lower, problem.upper)
        .solve(problem.g, initial, options);
}

} // namespace control_library

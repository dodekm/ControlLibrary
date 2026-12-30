#include <control_library/parametric_quadratic_program.hpp>

#include "binary_fraction_product.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

bool valid_tolerance(double tolerance) {
    return tolerance > 0.0 && tolerance < 1.0;
}

void validate_coefficients(const ParametricQuadraticProgram& problem) {
    const auto& [H, g, G, A, b, B] = problem;
    const Eigen::Index n = H.rows();
    const Eigen::Index m = A.rows();
    if (n == 0 || H.cols() != n || g.size() != n || G.rows() != n || A.cols() != n ||
        b.size() != m || B.rows() != m || B.cols() != G.cols() || !H.allFinite() ||
        !g.allFinite() || !G.allFinite() || !A.allFinite() || !b.allFinite() || !B.allFinite()) {
        throw std::invalid_argument("Invalid parametric quadratic program dimensions or data");
    }
}

Eigen::LLT<Matrix> factor_hessian(Matrix& H, double& scale) {
    scale = H.cwiseAbs().maxCoeff();
    if (scale == 0.0) {
        throw std::invalid_argument(
            "Parametric quadratic program Hessian must be positive definite");
    }
    const Matrix normalized = H.unaryExpr([scale](double value) { return value / scale; });
    const double roundoff =
        8.0 * static_cast<double>(H.rows()) * std::numeric_limits<double>::epsilon();
    if ((normalized - normalized.transpose()).cwiseAbs().maxCoeff() > roundoff) {
        throw std::invalid_argument("Parametric quadratic program Hessian must be symmetric");
    }
    const Matrix symmetric = 0.5 * (normalized + normalized.transpose());
    Eigen::LLT<Matrix> factorization(symmetric);
    if (factorization.info() != Eigen::Success) {
        throw std::invalid_argument(
            "Parametric quadratic program Hessian must be positive definite");
    }
    if (!(H.array() == H.transpose().array()).all()) {
        H = (0.5 * H + 0.5 * H.transpose()).eval();
    }
    return factorization;
}

bool strictly_diagonally_dominant(const Matrix& H) {
    if (!(H.array() == H.transpose().array()).all()) {
        return false;
    }
    const auto diagonal = H.diagonal();
    const double scale = diagonal.maxCoeff();
    if (diagonal.minCoeff() <= 0.0) {
        return false;
    }
    const double margin = 32.0 * static_cast<double>(H.rows()) *
                          std::numeric_limits<double>::epsilon() * scale;
    if (margin == 0.0) {
        return false;
    }
    // Half the row sum includes half of the (positive) diagonal. Leave
    // room for reduction roundoff and still use the dense validator below.
    const Vector row_sum = H.cwiseAbs().rowwise().sum();
    return ((diagonal - 0.5 * row_sum).array() > margin).all();
}

PreparedQuadraticProgram prepare_online_solver(ParametricQuadraticProgram& problem,
                                              QuadraticProgramOptions options) {
    validate_coefficients(problem);
    if (!strictly_diagonally_dominant(problem.H)) {
        double scale = 0.0;
        factor_hessian(problem.H, scale);
    }
    return PreparedQuadraticProgram(std::move(problem.H), std::move(problem.A), options);
}

double recover_affine_row(double offset, const Matrix& gain, Eigen::Index row,
                          const Vector& parameter) {
    int scale = std::numeric_limits<int>::min();
    for (Eigen::Index j = 0; j < parameter.size(); ++j) {
        if (gain(row, j) != 0.0 && parameter(j) != 0.0) {
            scale = std::max(scale, std::ilogb(gain(row, j)) + std::ilogb(parameter(j)) + 2);
        }
    }
    if (scale == std::numeric_limits<int>::min()) {
        return offset;
    }
    if (offset != 0.0) {
        scale = std::max(scale, std::ilogb(offset) + 1);
    }

    std::vector<double> partials;
    const auto accumulate = [&](double term) {
        std::size_t kept = 0;
        for (double part : partials) {
            if (std::abs(term) < std::abs(part)) {
                std::swap(term, part);
            }
            const double sum = term + part;
            const double remainder = part - (sum - term);
            if (remainder != 0.0) {
                partials[kept++] = remainder;
            }
            term = sum;
        }
        partials.resize(kept);
        if (term != 0.0) {
            partials.push_back(term);
        }
    };
    constexpr int no_scale = std::numeric_limits<int>::min();
    constexpr double smallest_normal = std::numeric_limits<double>::min();
    int previous_scale = no_scale;
    for (;;) {
        const double scaled_offset = std::scalbn(offset, -scale);
        const bool late_offset = offset != 0.0 && std::abs(scaled_offset) <= smallest_normal &&
                                 std::scalbn(scaled_offset, scale) != offset;
        if (!late_offset) {
            accumulate(scaled_offset);
        }
        int next_scale = no_scale;
        for (Eigen::Index j = 0; j < parameter.size(); ++j) {
            if (gain(row, j) == 0.0 || parameter(j) == 0.0) {
                continue;
            }
            int coefficient_exponent = 0, parameter_exponent = 0;
            const double a = std::frexp(gain(row, j), &coefficient_exponent);
            const double b = std::frexp(parameter(j), &parameter_exponent);
            const int exponent = coefficient_exponent + parameter_exponent;
            for (double part : detail::binary_fraction_products(a, b)) {
                if (part == 0.0 || (previous_scale != no_scale &&
                    std::abs(std::scalbn(part, exponent - previous_scale)) > smallest_normal)) {
                    continue;
                }
                const double scaled = std::scalbn(part, exponent - scale);
                if (std::abs(scaled) <= smallest_normal) {
                    next_scale = std::max(next_scale, std::ilogb(part) + exponent + 1);
                } else {
                    accumulate(scaled);
                }
            }
        }
        if (next_scale != no_scale) {
            // Only descend to smaller products when the entire larger band cancels exactly.
            // A nonempty expansion and unrepresented terms leave the result unresolved.
            if (!partials.empty()) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            previous_scale = scale;
            if (late_offset) {
                next_scale = std::max(next_scale, std::ilogb(offset) + 1);
            } else {
                offset = 0.0;
            }
            scale = next_scale;
            continue;
        }
        const double scaled_result = std::accumulate(partials.begin(), partials.end(), 0.0);
        const double result = std::scalbn(scaled_result, scale);
        if (scaled_result != 0.0 && result == 0.0) {
            // A rounded zero would lose the sign of a nonzero affine constraint bound.
            return std::numeric_limits<double>::quiet_NaN();
        }
        // A small offset may fit again after cancellation among large products.
        return late_offset ? result + offset : result;
    }
}

Vector row_gain_maximum(const Matrix& gain) {
    if (gain.size() == 0) {
        return {};
    }
    Vector maximum = gain.cwiseAbs().rowwise().maxCoeff();
    if (maximum.maxCoeff() == 0.0) {
        return {};
    }
    return maximum;
}

Vector evaluate_affine(const Vector& offset, const Matrix& gain, const Vector& gain_maximum,
                       const Vector& parameter, double parameter_maximum, bool* changed = nullptr) {
    if (gain_maximum.size() == 0 || parameter_maximum == 0.0) {
        return offset;
    }
    Vector result = offset + gain * parameter;
    const double terms = static_cast<double>(parameter.size());
    const double operations = 8.0 * (terms + 1.0);
    const double roundoff = operations * std::numeric_limits<double>::epsilon();
    const double dot_roundoff = roundoff * terms;
    const double underflow = operations * std::numeric_limits<double>::denorm_min();
    const double largest = std::numeric_limits<double>::max();
    // The slack covers both the offset and the sum of absolute product errors. The
    // prepared row maximum makes the common-case screening linear in the row count.
    const auto magnitude = result.array().abs();
    const double scaled_parameter = dot_roundoff * parameter_maximum;
    // Keep a tiny parameter from disappearing before multiplication by a large gain.
    const bool tiny_parameter = scaled_parameter < std::numeric_limits<double>::min();
    const auto dot_threshold = (tiny_parameter ? dot_roundoff : 1.0) *
                               ((tiny_parameter ? parameter_maximum : scaled_parameter) *
                                gain_maximum.array());
    const auto threshold = (roundoff * offset.array().abs()).max(dot_threshold)
                               .max(underflow);
    const auto trustworthy = (gain_maximum.array() == 0.0) ||
                             ((magnitude > threshold) && (magnitude <= largest));
    if (trustworthy.all()) {
        return result;
    }
    for (Eigen::Index i = 0; i < result.size(); ++i) {
        if (trustworthy(i)) {
            continue;
        }
        if (std::isfinite(result(i))) {
            // Tighten the estimate when the maxima come from different coordinates.
            double product_maximum = 0.0;
            for (Eigen::Index j = 0; j < parameter.size(); ++j) {
                product_maximum = std::max(product_maximum, std::abs(gain(i, j) * parameter(j)));
            }
            const double local_threshold =
                std::max({roundoff * std::abs(offset(i)), dot_roundoff * product_maximum, underflow});
            if (std::abs(result(i)) > local_threshold) {
                continue;
            }
        }
        const double recovered = recover_affine_row(offset(i), gain, i, parameter);
        if (changed && recovered != result(i)) {
            *changed = true;
        }
        result(i) = recovered;
    }
    return result;
}

Matrix affine_coefficients(const Vector& offset, const Matrix& gain) {
    Matrix coefficients(gain.rows(), gain.cols() + 1);
    coefficients.col(0) = offset;
    coefficients.rightCols(gain.cols()) = gain;
    return coefficients;
}

Vector normalize_whitened_normals(Matrix& normals) {
    Vector scales(normals.cols());
    for (Eigen::Index row = 0; row < normals.cols(); ++row) {
        const double scale = normals.col(row).cwiseAbs().maxCoeff();
        scales(row) = scale;
        if (scale != 0.0) {
            normals.col(row) =
                normals.col(row).unaryExpr([scale](double value) { return value / scale; });
        }
    }
    return scales;
}

Matrix project_active_equalities(const Matrix& factor, const Eigen::ColPivHouseholderQR<Matrix>& qr,
                                 const Matrix& rhs, Matrix& primal) {
    const Eigen::Index size = rhs.rows();
    const Matrix R = qr.matrixR().topLeftCorner(size, size).triangularView<Eigen::Upper>();
    // If U*Pi = Q*R, equality constraints give R^T*w = Pi^T*rhs,
    // and stationarity gives the normalized multipliers -Pi*R^-1*w.
    const Matrix coordinates = R.transpose().triangularView<Eigen::Lower>().solve(
        qr.colsPermutation().transpose() * rhs);
    Matrix correction = Matrix::Zero(primal.rows(), primal.cols());
    correction.topRows(size) = coordinates;
    primal += factor.transpose().triangularView<Eigen::Upper>().solve(qr.householderQ() * correction);
    return -(qr.colsPermutation() * R.triangularView<Eigen::Upper>().solve(coordinates));
}

// Step to the next combination of the same size, in lexicographic order.
bool next_active_set(std::vector<Eigen::Index>& active, Eigen::Index rows) {
    const Eigen::Index size = static_cast<Eigen::Index>(active.size());
    for (Eigen::Index i = size; i > 0; --i) {
        const auto index = static_cast<std::size_t>(i - 1);
        if (active[index] < rows - size + i - 1) {
            ++active[index];
            for (std::size_t j = index + 1; j < active.size(); ++j) {
                active[j] = active[j - 1] + 1;
            }
            return true;
        }
    }
    return false;
}

bool within_tolerance(double error, double a, double b, double tolerance, double scale = 1.0) {
    return error <= tolerance * std::max({scale, std::abs(a), std::abs(b)});
}

} // namespace

PreparedParametricQuadraticProgram::PreparedParametricQuadraticProgram(
    ParametricQuadraticProgram problem, QuadraticProgramOptions options)
    : solver_(prepare_online_solver(problem, options)), g_(std::move(problem.g)),
      G_(std::move(problem.G)), b_(std::move(problem.b)), B_(std::move(problem.B)),
      lower_(Vector::Constant(b_.size(), -std::numeric_limits<double>::infinity())),
      linear_gain_maximum_(row_gain_maximum(G_)), bound_gain_maximum_(row_gain_maximum(B_)) {}

QuadraticProgramResult PreparedParametricQuadraticProgram::solve(const Vector& parameter,
                                                                const Vector& primal_warm_start) const {
    if (parameter.size() != G_.cols() || !parameter.allFinite()) {
        throw std::invalid_argument("Invalid quadratic program parameter");
    }
    if ((primal_warm_start.size() != 0 && primal_warm_start.size() != g_.size()) ||
        !primal_warm_start.allFinite()) {
        throw std::invalid_argument("Invalid quadratic program primal warm start");
    }
    const double parameter_maximum = parameter.size() == 0 ? 0.0 : parameter.cwiseAbs().maxCoeff();
    const Vector linear = evaluate_affine(g_, G_, linear_gain_maximum_, parameter, parameter_maximum);
    const Vector upper = evaluate_affine(b_, B_, bound_gain_maximum_, parameter, parameter_maximum);
    if (!linear.allFinite() || !upper.allFinite()) {
        const double infinity = std::numeric_limits<double>::infinity();
        Vector initial = primal_warm_start.size() == 0 ? Vector::Zero(g_.size()).eval()
                                                       : primal_warm_start;
        return {std::move(initial), Vector::Zero(b_.size()), NumericalStatus::numerical_failure,
                0, infinity, infinity};
    }
    return solver_.solve(linear, lower_, upper, primal_warm_start);
}

ExplicitParametricQuadraticProgram::ExplicitParametricQuadraticProgram(
    ParametricQuadraticProgram problem, ParametricQuadraticProgramOptions options)
    : problem_(std::move(problem)), options_(options) {
    const auto& [H, g, G, constraints, b, B] = problem_;
    const Matrix& A = constraints;
    const Eigen::Index n = H.rows();
    const Eigen::Index m = A.rows();
    const Eigen::Index p = G.cols();
    validate_coefficients(problem_);
    if (options_.max_active_sets == 0 || !valid_tolerance(options_.rank_tolerance) ||
        !valid_tolerance(options_.feasibility_tolerance)) {
        throw std::invalid_argument("Invalid parametric quadratic program options");
    }

    linear_gain_maximum_ = row_gain_maximum(G);
    bound_gain_maximum_ = row_gain_maximum(B);

    const Eigen::LLT<Matrix> factorization = factor_hessian(problem_.H, hessian_scale_);
    const double scale = hessian_scale_;
    hessian_factor_ = std::sqrt(scale) * factorization.matrixL().toDenseMatrix();
    const Matrix& L = hessian_factor_;
    const auto lower = L.triangularView<Eigen::Lower>();
    const auto upper = L.transpose().triangularView<Eigen::Upper>();
    const Matrix linear = affine_coefficients(g, G);
    const Matrix bounds = affine_coefficients(b, B);
    constraint_scales_.resize(m);
    for (Eigen::Index row = 0; row < m; ++row) {
        double row_scale = A.row(row).cwiseAbs().maxCoeff();
        if (row_scale == 0.0) {
            zero_constraint_rows_.push_back(row);
            row_scale = bounds.row(row).cwiseAbs().maxCoeff();
        }
        constraint_scales_(row) = row_scale == 0.0 ? 1.0 : row_scale;
    }

    const Matrix unconstrained = upper.solve(lower.solve(-linear));
    if (!unconstrained.allFinite()) {
        preparation_status_ = NumericalStatus::numerical_failure;
        return;
    }

    // Whiten the constraint normals with L^-1 and normalize each nonzero normal
    // before comparing its rank with the other normals.
    Matrix normals = lower.solve(A.transpose());
    if (!normals.allFinite()) {
        preparation_status_ = NumericalStatus::numerical_failure;
        return;
    }
    const Vector normal_scales = normalize_whitened_normals(normals);

    const auto prepare_region = [&](const std::vector<Eigen::Index>& active) {
        const Eigen::Index size = static_cast<Eigen::Index>(active.size());
        Eigen::ColPivHouseholderQR<Matrix> qr;
        if (size > 0) {
            for (const Eigen::Index row : active) {
                if (normal_scales(row) == 0.0) {
                    if (A.row(row).cwiseAbs().maxCoeff() != 0.0) {
                        preparation_status_ = NumericalStatus::numerical_failure;
                    }
                    return;
                }
            }
            Matrix selected(n, size);
            for (Eigen::Index i = 0; i < size; ++i) {
                selected.col(i) = normals.col(active[static_cast<std::size_t>(i)]);
            }
            qr.compute(selected);
            qr.setThreshold(options_.rank_tolerance);
            if (qr.rank() != size) {
                Matrix active_rows(size, n);
                for (Eigen::Index i = 0; i < size; ++i) {
                    active_rows.row(i) = A.row(active[static_cast<std::size_t>(i)]);
                }
                // Exact parallel or duplicate rows can be dropped. A subset
                // whose rank depends on the cutoff leaves coverage uncertain.
                Eigen::FullPivLU<Matrix> algebraic(active_rows);
                algebraic.setThreshold(0.0);
                if (algebraic.rank() == size && preparation_status_ == NumericalStatus::success) {
                    preparation_status_ = NumericalStatus::tolerance_not_met;
                }
                return;
            }
        }

        Matrix primal = unconstrained;
        Matrix multipliers = Matrix::Zero(m, p + 1);
        if (size > 0) {
            Matrix rhs(size, p + 1);
            for (Eigen::Index i = 0; i < size; ++i) {
                const Eigen::Index row = active[static_cast<std::size_t>(i)];
                rhs.row(i) = (bounds.row(row) - A.row(row) * unconstrained) / normal_scales(row);
            }
            const Matrix scaled_multipliers = project_active_equalities(L, qr, rhs, primal);
            for (Eigen::Index i = 0; i < size; ++i) {
                const Eigen::Index row = active[static_cast<std::size_t>(i)];
                multipliers.row(row) = scaled_multipliers.row(i) / normal_scales(row);
            }
        }

        Matrix inequalities(m, p + 1);
        Eigen::Index active_index = 0;
        for (Eigen::Index row = 0; row < m; ++row) {
            const double row_scale = constraint_scales_(row);
            if (active_index < size && row == active[static_cast<std::size_t>(active_index)]) {
                inequalities.row(row) = multipliers.row(row).unaryExpr(
                    [row_scale, scale](double value) { return -(value * row_scale) / scale; });
                ++active_index;
            } else {
                inequalities.row(row) =
                    (A.row(row) * primal - bounds.row(row)).unaryExpr([row_scale](double value) {
                        return value / row_scale;
                    });
            }
        }
        if (!primal.allFinite() || !multipliers.allFinite() || !inequalities.allFinite()) {
            preparation_status_ = NumericalStatus::numerical_failure;
            return;
        }
        if (p <= 1) {
            const double infinity = std::numeric_limits<double>::infinity();
            double domain_lower = -infinity;
            double domain_upper = infinity;
            for (Eigen::Index row = 0; row < m; ++row) {
                const double bound = -inequalities(row, 0);
                const double coefficient = p == 1 ? inequalities(row, 1) : 0.;
                if (coefficient == 0.) {
                    if (!within_tolerance(-bound, 0., bound, options_.feasibility_tolerance)) {
                        return;
                    }
                    continue;
                }
                // Conservative scalar envelope for the relative halfspace test.
                // If d = lhs - bound > 0, max(1, |lhs|, |bound|) <= max(1, |bound|) + d.
                const double tolerance = options_.feasibility_tolerance;
                const double allowance =
                    (tolerance / (1. - tolerance)) * std::max(1., std::abs(bound));
                const double threshold = std::nextafter(bound + allowance, infinity) / coefficient;
                if (coefficient > 0.) {
                    domain_upper = std::min(domain_upper, std::nextafter(threshold, infinity));
                } else {
                    domain_lower = std::max(domain_lower, std::nextafter(threshold, -infinity));
                }
            }
            if (domain_lower > domain_upper) {
                return;
            }
            if (p == 1) {
                scalar_domains_.emplace_back(domain_lower, domain_upper);
            }
        }
        regions_.push_back({inequalities.rightCols(p), -inequalities.col(0), primal.col(0),
                            primal.rightCols(p), multipliers.col(0), multipliers.rightCols(p),
                            active});
    };

    for (Eigen::Index size = 0; size <= std::min(n, m); ++size) {
        std::vector<Eigen::Index> active(static_cast<std::size_t>(size));
        std::iota(active.begin(), active.end(), Eigen::Index{0});
        do {
            if (active_sets_examined_ == options_.max_active_sets) {
                preparation_status_ = NumericalStatus::max_iterations;
                prepare_axis_screen();
                return;
            }
            ++active_sets_examined_;
            prepare_region(active);
        } while (next_active_set(active, m));
    }
    prepare_axis_screen();
}

void ExplicitParametricQuadraticProgram::prepare_axis_screen() {
    const Eigen::Index dimension = problem_.G.cols();
    if (dimension < 2 || regions_.size() < 16 || problem_.A.rows() == 0) {
        return;
    }
    std::vector<bool> parameter_only(static_cast<std::size_t>(problem_.A.rows()));
    for (Eigen::Index row : zero_constraint_rows_) {
        parameter_only[static_cast<std::size_t>(row)] = true;
    }
    double largest_coefficient = 0.0;
    axis_offsets_.reserve(regions_.size() + 1);
    for (std::size_t i = 0; i < regions_.size(); ++i) {
        const auto& region = regions_[i];
        const auto& matrix = region.parameter_matrix;
        largest_coefficient = std::max(largest_coefficient, matrix.cwiseAbs().maxCoeff());
        axis_offsets_.push_back(region_axis_probes_.size());
        for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
            const bool shared = parameter_only[static_cast<std::size_t>(row)];
            if (shared && i != 0) {
                continue;
            }
            Eigen::Index axis = -1;
            for (Eigen::Index j = 0; j < dimension; ++j) {
                if (matrix(row, j) != 0.0) {
                    if (axis != -1) {
                        axis = -1;
                        break;
                    }
                    axis = j;
                }
            }
            if (axis >= 0) {
                const AxisProbe probe{axis, matrix(row, axis), region.parameter_upper(row)};
                if (shared) {
                    // Normalization can round away small coefficients. A shared
                    // sign check must use a genuinely single-coordinate input.
                    if ((problem_.B.row(row).array() != 0.0).count() == 1) {
                        shared_axis_probes_.push_back({probe, row});
                    }
                } else {
                    region_axis_probes_.push_back(probe);
                }
            }
        }
    }
    if (region_axis_probes_.empty()) {
        std::vector<std::size_t>{}.swap(axis_offsets_);
    } else {
        axis_offsets_.push_back(region_axis_probes_.size());
    }
    if (largest_coefficient > 0.0) {
        // Bound the sum of absolute products for every row, with headroom
        // for exponent bin endpoints and floating-point rounding in GEMV.
        safe_parameter_exponent_ = std::numeric_limits<double>::max_exponent - 4 -
                                   std::ilogb(largest_coefficient) -
                                   std::ilogb(static_cast<double>(dimension));
    }
    if (!shared_axis_probes_.empty()) {
        const auto magnitude = [](const Vector& coefficients) {
            return coefficients.size() == 0 ? 0.0 : coefficients.cwiseAbs().maxCoeff();
        };
        // The shared rejection can avoid forming q and b only when their original
        // affine evaluations also have room to remain finite.
        const double offset = std::max(magnitude(problem_.g), magnitude(problem_.b));
        if (offset <= 0.25 * std::numeric_limits<double>::max()) {
            const double gain = std::max(magnitude(linear_gain_maximum_), magnitude(bound_gain_maximum_));
            safe_affine_exponent_ = gain == 0.0 ? std::numeric_limits<int>::max()
                : std::numeric_limits<double>::max_exponent - 4 - std::ilogb(gain)
                      - std::ilogb(static_cast<double>(dimension));
        }
    }
}

NumericalStatus ExplicitParametricQuadraticProgram::verify_candidate(
    const ParametricQuadraticRegion& region, const Vector& linear, const Vector& bounds,
    const Vector& primal, Vector& multipliers) const {
    if (!primal.allFinite() || !multipliers.allFinite()) {
        return NumericalStatus::numerical_failure;
    }
    // A region filter may provisionally admit a slightly negative multiplier.
    // Certify stationarity with a dual that is actually in the upper-bound cone,
    // rather than using negative duals to cancel the objective gradient.
    multipliers = multipliers.cwiseMax(0.0);
    const Vector az = problem_.A * primal;
    const Vector hz = problem_.H * primal;
    const Vector aty = problem_.A.transpose() * multipliers;
    const Vector stationarity = hz + linear + aty;
    if (!az.allFinite() || !hz.allFinite() || !aty.allFinite() || !stationarity.allFinite()) {
        return NumericalStatus::numerical_failure;
    }

    const double tolerance = options_.feasibility_tolerance;
    bool valid = true;
    for (Eigen::Index row = 0; row < az.size(); ++row) {
        const double scale = constraint_scales_(row);
        valid &= within_tolerance(az(row) - bounds(row), az(row), bounds(row), tolerance, scale);
    }
    for (const Eigen::Index row : region.active_constraints) {
        valid &= within_tolerance(std::abs(az(row) - bounds(row)), az(row), bounds(row), tolerance,
                                  constraint_scales_(row));
    }
    // Use this coordinate's curvature as the objective-scale floor. A large
    // unrelated Hessian entry must not hide a missing force in a weak direction.
    for (Eigen::Index j = 0; j < stationarity.size(); ++j) {
        valid &= within_tolerance(std::abs(stationarity(j)),
                                  std::max(std::abs(hz(j)), std::abs(aty(j))), linear(j), tolerance,
                                  problem_.H(j, j));
    }
    return valid ? NumericalStatus::success : NumericalStatus::tolerance_not_met;
}

ParametricQuadraticEvaluation ExplicitParametricQuadraticProgram::evaluate_recovered(
    const Vector& linear, const Vector& bounds, const CandidateVerifier& verifier) const {
    // Whiten once for the exceptional query. Applying the same active-set projection
    // to the recovered data avoids cancellation in precomputed halfspaces and laws.
    const Matrix& factor = hessian_factor_;
    const auto lower = factor.triangularView<Eigen::Lower>();
    const auto upper = factor.transpose().triangularView<Eigen::Upper>();
    const Vector unconstrained = upper.solve(lower.solve(-linear));
    Matrix normals = lower.solve(problem_.A.transpose());
    if (!unconstrained.allFinite() || !normals.allFinite()) {
        return {{}, {}, NumericalStatus::numerical_failure, std::nullopt};
    }
    const Vector normal_scales = normalize_whitened_normals(normals);

    bool arithmetic_failure = false;
    for (std::size_t i = 0; i < regions_.size(); ++i) {
        const auto& region = regions_[i];
        const auto& active = region.active_constraints;
        const auto count = static_cast<Eigen::Index>(active.size());
        Matrix primal = unconstrained;
        Vector multipliers = Vector::Zero(bounds.size());
        if (count != 0) {
            Matrix selected(linear.size(), count);
            Matrix rhs(count, 1);
            for (Eigen::Index j = 0; j < count; ++j) {
                const Eigen::Index row = active[static_cast<std::size_t>(j)];
                selected.col(j) = normals.col(row);
                rhs(j, 0) = (bounds(row) - problem_.A.row(row).dot(unconstrained)) / normal_scales(row);
            }
            if (!rhs.allFinite()) {
                arithmetic_failure = true;
                continue;
            }
            auto qr = selected.colPivHouseholderQr();
            qr.setThreshold(options_.rank_tolerance);
            if (qr.rank() != count) {
                arithmetic_failure = true;
                continue;
            }
            const Matrix projected = project_active_equalities(factor, qr, rhs, primal);
            for (Eigen::Index j = 0; j < count; ++j) {
                const Eigen::Index row = active[static_cast<std::size_t>(j)];
                multipliers(row) = projected(j, 0) / normal_scales(row);
            }
        }
        auto status = verify_candidate(region, linear, bounds, primal.col(0), multipliers);
        if (status == NumericalStatus::success && verifier) {
            status = verifier(primal.col(0));
        }
        if (status == NumericalStatus::success) {
            return {primal.col(0), std::move(multipliers), status, i};
        }
        arithmetic_failure |= status == NumericalStatus::numerical_failure;
    }
    const auto status = arithmetic_failure ? NumericalStatus::numerical_failure
                        : preparation_status_ == NumericalStatus::success
                            ? NumericalStatus::tolerance_not_met
                            : preparation_status_;
    return {{}, {}, status, std::nullopt};
}

ParametricQuadraticEvaluation ExplicitParametricQuadraticProgram::evaluate(
    const Vector& parameter) const {
    return evaluate_with_verifier(parameter, {});
}

ParametricQuadraticEvaluation ExplicitParametricQuadraticProgram::evaluate_with_verifier(
    const Vector& parameter, const CandidateVerifier& verifier) const {
    if (parameter.size() != problem_.G.cols() || !parameter.allFinite()) {
        throw std::invalid_argument("Invalid quadratic program parameter");
    }
    const auto& [H, g, G, A, b, B] = problem_;
    const double magnitude = parameter.size() == 0 ? 0.0 : parameter.cwiseAbs().maxCoeff();
    const double tolerance = options_.feasibility_tolerance;
    const bool has_screen = !shared_axis_probes_.empty() || !axis_offsets_.empty();
    const int exponent = has_screen && magnitude != 0.0 ? std::ilogb(magnitude)
                                                       : std::numeric_limits<int>::min();
    const bool screen = has_screen && exponent <= safe_parameter_exponent_;
    const auto rejects = [&](const AxisProbe& probe) {
        const double lhs = probe.coefficient * parameter(probe.axis);
        return !within_tolerance(lhs - probe.upper, lhs, probe.upper, tolerance);
    };
    const auto no_match = [&] {
        const auto status = preparation_status_ == NumericalStatus::success
                                ? NumericalStatus::infeasible
                                : preparation_status_;
        return ParametricQuadraticEvaluation{{}, {}, status, std::nullopt};
    };
    if (screen && exponent <= safe_affine_exponent_) {
        for (const auto& shared : shared_axis_probes_) {
            const auto& probe = shared.constraint;
            if (rejects(probe)) {
                const double product = B(shared.row, probe.axis) * parameter(probe.axis);
                const double offset = b(shared.row);
                const double floor = 8.0 * std::numeric_limits<double>::denorm_min();
                const double margin = 8.0 * std::numeric_limits<double>::epsilon() *
                                      std::max(std::abs(product), std::abs(offset));
                if (product + offset < -std::max(margin, floor)) {
                    return no_match();
                }
            }
        }
    }
    bool affine_changed = false;
    Vector linear_workspace, bounds_workspace;
    const Vector& linear = linear_gain_maximum_.size() == 0 || magnitude == 0.0
                               ? g : (linear_workspace = evaluate_affine(g, G, linear_gain_maximum_,
                                                                        parameter, magnitude,
                                                                        &affine_changed));
    const Vector& bounds = bound_gain_maximum_.size() == 0 || magnitude == 0.0
                               ? b : (bounds_workspace = evaluate_affine(b, B, bound_gain_maximum_,
                                                                        parameter, magnitude,
                                                                        &affine_changed));
    if (!linear.allFinite() || !bounds.allFinite()) {
        return {{}, {}, NumericalStatus::numerical_failure, std::nullopt};
    }

    const bool infeasible_zero_row = std::any_of(zero_constraint_rows_.begin(),
                                                zero_constraint_rows_.end(),
                                                [&](Eigen::Index row) { return bounds(row) < 0.0; });
    std::optional<NumericalStatus> recovered_failure;
    if (affine_changed && !infeasible_zero_row) {
        auto recovered = evaluate_recovered(linear, bounds, verifier);
        if (recovered.status == NumericalStatus::success ||
            recovered.status == NumericalStatus::numerical_failure) {
            return recovered;
        }
        // No corrected candidate was verified. The usual search still checks
        // whether an overflowing stored region should determine the status.
        recovered_failure = recovered.status;
    }
    if (screen && infeasible_zero_row &&
        std::any_of(shared_axis_probes_.begin(), shared_axis_probes_.end(),
                    [&](const SharedAxisProbe& probe) { return rejects(probe.constraint); })) {
        return no_match();
    }

    bool arithmetic_failure = false;
    bool failed_kkt = false;
    const bool screen_regions = screen && !axis_offsets_.empty();
    Vector region_lhs(A.rows());
    for (std::size_t i = 0; i < regions_.size(); ++i) {
        if (parameter.size() == 1 &&
            (parameter(0) < scalar_domains_[i].first || parameter(0) > scalar_domains_[i].second)) {
            continue;
        }
        if (screen_regions &&
            std::any_of(region_axis_probes_.begin() + axis_offsets_[i],
                        region_axis_probes_.begin() + axis_offsets_[i + 1], rejects)) {
            continue;
        }
        const auto& region = regions_[i];
        region_lhs.noalias() = region.parameter_matrix * parameter;
        bool contains_parameter = true;
        for (Eigen::Index row = 0; row < region_lhs.size(); ++row) {
            const double lhs = region_lhs(row);
            if (!std::isfinite(lhs)) {
                arithmetic_failure = true;
                contains_parameter = false;
                break;
            }
            const double rhs = region.parameter_upper(row);
            if (!within_tolerance(lhs - rhs, lhs, rhs, tolerance)) {
                // A later nonfinite row still affects the status when no region verifies.
                arithmetic_failure = arithmetic_failure ||
                                     !region_lhs.tail(region_lhs.size() - row - 1).allFinite();
                contains_parameter = false;
                break;
            }
        }
        if (!contains_parameter) {
            continue;
        }

        Vector primal = region.primal_offset + region.primal_gain * parameter;
        Vector multipliers = region.multiplier_offset + region.multiplier_gain * parameter;
        auto status = verify_candidate(region, linear, bounds, primal, multipliers);
        if (status == NumericalStatus::success && !infeasible_zero_row && verifier) {
            status = verifier(primal);
        }
        if (status == NumericalStatus::success && !infeasible_zero_row) {
            return {std::move(primal), std::move(multipliers), NumericalStatus::success, i};
        }
        arithmetic_failure |= status == NumericalStatus::numerical_failure;
        failed_kkt |= status == NumericalStatus::tolerance_not_met;
    }

    NumericalStatus status = preparation_status_;
    if (arithmetic_failure) {
        status = NumericalStatus::numerical_failure;
    } else if (recovered_failure) {
        status = *recovered_failure;
    } else if (status == NumericalStatus::success) {
        status = failed_kkt && !infeasible_zero_row ? NumericalStatus::tolerance_not_met
                                                    : NumericalStatus::infeasible;
    }
    return {{}, {}, status, std::nullopt};
}

} // namespace control_library

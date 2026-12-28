#include <control_library/semidefinite_program.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {

struct Factor {
    double scale{};
    Eigen::LLT<Matrix> llt;
    double log_determinant{};
};

Factor factor_positive(const Matrix& value) {
    Factor result;
    result.scale = value.cwiseAbs().maxCoeff();
    if (!(result.scale > 0.0) || !std::isfinite(result.scale))
        throw std::runtime_error("LMI block is not strictly positive definite");
    result.llt.compute(value / result.scale);
    if (result.llt.info() != Eigen::Success)
        throw std::runtime_error("LMI block is not strictly positive definite");
    // Only the factor diagonal is needed; do not materialize L twice per trial.
    const auto diagonal = result.llt.matrixLLT().diagonal();
    if (!(diagonal.array() > 0.0).all())
        throw std::runtime_error("LMI block is not strictly positive definite");
    result.log_determinant =
        value.rows() * std::log(result.scale) + 2.0 * diagonal.array().log().sum();
    return result;
}

Matrix evaluate(const SemidefiniteBlock& block, const Vector& x) {
    Matrix f = block.constant;
    for (Eigen::Index j = 0; j < x.size(); ++j)
        f.noalias() += x(j) * block.coefficients[static_cast<std::size_t>(j)];
    return f;
}

struct BarrierEval {
    double value{};
    Vector gradient;
    Matrix hessian;
};

void accumulate_trace_derivatives(const SemidefiniteBlock& block, const Factor& factor,
                                  BarrierEval& out) {
    const Eigen::Index n = out.gradient.size();
    std::vector<Matrix> inverse_times_a;
    inverse_times_a.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index j = 0; j < n; ++j) {
        Matrix z = factor.llt.solve(block.coefficients[static_cast<std::size_t>(j)] /
                                    factor.scale);
        out.gradient(j) -= z.trace();
        inverse_times_a.push_back(std::move(z));
    }
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index k = 0; k <= j; ++k) {
            out.hessian(j, k) += inverse_times_a[static_cast<std::size_t>(j)]
                .cwiseProduct(inverse_times_a[static_cast<std::size_t>(k)].transpose()).sum();
        }
    }
}

bool accumulate_gram_derivatives(const SemidefiniteBlock& block, const Factor& factor,
                                 BarrierEval& out) {
    const Eigen::Index n = out.gradient.size();
    const Eigen::Index m = block.constant.rows();
    Matrix packed(m + m * (m - 1) / 2, n), whitened(m, m);
    Vector gradient = out.gradient;
    const auto lower = factor.llt.matrixL();
    const auto upper = factor.llt.matrixU();
    const double off_diagonal_weight = std::sqrt(2.0);
    for (Eigen::Index j = 0; j < n; ++j) {
        // Whiten in the LMI's Cholesky coordinates. The trace is preserved
        // and the symmetric coefficients have a Frobenius Gram Hessian.
        whitened = block.coefficients[static_cast<std::size_t>(j)] / factor.scale;
        lower.solveInPlace(whitened);
        upper.solveInPlace<Eigen::OnTheRight>(whitened);
        if (!whitened.allFinite()) {
            return false;
        }
        gradient(j) -= whitened.trace();
        auto column = packed.col(j);
        column.head(m) = whitened.diagonal();
        Eigen::Index entry = m;
        for (Eigen::Index k = 0; k < m; ++k) {
            for (Eigen::Index i = k + 1; i < m; ++i) {
                column(entry++) = off_diagonal_weight *
                                  (0.5 * whitened(i, k) + 0.5 * whitened(k, i));
            }
        }
    }
    if (!gradient.allFinite() || !packed.allFinite()) {
        return false;
    }
    Matrix hessian = out.hessian;
    hessian.selfadjointView<Eigen::Lower>().rankUpdate(packed.transpose());
    if (!hessian.allFinite()) {
        return false;
    }
    out.gradient.swap(gradient);
    out.hessian.swap(hessian);
    return true;
}

bool evaluate_barrier(const SemidefiniteProgram& p, const Vector& x, double t, BarrierEval& out,
                      const std::vector<bool>& gram_blocks, bool derivatives) {
    const Eigen::Index n = x.size();
    out.value = t * p.objective.dot(x);
    if (derivatives) {
        out.gradient = t * p.objective;
        out.hessian = Matrix::Zero(n, n);
    }
    try {
        for (std::size_t i = 0; i < p.blocks.size(); ++i) {
            const auto& block = p.blocks[i];
            const Matrix f = evaluate(block, x);
            const Factor factor = factor_positive(f);
            out.value -= factor.log_determinant;
            if (derivatives && (!gram_blocks[i] || !accumulate_gram_derivatives(block, factor, out))) {
                accumulate_trace_derivatives(block, factor, out);
            }
        }
    } catch (...) {
        return false;
    }
    if (derivatives) {
        for (Eigen::Index j = 1; j < n; ++j) {
            out.hessian.col(j).head(j) = out.hessian.row(j).head(j).transpose();
        }
    }
    return std::isfinite(out.value) &&
           (!derivatives || (out.gradient.allFinite() && out.hessian.allFinite()));
}

std::vector<bool> validate(const SemidefiniteProgram& p, const Vector& initial,
                           const SemidefiniteProgramOptions& o) {
    const Eigen::Index n = p.objective.size();
    if (n < 1 || !p.objective.allFinite() || initial.size() != n || !initial.allFinite() ||
        p.blocks.empty())
        throw std::invalid_argument(
            "SDP objective, strict initial point, or LMI blocks are invalid");
    if (!(o.initial_barrier_parameter > 0) || !std::isfinite(o.initial_barrier_parameter) ||
        !(o.barrier_growth > 1) || !std::isfinite(o.barrier_growth) ||
        !(o.duality_gap_tolerance > 0) || !std::isfinite(o.duality_gap_tolerance) ||
        !(o.newton_decrement_tolerance > 0) || !std::isfinite(o.newton_decrement_tolerance) ||
        o.max_newton_iterations < 1 || o.max_outer_iterations < 1)
        throw std::invalid_argument("Invalid SDP solver options");
    std::vector<bool> gram_blocks;
    gram_blocks.reserve(p.blocks.size());
    for (const auto& block : p.blocks) {
        const Eigen::Index m = block.constant.rows();
        if (m < 1 || block.constant.cols() != m || !block.constant.allFinite() ||
            static_cast<Eigen::Index>(block.coefficients.size()) != n)
            throw std::invalid_argument("LMI block has invalid dimensions or data");
        const double scale = std::max(1.0, block.constant.cwiseAbs().maxCoeff());
        if (((block.constant - block.constant.transpose()) / scale).cwiseAbs().maxCoeff() > 1e-12)
            throw std::invalid_argument("LMI matrices must be symmetric");
        bool use_gram = n >= 8 && m >= 4;
        for (const auto& a : block.coefficients) {
            if (a.rows() != m || a.cols() != m || !a.allFinite() ||
                ((a - a.transpose()) / std::max(1.0, a.cwiseAbs().maxCoeff()))
                        .cwiseAbs()
                        .maxCoeff() > 1e-12)
                throw std::invalid_argument(
                    "LMI coefficient matrices must be finite, symmetric and dimensionally valid");
            use_gram = use_gram && (a.array() == a.transpose().array()).all();
        }
        gram_blocks.push_back(use_gram);
    }
    for (const auto& block : p.blocks) {
        const Matrix f = evaluate(block, initial);
        try {
            (void)factor_positive(f);
        } catch (...) {
            throw std::invalid_argument(
                "strict_initial must make every LMI block positive definite");
        }
    }
    return gram_blocks;
}

} // namespace

SemidefiniteProgramResult solve_semidefinite_program(const SemidefiniteProgram& problem,
                                                     const Vector& strict_initial,
                                                     const SemidefiniteProgramOptions& options) {
    const auto gram_blocks = validate(problem, strict_initial, options);
    SemidefiniteProgramResult result;
    result.solution = strict_initial;
    Eigen::Index barrier_degree = 0;
    for (const auto& block : problem.blocks)
        barrier_degree += block.constant.rows();
    double t = options.initial_barrier_parameter;
    int total_iterations = 0;

    for (int outer = 0; outer < options.max_outer_iterations; ++outer) {
        result.barrier_gap_bound = std::numeric_limits<double>::infinity();
        bool centered = false;
        // After the final allowed update, evaluate its decrement once without
        // counting an extra iteration or taking another step.
        for (int inner = 0;; ++inner) {
            result.centrality_residual = std::numeric_limits<double>::infinity();
            BarrierEval current;
            if (!evaluate_barrier(problem, result.solution, t, current, gram_blocks, true)) {
                result.status = NumericalStatus::numerical_failure;
                result.message = "Barrier evaluation failed at a non-interior iterate";
                break;
            }
            if (!(current.hessian.diagonal().array() > 0.0).all()) {
                result.status = NumericalStatus::numerical_failure;
                result.message = "Barrier Hessian is not positive definite in all variables";
                break;
            }
            const Vector diagonal_scale = current.hessian.diagonal().array().sqrt().inverse();
            Matrix scaled_hessian =
                diagonal_scale.asDiagonal() * current.hessian * diagonal_scale.asDiagonal();
            Vector scaled_gradient = diagonal_scale.asDiagonal() * current.gradient;
            Vector scaled_step;
            bool solved_with_ldlt = false;
            const Eigen::LDLT<Matrix> ldlt(scaled_hessian);
            if (ldlt.info() == Eigen::Success && ldlt.isPositive() && ldlt.rcond() > 1e-8) {
                const Vector candidate = ldlt.solve(scaled_gradient);
                if (candidate.allFinite()) {
                    const double residual_scale = scaled_hessian.norm() * candidate.norm() +
                                                  scaled_gradient.norm();
                    const Vector linear_residual = scaled_hessian * candidate - scaled_gradient;
                    const double residual_tolerance =
                        256.0 * std::numeric_limits<double>::epsilon() *
                        static_cast<double>(scaled_hessian.rows()) * residual_scale;
                    if (std::isfinite(residual_scale) && residual_scale > 0.0 &&
                        std::isfinite(residual_tolerance) && linear_residual.allFinite() &&
                        linear_residual.norm() <= residual_tolerance) {
                        scaled_step = candidate;
                        solved_with_ldlt = true;
                    }
                }
            }
            if (!solved_with_ldlt) {
                Eigen::JacobiSVD<Matrix> svd(scaled_hessian,
                                             Eigen::ComputeThinU | Eigen::ComputeThinV);
                if (svd.info() != Eigen::Success ||
                    svd.singularValues().minCoeff() <=
                        1e-13 * svd.singularValues().maxCoeff()) {
                    result.status = NumericalStatus::numerical_failure;
                    result.message = "Scaled barrier Hessian is numerically singular";
                    break;
                }
                scaled_step = svd.solve(scaled_gradient);
            }
            Vector step = -(diagonal_scale.array() * scaled_step.array()).matrix();
            const double decrement_squared = -current.gradient.dot(step);
            if (!step.allFinite() || !(decrement_squared >= 0.0) ||
                !std::isfinite(decrement_squared)) {
                result.status = NumericalStatus::numerical_failure;
                result.message = "Newton direction is numerically invalid";
                break;
            }
            result.centrality_residual = std::sqrt(decrement_squared);
            if (inner == options.max_newton_iterations)
                break;
            ++total_iterations;
            if (0.5 * decrement_squared <= options.newton_decrement_tolerance) {
                centered = true;
                break;
            }
            double alpha = 1.0;
            bool accepted = false;
            for (int backtrack = 0; backtrack < 80; ++backtrack) {
                const Vector candidate = result.solution + alpha * step;
                BarrierEval trial;
                if (evaluate_barrier(problem, candidate, t, trial, gram_blocks, false) &&
                    trial.value <= current.value + 0.01 * alpha * current.gradient.dot(step)) {
                    result.solution = candidate;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) {
                result.status = NumericalStatus::numerical_failure;
                result.message =
                    "Backtracking could not find a positive-definite sufficient-decrease step";
                break;
            }
        }
        if (result.status == NumericalStatus::numerical_failure)
            break;
        if (!centered) {
            result.status = NumericalStatus::max_iterations;
            result.message = "Newton iteration budget exhausted before centering";
            break;
        }
        result.barrier_gap_bound = static_cast<double>(barrier_degree) / t;
        if (result.barrier_gap_bound <= options.duality_gap_tolerance)
            break;
        if (outer + 1 == options.max_outer_iterations) {
            result.status = NumericalStatus::max_iterations;
            result.message = "Outer barrier iteration budget exhausted";
            break;
        }
        t *= options.barrier_growth;
        if (!std::isfinite(t)) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Barrier parameter overflowed";
            break;
        }
    }
    result.iterations = total_iterations;
    result.objective = problem.objective.dot(result.solution);
    result.minimum_eigenvalue = std::numeric_limits<double>::infinity();
    for (const auto& block : problem.blocks) {
        const Eigen::SelfAdjointEigenSolver<Matrix> eig(evaluate(block, result.solution),
                                                        Eigen::EigenvaluesOnly);
        if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Final LMI margin could not be evaluated";
            return result;
        }
        result.minimum_eigenvalue =
            std::min(result.minimum_eigenvalue, eig.eigenvalues().minCoeff());
    }
    if (result.complete())
        result.message = "Converged to the requested log-det barrier gap";
    return result;
}

} // namespace control_library

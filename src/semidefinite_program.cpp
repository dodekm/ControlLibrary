#include <control_library/semidefinite_program.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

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
    // A mathematically zero Schur pivot can round slightly upward. Compare
    // each pivot against its own coordinate scale, not the largest diagonal:
    // changing the physical units of one signal must not by itself reject it.
    const double pivot_guard =
        std::sqrt(static_cast<double>(value.rows()) * std::numeric_limits<double>::epsilon());
    for (Eigen::Index i = 0; i < value.rows(); ++i) {
        const double reference = std::sqrt(value(i, i) / result.scale);
        if (!(diagonal(i) > pivot_guard * reference))
            throw std::runtime_error("LMI block is not numerically strictly positive definite");
    }
    result.log_determinant =
        value.rows() * std::log(result.scale) + 2.0 * diagonal.array().log().sum();
    return result;
}

struct BlockPlan {
    bool gram{};
    bool symmetric{};
    double constant_peak{};
    Vector coefficient_peaks;
    Matrix cell_peak; // zero means no variable coefficient in the cell
    Eigen::Index scalar_term{-2}; // >=0: single variable, -1: constant, -2: general
};

struct AffineScreen {
    double factor{},floor{},peak{};
    explicit AffineScreen(const Vector& x) {
        const double count = static_cast<double>(x.size())+1.0;
        // The roundoff bound covers sign uncertainty. A wider cancellation
        // routing guard also retains useful relative accuracy of tiny slacks.
        // Neither changes the strict positive-definiteness tolerance.
        factor = std::max(0x1p-24,8.0*std::numeric_limits<double>::epsilon()*count);
        floor = 8.0*count*std::numeric_limits<double>::denorm_min();
        peak = x.cwiseAbs().maxCoeff();
    }
    double cutoff(double mass) const { return factor*mass+floor; }
};

// Reconstruct a risky cell from exact represented binary affine terms.
// A nonzero unrepresentable subnormal is unresolved, not a strict zero.
bool replay_affine_cell(const SemidefiniteBlock& block,const Vector& x,
                        Eigen::Index i,Eigen::Index j,double& value) {
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    const auto one = Sum::split(1.0);
    const double constant = block.constant(i,j);
    if (constant != 0.0) sum.add(Sum::split(constant),one,1.0,false);
    for (Eigen::Index k=0;k<x.size();++k) {
        const double coefficient=block.coefficients[static_cast<std::size_t>(k)](i,j);
        if (coefficient!=0.0&&x(k)!=0.0)
            sum.add(Sum::split(coefficient),Sum::split(x(k)),1.0,false);
    }
    Sum residual=sum;
    value=sum.finish();
    if (!std::isfinite(value)) return false;
    if (std::abs(value)<std::numeric_limits<double>::min()) {
        if (value!=0.0) residual.add(Sum::split(value),one,-1.0,false);
        if (residual.finish_scaled().fraction!=0.0) return false;
    }
    return true;
}

bool evaluate(const SemidefiniteBlock& block,const BlockPlan& plan,const Vector& x,
              const AffineScreen& screen,Matrix& f) {
    if (plan.scalar_term>=-1) {
        f=block.constant;
        if (plan.scalar_term<0) return true;
        const Eigen::Index k=plan.scalar_term;
        const double a=block.coefficients[static_cast<std::size_t>(k)](0,0);
        const double product=x(k)*a;
        const double ordinary=block.constant(0,0)+product;
        const double bound=std::abs(block.constant(0,0))+std::abs(product);
        f(0,0)=ordinary;
        if (std::isfinite(ordinary)&&std::abs(ordinary)>screen.cutoff(bound)) return true;
        // A single affine term has an exact fused product/sum. Subnormal
        // results still need the exact residual check used for general cells.
        const double corrected=std::fma(x(k),a,block.constant(0,0));
        if (!std::isfinite(corrected)) return false;
        if (std::abs(corrected)>=std::numeric_limits<double>::min()) {
            f(0,0)=corrected;
            return true;
        }
        if(a==0.0||x(k)==0.0) {f(0,0)=block.constant(0,0);return true;}
        return replay_affine_cell(block,x,0,0,f(0,0));
    }
    f=block.constant;
    for (Eigen::Index k=0;k<x.size();++k)
        f.noalias() += x(k)*block.coefficients[static_cast<std::size_t>(k)];

    // Keep ordinary vectorized affine assembly. The absolute-product bound
    // screens cancellation and underflow before Cholesky, not after a
    // rounded infeasible matrix has reached the barrier.
    const double mass=plan.constant_peak+x.cwiseAbs().dot(plan.coefficient_peaks);
    const double cutoff=screen.cutoff(mass);
    if (std::isfinite(cutoff)&&f.cwiseAbs().minCoeff()>cutoff&&f.allFinite())
        return true;
    for (Eigen::Index j=0;j<f.cols();++j)
        for (Eigen::Index i=plan.symmetric?j:0;i<f.rows();++i) {
            const double magnitude=std::abs(f(i,j));
            if (std::isfinite(magnitude)&&magnitude>cutoff) continue;
            const double coefficient_peak=plan.cell_peak(i,j);
            if (coefficient_peak==0.0) continue; // structurally constant, no rounding
            // A cheap cellwise bound excludes an unrelated large coefficient
            // before scanning its actual nonzero products.
            const double bound=std::abs(block.constant(i,j))+
                (coefficient_peak*screen.peak)*double(x.size());
            if (std::isfinite(magnitude)&&magnitude>screen.cutoff(bound)) continue;
            double local=std::abs(block.constant(i,j));
            bool active=false;
            for (Eigen::Index k=0;k<x.size();++k) {
                const double coefficient=block.coefficients[static_cast<std::size_t>(k)](i,j);
                if (coefficient!=0.0&&x(k)!=0.0) {
                    active=true;
                    local+=std::abs(coefficient)*std::abs(x(k));
                }
            }
            if (!std::isfinite(magnitude)||
                (active&&(!std::isfinite(local)||magnitude<=screen.cutoff(local)))) {
                if (!replay_affine_cell(block,x,i,j,f(i,j)))return false;
                if (plan.symmetric&&i!=j)f(j,i)=f(i,j);
            }
        }
    return f.allFinite();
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
                      const std::vector<BlockPlan>& plans, bool derivatives) {
    if (!x.allFinite()) return false;
    const AffineScreen screen(x);
    const Eigen::Index n = x.size();
    out.value = t * p.objective.dot(x);
    if (derivatives) {
        out.gradient = t * p.objective;
        out.hessian = Matrix::Zero(n, n);
    }
    try {
        for (std::size_t i = 0; i < p.blocks.size(); ++i) {
            const auto& block = p.blocks[i];
            Matrix f;
            if (!evaluate(block,plans[i],x,screen,f)) return false;
            const Factor factor = factor_positive(f);
            out.value -= factor.log_determinant;
            if (derivatives && (!plans[i].gram || !accumulate_gram_derivatives(block, factor, out))) {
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

std::vector<BlockPlan> validate(const SemidefiniteProgram& p, const Vector& initial,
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
    std::vector<BlockPlan> plans;
    plans.reserve(p.blocks.size());
    for (const auto& block : p.blocks) {
        const Eigen::Index m = block.constant.rows();
        if (m < 1 || block.constant.cols() != m || !block.constant.allFinite() ||
            static_cast<Eigen::Index>(block.coefficients.size()) != n)
            throw std::invalid_argument("LMI block has invalid dimensions or data");
        const double scale = std::max(1.0, block.constant.cwiseAbs().maxCoeff());
        if (((block.constant - block.constant.transpose()) / scale).cwiseAbs().maxCoeff() > 1e-12)
            throw std::invalid_argument("LMI matrices must be symmetric");
        BlockPlan plan;
        plan.gram=n>=8&&m>=4;
        plan.symmetric=(block.constant.array()==block.constant.transpose().array()).all();
        plan.constant_peak=block.constant.cwiseAbs().maxCoeff();
        plan.coefficient_peaks.resize(n);
        plan.cell_peak=Matrix::Zero(m,m);
        Eigen::Index j=0;
        if (m==1) plan.scalar_term=-1;
        for (const auto& a : block.coefficients) {
            if (a.rows() != m || a.cols() != m || !a.allFinite() ||
                ((a - a.transpose()) / std::max(1.0, a.cwiseAbs().maxCoeff()))
                        .cwiseAbs()
                        .maxCoeff() > 1e-12)
                throw std::invalid_argument(
                    "LMI coefficient matrices must be finite, symmetric and dimensionally valid");
            const bool symmetric=(a.array()==a.transpose().array()).all();
            plan.gram=plan.gram&&symmetric;
            plan.symmetric=plan.symmetric&&symmetric;
            const double peak=a.cwiseAbs().maxCoeff();
            if (plan.scalar_term>=-1&&peak!=0.0)
                plan.scalar_term=plan.scalar_term<0?j:-2;
            plan.coefficient_peaks(j++)=peak;
            plan.cell_peak=plan.cell_peak.cwiseMax(a.cwiseAbs());
        }
        plans.push_back(std::move(plan));
    }
    const AffineScreen screen(initial);
    for (std::size_t i=0;i<p.blocks.size();++i) {
        try {
            Matrix f;
            if (!evaluate(p.blocks[i],plans[i],initial,screen,f))
                throw std::runtime_error("LMI affine value is numerically unresolved");
            (void)factor_positive(f);
        } catch (...) {
            throw std::invalid_argument(
                "strict_initial must make every LMI block positive definite");
        }
    }
    return plans;
}

} // namespace

SemidefiniteProgramResult solve_semidefinite_program(const SemidefiniteProgram& problem,
                                                     const Vector& strict_initial,
                                                     const SemidefiniteProgramOptions& options) {
    const auto plans = validate(problem, strict_initial, options);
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
            if (!evaluate_barrier(problem, result.solution, t, current, plans, true)) {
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
            // The final allowed update may be the first centered point. Its
            // diagnostic is already available; do not charge an extra iteration.
            if (inner < options.max_newton_iterations)
                ++total_iterations;
            if (0.5 * decrement_squared <= options.newton_decrement_tolerance) {
                centered = true;
                break;
            }
            if (inner == options.max_newton_iterations)
                break;
            double alpha = 1.0;
            bool accepted = false;
            for (int backtrack = 0; backtrack < 80; ++backtrack) {
                const Vector candidate = result.solution + alpha * step;
                BarrierEval trial;
                if (evaluate_barrier(problem, candidate, t, trial, plans, false) &&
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
    const AffineScreen final_screen(result.solution);
    for (std::size_t i=0;i<problem.blocks.size();++i) {
        Matrix f;
        if (!result.solution.allFinite()||!evaluate(problem.blocks[i],plans[i],result.solution,final_screen,f)) {
            result.status=NumericalStatus::numerical_failure;
            result.minimum_eigenvalue=std::numeric_limits<double>::quiet_NaN();
            result.message="Final LMI affine value could not be resolved";
            return result;
        }
        const Eigen::SelfAdjointEigenSolver<Matrix> eig(f,Eigen::EigenvaluesOnly);
        if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Final LMI margin could not be evaluated";
            return result;
        }
        result.minimum_eigenvalue =
            std::min(result.minimum_eigenvalue, eig.eigenvalues().minCoeff());
    }
    if (result.complete() && !(result.minimum_eigenvalue>0.0)) {
        result.status=NumericalStatus::numerical_failure;
        result.message="Final LMI margin is not strictly positive";
    } else if (result.complete())
        result.message = "Converged to the requested log-det barrier gap";
    return result;
}

} // namespace control_library

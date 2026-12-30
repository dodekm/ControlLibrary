#include <control_library/sparse_quadratic_program.hpp>

#include <control_library/krylov.hpp>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

using Sparse = Eigen::SparseMatrix<double>;
using Index = Eigen::Index;
using Factor = Eigen::SimplicialLDLT<Sparse>;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr Index minimum_polish_variables = 16;
constexpr std::size_t first_polish_iteration = 25;

bool all_finite(const Sparse& matrix) {
    for (Index col = 0; col < matrix.outerSize(); ++col) {
        for (Sparse::InnerIterator entry(matrix, col); entry; ++entry) {
            if (!std::isfinite(entry.value())) {
                return false;
            }
        }
    }
    return true;
}

bool valid_options(const QuadraticProgramOptions& o) {
    return std::isfinite(o.rho) && o.rho > 0 && std::isfinite(o.sigma) && o.sigma > 0 &&
           std::isfinite(o.absolute_tolerance) && o.absolute_tolerance >= 0 &&
           std::isfinite(o.relative_tolerance) && o.relative_tolerance >= 0 &&
           (o.absolute_tolerance > 0 || o.relative_tolerance > 0) && o.max_iterations > 0;
}

Sparse scaled_hessian(const Sparse& P, const Vector& scale) {
    Sparse normalized = P;
    for (Index col = 0; col < P.cols(); ++col) {
        for (Sparse::InnerIterator entry(normalized, col); entry; ++entry) {
            const Index row = entry.row();
            if (P.coeff(col, row) != entry.value()) {
                throw std::invalid_argument("Sparse QP requires both symmetric Hessian triangles");
            }
            // Identical operation order for both triangles.
            const double value =
                entry.value() * scale[std::min(row, col)] * scale[std::max(row, col)];
            if (!std::isfinite(value) || (value == 0 && entry.value() != 0)) {
                throw std::invalid_argument("Sparse QP Hessian scaling out of range");
            }
            entry.valueRef() = value;
        }
    }
    return normalized;
}

// Check curvature *before* adding either regularizer. Unit diagonal avoids
// masking a small indefinite block with an unrelated large positive entry.
Sparse normalize_hessian(const Sparse& P, Vector& scale, Factor* retained_curvature) {
    for (Index i = 0; i < P.cols(); ++i) {
        if (!(P.coeff(i, i) > 0)) {
            throw std::invalid_argument("Sparse QP requires a positive definite Hessian");
        }
        scale[i] = 1.0 / std::sqrt(P.coeff(i, i));
    }
    Sparse normalized = scaled_hessian(P, scale);
    const double threshold = 16.0 * std::numeric_limits<double>::epsilon() * P.cols();
    Factor temporary_curvature;
    Factor& curvature = retained_curvature ? *retained_curvature : temporary_curvature;
    curvature.compute(normalized);
    if (curvature.info() != Eigen::Success || !curvature.vectorD().allFinite() ||
        curvature.vectorD().minCoeff() <= threshold) {
        throw std::invalid_argument("Sparse QP requires a numerically positive definite Hessian");
    }
    return normalized;
}

// B = E*A*D. Rows with zero norm stay zero for the infeasibility check.
void normalize_rows(Sparse& B, const Vector& columns, Vector& rows, Vector& norms) {
    for (Index col = 0; col < B.cols(); ++col) {
        for (Sparse::InnerIterator entry(B, col); entry; ++entry) {
            const double value = entry.value() * columns[col];
            if (!std::isfinite(value) || (value == 0 && entry.value() != 0)) {
                throw std::invalid_argument("Sparse QP constraint scaling out of range");
            }
            entry.valueRef() = value;
            norms[entry.row()] = std::max(norms[entry.row()], std::abs(value));
        }
    }
    for (Index row = 0; row < B.rows(); ++row) {
        rows[row] = norms[row] == 0 ? 1.0 : 1.0 / norms[row];
        if (!std::isfinite(rows[row])) {
            throw std::invalid_argument("Sparse QP row scaling out of range");
        }
    }
    for (Index col = 0; col < B.cols(); ++col) {
        for (Sparse::InnerIterator entry(B, col); entry; ++entry) {
            const double value = entry.value() * rows[entry.row()];
            if (value == 0 && entry.value() != 0) {
                throw std::invalid_argument("Sparse QP constraint scaling underflow");
            }
            entry.valueRef() = value;
        }
    }
}

struct PolishedPoint {
    Vector x, y, z;
};

std::optional<PolishedPoint> polish(const Factor& curvature, const Sparse& B,
                                    const Vector& cost, const Vector& original_lower,
                                    const Vector& original_upper, const Vector& lo, const Vector& hi,
                                    const Vector& dual) {
    std::vector<Index> active;
    std::vector<Index> reduced_index(static_cast<std::size_t>(B.rows()), -1);
    for (Index i = 0; i < B.rows(); ++i) {
        if (original_lower[i] == original_upper[i] || dual[i] != 0.0) {
            reduced_index[i] = static_cast<Index>(active.size());
            active.push_back(i);
        }
    }
    const auto count = static_cast<Index>(active.size());
    if (count == 0 || count > B.cols()) {
        return std::nullopt;
    }

    std::vector<Eigen::Triplet<double>> triplets;
    Vector row_squared_norm = Vector::Zero(count);
    for (Index j = 0; j < B.outerSize(); ++j) {
        for (Sparse::InnerIterator entry(B, j); entry; ++entry) {
            const Index row = reduced_index[entry.row()];
            if (row >= 0) {
                triplets.emplace_back(row, j, entry.value());
                row_squared_norm[row] += entry.value() * entry.value();
            }
        }
    }
    if (row_squared_norm.minCoeff() == 0.0) {
        return std::nullopt;
    }
    Sparse selected(count, B.cols());
    selected.setFromTriplets(triplets.begin(), triplets.end());

    ConjugateGradientOptions options;
    options.maximum_iterations = std::min<Index>(count, 32);
    options.relative_tolerance = 1e-12;
    options.initial_guess.resize(count);
    // Eliminating the primal from Hx + B_active^T y = -cost leaves a
    // Schur system with operator B_active H^-1 B_active^T.
    const Vector unconstrained = curvature.solve(-cost);
    Vector rhs = selected * unconstrained;
    for (Index i = 0; i < count; ++i) {
        const Index row = active[i];
        rhs[i] -= original_lower[row] == original_upper[row] || dual[row] < 0.0 ? lo[row] : hi[row];
        options.initial_guess[i] = dual[row];
    }
    if (!rhs.allFinite()) {
        return std::nullopt;
    }

    Vector projected(B.cols()), solved(B.cols());
    const auto schur = [&](const Vector& input, Vector& output) {
        projected.noalias() = selected.transpose() * input;
        solved = curvature.solve(projected);
        output.noalias() = selected * solved;
    };
    // The normalized Hessian has unit diagonal, giving this inexpensive
    // approximation to the Schur diagonal.
    options.inverse_preconditioner = [&](const Vector& input, Vector& output) {
        output = input.cwiseQuotient(row_squared_norm);
    };
    const auto multipliers = conjugate_gradient(schur, rhs, options);
    if (!multipliers.complete()) {
        return std::nullopt;
    }

    PolishedPoint point;
    point.y = Vector::Zero(B.rows());
    for (Index i = 0; i < count; ++i) {
        const Index row = active[i];
        const double multiplier = multipliers.solution[i];
        if (original_lower[row] != original_upper[row] &&
            ((dual[row] < 0.0 && multiplier > 0.0) || (dual[row] > 0.0 && multiplier < 0.0))) {
            return std::nullopt;
        }
        point.y[row] = multiplier;
    }
    projected = -cost;
    projected.noalias() -= selected.transpose() * multipliers.solution;
    point.x = curvature.solve(projected);
    point.z = (B * point.x).eval().cwiseMax(lo).cwiseMin(hi);
    if (!point.x.allFinite() || !point.z.allFinite() || !point.y.allFinite()) {
        return std::nullopt;
    }
    return point;
}

} // namespace

struct PreparedSparseQuadraticProgram::Data {
    Sparse P;
    Sparse A;
    Sparse B;
    QuadraticProgramOptions options;
    Vector columns;
    Vector rows;
    Vector row_norms;
    Factor curvature;
    Factor factor;
    bool ready{false};
    bool can_polish{false};

    Data(Sparse hessian, Sparse constraints, QuadraticProgramOptions settings)
        : P(std::move(hessian)), A(std::move(constraints)), options(settings), columns(P.cols()),
          rows(A.rows()), row_norms(Vector::Zero(A.rows())) {
        if (P.cols() == 0 || P.rows() != P.cols() || A.cols() != P.cols() || !all_finite(P) ||
            !all_finite(A) || !valid_options(options)) {
            throw std::invalid_argument("Invalid sparse QP matrices or options");
        }
        P.prune(0.0);
        A.prune(0.0);
        can_polish = P.cols() >= minimum_polish_variables && A.nonZeros() > 0 &&
                     options.max_iterations > first_polish_iteration;
        // With no constraint rows, the certified Hessian factor is the solve itself.
        // Store it instead of preparing the proximal factor eagerly.
        Factor* retained = can_polish ? &curvature : A.rows() == 0 ? &factor : nullptr;
        Sparse system = normalize_hessian(P, columns, retained);
        B = A;
        if (A.rows() == 0) {
            ready = true;
            return;
        }
        normalize_rows(B, columns, rows, row_norms);
        if (B.rows() > 0) {
            const Sparse gram = B.transpose() * B;
            system += options.rho * gram;
        }
        system.diagonal().array() += options.sigma;
        if (all_finite(system)) {
            factor.compute(system);
            ready = factor.info() == Eigen::Success && factor.vectorD().allFinite() &&
                    factor.vectorD().minCoeff() > 0;
        }
    }
};

PreparedSparseQuadraticProgram::PreparedSparseQuadraticProgram(Sparse P, Sparse A,
                                                             QuadraticProgramOptions options)
    : data_(std::make_shared<Data>(std::move(P), std::move(A), options)) {}

QuadraticProgramResult PreparedSparseQuadraticProgram::solve(const Vector& q, const Vector& lower,
                                                            const Vector& upper,
                                                            const Vector& primal_warm_start,
                                                            const Vector& dual_warm_start) const {
    if (!data_) {
        throw std::logic_error("Sparse QP was moved from");
    }
    const auto& d = *data_;
    const auto& o = d.options;
    const Index n = d.P.cols();
    const Index m = d.A.rows();
    if (q.size() != n || !q.allFinite() || lower.size() != m || upper.size() != m ||
        (primal_warm_start.size() && primal_warm_start.size() != n) ||
        (dual_warm_start.size() && dual_warm_start.size() != m) ||
        !primal_warm_start.allFinite() || !dual_warm_start.allFinite()) {
        throw std::invalid_argument("Invalid sparse QP vectors");
    }
    bool impossible_row = false;
    for (Index i = 0; i < m; ++i) {
        if (!(lower[i] <= upper[i]) || lower[i] == infinity || upper[i] == -infinity) {
            throw std::invalid_argument("Invalid sparse QP bounds");
        }
        impossible_row |= d.row_norms[i] == 0 && (lower[i] > 0 || upper[i] < 0);
    }

    QuadraticProgramResult result{Vector::Zero(n), Vector::Zero(m), NumericalStatus::numerical_failure,
                                  0, infinity, infinity};
    if (!d.ready) {
        return result;
    }
    const Vector cost = d.columns.cwiseProduct(q);
    const Vector lo = d.rows.cwiseProduct(lower);
    const Vector hi = d.rows.cwiseProduct(upper);
    Vector x = Vector::Zero(n);
    Vector y = Vector::Zero(m);
    if (primal_warm_start.size()) {
        x = primal_warm_start.cwiseQuotient(d.columns);
    }
    if (dual_warm_start.size()) {
        y = dual_warm_start.cwiseQuotient(d.rows);
    }
    Vector z = d.B * x;
    if (!cost.allFinite() || !x.allFinite() || !y.allFinite() || !z.allFinite()) {
        return result;
    }
    for (Index i = 0; i < m; ++i) {
        if ((std::isfinite(lower[i]) && !std::isfinite(lo[i])) ||
            (std::isfinite(upper[i]) && !std::isfinite(hi[i]))) {
            return result;
        }
        // A reused dual may refer to a bound that is no longer present.
        if ((y[i] < 0 && !std::isfinite(lo[i])) || (y[i] > 0 && !std::isfinite(hi[i]))) {
            y[i] = 0;
        }
        z[i] = y[i] < 0 ? lo[i] : y[i] > 0 ? hi[i] : std::clamp(z[i], lo[i], hi[i]);
    }

    // Recheck the KKT residuals in original units, component by component.
    // The projected dual is in the normal cone at z, including at step zero.
    Vector ax(m), px(n), aty(n);
    const auto assess = [&](const Vector& primal, const Vector& dual, const Vector& projected,
                            QuadraticProgramResult& checked) {
        checked.primal = d.columns.cwiseProduct(primal);
        checked.multipliers = d.rows.cwiseProduct(dual);
        ax.noalias() = d.A * checked.primal;
        px.noalias() = d.P * checked.primal;
        aty.noalias() = d.A.transpose() * checked.multipliers;
        if (!checked.primal.allFinite() || !checked.multipliers.allFinite() || !ax.allFinite() ||
            !px.allFinite() || !aty.allFinite()) {
            return NumericalStatus::numerical_failure;
        }
        bool converged = true;
        const auto check = [&](double error, double scale, double& maximum) {
            const double threshold = o.absolute_tolerance + o.relative_tolerance * scale;
            if (!std::isfinite(error) || !std::isfinite(threshold)) {
                return false;
            }
            maximum = std::max(maximum, error);
            converged &= error <= threshold;
            return true;
        };
        checked.primal_residual = 0;
        checked.dual_residual = 0;
        for (Index i = 0; i < m; ++i) {
            const double point = dual[i] < 0 ? lower[i] : dual[i] > 0 ? upper[i]
                                     : std::clamp(projected[i] / d.rows[i], lower[i], upper[i]);
            if (!check(std::abs(ax[i] - point), std::max(std::abs(ax[i]), std::abs(point)),
                       checked.primal_residual)) {
                return NumericalStatus::numerical_failure;
            }
        }
        for (Index i = 0; i < n; ++i) {
            const double scale = std::max({std::abs(px[i]), std::abs(q[i]), std::abs(aty[i])});
            if (!check(std::abs(px[i] + q[i] + aty[i]), scale, checked.dual_residual)) {
                return NumericalStatus::numerical_failure;
            }
        }
        return converged ? NumericalStatus::success : NumericalStatus::max_iterations;
    };

    Vector rhs(n), next(n), argument(m);
    std::optional<Factor> proximal_fallback;
    while (true) {
        result.status = assess(x, y, z, result);
        if (result.status == NumericalStatus::numerical_failure) {
            break;
        }
        if (impossible_row) {
            result.status = NumericalStatus::infeasible;
            return result;
        }
        if (result.status == NumericalStatus::success || result.iterations == o.max_iterations) {
            return result;
        }
        if (m == 0 && result.iterations == 0) {
            next = d.factor.solve(-cost);
            QuadraticProgramResult candidate;
            candidate.iterations = 0; // No splitting iterations in the direct solve.
            if (next.allFinite()) {
                candidate.status = assess(next, y, z, candidate);
                if (candidate.status == NumericalStatus::success) {
                    return candidate;
                }
            }
            // An accurately factored, scaled system need not satisfy the requested
            // componentwise tolerances in original units. Keep the existing
            // proximal iteration and its budget for this case only.
            Sparse system = scaled_hessian(d.P, d.columns);
            system.diagonal().array() += o.sigma;
            proximal_fallback.emplace();
            proximal_fallback->compute(system);
            if (proximal_fallback->info() != Eigen::Success ||
                !proximal_fallback->vectorD().allFinite() ||
                proximal_fallback->vectorD().minCoeff() <= 0) {
                break;
            }
        }
        if (d.can_polish && (result.iterations == first_polish_iteration || result.iterations == 100)) {
            if (const auto point = polish(d.curvature, d.B, cost, lower, upper, lo, hi, y)) {
                QuadraticProgramResult checked;
                checked.iterations = result.iterations;
                checked.status = assess(point->x, point->y, point->z, checked);
                if (checked.status == NumericalStatus::success) {
                    return checked;
                }
            }
        }
        ++result.iterations;
        rhs = o.sigma * x - cost;
        rhs.noalias() += d.B.transpose() * (o.rho * z - y);
        next = (proximal_fallback ? *proximal_fallback : d.factor).solve(rhs);
        if (!rhs.allFinite() || !next.allFinite()) {
            break;
        }
        // Proximal ADMM with fixed penalties: changes to q/l/u require no refactorization.
        x.swap(next);
        argument.noalias() = d.B * x;
        argument += y / o.rho;
        if (!argument.allFinite()) {
            break;
        }
        z = argument.cwiseMax(lo).cwiseMin(hi);
        y = o.rho * (argument - z);
        if (!y.allFinite()) {
            break;
        }
    }
    result.status = NumericalStatus::numerical_failure;
    result.primal_residual = result.dual_residual = infinity;
    return result;
}

} // namespace control_library

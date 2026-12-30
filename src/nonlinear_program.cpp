#include "nonlinear_program_internal.hpp"
#include "nonlinear_program_profile.hpp"
#include "quadratic_cost_accumulator.hpp"
#include "shooting_qp.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
namespace detail {
namespace {
thread_local NonlinearProgramProfile active_nonlinear_program_profile;
} // namespace

void reset_nonlinear_program_profile() noexcept {
    active_nonlinear_program_profile = {};
}

NonlinearProgramProfile& mutable_nonlinear_program_profile() noexcept {
    return active_nonlinear_program_profile;
}

NonlinearProgramProfile nonlinear_program_profile() noexcept {
    return active_nonlinear_program_profile;
}
} // namespace detail
#endif
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

struct Bounds {
    Vector lower;
    Vector upper;
};

Bounds bounds(const Vector& lower, const Vector& upper, Eigen::Index size) {
    if ((lower.size() && lower.size() != size) || (upper.size() && upper.size() != size)) {
        throw std::invalid_argument("Bounds do not match the program dimensions");
    }
    Bounds limits{lower.size() ? lower : Vector::Constant(size, -infinity),
                  upper.size() ? upper : Vector::Constant(size, infinity)};
    for (Eigen::Index i = 0; i < size; ++i) {
        if (!(limits.lower(i) <= limits.upper(i)) || limits.lower(i) == infinity ||
            limits.upper(i) == -infinity) {
            throw std::invalid_argument("Invalid nonlinear program bounds");
        }
    }
    return limits;
}

struct Evaluation {
    ObjectiveEvaluation objective;
    ValueJacobian constraints;
    std::optional<detail::SparseConstraintJacobian> sparse_jacobian;

    bool finite() const {
        if (!std::isfinite(objective.value) || !objective.gradient.allFinite() ||
            !constraints.value.allFinite()) {
            return false;
        }
        if (!sparse_jacobian) {
            return constraints.jacobian.allFinite();
        }
        for (Eigen::Index row = 0; row < sparse_jacobian->outerSize(); ++row) {
            for (detail::SparseConstraintJacobian::InnerIterator entry(*sparse_jacobian, row);
                 entry; ++entry) {
                if (!std::isfinite(entry.value())) {
                    return false;
                }
            }
        }
        return true;
    }

    void materialize_jacobian() {
        if (sparse_jacobian &&
            (constraints.jacobian.rows() != sparse_jacobian->rows() ||
             constraints.jacobian.cols() != sparse_jacobian->cols())) {
            constraints.jacobian = Matrix(*sparse_jacobian);
        }
    }

    Vector linearized_constraints(const Vector& step) const {
        if (sparse_jacobian) {
            return constraints.value + (*sparse_jacobian) * step;
        }
        return constraints.value + constraints.jacobian * step;
    }
};

Evaluation evaluate(const NonlinearProgram& problem, const Vector& point, Eigen::Index rows,
                    const detail::SparseConstraintCallback* sparse_constraints) {
    Evaluation data{problem.objective(point), {}, std::nullopt};
    if (sparse_constraints) {
        auto constraints = (*sparse_constraints)(point);
        data.constraints.value = std::move(constraints.value);
        data.sparse_jacobian.emplace(std::move(constraints.jacobian));
    } else {
        data.constraints = problem.constraints ? problem.constraints(point)
                                               : ValueJacobian{Vector{}, Matrix(0, point.size())};
    }
    const auto jacobian_rows = data.sparse_jacobian ? data.sparse_jacobian->rows()
                                                   : data.constraints.jacobian.rows();
    const auto jacobian_columns = data.sparse_jacobian ? data.sparse_jacobian->cols()
                                                      : data.constraints.jacobian.cols();
    if (data.objective.gradient.size() != point.size() ||
        (rows >= 0 && data.constraints.value.size() != rows) ||
        jacobian_rows != data.constraints.value.size() || jacobian_columns != point.size()) {
        throw std::invalid_argument("Nonlinear program evaluation dimensions do not match");
    }
    return data;
}

std::optional<Evaluation> evaluate_finite(const NonlinearProgram& problem, const Vector& point,
                                         Eigen::Index rows,
                                         const detail::SparseConstraintCallback* sparse_constraints) {
    if (!point.allFinite()) {
        return std::nullopt;
    }
    try {
        auto data = evaluate(problem, point, rows, sparse_constraints);
        if (data.finite()) {
            return data;
        }
    } catch (const NonfiniteEvaluation&) {
        return std::nullopt;
    } catch (const std::domain_error&) {
        return std::nullopt;
    }
    return std::nullopt;
}

double violation(const Vector& values, const Bounds& limits) {
    if (!values.size()) {
        return 0.;
    }
    return std::max({0., (limits.lower - values).maxCoeff(), (values - limits.upper).maxCoeff()});
}

double complementarity(const Vector& point, const Bounds& limits, const Vector& multipliers) {
    double error = 0.;
    for (Eigen::Index i = 0; i < point.size(); ++i) {
        const double multiplier = multipliers(i);
        if (multiplier != 0. && limits.lower(i) != limits.upper(i)) {
            const double bound = multiplier > 0. ? limits.upper(i) : limits.lower(i);
            const double residual = std::isfinite(bound) ? std::abs(multiplier * (point(i) - bound))
                                                         : std::abs(multiplier);
            error = std::max(error, residual);
        }
    }
    return error;
}

Vector box_multipliers(const Vector& point, const Bounds& bounds, const Vector& gradient) {
    Vector dual = Vector::Zero(point.size());
    for (Eigen::Index i = 0; i < point.size(); ++i) {
        if (bounds.lower(i) == bounds.upper(i)) {
            dual(i) = -gradient(i);
        } else if (point(i) == bounds.lower(i)) {
            dual(i) = std::min(0.0, -gradient(i));
        } else if (point(i) == bounds.upper(i)) {
            dual(i) = std::max(0.0, -gradient(i));
        }
    }
    return dual;
}

// A pure box problem needs no QP multipliers to certify an already
// stationary accepted point. At exactly active bounds, -gradient is the
// prospective signed multiplier; every other component is free unless its
// gradient already meets the requested absolute stationarity tolerance.
// This no-allocation screen never moves a point or changes a search hint.
bool box_stationary(const Vector& point, const Bounds& bounds, const Vector& gradient,
                    double tolerance) {
    for (Eigen::Index i = 0; i < point.size(); ++i) {
        if (std::abs(gradient(i)) <= tolerance || bounds.lower(i) == bounds.upper(i) ||
            (point(i) == bounds.lower(i) && gradient(i) >= 0.) ||
            (point(i) == bounds.upper(i) && gradient(i) <= 0.)) {
            continue;
        }
        return false;
    }
    return true;
}

Vector lagrangian_gradient(const Evaluation& data, const Vector& dual) {
    if (data.sparse_jacobian) {
        return data.objective.gradient + data.sparse_jacobian->transpose() * dual;
    }
    return data.objective.gradient + data.constraints.jacobian.transpose() * dual;
}

double stationarity_norm(const Evaluation& data, const Vector& constraint_dual,
                         const Vector& variable_dual, double tolerance, bool verify_success) {
    Vector gradient = lagrangian_gradient(data, constraint_dual);
    gradient += variable_dual;
    const bool finite = gradient.allFinite();
    std::vector<Eigen::Index> uncertain;
    if (finite) {
        const double norm = gradient.lpNorm<Eigen::Infinity>();
        if (!verify_success || norm > tolerance) {
            return norm;
        }

        // A finite reduction can also hide stationarity errors when large
        // terms cancel (for example a sparse multiply accumulating into g).
        // Screen prospective convergence against a conservative local
        // floating-point error bound. Most coordinates need no exact recovery.
        const Vector absolute_dual = constraint_dual.cwiseAbs();
        Vector magnitude = data.objective.gradient.cwiseAbs() + variable_dual.cwiseAbs();
        Vector terms;
        if (data.sparse_jacobian) {
            terms = Vector::Constant(gradient.size(), 4.);
            for (Eigen::Index row = 0; row < data.sparse_jacobian->outerSize(); ++row) {
                if (absolute_dual(row) != 0.) {
                    for (detail::SparseConstraintJacobian::InnerIterator entry(*data.sparse_jacobian, row);
                         entry; ++entry) {
                        magnitude(entry.col()) += std::abs(entry.value()) * absolute_dual(row);
                        terms(entry.col()) += 1.;
                    }
                }
            }
        } else if (constraint_dual.size() != 0) {
            magnitude.noalias() += data.constraints.jacobian.cwiseAbs().transpose() * absolute_dual;
        }
        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        constexpr double smallest = std::numeric_limits<double>::denorm_min();
        for (Eigen::Index j = 0; j < gradient.size(); ++j) {
            const double operations = terms.size() ? terms(j)
                                                    : static_cast<double>(constraint_dual.size()) + 4.;
            // Allow both multiplication and summation roundoff, including
            // the nonnegative magnitude reduction and subnormal products.
            const double bound = 16. * operations * epsilon * magnitude(j) +
                                 16. * operations * smallest;
            if (!(operations * epsilon < .125) || !std::isfinite(bound) ||
                std::nextafter(std::abs(gradient(j)) + bound, infinity) > tolerance) {
                uncertain.push_back(j);
            }
        }
        if (uncertain.empty()) {
            return norm;
        }
    }

    // Opposite Jacobian-multiplier products may individually overflow even
    // though their signed sum is representable. Never pass a NaN to maxCoeff
    // (the reduction may ignore it). Recover uncertain components with the
    // existing exact binary accumulator, including both other gradient terms.
    using Sum = detail::QuadraticCostAccumulator;
    using SparseColumns = Eigen::SparseMatrix<double, Eigen::ColMajor, Eigen::Index>;
    std::optional<SparseColumns> columns;
    if (data.sparse_jacobian) {
        columns.emplace(*data.sparse_jacobian);
    }
    const auto recover = [&](Eigen::Index j) {
        Sum sum;
        const auto add = [&](double value, double multiplier) {
            if (value != 0. && multiplier != 0.) {
                sum.add(Sum::split(value), Sum::split(multiplier), 1., false);
            }
        };
        add(data.objective.gradient(j), 1.);
        add(variable_dual(j), 1.);
        if (columns) {
            for (SparseColumns::InnerIterator entry(*columns, j); entry; ++entry) {
                add(entry.value(), constraint_dual(entry.row()));
            }
        } else {
            for (Eigen::Index i = 0; i < constraint_dual.size(); ++i) {
                add(data.constraints.jacobian(i, j), constraint_dual(i));
            }
        }
        gradient(j) = sum.finish();
        return std::isfinite(gradient(j));
    };
    if (finite) {
        for (Eigen::Index j : uncertain) {
            if (!recover(j)) {
                return infinity;
            }
        }
    } else {
        for (Eigen::Index j = 0; j < gradient.size(); ++j) {
            if (!recover(j)) {
                return infinity;
            }
        }
    }
    return gradient.lpNorm<Eigen::Infinity>();
}

bool update_diagnostics(NonlinearProgramResult& result, const Evaluation& data,
                        const Bounds& variables, const Bounds& constraints,
                        const NonlinearProgramOptions& options) {
    result.objective = data.objective.value;
    result.feasibility_residual = std::max(violation(data.constraints.value, constraints),
                                           violation(result.solution, variables));
    if (!result.constraint_multipliers.allFinite() || !result.variable_multipliers.allFinite()) {
        result.stationarity_residual = result.complementarity_residual = infinity;
        return false;
    }
    result.complementarity_residual = std::max(
        complementarity(data.constraints.value, constraints, result.constraint_multipliers),
        complementarity(result.solution, variables, result.variable_multipliers));
    const bool verify_success = result.feasibility_residual <= options.feasibility_tolerance &&
                                result.complementarity_residual <= options.optimality_tolerance;
    result.stationarity_residual =
        stationarity_norm(data, result.constraint_multipliers, result.variable_multipliers,
                          options.optimality_tolerance, verify_success);
    return std::isfinite(result.feasibility_residual) &&
           std::isfinite(result.stationarity_residual) &&
           std::isfinite(result.complementarity_residual);
}

enum class Side { lower, upper };
struct ConstraintSide {
    Eigen::Index row;
    Side side;
};

std::vector<ConstraintSide> finite_sides(const Bounds& constraints) {
    std::vector<ConstraintSide> sides;
    for (Eigen::Index i = 0; i < constraints.lower.size(); ++i) {
        if (std::isfinite(constraints.lower(i))) {
            sides.push_back({i, Side::lower});
        }
        if (std::isfinite(constraints.upper(i))) {
            sides.push_back({i, Side::upper});
        }
    }
    return sides;
}

struct SearchDirection {
    Vector step;
    Vector constraint_dual;
    Vector variable_dual;
    bool solved;
};

class BandedBoxSolves {
    using Sparse = Eigen::SparseMatrix<double, Eigen::ColMajor, Eigen::Index>;
    using Factorization = Eigen::SimplicialLLT<Sparse, Eigen::Lower, Eigen::NaturalOrdering<Eigen::Index>>;

  public:
    static constexpr Eigen::Index maximum_updates = 4;

    explicit BandedBoxSolves(const detail::NonlinearBandedCurvature& curvature)
        : directions_(curvature.diagonal.cols(), 2 * maximum_updates) {
        std::vector<Eigen::Triplet<double, Eigen::Index>> entries;
        const auto n = curvature.diagonal.cols();
        const auto node_size = curvature.diagonal.rows();
        for (Eigen::Index j = 0; j < n; ++j) {
            const auto next_node = j / node_size + 1;
            const auto end = next_node * node_size + std::min(node_size, n - next_node * node_size);
            for (Eigen::Index i = j; i < end; ++i) {
                const double value = i < next_node * node_size
                                         ? curvature.diagonal(i % node_size, j)
                                         : curvature.lower(i % node_size, j);
                if (i == j || value != 0.0) {
                    entries.emplace_back(i, j, value);
                }
            }
        }
        original_.resize(n, n);
        original_.setFromTriplets(entries.begin(), entries.end());
        masked_ = original_;
        factorization_.analyzePattern(masked_);
    }

    Vector apply(const Vector& value) const {
        Vector result = original_.selfadjointView<Eigen::Lower>() * value;
        if (rank_ != 0) {
            result += diagonal_shift() * value;
            const auto directions = directions_.leftCols(rank_);
            Vector coefficients = directions.transpose() * value;
            for (Eigen::Index j = 1; j < rank_; j += 2) {
                coefficients(j) = -coefficients(j);
            }
            result.noalias() += directions * coefficients;
        }
        return result;
    }

    Vector diagonal() const {
        Vector result = original_.diagonal();
        result.array() += diagonal_shift();
        for (Eigen::Index j = 0; j < rank_; j += 2) {
            result.array() += directions_.col(j).array().square();
            result.array() -= directions_.col(j + 1).array().square();
        }
        return result;
    }

    bool append(const Vector& positive, const Vector& negative) {
        if (rank_ == directions_.cols() || !positive.allFinite() || !negative.allFinite() ||
            positive.cwiseAbs().maxCoeff() > 0x1p500 || negative.cwiseAbs().maxCoeff() > 0x1p500) {
            return false;
        }
        directions_.col(rank_++) = positive;
        directions_.col(rank_++) = negative;
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        auto& profile = detail::mutable_nonlinear_program_profile();
        ++profile.banded_bfgs_updates;
        profile.banded_max_rank = std::max(profile.banded_max_rank,
                                           static_cast<decltype(profile.banded_max_rank)>(rank_));
#endif
        return true;
    }

#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    bool has_updates() const { return rank_ != 0; }
#endif

    void materialize(Matrix& hessian) const {
        for (Eigen::Index j = 0; j < rank_; j += 2) {
            const Matrix next = hessian + directions_.col(j) * directions_.col(j).transpose() -
                                directions_.col(j + 1) * directions_.col(j + 1).transpose();
            hessian = 0.5 * (next + next.transpose());
            hessian.diagonal().array() += 1e-10;
        }
    }

    std::optional<Vector> solve(const Vector& gradient, const Vector& active_value,
                                const std::vector<int>& active, Eigen::Index active_count) {
        const auto n = gradient.size();
        Vector fixed = Vector::Zero(n);
        if (active_count > 0) {
            for (Eigen::Index i = 0; i < n; ++i) {
                if (active[static_cast<std::size_t>(i)] != 0) {
                    fixed(i) = active_value(i);
                }
            }
        }
        if (active_count == n) {
            return fixed;
        }
        Vector rhs = -gradient;
        if (active_count > 0) {
            rhs -= apply(fixed);
        }
        if (!rhs.allFinite()) {
            return std::nullopt;
        }
        // Keep the symbolic pattern fixed. Active rows have an identity
        // placeholder, and their couplings contribute only to the RHS.
        for (Eigen::Index j = 0; j < n; ++j) {
            const bool column_active = active[static_cast<std::size_t>(j)] != 0;
            if (column_active) {
                rhs(j) = 0.0;
            }
            Sparse::InnerIterator seed(original_, j);
            for (Sparse::InnerIterator entry(masked_, j); entry; ++entry, ++seed) {
                const auto i = entry.row();
                if (column_active || active[static_cast<std::size_t>(i)] != 0) {
                    entry.valueRef() = i == j ? 1.0 : 0.0;
                } else {
                    entry.valueRef() = seed.value() + (i == j ? diagonal_shift() : 0.0);
                }
            }
        }
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        ++detail::mutable_nonlinear_program_profile().banded_free_factorizations;
#endif
        factorization_.factorize(masked_);
        if (factorization_.info() != Eigen::Success) {
            return std::nullopt;
        }
        Vector step = factorization_.solve(rhs);
        if (factorization_.info() != Eigen::Success || !step.allFinite()) {
            return std::nullopt;
        }
        if (rank_ != 0) {
            Matrix free_directions = directions_.leftCols(rank_);
            for (Eigen::Index i = 0; i < n; ++i) {
                if (active[static_cast<std::size_t>(i)] != 0) {
                    free_directions.row(i).setZero();
                }
            }
            const Matrix inverse_directions = factorization_.solve(free_directions);
            if (factorization_.info() != Eigen::Success || !inverse_directions.allFinite()) {
                return std::nullopt;
            }
            Matrix correction = free_directions.transpose() * inverse_directions;
            correction = (0.5 * correction + 0.5 * correction.transpose()).eval();
            for (Eigen::Index j = 0; j < rank_; ++j) {
                correction(j, j) += (j % 2 == 0 ? 1.0 : -1.0);
            }
            if (!correction.allFinite()) {
                return std::nullopt;
            }
            const Eigen::SelfAdjointEigenSolver<Matrix> small(correction);
            if (small.info() != Eigen::Success) {
                return std::nullopt;
            }
            const auto values = small.eigenvalues().cwiseAbs();
            if ((small.eigenvalues().array() < 0.0).count() != rank_ / 2 ||
                !(values.minCoeff() > std::sqrt(std::numeric_limits<double>::epsilon()) *
                                           values.maxCoeff())) {
                return std::nullopt;
            }
            Vector coefficients = small.eigenvectors().transpose() *
                                  (free_directions.transpose() * step);
            coefficients.array() /= small.eigenvalues().array();
            step.noalias() -= inverse_directions * (small.eigenvectors() * coefficients);
            if (!step.allFinite()) {
                return std::nullopt;
            }
        }
        for (Eigen::Index i = 0; i < n; ++i) {
            if (active[static_cast<std::size_t>(i)] != 0) {
                step(i) = fixed(i);
            }
        }
        return step;
    }

  private:
    double diagonal_shift() const {
        return static_cast<double>(rank_ / 2) * 1e-10;
    }

    Sparse original_, masked_;
    Factorization factorization_;
    Matrix directions_;
    Eigen::Index rank_{0};
};

std::optional<Vector> solve_free_box_coordinates(const Matrix& hessian, const Vector& gradient,
                                                 const Vector& active_value,
                                                 const std::vector<int>& active,
                                                 Eigen::Index active_count) {
    const Eigen::Index n = gradient.size();
    const Eigen::Index free_count = n - active_count;
    Vector step = Vector::Zero(n);
    std::vector<Eigen::Index> free;
    free.reserve(static_cast<std::size_t>(free_count));
    for (Eigen::Index i = 0; i < n; ++i) {
        if (active[static_cast<std::size_t>(i)] == 0) {
            free.push_back(i);
        } else {
            step(i) = active_value(i);
        }
    }
    if (free_count == 0) {
        return step;
    }
    const Vector fixed_gradient = hessian * step + gradient;
    Matrix reduced(free_count, free_count);
    Vector rhs(free_count);
    for (Eigen::Index i = 0; i < free_count; ++i) {
        const auto row = free[static_cast<std::size_t>(i)];
        rhs(i) = -fixed_gradient(row);
        for (Eigen::Index j = 0; j < free_count; ++j) {
            reduced(i, j) = hessian(row, free[static_cast<std::size_t>(j)]);
        }
    }
    if (!rhs.allFinite()) {
        return std::nullopt;
    }
    const Eigen::LLT<Matrix> factor(reduced);
    if (factor.info() != Eigen::Success ||
        !(factor.rcond() > std::sqrt(std::numeric_limits<double>::epsilon()))) {
        return std::nullopt;
    }
    const Vector solution = factor.solve(rhs);
    if (!solution.allFinite()) {
        return std::nullopt;
    }
    for (Eigen::Index i = 0; i < free_count; ++i) {
        step(free[static_cast<std::size_t>(i)]) = solution(i);
    }
    return step;
}

SearchDirection bound_constrained_step(const Matrix& hessian, const Vector& gradient,
                                       const Vector& lower, const Vector& upper,
                                       const QuadraticProgramOptions& options,
                                       BandedBoxSolves* banded = nullptr) {
    const Eigen::Index n = gradient.size();
    // -1 and +1 identify active lower and upper bounds; 2 marks a fixed variable.
    std::vector<int> active(static_cast<std::size_t>(n), 0);
    Vector active_value = Vector::Zero(n);
    Eigen::LDLT<Matrix> factorization;
    Vector unconstrained;
    if (banded) {
        auto step = banded->solve(gradient, active_value, active, 0);
        if (!step) {
            return {{}, {}, {}, false};
        }
        unconstrained = std::move(*step);
        const Vector image = banded->apply(unconstrained);
        const Vector residual = image + gradient;
        const Vector scale = image.cwiseAbs().cwiseMax(gradient.cwiseAbs());
        if (!residual.allFinite() ||
            !(residual.cwiseAbs().array() <=
              options.absolute_tolerance + options.relative_tolerance * scale.array()).all()) {
            return {{}, {}, {}, false};
        }
    } else {
        factorization.compute(hessian);
        if (factorization.info() != Eigen::Success || !factorization.vectorD().allFinite() ||
            factorization.vectorD().minCoeff() <= 0.0) {
            return {{}, {}, {}, false};
        }
        unconstrained = factorization.solve(-gradient);
        if (factorization.info() != Eigen::Success || !unconstrained.allFinite()) {
            return {{}, {}, {}, false};
        }
    }
    for (Eigen::Index i = 0; i < n; ++i) {
        if (lower(i) == upper(i)) {
            active[static_cast<std::size_t>(i)] = 2;
            active_value(i) = lower(i);
        } else if (std::isfinite(lower(i)) && unconstrained(i) < lower(i)) {
            active[static_cast<std::size_t>(i)] = -1;
            active_value(i) = lower(i);
        } else if (std::isfinite(upper(i)) && unconstrained(i) > upper(i)) {
            active[static_cast<std::size_t>(i)] = 1;
            active_value(i) = upper(i);
        }
    }

    const Eigen::Index maximum_active_set_iterations = std::max<Eigen::Index>(64, 8 * n);
    for (Eigen::Index iteration = 0; iteration < maximum_active_set_iterations; ++iteration) {
        std::vector<Eigen::Index> active_indices;
        active_indices.reserve(static_cast<std::size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) {
            if (active[static_cast<std::size_t>(i)] != 0)
                active_indices.push_back(i);
        }

        const Eigen::Index count = static_cast<Eigen::Index>(active_indices.size());
        std::optional<Vector> reduced;
        if (banded && count > 0) {
            reduced = banded->solve(gradient, active_value, active, count);
            if (!reduced) {
                return {{}, {}, {}, false};
            }
        } else if (n >= 16 && count >= n - n / 2) {
            reduced = solve_free_box_coordinates(hessian, gradient, active_value, active, count);
        }
        Vector step = reduced ? std::move(*reduced) : unconstrained;
        if (!reduced && count > 0) {
            Matrix selectors = Matrix::Zero(n, count);
            Vector right_hand_side(count);
            for (Eigen::Index column = 0; column < count; ++column) {
                const Eigen::Index index = active_indices[static_cast<std::size_t>(column)];
                selectors(index, column) = 1.0;
                right_hand_side(column) = active_value(index) - unconstrained(index);
            }
            const Matrix inverse_columns = factorization.solve(selectors);
            if (factorization.info() != Eigen::Success || !inverse_columns.allFinite())
                return {{}, {}, {}, false};

            Matrix schur = Matrix::Zero(count, count);
            for (Eigen::Index row = 0; row < count; ++row) {
                const Eigen::Index index = active_indices[static_cast<std::size_t>(row)];
                schur.row(row) = inverse_columns.row(index);
            }
            schur = (0.5 * schur + 0.5 * schur.transpose()).eval();
            Eigen::LDLT<Matrix> schur_factorization(schur);
            if (schur_factorization.info() != Eigen::Success ||
                !schur_factorization.vectorD().allFinite() ||
                schur_factorization.vectorD().minCoeff() <= 0.0) {
                return {{}, {}, {}, false};
            }
            const Vector active_multipliers = schur_factorization.solve(right_hand_side);
            if (schur_factorization.info() != Eigen::Success || !active_multipliers.allFinite())
                return {{}, {}, {}, false};
            step.noalias() += inverse_columns * active_multipliers;
        }
        if (!step.allFinite())
            return {{}, {}, {}, false};

        Eigen::Index violated_index = -1;
        int violated_side = 0;
        double largest_violation = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            if (active[static_cast<std::size_t>(i)] != 0)
                continue;
            if (std::isfinite(lower(i)) && step(i) < lower(i)) {
                const double amount = lower(i) - step(i);
                const double scale = std::max(std::abs(step(i)), std::abs(lower(i)));
                if (amount > options.absolute_tolerance + options.relative_tolerance * scale &&
                    amount > largest_violation) {
                    violated_index = i;
                    violated_side = -1;
                    largest_violation = amount;
                }
            }
            if (std::isfinite(upper(i)) && step(i) > upper(i)) {
                const double amount = step(i) - upper(i);
                const double scale = std::max(std::abs(step(i)), std::abs(upper(i)));
                if (amount > options.absolute_tolerance + options.relative_tolerance * scale &&
                    amount > largest_violation) {
                    violated_index = i;
                    violated_side = 1;
                    largest_violation = amount;
                }
            }
        }
        if (violated_index >= 0) {
            active[static_cast<std::size_t>(violated_index)] = violated_side;
            active_value(violated_index) =
                violated_side < 0 ? lower(violated_index) : upper(violated_index);
            continue;
        }

        step = step.cwiseMax(lower).cwiseMin(upper);
        const Vector hessian_step = banded ? banded->apply(step) : (hessian * step).eval();
        const Vector objective_gradient = hessian_step + gradient;
        if (!objective_gradient.allFinite())
            return {{}, {}, {}, false};

        Eigen::Index release_index = -1;
        double largest_sign_error = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const int side = active[static_cast<std::size_t>(i)];
            if (side == 0 || side == 2)
                continue;
            const double scale = std::max({std::abs(hessian_step(i)), std::abs(gradient(i)),
                                           std::abs(objective_gradient(i))});
            const double tolerance =
                options.absolute_tolerance + options.relative_tolerance * scale;
            const double sign_error = side < 0 ? -objective_gradient(i) : objective_gradient(i);
            if (sign_error > tolerance && sign_error > largest_sign_error) {
                release_index = i;
                largest_sign_error = sign_error;
            }
        }
        if (release_index >= 0) {
            active[static_cast<std::size_t>(release_index)] = 0;
            continue;
        }

        Vector variable_dual = Vector::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            if (active[static_cast<std::size_t>(i)] != 0)
                variable_dual(i) = -objective_gradient(i);
        }
        const Vector stationarity = objective_gradient + variable_dual;
        const Vector scale = hessian_step.cwiseAbs().cwiseMax(gradient.cwiseAbs())
                                 .cwiseMax(variable_dual.cwiseAbs());
        if (stationarity.allFinite() &&
            (stationarity.cwiseAbs().array() <=
             options.absolute_tolerance + options.relative_tolerance * scale.array())
                .all()) {
            return {std::move(step), Vector{}, std::move(variable_dual), true};
        }
        return {{}, {}, {}, false};
    }
    return {{}, {}, {}, false};
}

struct SubproblemRows {
    std::vector<Eigen::Index> indices;
    bool equalities_only{true};
};

using ActiveHint = detail::NonlinearActiveHint;

std::optional<QuadraticProgramResult> solve_equality_qp(
    const Matrix& hessian, const Matrix& rows, const Vector& gradient, const Vector& rhs,
    const QuadraticProgramOptions& options) {
    // Let the prepared solver handle invalid options so its validation behavior
    // also applies when an equality subproblem could be solved directly.
    if (rows.rows() == 0 || rows.rows() > rows.cols() || !rhs.allFinite() ||
        !std::isfinite(options.rho) || options.rho <= 0. ||
        !std::isfinite(options.sigma) || options.sigma <= 0. ||
        !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance < 0. ||
        !std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0. ||
        (options.absolute_tolerance == 0. && options.relative_tolerance == 0.) ||
        options.max_iterations == 0) {
        return std::nullopt;
    }

    // LLT alone can succeed on a numerically rank-deficient Gram matrix.
    // Reserve this path for well-conditioned Hessian and Schur factors.
    const double rcond_floor = std::sqrt(std::numeric_limits<double>::epsilon());
    const auto usable_factor = [rcond_floor](const Eigen::LLT<Matrix>& factor) {
        if (factor.info() != Eigen::Success) {
            return false;
        }
        const double rcond = factor.rcond();
        return std::isfinite(rcond) && rcond > rcond_floor;
    };
    const Eigen::LLT<Matrix> curvature(hessian);
    if (!usable_factor(curvature)) {
        return std::nullopt;
    }

    const Vector row_scale = rows.cwiseAbs().rowwise().maxCoeff();
    if ((row_scale.array() <= 0.).any()) {
        return std::nullopt;
    }
    Matrix whitened = rows.transpose();
    whitened.array().rowwise() /= row_scale.transpose().array();
    curvature.matrixL().solveInPlace(whitened);
    const Vector scaled_rhs = rhs.cwiseQuotient(row_scale);
    if (!whitened.allFinite() || !scaled_rhs.allFinite()) {
        return std::nullopt;
    }

    // With H = L Lᵀ and W = L⁻¹ E_scaledᵀ, solve
    // Wᵀ W lambda_scaled = Wᵀ L⁻¹(-g) - b_scaled.
    Matrix schur = Matrix::Zero(rows.rows(), rows.rows());
    schur.selfadjointView<Eigen::Lower>().rankUpdate(whitened.transpose());
    if (!schur.allFinite()) {
        return std::nullopt;
    }
    const Eigen::LLT<Matrix> schur_factor(schur);
    if (!usable_factor(schur_factor)) {
        return std::nullopt;
    }
    const Vector free_step = curvature.matrixL().solve(-gradient);
    const Vector scaled_dual = schur_factor.solve(whitened.transpose() * free_step - scaled_rhs);
    Vector step = curvature.matrixU().solve(free_step - whitened * scaled_dual);
    Vector dual = scaled_dual.cwiseQuotient(row_scale);
    if (!step.allFinite() || !dual.allFinite()) {
        return std::nullopt;
    }

    const Vector ep = rows * step;
    const Vector hp = hessian * step;
    const Vector et_dual = rows.transpose() * dual;
    const Vector primal_error = (ep - rhs).cwiseAbs();
    const Vector dual_error = (hp + gradient + et_dual).cwiseAbs();
    const auto within_tolerance = [&](const Vector& error, const Vector& scale) {
        const auto limit = options.absolute_tolerance + options.relative_tolerance * scale.array();
        return error.allFinite() && limit.isFinite().all() && (error.array() <= limit).all();
    };
    if (!within_tolerance(primal_error, ep.cwiseAbs().cwiseMax(rhs.cwiseAbs())) ||
        !within_tolerance(dual_error,
                          hp.cwiseAbs().cwiseMax(gradient.cwiseAbs()).cwiseMax(et_dual.cwiseAbs()))) {
        return std::nullopt;
    }
    return QuadraticProgramResult{std::move(step), std::move(dual), NumericalStatus::success,
                                  0, primal_error.maxCoeff(), dual_error.maxCoeff()};
}

std::optional<QuadraticProgramResult> solve_predicted_active_qp(
    const Matrix& hessian, const Matrix& rows, const Vector& gradient,
    const Vector& lower, const Vector& upper, const Vector& dual_hint,
    const QuadraticProgramOptions& options, bool include_contacts, Vector* corrected_hint = nullptr) {
    std::vector<Eigen::Index> selected;
    Vector targets(rows.rows());
    bool has_equality = false;
    for (Eigen::Index i = 0; i < rows.rows(); ++i) {
        const double lo = lower(i), hi = upper(i), previous = dual_hint(i);
        double target;
        if (lo == hi && std::isfinite(lo)) {
            has_equality = true;
            target = lo;
        } else if (previous < 0. && std::isfinite(lo)) {
            target = lo;
        } else if (previous > 0. && std::isfinite(hi)) {
            target = hi;
        } else if (include_contacts && lo >= 0. && std::isfinite(lo)) {
            target = lo;
        } else if (include_contacts && hi <= 0. && std::isfinite(hi)) {
            target = hi;
        } else {
            continue;
        }
        selected.push_back(i);
        targets(i) = target;
    }
    const Eigen::Index count = static_cast<Eigen::Index>(selected.size());
    if (!has_equality || count > rows.cols()) {
        return std::nullopt;
    }
    Matrix active_rows(count, rows.cols());
    Vector rhs(count);
    for (Eigen::Index j = 0; j < count; ++j) {
        const auto i = selected[static_cast<std::size_t>(j)];
        active_rows.row(j) = rows.row(i);
        rhs(j) = targets(i);
    }
    auto active = solve_equality_qp(hessian, active_rows, gradient, rhs, options);
    if (!active) {
        return std::nullopt;
    }
    const Vector values = rows * active->primal;
    Vector auxiliary = values.cwiseMax(lower).cwiseMin(upper);
    Vector multipliers = Vector::Zero(rows.rows());
    bool wrong_sign = false;
    for (Eigen::Index j = 0; j < count; ++j) {
        const auto i = selected[static_cast<std::size_t>(j)];
        const double dual = active->multipliers(j);
        if ((dual < 0. && rhs(j) != lower(i)) || (dual > 0. && rhs(j) != upper(i))) {
            if (!corrected_hint) {
                return std::nullopt;
            }
            wrong_sign = true;
        }
        auxiliary(i) = rhs(j);
        multipliers(i) = dual;
    }
    const Vector residual = (values - auxiliary).cwiseAbs();
    const Vector scale = values.cwiseAbs().cwiseMax(auxiliary.cwiseAbs());
    const auto tolerance = options.absolute_tolerance + options.relative_tolerance * scale.array();
    if (!residual.allFinite() || !tolerance.isFinite().all()) {
        return std::nullopt;
    }
    if (wrong_sign || (residual.array() > tolerance).any()) {
        if (corrected_hint) {
            corrected_hint->setZero(rows.rows());
            for (Eigen::Index j = 0; j < count; ++j) {
                const auto i = selected[static_cast<std::size_t>(j)];
                const double dual = multipliers(i);
                if (lower(i) != upper(i)) {
                    if (rhs(j) == lower(i) && dual <= 0.) {
                        (*corrected_hint)(i) = -1.;
                    } else if (rhs(j) == upper(i) && dual >= 0.) {
                        (*corrected_hint)(i) = 1.;
                    }
                }
            }
            for (Eigen::Index i = 0; i < rows.rows(); ++i) {
                if ((*corrected_hint)(i) == 0. && lower(i) != upper(i) && residual(i) > tolerance(i)) {
                    if (values(i) < lower(i)) {
                        (*corrected_hint)(i) = -1.;
                    } else if (values(i) > upper(i)) {
                        (*corrected_hint)(i) = 1.;
                    }
                }
            }
        }
        return std::nullopt;
    }
    active->multipliers = std::move(multipliers);
    active->primal_residual = residual.maxCoeff();
    return active;
}

SearchDirection solve_exact_step(const Vector& point, const Evaluation& data,
                                 const Matrix& hessian, const Bounds& variables,
                                 const Bounds& constraints, const QuadraticProgramOptions& options,
                                 const std::vector<Eigen::Index>* kept_rows,
                                 bool equalities_only, const ActiveHint* hint,
                                 const ActiveHint* first_hint) {
    const Eigen::Index n = point.size();
    const Eigen::Index m = data.constraints.value.size();
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    const auto exact_assembly_start = std::chrono::steady_clock::now();
#endif
    const Eigen::Index count = kept_rows ? static_cast<Eigen::Index>(kept_rows->size()) : n + m;
    Matrix rows(count, n);
    Vector lower(count), upper(count);
    if (!kept_rows) {
        rows.topRows(m) = data.constraints.jacobian;
        rows.bottomRows(n).setIdentity();
        lower << constraints.lower - data.constraints.value, variables.lower - point;
        upper << constraints.upper - data.constraints.value, variables.upper - point;
    } else {
        for (Eigen::Index i = 0; i < count; ++i) {
            const Eigen::Index row = (*kept_rows)[static_cast<std::size_t>(i)];
            if (row < m) {
                rows.row(i) = data.constraints.jacobian.row(row);
                lower(i) = constraints.lower(row) - data.constraints.value(row);
                upper(i) = constraints.upper(row) - data.constraints.value(row);
            } else {
                const Eigen::Index variable = row - m;
                rows.row(i).setZero();
                rows(i, variable) = 1.;
                lower(i) = variables.lower(variable) - point(variable);
                upper(i) = variables.upper(variable) - point(variable);
            }
        }
    }
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    auto& profile = detail::mutable_nonlinear_program_profile();
    const auto direct_start = Clock::now();
    profile.exact_qp_assembly_ms += Milliseconds(direct_start - exact_assembly_start).count();
    ++profile.exact_qp_calls;
#endif
    auto exact = equalities_only
                     ? solve_equality_qp(hessian, rows, data.objective.gradient, lower, options)
                     : std::nullopt;
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    if (equalities_only) {
        profile.direct_equality_qp_ms += Milliseconds(Clock::now() - direct_start).count();
        ++profile.direct_equality_qp_attempts;
        profile.direct_equality_qp_successes += exact.has_value();
    }
#endif
    // A predicted working set is only a candidate. The same QP remains
    // available to the dense splitting solver when a KKT check fails.
    if (!exact && !equalities_only && hint && n >= 16 && m > 0) {
        Vector dual_hint(count);
        const auto predict = [&](const ActiveHint& guess, Vector* corrected = nullptr) {
            for (Eigen::Index i = 0; i < count; ++i) {
                const auto row = kept_rows ? (*kept_rows)[static_cast<std::size_t>(i)] : i;
                dual_hint(i) = row < m ? guess.constraints(row) : guess.variables(row - m);
            }
            return solve_predicted_active_qp(hessian, rows, data.objective.gradient,
                                             lower, upper, dual_hint, options, true, corrected);
        };
        if (first_hint) {
            Vector corrected;
            exact = predict(*first_hint, &corrected);
            if (!exact && corrected.size() != 0) {
                exact = solve_predicted_active_qp(hessian, rows, data.objective.gradient,
                                                  lower, upper, corrected, options, false);
            }
        }
        if (!exact) {
            exact = predict(*hint);
        }
    }
    if (!exact) {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        const auto setup_start = Clock::now();
        PreparedQuadraticProgram solver(hessian, rows, options);
        const auto solve_start = Clock::now();
        profile.exact_qp_setup_ms += Milliseconds(solve_start - setup_start).count();
        exact = solver.solve(data.objective.gradient, lower, upper);
        profile.exact_qp_solve_ms += Milliseconds(Clock::now() - solve_start).count();
        ++profile.exact_qp_solve_attempts;
        profile.exact_qp_iterations += exact->iterations;
        profile.exact_qp_budget_exhaustions += exact->status == NumericalStatus::max_iterations;
#else
        exact = PreparedQuadraticProgram(hessian, rows, options)
                     .solve(data.objective.gradient, lower, upper);
#endif
    }
    if (exact->status != NumericalStatus::success) {
        return {{}, {}, {}, false};
    }
    if (!kept_rows) {
        return {std::move(exact->primal), exact->multipliers.head(m), exact->multipliers.tail(n),
                true};
    }
    Vector constraint_dual = Vector::Zero(m), variable_dual = Vector::Zero(n);
    for (Eigen::Index i = 0; i < count; ++i) {
        const Eigen::Index row = (*kept_rows)[static_cast<std::size_t>(i)];
        if (row < m) {
            constraint_dual(row) = exact->multipliers(i);
        } else {
            variable_dual(row - m) = exact->multipliers(i);
        }
    }
    return {std::move(exact->primal), std::move(constraint_dual), std::move(variable_dual), true};
}

SearchDirection quadratic_step(const Vector& point, const Evaluation& data, const Matrix& hessian,
                               const Bounds& variables, const Bounds& constraints,
                               const std::vector<ConstraintSide>& sides, double penalty,
                               const QuadraticProgramOptions& options,
                               const SubproblemRows& qp_rows, const ActiveHint& hint,
                               const ActiveHint* first_hint) {
    const Eigen::Index n = point.size();
    const Eigen::Index m = data.constraints.value.size();
    const bool variables_are_unbounded = !variables.lower.array().isFinite().any() &&
                                         !variables.upper.array().isFinite().any();
    if (sides.empty() && variables_are_unbounded) {
        // With no finite linearized sides, the SQP subproblem is simply
        // H p = -g. Keep the general QP path as a numerical fallback.
        Eigen::LDLT<Matrix> factorization(hessian);
        if (factorization.info() == Eigen::Success && factorization.vectorD().allFinite() &&
            factorization.vectorD().minCoeff() > 0.0) {
            Vector step = factorization.solve(-data.objective.gradient);
            if (factorization.info() == Eigen::Success && step.allFinite()) {
                const Vector hessian_step = hessian * step;
                const Vector residual = hessian_step + data.objective.gradient;
                const Vector scale =
                    hessian_step.cwiseAbs().cwiseMax(data.objective.gradient.cwiseAbs());
                if (residual.allFinite() &&
                    (residual.cwiseAbs().array() <=
                     options.absolute_tolerance + options.relative_tolerance * scale.array())
                        .all()) {
                    return {std::move(step), Vector::Zero(m), Vector::Zero(n), true};
                }
            }
        }
    }
    if (m == 0 && sides.empty() && !variables_are_unbounded) {
        auto bounded = bound_constrained_step(hessian, data.objective.gradient,
                                              variables.lower - point, variables.upper - point,
                                              options);
        if (bounded.solved)
            return bounded;
    }

    // Unbounded rows do not affect the mathematical subproblem. Their
    // presence changes ADMM scaling and steps, so retry the full formulation
    // if the compact one fails before introducing a relaxation.
    const auto count_kept = static_cast<Eigen::Index>(qp_rows.indices.size());
    if (count_kept > 0 && count_kept < n + m) {
        auto compact = solve_exact_step(point, data, hessian, variables, constraints, options,
                                        &qp_rows.indices, qp_rows.equalities_only, &hint, first_hint);
        if (compact.solved) {
            return compact;
        }
    }
    auto exact = solve_exact_step(point, data, hessian, variables, constraints, options, nullptr,
                                  count_kept == n + m && qp_rows.equalities_only,
                                  count_kept == n + m ? &hint : nullptr, first_hint);
    if (exact.solved) {
        return exact;
    }

    // A nonnegative common relaxation makes the linearized constraints
    // attainable and represents the maximum constraint violation in the merit.
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    const auto relaxed_assembly_start = std::chrono::steady_clock::now();
#endif
    const auto count = static_cast<Eigen::Index>(sides.size());
    Matrix relaxed_hessian = Matrix::Zero(n + 1, n + 1);
    relaxed_hessian.topLeftCorner(n, n) = hessian;
    Matrix relaxed_rows = Matrix::Zero(count + n + 1, n + 1);
    relaxed_rows.bottomRightCorner(n + 1, n + 1).setIdentity();
    Vector lower = Vector::Constant(count + n + 1, -infinity);
    Vector upper = Vector::Constant(count + n + 1, infinity);
    for (Eigen::Index i = 0; i < count; ++i) {
        const auto side = sides[i];
        relaxed_rows.row(i).head(n) = data.constraints.jacobian.row(side.row);
        if (side.side == Side::lower) {
            relaxed_rows(i, n) = 1.;
            lower(i) = constraints.lower(side.row) - data.constraints.value(side.row);
        } else {
            relaxed_rows(i, n) = -1.;
            upper(i) = constraints.upper(side.row) - data.constraints.value(side.row);
        }
    }
    lower.segment(count, n) = variables.lower - point;
    upper.segment(count, n) = variables.upper - point;
    lower.tail(1).setZero();
    Vector q(n + 1);
    q << data.objective.gradient, penalty;
    Vector initial = Vector::Zero(n + 1);
    initial(n) = violation(data.constraints.value, constraints);
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    {
        auto& profile = detail::mutable_nonlinear_program_profile();
        profile.relaxed_qp_assembly_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                      relaxed_assembly_start)
                .count();
        ++profile.relaxed_qp_calls;
    }
    const auto relaxed_setup_start = std::chrono::steady_clock::now();
    PreparedQuadraticProgram relaxed_solver(std::move(relaxed_hessian), std::move(relaxed_rows),
                                            options);
    const auto relaxed_setup_end = std::chrono::steady_clock::now();
    {
        auto& profile = detail::mutable_nonlinear_program_profile();
        profile.relaxed_qp_setup_ms +=
            std::chrono::duration<double, std::milli>(relaxed_setup_end - relaxed_setup_start)
                .count();
    }
    const auto relaxed_solve_start = std::chrono::steady_clock::now();
    auto elastic = relaxed_solver.solve(q, lower, upper, initial);
    {
        auto& profile = detail::mutable_nonlinear_program_profile();
        profile.relaxed_qp_solve_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                      relaxed_solve_start)
                .count();
        profile.relaxed_qp_iterations += elastic.iterations;
        profile.relaxed_qp_budget_exhaustions += elastic.status == NumericalStatus::max_iterations;
    }
#else
    auto elastic =
        PreparedQuadraticProgram(std::move(relaxed_hessian), std::move(relaxed_rows), options)
            .solve(q, lower, upper, initial);
#endif
    if (elastic.status != NumericalStatus::success) {
        return {{}, {}, {}, false};
    }
    Vector dual = Vector::Zero(m);
    for (Eigen::Index i = 0; i < count; ++i) {
        dual(sides[i].row) += elastic.multipliers(i);
    }
    return {elastic.primal.head(n), std::move(dual), elastic.multipliers.segment(count, n), true};
}

struct BfgsUpdate {
    Vector positive;
    Vector negative;
};

std::optional<BfgsUpdate> bfgs_update(const Vector& product, const Vector& step,
                                      const Vector& gradient_change) {
    const double quadratic = step.dot(product);
    const double curvature = step.dot(gradient_change);
    if (!(quadratic > 0.) || !std::isfinite(quadratic) || !std::isfinite(curvature)) {
        return std::nullopt;
    }
    const double weight = curvature >= 0.2 * quadratic ? 1. : 0.8 / (1. - curvature / quadratic);
    const Vector adjusted = weight * gradient_change + (1. - weight) * product;
    const double denominator = step.dot(adjusted);
    if (denominator > 0. && std::isfinite(denominator)) {
        return BfgsUpdate{adjusted / std::sqrt(denominator), product / std::sqrt(quadratic)};
    }
    return std::nullopt;
}

void damped_bfgs(Matrix& hessian, const Vector& step, const Vector& gradient_change) {
    if (const auto update = bfgs_update(hessian * step, step, gradient_change)) {
        const Matrix next = hessian + update->positive * update->positive.transpose() -
                            update->negative * update->negative.transpose();
        if (next.allFinite()) {
            hessian = 0.5 * (next + next.transpose());
            hessian.diagonal().array() += 1e-10;
        }
    }
}

// A shooting solve starts at identity curvature. Retain the same additive
// Powell BFGS terms as the dense update until they reach the fixed capacity.
struct ShootingCurvature {
    static constexpr Eigen::Index capacity = 24;
    Matrix directions;
    Eigen::Index rank{0};

    explicit ShootingCurvature(Eigen::Index size) : directions(size, capacity) {}

    double diagonal_shift() const {
        return static_cast<double>(rank / 2) * 1e-10;
    }

    Vector apply(const Vector& value) const {
        Vector image = (1.0 + diagonal_shift()) * value;
        if (rank != 0) {
            const auto used = directions.leftCols(rank);
            Vector coefficients = used.transpose() * value;
            for (Eigen::Index j = 1; j < rank; j += 2) {
                coefficients(j) = -coefficients(j);
            }
            image.noalias() += used * coefficients;
        }
        return image;
    }

    bool append(const BfgsUpdate& update) {
        if (rank == capacity || !update.positive.allFinite() || !update.negative.allFinite() ||
            update.positive.cwiseAbs().maxCoeff() > 0x1p500 ||
            update.negative.cwiseAbs().maxCoeff() > 0x1p500) {
            return false;
        }
        directions.col(rank++) = update.positive;
        directions.col(rank++) = update.negative;
        return true;
    }

    Matrix dense() const {
        const auto n = directions.rows();
        Matrix result = Matrix::Identity(n, n);
        for (Eigen::Index j = 0; j < rank; j += 2) {
            const Matrix next = result + directions.col(j) * directions.col(j).transpose() -
                                directions.col(j + 1) * directions.col(j + 1).transpose();
            result = 0.5 * (next + next.transpose());
            result.diagonal().array() += 1e-10;
        }
        return result;
    }
};

bool positive(double x) {
    return x > 0. && std::isfinite(x);
}

} // namespace

NonlinearProgramResult detail::solve_nonlinear_program_with_hint(
    const NonlinearProgram& problem, const Vector& initial, const NonlinearProgramOptions& options,
    const NonlinearActiveHint* first_hint, const NonlinearBandedCurvature* initial_curvature,
    const ShootingQpLayout* shooting_layout, const SparseConstraintCallback* sparse_constraints) {
    if (!problem.objective || initial.size() == 0 || !initial.allFinite() ||
        options.maximum_iterations < 0 || options.maximum_line_search_steps < 1 ||
        !positive(options.feasibility_tolerance) || !positive(options.optimality_tolerance) ||
        !positive(options.initial_penalty)) {
        throw std::invalid_argument("Invalid nonlinear program or SQP options");
    }
    const auto variables = bounds(problem.lower_variables, problem.upper_variables, initial.size());
    NonlinearProgramResult result;
    result.solution = initial.cwiseMax(variables.lower).cwiseMin(variables.upper);
    auto starting_evaluation = evaluate_finite(problem, result.solution, -1, sparse_constraints);
    ++result.function_evaluations;
    if (!starting_evaluation) {
        result.message = "Nonfinite nonlinear program at the initial point";
        return result;
    }
    auto current = std::move(*starting_evaluation);
    const auto m = current.constraints.value.size();
    const auto constraints = bounds(problem.lower_constraints, problem.upper_constraints, m);
    const auto sides = finite_sides(constraints);
    const auto n = initial.size();
    SubproblemRows qp_rows;
    qp_rows.indices.reserve(static_cast<std::size_t>(n + m));
    for (Eigen::Index i = 0; i < m; ++i) {
        if (std::isfinite(constraints.lower(i)) || std::isfinite(constraints.upper(i))) {
            qp_rows.indices.push_back(i);
            qp_rows.equalities_only &= constraints.lower(i) == constraints.upper(i);
        }
    }
    for (Eigen::Index i = 0; i < n; ++i) {
        if (std::isfinite(variables.lower(i)) || std::isfinite(variables.upper(i))) {
            qp_rows.indices.push_back(m + i);
            qp_rows.equalities_only &= variables.lower(i) == variables.upper(i);
        }
    }
    result.variable_multipliers = Vector::Zero(n);
    result.constraint_multipliers = Vector::Zero(m);
    Vector accepted_constraint_hint = result.constraint_multipliers;
    Vector accepted_variable_hint = result.variable_multipliers;
    const ActiveHint active_hint{accepted_constraint_hint, accepted_variable_hint};
    if (first_hint && (first_hint->constraints.size() != m || first_hint->variables.size() != n ||
                       !first_hint->constraints.allFinite() || !first_hint->variables.allFinite())) {
        first_hint = nullptr;
    }
    auto qp_options = options.quadratic_program;
    qp_options.absolute_tolerance =
        std::min(qp_options.absolute_tolerance, 0.1 * options.feasibility_tolerance);
    qp_options.relative_tolerance =
        std::min(qp_options.relative_tolerance,
                 0.1 * std::min(options.feasibility_tolerance, options.optimality_tolerance));
    const Eigen::Index node_size = initial_curvature ? initial_curvature->diagonal.rows() : 0;
    bool try_initial_hessian =
        node_size > 0 && n % node_size == 0 && initial_curvature->diagonal.cols() == n &&
        initial_curvature->lower.rows() == node_size &&
        initial_curvature->lower.cols() == n - node_size &&
        initial_curvature->diagonal.allFinite() && initial_curvature->lower.allFinite();
    const bool bounded_variables = variables.lower.array().isFinite().any() ||
                                   variables.upper.array().isFinite().any();
    Matrix hessian;
    std::optional<BandedBoxSolves> banded;
    std::optional<ShootingCurvature> shooting;
    if (shooting_layout && shooting_layout->intervals >= 16 && n >= 64) {
        shooting.emplace(n);
    } else if (try_initial_hessian && m == 0 && n >= 64 && n / node_size >= 8 &&
        initial_curvature->diagonal.cwiseAbs().maxCoeff() <= 0x1p500 &&
        initial_curvature->lower.cwiseAbs().maxCoeff() <= 0x1p500) {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        const auto start = std::chrono::steady_clock::now();
#endif
        banded.emplace(*initial_curvature);
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        detail::mutable_nonlinear_program_profile().banded_setup_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
#endif
    } else {
        hessian = try_initial_hessian ? initial_curvature->dense() : Matrix::Identity(n, n).eval();
    }
    const auto use_dense_hessian = [&] {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        const auto start = std::chrono::steady_clock::now();
        auto& profile = detail::mutable_nonlinear_program_profile();
        ++profile.banded_model_fallbacks;
#endif
        hessian = initial_curvature->dense();
        banded->materialize(hessian);
        banded.reset();
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        profile.banded_materialization_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
#endif
    };
    const auto materialize_shooting_hessian = [&] {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        const auto start = std::chrono::steady_clock::now();
        auto& profile = detail::mutable_nonlinear_program_profile();
        ++profile.shooting_dense_materializations;
#endif
        hessian = shooting->dense();
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        profile.shooting_dense_materialization_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
#endif
    };
    double penalty = options.initial_penalty;
    bool retry_dense_shooting_step = false;

    const auto check_diagnostics = [&] {
        if (update_diagnostics(result, current, variables, constraints, options)) {
            return true;
        }
        result.status = NumericalStatus::numerical_failure;
        result.message = "Unrepresentable SQP optimality diagnostic";
        return false;
    };

    const auto diagnostics_met = [&] {
        return result.feasibility_residual <= options.feasibility_tolerance &&
               result.stationarity_residual <= options.optimality_tolerance &&
               result.complementarity_residual <= options.optimality_tolerance;
    };
    for (;;) {
        if (!check_diagnostics()) {
            return result;
        }
        if (diagnostics_met()) {
            result.status = NumericalStatus::success;
            return result;
        }
        // Initial multipliers may be zero, and an accepted QP step carries
        // multipliers for its quadratic model rather than the true gradient
        // at the new point. Certify the retained box point before spending
        // another iteration, including after the final allowed update.
        if (m == 0 && bounded_variables &&
            box_stationary(result.solution, variables, current.objective.gradient,
                           options.optimality_tolerance)) {
            result.variable_multipliers =
                box_multipliers(result.solution, variables, current.objective.gradient);
            if (!check_diagnostics()) {
                return result;
            }
            if (diagnostics_met()) {
                result.status = NumericalStatus::success;
                return result;
            }
        }
        if (result.iterations >= options.maximum_iterations) {
            result.status = NumericalStatus::max_iterations;
            result.message = "SQP iteration limit reached";
            return result;
        }

        SearchDirection direction{{}, {}, {}, false};
        bool structured_shooting_step = false;
        if (shooting && !retry_dense_shooting_step) {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
            auto& profile = detail::mutable_nonlinear_program_profile();
            ++profile.shooting_structured_attempts;
            const auto start = std::chrono::steady_clock::now();
#endif
            const Bounds shifted_constraints{constraints.lower - current.constraints.value,
                                              constraints.upper - current.constraints.value};
            const Bounds shifted_variables{variables.lower - result.solution,
                                            variables.upper - result.solution};
            const auto preserves_finite_sides = [](const Bounds& original, const Bounds& shifted) {
                return !(original.lower.array().isFinite() && !shifted.lower.array().isFinite()).any() &&
                       !(original.upper.array().isFinite() && !shifted.upper.array().isFinite()).any();
            };
            std::optional<QuadraticProgramResult> qp;
            if (preserves_finite_sides(constraints, shifted_constraints) &&
                preserves_finite_sides(variables, shifted_variables)) {
                const auto solve = [&](const auto& jacobian) {
                    return detail::solve_structured_shooting_qp(
                        *shooting_layout, jacobian, current.objective.gradient,
                        shifted_constraints.lower, shifted_constraints.upper, shifted_variables.lower,
                        shifted_variables.upper, shooting->directions, shooting->rank,
                        shooting->diagonal_shift(), first_hint, active_hint, qp_options);
                };
                qp = current.sparse_jacobian ? solve(*current.sparse_jacobian)
                                             : solve(current.constraints.jacobian);
            }
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
            profile.shooting_structured_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            profile.shooting_structured_successes += qp.has_value();
            profile.shooting_structured_updated_successes += qp.has_value() && shooting->rank != 0;
#endif
            if (qp) {
                direction = {std::move(qp->primal), qp->multipliers.head(m),
                             qp->multipliers.tail(n), true};
                structured_shooting_step = true;
            }
        }
        if (banded) {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
            auto& profile = detail::mutable_nonlinear_program_profile();
            ++profile.banded_qp_calls;
            const auto start = std::chrono::steady_clock::now();
#endif
            direction = bound_constrained_step(hessian, current.objective.gradient,
                                               variables.lower - result.solution,
                                               variables.upper - result.solution, qp_options,
                                               &*banded);
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
            profile.banded_solve_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            profile.banded_qp_successes += direction.solved;
            profile.banded_qp_low_rank_successes += direction.solved && banded->has_updates();
#endif
            if (!direction.solved) {
                use_dense_hessian();
            }
        }
        if (!direction.solved) {
            current.materialize_jacobian();
            if (shooting && hessian.size() == 0) {
                materialize_shooting_hessian();
            }
            direction = quadratic_step(result.solution, current, hessian, variables, constraints,
                                       sides, penalty, qp_options, qp_rows, active_hint, first_hint);
        }
        first_hint = nullptr;
        if (!direction.solved) {
            if (try_initial_hessian) {
                banded.reset();
                hessian.setIdentity(n, n);
                try_initial_hessian = false;
                continue;
            }
            result.status = NumericalStatus::tolerance_not_met;
            result.message = "SQP quadratic subproblem did not converge";
            return result;
        }
        result.variable_multipliers = direction.variable_dual;
        result.constraint_multipliers = direction.constraint_dual;
        if (!check_diagnostics()) {
            return result;
        }
        if (result.feasibility_residual <= options.feasibility_tolerance &&
            result.stationarity_residual <= options.optimality_tolerance &&
            result.complementarity_residual <= options.optimality_tolerance) {
            result.status = NumericalStatus::success;
            return result;
        }

        bool clipped = false;
        if (bounded_variables) {
            const auto lower_step = variables.lower - result.solution;
            const auto upper_step = variables.upper - result.solution;
            clipped = (direction.step.array() < lower_step.array()).any() ||
                      (direction.step.array() > upper_step.array()).any();
            if (clipped) {
                direction.step = direction.step.cwiseMax(lower_step).cwiseMin(upper_step);
            }
        }
        const double model_violation =
            violation(current.linearized_constraints(direction.step), constraints);
        const double initial_violation = violation(current.constraints.value, constraints);
        const double previous_penalty = penalty;
        penalty = std::max(penalty, 1.1 * direction.constraint_dual.lpNorm<1>() + 1.);
        double predicted = -current.objective.gradient.dot(direction.step) +
                           penalty * (initial_violation - model_violation);
        bool gradient_recovery = false;
        if (clipped && m == 0 && !positive(predicted)) {
            // A QP can meet its tolerances with a small outward step.
            // If clipping removes descent, try a projected gradient instead.
            Vector diagonal = banded ? banded->diagonal() : hessian.diagonal().eval();
            diagonal = diagonal.unaryExpr([](double value) {
                return std::isfinite(value) ? std::max(1.0, value) : 1.0;
            });
            const Vector scaled_gradient = current.objective.gradient.cwiseQuotient(diagonal);
            const Vector projected = (result.solution - scaled_gradient)
                                         .cwiseMax(variables.lower)
                                         .cwiseMin(variables.upper);
            direction.step = projected - result.solution;
            predicted = -current.objective.gradient.dot(direction.step);
            gradient_recovery = direction.step.allFinite() && positive(predicted);
            if (!gradient_recovery) {
                predicted = 0.0;
            }
        }
        double alpha = 1.;
        bool accepted = false;
        for (Eigen::Index line = 0; predicted > 0. && line < options.maximum_line_search_steps;
             ++line, alpha *= 0.5) {
            const Vector trial = (result.solution + alpha * direction.step)
                                     .cwiseMax(variables.lower)
                                     .cwiseMin(variables.upper);
            auto candidate = evaluate_finite(problem, trial, m, sparse_constraints);
            ++result.function_evaluations;
            if (!candidate) {
                continue;
            }
            const double decrease =
                current.objective.value - candidate->objective.value +
                penalty *
                    (initial_violation - violation(candidate->constraints.value, constraints));
            if (decrease >= 1e-4 * alpha * predicted) {
                const Vector delta = lagrangian_gradient(*candidate, direction.constraint_dual) -
                                     lagrangian_gradient(current, direction.constraint_dual);
                const Vector step = trial - result.solution;
                if (banded && !bounded_variables) {
                    // Retain the previous first-step specialization for unbounded MHE.
                    hessian = initial_curvature->dense();
                    banded.reset();
                }
                if (shooting) {
                    if (const auto update = bfgs_update(shooting->apply(step), step, delta)) {
                        if (!shooting->append(*update)) {
                            if (hessian.size() == 0) {
                                materialize_shooting_hessian();
                            }
                            shooting.reset();
                            damped_bfgs(hessian, step, delta);
                        }
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
                        else {
                            auto& profile = detail::mutable_nonlinear_program_profile();
                            profile.shooting_max_rank = std::max(profile.shooting_max_rank,
                                                                 static_cast<std::size_t>(shooting->rank));
                        }
#endif
                    }
                    if (shooting) {
                        // The next point uses the updated model. A dense miss at
                        // this point is only a temporary representation.
                        hessian.resize(0, 0);
                    }
                } else if (banded) {
                    if (const auto update = bfgs_update(banded->apply(step), step, delta);
                        update && !banded->append(update->positive, update->negative)) {
                        use_dense_hessian();
                        damped_bfgs(hessian, step, delta);
                    }
                } else {
                    damped_bfgs(hessian, step, delta);
                }
                if (gradient_recovery) {
                    direction.variable_dual = box_multipliers(trial, variables, candidate->objective.gradient);
                    result.variable_multipliers = direction.variable_dual;
                }
                result.solution = trial;
                current = std::move(*candidate);
                accepted_constraint_hint = direction.constraint_dual;
                accepted_variable_hint = direction.variable_dual;
                retry_dense_shooting_step = false;
                accepted = true;
                break;
            }
        }
        if (!accepted && try_initial_hessian) {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
            if (banded) {
                ++detail::mutable_nonlinear_program_profile().banded_model_fallbacks;
            }
#endif
            banded.reset();
            hessian.setIdentity(n, n);
            try_initial_hessian = false;
            result.variable_multipliers.setZero();
            result.constraint_multipliers.setZero();
            penalty = options.initial_penalty;
            continue;
        }
        if (!accepted && banded) {
            use_dense_hessian();
            result.variable_multipliers = accepted_variable_hint;
            result.constraint_multipliers = accepted_constraint_hint;
            continue;
        }
        if (!accepted && structured_shooting_step) {
            retry_dense_shooting_step = true;
            penalty = previous_penalty;
            result.variable_multipliers = accepted_variable_hint;
            result.constraint_multipliers = accepted_constraint_hint;
            continue;
        }
        try_initial_hessian = false;
        ++result.iterations;
        if (!accepted) {
            if (initial_violation > options.feasibility_tolerance &&
                penalty < 1e6 * options.initial_penalty) {
                penalty *= 10.;
                continue;
            }
            result.status = NumericalStatus::tolerance_not_met;
            result.message =
                "SQP merit line search did not reduce the objective and constraint residual";
            return result;
        }
    }
}

NonlinearProgramResult solve_nonlinear_program(const NonlinearProgram& problem,
                                               const Vector& initial,
                                               const NonlinearProgramOptions& options) {
    return detail::solve_nonlinear_program_with_hint(problem, initial, options, nullptr);
}

} // namespace control_library

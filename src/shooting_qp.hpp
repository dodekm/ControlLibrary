#pragma once

#include "nonlinear_program_internal.hpp"
#include "nonlinear_program_profile.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace control_library::detail {
namespace shooting_qp_detail {

using Index = Eigen::Index;
using Rows = SparseConstraintJacobian;
using Columns = Eigen::SparseMatrix<double, Eigen::ColMajor, Index>;
constexpr double infinity = std::numeric_limits<double>::infinity();

struct RowBounds {
    Index original;
    double lower;
    double upper;
};

struct Step {
    Vector primal;
    Vector dual;
};

inline bool usable_correction(const Eigen::SelfAdjointEigenSolver<Matrix>& factor, Index rank) {
    if (factor.info() != Eigen::Success) {
        return false;
    }
    const auto magnitudes = factor.eigenvalues().cwiseAbs();
    return (factor.eigenvalues().array() < 0.0).count() == rank / 2 &&
           magnitudes.minCoeff() >
               std::sqrt(std::numeric_limits<double>::epsilon()) * magnitudes.maxCoeff();
}

inline Vector curvature_product(const Vector& value, const Matrix& directions, Index rank,
                                double beta) {
    Vector result = beta * value;
    if (rank != 0) {
        const auto update = directions.leftCols(rank);
        Vector coefficients = update.transpose() * value;
        for (Index j = 1; j < rank; j += 2) {
            coefficients(j) = -coefficients(j);
        }
        result.noalias() += update * coefficients;
    }
    return result;
}

inline std::optional<Step> solve_equalities(const Rows& rows,
                                            const std::vector<Index>& selected,
                                            const Vector& targets, const Vector& gradient,
                                            const Matrix& directions, Index rank, double beta) {
    const Index count = static_cast<Index>(selected.size());
    if (count == 0 || count > rows.cols()) {
        return std::nullopt;
    }

    std::vector<Eigen::Triplet<double, Index>> entries;
    Vector scales(count), rhs(count);
    for (Index i = 0; i < count; ++i) {
        const auto row = selected[static_cast<std::size_t>(i)];
        double scale = 0.0;
        for (Rows::InnerIterator entry(rows, row); entry; ++entry) {
            scale = std::max(scale, std::abs(entry.value()));
        }
        if (!(scale > 0.0) || !std::isfinite(scale)) {
            return std::nullopt;
        }
        scales(i) = scale;
        rhs(i) = targets(row) / scale;
        for (Rows::InnerIterator entry(rows, row); entry; ++entry) {
            entries.emplace_back(i, entry.col(), entry.value() / scale);
        }
    }
    if (!rhs.allFinite()) {
        return std::nullopt;
    }
    Rows equalities(count, rows.cols());
    equalities.setFromTriplets(entries.begin(), entries.end());
    const Columns transpose = equalities.transpose();
    const Columns gram = equalities * transpose;
    const Eigen::SimplicialLDLT<Columns, Eigen::Lower, Eigen::NaturalOrdering<Index>> factor(gram);
    constexpr double eps = std::numeric_limits<double>::epsilon();
    if (factor.info() != Eigen::Success || !factor.vectorD().allFinite() ||
        !(factor.vectorD().minCoeff() > std::sqrt(eps) * factor.vectorD().maxCoeff())) {
        return std::nullopt;
    }
    const Vector unconstrained = -gradient / beta;
    Vector dual = beta * factor.solve(equalities * unconstrained - rhs);
    Vector primal = unconstrained - (transpose * dual) / beta;
    if (!primal.allFinite() || !dual.allFinite()) {
        return std::nullopt;
    }

    if (rank != 0) {
        // Project H0^{-1} U onto the equality nullspace without forming that basis.
        // Here H0 = beta I, and H = H0 + U diag(+1,-1,...) U^T.
        const auto update = directions.leftCols(rank);
        const Matrix z = factor.solve(equalities * update);
        const Matrix free_update = (update - transpose * z) / beta;
        if (!z.allFinite() || !free_update.allFinite()) {
            return std::nullopt;
        }
        Matrix correction = update.transpose() * free_update;
        correction = (0.5 * correction + 0.5 * correction.transpose()).eval();
        for (Index j = 0; j < rank; ++j) {
            correction(j, j) += (j % 2 == 0 ? 1.0 : -1.0);
        }
        if (!correction.allFinite()) {
            return std::nullopt;
        }
        const Eigen::SelfAdjointEigenSolver<Matrix> small(correction);
        if (!usable_correction(small, rank)) {
            return std::nullopt;
        }
        Vector coordinates = small.eigenvectors().transpose() * (update.transpose() * primal);
        coordinates.array() /= small.eigenvalues().array();
        const Vector correction_step = small.eigenvectors() * coordinates;
        primal.noalias() -= free_update * correction_step;
        dual.noalias() -= z * correction_step;
    }
    dual.array() /= scales.array();
    if (!primal.allFinite() || !dual.allFinite()) {
        return std::nullopt;
    }
    return Step{std::move(primal), std::move(dual)};
}

inline std::optional<QuadraticProgramResult> verify_step(
    const Rows& rows, const std::vector<RowBounds>& metadata, const Vector& gradient,
    const Matrix& directions, Index rank, double beta, const Vector& primal, const Vector& dual,
    Index original_rows, const QuadraticProgramOptions& options, std::size_t iterations) {
    if (!primal.allFinite() || !dual.allFinite()) {
        return std::nullopt;
    }
    const Vector values = rows * primal;
    if (!values.allFinite()) {
        return std::nullopt;
    }
    double primal_residual = 0.0;
    Vector multipliers = Vector::Zero(original_rows);
    for (Index i = 0; i < values.size(); ++i) {
        const auto& row = metadata[static_cast<std::size_t>(i)];
        const double target = dual(i) < 0.0 ? row.lower :
                              dual(i) > 0.0 ? row.upper :
                                              std::clamp(values(i), row.lower, row.upper);
        const double error = std::abs(values(i) - target);
        const double scale = std::max(std::abs(values(i)), std::abs(target));
        const double limit = options.absolute_tolerance + options.relative_tolerance * scale;
        if (!std::isfinite(error) || !std::isfinite(limit) || error > limit) {
            return std::nullopt;
        }
        primal_residual = std::max(primal_residual, error);
        multipliers(row.original) = dual(i);
    }
    const Vector hp = curvature_product(primal, directions, rank, beta);
    const Vector aty = rows.transpose() * dual;
    const Vector stationarity = (hp + gradient + aty).cwiseAbs();
    const auto scale = hp.cwiseAbs().cwiseMax(gradient.cwiseAbs()).cwiseMax(aty.cwiseAbs());
    const auto limit = options.absolute_tolerance + options.relative_tolerance * scale.array();
    if (!stationarity.allFinite() || !limit.isFinite().all() ||
        !(stationarity.array() <= limit).all()) {
        return std::nullopt;
    }
    return QuadraticProgramResult{primal, std::move(multipliers), NumericalStatus::success,
                                  iterations, primal_residual, stationarity.maxCoeff()};
}

inline std::optional<QuadraticProgramResult> polish_split(
    const Rows& rows, const std::vector<RowBounds>& metadata, const Vector& gradient,
    const Matrix& directions, Index rank, double beta, const Vector& split_dual,
    Index original_rows, const QuadraticProgramOptions& options, std::size_t iterations) {
    std::vector<Index> selected;
    Vector targets(rows.rows());
    for (Index i = 0; i < rows.rows(); ++i) {
        const auto& row = metadata[static_cast<std::size_t>(i)];
        if (row.lower == row.upper || (split_dual(i) < 0 && std::isfinite(row.lower))) {
            targets(i) = row.lower;
        } else if (split_dual(i) > 0 && std::isfinite(row.upper)) {
            targets(i) = row.upper;
        } else {
            continue;
        }
        selected.push_back(i);
    }
    const auto candidate = solve_equalities(rows, selected, targets, gradient, directions, rank, beta);
    if (!candidate) {
        return std::nullopt;
    }
    Vector dual = Vector::Zero(rows.rows());
    for (Index j = 0; j < static_cast<Index>(selected.size()); ++j) {
        const auto i = selected[static_cast<std::size_t>(j)];
        const auto& row = metadata[static_cast<std::size_t>(i)];
        const double value = candidate->dual(j);
        if ((value < 0 && targets(i) != row.lower) ||
            (value > 0 && targets(i) != row.upper)) {
            return std::nullopt;
        }
        dual(i) = value;
    }
    return verify_step(rows, metadata, gradient, directions, rank, beta, candidate->primal,
                       dual, original_rows, options, iterations);
}

inline std::optional<QuadraticProgramResult> solve_split(
    const Rows& rows, const std::vector<RowBounds>& metadata, const Vector& gradient,
    const Matrix& directions, Index rank, double beta, Index original_rows,
    const QuadraticProgramOptions& options) {
    Rows scaled_rows = rows;
    Vector scales(rows.rows()), lower(rows.rows()), upper(rows.rows());
    for (Index i = 0; i < rows.rows(); ++i) {
        const auto& row = metadata[static_cast<std::size_t>(i)];
        double scale = 0.0;
        for (Rows::InnerIterator entry(rows, i); entry; ++entry) {
            scale = std::max(scale, std::abs(entry.value()));
        }
        if (scale == 0.0) {
            if (row.lower > 0.0 || row.upper < 0.0) {
                return std::nullopt;
            }
            scale = 1.0;
        }
        scales(i) = scale;
        lower(i) = row.lower / scale;
        upper(i) = row.upper / scale;
        if ((std::isfinite(row.lower) && !std::isfinite(lower(i))) ||
            (std::isfinite(row.upper) && !std::isfinite(upper(i)))) {
            return std::nullopt;
        }
        for (Rows::InnerIterator entry(scaled_rows, i); entry; ++entry) {
            entry.valueRef() /= scale;
        }
    }

    // The local constraint graph is sparse. AMD accounts for the public shooting
    // decision order (all states followed by all inputs).
    const Columns transpose = scaled_rows.transpose();
    Columns system = transpose * scaled_rows;
    system *= options.rho;
    for (Index i = 0; i < rows.cols(); ++i) {
        system.coeffRef(i, i) += beta + options.sigma;
    }
    system.makeCompressed();
    for (Index i = 0; i < system.nonZeros(); ++i) {
        if (!std::isfinite(system.valuePtr()[i])) {
            return std::nullopt;
        }
    }
    const Eigen::SimplicialLDLT<Columns> factor(system);
    if (factor.info() != Eigen::Success || !factor.vectorD().allFinite() ||
        !(factor.vectorD().minCoeff() > 0.0)) {
        return std::nullopt;
    }

    const auto update = directions.leftCols(rank);
    Matrix inverse_update, transformed_update;
    if (rank != 0) {
        inverse_update = factor.solve(update);
        if (factor.info() != Eigen::Success || !inverse_update.allFinite()) {
            return std::nullopt;
        }
        Matrix correction = update.transpose() * inverse_update;
        correction = (0.5 * correction + 0.5 * correction.transpose()).eval();
        for (Index j = 0; j < rank; ++j) {
            correction(j, j) += (j % 2 == 0 ? 1.0 : -1.0);
        }
        if (!correction.allFinite()) {
            return std::nullopt;
        }
        const Eigen::SelfAdjointEigenSolver<Matrix> small(correction);
        if (!usable_correction(small, rank)) {
            return std::nullopt;
        }
        transformed_update = inverse_update * small.eigenvectors();
        transformed_update.array().rowwise() /= small.eigenvalues().transpose().array();
        inverse_update.noalias() = update * small.eigenvectors();
        if (!transformed_update.allFinite() || !inverse_update.allFinite()) {
            return std::nullopt;
        }
    }

    const auto iterations = std::min<std::size_t>(options.max_iterations, 100);
    constexpr double relaxation = 1.6;
    Vector primal = Vector::Zero(rows.cols()), dual = Vector::Zero(rows.rows());
    Vector projected = dual.cwiseMax(lower).cwiseMin(upper);
    Vector rhs(rows.cols()), next(rows.cols()), argument(rows.rows()), coordinates(rank);
    for (std::size_t k = 1; k <= iterations; ++k) {
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
        ++mutable_nonlinear_program_profile().shooting_splitting_iterations;
#endif
        rhs = options.sigma * primal - gradient;
        argument = options.rho * projected - dual;
        rhs.noalias() += transpose * argument;
        if (!rhs.allFinite()) {
            return std::nullopt;
        }
        next = factor.solve(rhs);
        if (rank != 0) {
            coordinates.noalias() = inverse_update.transpose() * next;
            next.noalias() -= transformed_update * coordinates;
        }
        argument.noalias() = relaxation * (scaled_rows * next);
        argument += (1.0 - relaxation) * projected;
        argument += dual / options.rho;
        primal = relaxation * next + (1.0 - relaxation) * primal;
        projected = argument.cwiseMax(lower).cwiseMin(upper);
        dual = options.rho * (argument - projected);
        if (!primal.allFinite() || !dual.allFinite() || !argument.allFinite()) {
            return std::nullopt;
        }

        if (k % 5 == 0 || k == iterations) {
            if (auto result = verify_step(rows, metadata, gradient, directions, rank, beta,
                                          primal, dual.cwiseQuotient(scales), original_rows,
                                          options, k)) {
                return result;
            }
        }
        if (k == 10 || k == 25 || k == 100) {
            if (auto result = polish_split(rows, metadata, gradient, directions, rank, beta,
                                           dual, original_rows, options, k)) {
                return result;
            }
        }
    }
    return std::nullopt;
}

} // namespace shooting_qp_detail

template <typename Jacobian>
inline std::optional<QuadraticProgramResult> solve_structured_shooting_qp(
    const ShootingQpLayout& layout, const Jacobian& jacobian, const Vector& gradient,
    const Vector& lower_constraints, const Vector& upper_constraints,
    const Vector& lower_variables, const Vector& upper_variables, const Matrix& directions,
    Eigen::Index rank, double shift, const NonlinearActiveHint* first_hint,
    const NonlinearActiveHint& accepted_hint, const QuadraticProgramOptions& options) {
    using namespace shooting_qp_detail;
    const auto [nx, nu, horizon, path_rows, terminal_rows, rate_stages] = layout;
    const Index variables = gradient.size();
    const Index constraints = jacobian.rows();
    const Index limit = std::numeric_limits<Index>::max();
    const double beta = 1.0 + shift;
    if (nx < 1 || nu < 1 || horizon < 1 || path_rows < 0 || terminal_rows < 0 ||
        rate_stages < 0 || rate_stages > horizon ||
        nx > limit - nu || nx > limit - path_rows ||
        horizon > limit / (nx + nu) || horizon > limit / (nx + path_rows) ||
        variables != horizon * (nx + nu) ||
        variables > limit - constraints || jacobian.cols() != variables ||
        lower_constraints.size() != constraints || upper_constraints.size() != constraints ||
        lower_variables.size() != variables || upper_variables.size() != variables ||
        rank < 0 || rank % 2 != 0 || rank > directions.cols() ||
        (rank > 0 && (directions.rows() != variables || !directions.leftCols(rank).allFinite())) ||
        !std::isfinite(beta) || beta <= 0.0 || !gradient.allFinite() ||
        !std::isfinite(options.rho) || options.rho <= 0.0 ||
        !std::isfinite(options.sigma) || options.sigma <= 0.0 ||
        !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance < 0.0 ||
        !std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0.0 ||
        (options.absolute_tolerance == 0.0 && options.relative_tolerance == 0.0) ||
        options.max_iterations == 0) {
        return std::nullopt;
    }
    const Index path_begin = horizon * nx;
    const Index terminal_begin = horizon * (nx + path_rows);
    if (terminal_rows > limit - terminal_begin) {
        return std::nullopt;
    }
    const Index rate_begin = terminal_begin + terminal_rows;
    if (rate_stages * nu > limit - rate_begin ||
        constraints != rate_begin + rate_stages * nu) {
        return std::nullopt;
    }
    const auto& hint = first_hint ? *first_hint : accepted_hint;
    if (hint.constraints.size() != constraints || hint.variables.size() != variables) {
        return std::nullopt;
    }

    // Group rows by stage for a banded Gram factor, but retain original row indices
    // for the returned multipliers. The shooting callback supplies these exact blocks.
    std::vector<RowBounds> metadata;
    std::vector<Eigen::Triplet<double, Index>> entries;
    bool valid = true;
    const auto append_row = [&](Index original, double lower, double upper) {
        if (!(lower <= upper) || lower == infinity || upper == -infinity) {
            valid = false;
        }
        metadata.push_back({original, lower, upper});
        return static_cast<Index>(metadata.size() - 1);
    };
    struct ColumnRange {
        Index first{}, last{};
        bool contains(Index column) const { return first <= column && column < last; }
    };
    const auto append_constraint = [&](Index original, ColumnRange state, ColumnRange input) {
        const double lower = lower_constraints(original), upper = upper_constraints(original);
        if (lower == -infinity && upper == infinity) {
            return;
        }
        const Index row = append_row(original, lower, upper);
        if constexpr (std::is_same_v<Jacobian, Rows>) {
            for (Rows::InnerIterator entry(jacobian, original); entry; ++entry) {
                if (entry.value() == 0.0) {
                    continue;
                }
                if ((!state.contains(entry.col()) && !input.contains(entry.col())) ||
                    !std::isfinite(entry.value())) {
                    valid = false;
                    return;
                }
                entries.emplace_back(row, entry.col(), entry.value());
            }
        } else {
            for (const auto range : {state, input}) {
                for (Index j = range.first; j < range.last; ++j) {
                    const double value = jacobian(original, j);
                    valid &= std::isfinite(value);
                    if (value != 0.0) {
                        entries.emplace_back(row, j, value);
                    }
                }
            }
        }
    };
    const auto append_variable = [&](Index column) {
        const double lower = lower_variables(column), upper = upper_variables(column);
        if (lower != -infinity || upper != infinity) {
            entries.emplace_back(append_row(constraints + column, lower, upper), column, 1.0);
        }
    };
    for (Index stage = 0; stage < horizon; ++stage) {
        const Index current_state = stage > 0 ? (stage - 1) * nx : 0;
        const Index next_state = stage * nx;
        const Index input = path_begin + stage * nu;
        const ColumnRange interval_input{input, input + nu};
        for (Index j = 0; j < nx; ++j) {
            append_constraint(stage * nx + j, {current_state, next_state + nx},
                              interval_input);
        }
        for (Index j = 0; j < path_rows; ++j) {
            append_constraint(path_begin + stage * path_rows + j, {current_state, next_state},
                              interval_input);
        }
        if (stage + 1 == horizon) {
            for (Index j = 0; j < terminal_rows; ++j) {
                append_constraint(terminal_begin + j, {next_state, next_state + nx}, {});
            }
        }
        if (stage >= horizon - rate_stages) {
            const Index first_input = stage > 0 ? input - nu : input;
            const Index first_row = rate_begin + (stage - (horizon - rate_stages)) * nu;
            for (Index j = 0; j < nu; ++j) {
                append_constraint(first_row + j, {}, {first_input, input + nu});
            }
        }
        for (Index j = 0; j < nx; ++j) {
            append_variable(next_state + j);
        }
        for (Index j = 0; j < nu; ++j) {
            append_variable(input + j);
        }
    }
    if (!valid) {
        return std::nullopt;
    }
    const Index count = static_cast<Index>(metadata.size());
    Rows rows(count, variables);
    rows.setFromTriplets(entries.begin(), entries.end());

    const auto predict = [&]() -> std::optional<QuadraticProgramResult> {
        // Zero denotes a free row; the other values identify the selected bound.
        std::vector<int> side(metadata.size(), 0);
        Vector targets(count);
        bool equality = false;
        for (Index i = 0; i < count; ++i) {
            const auto& row = metadata[static_cast<std::size_t>(i)];
            const double previous = row.original < constraints ? hint.constraints(row.original)
                                                               : hint.variables(row.original - constraints);
            if (row.lower == row.upper) {
                side[static_cast<std::size_t>(i)] = 2;
                equality = true;
            } else if (previous < 0.0 && std::isfinite(row.lower)) {
                side[static_cast<std::size_t>(i)] = -1;
            } else if (previous > 0.0 && std::isfinite(row.upper)) {
                side[static_cast<std::size_t>(i)] = 1;
            } else if (row.lower >= 0.0) {
                side[static_cast<std::size_t>(i)] = -1;
            } else if (row.upper <= 0.0) {
                side[static_cast<std::size_t>(i)] = 1;
            }
        }
        if (!equality) {
            return std::nullopt;
        }

        constexpr int maximum_passes = 4;
        for (int pass = 0; pass < maximum_passes; ++pass) {
            std::vector<Index> selected;
            for (Index i = 0; i < count; ++i) {
                const int active = side[static_cast<std::size_t>(i)];
                if (active != 0) {
                    const auto& row = metadata[static_cast<std::size_t>(i)];
                    targets(i) = active < 0 ? row.lower : row.upper;
                    selected.push_back(i);
                }
            }
            auto candidate = solve_equalities(rows, selected, targets, gradient, directions, rank, beta);
            if (!candidate) {
                return std::nullopt;
            }
            const Vector values = rows * candidate->primal;
            if (!values.allFinite()) {
                return std::nullopt;
            }
            Vector multipliers = Vector::Zero(count);
            bool corrected = false;
            for (Index j = 0; j < static_cast<Index>(selected.size()); ++j) {
                const auto row = selected[static_cast<std::size_t>(j)];
                const double dual = candidate->dual(j);
                auto& active = side[static_cast<std::size_t>(row)];
                if ((active == -1 && dual > 0.0) || (active == 1 && dual < 0.0)) {
                    active = 0;
                    corrected = true;
                } else {
                    multipliers(row) = dual;
                }
            }
            for (Index i = 0; i < count; ++i) {
                const auto& row = metadata[static_cast<std::size_t>(i)];
                auto& active = side[static_cast<std::size_t>(i)];
                const double clipped = std::clamp(values(i), row.lower, row.upper);
                const double target = active == 0 ? clipped : targets(i);
                const double error = std::abs(values(i) - target);
                const double magnitude = std::max(std::abs(values(i)), std::abs(target));
                const double tolerance = options.absolute_tolerance + options.relative_tolerance * magnitude;
                if (!std::isfinite(error) || !std::isfinite(tolerance)) {
                    return std::nullopt;
                }
                if (error > tolerance) {
                    if (active != 0) {
                        return std::nullopt;
                    }
                    active = values(i) < row.lower ? -1 : 1;
                    corrected = true;
                }
            }
            if (corrected) {
                continue;
            }

            return verify_step(rows, metadata, gradient, directions, rank, beta,
                               candidate->primal, multipliers, constraints + variables, options, 0);
        }
        return std::nullopt;
    };
    if (auto result = predict()) {
        return result;
    }
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    auto& profile = mutable_nonlinear_program_profile();
    ++profile.shooting_splitting_attempts;
    const auto start = std::chrono::steady_clock::now();
#endif
    auto result = solve_split(rows, metadata, gradient, directions, rank, beta,
                              constraints + variables, options);
#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    profile.shooting_splitting_successes += result.has_value();
    profile.shooting_splitting_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
#endif
    return result;
}

} // namespace control_library::detail

#include <control_library/boundary_value.hpp>
#include <control_library/optimization.hpp>

#include "ode_internal.hpp"
#include "finite_difference_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

bool positive(double value) {
    return std::isfinite(value) && value > 0;
}

// Use the actual finite probe coordinates, including when their separation
// or the residual difference is too large to represent before division.
void shooting_difference(Eigen::Ref<Vector> column, const Vector& upper, const Vector& lower,
                         double upper_coordinate, double lower_coordinate) {
    const double width = upper_coordinate - lower_coordinate;
    if (std::isfinite(width)) {
        detail::difference_column(column, upper, lower, width);
    } else {
        const double half_width = 0.5 * upper_coordinate - 0.5 * lower_coordinate;
        detail::difference_column(
            column, upper, lower,
            detail::CentralDifferenceInterval{lower_coordinate, upper_coordinate, half_width, true});
    }
}

BoundaryValueResult shoot(const BoundaryValueProblem& problem, const Vector& initial,
                          const TimedOdeOptions& integration, bool record_history = true) {
    BoundaryValueResult result;
    const auto integrate = record_history ? integrate_dormand_prince
                                          : detail::integrate_dormand_prince_endpoint;
    result.trajectory = integrate(problem.dynamics, initial, problem.initial_time,
                                  problem.final_time, integration);
    if (!result.trajectory.complete()) {
        result.status = result.trajectory.status;
        result.message = result.trajectory.message;
        return result;
    }
    try {
        Vector residual = problem.boundary_residual(initial, result.trajectory.state);
        if (residual.size() == initial.size() && residual.allFinite()) {
            result.boundary_residual = std::move(residual);
            result.status = NumericalStatus::success;
            return result;
        }
        result.message = "Boundary callback returned the wrong dimension or a nonfinite value";
    } catch (...) {
        result.message = "Boundary callback failed";
    }
    return result;
}

} // namespace

BoundaryValueResult solve_boundary_value(const BoundaryValueProblem& problem,
                                         const Vector& initial_state_guess,
                                         const BoundaryValueOptions& options) {
    const auto& integration = options.integration;
    if (!problem.dynamics || !problem.boundary_residual || !initial_state_guess.size() ||
        !initial_state_guess.allFinite() || !std::isfinite(problem.initial_time) ||
        !std::isfinite(problem.final_time) || !(problem.initial_time < problem.final_time) ||
        !positive(options.residual_tolerance) || !positive(options.difference_step) ||
        options.maximum_iterations < 1 || options.maximum_backtracks < 0 ||
        !integration.events.empty() || !positive(integration.absolute_tolerance) ||
        !std::isfinite(integration.relative_tolerance) || integration.relative_tolerance < 0 ||
        !std::isfinite(integration.minimum_step) || integration.minimum_step < 0 ||
        !std::isfinite(integration.initial_step) || integration.initial_step < 0 ||
        !std::isfinite(integration.maximum_step) ||
        integration.maximum_step < 0 || integration.maximum_steps < 1) {
        throw std::invalid_argument("Invalid boundary-value problem or shooting options");
    }
    for (double time : integration.requested_times) {
        if (!std::isfinite(time) || time < problem.initial_time || time > problem.final_time) {
            throw std::invalid_argument("Boundary-value sample time is outside the interval");
        }
    }

    Vector initial = initial_state_guess;
    auto current = shoot(problem, initial, integration);
    if (!current.complete()) {
        return current;
    }

    const Eigen::Index size = initial.size();
    Matrix jacobian(size, size);
    for (int iteration = 0;; ++iteration) {
        current.iterations = iteration;
        const double norm = current.boundary_residual.lpNorm<Eigen::Infinity>();
        if (norm <= options.residual_tolerance) {
            return current;
        }
        if (iteration == options.maximum_iterations) {
            current.status = NumericalStatus::max_iterations;
            current.message = "Boundary residual exceeded tolerance at the iteration limit";
            return current;
        }

        for (Eigen::Index col = 0; col < size; ++col) {
            const double center = initial(col);
            const double step = options.difference_step * std::max(1.0, std::abs(center));
            Vector plus = initial;
            Vector minus = initial;
            plus(col) += step;
            minus(col) -= step;
            if (plus(col) == center)
                plus(col) = std::nextafter(center, std::numeric_limits<double>::infinity());
            if (minus(col) == center)
                minus(col) = std::nextafter(center, -std::numeric_limits<double>::infinity());
            // A Jacobian probe only needs its endpoint to evaluate the boundary residual.
            // Do not invoke an integration for an unrepresentable initial coordinate.
            BoundaryValueResult upper, lower;
            if (std::isfinite(plus(col)) && plus(col) > center)
                upper = shoot(problem, plus, integration, /*record_history=*/false);
            if (std::isfinite(minus(col)) && minus(col) < center)
                lower = shoot(problem, minus, integration, /*record_history=*/false);
            if (upper.complete() && lower.complete()) {
                const double width = plus(col) - minus(col);
                const bool half_width = !std::isfinite(width);
                const detail::CentralDifferenceInterval interval{
                    minus(col), plus(col),
                    half_width ? 0.5 * plus(col) - 0.5 * minus(col) : width,
                    half_width};
                // Unequal represented probes need the derivative at the
                // accepted shooting point, not at their shifted midpoint.
                // Reuse its residual in the common guarded three-point
                // correction without another integration.
                detail::difference_column_at_center(jacobian.col(col), upper.boundary_residual,
                                                    lower.boundary_residual,
                                                    current.boundary_residual, center, interval);
            } else if (upper.complete()) {
                shooting_difference(jacobian.col(col), upper.boundary_residual,
                                    current.boundary_residual, plus(col), center);
            } else if (lower.complete()) {
                shooting_difference(jacobian.col(col), current.boundary_residual,
                                    lower.boundary_residual, center, minus(col));
            } else {
                current.status = NumericalStatus::numerical_failure;
                current.message = "Unable to evaluate a shooting Jacobian column";
                return current;
            }
        }
        if (!jacobian.allFinite()) {
            current.status = NumericalStatus::numerical_failure;
            current.message = "Shooting Jacobian is nonfinite";
            return current;
        }

        LeastSquaresResult correction;
        try {
            correction = solve_least_squares(jacobian, -current.boundary_residual);
        } catch (const std::runtime_error& error) {
            current.status = NumericalStatus::numerical_failure;
            current.message = error.what();
            return current;
        }
        if (correction.rank < size) {
            current.status = NumericalStatus::numerical_failure;
            current.message = "Shooting Jacobian is rank deficient";
            return current;
        }

        double scale = 1;
        for (int backtrack = 0;; ++backtrack) {
            Vector trial = initial + scale * correction.solution;
            auto candidate = shoot(problem, trial, integration);
            if (candidate.complete() &&
                candidate.boundary_residual.lpNorm<Eigen::Infinity>() < norm) {
                initial = std::move(trial);
                current = std::move(candidate);
                break;
            }
            if (backtrack == options.maximum_backtracks ||
                (trial.array() == initial.array()).all()) {
                current.status = NumericalStatus::tolerance_not_met;
                current.message = "Damped Newton steps failed to decrease the boundary residual";
                return current;
            }
            scale *= 0.5;
        }
    }
}

} // namespace control_library

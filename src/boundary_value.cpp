#include <control_library/boundary_value.hpp>
#include <control_library/optimization.hpp>

#include "ode_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

bool positive(double value) {
    return std::isfinite(value) && value > 0;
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
        !initial_state_guess.allFinite() || !positive(problem.final_time - problem.initial_time) ||
        !positive(options.residual_tolerance) || !positive(options.difference_step) ||
        options.maximum_iterations < 1 || options.maximum_backtracks < 0 ||
        !integration.events.empty() || !positive(integration.absolute_tolerance) ||
        !std::isfinite(integration.relative_tolerance) || integration.relative_tolerance < 0 ||
        !positive(integration.minimum_step) || !std::isfinite(integration.initial_step) ||
        integration.initial_step < 0 || !std::isfinite(integration.maximum_step) ||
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
            const double step = options.difference_step * std::max(1.0, std::abs(initial(col)));
            Vector plus = initial;
            Vector minus = initial;
            plus(col) += step;
            minus(col) -= step;
            // A Jacobian probe only needs its endpoint to evaluate the boundary residual.
            const auto upper = shoot(problem, plus, integration, /*record_history=*/false);
            const auto lower = shoot(problem, minus, integration, /*record_history=*/false);
            if (upper.complete() && lower.complete() && positive(plus(col) - minus(col))) {
                jacobian.col(col) =
                    (upper.boundary_residual - lower.boundary_residual) / (plus(col) - minus(col));
            } else if (upper.complete() && positive(plus(col) - initial(col))) {
                jacobian.col(col) = (upper.boundary_residual - current.boundary_residual) /
                                    (plus(col) - initial(col));
            } else if (lower.complete() && positive(initial(col) - minus(col))) {
                jacobian.col(col) = (current.boundary_residual - lower.boundary_residual) /
                                    (initial(col) - minus(col));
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

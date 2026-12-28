#include <control_library/moving_horizon_estimation.hpp>

#include "nonlinear_program_internal.hpp"

#include <Eigen/Cholesky>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

Matrix covariance_root(const Matrix& covariance, Eigen::Index dimension, const char* name) {
    if (covariance.rows() != dimension || covariance.cols() != dimension ||
        !covariance.allFinite()) {
        throw std::invalid_argument(std::string(name) + " must match the model and be finite");
    }
    if (!dimension) {
        return {};
    }
    const double scale = covariance.cwiseAbs().maxCoeff();
    if (scale == 0) {
        throw std::invalid_argument(std::string(name) + " must be positive definite");
    }
    const Matrix normalized = covariance.array() / scale;
    if ((normalized - normalized.transpose()).cwiseAbs().maxCoeff() > 1e-10) {
        throw std::invalid_argument(std::string(name) + " must be symmetric");
    }
    const Matrix symmetric = 0.5 * (normalized + normalized.transpose());
    const Eigen::LLT<Matrix> factor(symmetric);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument(std::string(name) + " must be positive definite");
    }
    return std::sqrt(scale) * Matrix(factor.matrixL());
}

// Add half the squared whitened norm and return its derivative with respect to the residual.
Vector accumulate_residual(const Matrix& root, const Vector& residual, double& objective) {
    const Vector whitened = root.triangularView<Eigen::Lower>().solve(residual);
    objective += 0.5 * whitened.squaredNorm();
    return root.transpose().triangularView<Eigen::Upper>().solve(whitened);
}

Vector flatten_bounds(const Matrix& bounds, Eigen::Index states, Eigen::Index nodes) {
    if (bounds.size() == 0) {
        return {};
    }
    require(bounds.rows() == states && bounds.cols() == nodes,
            "MHE bounds must have one column per node and one row per state");
    return Eigen::Map<const Vector>(bounds.data(), bounds.size());
}

// Certify the block-tridiagonal Gram matrix without a dense factorization.
bool usable_curvature(detail::NonlinearBandedCurvature& curvature) {
    if (!curvature.diagonal.allFinite() || !curvature.lower.allFinite()) {
        return false;
    }
    const Eigen::Index n = curvature.diagonal.rows();
    Matrix pivot = curvature.diagonal.leftCols(n);
    Matrix coupling(n, n);
    Eigen::LLT<Matrix> factor;
    const Eigen::Index size = curvature.diagonal.cols();
    for (Eigen::Index offset = 0; offset < size; offset += n) {
        auto center = curvature.diagonal.middleCols(offset, n);
        const auto original_diagonal = center.diagonal();
        if (!(original_diagonal.array() > 0.0).all() || !pivot.allFinite()) {
            return false;
        }
        factor.compute(pivot);
        if (factor.info() != Eigen::Success || !factor.matrixLLT().diagonal().allFinite() ||
            (factor.matrixLLT().diagonal().array() <=
             std::sqrt(16.0 * std::numeric_limits<double>::epsilon()) *
                 original_diagonal.array().sqrt()).any()) {
            return false;
        }
        // The Cholesky test uses the lower triangle. Give both backends the
        // same symmetric diagonal blocks.
        for (Eigen::Index j = 1; j < n; ++j) {
            center.col(j).head(j) = center.row(j).head(j).transpose();
        }
        if (offset + n < size) {
            coupling = curvature.lower.middleCols(offset, n).transpose();
            factor.matrixL().solveInPlace(coupling);
            pivot = curvature.diagonal.middleCols(offset + n, n);
            pivot.noalias() -= coupling.transpose() * coupling;
        }
    }
    return true;
}

} // namespace

MovingHorizonEstimationResult
solve_moving_horizon_estimation(const MovingHorizonEstimationProblem& problem,
                                const Matrix& initial_states,
                                const NonlinearProgramOptions& options) {
    const auto& model = problem.system;
    model.validate();
    const Eigen::Index n = model.state_dimension;
    const Eigen::Index intervals = problem.inputs.cols();
    require(intervals < std::numeric_limits<Eigen::Index>::max() / n,
            "MHE problem dimensions are too large");
    const Eigen::Index nodes = intervals + 1;
    require(problem.arrival_mean.size() == n && problem.arrival_mean.allFinite() &&
                problem.parameters.size() == model.parameter_dimension &&
                problem.parameters.allFinite(),
            "Invalid MHE arrival mean or model parameters");
    require((problem.inputs.rows() == model.input_dimension ||
             (problem.inputs.rows() == 0 && intervals == 0)) &&
                problem.inputs.allFinite(),
            "Invalid MHE held inputs");
    require(problem.measurements.empty() ||
                problem.measurements.size() == static_cast<std::size_t>(nodes),
            "MHE measurements must be empty or include one optional sample per node");
    if (!problem.measurements.empty() && problem.measurements.front()) {
        require(problem.initial_measurement_input.size() == model.input_dimension &&
                    problem.initial_measurement_input.allFinite(),
                "MHE requires the input present at the initial measurement");
    }
    for (const auto& measurement : problem.measurements) {
        require(!measurement ||
                    (model.output_dimension > 0 && measurement->size() == model.output_dimension &&
                     measurement->allFinite()),
                "Invalid MHE measurement");
    }
    require(!initial_states.size() ||
                (initial_states.rows() == n && initial_states.cols() == nodes &&
                 initial_states.allFinite()),
            "Invalid MHE state guess");
    std::vector<double> times(nodes);
    for (Eigen::Index k = 0; k < nodes; ++k) {
        times[k] = problem.initial_time + k * model.sample_time;
        require(std::isfinite(times[k]) && (k == 0 || times[k] > times[k - 1]),
                "MHE grid must advance in representable time");
    }
    const Matrix arrival = covariance_root(problem.arrival_covariance, n, "MHE arrival covariance");
    const Matrix process = covariance_root(problem.process_covariance, n, "MHE process covariance");
    const Matrix measurement = covariance_root(
        problem.measurement_covariance, model.output_dimension, "MHE measurement covariance");
    const Matrix start =
        initial_states.size() ? initial_states : problem.arrival_mean.replicate(1, nodes);
    NonlinearProgram program;
    program.lower_variables = flatten_bounds(problem.lower_state, n, nodes);
    program.upper_variables = flatten_bounds(problem.upper_state, n, nodes);
    detail::NonlinearBandedCurvature initial_curvature;
    bool seed_curvature = options.maximum_iterations > 0;
    program.objective = [&](const Vector& decision) {
        const bool seed = std::exchange(seed_curvature, false);
        const Eigen::Map<const Matrix> states(decision.data(), n, nodes);
        ObjectiveEvaluation value{0.0, Vector::Zero(decision.size())};
        Eigen::Map<Matrix> gradient(value.gradient.data(), n, nodes);
        gradient.col(0) =
            accumulate_residual(arrival, states.col(0) - problem.arrival_mean, value.value);
        Matrix whitened_process, process_precision;
        if (seed) {
            initial_curvature.diagonal = Matrix::Zero(n, decision.size());
            initial_curvature.lower = Matrix::Zero(n, decision.size() - n);
            const Matrix identity = Matrix::Identity(n, n);
            const Matrix whitened_arrival = arrival.triangularView<Eigen::Lower>().solve(identity);
            initial_curvature.diagonal.leftCols(n).noalias() =
                whitened_arrival.transpose() * whitened_arrival;
            if (intervals > 0) {
                whitened_process = process.triangularView<Eigen::Lower>().solve(identity);
                process_precision.noalias() = whitened_process.transpose() * whitened_process;
            }
        }
        if (intervals > 0) {
            TimedOperatingPoint transition_point{times[0], Vector::Zero(n),
                                                 Vector::Zero(model.input_dimension), problem.parameters};
            for (Eigen::Index k = 0; k < intervals; ++k) {
                transition_point.time = times[k];
                transition_point.state = states.col(k);
                transition_point.input = problem.inputs.col(k);
                const auto estimated = evaluate_model_jacobian(model.transition, transition_point);
                require(estimated.value.size() == n, "Incorrect MHE transition dimension");
                const Vector derivative =
                    accumulate_residual(process, states.col(k + 1) - estimated.value, value.value);
                gradient.col(k).noalias() -= estimated.jacobian.state.transpose() * derivative;
                gradient.col(k + 1) += derivative;
                if (seed) {
                    // Whiten the two blocks of the residual Jacobian [-F, I].
                    const Matrix whitened =
                        process.triangularView<Eigen::Lower>().solve(estimated.jacobian.state);
                    const Eigen::Index left = k * n, right = left + n;
                    initial_curvature.diagonal.middleCols(left, n).noalias() +=
                        whitened.transpose() * whitened;
                    initial_curvature.diagonal.middleCols(right, n) += process_precision;
                    initial_curvature.lower.middleCols(left, n).noalias() =
                        -whitened_process.transpose() * whitened;
                }
            }
        }
        if (!problem.measurements.empty()) {
            TimedOperatingPoint output_point{times[0], Vector::Zero(n),
                                             Vector::Zero(model.input_dimension), problem.parameters};
            for (Eigen::Index k = 0; k < static_cast<Eigen::Index>(problem.measurements.size()); ++k) {
                const auto& sample = problem.measurements[k];
                if (!sample) {
                    continue;
                }
                output_point.time = times[k];
                output_point.state = states.col(k);
                if (k == 0)
                    output_point.input = problem.initial_measurement_input;
                else
                    output_point.input = problem.inputs.col(k - 1);
                const auto predicted = evaluate_model_jacobian(model.output, output_point);
                require(predicted.value.size() == model.output_dimension,
                        "Incorrect MHE output dimension");
                const Vector derivative =
                    accumulate_residual(measurement, predicted.value - *sample, value.value);
                gradient.col(k).noalias() += predicted.jacobian.state.transpose() * derivative;
                if (seed) {
                    const Matrix whitened =
                        measurement.triangularView<Eigen::Lower>().solve(predicted.jacobian.state);
                    initial_curvature.diagonal.middleCols(k * n, n).noalias() +=
                        whitened.transpose() * whitened;
                }
            }
        }
        if (seed && (!std::isfinite(value.value) || !value.gradient.allFinite() ||
                     !usable_curvature(initial_curvature))) {
            initial_curvature = {};
        }
        return value;
    };
    auto optimization = detail::solve_nonlinear_program_with_hint(
        program, Eigen::Map<const Vector>(start.data(), start.size()), options, nullptr,
        &initial_curvature);
    Matrix states = Eigen::Map<const Matrix>(optimization.solution.data(), n, nodes);
    return {std::move(states), std::move(optimization)};
}

} // namespace control_library

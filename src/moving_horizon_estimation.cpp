#include <control_library/moving_horizon_estimation.hpp>

#include "differentiable_models_internal.hpp"
#include "nonlinear_program_internal.hpp"
#include "quadratic_cost_accumulator.hpp"
#include "covariance_boundary.hpp"
#include "shooting_time_grid.hpp"

#include <Eigen/Cholesky>
#include <algorithm>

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

// Cheap sufficient sign certificate for the exact represented small raw
// covariance. With nonzero entries in [2^-300,2^300], every nonzero two-
// or three-factor product is normal and no product or partial sum can
// overflow. Rounded products have at most two relative roundings, and
// adding five determinant terms needs at most four more. A nonzero sum
// of these rounded products is a multiple of at least 2^-952, hence also
// normal. With u=2^-53 and T the maximum absolute rounded term, the
// absolute determinant error is less than 64*u*T (two multiplies per
// term, four additions, each partial magnitude <= (5+O(u))*T).
// Use a deliberately larger 256*u*T = 128*epsilon*T margin. Only a
// certified positive sign bypasses the exact original-data accumulator;
// ambiguous, nonmoderate, singular or indefinite cases use that proof.
// This is a sign certificate, not an estimate of condition number.
bool certified_small_covariance_signs(const Matrix& covariance) {
    const auto moderate=[](double x) {
        const double a=std::abs(x);
        return a==0.0||(a>=0x1p-300&&a<=0x1p300);
    };
    const double a=covariance(0,0),b=covariance(1,0),d=covariance(1,1);
    if (!moderate(a)||!moderate(b)||!moderate(d)) return false;
    const double ad=a*d,bb=b*b;
    constexpr double margin=0x1p-45;
    if (!(ad-bb>margin*std::max(ad,bb))) return false;
    if (covariance.rows()==2) return true;
    const double c=covariance(2,0),e=covariance(2,1),f=covariance(2,2);
    if (!moderate(c)||!moderate(e)||!moderate(f)) return false;
    const double t0=ad*f,t1=2.0*(b*c*e),t2=a*e*e,t3=d*c*c,t4=f*b*b;
    const double magnitude=std::max({std::abs(t0),std::abs(t1),std::abs(t2),std::abs(t3),std::abs(t4)});
    const double determinant=(((t0+t1)-t2)-t3)-t4;
    return determinant>margin*magnitude;
}

Matrix covariance_root(const Matrix& covariance, Eigen::Index dimension, const char* name) {
    if (covariance.rows() != dimension || covariance.cols() != dimension ||
        !covariance.allFinite()) {
        throw std::invalid_argument(std::string(name) + " must match the model and be finite");
    }
    if (!dimension) {
        return {};
    }
    if ((covariance.diagonal().array() <= 0.0).any()) {
        throw std::invalid_argument(std::string(name) + " must be positive definite");
    }
    const Vector deviations = covariance.diagonal().cwiseSqrt();
    if (covariance.isDiagonal(0.0)) {
        // Independent variances neither require a factorization nor share
        // the scale of another measurement or state coordinate.
        return deviations.asDiagonal();
    }
    // Covariance = D C D, with C a correlation matrix. Global scaling can
    // erase a valid small variance or hide asymmetry in a different unit.
    // Divide by the smaller deviation first: for a valid correlation the
    // intermediate magnitude is at most the larger deviation (finite), and
    // it cannot underflow before multiplication by an inverse larger than one.
    Matrix correlation = Matrix::Identity(dimension, dimension);
    constexpr double tolerance = 1e-10;
    for (Eigen::Index j = 0; j < dimension; ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            const double small = std::min(deviations(i), deviations(j));
            const double large = std::max(deviations(i), deviations(j));
            const double a = (covariance(i, j) / small) / large;
            const double b = (covariance(j, i) / small) / large;
            if (!std::isfinite(a) || !std::isfinite(b) ||
                std::abs(a) > 1.0 + tolerance || std::abs(b) > 1.0 + tolerance) {
                throw std::invalid_argument(std::string(name) + " must be positive definite");
            }
            if (std::abs(a - b) > tolerance) {
                throw std::invalid_argument(std::string(name) + " must be symmetric");
            }
            correlation(i, j) = correlation(j, i) = 0.5 * (a + b);
        }
    }
    const Eigen::LLT<Matrix> factor(correlation);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument(std::string(name) + " must be positive definite");
    }
    // Rounded standard deviations may hide a singular original covariance
    // behind a spuriously positive correlation pivot. For exactly symmetric
    // coupled two/three-coordinate inputs, certify the original represented
    // Sylvester minors once, before any objective or model callback. The
    // zero-column RHS asks the shared helper for its determinant proof only.
    // Retain the successful existing LLT factor on strictly positive inputs.
    if ((dimension == 2 || dimension == 3) && covariance == covariance.transpose() &&
        !certified_small_covariance_signs(covariance)) {
        Matrix no_rhs(dimension, 0);
        try {
            detail::covariance_boundary::exact_small_covariance_whitening(covariance, no_rhs);
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument(std::string(name) + " must have strictly positive exact principal minors");
        }
    }
    Matrix root = deviations.asDiagonal() * Matrix(factor.matrixL());
    if (!root.allFinite() || (root.diagonal().array() <= 0.0).any()) {
        throw std::invalid_argument(std::string(name) + " Cholesky factor exceeds numerical range");
    }
    return root;
}

// Add half the squared whitened norm and replace the residual with its derivative.
// Both triangular solves operate in place on the caller's reusable workspace.
void accumulate_residual(const Matrix& root, Vector& residual, double& objective) {
    root.triangularView<Eigen::Lower>().solveInPlace(residual);
    const double squared = residual.squaredNorm();
    double half = 0.5 * squared;
    if ((!std::isfinite(squared) || squared < 2.0 * std::numeric_limits<double>::min()) &&
        residual.allFinite() && !residual.isZero(0.0)) {
        // Squaring first can overflow even though the required half-norm
        // is finite, or round separate tiny squares before the sum. Keep
        // the half weight inside the exact exceptional reduction.
        using Sum = detail::QuadraticCostAccumulator;
        Sum sum;
        for (Eigen::Index i = 0; i < residual.size(); ++i) {
            if (residual(i) == 0.0) continue;
            const auto term = Sum::split(residual(i));
            sum.add(term, term, 1.0, true);
        }
        half = sum.finish();
    }
    objective += half;
    root.transpose().triangularView<Eigen::Upper>().solveInPlace(residual);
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
    bool valid_grid = true;
    for (Eigen::Index k = 0; k < nodes; ++k) {
        times[k] = detail::separately_rounded_affine_time_node(problem.initial_time, model.sample_time, k);
        if (!std::isfinite(times[k]) || (k != 0 && !(times[k] > times[k - 1]))) {
            valid_grid = false;
            break;
        }
    }
    if (!valid_grid) {
        // Retain every valid legacy clock. A separately rounded elapsed
        // time can overflow before cancellation with the initial time, or
        // round onto a previous node. Retry the whole affine grid with one
        // rounding per node; do not mix the two constructions.
        for (Eigen::Index k = 0; k < nodes; ++k) {
            times[k] = std::fma(static_cast<double>(k), model.sample_time,
                                problem.initial_time);
            require(std::isfinite(times[k]) && (k == 0 || times[k] > times[k - 1]),
                    "MHE grid must advance in representable time");
        }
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
    // The local optimizer evaluates one objective at a time. Reuse the fixed
    // residual dimensions across the window and its objective evaluations.
    Vector state_residual(n), output_residual(model.output_dimension);
    program.objective = [&](const Vector& decision) {
        const bool seed = std::exchange(seed_curvature, false);
        const Eigen::Map<const Matrix> states(decision.data(), n, nodes);
        ObjectiveEvaluation value{0.0, Vector::Zero(decision.size())};
        Eigen::Map<Matrix> gradient(value.gradient.data(), n, nodes);
        state_residual = states.col(0) - problem.arrival_mean;
        accumulate_residual(arrival, state_residual, value.value);
        gradient.col(0) = state_residual;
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
                // Only node states are decisions. Held inputs and model parameters
                // remain fixed, including when a known value is at a domain boundary.
                const auto estimated =
                    detail::evaluate_model_state_jacobian(model.transition, transition_point);
                require(estimated.value.size() == n, "Incorrect MHE transition dimension");
                state_residual = states.col(k + 1) - estimated.value;
                accumulate_residual(process, state_residual, value.value);
                gradient.col(k).noalias() -= estimated.state_jacobian.transpose() * state_residual;
                gradient.col(k + 1) += state_residual;
                if (seed) {
                    // Whiten the two blocks of the residual Jacobian [-F, I].
                    const Matrix whitened =
                        process.triangularView<Eigen::Lower>().solve(estimated.state_jacobian);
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
                const auto predicted =
                    detail::evaluate_model_state_jacobian(model.output, output_point);
                require(predicted.value.size() == model.output_dimension,
                        "Incorrect MHE output dimension");
                output_residual = predicted.value - *sample;
                accumulate_residual(measurement, output_residual, value.value);
                gradient.col(k).noalias() += predicted.state_jacobian.transpose() * output_residual;
                if (seed) {
                    const Matrix whitened =
                        measurement.triangularView<Eigen::Lower>().solve(predicted.state_jacobian);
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

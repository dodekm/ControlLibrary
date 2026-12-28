#include <control_library/steady_state_target.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

using Eigen::Index;
constexpr double infinity = std::numeric_limits<double>::infinity();

void check_vector(const Vector& value, Index size) {
    if (value.size() != size || !value.allFinite()) {
        throw std::invalid_argument("Invalid steady-state target vector");
    }
}

void check_optional(const Vector& value, Index size) {
    if (value.size() != 0) {
        check_vector(value, size);
    }
}

void set_bounds(Vector& lower, Vector& upper, Index start, Index size, const Vector& lo,
                const Vector& hi) {
    if ((lo.size() != 0 && lo.size() != size) || (hi.size() != 0 && hi.size() != size)) {
        throw std::invalid_argument("Incorrect steady-state bound dimensions");
    }
    for (Index i = 0; i < size; ++i) {
        const double l = lo.size() ? lo(i) : -infinity;
        const double u = hi.size() ? hi(i) : infinity;
        if (!(l <= u) || l == infinity || u == -infinity) {
            throw std::invalid_argument("Invalid steady-state bounds");
        }
        lower(start + i) = l;
        upper(start + i) = u;
    }
}

bool close(double a, double b, const QuadraticProgramOptions& options) {
    const double tolerance = options.absolute_tolerance +
                             options.relative_tolerance * std::max(std::abs(a), std::abs(b));
    return std::isfinite(tolerance) && std::abs(a - b) <= tolerance;
}

} // namespace

PreparedSteadyStateTarget::PreparedProblem
PreparedSteadyStateTarget::prepare(const DiscreteStateSpace& model, const Vector& wy,
                                   const Vector& wu, const SteadyStateBounds& bounds,
                                   const QuadraticProgramOptions& options) {
    validate(model);
    const Index n = model.A.rows(), m = model.B.cols(), p = model.C.rows();
    check_vector(wy, p);
    check_optional(wu, m);
    if (m == 0 || p == 0 || (wy.array() < 0.).any() || wy.maxCoeff() == 0. ||
        (wu.array() < 0.).any()) {
        throw std::invalid_argument("Invalid steady-state model or weights");
    }

    // Keeping y explicit avoids forming normal equations with [C D] and
    // permits changing nearest/exact tracking by updating bounds alone.
    const Index dim = n + m + p;
    Matrix cost = Matrix::Zero(dim, dim);
    cost.diagonal().tail(p) = wy;
    if (wu.size()) {
        cost.diagonal().segment(n, m) = wu;
    }
    Vector physical_lower(n + m), physical_upper(n + m);
    set_bounds(physical_lower, physical_upper, 0, n, bounds.state_lower, bounds.state_upper);
    set_bounds(physical_lower, physical_upper, n, m, bounds.input_lower, bounds.input_upper);
    const auto bounded = physical_lower.array().isFinite() || physical_upper.array().isFinite();
    const Index bounded_count = bounded.count();
    Vector lower = Vector::Zero(n + p + bounded_count + p);
    Vector upper = lower;
    set_bounds(lower, upper, n + p + bounded_count, p, bounds.output_lower, bounds.output_upper);

    Matrix constraints = Matrix::Zero(lower.size(), dim);
    constraints.topLeftCorner(n, n) = Matrix::Identity(n, n) - model.A;
    constraints.block(0, n, n, m) = -model.B;
    constraints.block(n, 0, p, n) = -model.C;
    constraints.block(n, n, p, m) = -model.D;
    constraints.block(n, n + m, p, p).setIdentity();
    Vector unbounded_identity;
    if (bounded_count != n + m) {
        unbounded_identity = Vector::Zero(dim);
    }
    Index row = n + p;
    for (Index i = 0; i < n + m; ++i) {
        if (bounded(i)) {
            constraints(row, i) = 1.0;
            lower(row) = physical_lower(i);
            upper(row) = physical_upper(i);
            ++row;
        } else {
            unbounded_identity(i) = 1.0;
        }
    }
    // Every output can acquire an equality in exact mode.
    constraints.bottomRightCorner(p, p).setIdentity();
    return {std::move(physical_lower), std::move(physical_upper), std::move(lower), std::move(upper),
            PreparedQuadraticProgram(std::move(cost), std::move(constraints), options,
                                     std::move(unbounded_identity))};
}

PreparedSteadyStateTarget::PreparedSteadyStateTarget(
    DiscreteStateSpace model, Vector output_weights, SteadyStateBounds bounds, Vector input_weights,
    QuadraticProgramOptions options)
    : model_(std::move(model)), output_weights_(std::move(output_weights)),
      input_weights_(std::move(input_weights)), options_(options),
      problem_(prepare(model_, output_weights_, input_weights_, bounds, options_)) {}

SteadyStateTargetResult
PreparedSteadyStateTarget::solve(const SteadyStateTargetRequest& request) const {
    const Index n = model_.A.rows(), m = model_.B.cols(), p = model_.C.rows();
    check_vector(request.reference, p);
    check_optional(request.state_offset, n);
    check_optional(request.output_offset, p);
    check_optional(request.preferred_input, m);

    SteadyStateTargetResult result;
    Vector lower = problem_.lower, upper = problem_.upper;
    if (request.state_offset.size()) {
        lower.head(n) = request.state_offset;
    }
    if (request.output_offset.size()) {
        lower.segment(n, p) = request.output_offset;
    }
    upper.head(n + p) = lower.head(n + p);
    if (request.mode == SteadyStateTargetMode::exact) {
        if ((request.reference.array() < lower.tail(p).array()).any() ||
            (request.reference.array() > upper.tail(p).array()).any()) {
            result.status = NumericalStatus::infeasible;
            return result;
        }
        lower.tail(p) = request.reference;
        upper.tail(p) = request.reference;
    } else if (request.mode != SteadyStateTargetMode::nearest) {
        throw std::invalid_argument("Invalid steady-state target mode");
    }

    Vector q = Vector::Zero(n + m + p);
    q.tail(p) = -output_weights_.cwiseProduct(request.reference);
    if (input_weights_.size() && request.preferred_input.size()) {
        q.segment(n, m) = -input_weights_.cwiseProduct(request.preferred_input);
    }
    if (!q.allFinite()) {
        return result;
    }
    const auto fit = problem_.qp.solve(q, lower, upper);
    result.iterations = fit.iterations;
    if (fit.status != NumericalStatus::success) {
        result.status = fit.status;
        return result;
    }
    if (!fit.primal.allFinite()) {
        return result;
    }

    // Clamp only the small bound violations allowed by the solver, then
    // independently re-evaluate the physical equations and output boxes.
    const auto& boxes = problem_.physical_lower;
    const auto& caps = problem_.physical_upper;
    OperatingPoint point;
    point.state = fit.primal.head(n).cwiseMax(boxes.head(n)).cwiseMin(caps.head(n));
    point.input =
        fit.primal.segment(n, m).cwiseMax(boxes.tail(m)).cwiseMin(caps.tail(m));
    const Vector next = model_.A * point.state + model_.B * point.input + lower.head(n);
    point.output = model_.C * point.state + model_.D * point.input + lower.segment(n, p);
    if (!next.allFinite() || !point.output.allFinite()) {
        return result;
    }
    result.equilibrium_residual = (next - point.state).lpNorm<Eigen::Infinity>();
    result.output_error = (point.output - request.reference).lpNorm<Eigen::Infinity>();
    if (!std::isfinite(result.equilibrium_residual) || !std::isfinite(result.output_error)) {
        return result;
    }
    result.status = NumericalStatus::tolerance_not_met;
    for (Index i = 0; i < n; ++i) {
        if (!close(next(i), point.state(i), options_)) {
            return result;
        }
    }
    for (Index i = 0; i < p; ++i) {
        const double y = point.output(i);
        if (!close(y, fit.primal(n + m + i), options_) ||
            !close(y, std::clamp(y, lower.tail(p)(i), upper.tail(p)(i)), options_)) {
            return result;
        }
    }
    result.target = std::move(point);
    result.status = NumericalStatus::success;
    return result;
}

} // namespace control_library

#include <control_library/tube_nonlinear_mpc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

template <typename Bounds>
bool valid_side(const Bounds& bound, bool upper) {
    return upper ? (bound.array() > -infinity).all() : (bound.array() < infinity).all();
}

template <typename Bounds>
bool compatible_sides(const Bounds& lower, const Bounds& upper) {
    return valid_side(lower, false) && valid_side(upper, true) &&
           (lower.size() == 0 || upper.size() == 0 || (lower.array() <= upper.array()).all());
}

bool in_box(const Vector& value, const Vector& lower, const Vector& upper) {
    return (lower.size() == 0 || (value.array() >= lower.array()).all()) &&
           (upper.size() == 0 || (value.array() <= upper.array()).all());
}

bool in_state_box(const Vector& state, const Matrix& lower, const Matrix& upper, Eigen::Index k) {
    return (lower.size() == 0 || (state.array() >= lower.col(k).array()).all()) &&
           (upper.size() == 0 || (state.array() <= upper.col(k).array()).all());
}

double tighten(double bound, double radius, bool upper) {
    if (!std::isfinite(bound) || radius == 0.0) {
        return bound;
    }
    return upper ? std::nextafter(bound - radius, -infinity)
                 : std::nextafter(bound + radius, infinity);
}

Vector input_margins(const Matrix& gain, double radius) {
    Vector margins = Vector::Zero(gain.rows());
    if (radius != 0.0) {
        int radius_exponent = 0;
        const double radius_fraction = std::frexp(radius, &radius_exponent);
        const double padding = 8.0 * (static_cast<double>(gain.cols()) + 1.0) *
                               std::numeric_limits<double>::epsilon();
        for (Eigen::Index i = 0; i < gain.rows(); ++i) {
            const double maximum = gain.row(i).cwiseAbs().maxCoeff();
            if (maximum != 0.0) {
                int exponent = 0;
                const double fraction = std::frexp(maximum, &exponent);
                const double sum = (gain.row(i).array().abs() / maximum).sum();
                margins(i) = std::nextafter(
                    std::scalbn((1.0 + padding) * sum * fraction * radius_fraction,
                                exponent + radius_exponent), infinity);
            }
        }
    }
    return margins;
}

bool unsupported_constraints(const MultipleShootingProblem& problem) {
    return problem.path_constraint.evaluate || problem.path_constraint.lower.size() ||
           problem.path_constraint.upper.size() || problem.path_constraint.slack.linear.size() ||
           problem.path_constraint.slack.quadratic.size() || problem.terminal_constraint.evaluate ||
           problem.terminal_constraint.lower.size() || problem.terminal_constraint.upper.size() ||
           problem.terminal_constraint.slack.linear.size() ||
           problem.terminal_constraint.slack.quadratic.size() || problem.input_rate.lower.size() ||
           problem.input_rate.upper.size() || problem.input_rate.previous_input.size() ||
           problem.interval_evaluation;
}

} // namespace

double affine_input_contraction_bound(const Matrix& A, const Matrix& B, const Matrix& gain,
                                     double state_residual_lipschitz) {
    if (A.rows() == 0 || A.cols() != A.rows() || B.rows() != A.rows() || B.cols() == 0 ||
        gain.rows() != B.cols() || gain.cols() != A.cols() || !A.allFinite() || !B.allFinite() ||
        !gain.allFinite() || !std::isfinite(state_residual_lipschitz) ||
        state_residual_lipschitz < 0.0) {
        throw std::invalid_argument("Invalid affine-input contraction data");
    }
    if (A.isZero(0.0) && (B.isZero(0.0) || gain.isZero(0.0))) {
        return state_residual_lipschitz;
    }
    const Matrix closed_loop = A - B * gain;
    const Matrix magnitude = A.cwiseAbs() + B.cwiseAbs() * gain.cwiseAbs();
    const double scale = magnitude.rowwise().sum().maxCoeff();
    const double terms = static_cast<double>(A.rows()) + static_cast<double>(B.cols()) + 4.0;
    const double padding = 16.0 * terms * std::numeric_limits<double>::epsilon();
    const double underflow = 4.0 * terms * terms * std::numeric_limits<double>::denorm_min();
    const double norm = closed_loop.cwiseAbs().rowwise().sum().maxCoeff();
    const double bound = std::nextafter((norm + padding * scale + underflow) +
                                           state_residual_lipschitz, infinity);
    if (!std::isfinite(bound)) {
        throw std::overflow_error("The affine-input contraction bound is out of range");
    }
    return bound;
}

TubeNonlinearMpc::TubeNonlinearMpc(MultipleShootingProblem problem, Matrix gain,
                                 Vector disturbance_half_width, double contraction_bound,
                                 NonlinearProgramOptions options)
    : system_(problem.system), parameters_(problem.parameters), gain_(std::move(gain)),
      disturbance_half_width_(std::move(disturbance_half_width)),
      contraction_bound_(contraction_bound), lower_input_(problem.lower_input),
      upper_input_(problem.upper_input), lower_state_(problem.lower_state),
      upper_state_(problem.upper_state) {
    system_.validate();
    const Eigen::Index n = system_.state_dimension, m = system_.input_dimension;
    const auto index_limit = std::numeric_limits<Eigen::Index>::max();
    if (m == 0 || problem.horizon <= 0 ||
        n > index_limit - m || problem.horizon >= index_limit / (n + m) ||
        parameters_.size() != system_.parameter_dimension || !parameters_.allFinite() ||
        gain_.rows() != m || gain_.cols() != n || !gain_.allFinite() ||
        disturbance_half_width_.size() != n || !disturbance_half_width_.allFinite() ||
        (disturbance_half_width_.array() < 0.0).any() ||
        !(contraction_bound_ >= 0.0 && contraction_bound_ < 1.0) ||
        !problem.stage_cost || !problem.terminal_cost || unsupported_constraints(problem)) {
        throw std::invalid_argument("Invalid sampled nonlinear tube configuration");
    }
    const auto state_shape = [&](const Matrix& side) {
        return side.size() == 0 || (side.rows() == n && side.cols() == problem.horizon + 1);
    };
    if ((lower_input_.size() != 0 && lower_input_.size() != m) ||
        (upper_input_.size() != 0 && upper_input_.size() != m) ||
        !state_shape(lower_state_) || !state_shape(upper_state_) ||
        !compatible_sides(lower_input_, upper_input_) ||
        !compatible_sides(lower_state_, upper_state_)) {
        throw std::invalid_argument("Invalid sampled nonlinear tube box dimensions or limits");
    }
    const double disturbance = disturbance_half_width_.maxCoeff();
    if (disturbance > 0.0) {
        const double denominator = contraction_bound_ == 0.0
                                       ? 1.0
                                       : std::nextafter(1.0 - contraction_bound_, 0.0);
        radius_ = std::nextafter(disturbance / denominator, infinity);
    }
    if (!std::isfinite(radius_)) {
        return;
    }
    input_margin_ = input_margins(gain_, radius_);
    if (!input_margin_.allFinite()) {
        return;
    }
    for (Eigen::Index i = 0; i < problem.lower_input.size(); ++i) {
        problem.lower_input(i) = tighten(problem.lower_input(i), input_margin_(i), false);
    }
    for (Eigen::Index i = 0; i < problem.upper_input.size(); ++i) {
        problem.upper_input(i) = tighten(problem.upper_input(i), input_margin_(i), true);
    }
    const auto tighten_state = [&](Matrix& side, bool upper) {
        if (side.size() == 0) {
            return;
        }
        // The current physical state is checked directly by update().
        side.col(0).setConstant(upper ? infinity : -infinity);
        for (Eigen::Index j = 1; j < side.cols(); ++j) {
            for (Eigen::Index i = 0; i < n; ++i) {
                side(i, j) = tighten(side(i, j), radius_, upper);
            }
        }
    };
    tighten_state(problem.lower_state, false);
    tighten_state(problem.upper_state, true);
    if (!compatible_sides(problem.lower_input, problem.upper_input) ||
        !compatible_sides(problem.lower_state, problem.upper_state)) {
        preparation_status_ = NumericalStatus::infeasible;
        return;
    }
    tightened_lower_input_ = problem.lower_input;
    tightened_upper_input_ = problem.upper_input;
    tightened_lower_state_ = problem.lower_state;
    tightened_upper_state_ = problem.upper_state;
    planner_.emplace(std::move(problem), options);
    preparation_status_ = NumericalStatus::success;
}

TubeNonlinearMpcResult TubeNonlinearMpc::update(double time, const Vector& measurement) {
    const auto n = system_.state_dimension;
    if (!std::isfinite(time) || measurement.size() != n || !measurement.allFinite()) {
        throw std::invalid_argument("Invalid sampled nonlinear tube time or measurement");
    }
    TubeNonlinearMpcResult result;
    if (!planner_) {
        result.status = preparation_status_;
        return result;
    }
    const double sample = system_.sample_time;
    if (next_time_) {
        const double roundoff = 8.0 * std::numeric_limits<double>::epsilon() *
                                std::max(std::abs(time), std::abs(*next_time_));
        if (std::abs(time - *next_time_) > std::min(0.25 * sample, roundoff)) {
            result.status = NumericalStatus::tolerance_not_met;
            return result;
        }
    }

    const Vector& center = nominal_state_ ? *nominal_state_ : measurement;
    result.error = measurement - center;
    if (!result.error.allFinite()) {
        return result;
    }
    if (predicted_measurement_) {
        result.disturbance = measurement - *predicted_measurement_;
        if (!result.disturbance->allFinite()) {
            return result;
        }
        if ((result.disturbance->cwiseAbs().array() > disturbance_half_width_.array()).any()) {
            result.status = NumericalStatus::infeasible;
            return result;
        }
    }
    const double error_norm = result.error.cwiseAbs().maxCoeff();
    if (error_norm > radius_ || !in_state_box(measurement, lower_state_, upper_state_, 0)) {
        result.status = NumericalStatus::infeasible;
        return result;
    }
    const double following_time = time + sample;
    if (!std::isfinite(following_time) || !(following_time > time)) {
        return result;
    }

    // Reuse the planner workspace without committing its warm state until
    // the physical command and nominal rollout have passed verification.
    result.plan = planner_->plan_impl(time, center, nullptr, false);
    if (!result.plan.complete()) {
        result.status = result.plan.optimization.status;
        return result;
    }
    if (!result.plan.controls.allFinite() || result.plan.controls.cols() == 0) {
        return result;
    }
    Matrix verified_states(n, result.plan.controls.cols() + 1);
    verified_states.col(0) = center;
    Vector state = center;
    const auto& transition = system_.transition.value;
    double previous_time = -infinity;
    for (Eigen::Index k = 0; k < result.plan.controls.cols(); ++k) {
        const double stage_time = time + static_cast<double>(k) * sample;
        if (!std::isfinite(stage_time) || !(stage_time > previous_time)) {
            return result;
        }
        previous_time = stage_time;
        const Vector input = result.plan.controls.col(k);
        if (!in_box(input, tightened_lower_input_, tightened_upper_input_)) {
            result.status = NumericalStatus::tolerance_not_met;
            return result;
        }
        state = transition(stage_time, state, input, parameters_);
        if (state.size() != n || !state.allFinite()) {
            return result;
        }
        verified_states.col(k + 1) = state;
        if (!in_state_box(state, tightened_lower_state_, tightened_upper_state_, k + 1)) {
            result.status = NumericalStatus::tolerance_not_met;
            return result;
        }
    }
    Vector command = result.plan.controls.col(0) - gain_ * result.error;
    if (!command.allFinite()) {
        return result;
    }
    if (!in_box(command, lower_input_, upper_input_)) {
        result.status = NumericalStatus::tolerance_not_met;
        return result;
    }
    Vector prediction = transition(time, measurement, command, parameters_);
    Vector next_center = verified_states.col(1);
    if (prediction.size() != n || !prediction.allFinite()) {
        return result;
    }
    const double predicted_error = (prediction - next_center).cwiseAbs().maxCoeff();
    const double expected_error = error_norm != 0.0 && contraction_bound_ != 0.0
                                      ? std::nextafter(contraction_bound_ * error_norm, infinity)
                                      : 0.0;
    if (!std::isfinite(predicted_error) || predicted_error > expected_error) {
        result.status = NumericalStatus::tolerance_not_met;
        return result;
    }

    planner_->commit_plan(result.plan, time);
    nominal_state_ = std::move(next_center);
    predicted_measurement_ = std::move(prediction);
    next_time_ = following_time;
    result.verified_nominal_states = std::move(verified_states);
    result.command = std::move(command);
    result.status = NumericalStatus::success;
    return result;
}

void TubeNonlinearMpc::reset() noexcept {
    if (planner_) {
        planner_->reset();
    }
    nominal_state_.reset();
    predicted_measurement_.reset();
    next_time_.reset();
}

} // namespace control_library

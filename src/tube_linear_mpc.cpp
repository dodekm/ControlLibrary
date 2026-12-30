#include <control_library/tube_linear_mpc.hpp>

#include "linear_mpc_detail.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

struct TubeGeometry {
    Matrix generators;
    Vector width, state_support, input_support;
    Eigen::Index terms{};
    double contraction{};
    NumericalStatus status{NumericalStatus::numerical_failure};
};

bool valid_box(const Vector& lower, const Vector& upper, Eigen::Index size) {
    return lower.size() == size && upper.size() == size && (lower.array() <= upper.array()).all() &&
           (lower.array() < infinity).all() && (upper.array() > -infinity).all();
}

bool in_box(const Eigen::Ref<const Vector>& value, const Vector& lower, const Vector& upper) {
    return (value.array() >= lower.array()).all() && (value.array() <= upper.array()).all();
}

void validate_nominal_options(const TubeLinearMpcOptions& options) {
    if (options.explicit_solver) {
        const auto& explicit_solver = *options.explicit_solver;
        if (explicit_solver.max_active_sets == 0 ||
            !(explicit_solver.feasibility_tolerance > 0.0 &&
              explicit_solver.feasibility_tolerance < 1.0) ||
            !(explicit_solver.rank_tolerance > 0.0 && explicit_solver.rank_tolerance < 1.0)) {
            throw std::invalid_argument("Invalid explicit tube MPC solver options");
        }
        return;
    }
    const auto& online = options.online;
    if (!std::isfinite(online.rho) || online.rho <= 0.0 || !std::isfinite(online.sigma) ||
        online.sigma <= 0.0 || !std::isfinite(online.absolute_tolerance) ||
        online.absolute_tolerance < 0.0 || !std::isfinite(online.relative_tolerance) ||
        online.relative_tolerance < 0.0 ||
        (online.absolute_tolerance == 0.0 && online.relative_tolerance == 0.0) ||
        online.max_iterations == 0) {
        throw std::invalid_argument("Invalid online tube MPC solver options");
    }
}

double inflated(double value, double pad) {
    return value == 0.0 ? 0.0 : std::nextafter((1.0 + pad) * value, infinity);
}

double physical_support(double support, double scale, double pad) {
    return support == 0.0 ? 0.0 : std::nextafter(inflated(support, pad) * scale, infinity);
}

std::vector<Eigen::Index> disturbance_coordinates(const DiscreteStateSpace& model,
                                                  const Matrix& gain, const Vector& disturbance) {
    std::vector<Eigen::Index> reached;
    std::vector<bool> states(static_cast<std::size_t>(disturbance.size()));
    const auto visit = [&](Eigen::Index i) {
        const auto idx = static_cast<std::size_t>(i);
        if (!states[idx]) {
            states[idx] = true;
            reached.push_back(i);
        }
    };
    for (Eigen::Index i = 0; i < disturbance.size(); ++i) {
        if (disturbance(i) > 0.0) {
            visit(i);
        }
    }
    if (reached.empty() || reached.size() == states.size()) {
        return reached;
    }

    // Establish invariant support with structural zeros. A rounded zero in
    // A + B*K can hide a nonzero coupling from an intermediate product.
    std::vector<bool> inputs(static_cast<std::size_t>(gain.rows()));
    for (std::size_t next = 0; next < reached.size() && reached.size() < states.size(); ++next) {
        const Eigen::Index j = reached[next];
        for (Eigen::Index i = 0; i < model.A.rows(); ++i) {
            if (model.A(i, j) != 0.0) {
                visit(i);
            }
        }
        for (Eigen::Index k = 0; k < gain.rows(); ++k) {
            const auto idx = static_cast<std::size_t>(k);
            if (gain(k, j) == 0.0 || inputs[idx]) {
                continue;
            }
            inputs[idx] = true;
            for (Eigen::Index i = 0; i < model.B.rows(); ++i) {
                if (model.B(i, k) != 0.0) {
                    visit(i);
                }
            }
        }
    }
    std::sort(reached.begin(), reached.end());
    return reached;
}

std::vector<Eigen::Index> unforced_diagonal(const DiscreteStateSpace& model, const Matrix& gain,
                                            const std::vector<Eigen::Index>& supported) {
    const Eigen::Index n = model.A.rows();
    if (supported.empty() || static_cast<Eigen::Index>(supported.size()) == n) {
        return {};
    }
    // Identify actuators that affect exactly one coordinate. An unforced
    // column is diagonal only if every path through A and B*K stays there.
    constexpr Eigen::Index unused = -1, multiple = -2;
    std::vector<Eigen::Index> actuator_row(static_cast<std::size_t>(gain.rows()), unused);
    for (Eigen::Index k = 0; k < gain.rows(); ++k) {
        auto& row = actuator_row[static_cast<std::size_t>(k)];
        for (Eigen::Index i = 0; i < n; ++i) {
            if (model.B(i, k) != 0.0) {
                if (row != unused) {
                    row = multiple;
                    break;
                }
                row = i;
            }
        }
    }
    std::vector<Eigen::Index> diagonal;
    auto active = supported.begin();
    for (Eigen::Index j = 0; j < n; ++j) {
        if (active != supported.end() && *active == j) {
            ++active;
            continue;
        }
        for (Eigen::Index i = 0; i < n; ++i) {
            if (i != j && model.A(i, j) != 0.0) {
                return {};
            }
        }
        for (Eigen::Index k = 0; k < gain.rows(); ++k) {
            const Eigen::Index row = actuator_row[static_cast<std::size_t>(k)];
            if (gain(k, j) != 0.0 && row != unused && row != j) {
                return {};
            }
        }
        diagonal.push_back(j);
    }
    return diagonal;
}

TubeGeometry invariant_tube(const DiscreteStateSpace& model, const Matrix& gain,
                            const Vector& disturbance, const TubeLinearMpcOptions& options) {
    const Eigen::Index n = model.A.rows();
    const auto supported = disturbance_coordinates(model, gain, disturbance);
    const auto diagonal = unforced_diagonal(model, gain, supported);
    const Eigen::Index support_size = static_cast<Eigen::Index>(supported.size());
    const Eigen::Index diagonal_size = static_cast<Eigen::Index>(diagonal.size());
    const Eigen::Index dimension = n - diagonal_size;
    const auto state_index = [&](Eigen::Index i) {
        return diagonal.empty() ? i : supported[static_cast<std::size_t>(i)];
    };
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double pad = 16.0 * epsilon * (double(n) + double(model.B.cols()) + 4.0);
    const double peak = disturbance.maxCoeff();
    const double floor = peak == 0.0 ? 0.0
                                     : std::max(std::sqrt(epsilon) * peak,
                                                std::numeric_limits<double>::denorm_min());
    const Vector width =
        disturbance.unaryExpr([&](double value) { return inflated(std::max(value, floor), pad); });
    const Vector shape = peak == 0.0 ? Vector::Ones(n).eval() : (width / peak).eval();
    const Matrix closed_loop = model.A + model.B * gain;
    const Matrix magnitude = model.A.cwiseAbs() + model.B.cwiseAbs() * gain.cwiseAbs();
    Matrix transition(dimension, dimension), transition_error(dimension, dimension);
    Matrix gain_in_shape(gain.rows(), dimension);
    if (diagonal.empty()) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const auto scale = shape(j) / shape.array();
            transition.col(j) = closed_loop.col(j).array() * scale;
            transition_error.col(j) =
                (magnitude.col(j).array() * scale * pad).unaryExpr([pad](double v) {
                    return inflated(v, pad);
                });
        }
        gain_in_shape = gain * shape.asDiagonal();
    } else {
        for (Eigen::Index j = 0; j < dimension; ++j) {
            const Eigen::Index col = state_index(j);
            gain_in_shape.col(j) = gain.col(col) * shape(col);
            for (Eigen::Index i = 0; i < dimension; ++i) {
                const Eigen::Index row = state_index(i);
                const double scale = shape(col) / shape(row);
                transition(i, j) = closed_loop(row, col) * scale;
                transition_error(i, j) = inflated(magnitude(row, col) * scale * pad, pad);
            }
        }
    }
    if (!shape.allFinite() || !transition.allFinite() || !transition_error.allFinite() ||
        !gain_in_shape.allFinite() || !magnitude.allFinite()) {
        return {};
    }

    // Work in disturbance-box coordinates. Enclose accumulated roundoff in
    // each power and its support sums before testing strict contraction.
    const Matrix transition_abs = transition.cwiseAbs();
    const Matrix transition_upper = transition_abs + transition_error;
    const Matrix step_error = transition_error + pad * transition_abs;
    const Matrix gain_abs = gain_in_shape.cwiseAbs();
    Matrix power = Matrix::Identity(dimension, dimension);
    Matrix power_error = Matrix::Zero(dimension, dimension);
    Vector state_sum = Vector::Zero(dimension), input_sum = Vector::Zero(gain.rows());

    // A proven diagonal complement contributes its scalar powers to the
    // same full-system contraction bound without dense matrix products.
    Vector diagonal_abs(diagonal_size), diagonal_roundoff(diagonal_size);
    for (Eigen::Index i = 0; i < diagonal_size; ++i) {
        const Eigen::Index axis = diagonal[static_cast<std::size_t>(i)];
        diagonal_abs(i) = std::abs(closed_loop(axis, axis));
        diagonal_roundoff(i) = inflated(magnitude(axis, axis) * pad, pad);
    }
    const Vector diagonal_upper = diagonal_abs + diagonal_roundoff;
    const Vector diagonal_step_error = diagonal_roundoff + pad * diagonal_abs;
    Vector diagonal_power = Vector::Ones(diagonal_size);
    Vector diagonal_error = Vector::Zero(diagonal_size);

    std::vector<Matrix> powers;
    TubeGeometry result;
    result.contraction = infinity;
    // Evaluate gathered columns once; passing an IndexedView through the products
    // copies its owning index vector repeatedly in Eigen's product evaluators.
    const auto accumulate_support = [&](const Matrix& columns, const Matrix& errors,
                                        const Matrix& bound) {
        powers.emplace_back(columns);
        state_sum = ((1.0 + pad) * (state_sum + bound.rowwise().sum())).eval();
        const Matrix projected = gain_in_shape * columns;
        const Matrix error = gain_abs * errors + pad * (gain_abs * bound);
        input_sum =
            ((1.0 + pad) * (input_sum + (projected.cwiseAbs() + error).rowwise().sum())).eval();
    };
    for (Eigen::Index i = 0; i < options.max_tube_terms; ++i) {
        const Matrix power_abs = power.cwiseAbs();
        if (support_size != 0) {
            const Matrix power_upper = power_abs + power_error;
            if (support_size == dimension) {
                accumulate_support(power, power_error, power_upper);
            } else {
                accumulate_support(power(Eigen::all, supported), power_error(Eigen::all, supported),
                                   power_upper(Eigen::all, supported));
            }
        }
        power = (transition * power).eval();
        power_error =
            ((1.0 + pad) * (transition_upper * power_error + step_error * power_abs)).eval();
        diagonal_error = ((1.0 + pad) * (diagonal_upper.array() * diagonal_error.array() +
                                         diagonal_step_error.array() * diagonal_power.array()))
                             .eval();
        diagonal_power.array() *= diagonal_abs.array();
        if (!power.allFinite() || !power_error.allFinite() || !state_sum.allFinite() ||
            !input_sum.allFinite() || !diagonal_power.allFinite() || !diagonal_error.allFinite()) {
            break;
        }
        const double matrix_bound = (power.cwiseAbs() + power_error).rowwise().sum().maxCoeff();
        const double diagonal_bound =
            diagonal.empty() ? 0.0 : (diagonal_power + diagonal_error).maxCoeff();
        const double alpha = inflated(std::max(matrix_bound, diagonal_bound), pad);
        if (alpha < 1.0 && alpha < result.contraction) {
            result.terms = i + 1;
            result.contraction = alpha;
            result.state_support = state_sum;
            result.input_support = input_sum;
            if (alpha <= options.target_tail_contraction) {
                break;
            }
        }
    }
    if (result.terms == 0) {
        if (power.allFinite() && power_error.allFinite() && state_sum.allFinite() &&
            input_sum.allFinite() && diagonal_power.allFinite() && diagonal_error.allFinite()) {
            result.status = NumericalStatus::tolerance_not_met;
        }
        return result;
    }

    const double tail = 1.0 - result.contraction;
    Vector state_support = Vector::Zero(n);
    result.width = Vector::Zero(n);
    for (Eigen::Index i = 0; i < support_size; ++i) {
        const auto axis = supported[static_cast<std::size_t>(i)];
        const Eigen::Index local = diagonal.empty() ? axis : i;
        result.width(axis) = width(axis);
        state_support(axis) =
            physical_support(shape(axis) * result.state_support(local) / tail, peak, pad);
    }
    result.state_support = std::move(state_support);
    result.input_support = (result.input_support / tail).eval();
    result.input_support =
        result.input_support.unaryExpr([&](double v) { return physical_support(v, peak, pad); });
    // A subnormal (or zero) normalized gain can lose far more than a relative
    // roundoff pad. Its physical support need not be tiny when peak is large.
    // For affected rows only, enclose K*E with the certified physical state box.
    for (Eigen::Index row = 0; row < gain.rows(); ++row) {
        bool needs_box = false;
        for (Eigen::Index j = 0; j < support_size; ++j) {
            const auto axis = supported[static_cast<std::size_t>(j)];
            const auto local = diagonal.empty() ? axis : j;
            if (gain(row, axis) != 0.0 &&
                std::abs(gain_in_shape(row, local)) < std::numeric_limits<double>::min()) {
                needs_box = true;
                break;
            }
        }
        if (needs_box) {
            double bound = 0.0;
            for (const auto axis : supported) {
                const double coefficient = std::abs(gain(row, axis));
                const double radius = result.state_support(axis);
                if (coefficient != 0.0 && radius != 0.0) {
                    const double term = std::nextafter(coefficient * radius, infinity);
                    bound = std::nextafter(bound + term, infinity);
                }
            }
            result.input_support(row) = bound;
        }
    }
    if (support_size == n) {
        result.generators.resize(n, n * result.terms);
        for (Eigen::Index i = 0; i < result.terms; ++i) {
            result.generators.middleCols(i * n, n) =
                ((shape.asDiagonal() * powers[static_cast<std::size_t>(i)]) / tail) * peak;
        }
    } else {
        result.generators = Matrix::Zero(n, support_size * result.terms);
    }
    if (support_size != 0 && support_size != n) {
        for (Eigen::Index i = 0; i < result.terms; ++i) {
            const auto& columns = powers[static_cast<std::size_t>(i)];
            for (Eigen::Index j = 0; j < support_size; ++j) {
                const auto axis = supported[static_cast<std::size_t>(j)];
                const Eigen::Index local = diagonal.empty() ? axis : j;
                result.generators.row(axis).segment(i * support_size, support_size) =
                    ((shape(axis) * columns.row(local)) / tail) * peak;
            }
        }
    }
    if (result.generators.allFinite() && result.state_support.allFinite() &&
        result.input_support.allFinite()) {
        result.status = NumericalStatus::success;
    }
    return result;
}

Vector tighten(const Vector& bound, const Vector& support, bool upper) {
    Vector result = bound;
    for (Eigen::Index i = 0; i < bound.size(); ++i) {
        if (std::isfinite(bound(i)) && support(i) != 0.0) {
            result(i) = upper ? std::nextafter(bound(i) - support(i), -infinity)
                              : std::nextafter(bound(i) + support(i), infinity);
        }
    }
    return result;
}

bool within_disturbance(const Vector& disturbance, const Vector& measured, const Vector& predicted,
                        const Vector& requested, const Vector& enclosure) {
    constexpr double relative = 8.0 * std::numeric_limits<double>::epsilon();
    for (Eigen::Index i = 0; i < disturbance.size(); ++i) {
        const double roundoff = relative * std::max(std::abs(measured(i)), std::abs(predicted(i)));
        if (std::abs(disturbance(i)) > enclosure(i) ||
            std::abs(disturbance(i)) > requested(i) + roundoff) {
            return false;
        }
    }
    return true;
}

} // namespace

TubeLinearMpc::TubeLinearMpc(DiscreteStateSpace model, Matrix state_weight, Matrix input_weight,
                             Matrix terminal_weight, Eigen::Index horizon, Vector input_lower,
                             Vector input_upper, Matrix feedback, Vector disturbance_half_width,
                             Vector state_lower, Vector state_upper, TubeLinearMpcOptions options)
    : model_(std::move(model)), state_weight_(std::move(state_weight)),
      input_weight_(std::move(input_weight)), terminal_weight_(std::move(terminal_weight)),
      horizon_(horizon), input_lower_(std::move(input_lower)), input_upper_(std::move(input_upper)),
      state_lower_(std::move(state_lower)), state_upper_(std::move(state_upper)),
      feedback_(std::move(feedback)), disturbance_half_width_(std::move(disturbance_half_width)),
      prepared_(prepare(options)) {}

TubeLinearMpc::Prepared TubeLinearMpc::prepare(const TubeLinearMpcOptions& options) const {
    validate(model_);
    const Eigen::Index n = model_.A.rows(), m = model_.B.cols();
    const auto index_max = std::numeric_limits<Eigen::Index>::max();
    const auto max_tube_terms = index_max / static_cast<Eigen::Index>(sizeof(double)) / n / n;
    const bool state_bounds = state_lower_.size() != 0 || state_upper_.size() != 0;
    if (m == 0 || horizon_ < 1 || horizon_ >= index_max / m ||
        !valid_box(input_lower_, input_upper_, m) ||
        (state_bounds && !valid_box(state_lower_, state_upper_, n)) || feedback_.rows() != m ||
        feedback_.cols() != n || !feedback_.allFinite() || disturbance_half_width_.size() != n ||
        !disturbance_half_width_.allFinite() || (disturbance_half_width_.array() < 0.0).any() ||
        options.max_tube_terms < 1 || options.max_tube_terms > max_tube_terms ||
        !(options.target_tail_contraction > 0.0 && options.target_tail_contraction < 1.0)) {
        throw std::invalid_argument(
            "Invalid tube MPC model, bounds, disturbance, or search options");
    }
    detail::check_mpc_weight(state_weight_, n, false);
    detail::check_mpc_weight(input_weight_, m, true);
    detail::check_mpc_weight(terminal_weight_, n, false);
    validate_nominal_options(options);

    TubeGeometry tube = invariant_tube(model_, feedback_, disturbance_half_width_, options);
    Prepared prepared;
    prepared.status = tube.status;
    if (tube.status != NumericalStatus::success) {
        return prepared;
    }
    prepared.generators = std::move(tube.generators);
    prepared.design_width = std::move(tube.width);
    prepared.state_margin = std::move(tube.state_support);
    prepared.input_margin = std::move(tube.input_support);
    prepared.terms = tube.terms;
    prepared.contraction = tube.contraction;

    prepared.input_lower = tighten(input_lower_, prepared.input_margin, false);
    prepared.input_upper = tighten(input_upper_, prepared.input_margin, true);
    if (state_bounds) {
        prepared.state_lower = tighten(state_lower_, prepared.state_margin, false);
        prepared.state_upper = tighten(state_upper_, prepared.state_margin, true);
    }
    if (!valid_box(prepared.input_lower, prepared.input_upper, m) ||
        (state_bounds && !valid_box(prepared.state_lower, prepared.state_upper, n))) {
        prepared.status = NumericalStatus::infeasible;
        return prepared;
    }
    try {
        auto qp = detail::condense_bounded_linear_mpc(
            model_, state_weight_, input_weight_, terminal_weight_, horizon_, prepared.input_lower,
            prepared.input_upper, prepared.state_lower, prepared.state_upper);
        if (options.explicit_solver) {
            const auto& solver = prepared.nominal.emplace<ExplicitParametricQuadraticProgram>(
                std::move(qp), *options.explicit_solver);
            prepared.status = solver.preparation_status();
        } else {
            prepared.nominal.emplace<PreparedParametricQuadraticProgram>(std::move(qp),
                                                                         options.online);
        }
    } catch (const std::runtime_error&) {
        prepared.nominal.emplace<std::monostate>();
        prepared.status = NumericalStatus::numerical_failure;
    } catch (const std::invalid_argument&) {
        // The user inputs have already been validated. A condensed Hessian
        // can lose positive definiteness when the state cost masks the input penalty.
        prepared.nominal.emplace<std::monostate>();
        prepared.status = NumericalStatus::numerical_failure;
    }
    return prepared;
}

TubeLinearMpcResult TubeLinearMpc::update(const Vector& measurement) {
    const Eigen::Index n = model_.A.rows(), m = model_.B.cols();
    if (measurement.size() != n || !measurement.allFinite()) {
        throw std::invalid_argument("Invalid tube MPC measurement");
    }
    TubeLinearMpcResult result;
    if (std::holds_alternative<std::monostate>(prepared_.nominal)) {
        result.status = prepared_.status;
        return result;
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
        if (!within_disturbance(*result.disturbance, measurement, *predicted_measurement_,
                                disturbance_half_width_, prepared_.design_width)) {
            result.status = NumericalStatus::infeasible;
            return result;
        }
    }
    if ((state_lower_.size() != 0 && !in_box(measurement, state_lower_, state_upper_)) ||
        (result.error.cwiseAbs().array() > prepared_.state_margin.array()).any()) {
        result.status = NumericalStatus::infeasible;
        return result;
    }

    Vector primal;
    const auto* online = std::get_if<PreparedParametricQuadraticProgram>(&prepared_.nominal);
    if (online) {
        auto candidate = online->solve(center, warm_start_);
        result.status = candidate.status;
        primal = std::move(candidate.primal);
    } else {
        auto candidate =
            std::get<ExplicitParametricQuadraticProgram>(prepared_.nominal).evaluate(center);
        result.status = candidate.status;
        result.region_index = candidate.region_index;
        primal = std::move(candidate.primal);
    }
    if (result.status != NumericalStatus::success) {
        return result;
    }
    result.nominal_inputs = Eigen::Map<const Matrix>(primal.data(), m, horizon_);
    result.nominal_states.resize(n, horizon_ + 1);
    result.nominal_states.col(0) = center;
    detail::rollout_linear_states(model_, result.nominal_inputs, result.nominal_states);
    Vector feedback_input = feedback_ * result.error;
    Vector command = result.nominal_inputs.col(0) + feedback_input;
    Vector prediction = model_.A * measurement + model_.B * command;
    if (!result.nominal_states.allFinite() || !result.nominal_inputs.allFinite() ||
        !command.allFinite() || !prediction.allFinite()) {
        result.status = NumericalStatus::numerical_failure;
        return result;
    }
    for (Eigen::Index k = 0; k < horizon_; ++k) {
        if (!in_box(result.nominal_inputs.col(k), prepared_.input_lower, prepared_.input_upper) ||
            (prepared_.state_lower.size() != 0 &&
             !in_box(result.nominal_states.col(k + 1), prepared_.state_lower,
                     prepared_.state_upper))) {
            result.status = NumericalStatus::tolerance_not_met;
            return result;
        }
    }
    if (!in_box(command, input_lower_, input_upper_) ||
        (feedback_input.cwiseAbs().array() > prepared_.input_margin.array()).any()) {
        result.status = NumericalStatus::tolerance_not_met;
        return result;
    }

    Vector next_center = result.nominal_states.col(1);
    Vector next_warm;
    if (online) {
        next_warm.resize(primal.size());
        next_warm.head(primal.size() - m) = primal.tail(primal.size() - m);
        next_warm.tail(m) = primal.tail(m);
    }
    result.command = std::move(command);
    nominal_state_ = std::move(next_center);
    predicted_measurement_ = std::move(prediction);
    warm_start_ = std::move(next_warm);
    return result;
}

void TubeLinearMpc::reset() noexcept {
    nominal_state_.reset();
    predicted_measurement_.reset();
    warm_start_.resize(0);
}

} // namespace control_library

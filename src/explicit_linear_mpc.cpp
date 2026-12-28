#include <control_library/explicit_linear_mpc.hpp>

#include "linear_mpc_detail.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

bool valid_interval(double lower, double upper) {
    return lower <= upper && lower < std::numeric_limits<double>::infinity() &&
           upper > -std::numeric_limits<double>::infinity();
}

bool finite_bound(double x) {
    return std::isfinite(x);
}

} // namespace

ExplicitLinearMpc::ExplicitLinearMpc(DiscreteStateSpace model, Matrix state_weight,
                                     Matrix input_weight, Matrix terminal_weight,
                                     Eigen::Index horizon, Vector input_lower, Vector input_upper,
                                     Vector state_lower, Vector state_upper,
                                     ParametricQuadraticProgramOptions options)
    : model_(std::move(model)), state_weight_(std::move(state_weight)),
      input_weight_(std::move(input_weight)), terminal_weight_(std::move(terminal_weight)),
      horizon_(horizon),
      prepared_(prepare(model_, state_weight_, input_weight_, terminal_weight_, horizon_,
                        input_lower, input_upper, state_lower, state_upper, options)) {
    state_weight_ = detail::symmetric_mpc_weight(state_weight_);
    input_weight_ = detail::symmetric_mpc_weight(input_weight_);
    terminal_weight_ = detail::symmetric_mpc_weight(terminal_weight_);
    cost_roundoff_ = detail::prepare_linear_cost_roundoff(state_weight_, input_weight_,
                                                         terminal_weight_, horizon_);
}

ParametricQuadraticProgram detail::condense_bounded_linear_mpc(
    const DiscreteStateSpace& model, const Matrix& Q, const Matrix& R, const Matrix& Qf,
    Eigen::Index horizon, const Vector& input_lower, const Vector& input_upper,
    const Vector& state_lower, const Vector& state_upper) {
    validate(model);
    const Eigen::Index n = model.A.rows(), m = model.B.cols();
    if (m == 0 || horizon < 1 || horizon >= std::numeric_limits<Eigen::Index>::max() / m ||
        input_lower.size() != m || input_upper.size() != m)
        throw std::invalid_argument("Invalid explicit MPC horizon or input bounds");
    detail::check_mpc_weight(Q, n, false);
    detail::check_mpc_weight(Qf, n, false);
    detail::check_mpc_weight(R, m, true);
    for (Eigen::Index i = 0; i < m; ++i)
        if (!valid_interval(input_lower(i), input_upper(i)))
            throw std::invalid_argument("Invalid explicit MPC input bounds");
    if (state_lower.size() != state_upper.size() ||
        (state_lower.size() != 0 && state_lower.size() != n))
        throw std::invalid_argument("State bounds must both be empty or match state dimension");
    for (Eigen::Index i = 0; i < state_lower.size(); ++i)
        if (!valid_interval(state_lower(i), state_upper(i)))
            throw std::invalid_argument("Invalid explicit MPC state bounds");

    const Eigen::Index nz = horizon * m;
    std::vector<Vector> rows, parameter_rows;
    std::vector<double> bounds;
    auto add_constraint = [&](const Vector& row, double bound, const Vector& param_gain) {
        rows.push_back(row);
        bounds.push_back(bound);
        parameter_rows.push_back(param_gain);
    };
    const auto observe = [&](Eigen::Index k, const Matrix& state_map, const Matrix& input_map) {
        const Eigen::Index offset = k * m;
        for (Eigen::Index j = 0; j < m; ++j) {
            Vector row = Vector::Zero(nz);
            row(offset + j) = 1.0;
            Vector zero_param = Vector::Zero(n);
            if (finite_bound(input_upper(j)))
                add_constraint(row, input_upper(j), zero_param);
            if (finite_bound(input_lower(j)))
                add_constraint(-row, -input_lower(j), zero_param);
        }
        if (state_lower.size()) {
            for (Eigen::Index j = 0; j < n; ++j) {
                const Vector input_row = input_map.row(j).transpose();
                const Vector state_gain = -state_map.row(j).transpose();
                if (finite_bound(state_upper(j)))
                    add_constraint(input_row, state_upper(j), state_gain);
                if (finite_bound(state_lower(j)))
                    add_constraint(-input_row, -state_lower(j), -state_gain);
            }
        }
    };
    auto condensed = detail::condense_linear_cost(
        model, detail::symmetric_mpc_weight(Q), detail::symmetric_mpc_weight(R),
        detail::symmetric_mpc_weight(Qf), horizon, observe);
    Matrix A(rows.size(), nz), B(rows.size(), n);
    Vector b(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        A.row(static_cast<Eigen::Index>(i)) = rows[i].transpose();
        B.row(static_cast<Eigen::Index>(i)) = parameter_rows[i].transpose();
        b(static_cast<Eigen::Index>(i)) = bounds[i];
    }
    return {std::move(condensed.hessian), Vector::Zero(nz), std::move(condensed.gradient_map),
            std::move(A), std::move(b), std::move(B)};
}

ExplicitLinearMpc::Prepared
ExplicitLinearMpc::prepare(const DiscreteStateSpace& model, const Matrix& Q, const Matrix& R,
                           const Matrix& Qf, Eigen::Index horizon, const Vector& input_lower,
                           const Vector& input_upper, const Vector& state_lower,
                           const Vector& state_upper,
                           const ParametricQuadraticProgramOptions& options) {
    auto qp = detail::condense_bounded_linear_mpc(model, Q, R, Qf, horizon, input_lower,
                                                   input_upper, state_lower, state_upper);
    return Prepared(ExplicitParametricQuadraticProgram(std::move(qp), options));
}

ExplicitLinearMpcResult ExplicitLinearMpc::plan(const Vector& state) const {
    const Eigen::Index n = model_.A.rows(), m = model_.B.cols();
    if (state.size() != n || !state.allFinite())
        throw std::invalid_argument("Invalid state for explicit MPC plan");
    const auto fit = prepared_.qp.evaluate(state);
    ExplicitLinearMpcResult result;
    result.status = fit.status;
    result.region_index = fit.region_index;
    if (fit.status != NumericalStatus::success)
        return result;
    result.inputs = Eigen::Map<const Matrix>(fit.primal.data(), m, horizon_);
    result.states.resize(n, horizon_ + 1);
    result.states.col(0) = state;
    result.objective = detail::rollout_linear_cost(model_, state_weight_, input_weight_,
                                                   terminal_weight_, cost_roundoff_, result.inputs,
                                                   result.states);
    if (!result.states.allFinite() || !result.inputs.allFinite() ||
        !std::isfinite(result.objective)) {
        result.status = NumericalStatus::numerical_failure;
        result.inputs.resize(0, 0);
        result.states.resize(0, 0);
        result.region_index.reset();
        return result;
    }
    result.command = Vector(result.inputs.col(0));
    return result;
}

const std::vector<ParametricQuadraticRegion>& ExplicitLinearMpc::regions() const noexcept {
    return prepared_.qp.regions();
}
NumericalStatus ExplicitLinearMpc::preparation_status() const noexcept {
    return prepared_.qp.preparation_status();
}
std::size_t ExplicitLinearMpc::active_sets_examined() const noexcept {
    return prepared_.qp.active_sets_examined();
}

} // namespace control_library

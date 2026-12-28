#include <control_library/mpc.hpp>

#include "linear_mpc_detail.hpp"
#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace detail {

void check_mpc_weight(const Matrix& weight, Eigen::Index n, bool positive_definite) {
    if (weight.rows() != n || weight.cols() != n || !weight.allFinite()) {
        throw std::invalid_argument("Invalid linear quadratic weight dimensions or values");
    }
    // isApprox compares squared norms. Normalize first so large and small units
    // cannot make both sides overflow to infinity or underflow to zero.
    const double magnitude = weight.cwiseAbs().maxCoeff();
    if (magnitude == 0.0) {
        if (positive_definite) {
            throw std::invalid_argument("MPC input weight must be positive definite");
        }
        return;
    }
    const Matrix normalized = weight.array() / magnitude;
    if (!normalized.isApprox(normalized.transpose(), 1e-12)) {
        throw std::invalid_argument("MPC weight must be symmetric");
    }
    const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(symmetric_mpc_weight(normalized),
                                                         Eigen::EigenvaluesOnly);
    if (spectrum.info() != Eigen::Success || !spectrum.eigenvalues().allFinite()) {
        throw std::runtime_error("MPC weight factorization failed");
    }
    const double scale = spectrum.eigenvalues().cwiseAbs().maxCoeff();
    const double minimum = spectrum.eigenvalues().minCoeff();
    if (positive_definite ? minimum <= 0 : minimum < -1e-12 * scale) {
        throw std::invalid_argument("MPC weight is not positive (semi)definite");
    }
}

Matrix symmetric_mpc_weight(const Matrix& value) {
    if ((value.array() == value.transpose().array()).all()) {
        return value;
    }
    // Taking each half separately can discard a subnormal entry. Sum first
    // when an addition cannot overflow and scale each operand in the large case.
    return value.binaryExpr(value.transpose(), [](double a, double b) {
        constexpr double limit = 0.5 * std::numeric_limits<double>::max();
        return std::max(std::abs(a), std::abs(b)) <= limit ? 0.5 * (a + b) : 0.5 * a + 0.5 * b;
    });
}

namespace {

constexpr double cost_relative_tolerance = 1e-8;

double underflow_cost_bound(Eigen::Index dimension, double count, double peak) {
    const double length = static_cast<double>(dimension) + 1.0;
    // Include underflow in W*x, amplified by x in the outer dot product,
    // and underflow in the dot products, stage totals, and accumulated cost.
    return (8.0 * std::numeric_limits<double>::denorm_min() * count * length * length) *
           std::max(1.0, peak);
}

bool well_conditioned_cost_weight(const Matrix& weight, double magnitude, double roundoff) {
    if (magnitude == 0.0) {
        return true;
    }
    const Vector row_sums = (weight.array().abs() / magnitude).rowwise().sum();
    const double upper = row_sums.maxCoeff();
    const double margin = upper * (4.0 * roundoff / cost_relative_tolerance);
    for (Eigen::Index i = 0; i < weight.rows(); ++i) {
        if (row_sums(i) == 0.0 && (weight.row(i).array() == 0.0).all()) {
            continue;
        }
        // A Gershgorin lower bound on the weighted support. The margin also
        // covers roundoff when forming the normalized row sums and diagonal.
        if (2.0 * (weight(i, i) / magnitude) - row_sums(i) <= margin) {
            return false;
        }
    }
    return true;
}

double quadratic_roundoff_bound(double magnitude, Eigen::Index dimension, double count,
                                double peak, double roundoff) {
    if (magnitude == 0.0 || peak == 0.0) {
        return 0.0;
    }
    int weight_exponent = 0, peak_exponent = 0;
    const double w = std::frexp(magnitude, &weight_exponent);
    const double x = std::frexp(peak, &peak_exponent);
    const double length = static_cast<double>(dimension);
    // Sum |x_i W_ij x_j| is bounded by n^2*max(|W|)*max(|x|)^2.
    // Restore the exponent after multiplying by the roundoff factor.
    const double normal = std::scalbn(roundoff * count * length * length * w * x * x,
                                     weight_exponent + 2 * peak_exponent);
    return normal + underflow_cost_bound(dimension, count, peak);
}

bool finite_cost_needs_recovery(double cost, const LinearCostRoundoff& roundoff,
                                const Matrix& inputs, const Matrix& states) {
    if (cost > roundoff.fast_cost_floor) {
        return false;
    }
    if (roundoff.roundoff >= 0.125) {
        return true;
    }
    const Eigen::Index horizon = inputs.cols();
    const auto& weights = roundoff.maximum_weights;
    const auto error = [&](double magnitude, const auto& block) {
        if (magnitude == 0.0) {
            return 0.0;
        }
        return quadratic_roundoff_bound(magnitude, block.rows(), static_cast<double>(block.cols()),
                                         block.cwiseAbs().maxCoeff(), roundoff.roundoff);
    };
    const double bound = error(weights[0], states.leftCols(horizon)) + error(weights[1], inputs) +
                         error(weights[2], states.col(horizon));
    return bound > cost_relative_tolerance * std::abs(cost);
}

// The input response at each earlier node is the last m*k columns of
// the terminal response, followed by zeros. Consequently the sum of all
// interior state costs is a block-diagonal prefix sum of one Gram matrix.
void add_interior_cost(Matrix& hessian, const Matrix& terminal_response, const Matrix& Q,
                       Eigen::Index m) {
    const Eigen::Index width = terminal_response.cols() - m;
    if (width == 0) {
        return;
    }
    const auto response = terminal_response.rightCols(width);
    hessian.topLeftCorner(width, width).noalias() = (response.transpose() * Q) * response;
    // Each block (i,j) also receives the accumulated block (i+1,j+1).
    // Traverse right to left so source and destination columns never alias.
    for (Eigen::Index col = width - m; col > 0; col -= m) {
        hessian.block(0, col - m, width - m, m) += hessian.block(m, col, width - m, m);
    }
}

void propagate_state(const DiscreteStateSpace& model, const Matrix& inputs, Matrix& states,
                     Eigen::Index k) {
    states.col(k + 1).noalias() = model.A * states.col(k);
    states.col(k + 1).noalias() += model.B * inputs.col(k);
}

double recover_linear_cost(const Matrix& Q, const Matrix& R, const Matrix& Qf,
                           const Matrix& inputs, const Matrix& states) {
    QuadraticCostAccumulator cost;
    std::vector<QuadraticCostAccumulator::Factor> factors(
        static_cast<std::size_t>(std::max(states.rows(), inputs.rows())));
    const auto add_half_quadratic = [&](const auto& value, const Matrix& weight) {
        for (Eigen::Index i = 0; i < value.size(); ++i) {
            factors[static_cast<std::size_t>(i)] = QuadraticCostAccumulator::split(value(i));
        }
        // The stored weights are symmetric. Off-diagonal terms occur twice,
        // so only their diagonal counterparts retain the factor of one half.
        for (Eigen::Index j = 0; j < value.size(); ++j) {
            if (value(j) == 0.0) {
                continue;
            }
            for (Eigen::Index i = 0; i <= j; ++i) {
                if (value(i) != 0.0 && weight(i, j) != 0.0) {
                    cost.add(factors[static_cast<std::size_t>(i)], factors[static_cast<std::size_t>(j)],
                             weight(i, j), i == j);
                }
            }
        }
    };
    for (Eigen::Index k = 0; k < inputs.cols(); ++k) {
        add_half_quadratic(states.col(k), Q);
        add_half_quadratic(inputs.col(k), R);
    }
    add_half_quadratic(states.col(inputs.cols()), Qf);
    return cost.finish();
}

} // namespace

CondensedLinearCost condense_linear_cost(const DiscreteStateSpace& model, const Matrix& Q,
                                         const Matrix& R, const Matrix& Qf, Eigen::Index horizon,
                                         const PredictionObserver& observe) {
    const Eigen::Index n = model.A.rows();
    const Eigen::Index m = model.B.cols();
    const Eigen::Index decision_size = horizon * m;
    Matrix hessian = Matrix::Zero(decision_size, decision_size);
    Matrix gradient = Matrix::Zero(decision_size, n);
    Matrix state_map = Matrix::Identity(n, n);
    Matrix input_map = Matrix::Zero(n, decision_size);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        const Eigen::Index offset = k * m;
        state_map = (model.A * state_map).eval();
        if (offset > 0) {
            input_map.leftCols(offset) = (model.A * input_map.leftCols(offset)).eval();
        }
        input_map.middleCols(offset, m) = model.B;
        const auto active = input_map.leftCols(offset + m);
        const Matrix& weight = k + 1 == horizon ? Qf : Q;
        const Matrix weighted_transpose = active.transpose() * weight;
        if (k + 1 == horizon) {
            add_interior_cost(hessian, input_map, Q, m);
            hessian.noalias() += weighted_transpose * active;
        }
        gradient.topRows(offset + m).noalias() += weighted_transpose * state_map;
        if (observe) {
            observe(k, state_map, input_map);
        }
    }
    for (Eigen::Index offset = 0; offset < decision_size; offset += m) {
        hessian.block(offset, offset, m, m) += R;
    }
    if (!gradient.allFinite() || !hessian.allFinite()) {
        throw std::runtime_error("MPC prediction model overflowed during preparation");
    }
    return {symmetric_mpc_weight(hessian), std::move(gradient)};
}

void rollout_linear_states(const DiscreteStateSpace& model, const Matrix& inputs, Matrix& states) {
    for (Eigen::Index k = 0; k < inputs.cols(); ++k) {
        propagate_state(model, inputs, states, k);
    }
}

LinearCostRoundoff prepare_linear_cost_roundoff(const Matrix& Q, const Matrix& R, const Matrix& Qf,
                                               Eigen::Index horizon) {
    const std::array<double, 3> maxima{Q.cwiseAbs().maxCoeff(), R.cwiseAbs().maxCoeff(),
                                       Qf.cwiseAbs().maxCoeff()};
    const double steps = static_cast<double>(horizon);
    const double operations = 2.0 * static_cast<double>(std::max(Q.rows(), R.rows())) + steps + 4.0;
    const double roundoff = 8.0 * std::numeric_limits<double>::epsilon() * operations;
    double direct_floor = std::numeric_limits<double>::infinity();
    if (roundoff < 0.125 && well_conditioned_cost_weight(Q, maxima[0], roundoff) &&
        well_conditioned_cost_weight(R, maxima[1], roundoff) &&
        well_conditioned_cost_weight(Qf, maxima[2], roundoff)) {
        constexpr double peak = std::numeric_limits<double>::max();
        const auto underflow = [&](const Matrix& weight, double magnitude, double count) {
            return magnitude == 0.0 ? 0.0 : underflow_cost_bound(weight.rows(), count, peak);
        };
        const double floor = underflow(Q, maxima[0], steps) + underflow(R, maxima[1], steps) +
                             underflow(Qf, maxima[2], 1.0);
        direct_floor = 4.0 * floor / cost_relative_tolerance;
    }
    return {maxima, roundoff, direct_floor};
}

double rollout_linear_cost(const DiscreteStateSpace& model, const Matrix& Q, const Matrix& R,
                           const Matrix& Qf, const LinearCostRoundoff& roundoff,
                           const Matrix& inputs, Matrix& states) {
    double cost = 0.;
    Vector weighted(std::max(states.rows(), inputs.rows()));
    auto weighted_state = weighted.head(states.rows());
    auto weighted_input = weighted.head(inputs.rows());
    for (Eigen::Index k = 0; k < inputs.cols(); ++k) {
        propagate_state(model, inputs, states, k);
        weighted_state.noalias() = Q * states.col(k);
        const double state_cost = states.col(k).dot(weighted_state);
        weighted_input.noalias() = R * inputs.col(k);
        cost += 0.5 * (state_cost + inputs.col(k).dot(weighted_input));
    }
    weighted_state.noalias() = Qf * states.col(inputs.cols());
    cost += 0.5 * states.col(inputs.cols()).dot(weighted_state);
    if ((!std::isfinite(cost) || finite_cost_needs_recovery(cost, roundoff, inputs, states)) &&
        states.allFinite() && inputs.allFinite()) {
        return recover_linear_cost(Q, R, Qf, inputs, states);
    }
    return cost;
}

} // namespace detail

std::optional<Vector> LinearQuadraticTrajectory::first_input() const {
    if (status != NumericalStatus::success || inputs.cols() == 0) {
        return std::nullopt;
    }
    return Vector(inputs.col(0));
}

LinearMpc::LinearMpc(DiscreteStateSpace model, Matrix state_weight, Matrix input_weight,
                     Matrix terminal_weight, Eigen::Index horizon, Vector input_lower,
                     Vector input_upper)
    : model_(std::move(model)), state_weight_(std::move(state_weight)),
      input_weight_(std::move(input_weight)), terminal_weight_(std::move(terminal_weight)),
      horizon_(horizon), problem_(prepare(model_, state_weight_, input_weight_, terminal_weight_,
                                          horizon_, input_lower, input_upper)) {
    state_weight_ = detail::symmetric_mpc_weight(state_weight_);
    input_weight_ = detail::symmetric_mpc_weight(input_weight_);
    terminal_weight_ = detail::symmetric_mpc_weight(terminal_weight_);
    cost_roundoff_ = detail::prepare_linear_cost_roundoff(state_weight_, input_weight_,
                                                         terminal_weight_, horizon_);
}

LinearMpc::Prepared LinearMpc::prepare(const DiscreteStateSpace& model, const Matrix& Q,
                                       const Matrix& R, const Matrix& Qf, Eigen::Index horizon,
                                       const Vector& lower, const Vector& upper) {
    validate(model);
    const Eigen::Index n = model.A.rows();
    const Eigen::Index m = model.B.cols();
    if (!m || horizon < 1 || horizon >= std::numeric_limits<Eigen::Index>::max() / m ||
        lower.size() != m || upper.size() != m) {
        throw std::invalid_argument("Invalid MPC horizon or bound dimensions");
    }
    detail::check_mpc_weight(Q, n, false);
    detail::check_mpc_weight(Qf, n, false);
    detail::check_mpc_weight(R, m, true);
    auto condensed = detail::condense_linear_cost(model, detail::symmetric_mpc_weight(Q),
                                                  detail::symmetric_mpc_weight(R),
                                                  detail::symmetric_mpc_weight(Qf), horizon);
    return {std::move(condensed.gradient_map),
            BoxQuadraticSolver(std::move(condensed.hessian), lower.replicate(horizon, 1),
                               upper.replicate(horizon, 1))};
}

LinearQuadraticTrajectory LinearMpc::plan(const Vector& state, const Vector& initial,
                                          const BoxQuadraticOptions& options) const {
    if (state.size() != model_.A.rows() || !state.allFinite()) {
        throw std::invalid_argument("Invalid initial state for an MPC plan");
    }
    const Vector linear_term = problem_.gradient_map * state;
    if (!linear_term.allFinite()) {
        return {{},
                {},
                NumericalStatus::numerical_failure,
                0,
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::infinity()};
    }
    const auto fit = problem_.solver.solve(linear_term, initial, options);
    const Eigen::Index m = model_.B.cols();
    Matrix inputs = Eigen::Map<const Matrix>(fit.solution.data(), m, horizon_);
    Matrix states(state.size(), horizon_ + 1);
    states.col(0) = state;
    const double cost = detail::rollout_linear_cost(model_, state_weight_, input_weight_,
                                                    terminal_weight_, cost_roundoff_, inputs, states);
    const auto status =
        states.allFinite() && std::isfinite(cost) ? fit.status : NumericalStatus::numerical_failure;
    return {std::move(states),          std::move(inputs), status, fit.iterations, cost,
            fit.projected_gradient_norm};
}

} // namespace control_library

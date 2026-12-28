#include <control_library/moving_horizon_estimation.hpp>

#include "mhe_sliding_fixture.hpp"

#include <Eigen/Cholesky>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

Vector scalar(double value) {
    return Vector::Constant(1, value);
}

Matrix variance(double value) {
    return Matrix::Constant(1, 1, value);
}

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

void test_linear_gaussian_conditioning() {
    Matrix a(2, 2), p(2, 2), q(2, 2), c(2, 2), r(2, 2);
    a << 1.0, 0.3, 0.0, 0.8;
    p << 0.7, -0.1, -0.1, 0.4;
    q << 0.2, 0.08, 0.08, 0.15;
    c << 1.0, 0.2, -0.3, 0.8;
    r << 0.1, -0.02, -0.02, 0.25;
    const Vector b = (Vector(2) << 0.2, 0.6).finished();
    const Vector d = (Vector(2) << 0.4, -0.5).finished();
    const Vector clock = (Vector(2) << -0.2, 0.15).finished();
    MovingHorizonEstimationProblem problem;
    problem.system = {
        2,
        1,
        1,
        2,
        0.2,
        {[a, b](double, const Vector& x, const Vector& u, const Vector& parameters) -> Vector {
             return a * x + b * u(0) * parameters(0);
         },
         {},
         {}},
        {[c, d, clock](double t, const Vector& x, const Vector& u, const Vector&) -> Vector {
             return c * x + d * u(0) + clock * t;
         },
         {},
         {}}};
    problem.initial_time = 0.7;
    problem.parameters = scalar(1.3);
    problem.arrival_mean = (Vector(2) << 0.6, -0.2).finished();
    problem.arrival_covariance = p;
    problem.process_covariance = q;
    problem.measurement_covariance = r;
    problem.inputs = variance(0.7);
    problem.initial_measurement_input = scalar(-0.2);
    const Vector first = (Vector(2) << 0.9, 0.2).finished();
    const Vector last = (Vector(2) << 0.8, -0.3).finished();
    problem.measurements = {first, last};

    // Condition p(x0, x1) on the joint observation [y0, y1] by Gaussian regression.
    Matrix joint_covariance(4, 4), output_map = Matrix::Zero(4, 4);
    Matrix noise = Matrix::Zero(4, 4);
    joint_covariance.topLeftCorner(2, 2) = p;
    joint_covariance.topRightCorner(2, 2) = p * a.transpose();
    joint_covariance.bottomLeftCorner(2, 2) = a * p;
    joint_covariance.bottomRightCorner(2, 2) = a * p * a.transpose() + q;
    output_map.topLeftCorner(2, 2) = c;
    output_map.bottomRightCorner(2, 2) = c;
    noise.topLeftCorner(2, 2) = r;
    noise.bottomRightCorner(2, 2) = r;
    Vector mean(4), result_measurement(4), offset(4);
    mean << problem.arrival_mean, a * problem.arrival_mean + 0.91 * b;
    result_measurement << first, last;
    offset << -0.2 * d + 0.7 * clock, 0.7 * d + 0.9 * clock;
    const Matrix cross = joint_covariance * output_map.transpose();
    const Matrix innovation_covariance = output_map * cross + noise;
    const Vector expected = mean + cross * innovation_covariance.llt().solve(
                                               result_measurement - output_map * mean - offset);

    NonlinearProgramOptions options;
    options.maximum_iterations = 1;
    const auto estimate = solve_moving_horizon_estimation(problem, {}, options);
    check(estimate.complete(), "Linear MHE completes");
    check(estimate.optimization.iterations == 1 && estimate.optimization.function_evaluations == 2,
          "The whitened batch curvature solves the linear MHE in one step");
    check((estimate.states.col(0) - expected.head(2)).norm() < 5e-6,
          "MHE arrival-node state agrees with batch conditioning");
    check((estimate.states.col(1) - expected.tail(2)).norm() < 5e-6,
          "MHE final state agrees with batch conditioning");
}

void test_gauss_newton_identity_fallbacks() {
    const auto identity = [](double, const Vector& state, const Vector&, const Vector&) { return state; };
    MovingHorizonEstimationProblem problem;
    problem.system = {2, 0, 0, 0, 1.0, {identity, {}, {}}, {}};
    problem.arrival_mean = Vector::Zero(2);
    problem.arrival_covariance = (Vector(2) << 1e-310, 2.0).finished().asDiagonal();
    problem.process_covariance = Matrix::Identity(2, 2);
    Matrix guess(2, 1);
    guess << 0.0, 1.0;
    NonlinearProgramOptions options;
    options.maximum_iterations = 1;
    const auto overflow = solve_moving_horizon_estimation(problem, guess, options);
    check(overflow.optimization.status == NumericalStatus::max_iterations &&
              overflow.optimization.iterations == 1 && overflow.optimization.function_evaluations == 2,
          "A nonrepresentable seed preserves the identity SQP step and work count");
    near(overflow.states(0, 0), 0.0, 1e-14, "The stiff coordinate stays at its mean");
    near(overflow.states(1, 0), 0.5, 1e-14, "Identity curvature gives the analytic step");

    problem.system = {1, 0, 0, 1, 1.0, {identity, {}, {}}, {}};
    problem.system.output.value = [](double, const Vector& x, const Vector&, const Vector&) {
        return scalar(x(0) * x(0) * x(0));
    };
    problem.system.output.jacobian = [](double, const Vector& x, const Vector&, const Vector&) {
        return ModelJacobian{variance(3.0 * x(0) * x(0)), Matrix(1, 0), Matrix(1, 0)};
    };
    constexpr double initial = 0.02;
    problem.arrival_mean = scalar(initial);
    problem.arrival_covariance = variance(1e12);
    problem.process_covariance = variance(1.0);
    problem.measurement_covariance = variance(1.0);
    problem.measurements = {scalar(1.0)};
    options.maximum_line_search_steps = 1;
    options.optimality_tolerance = 1e-9;
    const auto rejected_trial = solve_moving_horizon_estimation(problem, {}, options);
    check(rejected_trial.optimization.status == NumericalStatus::max_iterations &&
              rejected_trial.optimization.iterations == 1 &&
              rejected_trial.optimization.function_evaluations == 3,
          "Rejected Gauss–Newton trial is counted and the identity attempt fits the iteration budget");
    const double expected = initial + 3.0 * initial * initial * (1.0 - initial * initial * initial);
    near(rejected_trial.states(0, 0), expected, 1e-14,
         "The identity retry starts at the same projected initial point");
}

void test_banded_active_set_releases_nonzero_bound() {
    constexpr Eigen::Index nodes = 64;
    MovingHorizonEstimationProblem problem;
    problem.system = {1, 0, 0, 1, 0.125, {}, {}};
    problem.system.transition.value = [](double t, const Vector& state, const Vector&, const Vector&) {
        return scalar(t == 0.0 ? state(0) : 0.0);
    };
    problem.system.transition.jacobian = [](double t, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{variance(t == 0.0 ? 1.0 : 0.0), Matrix(1, 0), Matrix(1, 0)};
    };
    problem.system.output.value = [](double, const Vector& state, const Vector&, const Vector&) {
        return state;
    };
    problem.system.output.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{variance(1.0), Matrix(1, 0), Matrix(1, 0)};
    };
    problem.inputs.resize(0, nodes - 1);
    problem.arrival_mean = scalar(2.0);
    problem.arrival_covariance = variance(1.0);
    problem.process_covariance = variance(1.0);
    problem.measurement_covariance = variance(1.0);
    problem.measurements.resize(nodes);
    problem.measurements[1] = scalar(-7.0);
    problem.lower_state = Matrix::Zero(1, nodes);
    problem.lower_state(0, 1) = -1.0;
    problem.upper_state = Matrix::Zero(1, nodes);
    problem.upper_state.leftCols(2).setConstant(std::numeric_limits<double>::infinity());
    NonlinearProgramOptions options;
    options.maximum_iterations = 1;
    const auto estimate = solve_moving_horizon_estimation(problem, {}, options);
    // The unconstrained first two states are (-1,-4). Their lower bounds
    // initially enter together. The sign test must release the first bound.
    check(estimate.complete() && estimate.optimization.iterations == 1 &&
              estimate.optimization.function_evaluations == 2,
          "Banded MHE releases a bound and solves the affine window in one step");
    near(estimate.states(0, 0), 0.5, 1e-12, "Released state accounts for its neighbor's nonzero bound");
    near(estimate.states(0, 1), -1.0, 1e-12, "Second state retains its active lower bound");
    near(estimate.optimization.variable_multipliers(0), 0.0, 1e-12, "Released bound has no multiplier");
    near(estimate.optimization.variable_multipliers(1), -4.5, 1e-12, "Lower-bound multiplier has the correct sign");
    check(estimate.states.rightCols(nodes - 2).isZero(0.0),
          "Pinned suffix nodes retain their exact state values");
}

void test_cold_nonlinear_window_uses_feasible_merit_direction() {
    const auto windows = mhe_test_fixture::nonlinear_sliding_windows(16, 3, 1);
    const auto& window = windows.front();
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 5e-7;
    options.maximum_iterations = 250;
    const auto estimate = solve_moving_horizon_estimation(window.problem, {}, options);
    check(estimate.complete() &&
              estimate.optimization.feasibility_residual <= options.feasibility_tolerance &&
              estimate.optimization.stationarity_residual <= options.optimality_tolerance,
          "Cold nonlinear MHE converges after its approximate QP step is projected");
    check((estimate.states - window.states).cwiseAbs().maxCoeff() < 1e-6 &&
              (estimate.optimization.variable_multipliers - window.multipliers)
                      .lpNorm<Eigen::Infinity>() < 1e-6,
          "Cold recovery matches the analytic trajectory and signed bound multipliers");
    near(estimate.optimization.objective, window.objective, 1e-10,
         "Cold recovery achieves the independent posterior objective");
}

void test_missing_measurement_and_active_bound() {
    const auto identity = [](double, const Vector& x, const Vector&, const Vector&) { return x; };
    MovingHorizonEstimationProblem problem;
    problem.system = {1, 0, 0, 1, 0.1, {identity, {}, {}}, {identity, {}, {}}};
    problem.arrival_mean = scalar(0.0);
    problem.arrival_covariance = variance(0.8);
    problem.process_covariance = variance(0.2);
    problem.measurement_covariance = variance(0.1);
    problem.inputs.resize(0, 1);
    problem.measurements = {std::nullopt, scalar(3.0)};
    problem.upper_state = (Matrix(1, 2) << std::numeric_limits<double>::infinity(), 1.0).finished();
    const auto estimate = solve_moving_horizon_estimation(problem, Matrix::Constant(1, 2, 2.0));
    check(estimate.complete(), "MHE with active bound completes");
    near(estimate.states(0, 0), 0.8, 2e-6, "First state conditions on the bounded final state");
    near(estimate.states(0, 1), 1.0, 1e-10, "State estimate reaches the final-node upper bound");
    near(estimate.optimization.objective, 20.5, 1e-9, "Objective omits the missing sample");
    check(estimate.optimization.variable_multipliers(1) > 0.0, "Upper-bound multiplier sign");
}

void test_nonlinear_transition_and_sensor() {
    const auto transition = [](double, const Vector& x, const Vector&, const Vector&) {
        return scalar(x(0) * x(0) + 0.2);
    };
    const auto output = [](double t, const Vector& x, const Vector&, const Vector&) {
        return scalar(std::sin(x(0)) + t);
    };
    MovingHorizonEstimationProblem problem;
    problem.system = {1, 0, 0, 1, 0.1, {transition, {}, {}}, {output, {}, {}}};
    problem.initial_time = 1.0;
    problem.arrival_mean = scalar(0.7);
    problem.arrival_covariance = variance(0.4);
    problem.process_covariance = variance(0.2);
    problem.measurement_covariance = variance(0.1);
    problem.inputs.resize(0, 1);
    const double final_state = 0.69;
    problem.measurements = {std::nullopt, scalar(std::sin(final_state) + 1.1)};
    const auto estimate = solve_moving_horizon_estimation(problem, Matrix::Constant(1, 2, 0.5));
    check(estimate.complete(), "Nonlinear MHE completes");
    near(estimate.states(0, 0), 0.7, 4e-6, "Nonlinear initial state");
    near(estimate.states(0, 1), final_state, 4e-6, "Nonlinear final state");
    check(estimate.optimization.objective < 1e-11, "Consistent nonlinear model has zero residual");

    problem.process_covariance.setZero();
    bool threw = false;
    try {
        solve_moving_horizon_estimation(problem);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "Singular process covariance is rejected");
}

void test_callback_workspace_values_with_missing_measurements() {
    MovingHorizonEstimationProblem problem;
    problem.initial_time = 2.0;
    problem.arrival_mean = scalar(0.0);
    problem.arrival_covariance = variance(0.8);
    problem.process_covariance = variance(0.2);
    problem.measurement_covariance = variance(0.1);
    problem.inputs = (Matrix(1, 3) << 0.1, 0.2, 0.3).finished();
    problem.initial_measurement_input = scalar(-0.4);
    problem.parameters = scalar(0.7);
    problem.measurements = {scalar(0.0), std::nullopt, std::nullopt, scalar(0.0)};

    std::vector<std::tuple<double, double, double, double>> transition_points;
    std::vector<std::tuple<double, double, double, double>> output_points;
    const auto identity = [](double, const Vector& state, const Vector&, const Vector&) {
        return state;
    };
    problem.system = {1, 1, 1, 1, 0.25, {identity, {}, {}}, {identity, {}, {}}};
    problem.system.transition.value = [&](double time, const Vector& state, const Vector& input,
                                          const Vector& parameters) {
        transition_points.emplace_back(time, state(0), input(0), parameters(0));
        return state + input + parameters;
    };
    problem.system.transition.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Ones(1, 1), Matrix::Ones(1, 1), Matrix::Ones(1, 1)};
    };
    problem.system.output.value = [&](double time, const Vector& state, const Vector& input,
                                      const Vector& parameters) {
        output_points.emplace_back(time, state(0), input(0), parameters(0));
        return state + input + parameters + Vector::Constant(1, time);
    };
    problem.system.output.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Ones(1, 1), Matrix::Ones(1, 1), Matrix::Ones(1, 1)};
    };

    const Matrix initial_states = (Matrix(1, 4) << 0.25, 1.25, -0.5, 2.0).finished();
    NonlinearProgramOptions options;
    options.maximum_iterations = 0;
    const auto result = solve_moving_horizon_estimation(problem, initial_states, options);
    check(result.optimization.status == NumericalStatus::max_iterations &&
              transition_points.size() == 3 && output_points.size() == 2,
          "Zero-iteration MHE evaluates each transition and observed measurement once");

    const std::tuple<double, double, double, double> expected_transitions[] = {
        {2.0, 0.25, 0.1, 0.7}, {2.25, 1.25, 0.2, 0.7}, {2.5, -0.5, 0.3, 0.7}};
    for (std::size_t k = 0; k < transition_points.size(); ++k) {
        check(transition_points[k] == expected_transitions[k],
              "MHE transition callback receives each node's time, state, input, and parameters");
    }
    const std::tuple<double, double, double, double> expected_outputs[] = {
        {2.0, 0.25, -0.4, 0.7}, {2.75, 2.0, 0.3, 0.7}};
    for (std::size_t k = 0; k < output_points.size(); ++k) {
        check(output_points[k] == expected_outputs[k],
              "MHE measurement callback skips missing nodes and preserves held-input indexing");
    }
}

void test_bounded_nonlinear_window_with_correlated_measurements() {
    constexpr Eigen::Index n = 2;
    constexpr Eigen::Index horizon = 35;
    const Matrix identity = Matrix::Identity(n, n);
    const Matrix R = (Matrix(n, n) << 1.0, 0.125, 0.125, 0.75).finished();
    const Matrix A = (Matrix(n, n) << 0.5, 0.125, -0.0625, 0.625).finished();
    const auto transition = [A](double, const Vector& state, const Vector& input,
                                const Vector&) -> Vector {
        return A * state + 0.0625 * state.array().square().matrix() + input;
    };

    MovingHorizonEstimationProblem problem;
    problem.system.state_dimension = n;
    problem.system.input_dimension = n;
    problem.system.output_dimension = n;
    problem.system.sample_time = 0.125;
    problem.system.transition.value = transition;
    problem.system.transition.jacobian = [A, identity, n](double, const Vector& state, const Vector&,
                                                          const Vector&) {
        Matrix state_jacobian = A;
        state_jacobian.diagonal() += 0.125 * state;
        return ModelJacobian{std::move(state_jacobian), identity, Matrix(n, 0)};
    };
    problem.system.output.value = [](double, const Vector& state, const Vector&, const Vector&) {
        return state;
    };
    problem.system.output.jacobian = [identity, n](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{identity, Matrix::Zero(n, n), Matrix(n, 0)};
    };
    problem.arrival_covariance = identity;
    problem.process_covariance = 0.5 * identity;
    problem.measurement_covariance = R;
    problem.initial_measurement_input = Vector::Zero(n);
    problem.inputs.resize(n, horizon);
    const double inf = std::numeric_limits<double>::infinity();
    problem.lower_state = Matrix::Constant(n, horizon + 1, -inf);
    problem.upper_state = Matrix::Constant(n, horizon + 1, inf);

    Matrix exact(n, horizon + 1), expected_dual(n, horizon + 1), initial(n, horizon + 1);
    double expected_objective = 0.0;
    for (Eigen::Index k = 0; k <= horizon; ++k) {
        Vector gradient = Vector::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            const double value = static_cast<double>((i + 2 * k) % 7 - 3) * 0.0625;
            exact(i, k) = value;
            initial(i, k) = value + ((i + k) % 2 == 0 ? 0.375 : -0.5);
            switch ((i + k) % 5) {
            case 0:
                problem.upper_state(i, k) = value;
                gradient(i) = -0.125;
                break;
            case 1:
                problem.lower_state(i, k) = value;
                gradient(i) = 0.125;
                break;
            case 2:
                problem.lower_state(i, k) = problem.upper_state(i, k) = value;
                gradient(i) = 0.0625;
                break;
            default:
                break;
            }
        }
        expected_dual.col(k) = -gradient;
        problem.measurements.emplace_back((exact.col(k) - R * gradient).eval());
        expected_objective += 0.5 * gradient.dot(R * gradient);
    }
    problem.arrival_mean = exact.col(0);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        problem.inputs.col(k) = exact.col(k + 1) -
                                transition(0.125 * k, exact.col(k), Vector::Zero(n), Vector{});
    }

    NonlinearProgramOptions options;
    options.optimality_tolerance = 1e-7;
    const auto fit = solve_moving_horizon_estimation(problem, initial, options);
    check(fit.complete() && fit.optimization.iterations >= 2,
          "Bounded nonlinear MHE takes multiple SQP steps");
    // At the planted trajectory the arrival and process residuals are zero.
    // The strictly convex measurement term attains its box minimum there.
    check((fit.states - exact).cwiseAbs().maxCoeff() < 2e-6 &&
              (fit.optimization.variable_multipliers - expected_dual.reshaped())
                      .cwiseAbs().maxCoeff() < 2e-6 &&
              fit.optimization.feasibility_residual <= options.feasibility_tolerance &&
              fit.optimization.stationarity_residual <= options.optimality_tolerance &&
              fit.optimization.complementarity_residual <= options.optimality_tolerance,
          "Bounded MHE meets the independent primal and signed KKT reference");
    near(fit.optimization.objective, expected_objective, 1e-8, "Planted bounded MHE objective");
}

} // namespace

int main() {
    test_linear_gaussian_conditioning();
    test_gauss_newton_identity_fallbacks();
    test_banded_active_set_releases_nonzero_bound();
    test_cold_nonlinear_window_uses_feasible_merit_direction();
    test_missing_measurement_and_active_bound();
    test_nonlinear_transition_and_sensor();
    test_callback_workspace_values_with_missing_measurements();
    test_bounded_nonlinear_window_with_correlated_measurements();
}

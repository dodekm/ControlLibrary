#include <control_library/moving_horizon_estimation.hpp>

#include "mhe_sliding_fixture.hpp"

#include <Eigen/Cholesky>

#include <algorithm>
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

void test_fixed_inputs_and_parameters_with_sparse_measurements() {
    // MHE optimizes only the four node states. Both the known control and
    // fixed model parameter may legitimately be at their zero domain boundary.
    // The corresponding square roots have no finite derivative at zero, but
    // the state derivative needed by this problem is well defined.
    for (bool boundary : {true, false}) {
        MovingHorizonEstimationProblem problem;
        problem.initial_time = 1.0;
        problem.arrival_mean = scalar(0.5);
        problem.arrival_covariance = variance(0.5);
        problem.process_covariance = variance(0.25);
        problem.measurement_covariance = variance(0.5);
        problem.inputs = (Matrix(2, 3) << 0.0, 0.0, 0.0, 0.125, -0.25, 0.375).finished();
        problem.initial_measurement_input = (Vector(2) << 0.0, -0.5).finished();
        problem.parameters = (Vector(2) << 0.0, 0.25).finished();
        problem.measurements = {scalar(1.5), std::nullopt, std::nullopt, scalar(-0.5)};
        constexpr double a = 0.75;
        int transition_calls = 0, output_calls = 0;
        bool fixed_coordinates = true;
        const auto known_term = [boundary](double value) {
            return boundary ? std::sqrt(value) : value;
        };
        DifferentiableModelMap transition, output;
        transition.value = [&](double t, const Vector& state, const Vector& input,
                                const Vector& parameters) {
            ++transition_calls;
            const auto k = static_cast<Eigen::Index>((t - 1.0) / 0.5);
            fixed_coordinates &= input == problem.inputs.col(k) &&
                                 parameters == problem.parameters;
            return scalar(a * state(0) + known_term(input(0)) + input(1) +
                          known_term(parameters(0)) + parameters(1));
        };
        output.value = [&](double t, const Vector& state, const Vector& input,
                            const Vector& parameters) {
            ++output_calls;
            const auto k = static_cast<Eigen::Index>((t - 1.0) / 0.5);
            const Vector expected_input = k == 0 ? problem.initial_measurement_input
                                                  : problem.inputs.col(k - 1).eval();
            fixed_coordinates &= input == expected_input && parameters == problem.parameters;
            return scalar(state(0) + known_term(input(0)) + 2.0 * input(1) +
                          known_term(parameters(0)) - parameters(1));
        };
        problem.system = {1, 2, 2, 1, 0.5, transition, output};

        // Independently solve the batch Gaussian MAP equations in whitened
        // coordinates: one arrival, three process, and two measurement rows.
        Matrix design = Matrix::Zero(6, 4);
        Vector rhs(6);
        const double arrival_root = std::sqrt(problem.arrival_covariance(0, 0));
        const double process_root = std::sqrt(problem.process_covariance(0, 0));
        const double measurement_root = std::sqrt(problem.measurement_covariance(0, 0));
        design(0, 0) = 1.0 / arrival_root;
        rhs(0) = problem.arrival_mean(0) / arrival_root;
        for (Eigen::Index k = 0; k < 3; ++k) {
            design(k + 1, k) = -a / process_root;
            design(k + 1, k + 1) = 1.0 / process_root;
            rhs(k + 1) = (problem.inputs(1, k) + problem.parameters(1)) / process_root;
        }
        design(4, 0) = design(5, 3) = 1.0 / measurement_root;
        rhs(4) = ((*problem.measurements.front())(0) -
                  (2.0 * problem.initial_measurement_input(1) - problem.parameters(1))) /
                 measurement_root;
        rhs(5) = ((*problem.measurements.back())(0) -
                  (2.0 * problem.inputs(1, 2) - problem.parameters(1))) /
                 measurement_root;
        const Vector expected = (design.transpose() * design).ldlt().solve(design.transpose() * rhs);
        const double expected_objective = 0.5 * (design * expected - rhs).squaredNorm();

        NonlinearProgramOptions options;
        options.maximum_iterations = 1;
        const auto result = solve_moving_horizon_estimation(problem, {}, options);
        check(result.complete() && result.optimization.iterations == 1 &&
                  result.optimization.function_evaluations == 2,
              "MHE remains solvable with prescribed domain-boundary inputs and parameters");
        check((result.states.row(0).transpose() - expected).stableNorm() < 5e-7,
              "Sparse-measurement MHE agrees with independent batch MAP states");
        near(result.optimization.objective, expected_objective, 1e-10,
             "Sparse-measurement MHE agrees with the independent objective");
        // One nominal evaluation plus two state probes per model call; no
        // probes or derivatives for the two inputs or two fixed parameters.
        check(fixed_coordinates && transition_calls == 2 * 3 * 3 && output_calls == 2 * 2 * 3,
              "Finite differences preserve prescribed data and omit missing measurements");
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

void test_residual_workspace_mixed_dimensions() {
    constexpr Eigen::Index n = 2, nodes = 5;
    Matrix transition(n,n), output(1,n), p(n,n), q(n,n);
    transition << 0.75, 0.12, -0.07, 0.91;
    output << 1.0, -0.4;
    p << 0.6, 0.18, 0.18, 0.42;
    q << 0.07, -0.02, -0.02, 0.09;
    const Matrix r = variance(0.13);
    MovingHorizonEstimationProblem problem;
    problem.system = {n,0,0,1,0.2,
        {[transition](double, const Vector& x,const Vector&,const Vector&) -> Vector { return transition*x; },
         [transition](double,const Vector&,const Vector&,const Vector&) { return ModelJacobian{transition,Matrix(2,0),Matrix(2,0)}; }, {}},
        {[output](double,const Vector& x,const Vector&,const Vector&) -> Vector { return output*x; },
         [output](double,const Vector&,const Vector&,const Vector&) { return ModelJacobian{output,Matrix(1,0),Matrix(1,0)}; }, {}}};
    problem.arrival_mean = (Vector(n) << 0.4,-0.2).finished();
    problem.arrival_covariance=p;
    problem.process_covariance=q;
    problem.measurement_covariance=r;
    problem.inputs=Matrix(0,nodes-1);
    problem.measurements={scalar(0.3), std::nullopt, scalar(-0.2), std::nullopt, scalar(0.8)};
    // Independent block Gaussian MAP equation, with correlated state residuals
    // and a different measurement dimension, including missing samples.
    Matrix normal=Matrix::Zero(n*nodes,n*nodes);
    Vector rhs=Vector::Zero(n*nodes);
    const Matrix pinv=p.llt().solve(Matrix::Identity(n,n));
    const Matrix qinv=q.llt().solve(Matrix::Identity(n,n));
    normal.topLeftCorner(n,n)+=pinv;
    rhs.head(n)=pinv*problem.arrival_mean;
    for(Eigen::Index i=0;i<nodes-1;++i) {
        normal.block(i*n,i*n,n,n)+=transition.transpose()*qinv*transition;
        normal.block(i*n,(i+1)*n,n,n)-=transition.transpose()*qinv;
        normal.block((i+1)*n,i*n,n,n)-=qinv*transition;
        normal.block((i+1)*n,(i+1)*n,n,n)+=qinv;
    }
    for(Eigen::Index i=0;i<nodes;++i) {
        if(problem.measurements[i]) {
            normal.block(i*n,i*n,n,n)+=output.transpose()*output/r(0,0);
            rhs.segment(i*n,n)+=output.transpose()*(*problem.measurements[i])/r(0,0);
        }
    }
    const Vector oracle=normal.ldlt().solve(rhs);
    NonlinearProgramOptions options;
    options.maximum_iterations=3;
    for(double initial : {0.0,2.0}) {
        const auto result=solve_moving_horizon_estimation(problem,Matrix::Constant(n,nodes,initial),options);
        check(result.complete() && (result.states.reshaped()-oracle).norm()<2e-6,
              "Mixed-dimension MHE residual workspace preserves the correlated batch MAP solution");
    }
}

void test_covariance_units_and_local_symmetry() {
    const auto identity=[](double,const Vector& x,const Vector&,const Vector&) {return x;};
    const auto jac=[](double,const Vector& x,const Vector&,const Vector&) {
        return ModelJacobian{Matrix::Identity(x.size(),x.size()),Matrix(x.size(),0),Matrix(x.size(),0)};
    };
    MovingHorizonEstimationProblem p;
    p.system = {2,0,0,0,1.0,{identity,jac,{}},{}};
    p.arrival_mean=Vector::Zero(2);
    Matrix diagonal=Matrix::Zero(2,2);
    diagonal.diagonal()<<0x1p800,0x1p-800;
    Matrix correlated=diagonal;
    // D=diag(2^400,2^-400), so covariance(0,1)=correlation(0,1).
    correlated(0,1)=correlated(1,0)=0.25;
    p.arrival_covariance=diagonal;
    p.process_covariance=diagonal;
    Matrix initial(2,1);
    initial.col(0)<<0.5*0x1p400,-0.25*0x1p-400;
    NonlinearProgramOptions opts;
    opts.maximum_iterations=0;
    const auto diagonal_result=solve_moving_horizon_estimation(p,initial,opts);
    check(diagonal_result.optimization.status==NumericalStatus::max_iterations &&
              diagonal_result.optimization.function_evaluations==1 && diagonal_result.states==initial,
          "Independent positive variances retain both physical units in MHE");
    near(diagonal_result.optimization.objective,0.15625,1e-14,
         "Independent standardized arrival residual objective");

    // Exercise arrival, process and measurement factors together. In
    // correlation coordinates the three standardized residuals are
    // (0.5,-0.25), (0.25,0.5), and (0.25,0.25), respectively.
    p.system={2,0,0,2,1.0,{identity,jac,{}},{identity,jac,{}}};
    p.arrival_covariance=correlated;
    p.measurement_covariance=correlated;
    p.inputs=Matrix(0,1);
    p.measurements={std::nullopt,(Vector(2)<<0.5*0x1p400,0.0).finished()};
    Matrix window(2,2);
    window.col(0)=initial.col(0);
    window.col(1)<<0.75*0x1p400,0.25*0x1p-400;
    const auto mixed=solve_moving_horizon_estimation(p,window,opts);
    check(mixed.optimization.status==NumericalStatus::max_iterations &&
              mixed.optimization.function_evaluations==1 && mixed.states==window,
          "MHE correlated whitening evaluates all differently scaled residual blocks");
    // Inverse correlation is [1,-1/4;-1/4,1]/(15/16). Thus the
    // respective half-quadratic costs are exactly 0.2, 0.15625, 0.05.
    near(mixed.optimization.objective,0.40625,2e-14,
         "Mixed-unit MHE objective against independent analytic correlation inverse");

    // The large, independent first variance must not hide gross asymmetry
    // between two smaller physical channels, including a covariance of an
    // unused residual block whose data are still required to be valid.
    MovingHorizonEstimationProblem invalid;
    invalid.system={3,0,0,3,1.0,{identity,jac,{}},{identity,jac,{}}};
    invalid.arrival_mean=Vector::Zero(3);
    invalid.arrival_covariance=Matrix::Identity(3,3);
    invalid.process_covariance=Matrix::Identity(3,3);
    invalid.measurement_covariance=Matrix::Identity(3,3);
    Matrix asym=Matrix::Identity(3,3);
    asym(0,0)=0x1p40;
    asym(1,2)=0.75; asym(2,1)=-0.75;
    for (int kind=0;kind<3;++kind) {
        auto problem=invalid;
        if(kind==0)problem.arrival_covariance=asym;
        if(kind==1)problem.process_covariance=asym;
        if(kind==2)problem.measurement_covariance=asym;
        bool rejected=false;
        try {(void)solve_moving_horizon_estimation(problem,{},opts);}
        catch(const std::invalid_argument&) {rejected=true;}
        check(rejected,"MHE rejects asymmetric covariance in its own correlation units");
    }
    Matrix singular=Matrix::Identity(3,3);
    singular(0,0)=0x1p40;
    singular(1,2)=singular(2,1)=1.0;
    invalid.arrival_covariance=singular;
    bool rejected=false;
    try {(void)solve_moving_horizon_estimation(invalid,{},opts);}
    catch(const std::invalid_argument&) {rejected=true;}
    check(rejected,"MHE still rejects a singular correlation matrix");
}

void test_exact_small_covariance_contract() {
    // Raw singular covariances can pass the rounded correlation LLT.
    // Validate all explicit covariance blocks even when no corresponding
    // residual is present, and before calling the user's model functions.
    auto trial=[](const Matrix& covariance,int block,bool active,bool valid) {
        const Eigen::Index n=covariance.rows();
        int calls=0;
        const auto identity=[&](double,const Vector& x,const Vector&,const Vector&) {
            ++calls;return x;
        };
        MovingHorizonEstimationProblem p;
        p.system={n,0,0,n,1.,{identity,{},{}},{identity,{},{}}};
        p.arrival_mean=Vector::Zero(n);
        p.arrival_covariance=p.process_covariance=p.measurement_covariance=Matrix::Identity(n,n);
        p.inputs=Matrix(0,active?1:0);
        if(active)p.measurements={std::nullopt,Vector::Zero(n)};
        if(block==0)p.arrival_covariance=covariance;
        if(block==1)p.process_covariance=covariance;
        if(block==2)p.measurement_covariance=covariance;
        Matrix start=Matrix::Ones(n,active?2:1);
        if(active)start.col(1)*=2.; // nonzero process residual as well as output residual
        NonlinearProgramOptions opts;opts.maximum_iterations=0;
        bool rejected=false;
        try {
            const auto r=solve_moving_horizon_estimation(p,start,opts);
            check(valid,"Original exact singular or indefinite explicit MHE covariance accepted");
            check(r.states==start && std::isfinite(r.optimization.objective) &&
                  r.optimization.function_evaluations==1,
                  "A strict positive nearby covariance keeps the old evaluable trajectory");
        } catch(const std::invalid_argument&) {rejected=true;}
        check(rejected==!valid,"Exact small prior covariance contract");
        if(!valid)check(calls==0,"Invalid covariance fails before any user model evaluation");
    };
    for(double sign:{1.,-1.}) {
        Matrix p(2,2);p<<2.,sign*4.,sign*4.,8.;
        for(bool active:{false,true})for(int kind=0;kind<3;++kind)trial(p,kind,active,false);
        Matrix positive=p;positive(0,1)=positive(1,0)=std::nextafter(sign*4.,0.);
        Matrix negative=p;negative(0,1)=negative(1,0)=std::nextafter(sign*4.,sign*8.);
        for(int kind=0;kind<3;++kind){trial(positive,kind,true,true);trial(negative,kind,true,false);}
    }
    Matrix rank2(3,3);rank2<<2.,0.,2.,0.,2.,2.,2.,2.,4.;
    for(bool active:{false,true})for(int kind=0;kind<3;++kind)trial(rank2,kind,active,false);
    Matrix positive=rank2;positive(2,2)=4.+0x1p-47;
    Matrix negative=rank2;negative(2,2)=std::nextafter(4.,0.);
    for(int kind=0;kind<3;++kind){trial(positive,kind,true,true);trial(negative,kind,true,false);}
    Matrix tolerated(2,2);tolerated<<1.,.25,.25+0x1p-50,2.;
    for(int kind=0;kind<3;++kind)trial(tolerated,kind,true,true);
}

void test_half_whitened_norm_range() {
    const auto identity=[](double,const Vector& x,const Vector&,const Vector&) {return x;};
    MovingHorizonEstimationProblem p;
    p.system={1,0,0,0,1.0,{identity,{},{}},{}};
    p.arrival_mean=Vector::Zero(1);
    p.arrival_covariance=p.process_covariance=Matrix::Identity(1,1);
    NonlinearProgramOptions opts;
    opts.maximum_iterations=0;
    const auto large=solve_moving_horizon_estimation(p,Matrix::Constant(1,1,0x1p512),opts);
    check(large.optimization.status==NumericalStatus::max_iterations &&
              large.optimization.function_evaluations==1 && large.states(0,0)==0x1p512,
          "MHE evaluates a finite half-square despite overflow of the unweighted square");
    near(large.optimization.objective/0x1p1023,1.0,0.0,"Representable extreme whitened objective");

    // Four squared terms, each 9/16 of the smallest subnormal, should
    // sum before halving and rounding: 4 * (9/16) / 2 = 9/8 -> 1 unit.
    p.system={4,0,0,0,1.0,{identity,{},{}},{}};
    p.arrival_mean=Vector::Zero(4);
    p.arrival_covariance=p.process_covariance=Matrix::Identity(4,4);
    const Matrix tiny=Matrix::Constant(4,1,0.75*0x1p-537);
    const auto small=solve_moving_horizon_estimation(p,tiny,opts);
    check(small.complete() && small.optimization.function_evaluations==1 && small.states==tiny &&
              small.optimization.objective==std::numeric_limits<double>::denorm_min(),
          "Sum and halve subnormal squared residual contributions before rounding");
}

void test_representable_affine_time_grid() {
    constexpr double big = 0x1.8p1023, ulp = 0x1p-52;
    constexpr double fractional_step = 0x1.ccccccccccccdp-53;
    const double maximum = std::numeric_limits<double>::max();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    struct GridCase {
        double initial, step;
        Eigen::Index intervals;
        std::vector<double> expected;
        bool missing_middle{false};
    };
    // Empty expected clock means a genuinely invalid grid. Finite reference
    // nodes are specific dyadic values, not the implementation's FMA result.
    // Independent two-round binary64 reference for the accepted legacy
    // grid. In particular k=3 is 2^-54, not the fused result 2^-55.
    const std::vector<double> decimal_grid{
        -0x1.3333333333333p-2, -0x1.9999999999999p-3,
        -0x1.9999999999998p-4, 0x1p-54, 0x1.999999999999cp-4};
    const std::vector<GridCase> cases{
        {-big, big, 2, {-big, 0.0, big}},
        {-maximum, maximum, 2, {-maximum, 0.0, maximum}},
        {1.0, fractional_step, 5,
         {1.0, 1.0 + ulp, 1.0 + 2.0 * ulp, 1.0 + 3.0 * ulp,
          1.0 + 4.0 * ulp, 1.0 + 5.0 * ulp}},
        {1.0, fractional_step, 4,
         {1.0, 1.0 + ulp, 1.0 + 2.0 * ulp, 1.0 + 3.0 * ulp,
          1.0 + 4.0 * ulp}},
        {1.0, fractional_step, 6, {}}, // fused k=6 also collapses
        {-big, big, 3, {}},            // true final overflow
        {1.0, ulp / 4.0, 1, {}},      // no advancing representable node
        {nan, 0.1, 4, {}},
        {-0.25, 0.125, 0, {-0.25}},
        {-0.3, 0.1, 4, decimal_grid, true}};
    for (bool analytical : {false, true}) {
        for (const auto& fixture : cases) {
            std::vector<double> transitions, outputs, transition_jacobians, output_jacobians;
            const auto time_index = [&](double t) {
                const auto it = std::find(fixture.expected.begin(), fixture.expected.end(), t);
                check(it != fixture.expected.end(), "MHE callback received an unexpected clock");
                return static_cast<double>(it - fixture.expected.begin());
            };
            DifferentiableModelMap transition, output;
            transition.value = [&](double t, const Vector& x, const Vector&, const Vector&) -> Vector {
                transitions.push_back(t);
                (void)time_index(t);
                return x + Vector::Ones(1);
            };
            output.value = [&](double t, const Vector& x, const Vector&, const Vector&) -> Vector {
                outputs.push_back(t);
                return x + scalar(time_index(t));
            };
            if (analytical) {
                transition.jacobian = [&](double t, const Vector&, const Vector&, const Vector&) {
                    transition_jacobians.push_back(t);
                    (void)time_index(t);
                    return ModelJacobian{Matrix::Ones(1, 1), Matrix(1, 0), Matrix(1, 0)};
                };
                output.jacobian = [&](double t, const Vector&, const Vector&, const Vector&) {
                    output_jacobians.push_back(t);
                    (void)time_index(t);
                    return ModelJacobian{Matrix::Ones(1, 1), Matrix(1, 0), Matrix(1, 0)};
                };
            }
            MovingHorizonEstimationProblem problem;
            problem.system = {1, 0, 0, 1, fixture.step, transition, output};
            problem.initial_time = fixture.initial;
            problem.arrival_mean = Vector::Zero(1);
            problem.arrival_covariance = problem.process_covariance =
                problem.measurement_covariance = Matrix::Ones(1, 1);
            problem.inputs = Matrix(0, fixture.intervals);
            Matrix guess(1, fixture.intervals + 1);
            std::vector<double> expected_transitions, expected_outputs,
                expected_transition_jacobians, expected_output_jacobians;
            for (Eigen::Index k = 0; k <= fixture.intervals; ++k) {
                guess(0, k) = static_cast<double>(k);
                const bool measured = !(fixture.missing_middle && k == 2);
                if (measured)
                    problem.measurements.emplace_back(scalar(2.0 * k));
                else
                    problem.measurements.push_back(std::nullopt);
                if (fixture.expected.empty())
                    continue;
                // The numerical state Jacobian uses the nominal and two
                // state probes at exactly the same timestamp.
                for (int j = 0; j < (analytical ? 1 : 3); ++j) {
                    if (k < fixture.intervals)
                        expected_transitions.push_back(fixture.expected[k]);
                    if (measured)
                        expected_outputs.push_back(fixture.expected[k]);
                }
                if (analytical) {
                    if (k < fixture.intervals)
                        expected_transition_jacobians.push_back(fixture.expected[k]);
                    if (measured)
                        expected_output_jacobians.push_back(fixture.expected[k]);
                }
            }
            NonlinearProgramOptions opts;
            opts.maximum_iterations = 1;
            if (fixture.expected.empty()) {
                bool rejected = false;
                try {
                    (void)solve_moving_horizon_estimation(problem, guess, opts);
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                check(rejected && transitions.empty() && outputs.empty() &&
                          transition_jacobians.empty() && output_jacobians.empty(),
                      "Invalid MHE clock is rejected before evaluating the model");
                continue;
            }
            const auto result = solve_moving_horizon_estimation(problem, guess, opts);
            check(result.complete() && result.states == guess &&
                      result.optimization.objective == 0.0 &&
                      result.optimization.stationarity_residual == 0.0 &&
                      result.optimization.function_evaluations == 1 &&
                      result.optimization.iterations == 0,
                  "Representable MHE grid preserves the exact zero-residual solution");
            check(transitions == expected_transitions && outputs == expected_outputs &&
                      transition_jacobians == expected_transition_jacobians &&
                      output_jacobians == expected_output_jacobians,
                  "MHE transition, output and derivative callbacks share the accepted time grid");
        }
    }
}

} // namespace

int main() {
    test_covariance_units_and_local_symmetry();
    test_exact_small_covariance_contract();
    test_half_whitened_norm_range();
    test_linear_gaussian_conditioning();
    test_gauss_newton_identity_fallbacks();
    test_banded_active_set_releases_nonzero_bound();
    test_cold_nonlinear_window_uses_feasible_merit_direction();
    test_missing_measurement_and_active_bound();
    test_nonlinear_transition_and_sensor();
    test_callback_workspace_values_with_missing_measurements();
    test_bounded_nonlinear_window_with_correlated_measurements();
    test_fixed_inputs_and_parameters_with_sparse_measurements();
    test_residual_workspace_mixed_dimensions();
    test_representable_affine_time_grid();
}

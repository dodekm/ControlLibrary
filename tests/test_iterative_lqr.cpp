#include <control_library/iterative_lqr.hpp>

#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace control_library;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Matrix state_transition(double time) {
    return (Matrix(2, 2) << 0.9, 0.12 + 0.02 * time, -0.1, 0.94).finished();
}

Matrix input_transition(double time) {
    return (Matrix(2, 2) << 0.07, 0.15, 0.35 - 0.01 * time, -0.08).finished();
}

void test_fixed_parameter_derivative_paths() {
    // At fixed p=0, sqrt(p) is a valid model value and its x/u partials
    // are smooth; the unused parameter partial is undefined. The one-step
    // scalar quadratic has the independent optimum u=-(1+sqrt(p))/2.
    for (int mode = 0; mode < 14; ++mode) {
        const bool ordinary = mode >= 8 && mode <= 10;
        const bool valid = mode <= 2 || ordinary || mode == 13;
        const bool analytic = mode == 1 || mode == 3 || mode == 5 || mode == 9 || mode == 13;
        const bool joint = mode == 2 || mode == 4 || mode == 6 || mode == 10 ||
                           mode == 11 || mode == 12 || mode == 13;
        IterativeLqrProblem problem;
        problem.horizon = 1;
        problem.initial_state = Vector::Ones(1);
        problem.parameters = Vector::Constant(1, ordinary ? 0.25 : 0.0);
        problem.system = {1, 1, 1, 0, 1.0, {}, {}};
        int values = 0, held = 0, jacobians = 0, joints = 0, stages = 0, terminals = 0;
        const auto value_at = [&](const Vector& x, const Vector& u, const Vector& p) {
            return Vector::Constant(1, mode == 7 && u(0) < 0.0 ? std::numeric_limits<double>::quiet_NaN()
                                                               : x(0) + u(0) + std::sqrt(p(0)));
        };
        const auto jacobian_at = [&](const Vector& p) {
            Matrix state = Matrix::Constant(1, 1, mode == 3 ? std::numeric_limits<double>::quiet_NaN() : 1.0);
            Matrix input = Matrix::Constant(1, 1, mode == 4 ? std::numeric_limits<double>::infinity() : 1.0);
            Matrix parameter = mode == 5 ? Matrix(1, 0) : mode == 6 ? Matrix::Zero(2, 1)
                                            : Matrix::Constant(1, 1, mode == 1 ? std::numeric_limits<double>::quiet_NaN() : 0.5 / std::sqrt(p(0)));
            return ModelJacobian{std::move(state), std::move(input), std::move(parameter)};
        };
        problem.system.transition.value = [&](double, const Vector& x, const Vector& u, const Vector& p) {
            ++values;
            if (p != problem.parameters)
                ++held;
            return value_at(x, u, p);
        };
        if (analytic)
            problem.system.transition.jacobian = [&](double, const Vector&, const Vector&, const Vector& p) {
                ++jacobians;
                return jacobian_at(p);
            };
        if (joint)
            problem.system.transition.joint = [&](double, const Vector& x, const Vector& u, const Vector& p) {
                ++joints;
                Vector value = value_at(x, u, p);
                if (mode == 11)
                    value = Vector::Zero(2);
                if (mode == 12 || mode == 13)
                    value.setConstant(std::numeric_limits<double>::quiet_NaN());
                return ModelEvaluation{std::move(value), jacobian_at(p)};
            };
        problem.stage_cost = [&](double, const Vector&, const Vector& u) {
            ++stages;
            return IterativeLqrStageEvaluation{0.5 * u.squaredNorm(), Vector::Zero(1), u,
                Matrix::Zero(1, 1), Matrix::Identity(1, 1), Matrix::Zero(1, 1)};
        };
        problem.terminal_cost = [&](double, const Vector& x) {
            ++terminals;
            return IterativeLqrTerminalEvaluation{0.5 * x.squaredNorm(), x, Matrix::Identity(1, 1)};
        };
        bool full_ok = true;
        try {
            (void)evaluate_model_jacobian(problem.system.transition,
                {0.0, problem.initial_state, Vector::Zero(1), problem.parameters});
        } catch (const std::invalid_argument&) {
            full_ok = false;
        }
        require(full_ok == ordinary, "Public full model derivative remains strict in all declared blocks");
        values = held = jacobians = joints = stages = terminals = 0;
        IterativeLqrOptions options;
        options.initial_regularization = 0.0;
        options.gradient_tolerance = 1e-8;
        options.maximum_iterations = 3;
        const auto result = solve_iterative_lqr(problem, {}, options);
        const double expected = ordinary ? 0.75 : 0.5;
        if (valid) {
            require(result.complete() && result.iterations == 1 &&
                        std::abs(result.controls(0, 0) + expected) < 1e-9 &&
                        std::abs(result.states(0, 1) - expected) < 1e-9 &&
                        std::abs(result.objective - expected * expected) < 1e-9 &&
                        result.gradient_norm < options.gradient_tolerance,
                    "Fixed-parameter iLQR reaches the analytical optimum without an unused parameter partial");
            require(values == (analytic || joint ? 2 : 10) && held == 0 &&
                        jacobians == (analytic ? 2 : 0) && joints == (joint && !analytic ? 2 : 0) &&
                        stages == 2 && terminals == 2,
                    "No held probes; supplied analytic precedence and requested model callback counts preserved");
        } else {
            // Requested nonfinite derivatives or value/probe errors and any
            // malformed supplied block shape are still invalid, including
            // the unused parameter block's declared shape.
            require(!result.complete() && result.status == NumericalStatus::numerical_failure &&
                        result.iterations == 0 && result.controls(0, 0) == 0.0 && result.states(0, 1) == 1.0 &&
                        values == (analytic || joint ? 1 : 5) && held == 0 &&
                        jacobians == (analytic ? 1 : 0) && joints == (joint && !analytic ? 1 : 0) &&
                        stages == 1 && terminals == 1,
                    "Malformed shapes, requested derivatives and joint values still reject the derivative");
        }
    }
}

void test_fixed_parameter_probe_work() {
    constexpr Eigen::Index horizon = 8;
    constexpr double a = 0.9, b = 0.25;
    for (Eigen::Index q : {0, 1, 16, 128}) {
        IterativeLqrProblem problem;
        problem.horizon = horizon;
        problem.initial_state = Vector::Constant(1, 0.75);
        problem.parameters = Vector::LinSpaced(q, 0.1, 0.2);
        problem.system = {1, 1, q, 0, 0.25, {}, {}};
        int values = 0, held = 0, stages = 0, terminals = 0;
        problem.system.transition.value = [&](double, const Vector& x, const Vector& u, const Vector& p) {
            ++values;
            if (p != problem.parameters)
                ++held;
            return Vector::Constant(1, a * x(0) + b * u(0) + 0.001 * p.sum());
        };
        problem.stage_cost = [&](double, const Vector& x, const Vector& u) {
            ++stages;
            return IterativeLqrStageEvaluation{0.5 * (x.squaredNorm() + u.squaredNorm()), x, u,
                Matrix::Identity(1, 1), Matrix::Identity(1, 1), Matrix::Zero(1, 1)};
        };
        problem.terminal_cost = [&](double, const Vector& x) {
            ++terminals;
            return IterativeLqrTerminalEvaluation{0.5 * x.squaredNorm(), x, Matrix::Identity(1, 1)};
        };
        // Independent condensed finite-horizon quadratic: x_k=offset+s^T U.
        Matrix hessian = Matrix::Identity(horizon, horizon);
        Vector linear = Vector::Zero(horizon), sensitivity = Vector::Zero(horizon);
        double offset = 0.75;
        for (Eigen::Index k = 0; k < horizon; ++k) {
            hessian.noalias() += sensitivity * sensitivity.transpose();
            linear.noalias() += sensitivity * offset;
            sensitivity *= a;
            sensitivity(k) += b;
            offset = a * offset + 0.001 * problem.parameters.sum();
        }
        hessian.noalias() += sensitivity * sensitivity.transpose();
        linear.noalias() += sensitivity * offset;
        const Vector expected = hessian.llt().solve(-linear);
        IterativeLqrOptions options;
        options.initial_regularization = 0.0;
        options.gradient_tolerance = 1e-8;
        options.maximum_iterations = 3;
        const auto result = solve_iterative_lqr(problem, {}, options);
        require(result.complete() && result.iterations == 1 &&
                    (result.controls.reshaped() - expected).stableNorm() < 1e-8 &&
                    result.gradient_norm < options.gradient_tolerance,
                "Fixed-parameter iLQR matches independent condensed quadratic");
        require(values == 10 * horizon && held == 0 && stages == 2 * horizon && terminals == 2,
                "Transition work independent of number of fixed parameters; 2*q probes per linearization omitted");
    }
}

void test_cached_nominal_asymmetric_transition_derivative() {
    // At u=center this nonnegative quadratic transition is stationary.
    // The full objective has its global minimum exactly there, for every
    // initial-state and parameter coordinate in this synthetic experiment.
    constexpr double curvature = 0x1p35;
    for (double center : {0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 1.5, -1.5}) {
        const double step = DifferentiationOptions{}.relative_step * std::max(1.0, std::abs(center));
        const double a = center - (center - step), b = (center + step) - center;
        if (std::abs(center) == 1.5)
            require(a == b, "Symmetric-probe control fixture");
        else
            require(a != b && std::abs(curvature * (b - a)) > 1e-8,
                    "Unequal rounded probes shift the quadratic secant beyond gradient tolerance");
        for (double offset : {0.0, 0.125, -0.25}) {
            for (int mode = 0; mode < 3; ++mode) {
                IterativeLqrProblem problem;
                problem.horizon = 1;
                problem.initial_time = 0.5;
                problem.initial_state = Vector::Constant(1, 0.25);
                problem.parameters = Vector::Constant(1, -0.75);
                problem.system = {1, 1, 1, 0, 1.0, {}, {}};
                std::vector<std::array<double, 4>> value_trace, jacobian_trace, joint_trace;
                int stage_calls = 0, terminal_calls = 0;
                const auto value_at = [=](const Vector& u) {
                    const double z = u(0) - center;
                    return Vector::Constant(1, offset + curvature * z * z);
                };
                const auto exact_jacobian = [=](const Vector& u) {
                    return ModelJacobian{Matrix::Zero(1, 1),
                        Matrix::Constant(1, 1, 2.0 * curvature * (u(0) - center)), Matrix::Zero(1, 1)};
                };
                problem.system.transition.value = [&](double t, const Vector& x, const Vector& u, const Vector& p) {
                    value_trace.push_back({t, x(0), u(0), p(0)});
                    return value_at(u);
                };
                if (mode == 1)
                    problem.system.transition.jacobian = [&](double t, const Vector& x, const Vector& u, const Vector& p) {
                        jacobian_trace.push_back({t, x(0), u(0), p(0)});
                        return exact_jacobian(u);
                    };
                if (mode == 2)
                    problem.system.transition.joint = [&](double t, const Vector& x, const Vector& u, const Vector& p) {
                        joint_trace.push_back({t, x(0), u(0), p(0)});
                        return ModelEvaluation{value_at(u), exact_jacobian(u)};
                    };
                problem.stage_cost = [&](double, const Vector&, const Vector& u) {
                    ++stage_calls;
                    const double z = u(0) - center;
                    return IterativeLqrStageEvaluation{0.5 * z * z, Vector::Zero(1), Vector::Constant(1, z),
                        Matrix::Zero(1, 1), Matrix::Identity(1, 1), Matrix::Zero(1, 1)};
                };
                problem.terminal_cost = [&](double, const Vector& x) {
                    ++terminal_calls;
                    const double z = x(0) - offset + 1.0;
                    return IterativeLqrTerminalEvaluation{0.5 * z * z, Vector::Constant(1, z), Matrix::Identity(1, 1)};
                };
                const TimedOperatingPoint nominal{0.5, problem.initial_state,
                    Vector::Constant(1, center), problem.parameters};
                const auto reference = evaluate_model_jacobian(problem.system.transition, nominal);
                const auto reference_values = value_trace, reference_jacobian = jacobian_trace,
                           reference_joint = joint_trace;
                value_trace.clear();
                jacobian_trace.clear();
                joint_trace.clear();

                IterativeLqrOptions options;
                options.gradient_tolerance = 1e-8;
                options.maximum_iterations = 1;
                options.maximum_backtracking_steps = 3;
                options.initial_regularization = 0.0;
                const auto result = solve_iterative_lqr(problem, Matrix::Constant(1, 1, center), options);
                require(std::abs(reference.jacobian.input(0, 0)) <= options.gradient_tolerance,
                        "Public full derivative agrees with the exact stationary point");
                require(result.complete() && result.iterations == 0 && result.controls(0, 0) == center &&
                            result.states(0, 1) == offset && result.objective == 0.5 &&
                            result.objective_history.size() == 1 &&
                            result.control_gradient(0, 0) == reference.jacobian.input(0, 0),
                        "iLQR numerical derivative reuses cached nominal value at the stationary trajectory");
                require(stage_calls == 1 && terminal_calls == 1,
                        "Do not spend trial rollouts at the stationary trajectory");
                if (mode == 0) {
                    require(value_trace.size() == 5 && reference_values.size() == 7 &&
                                std::equal(value_trace.begin(), value_trace.end(), reference_values.begin()) &&
                                jacobian_trace.empty() && joint_trace.empty(),
                            "Exactly one rollout transition and four original requested probes; no nominal or held-parameter reevaluation");
                } else {
                    require(value_trace.size() == 1 &&
                                value_trace.front() == std::array<double, 4>{0.5, 0.25, center, -0.75} &&
                                jacobian_trace == reference_jacobian && joint_trace == reference_joint,
                            "Preserve exact analytic and joint callback paths");
                }
            }
        }
    }
}

void test_feedback_slope_range_and_armijo_budget() {
    const auto make = [](Eigen::Index horizon, double g, double h, double cubic = 0.,
                         double offset = 0.) {
        IterativeLqrProblem problem;
        problem.horizon = horizon;
        problem.initial_state = Vector::Zero(1);
        problem.system.state_dimension = 1;
        problem.system.input_dimension = 1;
        problem.system.sample_time = 1.;
        problem.system.transition.value = [](double,const Vector&,const Vector&,const Vector&) {
            return Vector::Zero(1);
        };
        problem.system.transition.jacobian = [](double,const Vector&,const Vector&,const Vector&) {
            return ModelJacobian{Matrix::Zero(1,1),Matrix::Zero(1,1),Matrix(1,0)};
        };
        problem.stage_cost = [=](double,const Vector&,const Vector& u) {
            const double x = u(0), scaled_cubic = (cubic*x)*x;
            return IterativeLqrStageEvaluation{
                offset+(g+.5*h*x)*x+scaled_cubic*x, Vector::Zero(1),
                Vector::Constant(1,g+h*x+3.*scaled_cubic),Matrix::Zero(1,1),
                Matrix::Constant(1,1,h+6.*(cubic*x)),Matrix::Zero(1,1)};
        };
        problem.terminal_cost = [](double,const Vector&) {
            return IterativeLqrTerminalEvaluation{0.,Vector::Zero(1),Matrix::Zero(1,1)};
        };
        return problem;
    };
    IterativeLqrOptions options;
    options.initial_regularization = 0.;
    options.maximum_regularization = 1.;
    options.maximum_iterations = 1;
    options.gradient_tolerance = 1e-12;
    {
        const auto result = solve_iterative_lqr(make(1,0x1p700,0x1p376),{},options);
        require(result.complete() && result.iterations == 1 && result.gradient_norm == 0. &&
                    result.controls(0,0) == -0x1p324 && result.objective == -0x1p1023 &&
                    result.objective_history.size() == 2,
                "An overflowing scalar slope does not prevent a finite exact quadratic optimum");
        const auto sum = solve_iterative_lqr(make(4,0x1p699,0x1p376),{},options);
        require(sum.complete() && sum.iterations == 1 && sum.gradient_norm == 0. &&
                    (sum.controls.array() == -0x1p323).all() && sum.objective == -0x1p1023 &&
                    sum.objective_history.size() == 2,
                "A sum of individually finite stage slopes may overflow even for a finite optimum");
        auto large = options;
        large.armijo_constant = .4;
        const auto endpoints = solve_iterative_lqr(make(3,0x1p700,0x1p376,0.,0x1p1022),{},large);
        require(endpoints.complete() && (endpoints.controls.array() == -0x1p324).all() &&
                    endpoints.objective == -3.*0x1p1022 && endpoints.objective_history.size() == 2 &&
                    endpoints.objective_history[0] == 3.*0x1p1022,
                "Exact Armijo demand and decrease above DBL_MAX remain comparable");
    }
    {
        auto problem = make(1,0x1p700,0x1p376);
        problem.system.input_dimension = 2;
        problem.system.transition.jacobian = [](double,const Vector&,const Vector&,const Vector&) {
            return ModelJacobian{Matrix::Zero(1,1),Matrix::Zero(1,2),Matrix(1,0)};
        };
        Matrix h(2,2); h << 1.,-2.,-2.,4.25;
        Vector q(2); q << 0x1p511,-1.25*0x1p512;
        problem.stage_cost = [=](double,const Vector&,const Vector& u) {
            const double a = std::scalbn(u(0),-512), b = std::scalbn(u(1),-512);
            const double c = a-2.*b;
            const double value = std::scalbn(.5*c*c+.125*b*b+.5*a-1.25*b,1024);
            return IterativeLqrStageEvaluation{value,Vector::Zero(1),h*u+q,
                                               Matrix::Zero(1,1),h,Matrix::Zero(2,1)};
        };
        const auto result = solve_iterative_lqr(problem,{},options);
        // H=[1,-2;-2,4.25] has exact Cholesky diagonal (1,.5).
        // g^T d = (.75 - 1.25)*2^1024 = -2^1023 although one product overflows.
        require(result.complete() && result.gradient_norm == 0. &&
                    result.controls(0,0) == 1.5*0x1p512 && result.controls(1,0) == 0x1p512 &&
                    result.objective == -0x1p1022 && result.objective_history.size() == 2,
                "Opposite signed coupled products recover a finite descent slope");
    }
    {
        auto problem = make(1,0x1p700,0x1p376);
        problem.system.state_dimension = 48;
        problem.initial_state = Vector::Zero(48);
        problem.system.transition.value = [](double,const Vector&,const Vector&,const Vector&) {
            return Vector::Zero(48);
        };
        problem.system.transition.jacobian = [](double,const Vector&,const Vector&,const Vector&) {
            return ModelJacobian{Matrix::Zero(48,48),Matrix::Zero(48,1),Matrix(48,0)};
        };
        problem.stage_cost = [](double,const Vector&,const Vector& u) {
            const double x = u(0);
            return IterativeLqrStageEvaluation{(0x1p700+0x1p375*x)*x,Vector::Zero(48),
                                               Vector::Constant(1,0x1p700+0x1p376*x),
                                               Matrix::Zero(48,48),Matrix::Constant(1,1,0x1p376),
                                               Matrix::Zero(1,48)};
        };
        problem.terminal_cost = [](double,const Vector&) {
            return IterativeLqrTerminalEvaluation{0.,Vector::Zero(48),Matrix::Zero(48,48)};
        };
        const auto result = solve_iterative_lqr(problem,{},options);
        require(result.complete() && result.gradient_norm == 0. &&
                    result.controls(0,0) == -0x1p324 && result.objective == -0x1p1023 &&
                    result.objective_history.size() == 2,
                "The sparse-state backward sweep recovers its slope with the same policy");
    }
    {
        auto problem = make(1,0x1p700,0x1p376);
        auto backtrack = options;
        backtrack.armijo_constant = .8;
        backtrack.maximum_backtracking_steps = 3;
        std::vector<double> attempted;
        int transition_calls = 0, jacobian_calls = 0, terminal_calls = 0;
        const auto stage = problem.stage_cost;
        const auto transition = problem.system.transition.value;
        const auto jacobian = problem.system.transition.jacobian;
        const auto terminal = problem.terminal_cost;
        problem.stage_cost = [&](double t,const Vector& x,const Vector& u) {
            attempted.push_back(u(0)); return stage(t,x,u);
        };
        problem.system.transition.value = [&](double t,const Vector& x,const Vector& u,const Vector& p) {
            ++transition_calls; return transition(t,x,u,p);
        };
        problem.system.transition.jacobian = [&](double t,const Vector& x,const Vector& u,const Vector& p) {
            ++jacobian_calls; return jacobian(t,x,u,p);
        };
        problem.terminal_cost = [&](double t,const Vector& x) {
            ++terminal_calls; return terminal(t,x);
        };
        const auto result = solve_iterative_lqr(problem,{},backtrack);
        // Delta J = (alpha - alpha^2/2)*2^1024, demand = .8*alpha*2^1024:
        // alpha=1 and 1/2 fail; 1/4 is the first acceptable step.
        require(result.status == NumericalStatus::max_iterations && !result.first_input() &&
                    result.iterations == 1 && result.controls(0,0) == -0x1p322 &&
                    result.objective == -7.*0x1p1019 && result.objective_history.size() == 2 &&
                    attempted == std::vector<double>{0.,-0x1p324,-0x1p323,-0x1p322} &&
                    transition_calls == 4 && terminal_calls == 4 && jacobian_calls == 2,
                "Scaled slope preserves actual Armijo rejection, quarter-step and callback budget");
        backtrack.maximum_backtracking_steps = 2;
        attempted.clear();
        transition_calls = jacobian_calls = terminal_calls = 0;
        const auto limited = solve_iterative_lqr(problem,{},backtrack);
        require(limited.status == NumericalStatus::max_iterations && !limited.first_input() &&
                    limited.controls(0,0) == 0. && limited.objective == 0. &&
                    limited.objective_history.size() == 1 &&
                    attempted == std::vector<double>{0.,-0x1p324,-0x1p323} &&
                    transition_calls == 3 && terminal_calls == 3 && jacobian_calls == 1,
                "Exhaustion retains the last accepted nominal trajectory without extra callbacks");
    }
    {
        auto tiny = options;
        tiny.gradient_tolerance = 0x1p-700;
        tiny.maximum_backtracking_steps = 4;
        const auto result = solve_iterative_lqr(make(1,0x1p-600,1.,0x1p1000),{},tiny);
        require(result.status == NumericalStatus::max_iterations && !result.first_input() &&
                    result.controls(0,0) == -0x1p-600 && result.objective == -0x1p-800 &&
                    result.objective_history.size() == 2,
                "A derivative product below binary64 range still permits verified nonlinear descent");
        const auto flat = solve_iterative_lqr(make(1,0x1p-600,1.),{},tiny);
        require(flat.status == NumericalStatus::max_iterations && !flat.first_input() &&
                    flat.controls(0,0) == 0. && flat.objective == 0. && flat.objective_history.size() == 1,
                "A tiny nonzero Armijo demand still rejects a non-decreasing rounded objective");
    }
    {
        auto range = options;
        range.maximum_backtracking_steps = 3;
        // The unshifted three-stage full and half step totals exceed the
        // physical objective range. The quarter-step total is representable.
        const auto result = solve_iterative_lqr(make(3,0x1p700,0x1p376),{},range);
        require(result.status == NumericalStatus::max_iterations && !result.first_input() &&
                    (result.controls.array() == -0x1p322).all() && result.objective == -21.*0x1p1019 &&
                    result.objective_history.size() == 2,
                "An unrepresentable new objective is rejected despite a sufficient stage-wise decrease");
    }
}

void test_objective_offsets_preserve_descent() {
    // x[k+1]=u[k]. The last stage cost is
    // 0.5*(x-1)^2+0.5*(u-2)^2, so the two relevant commands are exactly
    // (1,2), independently of constant costs at other stages.
    const auto make_problem = [](double offset, double terminal_offset, Eigen::Index horizon) {
        IterativeLqrProblem problem;
        problem.horizon = horizon;
        problem.initial_state = Vector::Zero(1);
        problem.system.state_dimension = 1;
        problem.system.input_dimension = 1;
        problem.system.sample_time = 1.;
        problem.system.transition.value = [](double, const Vector&, const Vector& u, const Vector&) {
            return u;
        };
        problem.system.transition.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
            return ModelJacobian{Matrix::Zero(1, 1), Matrix::Ones(1, 1), Matrix(1, 0)};
        };
        problem.stage_cost = [=](double time, const Vector& x, const Vector& u) {
            if (time < static_cast<double>(horizon - 1)) {
                return IterativeLqrStageEvaluation{
                    offset, Vector::Zero(1), Vector::Zero(1), Matrix::Zero(1, 1),
                    Matrix::Zero(1, 1), Matrix::Zero(1, 1)};
            }
            const double dx = x(0) - 1., du = u(0) - 2.;
            return IterativeLqrStageEvaluation{
                .5 * (dx * dx + du * du), Vector::Constant(1, dx), Vector::Constant(1, du),
                Matrix::Ones(1, 1), Matrix::Ones(1, 1), Matrix::Zero(1, 1)};
        };
        problem.terminal_cost = [=](double, const Vector&) {
            return IterativeLqrTerminalEvaluation{terminal_offset, Vector::Zero(1), Matrix::Zero(1, 1)};
        };
        return problem;
    };

    IterativeLqrOptions options;
    options.initial_regularization = 0.;
    options.maximum_iterations = 1;
    options.gradient_tolerance = 1e-12;
    for (double offset : {0., 0x1p60, -0x1p60}) {
        for (double terminal : {0., -offset}) {
            const auto result = solve_iterative_lqr(make_problem(offset, terminal, 2), {}, options);
            require(result.complete() && result.iterations == 1 && result.gradient_norm == 0. &&
                        result.controls(0, 0) == 1. && result.controls(0, 1) == 2.,
                    "Constant objective offsets cannot prevent the exact quadratic descent");
            const double expected = offset + terminal;
            require(result.objective == expected && result.objective_history.size() == 2 &&
                        result.objective_history[0] == expected + 2.5 &&
                        result.objective_history[1] == expected,
                    "Report the actual rounded stage and terminal objective sum");
        }
    }

    // Two separately finite +offset terms overflow an ordinary partial sum,
    // yet the terminal constant restores a representable aggregate.
    const double peak = std::numeric_limits<double>::max();
    const double offset = .75 * peak;
    options.initial_regularization = 1e-8; // The earliest command is free.
    options.gradient_tolerance = 1e-7;
    const auto recovered = solve_iterative_lqr(make_problem(offset, -peak, 3), {}, options);
    const double expected = offset - (peak - offset);
    require(recovered.complete() && recovered.iterations == 1 &&
                std::abs(recovered.controls(0, 1) - 1.) < 1e-7 &&
                std::abs(recovered.controls(0, 2) - 2.) < 1e-7 &&
                recovered.objective == expected && recovered.objective_history.size() == 2,
            "An overflowing partial sum must not lose a finite objective and descent");
}

void test_coupled_time_varying_lqr() {
    const Matrix Q = (Matrix(2, 2) << 2.0, 0.2, 0.2, 1.0).finished();
    const Matrix R = (Matrix(2, 2) << 1.0, -0.1, -0.1, 0.5).finished();
    const Matrix S = (Matrix(2, 2) << 0.03, 0.10, -0.10, 0.02).finished();
    const Matrix Qf = (Matrix(2, 2) << 5.0, 0.7, 0.7, 3.0).finished();
    const Vector drift_direction = (Vector(2) << 0.03, -0.06).finished();

    IterativeLqrProblem problem;
    problem.system.state_dimension = 2;
    problem.system.input_dimension = 2;
    problem.system.parameter_dimension = 1;
    problem.system.sample_time = 0.25;
    problem.system.transition.value = [=](double time, const Vector& x, const Vector& u,
                                          const Vector& parameters) -> Vector {
        return state_transition(time) * x + input_transition(time) * u +
               drift_direction * parameters(0);
    };
    problem.system.transition.jacobian = [=](double time, const Vector&, const Vector&,
                                             const Vector&) -> ModelJacobian {
        return {state_transition(time), input_transition(time), drift_direction};
    };
    problem.horizon = 32;
    problem.initial_time = 2.0;
    problem.initial_state = (Vector(2) << 1.0, -1.3).finished();
    problem.parameters = Vector::Constant(1, 0.5);
    problem.stage_cost = [=](double time, const Vector& x, const Vector& u) {
        const Vector residual = x - Vector::Constant(2, 0.1 * time);
        const double value =
            0.5 * (residual.dot(Q * residual) + u.dot(R * u)) + u.dot(S * residual);
        return IterativeLqrStageEvaluation{
            value, Q * residual + S.transpose() * u, R * u + S * residual, Q, R, S};
    };
    problem.terminal_cost = [=](double time, const Vector& x) {
        const Vector residual = x - Vector::Constant(2, 0.1 * time);
        return IterativeLqrTerminalEvaluation{0.5 * residual.dot(Qf * residual), Qf * residual, Qf};
    };

    // Independent condensed batch problem. Substitute the complete affine
    // state response into each objective, then solve its linear normal system.
    const Eigen::Index width = 2 * problem.horizon;
    Matrix H = Matrix::Zero(width, width);
    Vector linear = Vector::Zero(width);
    Matrix state_gain = Matrix::Zero(2, width);
    Vector state_offset = problem.initial_state;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        const double time = problem.initial_time + k * problem.system.sample_time;
        const Vector shifted_state = state_offset - Vector::Constant(2, 0.1 * time);
        Matrix selector = Matrix::Zero(2, width);
        selector.middleCols(2 * k, 2).setIdentity();
        const Matrix mixed = selector.transpose() * S * state_gain;
        H += state_gain.transpose() * Q * state_gain + selector.transpose() * R * selector + mixed +
             mixed.transpose();
        linear += (state_gain.transpose() * Q + selector.transpose() * S) * shifted_state;
        state_offset =
            (state_transition(time) * state_offset + drift_direction * problem.parameters(0))
                .eval();
        state_gain =
            (state_transition(time) * state_gain + input_transition(time) * selector).eval();
    }
    const double terminal_time =
        problem.initial_time + problem.horizon * problem.system.sample_time;
    H += state_gain.transpose() * Qf * state_gain;
    linear +=
        state_gain.transpose() * Qf * (state_offset - Vector::Constant(2, 0.1 * terminal_time));
    const Vector reference = H.llt().solve(-linear);

    IterativeLqrOptions options;
    options.initial_regularization = 0.0;
    options.gradient_tolerance = 1e-12;
    const Matrix initial = Matrix::Constant(2, problem.horizon, 0.7);
    const auto result = solve_iterative_lqr(problem, initial, options);
    require(result.complete() && result.iterations == 1 && result.first_input(),
            "An unregularized LQR sweep must solve the exact quadratic in one step");
    const Eigen::Map<const Vector> controls(result.controls.data(), width);
    require((controls - reference).norm() < 1e-12, "iLQR controls agree with condensed LQR");
    require(result.gradient_norm < 1e-12 && (H * controls + linear).norm() < 1e-12,
            "iLQR and condensed stationarity");
    require(result.objective_history.size() == 2 &&
                result.objective_history[1] < result.objective_history[0],
            "Only the accepted rollout extends the objective history");
}

IterativeLqrProblem scalar_problem() {
    IterativeLqrProblem problem;
    problem.system.state_dimension = 1;
    problem.system.input_dimension = 1;
    problem.system.sample_time = 0.15;
    problem.system.transition.value = [](double, const Vector& x, const Vector& u, const Vector&) {
        return Vector::Constant(1, x(0) + 0.15 * (u(0) - 0.8 * std::sin(x(0))));
    };
    problem.horizon = 16;
    problem.initial_time = 1.0;
    problem.initial_state = Vector::Constant(1, -0.6);
    problem.stage_cost = [](double time, const Vector& x, const Vector& u) {
        const double residual = x(0) - 0.6 * time;
        return IterativeLqrStageEvaluation{0.15 * residual * residual + 0.05 * u.squaredNorm(),
                                           Vector::Constant(1, 0.3 * residual),
                                           0.1 * u,
                                           Matrix::Constant(1, 1, 0.3),
                                           Matrix::Constant(1, 1, 0.1),
                                           Matrix::Zero(1, 1)};
    };
    problem.terminal_cost = [](double, const Vector& x) {
        const double residual = x(0) - 2.0;
        return IterativeLqrTerminalEvaluation{2.0 * residual * residual,
                                              Vector::Constant(1, 4.0 * residual),
                                              Matrix::Constant(1, 1, 4.0)};
    };
    return problem;
}

double simulated_cost(const IterativeLqrProblem& problem, const Matrix& controls) {
    Vector state = problem.initial_state;
    double cost = 0.0;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        const double time = problem.initial_time + k * problem.system.sample_time;
        cost += problem.stage_cost(time, state, controls.col(k)).value;
        state = problem.system.transition.value(time, state, controls.col(k), problem.parameters);
    }
    const double terminal_time =
        problem.initial_time + problem.horizon * problem.system.sample_time;
    return cost + problem.terminal_cost(terminal_time, state).value;
}

void test_coupled_high_horizon_nonlinear_rollout() {
    constexpr Eigen::Index horizon = 40;
    const Matrix state_weight = (Vector(4) << 2.0, 1.5, 1.1, 0.8).finished().asDiagonal();
    const Matrix terminal_weight = 3.0 * state_weight;
    const Matrix input_weight = (Vector(2) << 0.4, 0.6).finished().asDiagonal();
    IterativeLqrProblem problem;
    problem.system.state_dimension = 4;
    problem.system.input_dimension = 2;
    problem.system.sample_time = 0.08;
    problem.system.transition.value = [](double, const Vector& state, const Vector& input,
                                         const Vector&) {
        Vector next(4);
        next(0) = 0.82 * state(0) + 0.05 * std::sin(state(1)) + 0.12 * input(0);
        next(1) = 0.78 * state(1) + 0.04 * state(0) * state(0) + 0.08 * input(1);
        next(2) = 0.74 * state(2) + 0.03 * std::sin(state(3)) - 0.05 * state(0) * state(1);
        next(3) = 0.70 * state(3) + 0.02 * state(2) * state(2) + 0.06 * input(1);
        return next;
    };
    problem.system.transition.jacobian = [](double, const Vector& state, const Vector&,
                                            const Vector&) {
        Matrix state_jacobian(4, 4), input_jacobian = Matrix::Zero(4, 2);
        state_jacobian << 0.82, 0.05 * std::cos(state(1)), 0.0, 0.0,
            0.08 * state(0), 0.78, 0.0, 0.0,
            -0.05 * state(1), -0.05 * state(0), 0.74, 0.03 * std::cos(state(3)),
            0.0, 0.0, 0.04 * state(2), 0.70;
        input_jacobian(0, 0) = 0.12;
        input_jacobian(1, 1) = 0.08;
        input_jacobian(3, 1) = 0.06;
        return ModelJacobian{std::move(state_jacobian), std::move(input_jacobian), Matrix(4, 0)};
    };
    problem.horizon = horizon;
    problem.initial_time = 0.3;
    problem.initial_state = (Vector(4) << 0.12, -0.08, 0.06, -0.03).finished();
    problem.parameters = Vector(0);

    Matrix reference_controls(2, horizon), reference_states(4, horizon + 1);
    reference_states.col(0) = problem.initial_state;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        reference_controls(0, k) = 0.02 * std::sin(0.09 * static_cast<double>(k + 1));
        reference_controls(1, k) = 0.15 + 0.01 * std::cos(0.07 * static_cast<double>(k));
        reference_states.col(k + 1) = problem.system.transition.value(
            problem.initial_time + k * problem.system.sample_time, reference_states.col(k),
            reference_controls.col(k), problem.parameters);
    }
    const double initial_time = problem.initial_time;
    const double sample_time = problem.system.sample_time;
    problem.stage_cost = [state_weight, input_weight, reference_states, reference_controls,
                          initial_time, sample_time](double time, const Vector& state,
                                                    const Vector& input) {
        const Eigen::Index k = static_cast<Eigen::Index>(
            std::llround((time - initial_time) / sample_time));
        const Vector state_error = state - reference_states.col(k);
        const Vector input_error = input - reference_controls.col(k);
        return IterativeLqrStageEvaluation{0.5 * state_error.dot(state_weight * state_error) +
                                               0.5 * input_error.dot(input_weight * input_error),
                                           state_weight * state_error,
                                           input_weight * input_error,
                                           state_weight,
                                           input_weight,
                                           Matrix::Zero(2, 4)};
    };
    const Vector terminal_state = reference_states.col(horizon);
    problem.terminal_cost = [terminal_weight, terminal_state](double, const Vector& state) {
        const Vector error = state - terminal_state;
        return IterativeLqrTerminalEvaluation{0.5 * error.dot(terminal_weight * error),
                                              terminal_weight * error, terminal_weight};
    };

    Matrix initial_controls = reference_controls;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        initial_controls(0, k) += 0.75 * std::cos(0.17 * static_cast<double>(k + 1));
        initial_controls(1, k) -= 0.32 + 0.08 * std::sin(0.13 * static_cast<double>(k));
    }
    IterativeLqrOptions options;
    options.maximum_iterations = 80;
    options.maximum_backtracking_steps = 16;
    options.gradient_tolerance = 1e-6;
    options.initial_regularization = 1e-5;
    const auto result = solve_iterative_lqr(problem, initial_controls, options);
    require(result.complete() && result.objective_history.size() > 1 &&
                result.gradient_norm <= 1.1e-6,
            "Coupled high-horizon iLQR converges to the planted trajectory");
    require((result.states - reference_states).stableNorm() < 2e-4 &&
                (result.controls - reference_controls).stableNorm() < 2e-4 &&
                result.objective < 1e-7 &&
                std::abs(simulated_cost(problem, result.controls) - result.objective) < 1e-12,
            "Coupled iLQR solution matches independent state, control and objective references");
    for (std::size_t index = 1; index < result.objective_history.size(); ++index) {
        require(result.objective_history[index] < result.objective_history[index - 1],
                "Coupled iLQR accepts only strictly decreasing objective updates");
    }
    for (Eigen::Index k = 0; k < horizon; ++k) {
        const Vector next = problem.system.transition.value(
            problem.initial_time + k * problem.system.sample_time, result.states.col(k),
            result.controls.col(k), problem.parameters);
        require((result.states.col(k + 1) - next).stableNorm() < 1e-12,
                "Coupled high-horizon states satisfy the nonlinear transition");
    }

    Matrix direction(2, horizon);
    for (Eigen::Index index = 0; index < direction.size(); ++index) {
        direction.data()[index] = std::sin(0.17 * static_cast<double>(index + 1));
    }
    direction /= direction.stableNorm();
    constexpr double perturbation = 2e-5;
    const double finite_difference =
        (simulated_cost(problem, result.controls + perturbation * direction) -
         simulated_cost(problem, result.controls - perturbation * direction)) /
        (2.0 * perturbation);
    const double analytic_directional =
        (result.control_gradient.array() * direction.array()).sum();
    require(std::abs(finite_difference - analytic_directional) < 2e-5,
            "Coupled high-horizon control gradient matches centered finite differences");
}

void test_nonlinear_rollout_and_gradient() {
    const auto problem = scalar_problem();
    IterativeLqrOptions options;
    options.gradient_tolerance = 2e-7;
    const auto result = solve_iterative_lqr(problem, {}, options);
    require(result.complete() && result.objective_history.size() > 2,
            "Nonlinear problem must converge after multiple accepted steps");
    for (std::size_t i = 1; i < result.objective_history.size(); ++i) {
        require(result.objective_history[i] < result.objective_history[i - 1],
                "Accepted nonlinear costs must strictly decrease");
    }
    require(result.objective < 0.25 * result.objective_history.front() &&
                std::abs(simulated_cost(problem, result.controls) - result.objective) < 1e-12,
            "Returned controls reproduce the improved nonlinear objective");
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        const double time = problem.initial_time + k * problem.system.sample_time;
        const Vector predicted = problem.system.transition.value(
            time, result.states.col(k), result.controls.col(k), problem.parameters);
        require((predicted - result.states.col(k + 1)).norm() < 1e-12,
                "Accepted states must satisfy the nonlinear transition");
    }

    options.maximum_iterations = 1;
    const auto limited = solve_iterative_lqr(problem, {}, options);
    require(limited.status == NumericalStatus::max_iterations && !limited.first_input() &&
                limited.iterations == 1 && std::isfinite(limited.objective),
            "A limited solve retains diagnostics and withholds the command");
    constexpr double step = 1e-5;
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        Matrix plus = limited.controls;
        Matrix minus = limited.controls;
        plus(0, k) += step;
        minus(0, k) -= step;
        const double reference =
            (simulated_cost(problem, plus) - simulated_cost(problem, minus)) / (2.0 * step);
        require(std::abs(reference - limited.control_gradient(0, k)) < 1e-8,
                "Returned gradient agrees with finite differences at a nonstationary point");
    }
}

void test_regularization_and_invalid_rollout() {
    auto problem = scalar_problem();
    problem.horizon = 1;
    problem.stage_cost = [](double, const Vector&, const Vector& u) {
        const double input = u(0);
        const double square = input * input;
        return IterativeLqrStageEvaluation{
            0.25 * square * square - 0.5 * square,       Vector::Zero(1),
            Vector::Constant(1, input * (square - 1.0)), Matrix::Zero(1, 1),
            Matrix::Constant(1, 1, 3.0 * square - 1.0),  Matrix::Zero(1, 1)};
    };
    problem.terminal_cost = [](double, const Vector&) {
        return IterativeLqrTerminalEvaluation{0.0, Vector::Zero(1), Matrix::Zero(1, 1)};
    };
    IterativeLqrOptions options;
    options.initial_regularization = 0.0;
    const Matrix initial = Matrix::Constant(1, 1, 0.1);
    const auto result = solve_iterative_lqr(problem, initial, options);
    require(result.complete() && std::abs(result.controls(0, 0) - 1.0) < 1e-7,
            "Regularization must recover from negative input curvature");
    require(result.iterations > static_cast<Eigen::Index>(result.objective_history.size()),
            "Rejected curvature or line-search attempts must count against the budget");
    options.maximum_regularization = 0.01;
    const auto stalled = solve_iterative_lqr(problem, initial, options);
    require(stalled.status == NumericalStatus::tolerance_not_met && !stalled.first_input() &&
                stalled.objective_history.size() == 1 && stalled.controls == initial,
            "Inadequate regularization must preserve the nominal solution");

    problem.system.transition.value = [](double, const Vector&, const Vector&, const Vector&) {
        return Vector::Constant(1, std::numeric_limits<double>::quiet_NaN());
    };
    const auto failed = solve_iterative_lqr(problem, initial);
    require(failed.status == NumericalStatus::numerical_failure && !failed.first_input() &&
                failed.objective_history.empty(),
            "A nonfinite initial rollout must withhold the trajectory and command");
}

void test_backtracking_after_nonfinite_trial() {
    auto problem = scalar_problem();
    problem.horizon = 1;
    bool nonfinite_trial = false;
    problem.system.transition.value = [&](double, const Vector&, const Vector& u, const Vector&) {
        const double input = u(0);
        if (std::abs(input) > 1.5) {
            nonfinite_trial = true;
            return Vector::Constant(1, std::numeric_limits<double>::quiet_NaN());
        }
        return Vector::Constant(1, 0.3 * (input + input * input * input));
    };
    problem.stage_cost = [](double, const Vector&, const Vector& u) {
        return IterativeLqrStageEvaluation{
            0.01 * u.squaredNorm(),       Vector::Zero(1),   0.02 * u, Matrix::Zero(1, 1),
            Matrix::Constant(1, 1, 0.02), Matrix::Zero(1, 1)};
    };
    problem.terminal_cost = [](double, const Vector& x) {
        const Vector residual = x - Vector::Ones(1);
        return IterativeLqrTerminalEvaluation{0.5 * residual.squaredNorm(), residual,
                                              Matrix::Ones(1, 1)};
    };
    const auto result = solve_iterative_lqr(problem);
    require(nonfinite_trial && result.complete() && std::abs(result.controls(0, 0)) < 1.5 &&
                result.objective < 0.02,
            "Backtracking must recover after a nonfinite full step");
}

void test_representable_grid() {
    auto problem = scalar_problem();
    problem.horizon = 3;
    problem.system.sample_time = 1.0;
    // t[1] advances and t[3] is finite, but t[2] rounds back to t[1].
    problem.initial_time = std::ldexp(1.0, 53) - 1.0;
    bool rejected = false;
    try {
        solve_iterative_lqr(problem);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Iterative LQR must reject repeated interior times");
}

void test_backtracking_policy_slope() {
    IterativeLqrProblem problem;
    problem.horizon = 2;
    problem.system.state_dimension = 2;
    problem.system.input_dimension = 1;
    problem.system.parameter_dimension = 1;
    problem.system.sample_time = 0.125;
    problem.initial_state = (Vector(2) << 0.03, -0.04).finished();
    problem.parameters = Vector::Constant(1, 0.02);
    const Vector B = (Vector(2) << 0.25, 0.18).finished();
    const Vector parameter = (Vector(2) << 0.1, -0.06).finished();
    const auto transition = [&](const Vector& x, double u) -> Vector {
        const Vector next = (Vector(2) << 0.68 * x(0) + 0.11 * std::sin(x(1)),
                             0.74 * x(1) + 0.06 * x(0) * x(0)).finished();
        return next + B * u + parameter * problem.parameters(0);
    };
    const auto derivative = [&](const Vector& x) -> ModelJacobian {
        return {(Matrix(2, 2) << 0.68, 0.11 * std::cos(x(1)), 0.12 * x(0), 0.74).finished(),
                B, parameter};
    };
    const Matrix Q = (Matrix(2, 2) << 1.3, 0.12, 0.12, 0.8).finished();
    const Matrix terminal = 1.8 * Q;
    const auto cross = (Eigen::RowVector2d() << 0.08, -0.03).finished();
    constexpr double R = 0.7;
    problem.stage_cost = [&](double, const Vector& x, const Vector& u) {
        return IterativeLqrStageEvaluation{
            0.5 * (x.dot(Q * x) + R * u(0) * u(0)) + u(0) * (cross * x)(0),
            Q * x + cross.transpose() * u(0), Vector::Constant(1, R * u(0) + (cross * x)(0)),
            Q, Matrix::Constant(1, 1, R), cross};
    };
    problem.terminal_cost = [&](double, const Vector& x) {
        return IterativeLqrTerminalEvaluation{0.5 * x.dot(terminal * x), terminal * x, terminal};
    };
    Matrix inputs(1, 2);
    inputs << 0.12, -0.07;
    const Vector x1 = transition(problem.initial_state, inputs(0, 0));
    const Vector x2 = transition(x1, inputs(0, 1));
    const Matrix A1 = derivative(x1).state;
    Matrix D1 = Matrix::Zero(2, 2), D2(2, 2);
    D1.col(0) = B;
    D2.col(0).noalias() = A1 * B;
    D2.col(1) = B;
    constexpr double regularization = 0.02;
    const Eigen::Vector2d last_input(0.0, 1.0);
    const Matrix mixed = D1.transpose() * cross.transpose() * last_input.transpose();
    const Matrix local_hessian = (R + regularization) * Matrix::Identity(2, 2) +
                                 D1.transpose() * Q * D1 + D2.transpose() * terminal * D2 +
                                 mixed + mixed.transpose();
    const Vector gradient = R * inputs.transpose() + D1.transpose() * (Q * x1 + cross.transpose() * inputs(0, 1)) +
                            D2.transpose() * terminal * x2 +
                            (Vector(2) << (cross * problem.initial_state)(0), (cross * x1)(0)).finished();
    const Vector full_linear = local_hessian.llt().solve(-gradient);
    const Eigen::RowVector2d feedback = -(cross + B.transpose() * terminal * A1) /
                                       (R + regularization + B.dot(terminal * B));
    const double second_feedforward = full_linear(1) - (feedback * B)(0) * full_linear(0);
    const auto policy = [&](double step) {
        Matrix trial(1, 2);
        trial(0, 0) = inputs(0, 0) + step * full_linear(0);
        const Vector deviation = transition(problem.initial_state, trial(0, 0)) - x1;
        trial(0, 1) = inputs(0, 1) + step * second_feedforward + (feedback * deviation)(0);
        return trial;
    };
    Eigen::Index value_calls = 0, jacobian_calls = 0, joint_calls = 0, held_calls = 0;
    problem.system.transition.value = [&](double, const Vector& x, const Vector& u, const Vector& p) {
        ++value_calls;
        if (p != problem.parameters)
            ++held_calls;
        return transition(x, u(0));
    };
    IterativeLqrOptions options;
    options.maximum_iterations = 1;
    options.armijo_constant = 0.8;
    options.initial_regularization = regularization;
    const double nominal = simulated_cost(problem, inputs);
    const double slope = gradient.dot(full_linear);
    constexpr double epsilon = 1e-5;
    const double numerical = (simulated_cost(problem, policy(epsilon)) -
                              simulated_cost(problem, policy(-epsilon))) / (2.0 * epsilon);
    require(std::abs(slope - numerical) < 1e-10, "Closed-loop policy first variation matches the condensed gradient");
    for (double step : {1.0, 0.5}) {
        const double objective = simulated_cost(problem, policy(step));
        require(objective < nominal && objective > nominal + options.armijo_constant * step * slope,
                "Full and half steps lower the objective but fail Armijo");
    }
    const Matrix expected = policy(0.25);
    require(simulated_cost(problem, expected) < nominal + 0.25 * options.armijo_constant * slope,
            "The quarter step satisfies the independent Armijo check");

    problem.system.transition.jacobian = [&](double, const Vector& x, const Vector&, const Vector&) {
        ++jacobian_calls;
        return derivative(x);
    };
    problem.system.transition.joint = [&](double, const Vector& x, const Vector& u, const Vector&) {
        ++joint_calls;
        return ModelEvaluation{transition(x, u(0)), derivative(x)};
    };
    for (Eigen::Index mode = 0; mode < 3; ++mode) {
        if (mode == 1) {
            problem.system.transition.jacobian = {};
        }
        if (mode == 2) {
            problem.system.transition.joint = {};
        }
        value_calls = jacobian_calls = joint_calls = held_calls = 0;
        const auto result = solve_iterative_lqr(problem, inputs, options);
        require(result.status == NumericalStatus::max_iterations && result.objective_history.size() == 2 &&
                    (result.controls - expected).stableNorm() < 2e-10,
                "iLQR accepts the independent quarter step for each derivative mode");
        // Eight rollout calls plus four linearizations with six requested
        // state/input probes each; the fixed parameter is never perturbed.
        require(value_calls == (mode == 2 ? 32 : 8) && held_calls == 0 &&
                    jacobian_calls == (mode == 0 ? 4 : 0) && joint_calls == (mode == 1 ? 4 : 0),
                "Derivative modes retain their precedence and reuse nominal values without held parameter probes");
    }
}

void test_sparse_state_jacobian_riccati_product() {
    static constexpr Eigen::Index n = 48, m = 2, horizon = 5, width = m * horizon;
    Matrix a = Matrix::Zero(n, n), b = Matrix::Zero(n, m);
    for (Eigen::Index i = 0; i < n; ++i) {
        a(i, i) = 0.6 + 0.007 * i;
        a(i, (i + 1) % n) = i % 2 == 0 ? 0.14 : -0.10;
        b(i, i % m) = 0.07 - 0.004 * i;
    }
    a(0, n - 1) = 2e-10;
    const Vector direction = Vector::LinSpaced(n, -0.3, 0.5);
    Matrix q = direction * direction.transpose();
    q.diagonal().array() += 0.8;
    Matrix terminal = 2.0 * q;
    terminal(0, 0) += 40.0;
    const Matrix r = (Matrix(m, m) << 0.83, -0.08, -0.08, 0.71).finished();
    Matrix cross = Matrix::Zero(m, n);
    cross(0, 17) = 0.04;
    cross(1, 5) = -0.03;

    IterativeLqrProblem problem;
    problem.horizon = horizon;
    problem.initial_state = Vector::LinSpaced(n, -0.4, 0.6);
    problem.system = {n, m, 0, 0, 0.125, {}, {}};
    problem.system.transition.value = [&](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return a * x + b * u;
    };
    problem.system.transition.jacobian = [&](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{a, b, Matrix(n, 0)};
    };
    problem.stage_cost = [&](double, const Vector& x, const Vector& u) {
        return IterativeLqrStageEvaluation{
            0.5 * (x.dot(q * x) + u.dot(r * u)) + u.dot(cross * x),
            q * x + cross.transpose() * u, r * u + cross * x, q, r, cross};
    };
    problem.terminal_cost = [&](double, const Vector& x) {
        return IterativeLqrTerminalEvaluation{0.5 * x.dot(terminal * x), terminal * x, terminal};
    };

    Matrix hessian = Matrix::Zero(width, width), sensitivity = Matrix::Zero(n, width);
    Vector linear = Vector::Zero(width), offset = problem.initial_state;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        Matrix selector = Matrix::Zero(m, width);
        selector.middleCols(m * k, m).setIdentity();
        const Matrix mixed = selector.transpose() * cross * sensitivity;
        hessian += sensitivity.transpose() * q * sensitivity + selector.transpose() * r * selector +
                   mixed + mixed.transpose();
        linear += (sensitivity.transpose() * q + selector.transpose() * cross) * offset;
        sensitivity = (a * sensitivity + b * selector).eval();
        offset = (a * offset).eval();
    }
    hessian.noalias() += sensitivity.transpose() * terminal * sensitivity;
    linear.noalias() += sensitivity.transpose() * terminal * offset;
    const Vector expected = hessian.llt().solve(-linear);
    IterativeLqrOptions options;
    options.initial_regularization = 0.0;
    const auto analytic = solve_iterative_lqr(problem, {}, options);
    require(analytic.complete() && analytic.iterations == 1 &&
                (analytic.controls.reshaped() - expected).stableNorm() < 1e-11 &&
                analytic.gradient_norm < 1e-10,
            "Nonsymmetric sparse state Jacobian matches the independent condensed quadratic");
    problem.system.transition.jacobian = {};
    const auto numerical = solve_iterative_lqr(problem, {}, options);
    require(numerical.complete() &&
                (numerical.controls.reshaped() - expected).stableNorm() < 2e-9 &&
                numerical.gradient_norm < 1e-8,
            "Finite-difference sparse state Jacobian matches the condensed quadratic");
}


void test_typed_nonfinite_trial_rollout() {
    // Smooth positive-domain scalar examples with known interior optima.
    // 0/1: log/sqrt transition, 2: sqrt stage cost, 3: sqrt terminal cost.
    for (int place = 0; place < 4; ++place) {
        const double target = place == 0 ? 0.1 : 0.25;
        for (int helper = 0; helper < 3; ++helper) {
            for (bool analytic : {false, true}) {
                for (bool budget : {false, true}) {
                    std::vector<double> traces[2];
                    int invalid[2]{};
                    IterativeLqrResult results[2];
                    for (int adapter = 0; adapter < 2; ++adapter) {
                        DifferentiableVectorMap map;
                        const auto value = [&](const Vector& x) -> Vector {
                            return Vector::Constant(1, place == 0 ? std::log(x(0) / target)
                                                                  : std::sqrt(x(0)) - 0.5);
                        };
                        const auto derivative = [&](const Vector& x) -> Matrix {
                            return Matrix::Constant(1, 1, place == 0 ? 1.0 / x(0)
                                                                     : 0.5 / std::sqrt(x(0)));
                        };
                        map.value = value;
                        if (helper == 0) map.jacobian = derivative;
                        if (helper == 2) map.value_and_jacobian = [&](const Vector& x) {
                            return ValueJacobian{value(x), derivative(x)};
                        };
                        const auto eval = [&](const Vector& x) -> ValueJacobian {
                            try {
                                return evaluate_jacobian(map, x);
                            } catch (const NonfiniteEvaluation&) {
                                ++invalid[adapter];
                                if (adapter == 1) throw;
                                const double nan = std::numeric_limits<double>::quiet_NaN();
                                return {Vector::Constant(1, nan), Matrix::Constant(1, 1, nan)};
                            }
                        };
                        IterativeLqrProblem problem = scalar_problem();
                        problem.horizon = 1;
                        problem.initial_state = Vector::Zero(1);
                        problem.system.transition.value =
                            [&](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
                                traces[adapter].insert(traces[adapter].end(), {0.0, x(0), u(0)});
                                return place < 2 ? eval(u).value : u;
                            };
                        if (analytic) problem.system.transition.jacobian =
                            [&](double, const Vector& x, const Vector& u, const Vector&) -> ModelJacobian {
                                traces[adapter].insert(traces[adapter].end(), {3.0, x(0), u(0)});
                                return {Matrix::Zero(1, 1),
                                        place < 2 ? derivative(u) : Matrix::Ones(1, 1), Matrix(1, 0)};
                            };
                        problem.stage_cost = [&](double, const Vector& x, const Vector& u) {
                            traces[adapter].insert(traces[adapter].end(), {1.0, x(0), u(0)});
                            if (place == 2) {
                                const auto z = eval(u);
                                return IterativeLqrStageEvaluation{
                                    0.5 * z.value.squaredNorm(), Vector::Zero(1), z.jacobian.transpose() * z.value,
                                    Matrix::Zero(1, 1),
                                    Matrix::Constant(1, 1, 0.125 / (u(0) * std::sqrt(u(0)))),
                                    Matrix::Zero(1, 1)};
                            }
                            return IterativeLqrStageEvaluation{0.0, Vector::Zero(1), Vector::Zero(1),
                                Matrix::Zero(1, 1), Matrix::Zero(1, 1), Matrix::Zero(1, 1)};
                        };
                        problem.terminal_cost = [&](double, const Vector& x) {
                            traces[adapter].insert(traces[adapter].end(), {2.0, x(0)});
                            if (place == 3) {
                                const auto z = eval(x);
                                return IterativeLqrTerminalEvaluation{
                                    0.5 * z.value.squaredNorm(), z.jacobian.transpose() * z.value,
                                    Matrix::Constant(1, 1, 0.125 / (x(0) * std::sqrt(x(0))))};
                            }
                            if (place == 2)
                                return IterativeLqrTerminalEvaluation{0.0, Vector::Zero(1), Matrix::Zero(1, 1)};
                            return IterativeLqrTerminalEvaluation{0.5 * x.squaredNorm(), x, Matrix::Ones(1, 1)};
                        };
                        IterativeLqrOptions options;
                        if (budget) {
                            options.maximum_iterations = 1;
                            options.maximum_backtracking_steps = 1;
                        }
                        results[adapter] = solve_iterative_lqr(problem, Matrix::Constant(1, 1, 2.0), options);
                    }
                    const auto& a = results[0];
                    const auto& b = results[1];
                    require(invalid[0] > 0 && invalid[0] == invalid[1] && traces[0] == traces[1] &&
                            a.status == b.status && a.iterations == b.iterations &&
                            a.objective == b.objective && a.gradient_norm == b.gradient_norm &&
                            a.states == b.states && a.controls == b.controls &&
                            a.control_gradient == b.control_gradient &&
                            a.objective_history == b.objective_history,
                            "Typed nonfinite trial rollout must match returned NaN and callback chronology");
                    require(budget ? (b.status == NumericalStatus::max_iterations && b.iterations == 1 &&
                                      b.controls(0, 0) == 2.0 && b.objective_history.size() == 1 &&
                                      invalid[1] == 1 && !b.first_input())
                                   : (b.complete() && std::abs(b.controls(0, 0) - target) < 1e-6 &&
                                      b.objective < 1e-12),
                            "Domain-limited iLQR backtracking recovery or budget failed");
                }
            }
        }
    }

    // Nominal typed failures and generic or malformed trial exceptions keep
    // their documented behavior rather than being mistaken for domain rejection.
    for (int mode = 0; mode < 5; ++mode) {
        auto problem = scalar_problem();
        problem.horizon = 1;
        problem.initial_state = Vector::Zero(1);
        int invalid = 0;
        problem.system.transition.value = [&](double, const Vector&, const Vector& u, const Vector&) -> Vector {
            if (u(0) <= 0.0) {
                ++invalid;
                if (mode == 1) throw std::invalid_argument("unrelated exception");
                if (mode == 2) throw std::domain_error("user domain exception");
                if (mode == 3) throw 17;
                if (mode == 4) return Vector::Ones(2);
            }
            DifferentiableVectorMap map;
            map.value = [](const Vector& x) { return Vector::Constant(1, std::log(x(0) / 0.1)); };
            map.jacobian = [](const Vector& x) { return Matrix::Constant(1, 1, 1.0 / x(0)); };
            return evaluate_jacobian(map, u).value;
        };
        problem.stage_cost = [](double, const Vector&, const Vector&) {
            return IterativeLqrStageEvaluation{0.0, Vector::Zero(1), Vector::Zero(1),
                Matrix::Zero(1, 1), Matrix::Zero(1, 1), Matrix::Zero(1, 1)};
        };
        problem.terminal_cost = [](double, const Vector& x) {
            return IterativeLqrTerminalEvaluation{0.5 * x.squaredNorm(), x, Matrix::Ones(1, 1)};
        };
        problem.system.transition.jacobian = [](double, const Vector&, const Vector& u, const Vector&) {
            return ModelJacobian{Matrix::Zero(1, 1), Matrix::Constant(1, 1, 1.0 / u(0)), Matrix(1, 0)};
        };
        bool propagated = false;
        try {
            (void)solve_iterative_lqr(problem, Matrix::Constant(1, 1, mode == 0 ? -1.0 : 2.0));
        } catch (const NonfiniteEvaluation&) {
            propagated = mode == 0;
        } catch (const std::invalid_argument&) {
            propagated = mode == 1 || mode == 4;
        } catch (const std::domain_error&) {
            propagated = mode == 2;
        } catch (int value) {
            propagated = mode == 3 && value == 17;
        }
        require(propagated && invalid == 1, "Nominal and unrelated trial exceptions must still propagate");
    }
}

} // namespace

int main() try {
    test_fixed_parameter_derivative_paths();
    test_fixed_parameter_probe_work();
    test_cached_nominal_asymmetric_transition_derivative();
    test_backtracking_policy_slope();
    test_feedback_slope_range_and_armijo_budget();
    test_sparse_state_jacobian_riccati_product();
    test_representable_grid();
    test_objective_offsets_preserve_descent();
    test_coupled_time_varying_lqr();
    test_coupled_high_horizon_nonlinear_rollout();
    test_nonlinear_rollout_and_gradient();
    test_regularization_and_invalid_rollout();
    test_backtracking_after_nonfinite_trial();
    test_typed_nonfinite_trial_rollout();
} catch (const std::exception& error) {
    std::cerr << "iLQR test failure: " << error.what() << '\n';
    return 1;
}

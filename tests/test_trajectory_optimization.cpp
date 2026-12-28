#include <control_library/trajectory_optimization.hpp>

#include <Eigen/Cholesky>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

using namespace control_library;
#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition))                                                                          \
            throw std::runtime_error("check failed: " #condition);                                 \
    } while (false)

static DirectShootingProblem linear_problem(Eigen::Index horizon) {
    Matrix A(2, 2), B(2, 2), Q(2, 2), R(2, 2), Qf(2, 2);
    A << 1.0, 0.2, -0.1, 0.9;
    B << 0.3, 0.1, 0.0, 0.4;
    Q << 2.0, 0.2, 0.2, 1.0;
    R << 0.7, 0.1, 0.1, 0.9;
    Qf << 3.0, 0.0, 0.0, 2.0;
    DirectShootingProblem p;
    p.system.state_dimension = 2;
    p.system.input_dimension = 2;
    p.system.sample_time = 0.1;
    p.system.g = [A, B](const Vector& x, const Vector& u) { return A * x + B * u; };
    p.initial_state.resize(2);
    p.initial_state << 0.7, -0.4;
    p.horizon = horizon;
    p.stage_cost = [Q, R](const Vector& x, const Vector& u) {
        return 0.5 * x.dot(Q * x) + 0.5 * u.dot(R * u);
    };
    p.stage_state_gradient = [Q](const Vector& x, const Vector&) { return Q * x; };
    p.stage_input_gradient = [R](const Vector&, const Vector& u) { return R * u; };
    p.terminal_cost = [Qf](const Vector& x) { return 0.5 * x.dot(Qf * x); };
    p.terminal_gradient = [Qf](const Vector& x) { return Qf * x; };
    p.dynamics_state_jacobian = [A](const Vector&, const Vector&) { return A; };
    p.dynamics_input_jacobian = [B](const Vector&, const Vector&) { return B; };
    p.lower_input = Vector::Constant(2, -10);
    p.upper_input = Vector::Constant(2, 10);
    return p;
}
static double objective(const DirectShootingProblem& p, const Matrix& U) {
    Vector x = p.initial_state;
    double J = 0;
    for (Eigen::Index k = 0; k < p.horizon; ++k) {
        Vector u = U.col(k);
        J += p.stage_cost(x, u);
        x = p.system.g(x, u);
    }
    return J + p.terminal_cost(x);
}

int main() try {
    constexpr Eigen::Index N = 3, n = 2, m = 2, d = m * N;
    DirectShootingProblem p = linear_problem(N);
    Matrix A(2, 2), B(2, 2), Q(2, 2), R(2, 2), Qf(2, 2);
    A << 1.0, 0.2, -0.1, 0.9;
    B << 0.3, 0.1, 0.0, 0.4;
    Q << 2.0, 0.2, 0.2, 1.0;
    R << 0.7, 0.1, 0.1, 0.9;
    Qf << 3.0, 0.0, 0.0, 2.0;
    // Independent condensed quadratic construction from x_k=c_k+S_k U.
    Matrix H = Matrix::Zero(d, d);
    Vector q = Vector::Zero(d);
    Matrix S = Matrix::Zero(n, d);
    Vector c = p.initial_state;
    for (Eigen::Index k = 0; k < N; ++k) {
        H += S.transpose() * Q * S;
        q += S.transpose() * Q * c;
        H.block(k * m, k * m, m, m) += R;
        S = A * S;
        S.block(0, k * m, n, m) += B;
        c = A * c;
    }
    H += S.transpose() * Qf * S;
    q += S.transpose() * Qf * c;
    Vector zstar = -H.ldlt().solve(q);
    Matrix U0 = Matrix::Zero(m, N);
    DirectShootingOptions opts;
    opts.gradient_tolerance = 1e-8;
    opts.maximum_iterations = 2000;
    auto solved = solve_direct_shooting(p, U0, opts);
    if (!solved.complete()) {
        std::ostringstream s;
        s << std::setprecision(17) << "linear case: " << solved.message
          << " status=" << static_cast<int>(solved.status)
          << " pg=" << solved.projected_gradient_norm << " iter=" << solved.iterations;
        throw std::runtime_error(s.str());
    }
    CHECK(solved.complete());
    CHECK(solved.states.size() == static_cast<size_t>(N + 1));
    Vector z(d);
    for (Eigen::Index k = 0; k < N; ++k)
        z.segment(k * m, m) = solved.controls.col(k);
    CHECK((z - zstar).norm() < 2e-5);
    CHECK((solved.control_gradient - (H * z + q).reshaped(m, N)).norm() < 1e-7);
    CHECK(std::abs(solved.objective - objective(p, solved.controls)) < 1e-12);
    Vector x = p.initial_state;
    for (Eigen::Index k = 0; k < N; ++k) {
        x = A * x + B * solved.controls.col(k);
        CHECK((solved.states[static_cast<size_t>(k + 1)] - x).norm() < 1e-12);
    }
    CHECK(solved.first_input().has_value());

    DirectShootingProblem constrained;
    constrained.system.state_dimension = 1;
    constrained.system.input_dimension = 1;
    constrained.system.sample_time = 1;
    constrained.system.g = [](const Vector& x, const Vector& u) { return x + u; };
    constrained.initial_state = Vector::Zero(1);
    constrained.horizon = 1;
    constrained.stage_cost = [](const Vector&, const Vector&) { return 0.0; };
    constrained.stage_state_gradient = [](const Vector&, const Vector&) { return Vector::Zero(1); };
    constrained.stage_input_gradient = [](const Vector&, const Vector&) { return Vector::Zero(1); };
    constrained.terminal_cost = [](const Vector& x) { return 0.5 * (x(0) - 1) * (x(0) - 1); };
    constrained.terminal_gradient = [](const Vector& x) { return Vector::Constant(1, x(0) - 1); };
    constrained.dynamics_state_jacobian = [](const Vector&, const Vector&) {
        return Matrix::Ones(1, 1);
    };
    constrained.dynamics_input_jacobian = [](const Vector&, const Vector&) {
        return Matrix::Ones(1, 1);
    };
    constrained.lower_input = Vector::Constant(1, -0.2);
    constrained.upper_input = Vector::Constant(1, 0.2);
    auto active = solve_direct_shooting(constrained, Matrix::Zero(1, 1));
    CHECK(active.complete());
    CHECK(std::abs(active.controls(0, 0) - 0.2) < 1e-12);
    CHECK(std::abs(active.states.back()(0) - 0.2) < 1e-12);

    DirectShootingOptions exhausted;
    exhausted.maximum_iterations = 1;
    auto partial = solve_direct_shooting(p, Matrix::Zero(m, N), exhausted);
    CHECK(partial.status == NumericalStatus::max_iterations);
    CHECK(!partial.first_input().has_value());

    DirectShootingProblem nonlinear;
    nonlinear.system.state_dimension = 1;
    nonlinear.system.input_dimension = 1;
    nonlinear.system.sample_time = 0.1;
    nonlinear.system.g = [](const Vector& x, const Vector& u) {
        return Vector::Constant(1, x(0) * x(0) + u(0));
    };
    nonlinear.initial_state = Vector::Constant(1, 0.2);
    nonlinear.horizon = 3;
    nonlinear.stage_cost = [](const Vector& x, const Vector& u) {
        return 0.5 * (x.squaredNorm() + u.squaredNorm());
    };
    nonlinear.stage_state_gradient = [](const Vector& x, const Vector&) { return x; };
    nonlinear.stage_input_gradient = [](const Vector&, const Vector& u) { return u; };
    nonlinear.terminal_cost = [](const Vector& x) { return 0.5 * x.squaredNorm(); };
    nonlinear.terminal_gradient = [](const Vector& x) { return x; };
    nonlinear.dynamics_state_jacobian = [](const Vector& x, const Vector&) {
        return Matrix::Constant(1, 1, 2 * x(0));
    };
    nonlinear.dynamics_input_jacobian = [](const Vector&, const Vector&) {
        return Matrix::Ones(1, 1);
    };
    nonlinear.lower_input = Vector::Constant(1, -1);
    nonlinear.upper_input = Vector::Constant(1, 1);
    auto nr = solve_direct_shooting(nonlinear, Matrix::Constant(1, 3, 0.05), opts);
    CHECK(nr.complete());
    for (Eigen::Index k = 0; k < 3; ++k) {
        Matrix up = nr.controls, um = nr.controls;
        up(0, k) += 1e-6;
        um(0, k) -= 1e-6;
        double fd = (objective(nonlinear, up) - objective(nonlinear, um)) / (2e-6);
        CHECK(std::abs(fd - nr.control_gradient(0, k)) < 2e-7);
    }

    // Independent hand-computed chain-rule fixture from x+=x+0.1(u-x^3).
    DirectShootingProblem fixture;
    fixture.system.state_dimension = 1;
    fixture.system.input_dimension = 1;
    fixture.system.sample_time = 0.1;
    fixture.system.g = [](const Vector& x, const Vector& u) {
        return Vector::Constant(1, x(0) + 0.1 * (u(0) - x(0) * x(0) * x(0)));
    };
    fixture.initial_state = Vector::Constant(1, 0.5);
    fixture.horizon = 2;
    fixture.stage_cost = [](const Vector& x, const Vector& u) {
        return 0.5 * (x(0) - 1) * (x(0) - 1) + 0.1 * u.squaredNorm();
    };
    fixture.stage_state_gradient = [](const Vector& x, const Vector&) {
        return Vector::Constant(1, x(0) - 1);
    };
    fixture.stage_input_gradient = [](const Vector&, const Vector& u) { return 0.2 * u; };
    fixture.terminal_cost = [](const Vector& x) { return 2.0 * (x(0) - 1) * (x(0) - 1); };
    fixture.terminal_gradient = [](const Vector& x) {
        return Vector::Constant(1, 4.0 * (x(0) - 1));
    };
    fixture.dynamics_state_jacobian = [](const Vector& x, const Vector&) {
        return Matrix::Constant(1, 1, 1.0 - 0.3 * x(0) * x(0));
    };
    fixture.dynamics_input_jacobian = [](const Vector&, const Vector&) {
        return Matrix::Constant(1, 1, 0.1);
    };
    Matrix uf(1, 2);
    uf << 0.2, -0.1;
    auto fr = evaluate_direct_shooting(fixture, uf);
    CHECK(std::abs(fr.states[1](0) - 0.5075) < 1e-14);
    CHECK(std::abs(fr.states[2](0) - 0.4844290203125) < 1e-14);
    CHECK(std::abs(fr.objective - 0.7829049951918570752) < 1e-14);
    CHECK(std::abs(fr.control_gradient(0, 0) + 0.1995437684985433594) < 1e-14);
    CHECK(std::abs(fr.control_gradient(0, 1) + 0.226228391875) < 1e-14);

    // A very large line-search step must not make an active-bound point look
    // stationary: the clipped projected-gradient mapping uses fixed unit scale.
    DirectShootingProblem linear_box;
    linear_box.system.state_dimension = 1;
    linear_box.system.input_dimension = 1;
    linear_box.system.sample_time = 1;
    linear_box.system.g = [](const Vector&, const Vector& u) { return u; };
    linear_box.initial_state = Vector::Zero(1);
    linear_box.horizon = 1;
    linear_box.stage_cost = [](const Vector&, const Vector&) { return 0.0; };
    linear_box.stage_state_gradient = [](const Vector&, const Vector&) { return Vector::Zero(1); };
    linear_box.stage_input_gradient = [](const Vector&, const Vector&) { return Vector::Zero(1); };
    linear_box.terminal_cost = [](const Vector& x) { return x(0); };
    linear_box.terminal_gradient = [](const Vector&) { return Vector::Ones(1); };
    linear_box.dynamics_state_jacobian = [](const Vector&, const Vector&) {
        return Matrix::Zero(1, 1);
    };
    linear_box.dynamics_input_jacobian = [](const Vector&, const Vector&) {
        return Matrix::Ones(1, 1);
    };
    linear_box.lower_input = Vector::Constant(1, -1);
    linear_box.upper_input = Vector::Constant(1, 1);
    DirectShootingOptions huge;
    huge.initial_step_size = 1e10;
    auto huge_step = solve_direct_shooting(linear_box, Matrix::Ones(1, 1), huge);
    CHECK(huge_step.complete());
    CHECK(std::abs(huge_step.controls(0, 0) + 1.0) < 1e-12);
    CHECK(std::abs(huge_step.objective + 1.0) < 1e-12);
    DirectShootingOptions tiny;
    tiny.initial_step_size = 1e-300;
    tiny.minimum_step_size = 1e-300;
    linear_box.lower_input = Vector::Constant(1, 1e16 - 2);
    linear_box.upper_input = Vector::Constant(1, 1e16 + 2);
    auto unrepresentable = solve_direct_shooting(linear_box, Matrix::Constant(1, 1, 1e16), tiny);
    CHECK(unrepresentable.status == NumericalStatus::numerical_failure);
    CHECK(!unrepresentable.first_input().has_value());

    // One forward trajectory per line-search trial. For J=(u-1)^2/2,
    // trials of 4 and 2 fail Armijo, then 1 reaches the unconstrained optimum.
    {
        auto counted = constrained;
        counted.lower_input(0) = -10.0;
        counted.upper_input(0) = 10.0;
        int transitions = 0, derivatives = 0;
        counted.system.g = [&](const Vector& x0, const Vector& u) -> Vector {
            ++transitions;
            return x0 + u;
        };
        counted.terminal_gradient = [&](const Vector& terminal) {
            ++derivatives;
            return Vector::Constant(1, terminal(0) - 1.0);
        };
        DirectShootingOptions line_search;
        line_search.initial_step_size = 4;
        const auto result = solve_direct_shooting(counted, Matrix::Zero(1, 1), line_search);
        CHECK(result.complete() && result.iterations == 1);
        CHECK(result.controls(0, 0) == 1.0 && result.objective == 0.0);
        CHECK(result.objective_evaluations == 4 && transitions == 4 && derivatives == 2);
    }
    {
        // A trial can pass Armijo but fail in the adjoint sweep. Every returned
        // quantity must then refer to the last fully evaluated control sequence.
        auto failing = constrained;
        failing.lower_input(0) = -10.0;
        failing.upper_input(0) = 10.0;
        failing.terminal_gradient = [](const Vector& terminal) {
            if (terminal(0) > 0.5)
                throw std::runtime_error("invalid derivative at trial");
            return Vector::Constant(1, terminal(0) - 1.0);
        };
        const auto stopped = solve_direct_shooting(failing, Matrix::Constant(1, 1, -0.25));
        CHECK(stopped.status == NumericalStatus::numerical_failure && !stopped.first_input());
        CHECK(stopped.iterations == 0 && stopped.objective_evaluations == 2);
        CHECK(stopped.controls(0, 0) == -0.25 && stopped.states.size() == 2);
        CHECK(stopped.states.back()(0) == -0.25 && stopped.objective == 0.78125);
        CHECK(stopped.control_gradient(0, 0) == -1.25 && stopped.projected_gradient_norm == 1.25);
    }
    {
        // Squaring 1e-200 rounds to zero, but the control itself is representable.
        auto narrow_box = linear_box;
        narrow_box.lower_input(0) = -1e-200;
        narrow_box.upper_input(0) = 1e-200;
        DirectShootingOptions small;
        small.gradient_tolerance = 1e-220;
        const auto tiny_move = solve_direct_shooting(narrow_box, Matrix::Zero(1, 1), small);
        CHECK(tiny_move.complete() && tiny_move.iterations == 1);
        CHECK(tiny_move.controls(0, 0) == -1e-200 && tiny_move.projected_gradient_norm == 0.0);
    }

    for (int kind = 0; kind < 4; ++kind) {
        auto retry = constrained;
        retry.lower_input(0) = -10.0;
        retry.upper_input(0) = 10.0;
        const auto terminal = retry.terminal_cost;
        const double largest = std::numeric_limits<double>::max();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        int transitions = 0, derivatives = 0;
        retry.stage_cost = [&](const Vector&, const Vector& u) {
            if (u(0) > 1.5 && kind == 1) return nan;
            if (u(0) > 1.5 && kind == 3) return largest;
            return 0.0;
        };
        retry.system.g = [&](const Vector& x0, const Vector& u) -> Vector {
            ++transitions;
            if (u(0) > 1.5 && kind == 0) return Vector::Constant(1, nan);
            return x0 + u;
        };
        retry.terminal_cost = [&](const Vector& x) {
            if (x(0) > 1.5 && kind == 2) return nan;
            if (x(0) > 1.5 && kind == 3) return largest;
            return terminal(x);
        };
        retry.terminal_gradient = [&](const Vector& x) {
            ++derivatives;
            return Vector::Constant(1, x(0) - 1.0);
        };
        DirectShootingOptions line_search;
        line_search.initial_step_size = 4.0;
        const auto result = solve_direct_shooting(retry, Matrix::Zero(1, 1), line_search);
        CHECK(result.complete() && result.iterations == 1 && result.controls(0, 0) == 1.0);
        CHECK(result.objective == 0.0 && result.objective_evaluations == 2 && derivatives == 2);
        CHECK(transitions == (kind == 1 ? 2 : 4));
    }

    {
        auto failed_trial = constrained;
        failed_trial.lower_input(0) = -10.0;
        failed_trial.upper_input(0) = 10.0;
        DirectShootingOptions line_search;
        line_search.initial_step_size = 4.0;
        line_search.maximum_backtracking_steps = 3;
        for (int kind = 0; kind < 3; ++kind) {
            int calls = 0;
            failed_trial.system.g = [&](const Vector&, const Vector& u) -> Vector {
                ++calls;
                if (u(0) > 0) {
                    if (kind == 0) return Vector::Constant(1, std::numeric_limits<double>::infinity());
                    if (kind == 1) return Vector::Zero(2);
                    throw std::runtime_error("throwing dynamics callback");
                }
                return u;
            };
            const auto result = solve_direct_shooting(failed_trial, Matrix::Zero(1, 1), line_search);
            CHECK(result.status == NumericalStatus::numerical_failure && result.iterations == 0);
            CHECK(result.objective_evaluations == 1 && result.controls(0, 0) == 0.0 &&
                  result.states.back()(0) == 0.0 && result.control_gradient(0, 0) == -1.0);
            CHECK(calls == (kind == 0 ? 4 : 2));
        }
    }

    {
        DirectShootingProblem anisotropic;
        anisotropic.system = {1, 2, 0, 1.0, [](const Vector& x, const Vector&) { return x; }, {}};
        anisotropic.initial_state = Vector::Zero(1);
        anisotropic.horizon = 1;
        anisotropic.lower_input = -Vector::Ones(2);
        anisotropic.upper_input = Vector::Ones(2);
        anisotropic.stage_cost = [](const Vector&, const Vector& u) {
            return 0.5 * (16.0 * u(0) * u(0) + u(1) * u(1));
        };
        anisotropic.stage_state_gradient = [](const Vector&, const Vector&) { return Vector::Zero(1); };
        anisotropic.stage_input_gradient = [](const Vector&, const Vector& u) -> Vector {
            return (Vector(2) << 16.0 * u(0), u(1)).finished();
        };
        anisotropic.terminal_cost = [](const Vector&) { return 0.0; };
        anisotropic.terminal_gradient = [](const Vector&) { return Vector::Zero(1); };
        anisotropic.dynamics_state_jacobian = [](const Vector&, const Vector&) { return Matrix::Ones(1, 1); };
        anisotropic.dynamics_input_jacobian = [](const Vector&, const Vector&) { return Matrix::Zero(1, 2); };
        const Matrix start = (Vector(2) << 0.3, 0.8).finished();
        DirectShootingOptions spectral;
        // The first step eliminates the stiff coordinate exactly. The secant
        // estimates must then recover a unit-scale step for the other one.
        spectral.initial_step_size = 1.0 / 16.0;
        const auto accelerated = solve_direct_shooting(anisotropic, start, spectral);
        CHECK(accelerated.complete() && accelerated.iterations <= 15);
        CHECK(accelerated.controls.stableNorm() <= 1e-7);

        DirectShootingOptions single_trial;
        single_trial.initial_step_size = 1.0 / 16.0;
        single_trial.maximum_backtracking_steps = 1;
        single_trial.maximum_iterations = 2;
        const auto fixed_step = solve_direct_shooting(anisotropic, start, single_trial);
        CHECK(fixed_step.status == NumericalStatus::max_iterations && fixed_step.iterations == 2);
        CHECK(fixed_step.objective_evaluations == 3 &&
              std::abs(fixed_step.controls(1, 0) - 0.8 * (15.0 / 16.0) * (15.0 / 16.0)) < 1e-15);
    }
} catch (const std::exception& error) {
    std::cerr << "Direct-shooting test failure: " << error.what() << '\n';
    return 1;
}

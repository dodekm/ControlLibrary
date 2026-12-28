#include <control_library/control_library.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

using namespace control_library;

namespace {
bool within(const Vector& value, const Vector& lower, const Vector& upper, double tolerance) {
    return value.allFinite() && (value.array() >= lower.array() - tolerance).all() &&
           (value.array() <= upper.array() + tolerance).all();
}

bool check_parametric_qp() {
    // Minimize 1/2 z² - theta*z with -0.75 <= z <= 0.75 + 0.1*theta.
    const ParametricQuadraticProgram problem{
        Matrix::Ones(1, 1),         Vector::Zero(1),
        Matrix::Constant(1, 1, -1), (Matrix(2, 1) << 1, -1).finished(),
        Vector::Constant(2, 0.75),  (Matrix(2, 1) << 0.1, 0).finished()};
    QuadraticProgramOptions options;
    options.absolute_tolerance = options.relative_tolerance = 1e-10;
    const PreparedParametricQuadraticProgram qp(problem, options);
    for (double theta : {-2.0, -0.3, 0.4, 1.5}) {
        const auto result = qp.solve(Vector::Constant(1, theta));
        if (result.status != NumericalStatus::success || result.primal.size() != 1 ||
            result.multipliers.size() != 2)
            return false;
        const double expected = std::max(-0.75, std::min(theta, 0.75 + 0.1 * theta));
        if (std::abs(result.primal(0) - expected) > 1e-7 ||
            (problem.H * result.primal + problem.G * Vector::Constant(1, theta) +
             problem.A.transpose() * result.multipliers)
                    .norm() > 1e-7)
            return false;
    }
    return true;
}
} // namespace

int main() {
    if (!check_parametric_qp()) {
        std::cerr << "Prepared parametric QP check failed\n";
        return 1;
    }
    // Position [m], velocity [m/s], acceleration command [m/s²], sampled at 0.1 s.
    const double dt = 0.1;
    const Matrix A = (Matrix(2, 2) << 1, dt, 0, 0.98).finished();
    const Matrix B = (Matrix(2, 1) << dt * dt / 2, dt).finished();
    const DiscreteStateSpace plant{A, B, Matrix::Identity(2, 2), Matrix::Zero(2, 1), dt};
    const Matrix Q = (Vector(2) << 4, 1).finished().asDiagonal();
    const Matrix R = Matrix::Constant(1, 1, 0.2);
    const Matrix Qf = 2 * Q;
    const Vector input_lower = Vector::Constant(1, -2);
    const Vector input_upper = Vector::Constant(1, 2);
    const Vector state_lower = (Vector(2) << -1.2, -1).finished();
    const Vector state_upper = -state_lower;
    const Matrix feedback = (Matrix(1, 2) << -2, -1.5).finished();
    const Vector width = (Vector(2) << 0.001, 0.01).finished();
    constexpr Eigen::Index horizon = 2;
    const ExplicitLinearMpc nominal(plant, Q, R, Qf, horizon, input_lower, input_upper, state_lower,
                                    state_upper);
    TubeLinearMpcOptions online_options;
    online_options.online.absolute_tolerance = online_options.online.relative_tolerance = 1e-10;
    TubeLinearMpcOptions explicit_options = online_options;
    explicit_options.explicit_solver = ParametricQuadraticProgramOptions{};
    TubeLinearMpc online(plant, Q, R, Qf, horizon, input_lower, input_upper, feedback, width,
                         state_lower, state_upper, online_options);
    TubeLinearMpc explicit_tube(plant, Q, R, Qf, horizon, input_lower, input_upper, feedback, width,
                                state_lower, state_upper, explicit_options);
    if (nominal.preparation_status() != NumericalStatus::success ||
        online.preparation_status() != NumericalStatus::success ||
        explicit_tube.preparation_status() != NumericalStatus::success) {
        std::cerr << "MPC preparation failed\n";
        return 2;
    }
    Vector x = (Vector(2) << 0.6, 0).finished();
    Vector x_explicit = x;
    const auto plain_plan = nominal.plan(x);
    if (!plain_plan.complete() || !plain_plan.command ||
        !within(*plain_plan.command, input_lower, input_upper, 1e-8))
        return 3;
    std::cout << std::setprecision(7) << "Nominal explicit MPC first command "
              << (*plain_plan.command)(0) << '\n';
    double max_difference = 0;
    for (int k = 0; k < 40; ++k) {
        const auto a = online.update(x);
        const auto b = explicit_tube.update(x_explicit);
        if (!a.complete() || !b.complete() || !a.command || !b.command || !b.region_index ||
            !within(*a.command, input_lower, input_upper, 1e-7) ||
            !within(*b.command, input_lower, input_upper, 1e-7) ||
            !within(x, state_lower, state_upper, 1e-7) ||
            !within(x_explicit, state_lower, state_upper, 1e-7)) {
            std::cerr << "Tube MPC check failed at sample " << k << '\n';
            return 4;
        }
        max_difference = std::max(max_difference, (*a.command - *b.command).norm());
        if (max_difference > 2e-6) {
            std::cerr << "Tube planner commands disagree\n";
            return 5;
        }
        // Cycle through all four vertices of the bounded disturbance box.
        const Vector disturbance =
            (Vector(2) << (k & 1 ? width(0) : -width(0)), (k & 2 ? width(1) : -width(1)))
                .finished();
        x = (A * x + B * (*a.command) + disturbance).eval();
        x_explicit = (A * x_explicit + B * (*b.command) + disturbance).eval();
    }
    if (!within(x, state_lower, state_upper, 1e-7) ||
        !within(x_explicit, state_lower, state_upper, 1e-7))
        return 6;
    std::cout << "Tube state margins " << online.state_margin().transpose() << ", input margin "
              << online.input_margin()(0) << '\n'
              << "After 40 samples: " << x.transpose()
              << ", max online/explicit command difference " << max_difference << '\n';
}

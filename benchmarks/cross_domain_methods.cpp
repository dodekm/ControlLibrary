#include <control_library/explicit_linear_mpc.hpp>
#include <control_library/mpc.hpp>
#include <control_library/nonlinear_program.hpp>
#include <control_library/regression.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <set>
#include <string_view>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

Matrix scalar(double value) {
    return Matrix::Constant(1, 1, value);
}

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void comparison_cases() {
    Matrix H(2, 2), inequalities(3, 2);
    H << 4., 1., 1., 2.;
    inequalities << 1., 1., 1., 0., 0., 1.;
    const Vector q = Eigen::Vector2d(-3., -4.);
    const auto quadratic =
        PreparedQuadraticProgram(H, inequalities)
            .solve(q, Eigen::Vector3d(1.5, 0., 0.), Eigen::Vector3d(1.5, 0.7, 1.2));
    check(quadratic.status == NumericalStatus::success, "Matched QP must converge");
    check(quadratic.primal.isApprox(Eigen::Vector2d(0.3, 1.2), 1e-8), "Matched QP solution");
    const double objective =
        0.5 * quadratic.primal.dot(H * quadratic.primal) + q.dot(quadratic.primal);
    std::cout << "QP reference solution " << quadratic.primal.transpose() << ", objective "
              << objective << ", primal/dual residuals " << quadratic.primal_residual << ' '
              << quadratic.dual_residual << '\n';

    NonlinearProgram program;
    program.objective = [](const Vector& x) -> ObjectiveEvaluation {
        const Eigen::Vector2d error = x - Eigen::Vector2d(0.75, 0.);
        return {error.squaredNorm(), 2. * error};
    };
    program.constraints = [](const Vector& x) -> ValueJacobian {
        Matrix jacobian(1, 2);
        jacobian << -2. * x(0), 1.;
        return {Vector::Constant(1, x(1) - x(0) * x(0)), jacobian};
    };
    program.lower_constraints = program.upper_constraints = Vector::Zero(1);
    program.lower_variables = Eigen::Vector2d(0.1, 0.);
    program.upper_variables = Eigen::Vector2d(2., 3.);
    const auto nonlinear = solve_nonlinear_program(program, Eigen::Vector2d(0.9, 0.1));
    check(nonlinear.complete() && nonlinear.solution.isApprox(Eigen::Vector2d(0.5, 0.25), 5e-5),
          "Matched NLP solution");
    std::cout << "NLP reference solution " << nonlinear.solution.transpose() << ", objective "
              << nonlinear.objective << ", feasibility/stationarity "
              << nonlinear.feasibility_residual << ' ' << nonlinear.stationarity_residual << '\n';

    Matrix design(3, 2), covariance(3, 3);
    design << 1., 0., 1., 1., 1., 2.;
    covariance << 0.4, 0.1, 0., 0.1, 0.3, 0.05, 0., 0.05, 0.2;
    const auto regression =
        generalized_least_squares(design, Eigen::Vector3d(1., 2.2, 2.9), covariance);
    check(regression.complete() &&
              regression.coefficients.isApprox(Eigen::Vector2d(13. / 12., 223. / 240.), 1e-12),
          "Matched GLS solution");
    std::cout << "GLS reference coefficients " << regression.coefficients.transpose() << '\n';
}

void explicit_vs_online() {
    DiscreteStateSpace model{scalar(1.05), scalar(0.25), scalar(1.), scalar(0.), 0.1};
    const Matrix Q = scalar(1.), R = scalar(0.3), Qf = scalar(2.);
    constexpr Eigen::Index horizon = 4;
    const Vector lower = Vector::Constant(1, -0.5), upper = Vector::Constant(1, 0.5);
    const auto setup_begin = Clock::now();
    ExplicitLinearMpc explicit_mpc(model, Q, R, Qf, horizon, lower, upper);
    const auto setup_end = Clock::now();
    LinearMpc online_mpc(model, Q, R, Qf, horizon, lower, upper);
    check(explicit_mpc.preparation_status() == NumericalStatus::success,
          "Complete explicit preparation");
    double difference = 0.;
    for (int k = 0; k < 201; ++k) {
        const Vector state = Vector::Constant(1, -1.5 + 0.015 * k);
        const auto online = online_mpc.plan(state);
        const auto precomputed = explicit_mpc.plan(state);
        check(precomputed.complete() && online.status == NumericalStatus::success,
              "Both MPC formulations must converge on the benchmark states");
        difference =
            std::max(difference, (precomputed.inputs - online.inputs).cwiseAbs().maxCoeff());
    }
    check(difference <= 2e-6, "Explicit and online MPC controls must agree");
    const auto time = [](const auto& mpc) {
        constexpr int count = 10000;
        double checksum = 0.;
        const auto begin = Clock::now();
        for (int k = 0; k < count; ++k) {
            const auto solution = mpc.plan(Vector::Constant(1, -1.5 + 0.015 * (k % 201)));
            checksum += solution.inputs(0, 0) * (1. + 0.001 * (k % 19));
        }
        const auto elapsed =
            std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        return std::pair<double, double>(elapsed, checksum);
    };
    std::vector<double> online_times, explicit_times;
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto first = repeat % 2 == 0 ? time(online_mpc) : time(explicit_mpc);
        const auto second = repeat % 2 == 0 ? time(explicit_mpc) : time(online_mpc);
        check(std::abs(first.second - second.second) < 1e-3, "Timed results must agree");
        online_times.push_back(repeat % 2 == 0 ? first.first : second.first);
        explicit_times.push_back(repeat % 2 == 0 ? second.first : first.first);
    }
    std::sort(online_times.begin(), online_times.end());
    std::sort(explicit_times.begin(), explicit_times.end());
    const double setup = std::chrono::duration<double, std::milli>(setup_end - setup_begin).count();
    std::cout << "Explicit MPC offline setup " << setup << " ms, " << explicit_mpc.regions().size()
              << " stored regions\nLargest control difference over 201 states " << difference
              << "\nMedian of three batches of 10,000 plans in ms, online QP " << online_times[1]
              << ", explicit search " << explicit_times[1] << '\n';
}

struct Fixture {
    DiscreteStateSpace model;
    Matrix Q, R, Qf;
    Vector lower, upper;
};

Fixture fixture() {
    Matrix A(2, 2), B(2, 2), Q(2, 2), R(2, 2), Qf(2, 2);
    A << 0.9, 0.3, -0.1, 0.5;
    B << 0.4, -0.2, 0.1, 0.3;
    Q << 3.0, 0.8, 0.8, 1.0;
    R << 2.0, -0.2, -0.2, 1.0;
    Qf << 0.8, -0.1, -0.1, 1.7;
    Vector lower(2), upper(2);
    lower << -0.5, -0.4;
    upper << 0.5, 0.4;
    return {{A, B, Matrix::Identity(2, 2), Matrix::Zero(2, 2), 0.1},
            Q, R, Qf, lower, upper};
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Recompute the trajectory and its first-order box KKT conditions without
// using either controller's condensed Hessian or gradient.
template <typename Plan>
void validate(const Fixture& f, const Vector& initial, const Plan& plan) {
    constexpr double tolerance = 2e-6;
    const Eigen::Index horizon = plan.inputs.cols();
    require(plan.inputs.rows() == 2 && horizon > 0 && plan.states.rows() == 2 &&
                plan.states.cols() == horizon + 1 && plan.inputs.allFinite() &&
                plan.states.allFinite() && std::isfinite(plan.objective), "Invalid plan shape or values");
    Matrix states(2, horizon + 1);
    states.col(0) = initial;
    double cost = 0.0;
    for (Eigen::Index k = 0; k < horizon; ++k) {
        const Vector x = states.col(k), u = plan.inputs.col(k);
        require((u.array() >= f.lower.array() - tolerance).all() &&
                    (u.array() <= f.upper.array() + tolerance).all(), "Input bound violation");
        cost += 0.5 * (x.dot(f.Q * x) + u.dot(f.R * u));
        states.col(k + 1) = f.model.A * x + f.model.B * u;
    }
    const Vector terminal = states.col(horizon);
    cost += 0.5 * terminal.dot(f.Qf * terminal);
    require((states - plan.states).cwiseAbs().maxCoeff() <= tolerance * (1.0 + states.cwiseAbs().maxCoeff()),
            "Trajectory replay mismatch");
    require(std::abs(cost - plan.objective) <= tolerance * (1.0 + std::abs(cost)),
            "Objective replay mismatch");
    Vector lambda = f.Qf * terminal;
    for (Eigen::Index k = horizon; k-- > 0;) {
        const Vector gradient = f.R * plan.inputs.col(k) + f.model.B.transpose() * lambda;
        for (Eigen::Index j = 0; j < 2; ++j) {
            const double u = plan.inputs(j, k), g = gradient(j);
            const double scale = 1.0 + std::abs(g);
            if (u <= f.lower(j) + tolerance) require(g >= -tolerance * scale, "Lower KKT sign");
            else if (u >= f.upper(j) - tolerance) require(g <= tolerance * scale, "Upper KKT sign");
            else require(std::abs(g) <= tolerance * scale, "Interior KKT residual");
        }
        lambda = f.Q * states.col(k) + f.model.A.transpose() * lambda;
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void benchmark(Eigen::Index horizon) {
    const Fixture f = fixture();
    std::vector<Vector> states;
    for (int i = 0; i < 25; ++i)
        for (int j = 0; j < 25; ++j) {
            Vector x(2); x << -6.0 + 0.5 * i, -6.0 + 0.5 * j;
            states.push_back(x);
        }
    ParametricQuadraticProgramOptions explicit_options;
    BoxQuadraticOptions online_options;
    // Both constructors are measured independently, once per process.
    const auto t0 = Clock::now();
    ExplicitLinearMpc explicit_mpc(f.model, f.Q, f.R, f.Qf, horizon, f.lower, f.upper,
                                   {}, {}, explicit_options);
    const auto t1 = Clock::now();
    LinearMpc online_mpc(f.model, f.Q, f.R, f.Qf, horizon, f.lower, f.upper);
    const auto t2 = Clock::now();
    require(explicit_mpc.preparation_status() == NumericalStatus::success,
            "Explicit enumeration incomplete");
    std::set<std::size_t> regions;
    std::vector<std::size_t> lower_count(static_cast<std::size_t>(2 * horizon), 0);
    std::vector<std::size_t> upper_count(static_cast<std::size_t>(2 * horizon), 0);
    double max_input_difference = 0.0, max_cost_difference = 0.0;
    for (const Vector& x : states) {
        const auto e = explicit_mpc.plan(x);
        const auto o = online_mpc.plan(x, {}, online_options);
        require(e.complete() && e.region_index.has_value() && o.status == NumericalStatus::success,
                "Controller query failed");
        validate(f, x, e);
        validate(f, x, o);
        regions.insert(*e.region_index);
        max_input_difference = std::max(max_input_difference, (e.inputs - o.inputs).cwiseAbs().maxCoeff());
        max_cost_difference = std::max(max_cost_difference, std::abs(e.objective - o.objective));
        require((e.inputs - o.inputs).cwiseAbs().maxCoeff() <= 2e-6 &&
                    std::abs(e.objective - o.objective) <= 2e-6 * (1.0 + std::abs(e.objective)),
                "Controller solutions differ");
        for (Eigen::Index k = 0; k < horizon; ++k)
            for (Eigen::Index j = 0; j < 2; ++j) {
                const auto index = static_cast<std::size_t>(2 * k + j);
                lower_count[index] += std::abs(e.inputs(j, k) - f.lower(j)) <= 2e-6;
                upper_count[index] += std::abs(e.inputs(j, k) - f.upper(j)) <= 2e-6;
            }
    }
    // Alternating batches; correctness and coverage checks above are outside timing.
    const auto query = [&](bool explicit_controller) {
        double checksum = 0.0;
        const auto start = Clock::now();
        for (const Vector& x : states) {
            if (explicit_controller) {
                const auto result = explicit_mpc.plan(x);
                require(result.complete(), "Timed explicit query failed");
                checksum += result.inputs(0, 0);
            } else {
                const auto result = online_mpc.plan(x, {}, online_options);
                require(result.status == NumericalStatus::success, "Timed online query failed");
                checksum += result.inputs(0, 0);
            }
        }
        return std::pair<double, double>{std::chrono::duration<double, std::milli>(Clock::now() - start).count(), checksum};
    };
    (void)query(true); (void)query(false);
    std::vector<double> explicit_times, online_times;
    double checksum = 0.0;
    for (int i = 0; i < 9; ++i) {
        const auto first = query(i % 2 == 0), second = query(i % 2 != 0);
        explicit_times.push_back(i % 2 == 0 ? first.first : second.first);
        online_times.push_back(i % 2 == 0 ? second.first : first.first);
        checksum += first.second + second.second;
    }
    std::cout << "horizon " << horizon << ", grid " << states.size()
              << ", examined " << explicit_mpc.active_sets_examined() << ", visited regions "
              << regions.size() << "/" << explicit_mpc.regions().size() << '\n'
              << "setup ms explicit " << std::chrono::duration<double, std::milli>(t1 - t0).count()
              << ", online " << std::chrono::duration<double, std::milli>(t2 - t1).count() << '\n'
              << "median query batch ms explicit " << median(explicit_times) << ", online "
              << median(online_times) << ", checksum " << checksum << '\n'
              << "max control difference " << max_input_difference << ", cost difference "
              << max_cost_difference << '\n';
    for (Eigen::Index k = 0; k < horizon; ++k)
        for (Eigen::Index j = 0; j < 2; ++j) {
            const auto index = static_cast<std::size_t>(2 * k + j);
            std::cout << "stage " << k << " input " << j << " lower " << lower_count[index]
                      << " upper " << upper_count[index] << '\n';
        }
}
} // namespace

int main(int argc, char** argv) {
    std::cout << std::setprecision(12);
    if (argc == 2 && std::string_view(argv[1]) == "--coupled-mpc") {
        benchmark(2);
        benchmark(3);
        return 0;
    }
    if (argc != 1) throw std::invalid_argument("Expected no arguments or --coupled-mpc");
    comparison_cases();
    explicit_vs_online();
}

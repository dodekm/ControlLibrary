#include <control_library/parametric_quadratic_program.hpp>
#include <control_library/explicit_linear_mpc.hpp>
#include <control_library/tube_linear_mpc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

using namespace control_library;
namespace {
using Clock = std::chrono::steady_clock;
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
struct Timing {
    double median, minimum, maximum;
};
template <class F> Timing measure(F fn) {
    std::vector<double> times;
    for (int i = -1; i < 7; ++i) {
        const auto start = Clock::now();
        fn();
        const double elapsed =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0)
            times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    return {times[3], times.front(), times.back()};
}
template <class F, class G>
std::pair<Timing, Timing> measure_pair(F first, G second, bool reverse) {
    if (reverse) {
        const auto second_time = measure(second);
        return {measure(first), second_time};
    }
    return {measure(first), measure(second)};
}
void print_time(const char* label, Timing t) {
    std::cout << ',' << label << "_median_ms=" << t.median << ',' << label
              << "_min_ms=" << t.minimum << ',' << label << "_max_ms=" << t.maximum;
}

void qp_case(Eigen::Index n, bool reverse) {
    ParametricQuadraticProgram p{Matrix::Identity(n, n),       Vector::Zero(n),
                                 -Matrix::Identity(n, n),      Matrix::Zero(2 * n, n),
                                 Vector::Constant(2 * n, 0.5), Matrix::Zero(2 * n, n)};
    p.A.topRows(n).setIdentity();
    p.A.bottomRows(n) = -Matrix::Identity(n, n);
    p.B.topRows(n) = 0.1 * Matrix::Identity(n, n);
    p.B.bottomRows(n) = -0.07 * Matrix::Identity(n, n);
    QuadraticProgramOptions opts;
    opts.absolute_tolerance = opts.relative_tolerance = 1e-9;
    opts.max_iterations = 20000;
    const PreparedParametricQuadraticProgram online(p, opts);
    const ExplicitParametricQuadraticProgram explicit_qp(p);
    check(explicit_qp.preparation_status() == NumericalStatus::success, "explicit QP setup failed");
    std::vector<Vector> parameters;
    for (int k = 0; k < 48; ++k) {
        Vector theta(n);
        for (Eigen::Index i = 0; i < n; ++i)
            theta(i) = 0.9 * std::sin(0.13 * k + 0.7 * i);
        parameters.push_back(theta);
    }
    std::size_t cold_iterations = 0, warm_iterations = 0;
    Vector warm;
    for (const auto& theta : parameters) {
        const auto cold = online.solve(theta);
        const auto hot = online.solve(theta, warm);
        const auto explicit_result = explicit_qp.evaluate(theta);
        const Vector lower = (0.07 * theta.array() - 0.5).matrix();
        const Vector upper = (0.1 * theta.array() + 0.5).matrix();
        const Vector exact = theta.cwiseMax(lower).cwiseMin(upper);
        check(cold.status == NumericalStatus::success && hot.status == NumericalStatus::success &&
                  explicit_result.status == NumericalStatus::success &&
                  explicit_result.region_index &&
                  (cold.primal - exact).lpNorm<Eigen::Infinity>() < 2e-6 &&
                  (hot.primal - exact).lpNorm<Eigen::Infinity>() < 2e-6 &&
                  (explicit_result.primal - exact).lpNorm<Eigen::Infinity>() < 2e-8 &&
                  (p.A * explicit_result.primal - p.b - p.B * theta).maxCoeff() < 1e-8,
              "parametric QP primal/constraint reference failed");
        const auto& region = explicit_qp.regions().at(*explicit_result.region_index);
        check((region.primal_offset + region.primal_gain * theta - explicit_result.primal)
                      .lpNorm<Eigen::Infinity>() < 1e-8,
              "region affine law mismatch");
        warm = hot.primal;
        cold_iterations += cold.iterations;
        warm_iterations += hot.iterations;
    }
    double checksum = 0;
    const auto [online_setup, explicit_setup] = measure_pair(
        [&] {
            PreparedParametricQuadraticProgram s(p, opts);
            checksum += 1;
        },
        [&] {
            ExplicitParametricQuadraticProgram s(p);
            checksum += s.regions().size();
        },
        reverse);
    const auto evaluate_explicit = [&] {
        for (const auto& theta : parameters)
            checksum += explicit_qp.evaluate(theta).primal.sum();
    };
    const auto solve_cold = [&] {
        for (const auto& theta : parameters)
            checksum += online.solve(theta).primal.sum();
    };
    const auto solve_warm = [&] {
        Vector x;
        for (const auto& theta : parameters) {
            auto r = online.solve(theta, x);
            x = std::move(r.primal);
            checksum += x.sum();
        }
    };
    const Timing explicit_first = reverse ? Timing{} : measure(evaluate_explicit);
    const auto [cold_time, warm_time] = measure_pair(solve_cold, solve_warm, reverse);
    const Timing explicit_time = reverse ? measure(evaluate_explicit) : explicit_first;
    std::cout << "parametric,n=" << n << ",rows=" << 2 * n << ",samples=" << parameters.size()
              << ",regions=" << explicit_qp.regions().size()
              << ",active_sets=" << explicit_qp.active_sets_examined()
              << ",cold_iterations=" << cold_iterations << ",warm_iterations=" << warm_iterations;
    print_time("online_setup", online_setup);
    print_time("explicit_setup", explicit_setup);
    print_time("explicit_query", explicit_time);
    print_time("cold_query", cold_time);
    print_time("warm_query", warm_time);
    std::cout << ",checksum=" << checksum << '\n';
}

Matrix scalar(double v) {
    return Matrix::Constant(1, 1, v);
}
Vector one(double v) {
    return Vector::Constant(1, v);
}
TubeLinearMpc make_tube(Eigen::Index horizon, bool explicit_backend) {
    DiscreteStateSpace model{scalar(.75), scalar(1), scalar(1), scalar(0), .1};
    TubeLinearMpcOptions options;
    options.online.absolute_tolerance = options.online.relative_tolerance = 1e-9;
    options.online.max_iterations = 20000;
    if (explicit_backend)
        options.explicit_solver = ParametricQuadraticProgramOptions{};
    return TubeLinearMpc(model, scalar(1), scalar(1), scalar(2), horizon, one(-1), one(1),
                         scalar(-.25), one(.1), one(-2), one(2), options);
}
struct Sequence {
    std::vector<double> commands;
    double checksum{};
};
Sequence sequence(TubeLinearMpc& controller, Eigen::Index horizon, bool validate) {
    controller.reset();
    double x = .8, previous_w = 0;
    Sequence output;
    double P = 2;
    for (Eigen::Index i = 1; i < horizon; ++i)
        P = 1 + .75 * .75 * P / (1 + P);
    const double gain = .75 * P / (1 + P);
    for (int k = 0; k < 32; ++k) {
        const auto r = controller.update(one(x));
        check(r.complete() && r.command, "tube sequence solve failed");
        const double u = (*r.command)(0);
        if (validate) {
            check(std::abs(x) <= 2 + 1e-7 && std::abs(u) <= 1 + 1e-7 &&
                      std::abs(r.error(0)) <= controller.state_margin()(0) + 1e-7 &&
                      std::abs(r.nominal_inputs(0, 0) + gain * r.nominal_states(0, 0)) < 3e-6 &&
                      std::abs(u - r.nominal_inputs(0, 0) + .25 * r.error(0)) < 1e-8,
                  "tube constraint or Riccati reference failed");
            if (k)
                check(r.disturbance && std::abs((*r.disturbance)(0) - previous_w) < 1e-7,
                      "tube inferred disturbance mismatch");
            else
                check(!r.disturbance, "unexpected initial disturbance");
            output.commands.push_back(u);
        }
        output.checksum += u;
        previous_w = (k % 3 == 0 ? .1 : -.1);
        x = .75 * x + u + previous_w;
    }
    return output;
}
void tube_case(Eigen::Index horizon, bool reverse) {
    auto online = make_tube(horizon, false);
    auto explicit_mpc = make_tube(horizon, true);
    check(online.preparation_status() == NumericalStatus::success &&
              explicit_mpc.preparation_status() == NumericalStatus::success,
          "tube preparation failed");
    const auto a = sequence(online, horizon, true), b = sequence(explicit_mpc, horizon, true);
    for (std::size_t i = 0; i < a.commands.size(); ++i)
        check(std::abs(a.commands[i] - b.commands[i]) < 3e-6, "tube backend mismatch");
    double checksum = 0;
    const auto [online_setup, explicit_setup] =
        measure_pair([&] { checksum += make_tube(horizon, false).state_margin()(0); },
                     [&] { checksum += make_tube(horizon, true).state_margin()(0); }, reverse);
    const auto [online_time, explicit_time] =
        measure_pair([&] { checksum += sequence(online, horizon, false).checksum; },
                     [&] { checksum += sequence(explicit_mpc, horizon, false).checksum; }, reverse);
    std::cout << "tube,n=1,m=1,horizon=" << horizon
              << ",samples=32,tube_terms=" << online.tube_terms();
    print_time("online_setup", online_setup);
    print_time("explicit_setup", explicit_setup);
    print_time("online_sequence", online_time);
    print_time("explicit_sequence", explicit_time);
    std::cout << ",checksum=" << checksum << '\n';
}

TubeLinearMpc make_coupled_tube(bool explicit_backend) {
    Matrix F(2, 2);
    F << 0, -.5, .5, 0;
    const Matrix B = Matrix::Identity(2, 2);
    const Matrix feedback = -.1 * B;
    const DiscreteStateSpace model{F - feedback, B, B, Matrix::Zero(2, 2), .1};
    TubeLinearMpcOptions options;
    options.online.absolute_tolerance = options.online.relative_tolerance = 1e-9;
    options.online.max_iterations = 20000;
    if (explicit_backend)
        options.explicit_solver = ParametricQuadraticProgramOptions{};
    return TubeLinearMpc(model, B, B, B, 2, -Vector::Ones(2), Vector::Ones(2), feedback,
                         (Vector(2) << .1, .2).finished(), -2 * Vector::Ones(2),
                         2 * Vector::Ones(2), options);
}

struct CoupledSequence {
    std::vector<Vector> states, commands;
    std::set<std::size_t> regions;
    double checksum{};
};
CoupledSequence coupled_sequence(TubeLinearMpc& controller, bool validate) {
    controller.reset();
    Matrix A(2, 2);
    A << .1, -.5, .5, .1;
    Vector x = (Vector(2) << .8, -.4).finished();
    Vector previous_w = Vector::Zero(2);
    CoupledSequence out;
    for (int k = 0; k < 32; ++k) {
        const auto result = controller.update(x);
        check(result.complete() && result.command, "coupled tube solve failed");
        if (validate) {
            check(
                x.cwiseAbs().maxCoeff() <= 2 + 1e-7 &&
                    result.command->cwiseAbs().maxCoeff() <= 1 + 1e-7 &&
                    (result.error.cwiseAbs().array() <= controller.state_margin().array() + 1e-7)
                        .all() &&
                    (result.error - (x - result.nominal_states.col(0))).lpNorm<Eigen::Infinity>() <
                        1e-9 &&
                    (*result.command - result.nominal_inputs.col(0) + .1 * result.error)
                            .lpNorm<Eigen::Infinity>() < 1e-8 &&
                    (result.nominal_states.col(1) - A * result.nominal_states.col(0) -
                     result.nominal_inputs.col(0))
                            .lpNorm<Eigen::Infinity>() < 1e-8,
                "coupled tube physical or nominal check failed");
            if (k)
                check(result.disturbance &&
                          (*result.disturbance - previous_w).lpNorm<Eigen::Infinity>() < 1e-7,
                      "coupled tube disturbance mismatch");
            else
                check(!result.disturbance, "unexpected initial disturbance");
            if (result.region_index)
                out.regions.insert(*result.region_index);
            out.states.push_back(x);
            out.commands.push_back(*result.command);
        }
        out.checksum += x.sum() + result.command->sum();
        previous_w << (k & 1 ? .1 : -.1), (k & 2 ? .2 : -.2);
        x = (A * x + *result.command + previous_w).eval();
    }
    return out;
}

void coupled_tube_case(bool reverse) {
    auto online = make_coupled_tube(false), explicit_mpc = make_coupled_tube(true);
    check(online.preparation_status() == NumericalStatus::success &&
              explicit_mpc.preparation_status() == NumericalStatus::success,
          "coupled tube preparation failed");
    const auto a = coupled_sequence(online, true), b = coupled_sequence(explicit_mpc, true);
    check(!b.regions.empty(), "coupled explicit region missing");
    for (std::size_t i = 0; i < a.states.size(); ++i)
        check((a.states[i] - b.states[i]).lpNorm<Eigen::Infinity>() < 3e-6 &&
                  (a.commands[i] - b.commands[i]).lpNorm<Eigen::Infinity>() < 3e-6,
              "coupled independent plant trajectories differ");
    double checksum = 0;
    const auto [online_setup, explicit_setup] =
        measure_pair([&] { checksum += make_coupled_tube(false).state_margin().sum(); },
                     [&] { checksum += make_coupled_tube(true).state_margin().sum(); }, reverse);
    const auto [online_time, explicit_time] =
        measure_pair([&] { checksum += coupled_sequence(online, false).checksum; },
                     [&] { checksum += coupled_sequence(explicit_mpc, false).checksum; }, reverse);
    std::cout << "tube_coupled,n=2,m=2,horizon=2,samples=32,tube_terms=" << online.tube_terms()
              << ",regions_used=" << b.regions.size();
    print_time("online_setup", online_setup);
    print_time("explicit_setup", explicit_setup);
    print_time("online_sequence", online_time);
    print_time("explicit_sequence", explicit_time);
    std::cout << ",checksum=" << checksum << '\n';
}
void region_scaling_case(Eigen::Index n, bool dense) {
    const Matrix transform = Matrix::Identity(n, n) + (dense ? .15 : 0.0) * Matrix::Ones(n, n);
    const Eigen::Index rows = 2 * n + (dense ? 1 : 0);
    ParametricQuadraticProgram p{
        Matrix::Identity(n, n),     Vector::Zero(n),      -transform, Matrix::Zero(rows, n),
        Vector::Constant(rows, .5), Matrix::Zero(rows, n)};
    p.A.topRows(n).setIdentity();
    p.A.middleRows(n, n) = -Matrix::Identity(n, n);
    // The final row is 0 <= 4 + theta[0], allowing an infeasible query
    // without changing the box projection at any of the feasible samples.
    if (dense) {
        p.b(2 * n) = 4;
        p.B(2 * n, 0) = 1;
    }
    const ExplicitParametricQuadraticProgram solver(p);
    check(solver.preparation_status() == NumericalStatus::success, "region scaling setup failed");
    std::vector<Vector> parameters;
    parameters.push_back(Vector::Zero(n));
    // Alternate interior coordinates with both signs of saturation. Distinct
    // masks exercise regions at different enumeration positions.
    for (unsigned sample = 0; sample < 96; ++sample) {
        Vector theta(n);
        unsigned code = sample * 97u + sample / 3u;
        for (Eigen::Index i = 0; i < n; ++i) {
            const unsigned digit = code % 3u;
            code /= 3u;
            theta(i) = digit == 0 ? -1.0 : (digit == 1 ? 0.1 : 1.0);
        }
        if (dense)
            theta.array() -= (.15 / (1.0 + .15 * n)) * theta.sum();
        parameters.push_back(theta);
    }
    std::set<std::size_t> visited;
    std::size_t first = solver.regions().size(), last = 0, saturated = 0;
    double expected_checksum = 0;
    for (const auto& theta : parameters) {
        const auto result = solver.evaluate(theta);
        const Vector target = transform * theta;
        const Vector expected = target.cwiseMax(-.5).cwiseMin(.5);
        check(result.status == NumericalStatus::success && result.region_index,
              "region scaling query failed");
        const Vector stationarity = result.primal - target + p.A.transpose() * result.multipliers;
        check((result.primal - expected).lpNorm<Eigen::Infinity>() < 2e-8 &&
                  (p.A * result.primal - p.b - p.B * theta).maxCoeff() < 1e-8 &&
                  result.multipliers.minCoeff() >= -1e-8 &&
                  stationarity.lpNorm<Eigen::Infinity>() < 1e-8 &&
                  (result.multipliers.array() * (p.A * result.primal - p.b - p.B * theta).array())
                          .abs()
                          .maxCoeff() < 1e-8,
              "region scaling clipped QP reference failed");
        const auto& region = solver.regions().at(*result.region_index);
        check((region.primal_offset + region.primal_gain * theta - expected)
                      .lpNorm<Eigen::Infinity>() < 2e-8,
              "region scaling affine law failed");
        first = std::min(first, *result.region_index);
        last = std::max(last, *result.region_index);
        visited.insert(*result.region_index);
        if ((target.array().abs() > .5).any())
            ++saturated;
        expected_checksum += result.primal.sum();
    }
    check(first == 0 && last > first && saturated > 0, "region scaling lacks mixed queries");
    Vector infeasible = Vector::Zero(n);
    infeasible(0) = -10;
    if (dense) {
        const auto result = solver.evaluate(infeasible);
        check(result.status == NumericalStatus::infeasible && !result.region_index,
              "region scaling parameter-only infeasibility not reported");
    }
    double checksum = 0;
    const Timing setup = measure([&] {
        const ExplicitParametricQuadraticProgram prepared(p);
        checksum += static_cast<double>(prepared.regions().size());
    });
    constexpr int repetitions = 3;
    const Timing query = measure([&] {
        for (int repeat = 0; repeat < repetitions; ++repeat)
            for (const auto& theta : parameters) {
                const auto result = solver.evaluate(theta);
                check(result.status == NumericalStatus::success && result.region_index,
                      "region scaling timed query failed");
                checksum += result.primal.sum();
            }
    });
    Timing no_match{};
    if (dense) {
        no_match = measure([&] {
            for (int repeat = 0; repeat < 100; ++repeat) {
                const auto result = solver.evaluate(infeasible);
                check(result.status == NumericalStatus::infeasible && !result.region_index,
                      "region scaling timed infeasible query failed");
                checksum += static_cast<double>(repeat);
            }
        });
    }
    std::cout << "region_scaling,kind=" << (dense ? "dense" : "diagonal") << ",n=" << n
              << ",rows=" << rows << ",regions=" << solver.regions().size()
              << ",active_sets=" << solver.active_sets_examined()
              << ",queries=" << parameters.size() << ",repeats=" << repetitions
              << ",visited=" << visited.size() << ",first_index=" << first << ",last_index=" << last
              << ",saturated=" << saturated << ",reference_checksum=" << expected_checksum;
    print_time("setup", setup);
    print_time("query_batch", query);
    if (dense) {
        std::cout << ",no_match_repeats=100";
        print_time("no_match_batch", no_match);
    }
    std::cout << ",checksum=" << checksum << '\n';
}
TubeLinearMpc make_rollout_tube(Eigen::Index n) {
    Matrix A = .6 * Matrix::Identity(n, n);
    Matrix B = Matrix::Zero(n, 1);
    B(0, 0) = 1;
    Matrix feedback = Matrix::Zero(1, n);
    feedback(0, 0) = -.2;
    const DiscreteStateSpace model{A, B, Matrix::Identity(n, n), Matrix::Zero(n, 1), .1};
    TubeLinearMpcOptions options;
    options.online.absolute_tolerance = options.online.relative_tolerance = 1e-9;
    options.online.max_iterations = 20000;
    return TubeLinearMpc(model, Matrix::Identity(n, n), scalar(1), 2 * Matrix::Identity(n, n), 8,
                         one(-1), one(1), feedback, Vector::Constant(n, .01), {}, {}, options);
}

double rollout_sequence(TubeLinearMpc& controller, Eigen::Index n, bool validate) {
    controller.reset();
    Vector x(n);
    for (Eigen::Index i = 0; i < n; ++i)
        x(i) = i == 0 ? .5 : .2 * std::cos(.17 * static_cast<double>(i));
    Vector previous_w = Vector::Zero(n);
    double P = 2;
    for (int i = 1; i < 8; ++i)
        P = 1 + .6 * .6 * P / (1 + P);
    const double gain = .6 * P / (1 + P);
    double checksum = 0;
    for (int k = 0; k < 32; ++k) {
        const auto result = controller.update(x);
        check(result.complete() && result.command, "rollout tube solve failed");
        if (validate) {
            check(result.nominal_states.rows() == n && result.nominal_states.cols() == 9 &&
                      result.nominal_inputs.rows() == 1 && result.nominal_inputs.cols() == 8 &&
                      result.nominal_states.allFinite() && result.nominal_inputs.allFinite() &&
                      std::abs((*result.command)(0)) <= 1 + 1e-7 &&
                      std::abs(result.nominal_inputs(0, 0) + gain * result.nominal_states(0, 0)) <
                          3e-6 &&
                      (result.error.cwiseAbs().array() <= controller.state_margin().array() + 1e-7)
                          .all(),
                  "rollout tube reference or bounds failed");
            for (Eigen::Index t = 0; t < 8; ++t) {
                Vector next = .6 * result.nominal_states.col(t);
                next(0) += result.nominal_inputs(0, t);
                check((next - result.nominal_states.col(t + 1)).lpNorm<Eigen::Infinity>() < 1e-9,
                      "rollout tube trajectory mismatch");
            }
            if (k)
                check(result.disturbance &&
                          (*result.disturbance - previous_w).lpNorm<Eigen::Infinity>() < 1e-8,
                      "rollout tube disturbance mismatch");
            else
                check(!result.disturbance, "unexpected initial disturbance");
        }
        checksum +=
            result.nominal_states.sum() + result.nominal_inputs.sum() + (*result.command)(0);
        for (Eigen::Index i = 0; i < n; ++i)
            previous_w(i) = ((k + i) % 2 == 0 ? .01 : -.01);
        x *= .6;
        x(0) += (*result.command)(0);
        x += previous_w;
    }
    return checksum;
}

void rollout_case(Eigen::Index n) {
    auto controller = make_rollout_tube(n);
    check(controller.preparation_status() == NumericalStatus::success,
          "rollout tube preparation failed");
    const double reference_checksum = rollout_sequence(controller, n, true);
    double checksum = 0;
    const Timing setup = measure([&] {
        auto candidate = make_rollout_tube(n);
        checksum += candidate.state_margin().sum();
    });
    const Timing sequence = measure([&] { checksum += rollout_sequence(controller, n, false); });
    std::cout << "tube_rollout,n=" << n
              << ",m=1,horizon=8,samples=32,tube_terms=" << controller.tube_terms()
              << ",reference_checksum=" << reference_checksum;
    print_time("setup", setup);
    print_time("sequence", sequence);
    std::cout << ",checksum=" << checksum << '\n';
}
void prepared_scaling_case(Eigen::Index n, bool constrained, bool non_dominant = false) {
    const Eigen::Index rows = constrained ? 2 * n : 0;
    Vector v(n);
    for (Eigen::Index i = 0; i < n; ++i)
        v(i) = 1.0 + .2 * std::sin(.23 * static_cast<double>(i + 1));
    Matrix H = (non_dominant ? 1.0 : 2.0) * Matrix::Identity(n, n) +
               ((non_dominant ? 2.0 : .5) / n) * (v * v.transpose());
    if (non_dominant) {
        bool fails_gershgorin = false;
        for (Eigen::Index i = 0; i < n; ++i)
            fails_gershgorin = fails_gershgorin ||
                H.row(i).cwiseAbs().sum() - std::abs(H(i, i)) >= H(i, i);
        check(fails_gershgorin, "non-dominant SPD fixture unexpectedly diagonally dominant");
    }
    ParametricQuadraticProgram p{H, Vector::Zero(n), Matrix::Zero(n, 2 * n),
                                 Matrix::Zero(rows, n), Vector::Constant(rows, .5),
                                 Matrix::Zero(rows, 2 * n)};
    p.G.leftCols(n) = -H;
    if (constrained) {
        p.G.rightCols(n) = -Matrix::Identity(n, n);
        p.A.topRows(n).setIdentity();
        p.A.bottomRows(n) = -Matrix::Identity(n, n);
        p.B.topLeftCorner(n, n) = .05 * Matrix::Identity(n, n);
        p.B.bottomLeftCorner(n, n) = -.05 * Matrix::Identity(n, n);
    }
    QuadraticProgramOptions options;
    options.absolute_tolerance = options.relative_tolerance = 1e-8;
    options.max_iterations = 20000;
    const PreparedParametricQuadraticProgram solver(p, options);
    std::vector<Vector> parameters;
    std::size_t active_count = 0;
    for (int k = 0; k < 12; ++k) {
        Vector theta = Vector::Zero(2 * n);
        for (Eigen::Index i = 0; i < n; ++i) {
            const int activity = constrained ? static_cast<int>((i + k) % 7) : 6;
            if (activity == 0 || activity == 1) {
                const double sign = activity == 0 ? 1.0 : -1.0;
                theta(i) = sign * (.5 / .95);
                theta(n + i) = sign * .15;
                ++active_count;
            } else {
                theta(i) = .2 * std::sin(.2 * (i + 1) + .13 * k);
            }
        }
        parameters.push_back(theta);
    }
    std::size_t cold_iterations = 0, warm_iterations = 0;
    Vector warm;
    for (const auto& theta : parameters) {
        const auto cold = solver.solve(theta);
        const auto hot = solver.solve(theta, warm);
        for (const auto* result : {&cold, &hot}) {
            check(result->status == NumericalStatus::success && result->primal.allFinite() &&
                      (result->primal - theta.head(n)).lpNorm<Eigen::Infinity>() < 2e-6,
                  "prepared scaling planted primal failed");
            const Vector stationarity = H * result->primal + p.g + p.G * theta +
                                        p.A.transpose() * result->multipliers;
            check(stationarity.lpNorm<Eigen::Infinity>() < 2e-6,
                  "prepared scaling stationarity failed");
            if (constrained) {
                const Vector slack = p.b + p.B * theta - p.A * result->primal;
                const Vector expected_dual = (Vector(2 * n) <<
                    theta.tail(n).cwiseMax(0), (-theta.tail(n)).cwiseMax(0)).finished();
                check(slack.minCoeff() >= -2e-6 && result->multipliers.minCoeff() >= -2e-6 &&
                          (result->multipliers - expected_dual).lpNorm<Eigen::Infinity>() < 2e-6 &&
                          (slack.array() * result->multipliers.array()).abs().maxCoeff() < 2e-6,
                      "prepared scaling primal or signed KKT reference failed");
            }
        }
        cold_iterations += cold.iterations;
        warm_iterations += hot.iterations;
        warm = hot.primal;
    }
    double checksum = 0;
    const Timing setup = measure([&] {
        PreparedParametricQuadraticProgram prepared(p, options);
        checksum += 1;
    });
    const Timing cold_time = measure([&] {
        for (const auto& theta : parameters) {
            const auto result = solver.solve(theta);
            check(result.status == NumericalStatus::success, "prepared scaling cold solve failed");
            checksum += result.primal.sum();
        }
    });
    const Timing warm_time = measure([&] {
        Vector x;
        for (const auto& theta : parameters) {
            const auto result = solver.solve(theta, x);
            check(result.status == NumericalStatus::success, "prepared scaling warm solve failed");
            x = result.primal;
            checksum += x.sum();
        }
    });
    std::cout << "prepared_scaling,kind="
              << (non_dominant ? "non_dominant" : (constrained ? "active" : "unconstrained"))
              << ",n=" << n << ",rows=" << rows << ",parameter_dim=" << 2*n
              << ",samples=" << parameters.size() << ",active_total=" << active_count
              << ",cold_iterations=" << cold_iterations << ",warm_iterations=" << warm_iterations;
    print_time("setup", setup);
    print_time("cold_batch", cold_time);
    print_time("warm_batch", warm_time);
    std::cout << ",checksum=" << checksum << '\n';
}
TubeLinearMpc make_support_tube(Eigen::Index n, bool full) {
    Matrix A = .4 * Matrix::Identity(n, n);
    Matrix B = Matrix::Zero(n, 1);
    B(0, 0) = 1;
    Vector width = full ? Vector::Constant(n, .01).eval() : Vector::Zero(n).eval();
    if (!full) width.head(2).setConstant(.01);
    const DiscreteStateSpace model{A, B, Matrix::Identity(n, n), Matrix::Zero(n, 1), .1};
    TubeLinearMpcOptions options;
    options.online.absolute_tolerance = options.online.relative_tolerance = 1e-8;
    options.online.max_iterations = 20000;
    return TubeLinearMpc(model, Matrix::Identity(n, n), scalar(1), Matrix::Identity(n, n), 3,
                         one(-1), one(1), Matrix::Zero(1, n), width, {}, {}, options);
}

double support_sequence(TubeLinearMpc& controller, Eigen::Index n, bool full, bool validate) {
    controller.reset();
    Vector state(n), previous = Vector::Zero(n);
    for (Eigen::Index i = 0; i < n; ++i)
        state(i) = i == 0 ? .3 : .05 * std::cos(.17 * static_cast<double>(i));
    double checksum = 0;
    for (int k = 0; k < 16; ++k) {
        const auto result = controller.update(state);
        check(result.complete() && result.command, "support scaling tube solve failed");
        if (validate) {
            check(result.nominal_states.rows() == n && result.nominal_states.cols() == 4 &&
                      result.nominal_inputs.rows() == 1 && result.nominal_inputs.cols() == 3 &&
                      result.nominal_states.allFinite() && result.nominal_inputs.allFinite() &&
                      std::abs((*result.command)(0)) <= 1 + 1e-7 &&
                      (result.error.cwiseAbs().array() <= controller.state_margin().array() + 1e-7).all(),
                  "support scaling physical check failed");
            for (Eigen::Index j = 0; j < 3; ++j) {
                Vector next = .4 * result.nominal_states.col(j);
                next(0) += result.nominal_inputs(0, j);
                check((next - result.nominal_states.col(j + 1)).lpNorm<Eigen::Infinity>() < 1e-9,
                      "support scaling trajectory mismatch");
            }
            if (k) check(result.disturbance &&
                         (*result.disturbance - previous).lpNorm<Eigen::Infinity>() < 1e-8,
                         "support scaling disturbance mismatch");
            else check(!result.disturbance, "unexpected initial support disturbance");
        }
        checksum += state.sum() + result.nominal_states.sum() + (*result.command)(0);
        previous.setZero();
        for (Eigen::Index i = 0; i < (full ? n : 2); ++i)
            previous(i) = ((k + i) % 2 == 0 ? .01 : -.01);
        state *= .4;
        state(0) += (*result.command)(0);
        state += previous;
    }
    return checksum;
}

void support_scaling_case(Eigen::Index n, bool full) {
    auto controller = make_support_tube(n, full);
    check(controller.preparation_status() == NumericalStatus::success,
          "support scaling preparation failed");
    // For F = 0.4 I the exact support of the design box is width/(1-0.4).
    // The implementation includes a small nonzero floor on undisturbed axes.
    const Vector exact = controller.tube_disturbance_half_width() / .6;
    check((controller.state_margin() - exact).cwiseAbs().maxCoeff() < 1e-9 &&
              controller.input_margin().cwiseAbs().maxCoeff() < 1e-12 &&
              controller.tube_generators().allFinite(),
          "support scaling invariant support reference failed");
    const double reference = support_sequence(controller, n, full, true);
    double checksum = 0;
    const Timing setup = measure([&] {
        const auto candidate = make_support_tube(n, full);
        checksum += candidate.state_margin().sum();
    });
    const Timing sequence = measure([&] { checksum += support_sequence(controller, n, full, false); });
    std::cout << "tube_support_scaling,kind=" << (full ? "full" : "sparse")
              << ",n=" << n << ",physical_support=" << (full ? n : 2)
              << ",horizon=3,samples=16,tube_terms=" << controller.tube_terms()
              << ",generator_columns=" << controller.tube_generators().cols()
              << ",design_min_width=" << controller.tube_disturbance_half_width().minCoeff()
              << ",reference_checksum=" << reference;
    print_time("setup", setup);
    print_time("sequence", sequence);
    std::cout << ",checksum=" << checksum << '\n';
}
void affine_dot_case(Eigen::Index n, Eigen::Index rows, Eigen::Index parameters, bool affine) {
    ParametricQuadraticProgram p{Matrix::Identity(n, n), Vector::Zero(n),
                                 Matrix(n, parameters), Matrix::Zero(rows, n),
                                 Vector::Constant(rows, 2), Matrix::Zero(rows, parameters)};
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < parameters; ++j)
            p.G(i, j) = .2 / parameters * std::sin(.13 * (i + 1) * (j + 1));
    // One quarter of the rows have nonzero normals; the others are exact
    // zero-normal feasibility checks. All are strictly inactive on this fixture.
    const Eigen::Index nonzero = rows / 4;
    for (Eigen::Index i = 0; i < nonzero; ++i) p.A(i, i % n) = 1;
    if (affine)
        for (Eigen::Index i = 0; i < rows; ++i)
            for (Eigen::Index j = 0; j < parameters; ++j)
                p.B(i, j) = .1 / parameters * std::cos(.17 * (i + 1) * (j + 1));
    QuadraticProgramOptions options;
    options.absolute_tolerance = options.relative_tolerance = 1e-9;
    options.max_iterations = 20000;
    const PreparedParametricQuadraticProgram solver(p, options);
    std::vector<Vector> samples;
    std::vector<Vector> solutions;
    std::size_t iteration_sum = 0;
    double reference_checksum = 0;
    for (int k = 0; k < 16; ++k) {
        Vector theta(parameters);
        for (Eigen::Index j = 0; j < parameters; ++j)
            theta(j) = .2 * std::sin(.11 * k + .19 * j);
        const Vector expected = -p.G * theta;
        const auto result = solver.solve(theta);
        const auto warm = solver.solve(theta, expected);
        check(result.status == NumericalStatus::success && result.primal.allFinite() &&
                  (result.primal - expected).lpNorm<Eigen::Infinity>() < 2e-7 &&
                  (p.b + p.B * theta - p.A * result.primal).minCoeff() > 1 &&
                  result.multipliers.cwiseAbs().maxCoeff() < 2e-7,
              "affine-dot planted solution or feasibility failed");
        check(warm.status == NumericalStatus::success && warm.iterations == 0 &&
                  (warm.primal - expected).lpNorm<Eigen::Infinity>() < 2e-7 &&
                  warm.primal_residual < 2e-7 && warm.dual_residual < 2e-7,
              "affine-dot warm reference failed");
        iteration_sum += result.iterations;
        reference_checksum += result.primal.sum();
        samples.push_back(theta);
        solutions.push_back(expected);
    }
    double checksum = 0;
    const Timing setup = measure([&] {
        const PreparedParametricQuadraticProgram prepared(p, options);
        checksum += 1;
    });
    constexpr int repetitions = 3;
    constexpr int warm_repetitions = 12;
    const Timing queries = measure([&] {
        for (int repeat = 0; repeat < repetitions; ++repeat)
            for (const auto& theta : samples) {
                const auto result = solver.solve(theta);
                check(result.status == NumericalStatus::success, "affine-dot timed solve failed");
                checksum += result.primal.sum();
            }
    });
    const Timing warm_queries = measure([&] {
        for (int repeat = 0; repeat < warm_repetitions; ++repeat)
            for (std::size_t k = 0; k < samples.size(); ++k) {
                const auto result = solver.solve(samples[k], solutions[k]);
                check(result.status == NumericalStatus::success && result.iterations == 0,
                      "affine-dot timed warm solve failed");
                checksum += result.primal.sum();
            }
    });
    std::cout << "affine_dot,kind=" << (affine ? "affine" : "constant")
              << ",n=" << n << ",rows=" << rows << ",zero_normal_rows=" << rows - nonzero
              << ",parameter_dim=" << parameters << ",samples=" << samples.size()
              << ",repeats=" << repetitions << ",iterations=" << iteration_sum
              << ",warm_repeats=" << warm_repetitions << ",warm_iterations=0"
              << ",reference_checksum=" << reference_checksum;
    print_time("setup", setup);
    print_time("query_batch", queries);
    print_time("warm_batch", warm_queries);
    std::cout << ",checksum=" << checksum << '\n';
}
void explicit_dot_case(Eigen::Index n, bool parameter_rows) {
    constexpr Eigen::Index parameter_dim = 3;
    const Eigen::Index rows = 2 * n + (parameter_rows ? 2 : 0);
    ParametricQuadraticProgram p{Matrix::Identity(n, n), Vector::Zero(n),
                                 Matrix(n, parameter_dim), Matrix::Zero(rows, n),
                                 Vector::Constant(rows, .5), Matrix::Zero(rows, parameter_dim)};
    p.A.topRows(n).setIdentity();
    p.A.middleRows(n, n) = -Matrix::Identity(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        p.G(i, 0) = .8 * std::cos(.4 * (i + 1));
        p.G(i, 1) = .7 * std::sin(.6 * (i + 1));
        p.G(i, 2) = .3 * std::cos(.9 * (i + 1));
        for (Eigen::Index j = 0; j < parameter_dim; ++j) {
            p.B(i, j) = .025 * std::cos(.31 * (i + 1) * (j + 1));
            p.B(n + i, j) = .025 * std::sin(.23 * (i + 1) * (j + 1));
        }
    }
    if (parameter_rows) {
        // Parameter-only row: theta[0] >= 0, with some queries exactly on it.
        p.b(2 * n) = 0;
        p.B(2 * n, 0) = 1;
        p.b(2 * n + 1) = 1;
        p.B(2 * n + 1, 0) = .1;
        p.B(2 * n + 1, 1) = -.2;
        p.B(2 * n + 1, 2) = .15;
    }
    const ExplicitParametricQuadraticProgram solver(p);
    check(solver.preparation_status() == NumericalStatus::success, "explicit-dot setup failed");
    std::vector<Vector> parameters;
    std::set<std::size_t> visited;
    std::size_t saturated = 0, boundary = 0;
    double reference_checksum = 0;
    for (int k = 0; k < 48; ++k) {
        Vector theta(parameter_dim);
        theta << (k % 8 == 0 ? 0.0 : .15 + .1 * (k % 10)),
                 .8 * std::sin(.41 * k), .7 * std::cos(.29 * k);
        const Vector unconstrained = -p.G * theta;
        const Vector upper = p.b.head(n) + p.B.topRows(n) * theta;
        const Vector lower = -p.b.segment(n, n) - p.B.middleRows(n, n) * theta;
        const Vector expected = unconstrained.cwiseMax(lower).cwiseMin(upper);
        const auto result = solver.evaluate(theta);
        check(result.status == NumericalStatus::success && result.region_index,
              "explicit-dot query failed");
        const Vector slack = p.b + p.B * theta - p.A * result.primal;
        const Vector stationarity = result.primal + p.G * theta + p.A.transpose() * result.multipliers;
        check((result.primal - expected).lpNorm<Eigen::Infinity>() < 2e-8 &&
                  slack.minCoeff() >= -1e-8 && result.multipliers.minCoeff() >= -1e-8 &&
                  stationarity.lpNorm<Eigen::Infinity>() < 1e-8 &&
                  (slack.array() * result.multipliers.array()).abs().maxCoeff() < 1e-8,
              "explicit-dot projection or KKT check failed");
        const auto& region = solver.regions().at(*result.region_index);
        check((region.primal_offset + region.primal_gain * theta - expected)
                      .lpNorm<Eigen::Infinity>() < 2e-8,
              "explicit-dot region law failed");
        if ((unconstrained - expected).cwiseAbs().maxCoeff() > 1e-8) ++saturated;
        if (parameter_rows && theta(0) == 0) ++boundary;
        visited.insert(*result.region_index);
        reference_checksum += result.primal.sum();
        parameters.push_back(theta);
    }
    check(saturated > 0 && visited.size() > 1 && (!parameter_rows || boundary > 0),
          "explicit-dot fixture lacks required query coverage");
    double checksum = 0;
    const Timing setup = measure([&] {
        const ExplicitParametricQuadraticProgram prepared(p);
        checksum += prepared.regions().size();
    });
    constexpr int repetitions = 3;
    const Timing query = measure([&] {
        for (int repeat = 0; repeat < repetitions; ++repeat)
            for (const auto& theta : parameters) {
                const auto result = solver.evaluate(theta);
                check(result.status == NumericalStatus::success && result.region_index,
                      "explicit-dot timed query failed");
                checksum += result.primal.sum();
            }
    });
    std::cout << "explicit_dot,kind=" << (parameter_rows ? "parameter_rows" : "coupled")
              << ",n=" << n << ",rows=" << rows << ",parameter_dim=" << parameter_dim
              << ",samples=" << parameters.size() << ",repeats=" << repetitions
              << ",regions=" << solver.regions().size() << ",visited=" << visited.size()
              << ",active_sets=" << solver.active_sets_examined() << ",saturated=" << saturated
              << ",parameter_boundary=" << boundary << ",reference_checksum=" << reference_checksum;
    print_time("setup", setup);
    print_time("query_batch", query);
    std::cout << ",checksum=" << checksum << '\n';
}
void reporting_case(Eigen::Index n, Eigen::Index horizon) {
    Matrix A = .8 * Matrix::Identity(n, n), B = Matrix::Zero(n, 1);
    B(0, 0) = 1;
    const Matrix Q = Matrix::Identity(n, n), R = Matrix::Ones(1, 1), Qf = 2 * Q;
    const DiscreteStateSpace model{A, B, Q, Matrix::Zero(n, 1), .1};
    const Vector lower = Vector::Constant(1, -std::numeric_limits<double>::infinity());
    const Vector upper = Vector::Constant(1, std::numeric_limits<double>::infinity());
    const LinearMpc online(model, Q, R, Qf, horizon, lower, upper);
    const ExplicitLinearMpc policy(model, Q, R, Qf, horizon, lower, upper);
    check(policy.preparation_status() == NumericalStatus::success, "reporting MPC preparation failed");
    std::vector<double> gains(static_cast<std::size_t>(horizon));
    double P = 2;
    for (Eigen::Index k = horizon; k-- > 0;) {
        gains[static_cast<std::size_t>(k)] = .8 * P / (1 + P);
        P = 1 + .64 * P / (1 + P);
    }
    std::vector<Vector> states;
    std::size_t iterations = 0;
    double reference_checksum = 0;
    for (int sample = 0; sample < 16; ++sample) {
        Vector x(n);
        for (Eigen::Index i = 0; i < n; ++i)
            x(i) = .3 * std::sin(.17 * (i + 1) + .21 * sample);
        const auto a = online.plan(x);
        const auto b = policy.plan(x);
        check(a.status == NumericalStatus::success && b.complete() && b.command,
              "reporting MPC solve failed");
        Vector state = x;
        long double expected_cost = 0;
        for (Eigen::Index k = 0; k < horizon; ++k) {
            const double command = -gains[static_cast<std::size_t>(k)] * state(0);
            check((a.states.col(k) - state).lpNorm<Eigen::Infinity>() < 2e-6 &&
                      (b.states.col(k) - state).lpNorm<Eigen::Infinity>() < 2e-6 &&
                      std::abs(a.inputs(0, k) - command) < 2e-6 &&
                      std::abs(b.inputs(0, k) - command) < 2e-6,
                  "reporting MPC trajectory or command mismatch");
            for (Eigen::Index i = 0; i < n; ++i)
                expected_cost += .5L * static_cast<long double>(state(i)) * state(i);
            expected_cost += .5L * static_cast<long double>(command) * command;
            state *= .8;
            state(0) += command;
        }
        for (Eigen::Index i = 0; i < n; ++i)
            expected_cost += static_cast<long double>(state(i)) * state(i);
        check((a.states.col(horizon) - state).lpNorm<Eigen::Infinity>() < 2e-6 &&
                  (b.states.col(horizon) - state).lpNorm<Eigen::Infinity>() < 2e-6 &&
                  std::abs(a.objective - static_cast<double>(expected_cost)) < 2e-7 &&
                  std::abs(b.objective - static_cast<double>(expected_cost)) < 2e-7 &&
                  std::abs((*b.command)(0) - a.inputs(0, 0)) < 2e-6,
              "reporting MPC terminal state or cost mismatch");
        iterations += a.iterations;
        reference_checksum += a.objective + a.inputs(0, 0);
        states.push_back(x);
    }
    double online_checksum = 0, explicit_checksum = 0, setup_checksum = 0;
    const Timing online_setup = measure([&] {
        const LinearMpc candidate(model, Q, R, Qf, horizon, lower, upper);
        setup_checksum += candidate.horizon();
    });
    const Timing explicit_setup = measure([&] {
        const ExplicitLinearMpc candidate(model, Q, R, Qf, horizon, lower, upper);
        check(candidate.preparation_status() == NumericalStatus::success,
              "reporting MPC timed setup failed");
        setup_checksum += candidate.regions().size();
    });
    constexpr int repetitions = 3;
    const auto online_batch = [&] {
        for (int repeat = 0; repeat < repetitions; ++repeat)
            for (const auto& state : states) {
                const auto result = online.plan(state);
                check(result.status == NumericalStatus::success, "reporting online timed solve failed");
                online_checksum += result.objective + result.inputs(0, 0);
            }
    };
    const auto explicit_batch = [&] {
        for (int repeat = 0; repeat < repetitions; ++repeat)
            for (const auto& state : states) {
                const auto result = policy.plan(state);
                check(result.complete() && result.command, "reporting explicit timed solve failed");
                explicit_checksum += result.objective + (*result.command)(0);
            }
    };
    const auto times = measure_pair(online_batch, explicit_batch, false);
    std::cout << "mpc_reporting,n=" << n << ",m=1,horizon=" << horizon
              << ",samples=" << states.size() << ",repeats=" << repetitions
              << ",regions=" << policy.regions().size() << ",online_iterations=" << iterations
              << ",reference_checksum=" << reference_checksum;
    print_time("online_setup", online_setup);
    print_time("explicit_setup", explicit_setup);
    print_time("online_batch", times.first);
    print_time("explicit_batch", times.second);
    std::cout << ",setup_checksum=" << setup_checksum << ",online_checksum=" << online_checksum
              << ",explicit_checksum=" << explicit_checksum << '\n';
}
void semidefinite_reporting_case(bool cancellation, bool timing_only) {
    Matrix Q = Matrix::Zero(3, 3);
    Vector x(3);
    double expected;
    if (cancellation) {
        // Q = [1,3,0]'[1,3,0] + e3*e3'. The first quadratic is
        // (x0 + 3*x1)^2 = 1 despite cancellation of large finite terms.
        Q << 1, 3, 0, 3, 9, 0, 0, 0, 1;
        x << 3 * 0x1p50 + 1, -0x1p50, 1;
        expected = 1;
    } else {
        Q.diagonal() << 1, 0, 2;
        x << .5, 2, -.25;
        expected = .1875;
    }
    const Matrix Z = Matrix::Zero(3, 3), R = Matrix::Ones(1, 1);
    const DiscreteStateSpace model{Z, Matrix::Zero(3, 1), Matrix::Identity(3, 3),
                                   Matrix::Zero(3, 1), .1};
    const Vector limit = Vector::Ones(1);
    const LinearMpc online(model, Q, R, Z, 1, -limit, limit);
    const ExplicitLinearMpc policy(model, Q, R, Z, 1, -limit, limit);
    const auto a = online.plan(x);
    const auto b = policy.plan(x);
    const bool online_ok = a.status == NumericalStatus::success && a.first_input() &&
                           (*a.first_input())(0) == 0 && a.states.col(1).isZero(0) &&
                           std::abs(a.objective - expected) < 1e-10;
    const bool explicit_ok = b.complete() && b.command && (*b.command)(0) == 0 &&
                             b.states.col(1).isZero(0) && std::abs(b.objective - expected) < 1e-10;
    if (!timing_only) check(online_ok && explicit_ok, "semidefinite MPC reference failed");
    constexpr int repetitions = 128;
    double online_checksum = 0, explicit_checksum = 0;
    std::size_t online_successes = 0, explicit_successes = 0;
    const auto online_batch = [&] {
        for (int i = 0; i < repetitions; ++i) {
            const auto result = online.plan(x);
            if (result.status == NumericalStatus::success && std::isfinite(result.objective)) {
                ++online_successes;
                online_checksum += result.objective;
            }
        }
    };
    const auto explicit_batch = [&] {
        for (int i = 0; i < repetitions; ++i) {
            const auto result = policy.plan(x);
            if (result.complete() && std::isfinite(result.objective)) {
                ++explicit_successes;
                explicit_checksum += result.objective;
            }
        }
    };
    const auto times = measure_pair(online_batch, explicit_batch, false);
    std::cout << "mpc_semidefinite,kind=" << (cancellation ? "near_null" : "ordinary")
              << ",validation=" << (timing_only ? "report" : "enforce")
              << ",n=3,m=1,horizon=1,repeats=" << repetitions << ",expected=" << expected
              << ",online_status=" << static_cast<int>(a.status)
              << ",explicit_status=" << static_cast<int>(b.status)
              << ",online_objective=" << a.objective << ",explicit_objective=" << b.objective
              << ",online_reference_ok=" << online_ok << ",explicit_reference_ok=" << explicit_ok
              << ",online_successes=" << online_successes << ",explicit_successes=" << explicit_successes;
    print_time("online_batch", times.first);
    print_time("explicit_batch", times.second);
    std::cout << ",online_checksum=" << online_checksum << ",explicit_checksum=" << explicit_checksum << '\n';
}
} // namespace
int main(int argc, char** argv) {
    const bool reverse = argc == 2 && std::string_view(argv[1]) == "--reverse";
    const bool region_scaling = argc == 2 && std::string_view(argv[1]) == "--region-scaling";
    const bool tube_rollout = argc == 2 && std::string_view(argv[1]) == "--tube-rollout";
    const bool prepared_scaling = argc == 2 && std::string_view(argv[1]) == "--prepared-scaling";
    const bool support_scaling = argc == 2 && std::string_view(argv[1]) == "--tube-support-scaling";
    const bool affine_dot = argc == 2 && std::string_view(argv[1]) == "--affine-dot";
    const bool explicit_dot = argc == 2 && std::string_view(argv[1]) == "--explicit-dot";
    const bool reporting = argc == 2 && std::string_view(argv[1]) == "--mpc-reporting";
    const bool semidefinite = argc == 2 && std::string_view(argv[1]) == "--mpc-semidefinite";
    const bool semidefinite_timing = argc == 2 && std::string_view(argv[1]) == "--mpc-semidefinite-timing";
    if (argc != 1 && !reverse && !region_scaling && !tube_rollout && !prepared_scaling &&
        !support_scaling && !affine_dot && !explicit_dot && !reporting && !semidefinite &&
        !semidefinite_timing)
        throw std::invalid_argument(
            "Usage: benchmark_tube_linear_mpc [--reverse|--region-scaling|--tube-rollout|--prepared-scaling|--tube-support-scaling|--affine-dot|--explicit-dot|--mpc-reporting|--mpc-semidefinite|--mpc-semidefinite-timing]");
    std::cout << std::scientific << std::setprecision(9);
    if (semidefinite || semidefinite_timing) {
        semidefinite_reporting_case(false, semidefinite_timing);
        semidefinite_reporting_case(true, semidefinite_timing);
        return 0;
    }
    if (reporting) {
        reporting_case(4, 8);
        reporting_case(16, 32);
        return 0;
    }
    if (explicit_dot) {
        for (Eigen::Index n : {3, 5}) {
            explicit_dot_case(n, false);
            explicit_dot_case(n, true);
        }
        return 0;
    }
    if (affine_dot) {
        for (bool affine : {false, true}) {
            affine_dot_case(8, 64, 16, affine);
            affine_dot_case(32, 256, 64, affine);
        }
        return 0;
    }
    if (support_scaling) {
        for (Eigen::Index n : {16, 64}) {
            support_scaling_case(n, false);
            support_scaling_case(n, true);
        }
        return 0;
    }
    if (prepared_scaling) {
        for (Eigen::Index n : {8, 32, 64}) {
            prepared_scaling_case(n, true);
            prepared_scaling_case(n, false);
        }
        prepared_scaling_case(32, true, true);
        return 0;
    }
    if (tube_rollout) {
        for (Eigen::Index n : {16, 64})
            rollout_case(n);
        return 0;
    }
    if (region_scaling) {
        for (Eigen::Index n : {4, 5, 6}) {
            region_scaling_case(n, false);
            region_scaling_case(n, true);
        }
        return 0;
    }
    for (Eigen::Index n : {2, 3})
        qp_case(n, reverse);
    for (Eigen::Index horizon : {1, 2, 3})
        tube_case(horizon, reverse);
    coupled_tube_case(reverse);
}

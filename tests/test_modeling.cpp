#include <control_library/analysis.hpp>

#include "frequency_response_fixture.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace control_library;
namespace {
void check(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const std::string& message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
          message + ": got " + std::to_string(actual) + ", expected " + std::to_string(expected));
}
void throws_invalid(const std::function<void()>& f, const std::string& message) {
    bool threw = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, message);
}

NonlinearContinuousSystem exponential_system() {
    NonlinearContinuousSystem s;
    s.state_dimension = 1;
    s.input_dimension = 0;
    s.output_dimension = 0;
    s.f = [](const Vector& x, const Vector&) { return x; };
    return s;
}
void test_integrator_and_zoh() {
    ContinuousStateSpace m;
    m.A = Matrix::Zero(1, 1);
    m.B = Matrix::Ones(1, 1);
    m.C = Matrix::Ones(1, 1);
    m.D = Matrix::Zero(1, 1);
    const auto d = discretize_zoh(m, 0.2);
    near(d.A(0, 0), 1, 1e-14, "integrator Ad");
    near(d.B(0, 0), 0.2, 1e-14, "integrator Bd");
    Vector x(1), u(1);
    x << 2;
    u << 3;
    near(step(d, x, u)[0], 2.6, 1e-13, "discrete state update");
    check(d.sample_time == 0.2, "ZOH records the sampling interval");
}
void test_nonlinear_derivative_and_offsets() {
    NonlinearContinuousSystem s;
    s.state_dimension = 1;
    s.input_dimension = 1;
    s.output_dimension = 1;
    s.f = [](const Vector& x, const Vector& u) {
        Vector v(1);
        v[0] = x[0] * x[0] + 3 * u[0];
        return v;
    };
    s.h = [](const Vector& x, const Vector& u) {
        Vector v(1);
        v[0] = x[0] + 2 * u[0];
        return v;
    };
    OperatingPoint p;
    p.state = Vector::Constant(1, 2);
    p.input = Vector::Constant(1, 1);
    const auto lin = linearize(s, p);
    near(lin.model.A(0, 0), 4, 1e-7, "state Jacobian");
    near(lin.model.B(0, 0), 3, 1e-7, "input Jacobian");
    near(lin.model.C(0, 0), 1, 1e-7, "output state Jacobian");
    near(lin.model.D(0, 0), 2, 1e-7, "output input Jacobian");
    near(lin.state_drift[0], 7, 1e-14, "non-equilibrium state drift retained");
    near(lin.output_offset[0], 4, 1e-14, "non-equilibrium output offset retained");
    Vector dx(1), du(1);
    dx << 1e-3;
    du << -2e-3;
    Vector xp = p.state + dx, up = p.input + du;
    near(s.f(xp, up)[0],
         lin.state_drift[0] + (lin.model.A * dx + lin.model.B * du)[0] + dx[0] * dx[0], 1e-10,
         "affine state reconstruction away from equilibrium");
    near(s.h(xp, up)[0], lin.output_offset[0] + (lin.model.C * dx + lin.model.D * du)[0], 1e-12,
         "affine output reconstruction away from equilibrium");
    p.output = Vector::Constant(1, 5);
    const auto supplied = linearize(s, p);
    near(supplied.output_offset[0], 5, 0, "caller-supplied operating output is retained");

    NonlinearContinuousSystem coupled;
    coupled.state_dimension = 2;
    coupled.input_dimension = 2;
    coupled.output_dimension = 2;
    coupled.f = [](const Vector& x, const Vector& u) {
        return (Vector(2) << x[0] * x[0] + 2.0 * x[1] + u[0] * u[1],
                std::sin(x[1]) + x[0] * u[1]).finished();
    };
    coupled.h = [](const Vector& x, const Vector& u) {
        return (Vector(2) << x[0] * x[1] + u[0], x[1] * x[1] + u[0] * u[1]).finished();
    };
    OperatingPoint coupled_point;
    coupled_point.state = (Vector(2) << 0.4, -0.3).finished();
    coupled_point.input = (Vector(2) << 0.2, 0.5).finished();
    const auto coupled_linearization = linearize(coupled, coupled_point);
    Matrix expected_A(2, 2), expected_B(2, 2), expected_C(2, 2), expected_D(2, 2);
    expected_A << 0.8, 2.0, 0.5, std::cos(-0.3);
    expected_B << 0.5, 0.2, 0.0, 0.4;
    expected_C << -0.3, 0.4, 0.0, -0.6;
    expected_D << 1.0, 0.0, 0.5, 0.2;
    check((coupled_linearization.model.A - expected_A).norm() < 2e-7 &&
              (coupled_linearization.model.B - expected_B).norm() < 2e-7 &&
              (coupled_linearization.model.C - expected_C).norm() < 2e-7 &&
              (coupled_linearization.model.D - expected_D).norm() < 2e-7,
          "Reusable state and input perturbations produce every coupled Jacobian column");

    OperatingPoint unforced_point;
    unforced_point.state = Vector::Constant(1, 0.5);
    unforced_point.input = Vector::Zero(0);
    const auto unforced = linearize(exponential_system(), unforced_point);
    near(unforced.model.A(0, 0), 1.0, 1e-10, "unforced finite-difference state Jacobian");
    check(unforced.model.B.rows() == 1 && unforced.model.B.cols() == 0 &&
              unforced.model.C.rows() == 0 && unforced.model.C.cols() == 1 &&
              unforced.model.D.rows() == 0 && unforced.model.D.cols() == 0,
          "Unforced zero-output linearization retains shaped empty blocks");
}

void test_nonlinear_derivative_range() {
    using Probe = std::tuple<char, double, double>;
    std::vector<Probe> probes;
    NonlinearContinuousSystem model;
    model.state_dimension = model.input_dimension = model.output_dimension = 1;
    model.f = [&](const Vector& x, const Vector& u) {
        probes.emplace_back('f', x(0), u(0));
        return x;
    };
    model.h = [&](const Vector& x, const Vector& u) {
        probes.emplace_back('h', x(0), u(0));
        return u;
    };
    const OperatingPoint point{Vector::Ones(1), Vector::Ones(1), Vector::Constant(1, 7.0)};
    const double upper = 1.0 + 0x1p-52, lower = 1.0 - 0x1p-53;
    const std::vector<Probe> expected{
        {'f', 1.0, 1.0}, {'h', 1.0, 1.0}, {'f', upper, 1.0}, {'f', lower, 1.0},
        {'h', upper, 1.0}, {'h', lower, 1.0}, {'f', 1.0, upper}, {'f', 1.0, lower},
        {'h', 1.0, upper}, {'h', 1.0, lower},
    };
    // The first step rounds one endpoint to the base point. The second gives
    // the same asymmetric endpoints directly, with a different nominal width.
    for (double step : {0x1p-53, 0x1.4p-53}) {
        probes.clear();
        const auto result = linearize(model, point, step);
        check(result.model.A(0, 0) == 1.0 && result.model.B.isZero(0.0) &&
                  result.model.C.isZero(0.0) && result.model.D(0, 0) == 1.0,
              "Use actual probe spacing in every autonomous Jacobian block");
        check(probes == expected && result.state_drift(0) == 1.0 &&
                  result.output_offset(0) == 7.0,
              "Autonomous linearization preserves probe order and output offset");
    }

    model.f = [](const Vector& x, const Vector& u) -> Vector { return x - u; };
    model.h = [](const Vector& x, const Vector& u) -> Vector { return 0x1p-1022 * (x + u); };
    const OperatingPoint zero{Vector::Zero(1), Vector::Zero(1), {}};
    const auto wide = linearize(model, zero, 0x1p1023);
    check(wide.model.A(0, 0) == 1.0 && wide.model.B(0, 0) == -1.0 &&
              wide.model.C(0, 0) == 0x1p-1022 && wide.model.D(0, 0) == 0x1p-1022,
          "Autonomous linearization accepts wide finite probes and derivatives");

    int calls = 0;
    auto invalid = exponential_system();
    invalid.f = [&](const Vector& x, const Vector&) {
        ++calls;
        return x;
    };
    const double limit = std::numeric_limits<double>::max();
    throws_invalid([&] { (void)linearize(invalid, {Vector::Constant(1, limit), {}, {}}); },
                   "Nonfinite perturbed state must be rejected");
    check(calls == 1, "Autonomous derivative rejects nonfinite coordinates before probing");

    invalid.f = [limit](const Vector& x, const Vector&) {
        return Vector::Constant(1, std::copysign(limit, x(0)));
    };
    throws_invalid([&] { (void)linearize(invalid, {Vector::Zero(1), {}, {}}, 0.75); },
                   "Autonomous derivative must not return a nonfinite matrix");
}

void test_fixed_and_adaptive_integration() {
    const auto s = exponential_system();
    Vector x(1), u(0);
    x << 1;
    const auto fixed = integrate_rk4(s, x, u, 0, 1, 0.05);
    check(fixed.complete(), "fixed RK4 completes");
    near(fixed.state[0], std::exp(1.0), 2e-7, "fixed RK4 exponential trajectory");
    const auto coarse = integrate_rk4(s, x, u, 0, 1, 0.2),
               medium = integrate_rk4(s, x, u, 0, 1, 0.1),
               fine = integrate_rk4(s, x, u, 0, 1, 0.05);
    const double ec = std::abs(coarse.state[0] - std::exp(1.0)),
                 em = std::abs(medium.state[0] - std::exp(1.0)),
                 ef = std::abs(fine.state[0] - std::exp(1.0));
    const double order1 = std::log2(ec / em), order2 = std::log2(em / ef);
    check(order1 > 3.7 && order1 < 4.3, "RK4 observed order for 0.2-to-0.1 refinement");
    check(order2 > 3.7 && order2 < 4.3, "RK4 observed order for 0.1-to-0.05 refinement");

    ODEIntegrationOptions o;
    o.absolute_tolerance = 1e-9;
    o.relative_tolerance = 1e-9;
    const auto adaptive = integrate_adaptive_rk(s, x, u, 0, 1, o);
    check(adaptive.complete(), "adaptive RK completes at standard tolerance");
    near(adaptive.state[0], std::exp(1.0), 1e-8, "adaptive RK exponential trajectory");
    o.absolute_tolerance = 1e-12;
    o.relative_tolerance = 1e-12;
    const auto tight = integrate_adaptive_rk(s, x, u, 0, 1, o);
    check(tight.complete(), "adaptive RK completes at tighter tolerance");
    check(tight.accepted_steps >= adaptive.accepted_steps,
          "tighter tolerance does not reduce accepted work on this fixture");
    check(std::abs(tight.state[0] - std::exp(1.0)) <=
              std::abs(adaptive.state[0] - std::exp(1.0)) + 1e-14,
          "tighter tolerance does not worsen fixture error");

    o.maximum_steps = 1;
    const auto limited = integrate_adaptive_rk(s, x, u, 0, 1, o);
    check(limited.status == NumericalStatus::max_iterations,
          "adaptive maximum-step exhaustion status");
    check(limited.reached_time < 1 && limited.state.size() == 1,
          "step exhaustion returns usable partial state and time");
    ODEIntegrationOptions impossible;
    impossible.absolute_tolerance = 1e-30;
    impossible.relative_tolerance = 0;
    impossible.initial_step = 0.1;
    impossible.minimum_step = 0.1;
    impossible.maximum_step = 0.1;
    const auto floor = integrate_adaptive_rk(s, x, u, 0, 1, impossible);
    check(floor.status == NumericalStatus::numerical_failure,
          "adaptive minimum-step exhaustion status");
    check(floor.accepted_steps == 0 && floor.rejected_steps == 1 && floor.reached_time == 0,
          "minimum-step failure preserves the last accepted state");
    const auto backward = integrate_rk4(s, Vector::Constant(1, std::exp(1.0)), u, 1, 0, 0.02);
    check(backward.complete(), "fixed RK4 supports backward integration");
    near(backward.state[0], 1, 3e-7, "backward RK4 result");

    ContinuousStateSpace coupled_linear;
    coupled_linear.A = (Matrix(2, 2) << -1.0, 0.2, 0.0, -2.0).finished();
    coupled_linear.B = (Matrix(2, 1) << 0.3, -0.1).finished();
    coupled_linear.C = Matrix::Zero(0, 2);
    coupled_linear.D = Matrix::Zero(0, 1);
    NonlinearContinuousSystem coupled;
    coupled.state_dimension = 2;
    coupled.input_dimension = 1;
    coupled.output_dimension = 0;
    coupled.f = [A = coupled_linear.A, B = coupled_linear.B](const Vector& state,
                                                             const Vector& input) {
        Vector derivative = A * state;
        derivative.noalias() += B * input;
        return derivative;
    };
    const Vector coupled_state = (Vector(2) << 0.4, -0.7).finished();
    const Vector coupled_input = Vector::Constant(1, 0.3);
    const auto exact_step = discretize_zoh(coupled_linear, 0.05);
    const Vector exact_state = exact_step.A * coupled_state + exact_step.B * coupled_input;
    const Vector rk4_state = rk4_step(coupled, coupled_state, coupled_input, 0.05);
    near(rk4_state[0], exact_state[0], 1e-7, "Coupled RK4 first state versus exact ZOH");
    near(rk4_state[1], exact_state[1], 1e-7, "Coupled RK4 second state versus exact ZOH");
    throws_invalid([&] { (void)integrate_adaptive_rk(s, x, u, 0, 1, ODEIntegrationOptions{0.0}); },
                   "invalid adaptive tolerance is rejected");
}
void test_autonomous_time_origin() {
    auto s = exponential_system();
    // Bound the callback count: an absorbed step must not hang this regression.
    int calls = 0;
    s.f = [&](const Vector&, const Vector&) {
        check(++calls <= 100, "solver stalled at a large time origin");
        return Vector::Ones(1);
    };
    const Vector x = Vector::Zero(1), u(0);
    const double t0 = 1e16;
    for (double duration : {4.0, -4.0}) {
        for (double h : {0.25, 1.5}) {
            calls = 0;
            const auto fixed = integrate_rk4(s, x, u, t0, t0 + duration, h);
            check(fixed.complete() && fixed.reached_time == t0 + duration,
                  "fixed RK4 reaches endpoint at large origin");
            near(fixed.state[0], duration, 1e-13, "fixed RK4 integrates elapsed time");

            calls = 0;
            ODEIntegrationOptions options;
            options.initial_step = h;
            const auto adaptive = integrate_adaptive_rk(s, x, u, t0, t0 + duration, options);
            check(adaptive.complete() && adaptive.reached_time == t0 + duration,
                  "adaptive RK reaches endpoint at large origin");
            near(adaptive.state[0], duration, 1e-13, "adaptive RK integrates elapsed time");
        }
    }
    const auto stalled = integrate_rk4(s, x, u, 0, 1, 1e-30);
    check(stalled.status == NumericalStatus::numerical_failure && stalled.accepted_steps == 0 &&
              stalled.reached_time == 0 && stalled.state[0] == 0,
          "unresolvable fixed interval fails without advancing the state");
    ODEIntegrationOptions inconsistent;
    inconsistent.minimum_step = 0.1;
    inconsistent.maximum_step = 0.01;
    throws_invalid([&] { (void)integrate_adaptive_rk(s, x, u, 0, 1, inconsistent); },
                   "adaptive step bounds must be consistent");
}
void test_nonlinear_discrete_step() {
    NonlinearDiscreteSystem s;
    s.state_dimension = 2;
    s.input_dimension = 1;
    s.output_dimension = 1;
    s.sample_time = 0.1;
    s.g = [dt = s.sample_time](const Vector& x, const Vector& u) {
        Vector y(2);
        y << x[0] + dt * u[0], x[1] - u[0];
        return y;
    };
    s.h = [](const Vector& x, const Vector& u) {
        Vector y(1);
        y << x[0] + 2 * x[1] + u[0];
        return y;
    };
    Vector x(2), u(1);
    x << 1, 3;
    u << 2;
    const Vector next = step(s, x, u), y = output(s, x, u);
    near(next[0], 1.2, 1e-14, "nonlinear discrete state input dependence");
    near(next[1], 1, 1e-14, "nonlinear discrete second state update");
    near(y[0], 9, 1e-14, "nonlinear discrete output uses state and input");
    throws_invalid(
        [&] {
            Vector wrong = Vector::Zero(1);
            (void)step(s, wrong, u);
        },
        "nonlinear discrete state shape validation");
    throws_invalid(
        [&] {
            Vector wrong = Vector::Zero(2);
            (void)output(s, x, wrong);
        },
        "nonlinear discrete input shape validation");
}
void test_analysis_and_frequency() {
    ContinuousStateSpace m;
    m.A = Matrix::Zero(2, 2);
    m.A(0, 0) = -1;
    m.A(1, 1) = -2;
    m.B = Matrix::Ones(2, 1);
    m.C = Matrix::Identity(2, 2);
    m.D = Matrix::Zero(2, 1);
    check(controllability_rank(m).rank == 2, "stable continuous realization controllability");
    check(observability_rank(m).rank == 2, "stable continuous realization observability");
    m.B(1, 0) = 0;
    check(controllability_rank(m).rank == 1, "nonminimal continuous realization rank");

    ContinuousStateSpace scalar;
    scalar.A = Matrix::Constant(1, 1, -1);
    scalar.B = Matrix::Constant(1, 1, 2);
    scalar.C = Matrix::Constant(1, 1, 3);
    scalar.D = Matrix::Constant(1, 1, 0.5);
    const auto g0 = frequency_response(scalar, 0), g1 = frequency_response(scalar, 1);
    near(g0(0, 0).real(), 6.5, 1e-13, "continuous DC frequency response");
    near(g0(0, 0).imag(), 0, 1e-13, "continuous DC imaginary response");
    near(g1(0, 0).real(), 3.5, 1e-13, "continuous response real part at one radian per second");
    near(g1(0, 0).imag(), -3, 1e-13, "continuous response imaginary part at one radian per second");
    const auto discrete = discretize_zoh(scalar, 0.2);
    const auto gd0 = frequency_response(discrete, 0);
    near(gd0(0, 0).real(), 6.5, 2e-13, "stable discrete DC response matches held continuous plant");
    const auto gdpi = frequency_response(discrete, 3.14159265358979323846 / discrete.sample_time);
    const double ad = std::exp(-0.2), bd = 2 * (1 - ad);
    const Complex expected = 3.0 * bd / Complex(-1 - ad, 0) + Complex(0.5, 0);
    near(gdpi(0, 0).real(), expected.real(), 1e-12, "discrete Nyquist response real part");
    near(gdpi(0, 0).imag(), expected.imag(), 1e-12, "discrete Nyquist response imaginary part");

    ContinuousStateSpace unstable = scalar;
    unstable.A(0, 0) = 1;
    near(frequency_response(unstable, 0)(0, 0).real(), -5.5, 1e-13,
         "unstable continuous system response away from its pole");
    DiscreteStateSpace unstable_d;
    unstable_d.A = Matrix::Constant(1, 1, 1.5);
    unstable_d.B = Matrix::Ones(1, 1);
    unstable_d.C = Matrix::Ones(1, 1);
    unstable_d.D = Matrix::Zero(1, 1);
    unstable_d.sample_time = 0.2;
    near(frequency_response(unstable_d, 0)(0, 0).real(), -2, 1e-13,
         "unstable discrete system DC response");
    throws_invalid(
        [&] { (void)frequency_response(scalar, std::numeric_limits<double>::quiet_NaN()); },
        "nonfinite frequency is rejected");
}
void test_rank_boundaries_and_blocks() {
    const ContinuousStateSpace m{Matrix::Identity(2, 2), Matrix(2, 0), Matrix(0, 2), Matrix(0, 0)};
    const DiscreteStateSpace d{m.A, m.B, m.C, m.D, 1.0};
    for (auto r : {controllability_rank(m), controllability_rank(d)}) {
        check(r.rank == 0 && r.rows == 2 && r.columns == 0 && r.tolerance == 0,
              "no-input controllability rank and shape");
    }
    for (auto r : {observability_rank(m), observability_rank(d)}) {
        check(r.rank == 0 && r.rows == 0 && r.columns == 2 && r.tolerance == 0,
              "no-output observability rank and shape");
    }
    check(numerical_rank(Matrix(0, 0)).rank == 0, "empty matrix has zero rank");
    using Limits = std::numeric_limits<double>;
    throws_invalid([&] { (void)numerical_rank(Matrix(0, 0), -Limits::infinity()); },
                   "invalid relative tolerance rejected even for empty matrices");
    Matrix bad = Matrix::Identity(3, 3);
    bad(1, 0) = Limits::quiet_NaN();
    throws_invalid([&] { (void)numerical_rank(bad); }, "reject nonfinite rank input");

    // Singular values are 2e308 (unrepresentable) and zero; the default
    // absolute tolerance, however, is representable.
    const auto large = numerical_rank(Matrix::Constant(2, 2, 1e308));
    check(large.rank == 1, "overflowing largest singular value must not erase the rank");
    near(large.tolerance / (4 * Limits::epsilon() * 1e308), 1.0, 1e-14,
         "rank tolerance reported in original units");
    const auto tiny = numerical_rank(Matrix::Constant(1, 1, Limits::denorm_min()), 0.75);
    check(tiny.rank == 1, "compare before subnormal tolerance rounding");

    ContinuousStateSpace blocks;
    blocks.A = Matrix::Zero(3, 3);
    blocks.A.diagonal() << 1, 2, 3;
    blocks.B = Matrix::Ones(3, 2);
    blocks.C = blocks.B.transpose();
    blocks.D = Matrix::Zero(2, 2);
    Matrix expected(3, 6);
    expected << 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 4, 4, 1, 1, 3, 3, 9, 9;
    check(controllability_matrix(blocks) == expected, "MIMO controllability block order");
    check(observability_matrix(blocks) == expected.transpose(), "MIMO observability block order");
}
void test_frequency_overflow() {
    const ContinuousStateSpace m{-Matrix::Identity(1, 1), Matrix::Constant(1, 1, 1e308),
                                 Matrix::Constant(1, 1, 2.0), Matrix::Zero(1, 1)};
    const DiscreteStateSpace d{m.A, m.B, m.C, m.D, 2.0};
    bool overflow = false;
    try {
        (void)frequency_response(m, 0.0);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "unrepresentable response is not a successful result");
    overflow = false;
    try {
        (void)frequency_response(d, 1e308);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "reject unrepresentable angular frequency times sample time");
    overflow = false;
    try {
        (void)frequency_response(m, Vector::Zero(1));
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "MIMO batch reports unrepresentable response values");
    overflow = false;
    try {
        (void)frequency_response(d, Vector::Constant(1, 1e308));
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "discrete batch rejects unrepresentable frequency angles");
}
void test_nonnormal_mimo_frequency_response_and_resonance() {
    ContinuousStateSpace model;
    model.A = (Matrix(2, 2) << -1.0, 0.6, 0.0, -2.0).finished();
    model.B = (Matrix(2, 2) << 1.0, -0.5, 0.2, 0.7).finished();
    model.C = (Matrix(2, 2) << 0.8, -0.4, 0.3, 1.1).finished();
    model.D = (Matrix(2, 2) << 0.05, -0.02, 0.1, 0.03).finished();
    constexpr double frequency = 0.3;
    const Complex point(0.0, frequency);
    ComplexMatrix solved_states(2, 2);
    for (Eigen::Index input = 0; input < model.B.cols(); ++input) {
        solved_states(1, input) = model.B(1, input) / (point + 2.0);
        solved_states(0, input) =
            (model.B(0, input) + 0.6 * solved_states(1, input)) / (point + 1.0);
    }
    const ComplexMatrix expected = model.C.cast<Complex>() * solved_states + model.D.cast<Complex>();
    const ComplexMatrix actual = frequency_response(model, frequency);
    check((actual - expected).stableNorm() < 2e-14 * std::max(1.0, expected.stableNorm()),
          "nonnormal MIMO response agrees with an independent triangular solve");

    Vector frequencies(4);
    frequencies << -0.8, 0.0, frequency, 1.1;
    const auto batch = frequency_response(model, frequencies);
    check(batch.size() == 4, "continuous response batch preserves its sample count");
    for (Eigen::Index index = 0; index < frequencies.size(); ++index) {
        const Complex spectral_point(0.0, frequencies(index));
        ComplexMatrix reference_states(2, 2);
        for (Eigen::Index input = 0; input < model.B.cols(); ++input) {
            reference_states(1, input) = model.B(1, input) / (spectral_point + 2.0);
            reference_states(0, input) =
                (model.B(0, input) + 0.6 * reference_states(1, input)) /
                (spectral_point + 1.0);
        }
        const ComplexMatrix reference =
            model.C.cast<Complex>() * reference_states + model.D.cast<Complex>();
        check((batch[static_cast<std::size_t>(index)] - reference).stableNorm() <
                  2e-14 * std::max(1.0, reference.stableNorm()),
              "continuous response batch agrees with independent MIMO solves");
        check((batch[static_cast<std::size_t>(index)] -
               frequency_response(model, frequencies(index)))
                      .stableNorm() < 2e-14,
              "continuous response batch agrees with scalar calls");
    }
    check(frequency_response(model, Vector(0)).empty(),
          "empty frequency batch returns no response matrices");

    const DiscreteStateSpace sampled = discretize_zoh(model, 0.2);
    Vector discrete_frequencies(3);
    discrete_frequencies << 0.0, 3.14159265358979323846 / sampled.sample_time,
        2.0 * 3.14159265358979323846 / sampled.sample_time;
    const auto discrete_batch = frequency_response(sampled, discrete_frequencies);
    check(discrete_batch.size() == 3, "discrete response batch preserves its sample count");
    for (Eigen::Index index = 0; index < discrete_frequencies.size(); ++index)
        check((discrete_batch[static_cast<std::size_t>(index)] -
               frequency_response(sampled, discrete_frequencies(index)))
                      .stableNorm() < 2e-14,
              "discrete response batch agrees with scalar periodic evaluation");

    const ContinuousStateSpace singular{Matrix::Zero(1, 1), Matrix::Ones(1, 1),
                                        Matrix::Ones(1, 1), Matrix::Zero(1, 1)};
    bool rejected = false;
    try {
        (void)frequency_response(singular, 0.0);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "an exactly singular frequency shift is rejected");
    rejected = false;
    try {
        (void)frequency_response(singular, Vector::Zero(1));
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "a singular shift rejects the complete batch");

    Vector invalid_frequency(1);
    invalid_frequency(0) = std::numeric_limits<double>::quiet_NaN();
    throws_invalid([&] { (void)frequency_response(model, invalid_frequency); },
                   "a non-finite batch frequency is rejected");

    const ContinuousStateSpace near_resonance{Matrix::Constant(1, 1, -1e-14),
                                               Matrix::Ones(1, 1), Matrix::Ones(1, 1),
                                               Matrix::Zero(1, 1)};
    const Complex near_response = frequency_response(near_resonance, 0.0)(0, 0);
    check(std::isfinite(near_response.real()) && std::isfinite(near_response.imag()) &&
              std::abs(near_response - Complex(1e14, 0.0)) < 0.2,
          "a finite near-resonance response remains evaluable");
    const auto near_batch = frequency_response(near_resonance, Vector::Zero(1));
    check(near_batch.size() == 1 &&
              std::abs(near_batch.front()(0, 0) - Complex(1e14, 0.0)) < 0.2,
          "a finite near-resonance batch response remains evaluable");

    constexpr double damping = 1e-8;
    constexpr double natural_frequency = 2.3;
    ContinuousStateSpace oscillator;
    oscillator.A = (Matrix(2, 2) << -damping, -natural_frequency,
                    natural_frequency, -damping).finished();
    oscillator.B = Matrix::Identity(2, 2);
    oscillator.C = Matrix::Identity(2, 2);
    oscillator.D = Matrix::Zero(2, 2);
    Vector resonance_frequencies(5);
    resonance_frequencies << natural_frequency - 10.0 * damping,
        natural_frequency - damping, natural_frequency, natural_frequency + damping,
        natural_frequency + 10.0 * damping;
    const auto resonance_batch = frequency_response(oscillator, resonance_frequencies);
    check(resonance_batch.size() == 5, "lightly damped resonance batch has the requested size");
    for (Eigen::Index index = 0; index < resonance_frequencies.size(); ++index) {
        const Complex diagonal(damping, resonance_frequencies(index));
        const Complex determinant = diagonal * diagonal + natural_frequency * natural_frequency;
        ComplexMatrix exact_inverse(2, 2);
        exact_inverse << diagonal / determinant, -natural_frequency / determinant,
            natural_frequency / determinant, diagonal / determinant;
        const auto& computed = resonance_batch[static_cast<std::size_t>(index)];
        const double forward_error =
            (computed - exact_inverse).stableNorm() / exact_inverse.stableNorm();
        ComplexMatrix shifted(2, 2);
        shifted << diagonal, natural_frequency, -natural_frequency, diagonal;
        const double scaled_residual = (shifted * computed - ComplexMatrix::Identity(2, 2)).stableNorm() /
                                       (shifted.stableNorm() * computed.stableNorm() + std::sqrt(2.0));
        check(forward_error < 2e-8, "near-resonance forward error stays within its scale-aware bound");
        check(scaled_residual < 2e-14,
              "near-resonance solve retains a small independently scaled residual");
    }
}
void test_dense_frequency_response_batches() {
    constexpr double damping = 0x1p-16;
    constexpr double half_pi = 1.57079632679489661923;
    for (bool discrete : {false, true}) {
        const auto fixture = test_support::resonant_response_fixture(16, 3, 5, damping, discrete);
        Vector frequencies(32);
        for (Eigen::Index i = 0; i < frequencies.size(); ++i) {
            const double center = discrete ? half_pi : fixture.imaginary_part((7 * i) % 8);
            const double angle = (i % 2 == 0 ? 1.0 : -1.0) * (center + ((i % 3) - 1) * damping);
            frequencies(i) = discrete ? angle / fixture.sample_time : angle;
        }
        frequencies(23) = frequencies(3);
        const ContinuousStateSpace continuous{fixture.state, fixture.input, fixture.output, fixture.direct};
        const DiscreteStateSpace sampled{fixture.state, fixture.input, fixture.output, fixture.direct,
                                        fixture.sample_time};
        const auto batch = discrete ? frequency_response(sampled, frequencies)
                                    : frequency_response(continuous, frequencies);
        check(batch.size() == 32, "Dense batch preserves the number of requested frequencies");
        for (Eigen::Index i = 0; i < frequencies.size(); ++i) {
            const Complex point = discrete ? std::exp(Complex(0.0, frequencies(i) * fixture.sample_time))
                                           : Complex(0.0, frequencies(i));
            const auto reference = test_support::resonant_response_reference(fixture, point);
            const auto& result = batch[static_cast<std::size_t>(i)];
            check(result.rows() == 5 && result.cols() == 3 &&
                      (result - reference).stableNorm() < 2e-8 * reference.stableNorm(),
                  "Dense batch matches the rectangular modal resonance response in input order");
        }
        check(batch[23].isApprox(batch[3], 0.0), "Repeated frequencies give identical responses");
    }

    const auto near_pole = test_support::resonant_response_fixture(16, 2, 3, 0x1p-38, false);
    const ContinuousStateSpace damped{near_pole.state, near_pole.input, near_pole.output, near_pole.direct};
    Vector mixed = Vector::LinSpaced(20, 0.2, 0.9);
    mixed(7) = near_pole.imaginary_part(0);
    const auto stable = frequency_response(damped, mixed);
    check(stable[7].isApprox(frequency_response(damped, mixed(7)), 0.0),
          "A very near-resonant batch shift uses the original-coordinate solve");

    const auto pole = test_support::resonant_response_fixture(16, 2, 3, 0.0, false);
    const ContinuousStateSpace singular{pole.state, pole.input, pole.output, pole.direct};
    mixed(7) = pole.imaginary_part(0);
    bool singular_rejected = false;
    try {
        (void)frequency_response(singular, mixed);
    } catch (const std::runtime_error&) {
        singular_rejected = true;
    }
    check(singular_rejected, "A singular shift rejects a long batch with nonempty ports");
    const ContinuousStateSpace empty_ports{pole.state, Matrix(16, 0), Matrix(0, 16), Matrix(0, 0)};
    const auto empty_responses = frequency_response(empty_ports, Vector::LinSpaced(20, 0.2, 0.9).eval());
    check(empty_responses.size() == 20 && empty_responses.front().rows() == 0 &&
              empty_responses.front().cols() == 0,
          "Valid long batches preserve empty input and output ports");
    singular_rejected = false;
    try {
        (void)frequency_response(empty_ports, mixed);
    } catch (const std::runtime_error&) {
        singular_rejected = true;
    }
    check(singular_rejected, "Empty ports still detect a singular shift");

    const DiscreteStateSpace unit_pole{Matrix::Identity(16, 16), pole.input, pole.output, pole.direct, 2.0};
    mixed(0) = 0.0;
    mixed(19) = 1e308;
    bool invalid_angle = false;
    try {
        (void)frequency_response(unit_pole, mixed);
    } catch (const std::overflow_error&) {
        invalid_angle = true;
    }
    check(invalid_angle, "All discrete angles are validated before the first shifted solve");
}

void test_validation() {
    throws_invalid(
        [] {
            ContinuousStateSpace m;
            m.A = Matrix::Zero(1, 2);
            validate(m);
        },
        "nonsquare A is rejected");
    throws_invalid(
        [] {
            ContinuousStateSpace m;
            m.A = Matrix::Zero(1, 1);
            m.B = Matrix::Zero(1, 0);
            m.C = Matrix::Zero(0, 1);
            m.D = Matrix::Zero(0, 0);
            (void)discretize_zoh(m, 0);
        },
        "nonpositive sample time is rejected");
}
} // namespace
int main() {
    try {
        test_integrator_and_zoh();
        test_nonlinear_derivative_and_offsets();
        test_nonlinear_derivative_range();
        test_fixed_and_adaptive_integration();
        test_autonomous_time_origin();
        test_nonlinear_discrete_step();
        test_analysis_and_frequency();
        test_rank_boundaries_and_blocks();
        test_frequency_overflow();
        test_nonnormal_mimo_frequency_response_and_resonance();
        test_dense_frequency_response_batches();
        test_validation();
    } catch (const std::exception& e) {
        std::cerr << "modeling test failure: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

#include <control_library/analysis.hpp>
#include <control_library/simulation.hpp>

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
void test_linear_discrete_step_range() {
    const auto model = [](const Matrix& a, const Matrix& b) {
        return DiscreteStateSpace{a, b, Matrix(0, a.rows()), Matrix(0, b.cols()), 1.0};
    };
    const auto scalar = [](double x) { return Vector::Constant(1, x); };
    const double h = 0x1p600;
    const double top = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    Matrix a(1, 1), b(1, 2);
    a << h;
    b << -h, 1.0;
    Vector u(2);
    u << h, 2.0;
    check(step(model(a, b), scalar(h), u)(0) == 2.0,
          "Opposite out-of-range predictor and input terms preserve the physical sum");

    Matrix a2(2, 2);
    a2 << 0x1p800, -0x1p800, 0.0, 1.0;
    const Vector x2 = Vector::Constant(2, 0x1p400);
    Vector expected2(2);
    expected2 << 0.0, x2(1);
    check(step(model(a2, Matrix(2, 0)), x2, Vector()) == expected2,
          "Out-of-range products cancel in one row while the finite row is unchanged");

    Matrix a3 = Matrix::Identity(3, 3);
    a3.row(0) << h, 1.0, -h;
    Vector x3(3), expected3(3);
    x3 << h, 3.0, h;
    expected3 << 3.0, 3.0, h;
    check(step(model(a3, Matrix(3, 0)), x3, Vector()) == expected3,
          "Exact replay preserves a finite internal predictor tail");

    a2 << top, top, 0.0, 1.0;
    Matrix b2(2, 1);
    b2 << -top, 0.0;
    expected2 << top, 1.0;
    check(step(model(a2, b2), Vector::Ones(2), scalar(1.0)) == expected2,
          "An overflowing partial dot does not preclude a finite next state");

    Matrix b3(1, 3);
    b3 << -h, tiny, tiny;
    Vector u3(3);
    u3 << h, .5, .5;
    check(step(model(a, b3), scalar(h), u3)(0) == tiny,
          "Collective half-denormal products survive after cancelling range overflow");

    throws_invalid([&] {
        (void)step(model(Matrix::Constant(1, 1, 2.0), Matrix(1, 0)),
                   scalar(top), Vector());
    }, "A genuinely unrepresentable final state is rejected");
    throws_invalid([&] {
        (void)step(model(a, b), Vector(), u);
    }, "Range replay does not bypass input dimensions");
    throws_invalid([&] {
        (void)step(model(a, b), scalar(h),
                   Vector::Constant(2, std::numeric_limits<double>::infinity()));
    }, "Range replay does not accept nonfinite input coordinates");
}

void test_zoh_independent_range() {
    // Input gain units must not determine the scaling of the independent
    // state transition. The two input columns span well beyond ordinary
    // floating-point dynamic-range ratios, but all desired blocks are finite.
    for (double large : {0x1p60, 0x1p900}) {
        ContinuousStateSpace m;
        m.A = Matrix::Zero(2,2);
        m.A.diagonal() << -1.0, -2.0;
        m.B = Matrix::Zero(2,2);
        m.B.diagonal() << large, 1.0/large;
        m.C = Matrix::Identity(2,2);
        m.D = Matrix::Constant(2,2,0.125);
        const auto d = discretize_zoh(m,1.0);
        near(d.A(0,0),std::exp(-1.0),2e-15,"Retain the first independent transition");
        near(d.A(1,1),std::exp(-2.0),2e-15,"Retain the second independent transition");
        near(d.B(0,0)/large,-std::expm1(-1.0),2e-15,"Large held-input coefficient in original units");
        near(d.B(1,1)*large,-0.5*std::expm1(-2.0),2e-15,"Tiny held-input coefficient in original units");
        check(d.A(0,1)==0.0 && d.A(1,0)==0.0 && d.B(0,1)==0.0 && d.B(1,0)==0.0 &&
                  d.C==m.C && d.D==m.D && d.sample_time==1.0,
              "Independent ZOH preserves zero structure, C, D and sampling interval");
    }

    const auto scalar = [](double a, double b, double t) {
        return discretize_zoh({Matrix::Constant(1,1,a),Matrix::Constant(1,1,b),
                               Matrix::Ones(1,1),Matrix::Zero(1,1)},t);
    };
    const auto stiff=scalar(-0x1p1023,0x1p1023,2.0);
    near(stiff.A(0,0),0.0,0.0,"Infinite negative a*T still has a finite limiting transition");
    near(stiff.B(0,0),1.0,0.0,"Finite stiff input integral despite overflowing augmented block");
    const auto large_gain=scalar(0x1p-1022,0x1p-1022,0x1p1023);
    near(large_gain.A(0,0),std::exp(2.0),2e-15,"Finite unstable transition");
    near(large_gain.B(0,0),std::expm1(2.0),2e-15,"Oversized scalar input gain recovered by tiny B");
    const auto tiny_gain=scalar(-0x1p1023,0x1p1023,1.0);
    near(tiny_gain.B(0,0),1.0,0.0,"Subnormal scalar input gain multiplied in original units");
    const double tiny=std::numeric_limits<double>::denorm_min();
    const auto tiny_pole=scalar(tiny,0x1p500,1.5);
    near(tiny_pole.A(0,0),1.0,0.0,"Subnormal pole transition rounds to one");
    near(tiny_pole.B(0,0),1.5*0x1p500,0.0,
         "Do not magnify subnormal rounding of the pole-time product");
    const auto tiny_interval=scalar(0.0,0x1p1000,tiny);
    near(tiny_interval.B(0,0),0x1p-74,0.0,"Subnormal held interval in integrator units");
    const auto autonomous=discretize_zoh({Matrix::Constant(1,1,-1.0),Matrix(1,0),
                                          Matrix(0,1),Matrix(0,0)},1.0);
    near(autonomous.A(0,0),std::exp(-1.0),0.0,"Diagonal autonomous transition");
    check(autonomous.B.rows()==1 && autonomous.B.cols()==0 && autonomous.C.rows()==0,
          "Empty input/output ports retain their dimensions");

    // Structural diagonal detection must not approximate a tiny but nonzero
    // coupling away. For this nilpotent A the complete exponential is exact.
    ContinuousStateSpace coupled{Matrix::Zero(2,2),Matrix::Zero(2,1),Matrix::Identity(2,2),Matrix::Zero(2,1)};
    coupled.A(0,1)=0x1p-100;
    coupled.B(1,0)=1.0;
    const auto d=discretize_zoh(coupled,1.0);
    near(d.A(0,1)/0x1p-100,1.0,1e-14,"Nonzero state coupling retains the general exponential path");
    near(d.B(0,0)/0x1p-101,1.0,1e-14,"Nonzero state coupling retains the induced held-input term");
    throws_invalid([&] { (void)scalar(1024.0,0.0,1.0); },
                   "Unrepresentable final state transition remains invalid");
    throws_invalid([&] { (void)scalar(0.0,std::numeric_limits<double>::max(),2.0); },
                   "Unrepresentable final held-input coefficient remains invalid");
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

void test_nonlinear_derivative_nonuniform_nominal_values() {
    using Probe = std::tuple<char, double, double>;
    for (double x0 : {1.0, -1.0}) {
        const double u0 = -x0;
        const double slope = -std::copysign(0x1p53, u0);
        std::vector<Probe> probes;
        NonlinearContinuousSystem model;
        model.state_dimension = model.input_dimension = model.output_dimension = 1;
        model.f = [&](const Vector& x, const Vector& u) {
            probes.emplace_back('f', x(0), u(0));
            const double a = x(0) - x0, b = u(0) - u0;
            return Vector::Constant(1, 0x1p100 * a * a + 3.0 * b + 0x1p53 * b * b);
        };
        model.h = [&](const Vector& x, const Vector& u) {
            probes.emplace_back('h', x(0), u(0));
            const double a = x(0) - x0, b = u(0) - u0;
            return Vector::Constant(1, 1.0 + 0x1p106 * a * a + 0x1p106 * b * b + slope * b);
        };
        const double inf = std::numeric_limits<double>::infinity();
        const double xu = std::nextafter(x0, inf), xl = std::nextafter(x0, -inf);
        const double uu = std::nextafter(u0, inf), ul = std::nextafter(u0, -inf);
        const std::vector<Probe> expected{
            {'f', x0, u0}, {'h', x0, u0}, {'f', xu, u0}, {'f', xl, u0},
            {'h', xu, u0}, {'h', xl, u0}, {'f', x0, uu}, {'f', x0, ul},
            {'h', x0, uu}, {'h', x0, ul},
        };
        OperatingPoint point{Vector::Constant(1, x0), Vector::Constant(1, u0), {}};
        for (bool override_output : {false, true}) {
            if (override_output)
                point.output = Vector::Constant(1, 7.0);
            probes.clear();
            const auto result = linearize(model, point, 0x1p-60);
            check(result.model.A(0, 0) == 0.0 && result.model.B(0, 0) == 3.0 &&
                      result.model.C(0, 0) == 0.0 && result.model.D(0, 0) == slope,
                  "Nonuniform autonomous derivatives preserve exact dynamics and output slopes");
            check(result.state_drift(0) == 0.0 &&
                      result.output_offset(0) == (override_output ? 7.0 : 1.0) && probes == expected,
                  "Autonomous correction reuses actual nominal values, not the override, in probe order");
        }
        // Validation precedes all derivative probes, as in the original API.
        for (const Vector& bad : {Vector::Constant(2, 1.0).eval(), Vector::Constant(1, inf).eval()}) {
            probes.clear();
            point.output = bad;
            throws_invalid([&] { (void)linearize(model, point, 0x1p-60); },
                           "Invalid supplied output offset is rejected");
            check(probes == std::vector<Probe>{{'f', x0, u0}, {'h', x0, u0}},
                  "Output offset is validated before any perturbation callbacks");
        }
    }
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
    auto decay = exponential_system();
    decay.f = [](const Vector& state, const Vector&) -> Vector { return -state; };
    ODEIntegrationOptions bounded;
    bounded.minimum_step = 0.5;
    bounded.absolute_tolerance = 6e-5;
    bounded.relative_tolerance = 0;
    for (double initial : {0.5, 0.55}) {
        bounded.initial_step = bounded.maximum_step = initial;
        const auto result = integrate_adaptive_rk(decay, x, u, 0, 1, bounded);
        check(result.complete() && result.reached_time == 1 && result.accepted_steps == 2 &&
                  result.rejected_steps == (initial > bounded.minimum_step ? 1 : 0),
              "A step-size proposal below the floor is not a failed trial at the floor");
        near(result.state[0], std::exp(-1.0), 2e-5, "Accurate endpoint after minimum-step retry");
    }
    bounded.initial_step = bounded.maximum_step = bounded.minimum_step;
    const auto clipped = integrate_adaptive_rk(decay, x, u, 0, 0.51, bounded);
    check(clipped.complete() && clipped.reached_time == 0.51 && clipped.accepted_steps == 2 &&
              clipped.rejected_steps == 0,
          "Accepted floor step may precede a shorter accepted final step");
    near(clipped.state[0], std::exp(-0.51), 2e-5, "Clipped endpoint after accepted floor step");
    bounded.absolute_tolerance = 1e-10;
    const auto clipped_failure = integrate_adaptive_rk(decay, x, u, 0, 0.25, bounded);
    check(clipped_failure.status == NumericalStatus::numerical_failure &&
              clipped_failure.reached_time == 0 && clipped_failure.accepted_steps == 0 &&
              clipped_failure.rejected_steps == 1,
          "A rejected clipped final step still produces a numerical failure");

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
void test_runge_kutta_range_and_embedded_error() {
    const Vector empty;
    const Vector zero = Vector::Zero(1);
    // The four derivatives and all stage states are finite, as is the
    // exact unit increment. Summing the unscaled integer RK4 weights or
    // the Fehlberg stage coefficients before multiplication overflows.
    NonlinearContinuousSystem constant;
    constant.state_dimension = 1;
    constant.f = [](const Vector& x, const Vector&) {
        check(x.allFinite(), "RHS must never receive a nonfinite intermediate stage");
        return Vector::Constant(1, 0x1p1022);
    };
    const double h = 0x1p-1022;
    near(rk4_step(constant, zero, empty, h)(0), 1., 3e-15, "RK4 finite weighted increment after sum overflow");
    const auto fixed = integrate_rk4(constant, zero, empty, 0., h, h);
    check(fixed.complete() && fixed.accepted_steps == 1, "Fixed RK4 range recovery completes");
    near(fixed.state(0), 1., 3e-15, "Fixed RK4 range recovery exact reference");
    ODEIntegrationOptions opt;
    opt.initial_step = opt.maximum_step = opt.minimum_step = h;
    opt.absolute_tolerance = 1e-8;
    opt.relative_tolerance = 0.;
    opt.maximum_steps = 1;
    const auto adaptive = integrate_adaptive_rk(constant, zero, empty, 0., h, opt);
    check(adaptive.complete() && adaptive.accepted_steps == 1 && adaptive.rejected_steps == 0,
          "Fehlberg recovers all scaled intermediate stages and cancels constant RHS error");
    near(adaptive.state(0), 1., 3e-15, "Fehlberg finite weighted increment after sum overflow");
    const auto sampled = simulate_sampled(constant, zero, h, 1,
                                          [](double, const Vector&) { return Vector{}; });
    near(sampled.final_state(0), 1., 3e-15, "Sampled feedback uses the corrected RK4 propagator");

    // A subnormal step coefficient must not round to zero before it is
    // multiplied by a large derivative; the physical increment is 2^-53.
    const double tiny_h = 0x1p-1073;
    constant.f = [](const Vector& x, const Vector&) {
        check(x.allFinite(), "Subnormal-step stage remains finite");
        return Vector::Constant(1, 0x1p1020);
    };
    near(rk4_step(constant, zero, empty, tiny_h)(0), 0x1p-53, 1e-29,
         "RK4 subnormal coefficient retains nonzero step");
    opt.initial_step = opt.maximum_step = tiny_h;
    opt.minimum_step = std::numeric_limits<double>::denorm_min();
    const auto tiny = integrate_adaptive_rk(constant, zero, empty, 0., tiny_h, opt);
    check(tiny.complete(), "Fehlberg subnormal coefficient range recovery");
    near(tiny.state(0), 0x1p-53, 1e-29, "Fehlberg subnormal coefficient retains nonzero step");

    // The converse case: weighting a subnormal derivative before applying
    // a huge step must not erase the otherwise representable increment.
    const double huge_h = 0x1p1023;
    constant.f = [](const Vector&, const Vector&) {
        return Vector::Constant(1, std::numeric_limits<double>::denorm_min());
    };
    near(rk4_step(constant, zero, empty, huge_h)(0), 0x1p-51, 2e-29,
         "RK4 huge step with subnormal derivative");
    opt.initial_step = opt.maximum_step = huge_h;
    opt.minimum_step = 1e-12;
    const auto huge = integrate_adaptive_rk(constant, zero, empty, 0., huge_h, opt);
    check(huge.complete(), "Fehlberg huge step with subnormal derivative");
    near(huge.state(0), 0x1p-51, 2e-29, "Fehlberg retains subnormal derivative contribution");

    // Autonomous clock plus a large accumulated offset. Both rounded
    // endpoint estimates of the second state equal 2^53. The exact
    // Fehlberg 5th-minus-4th increment for integrating t^4 is 1/2080.
    NonlinearContinuousSystem clock;
    clock.state_dimension = 2;
    clock.f = [](const Vector& x, const Vector&) {
        return (Vector(2) << 1., (x(0) * x(0)) * (x(0) * x(0))).finished();
    };
    const Vector initial = (Vector(2) << 0., 0x1p53).finished();
    opt.initial_step = opt.maximum_step = 1.;
    opt.absolute_tolerance = 1e-4;
    opt.minimum_step = 1e-12;
    const auto rejected = integrate_adaptive_rk(clock, initial, empty, 0., 1., opt);
    check(rejected.status == NumericalStatus::max_iterations && rejected.rejected_steps == 1 &&
              rejected.accepted_steps == 0 && rejected.reached_time == 0. && rejected.state == initial,
          "Fehlberg rejects embedded increment error hidden below endpoint spacing");
    opt.absolute_tolerance = 1e-3;
    const auto accepted = integrate_adaptive_rk(clock, initial, empty, 0., 1., opt);
    check(accepted.complete() && accepted.accepted_steps == 1 && accepted.rejected_steps == 0 &&
              accepted.state(1) == initial(1), "Fehlberg accepts the same trial only above its embedded error");

    // Opposite-sign stage derivatives exceed binary64 when differenced
    // directly. The true weighted difference is small and finite, since
    // only the k5 stage sees the negative derivative in this fixture.
    clock.f = [](const Vector& x, const Vector&) {
        check(x.allFinite(), "Opposite endpoint derivative stage remains finite");
        return (Vector(2) << 0x1p1022,
                x(0) > .95 ? -std::numeric_limits<double>::max() : 0x1p1020).finished();
    };
    opt.initial_step = opt.minimum_step = opt.maximum_step = h;
    opt.absolute_tolerance = .1;
    const auto opposite = integrate_adaptive_rk(clock, Vector::Zero(2), empty, 0., h, opt);
    check(opposite.complete() && opposite.accepted_steps == 1,
          "Fehlberg recovers finite embedded difference from opposite huge derivatives");
    const double expected = (1. + 9. / 50.) * .25 + (9. / 50.) * (h * std::numeric_limits<double>::max());
    near(opposite.state(0), 1., 3e-15, "Opposite derivative clock result");
    near(opposite.state(1), expected, 3e-15, "Opposite derivative fifth-order formula");
    opt.absolute_tolerance = .08;
    const auto opposite_rejected = integrate_adaptive_rk(clock, Vector::Zero(2), empty, 0., h, opt);
    check(!opposite_rejected.complete() && opposite_rejected.rejected_steps == 1 &&
              opposite_rejected.accepted_steps == 0, "Opposite derivative error is not silently discarded");

    // The state norm itself can exceed binary64 even though the relative
    // tolerance product is finite (or the user requests purely absolute error).
    NonlinearContinuousSystem stationary;
    stationary.state_dimension = 4;
    stationary.f = [](const Vector&, const Vector&) { return Vector::Zero(4); };
    const Vector large = Vector::Constant(4, .75 * std::numeric_limits<double>::max());
    opt.initial_step = opt.maximum_step = 1.;
    opt.minimum_step = 1e-12;
    opt.absolute_tolerance = 1e-8;
    for (double relative : {0., 1e-7}) {
        opt.relative_tolerance = relative;
        const auto result = integrate_adaptive_rk(stationary, large, empty, 0., 1., opt);
        check(result.complete() && result.state == large && result.accepted_steps == 1,
              "Fehlberg state-norm tolerance scale remains valid across norm overflow");
    }

    // A genuinely unrepresentable stage must fail before invoking the RHS
    // with an infinite state, even if the callback itself ignores its input.
    int calls = 0;
    constant.f = [&](const Vector&, const Vector&) {
        ++calls;
        return Vector::Constant(1, std::numeric_limits<double>::max());
    };
    throws_invalid([&] { (void)rk4_step(constant, Vector::Constant(1, std::numeric_limits<double>::max()),
                                        empty, 1.); }, "Unrepresentable RK4 intermediate is diagnosed");
    check(calls == 1, "Invalid RK4 intermediate is not passed to user callback");
    // The ordinary range predicate also performs callback validation; its
    // fast path must not admit NaN or infinity regardless of sign.
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
        constant.f = [invalid](const Vector&, const Vector&) { return Vector::Constant(1, invalid); };
        throws_invalid([&] { (void)rk4_step(constant, zero, empty, .1); },
                       "RK4 finite-range guard rejects a nonfinite callback");
        throws_invalid([&] { (void)integrate_adaptive_rk(constant, zero, empty, 0., 1., opt); },
                       "Fehlberg finite-range guard rejects a nonfinite callback");
    }
}

void test_fixed_rk4_represented_elapsed_grid() {
    // These final widths and step counts are obtained from exact rational
    // arithmetic on the supplied binary64 duration and step. In particular
    // 0.1 is above 1/10; 1/3 is below it. A rounded sum is not the grid.
    struct Grid { double span, h, last; Eigen::Index count; };
    const double tiny = std::numeric_limits<double>::denorm_min();
    const Grid grids[] = {
        {1., .1, 0x1.9999999999996p-4, 10},
        {1., 1./3., 0x1p-54, 4},
        {1., .05, 0x1.9999999999992p-5, 20},
        {4., .05, 0x1.999999999997ap-5, 80},
        {4., .01, 0x1.47ae147ae144bp-7, 400},
        {4., std::nextafter(.1,0.), 0x1.8p-52, 41},
        {1., std::nextafter(.1,0.), 0x1.8p-54, 11},
        {1., std::nextafter(.1,1.), 0x1.999999999998dp-4, 10},
        {1., .3, 0x1.999999999999cp-4, 4},
        {1., .125, .125, 8},
        {3.*tiny, 2.*tiny, tiny, 2},
        {3.*tiny, tiny, tiny, 3},
        {1., 2., 1., 1}
    };
    auto s = exponential_system();
    Eigen::Index calls = 0;
    s.f = [&](const Vector& x,const Vector&) { ++calls; return x; };
    const Vector initial = Vector::Ones(1), input(0);
    for (const auto& g : grids) for (double direction : {-1.,1.}) {
        const double t0=direction>0.?0.:g.span, tf=direction>0.?g.span:0.;
        calls=0;
        const auto result=integrate_rk4(s,initial,input,t0,tf,g.h);
        check(result.complete() && result.reached_time==tf &&
                  result.accepted_steps==g.count && calls==4*g.count && result.rejected_steps==0,
              "Fixed RK4 counts full represented intervals and the genuine clipped tail only");
        Vector expected=initial;
        for (Eigen::Index k=0;k<g.count;++k)
            expected=rk4_step(s,expected,input,direction*(k+1==g.count?g.last:g.h));
        check(result.state==expected,"Fixed RK4 endpoint equals independently specified stage sequence");
        if (g.span==4.) {
            calls=0;
            const auto epoch=integrate_rk4(s,initial,input,1e16,1e16+direction*4.,g.h);
            check(epoch.complete() && epoch.reached_time==1e16+direction*4. &&
                      epoch.accepted_steps==g.count && calls==4*g.count && epoch.state==expected,
                  "Coarse absolute time does not change the autonomous fixed elapsed grid");
        }
    }
    calls=0;
    const auto zero=integrate_rk4(s,initial,input,2.,2.,.1);
    check(zero.complete() && zero.accepted_steps==0 && calls==0 && zero.state==initial && zero.reached_time==2.,
          "A zero autonomous interval does not call the RHS");
    // Rounded endpoint difference remains the elapsed contract. abs(1-.1)
    // is represented .9, whose exact quotient by represented .01 exceeds 90.
    calls=0;
    const auto rounded_span=integrate_rk4(s,initial,input,.1,1.,.01);
    check(rounded_span.complete() && rounded_span.accepted_steps==91 && calls==364 && rounded_span.reached_time==1.,
          "The fixed grid uses the represented interval magnitude, not an independently rounded ratio");
    calls=0;
    for (double h : {1e-30,std::nextafter(0x1p-53,0.)}) {
        const auto stalled=integrate_rk4(s,initial,input,0.,1.,h);
        check(stalled.status==NumericalStatus::numerical_failure && stalled.accepted_steps==0 &&
                  stalled.reached_time==0. && stalled.state==initial && calls==0,
              "An unresolved interval or excessive exactly representable grid count is refused before work");
    }
    const double largest=std::numeric_limits<double>::max();
    const auto overflow=integrate_rk4(s,initial,input,-largest,largest,largest);
    check(overflow.status==NumericalStatus::numerical_failure && overflow.accepted_steps==0 &&
              overflow.reached_time==-largest && calls==0,
          "A truly nonrepresentable elapsed span keeps its prior state and failure");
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

    // The singular values of a rectangular monomial matrix are exactly the
    // nonzero entry magnitudes. No global SVD scale may erase a represented
    // small singular value when the user explicitly selects zero tolerance.
    Matrix monomial=Matrix::Zero(3,4);
    monomial(2,0)=0x1p600; monomial(0,3)=-0x1p-600;
    check(numerical_rank(monomial,0.0).rank==2 && numerical_rank(monomial).rank==1 &&
          numerical_rank(monomial.transpose(),0.0).rank==2,
          "Rectangular monomial rank retains exact represented singular values at zero tolerance");
    // Multi-entry disjoint supports are exactly orthogonal, but the
    // previous SVD returned a rounded-up rank at these strict cutoff ties.
    Matrix supports=Matrix::Zero(3,2);supports<<330.,0.,104.,0.,0.,173.;
    for(bool transpose:{false,true}) {
        const Matrix z=transpose?Matrix(supports.transpose()):supports;
        const double below=std::nextafter(.5,0.),above=std::nextafter(.5,1.);
        const auto tie=numerical_rank(z,.5);
        check(tie.rank==1&&tie.rows==z.rows()&&tie.columns==z.cols()&&
              numerical_rank(z,below).rank==2&&numerical_rank(z,above).rank==1,
              "Disjoint vector rank uses a strict squared-energy threshold");
        near(tie.tolerance,173.,1e-12,"Disjoint absolute threshold in input units");
    }
    supports<<0x1p900,0.,0x1p900,0.,0.,0x1p-900;
    check(numerical_rank(supports,0.).rank==2&&numerical_rank(supports.transpose(),0.).rank==2&&
          numerical_rank(supports,Limits::denorm_min()).rank==1,
          "Disjoint supports retain nonzero extreme-range directions at zero tolerance");
    // Here the second column is above a strict 2^-1074 ratio even though
    // squaring that ratio in physical binary64 would round it to zero.
    supports<<0x1p1023,0.,0x1p1023,0.,0.,0x1p-50;
    check(numerical_rank(supports,Limits::denorm_min()).rank==2,
          "Squared subnormal relative rank multiplier remains meaningful");
    supports<<Limits::max(),0.,Limits::max(),0.,0.,1.;
    const auto finite=numerical_rank(supports,0x1p-1022);
    check(finite.rank==1&&std::isfinite(finite.tolerance)&&finite.tolerance>5.,
          "Overflowing disjoint norm can have finite absolute rank diagnostic");
    // A nonzero minimum-subnormal correction changes the exact energy tie.
    Matrix quiet=Matrix::Zero(4,2);quiet<<2.,0.,0.,1.,0.,Limits::denorm_min(),0.,0.;
    check(numerical_rank(quiet,.5).rank==2,
          "Tiny positive squared norm tail distinguishes a strict rank tie");
    const double eps=Limits::epsilon();
    Matrix tied=Matrix::Zero(2,2); tied.diagonal()<<1.0+eps,1.0;
    // (1-eps)(1+eps)=1-eps^2, which rounds to 1. The second
    // singular value is strictly above that true threshold, not equal.
    const auto exact_threshold=numerical_rank(tied,1.0-eps);
    check(exact_threshold.rank==2 && exact_threshold.tolerance==1.0,
          "Rank compares exact threshold before rounding equal singular values");
    const double quantum=Limits::denorm_min(), huge=Limits::max();
    const auto finite_threshold=numerical_rank(Matrix::Constant(2,2,quantum),huge);
    check(finite_threshold.rank==0 && std::isfinite(finite_threshold.tolerance),
          "Normalized threshold overflow cannot conceal a finite physical threshold");
    near(finite_threshold.tolerance/(2.0*(quantum*huge)),1.0,1e-14,
         "Threshold diagnostic restored to physical units without intermediate overflow");

    // Exact 2-by-2 determinant/energy criterion, independent of rounded
    // SVD estimates. First input is the integer outer product
    // [13,14]^T*[101,-406]; the old SVD returned a phantom second singular.
    Matrix rank_one(2,2);rank_one<<1313,-5278,1414,-5684;
    for(int e:{-900,0,900}) {
        const Matrix z=rank_one*std::scalbn(1.,e);
        check(numerical_rank(z,0.).rank==1&&numerical_rank(z,quantum).rank==1,
              "Exact represented dense rank-one matrix has no phantom singular direction");
    }
    rank_one(1,1)=std::nextafter(rank_one(1,1),0.);
    check(numerical_rank(rank_one,0.).rank==2,
          "One-ulp perturbation creates an exact nonzero determinant");
    Matrix orthogonal(2,2);orthogonal<<8.,2.,8.,-2.;
    // Orthogonal columns have magnitudes sqrt(2)*8 and sqrt(2)*2.
    for(int e:{-900,0,900}) {
        const Matrix z=orthogonal*std::scalbn(1.,e);
        check(numerical_rank(z,std::nextafter(.25,0.)).rank==2&&
              numerical_rank(z,.25).rank==1&&
              numerical_rank(z,std::nextafter(.25,1.)).rank==1,
              "Dense 2-by-2 strict singular ratio threshold and its two neighbors");
    }
    // Orthogonal rows have singular magnitudes 3*sqrt(2) and 2*sqrt(2).
    // The represented 2/3 below is strictly less than their exact ratio;
    // a rounded SVD previously treated this as a tie and lost the direction.
    Matrix rational_ratio(2,2);rational_ratio<<-3.,-3.,-2.,2.;
    const double two_thirds=0x1.5555555555555p-1;
    check(numerical_rank(rational_ratio,two_thirds).rank==2&&
          numerical_rank(rational_ratio,std::nextafter(two_thirds,1.)).rank==1,
          "Exact non-dyadic singular ratio separates adjacent represented thresholds");
    Matrix wide(2,2);wide<<1.,1.,quantum,-quantum;
    check(numerical_rank(wide,0.).rank==2&&numerical_rank(wide,quantum).rank==1,
          "Subnormal nonzero singular ratio is exactly at the strict threshold");
    wide.row(0)*=0x1p1023;
    check(numerical_rank(wide,0.).rank==2&&numerical_rank(wide,quantum).rank==1,
          "Wide physical units cannot erase a nonzero determinant at zero threshold");
    Matrix tiny_dense(2,2);tiny_dense<<3.*quantum,quantum,quantum,-3.*quantum;
    check(numerical_rank(tiny_dense,std::nextafter(1.,0.)).rank==2&&
          numerical_rank(tiny_dense,1.).rank==0,
          "Equal nonzero dense singular magnitudes survive subnormal coefficient products");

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
void test_separated_kalman_rank() {
    // For A=aI and B=C=I, the rows/columns of the reachability and
    // observability matrices are orthogonal with singular magnitude
    // sqrt(1+a^2+...+a^(2n-2)). That matrix can exceed binary64 while its
    // rank and sometimes its absolute threshold are exactly known.
    const Matrix identity=Matrix::Identity(3,3);
    ContinuousStateSpace model{0x1p600*identity,identity,identity,Matrix::Zero(3,3)};
    DiscreteStateSpace sampled{model.A,model.B,model.C,model.D,1.0};
    check(!controllability_matrix(model).allFinite() && !observability_matrix(model).allFinite(),
          "Explicit extreme Kalman matrices remain unrepresentable");
    for (auto r : {controllability_rank(model),controllability_rank(sampled)})
        check(r.rank==3 && r.rows==3 && r.columns==9 && std::isinf(r.tolerance),
              "Continuous/discrete separated reachability rank does not require representable powers");
    for (auto r : {observability_rank(model),observability_rank(sampled)})
        check(r.rank==3 && r.rows==9 && r.columns==3 && std::isinf(r.tolerance),
              "Continuous/discrete separated observability rank and shape survive wide powers");
    check(controllability_rank(model,0.0).rank==3 && controllability_rank(model,0.0).tolerance==0.0,
          "Zero relative threshold stays zero even for out-of-range singular magnitudes");
    model.A.diagonal()<<0x1p600,0x1p-600,0x1p600;
    check(controllability_rank(model).rank==2 && observability_rank(model).rank==2 &&
          controllability_rank(model,0.0).rank==3 && observability_rank(model,0.0).rank==3,
          "Wide separated modes keep nonzero slow direction only at the selected relative threshold");
    const Matrix i4=Matrix::Identity(4,4);
    const ContinuousStateSpace finite_threshold{0x1p350*i4,i4,i4,Matrix::Zero(4,4)};
    const auto r=controllability_rank(finite_threshold), o=observability_rank(finite_threshold);
    // sqrt(1+2^700+2^1400+2^2100) rounds to 2^1050 in scaled units;
    // 16*eps=2^-48, so the physical reported threshold is finite 2^1002.
    check(r.rank==4 && o.rank==4 && r.tolerance==0x1p1002 && o.tolerance==0x1p1002,
          "Finite absolute threshold restored from unrepresentable singular magnitude");

    // Independent port row norms may themselves exceed binary64. Their
    // relative rank remains defined, and scaling back the small threshold
    // must not overflow an intermediate singular magnitude.
    const double huge=std::numeric_limits<double>::max();
    const ContinuousStateSpace wide_row{Matrix::Zero(2,2),
        (Matrix(2,3)<<huge,huge,0.0,0.0,0.0,1.0).finished(),
        (Matrix(3,2)<<huge,0.0,huge,0.0,0.0,1.0).finished(),Matrix::Zero(3,3)};
    const auto wide_rank=controllability_rank(wide_row),wide_dual=observability_rank(wide_row);
    check(wide_rank.rank==1 && wide_dual.rank==1 && controllability_rank(wide_row,0.0).rank==2 &&
          std::isfinite(wide_rank.tolerance),"Unrepresentable independent port row norm preserves relative rank");
    const double wide_expected=(6*std::numeric_limits<double>::epsilon()*huge)*std::sqrt(2.0);
    near(wide_rank.tolerance/wide_expected,1.0,2e-15,"Wide port-row threshold restored without overflow");
    const double quantum=std::numeric_limits<double>::denorm_min();
    const ContinuousStateSpace subnormal{Matrix::Zero(2,2),quantum*Matrix::Identity(2,2),
        quantum*Matrix::Identity(2,2),Matrix::Zero(2,2)};
    const auto tiny_rank=controllability_rank(subnormal,0.75),tiny_dual=observability_rank(subnormal,0.75);
    check(tiny_rank.rank==2 && tiny_dual.rank==2 && tiny_rank.tolerance==quantum && tiny_dual.tolerance==quantum,
          "Subnormal separated threshold rounds once after the strict comparison");

    // Ordinary disjoint multiport rows: direct scalar geometric sums give
    // independent singular magnitudes for zero, unit and near-unit poles.
    Matrix a=Matrix::Zero(5,5);a.diagonal()<<0.0,0.5,-1.0,std::nextafter(1.0,2.0),2.0;
    Matrix b=Matrix::Zero(5,7);b(0,0)=2.0;b(0,1)=-3.0;b(1,2)=1.0;b(2,4)=0.5;b(3,5)=-2.0;b(4,6)=1.0;
    ContinuousStateSpace multi{a,b,b.transpose(),Matrix::Zero(7,7)};
    Vector sig(5);
    for (Eigen::Index i=0;i<5;++i) {
        double sum=0.0,power=1.0;
        for (int k=0;k<5;++k) {sum+=power*power;power*=a(i,i);}
        sig(i)=b.row(i).norm()*std::sqrt(sum);
    }
    for (double rel : {-1.0,0.0,0.05,0.2,0.6,1.0}) {
        const double multiplier=rel<0.0 ? 35*std::numeric_limits<double>::epsilon() : rel;
        const double threshold=multiplier*sig.maxCoeff();
        const Eigen::Index expected=(sig.array()>threshold).count();
        const auto hr=controllability_rank(multi,rel),ho=observability_rank(multi,rel);
        check(hr.rank==expected && ho.rank==expected && hr.rows==5 && hr.columns==35 &&
              ho.rows==35 && ho.columns==5,"Ordinary independent multiport Kalman singular values");
        near(hr.tolerance,threshold,5e-14*std::max(1.0,threshold),"Separated rank threshold in physical units");
        near(ho.tolerance,threshold,5e-14*std::max(1.0,threshold),"Separated dual threshold in physical units");
    }
    // Relative threshold tie: (1-eps)(1+eps)=1-eps^2, which rounds to 1.
    const double eps=std::numeric_limits<double>::epsilon();
    ContinuousStateSpace tied{Matrix::Zero(2,2),(Matrix(2,2)<<1.0+eps,0.0,0.0,1.0).finished(),
        Matrix::Zero(2,2),Matrix::Zero(2,2)};tied.C=tied.B.transpose();
    check(controllability_rank(tied,1.0-eps).rank==2 && observability_rank(tied,1.0-eps).rank==2 &&
          controllability_rank(tied,1.0-eps).tolerance==1.0,
          "Separated singular threshold compares the unrounded multiplier at a tie");
    // Shared inputs or any nonzero coupling cannot use the orthogonal-row
    // proof. A subnormal coupling creates a represented direction at rel=0.
    const double d=std::numeric_limits<double>::denorm_min();
    ContinuousStateSpace coupled{(Matrix(2,2)<<0.0,d,0.0,0.0).finished(),
        (Matrix(2,1)<<0.0,1.0).finished(),(Matrix(1,2)<<1.0,0.0).finished(),Matrix::Zero(1,1)};
    check(controllability_rank(coupled,0.0).rank==2 && observability_rank(coupled,0.0).rank==2,
          "Nonzero subnormal coupling retains general Kalman-matrix rank");
    ContinuousStateSpace shared{(Matrix(2,2)<<1.0,0.0,0.0,2.0).finished(),Matrix::Ones(2,1),
        Matrix::Ones(1,2),Matrix::Zero(1,1)};
    check(controllability_rank(shared).rank==2 && observability_rank(shared).rank==2,
          "Shared input/output support retains general coupled rank path");
}

void test_diagonal_frequency_range() {
    // All eight independent channels have exactly unit DC gain. No global
    // pivot threshold should classify slow channels as singular because
    // unrelated fast modes differ by more than many decades.
    constexpr Eigen::Index n = 8;
    for (const int exponent : {26, 40, 60}) {
        const double h = std::ldexp(1.0, exponent);
        Matrix a = Matrix::Zero(n, n), b = Matrix::Zero(n, n);
        for (Eigen::Index k = 0; k < n; ++k) {
            const double rate = k % 2 == 0 ? 1.0 / h : h;
            a(k, k) = -rate;
            b(k, k) = rate;
        }
        const ContinuousStateSpace model{a, b, Matrix::Identity(n, n), Matrix::Zero(n, n)};
        const Vector frequencies = Vector::LinSpaced(20, 0.0, 3.0);
        const auto batch = frequency_response(model, frequencies);
        for (Eigen::Index j = 0; j < frequencies.size(); ++j) {
            ComplexMatrix reference = ComplexMatrix::Zero(n, n);
            for (Eigen::Index k = 0; k < n; ++k)
                reference(k, k) = 1.0 / Complex(1.0, frequencies(j) / b(k, k));
            const auto response = frequency_response(model, frequencies(j));
            check((response - reference).stableNorm() < 1e-14 &&
                      response == batch[static_cast<std::size_t>(j)],
                  "Independent diagonal frequency channels match the analytic response");
        }
    }

    // One representably nonzero distance to a discrete pole must not be
    // rejected because another independent channel is far from its pole.
    DiscreteStateSpace sampled{Matrix::Zero(2, 2), Matrix::Zero(2, 2),
                               Matrix::Identity(2, 2), Matrix::Zero(2, 2), 0.2};
    sampled.A.diagonal() << std::nextafter(1.0, 0.0), -0.5;
    sampled.B.diagonal() = Vector::Ones(2) - sampled.A.diagonal();
    check(frequency_response(sampled, 0.0) == ComplexMatrix::Identity(2, 2),
          "Exact discrete diagonal DC gains near the unit pole");
    check(frequency_response(sampled, Vector::Zero(16)).front() ==
              ComplexMatrix::Identity(2, 2),
          "Batch exact discrete diagonal DC gains near the unit pole");
    sampled.A(0, 0) = 1.0;
    sampled.B.resize(2, 0);
    sampled.C.resize(0, 2);
    sampled.D.resize(0, 0);
    bool singular = false;
    try {
        (void)frequency_response(sampled, 0.0);
    } catch (const std::runtime_error&) {
        singular = true;
    }
    check(singular, "Exact diagonal poles remain singular even with empty ports");

    const auto scalar = [](double a, double b, double c, double w) {
        const ContinuousStateSpace m{Matrix::Constant(1, 1, a), Matrix::Constant(1, 1, b),
                                     Matrix::Constant(1, 1, c), Matrix::Zero(1, 1)};
        return frequency_response(m, w)(0, 0);
    };
    check(scalar(-0x1p-1000, 0x1p500, 0x1p-500, 0.0) == Complex(0x1p1000, 0.0),
          "Rescale overflowing state solution before the finite output");
    check(scalar(-1.0, 0x1p-1000, 0x1p1000, 0x1p200) ==
              Complex(0x1p-400, -0x1p-200),
          "Preserve both components of an underflowing intermediate state solution");
    check(scalar(-0x1p700, 0x1p850, 0x1p850, 0x1p-500) ==
              Complex(0x1p1000, -0x1p-200),
          "Preserve tiny quadrature component after restoring enormous physical gains");
    // Huge contributions cancel, leaving a unit term and a direct term.
    // Individually the first and third modal terms exceed binary64.
    ContinuousStateSpace cancellation{-Matrix::Identity(3, 3), Matrix(3, 1),
                                       Matrix(1, 3), Matrix::Constant(1, 1, 2.0)};
    cancellation.B.setConstant(0x1p1023);
    cancellation.C << 0x1p1023, 0x1p-1023, -0x1p1023;
    check(frequency_response(cancellation, 0.0)(0, 0) == Complex(3.0, 0.0),
          "Cancellation between modal terms outside the output range");
    // H^2-1 and H^2 round to the same binary64 number when H=2^30.
    // The two modal gains cancel except for -1 divided by their common
    // real denominator. Independent scalar and batch DC paths must retain it.
    const double h=0x1p30;
    for (double denominator : {1.0,2.0,3.0}) {
        ContinuousStateSpace exact{-denominator*Matrix::Identity(2,2),
            (Matrix(2,1)<<h+1.0,h).finished(),(Matrix(1,2)<<h-1.0,-h).finished(),Matrix::Zero(1,1)};
        DiscreteStateSpace sampled_exact{(1.0-denominator)*Matrix::Identity(2,2),
            exact.B,exact.C,exact.D,1.0};
        const Complex reference(-1.0/denominator,0.0);
        check(frequency_response(exact,0.0)(0,0)==reference &&
              frequency_response(sampled_exact,0.0)(0,0)==reference &&
              frequency_response(exact,Vector::Zero(3)).back()(0,0)==reference &&
              frequency_response(sampled_exact,Vector::Zero(3)).back()(0,0)==reference,
              "Continuous/discrete diagonal DC gains retain exact small cancelled product tail");
    }
    ContinuousStateSpace distinct{(Matrix(2,2)<<-1.0,0.0,0.0,-2.0).finished(),
        (Matrix(2,1)<<h+1.0,2.0*h).finished(),(Matrix(1,2)<<h-1.0,-h).finished(),Matrix::Zero(1,1)};
    check(frequency_response(distinct,0.0)(0,0)==Complex(-1.0,0.0),
          "Distinct binary denominators preserve small real modal cancellation");
    const double d=std::numeric_limits<double>::denorm_min();
    ContinuousStateSpace extremes{-d*Matrix::Identity(2,2),Matrix::Constant(2,1,0x1p1023),
        (Matrix(1,2)<<0x1p1023,-0x1p1023).finished(),Matrix::Ones(1,1)};
    check(frequency_response(extremes,0.0)(0,0)==Complex(1.0,0.0),
          "Out-of-range reciprocal and modal products cancel before physical rounding");
    extremes.A=-Matrix::Identity(2,2); extremes.B.setConstant(d);extremes.C.setConstant(0.5);extremes.D.setZero();
    check(frequency_response(extremes,0.0)(0,0)==Complex(d,0.0),
          "Two half-denormal modal contributions sum before rounding physical DC gain");

}

void test_diagonal_complex_frequency_cancellation() {
    // The exact represented gain products differ by -1, even though
    // both rounded products have magnitude H^2. The repeated modal
    // reciprocal at w=1 is exactly (1-i)/2.
    const double h=0x1p30;
    ContinuousStateSpace model{-Matrix::Identity(2,2),
        (Matrix(2,1)<<h+1.,h).finished(),(Matrix(1,2)<<h-1.,-h).finished(),Matrix::Zero(1,1)};
    check(frequency_response(model,1.)(0,0)==Complex(-.5,.5) &&
          frequency_response(model,-1.)(0,0)==Complex(-.5,-.5),
          "Complex diagonal response retains exact cancelled modal products and conjugacy");
    const Vector w=(Vector(3)<<1.,-1.,1.).finished();
    const auto batch=frequency_response(model,w);
    check(batch[0](0,0)==Complex(-.5,.5) && batch[1](0,0)==Complex(-.5,-.5) &&
          batch[2]==batch[0],"Complex diagonal cancellation is identical in scalar and batch");

    // Distinct reciprocal real signs and equal imaginary components.
    // The real part H^2-.5 rounds to H^2 and the imaginary tail is .5.
    model.A(1,1)=1.;
    check(frequency_response(model,1.)(0,0)==Complex(0x1p60,.5),
          "Distinct complex diagonal poles retain small cancelled quadrature");
    model.A=-Matrix::Identity(2,2);
    model.D(0,0)=.5;
    check(frequency_response(model,1.)(0,0)==Complex(0.,.5),
          "Direct feedthrough participates in cancelled real quadrature");
    model.D.setZero();

    // Discrete z is on the unit circle. A=0 gives common inverse 1/z.
    // For non-real z, the independent gain numerator is exactly -1.
    const DiscreteStateSpace sampled{Matrix::Zero(2,2),model.B,model.C,model.D,.25};
    for(double omega:{1.,-1.,2.}) {
        const Complex expected=-std::polar(1.0,-omega*sampled.sample_time);
        const auto actual=frequency_response(sampled,omega)(0,0);
        check(std::abs(actual-expected)<2e-15,
              "Complex sampled diagonal response retains a cancelled gain numerator");
    }
    const auto sampled_batch=frequency_response(sampled,w);
    check(sampled_batch[0]==frequency_response(sampled,w(0)) &&
          sampled_batch[1]==frequency_response(sampled,w(1)),
          "Complex sampled batch cancellation agrees with scalar evaluation");

    // B*C is individually outside binary64, while the exact residual and
    // both scaled physical quadratures are representable.
    const double H=0x1p600,u=0x1p548;
    model.A=-0x1p1000*Matrix::Identity(2,2);
    model.B<<H+u,H;model.C<<H-u,-H;
    check(frequency_response(model,0x1p1000)(0,0)==Complex(-0x1p95,0x1p95),
          "Complex diagonal gain restores finite cancelled products beyond binary64");
    model.A=-Matrix::Identity(2,2);
    bool overflow=false;
    try{(void)frequency_response(model,1.);}catch(const std::overflow_error&){overflow=true;}
    check(overflow,"True unrepresentable complex cancellation result is not rounded to zero");

    // Trace an exactly half-denormal quadrature. The additional represented
    // product lies below 2^-2048; its sign still decides the rounding tie.
    const double d=std::numeric_limits<double>::denorm_min();
    model.B<<d,d;model.C<<1.,d;
    check(frequency_response(model,1.)(0,0)==Complex(d,-d),
          "Complex diagonal sum retains a tiny positive tail at a subnormal tie");
    model.C<<1.,-d;
    check(frequency_response(model,1.)(0,0)==Complex(0.,0.),
          "Complex diagonal sum retains a tiny negative tail below a subnormal tie");
    model.C<<1.,0.;
    check(frequency_response(model,1.)(0,0)==Complex(0.,0.),
          "Complex diagonal sum retains ties-to-even without a sticky tail");

    // The represented real or imaginary reciprocal component has exponent
    // near -3074. A tiny gain product is much smaller still, but the
    // independent large gain restores a subnormal response quadrature.
    model.A=-d*Matrix::Identity(2,2);
    model.B<<0x1p1000,d;model.C<<0x1p1000,d;
    check(frequency_response(model,0x1p1000)(0,0)==Complex(d,-0x1p1000),
          "Complex sum preserves a tiny real reciprocal without accumulator range loss");
    model.A=-0x1p1000*Matrix::Identity(2,2);
    check(frequency_response(model,d)(0,0)==Complex(0x1p1000,-d),
          "Complex sum preserves a tiny imaginary reciprocal without accumulator range loss");

    // Independent MIMO port outputs have the same cancellation in
    // different scalings, plus an exactly zero port.
    model.A=-Matrix::Identity(2,2);
    model.B.resize(2,3);
    model.B<<h+1.,2.*(h+1.),0.,h,2.*h,0.;
    model.C.resize(2,2);model.C<<h-1.,-h,2.*(h-1.),-2.*h;
    model.D=Matrix::Zero(2,3);
    ComplexMatrix reference(2,3);
    reference<<Complex(-.5,.5),Complex(-1.,1.),Complex(0.,0.),
               Complex(-1.,1.),Complex(-2.,2.),Complex(0.,0.);
    check(frequency_response(model,1.)==reference,
          "Complex product cancellation preserves every MIMO output and empty port");
}

void test_triangular_frequency_range() {
    const auto compare = [](const ComplexMatrix& actual, const ComplexMatrix& expected) {
        check(actual.rows()==expected.rows()&&actual.cols()==expected.cols(),"Triangular response shape");
        for (Eigen::Index i=0;i<actual.rows();++i)
            for (Eigen::Index j=0;j<actual.cols();++j)
                check(std::abs(actual(i,j)-expected(i,j)) <=
                      3e-13*std::abs(expected(i,j))+4*std::numeric_limits<double>::denorm_min(),
                      "Triangular response matches independent elementwise analytical solve");
    };
    for (double fast : {1e12,0x1p40,0x1p60}) {
        const double slow=1./fast;
        ContinuousStateSpace upper{(Matrix(2,2)<<-fast,1.,0.,-slow).finished(),
            (Matrix(2,2)<<0.,1.,slow,0.).finished(), (Matrix(2,2)<<fast,1.,0.,1.).finished(),Matrix::Zero(2,2)};
        const ContinuousStateSpace lower{upper.A.colwise().reverse().rowwise().reverse(),
            upper.B.colwise().reverse(),upper.C.rowwise().reverse(),upper.D};
        Vector frequencies(5);frequencies<<0.,slow,-slow,1.,slow;
        const auto batch=frequency_response(upper,frequencies);
        const auto batch_lower=frequency_response(lower,frequencies);
        const auto reference=[&](double w) {
            const Complex z(0.,w);
            ComplexMatrix state(2,2);
            for (Eigen::Index j=0;j<2;++j) {
                state(1,j)=upper.B(1,j)/(z+slow);
                state(0,j)=(upper.B(0,j)+state(1,j))/(z+fast);
            }
            return (upper.C.cast<Complex>()*state).eval();
        };
        for (Eigen::Index k=0;k<frequencies.size();++k) {
            const auto expected=reference(frequencies(k));
            compare(frequency_response(upper,frequencies(k)),expected);
            compare(frequency_response(lower,frequencies(k)),expected);
            compare(batch[static_cast<std::size_t>(k)],expected);
            compare(batch_lower[static_cast<std::size_t>(k)],expected);
        }
        check(batch[1]==batch[4]&&batch_lower[1]==batch_lower[4],"Repeated triangular frequencies are invariant");
        near(batch.front()(0,0).real(),2.,1e-14,"Multirate coupled triangular DC gain");
        // Force the large-batch Schur selection, whose conservative global
        // condition bound must be allowed to fall back at the weak pole.
        ContinuousStateSpace larger{-Matrix::Identity(8,8),Matrix::Zero(8,2),Matrix::Zero(2,8),upper.D};
        larger.A.topLeftCorner(2,2)=upper.A;
        larger.B.topRows(2)=upper.B;
        larger.C.leftCols(2)=upper.C;
        Vector long_grid(20);
        for (Eigen::Index k=0;k<long_grid.size();++k) long_grid(k)=frequencies(k%frequencies.size());
        const auto long_batch=frequency_response(larger,long_grid);
        for (Eigen::Index k=0;k<long_grid.size();++k)
            compare(long_batch[static_cast<std::size_t>(k)],reference(long_grid(k)));
    }

    const double pole=std::nextafter(1.,0.), gap=1.-pole;
    DiscreteStateSpace sampled{(Matrix(2,2)<<0.,1.,0.,pole).finished(),
        (Vector(2)<<0.,gap).finished(),Matrix::Ones(1,2),Matrix::Zero(1,1),1.};
    const DiscreteStateSpace sampled_lower{sampled.A.colwise().reverse().rowwise().reverse(),
        sampled.B.colwise().reverse(),sampled.C.rowwise().reverse(),sampled.D,1.};
    Vector discrete_grid(4);discrete_grid<<0.,gap,-gap,0.;
    const auto discrete_batch=frequency_response(sampled,discrete_grid);
    for (Eigen::Index i=0;i<discrete_grid.size();++i) {
        const Complex z=std::exp(Complex(0.,discrete_grid(i)));
        const Complex x2=gap/(z-pole);
        const ComplexMatrix expected=ComplexMatrix::Constant(1,1,x2+x2/z);
        compare(frequency_response(sampled,discrete_grid(i)),expected);
        compare(frequency_response(sampled_lower,discrete_grid(i)),expected);
        compare(discrete_batch[static_cast<std::size_t>(i)],expected);
    }
    near(discrete_batch.front()(0,0).real(),2.,1e-14,"Stable near-unit triangular pole has finite DC gain");

    // Exactly representable solution with two output products that each
    // exceed binary64 but cancel, retaining the third unit contribution.
    ContinuousStateSpace cancellation{-Matrix::Identity(3,3),Matrix(3,1),Matrix(1,3),Matrix::Zero(1,1)};
    cancellation.A(1,1)=-0x1p-60;cancellation.A(0,1)=1.;
    cancellation.B<<0x1p1022-0x1p970,0x1p910,0x1p1022;
    cancellation.C<<4.,0x1p-970,-4.;
    check(frequency_response(cancellation,0.)(0,0)==Complex(1.,0.),
          "Guarded triangular solve preserves finite exact cancellation of overflowing output products");

    // The triangular solution itself must still be representable. An
    // underflowed computed state cannot pass the exact componentwise
    // residual guard even if multiplying by a huge C could restore a signal.
    ContinuousStateSpace unresolved{(Matrix(2,2)<<-0x1p1000,1.,0.,-0x1p-1000).finished(),
        (Vector(2)<<0x1p-1000,0.).finished(),(Matrix(1,2)<<0x1p1000,0.).finished(),Matrix::Zero(1,1)};
    bool rejected=false;
    try{(void)frequency_response(unresolved,0.);}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"Unrepresentable triangular state cannot silently produce zero frequency response");

    // A true pole is singular independently of output or input ports. A
    // small but nonzero off-triangular coupling must not use the shortcut.
    sampled.A(1,1)=1.;sampled.B.resize(2,0);sampled.C.resize(0,2);sampled.D.resize(0,0);
    rejected=false;
    try{(void)frequency_response(sampled,0.);}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"Exact triangular pole remains singular even with empty ports");
    ContinuousStateSpace dense{(Matrix(2,2)<<-0x1p40,1.,0x1p-100,-0x1p-40).finished(),
        (Vector(2)<<0.,0x1p-40).finished(),(Matrix(1,2)<<0x1p40,1.).finished(),Matrix::Zero(1,1)};
    rejected=false;
    try{(void)frequency_response(dense,0.);}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"Any exact nonzero off-triangular coupling retains the general singularity test");
}

void test_discrete_large_angle_phase() {
    // Pure sample delay: H(z)=1/z. The represented-product FMA tail for
    // nextafter(2^59,+inf)*binary64(.1) is about -3.2 rad. The rounded
    // product alone points almost opposite to the exact-factor phase.
    // These references use exact rational binary64 factors and independently
    // evaluated 400-digit trigonometric argument reduction.
    struct Case {double w,ts,real,imag;};
    const Case cases[]={
        {std::nextafter(0x1p59,std::numeric_limits<double>::infinity()),.1,
         -.7258637184254498,-.6878385437539679},
        {std::nextafter(0x1p52,std::numeric_limits<double>::infinity()),.3,
         -.06909134383710726,.9976103378608216},
        {1e200,.3,.643612259423973,.7653517227518133},
        {0x1p100,.1,-.7758848717123774,.6308745246464368}
    };
    for(const auto& item:cases) {
        const DiscreteStateSpace delay{Matrix::Zero(1,1),Matrix::Ones(1,1),
            Matrix::Ones(1,1),Matrix::Zero(1,1),item.ts};
        Vector grid(4);grid<<item.w,-item.w,0.,std::acos(-1.)/item.ts;
        const auto batch=frequency_response(delay,grid);
        const Complex expected(item.real,item.imag);
        const Complex forward=frequency_response(delay,item.w)(0,0);
        const Complex backward=frequency_response(delay,-item.w)(0,0);
        near(std::abs(forward-expected),0.,3e-15,"Exact represented finite off-band angle product");
        near(std::abs(backward-std::conj(expected)),0.,3e-15,"Conjugate high-angle delay response");
        check(batch[0](0,0)==forward&&batch[1](0,0)==backward,
              "Scalar and batched exact-factor periodic phases agree");
        check(batch[2](0,0)==Complex(1.,0.)&&batch[3](0,0)==Complex(-1.,0.),
              "DC and explicit represented Nyquist endpoint remain exact");
    }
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
        test_linear_discrete_step_range();
        test_zoh_independent_range();
        test_nonlinear_derivative_and_offsets();
        test_nonlinear_derivative_range();
        test_nonlinear_derivative_nonuniform_nominal_values();
        test_fixed_and_adaptive_integration();
        test_runge_kutta_range_and_embedded_error();
        test_fixed_rk4_represented_elapsed_grid();
        test_autonomous_time_origin();
        test_nonlinear_discrete_step();
        test_analysis_and_frequency();
        test_rank_boundaries_and_blocks();
        test_separated_kalman_rank();
        test_diagonal_frequency_range();
    test_diagonal_complex_frequency_cancellation();
    test_triangular_frequency_range();
        test_discrete_large_angle_phase();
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

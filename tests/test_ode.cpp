#include <algorithm>
#include <cassert>
#include <cmath>
#include <control_library/ode.hpp>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>
#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "ODE check failed at line %d: %s\n", __LINE__, #condition);        \
            std::abort();                                                                          \
        }                                                                                          \
    } while (false)

using namespace control_library;

namespace {

void dormand_prince_embedded_error_regressions() {
    TimedOdeOptions options;
    options.initial_step = options.maximum_step = 1.0;
    options.maximum_steps = 1;
    options.absolute_tolerance = 1e-4;
    options.relative_tolerance = 0.0;
    const Vector offset = Vector::Constant(1, 0x1p53);
    const TimedRhs polynomial = [](double t, const Vector&) {
        return Vector::Constant(1, (t * t) * (t * t));
    };
    // Both endpoints round to the initial value at this offset. The exact
    // difference of the two quadrature increments is 71/270000.
    const auto rejected = integrate_dormand_prince(polynomial, offset, 0.0, 1.0, options);
    CHECK(rejected.status == NumericalStatus::max_iterations && rejected.rejected_steps == 1 &&
          rejected.accepted_steps == 0 && rejected.reached_time == 0.0 &&
          rejected.times.size() == 1 && rejected.states.size() == 1 &&
          rejected.state(0) == offset(0));

    // Constant RHS with unit integral. Test both a large derivative and a
    // large time interval so an intermediate integer numerator would overflow.
    const Vector zero = Vector::Zero(1);
    options.minimum_step = 0.0;
    for (double h : {0x1p-1016, 0x1p1023}) {
        options.initial_step = options.maximum_step = h;
        const TimedRhs constant = [rate = 1.0 / h](double, const Vector&) {
            return Vector::Constant(1, rate);
        };
        const auto result = integrate_dormand_prince(constant, zero, 0.0, h, options);
        CHECK(result.complete() && result.reached_time == h && result.accepted_steps == 1 &&
              result.rejected_steps == 0 && std::abs(result.state(0) - 1.) < 4e-15);
    }

    // Only the two stages at the endpoint see the negative derivative.
    // Unweighted stage differences overflow, but both increments are finite.
    constexpr double h = 0x1p-1022;
    constexpr double positive = 0x1p1019;
    constexpr double negative = -std::numeric_limits<double>::max();
    const TimedRhs jump_at_endpoint = [=](double t, const Vector&) {
        return Vector::Constant(1, t < h ? positive : negative);
    };
    options.initial_step = options.maximum_step = h;
    options.absolute_tolerance = 0.1;
    const auto opposite = integrate_dormand_prince(jump_at_endpoint, zero, 0.0, h, options);
    const double expected = (73. / 84.) * (h * positive) + (11. / 84.) * (h * negative);
    CHECK(opposite.complete() && opposite.accepted_steps == 1 &&
          std::abs(opposite.state(0) - expected) < 4e-15);
}

void implicit_newton_factorization_regressions() {
    const Vector zero = Vector::Zero(1);
    TimedOdeOptions options;
    options.initial_step = options.maximum_step = 0.25;
    options.absolute_tolerance = 0.1;
    options.relative_tolerance = 0.0;
    const TimedRhs time_dependent = [](double t, const Vector& x) {
        return Vector::Constant(1, (1.0 + t) * x(0) + 1.0);
    };
    std::vector<double> jacobian_times;
    const TimedJacobian timed_jacobian = [&](double t, const Vector&) {
        jacobian_times.push_back(t);
        return Matrix::Constant(1, 1, 1.0 + t);
    };
    const auto changing = integrate_implicit_euler(time_dependent, timed_jacobian, zero,
                                                   0.0, 0.25, options);
    // Two equal half steps use different Jacobians. Their scalar implicit
    // solutions are 8/55 and 476/1485.
    CHECK(changing.complete() && changing.accepted_steps == 1 && changing.rejected_steps == 0);
    CHECK(std::abs(changing.state(0) - 476.0 / 1485.0) < 1e-14);
    CHECK((jacobian_times == std::vector<double>{0.25, 0.125, 0.25}));

    const auto rate = [](double t) { return t <= 0.25 ? -1.0 : 4.0; };
    const TimedRhs piecewise = [rate](double t, const Vector& x) {
        return Vector::Constant(1, rate(t) * x(0) + 1.0);
    };
    const TimedJacobian piecewise_jacobian = [rate](double t, const Vector&) {
        return Matrix::Constant(1, 1, rate(t));
    };
    const auto singular = integrate_implicit_euler(piecewise, piecewise_jacobian, zero,
                                                   0.0, 0.5, options);
    CHECK(singular.status == NumericalStatus::numerical_failure && singular.accepted_steps == 1);
    CHECK(singular.reached_time == 0.25 && singular.times.size() == 2 &&
          singular.states.size() == 2 && std::abs(singular.state(0) - 17.0 / 81.0) < 1e-14);
    CHECK(singular.states.back().isApprox(singular.state, 0.0));

    const double limit = std::numeric_limits<double>::max();
    const TimedRhs extreme = [limit](double, const Vector& x) {
        return Vector::Constant(1, 1.0 - limit * x(0));
    };
    const TimedJacobian extreme_jacobian = [limit](double, const Vector&) {
        return Matrix::Constant(1, 1, -limit);
    };
    options.initial_step = options.maximum_step = 2.0;
    const auto overflow = integrate_implicit_euler(extreme, extreme_jacobian, zero,
                                                   0.0, 2.0, options);
    CHECK(overflow.status == NumericalStatus::numerical_failure && overflow.reached_time == 0.0 &&
          overflow.times.size() == 1 && overflow.states.size() == 1 && overflow.state.isZero());

    const Vector initial = (Vector(2) << 0.75, 0.5).finished();
    options.initial_step = options.maximum_step = 0.25;
    options.absolute_tolerance = 5.0;
    for (double shear : {1.0, 20.0}) {
        Matrix dynamics(2, 2);
        dynamics << -2.0, shear, 0.0, -3.0;
        const auto result = integrate_implicit_euler(
            [&](double, const Vector& state) { return dynamics * state; },
            [&](double, const Vector&) { return dynamics; }, initial, 0.0, 0.25, options);
        // The small shear certifies diagonal dominance. The large shear
        // requires complete pivoting. Both accept the same half-step formula.
        Vector expected = initial;
        for (int step = 0; step < 2; ++step) {
            expected(1) /= 1.375;
            expected(0) = (expected(0) + 0.125 * shear * expected(1)) / 1.25;
        }
        CHECK(result.complete() && result.accepted_steps == 1 && result.rejected_steps == 0);
        CHECK((result.state - expected).stableNorm() < 2e-15);
    }

    Matrix near_singular = Matrix::Zero(2, 2);
    near_singular(0, 0) = 4.0 * (1.0 - 0x1p-52);
    const auto ill_conditioned = integrate_implicit_euler(
        [&](double, const Vector& state) { return near_singular * state + Vector::Ones(2); },
        [&](double, const Vector&) { return near_singular; }, initial, 0.0, 0.25, options);
    CHECK(ill_conditioned.status == NumericalStatus::numerical_failure);
    CHECK(ill_conditioned.accepted_steps == 0 && ill_conditioned.times.size() == 1 &&
          ill_conditioned.state.isApprox(initial, 0.0));
}

void implicit_endpoint_reuse_regressions() {
    const Vector initial = Vector::Zero(1);
    const TimedJacobian jac = [](double, const Vector&) { return Matrix::Zero(1, 1); };
    Eigen::Index rhs_calls = 0;
    const TimedRhs forcing = [&](double t, const Vector&) {
        ++rhs_calls;
        return Vector::Constant(1, 1.0 + 2.0 * t);
    };
    TimedOdeOptions options;
    options.initial_step = 0.6;
    options.absolute_tolerance = 0.005;
    options.relative_tolerance = 0.0;
    const auto rejected = integrate_implicit_euler(forcing, jac, initial, 0.0, 0.6, options);
    CHECK(rejected.complete() && rejected.rejected_steps >= 1);
    CHECK(rhs_calls == 1 + rejected.newton_iterations);
    double accumulated = 0.0;
    for (std::size_t j = 1; j < rejected.times.size(); ++j) {
        const double start = rejected.times[j - 1], end = rejected.times[j];
        const double mid = start + (end - start) / 2.0;
        accumulated += (mid - start) * (1.0 + 2.0 * mid) +
                       (end - mid) * (1.0 + 2.0 * end);
        CHECK(std::abs(rejected.states[j](0) - accumulated) < 3e-15);
    }

    rhs_calls = 0;
    options.initial_step = options.maximum_step = 0.25;
    options.absolute_tolerance = 0.1;
    options.maximum_newton_iterations = 1;
    options.events = {{[](double t, const Vector&) { return t - 0.375; },
                       ODEEventDirection::rising, true}};
    const auto stopped = integrate_implicit_euler(forcing, jac, initial, 0.0, 0.5, options);
    // The final residual check supplies each endpoint derivative when Newton
    // has just one iteration. Hermite interpolation gives 9/16 at the event.
    CHECK(stopped.complete() && stopped.reached_time == 0.375 && stopped.events.size() == 1);
    CHECK(stopped.accepted_steps == 2 && stopped.newton_iterations == 6 && rhs_calls == 13);
    CHECK(std::abs(stopped.state(0) - 0.5625) < 3e-15);

    options.events = {{[](double t, const Vector&) {
        if (t > 0.25)
            return std::numeric_limits<double>::quiet_NaN();
        return 1.0;
    }}};
    const auto failed = integrate_implicit_euler(forcing, jac, initial, 0.0, 0.5, options);
    CHECK(failed.status == NumericalStatus::numerical_failure && failed.accepted_steps == 1);
    CHECK(failed.reached_time == 0.25 && failed.times.size() == 2 && failed.states.size() == 2);
    CHECK(std::abs(failed.state(0) - 0.34375) < 3e-15 && failed.events.empty());

    rhs_calls = 0;
    options.events.clear();
    options.initial_step = options.maximum_step = 1.0;
    const double late = 0x1p52;
    const TimedRhs unit = [&](double, const Vector&) {
        ++rhs_calls;
        return Vector::Ones(1);
    };
    const auto collapsed = integrate_implicit_euler(unit, jac, initial, late, late + 1.0, options);
    CHECK(collapsed.complete() && collapsed.accepted_steps == 1 && collapsed.state(0) == 1.0);
    CHECK(rhs_calls == 3 && collapsed.newton_iterations == 1);
}

void implicit_difference_probe_regressions() {
    const Vector initial = (Vector(2) << 1.0, 2.0).finished();
    const Vector rate = (Vector(2) << 1.0, -2.0).finished();
    const Vector expected = initial + 0.5 * rate;
    TimedOdeOptions options;
    options.initial_step = options.maximum_step = 0.5;
    options.absolute_tolerance = 1e-12;
    options.relative_tolerance = 0.0;
    std::vector<std::pair<double, Vector>> trace;
    const TimedRhs rhs = [&](double t, const Vector& state) {
        trace.emplace_back(t, state);
        return rate;
    };
    const auto result = integrate_implicit_euler(rhs, {}, initial, 0.0, 0.5, options);
    CHECK(result.complete() && result.accepted_steps == 1 && result.rejected_steps == 0);
    CHECK(result.newton_iterations == 6 && trace.size() == 19);
    CHECK(result.state == expected);

    // Each of the full step and two half steps has one Jacobian evaluation.
    // Each probe must change just its own coordinate, in either sign order.
    for (std::size_t step = 0; step < 3; ++step) {
        const std::size_t base_index = 1 + 6 * step;
        const Vector base = step == 2 ? (initial + 0.25 * rate).eval() : initial;
        const double end = step == 1 ? 0.25 : 0.5;
        CHECK(trace[base_index].first == end && trace[base_index].second == base);
        for (Eigen::Index col = 0; col < 2; ++col) {
            const auto& first = trace[base_index + 1 + 2 * col];
            const auto& second = trace[base_index + 2 + 2 * col];
            const double perturbation = 0x1p-26 * std::max(1.0, std::abs(base(col)));
            Vector plus = base, minus = base;
            plus(col) += perturbation;
            minus(col) -= perturbation;
            CHECK(first.first == end && second.first == end);
            CHECK((first.second == plus && second.second == minus) ||
                  (first.second == minus && second.second == plus));
        }
    }

    for (const bool wrong_size : {false, true}) {
        const TimedRhs invalid_probe = [&](double t, const Vector& state) -> Vector {
            if (t > 0.5 && state != expected) {
                if (wrong_size)
                    return Vector::Zero(1);
                return Vector::Constant(2, std::numeric_limits<double>::quiet_NaN());
            }
            return rate;
        };
        const auto failed = integrate_implicit_euler(invalid_probe, {}, initial, 0.0, 1.0, options);
        CHECK(failed.status == NumericalStatus::numerical_failure && failed.accepted_steps == 1);
        CHECK(failed.reached_time == 0.5 && failed.state == expected);
        CHECK(failed.times.size() == 2 && failed.states.size() == 2);
        CHECK(failed.states.back() == expected);
        CHECK(failed.message == "RHS returned wrong-sized or non-finite value");
    }
}

void implicit_difference_range_regressions() {
    TimedOdeOptions options;
    options.initial_step = options.maximum_step = 1.0;
    options.absolute_tolerance = 1.0;
    options.relative_tolerance = 0.0;
    const double limit = std::numeric_limits<double>::max();
    for (const double sign : {-1., 1.}) {
        // The outward probe exceeds the representable range. The inward
        // probe gives the constant RHS's derivative of zero.
        const Vector initial = Vector::Constant(1, sign * limit);
        const TimedRhs constant = [=](double, const Vector&) {
            return Vector::Constant(1, -sign * 0x1p972);
        };
        const auto result = integrate_implicit_euler(constant, {}, initial, 0.0, 1.0, options);
        CHECK(result.complete() && result.accepted_steps == 1 && result.rejected_steps == 0);
        CHECK(result.state(0) == sign * (limit - 0x1p972));
    }

    // Both probe values are finite but their difference reaches 2^1024.
    // The full-step decrement is 9 ulps and the two half steps give 10.
    constexpr double origin = 0x1p958;
    constexpr double spacing = 0x1p905;
    constexpr double end = 0x1p-91;
    options.initial_step = options.maximum_step = end;
    options.minimum_step = 0.0;
    options.absolute_tolerance = 2.0 * spacing;
    const TimedRhs stiff = [origin](double, const Vector& state) {
        return Vector::Constant(1, -0x1p91 * (state(0) - origin) - 18.0 * 0x1p996);
    };
    const auto result = integrate_implicit_euler(stiff, {}, Vector::Constant(1, origin), 0.0, end, options);
    CHECK(result.complete() && result.accepted_steps == 1 && result.rejected_steps == 0);
    CHECK(result.state(0) == origin - 10.0 * spacing);
}

} // namespace

int main() {
    dormand_prince_embedded_error_regressions();
    implicit_newton_factorization_regressions();
    implicit_endpoint_reuse_regressions();
    implicit_difference_probe_regressions();
    implicit_difference_range_regressions();
    Vector x(1);
    x << 1.;
    TimedOdeOptions o;
    o.absolute_tolerance = 1e-8;
    o.relative_tolerance = 1e-7;
    o.requested_times = {.25, .75};
    auto f = [](double t, const Vector& x) {
        Vector y(1);
        y << t * x[0];
        return y;
    };
    auto r = integrate_dormand_prince(f, x, 0., 1., o);
    CHECK(r.complete());
    CHECK(std::abs(r.state[0] - std::exp(.5)) < 2e-6);
    CHECK(std::find(r.times.begin(), r.times.end(), .25) != r.times.end());

    TimedOdeOptions fixed_steps;
    fixed_steps.initial_step = fixed_steps.maximum_step = 0.25;
    fixed_steps.absolute_tolerance = 1e-12;
    fixed_steps.relative_tolerance = 1e-12;
    fixed_steps.requested_times = {0.25, 0.75};
    int fixed_rhs_calls = 0;
    const TimedRhs counted_unit = [&fixed_rhs_calls](double, const Vector& state) {
        ++fixed_rhs_calls;
        return Vector::Ones(state.size());
    };
    const auto fixed_run = integrate_dormand_prince(counted_unit, x, 0.0, 1.0, fixed_steps);
    CHECK(fixed_run.complete() && fixed_run.accepted_steps == 4 && fixed_run.rejected_steps == 0);
    CHECK(fixed_rhs_calls == 25 && std::abs(fixed_run.state[0] - 2.0) < 1e-14);

    auto limited_steps = fixed_steps;
    limited_steps.maximum_steps = 1;
    int limited_rhs_calls = 0;
    const TimedRhs limited_unit = [&limited_rhs_calls](double, const Vector& state) {
        ++limited_rhs_calls;
        return Vector::Ones(state.size());
    };
    const auto limited_run = integrate_dormand_prince(limited_unit, x, 0.0, 1.0, limited_steps);
    CHECK(limited_run.status == NumericalStatus::max_iterations && limited_run.accepted_steps == 1);
    CHECK(limited_run.reached_time == 0.25 && std::abs(limited_run.state[0] - 1.25) < 1e-14);
    CHECK(limited_rhs_calls == 7);

    int reverse_rhs_calls = 0;
    const TimedRhs reverse_unit = [&reverse_rhs_calls](double, const Vector& state) {
        ++reverse_rhs_calls;
        return Vector::Ones(state.size());
    };
    const auto reverse_run = integrate_dormand_prince(reverse_unit, x, 1.0, 0.0, fixed_steps);
    CHECK(reverse_run.complete() && reverse_run.accepted_steps == 4 && reverse_run.rejected_steps == 0);
    CHECK(reverse_rhs_calls == 25 && std::abs(reverse_run.state[0]) < 1e-14);

    int nonterminal_rhs_calls = 0;
    const TimedRhs nonterminal_unit = [&nonterminal_rhs_calls](double, const Vector& state) {
        ++nonterminal_rhs_calls;
        return Vector::Ones(state.size());
    };
    auto nonterminal_options = fixed_steps;
    nonterminal_options.events = {{[](double time, const Vector&) { return time - 0.5; },
                                   ODEEventDirection::rising, false}};
    const auto nonterminal_run =
        integrate_dormand_prince(nonterminal_unit, x, 0.0, 1.0, nonterminal_options);
    CHECK(nonterminal_run.complete() && nonterminal_run.events.size() == 1 &&
          nonterminal_run.accepted_steps == 4);
    CHECK(nonterminal_rhs_calls == 25 && std::abs(nonterminal_run.state[0] - 2.0) < 1e-14);

    TimedOdeOptions rejecting_steps;
    rejecting_steps.initial_step = rejecting_steps.maximum_step = 0.8;
    rejecting_steps.absolute_tolerance = 1e-11;
    rejecting_steps.relative_tolerance = 1e-10;
    rejecting_steps.requested_times = {0.5};
    int rejected_rhs_calls = 0;
    const TimedRhs counted_decay = [&rejected_rhs_calls](double, const Vector& state) {
        ++rejected_rhs_calls;
        return -2.0 * state;
    };
    const auto rejected_run =
        integrate_dormand_prince(counted_decay, x, 0.0, 1.0, rejecting_steps);
    const auto rejected_attempts = rejected_run.accepted_steps + rejected_run.rejected_steps;
    CHECK(rejected_run.complete() && rejected_run.rejected_steps > 0);
    CHECK(rejected_rhs_calls == 6 * rejected_attempts + 1);
    CHECK(std::find(rejected_run.times.begin(), rejected_run.times.end(), 0.5) !=
          rejected_run.times.end());
    CHECK(std::abs(rejected_run.state[0] - std::exp(-2.0)) < 1e-9);

    int event_rhs_calls = 0;
    const TimedRhs counted_event_decay = [&event_rhs_calls](double, const Vector& state) {
        ++event_rhs_calls;
        return -state;
    };

    // Repeated stage-buffer reuse must preserve a coupled sequence of
    // accepted states and exact requested sample times.
    constexpr Eigen::Index dimensions = 24;
    Matrix diagonal = Matrix::Zero(dimensions, dimensions);
    Vector initial = Vector::LinSpaced(dimensions, 0.5, 1.5);
    for (Eigen::Index i = 0; i < dimensions; ++i) {
        diagonal(i, i) = -0.02 * static_cast<double>(i + 1);
    }
    TimedOdeOptions samples;
    samples.absolute_tolerance = 1e-10;
    samples.relative_tolerance = 1e-9;
    samples.requested_times = {0.25, 0.5, 0.75};
    const auto linear_rhs = [&diagonal](double, const Vector& state) { return diagonal * state; };
    const auto sampled = integrate_dormand_prince(linear_rhs, initial, 0.0, 1.0, samples);
    CHECK(sampled.complete() && sampled.reached_time == 1.0);
    for (double requested_time : samples.requested_times) {
        const auto found = std::find(sampled.times.begin(), sampled.times.end(), requested_time);
        CHECK(found != sampled.times.end());
        const auto index = static_cast<std::size_t>(found - sampled.times.begin());
        Vector exact(dimensions);
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            exact(i) = initial(i) * std::exp(diagonal(i, i) * requested_time);
        }
        CHECK((sampled.states[index] - exact).stableNorm() < 1e-7);
    }

    TimedOdeOptions ev;
    ODEEvent e;
    e.value = [](double, const Vector& x) { return x[0] - .5; };
    e.direction = ODEEventDirection::falling;
    e.terminal = true;
    ev.events.push_back(e);
    auto hit = integrate_dormand_prince(counted_event_decay, x, 0., 3., ev);
    CHECK(hit.complete());
    CHECK(hit.events.size() == 1);
    CHECK(std::abs(hit.reached_time - std::log(2.)) < 1e-5);
    CHECK(event_rhs_calls == 6 * (hit.accepted_steps + hit.rejected_steps) + 1);
    auto decay = [](double, const Vector& x) { return -x; };
    Vector xr(1);
    xr << .25;
    auto rev = integrate_dormand_prince(decay, xr, 2., 0., ev);
    CHECK(rev.complete());
    CHECK(rev.events.size() == 1);
    CHECK(std::abs(rev.reached_time - (2. - std::log(2.))) < 1e-5);
    TimedJacobian j = [](double, const Vector&) {
        Matrix m(1, 1);
        m << -1000.;
        return m;
    };
    auto stiff_decay = [](double, const Vector& x) { return -1000. * x; };
    auto stiff = integrate_implicit_euler(stiff_decay, j, x, 0., 1., o);
    CHECK(stiff.complete());
    CHECK(stiff.rejected_steps > 0);
    CHECK(std::find(stiff.times.begin(), stiff.times.end(), .25) != stiff.times.end());

    const TimedRhs nonlinear = [](double, const Vector& state) {
        Vector derivative(2);
        derivative << -state[0] * state[0] + 0.1 * state[1],
            -0.5 * state[1] * state[1] - 0.1 * state[0];
        return derivative;
    };
    const TimedJacobian nonlinear_jacobian = [](double, const Vector& state) {
        Matrix result = Matrix::Zero(2, 2);
        result(0, 0) = -2.0 * state[0];
        result(0, 1) = 0.1;
        result(1, 0) = -0.1;
        result(1, 1) = -state[1];
        return result;
    };
    Vector nonlinear_initial(2);
    nonlinear_initial << 0.8, 0.6;
    TimedOdeOptions reference_options;
    reference_options.absolute_tolerance = 1e-12;
    reference_options.relative_tolerance = 1e-11;
    reference_options.maximum_step = 0.01;
    const auto nonlinear_reference =
        integrate_dormand_prince(nonlinear, nonlinear_initial, 0.0, 0.4, reference_options);
    CHECK(nonlinear_reference.complete());
    TimedOdeOptions nonlinear_options;
    nonlinear_options.absolute_tolerance = 1e-6;
    nonlinear_options.relative_tolerance = 1e-6;
    nonlinear_options.initial_step = nonlinear_options.maximum_step = 0.05;
    const auto analytic_newton = integrate_implicit_euler(
        nonlinear, nonlinear_jacobian, nonlinear_initial, 0.0, 0.4, nonlinear_options);
    const auto numeric_newton =
        integrate_implicit_euler(nonlinear, {}, nonlinear_initial, 0.0, 0.4, nonlinear_options);
    CHECK(analytic_newton.complete() && numeric_newton.complete());
    CHECK(analytic_newton.newton_iterations > 0 && numeric_newton.newton_iterations > 0);
    CHECK((analytic_newton.state - nonlinear_reference.state).stableNorm() < 5e-4);
    CHECK((numeric_newton.state - nonlinear_reference.state).stableNorm() < 5e-4);

    auto ihit = integrate_implicit_euler(decay, {}, x, 0., 2., ev);
    CHECK(ihit.complete());
    CHECK(ihit.events.size() == 1);
    CHECK(std::abs(ihit.reached_time - std::log(2.)) < 2e-3);
    // Roots are ordered by integration progress, and tiny values must not underflow in sign tests.
    TimedOdeOptions roots;
    ODEEvent late;
    late.value = [](double t, const Vector&) { return t - .75; };
    late.terminal = true;
    ODEEvent early;
    early.value = [](double t, const Vector&) { return 1e-200 * (t - .25); };
    early.terminal = true;
    roots.events = {late, early};
    auto ordered = integrate_dormand_prince(
        [](double, const Vector& x) { return Vector::Zero(x.size()); }, x, 0., 1., roots);
    CHECK(ordered.complete());
    CHECK(ordered.events.size() == 1);
    CHECK(ordered.events[0].event_index == 1);
    CHECK(std::abs(ordered.reached_time - .25) < 1e-8);
    auto ordered_i = integrate_implicit_euler(
        [](double, const Vector& x) { return Vector::Zero(x.size()); }, {}, x, 0., 1., roots);
    CHECK(ordered_i.complete());
    CHECK(ordered_i.events.size() == 1);
    CHECK(ordered_i.events[0].event_index == 1);
    CHECK(std::abs(ordered_i.reached_time - .25) < 1e-8);
    Vector large0(2);
    large0 << 1e8, 0.;
    TimedJacobian zero_j = [](double, const Vector&) { return Matrix::Zero(2, 2); };
    auto mixed = integrate_implicit_euler(
        [](double, const Vector&) {
            Vector v(2);
            v << 0., 1.;
            return v;
        },
        zero_j, large0, 0., 1.);
    CHECK(mixed.complete());
    CHECK(std::abs(mixed.state[1] - 1.) < 2e-5);
    Vector one(1);
    one << 0.;
    auto unit = [](double, const Vector&) {
        Vector v(1);
        v << 1.;
        return v;
    };
    double large_t = 1e16;
    TimedOdeOptions coarse;
    coarse.initial_step = .25;
    auto big = integrate_dormand_prince(unit, one, large_t, large_t + 4., coarse);
    CHECK(big.complete());
    CHECK(big.reached_time == large_t + 4.);
    CHECK(std::abs(big.state[0] - 4.) < 1e-12);
    auto big_i = integrate_implicit_euler(unit, {}, one, large_t, large_t + 4., coarse);
    CHECK(big_i.complete());
    CHECK(big_i.reached_time == large_t + 4.);
    CHECK(std::abs(big_i.state[0] - 4.) < 1e-12);
    TimedOdeOptions fail;
    fail.initial_step = .1;
    fail.maximum_newton_iterations = 1;
    TimedJacobian wrong = [](double, const Vector&) { return Matrix::Zero(2, 2); };
    auto bad = integrate_implicit_euler(stiff_decay, wrong, x, 0., 1., fail);
    CHECK(!bad.complete());

    for (bool implicit : {false, true}) {
        const auto solve = [&](double start, double stop, const TimedOdeOptions& options) {
            const TimedRhs checked = [&](double t, const Vector& state) {
                CHECK(t >= std::min(start, stop) && t <= std::max(start, stop));
                return unit(t, state);
            };
            return implicit ? integrate_implicit_euler(checked, {}, one, start, stop, options)
                            : integrate_dormand_prince(checked, one, start, stop, options);
        };
        // t + (target - t) rounds to either side of target for these intervals.
        TimedOdeOptions grid;
        grid.initial_step = 1.0;
        for (double start : {-0.3, -0.6, 0.3, 0.6}) {
            const double target = start < 0 ? 0.1 : -0.1;
            const auto clipped = solve(start, target, grid);
            CHECK(clipped.complete() && clipped.reached_time == target);
            CHECK(std::abs(clipped.state[0] - (target - start)) < 1e-14);
        }
        grid.requested_times = {0.8, 0.1, 0.8, 0.2};
        const auto sampled = solve(-0.3, 1.0, grid);
        CHECK(sampled.complete() && sampled.reached_time == 1.0);
        for (double t : grid.requested_times)
            CHECK(std::count(sampled.times.begin(), sampled.times.end(), t) == 1);
        for (std::size_t k = 0; k < sampled.times.size(); ++k)
            CHECK(std::abs(sampled.states[k][0] - (sampled.times[k] + 0.3)) < 1e-14);

        grid.events = {{[](double t, const Vector&) { return t - 0.1; },
                        ODEEventDirection::rising, true}};
        const auto stopped = solve(-0.3, 1.0, grid);
        CHECK(stopped.complete() && stopped.reached_time == 0.1);
        CHECK(stopped.events.size() == 1 && stopped.events[0].time == 0.1);
        grid.events = {{[](double, const Vector&) -> double { throw 7; }}};
        const auto failed = solve(0.0, 1.0, grid);
        CHECK(failed.status == NumericalStatus::numerical_failure && !failed.message.empty());
        grid.events.clear();
        grid.absolute_tolerance = std::numeric_limits<double>::infinity();
        CHECK(solve(0.0, 1.0, grid).status == NumericalStatus::numerical_failure);
    }

    // Each increment is below the local tolerance. Both Newton solves used to
    // return the initial guess, yielding zero estimated error but x(1) = 0.
    TimedOdeOptions small;
    small.maximum_step = small.initial_step = 1.0 / 1024;
    small.absolute_tolerance = 1e-3;
    const auto drift = integrate_implicit_euler(unit, {}, one, 0.0, 1.0, small);
    CHECK(drift.complete() && std::abs(drift.state[0] - 1.0) < 1e-14);

    // The full step is 0.01 and two half steps give 0.0075. The accepted
    // final step must not fail just because the next proposal would be smaller.
    TimedOdeOptions last;
    last.initial_step = last.minimum_step = 0.1;
    last.absolute_tolerance = 0.0026;
    auto time_rhs = [](double t, const Vector&) { return Vector::Constant(1, t); };
    const auto done = integrate_implicit_euler(time_rhs, {}, one, 0.0, 0.1, last);
    CHECK(done.complete() && std::abs(done.state[0] - 0.0075) < 1e-14);
    CHECK(integrate_implicit_euler(time_rhs, {}, one, 0.0, 0.05, last).status ==
          NumericalStatus::tolerance_not_met);
}

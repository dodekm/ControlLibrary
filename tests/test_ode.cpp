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

void sdirk2_stability_order_and_stiffness() {
    const TimedRhs decay = [](double, const Vector& state) { return -3. * state; };
    const TimedJacobian jac = [](double, const Vector&) { return Matrix::Constant(1, 1, -3.); };
    const Vector initial = Vector::Ones(1);
    TimedOdeOptions fixed;
    fixed.absolute_tolerance = 1.;
    fixed.relative_tolerance = 0.;
    fixed.initial_step = fixed.maximum_step = .25;
    // Accepted state is TWO second-order half steps, not the full trial.
    // This rational stability function follows directly from the tableau.
    const auto stability = [](double z) {
        const double gamma = 1. - 1. / std::sqrt(2.);
        const double denominator = 1. - gamma * z;
        return (1. + (1. - 2. * gamma) * z) / (denominator * denominator);
    };
    const auto one = integrate_sdirk2(decay, jac, initial, 0., .25, fixed);
    CHECK(one.complete() && one.accepted_steps == 1 && one.rejected_steps == 0);
    const double stage = stability(-3. * .125);
    CHECK(std::abs(one.state(0) - stage * stage) < 2e-15);

    double previous_error = 0.;
    for (double h : {.25, .125, .0625}) {
        fixed.initial_step = fixed.maximum_step = h;
        const auto result = integrate_sdirk2(decay, jac, initial, 0., 1., fixed);
        CHECK(result.complete() && result.rejected_steps == 0);
        CHECK(result.accepted_steps == static_cast<Eigen::Index>(1. / h));
        const double error = std::abs(result.state(0) - std::exp(-3.));
        if (previous_error > 0.)
            CHECK(previous_error / error > 3.8 && previous_error / error < 4.3);
        previous_error = error;
    }

    // Tightening the local tolerance should require more work and improve
    // the global accuracy on this smooth, exactly soluble test equation.
    TimedOdeOptions loose;
    loose.initial_step = loose.maximum_step = .5;
    loose.absolute_tolerance = 1e-3;
    loose.relative_tolerance = 0.;
    const auto coarse = integrate_sdirk2(decay, jac, initial, 0., 1., loose);
    loose.absolute_tolerance = 1e-7;
    const auto fine = integrate_sdirk2(decay, jac, initial, 0., 1., loose);
    const double coarse_error = std::abs(coarse.state(0) - std::exp(-3.));
    const double fine_error = std::abs(fine.state(0) - std::exp(-3.));
    CHECK(coarse.complete() && fine.complete() && fine.accepted_steps > coarse.accepted_steps &&
          fine_error < coarse_error / 20.);

    // L-stability strongly attenuates a stiff transient even at one large
    // step with a deliberately loose tolerance. It does not imply positivity
    // of the internal stages, so compare the documented rational formula.
    constexpr double rate = -10000.;
    const TimedRhs very_stiff = [rate](double, const Vector& state) { return rate * state; };
    const TimedJacobian stiff_jac = [rate](double, const Vector&) {
        return Matrix::Constant(1, 1, rate);
    };
    fixed.initial_step = fixed.maximum_step = .5;
    const auto damped = integrate_sdirk2(very_stiff, stiff_jac, initial, 0., .5, fixed);
    const double stiff_stage = stability(rate * .25);
    CHECK(damped.complete() && damped.accepted_steps == 1 && damped.rejected_steps == 0);
    CHECK(std::abs(damped.state(0) - stiff_stage * stiff_stage) < 1e-12);
    CHECK(std::abs(damped.state(0)) < 1e-5);

    // Stiff nonautonomous manufactured solution x(t)=cos(t).
    TimedOdeOptions adaptive;
    adaptive.initial_step = .5;
    adaptive.absolute_tolerance = 1e-9;
    adaptive.relative_tolerance = 1e-7;
    adaptive.requested_times = {.2, .5, .8};
    const TimedRhs manufactured = [](double t, const Vector& state) {
        return Vector::Constant(1, -1000. * (state(0) - std::cos(t)) - std::sin(t));
    };
    const TimedJacobian manufactured_jac = [](double, const Vector&) {
        return Matrix::Constant(1, 1, -1000.);
    };
    for (const TimedJacobian& derivative : {manufactured_jac, TimedJacobian{}}) {
        const auto result = integrate_sdirk2(manufactured, derivative, initial, 0., 1., adaptive);
        CHECK(result.complete() && result.rejected_steps > 0);
        CHECK(std::abs(result.state(0) - std::cos(1.)) < 2e-6);
        for (double t : adaptive.requested_times) {
            const auto at = std::find(result.times.begin(), result.times.end(), t);
            CHECK(at != result.times.end());
            CHECK(std::abs(result.states[static_cast<std::size_t>(at - result.times.begin())](0) -
                           std::cos(t)) < 2e-6);
        }
    }

    Matrix a(2, 2);
    a << -200., 40., 0., -3.;
    const auto reference = [](double t) { return (Vector(2) << std::sin(t), std::exp(-t)).finished(); };
    const TimedRhs coupled = [&](double t, const Vector& state) -> Vector {
        const Vector derivative = (Vector(2) << std::cos(t), -std::exp(-t)).finished();
        return a * (state - reference(t)) + derivative;
    };
    const TimedJacobian coupled_jac = [&](double, const Vector&) { return a; };
    const auto coupled_result = integrate_sdirk2(coupled, coupled_jac, reference(0.), 0., 1., adaptive);
    CHECK(coupled_result.complete() &&
          (coupled_result.state - reference(1.)).stableNorm() < 3e-6);
}

void sdirk2_clock_events_and_failed_trials() {
    const TimedRhs unit = [](double, const Vector&) { return Vector::Ones(1); };
    const TimedJacobian zero_jac = [](double, const Vector&) { return Matrix::Zero(1, 1); };
    const Vector zero = Vector::Zero(1);
    TimedOdeOptions o;
    o.initial_step = o.maximum_step = .25;
    o.requested_times = {.5, .75};
    o.events = {{[](double, const Vector& state) { return state(0) - .625; },
                 ODEEventDirection::rising, true}};
    const auto forward = integrate_sdirk2(unit, zero_jac, zero, 0., 1., o);
    CHECK(forward.complete() && forward.events.size() == 1 &&
          std::abs(forward.reached_time - .625) < 1e-12 &&
          std::abs(forward.state(0) - .625) < 1e-12);
    CHECK(std::find(forward.times.begin(), forward.times.end(), .5) != forward.times.end());
    CHECK(std::find(forward.times.begin(), forward.times.end(), .75) == forward.times.end());
    const auto backward = integrate_sdirk2(unit, {}, Vector::Ones(1), 1., 0., o);
    CHECK(backward.complete() && backward.events.size() == 1 &&
          std::abs(backward.reached_time - .625) < 1e-12 &&
          std::abs(backward.state(0) - .625) < 1e-12);
    CHECK(std::find(backward.times.begin(), backward.times.end(), .75) != backward.times.end());
    CHECK(std::find(backward.times.begin(), backward.times.end(), .5) == backward.times.end());

    o.events.clear();
    o.requested_times.clear();
    o.initial_step = o.maximum_step = 1.;
    o.minimum_step = 0.;
    const double late = 0x1p52;
    const auto adjacent = integrate_sdirk2(unit, zero_jac, zero, late, late + 1., o);
    CHECK(adjacent.complete() && adjacent.accepted_steps == 1 &&
          adjacent.reached_time == late + 1. && std::abs(adjacent.state(0) - 1.) < 2e-15);

    // A subnormal stage length must not be rounded to zero before multiplying
    // a large derivative. The independent integral is representable.
    const double tiny_h = 0x1p-1073;
    o.initial_step = o.maximum_step = tiny_h;
    o.absolute_tolerance = 1e-20;
    o.relative_tolerance = 0.;
    const TimedRhs fast = [](double, const Vector&) { return Vector::Constant(1, 0x1p1020); };
    const auto tiny = integrate_sdirk2(fast, zero_jac, zero, 0., tiny_h, o);
    CHECK(tiny.complete() && tiny.reached_time == tiny_h &&
          std::abs(tiny.state(0) - 0x1p-53) < 1e-28);

    // The local tolerance exceeds each update, but it must not suppress a
    // nonzero derivative in repeated stages.
    o.initial_step = o.maximum_step = 1. / 1024.;
    o.absolute_tolerance = 1e-3;
    const auto drift = integrate_sdirk2(unit, zero_jac, zero, 0., 1., o);
    CHECK(drift.complete() && std::abs(drift.state(0) - 1.) < 1e-13);

    // A failed finite Newton trial must shrink and recover, not commit a
    // provisional stage. The exact solution for x'=-x^2, x(0)=1 is 1/(1+t).
    o.initial_step = o.maximum_step = .5;
    o.maximum_newton_iterations = 1;
    o.absolute_tolerance = 1e-5;
    const TimedRhs nonlinear = [](double, const Vector& x) {
        return Vector::Constant(1, -x(0) * x(0));
    };
    const TimedJacobian nonlinear_jac = [](double, const Vector& x) {
        return Matrix::Constant(1, 1, -2. * x(0));
    };
    const auto recovered = integrate_sdirk2(nonlinear, nonlinear_jac, Vector::Ones(1), 0., .5, o);
    CHECK(recovered.complete() && recovered.rejected_steps > 0 &&
          std::abs(recovered.state(0) - 2. / 3.) < 5e-4);
    CHECK(recovered.times.size() == static_cast<std::size_t>(recovered.accepted_steps + 1));
    CHECK(recovered.states.back().isApprox(recovered.state, 0.));

    o.initial_step = o.maximum_step = .25;
    o.maximum_newton_iterations = 12;
    o.absolute_tolerance = 1e-9;
    const TimedJacobian malformed = [](double t, const Vector&) -> Matrix {
        if (t <= .25)
            return Matrix::Zero(1, 1);
        return Matrix::Zero(2, 2);
    };
    const auto failed = integrate_sdirk2(unit, malformed, zero, 0., .5, o);
    CHECK(failed.status == NumericalStatus::numerical_failure && failed.accepted_steps == 1 &&
          failed.reached_time == .25 && failed.times.size() == 2 &&
          std::abs(failed.state(0) - .25) < 2e-15);

    o.events = {{[](double t, const Vector&) {
        return t > .25 ? std::numeric_limits<double>::quiet_NaN() : 1.;
    }}};
    const auto event_failure = integrate_sdirk2(unit, zero_jac, zero, 0., .5, o);
    CHECK(event_failure.status == NumericalStatus::numerical_failure &&
          event_failure.accepted_steps == 1 && event_failure.reached_time == .25 &&
          event_failure.times.size() == 2 && event_failure.events.empty());

    o.events.clear();
    o.initial_step = o.maximum_step = 1.;
    o.maximum_steps = 1;
    const auto rejected = integrate_sdirk2(nonlinear, nonlinear_jac, Vector::Ones(1), 0., 1., o);
    CHECK(rejected.status == NumericalStatus::max_iterations && rejected.rejected_steps == 1 &&
          rejected.accepted_steps == 0 && rejected.reached_time == 0. &&
          rejected.times.size() == 1 && rejected.state(0) == 1.);
}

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

void dormand_prince_stage_range_regressions() {
    constexpr double huge = 0x1p1023, tiny_h = 0x1p-1023;
    TimedOdeOptions options;
    options.initial_step = options.maximum_step = tiny_h;
    options.minimum_step = options.relative_tolerance = 0.0;
    options.absolute_tolerance = 1e-12;
    options.maximum_steps = 1;
    const Vector zero = Vector::Zero(1);
    for (double sign : {1.0, -1.0}) {
        for (double direction : {1.0, -1.0}) {
            int calls = 0;
            const TimedRhs rhs = [&](double t, const Vector& x) {
                CHECK(std::isfinite(t) && x.allFinite());
                ++calls;
                return Vector::Constant(1, sign * huge);
            };
            const auto result = integrate_dormand_prince(rhs, zero, 0.0, direction * tiny_h, options);
            CHECK(result.complete() && result.accepted_steps == 1 && result.rejected_steps == 0 &&
                  result.reached_time == direction * tiny_h && calls == 7 &&
                  std::abs(result.state(0) - sign * direction) < 4e-15);
        }
    }

    int calls = 0;
    const TimedRhs ramp = [&](double t, const Vector& x) {
        CHECK(std::isfinite(t) && x.allFinite());
        ++calls;
        return Vector::Constant(1, huge * (t / tiny_h));
    };
    const auto linear = integrate_dormand_prince(ramp, zero, 0.0, tiny_h, options);
    CHECK(linear.complete() && linear.accepted_steps == 1 && linear.rejected_steps == 0 &&
          calls == 7 && std::abs(linear.state(0) - 0.5) < 4e-15);

    // Recover only the overflowing component of a mixed-scale stage. The
    // ordinary finite component follows its unchanged scalar trajectory.
    constexpr double ordinary_rate = 0x1p1000;
    std::vector<std::pair<double, double>> scalar_trace, mixed_trace;
    const auto scalar_result = integrate_dormand_prince(
        [&](double t, const Vector& x) {
            scalar_trace.emplace_back(t, x(0));
            return Vector::Constant(1, ordinary_rate);
        }, zero, 0.0, tiny_h, options);
    const auto mixed = integrate_dormand_prince(
        [&](double t, const Vector& x) {
            CHECK(x.allFinite());
            mixed_trace.emplace_back(t, x(1));
            return (Vector(2) << huge, ordinary_rate).finished();
        }, Vector::Zero(2), 0.0, tiny_h, options);
    CHECK(scalar_result.complete() && mixed.complete() && mixed.accepted_steps == 1 &&
          mixed_trace == scalar_trace && mixed.state(1) == scalar_result.state(0) &&
          std::abs(mixed.state(0) - 1.0) < 4e-15);

    // A genuinely nonrepresentable intermediate stage is still rejected
    // before invoking the RHS. A recovered finite stage's RHS is still
    // checked for output dimensions and finite values.
    for (bool wrong_size : {false, true}) {
        calls = 0;
        const TimedRhs invalid = [&](double, const Vector& x) -> Vector {
            CHECK(x.allFinite());
            ++calls;
            if (calls == 4) {
                return wrong_size ? Vector::Zero(2).eval()
                                  : Vector::Constant(1, std::numeric_limits<double>::quiet_NaN()).eval();
            }
            return Vector::Constant(1, huge);
        };
        const auto failed = integrate_dormand_prince(invalid, zero, 0.0, tiny_h, options);
        CHECK(failed.status == NumericalStatus::numerical_failure && failed.accepted_steps == 0 &&
              failed.reached_time == 0.0 && failed.state == zero && calls == 4 &&
              failed.message == "RHS returned wrong-sized or non-finite value");
    }

    options.initial_step = options.maximum_step = 2.0;
    calls = 0;
    const TimedRhs constant = [&](double, const Vector& x) {
        CHECK(x.allFinite());
        ++calls;
        return Vector::Constant(1, huge);
    };
    // The full increment is 2^1024, but adding the initial -2^1023 gives
    // the representable final state +2^1023.
    const auto cancelled = integrate_dormand_prince(constant, Vector::Constant(1, -huge), 0.0, 2.0, options);
    CHECK(cancelled.complete() && cancelled.accepted_steps == 1 && cancelled.rejected_steps == 0 &&
          calls == 7 && std::abs(cancelled.state(0) / huge - 1.0) < 4e-15);
    calls = 0;
    const TimedRhs overflowing = [&](double, const Vector& x) {
        CHECK(x.allFinite());
        ++calls;
        return Vector::Constant(1, std::numeric_limits<double>::max());
    };
    const auto failed = integrate_dormand_prince(overflowing, zero, 0.0, 2.0, options);
    CHECK(failed.status == NumericalStatus::numerical_failure && failed.accepted_steps == 0 &&
          failed.reached_time == 0.0 && failed.state == zero && calls == 3 &&
          failed.message == "Non-finite ODE stage");
}

void dormand_prince_embedded_normalized_range_regressions() {
    // Smooth polynomial in time, affine in state. Five early stage rates
    // vanish, the sixth is +/-1, and the final-stage rate is +/-2^1023.
    // The high-order trial state (100*11/84) remains finite while the
    // embedded absolute error is about 2.5*2^1023, outside binary64.
    constexpr double huge = 0x1p1023, b6 = 11.0 / 84.0;
    constexpr double coefficients[]{71.0 / 57600.0, -71.0 / 16695.0,
                                    71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0};
    constexpr int indices[]{0, 2, 3, 4, 5};
    for (double direction : {1.0, -1.0}) {
        for (double sign : {1.0, -1.0}) {
            for (int mode = 0; mode < 10; ++mode) {
                const double h = direction * (mode == 6 ? 32.0 : 100.0);
                const double target = std::abs(h) * b6;
                const double lambda = huge / target;
                const bool mixed = mode == 3 || mode == 4;
                const bool invalid = mode == 5 || mode == 9;
                const bool accept = mode == 0 || mode == 4 || mode == 6 || mode == 8;
                const std::vector<double> nodes{0.0, h / 5.0, (3.0 / 10.0) * h,
                                                (4.0 / 5.0) * h, (8.0 / 9.0) * h, h};
                const auto basis_end = [&](double t) {
                    double p = 1.0;
                    for (std::size_t j = 0; j + 1 < nodes.size(); ++j)
                        p *= (t - nodes[j]) / (h - nodes[j]);
                    return p;
                };
                TimedOdeOptions options;
                options.initial_step = options.maximum_step = std::abs(h);
                options.minimum_step = 0.0;
                options.maximum_steps = 1;
                options.absolute_tolerance = mode == 2 ? 1e-300 :
                                             mode == 3 ? 0.05 : mode == 4 ? 0.1 : 1.0;
                options.relative_tolerance = mode == 1 ? 0x1p1020 : mode == 2 ? 0.0 :
                    mode == 7 ? 0.99 * (huge * (2.5 / target)) :
                    mode == 8 ? 1.01 * (huge * (2.5 / target)) : 0x1p1022;
                const Vector zero = Vector::Zero(mixed ? 2 : 1);
                std::vector<double> times;
                std::vector<Vector> states, rates;
                int event_calls = 0;
                const TimedRhs rhs = [&](double t, const Vector& state) {
                    CHECK(state.allFinite());
                    times.push_back(t);
                    states.push_back(state);
                    Vector rate(state.size());
                    if (mode == 9) {
                        rate.setConstant(sign * direction * std::numeric_limits<double>::max());
                    } else {
                        const double p = basis_end(t);
                        rate(0) = direction * sign * p * std::fma(lambda, sign * state(0), 1.0);
                        if (mode == 5 && t == h && state(0) != 0.0)
                            rate(0) = std::numeric_limits<double>::infinity();
                        // The second component has zero high-order endpoint
                        // and a finite embedded error of magnitude 0.1.
                        // It must still be included in the mixed RMS norm.
                        if (mixed)
                            rate(1) = direction * p * 0.04 * (state(0) / target);
                    }
                    rates.push_back(rate);
                    return rate;
                };
                options.events = {{[&](double, const Vector&) {
                    ++event_calls;
                    return 1.0;
                }, ODEEventDirection::any, false}};
                const auto result = integrate_dormand_prince(rhs, zero, 0.0, h, options);
                if (invalid) {
                    CHECK(result.status == NumericalStatus::numerical_failure &&
                          result.accepted_steps == 0 && result.rejected_steps == 0 &&
                          result.reached_time == 0.0 && result.state == zero &&
                          times.size() == static_cast<std::size_t>(mode == 9 ? 1 : 7) && event_calls == 1);
                    continue;
                }
                CHECK(times.size() == 7 && rates.size() == 7 && states.back().allFinite() &&
                      states.back()(0) == sign * target && (!mixed || states.back()(1) == 0.0) &&
                      times[5] == h && times[6] == h && rates[5](0) == direction * sign &&
                      std::isfinite(rates[6](0)) && std::abs(rates[6](0) / huge) > 0.999999999999);
                for (int k = 0; k < 5; ++k)
                    CHECK(times[k] == nodes[k] && rates[k].isZero(0.0));
                if (mixed)
                    CHECK(std::abs(rates[6](1)) == 0.04);

                // Independently normalize the analytic embedded difference
                // by 2^1023 before multiplication, so the reference works
                // on binary64-only platforms as well. This classifies both
                // overflowed scales around a true normalized error of one.
                double primary = 0.0;
                for (int k = 0; k < 5; ++k)
                    primary += coefficients[k] * (rates[indices[k]](0) / huge - rates[6](0) / huge);
                primary = std::abs(h * primary) /
                          (options.absolute_tolerance / huge +
                           (options.relative_tolerance / huge) * target);
                double rms = primary;
                if (mixed) {
                    double other = 0.0;
                    for (int k = 0; k < 5; ++k)
                        other += coefficients[k] * (rates[indices[k]](1) - rates[6](1));
                    other = h * other / options.absolute_tolerance;
                    rms = std::hypot(primary, other) / std::sqrt(2.0);
                }
                CHECK((rms <= 1.0) == accept);
                if (accept) {
                    CHECK(result.complete() && result.accepted_steps == 1 && result.rejected_steps == 0 &&
                          result.reached_time == h && result.state == states.back() && event_calls == 2 &&
                          result.times.size() == 2 && result.states.size() == 2);
                } else {
                    CHECK(result.status == NumericalStatus::max_iterations &&
                          result.accepted_steps == 0 && result.rejected_steps == 1 &&
                          result.reached_time == 0.0 && result.state == zero && event_calls == 1 &&
                          result.times.size() == 1 && result.states.size() == 1 && result.events.empty());
                }
            }
        }
    }
}

void ode_tolerance_scale_range_regressions() {
    constexpr double huge = 0x1p1023;
    TimedOdeOptions options;
    options.initial_step = options.maximum_step = 1.0;
    options.minimum_step = 0.0;
    options.maximum_steps = 1;
    options.absolute_tolerance = huge;
    options.relative_tolerance = 1.0;
    const Vector initial = Vector::Constant(1, huge);
    for (int method = 0; method < 3; ++method) {
        int calls = 0, jacobians = 0;
        const TimedRhs zero = [&](double, const Vector& x) {
            CHECK(x == initial);
            ++calls;
            return Vector::Zero(1);
        };
        const TimedJacobian jac = [&](double, const Vector&) {
            ++jacobians;
            return Matrix::Zero(1, 1);
        };
        const auto result = method == 0 ? integrate_dormand_prince(zero, initial, 0.0, 1.0, options)
                            : method == 1 ? integrate_implicit_euler(zero, jac, initial, 0.0, 1.0, options)
                                          : integrate_sdirk2(zero, jac, initial, 0.0, 1.0, options);
        CHECK(result.complete() && result.state == initial && result.accepted_steps == 1 &&
              result.rejected_steps == 0 && result.reached_time == 1.0 && jacobians == 0 &&
              calls == (method == 1 ? 4 : 7));
    }

    // A nonlinear state-dependent SDIRK stage has nonzero Newton residuals.
    // Scale the entire reference problem by an exact power of two: the
    // mathematically identical tolerance ratios must retain its chronology,
    // including the stricter 0.05 Newton residual fraction. Treating an
    // overflowed denominator as infinity would stop these iterations early.
    struct Work {
        TimedOdeResult result;
        std::vector<std::pair<double, double>> rhs, jac;
    };
    const auto run = [&](double scale) {
        Work work;
        auto normalized = options;
        normalized.absolute_tolerance = 0.125 * scale;
        normalized.relative_tolerance = 2.0;
        const TimedRhs rhs = [&](double t, const Vector& x) {
            const double z = x(0) / scale - 1.0;
            work.rhs.emplace_back(t, x(0) / scale);
            return Vector::Constant(1, scale * (-1.0 + 5.0 * z * z));
        };
        const TimedJacobian jac = [&](double t, const Vector& x) {
            work.jac.emplace_back(t, x(0) / scale);
            return Matrix::Constant(1, 1, 10.0 * (x(0) / scale - 1.0));
        };
        work.result = integrate_sdirk2(rhs, jac, Vector::Constant(1, scale), 0.0, 1.0, normalized);
        return work;
    };
    const auto ordinary = run(1.0);
    const auto scaled = run(huge);
    CHECK(ordinary.result.complete() && scaled.result.complete() &&
          scaled.result.state(0) / huge == ordinary.result.state(0) &&
          scaled.result.accepted_steps == ordinary.result.accepted_steps &&
          scaled.result.rejected_steps == ordinary.result.rejected_steps &&
          scaled.result.newton_iterations == ordinary.result.newton_iterations &&
          ordinary.result.newton_iterations > 6 && scaled.rhs == ordinary.rhs && scaled.jac == ordinary.jac);

    // One scale overflows, but the ordinary second-coordinate embedded error
    // is nonzero and exceeds the requested tolerance. This must remain a
    // normal rejected step, not a numerical failure or false acceptance.
    options.absolute_tolerance = 1e-8;
    options.relative_tolerance = 2.0;
    for (double scale : {1.0, huge}) {
        const Vector initial_mixed = (Vector(2) << scale, 0.0).finished();
        int calls = 0;
        const TimedRhs polynomial = [&](double t, const Vector&) {
            ++calls;
            return (Vector(2) << 0.0, t * t * t * t - 0.2).finished();
        };
        const auto result = integrate_dormand_prince(polynomial, initial_mixed, 0.0, 1.0, options);
        CHECK(result.status == NumericalStatus::max_iterations && result.accepted_steps == 0 &&
              result.rejected_steps == 1 && result.reached_time == 0.0 && result.state == initial_mixed &&
              calls == 7);
    }
}

void ode_event_clock_consistency_regressions() {
    constexpr double clock = 0x1p52;
    const TimedRhs unit = [](double, const Vector& state) { return Vector::Ones(state.size()); };
    const TimedJacobian jac = [](double, const Vector& state) {
        return Matrix::Zero(state.size(), state.size());
    };
    const auto run = [&](int method, double start, double stop, const TimedOdeOptions& options) {
        const Vector initial = Vector::Zero(1);
        return method == 0 ? integrate_dormand_prince(unit, initial, start, stop, options)
               : method == 1 ? integrate_implicit_euler(unit, jac, initial, start, stop, options)
                             : integrate_sdirk2(unit, jac, initial, start, stop, options);
    };
    for (int method = 0; method < 3; ++method) {
        for (double direction : {1.0, -1.0}) {
            // A fractional interpolation q can round to a different clock
            // value when the clock's spacing is one. The unit RHS permits
            // checking every event callback pair against the exact state.
            TimedOdeOptions options;
            options.initial_step = options.maximum_step = 3.0;
            options.minimum_step = options.relative_tolerance = 0.0;
            options.absolute_tolerance = 1e-12;
            options.maximum_steps = 1;
            const double start = direction > 0.0 ? clock : clock + 3.0;
            const double stop = start + direction * 3.0;
            const double target = start + direction;
            std::vector<std::pair<double, double>> calls;
            options.events = {{[&](double time, const Vector& state) {
                calls.emplace_back(time, state(0));
                return time - target;
            }, ODEEventDirection::rising, true}};
            const auto result = run(method, start, stop, options);
            CHECK(result.complete() && result.events.size() == 1 && result.reached_time == target &&
                  result.events[0].time == target && std::abs(result.state(0) - direction) < 2e-14 &&
                  result.events[0].state == result.state && result.times.back() == target &&
                  result.states.back() == result.state && result.accepted_steps == 1 &&
                  result.rejected_steps == 0);
            CHECK(calls.size() >= 3 && calls.front().first == start && calls[1].first == stop);
            for (const auto& point : calls)
                CHECK(std::abs(point.second - (point.first - start)) < 2e-14);

            // On adjacent representable clock ticks no interior callback
            // exists. Report the opposite-sign endpoint along integration,
            // not a fractional state attached to the unchanged clock.
            options.initial_step = options.maximum_step = 1.0;
            const double adjacent_start = direction > 0.0 ? clock : clock + 1.0;
            const double adjacent_stop = adjacent_start + direction;
            calls.clear();
            options.events = {{[&](double time, const Vector& state) {
                calls.emplace_back(time, state(0));
                return state(0) - direction * 0.25;
            }, ODEEventDirection::any, true}};
            const auto adjacent = run(method, adjacent_start, adjacent_stop, options);
            CHECK(adjacent.complete() && adjacent.events.size() == 1 &&
                  adjacent.reached_time == adjacent_stop && adjacent.events[0].time == adjacent_stop &&
                  std::abs(adjacent.state(0) - direction) < 2e-14 && adjacent.events[0].state == adjacent.state &&
                  adjacent.accepted_steps == 1 && calls.size() == 2);
            for (const auto& point : calls)
                CHECK(std::abs(point.second - (point.first - adjacent_start)) < 2e-14);

            // Two bracketed crossings collapse to the same reported clock
            // tick. The declared priority, not an inaccessible fractional
            // time, determines the order of the event records.
            options.events = {
                {[&](double, const Vector& state) { return state(0) - direction * 0.75; },
                 ODEEventDirection::any, false},
                {[&](double, const Vector& state) { return state(0) - direction * 0.25; },
                 ODEEventDirection::any, true}};
            const auto simultaneous = run(method, adjacent_start, adjacent_stop, options);
            CHECK(simultaneous.complete() && simultaneous.events.size() == 2 &&
                  simultaneous.events[0].event_index == 0 && simultaneous.events[1].event_index == 1 &&
                  simultaneous.events[0].time == adjacent_stop && simultaneous.events[1].time == adjacent_stop &&
                  simultaneous.events[0].state == simultaneous.events[1].state &&
                  simultaneous.reached_time == adjacent_stop);

            // Distinct ticks are ordered in integration order regardless of
            // declaration priority. The first representable terminal event
            // stops the trajectory; later event records are not published.
            options.initial_step = options.maximum_step = 3.0;
            options.events = {
                {[=](double time, const Vector&) { return time - (start + 2.0 * direction); },
                 ODEEventDirection::rising, true},
                {[=](double time, const Vector&) { return time - (start + direction); },
                 ODEEventDirection::rising, true}};
            const auto ordered = run(method, start, stop, options);
            CHECK(ordered.complete() && ordered.events.size() == 1 && ordered.events[0].event_index == 1 &&
                  ordered.reached_time == target && std::abs(ordered.state(0) - direction) < 2e-14);
        }
    }
}

void ode_event_exponent_range_regressions() {
    const double tick = std::numeric_limits<double>::denorm_min();
    const Vector zero = Vector::Zero(1);
    struct Window { double start, stop, first, later; };
    const Window windows[] = {
        {0.0, 1.0, 0x1p-100, 0x1p-99},
        {1.0, 0.0, 0x1p-99, 0x1p-100},
        {-1.0, 0.0, -0x1p-99, -0x1p-100},
        {0.0, -1.0, -0x1p-100, -0x1p-99},
        {-0.5, 0.5, -0x1p-100, 0x1p-100},
        {0.5, -0.5, 0x1p-100, -0x1p-100},
        {0.0, 1.0, tick, 2.0*tick},
        {1.0, 0.0, 2.0*tick, tick},
        {-1.0, 0.0, -2.0*tick, -tick},
        {0.0, -1.0, -tick, -2.0*tick},
        {-0x1p1022, 0x1p1022, -tick, tick},
        {0x1p1022, -0x1p1022, tick, -tick},
        {0.0, 1.0, 0.375, 0.625},
        {1.0, 0.0, 0.625, 0.375},
    };
    for (int method = 0; method < 3; ++method) {
        int rhs_calls = 0;
        const TimedRhs flow = [&](double, const Vector&) {
            ++rhs_calls;
            return zero;
        };
        const auto run = [&](double start, double stop, const TimedOdeOptions& options) {
            rhs_calls = 0;
            return method == 0 ? integrate_dormand_prince(flow, zero, start, stop, options)
                : method == 1 ? integrate_implicit_euler(flow, {}, zero, start, stop, options)
                              : integrate_sdirk2(flow, {}, zero, start, stop, options);
        };
        for (const auto& w : windows) {
            TimedOdeOptions options;
            options.initial_step = options.maximum_step = std::abs(w.stop - w.start);
            options.minimum_step = 0.0;
            options.maximum_steps = 1;
            std::vector<double> calls[2];
            // Deliberately declare the later guard first. The exact clocks of
            // these time-only roots are independent of any integration error.
            for (int mode = 0; mode < 3; ++mode) {
                calls[0].clear(); calls[1].clear();
                const double targets[] = {mode == 2 ? w.first : w.later, w.first};
                options.events.clear();
                for (int j = 0; j < 2; ++j)
                    options.events.push_back({[&, j](double time, const Vector& state) {
                        CHECK(std::isfinite(time) && time >= std::min(w.start, w.stop) &&
                              time <= std::max(w.start, w.stop) && state == zero);
                        calls[j].push_back(time);
                        return time - targets[j];
                    }, ODEEventDirection::rising, mode != 1});
                const auto result = run(w.start, w.stop, options);
                CHECK(result.complete() && result.accepted_steps == 1 && result.rejected_steps == 0 &&
                      result.state == zero && result.reached_time == (mode == 1 ? w.stop : w.first) &&
                      result.times.back() == result.reached_time && result.states.back() == zero &&
                      rhs_calls == (method == 1 ? 4 : 7));
                CHECK(result.events.size() == (mode == 1 ? 2 : 1) &&
                      result.events[0].event_index == (mode == 2 ? 0 : 1) &&
                      result.events[0].time == w.first && result.events[0].state == zero);
                if (mode == 1)
                    CHECK(result.events[1].event_index == 0 && result.events[1].time == w.later &&
                          result.events[1].state == zero);
                for (int j = 0; j < 2; ++j) {
                    CHECK(calls[j].size() >= 3 && calls[j].size() <= 2 + 60 + 64 &&
                          calls[j][0] == w.start && calls[j][1] == w.stop);
                    // Independently replay the ordinary arithmetic prefix,
                    // including all pre-existing callback clock values.
                    double a = w.start, b = w.stop;
                    for (int z = 0; z < 60; ++z) {
                        const double m = a + (b - a)*0.5;
                        if (!(m > std::min(a,b) && m < std::max(a,b)))
                            break;
                        CHECK(calls[j].size() > static_cast<std::size_t>(z + 2) &&
                              calls[j][static_cast<std::size_t>(z + 2)] == m);
                        if (m == targets[j]) {
                            CHECK(calls[j].size() == static_cast<std::size_t>(z + 3));
                            break;
                        }
                        if ((m < targets[j]) == (w.start < targets[j])) a = m;
                        else b = m;
                    }
                }
            }
        }
        // A root strictly between two subnormal clock ticks cannot be
        // queried at that mathematical time. Report the first opposite-sign
        // endpoint in integration order, coalescing signed zero.
        for (double sign : {1.0, -1.0}) {
            for (double dir : {1.0, -1.0}) {
                const double start = dir > 0.0 ? 0.0 : sign;
                const double stop = dir > 0.0 ? sign : 0.0;
                const double root_in_ticks = sign > 0.0 ? 1.5 : -0.5;
                const double expected = sign > 0.0 ? (dir > 0.0 ? 2.0*tick : tick)
                                                    : (dir > 0.0 ? -tick : 0.0);
                TimedOdeOptions options;
                options.initial_step = options.maximum_step = 1.0;
                options.minimum_step = 0.0;
                options.maximum_steps = 1;
                int guard_calls = 0;
                options.events = {{[&](double time, const Vector& state) {
                    CHECK(state == zero && ++guard_calls <= 126);
                    const double limit = std::numeric_limits<double>::min();
                    const double count = time > limit ? 0x1p52 : time < -limit ? -0x1p52
                                                                            : std::scalbn(time, 1074);
                    return count - root_in_ticks;
                }, ODEEventDirection::rising, true}};
                const auto result = run(start, stop, options);
                CHECK(result.complete() && result.events.size() == 1 &&
                      result.reached_time == expected && result.events[0].time == expected &&
                      result.state == zero && result.accepted_steps == 1 && guard_calls > 62);
            }
        }
        // A callback that becomes invalid only inside the extra refinement
        // must still fail before committing any tentative step or event.
        TimedOdeOptions options;
        options.initial_step = options.maximum_step = 1.0;
        options.minimum_step = 0.0;
        options.maximum_steps = 1;
        int event_calls = 0;
        options.events = {{[&](double time, const Vector&) {
            ++event_calls;
            if (time > 0.0 && time < 0x1p-80)
                return std::numeric_limits<double>::quiet_NaN();
            return time - 0x1p-100;
        }, ODEEventDirection::rising, true}};
        const auto failure = run(0.0, 1.0, options);
        CHECK(failure.status == NumericalStatus::numerical_failure &&
              failure.accepted_steps == 0 && failure.events.empty() &&
              failure.reached_time == 0.0 && failure.state == zero &&
              failure.times == std::vector<double>({0.0}) && failure.states.size() == 1 &&
              event_calls > 62 && event_calls <= 126);
    }
}

void ode_event_dense_range_regressions() {
    constexpr double huge = 0x1p1023;
    constexpr double gamma = 0.29289321881345247559915563789515096;
    const TimedJacobian jac = [](double, const Vector& state) {
        return Matrix::Zero(state.size(), state.size());
    };
    for (int method : {1, 2}) {
        for (double direction : {1.0, -1.0}) {
            const double h = direction * 16.0;
            const double half = h / 2.0;
            // Smooth time RHS is huge at the start, but is exactly zero at
            // every implicit full and half step stage time. The accepted
            // integrator endpoints therefore equal the initial state.
            const std::vector<double> nodes{gamma * h, gamma * half, half,
                                            half + gamma * (h - half), h};
            const auto time_rate = [&](double t) {
                double product = 1.0;
                for (double node : nodes)
                    product *= 1.0 - t / node;
                return huge * product;
            };
            TimedOdeOptions options;
            options.initial_step = options.maximum_step = 16.0;
            options.minimum_step = options.relative_tolerance = 0.0;
            options.absolute_tolerance = 1.0;
            options.maximum_steps = 1;
            const auto run = [&](const TimedRhs& rhs, const Vector& initial) {
                return method == 1 ? integrate_implicit_euler(rhs, jac, initial, 0.0, h, options)
                                   : integrate_sdirk2(rhs, jac, initial, 0.0, h, options);
            };
            for (bool recover : {true, false}) {
                for (bool terminal : {true, false}) {
                    const double initial_value = recover ? -direction * huge : 0.0;
                    const Vector initial = Vector::Constant(1, initial_value);
                    int rhs_calls = 0, event_calls = 0;
                    const TimedRhs rhs = [&](double t, const Vector& state) {
                        CHECK(state.allFinite());
                        ++rhs_calls;
                        return Vector::Constant(1, time_rate(t));
                    };
                    options.events = {{[&](double t, const Vector& state) {
                        CHECK(state.allFinite());
                        ++event_calls;
                        return t - half;
                    }, ODEEventDirection::rising, terminal}};
                    const auto result = run(rhs, initial);
                    CHECK(rhs_calls == (method == 1 ? 4 : 7));
                    if (recover) {
                        // Hermite at q=1/2 is initial+2*direction*huge.
                        // The increment cannot be represented, but its sum
                        // with the initial state is exactly direction*huge.
                        CHECK(result.complete() && result.events.size() == 1 &&
                              result.events[0].state(0) == direction * huge && result.events[0].time == half &&
                              result.state(0) == (terminal ? direction * huge : initial_value) &&
                              result.reached_time == (terminal ? half : h) &&
                              result.accepted_steps == 1 && event_calls == 3);
                    } else {
                        // The genuine out-of-range interpolant must not be
                        // passed even to a time-only event callback or committed.
                        CHECK(result.status == NumericalStatus::numerical_failure && result.events.empty() &&
                              result.state == initial && result.reached_time == 0.0 &&
                              result.accepted_steps == 0 && result.times.size() == 1 &&
                              result.states.size() == 1 && event_calls == 2 &&
                              result.message == "Non-finite ODE event state during localization");
                    }
                }
            }

            // Mixed state: only the huge component needs recovery. At q=1/4
            // its exact Hermite value is (-1+2.25)*direction*huge; the unit
            // rate component retains the ordinary interpolated trajectory.
            const double target = h / 4.0;
            options.events = {{[&](double t, const Vector& state) {
                CHECK(state.allFinite());
                CHECK(std::abs(state(1) - t) < 2e-14);
                return t - target;
            }, ODEEventDirection::rising, true}};
            const auto mixed = run([&](double t, const Vector&) {
                return (Vector(2) << time_rate(t), 1.0).finished();
            }, (Vector(2) << -direction * huge, 0.0).finished());
            CHECK(mixed.complete() && mixed.events.size() == 1 && mixed.reached_time == target &&
                  mixed.state(0) == direction * 0x1.4p1023 && std::abs(mixed.state(1) - target) < 2e-14 &&
                  mixed.events[0].state == mixed.state);

            // Once the exceptional state has been recovered, an invalid
            // event callback still fails with its original diagnostic.
            options.events = {{[&](double t, const Vector& state) {
                CHECK(state.allFinite());
                return t == half ? std::numeric_limits<double>::quiet_NaN() : t - half;
            }, ODEEventDirection::rising, true}};
            const Vector initial = Vector::Constant(1, -direction * huge);
            const auto invalid = run([&](double t, const Vector&) { return Vector::Constant(1, time_rate(t)); },
                                     initial);
            CHECK(invalid.status == NumericalStatus::numerical_failure && invalid.state == initial &&
                  invalid.reached_time == 0.0 && invalid.accepted_steps == 0 && invalid.events.empty() &&
                  invalid.message == "Non-finite event value during localization");
        }
    }
}

void ode_time_grid_full_range_regressions() {
    const double limit = std::numeric_limits<double>::max();
    const double tiny_tick = std::numeric_limits<double>::denorm_min();
    for (int method = 0; method < 3; ++method) {
        for (double direction : {1.0, -1.0}) {
            for (int mode = 0; mode < 17; ++mode) {
                double start = -direction * limit, stop = direction * limit;
                double rate = 0x1p-1020;
                const bool tiny = (mode >= 4 && mode <= 7) || mode == 16;
                const bool impossible = mode == 7 || mode == 13;
                const bool budget = mode == 12;
                TimedOdeOptions options;
                options.minimum_step = 0.0;
                options.maximum_steps = budget ? 1 : 30;
                options.absolute_tolerance = tiny ? 1e-28 : 2e-10;
                options.relative_tolerance = 0.0;
                if (mode == 1)
                    options.initial_step = 0x1p1023; // growth subsequently overflows
                if (mode == 2)
                    options.initial_step = limit;
                if (mode == 3)
                    options.maximum_step = 0.5 * limit;
                if (tiny) {
                    start = 0.0;
                    stop = direction * ((mode == 5 || mode == 6) ? 3.0 * tiny_tick : tiny_tick);
                    rate = 0x1p1020;
                    if (mode == 6)
                        options.initial_step = options.maximum_step = tiny_tick;
                    if (mode == 7)
                        options.minimum_step = 2.0 * tiny_tick;
                    if (mode == 16)
                        options.maximum_step = tiny_tick;
                }
                if (mode == 8)
                    options.minimum_step = limit;
                if (mode == 9 || mode == 10) {
                    // The finite nominal step rounds to nextdown(max)
                    // but its actual difference overflows. Moving one tick
                    // inward yields the next smaller finite actual interval.
                    start = -direction * 3.0 * 0x1p970;
                    stop = direction * limit;
                    options.initial_step = limit;
                    CHECK(std::isinf((start + direction * limit) - start));
                    if (mode == 10)
                        options.maximum_step = limit;
                }
                if (mode == 11)
                    options.requested_times = {0.0};
                if (mode == 13 || mode == 15) {
                    start = direction * 0x1p1022;
                    stop = start + direction * (mode == 13 ? 1.0 : 4.0) * 0x1p970;
                    if (mode == 13)
                        options.maximum_step = 0x1p969; // less than one clock tick
                }
                if (mode == 14) {
                    start = direction > 0.0 ? -1.0 : 2.0;
                    stop = direction > 0.0 ? 2.0 : -1.0;
                    rate = 1.0;
                    options.absolute_tolerance = 1e-12;
                }
                int rhs_calls = 0, event_calls = 0;
                const TimedRhs rhs = [&](double t, const Vector& state) {
                    CHECK(std::isfinite(t) && t >= std::min(start, stop) && t <= std::max(start, stop) &&
                          state.allFinite());
                    ++rhs_calls;
                    return Vector::Constant(1, rate);
                };
                const TimedJacobian jac = [](double, const Vector& state) {
                    return Matrix::Zero(state.size(), state.size());
                };
                options.events = {{[&](double t, const Vector& state) {
                    CHECK(std::isfinite(t) && state.allFinite());
                    ++event_calls;
                    return 1.0;
                }, ODEEventDirection::any, false}};
                const Vector zero = Vector::Zero(1);
                const auto result = method == 0 ? integrate_dormand_prince(rhs, zero, start, stop, options)
                    : method == 1 ? integrate_implicit_euler(rhs, jac, zero, start, stop, options)
                                  : integrate_sdirk2(rhs, jac, zero, start, stop, options);
                CHECK(result.rejected_steps == 0 && result.times.size() == static_cast<std::size_t>(result.accepted_steps + 1) &&
                      result.states.size() == result.times.size() && event_calls == result.accepted_steps + 1);
                // The exact constant-RHS integral is finite; multiply by the
                // rate before subtracting opposite-sign extreme clock values.
                const auto exact = [&](double t) { return rate * t - rate * start; };
                const double atol = tiny ? 1e-28 : 2e-10;
                for (std::size_t i = 1; i < result.times.size(); ++i) {
                    const double h = direction * (result.times[i] - result.times[i - 1]);
                    CHECK(std::isfinite(h) && h > 0.0 && h >= options.minimum_step &&
                          (options.maximum_step == 0.0 || h <= options.maximum_step) &&
                          std::abs(result.states[i](0) - exact(result.times[i])) <= atol);
                }
                if (impossible) {
                    CHECK(result.status == NumericalStatus::tolerance_not_met && result.accepted_steps == 0 &&
                          result.reached_time == start && rhs_calls == 0 && result.state == zero);
                } else if (budget) {
                    CHECK(result.status == NumericalStatus::max_iterations && result.accepted_steps == 1 &&
                          result.reached_time != start && result.reached_time != stop &&
                          std::abs(result.state(0) - exact(result.reached_time)) <= atol);
                } else {
                    CHECK(result.complete() && result.reached_time == stop && result.accepted_steps > 0 &&
                          std::abs(result.state(0) - exact(stop)) <= atol);
                }
                if (mode == 9 || mode == 10)
                    CHECK(result.times.size() > 1 &&
                          result.times[1] == direction * std::nextafter(std::nextafter(limit, 0.0), 0.0));
                if (mode == 11)
                    CHECK(std::find(result.times.begin(), result.times.end(), 0.0) != result.times.end());
                if (mode == 4 || mode == 5 || mode == 6 || mode == 16)
                    CHECK(result.times.size() > 1 && direction * (result.times[1] - start) == tiny_tick);
            }
        }
    }
}

void ode_rejected_clock_progress_regressions() {
    // Independent scalar references: DP stability polynomial gives
    // R(-1)=221/600, R(-2)=13/75 and embedded error magnitudes
    // 0.001175, 0.052, 0.524475 for steps of 1, 2, 3. Backward Euler
    // integrates affine x'=t-start with its exact R42 error estimate.
    // SDIRK2 uses the analytic stability function for x'=-x.
    constexpr double gamma = 0.29289321881345247559915563789515096;
    const double sdirk_unit = (2.0 * gamma) / ((1.0 + gamma) * (1.0 + gamma));
    for (int method = 0; method < 3; ++method) {
        const double r1 = method == 0 ? 221.0 / 600.0 : sdirk_unit;
        const double r2 = method == 0 ? 13.0 / 75.0 : sdirk_unit * sdirk_unit;
        const int first_work = method == 2 ? 13 : 7;
        const int per = first_work - 1;
        const int tail_work = method == 0 ? 6 : method == 1 ? 2 : 4;
        const int first_jac = method == 0 ? 0 : method == 1 ? 3 : 6;
        const int tail_jac = method == 0 ? 0 : method == 1 ? 1 : 2;
        for (double direction : {1.0, -1.0}) {
            for (int parity : {0, 1}) {
                for (int mode = 0; mode < 10; ++mode) {
                    const bool ordinary = mode == 4;
                    const bool adjacent = mode == 5 || mode == 6 || mode == 9;
                    const bool requested = mode == 7;
                    const double duration = adjacent ? 1.0 : requested ? 4.0 : 3.0;
                    const double start = (ordinary ? 0.0 : 0x1p52) +
                                         (direction > 0.0 ? parity : parity + duration);
                    const double stop = start + direction * duration;
                    const Vector initial = Vector::Constant(1, method == 1 ? 0.0 : 1.0);
                    TimedOdeOptions options;
                    options.initial_step = adjacent ? 1.0 : 3.0;
                    options.maximum_step = mode == 9 ? 1.0 : adjacent ? 0.0 : 3.0;
                    options.minimum_step = mode == 1 ? 2.5 : mode == 8 ? 1.5 : 0.0;
                    options.absolute_tolerance = adjacent ?
                        (method == 0 ? .001 : method == 1 ? .49 : 1e-8) :
                        (method == 0 ? .52 : method == 1 ? 2.25 : .046);
                    if (ordinary && method == 1)
                        options.absolute_tolerance = 2.0;
                    if (ordinary && method == 2)
                        options.absolute_tolerance = .033;
                    options.relative_tolerance = 0.0;
                    options.maximum_steps = mode == 2 || mode == 6 ? 1 : mode == 3 ? 2 : 20;
                    if (requested)
                        options.requested_times = {start + 3.0 * direction};
                    std::vector<double> rhs_times;
                    int jac_calls = 0, event_calls = 0;
                    const TimedRhs rhs = [&](double t, const Vector& state) {
                        rhs_times.push_back(t);
                        return Vector::Constant(1, method == 1 ? t - start : -direction * state(0));
                    };
                    const TimedJacobian jac = [&](double, const Vector&) {
                        ++jac_calls;
                        return Matrix::Constant(1, 1, method == 1 ? 0.0 : -direction);
                    };
                    options.events = {{[&](double, const Vector&) {
                        ++event_calls;
                        return 1.0;
                    }, ODEEventDirection::any, false}};
                    const auto result = method == 0 ? integrate_dormand_prince(rhs, initial, start, stop, options)
                        : method == 1 ? integrate_implicit_euler(rhs, jac, initial, start, stop, options)
                                      : integrate_sdirk2(rhs, jac, initial, start, stop, options);
                    for (std::size_t i = 1; i < result.times.size(); ++i) {
                        const double h = direction * (result.times[i] - result.times[i - 1]);
                        CHECK(h > 0.0 && h >= options.minimum_step &&
                              (options.maximum_step == 0.0 || h <= options.maximum_step));
                    }
                    if (ordinary) {
                        // When the nominal shrink is already representably
                        // shorter, no special clock adjustment is needed.
                        CHECK(result.complete() && result.rejected_steps == 1 &&
                              result.reached_time == stop);
                        continue;
                    }
                    int work, jac_expected, accepted = 0;
                    double progress = 0.0, state = initial(0);
                    NumericalStatus status = NumericalStatus::tolerance_not_met;
                    if (mode == 0 || mode == 3 || mode == 7 || mode == 8) {
                        status = mode == 3 ? NumericalStatus::max_iterations :
                                 mode == 8 ? NumericalStatus::tolerance_not_met : NumericalStatus::success;
                        accepted = mode == 3 || mode == 8 ? 1 : mode == 7 ? 3 : 2;
                        progress = mode == 3 || mode == 8 ? 2.0 : mode == 7 ? 4.0 : 3.0;
                        state = method == 1 ? (accepted == 1 ? 3.0 : accepted == 3 ? 10.0 : 6.0) :
                            r2 * (accepted == 1 ? 1.0 : accepted == 3 ? r1 * r1 : r1);
                        work = first_work + per + (accepted - 1) * tail_work;
                        jac_expected = 2 * first_jac + (accepted - 1) * tail_jac;
                        const int endpoint_index = method == 0 ? 5 : method == 1 ? 1 : 3;
                        CHECK(rhs_times.size() > static_cast<std::size_t>(endpoint_index + per) &&
                              rhs_times[endpoint_index] == start + 3.0 * direction &&
                              rhs_times[endpoint_index + per] == start + 2.0 * direction);
                        CHECK(result.times.size() > 1 && result.times[1] == start + 2.0 * direction);
                        if (accepted >= 2)
                            CHECK(result.times.size() > 2 && result.times[2] == start + 3.0 * direction);
                    } else if (mode == 1 || mode == 2) {
                        // No permitted smaller interval, or no remaining
                        // attempt budget. The rejected prefix is untouched.
                        status = mode == 1 ? NumericalStatus::tolerance_not_met : NumericalStatus::max_iterations;
                        work = first_work;
                        jac_expected = first_jac;
                    } else {
                        // The adjacent-clock BE and SDIRK error checks
                        // already failed immediately. DP now avoids repeating
                        // the same rejected tick if the budget allows a retry.
                        status = mode == 6 && method == 0 ? NumericalStatus::max_iterations
                                                          : NumericalStatus::tolerance_not_met;
                        work = 1 + tail_work;
                        jac_expected = tail_jac;
                    }
                    CHECK(result.status == status && result.accepted_steps == accepted &&
                          result.rejected_steps == 1 && direction * (result.reached_time - start) == progress &&
                          std::abs(result.state(0) - state) < 1e-12 &&
                          rhs_times.size() == static_cast<std::size_t>(work) && jac_calls == jac_expected &&
                          event_calls == 1 + accepted && result.times.size() == static_cast<std::size_t>(accepted + 1) &&
                          result.states.size() == result.times.size() && result.events.empty());
                    if (accepted == 0)
                        CHECK(result.state == initial);
                }
            }
        }
    }
}

void ode_representable_step_bound_regressions() {
    constexpr double clock = 0x1p52;
    struct Case {
        double proposed, minimum, maximum, duration;
        bool complete;
        int accepted;
        double progress;
    };
    const std::vector<Case> cases{
        {0.75, 0.0, 0.75, 3.0, false, 0, 0.0}, // No legal tick under the cap.
        {1.5, 0.0, 1.5, 3.0, true, 3, 3.0},   // Inward adjustment to unit ticks.
        {1.25, 1.25, 2.0, 4.0, true, 2, 4.0}, // Outward adjustment to the floor.
        {1.25, 1.25, 1.5, 2.0, false, 0, 0.0},// No tick between min and max.
        {2.0, 1.5, 2.0, 3.0, false, 1, 2.0}, // No legal final tail; don't merge into 3.
        {0.25, 0.0, 0.0, 3.0, true, 2, 3.0},  // No explicit cap: preserve clock promotion.
    };
    const TimedJacobian jac = [](double, const Vector& state) {
        return Matrix::Zero(state.size(), state.size());
    };
    const Vector initial = Vector::Zero(1);
    for (int method = 0; method < 3; ++method) {
        const auto run = [&](const TimedRhs& rhs, double start, double stop, const TimedOdeOptions& options) {
            return method == 0 ? integrate_dormand_prince(rhs, initial, start, stop, options)
                   : method == 1 ? integrate_implicit_euler(rhs, jac, initial, start, stop, options)
                                 : integrate_sdirk2(rhs, jac, initial, start, stop, options);
        };
        const auto check_bounds = [](const TimedOdeResult& result, const TimedOdeOptions& options) {
            CHECK(result.times.size() == static_cast<std::size_t>(result.accepted_steps + 1));
            for (std::size_t i = 1; i < result.times.size(); ++i) {
                const double step = std::abs(result.times[i] - result.times[i - 1]);
                CHECK(step > 0.0 && step >= options.minimum_step &&
                      (options.maximum_step == 0.0 || step <= options.maximum_step));
            }
        };
        for (double direction : {1.0, -1.0}) {
            for (const auto& test : cases) {
                TimedOdeOptions options;
                options.initial_step = test.proposed;
                options.minimum_step = test.minimum;
                options.maximum_step = test.maximum;
                options.absolute_tolerance = 1e-12;
                options.relative_tolerance = 0.0;
                options.maximum_steps = 20;
                const double start = direction > 0.0 ? clock : clock + test.duration;
                const double stop = start + direction * test.duration;
                int calls = 0;
                const TimedRhs rhs = [&](double, const Vector& state) {
                    ++calls;
                    return Vector::Ones(state.size());
                };
                const auto result = run(rhs, start, stop, options);
                check_bounds(result, options);
                CHECK(result.complete() == test.complete &&
                      (test.complete || result.status == NumericalStatus::tolerance_not_met) &&
                      result.accepted_steps == test.accepted && result.rejected_steps == 0 &&
                      direction * (result.reached_time - start) == test.progress &&
                      std::abs(result.state(0) - direction * test.progress) < 2e-14);
                if (test.accepted == 0)
                    CHECK(calls == 0 && result.state == initial);
            }

            // The common fractional cap must not be weakened to permit
            // roundoff overshoot, nor must the tiny tail prevent completion.
            TimedOdeOptions options;
            options.initial_step = options.maximum_step = 0.1;
            options.minimum_step = 1e-12;
            options.absolute_tolerance = 1e-12;
            options.relative_tolerance = 0.0;
            const double start = direction > 0.0 ? 0.0 : 1.0;
            const double stop = start + direction;
            const TimedRhs unit = [](double, const Vector& state) { return Vector::Ones(state.size()); };
            const auto fractional = run(unit, start, stop, options);
            check_bounds(fractional, options);
            CHECK(fractional.complete() && fractional.reached_time == stop &&
                  std::abs(fractional.state(0) - direction) < 2e-14);

            // Requested-time clipping still hits the exact sample in
            // either direction without exceeding a fractional clock cap.
            options.initial_step = options.maximum_step = 1.5;
            options.minimum_step = 0.0;
            const double coarse_start = direction > 0.0 ? clock : clock + 3.0;
            const double sample = coarse_start + 2.0 * direction;
            options.requested_times = {sample};
            const auto requested = run(unit, coarse_start, coarse_start + 3.0 * direction, options);
            check_bounds(requested, options);
            CHECK(requested.complete() && requested.accepted_steps == 3 &&
                  std::find(requested.times.begin(), requested.times.end(), sample) != requested.times.end());
        }

        // A truly short terminal interval below the minimum is still not
        // accepted. No change to the prior documented final-step behavior.
        TimedOdeOptions options;
        options.initial_step = options.minimum_step = 0.1;
        const TimedRhs unit = [](double, const Vector& state) { return Vector::Ones(state.size()); };
        const auto short_final = run(unit, 0.0, 0.05, options);
        CHECK(short_final.status == NumericalStatus::tolerance_not_met && short_final.accepted_steps == 0);
    }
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
    auto fixed_options = options;
    fixed_options.minimum_step = fixed_options.initial_step;
    const auto singular = integrate_implicit_euler(piecewise, piecewise_jacobian, zero,
                                                   0.0, 0.5, fixed_options);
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
    fixed_options = options;
    fixed_options.minimum_step = fixed_options.initial_step;
    const auto overflow = integrate_implicit_euler(extreme, extreme_jacobian, zero,
                                                   0.0, 2.0, fixed_options);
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
    fixed_options = options;
    fixed_options.minimum_step = fixed_options.initial_step;
    const auto ill_conditioned = integrate_implicit_euler(
        [&](double, const Vector& state) { return near_singular * state + Vector::Ones(2); },
        [&](double, const Vector&) { return near_singular; }, initial, 0.0, 0.25, fixed_options);
    CHECK(ill_conditioned.status == NumericalStatus::numerical_failure);
    CHECK(ill_conditioned.accepted_steps == 0 && ill_conditioned.times.size() == 1 &&
          ill_conditioned.state.isApprox(initial, 0.0));
}

void backward_euler_adaptive_newton_recovery() {
    const Vector initial = Vector::Ones(1);
    const auto same_history = [](const TimedOdeResult& a, const TimedOdeResult& b) {
        CHECK(a.times == b.times && a.states.size() == b.states.size() &&
              a.reached_time == b.reached_time && a.state == b.state);
        for (std::size_t k = 0; k < a.states.size(); ++k)
            CHECK(a.states[k] == b.states[k]);
    };
    const auto prefix = [](const TimedOdeResult& r, double dir, const TimedOdeOptions& opts) {
        CHECK(r.times.size() == static_cast<std::size_t>(r.accepted_steps + 1) &&
              r.states.size() == r.times.size() && r.times.back() == r.reached_time &&
              r.states.back() == r.state);
        for (std::size_t k = 1; k < r.times.size(); ++k) {
            const double length = dir * (r.times[k] - r.times[k - 1]);
            CHECK(length > 0.0 && length >= opts.minimum_step &&
                  length <= opts.maximum_step);
        }
    };
    for (double dir : {1.0, -1.0}) {
        for (bool analytical : {false, true}) {
            for (int failure_stage = 0; failure_stage < 3; ++failure_stage) {
                // Three independent ordinary linear models. At h=1,
                // x'=x fails its full Newton matrix, a=4−4t fails the
                // first half (and the next full h=.5), and a=2t fails
                // the second half after two successful sub-solves. In
                // the last case retrying .5 reuses the first half's matrix.
                const auto rate = [&](double t) {
                    const double z = dir * t;
                    return dir * (failure_stage == 0 ? 1.0 :
                                  failure_stage == 1 ? 4.0 - 4.0 * z : 2.0 * z);
                };
                const TimedRhs f = [&](double t, const Vector& x) {
                    return Vector::Constant(1, rate(t) * x(0));
                };
                const TimedJacobian jac = analytical ? TimedJacobian(
                    [&](double t, const Vector&) { return Matrix::Constant(1, 1, rate(t)); })
                    : TimedJacobian{};
                TimedOdeOptions opts;
                opts.initial_step = opts.maximum_step = 1.0;
                opts.minimum_step = 0.0;
                opts.absolute_tolerance = 1e-8;
                opts.relative_tolerance = 1e-5;
                const auto recovered = integrate_implicit_euler(f, jac, initial, 0.0, dir, opts);
                auto safe = opts;
                safe.initial_step = failure_stage == 1 ? 0.25 : 0.5;
                const auto reference = integrate_implicit_euler(f, jac, initial, 0.0, dir, safe);
                const double exact = std::exp(failure_stage == 1 ? 2.0 : 1.0);
                CHECK(recovered.complete() && reference.complete() &&
                      recovered.reached_time == dir && std::abs(recovered.state(0) - exact) < 0.005 * exact);
                same_history(recovered, reference);
                CHECK(recovered.rejected_steps == reference.rejected_steps +
                          (failure_stage == 1 ? 2 : 1) &&
                      recovered.newton_iterations == reference.newton_iterations +
                          (failure_stage == 0 ? 1 : failure_stage == 1 ? 3 : 5));
                prefix(recovered, dir, opts);
            }
            // A nonsingular but not-yet-converged one-iteration Newton
            // stage can also become accurate on a smaller interval.
            const TimedRhs nonlinear = [&](double, const Vector& x) {
                return Vector::Constant(1, -dir * x(0) * x(0));
            };
            const TimedJacobian nonlinear_jac = analytical ? TimedJacobian(
                [&](double, const Vector& x) { return Matrix::Constant(1, 1, -2.0 * dir * x(0)); })
                : TimedJacobian{};
            TimedOdeOptions opts;
            opts.initial_step = opts.maximum_step = 0.5;
            opts.minimum_step = 0.0;
            opts.absolute_tolerance = 1e-5;
            opts.relative_tolerance = 0.0;
            opts.maximum_newton_iterations = 1;
            const auto nonlinear_result = integrate_implicit_euler(
                nonlinear, nonlinear_jac, initial, 0.0, dir * 0.5, opts);
            CHECK(nonlinear_result.complete() && nonlinear_result.rejected_steps > 0 &&
                  std::abs(nonlinear_result.state(0) - 2.0 / 3.0) < 0.001);
            prefix(nonlinear_result, dir, opts);
        }

        const TimedRhs growth = [dir](double, const Vector& x) { return dir * x; };
        const TimedJacobian growth_jac = [dir](double, const Vector&) {
            return Matrix::Constant(1, 1, dir);
        };
        TimedOdeOptions opts;
        opts.initial_step = opts.maximum_step = 1.0;
        opts.minimum_step = 1.0;
        opts.absolute_tolerance = 1.0;
        opts.relative_tolerance = 0.0;
        const auto fixed = integrate_implicit_euler(growth, growth_jac, initial, 0.0, dir, opts);
        CHECK(fixed.status == NumericalStatus::numerical_failure && fixed.accepted_steps == 0 &&
              fixed.rejected_steps == 1 && fixed.state == initial);
        prefix(fixed, dir, opts);

        opts.minimum_step = 0.0;
        opts.maximum_steps = 1;
        const auto budget = integrate_implicit_euler(growth, growth_jac, initial, 0.0, dir, opts);
        CHECK(budget.status == NumericalStatus::max_iterations && budget.accepted_steps == 0 &&
              budget.rejected_steps == 1 && budget.state == initial);
        prefix(budget, dir, opts);

        // A half proposal below the floor can still use a strictly
        // smaller legal floor interval. Stop on the two-attempt budget.
        opts.minimum_step = 0.6;
        opts.maximum_steps = 2;
        const auto floor = integrate_implicit_euler(growth, growth_jac, initial, 0.0, 2.0*dir, opts);
        CHECK(floor.status == NumericalStatus::max_iterations && floor.accepted_steps == 1 &&
              floor.rejected_steps == 1 && floor.reached_time == 0.6*dir &&
              std::abs(floor.state(0) - 100.0/49.0) < 2e-15);
        prefix(floor, dir, opts);

        // Adjacent clock: no legal smaller interval must never retry or
        // commit a Newton failure. A two-tick initial failure can retry
        // at the single smaller tick before hitting the work budget.
        opts.minimum_step = 0.0;
        const double clock = dir > 0.0 ? 0x1p52 : 0x1p52 + 3.0;
        const auto adjacent = integrate_implicit_euler(
            growth, growth_jac, initial, clock, clock + dir, opts);
        CHECK(adjacent.status == NumericalStatus::numerical_failure &&
              adjacent.rejected_steps == 1 && adjacent.accepted_steps == 0);
        prefix(adjacent, dir, opts);
        const TimedRhs slow = [dir](double, const Vector& x) { return (0.5*dir) * x; };
        const auto slow_jac = [dir](double, const Vector&) {
            return Matrix::Constant(1, 1, 0.5*dir);
        };
        opts.initial_step = opts.maximum_step = 2.0;
        const auto two_ticks = integrate_implicit_euler(
            slow, slow_jac, initial, clock, clock + 3.0*dir, opts);
        CHECK(two_ticks.status == NumericalStatus::max_iterations &&
              two_ticks.accepted_steps == 1 && two_ticks.rejected_steps == 1 &&
              two_ticks.reached_time == clock + dir && two_ticks.state(0) == 2.0);
        prefix(two_ticks, dir, opts);

        // Invalid analytic Jacobian remains an immediate failure, without
        // retrying or committing the first provisional state.
        opts.initial_step = opts.maximum_step = 0.25;
        opts.maximum_steps = 10;
        const TimedJacobian malformed = [](double, const Vector&) {
            return Matrix::Zero(2, 2);
        };
        const auto invalid = integrate_implicit_euler(growth, malformed, initial, 0.0, dir, opts);
        CHECK(invalid.status == NumericalStatus::numerical_failure &&
              invalid.accepted_steps == 0 && invalid.rejected_steps == 0 &&
              invalid.state == initial);
        prefix(invalid, dir, opts);

        // Event callbacks observe only accepted step history, not failed
        // provisional endpoints. The first retry reaches a terminal event.
        opts.initial_step = opts.maximum_step = 1.0;
        std::vector<double> event_times;
        opts.events = {{[&](double t, const Vector&) {
                           event_times.push_back(t);
                           return dir*t - 0.5;
                       }, ODEEventDirection::any, true}};
        const auto event = integrate_implicit_euler(growth, growth_jac, initial, 0.0, dir, opts);
        CHECK(event.complete() && event.accepted_steps == 1 && event.rejected_steps == 1 &&
              event.reached_time == 0.5*dir && event.events.size() == 1 &&
              std::abs(event.state(0) - 16.0/9.0) < 2e-15 &&
              event_times == std::vector<double>({0.0, 0.5*dir}));
        prefix(event, dir, opts);
    }
}

void implicit_retry_factor_cache_regression() {
    constexpr double gamma = 0.29289321881345247559915563789515096;
    const double inv = 1.0 / gamma, half = 0.5 / gamma;
    // At h=1 the first Newton matrix is .5; the second is 0.
    // After rejecting h=1, retry h=.5 requires exactly the previous .5.
    CHECK(gamma*half == 0.5 && gamma*inv == 1.0 && (0.5*gamma)*inv == 0.5);
    for (double dir : {1.0, -1.0}) {
        const double k = (half - inv) / ((gamma - 1.0) * (gamma - 0.5*gamma));
        const auto coefficient = [&](double t) {
            const double z = dir*t;
            if (z == gamma)
                return dir*half;
            if (z == 1.0 || z == 0.5*gamma)
                return dir*inv;
            return dir*(inv + k*(z - 1.0)*(z - 0.5*gamma));
        };
        const TimedJacobian jac = [&](double t, const Vector&) {
            return Matrix::Constant(1, 1, coefficient(t));
        };
        std::vector<double> retry_states;
        const TimedRhs f = [&](double t, const Vector& x) {
            if (t == dir*0.5*gamma)
                retry_states.push_back(x(0));
            return Vector::Constant(1, coefficient(t)*x(0));
        };
        TimedOdeOptions opts;
        opts.initial_step = opts.maximum_step = 1.0;
        opts.minimum_step = 0.0;
        opts.maximum_steps = 2;
        opts.absolute_tolerance = 0.1;
        opts.relative_tolerance = 0.0;
        const auto retry = integrate_sdirk2(f, jac, Vector::Ones(1), 0.0, dir, opts);
        const auto retry_trace = retry_states;
        retry_states.clear();
        opts.initial_step = 0.5;
        opts.maximum_steps = 1;
        const auto safe = integrate_sdirk2(f, jac, Vector::Ones(1), 0.0, dir, opts);
        const double stop = 0.5;
        const double integral = inv*stop + k*(stop*stop*stop/3.0 -
            (1.0 + 0.5*gamma)*stop*stop/2.0 + 0.5*gamma*stop);
        CHECK(retry.status == NumericalStatus::max_iterations &&
              safe.status == NumericalStatus::max_iterations &&
              retry.accepted_steps == 1 && retry.rejected_steps == 1 &&
              safe.accepted_steps == 1 && safe.rejected_steps == 0 &&
              retry.reached_time == dir*0.5 && retry.state == safe.state &&
              retry.times == safe.times && retry.newton_iterations == safe.newton_iterations + 3 &&
              std::abs(retry.state(0) - std::exp(integral)) < 0.04);
        CHECK(retry_trace == retry_states &&
              retry_trace == std::vector<double>({1.0, 2.0}));
    }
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

void implicit_euler_unequal_substep_error_regressions() {
    // For affine x'(t) over one interval, the integration error of the
    // retained two BE substeps is exactly (h1^2+h2^2)/2 times the slope.
    // The full/subdivided difference equals h1*h2 times that slope.
    for (double direction : {1.0, -1.0}) {
        for (int parity : {0, 1}) {
            for (int mode = 0; mode < 7; ++mode) {
                for (bool strict : {true, false}) {
                    const bool equal = mode == 5, tiny = mode == 1, huge_clock = mode == 2;
                    const bool huge_error = mode == 3 || mode == 4;
                    const double tick = tiny ? std::numeric_limits<double>::denorm_min() :
                                        huge_clock ? 0x1p970 : 1.0;
                    const double clock = tiny ? 0.0 : huge_clock ? 0x1p1022 : 0x1p52;
                    const double n = equal ? 2.0 : mode == 6 ? 5.0 : 3.0;
                    const double start = clock + (direction > 0.0 ? parity : parity + n) * tick;
                    const double stop = start + direction * n * tick;
                    const double h = stop - start, mid = start + h / 2.0;
                    const double a = std::abs((mid - start) / tick), b = std::abs((stop - mid) / tick);
                    CHECK(equal ? (a == 1.0 && b == 1.0) :
                          mode == 6 ? ((a == 2.0 && b == 3.0) || (a == 3.0 && b == 2.0)) :
                                      ((a == 1.0 && b == 2.0) || (a == 2.0 && b == 1.0)));
                    const double rate_unit = tiny ? 0x1p1020 : huge_clock ? 0x1p-970 : 1.0;
                    const double state_unit = tick * rate_unit;
                    double trial = (equal ? 3.0 : mode == 6 ? 19.0 : 7.0) * state_unit;
                    double full = n * n * state_unit, first = a * a * state_unit;
                    double atol = (equal ? (strict ? 0.75 : 1.0) :
                                   mode == 6 ? (strict ? 6.25 : 6.5) :
                                               (strict ? 2.25 : 2.5)) * state_unit;
                    double rtol = 0.0;
                    if (huge_error) {
                        // State unit 2^1021: full=3, retained=-5 or -4.
                        // Their discrepancy is 8 (unrepresentable) or 7;
                        // the corrected estimate is 10 or 8.75. With
                        // rtol 3, the scale is 15 or 12 and must accept.
                        // For mode 4 rtol 2, the old ratio 7/8 accepted
                        // but the correct local estimate 8.75/8 rejects.
                        trial = (mode == 3 ? -5.0 : -4.0) * 0x1p1021;
                        full = 3.0 * 0x1p1021;
                        first = ((mode == 3 ? -5.0 : -4.0) - b) * 0x1p1021;
                        atol = 1.0;
                        rtol = strict ? (mode == 3 ? 1.0 : 2.0) : 3.0;
                    }
                    TimedOdeOptions options;
                    options.initial_step = options.maximum_step = std::abs(h);
                    options.minimum_step = 0.0;
                    options.absolute_tolerance = atol;
                    options.relative_tolerance = rtol;
                    options.maximum_steps = 1;
                    std::vector<std::pair<double, double>> calls;
                    int jac_calls = 0, event_calls = 0;
                    const TimedRhs rhs = [&](double t, const Vector& state) {
                        calls.emplace_back(t, state(0));
                        double rate;
                        if (!huge_error)
                            rate = (t - start) / tick * rate_unit;
                        else if (t == start)
                            rate = 0.0;
                        else if (t == mid)
                            rate = direction * (((mode == 3 ? -5.0 : -4.0) - b) / a) * 0x1p1021;
                        else
                            rate = direction * 0x1p1021;
                        return Vector::Constant(1, rate);
                    };
                    const TimedJacobian jac = [&](double, const Vector&) {
                        ++jac_calls;
                        return Matrix::Zero(1, 1);
                    };
                    options.events = {{[&](double, const Vector&) {
                        ++event_calls;
                        return 1.0;
                    }, ODEEventDirection::any, false}};
                    const Vector zero = Vector::Zero(1);
                    const auto result = integrate_implicit_euler(rhs, jac, zero, start, stop, options);
                    // Both methods solve the same full and two-substep trial
                    // equations; only the corrected error estimate decides
                    // whether the retained state is committed.
                    CHECK(calls.size() == 7 && jac_calls == 3 && calls[0].first == start &&
                          calls[1].first == stop && calls[2] == std::make_pair(stop, full) &&
                          calls[3].first == mid && calls[4] == std::make_pair(mid, first) &&
                          calls[5].first == stop && calls[6] == std::make_pair(stop, trial));
                    if (strict) {
                        CHECK(result.status == NumericalStatus::max_iterations && result.reached_time == start &&
                              result.state == zero && result.accepted_steps == 0 && result.rejected_steps == 1 &&
                              result.times.size() == 1 && result.states.size() == 1 && result.events.empty() &&
                              event_calls == 1);
                    } else {
                        CHECK(result.complete() && result.reached_time == stop && result.state(0) == trial &&
                              result.accepted_steps == 1 && result.rejected_steps == 0 &&
                              result.times.size() == 2 && result.states.size() == 2 && event_calls == 2);
                    }
                }
            }
        }
    }
}

void implicit_euler_adjacent_error_regressions() {
    // All intervals here have exactly two representable endpoints. The
    // backward Euler root can converge even when its integration error is
    // far larger than the requested local tolerance.
    for (double direction : {1.0, -1.0}) {
        for (int mode = 0; mode < 11; ++mode) {
            double start = direction > 0.0 ? 0x1p52 : 0x1p52 + 1.0;
            double h = direction, initial = 1.0, trial = 0.0;
            double atol = 1e-10, rtol = 0.0;
            bool accept = false;
            const bool constant = mode == 0;
            const bool linear = mode == 1 || mode == 2;
            const bool affine = mode == 3 || mode == 4 || mode == 6;
            const bool tiny = mode == 7 || mode == 8;
            const bool huge = mode == 9 || mode == 10;
            if (constant) {
                trial = 3.0; accept = true;
            } else if (linear) {
                // BE endpoint 1/2, exact exp(-1), companion discrepancy 1/4.
                trial = 0.5;
                if (mode == 2) { atol = 0.25; accept = true; }
            } else if (affine) {
                // x'=±2(t-start): exact integral ±1, BE ±2, error proxy ±1.
                initial = 0.0;
                trial = mode == 6 ? -2.0 : 2.0;
                atol = mode == 4 ? 1.0 : 0.5;
                accept = mode == 4;
            } else if (mode == 5) {
                // x'=-direction*x²: true endpoint 1/2, BE positive root.
                trial = (std::sqrt(5.0) - 1.0) / 2.0;
                atol = 1e-9;
            } else if (tiny) {
                // Half of the smallest subnormal step underflows and the
                // derivative difference overflows; their product / 2 = 2^-51.
                h = direction * std::numeric_limits<double>::denorm_min();
                start = direction > 0.0 ? 0.0 : std::abs(h);
                initial = 0.0;
                trial = 0x1p-51;
                atol = (mode == 7 ? 0.5 : 1.0) * trial;
                accept = mode == 8;
            } else {
                // At a four-unit adjacent clock gap, the exact companion
                // magnitude is 9*2^1021 (unrepresentable). With rtol 8 the
                // scale also overflows but the normalized error is 9/16.
                h = 4.0 * direction;
                start = direction > 0.0 ? 0x1p54 : 0x1p54 + 4.0;
                initial = 0.0;
                trial = 0x1p1022;
                atol = 1.0;
                rtol = mode == 9 ? 1.0 : 8.0;
                accept = mode == 10;
            }
            const double stop = start + h;
            CHECK(std::nextafter(start, stop) == stop);
            TimedOdeOptions options;
            options.initial_step = options.maximum_step = std::abs(h);
            options.minimum_step = 0.0;
            options.absolute_tolerance = atol;
            options.relative_tolerance = rtol;
            options.maximum_steps = 20;
            int rhs_calls = 0, jac_calls = 0, event_calls = 0;
            double final_trial = 0.0;
            const TimedRhs rhs = [&](double t, const Vector& state) {
                ++rhs_calls;
                final_trial = state(0);
                double rate;
                if (constant)
                    rate = 2.0 * direction;
                else if (linear)
                    rate = -direction * state(0);
                else if (affine)
                    rate = (mode == 6 ? -2.0 : 2.0) * (t - start);
                else if (mode == 5)
                    rate = -direction * state(0) * state(0);
                else if (huge)
                    rate = t == start ? -direction * 0x1p1023 : direction * 0x1p1020;
                else
                    rate = t == start ? -direction * 0x1p1023 : direction * 0x1p1023;
                return Vector::Constant(1, rate);
            };
            const TimedJacobian jac = [&](double, const Vector& state) {
                ++jac_calls;
                return Matrix::Constant(1, 1, linear ? -direction :
                                        mode == 5 ? -2.0 * direction * state(0) : 0.0);
            };
            options.events = {{[&](double, const Vector& state) {
                ++event_calls;
                return state(0) + 10.0;
            }, ODEEventDirection::any, false}};
            const Vector x = Vector::Constant(1, initial);
            const auto result = integrate_implicit_euler(rhs, jac, x, start, stop, options);
            // The converged trial stage and all RHS/Jacobian work are
            // unchanged. Only its acceptance is now subject to an estimate.
            CHECK((mode == 5 ? std::abs(final_trial - trial) < 1e-8 : final_trial == trial));
            CHECK(rhs_calls == (mode == 5 ? 6 : 3) && jac_calls == (mode == 5 ? 4 : 1));
            if (accept) {
                CHECK(result.complete() && result.reached_time == stop && result.state(0) == trial &&
                      result.accepted_steps == 1 && result.rejected_steps == 0 &&
                      result.times.size() == 2 && result.states.size() == 2 && event_calls == 2);
            } else {
                CHECK(result.status == NumericalStatus::tolerance_not_met && result.reached_time == start &&
                      result.state == x && result.accepted_steps == 0 && result.rejected_steps == 1 &&
                      result.times.size() == 1 && result.states.size() == 1 && result.events.empty() &&
                      event_calls == 1);
            }
        }
    }
}

void implicit_rounded_probe_jacobian_regressions() {
    // There is no representable midpoint between these two clock values;
    // backward Euler therefore solves one implicit stage of length one.
    constexpr double t0 = 0x1p52, tf = t0 + 1.0;
    constexpr double ulp = 0x1p-52;
    constexpr double alpha = 0x1.fffffffffffffp-1;
    for (double sign : {1.0, -1.0}) {
        const double center = sign * std::nextafter(2.0, 0.0);
        const double target = sign * 2.0;
        const Vector initial = Vector::Constant(1, center);
        const double requested = 0x1p-26 * std::abs(center);
        const double left = center - requested, right = center + requested;
        CHECK(right - left != 2.0 * requested && center - left != right - center);
        for (int mode = 0; mode < 3; ++mode) {
            const bool quadratic = mode != 0;
            const bool tie = mode == 2;
            const double curvature = tie ? 0x1p52 : 0x1p51;
            // Linear: 1-h*alpha=2^-53, so rounding the denominator by the
            // nominal rather than actual probe width makes the Newton step
            // disappear. Quadratic: true derivative at center is zero, but
            // the shifted midpoint spuriously estimates a slope near one.
            // The larger quadratic is a genuine rounding tie after the
            // exact Newton update. Keep its residual tolerance but allow a
            // second Newton iteration for the rounded samples to resolve it.
            const double forcing = quadratic ? (tie ? 2.0 : 1.5) * ulp : 0x1p-105;
            TimedOdeOptions options;
            options.initial_step = options.maximum_step = 1.0;
            options.minimum_step = options.relative_tolerance = 0.0;
            options.absolute_tolerance = forcing / 4.0;
            options.maximum_newton_iterations = tie ? 2 : 1;
            std::vector<std::pair<double, double>> calls;
            const TimedRhs rhs = [&](double t, const Vector& x) {
                calls.emplace_back(t, x(0));
                const double z = x(0) - center;
                const double value = quadratic ? sign * std::fma(-curvature, z * z, forcing)
                                               : std::fma(alpha, z, sign * forcing);
                return Vector::Constant(1, value);
            };
            const TimedJacobian jac = [&](double, const Vector& x) {
                return Matrix::Constant(1, 1, quadratic ? -sign * 2.0 * curvature * (x(0) - center)
                                                        : alpha);
            };
            const auto numerical = integrate_implicit_euler(rhs, {}, initial, t0, tf, options);
            const auto numerical_calls = calls;
            calls.clear();
            const auto analytic = integrate_implicit_euler(rhs, jac, initial, t0, tf, options);
            // The ill-conditioned linear stage converges at the exact
            // target, but its local integration defect exceeds the original
            // stringent tolerance. Verify that stage by its final RHS call
            // while requiring the committed trajectory to remain unchanged.
            if (quadratic) {
                CHECK(analytic.complete() && numerical.complete() && numerical.state(0) == target &&
                      numerical.state == analytic.state && numerical.reached_time == tf &&
                      numerical.accepted_steps == 1 && numerical.rejected_steps == 0);
            } else {
                CHECK(analytic.status == NumericalStatus::tolerance_not_met &&
                      numerical.status == analytic.status && numerical.state == initial &&
                      analytic.state == initial && numerical.reached_time == t0 &&
                      analytic.reached_time == t0 && numerical.accepted_steps == 0 &&
                      numerical.rejected_steps == 1 && analytic.accepted_steps == 0 &&
                      analytic.rejected_steps == 1);
            }
            CHECK(numerical.newton_iterations == (tie ? 2 : 1) &&
                  numerical.newton_iterations == analytic.newton_iterations);
            CHECK(calls.size() == 3 && calls.back().second == target &&
                  (numerical_calls.size() == 5 || (tie && numerical_calls.size() == 8)) &&
                  numerical_calls[0] == calls[0] && numerical_calls[1] == calls[1] &&
                  numerical_calls.back() == calls[2]);
            const auto first = numerical_calls[2], second = numerical_calls[3];
            CHECK(first.first == tf && second.first == tf &&
                  ((first.second == left && second.second == right) ||
                   (first.second == right && second.second == left)));
        }

        // The SDIRK stage uses the same Jacobian kernel. The time multiplier
        // makes the first stage stationary; the second has the same quadratic
        // stage equation after scaling by gamma, with a known solution.
        constexpr double gamma = 0.29289321881345247559915563789515096;
        for (bool tie : {false, true}) {
            const double scaled_curvature = (tie ? 1.0 : 0.5) / (gamma * ulp);
            const double scaled_forcing = (tie ? 2.0 : 1.5) * ulp / gamma;
            TimedOdeOptions options;
            options.initial_step = options.maximum_step = 1.0;
            options.minimum_step = options.relative_tolerance = 0.0;
            options.absolute_tolerance = 2.0 * ulp;
            options.maximum_newton_iterations = tie ? 2 : 1;
            std::vector<std::pair<double, double>> calls;
            const TimedRhs rhs = [&](double t, const Vector& x) {
                calls.emplace_back(t, x(0));
                const double z = x(0) - center;
                return Vector::Constant(1, (t - t0) * sign * std::fma(-scaled_curvature, z * z, scaled_forcing));
            };
            const TimedJacobian jac = [&](double t, const Vector& x) {
                return Matrix::Constant(1, 1, (t - t0) * -sign * 2.0 * scaled_curvature * (x(0) - center));
            };
            const auto numerical = integrate_sdirk2(rhs, {}, initial, t0, tf, options);
            const auto numerical_calls = calls;
            calls.clear();
            const auto analytic = integrate_sdirk2(rhs, jac, initial, t0, tf, options);
            CHECK(analytic.complete() && numerical.complete() && numerical.state(0) == target &&
                  numerical.state == analytic.state && numerical.reached_time == tf &&
                  numerical.accepted_steps == 1 && numerical.rejected_steps == 0 &&
                  numerical.newton_iterations == (tie ? 3 : 2) &&
                  numerical.newton_iterations == analytic.newton_iterations);
            CHECK(calls.size() == 4 &&
                  (numerical_calls.size() == 6 || (tie && numerical_calls.size() == 9)) &&
                  numerical_calls[0] == calls[0] && numerical_calls[1] == calls[1] &&
                  numerical_calls[2] == calls[2] && numerical_calls.back() == calls[3]);
            const auto first = numerical_calls[3], second = numerical_calls[4];
            CHECK(first.first == tf && second.first == tf &&
                  ((first.second == left && second.second == right) ||
                   (first.second == right && second.second == left)));
        }
    }
}

} // namespace

int main() {
    sdirk2_stability_order_and_stiffness();
    sdirk2_clock_events_and_failed_trials();
    dormand_prince_embedded_error_regressions();
    dormand_prince_stage_range_regressions();
    dormand_prince_embedded_normalized_range_regressions();
    ode_tolerance_scale_range_regressions();
    ode_event_clock_consistency_regressions();
    ode_event_exponent_range_regressions();
    ode_event_dense_range_regressions();
    ode_representable_step_bound_regressions();
    ode_time_grid_full_range_regressions();
    ode_rejected_clock_progress_regressions();
    implicit_newton_factorization_regressions();
    backward_euler_adaptive_newton_recovery();
    implicit_retry_factor_cache_regression();
    implicit_endpoint_reuse_regressions();
    implicit_difference_probe_regressions();
    implicit_difference_range_regressions();
    implicit_euler_unequal_substep_error_regressions();
    implicit_euler_adjacent_error_regressions();
    implicit_rounded_probe_jacobian_regressions();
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

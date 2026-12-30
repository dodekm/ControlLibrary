#include <control_library/boundary_value.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition))                                                                          \
            std::abort();                                                                          \
    } while (false)

using namespace control_library;

int main() {
    // The full first Newton step crosses the pole at y(0)=1.
    const BoundaryValueProblem riccati{
        [](double, const Vector& state) -> Vector { return state.array().square().matrix(); },
        [](const Vector&, const Vector& final) -> Vector { return final.array() - 1.0; }, 0, 1};
    BoundaryValueOptions options;
    options.integration.absolute_tolerance = 1e-12;
    options.integration.relative_tolerance = 1e-10;
    options.integration.requested_times = {0, 0.3, 0.8, 1};
    const auto nonlinear = solve_boundary_value(riccati, Vector::Constant(1, -0.7), options);
    CHECK(nonlinear.complete());
    CHECK(nonlinear.iterations > 1);
    CHECK(nonlinear.trajectory.reached_time == 1);
    CHECK(std::abs(nonlinear.boundary_residual(0)) <= options.residual_tolerance);
    for (double time : options.integration.requested_times) {
        const auto sample =
            std::find(nonlinear.trajectory.times.begin(), nonlinear.trajectory.times.end(), time);
        CHECK(sample != nonlinear.trajectory.times.end());
        const auto index = sample - nonlinear.trajectory.times.begin();
        CHECK(std::abs(nonlinear.trajectory.states[index](0) - 1.0 / (2.0 - time)) < 2e-8);
    }

    // y'' = -y, y(0)=0, y(pi/2)=1 has solution y(t)=sin(t).
    const double half_pi = std::acos(-1.0) / 2.0;
    const BoundaryValueProblem oscillator{
        [](double, const Vector& state) { return (Vector(2) << state(1), -state(0)).finished(); },
        [](const Vector& initial, const Vector& final) {
            return (Vector(2) << initial(0), final(0) - 1.0).finished();
        },
        0, half_pi};
    options.integration.requested_times = {0.4, 1.2};
    const auto linear = solve_boundary_value(oscillator, Vector::Zero(2), options);
    CHECK(linear.complete());
    for (size_t sample = 0; sample < linear.trajectory.times.size(); ++sample) {
        const double time = linear.trajectory.times[sample];
        const Vector expected = (Vector(2) << std::sin(time), std::cos(time)).finished();
        CHECK((linear.trajectory.states[sample] - expected).norm() < 2e-8);
    }

    // y'=0 with y(1)-y(0)=1 produces a constant residual and a singular shooting Jacobian.
    const BoundaryValueProblem inconsistent{
        [](double, const Vector& state) { return Vector::Zero(state.size()); },
        [](const Vector& initial, const Vector& final) -> Vector {
            return final - initial - Vector::Ones(initial.size());
        }};
    const auto failed = solve_boundary_value(inconsistent, Vector::Zero(1));
    CHECK(failed.status == NumericalStatus::numerical_failure);
    CHECK(failed.trajectory.complete());
    CHECK(failed.boundary_residual(0) == -1);

    BoundaryValueOptions limited;
    limited.maximum_backtracks = 0;
    const auto stalled = solve_boundary_value(riccati, Vector::Constant(1, -0.7), limited);
    CHECK(stalled.status == NumericalStatus::tolerance_not_met);
    CHECK(stalled.trajectory.states.front()(0) == -0.7);

    // The upper probe is outside the initial-state domain. The lower probe
    // gives a valid one-sided derivative while retaining the accepted shot's history.
    constexpr double start = 0.25, end = 1.5, expected_initial = 0.98;
    const double expected_final = expected_initial * std::exp(-0.4 * (end - start));
    double minimum_initial = 0.5;
    std::vector<double> completed_shots;
    const BoundaryValueProblem restricted{
        [&](double time, const Vector& state) -> Vector {
            if (time == start && (state(0) < minimum_initial || state(0) > 1.05)) {
                throw std::domain_error("Initial state outside the model domain");
            }
            return -0.4 * state;
        },
        [&](const Vector& initial, const Vector& final) -> Vector {
            completed_shots.push_back(initial(0));
            return final.array() - expected_final;
        },
        start, end};
    BoundaryValueOptions one_sided = options;
    one_sided.difference_step = 0.3;
    one_sided.integration.requested_times = {end, 0.8, start, 0.3, 0.8};
    const auto recovered = solve_boundary_value(restricted, Vector::Constant(1, 0.9), one_sided);
    CHECK(recovered.complete());
    CHECK(recovered.iterations == 1);
    CHECK(completed_shots.size() == 3);
    CHECK(completed_shots[0] == 0.9);
    CHECK(std::abs(completed_shots[1] - 0.6) < 1e-14);
    CHECK(std::abs(completed_shots[2] - expected_initial) < 2e-8);
    CHECK(recovered.trajectory.reached_time == end);
    CHECK(recovered.trajectory.times.size() == recovered.trajectory.states.size());
    CHECK(recovered.trajectory.times.size() ==
          static_cast<std::size_t>(recovered.trajectory.accepted_steps + 1));
    for (double time : one_sided.integration.requested_times) {
        const auto sample =
            std::find(recovered.trajectory.times.begin(), recovered.trajectory.times.end(), time);
        CHECK(sample != recovered.trajectory.times.end());
        const auto index = sample - recovered.trajectory.times.begin();
        const double expected = expected_initial * std::exp(-0.4 * (time - start));
        CHECK(std::abs(recovered.trajectory.states[index](0) - expected) < 2e-8);
    }

    minimum_initial = 0.85;
    completed_shots.clear();
    const auto invalid_probes =
        solve_boundary_value(restricted, Vector::Constant(1, 0.9), one_sided);
    CHECK(invalid_probes.status == NumericalStatus::numerical_failure);
    CHECK(invalid_probes.iterations == 0);
    CHECK(invalid_probes.trajectory.complete());
    CHECK(invalid_probes.trajectory.states.front()(0) == 0.9);
    CHECK(completed_shots.size() == 1);

    options.integration.requested_times.push_back(2.0);
    try {
        solve_boundary_value(oscillator, Vector::Zero(2), options);
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
    // A requested perturbation below one ULP still has distinct adjacent
    // representable probes. For y'=0 with y(1)=2 the converged initial value is 2.
    BoundaryValueProblem stationary{
        [](double, const Vector& x) { return Vector::Zero(x.size()); },
        [](const Vector&, const Vector& final) -> Vector { return final.array() - 2.0; },
        0.0, 1.0};
    BoundaryValueOptions tiny_step;
    tiny_step.difference_step = 0x1p-60;
    tiny_step.integration.minimum_step = 0.0;
    const auto adjacent = solve_boundary_value(stationary, Vector::Ones(1), tiny_step);
    CHECK(adjacent.complete() && adjacent.iterations >= 1 &&
          adjacent.boundary_residual[0] == 0.0 && adjacent.trajectory.state[0] == 2.0);

    // Both boundary residuals are finite but their difference overflows;
    // the actual slope is 2^1023 and the exact solution is y=1/4.
    stationary.boundary_residual = [](const Vector&, const Vector& final) -> Vector {
        return (0x1p1023 * (final.array() - 0.25)).matrix();
    };
    BoundaryValueOptions scaled;
    scaled.difference_step = 1.0;
    const auto finite_slope = solve_boundary_value(stationary, Vector::Zero(1), scaled);
    CHECK(finite_slope.complete() && finite_slope.boundary_residual[0] == 0.0 &&
          finite_slope.trajectory.state[0] == 0.25);

    // Distinct finite probe coordinates can themselves have an overflowing separation.
    // Both endpoints are finite, and the actual central-difference derivative is one.
    stationary.boundary_residual = [](const Vector&, const Vector& final) -> Vector {
        return (final.array() - 1.0).matrix();
    };
    const double top = std::numeric_limits<double>::max();
    scaled.difference_step = top;
    const auto wide_span = solve_boundary_value(stationary, Vector::Zero(1), scaled);
    CHECK(wide_span.complete() && wide_span.trajectory.state[0] == 1.0);

    // At the finite range boundary only the inward neighboring probe exists.
    stationary.boundary_residual = [](const Vector&, const Vector& final) -> Vector {
        return (final.array() - 0x1p1022).matrix();
    };
    scaled.difference_step = 0x1p-60;
    const auto inward = solve_boundary_value(stationary, Vector::Constant(1, top), scaled);
    CHECK(inward.complete() && inward.trajectory.state[0] == 0x1p1022);

    // At +/-1 the two next representable probes can have oriented offsets
    // u=-1,+2. Both are roots of the smooth quadratic boundary residual
    // u^2-u-2; their secant is zero, but its local derivative at u=0 is -1.
    // The full corrected Newton step u=-2 increases the norm, and its half
    // step u=-1 is an exact root. Every shot is the constant exact IVP.
    for (double sign : {1., -1.}) {
        for (int mode = 0; mode < 7; ++mode) {
            const double center = sign;
            const auto coordinate = [&](double x) { return sign * (x - center) * 0x1p53; };
            BoundaryValueProblem boundary;
            BoundaryValueOptions shooting;
            shooting.integration.initial_step = .25;
            shooting.integration.maximum_step = .25;
            shooting.integration.minimum_step = 0.;
            shooting.difference_step = mode == 6 ? 0x1p-10 : 0x1p-53;
            shooting.residual_tolerance = 1e-12;
            if (mode == 1) shooting.maximum_backtracks = 0;
            int rhs_calls = 0;
            std::vector<double> coords;
            boundary.dynamics = [&](double, const Vector&) -> Vector {
                ++rhs_calls;
                return Vector::Zero(1);
            };
            boundary.boundary_residual = [&](const Vector& initial, const Vector& final) -> Vector {
                CHECK(initial == final);
                const double u = coordinate(final(0));
                coords.push_back(u);
                if ((mode == 2 && u < 0.) || (mode == 3 && u > 0.) || (mode == 4 && u != 0.))
                    return Vector::Constant(1, std::numeric_limits<double>::quiet_NaN());
                if (mode == 2 || mode == 5) return Vector::Constant(1, u - 2.);
                if (mode == 3) return Vector::Constant(1, u + 1.);
                if (mode == 4) return Vector::Ones(1);
                if (mode == 6) return Vector::Constant(1, sign * final(0) - 1.25);
                return Vector::Constant(1, u * u - u - 2.);
            };
            const auto shot = solve_boundary_value(boundary, Vector::Constant(1, center), shooting);
            CHECK(shot.trajectory.complete() && shot.trajectory.reached_time == 1. &&
                  shot.trajectory.accepted_steps == 4 && shot.trajectory.rejected_steps == 0 &&
                  rhs_calls == 25 * static_cast<int>(coords.size()) && shot.trajectory.times.size() == 5);
            for (const Vector& state : shot.trajectory.states)
                CHECK(state == shot.trajectory.states.front());
            const double u = coordinate(shot.trajectory.states.front()(0));
            if (mode == 0) {
                CHECK(shot.complete() && shot.iterations == 1 && u == -1. &&
                      shot.boundary_residual(0) == 0.);
                // One nominal shot, two derivative probes and two
                // line-search trials. The accepted residual corrects the
                // derivative without an extra nominal integration.
                CHECK((coords == std::vector<double>{0., sign > 0. ? 2. : -1.,
                                                       sign > 0. ? -1. : 2., -2., -1.}));
            } else if (mode == 1) {
                CHECK(shot.status == NumericalStatus::tolerance_not_met && shot.iterations == 0 &&
                      u == 0. && shot.boundary_residual(0) == -2. && coords.size() == 4 &&
                      coords.back() == -2.);
            } else if (mode == 2 || mode == 5) {
                CHECK(shot.complete() && shot.iterations == 1 && u == 2. &&
                      shot.boundary_residual(0) == 0. && coords.size() == 4);
            } else if (mode == 3) {
                CHECK(shot.complete() && shot.iterations == 1 && u == -1. &&
                      shot.boundary_residual(0) == 0. && coords.size() == 4);
            } else if (mode == 4) {
                CHECK(shot.status == NumericalStatus::numerical_failure && shot.iterations == 0 &&
                      u == 0. && shot.boundary_residual(0) == 1. && coords.size() == 3);
            } else {
                CHECK(shot.complete() && shot.iterations == 1 &&
                      shot.trajectory.states.front()(0) == sign * 1.25 &&
                      shot.boundary_residual(0) == 0. && coords.size() == 4);
            }
        }
    }

    // Finite ordered clock endpoints remain valid even if b-a overflows.
    // The timed integrator already handles finite subdivisions of such spans.
    for (int mode = 0; mode < 7; ++mode) {
        const double magnitude = mode == 0 || mode == 6 ? 0x1p1023 : top;
        const double start_time = -magnitude, end_time = magnitude;
        CHECK(std::isinf(end_time - start_time));
        BoundaryValueOptions shooting;
        shooting.integration.initial_step = shooting.integration.maximum_step = magnitude;
        shooting.integration.minimum_step = 0.;
        shooting.integration.maximum_steps = 50;
        shooting.integration.requested_times = {end_time, 0., start_time, 0.};
        if (mode == 2) shooting.integration.initial_step = shooting.integration.maximum_step = 0.;
        if (mode == 3) shooting.integration.maximum_step = .5*magnitude;
        if (mode == 4) shooting.integration.maximum_steps = 1;
        if (mode == 5) shooting.integration.initial_step = shooting.integration.maximum_step = 0x1p969;
        const bool fit = mode == 3 || mode == 6;
        const Vector initial = Vector::Constant(1, fit ? .5 : 2.);
        const double rate = mode == 6 ? 0x1p-1022 : 0.;
        // In mode 6 each 2^1023-long half-step adds exactly two.
        const double target = 2. + (mode == 6 ? 4. : 0.);
        int rhs_calls = 0, residual_calls = 0;
        BoundaryValueProblem boundary;
        boundary.initial_time = start_time;
        boundary.final_time = end_time;
        boundary.dynamics = [&](double time, const Vector& state) {
            CHECK(std::isfinite(time) && time >= start_time && time <= end_time && state.allFinite());
            ++rhs_calls;
            return Vector::Constant(1, rate);
        };
        boundary.boundary_residual = [&](const Vector&, const Vector& final) {
            ++residual_calls;
            return Vector::Constant(1, final(0) - target);
        };
        const auto shot = solve_boundary_value(boundary, initial, shooting);
        CHECK(shot.trajectory.times.front() == start_time && shot.trajectory.states.size() ==
              shot.trajectory.times.size() && shot.trajectory.rejected_steps == 0);
        const auto direct = integrate_dormand_prince(
            [rate](double, const Vector&) { return Vector::Constant(1, rate); },
            shot.trajectory.states.front(), start_time, end_time, shooting.integration);
        CHECK(shot.trajectory.status == direct.status && shot.trajectory.times == direct.times &&
              shot.trajectory.state == direct.state && shot.trajectory.states == direct.states &&
              shot.trajectory.reached_time == direct.reached_time &&
              shot.trajectory.accepted_steps == direct.accepted_steps);
        if (mode == 4 || mode == 5) {
            CHECK(!shot.complete() && shot.status == (mode == 4 ? NumericalStatus::max_iterations
                                                                : NumericalStatus::tolerance_not_met) &&
                  shot.trajectory.accepted_steps == (mode == 4 ? 1 : 0) &&
                  shot.trajectory.reached_time == (mode == 4 ? 0. : start_time) &&
                  residual_calls == 0 && shot.boundary_residual.size() == 0 &&
                  shot.trajectory.state == initial);
        } else {
            CHECK(shot.complete() && shot.trajectory.complete() &&
                  shot.trajectory.reached_time == end_time &&
                  std::abs(shot.trajectory.state(0) - target) <= shooting.residual_tolerance &&
                  std::abs(shot.trajectory.states.front()(0) - 2.) < 1e-8 &&
                  std::abs(shot.boundary_residual(0)) <= shooting.residual_tolerance &&
                  std::find(shot.trajectory.times.begin(), shot.trajectory.times.end(), 0.) !=
                      shot.trajectory.times.end());
            if (fit) CHECK(shot.iterations > 0 && residual_calls >= 4);
            else CHECK(shot.iterations == 0 && residual_calls == 1 &&
                       rhs_calls == 1 + 6*shot.trajectory.accepted_steps);
        }
    }
    // Reject malformed clock order/values before invoking even one callback.
    {
        const double infinity = std::numeric_limits<double>::infinity();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double invalid[][2] = {{1.,0.}, {0.,0.}, {nan,1.}, {0.,nan},
                                     {-infinity,1.}, {0.,infinity}};
        int calls = 0;
        BoundaryValueProblem boundary;
        boundary.dynamics = [&](double, const Vector&) { ++calls; return Vector::Zero(1); };
        boundary.boundary_residual = [&](const Vector&, const Vector&) { ++calls; return Vector::Zero(1); };
        for (const auto& clocks : invalid) {
            boundary.initial_time = clocks[0]; boundary.final_time = clocks[1];
            try {
                (void)solve_boundary_value(boundary, Vector::Zero(1));
                CHECK(false);
            } catch (const std::invalid_argument&) {}
        }
        CHECK(calls == 0);
    }

}

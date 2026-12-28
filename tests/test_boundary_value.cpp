#include <control_library/boundary_value.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
}

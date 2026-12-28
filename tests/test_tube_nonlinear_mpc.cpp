#include <control_library/tube_nonlinear_mpc.hpp>

#include <cmath>
#include <stdexcept>

using namespace control_library;

namespace {

Vector scalar(double value) {
    return Vector::Constant(1, value);
}

Matrix matrix(double value) {
    return Matrix::Constant(1, 1, value);
}

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double transition(double state, double input) {
    return 0.5 * state + input + 0.125 * std::sin(state);
}

MultipleShootingProblem problem() {
    MultipleShootingProblem result;
    result.system.state_dimension = 1;
    result.system.input_dimension = 1;
    result.system.sample_time = 0.125;
    result.system.transition.value = [](double, const Vector& state, const Vector& input,
                                        const Vector&) { return scalar(transition(state(0), input(0))); };
    result.system.transition.jacobian = [](double, const Vector& state, const Vector&,
                                           const Vector&) {
        return ModelJacobian{matrix(0.5 + 0.125 * std::cos(state(0))), matrix(1.0), Matrix(1, 0)};
    };
    result.horizon = 2;
    result.lower_state = Matrix::Constant(1, 3, -1.0);
    result.upper_state = Matrix::Constant(1, 3, 1.0);
    result.lower_input = scalar(-0.5);
    result.upper_input = scalar(0.5);
    result.stage_cost = [](double, const Vector& state, const Vector& input) {
        const double difference = input(0) - 0.125;
        return StageObjectiveEvaluation{0.5 * (difference * difference + state(0) * state(0)),
                                        state, scalar(difference)};
    };
    result.terminal_cost = [](double, const Vector& state) {
        return ObjectiveEvaluation{0.5 * state.squaredNorm(), state};
    };
    return result;
}

void contractive_disturbance_sequence() {
    const Matrix gain = matrix(0.25);
    const double contraction = affine_input_contraction_bound(matrix(0.5), matrix(1), gain, 0.125);
    check(contraction >= 0.375 && contraction < 0.375 + 1e-12,
          "The helper bounds the analytical global contraction");
    TubeNonlinearMpc controller(problem(), gain, scalar(0.125), contraction);
    check(controller.preparation_status() == NumericalStatus::success &&
              controller.state_radius() >= 0.2 && controller.state_radius() < 0.2 + 1e-12 &&
              controller.input_margin()(0) >= 0.05 && controller.input_margin()(0) < 0.05 + 1e-12,
          "The scalar tube and control margins match the geometric-series bound");

    double measured = 0.5;
    double previous_disturbance = 0.0;
    for (int k = 0; k < 10; ++k) {
        const auto result = controller.update(k * 0.125, scalar(measured));
        check(result.complete() && result.command && result.plan.complete() &&
                  result.verified_nominal_states.cols() == 3 && controller.next_time(),
              "The prepared nonlinear tube continues through varying bounded disturbances");
        const double center = result.verified_nominal_states(0, 0);
        const double nominal = result.plan.controls(0, 0);
        const double applied = (*result.command)(0);
        const double next_center = transition(center, nominal);
        check(std::abs(result.error(0) - (measured - center)) < 1e-14 &&
                  std::abs(applied - (nominal - 0.25 * result.error(0))) < 1e-14 &&
                  std::abs((*controller.nominal_state())(0) - next_center) < 1e-14 &&
                  std::abs(result.verified_nominal_states(0, 1) - next_center) < 1e-14 &&
                  std::abs(result.verified_nominal_states(0, 2) -
                           transition(next_center, result.plan.controls(0, 1))) < 1e-14,
              "Nominal and applied transitions follow the independent scalar recurrence");
        check(std::abs(applied) <= 0.5 && std::abs(measured) <= 1.0 &&
                  std::abs(result.error(0)) <= controller.state_radius(),
              "Sampled inputs, states and errors satisfy the physical boxes");
        if (k == 0) {
            check(!result.disturbance, "The first measurement has no predecessor");
        } else {
            check(result.disturbance &&
                      std::abs((*result.disturbance)(0) - previous_disturbance) < 1e-14,
                  "Inferred disturbance uses the actual previous command");
        }
        previous_disturbance = k % 2 == 0 ? 0.0625 : -0.03125;
        measured = transition(measured, applied) + previous_disturbance;
        check(std::abs(measured - next_center) <= controller.state_radius(),
              "Independent worst-case sample remains inside the certified radius");
    }
}

void transactional_rejection() {
    // This intentionally optimistic claimed contraction fails the runtime check
    // after the nominal solve whenever the disturbance creates a nonzero error.
    TubeNonlinearMpc controller(problem(), matrix(0.25), scalar(0.125), 0.125);
    const auto first = controller.update(1.0, scalar(0.5));
    check(first.complete() && first.command && controller.next_time() && controller.nominal_state(),
          "A zero-error first sample prepares the rejection test");
    const double prediction = transition(0.5, (*first.command)(0));
    const double expected_time = *controller.next_time();
    const Vector saved_center = *controller.nominal_state();
    auto untouched = controller;

    const auto skipped = controller.update(expected_time + 0.125, scalar(prediction));
    check(!skipped.command && skipped.status == NumericalStatus::tolerance_not_met,
          "A skipped sample does not use a stale prediction");
    const auto outside = controller.update(expected_time, scalar(prediction + 0.25));
    check(!outside.command && outside.status == NumericalStatus::infeasible && outside.disturbance,
          "Disturbance outside the physical box is rejected");
    const auto optimistic = controller.update(expected_time, scalar(prediction + 0.0625));
    check(!optimistic.command && optimistic.plan.complete() &&
              optimistic.status == NumericalStatus::tolerance_not_met &&
              controller.next_time() == expected_time &&
              (*controller.nominal_state() - saved_center).isZero(0.0),
          "A post-solve contraction failure cannot advance controller state");

    const auto recovered = controller.update(expected_time, scalar(prediction));
    const auto reference = untouched.update(expected_time, scalar(prediction));
    check(recovered.complete() && reference.complete() && recovered.command && reference.command &&
              recovered.disturbance && recovered.disturbance->isZero(0.0) &&
              (*recovered.command - *reference.command).isZero(0.0) &&
              recovered.plan.optimization.iterations == reference.plan.optimization.iterations &&
              recovered.plan.optimization.function_evaluations ==
                  reference.plan.optimization.function_evaluations,
          "Corrected same-sample update preserves both previous prediction and warm start");
    controller.reset();
    const auto reset = controller.update(3.0, scalar(0.25));
    check(reset.complete() && !reset.disturbance && reset.error.isZero(0.0),
          "Reset permits a new time and measured center");
}

void invalid_and_empty_tightening() {
    auto tight = problem();
    tight.lower_input = scalar(-0.01);
    tight.upper_input = scalar(0.01);
    TubeNonlinearMpc impossible(tight, matrix(0.25), scalar(0.125), 0.5);
    check(impossible.preparation_status() == NumericalStatus::infeasible &&
              !impossible.update(0.0, scalar(0.0)).command,
          "An empty tightened box cannot issue a command");
    bool rejected = false;
    try {
        (void)TubeNonlinearMpc(problem(), matrix(0.25), scalar(0.125), 1.0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "The user certificate must establish strict contraction");
}

} // namespace

int main() {
    contractive_disturbance_sequence();
    transactional_rejection();
    invalid_and_empty_tightening();
}

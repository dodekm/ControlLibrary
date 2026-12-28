#include <control_library/tracking_design.hpp>

#include <cmath>
#include <stdexcept>

using namespace control_library;

static void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

int main() {
    const ContinuousStateSpace integrator{Matrix::Zero(1,1), Matrix::Ones(1,1),
                                          Matrix::Ones(1,1), Matrix::Zero(1,1)};
    const ContinuousQuadraticCost weights{Matrix::Ones(1,1), Matrix::Zero(1,1), Matrix::Ones(1,1)};
    const auto exact = design_sampled_lqr(integrator, weights, 0.5);
    check(exact.controller.complete(), "sampled LQR failed");
    check(std::abs(exact.model.B(0,0)-0.5)<1e-14 &&
          std::abs(exact.cost.Q(0,0)-0.5)<1e-14 &&
          std::abs(exact.cost.N(0,0)-0.125)<1e-14 &&
          std::abs(exact.cost.R(0,0)-13./24.)<1e-14, "exact ZOH integrator oracle");
    const double P = 7./std::sqrt(48.);
    const double K = (0.5*P + 0.125)/(13./24. + 0.25*P);
    check(std::abs(exact.controller.P(0,0)-P)<2e-12 && std::abs(exact.controller.K(0,0)-K)<2e-12,
          "sampled DARE must use the induced cross term");
    check(std::abs(exact.cost.Q(0,0)-4.*exact.cost.N(0,0)+4.*exact.cost.R(0,0)-13./6.)<1e-13,
          "exact held-input energy, not endpoint approximation");

    const DiscreteStateSpace plant{Matrix::Constant(1,1,.9), Matrix::Constant(1,1,.25),
                                   Matrix::Ones(1,1), Matrix::Constant(1,1,.08), .2};
    const auto servo = design_dlqi(plant, Matrix::Ones(1,1), Matrix::Constant(1,1,1.8),
                                   Matrix::Constant(1,1,.6));
    check(servo.controller.complete(), "scalar thermal LQI synthesis failed");
    check(servo.augmented_model.A(1,0) == -.2 && servo.reference_input(1,0) == .2 &&
              std::abs(servo.augmented_model.B(1,0) + .016) < 1e-16,
          "feedthrough and reference timing");
    const double desired = .8;
    double x = 0., sum_error = 0., y = 0.;
    for (int k=0;k<300;++k) {
        const double u = -servo.controller.K(0,0)*x-servo.controller.K(0,1)*sum_error;
        y = x + .08*u;
        const double next_x = .9*x+.25*u;
        sum_error += .2*(desired-y);
        x = next_x;
    }
    check(std::abs(y-desired)<1e-10, "integral regulator did not reject constant tracking error");
    auto unreachable = plant;
    unreachable.B.setZero();
    unreachable.D.setZero();
    const auto failed = design_dlqi(unreachable, Matrix::Ones(1,1), Matrix::Ones(1,1),
                                    Matrix::Ones(1,1));
    check(!failed.controller.complete(), "unreachable integral tracking must not report success");
    bool rejected = false;
    try {
        (void)design_dlqi(plant, Matrix::Ones(1,1), -Matrix::Ones(1,1), Matrix::Ones(1,1));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "negative integral penalty must be rejected");

    Matrix A(3, 3), B(3, 2), C = Matrix::Identity(3, 3), D = Matrix::Zero(3, 2);
    A << -0.4, 0.12, 0.0, -0.08, -0.7, 0.1, 0.0, -0.05, -1.0;
    B << 0.5, 0.1, 0.2, 0.4, 0.1, 0.7;
    const ContinuousStateSpace coupled{A, B, C, D};
    Matrix Q(3, 3), N(3, 2), R(2, 2);
    Q << 2.0, 0.1, 0.0, 0.1, 1.5, 0.05, 0.0, 0.05, 1.0;
    N << 0.03, -0.02, 0.01, 0.04, -0.02, 0.01;
    R << 1.0, 0.1, 0.1, 0.8;
    const ContinuousQuadraticCost coupled_cost{Q, N, R};
    const auto combined = design_sampled_lqr(coupled, coupled_cost, 0.05);
    const auto separate_model = discretize_zoh(coupled, 0.05);
    const auto separate_cost = discretize_quadratic_cost(coupled, coupled_cost, 0.05);
    const auto separate_controller =
        dlqr(separate_model, separate_cost.Q, separate_cost.R, separate_cost.N);
    check(combined.controller.complete() && separate_controller.complete(),
          "Coupled sampled LQR designs converge");
    check((combined.model.A - separate_model.A).norm() < 1e-12 &&
              (combined.model.B - separate_model.B).norm() < 1e-12,
          "Combined sampled LQR shares the exact ZOH transition");
    check((combined.cost.Q - separate_cost.Q).norm() < 1e-12 &&
              (combined.cost.N - separate_cost.N).norm() < 1e-12 &&
              (combined.cost.R - separate_cost.R).norm() < 1e-12,
          "Combined sampled LQR preserves all integrated cost blocks");
    check((combined.controller.K - separate_controller.K).norm() < 1e-11 &&
              (combined.controller.P - separate_controller.P).norm() < 1e-11,
          "Combined sampled LQR preserves the DARE solution");
}

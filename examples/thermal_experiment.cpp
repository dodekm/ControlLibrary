#include <control_library/experiment_design.hpp>
#include <control_library/output_sensitivity.hpp>
#include <control_library/robust_least_squares.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace control_library;

namespace {

struct ThermalRate {
    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(double, const Eigen::VectorX<Scalar>& x,
                                      const Eigen::VectorX<Scalar>& u,
                                      const Eigen::VectorX<Scalar>& p) const {
        Eigen::VectorX<Scalar> derivative(1);
        derivative(0) = (u(0) - p(0) * x(0)) / p(1);
        return derivative;
    }
};

SampledExperiment experiment(bool excite) {
    SampledExperiment schedule;
    schedule.initial_state = Vector::Zero(1);
    schedule.times = {0., 4., 9., 15., 22., 30., 40., 53., 65.};
    schedule.inputs = Matrix::Zero(1, static_cast<Eigen::Index>(schedule.times.size()));
    if (excite) {
        schedule.inputs << 0., 9., 9., 7., 7., 5., 5., 9., 6.;
    }
    return schedule;
}

Matrix analytical_temperatures(const SampledExperiment& schedule, const Vector& parameters) {
    Matrix observations = Matrix::Zero(1, static_cast<Eigen::Index>(schedule.times.size()));
    for (Eigen::Index k = 1; k < observations.cols(); ++k) {
        const double step = schedule.times[k] - schedule.times[k - 1];
        const double e = std::exp(-parameters(0) * step / parameters(1));
        observations(0, k) =
            e * observations(0, k - 1) + (1. - e) * schedule.inputs(0, k) / parameters(0);
    }
    return observations;
}

} // namespace

int main() {
    DifferentiableModelMap sensor;
    sensor.value = [](double, const Vector& x, const Vector&, const Vector&) { return x; };
    sensor.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Identity(1, 1), Matrix::Zero(1, 1), Matrix::Zero(1, 2)};
    };
    const TimedContinuousSystem model{1, 1, 2, 1, make_automatic_model_map(ThermalRate{}), sensor};
    const auto training = experiment(true);
    const Eigen::Vector2d truth(1.8, 40.);
    const Eigen::Vector2d initial(2.3, 32.);
    const auto informative = evaluate_sampled_outputs(model, training, initial);
    const auto idle = evaluate_sampled_outputs(model, experiment(false), initial);
    if (!informative.complete() || !idle.complete()) {
        return 1;
    }
    ParameterInformationOptions design_options;
    design_options.parameter_scales = initial;
    const auto information =
        analyze_parameter_information(informative.output_parameter_jacobian, design_options);
    const auto idle_information =
        analyze_parameter_information(idle.output_parameter_jacobian, design_options);

    Matrix observed = analytical_temperatures(training, truth);
    for (Eigen::Index k = 1; k < observed.cols(); ++k) {
        observed(0, k) += 0.001 * std::sin(2.1 * k);
    }
    const auto evaluate = [&](const Vector& log_parameters, bool derivatives) {
        ExperimentOptions options;
        options.compute_sensitivities = derivatives;
        const auto out = evaluate_sampled_outputs(model, training,
                                                  log_parameters.array().exp().matrix(), options);
        if (!out.complete()) {
            throw std::runtime_error(out.message);
        }
        return out;
    };
    LeastSquaresProblem fit_problem;
    fit_problem.residual = [&](const Vector& log_parameters) -> Vector {
        return (evaluate(log_parameters, false).outputs - observed).transpose();
    };
    fit_problem.jacobian = [&](const Vector& log_parameters) -> Matrix {
        return evaluate(log_parameters, true).output_parameter_jacobian *
               log_parameters.array().exp().matrix().asDiagonal();
    };
    const auto fit = robust_nonlinear_least_squares(fit_problem, initial.array().log().matrix());
    const Vector identified = fit.solution.array().exp();
    SampledExperiment held_out{{0., 11., 26., 48.}, Vector::Zero(1), Matrix(1, 4), {}};
    held_out.inputs << 0., 6., 12., 3.;
    const auto predicted = evaluate_sampled_outputs(model, held_out, identified);
    if (!predicted.complete()) {
        return 1;
    }
    const double maximum_error =
        (predicted.outputs - analytical_temperatures(held_out, truth)).cwiseAbs().maxCoeff();
    std::cout << "Sensitivity ranks, idle and excited " << idle_information.rank << " and "
              << information.rank << "\nIdentified conductance (W/K) and heat capacity (J/K) "
              << identified.transpose() << "\nMaximum held-out temperature error (K) "
              << maximum_error << '\n';
    return fit.status == NumericalStatus::success && idle_information.rank == 0 &&
                   information.rank == 2 && std::isfinite(information.log_determinant) &&
                   maximum_error < 0.01
               ? 0
               : 1;
}

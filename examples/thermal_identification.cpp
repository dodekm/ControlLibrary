#include <control_library/differentiable_models.hpp>
#include <control_library/ode.hpp>
#include <control_library/robust_least_squares.hpp>
#include <control_library/statistics.hpp>

#include <cmath>
#include <iostream>

using namespace control_library;

namespace {

constexpr double ambient = 20;
constexpr double power = 9;
constexpr double capacity = 40;
constexpr double true_conductance = 1.8;

Vector scalar(double value) {
    return Vector::Constant(1, value);
}

struct ThermalModel {
    template <typename Scalar> Scalar temperature(double time, const Scalar& conductance) const {
        using std::exp;
        const Scalar equilibrium_offset = power / conductance;
        return ambient + equilibrium_offset * (1 - exp((-time / capacity) * conductance));
    }

    template <typename Scalar>
    Scalar temperature_rate(const Scalar& temperature, const Scalar& conductance) const {
        return (power - conductance * (temperature - ambient)) / capacity;
    }

    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(double, const Eigen::VectorX<Scalar>& x,
                                      const Eigen::VectorX<Scalar>&,
                                      const Eigen::VectorX<Scalar>& p) const {
        Eigen::VectorX<Scalar> result(1);
        result(0) = temperature_rate(x(0), p(0));
        return result;
    }
};

struct ThermalResiduals {
    ThermalModel system;

    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(const Eigen::VectorX<Scalar>& p) const {
        Eigen::VectorX<Scalar> result(8);
        for (Eigen::Index k = 0; k < result.size(); ++k) {
            const double time = 5 * (k + 1);
            const double sensor_noise = 0.001 * std::sin(1.7 * k);
            const double observed = system.temperature(time, true_conductance) + sensor_noise;
            result(k) = system.temperature(time, p(0)) - observed;
        }
        return result;
    }
};

} // namespace

int main() {
    const ThermalModel system;
    const auto model = make_automatic_model_map(system);

    const auto simulated = integrate_dormand_prince(
        [&](double t, const Vector& x) { return model.value(t, x, {}, scalar(true_conductance)); },
        scalar(ambient), 0, 40);
    if (!simulated.complete() ||
        std::abs(simulated.state(0) - system.temperature(40, true_conductance)) > 1e-6) {
        return 1;
    }

    const auto residuals = make_automatic_vector_map(ThermalResiduals{system});
    const LeastSquaresProblem problem{
        residuals.value, [&](const Vector& p) { return evaluate_jacobian(residuals, p).jacobian; }};
    RobustLeastSquaresOptions options;
    options.parameter_scale = scalar(2);
    options.solver.gradient_tolerance = 1e-9;
    const auto fitted = robust_nonlinear_least_squares(problem, scalar(3.0), options);
    const Vector training_residuals = residuals.value(fitted.solution);
    auto moments = RunningStatistics(1);
    for (Eigen::Index i = 0; i < training_residuals.size(); ++i) {
        moments.update(scalar(training_residuals(i)));
    }
    const double held_out_error = std::abs(system.temperature(60, fitted.solution(0)) -
                                           system.temperature(60, true_conductance));
    std::cout << "Thermal conductance (W/K): " << fitted.solution(0)
              << "\nLocal standard error (W/K): " << fitted.standard_errors(0)
              << "\nResidual standard deviation (K): "
              << std::sqrt(moments.sample_covariance()(0, 0))
              << "\nHeld-out temperature error (K): " << held_out_error << '\n';
    return fitted.status == NumericalStatus::success && fitted.rank == 1 &&
                   std::isfinite(fitted.standard_errors(0)) && held_out_error < 0.008
               ? 0
               : 1;
}

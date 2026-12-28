#include <control_library/output_sensitivity.hpp>

#include <cmath>
#include <stdexcept>

using namespace control_library;

namespace {

Vector scalar(double value) {
    return Vector::Constant(1, value);
}
Matrix block(double value) {
    return Matrix::Constant(1, 1, value);
}

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Decay {
    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(double, const Eigen::VectorX<Scalar>& x,
                                      const Eigen::VectorX<Scalar>& u,
                                      const Eigen::VectorX<Scalar>& p) const {
        Eigen::VectorX<Scalar> result(1);
        result(0) = u(0) - p(0) * x(0);
        return result;
    }
};

DifferentiableModelMap sensor() {
    DifferentiableModelMap output;
    output.value = [](double, const Vector& x, const Vector& u, const Vector& p) {
        return scalar(x(0) + 0.25 * p(0) * u(0));
    };
    output.jacobian = [](double, const Vector&, const Vector& u, const Vector& p) {
        return ModelJacobian{block(1.), block(0.25 * p(0)), block(0.25 * u(0))};
    };
    return output;
}

void continuous_reference() {
    const TimedContinuousSystem model{1, 1, 1, 1, make_automatic_model_map(Decay{}), sensor()};
    const double p = 0.8;
    SampledExperiment experiment{{2., 2.35, 3.}, scalar(0.7 * p), Matrix(1, 3), block(0.7)};
    experiment.inputs << 0.1, 1.3, -0.4;
    ExperimentOptions options;
    options.integration.absolute_tolerance = 1e-13;
    options.integration.relative_tolerance = 1e-12;
    const auto value = evaluate_sampled_outputs(model, experiment, scalar(p), options);
    check(value.complete() && value.completed_samples == 3 && value.accepted_steps > 0,
          "All prescribed outputs completed");
    double x = 0.7 * p;
    double s = 0.7;
    for (Eigen::Index k = 0; k < 3; ++k) {
        const double u = experiment.inputs(0, k);
        if (k > 0) {
            const double step = experiment.times[k] - experiment.times[k - 1];
            const double e = std::exp(-p * step);
            s = e * s - step * e * (x - u / p) - u * (1. - e) / (p * p);
            x = e * x + u * (1. - e) / p;
        }
        check(std::abs(value.outputs(0, k) - (x + 0.25 * p * u)) <= 2e-11,
              "Analytical piecewise-held output");
        check(std::abs(value.output_parameter_jacobian(k, 0) - (s + 0.25 * u)) <= 3e-11,
              "Analytical forward sensitivities include initialization and feedthrough");
    }

    options.compute_sensitivities = false;
    auto output_at = [&](double parameter) -> Matrix {
        auto candidate = experiment;
        candidate.initial_state = scalar(0.7 * parameter);
        return evaluate_sampled_outputs(model, candidate, scalar(parameter), options).outputs;
    };
    const Matrix finite = (output_at(p + 1e-4) - output_at(p - 1e-4)) / (2e-4);
    check(finite.transpose().isApprox(value.output_parameter_jacobian, 2e-8),
          "Whole-experiment finite differences agree with the forward derivatives");

    options.integration.maximum_steps = 1;
    options.integration.initial_step = 0.001;
    const auto incomplete = evaluate_sampled_outputs(model, experiment, scalar(p), options);
    check(!incomplete.complete() && incomplete.completed_samples == 1 &&
              incomplete.outputs.cols() == 1,
          "Propagation failure returns only the evaluated sample prefix");
}

void discrete_reference() {
    DifferentiableModelMap transition;
    transition.value = [](double time, const Vector& x, const Vector& u, const Vector& p) {
        return scalar(p(0) * x(0) + u(0) + time);
    };
    transition.jacobian = [](double, const Vector& x, const Vector&, const Vector& p) {
        return ModelJacobian{block(p(0)), block(1.), block(x(0))};
    };
    const TimedDiscreteSystem model{1, 1, 1, 1, 0.5, transition, sensor()};
    SampledExperiment schedule{{1., 1.5, 2.}, scalar(2.), Matrix(1, 3), {}};
    schedule.inputs << 0., 4., -1.;
    const auto value = evaluate_sampled_outputs(model, schedule, scalar(0.5));
    check(value.complete() &&
              (value.states - (Matrix(1, 3) << 2., 6., 3.5).finished()).norm() < 1e-13,
          "Discrete time and held input indexing");
    check(value.output_parameter_jacobian.isApprox((Vector(3) << 0., 3., 6.75).finished(), 1e-13),
          "Discrete chain-rule result and sensor parameter derivative");
    schedule.times.back() += 0.01;
    bool rejected = false;
    try {
        evaluate_sampled_outputs(model, schedule, scalar(0.5));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Misaligned discrete experiment grid");
}

void multistate_discrete_sensitivity() {
    constexpr Eigen::Index states = 3;
    constexpr Eigen::Index parameters = 2;
    constexpr Eigen::Index outputs = 2;
    constexpr Eigen::Index samples = 5;
    const Matrix transition_matrix =
        (Matrix(states, states) << 0.82, 0.03, 0.0, -0.02, 0.76, 0.04, 0.01, 0.0, 0.71)
            .finished();
    const Matrix parameter_map =
        (Matrix(states, parameters) << 0.1, -0.03, 0.02, 0.07, -0.04, 0.05).finished();
    const Matrix output_map =
        (Matrix(outputs, states) << 1.0, 0.2, -0.1, -0.3, 0.8, 0.4).finished();
    const Matrix direct_parameter =
        (Matrix(outputs, parameters) << 0.05, 0.02, -0.01, 0.03).finished();
    DifferentiableModelMap transition;
    transition.value = [transition_matrix, parameter_map](double, const Vector& state,
                                                          const Vector&, const Vector& p) {
        return (transition_matrix * state + parameter_map * p).eval();
    };
    transition.jacobian = [transition_matrix, parameter_map, states](double, const Vector&,
                                                                    const Vector&,
                                                                    const Vector&) {
        return ModelJacobian{transition_matrix, Matrix(states, 0), parameter_map};
    };
    DifferentiableModelMap output;
    output.value = [output_map, direct_parameter](double, const Vector& state, const Vector&,
                                                  const Vector& p) {
        return (output_map * state + direct_parameter * p).eval();
    };
    output.jacobian = [output_map, direct_parameter, outputs](double, const Vector&,
                                                              const Vector&, const Vector&) {
        return ModelJacobian{output_map, Matrix(outputs, 0), direct_parameter};
    };
    const TimedDiscreteSystem model{states, 0, parameters, outputs, 0.2, transition, output};
    SampledExperiment experiment;
    experiment.times = {0.1, 0.3, 0.5, 0.7, 0.9};
    experiment.inputs = Matrix::Zero(0, samples);
    experiment.initial_state = (Vector(states) << 0.2, -0.1, 0.5).finished();
    experiment.initial_parameter_jacobian =
        (Matrix(states, parameters) << 0.03, -0.02, 0.01, 0.04, -0.05, 0.02).finished();
    const Vector nominal_parameters = (Vector(parameters) << 0.4, -0.2).finished();

    Matrix expected_states(states, samples);
    Matrix expected_outputs(outputs, samples);
    Matrix expected_jacobian(samples * outputs, parameters);
    Vector state = experiment.initial_state;
    Matrix sensitivity = experiment.initial_parameter_jacobian;
    for (Eigen::Index sample = 0; sample < samples; ++sample) {
        expected_states.col(sample) = state;
        expected_outputs.col(sample) = output_map * state + direct_parameter * nominal_parameters;
        expected_jacobian.middleRows(sample * outputs, outputs) =
            output_map * sensitivity + direct_parameter;
        if (sample + 1 < samples) {
            state = (transition_matrix * state + parameter_map * nominal_parameters).eval();
            sensitivity = (transition_matrix * sensitivity + parameter_map).eval();
        }
    }

    const auto result =
        evaluate_sampled_outputs(model, experiment, nominal_parameters);
    check(result.complete() && result.completed_samples == samples,
          "Multistate discrete sensitivity schedule completes");
    check((result.states - expected_states).stableNorm() < 1e-12 &&
              (result.outputs - expected_outputs).stableNorm() < 1e-12 &&
              (result.output_parameter_jacobian - expected_jacobian).stableNorm() < 1e-12,
          "Multistate discrete sensitivities match the independent chain-rule recurrence");
}

void continuous_augmented_prefix() {
    TimedContinuousSystem model;
    model.state_dimension = 2;
    model.input_dimension = 1;
    model.parameter_dimension = 2;
    model.output_dimension = 2;
    std::vector<double> boundary_inputs;
    std::vector<double> observed_times;
    model.dynamics.value = [&](double t, const Vector& x, const Vector& u, const Vector& p) {
        if (t == 0.125) {
            boundary_inputs.push_back(u(0));
        }
        return (Vector(2) << p(0) * u(0) + p(1) * (1.0 + t),
                             x(0) + p(0) * (1.0 + t) - p(1) * u(0)).finished();
    };
    model.dynamics.jacobian = [](double t, const Vector&, const Vector& u, const Vector& p) {
        return ModelJacobian{(Matrix(2, 2) << 0.0, 0.0, 1.0, 0.0).finished(),
                             (Matrix(2, 1) << p(0), -p(1)).finished(),
                             (Matrix(2, 2) << u(0), 1.0 + t, 1.0 + t, -u(0)).finished()};
    };
    model.output.value = [&](double t, const Vector& x, const Vector&, const Vector&) {
        observed_times.push_back(t);
        return x;
    };
    model.output.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{Matrix::Identity(2, 2), Matrix::Zero(2, 1), Matrix::Zero(2, 2)};
    };
    const SampledExperiment experiment{{0.0, 0.125, 0.375},
        (Vector(2) << 0.5, -0.3).finished(), (Matrix(1, 3) << 9.0, 0.4, -0.7).finished(),
        (Matrix(2, 2) << 0.1, 0.2, -0.3, 0.4).finished()};
    const Vector parameters = (Vector(2) << 0.2, -0.6).finished();
    ExperimentOptions options;
    options.integration.initial_step = 0.125;
    options.integration.maximum_step = 0.125;
    const auto complete = evaluate_sampled_outputs(model, experiment, parameters, options);
    check(complete.complete() && complete.accepted_steps == 3 && complete.rejected_steps == 0,
          "Continuous augmented propagation reaches every sample on the given step grid");
    Vector state = experiment.initial_state;
    Matrix sensitivity = experiment.initial_parameter_jacobian;
    for (Eigen::Index k = 0; k < 3; ++k) {
        if (k > 0) {
            const double start = experiment.times[k - 1];
            const double dt = experiment.times[k] - start;
            const double input = experiment.inputs(0, k);
            const double time_integral = (1.0 + start) * dt + dt * dt / 2.0;
            const double double_integral = (1.0 + start) * dt * dt / 2.0 + dt * dt * dt / 6.0;
            const Matrix propagation = (Matrix(2, 2) << 1.0, 0.0, dt, 1.0).finished();
            const Matrix direct = (Matrix(2, 2) << input * dt, time_integral,
                input * dt * dt / 2.0 + time_integral, double_integral - input * dt).finished();
            state = (propagation * state + direct * parameters).eval();
            sensitivity = (propagation * sensitivity + direct).eval();
        }
        check((complete.states.col(k) - state).norm() < 1e-13 &&
                  (complete.output_parameter_jacobian.middleRows(2 * k, 2) - sensitivity).norm() < 1e-13,
              "Continuous states and column-major sensitivities follow the exact recurrence");
    }

    boundary_inputs.clear();
    observed_times.clear();
    options.integration.maximum_steps = 1;
    const auto partial = evaluate_sampled_outputs(model, experiment, parameters, options);
    check(partial.status == NumericalStatus::max_iterations && partial.completed_samples == 2 &&
              partial.accepted_steps == 2 && partial.rejected_steps == 0,
          "A partly integrated failed interval counts steps without publishing a sample");
    check(partial.states.isApprox(complete.states.leftCols(2), 1e-14) &&
              partial.outputs.isApprox(complete.outputs.leftCols(2), 1e-14) &&
              partial.output_parameter_jacobian.isApprox(
                  complete.output_parameter_jacobian.topRows(4), 1e-14),
          "Continuous failure preserves the state, output, and sensitivity prefix");
    check(observed_times == std::vector<double>{0.0, 0.125} &&
              !boundary_inputs.empty() && boundary_inputs.front() == 0.4 &&
              boundary_inputs.back() == -0.7,
          "A held-input change restarts the derivative at the boundary before the failed interval");
}

void continuous_zero_parameter_shape() {
    TimedContinuousSystem model;
    model.state_dimension = model.output_dimension = 1;
    model.dynamics.value = [](double, const Vector&, const Vector&, const Vector&) {
        return scalar(1.0);
    };
    model.output.value = [](double, const Vector& x, const Vector&, const Vector&) { return x; };
    const auto unexpected_jacobian = [](double, const Vector&, const Vector&, const Vector&) -> ModelJacobian {
        throw std::runtime_error("A parameter-free experiment does not need a model Jacobian");
    };
    model.dynamics.jacobian = unexpected_jacobian;
    model.output.jacobian = unexpected_jacobian;
    const SampledExperiment experiment{{0.0, 0.25}, scalar(1.0), Matrix(0, 2), {}};
    ExperimentOptions options;
    const auto empty_columns = evaluate_sampled_outputs(model, experiment, Vector(), options);
    options.compute_sensitivities = false;
    const auto disabled = evaluate_sampled_outputs(model, experiment, Vector(), options);
    check(empty_columns.complete() && disabled.complete() &&
              empty_columns.outputs.isApprox(disabled.outputs) &&
              std::abs(disabled.outputs(0, 1) - 1.25) < 1e-14 &&
              empty_columns.output_parameter_jacobian.rows() == 2 &&
              empty_columns.output_parameter_jacobian.cols() == 0 &&
              disabled.output_parameter_jacobian.rows() == 0 &&
              disabled.output_parameter_jacobian.cols() == 0,
          "Zero parameters retain the empty sensitivity shape for each option");
}

} // namespace

int main() {
    continuous_reference();
    discrete_reference();
    multistate_discrete_sensitivity();
    continuous_augmented_prefix();
    continuous_zero_parameter_shape();
}

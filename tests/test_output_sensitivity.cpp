#include <control_library/output_sensitivity.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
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

void discrete_full_range_grid_validation() {
    const double limit = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    for (int mode = 0; mode < 12; ++mode) {
        for (int derivatives = 0; derivatives < 3; ++derivatives) {
            double period = 1.0;
            std::vector<double> times;
            const bool valid = mode == 0 || mode == 1 || mode == 2 || mode == 3 ||
                               mode == 7 || mode == 9 || mode == 10;
            if (mode == 0 || mode == 5) {
                period = limit;
                times = {-limit, 0.0, mode == 0 ? limit : 0.5 * limit};
                check(std::fma(2.0, period, -limit) == limit,
                      "Fused grid has finite endpoint despite overflowing elapsed time");
            } else if (mode == 1 || mode == 2 || mode == 4) {
                const double initial = -1e16;
                period = 3333333333333333.5;
                check(std::fma(3.0, period, initial) == 0.5,
                      "Independent correctly rounded cancellation endpoint");
                // Independent binary64 nodes: separate elapsed rounding
                // produces 0 at k=3; the fused clock produces 0.5.
                times = {-0x1.1c37937e08000p+53, -0x1.7af4c4a80aaaap+52,
                         -0x1.7af4c4a80aaaap+51, mode == 2 ? 0.0 : 0.5};
                if (mode == 4)
                    times.back() = 0.25; // matches neither conventional nor fused grid
            } else if (mode == 3 || mode == 6 || mode == 10 || mode == 11) {
                period = 0.1;
                // Independent legacy (two-round) clock, particularly the
                // near-zero k=3 node, without compiler-dependent arithmetic.
                times = {-0x1.3333333333333p-2, -0x1.9999999999999p-3,
                         -0x1.9999999999998p-4, 0x1p-54,
                         0x1.999999999999cp-4, 0x1.999999999999ap-3,
                         0x1.3333333333335p-2};
                if (mode == 6)
                    times[2] = times[1];
                if (mode == 10) { // correctly rounded fused grid
                    times[3] = 0x1p-55;
                    times[5] = 0x1.999999999999bp-3;
                    times[6] = 0x1.3333333333334p-2;
                }
                if (mode == 11)
                    times[3] = 0x1.8p-55; // neither clock matches near zero
            } else if (mode == 7) {
                period = 0.75 * limit;
                times = {-period, 0.0, period};
            } else if (mode == 8) {
                period = 0.5 * limit;
                times = {0.0, period, std::nextafter(limit, 0.0), limit};
                check(std::isinf(std::fma(3.0, period, 0.0)),
                      "Genuine out-of-range final grid point");
            } else {
                period = tiny;
                times = {0.0, tiny, 2.0 * tiny};
            }
            TimedDiscreteSystem model{1, 1, 1, 1, period, {}, {}};
            SampledExperiment experiment{times, scalar(1.0), Matrix(1, times.size()), block(0.25)};
            for (std::size_t k = 0; k < times.size(); ++k)
                experiment.inputs(0, k) = 0.25 * k - 0.125;
            const Vector parameters = scalar(2.0);
            ExperimentOptions options;
            options.compute_sensitivities = derivatives != 2;
            std::vector<double> transition_times, output_times, transition_inputs, output_inputs;
            std::vector<double> transition_jacobian_times, output_jacobian_times;
            model.transition.value = [&](double t, const Vector& x, const Vector& u, const Vector& p) {
                transition_times.push_back(t);
                transition_inputs.push_back(u(0));
                return scalar(0.5 * x(0) + u(0) + p(0));
            };
            model.output.value = [&](double t, const Vector& x, const Vector& u, const Vector& p) {
                output_times.push_back(t);
                output_inputs.push_back(u(0));
                return scalar(x(0) + u(0) + 2.0 * p(0));
            };
            if (derivatives != 1) {
                model.transition.jacobian = [&](double t, const Vector&, const Vector&, const Vector&) {
                    transition_jacobian_times.push_back(t);
                    return ModelJacobian{block(0.5), block(1.0), block(1.0)};
                };
                model.output.jacobian = [&](double t, const Vector&, const Vector&, const Vector&) {
                    output_jacobian_times.push_back(t);
                    return ModelJacobian{block(1.0), block(1.0), block(2.0)};
                };
            }
            SampledOutputResult result;
            bool failed = false;
            try {
                result = evaluate_sampled_outputs(model, experiment, parameters, options);
            } catch (const std::invalid_argument&) {
                failed = true;
            }
            if (!valid) {
                check(failed && transition_times.empty() && output_times.empty() &&
                          transition_jacobian_times.empty() && output_jacobian_times.empty(),
                      "Invalid discrete grids still reject before callbacks");
                continue;
            }

            check(!failed && result.complete() && result.completed_samples == static_cast<Eigen::Index>(times.size()) &&
                      result.states.cols() == result.completed_samples && result.outputs.cols() == result.completed_samples,
                  "Valid conventional or fused finite discrete grid completes");
            const int calls = derivatives == 1 ? 5 : 1;
            check(transition_times.size() == (times.size() - 1) * calls &&
                      output_times.size() == times.size() * calls &&
                      transition_jacobian_times.size() == (derivatives == 0 ? times.size() - 1 : 0) &&
                      output_jacobian_times.size() == (derivatives == 0 ? times.size() : 0),
                  "Grid acceptance preserves exact value and requested derivative work");
            double x = 1.0, s = 0.25;
            for (std::size_t k = 0; k < times.size(); ++k) {
                const double u = experiment.inputs(0, k);
                if (k > 0) {
                    x = 0.5 * x + u + 2.0;
                    s = 0.5 * s + 1.0;
                    for (int j = 0; j < calls; ++j)
                        check(transition_times[(k - 1) * calls + j] == times[k - 1] &&
                                  transition_inputs[(k - 1) * calls + j] == u,
                              "Transition uses exact preceding sample time and prescribed held input");
                    if (derivatives == 0)
                        check(transition_jacobian_times[k - 1] == times[k - 1], "Exact transition Jacobian time");
                }
                check(result.states(0, k) == x && result.outputs(0, k) == x + u + 4.0,
                      "Analytical discrete state and output reference");
                if (derivatives != 2)
                    check(result.output_parameter_jacobian.rows() == static_cast<Eigen::Index>(times.size()) &&
                              std::abs(result.output_parameter_jacobian(k, 0) - (s + 2.0)) < 1e-8,
                          "Independent state/measurement sensitivity recurrence");
                for (int j = 0; j < calls; ++j)
                    check(output_times[k * calls + j] == times[k] && output_inputs[k * calls + j] == u,
                          "Output uses the exact supplied sample time");
                if (derivatives == 0)
                    check(output_jacobian_times[k] == times[k], "Exact measurement Jacobian time");
            }
            if (derivatives == 2)
                check(result.output_parameter_jacobian.size() == 0, "Disabled sensitivities remain empty");
        }
    }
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

void held_inputs_are_not_differentiation_coordinates() {
    // At u[0] == 0 the derivative of sqrt(u[0]) is singular, but every
    // requested state and parameter derivative exists and is finite.
    int dynamics_calls = 0, output_calls = 0;
    double max_parameter_probe = 0.0;
    const auto observe_parameter = [&](double p) {
        max_parameter_probe = std::max(max_parameter_probe, std::abs(p - 0.5));
    };
    DifferentiableModelMap dynamics, output;
    dynamics.value = [&](double, const Vector& x, const Vector& u, const Vector& p) {
        ++dynamics_calls;
        observe_parameter(p(0));
        return scalar(p(0) * x(0) + std::sqrt(u(0)) + u(1) + u(2));
    };
    output.value = [&](double, const Vector& x, const Vector& u, const Vector& p) {
        ++output_calls;
        observe_parameter(p(0));
        return scalar(x(0) + 2. * p(0) + std::sqrt(u(0)) + u(1) + u(2));
    };
    const SampledExperiment schedule{{0., 0.25, 0.5}, scalar(2.), Matrix::Zero(3, 3), {}};
    ExperimentOptions options;
    options.differentiation.relative_step = 1e-4;
    options.differentiation.scales = (Vector(5) << 1., 10., 20., 30., 0.5).finished();
    const TimedDiscreteSystem discrete{1, 3, 1, 1, 0.25, dynamics, output};
    const auto d = evaluate_sampled_outputs(discrete, schedule, scalar(0.5), options);
    check(d.complete() && d.completed_samples == 3 &&
              d.output_parameter_jacobian.isApprox((Vector(3) << 2., 4., 4.).finished(), 1e-10),
          "Parameter sensitivities at a fixed input boundary use the exact discrete recurrence");
    check(dynamics_calls == 3 + 5 && output_calls == 3 + 2 * 5 &&
              std::abs(max_parameter_probe - 5e-5) < 1e-15,
          "Only p is probed at the fixed initial output/transition; later x and p keep the packed scales");

    options.integration.absolute_tolerance = 1e-12;
    options.integration.relative_tolerance = 1e-12;
    const TimedContinuousSystem continuous{1, 3, 1, 1, dynamics, output};
    const auto c = evaluate_sampled_outputs(continuous, schedule, scalar(0.5), options);
    check(c.complete() && c.completed_samples == 3, "Continuous boundary-input schedule completes");
    for (Eigen::Index k = 0; k < 3; ++k) {
        const double t = schedule.times[k];
        const double expected = 2. * t * std::exp(0.5 * t) + 2.;
        check(std::abs(c.output_parameter_jacobian(k, 0) - expected) < 1e-9,
              "Continuous parameter sensitivities agree with the exact exponential solution");
    }
}

void fixed_initial_numeric_output_parameter_derivative() {
    // The initial state is given by the experiment, not by the parameter.
    // A one-sided state-domain boundary is irrelevant to its initial
    // measurement h(x0,p). Do not perturb x0 or the prescribed input; all
    // later state/parameter derivatives keep their usual scope.
    for (bool continuous : {false, true}) {
        DifferentiableModelMap dynamics, output;
        int flow_calls = 0;
        dynamics.value = [&](double, const Vector&, const Vector&, const Vector& p) {
            ++flow_calls;
            return scalar(4.0*p(0));
        };
        dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
            return ModelJacobian{block(0.), Matrix::Zero(1,2), block(4.)};
        };
        struct Call { double time; Vector state, input, parameters; };
        std::vector<Call> calls;
        output.value = [&](double time, const Vector& x, const Vector& u, const Vector& p) {
            calls.push_back({time,x,u,p});
            return scalar(std::sqrt(x(0)) + p(0) + u(1));
        };
        const auto run = [&](const SampledExperiment& experiment, const ExperimentOptions& options) {
            return continuous ? evaluate_sampled_outputs(TimedContinuousSystem{1,2,1,1,dynamics,output},
                                                         experiment, scalar(1.), options)
                              : evaluate_sampled_outputs(TimedDiscreteSystem{1,2,1,1,1.,dynamics,output},
                                                         experiment, scalar(1.), options);
        };
        ExperimentOptions options;
        options.differentiation.relative_step = 0x1p-18;
        options.differentiation.scales = (Vector(4) << 1., 10., 20., .5).finished();
        options.integration.initial_step = options.integration.maximum_step = 1.;
        options.integration.minimum_step = 0.;
        options.integration.maximum_steps = 1;
        options.integration.absolute_tolerance = options.integration.relative_tolerance = 1e-12;
        for (int count : {1,3}) {
            SampledExperiment experiment;
            experiment.initial_state = scalar(0.);
            for (int k = 0; k < count; ++k) experiment.times.push_back(k*1.);
            experiment.inputs = Matrix::Zero(2,count);
            experiment.inputs.row(1).setConstant(2.);
            calls.clear(); flow_calls = 0;
            const auto result = run(experiment, options);
            check(result.complete() && result.completed_samples == count &&
                      result.states(0,0) == 0. && result.outputs(0,0) == 3. &&
                      result.output_parameter_jacobian(0,0) == 1.,
                  "Fixed initial state gives a finite exact parameter derivative at its domain boundary");
            check(calls.size() == static_cast<std::size_t>(3 + 5*(count-1)) &&
                      flow_calls == (continuous ? 7 : 1)*(count-1),
                  "Only the initial numerical state probes are omitted");
            const double step = options.differentiation.relative_step*options.differentiation.scales(3);
            check(calls[0].parameters == scalar(1.) && calls[1].parameters == scalar(1.-step) &&
                      calls[2].parameters == scalar(1.+step),
                  "Initial parameter probes retain packed physical scales and reuse the nominal value");
            for (int j = 0; j < 3; ++j)
                check(calls[j].time == 0. && calls[j].state == experiment.initial_state &&
                          calls[j].input == experiment.inputs.col(0),
                      "Initial callback never changes the prescribed state or input");
            for (int k = 1; k < count; ++k) {
                const double expected_state = continuous ? 4.*k : 4.;
                const double expected_derivative = continuous ? 1.+std::sqrt(double(k)) : 2.;
                check(std::abs(result.states(0,k) - expected_state) < 1e-13 &&
                          std::abs(result.outputs(0,k) - (std::sqrt(expected_state)+3.)) < 1e-13 &&
                          std::abs(result.output_parameter_jacobian(k,0) - expected_derivative) < 1e-8,
                      "Later state/parameter derivatives retain the analytical chain rule");
                const int start = 3 + 5*(k-1);
                check(calls[start].time == k && calls[start+1].time == k && calls[start+2].time == k &&
                          calls[start+1].state(0) < result.states(0,k) &&
                          calls[start+2].state(0) > result.states(0,k),
                      "Later numerical state probes remain necessary and occur in their prior order");
            }
        }
        SampledExperiment single{{0.}, scalar(0.), Matrix::Zero(2,1), block(0.)};
        // Explicit initialization information, even a zero derivative, does
        // not assert parameter-independent state in a neighborhood.
        calls.clear(); bool rejected = false;
        try {(void)run(single, options);} catch (const NonfiniteEvaluation&) { rejected = true; }
        check(rejected && calls.size() == 3 && calls[1].state(0) < 0.,
              "Explicit zero initial Jacobian retains state derivative validation");
        single.initial_parameter_jacobian.resize(0,0);
        for (bool joint : {false,true}) {
            const auto invalid = [](double,const Vector&,const Vector&,const Vector&) {
                return ModelJacobian{block(std::numeric_limits<double>::infinity()), Matrix::Zero(1,2), block(1.)};
            };
            if (joint) output.joint = [&](double t,const Vector& x,const Vector& u,const Vector& p) {
                return ModelEvaluation{output.value(t,x,u,p),invalid(t,x,u,p)};
            };
            else output.jacobian = invalid;
            calls.clear(); rejected = false;
            try {(void)run(single, options);} catch (const NonfiniteEvaluation&) { rejected = true; }
            check(rejected && calls.size() == 1,
                  "Supplied analytic or joint requested state derivative remains strict");
            output.joint = {}; output.jacobian = {};
        }
        // Public full numerical derivative remains strict, including x.
        rejected = false;
        try {(void)evaluate_model_jacobian(output,{0.,scalar(0.),Vector::Zero(2),scalar(1.)},options.differentiation);}
        catch (const NonfiniteEvaluation&) { rejected = true; }
        check(rejected,"Public full model derivatives still probe the state boundary");
    }

    // A high-dimensional one-sample experiment requires 1 + 2*q
    // measurements, not 1 + 2*(n+q), even with distinct packed scales.
    for (Eigen::Index n : {16,128}) {
        constexpr Eigen::Index q = 3, m = 2;
        const Vector parameters = (Vector(q)<<.5,-.25,2.).finished();
        SampledExperiment experiment{{0.}, Vector::Zero(n), Matrix::Zero(m,1), {}};
        experiment.inputs(1,0) = 2.;
        DifferentiableModelMap dynamics, output;
        dynamics.value = [](double,const Vector& x,const Vector&,const Vector&) {return Vector::Zero(x.size());};
        std::vector<Vector> probes;
        output.value = [&](double, const Vector& x, const Vector& u, const Vector& p) {
            check(x == experiment.initial_state && u == experiment.inputs.col(0),
                  "High-dimensional fixed initial value-only measurement never perturbs state/input");
            probes.push_back(p);
            return scalar(x.sum()+p(0)-2.*p(1)+4.*p(2)+u(1));
        };
        ExperimentOptions options;
        options.differentiation.relative_step = 0x1p-18;
        options.differentiation.scales = Vector::Ones(n+m+q);
        options.differentiation.scales.tail(q) << .5,1.,2.;
        const auto result = evaluate_sampled_outputs(TimedDiscreteSystem{n,m,q,1,1.,dynamics,output},
                                                     experiment,parameters,options);
        check(result.complete() && result.completed_samples==1 && probes.size()==1+2*q &&
                  result.output_parameter_jacobian == (Matrix(1,3)<<1.,-2.,4.).finished(),
              "Fixed high-dimensional initial output has exact parameter derivatives and reduced calls");
        for (Eigen::Index j=0;j<q;++j) {
            Vector left=parameters,right=parameters;
            const double step=options.differentiation.relative_step*options.differentiation.scales(n+m+j);
            left(j)-=step;right(j)+=step;
            check(probes[1+2*j]==left && probes[2+2*j]==right,
                  "The parameter block retains original coordinate order and physical scales");
        }
    }
}

void fixed_initial_numeric_discrete_transition() {
    // With x0 prescribed independently of p, the first discrete state is
    // g(x0,u1,p), whose parameter derivative need not probe the state domain.
    // Later transitions do require the state partial for their chain rule.
    DifferentiableModelMap transition, output;
    struct Call { double time; Vector state, input, parameters; };
    std::vector<Call> calls;
    transition.value = [&](double t, const Vector& x, const Vector& u, const Vector& p) {
        calls.push_back({t,x,u,p});
        return scalar(std::sqrt(x(0))+p(0));
    };
    output.value = [](double, const Vector& x, const Vector&, const Vector&) {return x;};
    output.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{block(1.),Matrix::Zero(1,2),block(0.)};
    };
    SampledExperiment experiment{{0.,1.,2.},scalar(0.),Matrix::Zero(2,3),{}};
    experiment.inputs.row(1) << 0.,2.,4.;
    ExperimentOptions options;
    options.differentiation.relative_step = 0x1p-18;
    options.differentiation.scales = (Vector(4)<<1.,10.,20.,.5).finished();
    options.integration.initial_step = options.integration.maximum_step = 1.;
    options.integration.minimum_step = 0.;
    options.integration.maximum_steps = 1;
    const auto run = [&]() {
        return evaluate_sampled_outputs(TimedDiscreteSystem{1,2,1,1,1.,transition,output},
                                       experiment,scalar(1.),options);
    };
    const auto result = run();
    check(result.complete() && result.completed_samples == 3 &&
              result.states == (Matrix(1,3)<<0.,1.,2.).finished() && result.outputs == result.states &&
              (result.output_parameter_jacobian-(Vector(3)<<0.,1.,1.5).finished()).norm()<1e-9,
          "First discrete transition at a prescribed state boundary has exact parameter derivative");
    const double step = options.differentiation.relative_step*options.differentiation.scales(3);
    check(calls.size()==8 && calls[0].parameters==scalar(1.) &&
              calls[1].parameters==scalar(1.-step) && calls[2].parameters==scalar(1.+step),
          "First transition omits only state probes and reuses nominal and packed scales");
    for (int j=0;j<3;++j)
        check(calls[j].time==0. && calls[j].state==scalar(0.) && calls[j].input==experiment.inputs.col(1),
              "First transition holds the prescribed state and actual interval input fixed");
    for (int j=3;j<8;++j)
        check(calls[j].time==1. && calls[j].input==experiment.inputs.col(2),
              "Later transition retains original callback time and actual held input");
    check(calls[3].state==scalar(1.) && calls[4].state(0)<1. && calls[5].state(0)>1. &&
              calls[6].state==scalar(1.) && calls[7].state==scalar(1.),
          "Later state and parameter probes remain in original order");

    experiment.initial_parameter_jacobian = block(0.);
    calls.clear(); bool rejected = false;
    try {(void)run();} catch (const NonfiniteEvaluation&) {rejected=true;}
    check(rejected && calls.size()==3 && calls[1].state(0)<0.,
          "Explicit zero initial sensitivity retains strict numerical state derivative");
    experiment.initial_parameter_jacobian.resize(0,0);
    for (bool joint : {false,true}) {
        const auto invalid = [](double, const Vector&, const Vector&, const Vector&) {
            return ModelJacobian{block(std::numeric_limits<double>::infinity()),Matrix::Zero(1,2),block(1.)};
        };
        if (joint) transition.joint=[&](double t,const Vector& x,const Vector& u,const Vector& p) {
            return ModelEvaluation{transition.value(t,x,u,p),invalid(t,x,u,p)};
        };
        else transition.jacobian=invalid;
        calls.clear(); rejected=false;
        try {(void)run();} catch (const NonfiniteEvaluation&) {rejected=true;}
        check(rejected && calls.size()==1,"Supplied first transition requested state derivative stays strict");
        transition.joint={}; transition.jacobian={};
    }
    calls.clear();
    const auto continuous = evaluate_sampled_outputs(TimedContinuousSystem{1,2,1,1,transition,output},
                                                     experiment,scalar(1.),options);
    check(continuous.status==NumericalStatus::numerical_failure && continuous.completed_samples==1 &&
              continuous.accepted_steps==0 && calls.size()==3 && calls[1].state(0)<0.,
          "Continuous variational dynamics retain their state-derivative validation and rollback");
    transition.value = [&](double t,const Vector& x,const Vector& u,const Vector& p) {
        calls.push_back({t,x,u,p});return scalar(std::sqrt(x(0)));
    };
    calls.clear(); rejected=false;
    try {(void)run();} catch (const NonfiniteEvaluation&) {rejected=true;}
    check(rejected && calls.size()==6 && calls[0].time==0. && calls[1].state(0)==0. &&
              calls[2].state(0)==0. && calls[3].time==1. && calls[4].state(0)<0.,
          "Even a zero propagated sensitivity at a later transition never activates this shortcut");

    // Verify the exact parameter-only derivative and the work reduction for
    // a large state vector and two subsequent ordinary input columns.
    for (Eigen::Index n : {16,128}) {
        constexpr Eigen::Index q = 3, m = 2;
        const Vector parameters = (Vector(q)<<.5,-.25,2.).finished();
        SampledExperiment two{{0.,1.},Vector::Zero(n),Matrix::Zero(m,2),{}};
        two.inputs(1,1)=2.;
        std::vector<Vector> probes;
        DifferentiableModelMap map,measurement;
        map.value = [&](double t,const Vector& x,const Vector& u,const Vector& p)->Vector {
            check(t==0. && x==two.initial_state && u==two.inputs.col(1),
                  "Large fixed initial transition never perturbs state or held input");
            probes.push_back(p);
            return (.5*x.array()+p(0)-2.*p(1)+4.*p(2)+u(1)).matrix();
        };
        measurement.value=[](double,const Vector& x,const Vector&,const Vector&){return x;};
        measurement.jacobian=[n](double,const Vector&,const Vector&,const Vector&){
            return ModelJacobian{Matrix::Identity(n,n),Matrix::Zero(n,m),Matrix::Zero(n,q)};
        };
        ExperimentOptions settings;
        settings.differentiation.relative_step=0x1p-18;
        settings.differentiation.scales=Vector::Ones(n+m+q);
        settings.differentiation.scales.tail(q)<<.5,1.,2.;
        const auto answer=evaluate_sampled_outputs(TimedDiscreteSystem{n,m,q,n,1.,map,measurement},
                                                   two,parameters,settings);
        Matrix expected(n,q);expected.col(0).setOnes();expected.col(1).setConstant(-2.);expected.col(2).setConstant(4.);
        check(answer.complete() && answer.completed_samples==2 && probes.size()==1+2*q &&
                  answer.output_parameter_jacobian.topRows(n).isZero(0.) &&
                  answer.output_parameter_jacobian.bottomRows(n)==expected,
              "Large first discrete transition has exact parameter sensitivity and no wasted state probes");
        for (Eigen::Index j=0;j<q;++j) {
            Vector left=parameters,right=parameters;
            const double perturb=settings.differentiation.relative_step*settings.differentiation.scales(n+m+j);
            left(j)-=perturb;right(j)+=perturb;
            check(probes[1+2*j]==left && probes[2+2*j]==right,
                  "First transition retains packed physical parameter probe sizes");
        }
    }
}

void supplied_held_derivatives_do_not_block_sensitivities() {
    const double inf = std::numeric_limits<double>::infinity();
    const Vector parameters = scalar(0.5);
    const SampledExperiment schedule{{0.,0.25,0.5},scalar(2.),Matrix::Zero(1,3),{}};
    for (bool joint : {false,true}) {
        DifferentiableModelMap dynamics, output;
        int dynamics_values=0, dynamics_derivatives=0, output_values=0, output_derivatives=0;
        dynamics.value = [&](double, const Vector& x,const Vector& u,const Vector& p) {
            ++dynamics_values;
            return scalar(p(0)*x(0)+std::sqrt(u(0)));
        };
        auto dj = [&](double,const Vector& x,const Vector&,const Vector& p) {
            ++dynamics_derivatives;
            return ModelJacobian{block(p(0)),block(inf),block(x(0))};
        };
        output.value = [&](double,const Vector& x,const Vector& u,const Vector& p) {
            ++output_values;
            return scalar(x(0)+2*p(0)+std::sqrt(u(0)));
        };
        auto oj = [&](double,const Vector&,const Vector&,const Vector&) {
            ++output_derivatives;
            return ModelJacobian{block(1.),block(inf),block(2.)};
        };
        if (joint) {
            dynamics.joint = [&](double t,const Vector& x,const Vector& u,const Vector& p) {
                return ModelEvaluation{dynamics.value(t,x,u,p),dj(t,x,u,p)};
            };
            output.joint = [&](double t,const Vector& x,const Vector& u,const Vector& p) {
                return ModelEvaluation{output.value(t,x,u,p),oj(t,x,u,p)};
            };
        } else {
            dynamics.jacobian = dj;
            output.jacobian = oj;
        }
        const TimedDiscreteSystem discrete{1,1,1,1,0.25,dynamics,output};
        const auto d=evaluate_sampled_outputs(discrete,schedule,parameters);
        check(d.complete()&&d.completed_samples==3&&
              d.output_parameter_jacobian.isApprox((Vector(3)<<2.,4.,4.).finished(),1e-14),
              "Finite supplied state/parameter partials suffice at a held-input singularity");
        check(dynamics_values==2&&dynamics_derivatives==2&&output_values==3&&output_derivatives==3,
              "Selected supplied callbacks preserve one value/Jacobian evaluation per map");
        ExperimentOptions options;
        options.integration.absolute_tolerance=1e-12;
        options.integration.relative_tolerance=1e-12;
        const TimedContinuousSystem continuous{1,1,1,1,dynamics,output};
        const auto c=evaluate_sampled_outputs(continuous,schedule,parameters,options);
        check(c.complete()&&c.completed_samples==3,"Continuous supplied held-input boundary sensitivity completes");
        for (Eigen::Index k=0;k<3;++k) {
            const double t=schedule.times[static_cast<std::size_t>(k)];
            check(std::abs(c.output_parameter_jacobian(k,0)-(2+2*t*std::exp(0.5*t)))<1e-10,
                  "Continuous supplied chain rule agrees with exact exponential sensitivity");
        }
        bool full_rejected=false;
        try {(void)evaluate_model_jacobian(dynamics,{0.,scalar(2.),scalar(0.),parameters});}
        catch(const NonfiniteEvaluation&){full_rejected=true;}
        check(full_rejected,"Public full model derivatives still reject a singular input block");
    }

    // Nonfiniteness in a requested block must remain an explicit error,
    // not be silently ignored in the same way as the held input block.
    DifferentiableModelMap transition, output;
    transition.value=[](double,const Vector& x,const Vector&,const Vector&){return x;};
    transition.jacobian=[&](double,const Vector&,const Vector&,const Vector&){return ModelJacobian{block(1.),block(inf),block(inf)};};
    output.value=[](double,const Vector& x,const Vector&,const Vector&){return x;};
    output.jacobian=[](double,const Vector&,const Vector&,const Vector&){return ModelJacobian{block(1.),block(0.),block(0.)};};
    bool requested_rejected=false;
    try {(void)evaluate_sampled_outputs(TimedDiscreteSystem{1,1,1,1,0.25,transition,output},schedule,parameters);}
    catch(const NonfiniteEvaluation&){requested_rejected=true;}
    check(requested_rejected,"State/parameter sensitivity rejects nonfinite requested parameter partials");
}

DifferentiableModelMap sensitivity_linear_map(const Matrix& state, const Matrix& parameter) {
    DifferentiableModelMap map;
    map.value = [state, parameter](double, const Vector& x, const Vector&, const Vector& p) -> Vector {
        return state * x + parameter * p;
    };
    map.jacobian = [state, parameter](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{state, Matrix(state.rows(), 0), parameter};
    };
    return map;
}

void sensitivity_product_range() {
    constexpr double big = 0x1p600;
    constexpr double tiny = 0x1p-600;
    constexpr double small = 0x1p-475;
    const double subnormal = std::numeric_limits<double>::denorm_min();
    const Vector parameters = Vector::Zero(1);
    // Each product in the first case overflows, but their exact sum plus
    // feedthrough is one. In the second, each product is half a minimum
    // subnormal and rounds to zero individually, but their sum is representable.
    for (int mode = 0; mode < 3; ++mode) {
        Matrix H(1, 2), G = Matrix::Constant(1, 1, mode == 0 ? 1.0 : 0.0), S(2, 1);
        if (mode == 0) {
            H << big, -big;
            S << big, big;
        } else if (mode == 1) {
            H << tiny, tiny;
            S << small, small;
        } else {
            H << big, big;
            S << big, big;
        }
        const TimedDiscreteSystem model{2, 0, 1, 1, 1.0,
            sensitivity_linear_map(Matrix::Identity(2, 2), Matrix::Zero(2, 1)),
            sensitivity_linear_map(H, G)};
        const SampledExperiment experiment{{0.0}, Vector::Zero(2), Matrix(0, 1), S};
        const auto result = evaluate_sampled_outputs(model, experiment, parameters);
        if (mode == 2) {
            check(result.status == NumericalStatus::numerical_failure && result.completed_samples == 0 &&
                      result.states.cols() == 0 && result.output_parameter_jacobian.rows() == 0,
                  "Genuine out-of-range measurement sensitivity rejects the sample");
        } else {
            check(result.complete() && result.completed_samples == 1 &&
                      result.output_parameter_jacobian(0, 0) == (mode == 0 ? 1.0 : subnormal),
                  "Exact measurement chain rule retains representable cancelled and tiny products");
        }
    }

    // Mixed rows and columns exercise strided output blocks and ensure the
    // exceptional entries do not corrupt an ordinary finite neighboring entry.
    Matrix H = Matrix::Zero(3, 4), G = Matrix::Zero(3, 2), S = Matrix::Zero(4, 2);
    H(0, 0) = big; H(0, 1) = -big;
    H(1, 2) = H(1, 3) = tiny; H(2, 2) = 1.0;
    G(0, 0) = 1.0;
    S(0, 0) = S(1, 0) = big; S(2, 1) = S(3, 1) = small;
    const TimedDiscreteSystem mixed{4, 0, 2, 3, 1.0,
        sensitivity_linear_map(Matrix::Identity(4, 4), Matrix::Zero(4, 2)),
        sensitivity_linear_map(H, G)};
    const auto mixed_result = evaluate_sampled_outputs(mixed,
        {{0.0}, Vector::Zero(4), Matrix(0, 1), S}, Vector::Zero(2));
    Matrix expected = Matrix::Zero(3, 2);
    expected(0, 0) = 1.0; expected(1, 1) = subnormal; expected(2, 1) = small;
    check(mixed_result.complete() && mixed_result.output_parameter_jacobian == expected,
          "Mixed exceptional and ordinary sensitivity entries retain exact column layout");

    for (int mode = 0; mode < 3; ++mode) {
        Matrix A = Matrix::Zero(3, 3), B = Matrix::Zero(3, 1);
        Matrix initial = Matrix::Zero(3, 1), output = Matrix::Zero(1, 3);
        output(0, 2) = 1.0;
        A(2, 0) = mode == 1 ? tiny : big;
        A(2, 1) = mode == 0 ? -big : (mode == 1 ? tiny : big);
        B(2, 0) = mode == 0 ? 1.0 : 0.0;
        initial(0, 0) = initial(1, 0) = mode == 1 ? small : big;
        const TimedDiscreteSystem model{3, 0, 1, 1, 1.0,
            sensitivity_linear_map(A, B), sensitivity_linear_map(output, Matrix::Zero(1, 1))};
        const SampledExperiment experiment{{0.0, 1.0}, Vector::Zero(3), Matrix(0, 2), initial};
        const auto result = evaluate_sampled_outputs(model, experiment, parameters);
        if (mode == 2) {
            check(result.status == NumericalStatus::numerical_failure && result.completed_samples == 1 &&
                      result.states.cols() == 1 && result.output_parameter_jacobian.rows() == 1,
                  "Genuine out-of-range transition sensitivity keeps only the valid prefix");
        } else {
            check(result.complete() && result.completed_samples == 2 &&
                      result.output_parameter_jacobian(0, 0) == 0.0 &&
                      result.output_parameter_jacobian(1, 0) == (mode == 0 ? 1.0 : subnormal),
                  "Discrete sensitivity propagation preserves cancelled and tiny products");
        }
    }

    // Continuous chain rule: the first two sensitivities remain equal and
    // constant, so the huge opposite products cancel at every RHS call.
    // The third state's sensitivity obeys S'_3=1, S_3(0)=0 exactly.
    for (bool fail : {false, true}) {
        Matrix A = Matrix::Zero(3, 3), B = Matrix::Zero(3, 1);
        Matrix initial = Matrix::Zero(3, 1), output = Matrix::Zero(1, 3);
        A(2, 0) = big; A(2, 1) = fail ? big : -big; B(2, 0) = 1.0;
        initial(0, 0) = initial(1, 0) = big; output(0, 2) = 1.0;
        const TimedContinuousSystem model{3, 0, 1, 1,
            sensitivity_linear_map(A, B), sensitivity_linear_map(output, Matrix::Zero(1, 1))};
        const SampledExperiment experiment{{0.0, 1.0}, Vector::Zero(3), Matrix(0, 2), initial};
        const auto result = evaluate_sampled_outputs(model, experiment, parameters);
        if (fail) {
            check(result.status == NumericalStatus::numerical_failure && result.completed_samples == 1 &&
                      result.states.cols() == 1 && result.output_parameter_jacobian.rows() == 1,
                  "Genuine out-of-range continuous variational RHS retains the valid prefix");
        } else {
            check(result.complete() && result.completed_samples == 2 && result.accepted_steps > 0 &&
                      result.output_parameter_jacobian(0, 0) == 0.0 &&
                      std::abs(result.output_parameter_jacobian(1, 0) - 1.0) < 1e-14,
                  "Continuous variational chain rule agrees with exact linear sensitivity trajectory");
        }
    }
}

void discrete_zero_outputs_no_unused_numeric_probes() {
    // State trajectories remain useful even without measurements. In this
    // case the result has no rows of output derivatives, not a state-Jacobian
    // result. A domain-limited parameter fixed at zero must not be perturbed.
    for (const int q : {1, 128, 512}) {
        const int n = q == 512 ? 16 : 1;
        TimedDiscreteSystem model;
        model.state_dimension = n;
        model.input_dimension = 1;
        model.output_dimension = 0;
        model.parameter_dimension = q;
        model.sample_time = 0.25;
        SampledExperiment experiment{{0., .25, .5, .75}, Vector::Zero(n), Matrix::Ones(1,4), {}};
        const Vector parameters = Vector::Zero(q);
        std::vector<double> nominal_times;
        int measurements = 0;
        model.output.value = [&](double, const Vector&, const Vector&, const Vector&) {
            ++measurements;
            return Vector::Zero(0);
        };
        model.transition.value = [&](double t, const Vector& x, const Vector& u, const Vector& p) {
            nominal_times.push_back(t);
            check(p.isZero(0.) && u.isOnes(0.), "No unused numeric transition coordinates may move");
            return Vector(x.array() + u(0));
        };
        for (const bool explicit_initial : {false,true}) {
            experiment.initial_parameter_jacobian = explicit_initial ? Matrix::Constant(n,q,2.) : Matrix{};
            ExperimentOptions options;
            options.differentiation.scales = Vector::Ones(n+1+q);
            const auto result = evaluate_sampled_outputs(model, experiment, parameters, options);
            check(result.complete() && result.completed_samples == 4 && result.outputs.rows() == 0 &&
                      result.outputs.cols() == 4 && result.output_parameter_jacobian.rows() == 0 &&
                      result.output_parameter_jacobian.cols() == q && measurements == 0 &&
                      nominal_times == std::vector<double>({0.,.25,.5}),
                  "A numerical no-output experiment uses only nominal transition values");
            for (int k=0;k<4;++k) check(result.states.col(k).isConstant(double(k)),
                                        "Exact zero-output state trajectory");
            nominal_times.clear();
            options.compute_sensitivities = false;
            const auto disabled = evaluate_sampled_outputs(model, experiment, parameters, options);
            check(disabled.complete() && disabled.states.isApprox(result.states,0.) &&
                      disabled.output_parameter_jacobian.rows() == 0 &&
                      disabled.output_parameter_jacobian.cols() == 0 &&
                      nominal_times == std::vector<double>({0.,.25,.5}),
                  "Disabled and enabled-empty trajectories coincide but Jacobian shapes differ");
            nominal_times.clear();
        }
        // Unused probes not built, but declared options still validated on
        // actual intervals, before any nominal transition callback.
        for (int kind=0;kind<5;++kind) {
            ExperimentOptions bad;
            if (kind==0) bad.differentiation.relative_step=0.;
            if (kind==1) bad.differentiation.relative_step=std::numeric_limits<double>::quiet_NaN();
            if (kind==2) bad.differentiation.scales=Vector::Ones(q);
            if (kind==3) bad.differentiation.scales=Vector::Zero(n+1+q);
            if (kind==4) bad.differentiation.scales=Vector::Constant(n+1+q,std::numeric_limits<double>::infinity());
            bool rejected=false;
            try { (void)evaluate_sampled_outputs(model,experiment,parameters,bad); }
            catch(const std::invalid_argument&) { rejected=true; }
            check(rejected && nominal_times.empty(), "Malformed numerical options remain rejected");
        }
        for (const bool wrong_shape : {false,true}) {
            experiment.initial_parameter_jacobian = wrong_shape ? Matrix::Constant(n+1,q,2.) :
                Matrix::Constant(n,q,std::numeric_limits<double>::quiet_NaN());
            bool rejected=false;
            try { (void)evaluate_sampled_outputs(model,experiment,parameters); }
            catch(const std::invalid_argument&) { rejected=true; }
            check(rejected && nominal_times.empty(), "Unneeded explicit initial Jacobian still checked");
        }
    }

    TimedDiscreteSystem model;
    model.state_dimension = model.input_dimension = model.parameter_dimension = 1;
    model.sample_time = .25;
    const SampledExperiment experiment{{0.,.25,.5},scalar(0.),Matrix::Ones(1,3),{}};
    const Vector parameters=scalar(0.);
    int calls=0, jacobians=0;
    for (int mode=0;mode<6;++mode) {
        calls=jacobians=0;
        model.transition = {};
        model.transition.value=[&](double t,const Vector& x,const Vector&,const Vector& p) -> Vector {
            ++calls;
            if(mode==0 && p(0)<0.)return scalar(std::numeric_limits<double>::quiet_NaN());
            if(mode==1 && t==.25)return scalar(std::numeric_limits<double>::quiet_NaN());
            if(mode==2 && t==.25)return Vector::Ones(2);
            if(mode==3 && t==.25)throw std::runtime_error("generic map failure");
            return scalar(x(0)+1.);
        };
        const auto jacobian=[&](double,const Vector&,const Vector&,const Vector&){
            ++jacobians;
            return ModelJacobian{block(std::numeric_limits<double>::quiet_NaN()),block(0.),block(0.)};
        };
        if(mode==4)model.transition.jacobian=jacobian;
        if(mode==5)model.transition.joint=[&](double t,const Vector&x,const Vector&u,const Vector&p){
            return ModelEvaluation{model.transition.value(t,x,u,p),jacobian(t,x,u,p)};
        };
        int caught=0;
        try {
            const auto r=evaluate_sampled_outputs(model,experiment,parameters);
            check(mode==0 && r.complete() && r.states(0,2)==2. &&
                      r.output_parameter_jacobian.rows()==0 && r.output_parameter_jacobian.cols()==1,
                  "Unused numerical parameter derivative cannot stop a valid value trajectory");
        } catch(const NonfiniteEvaluation&) {caught=1;}
        catch(const std::invalid_argument&) {caught=2;}
        catch(const std::runtime_error&) {caught=3;}
        check(caught==(mode==0?0:mode==2?2:mode==3?3:1) &&
                  calls==(mode>=4?1:2) && jacobians==(mode>=4?1:0),
              "Actual nominal failures and supplied derivative validation keep their error contract");
    }
}

void continuous_zero_outputs_no_unused_variational_system() {
    // At nominal p=0, x'=-x+u. Its exact states are independent of the
    // high-frequency coefficient in the unreported parameter derivative,
    // and the nominal dynamics can be valid even when a p probe is not.
    for (const int q : {1,128,512}) {
        const int n=q==512?16:1;
        TimedContinuousSystem model;
        model.state_dimension=n;
        model.input_dimension=1;
        model.parameter_dimension=q;
        SampledExperiment experiment{{0.,.25,.5,.75},Vector::Zero(n),Matrix::Ones(1,4),{}};
        experiment.inputs(0,2)=2.;
        const Vector parameters=Vector::Zero(q);
        std::vector<double> times;
        std::vector<Vector> states,inputs;
        int measurements=0;
        model.dynamics.value=[&](double t,const Vector&x,const Vector&u,const Vector&p)->Vector {
            if(p(0)<0.)return Vector::Constant(n,std::numeric_limits<double>::quiet_NaN());
            check(p.isZero(0.),"No output sensitivity requires a perturbed parameter");
            times.push_back(t);states.push_back(x);inputs.push_back(u);
            return -x.array()+u(0)+100.*std::sin(20.*t)*p.sum();
        };
        model.output.value=[&](double,const Vector&,const Vector&,const Vector&){++measurements;return Vector{};};
        ExperimentOptions options;
        options.integration.initial_step=.125;
        options.integration.maximum_step=.2;
        options.integration.absolute_tolerance=1e-9;
        options.integration.relative_tolerance=1e-8;
        options.differentiation.scales=Vector::Ones(n+1+q);
        for(const bool explicit_initial:{false,true}) {
            experiment.initial_parameter_jacobian=explicit_initial?Matrix::Constant(n,q,2.):Matrix{};
            options.compute_sensitivities=true;
            const auto result=evaluate_sampled_outputs(model,experiment,parameters,options);
            check(result.complete()&&result.completed_samples==4&&result.outputs.rows()==0&&
                      result.outputs.cols()==4&&result.output_parameter_jacobian.rows()==0&&
                      result.output_parameter_jacobian.cols()==q&&measurements==0,
                  "Continuous value-only experiment without output derivatives retains complete states");
            const auto primary_times=times;const auto primary_states=states,primary_inputs=inputs;
            times.clear();states.clear();inputs.clear();
            options.compute_sensitivities=false;
            const auto disabled=evaluate_sampled_outputs(model,experiment,parameters,options);
            check(disabled.complete()&&disabled.states.isApprox(result.states,0.)&&
                      disabled.accepted_steps==result.accepted_steps&&disabled.rejected_steps==result.rejected_steps&&
                      disabled.output_parameter_jacobian.rows()==0&&disabled.output_parameter_jacobian.cols()==0&&
                      times==primary_times&&states.size()==primary_states.size()&&inputs.size()==primary_inputs.size(),
                  "Empty continuous output derivative uses exactly the disabled state-only adaptive trajectory");
            for(std::size_t k=0;k<states.size();++k) {
                check(states[k].isApprox(primary_states[k],0.)&&inputs[k].isApprox(primary_inputs[k],0.),
                      "Exact retained adaptive state and input callback history");
            }
            double exact=0.;
            for(int k=0;k<4;++k) {
                if(k>0)exact=experiment.inputs(0,k)+(exact-experiment.inputs(0,k))*std::exp(-.25);
                check((result.states.col(k).array()-exact).abs().maxCoeff()<5e-8,
                      "Independent held linear flow state reference");
            }
            times.clear();states.clear();inputs.clear();
        }
        options.compute_sensitivities=true;
        for(int kind=0;kind<5;++kind) {
            auto bad=options;
            if(kind==0)bad.differentiation.relative_step=0.;
            if(kind==1)bad.differentiation.relative_step=std::numeric_limits<double>::infinity();
            if(kind==2)bad.differentiation.scales=Vector::Ones(q);
            if(kind==3)bad.differentiation.scales=Vector::Zero(n+1+q);
            if(kind==4)bad.differentiation.scales=Vector::Constant(n+1+q,std::numeric_limits<double>::quiet_NaN());
            const auto failed=evaluate_sampled_outputs(model,experiment,parameters,bad);
            check(!failed.complete()&&failed.completed_samples==1&&failed.status==NumericalStatus::numerical_failure&&
                      failed.message=="Invalid finite-difference argument or scaling"&&times.empty(),
                  "Declared options remain validated in actual RHS attempts before nominal dynamics");
        }
        for(const bool wrong_shape:{false,true}) {
            experiment.initial_parameter_jacobian=wrong_shape?Matrix::Constant(n+1,q,2.):
                Matrix::Constant(n,q,std::numeric_limits<double>::quiet_NaN());
            bool rejected=false;
            try{(void)evaluate_sampled_outputs(model,experiment,parameters,options);}
            catch(const std::invalid_argument&){rejected=true;}
            check(rejected&&times.empty(),"Explicit initial sensitivity is validated even for empty outputs");
        }
    }

    TimedContinuousSystem model;
    model.state_dimension=model.input_dimension=model.parameter_dimension=1;
    SampledExperiment experiment{{0.,.25,.5},scalar(0.),Matrix::Ones(1,3),{}};
    experiment.inputs(0,2)=2.;
    const Vector parameters=scalar(0.);
    ExperimentOptions options;
    options.integration.initial_step=.125;
    options.integration.maximum_step=.2;
    options.integration.absolute_tolerance=1e-9;
    options.integration.relative_tolerance=1e-8;
    for(int mode=0;mode<7;++mode) {
        model.dynamics={};
        int calls=0,jacobians=0;
        model.dynamics.value=[&](double,const Vector& x,const Vector& u,const Vector& p)->Vector{
            ++calls;
            if(mode==0&&u(0)==2.)return scalar(std::numeric_limits<double>::quiet_NaN());
            if(mode==1&&u(0)==2.)return Vector::Zero(2);
            if(mode==2&&u(0)==2.)throw std::runtime_error("generic map failure");
            if(mode==6&&p(0)<0.)return scalar(std::numeric_limits<double>::quiet_NaN());
            return scalar(-x(0)+u(0)+p(0));
        };
        const auto jacobian=[&](double,const Vector&,const Vector&,const Vector&){
            ++jacobians;
            return ModelJacobian{block(std::numeric_limits<double>::quiet_NaN()),block(0.),block(0.)};
        };
        if(mode==3)model.dynamics.jacobian=jacobian;
        if(mode==4)model.dynamics.joint=[&](double t,const Vector&x,const Vector&u,const Vector&p){
            return ModelEvaluation{model.dynamics.value(t,x,u,p),jacobian(t,x,u,p)};
        };
        model.output_dimension=mode==6?1:0;
        model.output.value=[](double,const Vector&x,const Vector&,const Vector&){return x;};
        auto local=options;
        if(mode==5){local.integration.maximum_steps=1;local.integration.initial_step=.05;local.integration.maximum_step=.05;}
        const auto result=evaluate_sampled_outputs(model,experiment,parameters,local);
        const std::string expected=mode==0?"Nonfinite function value at the differentiation point":
            mode==1?"Experiment dynamics dimension changed":mode==2?"generic map failure":
            mode==3||mode==4?"Nonfinite function value or requested model Jacobian":
            mode==5?"Maximum step count reached":"Finite differences encountered nonfinite values";
        check(!result.complete()&&result.completed_samples==(mode<=2?2:1)&&result.message==expected,
              "Actual dynamics/derivative and integration-budget errors remain reported");
        if(mode<=2||mode==5) {
            const int primary_calls=calls;calls=0;
            local.compute_sensitivities=false;
            const auto disabled=evaluate_sampled_outputs(model,experiment,parameters,local);
            check(!disabled.complete()&&disabled.status==result.status&&disabled.completed_samples==result.completed_samples&&
                      disabled.states.isApprox(result.states,0.)&&disabled.accepted_steps==result.accepted_steps&&
                      disabled.rejected_steps==result.rejected_steps&&calls==primary_calls,
                  "Genuine failed prefix and budget follow the same state-only integrator");
        } else if(mode<=4)check(jacobians==1&&calls==1,"Supplied requested derivatives retain strict validation");
    }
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
    discrete_full_range_grid_validation();
    discrete_reference();
    multistate_discrete_sensitivity();
    continuous_augmented_prefix();
    continuous_zero_parameter_shape();
    discrete_zero_outputs_no_unused_numeric_probes();
    continuous_zero_outputs_no_unused_variational_system();
    sensitivity_product_range();
    held_inputs_are_not_differentiation_coordinates();
    fixed_initial_numeric_output_parameter_derivative();
    fixed_initial_numeric_discrete_transition();
    supplied_held_derivatives_do_not_block_sensitivities();
}

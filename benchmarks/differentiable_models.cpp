#include <control_library/differentiable_models.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct SmoothMap {
    bool dynamics;

    template <typename Scalar>
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1>
    operator()(double time, const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& state,
               const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& input,
               const Eigen::Matrix<Scalar, Eigen::Dynamic, 1>& parameters) const {
        using std::sin;
        const Eigen::Index rows = dynamics ? state.size() : std::max<Eigen::Index>(1, state.size() / 2);
        Eigen::Matrix<Scalar, Eigen::Dynamic, 1> value(rows);
        for (Eigen::Index i = 0; i < rows; ++i) {
            const Eigen::Index next = (i + 1) % state.size();
            if (dynamics) {
                value(i) = 0.6 * state(i) + 0.05 * sin(state(i)) + 0.03 * state(next) * state(next) +
                           0.1 * input(i % input.size()) + 0.02 * parameters(i % parameters.size()) +
                           0.01 * time;
            } else {
                value(i) = state(i) * state(i) + 0.2 * state(next) +
                           0.15 * input(i % input.size()) + 0.05 * parameters(i % parameters.size()) +
                           0.02 * time;
            }
        }
        return value;
    }
};

ModelJacobian analytic_jacobian(const SmoothMap& map, const Vector& state, const Vector& input,
                                const Vector& parameters) {
    const Eigen::Index rows = map.dynamics ? state.size() : std::max<Eigen::Index>(1, state.size() / 2);
    ModelJacobian result{Matrix::Zero(rows, state.size()), Matrix::Zero(rows, input.size()),
                         Matrix::Zero(rows, parameters.size())};
    for (Eigen::Index i = 0; i < rows; ++i) {
        const Eigen::Index next = (i + 1) % state.size();
        if (map.dynamics) {
            result.state(i, i) += 0.6 + 0.05 * std::cos(state(i));
            result.state(i, next) += 0.06 * state(next);
            result.input(i, i % input.size()) = 0.1;
            result.parameters(i, i % parameters.size()) = 0.02;
        } else {
            result.state(i, i) = 2.0 * state(i);
            result.state(i, next) += 0.2;
            result.input(i, i % input.size()) = 0.15;
            result.parameters(i, i % parameters.size()) = 0.05;
        }
    }
    return result;
}

DifferentiableModelMap make_map(SmoothMap map, const std::string& method) {
    const TimedModelMap value = [map](double time, const Vector& state, const Vector& input,
                                      const Vector& parameters) {
        return map(time, state, input, parameters);
    };
    if (method == "automatic")
        return make_automatic_model_map(map);
    if (method == "analytic") {
        return {value, [map](double, const Vector& state, const Vector& input,
                             const Vector& parameters) {
                    return analytic_jacobian(map, state, input, parameters);
                },
                {}};
    }
    return {value, {}, {}};
}

struct Workload {
    TimedContinuousSystem model;
    TimedOperatingPoint point;
    TimedContinuousLinearization reference;
};

Workload make_workload(Eigen::Index states, const std::string& method) {
    Workload workload;
    const Eigen::Index inputs = std::max<Eigen::Index>(1, states / 4);
    const Eigen::Index parameters = std::max<Eigen::Index>(1, states / 4);
    const Eigen::Index outputs = std::max<Eigen::Index>(1, states / 2);
    workload.model.state_dimension = states;
    workload.model.input_dimension = inputs;
    workload.model.parameter_dimension = parameters;
    workload.model.output_dimension = outputs;
    workload.model.dynamics = make_map({true}, method);
    workload.model.output = make_map({false}, method);
    workload.point.time = 0.37;
    workload.point.state.resize(states);
    workload.point.input.resize(inputs);
    workload.point.parameters.resize(parameters);
    for (Eigen::Index i = 0; i < states; ++i)
        workload.point.state(i) = 0.3 * std::sin(0.19 * static_cast<double>(i + 1));
    for (Eigen::Index i = 0; i < inputs; ++i)
        workload.point.input(i) = 0.2 * std::cos(0.23 * static_cast<double>(i + 1));
    for (Eigen::Index i = 0; i < parameters; ++i)
        workload.point.parameters(i) = 0.15 * std::sin(0.29 * static_cast<double>(i + 1));
    const TimedContinuousSystem analytic{states, inputs, parameters, outputs,
                                          make_map({true}, "analytic"),
                                          make_map({false}, "analytic")};
    workload.reference = linearize(analytic, workload.point);
    return workload;
}

double scaled_error(const Matrix& value, const Matrix& reference) {
    return (value - reference).stableNorm() / (1.0 + reference.stableNorm());
}

double scaled_error(const Vector& value, const Vector& reference) {
    return (value - reference).stableNorm() / (1.0 + reference.stableNorm());
}

void validate(const Workload& workload, const TimedContinuousLinearization& result,
              const std::string& method) {
    const double tolerance = method == "central-difference" ? 2e-8 : 2e-13;
    const std::array<double, 6> errors = {
        scaled_error(result.model.A, workload.reference.model.A),
        scaled_error(result.model.B, workload.reference.model.B),
        scaled_error(result.model.C, workload.reference.model.C),
        scaled_error(result.model.D, workload.reference.model.D),
        scaled_error(result.dynamics_parameters, workload.reference.dynamics_parameters),
        scaled_error(result.output_parameters, workload.reference.output_parameters)};
    const double value_error = std::max(
        scaled_error(result.state_drift, workload.reference.state_drift),
        scaled_error(result.output_offset, workload.reference.output_offset));
    if (*std::max_element(errors.begin(), errors.end()) > tolerance || value_error > tolerance)
        throw std::runtime_error("Timed-model linearization differs from the analytic reference");
}

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run(Eigen::Index states, const std::string& method) {
    const Workload workload = make_workload(states, method);
    const auto solve = [&] { return linearize(workload.model, workload.point); };
    for (int warmup = 0; warmup < 2; ++warmup)
        validate(workload, solve(), method);

    constexpr int batches = 9;
    constexpr int solves_per_batch = 5;
    std::vector<double> times;
    times.reserve(batches);
    double checksum = 0.0;
    for (int batch = 0; batch < batches; ++batch) {
        std::vector<TimedContinuousLinearization> results;
        results.reserve(solves_per_batch);
        const auto start = Clock::now();
        for (int repetition = 0; repetition < solves_per_batch; ++repetition)
            results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                        static_cast<double>(solves_per_batch));
        for (const auto& result : results) {
            validate(workload, result, method);
            checksum += result.model.A.sum() + result.model.C.sum() + result.state_drift.sum();
        }
    }
    std::cout << "Continuous model linearization, method=" << method << ", n=" << states
              << ", m=" << workload.model.input_dimension << ", p="
              << workload.model.parameter_dimension << ", y=" << workload.model.output_dimension
              << ", median of " << batches << " batches x " << solves_per_batch << " solves\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per solve, range "
              << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms, checksum " << checksum << '\n';
}

void range_stress() {
    const double center = std::ldexp(1.0, 958), slope = std::ldexp(1.0, 91);
    const double step = std::ldexp(1.0, 932);
    const Vector point = Vector::Constant(2, center);
    Matrix expected(2, 2);
    expected << -slope, slope / 4.0, slope / 8.0, slope;
    const VectorMap map = [point, expected](const Vector& x) -> Vector {
        return expected * (x - point);
    };
    for (Eigen::Index j = 0; j < 2; ++j) {
        Vector lower = point, upper = point;
        lower(j) -= step;
        upper(j) += step;
        if (!map(lower).allFinite() || !map(upper).allFinite())
            throw std::runtime_error("Range-stress probe is not finite");
    }
    DifferentiationOptions options;
    options.relative_step = std::ldexp(1.0, -26);
    const auto report = [&](const char* label, const auto& evaluate) {
        try {
            const Matrix result = evaluate();
            const double error = ((result - expected) / slope).cwiseAbs().maxCoeff();
            if (!result.allFinite() || !std::isfinite(error) || error > 1e-14)
                throw std::runtime_error("Range-stress derivative disagrees with exact reference");
            std::cout << label << " range status=success, max scaled error=" << error << '\n';
        } catch (const NonfiniteEvaluation& error) {
            std::cout << label << " range status=nonfinite, message=" << error.what() << '\n';
        }
    };
    report("generic", [&] { return evaluate_central_jacobian(map, point, options).jacobian; });
    const DifferentiableModelMap timed{
        [map](double, const Vector& state, const Vector&, const Vector&) { return map(state); }, {}, {}};
    const TimedOperatingPoint operating{0.0, point, Vector{}, Vector{}};
    report("timed", [&] { return evaluate_model_jacobian(timed, operating, options).jacobian.state; });
}

void generic_control(Eigen::Index n) {
    Vector point(n), u(n), v(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        point(i) = 0.3 * std::sin(0.19 * (i + 1));
        u(i) = 0.1 * std::cos(0.13 * (i + 1)) / n;
        v(i) = std::sin(0.23 * (i + 1));
    }
    const VectorMap map = [u, v](const Vector& x) -> Vector {
        return (0.6 * x.array() + 0.05 * x.array().square()).matrix() + u * v.dot(x);
    };
    Matrix reference = u * v.transpose();
    reference.diagonal().array() += 0.6 + 0.1 * point.array();
    const auto solve = [&] { return evaluate_central_jacobian(map, point); };
    const auto validate = [&](const ValueJacobian& result) {
        if (!result.value.allFinite() || !result.jacobian.allFinite() ||
            scaled_error(result.jacobian, reference) > 2e-8 ||
            scaled_error(result.value, map(point)) > 2e-13)
            throw std::runtime_error("Generic finite difference missed analytic reference");
    };
    for (int i = 0; i < 2; ++i) validate(solve());
    std::vector<double> times;
    double checksum = 0.0;
    for (int batch = 0; batch < 9; ++batch) {
        std::vector<ValueJacobian> results;
        results.reserve(5);
        const auto start = Clock::now();
        for (int i = 0; i < 5; ++i) results.push_back(solve());
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() / 5.0);
        for (const auto& result : results) {
            validate(result);
            checksum += result.jacobian.sum() + result.value.sum();
        }
    }
    std::cout << "Generic central difference, n=" << n << ", median of 9 batches x 5 solves\n"
              << std::setprecision(10) << "Median " << median(times) << " ms per solve, range "
              << *std::min_element(times.begin(), times.end()) << " to "
              << *std::max_element(times.begin(), times.end()) << " ms, checksum " << checksum << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::fixed;
        if (argc == 2 && std::string(argv[1]) == "--range-stress") {
            range_stress();
            for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{16}, Eigen::Index{64}})
                run(states, "central-difference");
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--generic") {
            for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{16}, Eigen::Index{64}})
                generic_control(states);
            return 0;
        }
        if (argc != 1) throw std::invalid_argument("Expected no arguments, --range-stress, or --generic");
        for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{16}, Eigen::Index{64}}) {
            run(states, "analytic");
            run(states, "automatic");
            run(states, "central-difference");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

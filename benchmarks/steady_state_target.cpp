#include <control_library/steady_state_target.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Query {
    SteadyStateTargetRequest request;
    Vector expected_state;
    Vector expected_input;
    Vector expected_output;
};

struct Workload {
    DiscreteStateSpace model;
    SteadyStateBounds bounds;
    Vector weights;
    Vector input_weights;
    std::vector<Query> queries;
    Eigen::Index dimensions{};
};

Workload make_workload(Eigen::Index dimensions, Eigen::Index query_count) {
    Workload workload;
    workload.dimensions = dimensions;
    workload.model.A = 0.75 * Matrix::Identity(dimensions, dimensions);
    workload.model.B = 0.5 * Matrix::Identity(dimensions, dimensions);
    workload.model.C = Matrix::Identity(dimensions, dimensions);
    workload.model.D = 0.2 * Matrix::Identity(dimensions, dimensions);
    workload.model.sample_time = 1.0;
    workload.bounds.input_lower = Vector::Zero(dimensions);
    workload.bounds.input_upper = Vector::Ones(dimensions);
    workload.weights = Vector::Ones(dimensions);
    workload.queries.reserve(static_cast<std::size_t>(query_count));
    for (Eigen::Index index = 0; index < query_count; ++index) {
        Query query;
        query.request.reference.resize(dimensions);
        query.request.state_offset.resize(dimensions);
        query.request.output_offset.resize(dimensions);
        query.expected_state.resize(dimensions);
        query.expected_input.resize(dimensions);
        query.expected_output.resize(dimensions);
        for (Eigen::Index coordinate = 0; coordinate < dimensions; ++coordinate) {
            const auto code = (19 * index + 31 * coordinate + 7 * index * coordinate) % 101;
            const double reference = -0.5 + 3.5 * static_cast<double>(code) / 100.0;
            const double state_offset =
                0.02 * std::sin(0.17 * static_cast<double>((index + 1) * (coordinate + 2)));
            const double output_offset =
                0.03 * std::cos(0.11 * static_cast<double>((index + 3) * (coordinate + 1)));
            const double input = std::clamp(
                (reference - 4.0 * state_offset - output_offset) / 2.2, 0.0, 1.0);
            query.request.reference(coordinate) = reference;
            query.request.state_offset(coordinate) = state_offset;
            query.request.output_offset(coordinate) = output_offset;
            query.expected_input(coordinate) = input;
            query.expected_state(coordinate) = 2.0 * input + 4.0 * state_offset;
            query.expected_output(coordinate) = 2.2 * input + 4.0 * state_offset + output_offset;
        }
        workload.queries.push_back(std::move(query));
    }
    return workload;
}

Workload make_coupled_workload(Eigen::Index n, Eigen::Index query_count) {
    const Eigen::Index m = n;
    const Eigen::Index p = n / 2;
    Workload workload;
    workload.dimensions = n;
    Matrix state_gain(n, m), output_gain(p, m);
    auto& model = workload.model;
    model.A = 0.62 * Matrix::Identity(n, n);
    model.C.resize(p, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        model.A(i, (i + 1) % n) = 0.12;
        model.A(i, (i + 2) % n) = -0.035;
        for (Eigen::Index j = 0; j < m; ++j) {
            state_gain(i, j) = 0.06 * std::sin(0.37 * (i + 1) * (j + 1));
        }
        state_gain(i, i) += 0.8;
    }
    for (Eigen::Index i = 0; i < p; ++i) {
        for (Eigen::Index j = 0; j < m; ++j) {
            output_gain(i, j) = 0.045 * std::cos(0.29 * (i + 2) * (j + 1));
            model.C(i, j) = 0.09 * std::sin(0.21 * (i + 1) * (j + 2));
        }
        output_gain(i, i) += 0.9;
        output_gain(i, i + p) += 0.35;
        model.C(i, i) += 0.65;
    }
    const Matrix equilibrium = Matrix::Identity(n, n) - model.A;
    model.B.noalias() = equilibrium * state_gain;
    model.D = output_gain - model.C * state_gain;
    model.sample_time = 0.1;
    workload.weights = Vector::LinSpaced(p, 0.75, 1.65);
    workload.input_weights = Vector::LinSpaced(m, 0.9, 1.4);
    const double inf = std::numeric_limits<double>::infinity();
    workload.bounds.state_lower = Vector::Constant(n, -inf);
    workload.bounds.state_upper = Vector::Constant(n, inf);
    workload.bounds.state_lower(0) = -0.23;
    workload.bounds.state_upper(0) = 0.23;
    workload.bounds.state_upper(p) = 0.3;
    workload.bounds.input_lower = Vector::Constant(m, -inf);
    workload.bounds.input_upper = Vector::Constant(m, inf);
    workload.bounds.input_lower.tail(p).setConstant(-0.4);
    workload.bounds.input_upper.tail(p).setConstant(0.4);
    workload.bounds.output_lower = Vector::Constant(p, -inf);
    workload.bounds.output_upper = Vector::Constant(p, inf);
    workload.bounds.output_lower(0) = -0.31;
    workload.bounds.output_upper(0) = 0.31;

    for (Eigen::Index k = 0; k < query_count; ++k) {
        Query query;
        auto& request = query.request;
        request.mode = (k % 4 == 3) ? SteadyStateTargetMode::exact : SteadyStateTargetMode::nearest;
        query.expected_state.resize(n);
        query.expected_input.resize(m);
        query.expected_output.resize(p);
        for (Eigen::Index j = 0; j < n; ++j) {
            query.expected_state(j) = 0.18 * std::sin(0.18 * (k + 2) * (j + 1));
            query.expected_input(j) = 0.16 * std::cos(0.21 * (k + 1) * (j + 2));
            if (j < p) {
                query.expected_output(j) = 0.19 * std::sin(0.15 * (k + 3) * (j + 1));
            }
        }
        Vector state_dual = Vector::Zero(n), input_dual = Vector::Zero(m), output_dual = Vector::Zero(p);
        const double side = k % 2 == 0 ? 1.0 : -1.0;
        if (k % 6 < 4) {
            query.expected_state(0) = side * 0.23;
            state_dual(0) = side * 0.12;
        }
        if (k % 3 == 0) {
            const Eigen::Index active_input = p + (k / 3) % p;
            query.expected_input(active_input) = -side * 0.4;
            input_dual(active_input) = -side * 0.17;
        }
        if (request.mode == SteadyStateTargetMode::nearest && k % 6 != 5) {
            query.expected_output(0) = -side * 0.31;
            output_dual(0) = -side * 0.16;
        } else if (request.mode == SteadyStateTargetMode::exact) {
            output_dual = Vector::LinSpaced(p, -0.06, 0.04);
        }
        request.state_offset = equilibrium * query.expected_state - model.B * query.expected_input;
        request.output_offset = query.expected_output - model.C * query.expected_state -
                                model.D * query.expected_input;
        request.reference = query.expected_output;
        if (request.mode == SteadyStateTargetMode::nearest) {
            request.reference += Vector::LinSpaced(p, -0.16, 0.21);
        }
        // The known condensed equilibrium maps make this preference satisfy
        // stationarity for the prescribed primal and signed bound multipliers.
        const Vector gradient = output_gain.transpose() *
            (workload.weights.cwiseProduct(query.expected_output - request.reference) + output_dual) +
            state_gain.transpose() * state_dual + input_dual;
        request.preferred_input = query.expected_input + gradient.cwiseQuotient(workload.input_weights);
        workload.queries.push_back(std::move(query));
    }
    return workload;
}

std::unique_ptr<PreparedSteadyStateTarget> prepare(const Workload& workload) {
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-9;
    options.relative_tolerance = 1e-9;
    return std::make_unique<PreparedSteadyStateTarget>(workload.model, workload.weights,
                                                       workload.bounds, workload.input_weights, options);
}

std::vector<SteadyStateTargetResult> evaluate_batch(const PreparedSteadyStateTarget& selector,
                                                    const Workload& workload) {
    std::vector<SteadyStateTargetResult> results;
    results.reserve(workload.queries.size());
    for (const auto& query : workload.queries) {
        results.push_back(selector.solve(query.request));
    }
    return results;
}

void validate(const std::vector<SteadyStateTargetResult>& results, const Workload& workload) {
    if (results.size() != workload.queries.size()) {
        throw std::runtime_error("Steady-state benchmark returned the wrong query count");
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& result = results[i];
        const auto& expected = workload.queries[i];
        const double expected_error =
            (expected.expected_output - expected.request.reference).lpNorm<Eigen::Infinity>();
        if (!result.complete() || !result.target ||
            (result.target->state - expected.expected_state).stableNorm() > 2e-7 ||
            (result.target->input - expected.expected_input).stableNorm() > 2e-7 ||
            (result.target->output - expected.expected_output).stableNorm() > 2e-7 ||
            result.equilibrium_residual > 2e-8 ||
            std::abs(result.output_error - expected_error) > 2e-7) {
            std::cerr << "Steady-state benchmark dimension=" << workload.dimensions
                      << ", query=" << i << ", status=" << static_cast<int>(result.status)
                      << ", equilibrium=" << result.equilibrium_residual
                      << ", output error=" << result.output_error << '\n';
            throw std::runtime_error(
                "Steady-state target missed its analytical projection reference");
        }
    }
}

void benchmark(const Workload& workload, std::string_view kind) {
    constexpr int repetitions = 9;
    const auto query_count = workload.queries.size();

    for (int warmup = 0; warmup < 2; ++warmup) {
        auto selector = prepare(workload);
        validate(evaluate_batch(*selector, workload), workload);
    }
    std::vector<double> setup_times;
    setup_times.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        auto selector = prepare(workload);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        setup_times.push_back(elapsed_ms);
        validate(evaluate_batch(*selector, workload), workload);
    }

    auto selector = prepare(workload);
    validate(evaluate_batch(*selector, workload), workload);
    std::vector<double> query_times;
    query_times.reserve(repetitions);
    std::size_t iteration_sum = 0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(evaluate_batch(*selector, workload), workload);
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        auto results = evaluate_batch(*selector, workload);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        query_times.push_back(elapsed_ms);
        validate(results, workload);
        std::size_t iterations = 0;
        for (const auto& result : results) {
            iterations += result.iterations;
        }
        if (repetition == 0) {
            iteration_sum = iterations;
        } else if (iteration_sum != iterations) {
            throw std::runtime_error("Steady-state benchmark changed its work counts");
        }
    }
    std::cout << kind << " steady-state target, states/inputs/outputs=" << workload.model.A.rows()
              << "/" << workload.model.B.cols() << "/" << workload.model.C.rows() << ", " << query_count
              << " deterministic queries\n"
              << std::setprecision(10) << "Setup median " << median(setup_times)
              << " ms; repeated query batch median " << median(query_times) << " ms\n"
              << "Each query matches its equilibrium reference; batch QP iterations "
              << iteration_sum << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const auto dimensions : {2, 4, 8, 16}) {
            benchmark(make_workload(dimensions, 128), "Prepared");
        }
    } else if (argc == 2 && std::string_view(argv[1]) == "--coupled") {
        for (const auto dimensions : {8, 16, 24}) {
            benchmark(make_coupled_workload(dimensions, 48), "Coupled");
        }
    } else {
        throw std::invalid_argument("Expected no arguments or --coupled");
    }
}

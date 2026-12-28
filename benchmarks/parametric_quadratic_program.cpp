#include <control_library/parametric_quadratic_program.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

std::size_t binomial(Eigen::Index n, Eigen::Index k) {
    k = std::min(k, n - k);
    std::size_t value = 1;
    for (Eigen::Index i = 1; i <= k; ++i) {
        value = value * static_cast<std::size_t>(n - k + i) / static_cast<std::size_t>(i);
    }
    return value;
}

struct Query {
    Vector parameter;
    Vector expected_primal;
    Vector expected_multipliers;
};

struct Workload {
    ParametricQuadraticProgram problem;
    std::vector<Query> queries;
    Eigen::Index variables{};
    std::size_t expected_active_sets{};
    std::size_t expected_regions{};
};

Workload make_workload(Eigen::Index variables, Eigen::Index query_count) {
    Workload workload;
    workload.variables = variables;
    const Eigen::Index constraints = 2 * variables;
    workload.problem.H = Matrix::Identity(variables, variables);
    workload.problem.g = Vector::Zero(variables);
    workload.problem.G = -Matrix::Identity(variables, variables);
    workload.problem.A = Matrix::Zero(constraints, variables);
    workload.problem.A.topRows(variables) = -Matrix::Identity(variables, variables);
    workload.problem.A.bottomRows(variables) = Matrix::Identity(variables, variables);
    workload.problem.b = Vector::Ones(constraints);
    workload.problem.B = Matrix::Zero(constraints, variables);

    for (Eigen::Index active = 0; active <= variables; ++active) {
        workload.expected_active_sets += binomial(constraints, active);
    }
    workload.expected_regions = 1;
    for (Eigen::Index i = 0; i < variables; ++i) {
        workload.expected_regions *= 3;
    }

    workload.queries.reserve(static_cast<std::size_t>(query_count));
    for (Eigen::Index index = 0; index < query_count; ++index) {
        Query query{Vector(variables), Vector(variables), Vector::Zero(constraints)};
        for (Eigen::Index coordinate = 0; coordinate < variables; ++coordinate) {
            const auto code = (17 * index + 29 * coordinate + 13 * index * coordinate) % 101;
            const double parameter = 6.0 * static_cast<double>(code) / 100.0 - 3.0;
            query.parameter(coordinate) = parameter;
            query.expected_primal(coordinate) = std::clamp(parameter, -1.0, 1.0);
            query.expected_multipliers(coordinate) = std::max(0.0, -parameter - 1.0);
            query.expected_multipliers(variables + coordinate) = std::max(0.0, parameter - 1.0);
        }
        workload.queries.push_back(std::move(query));
    }
    return workload;
}

using Policy = ExplicitParametricQuadraticProgram;

std::unique_ptr<Policy> prepare(const Workload& workload) {
    ParametricQuadraticProgramOptions options;
    options.max_active_sets = workload.expected_active_sets;
    return std::make_unique<Policy>(workload.problem, options);
}

void validate_preparation(const Policy& policy, const Workload& workload) {
    if (policy.preparation_status() != NumericalStatus::success ||
        policy.active_sets_examined() != workload.expected_active_sets ||
        policy.regions().size() != workload.expected_regions) {
        throw std::runtime_error("Parametric QP setup failed active-set or region coverage checks");
    }
}

std::vector<ParametricQuadraticEvaluation> evaluate_batch(const Policy& policy,
                                                          const Workload& workload) {
    std::vector<ParametricQuadraticEvaluation> results;
    results.reserve(workload.queries.size());
    for (const auto& query : workload.queries) {
        results.push_back(policy.evaluate(query.parameter));
    }
    return results;
}

void validate_queries(const std::vector<ParametricQuadraticEvaluation>& results,
                      const Workload& workload) {
    if (results.size() != workload.queries.size()) {
        throw std::runtime_error("Parametric QP query batch has the wrong result count");
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& result = results[i];
        const auto& query = workload.queries[i];
        if (result.status != NumericalStatus::success || !result.region_index ||
            (result.primal - query.expected_primal).stableNorm() > 2e-10 ||
            (result.multipliers - query.expected_multipliers).stableNorm() > 2e-9) {
            throw std::runtime_error("Parametric QP query missed its projection and KKT reference");
        }
    }
}

void benchmark(Eigen::Index variables) {
    constexpr Eigen::Index query_count = 128;
    const auto workload = make_workload(variables, query_count);
    constexpr int repetitions = 9;

    for (int warmup = 0; warmup < 2; ++warmup) {
        auto policy = prepare(workload);
        validate_preparation(*policy, workload);
    }
    std::vector<double> setup_times;
    setup_times.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        auto policy = prepare(workload);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        setup_times.push_back(elapsed_ms);
        validate_preparation(*policy, workload);
    }

    auto policy = prepare(workload);
    validate_preparation(*policy, workload);
    validate_queries(evaluate_batch(*policy, workload), workload);
    std::vector<double> query_times;
    query_times.reserve(repetitions);
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate_queries(evaluate_batch(*policy, workload), workload);
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        auto results = evaluate_batch(*policy, workload);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        query_times.push_back(elapsed_ms);
        validate_queries(results, workload);
    }

    std::cout << "Prepared box QP, variables=" << variables << ", constraints="
              << 2 * variables << ", parameter dimension=" << variables << ", active sets="
              << workload.expected_active_sets << ", regions=" << workload.expected_regions
              << ", median of 9 preparations\n"
              << std::setprecision(10) << "Setup median " << median(setup_times) << " ms, range "
              << *std::min_element(setup_times.begin(), setup_times.end()) << " to "
              << *std::max_element(setup_times.begin(), setup_times.end()) << " ms\n"
              << "Repeated evaluation, " << query_count << " deterministic queries: median "
              << median(query_times) << " ms per batch of " << query_count << "\n"
              << "Projection and multiplier errors stay below 2e-9\n";
}

} // namespace

int main() {
    benchmark(4);
    benchmark(6);
    benchmark(7);
}

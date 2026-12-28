#include <control_library/experiment_design.hpp>

#include <Eigen/Cholesky>
#include <algorithm>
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
constexpr double pi = 3.14159265358979323846;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Matrix orthogonal_dct(Eigen::Index dimension) {
    Matrix transform(dimension, dimension);
    const double normalization = std::sqrt(2.0 / static_cast<double>(dimension));
    for (Eigen::Index row = 0; row < dimension; ++row) {
        transform(row, 0) = 1.0 / std::sqrt(static_cast<double>(dimension));
        for (Eigen::Index column = 1; column < dimension; ++column) {
            transform(row, column) =
                normalization * std::cos(pi * (static_cast<double>(row) + 0.5) *
                                         static_cast<double>(column) /
                                         static_cast<double>(dimension));
        }
    }
    return transform;
}

struct Workload {
    Matrix jacobian;
    ParameterInformationOptions options;
    Vector expected_singular_values;
    Matrix expected_information;
    double expected_log_determinant{};
    std::string mode;
};

Workload make_workload(Eigen::Index parameters, const std::string& mode) {
    const Eigen::Index observations = 4 * parameters;
    const Matrix basis = orthogonal_dct(parameters);
    Matrix orthogonal = Matrix::Zero(observations, parameters);
    for (Eigen::Index block = 0; block < 4; ++block) {
        orthogonal.block(block * parameters, 0, parameters, parameters) = 0.5 * basis;
    }
    const Vector singular_values = Vector::LinSpaced(parameters, 1.5, 0.75);
    const Vector parameter_scales = Vector::LinSpaced(parameters, 0.5, 2.0);
    const Matrix scaled_design = orthogonal * singular_values.asDiagonal();
    Workload workload;
    workload.mode = mode;
    workload.expected_singular_values = singular_values;
    workload.expected_information = singular_values.array().square().matrix().asDiagonal();
    workload.expected_log_determinant = 2.0 * singular_values.array().log().sum();

    if (mode == "identity") {
        workload.jacobian = scaled_design;
    } else if (mode == "diagonal covariance") {
        Vector deviations(observations);
        for (Eigen::Index row = 0; row < observations; ++row) {
            deviations(row) = 0.5 + 0.1 * static_cast<double>(row % 7);
        }
        workload.options.observation_covariance = deviations.array().square().matrix().asDiagonal();
        workload.options.parameter_scales = parameter_scales;
        workload.jacobian = deviations.asDiagonal() * orthogonal *
                            (singular_values.cwiseQuotient(parameter_scales)).asDiagonal();
    } else if (mode == "correlated covariance") {
        constexpr double correlation = 0.005;
        const Matrix covariance =
            (1.0 - correlation) * Matrix::Identity(observations, observations) +
            correlation * Matrix::Ones(observations, observations);
        const Eigen::LLT<Matrix> factor(covariance);
        if (factor.info() != Eigen::Success) {
            throw std::runtime_error("Failed to construct benchmark covariance");
        }
        workload.options.observation_covariance = covariance;
        workload.options.parameter_scales = parameter_scales;
        workload.jacobian = factor.matrixL() * orthogonal *
                            (singular_values.cwiseQuotient(parameter_scales)).asDiagonal();
    } else {
        throw std::invalid_argument("Unknown experiment-design workload");
    }
    return workload;
}

void validate(const ParameterInformation& result, const Workload& workload) {
    const Eigen::Index parameters = workload.expected_singular_values.size();
    const double information_error =
        (result.fisher_information - workload.expected_information).stableNorm() /
        std::max(1.0, workload.expected_information.stableNorm());
    if (result.rank != parameters || result.weak_directions.cols() != 0 ||
        (result.singular_values - workload.expected_singular_values).stableNorm() > 2e-10 ||
        information_error > 2e-10 ||
        std::abs(result.log_determinant - workload.expected_log_determinant) > 2e-10 ||
        !result.fisher_information.allFinite()) {
        throw std::runtime_error("Experiment-design information missed its independent reference");
    }
}

void benchmark(Eigen::Index parameters, const std::string& mode) {
    const auto workload = make_workload(parameters, mode);
    constexpr int repetitions = 9;
    const auto solve = [&] {
        return analyze_parameter_information(workload.jacobian, workload.options);
    };
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(solve(), workload);
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result, workload);
    }
    std::cout << "Parameter information, mode=" << mode << ", observations="
              << workload.jacobian.rows() << ", parameters=" << parameters
              << ", median of 9 analyses after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Full rank " << parameters << ", scaled information and log determinant "
              << "match the orthogonal reference\n";
}

} // namespace

int main() {
    for (Eigen::Index parameters : {Eigen::Index{8}, Eigen::Index{32}, Eigen::Index{64}}) {
        benchmark(parameters, "identity");
        benchmark(parameters, "diagonal covariance");
        benchmark(parameters, "correlated covariance");
    }
}

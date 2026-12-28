#include <control_library/tracking_design.hpp>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Matrix orthogonal_dct(Eigen::Index dimension) {
    constexpr double pi = 3.14159265358979323846;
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

struct SampledWorkload {
    ContinuousStateSpace model;
    ContinuousQuadraticCost cost;
    double sample_time{0.05};
    SampledLqrDesign expected;
};

SampledWorkload make_sampled_workload(Eigen::Index states) {
    const Eigen::Index inputs = std::max<Eigen::Index>(1, states / 4);
    const Matrix basis = orthogonal_dct(states);
    const Vector rates = Vector::LinSpaced(states, -0.5, -1.5);
    SampledWorkload workload;
    workload.model.A = basis * rates.asDiagonal() * basis.transpose();
    workload.model.B.resize(states, inputs);
    for (Eigen::Index i = 0; i < states; ++i) {
        for (Eigen::Index j = 0; j < inputs; ++j) {
            workload.model.B(i, j) = 0.2 * basis(i, j);
        }
    }
    workload.model.C = Matrix::Identity(states, states);
    workload.model.D = Matrix::Zero(states, inputs);
    workload.cost.Q = Matrix::Identity(states, states);
    workload.cost.R = Matrix::Identity(inputs, inputs);
    workload.cost.N = Matrix::Zero(states, inputs);
    for (Eigen::Index i = 0; i < states; ++i) {
        for (Eigen::Index j = 0; j < inputs; ++j) {
            workload.cost.N(i, j) =
                0.01 * std::sin(0.13 * static_cast<double>((i + 1) * (j + 1)));
        }
    }
    const auto model = discretize_zoh(workload.model, workload.sample_time);
    const auto cost =
        discretize_quadratic_cost(workload.model, workload.cost, workload.sample_time);
    workload.expected = {model, cost, dlqr(model, cost.Q, cost.R, cost.N)};
    return workload;
}

struct LqiWorkload {
    DiscreteStateSpace model;
    Matrix Qx;
    Matrix Qi;
    Matrix R;
    DiscreteLqiDesign expected;
};

LqiWorkload make_lqi_workload(Eigen::Index states) {
    const Matrix basis = orthogonal_dct(states);
    const Vector rates = Vector::LinSpaced(states, 0.68, 0.84);
    LqiWorkload workload;
    workload.model.A = basis * rates.asDiagonal() * basis.transpose();
    workload.model.B = 0.2 * Matrix::Identity(states, states);
    workload.model.C = Matrix::Identity(states, states);
    workload.model.D = 0.03 * Matrix::Identity(states, states);
    workload.model.sample_time = 0.02;
    workload.Qx = Matrix::Identity(states, states);
    workload.Qi = 0.5 * Matrix::Identity(states, states);
    workload.R = Matrix::Identity(states, states);
    const auto n = states;
    const auto m = states;
    const auto p = states;
    const double sample_time = workload.model.sample_time;
    DiscreteStateSpace augmented{Matrix::Zero(n + p, n + p), Matrix(n + p, m),
                                 Matrix::Zero(p, n + p), workload.model.D, sample_time};
    augmented.A.topLeftCorner(n, n) = workload.model.A;
    augmented.A.bottomLeftCorner(p, n) = -sample_time * workload.model.C;
    augmented.A.bottomRightCorner(p, p).setIdentity();
    augmented.B.topRows(n) = workload.model.B;
    augmented.B.bottomRows(p) = -sample_time * workload.model.D;
    augmented.C.leftCols(n) = workload.model.C;
    Matrix Q = Matrix::Zero(n + p, n + p);
    Q.topLeftCorner(n, n) = workload.Qx;
    Q.bottomRightCorner(p, p) = workload.Qi;
    workload.expected = {augmented, Matrix::Zero(n + p, p),
                         dlqr(augmented, Q, workload.R, Matrix())};
    workload.expected.reference_input.bottomRows(p).diagonal().setConstant(sample_time);
    return workload;
}

template <typename Result, typename Solve, typename Validate>
void benchmark_case(const char* label, Eigen::Index states, Solve solve, Validate validate) {
    constexpr int repetitions = 9;
    for (int warmup = 0; warmup < 2; ++warmup) {
        validate(solve());
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    Eigen::Index iterations = 0;
    bool initialized = false;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const Result result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result);
        if (!initialized) {
            iterations = result.controller.iterations;
            initialized = true;
        } else if (result.controller.iterations != iterations) {
            throw std::runtime_error("Tracking-design Riccati iteration count changed");
        }
    }
    std::cout << label << ", states=" << states << ", median of 9 designs after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Riccati iterations " << iterations << '\n';
}

void benchmark_sampled_lqr(Eigen::Index states) {
    const auto workload = make_sampled_workload(states);
    const auto validate = [&](const SampledLqrDesign& result) {
        if (!result.controller.complete() ||
            (result.model.A - workload.expected.model.A).stableNorm() > 2e-11 ||
            (result.model.B - workload.expected.model.B).stableNorm() > 2e-11 ||
            (result.cost.Q - workload.expected.cost.Q).stableNorm() > 2e-11 ||
            (result.cost.N - workload.expected.cost.N).stableNorm() > 2e-11 ||
            (result.cost.R - workload.expected.cost.R).stableNorm() > 2e-11 ||
            (result.controller.K - workload.expected.controller.K).stableNorm() > 2e-10 ||
            (result.controller.P - workload.expected.controller.P).stableNorm() > 2e-10) {
            throw std::runtime_error("Sampled LQR missed its separate-discretization reference");
        }
    };
    const auto solve = [&] {
        return design_sampled_lqr(workload.model, workload.cost, workload.sample_time);
    };
    benchmark_case<SampledLqrDesign>("Sampled LQR", states, solve, validate);
}

void benchmark_lqi(Eigen::Index states) {
    const auto workload = make_lqi_workload(states);
    const auto validate = [&](const DiscreteLqiDesign& result) {
        if (!result.controller.complete() ||
            (result.augmented_model.A - workload.expected.augmented_model.A).stableNorm() > 1e-14 ||
            (result.augmented_model.B - workload.expected.augmented_model.B).stableNorm() > 1e-14 ||
            (result.reference_input - workload.expected.reference_input).stableNorm() > 1e-14 ||
            (result.controller.K - workload.expected.controller.K).stableNorm() > 2e-10 ||
            (result.controller.P - workload.expected.controller.P).stableNorm() > 2e-10) {
            throw std::runtime_error("LQI design missed its independently assembled augmentation");
        }
    };
    const auto solve = [&] {
        return design_dlqi(workload.model, workload.Qx, workload.Qi, workload.R);
    };
    benchmark_case<DiscreteLqiDesign>("Discrete LQI", states, solve, validate);
}

} // namespace

int main() {
    for (Eigen::Index states : {Eigen::Index{4}, Eigen::Index{8}, Eigen::Index{16}}) {
        benchmark_sampled_lqr(states);
        benchmark_lqi(states);
    }
}

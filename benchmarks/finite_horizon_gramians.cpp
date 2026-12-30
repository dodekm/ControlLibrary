#include <control_library/finite_horizon_gramians.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {
void measure(Eigen::Index n, std::int64_t horizon) {
    DiscreteStateSpace model;
    model.A = Matrix::Identity(n, n);
    model.B.resize(n, 4);
    model.C.resize(3, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < model.B.cols(); ++j)
            model.B(i, j) = std::sin(0.37 * (i + 1) * (j + 1));
        for (Eigen::Index j = 0; j < model.C.rows(); ++j)
            model.C(j, i) = std::cos(0.27 * (i + 1) * (j + 1));
    }
    model.D = Matrix::Zero(3, 4);
    model.sample_time = 1.0;
    const double N = static_cast<double>(horizon);
    const Matrix reach = model.B * model.B.transpose();
    const Matrix observe = model.C.transpose() * model.C;
    std::vector<double> durations;
    for (int repeat = -1; repeat < 5; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = finite_horizon_gramian_factors(model, horizon);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        // Analytic reference: W_r=N*B*B^T and W_o=N*C^T*C for A=I.
        if (!(result.reachability * result.reachability.transpose() / N).isApprox(reach, 1e-11) ||
            !(result.observability * result.observability.transpose() / N).isApprox(observe, 1e-11))
            throw std::runtime_error("Finite-horizon Gramian benchmark reference failed");
        if (repeat >= 0)
            durations.push_back(ms);
    }
    std::sort(durations.begin(), durations.end());
    std::cout << "N=" << horizon << ", states=" << n
              << ", median_ms=" << durations[durations.size() / 2]
              << ", range_ms=" << durations.front() << ".." << durations.back()
              << ", reference=passed\n";
}
} // namespace

int main() {
    for (Eigen::Index n : {8, 32, 64}) {
        measure(n, 1000);
        measure(n, std::numeric_limits<std::int64_t>::max());
    }
}

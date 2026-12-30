#include <control_library/finite_horizon_gramians.hpp>

#include <cmath>
#include <iostream>

int main() {
    using namespace control_library;
    // Sampled position/velocity integrator with a known held acceleration.
    constexpr double T = 0.1;
    const DiscreteStateSpace axis{
        (Matrix(2, 2) << 1.0, T, 0.0, 1.0).finished(),
        (Matrix(2, 1) << 0.5 * T * T, T).finished(),
        (Matrix(1, 2) << 1.0, 0.0).finished(), Matrix::Zero(1, 1), T};
    constexpr std::int64_t horizon = 100;
    const auto roots = finite_horizon_gramian_factors(axis, horizon);
    const Matrix reach = roots.reachability * roots.reachability.transpose();
    const Matrix observe = roots.observability * roots.observability.transpose();

    const double N = static_cast<double>(horizon);
    Matrix reach_exact(2, 2), observe_exact(2, 2);
    reach_exact << std::pow(T, 4) * N * (4 * N * N - 1) / 12,
                   std::pow(T, 3) * N * N / 2,
                   std::pow(T, 3) * N * N / 2, T * T * N;
    observe_exact << N, T * N * (N - 1) / 2,
                     T * N * (N - 1) / 2, T * T * N * (N - 1) * (2 * N - 1) / 6;
    if (!reach.isApprox(reach_exact, 1e-12) || !observe.isApprox(observe_exact, 1e-12))
        return 1;

    const Vector initial = (Vector(2) << 0.2, 0.3).finished();
    const double free_output_energy = (roots.observability.transpose() * initial).squaredNorm();
    std::cout << "Reachability Gramian over " << horizon << " samples:\n" << reach
              << "\nObservability Gramian:\n" << observe
              << "\nZero-input output sample energy: " << free_output_energy << '\n';
    return 0;
}

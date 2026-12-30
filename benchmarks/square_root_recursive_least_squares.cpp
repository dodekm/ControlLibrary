#include <control_library/square_root_recursive_least_squares.hpp>

#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;

int main() {
    using Clock = std::chrono::steady_clock;
    constexpr int samples = 240;
    constexpr double forgetting = 0.995;
    std::cout << "parameters,samples,median_ms,parameter_error,information_relative_error\n";
    for (Eigen::Index n : {4, 16, 64, 128}) {
        Matrix design(samples, n);
        Vector observations(samples), sigma(samples);
        for (int k = 0; k < samples; ++k) {
            for (Eigen::Index j = 0; j < n; ++j)
                design(k, j) = std::sin(0.113 * (k + 1) * (j + 1)) + (k % n == j ? 0.1 : 0.0);
            observations(k) = std::cos(k * 0.07);
            sigma(k) = 0.75 + 0.2 * (k % 4);
        }
        Matrix a(n + samples, n);
        a.topRows(n) = std::pow(forgetting, 0.5 * samples) * Matrix::Identity(n, n);
        Vector b = Vector::Zero(n + samples);
        for (int k = 0; k < samples; ++k) {
            const double w = std::pow(forgetting, 0.5 * (samples - 1 - k)) / sigma(k);
            a.row(n + k) = w * design.row(k);
            b(n + k) = w * observations(k);
        }
        const Vector reference = a.colPivHouseholderQr().solve(b);
        const Matrix information = a.transpose() * a;

        std::vector<double> times;
        double parameter_error = 0.0, information_error = 0.0;
        for (int repetition = 0; repetition < 7; ++repetition) {
            SquareRootRecursiveLeastSquares rls(Vector::Zero(n), Matrix::Identity(n, n), forgetting);
            const auto start = Clock::now();
            for (int k = 0; k < samples; ++k) {
                if (rls.update(design.row(k).transpose(), observations(k), sigma(k)) !=
                    NumericalStatus::success)
                    throw std::runtime_error("Benchmark update failed");
            }
            const auto end = Clock::now();
            if (repetition > 1)
                times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            const Matrix& r = rls.information_factor();
            parameter_error = (rls.parameters() - reference).norm();
            information_error = (r.transpose() * r - information).norm() / information.norm();
            if (!(parameter_error <= 2e-10 && information_error <= 1e-12))
                throw std::runtime_error("Benchmark reference failed");
        }
        std::sort(times.begin(), times.end());
        std::cout << n << ',' << samples << ',' << std::setprecision(8) << times[times.size() / 2]
                  << ',' << parameter_error << ',' << information_error << '\n';
    }
}

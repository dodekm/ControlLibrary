#include <control_library/total_least_squares.hpp>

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
    std::cout << "rows,predictors,median_ms,coefficient_error,corrected_relation_relative_error\n";
    for (Eigen::Index m : {200, 2000, 8000}) {
        for (Eigen::Index n : {4, 16}) {
            Matrix x(m, n);
            Vector theta(n);
            for (Eigen::Index j = 0; j < n; ++j) {
                theta(j) = 0.1 + (0.25 + 0.02 * j) * (j % 2 == 0 ? 1.0 : -1.0);
                for (Eigen::Index i = 0; i < m; ++i)
                    x(i, j) = std::sin(0.07 * (i + 1) * (j + 1));
            }
            const Vector y = x * theta + Vector::Constant(m, -0.75);
            TotalLeastSquaresOptions options;
            options.fit_intercept = true;
            options.channel_standard_deviations = Vector::LinSpaced(n + 1, 0.5, 1.5);
            std::vector<double> times;
            double error = 0.0, corrected_relative_error = 0.0;
            for (int repetition = 0; repetition < 7; ++repetition) {
                const auto start = Clock::now();
                const auto fit = total_least_squares(x, y, options);
                const auto end = Clock::now();
                if (repetition > 1)
                    times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
                if (!fit.complete())
                    throw std::runtime_error("Benchmark fit failed");
                error = (fit.coefficients - theta).norm();
                const Vector corrected = (x + fit.design_correction) * fit.coefficients +
                                         Vector::Constant(m, fit.intercept);
                corrected_relative_error = (corrected - y - fit.observation_correction).norm() /
                                           (1.0 + y.norm());
                if (!(error <= 2e-11 && std::abs(fit.intercept + 0.75) <= 2e-11 &&
                      corrected_relative_error <= 2e-11 &&
                      fit.relative_correction_norm <= 2e-13))
                    throw std::runtime_error("Benchmark exact-relation reference failed");
            }
            std::sort(times.begin(), times.end());
            std::cout << m << ',' << n << ',' << std::setprecision(9)
                      << times[times.size() / 2] << ',' << error << ',' << corrected_relative_error << '\n';
        }
    }
}

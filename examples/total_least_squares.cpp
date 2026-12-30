#include <control_library/total_least_squares.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>

using namespace control_library;

int main() {
    // Calibrate instruments that both have non-negligible measurement error.
    // The uncertainty ratio is specified by independent calibration knowledge.
    Matrix measured_x(6, 1);
    measured_x << 0.1, 0.8, 2.2, 2.8, 4.1, 5.0;
    Vector measured_y(6);
    measured_y << 1.0, 3.2, 4.8, 7.1, 8.9, 11.2;
    TotalLeastSquaresOptions options;
    options.fit_intercept = true;
    options.channel_standard_deviations = Eigen::Vector2d(0.15, 0.20);
    const auto fit = total_least_squares(measured_x, measured_y, options);
    if (!fit.complete()) {
        std::cerr << fit.message << '\n';
        return 1;
    }
    const Vector corrected = (measured_x + fit.design_correction) * fit.coefficients +
                             Vector::Constant(measured_y.size(), fit.intercept);
    const double corrected_error = (corrected - measured_y - fit.observation_correction).norm();
    std::cout << std::setprecision(9)
              << "gain: " << fit.coefficients(0) << "\n"
              << "offset: " << fit.intercept << "\n"
              << "whitened correction norm: " << fit.whitened_correction_norm << "\n"
              << "relative uniqueness gap: " << fit.relative_separation << "\n"
              << "corrected relation residual: " << corrected_error << "\n";
    return std::abs(fit.coefficients(0) - 2.0) < 0.3 && corrected_error < 1e-12 ? 0 : 1;
}

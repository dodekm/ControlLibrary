#include <control_library/square_root_recursive_least_squares.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>

using namespace control_library;

int main() {
    // Identification of a static laboratory calibration y = offset + gain*u.
    // The sample uncertainties differ, so use each observation's standard deviation.
    auto calibration = SquareRootRecursiveLeastSquares::from_covariance(
        Vector::Zero(2), 100.0 * Matrix::Identity(2, 2), 1.0);
    for (int k = 0; k < 30; ++k) {
        const double input = -1.0 + 2.0 * k / 29.0;
        const double observation = 1.5 + 2.0 * input;
        const double sigma = k % 2 == 0 ? 0.1 : 0.2;
        if (calibration.update(Eigen::Vector2d(1.0, input), observation, sigma) !=
            NumericalStatus::success) {
            std::cerr << "Calibration update failed\n";
            return 1;
        }
    }

    const Matrix s = calibration.covariance_factor();
    std::cout << std::setprecision(9)
              << "offset, gain: " << calibration.parameters().transpose() << '\n'
              << "parameter standard deviations: " << s.rowwise().norm().transpose() << '\n';
    return (calibration.parameters() - Eigen::Vector2d(1.5, 2.0)).norm() < 1e-3 ? 0 : 1;
}

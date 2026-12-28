#include <control_library/analysis.hpp>

#include <cstddef>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>

using namespace control_library;

int main() {
    ContinuousStateSpace plant;
    plant.A = (Matrix(2, 2) << -1.0, 0.6, 0.0, -2.0).finished();
    plant.B = (Matrix(2, 1) << 1.0, 0.2).finished();
    plant.C = (Matrix(1, 2) << 1.0, 0.25).finished();
    plant.D = Matrix::Constant(1, 1, 0.05);

    const Vector frequencies = Vector::LinSpaced(5, 0.0, 4.0);
    const auto responses = frequency_response(plant, frequencies);
    if (responses.size() != static_cast<std::size_t>(frequencies.size()))
        return 1;

    std::cout << std::fixed << std::setprecision(3)
              << "Angular frequency (rad/s), gain magnitude\n";
    for (Eigen::Index index = 0; index < frequencies.size(); ++index) {
        const Complex point(0.0, frequencies(index));
        const Complex second_state = plant.B(1, 0) / (point + 2.0);
        const Complex first_state = (plant.B(0, 0) + 0.6 * second_state) / (point + 1.0);
        const Complex expected = first_state + 0.25 * second_state + plant.D(0, 0);
        const Complex actual = responses[static_cast<std::size_t>(index)](0, 0);
        if (!std::isfinite(actual.real()) || !std::isfinite(actual.imag()) ||
            std::abs(actual - expected) > 2e-13 * (1.0 + std::abs(expected)))
            return 2;
        std::cout << frequencies(index) << ", " << std::abs(actual) << '\n';
    }
    return 0;
}

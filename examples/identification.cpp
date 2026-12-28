#include <control_library/optimization.hpp>

#include <iostream>

int main() {
    using namespace control_library;
    // y[k+1] = a*y[k] + b*u[k], with a persistently varying input.
    Matrix regressors(30, 2);
    Vector measurements(30);
    double output = 0;
    RecursiveLeastSquares online(Vector::Zero(2), 1000 * Matrix::Identity(2, 2));
    for (Eigen::Index k = 0; k < measurements.size(); ++k) {
        const double input = k % 5 == 0 ? 2.0 : -0.5;
        regressors.row(k) << output, input;
        output = 0.7 * output + 0.25 * input;
        measurements(k) = output;
        if (online.update(regressors.row(k).transpose(), output) != NumericalStatus::success) {
            std::cerr << "Recursive fit failed\n";
            return 1;
        }
    }
    const auto batch = solve_least_squares(regressors, measurements);
    std::cout << "a, b from batch fit: " << batch.solution.transpose() << '\n'
              << "a, b from recursive fit: " << online.parameters().transpose() << '\n';
    Vector expected(2);
    expected << 0.7, 0.25;
    return batch.rank == 2 && batch.solution.isApprox(expected, 1e-12) &&
                   online.parameters().isApprox(expected, 1e-3)
               ? 0
               : 1;
}

#include <control_library/control_library.hpp>

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <utility>
#include <vector>

using namespace control_library;

int main() {
    // Unitless four-mode thermal-like model; no measured or fitted hardware data.
    const DiscreteStateSpace full{
        (Vector(4) << 0.94, 0.76, 0.53, 0.27).finished().asDiagonal(),
        (Vector(4) << 0.30, 0.14, 0.025, 0.004).finished(),
        (Matrix(1, 4) << 1.0, 0.60, 0.18, 0.07).finished(),
        Matrix::Zero(1, 1),
        1.0};
    const auto reduction = balanced_truncation(full, 2);
    const auto& reduced = reduction.model;
    const Matrix process = 1e-5 * Matrix::Identity(2, 2);
    KalmanFilter filter(reduced, process, Matrix::Constant(1, 1, 0.004),
                        Vector::Zero(2), 0.5 * Matrix::Identity(2, 2));

    constexpr int samples = 160;
    std::vector<EstimatorResult> online;
    std::vector<RtsInterval> intervals;
    std::vector<double> reference;
    online.reserve(samples);
    intervals.reserve(samples - 1);
    reference.reserve(samples);
    Vector full_state = Vector::Zero(4), reduced_state = Vector::Zero(2);
    double input_energy = 0., model_error_energy = 0., online_error_energy = 0.;
    for (int k = 0; k < samples; ++k) {
        if (k > 0) {
            const Vector input = Vector::Constant(1, 0.50 + 0.38 * std::sin(0.13 * (k - 1)) +
                                                        0.10 * std::cos(0.04 * (k - 1)));
            input_energy += input.squaredNorm();
            full_state = step(full, full_state, input);
            reduced_state = step(reduced, reduced_state, input);
            if (!filter.predict(input).complete())
                return 1;
            intervals.push_back({reduced.A, process, reduced.B * input});
        }
        const double truth = full.C.row(0).dot(full_state);
        const double model_error = reduced.C.row(0).dot(reduced_state) - truth;
        model_error_energy += model_error * model_error;
        reference.push_back(truth);
        // Same deterministic disturbance record for the online and offline estimate.
        const Vector observed =
            Vector::Constant(1, truth + 0.07 * std::sin(2.17 * k) + 0.05 * std::cos(1.19 * k));
        auto filtered = filter.correct(observed);
        if (!filtered.complete())
            return 2;
        const double error = reduced.C.row(0).dot(filtered.state) - truth;
        online_error_energy += error * error;
        online.push_back(std::move(filtered));
    }
    const auto offline = smooth_rts(online, intervals);
    if (!offline.complete() || offline.smoothed.size() != samples ||
        offline.lag_one_covariances.size() != samples - 1)
        return 3;
    double smoothed_error_energy = 0.;
    for (std::size_t k = 0; k < reference.size(); ++k) {
        const double error = reduced.C.row(0).dot(offline.smoothed[k].state) - reference[k];
        smoothed_error_energy += error * error;
    }
    const double observed_gain = std::sqrt(model_error_energy / input_energy);
    const double online_rmse = std::sqrt(online_error_energy / samples);
    const double smoothed_rmse = std::sqrt(smoothed_error_energy / samples);
    std::cout << std::setprecision(9)
              << "Reduction: 4 to " << reduced.A.rows() << " states, observed error gain "
              << observed_gain << ", Hankel-tail bound " << reduction.error_bound
              << "\nFull-model output RMSE online " << online_rmse
              << ", offline " << smoothed_rmse << '\n';
    return reduced.A.rows() == 2 && observed_gain <= reduction.error_bound + 1e-10 &&
                   std::isfinite(smoothed_rmse) && smoothed_rmse < online_rmse
               ? 0
               : 4;
}

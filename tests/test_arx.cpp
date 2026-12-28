#include <control_library/arx.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

using Index = Eigen::Index;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Exception = std::invalid_argument, class Callable>
void rejects(Callable operation) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Incorrect ARX acceptance");
}

// Independent convolution oracle from poles 0.4 and 0.2. No calls to the
// library's recurrence or design builder, including for the initial samples.
Vector reference(const Matrix& u) {
    Vector y = Vector::Zero(u.cols());
    for (Index k = 0; k < u.cols(); ++k) {
        for (Index t = 0; t <= k; ++t) {
            const auto response = [=](Index delay) {
                const Index lag = k - t - delay;
                if (lag < 0)
                    return 0.0;
                return (std::pow(0.4, lag + 1) - std::pow(0.2, lag + 1)) / 0.2;
            };
            y(k) += u(0, t) * (0.7 * response(0) - 0.35 * response(1)) +
                    u(1, t) * (-0.2 * response(3) + 0.45 * response(4));
        }
    }
    return y;
}

void delayed_fit_and_holdout() {
    Matrix train(2, 113);
    for (Index k = 0; k < train.cols(); ++k) {
        train(0, k) = std::sin(0.015 * k * k) + 0.15 * std::cos(0.31 * k);
        train(1, k) = std::cos(0.023 * k * k + 0.76);
    }
    const Vector y = reference(train);
    const ArxStructure order{2, {{2, 0}, {2, 3}}, 0.025};
    const auto fit = fit_arx(order, train, y);
    const Vector expected = (Vector(6) << 0.6, -0.08, 0.7, -0.35, -0.2, 0.45).finished();
    check(fit.complete() && fit.full_column_rank() && fit.rank == 6 && fit.history == 4 &&
              fit.singular_values.size() == 6 && fit.residual.size() == 109 &&
              fit.residual.norm() < 1e-12 && fit.model.coefficients.isApprox(expected, 1e-12),
          "MISO ARX parameter recovery and sample alignment");

    // New input schedule; only the four warm-up measurements may seed simulation.
    Matrix test(2, 86);
    for (Index k = 0; k < test.cols(); ++k) {
        test(0, k) = k % 11 < 3 ? 1.2 : -0.3;
        test(1, k) = k % 17 == 0 ? 2.0 : 0.0;
    }
    Vector measured = reference(test);
    const auto truth = measured.tail(test.cols() - fit.history).eval();
    const auto one_step = predict_arx_one_step(fit.model, test, measured);
    const auto free_run = simulate_arx(fit.model, test, measured.head(fit.history));
    check(free_run.isApprox(truth, 1e-12) && one_step.isApprox(truth, 1e-12),
          "Held-out one-step and recursive forecasts disagree with convolution");

    measured(12) += 3.0;
    const auto disturbed = predict_arx_one_step(fit.model, test, measured);
    Vector difference = Vector::Zero(truth.size());
    difference(13 - fit.history) = 1.8;
    difference(14 - fit.history) = -0.24;
    check((disturbed - one_step).isApprox(difference, 1e-13) &&
              simulate_arx(fit.model, test, measured.head(fit.history)).isApprox(truth, 1e-12),
          "Measured history and free-run history must not be interchanged");
    rejects([&] { (void)simulate_arx(fit.model, test, measured); });
    rejects([&] { (void)simulate_arx(fit.model, test, measured.head(3)); });
    rejects([&] { (void)predict_arx_one_step(fit.model, test, measured.head(4)); });

    const auto system = arx_state_space(fit.model, 4);
    check(system.sample_time == order.sample_time && system.A.rows() == 4 &&
              system.B.cols() == 2 && std::abs(system.D(0, 0) - 0.7) < 1e-13 &&
              system.D(0, 1) == 0.0,
          "Incorrect realization dimensions, timing or direct term");
    Vector x = Vector::Zero(system.A.rows());
    Vector trajectory(test.cols());
    for (Index k = 0; k < test.cols(); ++k) {
        trajectory(k) = (system.C * x + system.D * test.col(k))(0);
        x = system.A * x + system.B * test.col(k);
    }
    check(trajectory.isApprox(reference(test), 1e-12), "ARX companion realization mismatch");
    rejects([&] { (void)arx_state_space(fit.model, 3); });
}

void forecast_accumulation_and_history_order() {
    const ArxModel model{{2, {{1, 0}}, 0.1}, Vector::Ones(3)};
    Matrix inputs = Matrix::Zero(1, 5);
    constexpr double large = 0x1p53;
    inputs(0, 2) = -large;
    const Vector measured = (Vector(5) << 1.0, large, -large, 1.0, 0.0).finished();
    const Vector one_step = predict_arx_one_step(model, inputs, measured);
    const Vector free_run = simulate_arx(model, inputs, measured.head(2));
    check(one_step(0) == 0.0 && one_step(1) == 0.0 && one_step(2) == 1.0 - large,
          "One-step forecast accumulates the measured lags before the input taps");
    check(free_run(0) == 0.0 && free_run(1) == large && free_run(2) == large,
          "Free run transitions from the measured prefix to predicted lags in order");
}

void excitation_and_ridge() {
    const ArxStructure direct{0, {{1, 0}, {1, 0}}, 0.1};
    Matrix u(2, 3);
    u << 1, 2, 3, 1, 2, 3;
    const Vector y = (Vector(3) << 3, 6, 9).finished();
    const auto deficient = fit_arx(direct, u, y);
    check(!deficient.complete() && !deficient.full_column_rank() && deficient.rank == 1 &&
              deficient.model.coefficients.isApprox(Vector::Constant(2, 1.5), 1e-13),
          "Collinear channels should retain a minimum-norm diagnostic fit");
    const auto ridge = fit_arx(direct, u, y, {14.0});
    check(ridge.complete() && !ridge.full_column_rank() && ridge.rank == 1 &&
              !ridge.message.empty() && ridge.singular_values.isApprox(deficient.singular_values) &&
              ridge.model.coefficients.isApprox(Vector::Ones(2), 1e-13) &&
              ridge.residual.isApprox(y / 3.0, 1e-13),
          "Ridge must not fabricate excitation or alter raw residual units");
    check(ridge.history == 0 && simulate_arx(ridge.model, u, {}).isApprox(2.0 * y / 3.0, 1e-13),
          "Direct model requires no output history");
    const auto gain = arx_state_space(ridge.model);
    check(gain.A.rows() == 1 && gain.A.isZero() && gain.B.isZero() &&
              gain.D.isApprox(Matrix::Ones(1, 2), 1e-13),
          "Static-gain realization");
    const auto wide = fit_arx(direct, u.leftCols(1), y.head(1));
    check(wide.rank == 1 && !wide.complete() &&
              wide.model.coefficients.isApprox(Vector::Constant(2, 1.5), 1e-13),
          "Underdetermined model");
    const auto idle = fit_arx(direct, Matrix::Zero(2, 3), y, {2.0});
    check(idle.complete() && idle.rank == 0 && !idle.full_column_rank() &&
              idle.model.coefficients.isZero() && idle.residual.isApprox(y),
          "Zero excitation must stay visible with a ridge");

    Matrix diagonal = Matrix::Identity(2, 2);
    diagonal(1, 1) = 1e-8;
    const auto weak = fit_arx(direct, diagonal, diagonal.diagonal(), {1e-16, 1e-6});
    check(weak.rank == 1 && weak.complete() &&
              std::abs(weak.model.coefficients(1) - 0.5) < 1e-14,
          "The diagnostic rank threshold must not truncate the ridge solution");
    const ArxStructure scalar{0, {{1, 0}}, 1.0};
    const auto huge = fit_arx(scalar, Matrix::Constant(1, 1, 1e200), Vector::Constant(1, 1e200),
                              {1e200});
    check(std::abs(huge.model.coefficients(0) - 1.0) < 1e-14,
          "Ridge should not overflow by squaring the regressor");
}

void invalid_data_and_limits() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double large = std::numeric_limits<double>::max();
    const Index limit = std::numeric_limits<Index>::max();
    const Matrix u = Matrix::Ones(1, 5);
    const Vector y = Vector::Ones(5);
    const ArxStructure scalar{1, {{1, 0}}, 1.0};
    for (const ArxStructure& bad : std::vector<ArxStructure>{
             {-1, {{1, 1}}}, {1, {}}, {1, {{0, 0}}}, {1, {{1, -1}}}, {1, {{1, 0}}, nan},
             {0, {{1, 1}}, 0.0}, {5, {{1, 0}}}, {0, {{2, 4}}}, {0, {{2, limit}}},
             {limit, {{1, 0}}}, {1, {{1, 0}, {1, 1}}}})
        rejects([&] { (void)fit_arx(bad, u, y); });
    for (const auto& bad : std::vector<ArxFitOptions>{{-1.0}, {inf}, {0, nan}, {0, 1}, {0, -0.1}})
        rejects([&] { (void)fit_arx(scalar, u, y, bad); });
    rejects([&] { (void)fit_arx(scalar, Matrix::Constant(1, 5, nan), y); });
    rejects([&] { (void)fit_arx(scalar, u, Vector::Constant(5, inf)); });
    rejects([&] { (void)fit_arx(scalar, u, y.head(4)); });
    rejects([&] { (void)simulate_arx({scalar, y}, u, y.head(1)); });
    rejects([&] { (void)arx_state_space({scalar, Vector::Constant(2, nan)}); });
    rejects([&] { (void)arx_state_space({{0, {{1, limit}}}, Vector::Ones(1)}, limit); });
    const ArxModel unstable{scalar, (Vector(2) << large, 0.0).finished()};
    rejects<std::runtime_error>([&] { (void)simulate_arx(unstable, u, y.head(1)); });
    rejects<std::runtime_error>([&] { (void)arx_state_space({scalar, Vector::Constant(2, large)}); });
}

void tall_scaled_rank_and_ridge() {
    constexpr Index samples = 1024;
    const ArxStructure order{0, {{1, 0}, {1, 0}, {1, 0}}, 0.1};
    for (const int exponent : {-200, 200}) {
        const double scale = std::ldexp(1.0, exponent);
        Matrix inputs(3, samples);
        Vector outputs(samples);
        Vector expected_residual(samples);
        for (Index k = 0; k < samples; ++k) {
            const double b = k % 2 == 0 ? 1.0 : -1.0;
            const double c = k % 4 < 2 ? 1.0 : -1.0;
            inputs.col(k) << scale, 8.0 * scale * b, 4.0 * scale * c;
            outputs(k) = 3.0 - 2.0 * b + 5.0 * c + 7.0 * b * c;
            expected_residual(k) = 3.0 / 2.0 - 2.0 * b / 65.0 +
                                   5.0 * c / 17.0 + 7.0 * b * c;
        }
        // The three columns and the fourth Walsh mode are orthogonal. Pivoting
        // visits channels 1, 2, 0. The weakest channel is below the rank cutoff
        // but still participates in the ridge solution.
        const double ridge = samples * scale * scale;
        const auto fit = fit_arx(order, inputs, outputs, {ridge, 0.2});
        const Vector expected_singular = (Vector(3) << 256.0, 128.0, 32.0).finished();
        const Vector expected_scaled = (Vector(3) << 1.5, -16.0 / 65.0, 20.0 / 17.0).finished();
        check(fit.complete() && fit.rank == 2 &&
                  (fit.singular_values / scale).isApprox(expected_singular, 1e-12) &&
                  (fit.model.coefficients * scale).isApprox(expected_scaled, 1e-12) &&
                  fit.residual.isApprox(expected_residual, 1e-12),
              "Tall scaled ARX preserves ridge, spectrum, original channel order, and residual");
        const auto truncated = fit_arx(order, inputs, outputs, {0.0, 0.2});
        const Vector expected_truncated = (Vector(3) << 0.0, -0.25, 1.25).finished();
        check(!truncated.complete() && truncated.rank == 2 &&
                  (truncated.model.coefficients * scale).isApprox(expected_truncated, 1e-12),
              "Tall scaled ARX applies the singular cutoff to the unregularized solution");
    }
}

} // namespace

int main() {
    delayed_fit_and_holdout();
    forecast_accumulation_and_history_order();
    excitation_and_ridge();
    invalid_data_and_limits();
    tall_scaled_rank_and_ridge();
}

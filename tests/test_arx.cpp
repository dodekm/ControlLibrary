#include <control_library/arx.hpp>

#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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
    const auto training_prediction = predict_arx_one_step(fit.model, train, y);
    check((fit.residual.array() == (y.tail(training_prediction.size()) - training_prediction).array()).all(),
          "Fit residual must exactly match public measured-history prediction subtraction");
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
    ArxModel model{};
    model.structure = ArxStructure{2, {{1, 0}}, 0.1};
    model.coefficients = Vector::Ones(3);
    Matrix inputs = Matrix::Zero(1, 5);
    constexpr double large = 0x1p53;
    inputs(0, 2) = -large;
    const Vector measured = (Vector(5) << 1.0, large, -large, 1.0, 0.0).finished();
    const Vector one_step = predict_arx_one_step(model, inputs, measured);
    const Vector free_run = simulate_arx(model, inputs, measured.head(2));
    // 2^53 + 1 - 2^53 is exactly 1. Only the arithmetic reduction changes:
    // one-step continues with measurements, while free-run uses predictions.
    check(one_step(0) == 1.0 && one_step(1) == 0.0 && one_step(2) == 1.0 - large,
          "One-step forecast retains a small cancellation tail and measured lag chronology");
    check(free_run(0) == 1.0 && free_run(1) == large && free_run(2) == large,
          "Free run transitions from the original prefix to the rounded predicted lags");
}

void forecast_extreme_products() {
    const auto direct = [](const Vector& coefficients, const Vector& input) {
        ArxModel model{};
        model.structure.inputs.assign(static_cast<std::size_t>(coefficients.size()), ArxInput{1, 0});
        model.coefficients = coefficients;
        const Matrix record = input;
        const Vector measured = Vector::Zero(1);
        const Vector one = predict_arx_one_step(model, record, measured);
        const Vector free = simulate_arx(model, record, {});
        check(one(0) == free(0), "Both forecast modes must use the same dot product");
        return free(0);
    };
    // Independent analytic dyadic identities. Every permutation must retain
    // the same small tail even if the two individual products exceed DBL_MAX.
    for (const int exponent : {53, 200, 511, 512, 600, 1000}) {
        const double large = std::ldexp(1.0, exponent);
        const std::array<double, 3> c{1.0, large, -large};
        const std::array<double, 3> u{1.0, large, large};
        std::array<int, 3> permutation{0, 1, 2};
        do {
            Vector coeff(3), input(3);
            for (Index i = 0; i < 3; ++i) {
                coeff(i) = c[permutation[static_cast<std::size_t>(i)]];
                input(i) = u[permutation[static_cast<std::size_t>(i)]];
            }
            check(direct(coeff, input) == 1.0, "Opposing products must retain a finite tail");
        } while (std::next_permutation(permutation.begin(), permutation.end()));
    }
    // (1+2^-27)(1-2^-27)-1 = -2^-54, despite each rounded product being +-1.
    check(direct((Vector(2) << 1.0 + 0x1p-27, -1.0).finished(),
                 (Vector(2) << 1.0 - 0x1p-27, 1.0).finished()) == -0x1p-54,
          "Cancellation must include product roundoff");
    const double tiny = std::numeric_limits<double>::denorm_min();
    // Three half-subnormal products round once to two subnormal units (ties even).
    check(direct(Vector::Constant(3, tiny), Vector::Constant(3, 0.5)) == 2.0 * tiny &&
              direct(Vector::Constant(3, -tiny), Vector::Constant(3, 0.5)) == -2.0 * tiny &&
              direct(Vector::Constant(2, tiny), Vector::Constant(2, 0.5)) == tiny &&
              direct(Vector::Constant(1, tiny), Vector::Constant(1, 0.5)) == 0.0,
          "Only round aggregate subnormal products once");
    rejects<std::runtime_error>([&] {
        (void)direct(Vector::Constant(2, 0x1p600), Vector::Constant(2, 0x1p600));
    });
    // Every term is well within range, and the ordered sum rounds to DBL_MAX,
    // but the exact sum lies beyond the overflow rounding boundary.
    rejects<std::runtime_error>([&] {
        (void)direct((Vector(4) << 0x1p1022, 0x1p1022, 0x1.ffffffffffffap1021,
                                  0x1.0000000000002p1022).finished(), Vector::Ones(4));
    });
}

void free_run_leaves_ordinary_range() {
    // Initial record and coefficients lie in the ordinary range, but the
    // first two predictions are tiny. Their next half-subnormal products
    // must switch to the checked path and aggregate to one subnormal quantum.
    ArxModel model{};
    model.structure.output_order = 2;
    model.structure.inputs = {{1, 0}};
    model.coefficients = (Vector(3) << 0x1p-300, 0x1p-300, 0.0).finished();
    const Vector prefix = (Vector(2) << 0.0, 0x1p-475).finished();
    const Matrix inputs = Matrix::Zero(1, 5);
    const auto free = simulate_arx(model, inputs, prefix);
    check(free(0) == 0x1p-775 && free(1) == 0x1p-775 &&
              free(2) == std::numeric_limits<double>::denorm_min(),
          "Recursive outputs leaving the ordinary range must trigger checked accumulation");
}

void realization_extreme_products() {
    const auto entry = [](double a, double direct, double lag) {
        ArxModel model{};
        model.structure.output_order = 1;
        model.structure.inputs = {{2, 0}};
        model.coefficients = (Vector(3) << a, direct, lag).finished();
        const auto realization = arx_state_space(model);
        check(realization.A(0, 0) == a && realization.D(0, 0) == direct &&
                  realization.C(0, 0) == 1.0 && realization.sample_time == 1.0,
              "Companion coefficients and sample period must be preserved");
        return realization.B(0, 0);
    };
    check(entry(0x1p512, 0x1p512, -0x1p1023) == 0x1p1023,
          "Finite companion entry despite an overflowing direct product");
    check(entry(1.0 + 0x1p-27, 1.0 - 0x1p-27, -1.0) == -0x1p-54,
          "Companion entry retains exact product cancellation tail");
    check(entry(0x1p-537, 0x1p-538, std::numeric_limits<double>::denorm_min()) ==
              2.0 * std::numeric_limits<double>::denorm_min(),
          "Companion entry includes a half-subnormal product before rounding");
    rejects<std::runtime_error>([&] { (void)entry(0x1p512, 0x1p512, 0x1p1023); });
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

void zero_regressor_observation_invariance() {
    // At k=0 the contribution is y[0]^2, independent of the gain b.
    // The remaining objective is (2-b)^2 + ridge*b^2.
    const ArxStructure order{0, {{1, 0}}, 1.0};
    for (const Index count : {3, 4, 17}) {
        Matrix u = Matrix::Zero(1, count);
        Vector y = Vector::Zero(count);
        u(0, 1) = 1.0;
        y(0) = 0x1p60;
        y(1) = 2.0;
        for (const double ridge : {0.0, 3.0}) {
            const auto fit = fit_arx(order, u, y, {ridge});
            const double b = 2.0 / (1.0 + ridge);
            check(fit.complete() && fit.rank == 1 && fit.singular_values(0) == 1.0 &&
                      std::abs(fit.model.coefficients(0) - b) < 1e-14 &&
                      fit.residual(0) == y(0) && std::abs(fit.residual(1) - (2.0 - b)) < 1e-14,
                  "A constant-loss observation must not corrupt informative ARX data");
        }
    }
}

void zero_regressor_coupled_direct_svd() {
    // Two independent informative equations -3*b1+3*b2=3, -5*b1=-5;
    // exact solution (1,2). The first observation adds only a constant to
    // the objective, but can contaminate rounded left singular vectors.
    const ArxStructure coupled{0, {{1, 0}, {1, 0}}, 1.0};
    Matrix inputs(2, 3);
    inputs << 0., -3., -5., 0., 3., 0.;
    const Vector observations = (Vector(3) << 1e15, 3., -5.).finished();
    const Vector expected = (Vector(2) << 1., 2.).finished();
    const auto unregularized = fit_arx(coupled, inputs, observations);
    check(unregularized.complete() && unregularized.rank == 2 &&
              unregularized.model.coefficients.isApprox(expected, 1e-13) &&
              unregularized.residual(0) == observations(0) &&
              unregularized.residual.tail(2).norm() < 1e-12,
          "Direct coupled ARX must ignore constant objective rows in the fit only");
    // X'X=[[34,-9],[-9,9]], X'y=(16,9). With ridge=2 the
    // determinant of X'X+2I is 315, giving (257,468)/315.
    const auto ridge = fit_arx(coupled, inputs, observations, {2.});
    const Vector ridge_expected = (Vector(2) << 257. / 315., 468. / 315.).finished();
    check(ridge.complete() && ridge.rank == 2 &&
              ridge.model.coefficients.isApprox(ridge_expected, 1e-13) &&
              ridge.residual(0) == observations(0) &&
              ridge.residual.tail(2).isApprox(observations.tail(2) - inputs.rightCols(2).transpose() * ridge_expected,1e-12),
          "Coupled ridge keeps constant original residual and exact ridge solution");

    // Wide design: 2 samples (one exactly zero) with three features. A
    // represented rank-one equation (1,2,2)'*b=9 has the minimum norm
    // solution (1,2,2). Ridge=3 shrinks it by 9/(9+3).
    const ArxStructure wide{0, {{1, 0}, {1, 0}, {1, 0}}, 1.0};
    Matrix wide_inputs(3, 2);
    wide_inputs << 0.,1.,0.,2.,0.,2.;
    const Vector wide_y = (Vector(2) << -1e15,9.).finished();
    const Vector wide_expected = (Vector(3) << 1.,2.,2.).finished();
    const auto minimal = fit_arx(wide,wide_inputs,wide_y);
    check(!minimal.complete() && minimal.rank == 1 &&
              minimal.model.coefficients.isApprox(wide_expected,1e-13) &&
              minimal.residual(0) == wide_y(0),
          "Wide zero-design observation does not alter truncated minimum norm or rank status");
    const auto wide_ridge = fit_arx(wide,wide_inputs,wide_y,{3.});
    check(wide_ridge.complete() && wide_ridge.rank == 1 &&
              wide_ridge.model.coefficients.isApprox(0.75*wide_expected,1e-13) &&
              wide_ridge.residual(0) == wide_y(0),
          "Wide ridge retains original constant residual and rank");
    // A nonzero but small feature still carries information, even though
    // a large response dominates the raw norm. This is not a near-zero mask.
    Matrix tiny_inputs(2,3);
    tiny_inputs << 0x1p-40,1.,0.,0.,0.,1.;
    const Vector tiny_y=(Vector(3)<<0x1p40,0.,2.).finished();
    const auto tiny_fit=fit_arx(coupled,tiny_inputs,tiny_y);
    check(tiny_fit.complete() && tiny_fit.rank==2 &&
              tiny_fit.model.coefficients.isApprox(expected,1e-12),
          "Any exactly nonzero design entry must remain informative");
    const Matrix zeros = Matrix::Zero(3,2);
    const auto zero = fit_arx(wide,zeros,wide_y);
    check(!zero.complete() && zero.rank == 0 && zero.model.coefficients.isZero(0.) &&
              (zero.residual.array() == wide_y.array()).all(),
          "All-zero design remains rank deficient and all residuals are retained");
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

void column_major_lag_design_alignment() {
    const ArxStructure order{3, {{1,0},{4,2},{2,11}},0.1};
    constexpr Index history=12, terms=10, samples=160;
    Vector coefficients(terms);
    coefficients<<0.3,-0.1,0.04,0.7,-0.2,0.11,0.4,-0.05,0.23,-0.17;
    Matrix inputs(3,samples);
    Vector outputs=Vector::Zero(samples);
    std::uint32_t seed=1234567u;
    for(Index k=0;k<samples;++k) for(Index j=0;j<inputs.rows();++j) {
        seed=1664525u*seed+1013904223u;
        inputs(j,k)=2.0*static_cast<double>(seed)/4294967296.0-1.0;
    }
    for(Index k=history;k<samples;++k) {
        outputs(k)=coefficients(0)*outputs(k-1)+coefficients(1)*outputs(k-2)+
                   coefficients(2)*outputs(k-3)+coefficients(3)*inputs(0,k)+
                   coefficients(4)*inputs(1,k-2)+coefficients(5)*inputs(1,k-3)+
                   coefficients(6)*inputs(1,k-4)+coefficients(7)*inputs(1,k-5)+
                   coefficients(8)*inputs(2,k-11)+coefficients(9)*inputs(2,k-12);
    }
    const auto fit=fit_arx(order,inputs,outputs);
    check(fit.complete() && fit.rank==terms && fit.history==history &&
          fit.model.coefficients.isApprox(coefficients,1e-11) && fit.residual.norm()<1e-10,
          "Column-major ARX lag views preserve mixed zero/long delays and unequal taps");
    // Wide ridge fit with only five rows validates the same segment offsets in
    // the direct SVD path against a separately enumerated design.
    constexpr Index rows=5;
    Matrix oracle_design(rows,terms);
    for(Index i=0;i<rows;++i) {
        Index k=history+i;
        oracle_design.row(i)<<outputs(k-1),outputs(k-2),outputs(k-3),inputs(0,k),
            inputs(1,k-2),inputs(1,k-3),inputs(1,k-4),inputs(1,k-5),inputs(2,k-11),inputs(2,k-12);
    }
    constexpr double ridge=0.25;
    const auto fit_wide=fit_arx(order,inputs.leftCols(history+rows),outputs.head(history+rows),{ridge});
    const Eigen::JacobiSVD<Matrix> oracle_svd(oracle_design,Eigen::ComputeThinU|Eigen::ComputeThinV);
    const Vector w=oracle_svd.singularValues().array()/(oracle_svd.singularValues().array().square()+ridge);
    const Vector expected=oracle_svd.matrixV()*w.asDiagonal()*oracle_svd.matrixU().transpose()*outputs.segment(history,rows);
    check(fit_wide.complete() && fit_wide.history==history &&
          fit_wide.model.coefficients.isApprox(expected,1e-12) &&
          fit_wide.residual.isApprox(outputs.segment(history,rows)-oracle_design*expected,1e-12),
          "Wide ARX ridge design and residual match independently enumerated lags");
}

void exact_extreme_independent_fit() {
    for (Index rows:{3,8,16})for (Index delay:{0,1}) {
        ArxStructure structure{0,{{1,delay},{1,delay}},1.};
        const double tiny=0x1p-600;
        Matrix U=Matrix::Zero(2,rows+delay);Vector y=Vector::Zero(rows+delay);
        U(0,0)=1.;U(0,1)=.25;U(1,2)=tiny;
        y[delay]=2.;y[delay+1]=.5;y[delay+2]=3.*tiny;
        ArxFitOptions o;o.relative_rank_tolerance=0.;
        auto fit=fit_arx(structure,U,y,o);
        check(fit.complete()&&fit.rank==2&&fit.history==delay&&fit.singular_values(1)==tiny&&
              fit.model.coefficients[0]==2.&&fit.model.coefficients[1]==3.&&fit.residual.isZero(0.),
              "Extreme disjoint nonzero weak physical singular mode survives direct and tall identification");
        check(predict_arx_one_step(fit.model,U,y)==y.tail(rows),"Recovered independent input lag chronology matches public prediction");
        o.ridge=0x1p-1060;
        auto ridge=fit_arx(structure,U,y,o);
        check(ridge.complete()&&ridge.rank==2&&ridge.model.coefficients[1]==3.*0x1p-140,
              "Weak independent regularized coefficient uses original represented moment and ridge weight");
        o.relative_rank_tolerance=1e-10;o.ridge=0.;
        auto truncated=fit_arx(structure,U,y,o);
        check(!truncated.complete()&&truncated.rank==1&&truncated.model.coefficients[1]==0.,
              "Existing relative rank cutoff still excludes truly below-tolerance direction");
    }
    {
        ArxStructure structure{0,{{1,0},{1,0},{1,0}},1.};
        Matrix U=Matrix::Zero(3,5);Vector y=Vector::Zero(5);
        const double tiny=0x1p-600;
        U(0,0)=1.;U(1,1)=tiny;U(1,2)=.75*tiny;
        y[0]=2.;y[1]=3.*tiny;y[2]=2.25*tiny;
        ArxFitOptions o;o.relative_rank_tolerance=std::nextafter(1.25*tiny,0.);
        auto fit=fit_arx(structure,U,y,o);
        check(!fit.complete()&&fit.rank==2&&fit.singular_values[1]==1.25*tiny&&
              fit.singular_values[2]==0.&&fit.model.coefficients[1]==3.&&fit.model.coefficients[2]==0.,
              "Exact multi-entry weak norm survives adjacent strict cutoff with genuinely zero column");
        o.relative_rank_tolerance=1.25*tiny;
        fit=fit_arx(structure,U,y,o);
        check(fit.rank==1&&fit.model.coefficients[1]==0.,
              "Represented equality remains excluded by strict raw cutoff");
        o.ridge=0x1p-1060;
        fit=fit_arx(structure,U,y,o);
        check(fit.complete()&&fit.rank==1&&fit.model.coefficients[1]==(75./16.)*0x1p-140&&
              fit.model.coefficients[2]==0.,
              "Ridge recovers physically weighted nonzero direction without changing raw rank");
        U(1,1)=0x1p-1070;U(1,2)=0.;y[1]=0x1p100;y[2]=0.;
        o.relative_rank_tolerance=0.;o.ridge=0.;
        rejects<std::runtime_error>([&]{(void)fit_arx(structure,U,y,o);});
    }
    // Measured output history occupies alternate rows, while strong and
    // weak exogenous features are exactly disjoint in original lag alignment.
    ArxStructure structure{1,{{1,1},{1,1}},1.};
    Matrix U=Matrix::Zero(2,6);Vector y=Vector::Zero(6);
    U(0,0)=1.;U(1,2)=0x1p-600;y(1)=2.;y(3)=3.*0x1p-600;
    ArxFitOptions o;o.relative_rank_tolerance=0.;
    const auto fit=fit_arx(structure,U,y,o);
    check(fit.complete()&&fit.rank==3&&fit.history==1&&fit.model.coefficients[0]==0.&&
          fit.model.coefficients[1]==2.&&fit.model.coefficients[2]==3.&&fit.residual.isZero(0.),
          "Disjoint measured-history lag column retains chronology and independent weak mode");
    check(predict_arx_one_step(fit.model,U,y)==y.tail(5),"Recovered measured history one-step prediction parity");
}

} // namespace

int main() {
    column_major_lag_design_alignment();
    delayed_fit_and_holdout();
    forecast_accumulation_and_history_order();
    forecast_extreme_products();
    free_run_leaves_ordinary_range();
    realization_extreme_products();
    excitation_and_ridge();
    invalid_data_and_limits();
    tall_scaled_rank_and_ridge();
    zero_regressor_observation_invariance();
    zero_regressor_coupled_direct_svd();
    exact_extreme_independent_fit();
}

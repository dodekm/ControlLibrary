#include <control_library/statistics.hpp>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;
#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition))                                                                          \
            throw std::runtime_error("check failed: " #condition);                                 \
    } while (false)

template <class F> void must_throw(F&& f) {
    bool threw = false;
    try {
        f();
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

void test_partial_fft_autocorrelation() {
    Vector impulses = Vector::Zero(3072);
    impulses(0) = 1.0;
    impulses(impulses.size() - 1) = -1.0;
    // At 1024 the shorter transform fits exactly. One more lag needs
    // the next transform size to avoid wrapping the endpoint product.
    for (Eigen::Index limit : {1024, 1025}) {
        const Vector rho = residual_autocorrelation(impulses, limit);
        CHECK(rho(0) == 1.0 && rho.size() == limit + 1);
        CHECK(rho.tail(limit).cwiseAbs().maxCoeff() < 2e-14);
    }

    constexpr Eigen::Index count = 3071;
    constexpr Eigen::Index limit = 1025;
    Vector deviations(count);
    for (Eigen::Index i = 0; i < count; ++i)
        deviations(i) = static_cast<double>((i * 13 + (i % 7) * (i % 11)) % 91 - 45) / 32.0;
    const Vector record = deviations.array() + 0x1p40;
    const Vector centered = deviations.array() - deviations.mean();
    const double denominator = centered.squaredNorm();
    const Vector rho = residual_autocorrelation(record, limit);
    CHECK(rho(0) == 1.0 && rho.size() == limit + 1);
    double expected_sum = 0.0;
    for (Eigen::Index lag = 1; lag <= limit; ++lag) {
        const double reference = centered.head(count - lag).dot(centered.tail(count - lag)) /
                                 denominator;
        CHECK(std::abs(rho(lag) - reference) < 2e-12);
        expected_sum += reference * reference / static_cast<double>(count - lag);
    }
    const double expected_q = static_cast<double>(count) * (count + 2.0) * expected_sum;
    CHECK(std::abs(ljung_box_statistic(record, limit) - expected_q) < 2e-12 * expected_q);
}

int main() {
    test_partial_fft_autocorrelation();
    Matrix x(4, 2);
    x << 1, 2, 3, 4, 5, 6, 7, 8;
    const auto stats = sample_statistics(x);
    CHECK(stats.count == 4);
    CHECK((stats.mean - (Vector(2) << 4, 5).finished()).norm() < 1e-12);
    CHECK((stats.covariance -
           (Matrix(2, 2) << 20.0 / 3.0, 20.0 / 3.0, 20.0 / 3.0, 20.0 / 3.0).finished())
              .norm() < 1e-12);
    CHECK((sample_statistics(x.topRows(1)).covariance).isZero(0.0));
    RunningStatistics a(2), b(2);
    for (int i = 0; i < 2; ++i)
        a.update(x.row(i).transpose());
    for (int i = 2; i < 4; ++i)
        b.update(x.row(i).transpose());
    a.merge(b);
    CHECK((a.mean() - stats.mean).norm() < 1e-12);
    CHECK((a.sample_covariance() - stats.covariance).norm() < 1e-12);

    // A useful mean must not depend on whether a square or a scatter fits in double.
    const double limit = std::numeric_limits<double>::max();
    Matrix extremes(2, 2);
    extremes << limit, -limit, -limit, -limit;
    const auto means = sample_mean(extremes);
    CHECK(means(0) == 0.0 && means(1) == -limit);
    must_throw([&] { (void)sample_mean(Matrix(0, 2)); });
    must_throw([&] { (void)sample_mean(Matrix::Constant(1, 1, std::numeric_limits<double>::infinity())); });
    Matrix cancellation(3, 1);
    cancellation << 1e16, 1.0, -1e16;
    CHECK(std::abs(sample_mean(cancellation)(0) - 1.0 / 3.0) < 1e-15);

    // If the updated mean rounds to an endpoint, the centered second moment
    // should still agree with an exact two-observation calculation.
    const double offset = 0x1p53;
    Matrix adjacent(2, 2);
    adjacent << offset, -offset, offset + 2.0, -offset - 2.0;
    const Matrix adjacent_cov = (Matrix(2, 2) << 2.0, -2.0, -2.0, 2.0).finished();
    CHECK(sample_covariance(adjacent).isApprox(adjacent_cov, 1e-14));
    CHECK(sample_covariance(adjacent.colwise().reverse()).isApprox(adjacent_cov, 1e-14));

    // Independent periodic oracle with a large offset and strongly mixed units.
    // Orthogonal four-sample patterns have known means and cross-products.
    Matrix mixed_scale(64, 3);
    const double pattern_u[] = {-1.5, -0.5, 0.5, 1.5};
    const double pattern_v[] = {-0.5, 1.5, -1.5, 0.5};
    for (Eigen::Index i = 0; i < mixed_scale.rows(); ++i) {
        const Eigen::Index k = i % 4;
        mixed_scale(i, 0) = 1e12 + 0.25 * pattern_u[k];
        mixed_scale(i, 1) = 1e-10 * pattern_v[k];
        mixed_scale(i, 2) = 1e3 * (pattern_u[k] + pattern_v[k]);
    }
    const auto mixed_stats = sample_statistics(mixed_scale);
    const double sample_correction = 64.0 / 63.0;
    Matrix mixed_covariance = Matrix::Zero(3, 3);
    mixed_covariance(0, 0) = sample_correction * 1.25 * 0.25 * 0.25;
    mixed_covariance(1, 1) = sample_correction * 1.25e-20;
    mixed_covariance(2, 2) = sample_correction * 2.5e6;
    mixed_covariance(0, 2) = mixed_covariance(2, 0) = sample_correction * 312.5;
    mixed_covariance(1, 2) = mixed_covariance(2, 1) = sample_correction * 1.25e-7;
    for (Eigen::Index row = 0; row < mixed_covariance.rows(); ++row) {
        for (Eigen::Index column = 0; column < mixed_covariance.cols(); ++column) {
            const double tolerance = 1e-12 * std::abs(mixed_covariance(row, column)) +
                                     (mixed_covariance(row, column) == 0.0 ? 1e-26 : 0.0);
            CHECK(std::abs(mixed_stats.covariance(row, column) - mixed_covariance(row, column)) <=
                  tolerance);
        }
    }
    CHECK((mixed_stats.covariance - mixed_stats.covariance.transpose()).norm() == 0.0);
    const Matrix mixed_scale_matrix =
        mixed_covariance.diagonal().cwiseSqrt().cwiseInverse().asDiagonal();
    const Matrix mixed_correlation =
        mixed_scale_matrix * mixed_stats.covariance * mixed_scale_matrix;
    Eigen::SelfAdjointEigenSolver<Matrix> mixed_eigenvalues(mixed_correlation);
    CHECK(mixed_eigenvalues.info() == Eigen::Success);
    CHECK(mixed_eigenvalues.eigenvalues().minCoeff() >= -1e-12);

    Matrix large_finite(2, 2);
    large_finite << 1e150, 2e150, -1e150, -2e150;
    const Matrix large_finite_covariance = sample_covariance(large_finite);
    CHECK(large_finite_covariance.isApprox((Matrix(2, 2) << 2e300, 4e300, 4e300, 8e300).finished(),
                                           1e-14));

    Matrix small_finite(2, 1);
    small_finite << 1e-154, -1e-154;
    const double small_finite_variance = sample_covariance(small_finite)(0, 0);
    CHECK(small_finite_variance > 0.0 && std::isfinite(small_finite_variance));
    CHECK(std::abs(small_finite_variance / 2e-308 - 1.0) < 1e-14);
    Matrix maximum_constant = Matrix::Constant(4, 1, limit);
    const auto maximum_stats = sample_statistics(maximum_constant);
    CHECK(maximum_stats.mean(0) == limit && maximum_stats.covariance(0, 0) == 0.0);
    Matrix minimum_subnormal(2, 1);
    minimum_subnormal << std::numeric_limits<double>::denorm_min(), 0.0;
    CHECK(sample_covariance(minimum_subnormal)(0, 0) == 0.0);
    RunningStatistics failed_update(1);
    failed_update.update(Vector::Constant(1, limit / 2));
    must_throw([&] { failed_update.update(Vector::Constant(1, -limit / 2)); });
    CHECK(failed_update.count() == 1 && failed_update.mean()(0) == limit / 2 &&
          failed_update.population_covariance()(0, 0) == 0.0);
    bool invalid_dimension = false;
    try {
        RunningStatistics invalid(-1);
    } catch (const std::invalid_argument&) {
        invalid_dimension = true;
    }
    CHECK(invalid_dimension);

    // This finite alternating series has exact scale-free correlations.
    Vector alternating(4);
    alternating << 1.0, -1.0, 1.0, -1.0;
    const Vector reference_rho = (Vector(4) << 1.0, -.75, .5, -.25).finished();
    for (double amplitude : {1e-200, 1.0, 1e200})
        CHECK(residual_autocorrelation(amplitude * alternating, 3).isApprox(reference_rho, 1e-14));

    Matrix covariance(2, 2);
    covariance << 4, 1, 1, 9;
    Vector residual(2);
    residual << 1, 2;
    CHECK(std::abs(normalized_innovation_squared(residual, covariance) - 0.6) < 1e-12);
    CHECK(std::abs(gaussian_log_likelihood(residual, Vector::Zero(2), covariance) -
                   (-0.5 * (2 * std::log(2 * std::acos(-1.0)) + std::log(35.0) + 0.6))) < 1e-12);
    const auto diagnostic = innovation_consistency(residual, covariance);
    CHECK(diagnostic.degrees_of_freedom == 2 && std::abs(diagnostic.statistic - 0.6) < 1e-12);
    CHECK(std::abs(diagnostic.upper_tail_probability - std::exp(-0.3)) < 1e-13);
    CHECK(std::abs(chi_square_survival_probability(2.0, 2) - std::exp(-1.0)) < 1e-14);
    CHECK(std::abs(chi_square_survival_probability(3.841458820694124, 1) - 0.05) < 2e-8);
    CHECK(chi_square_survival_probability(0.0, 5) == 1.0);
    for (const Eigen::Index degrees : {static_cast<Eigen::Index>(100000000),
                                       static_cast<Eigen::Index>(1000000000),
                                       static_cast<Eigen::Index>(10000000000LL)}) {
        double previous = 1.0;
        const double count = static_cast<double>(degrees);
        for (double offset : {-4.0, -2.0, 0.0, 2.0, 4.0, 8.0}) {
            const double statistic = count + offset * std::sqrt(2.0 * count);
            const double probability = chi_square_survival_probability(statistic, degrees);
            CHECK(std::isfinite(probability) && probability >= 0.0 && probability <= previous);
            previous = probability;
        }
    }
    const double threshold_df = 20000000.0;
    CHECK(std::abs(chi_square_survival_probability(threshold_df, 20000000) -
                   0.4999579477912763) < 1e-12);
    CHECK(std::abs(chi_square_survival_probability(
                       threshold_df + 2.0 * std::sqrt(2.0 * threshold_df), 20000000) -
                   0.022767202690697624) < 1e-12);
    CHECK(std::abs(chi_square_survival_probability(
                       threshold_df + 4.0 * std::sqrt(2.0 * threshold_df), 20000000) -
                   3.1883350517950344e-5) < 1e-15);
    const double large_df = 100000000.0;
    CHECK(std::abs(chi_square_survival_probability(large_df, 100000000) -
                   0.4999811936805463) < 1e-12);
    CHECK(std::abs(chi_square_survival_probability(
                       large_df + 2.0 * std::sqrt(2.0 * large_df), 100000000) -
                   0.02275776688392221) < 1e-12);
    CHECK(std::abs(chi_square_survival_probability(
                       large_df + 4.0 * std::sqrt(2.0 * large_df), 100000000) -
                   3.176597495002537e-5) < 1e-15);

    // Rescale the coordinates and covariance by D=diag(1e-10,1e10). NIS is invariant.
    Matrix scaled_covariance(2, 2);
    scaled_covariance << 4e-20, 1.0, 1.0, 9e20;
    Vector scaled_residual(2);
    scaled_residual << 1e-10, 2e10;
    CHECK(std::abs(normalized_innovation_squared(scaled_residual, scaled_covariance) - 0.6) <
          1e-12);
    Matrix tiny_covariance = Matrix::Zero(2, 2);
    tiny_covariance.diagonal() << 1e-300, 4e-300;
    Vector tiny_residual(2);
    tiny_residual << 1e-150, 4e-150;
    CHECK(std::abs(normalized_innovation_squared(tiny_residual, tiny_covariance) - 5.0) < 1e-12);

    const auto aggregate = aggregate_independent_consistency({diagnostic, diagnostic});
    CHECK(aggregate.degrees_of_freedom == 4 && std::abs(aggregate.statistic - 1.2) < 1e-12);
    CHECK(std::abs(aggregate.upper_tail_probability - chi_square_survival_probability(1.2, 4)) <
          1e-15);
    CHECK(std::abs(aggregate.upper_tail_probability - std::exp(-0.6) * (1.0 + 0.6)) < 1e-14);

    must_throw([] { (void)chi_square_survival_probability(-1.0, 2); });
    must_throw([] { (void)chi_square_survival_probability(1.0, 0); });
    must_throw([] { (void)innovation_consistency(Vector::Ones(2), Matrix::Identity(2, 2), -1); });
    must_throw([] {
        (void)normalized_innovation_squared(Vector::Ones(2),
                                            (Matrix(2, 2) << 1, 2, 0, 1).finished());
    });
    must_throw([] {
        (void)normalized_innovation_squared(Vector::Ones(2),
                                            (Matrix(2, 2) << 1, 1, 1, 1).finished());
    });
    must_throw([] { (void)aggregate_independent_consistency({}); });

    // Fixed LCG fixture, transformed to bounded zero-mean innovations. Compare
    // the implementation with direct finite-sum autocorrelations and Q formula.
    Vector white(1000);
    std::uint32_t state = 0x12345678u;
    for (Eigen::Index i = 0; i < white.size(); ++i) {
        double sum = 0.0;
        for (int j = 0; j < 12; ++j) {
            state = 1664525u * state + 1013904223u;
            sum += static_cast<double>(state) / 4294967296.0;
        }
        white(i) = sum - 6.0;
    }
    const Eigen::Index lag_count = 8;
    const Vector rho = residual_autocorrelation(white, lag_count);
    const Vector centered = white.array() - white.mean();
    const double denom = centered.squaredNorm();
    double expected_q = 0.0;
    for (Eigen::Index k = 1; k <= lag_count; ++k) {
        double numerator = 0.0;
        for (Eigen::Index i = k; i < centered.size(); ++i)
            numerator += centered(i) * centered(i - k);
        const double expected_rho = numerator / denom;
        CHECK(std::abs(rho(k) - expected_rho) < 2e-15);
        expected_q += expected_rho * expected_rho / static_cast<double>(white.size() - k);
    }
    expected_q *= static_cast<double>(white.size()) * static_cast<double>(white.size() + 2);
    CHECK(std::abs(ljung_box_statistic(white, lag_count) - expected_q) < 1e-11);
    const double whiteness_p = ljung_box_p_value(white, lag_count);
    CHECK(whiteness_p > 0.01 && whiteness_p < 0.99);
    CHECK(ljung_box_statistic(white, 5) >= 0.0);
    CHECK(ljung_box_p_value(white, 5) > 0.0);
    const Vector all_lags = residual_autocorrelation(white, white.size() - 1);
    for (Eigen::Index lag = 0; lag < white.size(); ++lag) {
        double expected_rho = 1.0;
        if (lag > 0) {
            double numerator = 0.0;
            for (Eigen::Index i = lag; i < centered.size(); ++i) {
                numerator += centered(i) * centered(i - lag);
            }
            expected_rho = numerator / denom;
        }
        CHECK(std::abs(all_lags(lag) - expected_rho) < 2e-12);
    }

    // Exercise the long-lag path when a small signal sits on a large offset.
    Vector base_record(4096), offset_record(4096);
    for (Eigen::Index i = 0; i < offset_record.size(); ++i) {
        const double time = static_cast<double>(i);
        const double periodic = std::sin(0.013 * time) + 0.45 * std::cos(0.037 * time);
        const double deterministic = 0.05 * static_cast<double>((17 * i) % 19 - 9);
        base_record(i) = 0.1 * (periodic + deterministic);
        offset_record(i) = 1e12 + base_record(i);
    }
    Vector offset_centered = offset_record.array() - offset_record(0);
    offset_centered.array() -= offset_centered.mean();
    const double offset_denominator = offset_centered.squaredNorm();
    const Vector offset_rho = residual_autocorrelation(offset_record, offset_record.size() - 1);
    CHECK(offset_rho(0) == 1.0 && offset_rho.allFinite());
    for (Eigen::Index lag = 1; lag < offset_record.size(); ++lag) {
        const double numerator = offset_centered.head(offset_centered.size() - lag)
                                     .dot(offset_centered.tail(offset_centered.size() - lag));
        CHECK(std::abs(offset_rho(lag) - numerator / offset_denominator) < 2e-12);
    }
    Vector base_centered = base_record.array() - base_record(0);
    base_centered.array() -= base_centered.mean();
    const double base_denominator = base_centered.squaredNorm();
    Vector base_reference(offset_record.size());
    base_reference(0) = 1.0;
    for (Eigen::Index lag = 1; lag < base_record.size(); ++lag) {
        const double numerator = base_centered.head(base_centered.size() - lag)
                                     .dot(base_centered.tail(base_centered.size() - lag));
        base_reference(lag) = numerator / base_denominator;
    }
    for (double amplitude : {1e-200, 1.0, 1e200}) {
        const Vector scaled_rho =
            residual_autocorrelation(amplitude * base_record, base_record.size() - 1);
        CHECK((scaled_rho - base_reference).stableNorm() <
              2e-12 * std::sqrt(double(base_record.size())));
    }
    must_throw([] { (void)ljung_box_p_value(Vector::Ones(10), 2, 2); });
}

#include <control_library/kalman_smoother.hpp>

#include <Eigen/Cholesky>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace control_library;

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

EstimatorResult snapshot(Vector mean, Matrix covariance) {
    return {std::move(mean), std::move(covariance), NumericalStatus::success, {}};
}

Matrix scalar(double value) {
    return Matrix::Constant(1, 1, value);
}

// Build all x[0:4] as a single affine transformation of independent Gaussian
// blocks (initial state, w[0], ..., w[3]). Condition this joint Gaussian once
// per data prefix. Neither the filter nor the RTS recursions enter this oracle.
void test_batch_conditioning() {
    constexpr int nodes = 5, n = 2, dim = nodes * n;
    Matrix transform = Matrix::Identity(dim, dim);
    Matrix noise = Matrix::Zero(dim, dim);
    Vector shifts(dim);
    shifts.head(n) << 0.4, -0.75;
    noise.topLeftCorner(n, n) << 1.0, -0.2, -0.2, 0.5;
    std::vector<RtsInterval> intervals;
    for (int k = 0; k < nodes - 1; ++k) {
        Matrix f(n, n), q(n, n);
        Vector offset(n);
        f << 0.9, 0.1 * (k + 1), -0.07 * k, 1.1 - 0.1 * k;
        q << 0.05 + 0.01 * k, 0.02, 0.02, 0.09;
        offset << -0.2 + k * 0.05, 0.3 - k * 0.15;
        intervals.push_back({f, q, offset});
        const int row = (k + 1) * n;
        transform.block(row, 0, n, row) = f * transform.block(row - n, 0, n, row);
        shifts.segment(row, n) = offset;
        noise.block(row, row, n, n) = q;
    }
    const Vector mean = transform * shifts;
    const Matrix prior = transform * noise * transform.transpose();

    // Two sensors in different directions; no observation at node 2.
    Matrix sensors = Matrix::Zero(4, dim);
    sensors.block(0, 0, 1, n) << 1.0, 0.3;
    sensors.block(1, 2, 1, n) << -0.2, 1.0;
    sensors.block(2, 6, 1, n) << 0.9, 0.1;
    sensors.block(3, 8, 1, n) << -0.1, 0.8;
    Vector observations(4), variances(4);
    observations << -0.5, 0.3, 1.1, -0.7;
    variances << 0.12, 0.25, 0.07, 0.18;
    const int prefix[nodes] = {1, 2, 2, 3, 4};
    Vector posterior_mean;
    Matrix posterior;
    std::vector<EstimatorResult> filtered;
    for (int k = 0; k < nodes; ++k) {
        const int count = prefix[k];
        const Matrix h = sensors.topRows(count);
        const Matrix cross = prior * h.transpose();
        Matrix observed = h * cross;
        observed.diagonal() += variances.head(count);
        const Eigen::LDLT<Matrix> factor(observed);
        check(factor.info() == Eigen::Success && factor.isPositive(), "Batch oracle solve");
        posterior_mean = mean + cross * factor.solve(observations.head(count) - h * mean);
        posterior = prior - cross * factor.solve(cross.transpose());
        filtered.push_back(snapshot(posterior_mean.segment(n * k, n),
                                    posterior.block(n * k, n * k, n, n)));
    }

    const auto result = smooth_rts(filtered, intervals);
    check(result.complete() && !result.failed_interval && result.smoothed.size() == nodes &&
              result.lag_one_covariances.size() == nodes - 1,
          "Time-varying smoothing status and indexing");
    for (int k = 0; k < nodes; ++k) {
        const int i = k * n;
        const auto& estimate = result.smoothed[k];
        check(estimate.complete() &&
                  estimate.state.isApprox(posterior_mean.segment(i, n), 1e-12),
              "Smoothed mean vs batch posterior");
        check(estimate.covariance.isApprox(posterior.block(i, i, n, n), 1e-12),
              "Smoothed covariance vs batch posterior");
        if (k + 1 < nodes) {
            check(result.lag_one_covariances[k].isApprox(posterior.block(i, i + n, n, n), 1e-12),
                  "Oriented lag covariance vs batch posterior");
        }
    }
    check(result.smoothed.back().state == filtered.back().state, "Terminal state unchanged");
    check(!result.smoothed.front().state.isApprox(filtered.front().state, 1e-4),
          "Future measurements refine the initial state");
}

void test_boundaries_and_scaling() {
    const auto node = snapshot(Vector::Ones(1), scalar(1.0));
    const auto single = smooth_rts({node}, {});
    check(single.complete() && single.smoothed.size() == 1 && single.lag_one_covariances.empty() &&
              single.smoothed[0].state == node.state &&
              single.smoothed[0].covariance == node.covariance,
          "One node is an identity pass");

    const RtsInterval identity{scalar(1.0), scalar(0.0)};
    const auto precise = snapshot(Vector::Zero(1), scalar(1e-24));
    const auto deterministic = smooth_rts({node, precise}, {identity});
    check(deterministic.complete() && deterministic.smoothed[0].state(0) == 0.0 &&
              deterministic.smoothed[0].covariance(0, 0) == 1e-24,
          "Preserve tiny conditional variance without cancellation");

    // A roundoff-sized residual in I-GF must not create artificial variance
    // when the conditional map is deterministic and highly informative.
    Matrix correlated(2, 2);
    correlated << 2.0, -0.5, -0.5, 1.0;
    const auto large = snapshot(Vector::Zero(2), 1e80 * correlated);
    const auto tiny = snapshot(Vector::Ones(2), 1e-40 * correlated);
    const auto exact = smooth_rts({large, tiny}, {{Matrix::Identity(2, 2), Matrix::Zero(2, 2)}});
    check(exact.complete() && exact.smoothed[0].covariance.isApprox(tiny.covariance, 1e-13),
          "No artificial uncertainty under deterministic dynamics");
    const auto prior = snapshot(Vector::Zero(1), scalar(2.0));
    const auto posterior = snapshot(Vector::Ones(1), scalar(1e-40));
    const auto walk = smooth_rts({prior, posterior}, {{scalar(1.0), scalar(2e-40)}});
    check(walk.complete() && std::abs(walk.smoothed[0].covariance(0, 0) / 3e-40 - 1.0) < 1e-13,
          "Independent random walk with tiny positive noise");

    Matrix p = Matrix::Zero(2, 2);
    p.diagonal() << 1e-200, 1e200;
    const auto start = snapshot(Vector::Zero(2), p);
    const auto end = snapshot(Vector::Ones(2), 0.25 * p);
    const auto mixed = smooth_rts({start, end}, {{Matrix::Identity(2, 2), p}});
    check(mixed.complete(), "Mixed physical units");
    for (int j = 0; j < 2; ++j) {
        check(std::abs(mixed.smoothed[0].covariance(j, j) / p(j, j) - 0.5625) < 1e-13 &&
                  std::abs(mixed.lag_one_covariances[0](j, j) / p(j, j) - 0.125) < 1e-13 &&
                  std::abs(mixed.smoothed[0].state(j) - 0.5) < 1e-13,
              "Mixed-unit scalar references");
    }
}

void test_diagonal_independent_channels() {
    constexpr Eigen::Index dimensions = 5;
    constexpr Eigen::Index nodes = 12;
    Vector transition(dimensions), process(dimensions);
    transition << -0.75, 0.6, -1.05, 0.9, 0.4;
    process << 0.3, 0.25, 0.3, 0.35, 0.25;
    std::vector<EstimatorResult> filtered;
    std::vector<RtsInterval> intervals;
    Matrix expected_state(dimensions, nodes);
    Matrix expected_variance(dimensions, nodes);
    Matrix expected_lag(dimensions, nodes - 1);
    for (Eigen::Index node = 0; node < nodes; ++node) {
        Vector mean(dimensions);
        Matrix covariance = Matrix::Zero(dimensions, dimensions);
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            mean(i) = 0.2 * std::sin(0.13 * static_cast<double>((i + 1) * node));
            covariance(i, i) = 0.1 + 0.01 * static_cast<double>((node + i) % 4);
        }
        filtered.push_back(snapshot(std::move(mean), std::move(covariance)));
        if (node + 1 < nodes) {
            intervals.push_back({transition.asDiagonal(), process.asDiagonal(),
                                 Vector::Constant(dimensions, 0.01 * static_cast<double>(node))});
        }
    }

    expected_state.col(nodes - 1) = filtered.back().state;
    expected_variance.col(nodes - 1) = filtered.back().covariance.diagonal();
    for (Eigen::Index node = nodes - 1; node-- > 0;) {
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            const double a = transition(i);
            const double prior = filtered[static_cast<std::size_t>(node)].covariance(i, i);
            const double q = process(i);
            const double forecast = (prior * a) * a + q;
            const double gain = (prior * a) / forecast;
            const double prediction =
                a * filtered[static_cast<std::size_t>(node)].state(i) + intervals[node].offset(i);
            const double cross = gain * expected_variance(i, node + 1);
            const double left = 1.0 - gain * a;
            expected_state(i, node) = filtered[static_cast<std::size_t>(node)].state(i) +
                                      gain * (expected_state(i, node + 1) - prediction);
            expected_variance(i, node) = cross * gain + left * prior * left + gain * q * gain;
            expected_lag(i, node) = cross;
        }
    }

    const auto result = smooth_rts(filtered, intervals);
    check(result.complete(), "Independent diagonal smoothing must complete");
    for (Eigen::Index node = 0; node < nodes; ++node) {
        check(result.smoothed[static_cast<std::size_t>(node)].state.isApprox(
                  expected_state.col(node), 1e-12),
              "Independent diagonal smoothed mean");
        check(result.smoothed[static_cast<std::size_t>(node)].covariance.diagonal().isApprox(
                  expected_variance.col(node), 1e-12),
              "Independent diagonal smoothed covariance");
    }
    for (Eigen::Index node = 0; node + 1 < nodes; ++node) {
        check(result.lag_one_covariances[static_cast<std::size_t>(node)].diagonal().isApprox(
                  expected_lag.col(node), 1e-12),
              "Independent diagonal lag-one covariance");
    }
}

void invalid(const std::vector<EstimatorResult>& nodes, const std::vector<RtsInterval>& links) {
    try {
        smooth_rts(nodes, links);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid smoothing argument accepted");
}

void test_failures() {
    const Matrix id = Matrix::Identity(2, 2);
    const Matrix zero = Matrix::Zero(2, 2);
    const auto node = snapshot(Vector::Zero(2), id);
    const RtsInterval link{id, zero};
    invalid({}, {});
    invalid({node, node}, {});
    invalid({snapshot(Vector(), Matrix())}, {});
    invalid({node, node}, {{id, id, Vector::Zero(1)}});
    invalid({node, node}, {{id, -id}});
    invalid({node, node}, {{scalar(1.0), id}});
    invalid({node, node}, {{id, id, Vector::Constant(2, std::numeric_limits<double>::infinity())}});
    auto bad = node;
    bad.status = NumericalStatus::numerical_failure;
    invalid({bad}, {});
    bad = node;
    bad.covariance(0, 1) = 0.01;
    invalid({bad}, {});
    bad = node;
    bad.covariance.diagonal() << 1.0, -0.01;
    invalid({bad}, {});
    bad.covariance(0, 1) = bad.covariance(1, 0) = 1.1;
    invalid({bad}, {});

    const auto singular = snapshot(Vector::Zero(2), Matrix::Ones(2, 2));
    const auto failed = smooth_rts({singular, node, node}, {link, link});
    check(failed.status == NumericalStatus::numerical_failure && failed.failed_interval == 0 &&
              !failed.message.empty() && failed.smoothed.empty() &&
              failed.lag_one_covariances.empty(),
          "Singular forecast exposes no partial trajectory");
    auto larger = node;
    larger.covariance << 0.9, 0.3, 0.3, 0.9;
    const auto mismatch = smooth_rts({node, node, larger}, {link, link});
    check(!mismatch.complete() && mismatch.failed_interval == 1,
          "Inconsistent covariance increase in a rotated direction");
    const auto overflow = smooth_rts({node, node}, {{id * 1e200, id}});
    check(!overflow.complete() && overflow.failed_interval == 0, "Forecast overflow");
}

} // namespace

int main() {
    test_batch_conditioning();
    test_boundaries_and_scaling();
    test_diagonal_independent_channels();
    test_failures();
}

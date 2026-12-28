#include <control_library/discretization.hpp>

#include <Eigen/Eigenvalues>
#include <unsupported/Eigen/MatrixFunctions>

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace control_library;
namespace {
void check(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const std::string& message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
          message + ": got " + std::to_string(actual) + ", expected " + std::to_string(expected));
}
void matrix_near(const Matrix& actual, const Matrix& expected, double tolerance,
                 const std::string& message) {
    check(actual.rows() == expected.rows() && actual.cols() == expected.cols(),
          message + ": shape mismatch");
    check((actual - expected).norm() <= tolerance,
          message + ": norm error " + std::to_string((actual - expected).norm()));
}
void throws_invalid(const std::function<void()>& f, const std::string& message) {
    bool threw = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, message);
}
ContinuousStateSpace model(const Matrix& a, const Matrix& b) {
    ContinuousStateSpace m;
    m.A = a;
    m.B = b;
    m.C = Matrix::Zero(0, a.rows());
    m.D = Matrix::Zero(0, b.cols());
    return m;
}
Matrix simpson_covariance(const Matrix& a, const Matrix& s, double t, int intervals) {
    const double h = t / intervals;
    Matrix sum = Matrix::Zero(a.rows(), a.cols());
    for (int k = 0; k <= intervals; ++k) {
        const double tau = k * h;
        const Matrix phi = (a * tau).exp();
        const double weight = (k == 0 || k == intervals) ? 1.0 : (k % 2 ? 4.0 : 2.0);
        sum += weight * (phi * s * phi.transpose());
    }
    return (h / 3.0) * sum;
}
Matrix simpson_cost(const Matrix& a, const Matrix& b, const Matrix& w, double t, int intervals) {
    const Eigen::Index n = a.rows(), m = b.cols(), d = n + m;
    Matrix f = Matrix::Zero(d, d);
    f.topLeftCorner(n, n) = a;
    f.topRightCorner(n, m) = b;
    const double h = t / intervals;
    Matrix sum = Matrix::Zero(d, d);
    for (int k = 0; k <= intervals; ++k) {
        const double tau = k * h;
        const Matrix phi = (f * tau).exp();
        const double weight = (k == 0 || k == intervals) ? 1.0 : (k % 2 ? 4.0 : 2.0);
        sum += weight * (phi.transpose() * w * phi);
    }
    return (h / 3.0) * sum;
}
void test_integrator_moments() {
    Matrix a = Matrix::Zero(1, 1), b = Matrix::Ones(1, 1);
    const auto plant = model(a, b);
    const double t = 0.4;
    Matrix s = Matrix::Constant(1, 1, 2.0);
    const Matrix qd = discretize_process_noise_covariance(plant, s, t);
    near(qd(0, 0), 2 * t, 1e-14, "scalar integrator noise covariance S times sample time");

    ContinuousQuadraticCost cost;
    cost.Q = Matrix::Constant(1, 1, 2.0);
    cost.N = Matrix::Constant(1, 1, 0.5);
    cost.R = Matrix::Constant(1, 1, 3.0);
    const auto d = discretize_quadratic_cost(plant, cost, t);
    near(d.Q(0, 0), 2 * t, 1e-14, "integrator Qd moment");
    near(d.N(0, 0), 0.5 * t + 2 * t * t / 2.0, 1e-14,
         "integrator Nd includes induced state/input cross term");
    near(d.R(0, 0), 3 * t + 0.5 * t * t + 2 * t * t * t / 3.0, 1e-14,
         "integrator Rd moment includes cross and state evolution");
}
void test_stable_noise_covariance() {
    Matrix a = Matrix::Zero(2, 2);
    a(0, 0) = -0.7;
    a(1, 1) = -1.3;
    Matrix b = Matrix::Zero(2, 0);
    const auto plant = model(a, b);
    Matrix s(2, 2);
    s << 1.0, 0.2, 0.2, 0.5;
    const double t = 0.6;
    const Matrix qd = discretize_process_noise_covariance(plant, s, t);
    for (Eigen::Index i = 0; i < 2; ++i)
        for (Eigen::Index j = 0; j < 2; ++j) {
            const double rate = a(i, i) + a(j, j);
            const double expected = s(i, j) * std::expm1(rate * t) / rate;
            near(qd(i, j), expected, 2e-13, "stable diagonal Lyapunov integral");
        }
    check((qd - qd.transpose()).norm() < 1e-14, "process covariance is symmetric");
    Eigen::SelfAdjointEigenSolver<Matrix> eig(qd);
    check(eig.eigenvalues().minCoeff() > 0, "stable fixture covariance is positive definite");
}
void test_scalar_stable_reference() {
    Matrix a = Matrix::Constant(1, 1, -2.0), b = Matrix::Constant(1, 1, 3.0);
    const auto plant = model(a, b);
    const double t = 0.25;
    const Matrix noise = discretize_process_noise_covariance(plant, Matrix::Constant(1, 1, 2.0), t);
    near(noise(0, 0), 0.5 * (1.0 - std::exp(-1.0)), 1e-14,
         "scalar stable process-noise covariance reference");
    ContinuousQuadraticCost cost;
    cost.Q = Matrix::Constant(1, 1, 4.0);
    cost.N = Matrix::Constant(1, 1, 1.0);
    cost.R = Matrix::Constant(1, 1, 3.0);
    const auto d = discretize_quadratic_cost(plant, cost, t);
    near(d.Q(0, 0), 1.0 - std::exp(-1.0), 1e-14, "scalar stable Qd reference");
    near(d.N(0, 0), 2.0 - 3.5 * std::exp(-0.5) + 1.5 * std::exp(-1.0), 1e-14,
         "scalar stable Nd reference");
    near(d.R(0, 0), -4.5 + 10.5 * std::exp(-0.5) - 2.25 * std::exp(-1.0), 1e-14,
         "scalar stable Rd reference");
}
void test_nondiagonal_quadrature_references() {
    Matrix a(2, 2);
    a << -0.8, 0.25, -0.1, -1.1;
    Matrix b(2, 1);
    b << 0.3, 1.0;
    const auto plant = model(a, b);
    const double t = 0.35;
    Matrix s(2, 2);
    s << 1.2, 0.15, 0.15, 0.7;
    const Matrix qd = discretize_process_noise_covariance(plant, s, t);
    matrix_near(qd, simpson_covariance(a, s, t, 2000), 2e-12,
                "Process covariance against independent Simpson quadrature");

    ContinuousQuadraticCost cost;
    cost.Q.resize(2, 2);
    cost.Q << 2.0, 0.2, 0.2, 1.0;
    cost.N.resize(2, 1);
    cost.N << 0.1, -0.08;
    cost.R = Matrix::Constant(1, 1, 1.5);
    Matrix w = Matrix::Zero(3, 3);
    w.topLeftCorner(2, 2) = cost.Q;
    w.topRightCorner(2, 1) = cost.N;
    w.bottomLeftCorner(1, 2) = cost.N.transpose();
    w(2, 2) = cost.R(0, 0);
    const auto discrete = discretize_quadratic_cost(plant, cost, t);
    const Matrix ref = simpson_cost(a, b, w, t, 2000);
    matrix_near(discrete.Q, ref.topLeftCorner(2, 2), 2e-12, "Qd against independent quadrature");
    matrix_near(discrete.N, ref.topRightCorner(2, 1), 2e-12, "Nd against independent quadrature");
    matrix_near(discrete.R, ref.bottomRightCorner(1, 1), 2e-12,
                "Rd against independent quadrature");
    check(discrete.N.norm() > cost.N.norm() * t,
          "dynamics create an additional held-input cross term");
}
void test_stiff_and_scaled_integrals() {
    Matrix A(2, 2);
    A << -50, 49, 49, -50;
    const auto plant = model(A, Matrix::Zero(2, 0));
    const Matrix I = Matrix::Identity(2, 2);
    const double slow = -0.5 * std::expm1(-2.0);
    const double fast = -std::expm1(-198.0) / 198.0;
    Matrix expected(2, 2);
    expected << (slow + fast) / 2, (slow - fast) / 2, (slow - fast) / 2, (slow + fast) / 2;
    matrix_near(discretize_process_noise_covariance(plant, I, 1.0), expected, 3e-13,
                "Stiff covariance against closed-form eigencoordinates");
    const auto equivalent_cost =
        discretize_quadratic_cost(plant, {I, Matrix::Zero(2, 0), Matrix::Zero(0, 0)}, 1.0);
    matrix_near(equivalent_cost.Q, expected, 3e-13,
                "Stiff state cost against closed-form eigencoordinates");

    const auto static_plant = model(Matrix::Zero(1, 1), Matrix::Zero(1, 0));
    const Matrix density = Matrix::Constant(1, 1, 1e-12);
    near(discretize_process_noise_covariance(static_plant, density, 0.5)(0, 0), 5e-13, 1e-26,
         "Small positive scalar covariance");
    near(discretize_process_noise_covariance(static_plant, Matrix::Zero(1, 1), 0.5)(0, 0), 0, 0,
         "Exact zero scalar covariance");
    throws_invalid([&] { (void)discretize_process_noise_covariance(static_plant, -density, 1); },
                   "Small negative scalar density rejected");
    throws_invalid(
        [&] {
            (void)discretize_quadratic_cost(static_plant,
                                            {-density, Matrix::Zero(1, 0), Matrix::Zero(0, 0)}, 1);
        },
        "Small negative scalar cost rejected");
}

void test_nonnormal_covariance_moments() {
    Matrix a(2, 2);
    a << -9.0, 80.0, 0.0, -9.0;
    Matrix shear = Matrix::Zero(2, 2);
    shear(0, 1) = 80.0;
    Matrix correlated(2, 2);
    correlated << 1.5, 0.1, 0.1, 2.0;
    Matrix rank_one = Matrix::Zero(2, 2);
    rank_one(1, 1) = 2.0;
    const Matrix no_inputs(2, 0);
    for (const Matrix& weight : {correlated, rank_one}) {
        for (double t : {0.001, 0.8}) {
            double moments[3] = {};
            for (int p = 0; p < 3; ++p) {
                if (t < 0.01) {
                    // Integrate t^p times the exponential's scalar series.
                    double coefficient = 1.0;
                    for (int k = 0; k < 14; ++k) {
                        moments[p] += coefficient / (k + p + 1.0);
                        coefficient *= -18.0 * t / (k + 1.0);
                    }
                    moments[p] *= std::pow(t, p + 1);
                } else {
                    const double decay = std::exp(-18.0 * t);
                    moments[p] = p == 0 ? (1.0 - decay) / 18.0
                                        : (p * moments[p - 1] - std::pow(t, p) * decay) / 18.0;
                }
            }
            // exp(A*t) = exp(-9*t)*(I + t*shear).
            const Matrix expected = moments[0] * weight +
                                    moments[1] * (shear * weight + weight * shear.transpose()) +
                                    moments[2] * shear * weight * shear.transpose();
            for (int exponent : {-900, 0, 900}) {
                const double units = std::scalbn(1.0, exponent);
                const Matrix covariance = discretize_process_noise_covariance(
                    model(units * a, no_inputs), units * weight, t / units);
                matrix_near(covariance, expected, 3e-13 * expected.norm(),
                            "Nonnormal covariance moments under dyadic rescaling");
                check(covariance.isApprox(covariance.transpose(), 0.0) &&
                          covariance(0, 0) > 0.0 &&
                          covariance(0, 0) * covariance(1, 1) >
                              covariance(0, 1) * covariance(1, 0),
                      "Nonnormal covariance must be symmetric and positive definite");
            }
        }
    }
}

void test_uncoupled_scales() {
    // Different physical units may span a larger range than a single
    // normalizing factor can represent. Retain the cross term as well.
    const auto static_model = model(Matrix::Zero(2, 2), Matrix::Zero(2, 0));
    Matrix density(2, 2);
    density << 1e200, -0.5, -0.5, 1e-200;
    const auto covariance = discretize_process_noise_covariance(static_model, density, 0.5);
    near(covariance(0, 0) / 1e200, 0.5, 1e-15, "large independent variance");
    near(covariance(1, 1) / 1e-200, 0.5, 1e-15, "small independent variance");
    near(covariance(0, 1), -0.25, 1e-15, "correlation between scaled coordinates");
    const auto scalar = model(Matrix::Zero(1, 1), Matrix::Zero(1, 1));
    const auto cost = discretize_quadratic_cost(
        scalar, {density.topLeftCorner(1, 1), density.topRightCorner(1, 1),
                 density.bottomRightCorner(1, 1)}, 0.5);
    near(cost.Q(0, 0) / 1e200, 0.5, 1e-15, "scaled state cost");
    near(cost.N(0, 0), -0.25, 1e-15, "scaled cross cost");
    near(cost.R(0, 0) / 1e-200, 0.5, 1e-15, "scaled input cost");

    const auto stable = model(Matrix::Constant(1, 1, -1.7e308), Matrix(1, 0));
    const auto steady =
        discretize_process_noise_covariance(stable, Matrix::Constant(1, 1, 1.7e308), 2.0);
    near(steady(0, 0), 0.5, 1e-14, "finite result despite overflow of diagonal rate sum");
    const auto unstable = model(Matrix::Constant(1, 1, 500.0), Matrix(1, 0));
    const auto finite =
        discretize_process_noise_covariance(unstable, Matrix::Constant(1, 1, 1e-200), 1.0);
    // exp(1000) overflows by itself. Evaluate the equivalent scaled expression.
    const double root = 1e-100 * std::exp(500.0);
    near(finite(0, 0) / (root * root / 1000), 1.0, 1e-14, "representable scaled exponential");
    bool overflow = false;
    try {
        (void)discretize_process_noise_covariance(unstable, Matrix::Ones(1, 1), 1.0);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "unrepresentable integral still fails");
    throws_invalid([&] {
        (void)discretize_process_noise_covariance(
            unstable, Matrix::Constant(1, 1, std::numeric_limits<double>::quiet_NaN()), 1.0);
    }, "nonfinite diagonal density rejected");
}


void test_validation() {
    Matrix a = Matrix::Zero(2, 2), b = Matrix::Ones(2, 1);
    auto plant = model(a, b);
    const double t = 0.1;
    throws_invalid([&] { (void)discretize_process_noise_covariance(plant, Matrix::Zero(1, 1), t); },
                   "noise covariance shape rejected");
    Matrix nonsymmetric = Matrix::Identity(2, 2);
    nonsymmetric(0, 1) = 0.1;
    throws_invalid([&] { (void)discretize_process_noise_covariance(plant, nonsymmetric, t); },
                   "nonsymmetric spectral density rejected");
    Matrix indefinite = Matrix::Identity(2, 2);
    indefinite(0, 0) = -0.1;
    throws_invalid([&] { (void)discretize_process_noise_covariance(plant, indefinite, t); },
                   "indefinite spectral density rejected");
    throws_invalid(
        [&] { (void)discretize_process_noise_covariance(plant, Matrix::Identity(2, 2), 0); },
        "zero sample time rejected for covariance");
    throws_invalid(
        [&] { (void)discretize_process_noise_covariance(plant, Matrix::Identity(2, 2), -t); },
        "negative sample time rejected for covariance");
    throws_invalid(
        [&] {
            (void)discretize_process_noise_covariance(plant, Matrix::Identity(2, 2),
                                                      std::numeric_limits<double>::infinity());
        },
        "nonfinite sample time rejected");

    ContinuousQuadraticCost cost;
    cost.Q = Matrix::Identity(2, 2);
    cost.N = Matrix::Zero(2, 1);
    cost.R = Matrix::Identity(1, 1);
    auto bad = cost;
    bad.Q = Matrix::Identity(1, 1);
    throws_invalid([&] { (void)discretize_quadratic_cost(plant, bad, t); }, "Q shape rejected");
    bad = cost;
    bad.N = Matrix::Zero(1, 1);
    throws_invalid([&] { (void)discretize_quadratic_cost(plant, bad, t); }, "N shape rejected");
    bad = cost;
    bad.R = Matrix::Zero(2, 2);
    throws_invalid([&] { (void)discretize_quadratic_cost(plant, bad, t); }, "R shape rejected");
    bad = cost;
    bad.Q(0, 1) = 0.2;
    throws_invalid([&] { (void)discretize_quadratic_cost(plant, bad, t); },
                   "nonsymmetric cost matrix rejected");
    bad = cost;
    bad.Q(0, 0) = -1;
    throws_invalid([&] { (void)discretize_quadratic_cost(plant, bad, t); },
                   "indefinite Q rejected");
    bad = cost;
    bad.Q(0, 0) = 1e12;
    bad.N(1, 0) = 2.0;
    throws_invalid([&] { (void)discretize_quadratic_cost(plant, bad, t); },
                   "Large unrelated cost cannot mask negative curvature");
    Matrix zero_diagonal(2, 2);
    zero_diagonal << 1e12, 1, 1, 0;
    throws_invalid([&] { (void)discretize_process_noise_covariance(plant, zero_diagonal, t); },
                   "Deterministic state requires zero cross-covariance");
    bad = cost;
    bad.N.setConstant(10.0);
    throws_invalid([&] { (void)discretize_quadratic_cost(plant, bad, t); },
                   "indefinite full quadratic cost rejected");
    throws_invalid([&] { (void)discretize_quadratic_cost(plant, cost, 0); },
                   "zero sample time rejected for cost");
}
} // namespace
int main() {
    try {
        test_integrator_moments();
        test_stable_noise_covariance();
        test_scalar_stable_reference();
        test_nondiagonal_quadrature_references();
        test_stiff_and_scaled_integrals();
        test_nonnormal_covariance_moments();
        test_uncoupled_scales();
        test_validation();
    } catch (const std::exception& e) {
        std::cerr << "discretization test failure: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

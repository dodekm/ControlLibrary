#include <control_library/analysis.hpp>
#include <control_library/model_reduction.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x))                                                                                  \
            throw std::runtime_error("check failed: " #x);                                         \
    } while (false)

namespace {
using namespace control_library;

template <class Exception, class F> void expect_exception(F f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected model reduction exception");
}

void analytic_mimo() {
    // Independent diagonal-channel oracle in nonorthogonal state coordinates.
    // Extra ports exercise the initial compression of wide B and tall C.
    Matrix t(3, 3), ti(3, 3);
    t << 1, 1, 0, 0, 1, 1, 0, 0, 1;
    ti << 1, -1, 1, 0, 1, -1, 0, 0, 1;
    const Vector poles = (Vector(3) << 0.5, -0.25, 0.75).finished();
    Matrix b = Matrix::Zero(3, 4), c = Matrix::Zero(4, 3);
    b.diagonal() << 1.0, 0.5, 0.25;
    c.diagonal() << 3.0, 2.0, 0.25;
    const DiscreteStateSpace m{t * poles.asDiagonal() * ti, t * b, c * ti,
                               Matrix::Constant(4, 4, 0.125), 0.02};
    const Vector geom = (1.0 - poles.array().square()).inverse();
    const Matrix p = t * (b.diagonal().array().square() * geom.array()).matrix().asDiagonal() *
                     t.transpose();
    const Matrix q = ti.transpose() *
                     (c.diagonal().array().square() * geom.array()).matrix().asDiagonal() * ti;
    const auto f = discrete_gramian_factors(m);
    CHECK((f.reachability * f.reachability.transpose() - p).norm() < 1e-12);
    CHECK((f.observability * f.observability.transpose() - q).norm() < 1e-12);
    const Vector exact = (Vector(3) << 4.0, 16.0 / 15.0, 1.0 / 7.0).finished();
    CHECK((discrete_hankel_singular_values(m) - exact).norm() < 1e-12);

    const auto r = balanced_truncation(m, 2);
    validate(r.model);
    CHECK(r.model.D == m.D && r.model.sample_time == m.sample_time);
    CHECK(r.numerical_rank == 3 && (r.hankel_singular_values - exact).norm() < 1e-12);
    CHECK(std::abs(r.error_bound - 2.0 / 7.0) < 1e-12);
    CHECK((r.project * r.lift - Matrix::Identity(2, 2)).norm() < 1e-12);
    const Matrix retained = exact.head(2).asDiagonal();
    CHECK((r.project * p * r.project.transpose() - retained).norm() < 1e-11);
    CHECK((r.lift.transpose() * q * r.lift - retained).norm() < 1e-11);
    const auto full = balanced_truncation(m, 3);
    CHECK(full.error_bound == 0.0);
    for (int j = 0; j <= 32; ++j) {
        const double w = (j / 32.0) * std::acos(-1.0) / m.sample_time;
        const Complex z = std::exp(Complex(0.0, w * m.sample_time));
        ComplexMatrix exact_error = ComplexMatrix::Zero(4, 4);
        exact_error(2, 2) = 0.0625 / (z - 0.75);
        const ComplexMatrix original = frequency_response(m, w);
        CHECK((original - frequency_response(r.model, w) - exact_error).norm() < 1e-11);
        CHECK((original - frequency_response(full.model, w)).norm() < 1e-11);
    }
}

void finite_impulse() {
    // Strictly proper response z^-1 + z^-2: Hankel [[1,1],[1,0]].
    // Dominant singular value phi; the reduced pole and residue follow by
    // projecting onto the dominant eigenvector of H^T H in reachable coordinates.
    DiscreteStateSpace m{Matrix::Zero(2, 2), Matrix::Zero(2, 1), Matrix::Ones(1, 2),
                         Matrix::Zero(1, 1), 0.25};
    m.A(0, 1) = 1.0;
    m.B(1, 0) = 1.0;
    const auto r = balanced_truncation(m, 1);
    const double phi = (1.0 + std::sqrt(5.0)) / 2.0;
    CHECK(std::abs(r.hankel_singular_values(0) - phi) < 1e-13);
    CHECK(std::abs(r.error_bound - 2.0 / phi) < 1e-13);
    CHECK(std::abs(r.model.A(0, 0) - 1.0 / std::sqrt(5.0)) < 1e-13);
    CHECK(std::abs(r.model.C(0, 0) * r.model.B(0, 0) - (1.0 + phi) / std::sqrt(5.0)) < 1e-13);
    m.B *= 1e160;
    m.C *= 1e-160;
    const auto scaled = balanced_truncation(m, 1);
    CHECK((scaled.hankel_singular_values - r.hankel_singular_values).norm() < 1e-13);
    CHECK((scaled.model.A - r.model.A).norm() < 1e-13);
}

void singular_directions() {
    DiscreteStateSpace m{Matrix::Zero(3, 3), Matrix::Ones(3, 1), Matrix::Ones(1, 3),
                         Matrix::Zero(1, 1), 0.1};
    m.A.diagonal() << 0.25, 0.5, 0.75;
    m.B(1, 0) = m.C(0, 2) = 0.0;
    const auto r = balanced_truncation(m, 1);
    CHECK(r.numerical_rank == 1 && r.error_bound < 1e-12);
    CHECK(std::abs(r.model.A(0, 0) - 0.25) < 1e-12);
    CHECK((frequency_response(m, 0.5) - frequency_response(r.model, 0.5)).norm() < 1e-12);
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 2); });
    m.B = Matrix(3, 0);
    m.D = Matrix(1, 0);
    CHECK(discrete_hankel_singular_values(m).isZero());
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 1); });
    m.C = Matrix(0, 3);
    m.D = Matrix(0, 0);
    CHECK(discrete_hankel_singular_values(m).isZero());
    for (double pole : {1.0, -1.0, 1.01}) {
        m.A(1, 1) = pole;
        expect_exception<std::runtime_error>([&] { discrete_hankel_singular_values(m); });
    }
}

void unequal_root_widths_at_finite_decay() {
    constexpr Eigen::Index n = 5;
    DiscreteStateSpace model{Matrix::Zero(n, n), Matrix(n, 1), Matrix(2, n),
                             Matrix::Zero(2, 1), 0.1};
    model.A(0, 1) = 1.0;
    model.A(1, 2) = -2.0;
    model.B << 0.75, -0.5, 1.25, 0.25, -0.375;
    model.C << 0.5, 0.25, 0.75, -1.0, 0.375,
               0.25, -0.5, 1.25, 0.5, -0.125;

    // A^3 vanishes. At the second doubling the reachability factor still
    // fits in four columns, while the eight observability columns need QR.
    Matrix power = Matrix::Identity(n, n);
    Matrix reach = Matrix::Zero(n, n), observe = reach;
    for (int k = 0; k < 3; ++k) {
        const Matrix reachable = power * model.B;
        const Matrix observable = model.C * power;
        reach += reachable * reachable.transpose();
        observe += observable.transpose() * observable;
        power = (power * model.A).eval();
    }

    const auto factors = discrete_gramian_factors(model);
    CHECK(factors.reachability.rows() == n && factors.reachability.cols() == n);
    CHECK(factors.observability.rows() == n && factors.observability.cols() == n);
    CHECK((factors.reachability * factors.reachability.transpose() - reach).norm() < 1e-12);
    CHECK((factors.observability * factors.observability.transpose() - observe).norm() < 1e-12);

    model.C.resize(0, n);
    model.D.resize(0, 1);
    const auto no_sensors = discrete_gramian_factors(model);
    CHECK(no_sensors.observability.rows() == n && no_sensors.observability.cols() == n);
    CHECK(no_sensors.observability.isZero(0.0));
    CHECK((no_sensors.reachability * no_sensors.reachability.transpose() - reach).norm() < 1e-12);
}

void dense_square_initial_roots() {
    // Square input and output roots bypass initial QR. For A = I/2,
    // both exact Gramians are 4/3 times the initial outer products.
    Matrix B(3, 3), C(3, 3);
    B << 1.0, -0.5, 0.25, 0.75, 0.5, -0.125, -0.25, 0.375, 0.125;
    C << 0.375, 0.25, -0.125, -0.5, 1.0, 0.25, 0.125, -0.75, 0.5;
    const DiscreteStateSpace model{0.5 * Matrix::Identity(3, 3), B, C, Matrix::Zero(3, 3), 0.125};
    const auto factors = discrete_gramian_factors(model);
    const Matrix reach = (4.0 / 3.0) * (B * B.transpose());
    const Matrix observe = (4.0 / 3.0) * (C.transpose() * C);
    CHECK((factors.reachability * factors.reachability.transpose() - reach).norm() < 1e-12);
    CHECK((factors.observability * factors.observability.transpose() - observe).norm() < 1e-12);
}

void edge_cases() {
    const Matrix identity = Matrix::Identity(2, 2);
    DiscreteStateSpace m{0.5 * identity, identity, identity, Matrix::Zero(2, 2), 0.5};
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 0); });
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 3); });
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 1); });
    CHECK(balanced_truncation(m, 2).numerical_rank == 2);
    m.A(0, 0) = 0.99999;
    const auto near = balanced_truncation(m, 1);
    CHECK(std::abs(near.hankel_singular_values(0) * (1.0 - 0.99999 * 0.99999) - 1.0) < 1e-10);
    m.sample_time = 0.0;
    expect_exception<std::invalid_argument>([&] { discrete_gramian_factors(m); });
    m.sample_time = 1.0;
    m.C(1, 1) = std::numeric_limits<double>::quiet_NaN();
    expect_exception<std::invalid_argument>([&] { discrete_gramian_factors(m); });
    m.B = m.C = 1e200 * identity;
    expect_exception<std::runtime_error>([&] { discrete_hankel_singular_values(m); });
}
} // namespace

int main() {
    analytic_mimo();
    finite_impulse();
    singular_directions();
    unequal_root_widths_at_finite_decay();
    dense_square_initial_roots();
    edge_cases();
}

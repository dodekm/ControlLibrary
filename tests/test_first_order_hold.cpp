#include <control_library/first_order_hold.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
using Eigen::Index;
void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

void matrix_near(const Matrix& actual, const Matrix& expected, double tolerance,
                 const char* message) {
    check(actual.rows() == expected.rows() && actual.cols() == expected.cols() &&
              actual.allFinite() && (actual - expected).stableNorm() <= tolerance, message);
}

ContinuousStateSpace model(const Matrix& a, const Matrix& b) {
    return {a, b, Matrix(0, a.rows()), Matrix(0, b.cols())};
}

void scalar_and_double_integrator() {
    ContinuousStateSpace integrator{Matrix::Zero(1, 1), Matrix::Constant(1, 1, 3.0),
                                    Matrix::Constant(1, 1, 2.0), Matrix::Constant(1, 1, -0.5)};
    const auto ramp = discretize_foh(integrator, 0.25);
    near(ramp.A(0, 0), 1.0, 0.0, "Integrator Phi");
    near(ramp.B_start(0, 0), 0.375, 0.0, "Integrator start weight");
    near(ramp.B_end(0, 0), 0.375, 0.0, "Integrator end weight");
    check(ramp.C == integrator.C && ramp.D == integrator.D && ramp.sample_time == 0.25,
          "Point output map and knot interval are unchanged");

    integrator.A(0, 0) = -2.0;
    const auto stable = discretize_foh(integrator, 0.25);
    // Closed integrals, rounded from an independent high-precision reference.
    near(stable.A(0, 0), 0.6065306597126334, 2e-15, "Stable scalar transition");
    near(stable.B_start(0, 0), 3.0 * 0.09020401043104986, 2e-15, "Stable scalar ramp start");
    near(stable.B_end(0, 0), 3.0 * 0.10653065971263342, 2e-15, "Stable scalar ramp end");
    integrator.A(0, 0) = 2.0;
    integrator.B(0, 0) = -3.0;
    const auto growing = discretize_foh(integrator, 0.25);
    near(growing.A(0, 0), 1.6487212707001282, 2e-15, "Growing scalar transition");
    near(growing.B_start(0, 0), -0.5269180939498078, 2e-15, "Growing scalar start");
    near(growing.B_end(0, 0), -0.4461638121003844, 2e-15, "Growing scalar end");

    Matrix a = Matrix::Zero(2, 2), b = Matrix::Zero(2, 1);
    a(0, 1) = b(1, 0) = 1.0;
    const auto plant = model(a, b);
    const double t = 0.5;
    const auto foh = discretize_foh(plant, t);
    Matrix expected_a = Matrix::Identity(2, 2);
    expected_a(0, 1) = t;
    matrix_near(foh.A, expected_a, 1e-15, "Double integrator transition");
    matrix_near(foh.B_start, (Vector(2) << t * t / 3.0, t / 2.0).finished(), 1e-15,
                "Double integrator start ramp moments");
    matrix_near(foh.B_end, (Vector(2) << t * t / 6.0, t / 2.0).finished(), 1e-15,
                "Double integrator end ramp moments");
    const auto zoh = discretize_zoh(plant, t);
    matrix_near(foh.B_start + foh.B_end, zoh.B, 1e-15, "Constant input recovers ZOH");

    // Integrate an actual ramp split at a non-midpoint knot. The intermediate
    // input is on the original straight line, not a held constant.
    const Vector x = (Vector(2) << 0.3, -0.4).finished();
    const Vector u0 = Vector::Constant(1, -0.75), u1 = Vector::Constant(1, 1.25);
    const double fraction = 0.3;
    const Vector um = (1.0 - fraction) * u0 + fraction * u1;
    const auto f = discretize_foh(plant, fraction * t);
    const auto g = discretize_foh(plant, (1.0 - fraction) * t);
    const Vector at_mid = f.A * x + f.B_start * u0 + f.B_end * um;
    const Vector split = g.A * at_mid + g.B_start * um + g.B_end * u1;
    const Vector whole = foh.A * x + foh.B_start * u0 + foh.B_end * u1;
    matrix_near(split, whole, 2e-15, "Unequal intervals compose exactly along the same ramp");

    // A long nilpotent chain has small but nonzero moments in deep states.
    // In particular, a global Taylor cutoff must not erase the first state.
    constexpr Index n = 20;
    Matrix chain = Matrix::Zero(n, n), input = Matrix::Zero(n, 1);
    chain.diagonal(1).setOnes();
    input(n - 1, 0) = 1.0;
    const auto long_chain = discretize_foh(model(chain, input), 0.25);
    double power = 0.25;
    for (Index k = 0; k < n; ++k) {
        near(long_chain.B_start(n - 1 - k, 0) / (power / (k + 2.0)), 1.0, 2e-14,
             "Reachability chain preserves a small start moment");
        near(long_chain.B_end(n - 1 - k, 0) / (power / ((k + 1.0) * (k + 2.0))), 1.0, 2e-14,
             "Reachability chain preserves a small end moment");
        power *= 0.25 / (k + 1.0);
    }
}

void dense_modal_reference() {
    Matrix u(2, 2), b(2, 2), rates = Matrix::Zero(2, 2);
    u << 0.6, -0.8, 0.8, 0.6;
    b << 1.0, 0.3, -0.4, 2.0;
    rates.diagonal() << -1.0 / 256.0, -1024.0;
    const auto plant = model(u * rates * u.transpose(), u * b);
    const auto result = discretize_foh(plant, 1.0);
    // Closed modal integrals, evaluated independently to 80 decimal digits.
    const Vector s0 = (Vector(2) << 0.4986998220300938, 9.5367431640625e-7).finished();
    const Vector s1 = (Vector(2) << 0.4993495936198288, 0.0009756088256835938).finished();
    const Vector ph = (Vector(2) << 0.9961013694701175, 0.0).finished();
    matrix_near(u.transpose() * result.A * u, ph.asDiagonal().toDenseMatrix(), 5e-12,
                "Dense rotated stiff transition");
    const Matrix projected_start = u.transpose() * result.B_start;
    const Matrix projected_end = u.transpose() * result.B_end;
    const Matrix expect_start = s0.asDiagonal() * b, expect_end = s1.asDiagonal() * b;
    matrix_near(projected_start.row(0), expect_start.row(0), 5e-12, "Slow start moments");
    matrix_near(projected_end.row(0), expect_end.row(0), 5e-12, "Slow end moments");
    matrix_near(projected_start.row(1), expect_start.row(1), 5e-14, "Small stiff start moments");
    matrix_near(projected_end.row(1), expect_end.row(1), 5e-14, "Small stiff end moments");

    // Two distant dynamical blocks share the same two input knots. The fast
    // block must not force a damaging short timestep onto the slow state.
    const double h = 0x1p60;
    Matrix a = Matrix::Zero(3, 3), input = Matrix::Zero(3, 3);
    a.diagonal() << -h, -1.0, -h;
    a(0, 2) = h;
    input.diagonal() << h, 1.0, h;
    const auto separate = discretize_foh(model(a, input), 1.0);
    near(separate.A(1, 1), std::exp(-1.0), 1e-14, "Independent slow transition");
    near(separate.B_start(1, 1), 1.0 - 2.0 * std::exp(-1.0), 1e-14,
         "Independent slow start ramp");
    near(separate.B_end(1, 1), std::exp(-1.0), 1e-14, "Independent slow end ramp");
    near(separate.B_start(0, 0) * h, 1.0, 1e-12, "Fast Jordan start diagonal");
    near(separate.B_start(0, 2) * h, 2.0, 1e-12, "Fast Jordan small start off-diagonal");
    near(separate.B_start(2, 2) * h, 1.0, 1e-12, "Fast Jordan second diagonal");
    near(separate.B_end(0, 2), 1.0, 1e-12, "Fast Jordan end off-diagonal");
}

void wide_coupled_input_bands() {
    // For A^2=0, Phi=I+TA, G0=T B/2+T^2 AB/3, and G1=T B/2+T^2 AB/6.
    const auto check_ramp = [](const Matrix& a, const Matrix& b, double t) {
        const Matrix transition = Matrix::Identity(a.rows(), a.cols()) + t * a;
        const Matrix start = (t / 2.0) * b + (t * t / 3.0) * (a * b);
        const Matrix end = (t / 2.0) * b + (t * t / 6.0) * (a * b);
        const auto result = discretize_foh(model(a, b), t);
        check(result.A == transition && result.B_start.rows() == b.rows() &&
                  result.B_start.cols() == b.cols() && result.B_end.rows() == b.rows() &&
                  result.B_end.cols() == b.cols() && result.sample_time == t,
              "Numerical bands preserve the original transition and input ports");
        const auto relative = [](const Matrix& actual, const Matrix& expected) {
            for (Index i = 0; i < actual.size(); ++i) {
                const double e = expected.data()[i], v = actual.data()[i];
                if (e == 0.0 || std::abs(e) < std::numeric_limits<double>::min())
                    check(v == e, "FOH retains zero and subnormal physical weights");
                else
                    near(v / e, 1.0, 2e-14, "FOH wide-column physical moment");
            }
        };
        relative(result.B_start, start);
        relative(result.B_end, end);
    };
    Matrix a = Matrix::Zero(2, 2), b(2, 1);
    a(0, 1) = 1.0;
    b << 0x1p1000, 0x1p-1000;
    check_ramp(a, b, 1.0);
    b << -0x1p1000, 0x1p-1000;
    check_ramp(a, b, 1.0);
    b << 0x1p1000, 0x1p-1073;
    check_ramp(a, b, 1.0);

    Matrix a3 = Matrix::Zero(3, 3), b3 = Matrix::Zero(3, 3);
    a3(0, 1) = 1.0;
    a3(2, 1) = -2.0;
    b3.col(0) << 0x1p1000, 0x1p-1000, 0.0;
    b3.col(1) << -0x1p-900, -0x1p900, 0.0;
    check_ramp(a3, b3, 0.5); // Third port is identically zero.

    Matrix a4 = Matrix::Zero(4, 4), b4(4, 1);
    a4(0, 1) = a4(0, 2) = a4(0, 3) = 1.0;
    b4 << 0x1p1000, 0x1p100, 0x1p-500, 0x1p-1000;
    check_ramp(a4, b4, 0.25);

    b << std::numeric_limits<double>::max(), 0x1p-1000;
    bool overflow = false;
    try {
        (void)discretize_foh(model(a, b), 4.0);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "Band expansion does not silently saturate a genuinely overflowing weight");
}

void extreme_range_and_validation() {
    const auto scalar = [](double a, double b, double t) {
        return discretize_foh(model(Matrix::Constant(1, 1, a), Matrix::Constant(1, 1, b)), t);
    };
    // B*T overflows, while each of the two exact integrator coefficients fits.
    const auto integral = scalar(0.0, 2.0, 0x1p1023);
    check(integral.A(0, 0) == 1.0 && integral.B_start(0, 0) == 0x1p1023 &&
              integral.B_end(0, 0) == 0x1p1023, "Preserve two representable integrator weights");
    // An exponent at the upper end of the range still has finite transition
    // and weights. Computing exp(z)*z directly would overflow.
    const auto growing = scalar(709.0, 0x1p-1000, 1.0);
    near(growing.A(0, 0) / 8.218407461554972e307, 1.0, 2e-15, "Large finite growing transition");
    near(growing.B_start(0, 0) / 10802.711870193005, 1.0, 2e-14, "Large exponent start weight");
    near(growing.B_end(0, 0) / 15.258067613266956, 1.0, 2e-14, "Large exponent end weight");
    const auto tiny_rate = scalar(0x1p-1000, 0x1p1000, 0x1p-1000);
    check(tiny_rate.A(0, 0) == 1.0 && tiny_rate.B_start(0, 0) == 0.5 &&
              tiny_rate.B_end(0, 0) == 0.5, "Underflowing dimensionless rate has integrator limit");
    // A*T overflows negatively and the start weight is very small but finite.
    const auto stiff = scalar(-0x1p700, 0x1p1000, 0x1p400);
    check(stiff.A(0, 0) == 0.0 && stiff.B_start(0, 0) == 0x1p-800 &&
              stiff.B_end(0, 0) == 0x1p300, "Extreme stable scalar ramp weights");

    // The corresponding coupled Jordan block needs more than a thousand
    // dyadic doublings. Its two average moments occupy vastly different
    // exponents; independent scaled storage preserves both physical outputs.
    Matrix a = -0x1p700 * Matrix::Identity(2, 2);
    a(0, 1) = 0x1p700;
    const auto jordan = discretize_foh(model(a, 0x1p1000 * Matrix::Identity(2, 2)), 0x1p400);
    check(jordan.A.isZero(0.0), "Extreme Jordan transition decays");
    Matrix expected0(2, 2), expected1(2, 2);
    expected0 << 1., 2., 0., 1.;
    expected1 << 1., 1., 0., 1.;
    matrix_near(jordan.B_start / 0x1p-800, expected0, 2e-12, "Extreme Jordan start weight");
    matrix_near(jordan.B_end / 0x1p300, expected1, 2e-12, "Extreme Jordan end weight");

    const auto no_input = discretize_foh(model(a, Matrix(2, 0)), 0x1p-700);
    check(no_input.B_start.rows() == 2 && no_input.B_start.cols() == 0 &&
              no_input.B_end.rows() == 2 && no_input.B_end.cols() == 0, "Empty input ports");
    Matrix exact(2, 2);
    exact << 1., 1., 0., 1.;
    matrix_near(no_input.A, std::exp(-1.0) * exact, 2e-14, "No-input Jordan transition");

    bool overflow = false;
    try {
        (void)scalar(1000.0, 1.0, 1.0);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "Unrepresentable transition is rejected");
    overflow = false;
    try {
        (void)scalar(0.0, std::numeric_limits<double>::max(), 4.0);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "Unrepresentable final ramp coefficient is rejected");
    for (const double t : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
        bool invalid = false;
        try {
            (void)scalar(0.0, 1.0, t);
        } catch (const std::invalid_argument&) {
            invalid = true;
        }
        check(invalid, "Invalid knot interval rejected");
    }
}
} // namespace

int main() {
    scalar_and_double_integrator();
    dense_modal_reference();
    extreme_range_and_validation();
    wide_coupled_input_bands();
}

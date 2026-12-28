#include <control_library/frequency_robustness.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
constexpr double pi = 3.14159265358979323846;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

template <class Function> void rejects(Function call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid_argument");
}

ComplexMatrix scalar(Complex value) {
    ComplexMatrix result(1, 1);
    result(0, 0) = value;
    return result;
}

void continuous() {
    ContinuousStateSpace loop{Matrix::Constant(1, 1, -1), Matrix::Ones(1, 1),
                              Matrix::Constant(1, 1, 2), Matrix::Zero(1, 1)};
    Vector grid(4);
    grid << 0, 0.5, 2, 10;
    const auto result = analyze_frequency_robustness(loop, grid);
    for (Eigen::Index k = 0; k < grid.size(); ++k) {
        const double w = grid(k);
        const auto& p = result.points[static_cast<std::size_t>(k)];
        near(p.return_difference_min, std::sqrt((9 + w * w) / (1 + w * w)), 2e-14,
             "Continuous return difference");
        near(p.sensitivity_max, std::sqrt((1 + w * w) / (9 + w * w)), 2e-14,
             "Continuous sensitivity");
        near(p.complementary_sensitivity_max, 2 / std::sqrt(9 + w * w), 2e-14,
             "Continuous complementary sensitivity");
    }
    check(result.gain_crossovers.size() == 1 && result.phase_crossovers.empty(),
          "One gain crossing and no phase crossing");
    near(result.peak_sensitivity, std::sqrt(101.0 / 109), 2e-14, "Sampled peak");
    near(result.peak_complementary_sensitivity, 2.0 / 3, 2e-14, "Sampled T peak");
}

void discrete() {
    DiscreteStateSpace loop{Matrix::Constant(1, 1, 0.5), Matrix::Ones(1, 1),
                            Matrix::Ones(1, 1), Matrix::Zero(1, 1), 0.2};
    Vector grid(3);
    grid << 0, pi / 0.4, pi / 0.2;
    const auto result = analyze_frequency_robustness(loop, grid);
    for (Eigen::Index k = 0; k < grid.size(); ++k) {
        const Complex z = std::polar(1.0, grid(k) * loop.sample_time);
        const Complex l = 1.0 / (z - 0.5);
        const auto& p = result.points[static_cast<std::size_t>(k)];
        near(p.sensitivity_max, std::abs(1.0 / (1.0 + l)), 2e-14, "Discrete sensitivity");
        near(p.complementary_sensitivity_max, std::abs(l / (1.0 + l)), 2e-14,
             "Discrete complementary sensitivity");
    }
    grid(2) += 0.01;
    rejects([&] { analyze_frequency_robustness(loop, grid); });
}

void mimo() {
    Vector grid(1);
    grid << 1;
    ComplexMatrix l = ComplexMatrix::Zero(2, 2);
    for (double a : {1.0, 10.0, 100.0}) {
        l(0, 1) = a;
        const auto result = analyze_frequency_robustness(grid, {l});
        const auto& p = result.points.front();
        const double largest = (std::sqrt(a * a + 4) + a) / 2;
        near(p.return_difference_min, 1 / largest, 1e-12, "Non-normal minimum");
        near(p.sensitivity_max, largest, 1e-10, "Non-normal sensitivity");
        near(p.complementary_sensitivity_max, a, 1e-12, "Non-normal complementary sensitivity");
        check(result.gain_crossovers.empty() && result.phase_crossovers.empty(),
              "MIMO has no scalar margins");
    }
    ComplexMatrix singular_loop = ComplexMatrix::Zero(2, 2);
    singular_loop(1, 1) = -1;
    const auto singular = analyze_frequency_robustness(grid, {singular_loop});
    check(singular.points[0].singular && std::isinf(singular.peak_sensitivity),
          "Rank-deficient MIMO return difference");
    // A unitary change of channel coordinates preserves singular values.
    ComplexMatrix u(2, 2);
    u << 1, Complex(0, 1), Complex(0, 1), 1;
    u /= std::sqrt(2.0);
    const ComplexMatrix rotated = u * l * u.adjoint();
    const auto r = analyze_frequency_robustness(grid, {rotated});
    near(r.peak_complementary_sensitivity, 100, 1e-10, "Unitary coordinate invariance");
}

void crossings_and_singular() {
    Vector grid(2);
    grid << 1, 3;
    const auto result = analyze_frequency_robustness(
        grid, {scalar(std::polar(2.0, -5 * pi / 6)), scalar(std::polar(0.5, -7 * pi / 6))});
    check(result.gain_crossovers.size() == 1 && result.phase_crossovers.size() == 1,
          "Interpolated crossings");
    near(result.gain_crossovers[0].angular_frequency, 7.0 / 3, 1e-14, "Gain crossover");
    near(result.gain_crossovers[0].margin, -pi / 18, 1e-14, "Phase margin");
    near(result.phase_crossovers[0].angular_frequency, 2, 1e-14, "Phase crossover");
    near(result.phase_crossovers[0].margin, 0.8, 1e-14, "Gain margin factor");
    const auto singular = analyze_frequency_robustness(grid, {scalar(-1), scalar(0)});
    check(singular.points[0].singular && std::isinf(singular.peak_sensitivity) &&
              std::isinf(singular.peak_complementary_sensitivity),
          "Singular return difference is explicit");
    near(singular.minimum_return_difference, 0, 0, "Zero return difference");
    const auto flat = analyze_frequency_robustness(grid, {scalar(1), scalar(1)});
    check(flat.gain_crossovers.empty() && flat.phase_crossovers.empty(), "Flat level is ambiguous");
    const auto no_crossing = analyze_frequency_robustness(grid, {scalar(0.1), scalar(0.2)});
    check(no_crossing.gain_crossovers.empty() && no_crossing.phase_crossovers.empty(),
          "No crossover on sampled grid");
    Vector longer_grid(5);
    longer_grid << 0, 1, 2, 3, 4;
    const auto multiple = analyze_frequency_robustness(
        longer_grid, {scalar(0.5), scalar(2), scalar(1), scalar(0.5), scalar(2)});
    check(multiple.gain_crossovers.size() == 3, "Multiple crossings and exact sample");
    near(multiple.gain_crossovers[1].angular_frequency, 2, 0, "Exact crossover is unique");
    const auto near_singular = analyze_frequency_robustness(grid, {scalar(-1 + 1e-12), scalar(0)}, 1e-10);
    check(near_singular.points[0].singular, "User rank tolerance");
}

void validation() {
    Vector grid(2);
    grid << 1, 1;
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1), scalar(2)}); });
    grid(1) = 2;
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1)}); });
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1), ComplexMatrix::Zero(2, 2)}); });
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1), scalar(2)},
                                               std::numeric_limits<double>::quiet_NaN()); });
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1), scalar(Complex(
        std::numeric_limits<double>::infinity(), 0))}); });
}

void all_frequency_certificates() {
    const Matrix unit = Matrix::Ones(1, 1);
    const Matrix zero = Matrix::Zero(1, 1);
    const ContinuousStateSpace continuous_loop{-unit, unit, 2.0 * unit, zero};
    // S=(s+1)/(s+3) has norm 1. T=2/(s+3) has norm 2/3.
    const auto additive = certify_loop_robustness(continuous_loop, unit, 1.5);
    check(additive.complete() && additive.minimum_scaled_eigenvalue > 0.0 &&
              additive.perturbation_radius <= 2.0 / 3.0 && additive.perturbation_radius > 0.66,
          "Continuous storage certifies a nonzero additive loop radius");
    const auto multiplicative = certify_loop_robustness(
        continuous_loop, unit, 0.8, LoopPerturbation::output_multiplicative);
    check(multiplicative.complete() && multiplicative.perturbation_radius > 1.24 &&
              !certify_loop_robustness(continuous_loop, unit, 0.6,
                                      LoopPerturbation::output_multiplicative).complete(),
          "Continuous output-multiplicative certificate uses complementary sensitivity");
    check(!certify_loop_robustness(continuous_loop, unit, 0.9).complete(),
          "A requested bound below the true continuous sensitivity is rejected");

    const DiscreteStateSpace discrete_loop{0.6 * unit, unit, 0.2 * unit, zero, 0.1};
    // S=(z-0.6)/(z-0.4) peaks at z=-1. T peaks at z=1.
    const auto discrete_certificate = certify_loop_robustness(discrete_loop, 0.3 * unit, 1.3);
    check(discrete_certificate.complete() && discrete_certificate.perturbation_radius > 0.76 &&
              !certify_loop_robustness(discrete_loop, 0.3 * unit, 1.1).complete(),
          "Discrete storage uses the one-sample dissipation with the Nyquist endpoint");
    check(certify_loop_robustness(discrete_loop, 0.15 * unit, 0.52,
                                 LoopPerturbation::output_multiplicative).complete(),
          "Discrete complementary sensitivity has a certified multiplier radius");

    const ContinuousStateSpace hidden_unstable{unit, zero, zero, zero};
    check(!certify_loop_robustness(hidden_unstable, unit, 2.0).complete(),
          "A small sampled response cannot mask an unstable realized state");
    const ContinuousStateSpace ill_posed{-unit, unit, unit, -unit};
    check(certify_loop_robustness(ill_posed, unit, 2.0).perturbation_radius == 0.0,
          "Singular direct return difference gives no certificate");
    rejects([&] { certify_loop_robustness(continuous_loop, Matrix::Identity(2, 2), 1.5); });
}
} // namespace

int main() {
    continuous();
    discrete();
    mimo();
    crossings_and_singular();
    validation();
    all_frequency_certificates();
}


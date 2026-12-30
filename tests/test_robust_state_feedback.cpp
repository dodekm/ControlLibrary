#include <control_library/robust_state_feedback.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

Matrix scalar(double value) {
    return Matrix::Constant(1, 1, value);
}

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        throw std::runtime_error(message);
    }
}

void guaranteed_cost() {
    const RobustLqProblem problem{{{scalar(1.05), scalar(1.)}, {scalar(1.2), scalar(1.)}},
                                  scalar(1.),
                                  scalar(0.5),
                                  Vector::Ones(1)};
    const FeedbackCertificateSeed seed{scalar(1.), scalar(4.)};
    const auto fit = design_robust_lq(problem, seed);
    if (!fit.complete()) {
        throw std::runtime_error(fit.optimization.message);
    }
    // The single worst-vertex optimum is also feasible at the other vertex.
    const double optimum = (1.22 + std::sqrt(1.22 * 1.22 + 2.)) / 2.;
    const double expected_gain = 1.2 * optimum / (0.5 + optimum);
    check(std::abs(fit.gain(0, 0) - expected_gain) < 1e-3 &&
              std::abs(fit.performance_bound - optimum) < 1e-5,
          "Analytical guaranteed-cost optimum");
    const double K = fit.gain(0, 0);
    const double P = fit.storage(0, 0);
    for (double a : {1.05, 1.12, 1.2}) {
        check(P * (1. - (a - K) * (a - K)) - 1. - 0.5 * K * K > 0.,
              "Physical dissipation inequality including an interior vertex mixture");
    }
    check(fit.performance_bound >= P, "Cost epigraph includes the physical storage");
}

void h_infinity() {
    const HInfinityVertex model{scalar(0.7), scalar(1.), scalar(1.),
                                scalar(1.),  scalar(0.), scalar(0.)};
    const FeedbackCertificateSeed seed{scalar(0.3), scalar(2.)};
    const auto fit = design_h_infinity_state_feedback({model}, seed, 3.);
    if (!fit.complete()) {
        throw std::runtime_error(fit.optimization.message);
    }
    const double K = fit.gain(0, 0);
    const double P = fit.storage(0, 0);
    const double closed_loop = 0.7 - K;
    check(std::abs(closed_loop) < 1e-3, "Deadbeat optimal disturbance rejection");
    check(fit.performance_bound > 1. && fit.performance_bound < 1.00001,
          "Norm of the one-step disturbance delay");
    check(fit.performance_bound >= 1. / (1. - std::abs(closed_loop)),
          "Independent worst-frequency check of the induced gain");
    Eigen::Matrix2d dissipation;
    dissipation << P * (1. - closed_loop * closed_loop) - 1., -P * closed_loop, -P * closed_loop,
        fit.performance_bound * fit.performance_bound - P;
    check(Eigen::LLT<Eigen::Matrix2d>(dissipation).info() == Eigen::Success,
          "Original bounded-real dissipation matrix is positive definite");
}

void multidimensional_certificates() {
    constexpr Eigen::Index states = 2;
    Matrix easier_a = Matrix::Zero(states, states);
    Matrix worst_a = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i < states; ++i) {
        easier_a(i, i) = 1.05 + 0.03 * static_cast<double>(i);
        worst_a(i, i) = easier_a(i, i) + 0.05;
    }
    const RobustLqProblem problem{{{easier_a, Matrix::Identity(states, states)},
                                   {worst_a, Matrix::Identity(states, states)}},
                                  Matrix::Identity(states, states),
                                  0.5 * Matrix::Identity(states, states), Vector::Ones(states)};
    const FeedbackCertificateSeed lq_seed{Matrix::Identity(states, states),
                                          4.0 * Matrix::Identity(states, states)};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    const auto lq = design_robust_lq(problem, lq_seed, options);
    check(lq.complete(), "Multidimensional guaranteed-cost design converges");
    double expected_bound = 0.0;
    for (Eigen::Index i = 0; i < states; ++i) {
        const double a = worst_a(i, i);
        const double linear = 0.5 * (1.0 - a * a) - 1.0;
        expected_bound += (-linear + std::sqrt(linear * linear + 2.0)) / 2.0;
    }
    check(std::abs(lq.performance_bound - expected_bound) < 3e-3,
          "Multidimensional robust LQ bound matches the independent Riccati value");
    for (const auto& vertex : problem.vertices) {
        const Matrix loop = vertex.A - vertex.B * lq.gain;
        const Matrix cost = problem.state_cost +
                            lq.gain.transpose() * problem.input_cost * lq.gain;
        const Matrix slack = lq.storage - loop.transpose() * lq.storage * loop - cost;
        const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(slack, Eigen::EigenvaluesOnly);
        check(spectrum.info() == Eigen::Success && spectrum.eigenvalues().minCoeff() > 0.0,
              "Multidimensional guaranteed-cost certificate satisfies each physical inequality");
    }

    HInfinityVertex model;
    model.A = (Matrix(states, states) << 0.6, 0.0, 0.0, 0.65).finished();
    model.B_control = Matrix::Identity(states, states);
    model.B_disturbance = Matrix::Identity(states, states);
    model.C_performance = Matrix::Identity(states, states);
    model.D_control = Matrix::Zero(states, states);
    model.D_disturbance = Matrix::Zero(states, states);
    const FeedbackCertificateSeed hinf_seed{0.3 * Matrix::Identity(states, states),
                                            2.0 * Matrix::Identity(states, states)};
    const auto hinf = design_h_infinity_state_feedback({model}, hinf_seed, 3.0, options);
    check(hinf.complete() && (hinf.gain - model.A).stableNorm() < 1e-2 &&
              std::abs(hinf.performance_bound - 1.0) < 2e-4,
          "Multidimensional H-infinity design matches the deadbeat unit-gain solution");
}

void scaled_cost_epigraph() {
    const Matrix identity = Matrix::Identity(2, 2);
    const Matrix gain = (Matrix(1, 2) << 0.5, -0.25).finished();
    const Matrix b1 = (Matrix(2, 1) << 1.0, 0.0).finished();
    const Matrix b2 = (Matrix(2, 1) << 0.0, 1.0).finished();
    const Matrix f1 = (Matrix(2, 2) << 0.0, 0.5, -0.25, 0.0).finished();
    const Matrix f2 = (Matrix(2, 2) << 0.25, 0.0, 0.25, -0.25).finished();
    RobustLqProblem problem{{{f1 + b1 * gain, b1}, {f2 + b2 * gain, b2}}, identity,
                             scalar(1.0), Vector::Ones(2)};
    const FeedbackCertificateSeed seed{gain, 4.0 * identity};
    const auto ordinary = design_robust_lq(problem, seed);
    check(ordinary.complete() && ordinary.performance_bound > 1.0 &&
              ordinary.performance_bound < 4.0,
          "Coupled reference design has a finite bound and a resolved gap");

    for (const int exponent : {300, 510, 511}) {
        problem.initial_state.setConstant(std::scalbn(1.0, exponent));
        const auto result = design_robust_lq(problem, seed);
        check(result.certified && result.optimization.status == NumericalStatus::tolerance_not_met,
              "Large-state LQ certifies the gain while reporting the unmet physical gap");
        check(result.gain.isApprox(ordinary.gain, 1e-13) &&
                  result.storage.isApprox(ordinary.storage, 1e-13),
              "Normalized LQ retains the reference gain and storage");
        check(result.performance_bound == std::scalbn(ordinary.performance_bound, 2 * exponent) &&
                  result.optimization.objective == result.performance_bound &&
                  result.optimization.solution.tail(1)(0) == result.performance_bound &&
                  result.optimization.barrier_gap_bound ==
                      std::scalbn(ordinary.optimization.barrier_gap_bound, 2 * exponent),
              "LQ bound, objective, decision bound, and gap retain physical units");
        const Matrix cost = problem.state_cost + result.gain.transpose() * result.gain;
        for (const auto& vertex : problem.vertices) {
            const Matrix loop = vertex.A - vertex.B * result.gain;
            const Matrix slack = result.storage - loop.transpose() * result.storage * loop - cost;
            check(Eigen::LLT<Matrix>(slack).info() == Eigen::Success,
                  "Recovered large-state LQ design satisfies physical dissipation");
        }
    }

    problem.initial_state.setConstant(0x1p300);
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = std::scalbn(1e-4, 600);
    const auto loose = design_robust_lq(problem, seed, options);
    check(loose.complete() && loose.optimization.barrier_gap_bound <= options.duality_gap_tolerance,
          "A large physical tolerance can be met by the normalized solve");

    options = {};
    options.max_outer_iterations = 1;
    const auto capped = design_robust_lq(problem, seed, options);
    check(capped.certified && capped.optimization.status == NumericalStatus::max_iterations,
          "Rescaling preserves a certified candidate at the outer iteration limit");

    problem.initial_state.setConstant(0x1p512);
    const auto outside = design_robust_lq(problem, seed);
    check(!outside.certified && outside.optimization.status == NumericalStatus::numerical_failure &&
              std::isinf(outside.performance_bound) && outside.optimization.solution.size() == 0,
          "An unrepresentable output bound does not certify or expose a normalized decision");
}

void rectangular_h_infinity_certificate() {
    HInfinityVertex plant;
    plant.A = (Matrix(2, 2) << 0.25, 0.25, 0.0, 0.25).finished();
    plant.B_control = (Matrix(2, 1) << 1.0, 0.25).finished();
    plant.B_disturbance = (Matrix(2, 1) << 0.25, 0.125).finished();
    plant.C_performance = (Matrix(2, 2) << 0.5, -0.25, -0.125, 0.5).finished();
    plant.D_control = (Matrix(2, 1) << 0.125, -0.125).finished();
    plant.D_disturbance = (Matrix(2, 1) << 0.0625, -0.03125).finished();
    HInfinityVertex second = plant;
    second.A = (Matrix(2, 2) << 0.25, 0.0, -0.125, 0.25).finished();
    const FeedbackCertificateSeed seed{(Matrix(1, 2) << 0.125, -0.25).finished(),
                                        4.0 * Matrix::Identity(2, 2)};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    const auto fit = design_h_infinity_state_feedback({plant, second}, seed, 3.0, options);
    check(fit.complete() && fit.performance_bound < 3.0, "Coupled H-infinity design converges");
    for (const auto& vertex : {plant, second}) {
        Matrix dynamics(2, 3), performance(2, 3);
        dynamics << vertex.A - vertex.B_control * fit.gain, vertex.B_disturbance;
        performance << vertex.C_performance - vertex.D_control * fit.gain, vertex.D_disturbance;
        Matrix slack = -dynamics.transpose() * fit.storage * dynamics -
                       performance.transpose() * performance;
        slack.topLeftCorner(2, 2) += fit.storage;
        slack(2, 2) += fit.performance_bound * fit.performance_bound;
        check(Eigen::LLT<Matrix>(slack).info() == Eigen::Success,
              "Physical bounded-real inequality with both feedthrough matrices");
    }
}

void continuous_guaranteed_cost() {
    const RobustLqProblem problem{{{scalar(0.25), scalar(1)}, {scalar(0.5), scalar(1)}},
                                  scalar(1), scalar(1), Vector::Ones(1)};
    const FeedbackCertificateSeed seed{scalar(2), scalar(4)};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-5;
    const auto fit = design_continuous_robust_lq(problem, seed, options);
    if (!fit.complete()) {
        throw std::runtime_error(fit.optimization.message);
    }

    // At the worst vertex, the scalar CARE is P² - 2aP - 1 = 0. Its
    // controller is also feasible at every vertex with lower drift a.
    const double optimum = 0.5 + std::sqrt(1.25);
    const double gain = fit.gain(0, 0), storage = fit.storage(0, 0);
    check(std::abs(gain - optimum) < 3e-3 &&
              std::abs(fit.performance_bound - optimum) < 2e-5 &&
              fit.performance_bound >= storage,
          "Continuous robust LQ matches the analytical worst-vertex optimum");
    for (double drift : {0.25, 0.375, 0.5}) {
        const double closed_loop = drift - gain;
        const double cost = 1.0 + gain * gain;
        check(closed_loop < 0 && -2.0 * storage * closed_loop - cost > 0 &&
                  fit.performance_bound >= cost / (-2.0 * closed_loop),
              "Continuous LQ verifies Hurwitz dynamics, dissipation and the exact integral");
    }
}

void continuous_h_infinity() {
    const Matrix C = (Matrix(3, 1) << 1, 0, 0).finished();
    const Matrix Du = (Matrix(3, 1) << 0, 1, 0).finished();
    const Matrix Dw = (Matrix(3, 1) << 0, 0, 0.5).finished();
    const std::vector<HInfinityVertex> plants{{scalar(-1), scalar(1), scalar(1), C, Du, Dw},
                                               {scalar(-1.5), scalar(1), scalar(1), C, Du, Dw}};
    const FeedbackCertificateSeed seed{scalar(0.5), scalar(2)};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-5;
    const auto fit = design_continuous_h_infinity_state_feedback(plants, seed, 3.0, options);
    if (!fit.complete()) {
        throw std::runtime_error(fit.optimization.message);
    }

    // At the worst vertex the squared gain is (1 + K²)/(1 + K)² + 1/4,
    // minimized by K=1. The separate output implements direct disturbance feedthrough.
    const double gain = fit.gain(0, 0), storage = fit.storage(0, 0);
    const double gamma = fit.performance_bound;
    check(std::abs(gain - 1.0) < 3e-3 && std::abs(gamma - std::sqrt(0.75)) < 2e-5,
          "Continuous H-infinity matches the analytical worst-vertex induced gain");
    for (double drift : {-1.0, -1.25, -1.5}) {
        const double closed_loop = drift - gain;
        check(closed_loop < 0 &&
                  gamma >= std::sqrt((1 + gain * gain) / (closed_loop * closed_loop) + 0.25),
              "Continuous H-infinity bounds the exact worst-frequency gain at vertex mixtures");
        Eigen::Matrix2d slack;
        slack << -2.0 * storage * closed_loop - 1.0 - gain * gain, -storage, -storage,
            gamma * gamma - 0.25;
        check(Eigen::LLT<Eigen::Matrix2d>(slack).info() == Eigen::Success,
              "Recovered continuous bounded-real slack is positive definite");

        const double decay = std::exp(0.1 * closed_loop);
        const double input_integral = std::expm1(0.1 * closed_loop) / closed_loop;
        double nominal_state = 1.0, disturbed_state = 0.0, previous_storage = 0.0;
        for (int step = 0; step < 100; ++step) {
            nominal_state *= decay;
            // Hold a unit disturbance, then flip its sign and let the plant settle.
            const double disturbance = step < 40 ? 1.0 : step < 60 ? -1.0 : 0.0;
            const double steady_state = -disturbance / closed_loop;
            const double transient = disturbed_state - steady_state;
            const double integrated_state_squared =
                0.1 * steady_state * steady_state +
                2.0 * steady_state * transient * input_integral +
                transient * transient * std::expm1(0.2 * closed_loop) / (2.0 * closed_loop);
            disturbed_state = decay * disturbed_state + input_integral * disturbance;
            const double energy_in = 0.1 * disturbance * disturbance;
            const double energy_out = (1.0 + gain * gain) * integrated_state_squared + 0.25 * energy_in;
            const double new_storage = storage * disturbed_state * disturbed_state;
            check(energy_out + new_storage - previous_storage <= gamma * gamma * energy_in + 1e-14,
                  "Closed-loop storage and exact output energy obey the bound during a disturbance pulse");
            previous_storage = new_storage;
        }
        check(std::abs(nominal_state) < 1e-7 && std::abs(disturbed_state) < 2e-4,
              "Nominal and disturbed states decay after the input is removed");
    }

    auto invalid_seed_rejected = false;
    try {
        (void)design_continuous_h_infinity_state_feedback(plants, seed, 0.49, options);
    } catch (const std::invalid_argument&) {
        invalid_seed_rejected = true;
    }
    check(invalid_seed_rejected, "A seed bound below direct feedthrough is not strictly feasible");
}

void automatic_certificate_initialization() {
    const RobustLqProblem problem{{{scalar(1.2), scalar(1)}}, scalar(1), scalar(1),
                                  Vector::Ones(1)};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    const auto discrete = design_robust_lq(problem, options);
    const auto continuous = design_continuous_robust_lq(problem, options);
    const double discrete_optimum = (1.44 + std::sqrt(1.44 * 1.44 + 4.0)) / 2.0;
    const double continuous_optimum = 1.2 + std::sqrt(1.0 + 1.2 * 1.2);
    check(discrete.complete() && discrete.initialization &&
              std::abs(discrete.performance_bound - discrete_optimum) < 2e-4,
          "Discrete LQ finds a strict certificate for an initially unstable plant");
    check(continuous.complete() && continuous.initialization &&
              std::abs(continuous.performance_bound - continuous_optimum) < 2e-4,
          "Continuous LQ finds a strict certificate for an initially unstable plant");

    const HInfinityVertex discrete_plant{scalar(0.7), scalar(1), scalar(1),
                                         scalar(1), scalar(0), scalar(0)};
    const auto discrete_hinf = design_h_infinity_state_feedback({discrete_plant}, options);
    check(discrete_hinf.complete() && discrete_hinf.initialization &&
              std::abs(discrete_hinf.performance_bound - 1.0) < 2e-4,
          "Discrete H-infinity Phase I recovers the unit-gain optimum");
    const Matrix C = (Matrix(3, 1) << 1, 0, 0).finished();
    const Matrix Du = (Matrix(3, 1) << 0, 1, 0).finished();
    const Matrix Dw = (Matrix(3, 1) << 0, 0, 0.5).finished();
    const HInfinityVertex continuous_plant{scalar(-1), scalar(1), scalar(1), C, Du, Dw};
    const auto continuous_hinf = design_continuous_h_infinity_state_feedback({continuous_plant}, options);
    check(continuous_hinf.complete() && continuous_hinf.initialization &&
              std::abs(continuous_hinf.performance_bound - std::sqrt(0.75)) < 2e-4,
          "Continuous H-infinity Phase I recovers the analytical optimum");

    auto unstabilizable = problem;
    unstabilizable.vertices.front().B(0, 0) = 0.0;
    const auto unresolved = design_continuous_robust_lq(unstabilizable, options);
    check(!unresolved.certified && !unresolved.complete() && unresolved.initialization &&
              unresolved.optimization.status != NumericalStatus::infeasible,
          "An unsuccessful Phase I search does not report a proof of infeasibility");
}

void continuous_h2() {
    const Matrix C = (Matrix(2, 1) << 1.0, 0.0).finished();
    const Matrix Du = (Matrix(2, 1) << 0.0, 1.0).finished();
    const Matrix Dw = Matrix::Zero(2, 1);
    const std::vector<HInfinityVertex> plants{{scalar(-1), scalar(1), scalar(1), C, Du, Dw},
                                               {scalar(-1.5), scalar(1), scalar(1), C, Du, Dw}};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    const auto seeded = design_continuous_h2_state_feedback(plants, {scalar(0), scalar(1)}, options);
    const auto unseeded = design_continuous_h2_state_feedback(plants, options);
    check(!seeded.initialization && unseeded.initialization.has_value(),
          "The same continuous H2 synthesis supports explicit and automatic seeds");
    const double optimum = std::sqrt(2.0) - 1.0;
    for (const auto* fit : {&seeded, &unseeded}) {
        check(fit->complete() && std::abs(fit->gain(0, 0) - optimum) < 1e-2 &&
                  std::abs(fit->optimization.objective - optimum) < 2e-4,
              "Continuous H2 matches the independent minimum variance and gain");
        const double gain = fit->gain(0, 0), gramian = 1.0 / fit->storage(0, 0);
        for (double drift : {-1.0, -1.25, -1.5}) {
            const double closed_loop = drift - gain;
            const double exact_variance = (1.0 + gain * gain) / (-2.0 * closed_loop);
            check(closed_loop < 0 && -2.0 * closed_loop * gramian > 1.0 &&
                      fit->performance_bound * fit->performance_bound >= exact_variance,
                  "Recovered Gramian certifies the physical output variance at each mixture");
        }
    }

    auto bad = plants;
    bad.front().D_disturbance(0, 0) = 0.1;
    bool rejected = false;
    try {
        (void)design_continuous_h2_state_feedback(bad, options);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Continuous H2 rejects direct disturbance-to-output feedthrough");
}

void continuous_exact_performance_cancellation() {
    std::vector<HInfinityVertex> plants{{scalar(-1), scalar(1), scalar(1), scalar(2), scalar(1),
                                         scalar(0.25)},
                                        {scalar(-2), scalar(1), scalar(1), scalar(2), scalar(1),
                                         scalar(0.25)}};
    const FeedbackCertificateSeed seed{scalar(1), scalar(1)};
    const SemidefiniteProgramOptions options;
    const auto seeded = design_continuous_h_infinity_state_feedback(plants, seed, 1.0, options);
    const auto unseeded = design_continuous_h_infinity_state_feedback(plants, options);
    for (const auto* result : {&seeded, &unseeded}) {
        check(result->complete() && result->analytic_optimality && result->gain(0, 0) == 2.0 &&
                  result->optimization.solution.size() == 0 &&
                  !result->optimization.complete() && !result->initialization,
              "Exact common H-infinity cancellation certifies the gain without an SDP result");
        const double gamma = result->performance_bound, p = result->storage(0, 0);
        check(gamma > 0.25 && gamma * gamma - 0.0625 <= options.duality_gap_tolerance &&
                  result->analytic_optimality->lower_squared_bound <= 0.0625 &&
                  result->analytic_optimality->squared_gap_bound <= options.duality_gap_tolerance,
              "The certified squared performance meets the direct-feedthrough lower bound gap");
        for (double drift : {-1.0, -1.5, -2.0}) {
            Eigen::Matrix2d slack;
            slack << -2.0 * p * (drift - 2.0), -p, -p, gamma * gamma - 0.0625;
            check(p > 0.0 && Eigen::LLT<Eigen::Matrix2d>(slack).info() == Eigen::Success,
                  "Analytic H-infinity gain satisfies independent physical bounded-real checks");
        }
    }

    bool invalid_seed_rejected = false;
    try {
        (void)design_continuous_h_infinity_state_feedback(plants, seed, 0.24, options);
    } catch (const std::invalid_argument&) {
        invalid_seed_rejected = true;
    }
    check(invalid_seed_rejected, "Analytic cancellation cannot bypass malformed strict seed data");

    auto almost = plants;
    almost.back().C_performance(0, 0) = std::nextafter(2.0, 3.0);
    const auto differing = design_continuous_h_infinity_state_feedback(almost, seed, 1.0, options);
    check(!differing.analytic_optimality,
          "A common output mismatch of one ULP cannot use the exact cancellation shortcut");

    for (auto& vertex : plants) {
        vertex.D_disturbance.setZero();
    }
    const auto h2 = design_continuous_h2_state_feedback(plants, seed, options);
    check(h2.complete() && h2.analytic_optimality && h2.gain(0, 0) == 2.0 &&
              h2.performance_bound == 0.0 && h2.optimization.solution.size() == 0 &&
              h2.analytic_optimality->lower_squared_bound == 0.0 &&
              h2.analytic_optimality->squared_gap_bound == 0.0,
          "Exact common H2 cancellation attains the zero energy lower bound");
    const double gramian = 1.0 / h2.storage(0, 0);
    for (double drift : {-1.0, -1.5, -2.0}) {
        check(-2.0 * (drift - 2.0) * gramian > 1.0,
              "Analytic H2 gain retains a strict common Gramian certificate");
    }
}

MixedH2HInfinityVertex mixed_scalar_plant() {
    return {scalar(-1.0), scalar(1.0),
            {scalar(1.0), (Matrix(2, 1) << 1.0, 0.0).finished(),
             (Matrix(2, 1) << 0.0, std::sqrt(4.0 / 11.0)).finished()},
            {scalar(std::sqrt(15.0) / 4.0), scalar(1.0), scalar(0.0), scalar(0.0)}};
}

void mixed_active_bound_and_scaling() {
    const auto plant = mixed_scalar_plant();
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-5;
    auto other = plant;
    other.A(0, 0) = -1.5;
    const FeedbackCertificateSeed seed{scalar(2.0), scalar(4.0)};
    const auto result = design_continuous_mixed_h2_h_infinity_state_feedback(
        {plant, other}, 1.0, seed, options);
    check(result.complete() && !result.initialization, "The active-bound mixed design converges");

    // At the worst vertex, a=1+k. The least feasible X is max(1/(2a), a-sqrt(a^2-15/16)).
    // At k=1 these bounds coincide, and the two objective branches have opposite slopes.
    // This point gives feasible primal and KKT limits in the convex (X,Y) formulation.
    const double optimum = 15.0 / 44.0;
    const double gain = result.gain(0, 0), P = result.storage(0, 0), X = 1.0 / P;
    check(std::abs(gain - 1.0) < 1e-3 && std::abs(X - 0.25) < 2e-4 &&
              std::abs(result.h2_bound * result.h2_bound - optimum) < 2e-5,
          "Mixed synthesis reproduces the active scalar common-storage optimum");
    for (double drift : {-1.0, -1.25, -1.5}) {
        const double a = gain - drift, b = std::sqrt(15.0) / 4.0;
        Eigen::Matrix2d bounded_real;
        bounded_real << 2.0 * a * P - 1.0, -P * b, -P * b, 1.0;
        check(2.0 * a * X > 1.0 && Eigen::LLT<Eigen::Matrix2d>(bounded_real).info() == Eigen::Success &&
                  result.h2_bound * result.h2_bound >= (1.0 + 4.0 * gain * gain / 11.0) / (2.0 * a),
              "Mixed scalar vertex and interior mixture satisfy the physical inequalities");
    }

    auto scaled = plant;
    const double factor = std::scalbn(1.0, 350);
    scaled.h2.C_performance *= factor;
    scaled.h2.D_control *= factor;
    const auto normalized = design_continuous_mixed_h2_h_infinity_state_feedback({plant}, 1.0, seed, options);
    const auto rescaled = design_continuous_mixed_h2_h_infinity_state_feedback({scaled}, 1.0, seed, options);
    check(normalized.complete() && rescaled.complete() && rescaled.h2_output_scale_exponent == 350 &&
              rescaled.gain.isApprox(normalized.gain, 1e-12) &&
              std::abs(rescaled.h2_bound / factor - normalized.h2_bound) < 1e-12,
          "Common H2 output scaling preserves the gain and restores physical performance units");
}

void mixed_automatic_and_failures() {
    auto plant = mixed_scalar_plant();
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-5;
    const auto result = design_continuous_mixed_h2_h_infinity_state_feedback({plant}, 2.0, options);
    const double q = 4.0 / 11.0;
    const double optimum_gain = std::sqrt(1.0 + 1.0 / q) - 1.0;
    const double optimum_energy = (1.0 + q * optimum_gain * optimum_gain) / (2.0 * (1.0 + optimum_gain));
    check(result.complete() && result.initialization && std::abs(result.gain(0, 0) - optimum_gain) < 2e-3 &&
              std::abs(result.h2_bound * result.h2_bound - optimum_energy) < 2e-5,
          "Phase I initializes the mixed design and its loose H-infinity constraint preserves the H2 optimum");

    auto limited = options;
    limited.max_outer_iterations = 1;
    const FeedbackCertificateSeed seed{scalar(2.0), scalar(4.0)};
    const auto partial = design_continuous_mixed_h2_h_infinity_state_feedback({plant}, 1.0, seed, limited);
    check(!partial.complete() && partial.optimization.status == NumericalStatus::max_iterations,
          "The mixed optimizer distinguishes a bounded run from convergence");
    bool bad_seed_rejected = false;
    try {
        (void)design_continuous_mixed_h2_h_infinity_state_feedback(
            {plant}, 1.0, FeedbackCertificateSeed{scalar(0.0), scalar(4.0)}, options);
    } catch (const std::invalid_argument&) {
        bad_seed_rejected = true;
    }
    check(bad_seed_rejected, "Mixed synthesis rejects a non-strict supplied seed");

    plant.h_infinity.D_disturbance(0, 0) = 1.0;
    const auto impossible = design_continuous_mixed_h2_h_infinity_state_feedback({plant}, 1.0, options);
    check(!impossible.certified && impossible.optimization.status == NumericalStatus::infeasible &&
              !impossible.initialization, "Invariant feedthrough proves the strict mixed bound infeasible");
    plant.h_infinity.D_disturbance.setZero();
    plant.A(0, 0) = 1.0;
    plant.B_control.setZero();
    const auto unsuccessful = design_continuous_mixed_h2_h_infinity_state_feedback({plant}, 1.0, options);
    check(!unsuccessful.complete() && unsuccessful.initialization &&
              unsuccessful.optimization.status != NumericalStatus::infeasible,
          "An unresolved mixed Phase I does not report a proved infeasibility");
}

void mixed_multiple_channels() {
    const Matrix I = Matrix::Identity(2, 2);
    const Matrix Z = Matrix::Zero(2, 2);
    Matrix state_output(4, 2), input_output(4, 2);
    state_output << I, Z;
    input_output << Z, 0.5 * I;
    const MixedH2HInfinityVertex plant{-I, I, {I, state_output, input_output},
                                      {0.5 * I, I, Z, 0.125 * I}};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 4e-5;
    const auto fit = design_continuous_mixed_h2_h_infinity_state_feedback(
        {plant}, 1.5, FeedbackCertificateSeed{Z, I}, options);
    const double gain = std::sqrt(5.0) - 1.0;
    check(fit.complete() && (fit.gain - gain * I).norm() < 5e-3 &&
              std::abs(fit.h2_bound * fit.h2_bound - (1.0 + 0.25 * gain * gain) / (1.0 + gain)) < 6e-5,
          "Mixed MIMO matches two independent H2 channels under a loose H-infinity bound");
}


void verified_feedback_state_cancellation() {
    SemidefiniteProgramOptions options;
    options.max_newton_iterations=1;
    options.max_outer_iterations=1;
    // The limit is a solver budget only; the exact analytic path remains
    // available. The perturbation is a genuine nonzero state disturbance.
    for (bool wide : {false,true}) {
        const double a=wide?0x1p60:1.;
        const double b=wide?0x1p60+0x1p31:1.+0x1p-27;
        const double k=wide?1.-0x1p-29:1.-0x1p-27;
        const double delta=wide?1.:0x1p-56;
        HInfinityVertex plant;
        plant.A.resize(2,2);
        plant.A << -delta,a,delta,-delta;
        plant.B_control=Matrix::Zero(2,2);plant.B_control(0,0)=b;
        plant.B_disturbance=Matrix::Zero(2,1);plant.B_disturbance(0,0)=delta/16.;
        plant.C_performance=Matrix::Zero(2,2);plant.C_performance(0,1)=k;
        plant.D_control=Matrix::Identity(2,2);plant.D_disturbance=Matrix::Zero(2,1);
        // K=C exactly cancels the performance output but is not necessarily
        // stabilizing. (H+u)(H-u)=H^2-u^2 gives true Acl(0,1)=4*delta.
        // True poles +delta,-3*delta; ordinary multiplication rounds this
        // entry to zero and makes the triangular realization look stable.
        const auto h2_bad=design_continuous_h2_state_feedback({plant},options);
        const auto hi_bad=design_continuous_h_infinity_state_feedback({plant},options);
        for (const auto* result : {&h2_bad,&hi_bad}) {
            check(!result->analytic_optimality,
                  "An exact zero performance output cannot certify unstable internal feedback");
            if (result->certified) {
                // In this fixture, FMA independently reconstructs both
                // nontrivial physical closed-loop entries of any solver gain.
                const double x=std::fma(-b,result->gain(0,0),-delta);
                const double y=std::fma(-b,result->gain(0,1),a);
                check(x-delta<0. && -delta*x-delta*y>0.,
                      "Any alternative certified returned gain must stabilize the physical plant");
            }
        }
        // Keep the same cancellation, but move the diagonal to -4*delta.
        // True poles -2*delta,-6*delta and strict identity-storage slack.
        plant.A.diagonal().setConstant(-4.*delta);
        const auto h2_good=design_continuous_h2_state_feedback({plant},options);
        const auto hi_good=design_continuous_h_infinity_state_feedback({plant},options);
        check(h2_good.complete()&&h2_good.analytic_optimality&&h2_good.performance_bound==0.&&
              hi_good.complete()&&hi_good.analytic_optimality&&hi_good.performance_bound>0.,
              "Exact represented stable feedback counterpart retains the analytic certificates");
        for (const auto* result : {&h2_good,&hi_good})
            check(result->gain==plant.C_performance&&result->minimum_certificate_eigenvalue>0.,
                  "Stable exact output-cancelling gain and strict physical slack are retained");
    }
    // A truly unrepresentable nonzero closure must not be certified by the
    // analytic shortcut as an exact zero, even when the remaining pole is stable.
    HInfinityVertex underflow;
    underflow.A=-Matrix::Identity(2,2);
    underflow.B_control=Matrix::Zero(2,2);
    underflow.B_control(0,0)=std::numeric_limits<double>::denorm_min();
    underflow.B_disturbance=Matrix::Zero(2,1);
    underflow.C_performance=Matrix::Zero(2,2);underflow.C_performance(0,1)=.5;
    underflow.D_control=Matrix::Identity(2,2);underflow.D_disturbance=Matrix::Zero(2,1);
    check(!design_continuous_h2_state_feedback({underflow},options).analytic_optimality&&
          !design_continuous_h_infinity_state_feedback({underflow},options).analytic_optimality,
          "Unrepresentable physical feedback -2^-1075 cannot authorize analytic zero cancellation");
}

} // namespace

int main() {
    guaranteed_cost();
    h_infinity();
    multidimensional_certificates();
    scaled_cost_epigraph();
    rectangular_h_infinity_certificate();
    continuous_guaranteed_cost();
    continuous_h_infinity();
    automatic_certificate_initialization();
    continuous_h2();
    continuous_exact_performance_cancellation();
    verified_feedback_state_cancellation();
    mixed_active_bound_and_scaling();
    mixed_automatic_and_failures();
    mixed_multiple_channels();
}

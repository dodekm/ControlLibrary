#include <control_library/robust_output_feedback.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <cmath>
#include <complex>
#include <stdexcept>

using namespace control_library;

namespace {

using Complex = std::complex<double>;
using ComplexMatrix = Eigen::MatrixXcd;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_certificate(const HInfinityOutputFeedbackResult& result) {
    if (!result.certified) {
        throw std::runtime_error(result.message);
    }
    const auto& loop = result.closed_loop;
    const auto& p = result.storage;
    const double gamma = result.performance_bound;
    const Eigen::Index n = loop.A.rows();
    const Eigen::Index w = loop.B.cols();
    Matrix dissipation(n + w, n + w);
    dissipation.topLeftCorner(n, n) = loop.A.transpose() * p + p * loop.A;
    dissipation.topRightCorner(n, w) = p * loop.B;
    dissipation.bottomLeftCorner(w, n) = loop.B.transpose() * p;
    dissipation.bottomRightCorner(w, w) = -gamma * gamma * Matrix::Identity(w, w);
    Matrix performance(loop.C.rows(), n + w);
    performance << loop.C, loop.D;
    dissipation += performance.transpose() * performance;
    check(Eigen::LLT<Matrix>(p).info() == Eigen::Success, "Positive physical storage");
    check(Eigen::LLT<Matrix>(-dissipation).info() == Eigen::Success,
          "Strict physical dissipation after eliminating the performance block");
    check(Eigen::EigenSolver<Matrix>(loop.A, false).eigenvalues().real().maxCoeff() < 0.,
          "Internal Hurwitz stability");
}

void dynamic_stabilization() {
    HInfinityOutputFeedbackPlant p;
    p.A = (Matrix(2, 2) << 0., 1., 0., 0.).finished();
    p.B_control = (Vector(2) << 0., 1.).finished();
    p.B_disturbance = (Matrix(2, 3) << 0., 0., 0., 1., 0., 0.1).finished();
    p.C_performance = (Matrix(2, 2) << 1., 0., 0., 0.).finished();
    p.C_measurement = (Matrix(2, 2) << 1., 0., 0., 0.).finished();
    p.D_control = (Vector(2) << 0., 0.1).finished();
    p.D_disturbance = (Matrix(2, 3) << 0., 0.03, 0., 0.01, 0., 0.).finished();
    p.D_measurement = (Matrix(2, 3) << 0., 0.2, 0.05, 0., 0., 0.2).finished();

    // Any static position feedback leaves the plant drift trace equal to zero.
    const auto result = design_continuous_h_infinity_output_feedback(p, 2.);
    check_certificate(result);
    check(result.complete() && result.controller.A.rows() == 2 &&
          result.performance_bound == 2., "Full-order measured-output design");

    // Evaluate the LFT directly in the frequency domain using separate plant and
    // controller resolvents. This also checks the sign and all feedthrough paths.
    const auto& k = result.controller;
    const auto& loop = result.closed_loop;
    // The open-loop integrator poles make s=0 unsuitable for the LFT.
    for (double omega : {0.01, 0.1, 0.7, 1., 3., 10., 1000.}) {
        const Complex s(0., omega);
        const ComplexMatrix identity = ComplexMatrix::Identity(2, 2);
        const ComplexMatrix plant_resolvent = s * identity - p.A.cast<Complex>();
        const ComplexMatrix control = plant_resolvent.fullPivLu().solve(p.B_control.cast<Complex>());
        const ComplexMatrix disturbance =
            plant_resolvent.fullPivLu().solve(p.B_disturbance.cast<Complex>());
        const ComplexMatrix controller_resolvent = s * identity - k.A.cast<Complex>();
        const ComplexMatrix response = k.D.cast<Complex>() + k.C.cast<Complex>() *
            controller_resolvent.fullPivLu().solve(k.B.cast<Complex>());
        const ComplexMatrix return_difference =
            ComplexMatrix::Identity(1, 1) - response * p.C_measurement.cast<Complex>() * control;
        const ComplexMatrix measurement =
            p.C_measurement.cast<Complex>() * disturbance + p.D_measurement.cast<Complex>();
        const ComplexMatrix u = return_difference.fullPivLu().solve(response * measurement);
        const ComplexMatrix direct = p.C_performance.cast<Complex>() *
            (disturbance + control * u) + p.D_control.cast<Complex>() * u +
            p.D_disturbance.cast<Complex>();
        const ComplexMatrix loop_resolvent =
            s * ComplexMatrix::Identity(4, 4) - loop.A.cast<Complex>();
        const ComplexMatrix assembled = loop.C.cast<Complex>() *
            loop_resolvent.fullPivLu().solve(loop.B.cast<Complex>()) + loop.D.cast<Complex>();
        check((direct - assembled).norm() < 1e-8, "Independent lower LFT assembly");
        check(Eigen::JacobiSVD<ComplexMatrix>(direct).singularValues()(0) < 2.,
              "Sampled gain below strict certificate");
    }
}

HInfinityOutputFeedbackPlant direct_gain_plant() {
    // The Dk(0,0) term can cancel the first performance channel.
    // The isolated second performance channel has an exact gain of 0.4.
    return {Matrix::Constant(1, 1, -2.), Matrix::Zero(1, 2), Matrix::Zero(1, 2),
            Matrix::Zero(2, 1), Matrix::Zero(2, 1), Matrix::Identity(2, 2),
            (Matrix(2, 2) << 1., 0., 0., 0.4).finished(),
            (Matrix(2, 2) << 1., 0., 0., 0.).finished()};
}

void gain_search() {
    const auto plant = direct_gain_plant();
    const auto infeasible = design_continuous_h_infinity_output_feedback(plant, 0.39);
    check(!infeasible.certified && infeasible.status == NumericalStatus::infeasible &&
          !infeasible.initialization && std::abs(infeasible.lower_bound - 0.4) < 1e-14,
          "Exact invariant direct bound");

    const auto equality = design_continuous_h_infinity_output_feedback(plant, 0.4);
    check(!equality.certified, "Equality does not meet the strict gain bound");

    const auto result = search_continuous_h_infinity_output_feedback(plant, 2.);
    check_certificate(result);
    check(result.complete() && result.performance_bound > 0.4 && result.performance_bound < 0.401 &&
          result.lower_bound <= 0.4 && result.search_floor >= result.lower_bound,
          "Search closes the gap to the analytic optimum");
    check(std::abs(result.controller.D(0, 0) + 1.) < 0.3,
          "Controller uses measured disturbance to attenuate the direct path");

    HInfinityOutputFeedbackOptions options;
    options.max_search_iterations = 0;
    const auto limited = search_continuous_h_infinity_output_feedback(plant, 2., options);
    check(limited.certified && limited.status == NumericalStatus::max_iterations &&
          limited.performance_bound == 2., "Search budget preserves previous certificate");
}

void failure_paths() {
    auto unobservable = direct_gain_plant();
    unobservable.A(0, 0) = 1.;
    const auto result = design_continuous_h_infinity_output_feedback(unobservable, 2.);
    check(!result.certified && result.status != NumericalStatus::infeasible &&
          result.controller.A.size() == 0 && result.storage.size() == 0,
          "Numerical search failure leaves no controller or infeasibility claim");

    auto bad = direct_gain_plant();
    bad.D_measurement.resize(3, 2);
    bool rejected = false;
    try {
        design_continuous_h_infinity_output_feedback(bad, 2.);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Reject malformed measurement feedthrough");
}

} // namespace

int main() {
    dynamic_stabilization();
    gain_search();
    failure_paths();
}

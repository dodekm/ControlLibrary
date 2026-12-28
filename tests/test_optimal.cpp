#include <control_library/estimation.hpp>
#include <control_library/optimal.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace control_library;
#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition))                                                                          \
            throw std::runtime_error("check failed: " #condition);                                 \
    } while (false)

namespace {

void test_coupled_finite_horizon_lqr() {
    Eigen::Matrix2d rotation;
    rotation << 0.6, -0.8, 0.8, 0.6;
    Matrix L = Matrix::Identity(4, 4);
    L.diagonal() << 0.8, 1.1, 0.9, 1.2;
    L(1, 0) = 0.2;
    L(3, 0) = -0.15;
    L(3, 2) = 0.12;
    Matrix B_coordinates(4, 2), N_coordinates(4, 2);
    B_coordinates << 0.4, 0.0, 0.0, 0.7, 0.3, 0.0, 0.0, 0.24;
    N_coordinates << 0.09, 0.0, 0.0, -0.08, 0.04, 0.0, 0.0, 0.03;
    const Eigen::Vector2d rates(-0.2, -0.6), q(0.7, 1.1), terminal(2.4, 1.7);
    const Eigen::Vector2d gram = B_coordinates.colwise().squaredNorm().transpose();
    Matrix dynamics = rates.asDiagonal();
    dynamics.noalias() += B_coordinates.transpose() * N_coordinates;
    Matrix weight = q.asDiagonal();
    weight.noalias() += N_coordinates.transpose() * N_coordinates;
    const Matrix A = rotation * dynamics * rotation.transpose();
    const Matrix Q = rotation * weight * rotation.transpose();
    const Matrix Qf = rotation * terminal.asDiagonal() * rotation.transpose();
    const Matrix R = L * L.transpose();
    const Matrix B = rotation * B_coordinates.transpose() * L.transpose();
    const Matrix N = rotation * N_coordinates.transpose() * L.transpose();
    const ContinuousStateSpace plant{A, B, Matrix(0, 2), Matrix(0, 4)};

    constexpr double duration = 0.75;
    double previous_error = 0.0;
    for (Eigen::Index steps : {8, 16, 32}) {
        const auto result = finite_horizon_clqr(plant, Q, R, Qf, duration, steps, N);
        CHECK(result.step_size == duration / static_cast<double>(steps));
        CHECK(result.P.size() == static_cast<std::size_t>(steps + 1));
        CHECK(result.K.size() == result.P.size() && result.P.back().isApprox(Qf, 0.0));
        double error = 0.0;
        for (Eigen::Index j = 0; j <= steps; ++j) {
            const double time = static_cast<double>(steps - j) * result.step_size;
            Eigen::Vector2d diagonal;
            for (Eigen::Index i = 0; i < 2; ++i) {
                const double decay = std::sqrt(rates(i) * rates(i) + gram(i) * q(i));
                const double plus = (rates(i) + decay) / gram(i);
                const double minus = (rates(i) - decay) / gram(i);
                const double ratio = (terminal(i) - plus) / (terminal(i) - minus) *
                                     std::exp(-2.0 * decay * time);
                diagonal(i) = (plus - ratio * minus) / (1.0 - ratio);
            }
            const Matrix expected = rotation * diagonal.asDiagonal() * rotation.transpose();
            const Matrix expected_gain = L.transpose().triangularView<Eigen::Upper>().solve(
                (B_coordinates * diagonal.asDiagonal() + N_coordinates) * rotation.transpose());
            const auto idx = static_cast<std::size_t>(j);
            error = std::max({error, (result.P[idx] - expected).norm(),
                              (result.K[idx] - expected_gain).norm()});
        }
        if (previous_error > 0.0)
            CHECK(previous_error > 12.0 * error);
        previous_error = error;
    }
    CHECK(previous_error < 2e-7);
}

void test_finite_horizon_lqr_extreme_scales() {
    ContinuousStateSpace plant{Matrix::Zero(1, 1), Matrix::Constant(1, 1, 1e200),
                               Matrix(0, 1), Matrix(0, 1)};
    const Matrix zero = Matrix::Zero(1, 1), one = Matrix::Ones(1, 1);
    const Matrix terminal = Matrix::Constant(1, 1, 1e-200);
    const auto scaled = finite_horizon_clqr(plant, zero, one, terminal, 1e-201, 32);
    for (std::size_t j = 0; j < scaled.P.size(); ++j) {
        // B^2 is unrepresentable, whereas B^2 Qf T = 0.1.
        const double ratio = 1.0 / (1.0 + 0.1 * (32.0 - static_cast<double>(j)) / 32.0);
        CHECK(std::abs(scaled.P[j](0, 0) / 1e-200 - ratio) < 8e-12);
        CHECK(std::abs(scaled.K[j](0, 0) - ratio) < 8e-12);
    }

    plant.B(0, 0) = 1e-8;
    bool gain_rejected = false;
    try {
        (void)finite_horizon_clqr(plant, zero, Matrix::Constant(1, 1, 1e-320),
                                  Matrix::Constant(1, 1, 1e-2), 1e-304, 32);
    } catch (const std::runtime_error&) {
        gain_rejected = true;
    }
    CHECK(gain_rejected);

    bool grid_rejected = false;
    try {
        (void)finite_horizon_clqr(plant, zero, one, terminal,
                                  std::numeric_limits<double>::denorm_min(), 2);
    } catch (const std::invalid_argument&) {
        grid_rejected = true;
    }
    CHECK(grid_rejected);

    plant.B.setZero();
    const double tiny_interval = std::numeric_limits<double>::denorm_min();
    const double running_cost = 1e308;
    const auto tiny = finite_horizon_clqr(plant, Matrix::Constant(1, 1, running_cost),
                                           one, zero, tiny_interval, 1);
    CHECK(tiny.step_size == tiny_interval);
    CHECK(std::abs(tiny.P.front()(0, 0) / (running_cost * tiny_interval) - 1.0) < 2e-15);

    const auto tiny_weight = finite_horizon_clqr(
        plant, Matrix::Constant(1, 1, tiny_interval), one, zero, running_cost, 1);
    CHECK(std::abs(tiny_weight.P.front()(0, 0) / (running_cost * tiny_interval) - 1.0) < 2e-15);

    const ContinuousStateSpace autonomous{zero, Matrix(1, 0), Matrix(0, 1), Matrix(0, 0)};
    const auto uncontrolled = finite_horizon_clqr(autonomous, one, Matrix(0, 0), one, 0.5, 16);
    CHECK(uncontrolled.K.front().rows() == 0 && uncontrolled.K.front().cols() == 1);
    CHECK(std::abs(uncontrolled.P.front()(0, 0) - 1.5) < 2e-15);
}

void test_finite_horizon_lqr_terminal_skew() {
    const ContinuousStateSpace plant{Matrix::Zero(3, 3), Vector::Unit(3, 1),
                                     Matrix(0, 3), Matrix(0, 1)};
    Matrix terminal = Matrix::Zero(3, 3);
    terminal(0, 0) = 1e12;
    terminal(1, 2) = 0.005;
    terminal(2, 1) = -terminal(1, 2);
    const auto result = finite_horizon_clqr(plant, Matrix::Zero(3, 3), Matrix::Ones(1, 1),
                                             terminal, 0.25, 2);
    CHECK(result.P.back().isApprox(terminal, 0.0));
    CHECK(result.K.back()(0, 2) == terminal(1, 2));
    const double corrected = 0.125 * terminal(1, 2) * terminal(1, 2);
    for (std::size_t j = 0; j < 2; ++j) {
        CHECK(result.P[j](1, 2) == 0.0 && result.P[j](2, 1) == 0.0);
        CHECK(std::abs(result.P[j](2, 2) - corrected) < 1e-19);
        CHECK(result.K[j].isZero(0.0));
    }
}

} // namespace

int main() try {
    test_coupled_finite_horizon_lqr();
    test_finite_horizon_lqr_extreme_scales();
    test_finite_horizon_lqr_terminal_skew();
    DiscreteStateSpace m{Matrix::Constant(1, 1, 1.0), Matrix::Constant(1, 1, 1.0),
                         Matrix::Constant(1, 1, 1.0), Matrix::Zero(1, 1), 1.0};
    auto l = dlqr(m, Matrix::Constant(1, 1, 1.0), Matrix::Constant(1, 1, 1.0));
    const double p = (1.0 + std::sqrt(5.0)) / 2.0;
    CHECK(l.complete());
    CHECK(std::abs(l.P(0, 0) - p) < 1e-8);
    CHECK(std::abs(l.K(0, 0) - p / (1.0 + p)) < 1e-8);

    // Uniform changes of cost units leave K unchanged and scale P.
    // The DARE is P^2 - scale*P - scale^2 = 0 for this scalar system.
    for (double scale : {1e-250, 1e-12, 1e180, 1e250}) {
        const Matrix weight = Matrix::Constant(1, 1, scale);
        const auto scaled = dlqr(m, weight, weight);
        CHECK(scaled.complete() && scaled.residual < 1e-12);
        CHECK(std::abs(scaled.P(0, 0) / scale - p) < 1e-12);
        CHECK(std::abs(scaled.K(0, 0) - 1.0 / p) < 1e-12);
    }

    // Minimize u0^2+u1^2+w*(x0+u0+u1-target)^2 directly: the two
    // inputs equal (target-x0)/(2+1/w), even for a dominant terminal cost.
    const Matrix unit = Matrix::Ones(1, 1), zero = Matrix::Zero(1, 1);
    FiniteHorizonTrackingProblem dominant;
    dominant.A = dominant.B = dominant.R = {unit, unit};
    dominant.Q = {zero, zero};
    dominant.terminal_state_reference = Vector::Ones(1);
    for (double w : {1.0, 1e12, 1e18, 1e20}) {
        dominant.terminal_cost = w * unit;
        const double expected = 1.0 / (2.0 + 1.0 / w);
        const auto reg = finite_horizon_dlqr(m, zero, unit, dominant.terminal_cost, 2);
        const auto track = finite_horizon_tracking_lqr(dominant);
        CHECK(std::abs(reg.K[0](0, 0) - expected) < 1e-12);
        CHECK(std::abs(reg.P[0](0, 0) - expected) < 1e-12);
        CHECK(std::abs(track.K[0](0, 0) - expected) < 1e-12);
        CHECK(std::abs(track.feedforward[0](0) + expected) < 1e-12);
    }

    Matrix A(2, 2), B(2, 2), Q(2, 2), R(2, 2);
    A << 1.0, 0.2, 0.0, 0.9;
    B << 0.1, 0.0, 0.2, 1.0;
    Q << 2.0, 0.0, 0.0, 1.0;
    R << 0.5, 0.0, 0.0, 1.0;
    DiscreteStateSpace mm{A, B, Matrix::Identity(2, 2), Matrix::Zero(2, 2), 0.1};
    // Neither overflow nor underflow of a squared norm may hide asymmetry.
    for (double scale : {1e-200, 1e200}) {
        Matrix asymmetric = scale * Q;
        asymmetric(0, 1) = scale;
        bool rejected = false;
        try {
            (void)finite_horizon_dlqr(mm, asymmetric, R, Q, 1);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }
    auto lm = dlqr(mm, Q, R);
    CHECK(lm.complete());
    Matrix M = R + B.transpose() * lm.P * B;
    Matrix dare = Q + A.transpose() * lm.P * A - lm.P -
                  (A.transpose() * lm.P * B) * M.llt().solve(B.transpose() * lm.P * A);
    CHECK(dare.norm() < 1e-8);
    Eigen::EigenSolver<Matrix> poles(A - B * lm.K, false);
    CHECK(poles.info() == Eigen::Success && (poles.eigenvalues().cwiseAbs().array() < 1.0).all());
    CHECK(lm.residual < 1e-10);

    // Independent scalar DARE solution and a deliberately disparate scaling.
    DiscreteStateSpace scaled_model{Matrix::Constant(1, 1, 1.05), Matrix::Constant(1, 1, 0.02),
                                    Matrix::Ones(1, 1), Matrix::Zero(1, 1), 1.0};
    auto scaled_lqr = dlqr(scaled_model, Matrix::Constant(1, 1, 1e-6), Matrix::Constant(1, 1, 1e4));
    CHECK(scaled_lqr.complete() && scaled_lqr.residual < 1e-10);
    CHECK(scaled_lqr.P(0, 0) > 1e6);

    ContinuousStateSpace cm{Matrix::Zero(1, 1), Matrix::Ones(1, 1), Matrix::Ones(1, 1),
                            Matrix::Zero(1, 1)};
    auto cl = care(cm, Matrix::Ones(1, 1), Matrix::Ones(1, 1));
    CHECK(cl.complete());
    CHECK(std::abs(cl.P(0, 0) - 1.0) < 1e-9);
    CHECK(std::abs(cl.K(0, 0) - 1.0) < 1e-9);
    CHECK(cl.residual < 1e-9 && cl.separation > 0.0);

    Matrix certified_continuous_A(2, 2), certified_discrete_A(2, 2);
    certified_continuous_A << -0.45, 0.02, 0.01, -0.55;
    certified_discrete_A << 0.60, 0.02, 0.01, 0.55;
    const Matrix full_actuation = Matrix::Identity(2, 2);
    const ContinuousStateSpace certified_continuous{
        certified_continuous_A, full_actuation, Matrix(0, 2), Matrix(0, 2)};
    const auto certified_care =
        care(certified_continuous, Matrix::Identity(2, 2), Matrix::Identity(2, 2));
    CHECK(certified_care.complete() && certified_care.residual < 1e-8);

    // The stable Hamiltonian eigenvalue has a single eigenvector. The stable
    // invariant plane still represents P=I for this Lyapunov equation.
    Matrix defective_A(2, 2);
    defective_A << -1.0, 0.5, 0.0, -1.0;
    const ContinuousStateSpace defective{
        defective_A, Matrix::Zero(2, 1), Matrix(0, 2), Matrix(0, 1)};
    const Matrix defective_Q = -defective_A.transpose() - defective_A;
    const auto defective_care = care(defective, defective_Q, Matrix::Ones(1, 1));
    CHECK(defective_care.complete() && defective_care.iterations == 1);
    CHECK((defective_care.P - Matrix::Identity(2, 2)).norm() < 2e-13);
    CHECK(defective_care.K.isZero(0.0) && defective_care.residual < 2e-14);
    const double defective_gap = 1.0 /
        std::sqrt(2.0 * defective_A.squaredNorm() + defective_Q.squaredNorm());
    CHECK(std::abs(defective_care.separation - defective_gap) < 2e-14);

    // Plant a stabilizing solution with both a conjugate pair and a real pole.
    Matrix planted_closed(3, 3), planted_B(3, 2), planted_N(3, 2), planted_R(2, 2);
    planted_closed << -2.0, 3.0, 0.2, -3.0, -2.0, 0.1, 0.0, 0.0, -0.5;
    planted_B << 0.1, 0.2, 0.2, 0.1, -0.2, 0.15;
    planted_N << 0.04, 0.02, 0.02, 0.01, 0.01, -0.03;
    planted_R << 1.25, 0.1, 0.1, 1.5;
    const Matrix planted_K = planted_R.llt().solve(planted_B.transpose() + planted_N.transpose());
    const Matrix planted_A = planted_closed + planted_B * planted_K;
    const Matrix planted_Q = -planted_A.transpose() - planted_A +
                             planted_K.transpose() * planted_R * planted_K;
    const ContinuousStateSpace planted{planted_A, planted_B, Matrix(0, 3), Matrix(0, 2)};
    const auto coupled_care = care(planted, planted_Q, planted_R, planted_N);
    CHECK(coupled_care.complete() && coupled_care.residual < 2e-13);
    CHECK((coupled_care.P - Matrix::Identity(3, 3)).norm() < 2e-12);
    CHECK((coupled_care.K - planted_K).norm() < 2e-12);
    CHECK((planted_A - planted_B * coupled_care.K - planted_closed).norm() < 2e-12);

    // Weak control authority gives a large value matrix despite well-separated
    // closed-loop poles. Check the original equation after the second solve.
    Matrix weak_A(5, 5), weak_B(5, 1);
    weak_A <<  0.65571915, -0.20545502,  1.55105867, -0.52350623, -0.34949648,
               0.20832396,  0.67653344,  0.42604284, -0.12089012, -0.01793964,
              -1.53381182, -0.30872564,  0.55765873, -0.61568363, -0.87829788,
               0.34734464,  0.20339919,  0.71995516,  0.52733645, -0.16756474,
               0.24924450,  0.05573797,  1.03654817,  0.04706979,  0.70797679;
    weak_B << 0.30925089, -0.57131022, -0.27616376, 0.35812530, -0.38011156;
    const Matrix weak_Q = 100.0 * Matrix::Identity(5, 5);
    const ContinuousStateSpace weak{weak_A, weak_B, Matrix(0, 5), Matrix(0, 1)};
    const auto weak_care = care(weak, weak_Q, Matrix::Ones(1, 1));
    CHECK(weak_care.complete());
    const Matrix pa = weak_care.P * weak_A;
    const Matrix feedback = weak_care.P * weak_B * weak_care.K;
    CHECK((pa.transpose() + pa - feedback + weak_Q).norm() <
          5e-10 * (2.0 * pa.norm() + feedback.norm() + weak_Q.norm()));
    CHECK(std::abs(weak_care.P(1, 1) / 1193683.1431739798 - 1.0) < 2e-9);

    const auto marginal_care = care(cm, Matrix::Constant(1, 1, 1e-24), Matrix::Ones(1, 1));
    CHECK(marginal_care.status == NumericalStatus::infeasible && marginal_care.separation < 1e-10);

    const DiscreteStateSpace certified_discrete{
        certified_discrete_A, full_actuation, Matrix(0, 2), Matrix(0, 2), 0.1};
    const auto certified_dlqr =
        dlqr(certified_discrete, Matrix::Identity(2, 2), Matrix::Identity(2, 2));
    CHECK(certified_dlqr.complete() && certified_dlqr.residual < 1e-8);

    const double continuous_rate = -0.2, continuous_input = 0.7, continuous_q = 1.1;
    const double continuous_r = 0.9, continuous_qf = 2.2, terminal_time = 0.6;
    const ContinuousStateSpace continuous_model{
        Matrix::Constant(1, 1, continuous_rate), Matrix::Constant(1, 1, continuous_input),
        Matrix(0, 1), Matrix(0, 1)};
    constexpr Eigen::Index riccati_steps = 256;
    const auto continuous_lqr = finite_horizon_clqr(
        continuous_model, Matrix::Constant(1, 1, continuous_q),
        Matrix::Constant(1, 1, continuous_r), Matrix::Constant(1, 1, continuous_qf),
        terminal_time, riccati_steps);
    const double g = continuous_input * continuous_input / continuous_r;
    const double root = std::sqrt(continuous_rate * continuous_rate + g * continuous_q);
    const double positive_root = (continuous_rate + root) / g;
    const double negative_root = (continuous_rate - root) / g;
    const double initial_ratio = (continuous_qf - positive_root) / (continuous_qf - negative_root);
    for (Eigen::Index stage = 0; stage <= riccati_steps; ++stage) {
        const double time_to_go =
            static_cast<double>(riccati_steps - stage) * continuous_lqr.step_size;
        const double ratio = initial_ratio * std::exp(-2.0 * root * time_to_go);
        const double expected_P = (positive_root - ratio * negative_root) / (1.0 - ratio);
        const double expected_K = continuous_input * expected_P / continuous_r;
        CHECK(std::abs(continuous_lqr.P[static_cast<std::size_t>(stage)](0, 0) - expected_P) /
                  std::max(1.0, std::abs(expected_P)) <
              2e-8);
        CHECK(std::abs(continuous_lqr.K[static_cast<std::size_t>(stage)](0, 0) - expected_K) /
                  std::max(1.0, std::abs(expected_K)) <
              2e-8);
    }

    ContinuousStateSpace bad{(Matrix(2, 2) << 1.2, 0, 0, 0.0).finished(), Matrix::Zero(2, 1),
                             Matrix::Identity(2, 2), Matrix::Zero(2, 1)};
    auto impossible = care(bad, Matrix::Identity(2, 2), Matrix::Ones(1, 1));
    CHECK(impossible.status == NumericalStatus::infeasible);
    DiscreteStateSpace dbad{bad.A, bad.B, Matrix::Identity(2, 2), Matrix::Zero(2, 1), 1.0};
    auto discrete_impossible = dlqr(dbad, Matrix::Identity(2, 2), Matrix::Ones(1, 1));
    CHECK(discrete_impossible.status == NumericalStatus::infeasible);

    Matrix Qf(2, 2);
    Qf << 3, 0.2, 0.2, 2;
    auto fh = finite_horizon_dlqr(mm, Q, R, Qf, 2);
    Matrix P1 =
        Q + A.transpose() * Qf * A -
        (A.transpose() * Qf * B) * (R + B.transpose() * Qf * B).llt().solve(B.transpose() * Qf * A);
    CHECK((fh.P[2] - Qf).norm() == 0.0);
    CHECK((fh.P[1] - P1).norm() < 1e-10);

    // Independent two-stage KKT reference for the nonzero state-input cross cost.
    const double a = 1.1, b = 0.3, x0 = 0.7, q = 0.8, r = 1.5, qf = 2.0, cross_weight = 0.2;
    const DiscreteStateSpace cross_model{Matrix::Constant(1, 1, a), Matrix::Constant(1, 1, b),
                                         Matrix(0, 1), Matrix(0, 1), 0.1};
    Matrix cross_sensitivity(3, 2);
    cross_sensitivity << 0.0, 0.0, b, 0.0, a * b, b;
    Vector cross_free_states(3);
    cross_free_states << x0, a * x0, a * a * x0;
    Matrix cross_hessian = Matrix::Zero(2, 2);
    Vector cross_gradient = Vector::Zero(2);
    for (Eigen::Index node = 0; node < 3; ++node) {
        const double weight = node == 2 ? qf : q;
        for (Eigen::Index i = 0; i < 2; ++i) {
            cross_gradient[i] += weight * cross_sensitivity(node, i) * cross_free_states[node];
            for (Eigen::Index j = 0; j < 2; ++j) {
                cross_hessian(i, j) +=
                    weight * cross_sensitivity(node, i) * cross_sensitivity(node, j);
            }
        }
        if (node < 2) {
            cross_hessian(node, node) += r;
            cross_gradient[node] += cross_weight * cross_free_states[node];
            for (Eigen::Index i = 0; i < 2; ++i) {
                cross_hessian(i, node) += cross_weight * cross_sensitivity(node, i);
                cross_hessian(node, i) += cross_weight * cross_sensitivity(node, i);
            }
        }
    }
    const Vector cross_reference = cross_hessian.llt().solve(-cross_gradient);
    const auto cross_result = finite_horizon_dlqr(
        cross_model, Matrix::Constant(1, 1, q), Matrix::Constant(1, 1, r),
        Matrix::Constant(1, 1, qf), 2, Matrix::Constant(1, 1, cross_weight));
    const double first_cross_input = -cross_result.K[0](0, 0) * x0;
    const double cross_next_state = a * x0 + b * first_cross_input;
    const double second_cross_input = -cross_result.K[1](0, 0) * cross_next_state;
    CHECK((Vector(2) << first_cross_input, second_cross_input).finished().isApprox(
              cross_reference, 1e-12));

    FiniteHorizonTrackingProblem tracking;
    tracking.A = {Matrix::Constant(1, 1, 2.0)};
    tracking.B = {Matrix::Ones(1, 1)};
    tracking.Q = {Matrix::Ones(1, 1)};
    tracking.R = {Matrix::Ones(1, 1)};
    tracking.affine = {Vector::Constant(1, 3.0)};
    tracking.state_reference = {Vector::Ones(1)};
    tracking.input_reference = {Vector::Constant(1, 2.0)};
    tracking.terminal_cost = Matrix::Constant(1, 1, 4.0);
    tracking.terminal_state_reference = Vector::Constant(1, 3.0);
    const auto tfh = finite_horizon_tracking_lqr(tracking);
    CHECK(tfh.K.size() == 1 && tfh.P.size() == 2 && tfh.feedforward.size() == 1);
    CHECK(std::abs(tfh.P[0](0, 0) - 4.2) < 1e-12);
    CHECK(std::abs(tfh.K[0](0, 0) - 1.6) < 1e-12);
    CHECK(std::abs(tfh.feedforward[0](0) + 0.4) < 1e-12);
    // A reference-consistent trajectory must produce the specified nominal input.
    CHECK(std::abs((-tfh.K[0](0, 0) * 1.0 - tfh.feedforward[0](0)) + 1.2) < 1e-12);
    FiniteHorizonTrackingProblem tv;
    tv.A = {Matrix::Ones(1, 1), Matrix::Constant(1, 1, 2.0)};
    tv.B = {Matrix::Constant(1, 1, 2.0), Matrix::Ones(1, 1)};
    tv.Q = {Matrix::Constant(1, 1, 3.0), Matrix::Ones(1, 1)};
    tv.R = {Matrix::Constant(1, 1, 2.0), Matrix::Ones(1, 1)};
    tv.terminal_cost = Matrix::Constant(1, 1, 4.0);
    const auto tv_result = finite_horizon_tracking_lqr(tv);
    CHECK(std::abs(tv_result.P[1](0, 0) - 4.2) < 1e-12);
    CHECK(std::abs(tv_result.P[0](0, 0) - (7.2 - 70.56 / 18.8)) < 1e-12);
    CHECK(std::abs(tv_result.K[0](0, 0) - 8.4 / 18.8) < 1e-12);

    FiniteHorizonTrackingProblem changing_input_dimension;
    changing_input_dimension.A = {Matrix::Constant(1, 1, 1.1), Matrix::Constant(1, 1, 0.9)};
    changing_input_dimension.B = {(Matrix(1, 1) << 0.2).finished(),
                                  (Matrix(1, 2) << 0.15, -0.1).finished()};
    changing_input_dimension.Q = {Matrix::Constant(1, 1, 1.2), Matrix::Constant(1, 1, 0.8)};
    changing_input_dimension.R = {Matrix::Constant(1, 1, 1.5),
                                  (Matrix(2, 2) << 1.1, 0.1, 0.1, 1.3).finished()};
    changing_input_dimension.terminal_cost = Matrix::Constant(1, 1, 2.0);
    const double initial = 0.7;
    Matrix sensitivity = Matrix::Zero(3, 3);
    sensitivity(1, 0) = 0.2;
    sensitivity(2, 0) = 0.9 * 0.2;
    sensitivity(2, 1) = 0.15;
    sensitivity(2, 2) = -0.1;
    Vector free_trajectory(3);
    free_trajectory << initial, 1.1 * initial, 0.9 * 1.1 * initial;
    const Vector weights = (Vector(3) << 1.2, 0.8, 2.0).finished();
    Matrix condensed_hessian = Matrix::Zero(3, 3);
    Vector condensed_gradient = Vector::Zero(3);
    for (Eigen::Index node = 0; node < 3; ++node) {
        condensed_hessian.noalias() +=
            weights[node] * sensitivity.row(node).transpose() * sensitivity.row(node);
        condensed_gradient.noalias() +=
            weights[node] * sensitivity.row(node).transpose() * free_trajectory[node];
    }
    condensed_hessian(0, 0) += 1.5;
    condensed_hessian.bottomRightCorner(2, 2) +=
        (Matrix(2, 2) << 1.1, 0.1, 0.1, 1.3).finished();
    const Vector condensed_controls = condensed_hessian.llt().solve(-condensed_gradient);
    const auto changing_result = finite_horizon_tracking_lqr(changing_input_dimension);
    Vector tracking_controls(3);
    tracking_controls[0] = -changing_result.K[0](0, 0) * initial -
                           changing_result.feedforward[0](0);
    const double next_state = 1.1 * initial + 0.2 * tracking_controls[0];
    tracking_controls.segment(1, 2) =
        -changing_result.K[1] * Vector::Constant(1, next_state) - changing_result.feedforward[1];
    CHECK(changing_result.K[0].rows() == 1 && changing_result.K[1].rows() == 2 &&
          tracking_controls.isApprox(condensed_controls, 1e-12));

    RiccatiOptions short_run;
    short_run.maximum_iterations = 1;
    auto partial =
        dlqr(m, Matrix::Constant(1, 1, 1.0), Matrix::Constant(1, 1, 1.0), Matrix(), short_run);
    CHECK(partial.status == NumericalStatus::max_iterations);

    DiscreteStateSpace obs{Matrix::Identity(1, 1), Matrix::Zero(1, 1), Matrix::Identity(1, 1),
                           Matrix::Zero(1, 1), 1.0};
    KalmanFilter kf(obs, Matrix::Constant(1, 1, 1.0), Matrix::Constant(1, 1, 1.0), Vector::Zero(1),
                    Matrix::Constant(1, 1, 1.0));
    auto pred = kf.predict(Vector::Zero(1));
    CHECK(pred.complete());
    CHECK(std::abs(kf.covariance()(0, 0) - 2.0) < 1e-12);
    auto corr = kf.correct(Vector::Constant(1, 1, 2.0));
    CHECK(corr.complete());
    CHECK(std::abs(kf.state()(0) - 4.0 / 3.0) < 1e-12);
    CHECK(std::abs(kf.covariance()(0, 0) - 2.0 / 3.0) < 1e-12);

    DiscreteStateSpace feed{Matrix::Identity(1, 1), Matrix::Ones(1, 1), Matrix::Ones(1, 1),
                            2.0 * Matrix::Ones(1, 1), 1.0};
    KalmanFilter with_d(feed, 0.0 * Matrix::Ones(1, 1), Matrix::Ones(1, 1), Vector::Zero(1),
                        Matrix::Ones(1, 1));
    CHECK(with_d.predict(Vector::Ones(1)).complete()); // xhat=1
    CHECK(
        with_d.correct(Vector::Constant(1, 3.0), Vector::Ones(1)).complete()); // D*u accounted for
    CHECK(std::abs(with_d.state()(0) - 1.0) < 1e-12);
    DiscreteStateSpace explosive{2.0 * Matrix::Ones(1, 1), Matrix::Zero(1, 1), Matrix::Ones(1, 1),
                                 Matrix::Zero(1, 1), 1.0};
    KalmanFilter fragile(explosive, Matrix::Zero(1, 1), Matrix::Ones(1, 1),
                         Vector::Constant(1, std::numeric_limits<double>::max()),
                         Matrix::Ones(1, 1));
    Vector before = fragile.state();
    Matrix before_p = fragile.covariance();
    auto failed = fragile.predict(Vector::Zero(1));
    CHECK(failed.status == NumericalStatus::numerical_failure);
    CHECK((fragile.state() - before).norm() == 0.0 &&
          (fragile.covariance() - before_p).norm() == 0.0);

    const DiscreteStateSpace no_measurements{Matrix::Ones(1, 1), Matrix::Ones(1, 1),
                                             Matrix::Zero(0, 1), Matrix::Zero(0, 1), 0.1};
    KalmanFilter predictive(no_measurements, Matrix::Constant(1, 1, 0.1), Matrix::Zero(0, 0),
                            Vector::Zero(1), Matrix::Ones(1, 1));
    CHECK(predictive.predict(Vector::Ones(1)).complete());
    CHECK(predictive.correct(Vector{}).complete());
    CHECK(predictive.state()(0) == 1.0 && std::abs(predictive.covariance()(0, 0) - 1.1) < 1e-12);

    bool rejected_negative_covariance = false;
    try {
        KalmanFilter invalid(obs, Matrix::Constant(1, 1, -1e-12), Matrix::Ones(1, 1),
                             Vector::Zero(1), Matrix::Ones(1, 1));
    } catch (const std::invalid_argument&) {
        rejected_negative_covariance = true;
    }
    CHECK(rejected_negative_covariance);

    const DiscreteStateSpace strong_sensor{Matrix::Ones(1, 1), Matrix::Zero(1, 0),
                                           Matrix::Constant(1, 1, 1e8), Matrix::Zero(1, 0), 0.1};
    KalmanFilter scaled(strong_sensor, Matrix::Zero(1, 1), Matrix::Ones(1, 1), Vector::Zero(1),
                        Matrix::Ones(1, 1));
    CHECK(scaled.correct(Vector::Constant(1, 1e8)).complete());
    CHECK(std::abs(scaled.state()(0) - 1) < 1e-14);
    CHECK(std::abs(scaled.covariance()(0, 0) - 1e-16) < 1e-29);

    ContinuousStateSpace integrator{Matrix::Zero(1, 1), Matrix::Ones(1, 1), Matrix::Ones(1, 1),
                                    Matrix::Zero(1, 1)};
    auto ch = finite_horizon_clqr(integrator, Matrix::Ones(1, 1), Matrix::Ones(1, 1),
                                  Matrix::Zero(1, 1), 1.0, 1000);
    CHECK(std::abs(ch.P.front()(0, 0) - std::tanh(1.0)) < 1e-10);
    CHECK(ch.P.size() == 1001 && ch.K.size() == 1001 && std::abs(ch.P.back()(0, 0)) < 1e-15);

    NonlinearDiscreteSystem nl;
    nl.state_dimension = 1;
    nl.input_dimension = 1;
    nl.output_dimension = 1;
    nl.sample_time = 0.1;
    nl.g = [](const Vector& x, const Vector& u) { return Vector::Constant(1, x(0) + u(0)); };
    nl.h = [](const Vector& x, const Vector& u) { return Vector::Constant(1, x(0) * x(0) + u(0)); };
    ExtendedKalmanFilter ekf(
        nl, [](const Vector&, const Vector&) { return Matrix::Ones(1, 1); },
        [](const Vector& x, const Vector&) { return Matrix::Constant(1, 1, 2.0 * x(0)); },
        Matrix::Constant(1, 1, 0.1), Matrix::Constant(1, 1, 0.2), Vector::Ones(1),
        Matrix::Constant(1, 1, 0.5));
    CHECK(ekf.predict(Vector::Constant(1, 0.2)).complete());
    CHECK(std::abs(ekf.state()(0) - 1.2) < 1e-12 && std::abs(ekf.covariance()(0, 0) - 0.6) < 1e-12);
    CHECK(ekf.correct(Vector::Constant(1, 1.74), Vector::Constant(1, 0.2)).complete());
    const double gain = 0.6 * 2.4 / (2.4 * 2.4 * 0.6 + 0.2);
    const double expected_state = 1.2 + gain * 0.1;
    const double expected_var = (1 - gain * 2.4) * (1 - gain * 2.4) * 0.6 + gain * gain * 0.2;
    CHECK(std::abs(ekf.state()(0) - expected_state) < 1e-12);
    CHECK(std::abs(ekf.covariance()(0, 0) - expected_var) < 1e-12);
} catch (const std::exception& error) {
    std::cerr << "Optimal-control test failure: " << error.what() << '\n';
    return 1;
}

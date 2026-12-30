#include <control_library/tube_linear_mpc.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

Matrix scalar(double value) {
    return Matrix::Constant(1, 1, value);
}

Vector one(double value) {
    return Vector::Constant(1, value);
}

DiscreteStateSpace scalar_model(double a = 0.75) {
    return {scalar(a), scalar(1), scalar(1), scalar(0), 0.1};
}

double support(const Matrix& generators, const Vector& direction) {
    return (generators.transpose() * direction).cwiseAbs().sum();
}

TubeLinearMpcOptions precise_options(bool explicit_solver = false) {
    TubeLinearMpcOptions options;
    options.online.absolute_tolerance = 1e-10;
    options.online.relative_tolerance = 1e-10;
    options.online.max_iterations = 20000;
    if (explicit_solver)
        options.explicit_solver = ParametricQuadraticProgramOptions{};
    return options;
}

TubeLinearMpc scalar_controller(bool explicit_solver = false, double disturbance = 0.1) {
    return TubeLinearMpc(scalar_model(), scalar(1), scalar(1), scalar(2), 1, one(-1), one(1),
                         scalar(-0.25), one(disturbance), one(-2), one(2),
                         precise_options(explicit_solver));
}

void test_scalar_and_backends() {
    auto online = scalar_controller();
    auto explicit_mpc = scalar_controller(true);
    check(online.preparation_status() == NumericalStatus::success, "Scalar preparation");
    check(explicit_mpc.preparation_status() == NumericalStatus::success, "Explicit preparation");
    // F = 0.75 - 0.25 = 0.5. The exact invariant interval has radius 0.1/(1-0.5).
    near(online.state_margin()(0), 0.2, 1e-10, "Scalar invariant radius");
    near(online.input_margin()(0), 0.05, 1e-10, "Scalar feedback input margin");
    check(online.tube_terms() > 0 && online.tube_contraction() < 1, "Scalar tube contraction");
    check(!online.nominal_state().has_value(), "Initially uninitialized");

    double measured = 0.8, measured_explicit = measured;
    double previous_disturbance = 0;
    for (int k = 0; k < 12; ++k) {
        const auto a = online.update(one(measured));
        const auto b = explicit_mpc.update(one(measured_explicit));
        check(a.complete() && b.complete() && a.command && b.command, "Both backends solve");
        check(a.status == NumericalStatus::success && b.status == NumericalStatus::success,
              "Successful status");
        check(b.region_index.has_value(), "Explicit region reported");
        check(a.nominal_states.rows() == 1 && a.nominal_states.cols() == 2 &&
                  a.nominal_inputs.rows() == 1 && a.nominal_inputs.cols() == 1,
              "Nominal trajectory dimensions");
        near((*a.command)(0), (*b.command)(0), 3e-6, "Backend commands agree");
        near(a.nominal_states(0, 0), b.nominal_states(0, 0), 3e-6, "Backend centers agree");
        near(a.error(0), measured - a.nominal_states(0, 0), 1e-10, "Error coordinates");
        near((*a.command)(0), a.nominal_inputs(0, 0) - 0.25 * a.error(0), 1e-9, "Feedback command");
        near(a.nominal_states(0, 1), 0.75 * a.nominal_states(0, 0) + a.nominal_inputs(0, 0), 1e-8,
             "Nominal dynamics");
        // Horizon-one optimum is u = -Qf*A*x/(R+Qf) = -0.5*x before clipping.
        near(a.nominal_inputs(0, 0), -0.5 * a.nominal_states(0, 0), 3e-6,
             "Independent unconstrained scalar optimum");
        if (k == 0) {
            check(!a.disturbance && !b.disturbance, "No prior disturbance on first sample");
            near(a.error(0), 0, 1e-12, "Initial center equals measurement");
        } else {
            check(a.disturbance && b.disturbance, "Inferred disturbance available");
            near((*a.disturbance)(0), previous_disturbance, 3e-6, "Inferred disturbance");
        }
        check(std::abs((*a.command)(0)) <= 1 + 1e-7, "Physical input constraint");
        check(std::abs(measured) <= 2 + 1e-7, "Physical state constraint");
        check(std::abs(a.error(0)) <= online.state_margin()(0) + 1e-7, "Error in tube");
        check(online.nominal_state().has_value(), "Successful update commits center");
        near((*online.nominal_state())(0), a.nominal_states(0, 1), 1e-10, "Committed center");
        previous_disturbance = k % 3 == 0 ? 0.1 : -0.1;
        measured = 0.75 * measured + (*a.command)(0) + previous_disturbance;
        measured_explicit = 0.75 * measured_explicit + (*b.command)(0) + previous_disturbance;
    }
}

void test_coupled_support() {
    Matrix F(2, 2), K = -0.1 * Matrix::Identity(2, 2);
    F << 0, -0.5, 0.5, 0;
    const Matrix B = Matrix::Identity(2, 2);
    const DiscreteStateSpace model{F - B * K, B, B, Matrix::Zero(2, 2), 0.1};
    const Vector w = (Vector(2) << 0.1, 0.2).finished();
    const TubeLinearMpc mpc(model, B, B, B, 2, -Vector::Ones(2), Vector::Ones(2), K, w);
    check(mpc.preparation_status() == NumericalStatus::success, "Coupled preparation");
    const Matrix G = mpc.tube_generators();
    check(G.rows() == 2 && G.cols() > 0 && G.allFinite(), "Coupled generators");
    for (Eigen::Index i = 0; i < 2; ++i) {
        Vector axis = Vector::Zero(2);
        axis(i) = 1;
        near(mpc.state_margin()(i), support(G, axis), 1e-10, "State support margin");
        near(mpc.input_margin()(i), support(K * G, axis), 1e-10, "Input support margin");
    }
    // Independent support series and RPI inclusion for many non-axis directions.
    for (int k = 0; k < 64; ++k) {
        const double angle = 6.283185307179586 * k / 64;
        const Vector d = (Vector(2) << std::cos(angle), std::sin(angle)).finished();
        double exact = 0;
        Vector direction = d;
        for (int j = 0; j < 80; ++j) {
            exact += direction.cwiseAbs().dot(w);
            direction = (F.transpose() * direction).eval();
        }
        const double h = support(G, d);
        check(h + 1e-10 >= exact, "Tube contains independent infinite-series support");
        const double successor = support(G, F.transpose() * d) + d.cwiseAbs().dot(w);
        check(h + 1e-10 >= successor, "Robust positive invariance");
    }

    TubeLinearMpc closed_loop(model, B, B, B, 2, -Vector::Ones(2), Vector::Ones(2), K, w,
                              -2 * Vector::Ones(2), 2 * Vector::Ones(2), precise_options());
    Vector measured = (Vector(2) << 0.8, -0.4).finished();
    for (int k = 0; k < 20; ++k) {
        const auto result = closed_loop.update(measured);
        check(result.complete() && result.command, "Coupled disturbance sequence");
        check((result.error.cwiseAbs().array() <= closed_loop.state_margin().array() + 1e-7).all(),
              "Coupled error within support margins");
        check(result.command->cwiseAbs().maxCoeff() <= 1 + 1e-7, "Coupled input bounds");
        check(measured.cwiseAbs().maxCoeff() <= 2 + 1e-7, "Coupled state bounds");
        const Vector disturbance =
            (Vector(2) << (k & 1 ? w(0) : -w(0)), (k & 2 ? w(1) : -w(1))).finished();
        measured = (model.A * measured + model.B * (*result.command) + disturbance).eval();
    }

    // A zero-width disturbance coordinate can still receive propagated error.
    // A conservative design floor must not enlarge the accepted physical box.
    TubeLinearMpc line_disturbance(model, B, B, B, 2, -Vector::Ones(2), Vector::Ones(2), K,
                                   (Vector(2) << 0.1, 0).finished());
    check(line_disturbance.preparation_status() == NumericalStatus::success,
          "Zero-width axis preparation");
    const auto start = line_disturbance.update(Vector::Zero(2));
    check(start.complete() && start.command, "Zero-width axis initial plan");
    const Vector predicted = model.B * (*start.command);
    const auto outside = line_disturbance.update(predicted + (Vector(2) << 0, 1e-5).finished());
    check(outside.status == NumericalStatus::infeasible && !outside.command,
          "Original zero-width axis enforced");
}

void test_transaction_and_reset() {
    auto mpc = scalar_controller();
    const auto first = mpc.update(one(0.8));
    check(first.complete() && first.command, "Initial transaction");
    const double center = (*mpc.nominal_state())(0);
    const double prediction = 0.75 * 0.8 + (*first.command)(0);
    const auto rejected = mpc.update(one(prediction + 0.2));
    check(!rejected.complete() && !rejected.command &&
              rejected.status == NumericalStatus::infeasible,
          "Out-of-box disturbance rejected");
    check(mpc.nominal_state().has_value(), "Rejected update retains center");
    near((*mpc.nominal_state())(0), center, 0, "Rejected update is atomic");
    const auto recovered = mpc.update(one(prediction + 0.05));
    check(recovered.complete() && recovered.disturbance, "Recovery after rejection");
    near((*recovered.disturbance)(0), 0.05, 1e-8, "Recovery uses prior accepted prediction");
    mpc.reset();
    check(!mpc.nominal_state(), "Reset clears center");
    const auto restarted = mpc.update(one(-0.4));
    check(restarted.complete() && !restarted.disturbance, "Reset clears disturbance history");
    near(restarted.nominal_states(0, 0), -0.4, 1e-12, "Reset starts at new measurement");
}

void test_zero_disturbance() {
    auto mpc = scalar_controller(false, 0);
    check(mpc.preparation_status() == NumericalStatus::success, "Zero disturbance preparation");
    near(mpc.state_margin()(0), 0, 1e-14, "Zero state margin");
    near(mpc.input_margin()(0), 0, 1e-14, "Zero input margin");
    const auto first = mpc.update(one(0.6));
    check(first.complete() && first.command, "Zero disturbance solve");
    near((*first.command)(0), -0.3, 3e-6, "Zero disturbance nominal optimum");
    const auto second = mpc.update(one(0.75 * 0.6 + (*first.command)(0)));
    check(second.complete() && second.disturbance, "Zero disturbance prediction");
    near((*second.disturbance)(0), 0, 1e-9, "Zero inferred disturbance");
}

void test_subnormal_disturbance_width() {
    const Matrix identity = Matrix::Identity(2, 2);
    const DiscreteStateSpace model{Matrix::Zero(2, 2), identity, identity, Matrix::Zero(2, 2), 0.1};
    const double tiny = std::numeric_limits<double>::denorm_min();
    const TubeLinearMpc mpc(model, identity, identity, identity, 1, -Vector::Ones(2),
                            Vector::Ones(2), Matrix::Zero(2, 2), (Vector(2) << tiny, 0).finished());
    check(mpc.preparation_status() == NumericalStatus::success, "Subnormal tube preparation");
    const Vector width = mpc.tube_disturbance_half_width();
    check(width.size() == 2 && width.allFinite() && width(0) >= tiny && width(1) == 0,
          "The positive subnormal width is retained without widening the unreachable axis");
}

void test_normalized_gain_underflow() {
    // F=0 gives E=W in exact arithmetic. Both inputs affect only the second
    // coordinate; its shape is near 2^-26, but its physical radius is 2^934.
    const Matrix identity = Matrix::Identity(2, 2), zero = Matrix::Zero(2, 2);
    const DiscreteStateSpace model{zero, zero, identity, zero, 0.1};
    const Vector w = (Vector(2) << std::ldexp(1.0, 960), std::ldexp(1.0, 934)).finished();
    Matrix gain = zero;
    gain(0, 1) = std::ldexp(1.0, -1060);  // rounds to zero after normalization
    gain(1, 1) = std::ldexp(1.25, -1048); // rounds to one subnormal quantum
    const TubeLinearMpc mpc(model, identity, identity, identity, 1, -Vector::Ones(2),
                            Vector::Ones(2), gain, w);
    check(mpc.preparation_status() == NumericalStatus::success,
          "Representable physical input support");
    for (Eigen::Index i = 0; i < gain.rows(); ++i) {
        const double required = gain(i, 1) * w(1);
        check(required > 0.0 && mpc.input_margin()(i) >= required &&
                  mpc.input_margin()(i) < 1.000001 * required,
              "Underflow in normalized feedback must not flatten the physical input margin");
    }
}

void test_undisturbed_equality_and_recovery() {
    const Matrix identity = Matrix::Identity(2, 2);
    const Matrix A = (Matrix(2, 2) << 0.25, 0, 0, 0.5).finished();
    const DiscreteStateSpace model{A, identity, identity, Matrix::Zero(2, 2), 0.1};
    const Vector limit = (Vector(2) << 1, 0).finished();
    const Vector width = (Vector(2) << 0.125, 0).finished();
    for (bool explicit_solver : {false, true}) {
        TubeLinearMpc mpc(model, identity, identity, Matrix::Zero(2, 2), 1, -limit, limit,
                           -0.125 * identity, width, -limit, limit,
                           precise_options(explicit_solver));
        check(mpc.preparation_status() == NumericalStatus::success &&
                  mpc.tube_contraction() < 1 && mpc.tube_terms() > 0,
              "The unsupported state and input equalities survive tube tightening");
        check(mpc.tube_generators().cols() == mpc.tube_terms() &&
                  mpc.tube_generators().row(1).isZero(0) &&
                  mpc.tube_disturbance_half_width()(1) == 0 && mpc.state_margin()(1) == 0 &&
                  mpc.input_margin()(1) == 0,
              "Only the disturbance-supported coordinate supplies generators or margins");

        const auto first = mpc.update((Vector(2) << 0.5, 0).finished());
        check(first.complete() && first.command && mpc.nominal_state(),
              "The first equality-constrained plan succeeds");
        check(first.nominal_states.row(1).isZero(0) && first.nominal_inputs.row(1).isZero(0) &&
                  (*first.command)(1) == 0 && (*mpc.nominal_state())(1) == 0,
              "The first nominal and applied values satisfy both equalities exactly");
        const Vector next_center = *mpc.nominal_state();
        const Vector expected_disturbance = (Vector(2) << 0.0625, 0).finished();
        const Vector admissible = (Vector(2) << 0.125, 0).finished() + *first.command +
                                  expected_disturbance;
        Vector inadmissible = admissible;
        inadmissible(1) = 0x1p-40;
        const auto rejected = mpc.update(inadmissible);
        check(rejected.status == NumericalStatus::infeasible && !rejected.command &&
                  rejected.disturbance && (*rejected.disturbance)(1) == 0x1p-40 &&
                  mpc.nominal_state() && (*mpc.nominal_state() - next_center).isZero(0),
              "An unexpected disturbance on the unsupported axis cannot commit controller state");

        const auto recovered = mpc.update(admissible);
        check(recovered.complete() && recovered.command && recovered.disturbance &&
                  recovered.nominal_states.row(1).isZero(0) &&
                  recovered.nominal_inputs.row(1).isZero(0) && (*recovered.command)(1) == 0,
              "A corrected measurement recovers while preserving exact equalities");
        check((*recovered.disturbance - expected_disturbance).isZero(0),
              "A rejected query leaves the previous measurement prediction intact");
    }
}

void test_structural_disturbance_reachability() {
    // The stored product may round to one, but the exact coupling is -2^-104.
    Matrix A = Matrix::Zero(2, 2);
    A(1, 0) = -1;
    const Matrix B = (Matrix(2, 1) << 0, 1.0 + 0x1p-52).finished();
    const Matrix K = (Matrix(1, 2) << 1.0 - 0x1p-52, 0).finished();
    const Matrix identity = Matrix::Identity(2, 2);
    const DiscreteStateSpace model{A, B, identity, Matrix::Zero(2, 1), 0.1};
    const Vector width = (Vector(2) << 0.125, 0).finished();
    const Vector limit = (Vector(2) << 2, 0).finished();
    const TubeLinearMpc cancelled(model, identity, scalar(1), identity, 1, one(-1), one(1), K,
                                 width, -limit, limit);
    check(cancelled.preparation_status() == NumericalStatus::infeasible &&
              cancelled.tube_disturbance_half_width()(1) > 0 && cancelled.state_margin()(1) > 0,
          "A rounded zero in A+B*K cannot prove the second axis is undisturbed");

    // The disturbance travels through A from axis 0 to 1, then through K and B
    // from axis 1 to 2. Axis 3 has no disturbance path.
    Matrix delayed_A = Matrix::Zero(4, 4);
    delayed_A(1, 0) = 0.25;
    Matrix delayed_B = Matrix::Zero(4, 1);
    delayed_B(2, 0) = 1;
    Matrix delayed_K = Matrix::Zero(1, 4);
    delayed_K(0, 1) = 0.125;
    Vector delayed_width = Vector::Zero(4);
    delayed_width(0) = 0.125;
    const Matrix state_weight = Matrix::Identity(4, 4);
    const DiscreteStateSpace delayed_model{delayed_A, delayed_B, state_weight,
                                          Matrix::Zero(4, 1), 0.1};
    const TubeLinearMpc delayed(delayed_model, state_weight, scalar(1), state_weight, 1,
                               one(-1), one(1), delayed_K, delayed_width);
    check(delayed.preparation_status() == NumericalStatus::success &&
              delayed.tube_disturbance_half_width()(1) > 0 &&
              delayed.tube_disturbance_half_width()(2) > 0 &&
              delayed.tube_disturbance_half_width()(3) == 0 &&
              delayed.tube_generators().cols() == 3 * delayed.tube_terms(),
          "Support closure includes indirect A and K-to-B paths");
    check(delayed.state_margin()(2) >= 1.0 / 256.0 && delayed.state_margin()(3) == 0 &&
              delayed.input_margin()(0) >= 1.0 / 256.0 &&
              delayed.tube_generators().row(3).isZero(0),
          "Delayed disturbance and feedback support agree with the exact two-hop impulse");
}

void test_unstable_undisturbed_mode() {
    const Matrix identity = Matrix::Identity(2, 2);
    const Matrix A = (Matrix(2, 2) << 0, 0, 0, 1.125).finished();
    const DiscreteStateSpace model{A, identity, identity, Matrix::Zero(2, 2), 0.1};
    TubeLinearMpc mpc(model, identity, identity, identity, 1, -Vector::Ones(2),
                       Vector::Ones(2), Matrix::Zero(2, 2), (Vector(2) << 0.125, 0).finished());
    check(mpc.preparation_status() == NumericalStatus::tolerance_not_met,
          "An unstable undisturbed mode invalidates the full closed-loop contraction");
    const auto rejected = mpc.update(Vector::Zero(2));
    check(rejected.status == NumericalStatus::tolerance_not_met && !rejected.command &&
              !mpc.nominal_state(),
          "A stable disturbance-supported block alone cannot enable a command");
}

void test_coupled_undisturbed_modes() {
    Matrix A = Matrix::Zero(3, 3);
    A.diagonal() << 0.5, 0.25, 0.25;
    A(1, 2) = 2.0;
    const Matrix identity = Matrix::Identity(3, 3);
    const Matrix zero = Matrix::Zero(3, 3);
    const DiscreteStateSpace model{A, identity, identity, zero, 0.1};
    const Vector w = (Vector(3) << 0.125, 0, 0).finished();
    const TubeLinearMpc mpc(model, identity, identity, identity, 1, -Vector::Ones(3),
                             Vector::Ones(3), zero, w);
    check(mpc.preparation_status() == NumericalStatus::success && mpc.tube_terms() >= 3,
          "A coupled undisturbed block still needs a full closed-loop contraction proof");
    check(mpc.tube_generators().cols() == mpc.tube_terms() &&
              mpc.tube_generators().bottomRows(2).isZero(0) &&
              mpc.state_margin().tail(2).isZero(0) && mpc.state_margin()(0) >= 0.25,
          "Compact disturbance generators also apply with a dense stability check");
}

void test_saturation_and_physical_bounds() {
    TubeLinearMpc mpc(scalar_model(), scalar(1), scalar(1), scalar(2), 1, one(-0.3), one(0.3),
                      scalar(-0.25), one(0.1), one(-2), one(2), precise_options());
    double measured = 1.5;
    for (int k = 0; k < 15; ++k) {
        const auto result = mpc.update(one(measured));
        check(result.complete() && result.command, "Saturated tube plan");
        const double command = (*result.command)(0);
        check(command >= -0.3 - 1e-7 && command <= 0.3 + 1e-7, "Hard input bounds");
        check(std::abs(measured) <= 2 + 1e-7, "Hard state bounds");
        if (k == 0) {
            near(result.nominal_inputs(0, 0), -0.25, 3e-6, "Tightened saturation");
            near(command, -0.25, 3e-6, "Initial saturated command");
        }
        measured = 0.75 * measured + command + (k % 2 ? -0.1 : 0.1);
    }
}

void test_invalid_and_unprepared() {
    bool rejected = false;
    try {
        TubeLinearMpc bad(scalar_model(), scalar(1), scalar(1), scalar(2), 1, one(-1), one(1),
                          scalar(-0.25), one(-0.1));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Negative disturbance width rejected");
    auto valid = scalar_controller();
    const auto first = valid.update(one(0.8));
    check(first.complete(), "Valid before malformed update");
    const double center = (*valid.nominal_state())(0);
    rejected = false;
    try {
        valid.update(one(std::numeric_limits<double>::quiet_NaN()));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Nonfinite measurement rejected");
    near((*valid.nominal_state())(0), center, 0, "Malformed update preserves center");

    TubeLinearMpc empty_input(scalar_model(), scalar(1), scalar(1), scalar(2), 1, one(-0.04),
                              one(0.04), scalar(-0.25), one(0.1));
    check(empty_input.preparation_status() == NumericalStatus::infeasible,
          "Empty tightened input interval");
    const auto no_input = empty_input.update(one(0));
    check(no_input.status == NumericalStatus::infeasible && !no_input.complete() &&
              !no_input.command && !empty_input.nominal_state(),
          "Unprepared update is atomic");

    TubeLinearMpc empty_state(scalar_model(), scalar(1), scalar(1), scalar(2), 1, one(-1), one(1),
                              scalar(-0.25), one(0.1), one(-0.1), one(0.1));
    check(empty_state.preparation_status() == NumericalStatus::infeasible,
          "Empty tightened state interval");

    TubeLinearMpc unstable(scalar_model(1.5), scalar(1), scalar(1), scalar(2), 1, one(-1), one(1),
                           scalar(0), one(0.1));
    check(unstable.preparation_status() == NumericalStatus::tolerance_not_met,
          "Unstable closed loop cannot establish contraction");
    const auto no_tube = unstable.update(one(0));
    check(no_tube.status == NumericalStatus::tolerance_not_met && !no_tube.command &&
              !unstable.nominal_state(),
          "Unproved tube cannot issue command");

    auto bounded = scalar_controller();
    const auto outside = bounded.update(one(2.1));
    check(outside.status == NumericalStatus::infeasible && !outside.command &&
              !bounded.nominal_state(),
          "Initial physical state bound");
    check(bounded.update(one(0)).complete(), "Recovery from initial infeasibility");
    // x[0] is checked against the physical bound. The tightened bound starts at x[1].
    auto edge = scalar_controller();
    check(edge.update(one(1.9)).complete(), "Initial state need not satisfy tightened bound");
}

void test_limited_explicit_and_unrepresentable_cost() {
    auto options = precise_options(true);
    options.explicit_solver->max_active_sets = 1;
    TubeLinearMpc partial(scalar_model(), scalar(1), scalar(1), scalar(2), 1, one(-0.3), one(0.3),
                          scalar(-0.25), one(0.1), one(-2), one(2), options);
    check(partial.preparation_status() != NumericalStatus::success,
          "Enumeration budget is limited");
    const auto interior = partial.update(one(0));
    check(interior.complete() && interior.command && interior.region_index,
          "Verified interior region remains usable");
    near((*interior.command)(0), 0, 1e-12, "Interior command");
    partial.reset();
    const auto missing = partial.update(one(1.5));
    check(!missing.complete() && !missing.command && !partial.nominal_state(),
          "Uncovered saturated region cannot issue a command");
    check(missing.status == NumericalStatus::max_iterations ||
              missing.status == NumericalStatus::numerical_failure ||
              missing.status == NumericalStatus::tolerance_not_met,
          "Uncovered region reports a numerical or enumeration limit");

    const DiscreteStateSpace large_input{scalar(0), scalar(2), scalar(1), scalar(0), 0.1};
    TubeLinearMpc overflow(large_input, scalar(1), scalar(1),
                           scalar(std::numeric_limits<double>::max()), 1, one(-1), one(1),
                           scalar(0), one(0));
    check(overflow.preparation_status() == NumericalStatus::numerical_failure,
          "Unrepresentable condensed cost");
    check(!overflow.update(one(0)).command && !overflow.nominal_state(),
          "Unrepresentable cost cannot issue a command");

    const DiscreteStateSpace rank_one{scalar(0), (Matrix(1, 2) << 1, 1).finished(), scalar(1),
                                      Matrix::Zero(1, 2), 0.1};
    TubeLinearMpc rounded(rank_one, scalar(1), Matrix::Identity(2, 2), scalar(std::ldexp(1., 60)),
                          1, -Vector::Ones(2), Vector::Ones(2), Matrix::Zero(2, 1), one(0));
    check(rounded.preparation_status() == NumericalStatus::numerical_failure,
          "Rounded rank-one Hessian rejected");
    check(!rounded.update(one(0)).command && !rounded.nominal_state(),
          "Rounded Hessian cannot issue a command");
}

void test_runtime_ignores_unreported_cost_but_checks_dynamics() {
    for (bool explicit_solver : {false, true}) {
        const auto options = precise_options(explicit_solver);
        const double measurement = std::ldexp(1.0, 600);
        TubeLinearMpc constant_cost(scalar_model(0), scalar(1), scalar(1), scalar(0), 1,
                                    one(-1), one(1), scalar(0), one(0), {}, {}, options);
        const auto result = constant_cost.update(one(measurement));
        check(result.complete() && result.command && constant_cost.nominal_state() &&
                  result.nominal_states.allFinite() && result.nominal_inputs.allFinite() &&
                  result.error.allFinite() && !result.disturbance,
              "Unreported constant stage cost cannot reject a finite nominal plan");
        near(result.nominal_states(0, 0), measurement, 0, "Large initial nominal center");
        near(result.nominal_states(0, 1), 0, 0, "Exact next nominal center");
        near((*result.command)(0), 0, 0, "Exact optimum is the zero command");
        near((*constant_cost.nominal_state())(0), 0, 0, "Next center committed");
        const auto next = constant_cost.update(one(0));
        check(next.complete() && next.disturbance,
              "Successful update commits a finite measurement prediction");
        near((*next.disturbance)(0), 0, 0, "Zero next-sample disturbance");

        TubeLinearMpc overflow(scalar_model(2), scalar(0), scalar(1), scalar(0), 1,
                               one(-1), one(1), scalar(-2), one(0), {}, {}, options);
        check(overflow.preparation_status() == NumericalStatus::success,
              "The finite condensed problem and ancillary tube prepare successfully");
        const auto rejected = overflow.update(one(std::ldexp(1.0, 1023)));
        check(rejected.status == NumericalStatus::numerical_failure && !rejected.command &&
                  !overflow.nominal_state(),
              "An unrepresentable state transition cannot issue a command or advance state");
        const auto recovered = overflow.update(one(0));
        check(recovered.complete() && recovered.command && !recovered.disturbance,
              "Rejected propagation leaves the initial controller transaction untouched");
    }
}
} // namespace

int main() {
    test_scalar_and_backends();
    test_coupled_support();
    test_transaction_and_reset();
    test_zero_disturbance();
    test_subnormal_disturbance_width();
    test_normalized_gain_underflow();
    test_undisturbed_equality_and_recovery();
    test_structural_disturbance_reachability();
    test_unstable_undisturbed_mode();
    test_coupled_undisturbed_modes();
    test_saturation_and_physical_bounds();
    test_invalid_and_unprepared();
    test_limited_explicit_and_unrepresentable_cost();
    test_runtime_ignores_unreported_cost_but_checks_dynamics();
}

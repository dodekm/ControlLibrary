#include <control_library/steady_state_target.hpp>

#include <control_library/mpc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Function> void require_invalid(Function function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected std::invalid_argument");
}

Vector scalar(double value) {
    return Vector::Constant(1, value);
}

QuadraticProgramOptions accurate() {
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-10;
    return options;
}

DiscreteStateSpace thermal_model() {
    return {scalar(0.75), scalar(0.5), scalar(1.), scalar(0.2), 1.};
}

SteadyStateBounds heater_bounds() {
    SteadyStateBounds bounds;
    bounds.input_lower = scalar(0.);
    bounds.input_upper = scalar(1.);
    return bounds;
}

SteadyStateTargetRequest thermal_request(double reference) {
    SteadyStateTargetRequest request;
    request.reference = scalar(reference);
    request.state_offset = scalar(0.125);
    request.output_offset = scalar(0.1);
    return request;
}

void test_scalar_projection_and_reuse() {
    // At equilibrium x = 2u + 0.5, y = 2.2u + 0.6. Projection on the
    // achievable output interval gives an independent scalar solution.
    const auto model = thermal_model();
    auto bounds = heater_bounds();
    const PreparedSteadyStateTarget selector(model, scalar(1.), bounds, {}, accurate());
    for (int i = -10; i <= 40; ++i) {
        const double r = i * 0.1;
        const double u = std::clamp((r - 0.6) / 2.2, 0., 1.);
        const auto result = selector.solve(thermal_request(r));
        require(result.complete() && result.target, "Nearest scalar target failed");
        require(std::abs(result.target->input(0) - u) < 1e-8, "Unexpected scalar input");
        require(std::abs(result.target->state(0) - (2. * u + 0.5)) < 1e-8, "Wrong target state");
        require(std::abs(result.target->output(0) - (2.2 * u + 0.6)) < 1e-8, "Wrong output");
        require(result.equilibrium_residual < 1e-8, "Unbalanced target");
        require(std::abs(result.output_error - std::abs(2.2 * u + 0.6 - r)) < 1e-8,
                "Incorrect reported tracking error");
    }
    bounds.state_upper = scalar(1.5);
    const auto state_limited =
        PreparedSteadyStateTarget(model, scalar(1.), bounds, {}, accurate())
            .solve(thermal_request(5.));
    require(state_limited.target && std::abs(state_limited.target->input(0) - 0.5) < 1e-8,
            "State bound not enforced");
    bounds.output_upper = scalar(1.15);
    const PreparedSteadyStateTarget capped(model, scalar(1.), bounds, {}, accurate());
    const auto limited = capped.solve(thermal_request(2.));
    require(limited.target && std::abs(limited.target->input(0) - 0.25) < 1e-8,
            "Output bound not enforced");
    auto request = thermal_request(2.);
    request.mode = SteadyStateTargetMode::exact;
    const auto impossible = capped.solve(request);
    require(impossible.status == NumericalStatus::infeasible && !impossible.target,
            "Exact reference outside output box must not be clipped");
    request.state_offset = {};
    request.output_offset = {};
    request.reference = scalar(1.1);
    const auto changed = capped.solve(request);
    require(changed.target && std::abs(changed.target->input(0) - 0.5) < 1e-8,
            "Offsets or bounds persisted from an earlier request");
}

void test_distinct_weights_and_modes() {
    // x+ = u1 + u2; y = x. Preferred u = [0.2, 0.1]. In nearest
    // mode stationarity gives u1 - 0.2 = 3(u2 - 0.1) = 2(1.3 - y).
    const DiscreteStateSpace model{scalar(0.), Matrix::Ones(1, 2), scalar(1.), Matrix::Zero(1, 2),
                                   1.};
    const PreparedSteadyStateTarget selector(model, scalar(2.), {}, Eigen::Vector2d(1., 3.),
                                             accurate());
    SteadyStateTargetRequest request;
    request.reference = scalar(1.3);
    request.preferred_input = Eigen::Vector2d(0.2, 0.1);
    const auto nearest = selector.solve(request);
    require(nearest.target && std::abs(nearest.target->input(0) - (0.2 + 6. / 11.)) < 1e-8 &&
                std::abs(nearest.target->input(1) - (0.1 + 2. / 11.)) < 1e-8,
            "Weighted approximation does not satisfy stationarity");
    request.mode = SteadyStateTargetMode::exact;
    const auto exact = selector.solve(request);
    require(exact.target && exact.output_error < 1e-8 &&
                (exact.target->input - Eigen::Vector2d(0.95, 0.35)).norm() < 1e-8,
            "Unexpected exact-reference allocation");
}

void test_integrator_and_multiple_outputs() {
    // I-A is singular. Equilibrium requires u = 0.2; the minimizer of
    // (x-1)^2 + 2*(2x-4)^2 is 17/9.
    const DiscreteStateSpace model{scalar(1.), scalar(1.), Eigen::Vector2d(1., 2.),
                                   Matrix::Zero(2, 1), 0.5};
    SteadyStateTargetRequest request;
    request.state_offset = scalar(-0.2);
    request.reference = Eigen::Vector2d(1., 4.);
    const PreparedSteadyStateTarget selector(model, Eigen::Vector2d(1., 2.), {}, {}, accurate());
    const auto result = selector.solve(request);
    require(result.target && std::abs(result.target->state(0) - 17. / 9.) < 1e-8 &&
                std::abs(result.target->input(0) - 0.2) < 1e-8,
            "Singular I-A or multiple output objective mishandled");
}

void test_coupled_box_corner() {
    // Elimination gives y1 = 71 u1/60 + 0.6 u2 + 7/75 and
    // y2 = 29 u1/120 + 0.4 u2 + 13/600. At this optimum y1 and u2
    // are at their upper bounds; both KKT multipliers are positive.
    Matrix A(2, 2), B(2, 2), C(2, 2), D(2, 2);
    A << 0.7, 0.1, 0., 0.6;
    B << 0.3, 0.1, 0.1, 0.2;
    C << 1., 0.2, -0.1, 1.;
    D << 0.05, 0., 0.1, -0.05;
    using V = Eigen::Vector2d;
    const SteadyStateBounds bounds{V(-0.2, -0.2), V(0.8, 0.7), V(-0.3, -0.1),
                                   V(0.7, 0.8), V(-0.1, -0.1), V(0.85, 0.45)};
    const PreparedSteadyStateTarget selector({A, B, C, D, 1.}, V(2., 0.8), bounds, V(0.05, 0.1));
    const auto result =
        selector.solve({V(1.1, 1.1), V(0.03, -0.02), V(0.02, 0.08), V(0.1, 0.3)});
    require(result.target && (result.target->input - V(83. / 355., 0.8)).norm() < 1e-5,
            "Incorrect coupled equilibrium with active output and input constraints");
}

void test_gapped_bounds_and_exact_reuse() {
    using V = Eigen::Vector3d;
    const Matrix identity = Matrix::Identity(3, 3);
    const DiscreteStateSpace model{Matrix::Zero(3, 3), identity, identity, Matrix::Zero(3, 3), 1.0};
    const double inf = std::numeric_limits<double>::infinity();
    SteadyStateBounds bounds;
    bounds.state_upper = V(inf, 1.0, inf);
    bounds.input_lower = V(-inf, -inf, -1.0);
    bounds.output_upper = V(0.5, inf, inf);
    const PreparedSteadyStateTarget selector(model, V::Ones(), bounds, {}, accurate());

    SteadyStateTargetRequest request;
    request.state_offset = V(0.1, -0.05, 0.2);
    request.output_offset = V(0.0, 0.15, 0.1);
    request.reference = V(2.0, 2.0, -2.0);
    const auto check_target = [&](const SteadyStateTargetResult& result, const V& output) {
        require(result.complete() && result.target, "Expected a feasible gapped-bound equilibrium");
        require((result.target->output - output).norm() < 1e-8 &&
                    (result.target->state + request.output_offset - output).norm() < 1e-8 &&
                    (result.target->input + request.state_offset + request.output_offset -
                     output).norm() < 1e-8 &&
                    result.target->state(1) <= 1.0 && result.target->input(2) >= -1.0 &&
                    result.equilibrium_residual < 1e-8,
                "A one-sided state, input, or output bound selected the wrong physical coordinate");
    };
    const auto nearest = selector.solve(request);
    check_target(nearest, V(0.5, 1.15, -0.7));

    request.mode = SteadyStateTargetMode::exact;
    request.reference = V(0.25, 0.75, -0.6);
    check_target(selector.solve(request), request.reference);
    request.reference(0) = 0.75;
    const auto infeasible = selector.solve(request);
    require(infeasible.status == NumericalStatus::infeasible && !infeasible.target,
            "An exact request outside the output box cannot be clipped");

    request.mode = SteadyStateTargetMode::nearest;
    request.reference = V(2.0, 2.0, -2.0);
    const auto repeated = selector.solve(request);
    check_target(repeated, V(0.5, 1.15, -0.7));
    require(repeated.iterations == nearest.iterations,
            "Alternating target modes does not persist bounds between calls");
}

void test_unbounded_input_step_budget() {
    // The unbounded input row contributes to the splitting metric even
    // though its signed multiplier is zero. With the row's penalty, the
    // first relaxed input is 1.6/(1 + rho + sigma), which passes the
    // 0.5 stationarity tolerance and lets the solver polish to input 1.
    const DiscreteStateSpace model{scalar(0.0), scalar(0.0), scalar(0.0), scalar(0.0), 1.0};
    QuadraticProgramOptions options;
    options.absolute_tolerance = 0.5;
    options.relative_tolerance = 0.0;
    options.max_iterations = 1;
    const PreparedSteadyStateTarget selector(model, scalar(1.0), {}, scalar(1.0), options);
    SteadyStateTargetRequest request;
    request.reference = scalar(0.0);
    request.preferred_input = scalar(1.0);
    const auto result = selector.solve(request);
    require(result.complete() && result.target && result.iterations == 1 &&
                std::abs(result.target->input(0) - 1.0) < 1e-12,
            "An implicit unbounded row must retain its splitting weight");
}

void test_constrained_closed_loop() {
    const auto model = thermal_model();
    const auto bounds = heater_bounds();
    auto request = thermal_request(1.7);
    request.mode = SteadyStateTargetMode::exact;
    const auto result =
        PreparedSteadyStateTarget(model, scalar(1.), bounds, {}, accurate()).solve(request);
    require(result.target && result.output_error < 1e-8, "No feasible thermal target");
    const auto& target = *result.target;
    const LinearMpc mpc(model, scalar(1.), scalar(0.1), scalar(2.), 5,
                        bounds.input_lower - target.input, bounds.input_upper - target.input);
    double x = 0., y = 0.;
    bool saturated = false;
    for (int k = 0; k < 60; ++k) {
        const auto move = mpc.plan(scalar(x) - target.state).first_input();
        require(move.has_value(), "Deviation MPC failed");
        const double u = target.input(0) + (*move)(0);
        require(u >= -1e-10 && u <= 1. + 1e-10, "Physical heater bound violated");
        saturated = saturated || u > 1. - 1e-7;
        y = x + 0.2 * u + 0.1;
        x = 0.75 * x + 0.5 * u + 0.125;
    }
    require(saturated && std::abs(y - 1.7) < 1e-6 && std::abs(x - 1.5) < 1e-6,
            "Thermal tracking with a known constant disturbance failed");
}

void test_projected_input_balance_certificate() {
    // At equilibrium of the integrator, u = -d/B independent of x.
    // A sub-tolerance input bound error amplified by B must not be hidden
    // after clamping that candidate, even at a very large reference state.
    for (double gain : {1e6, 1e8}) {
        const DiscreteStateSpace model{scalar(1.), scalar(gain), scalar(1.), scalar(0.), 1.};
        for (double side : {-1., 1.}) {
            SteadyStateBounds bounds;
            if (side > 0.) bounds.input_lower = scalar(0.);
            else bounds.input_upper = scalar(0.);
            const PreparedSteadyStateTarget selector(model, scalar(1.), bounds);
            for (double magnitude : {0.1, 1.}) {
                for (auto mode : {SteadyStateTargetMode::nearest, SteadyStateTargetMode::exact}) {
                    SteadyStateTargetRequest request;
                    request.mode = mode;
                    request.reference = scalar(1e6);
                    request.state_offset = scalar(side * magnitude);
                    const auto impossible = selector.solve(request);
                    require(impossible.status == NumericalStatus::tolerance_not_met &&
                                !impossible.target && !impossible.complete() &&
                                std::abs(impossible.equilibrium_residual - magnitude) < 1e-12,
                            "Clamping an amplified input error must not publish a false equilibrium");

                    request.state_offset *= -1.;
                    const auto feasible = selector.solve(request);
                    const double expected = side * magnitude / gain;
                    require(feasible.complete() && feasible.target &&
                                std::abs(feasible.target->input(0) / expected - 1.) < 1e-8 &&
                                std::abs(feasible.target->state(0) - 1e6) < 1e-6 &&
                                feasible.equilibrium_residual < 1e-8,
                            "Feasible mirrored offsets retain the analytical balance target");
                    require(std::abs(gain * feasible.target->input(0) +
                                     request.state_offset(0)) < 1e-8,
                            "Independent integrator equilibrium reference");
                }
            }
        }
    }

    // Near-integrating dynamics have a small but nonzero balance coefficient.
    // Powers of two give an exact independent physical reference.
    const DiscreteStateSpace model{scalar(1. - 0x1p-20), scalar(0x1p20),
                                   scalar(1.), scalar(0.), 1.};
    SteadyStateBounds bounds;
    bounds.input_lower = scalar(0.);
    const PreparedSteadyStateTarget selector(model, scalar(1.), bounds);
    SteadyStateTargetRequest request;
    request.reference = scalar(0x1p20);
    request.state_offset = scalar(.25);
    for (auto mode : {SteadyStateTargetMode::nearest, SteadyStateTargetMode::exact}) {
        request.mode = mode;
        const auto result = selector.solve(request);
        require(result.complete() && result.target &&
                    std::abs(result.target->state(0) - 0x1p20) < 1e-6 &&
                    std::abs(result.target->input(0) - .75 * 0x1p-20) < 1e-12 &&
                    result.equilibrium_residual < 1e-8,
                "A valid near-integrator equilibrium remains verifiable");
    }
}

void test_exact_physical_certification_after_cancellation() {
    const double h=0x1p60;
    const Vector one=scalar(1.0);
    SteadyStateBounds fixed;
    fixed.state_lower=fixed.state_upper=one;
    fixed.input_lower=fixed.input_upper=one;
    // Fixed x=u=1 and state_offset=1 give a genuine equilibrium of Ax+Bu=0.
    // Its exact output H*x + u - H is 1, not the rounded expression 0.
    // An exact request for y=0 must not publish that target.
    const DiscreteStateSpace output_plant{scalar(0.0),scalar(0.0),scalar(h),scalar(1.0),1.0};
    const PreparedSteadyStateTarget output_selector(output_plant,one,fixed);
    SteadyStateTargetRequest request;
    request.mode=SteadyStateTargetMode::exact;request.reference=scalar(0.0);
    request.state_offset=one;request.output_offset=scalar(-h);
    const auto wrong_output=output_selector.solve(request);
    require(wrong_output.status==NumericalStatus::tolerance_not_met && !wrong_output.target &&
                wrong_output.equilibrium_residual==0.0 && wrong_output.output_error==1.0,
            "Large cancelling output terms must not certify a false exact reference");
    // An output may round to the exact reference yet have a represented
    // physical tracking defect. The default relative tolerance permits this
    // example, but the diagnostic must not silently report zero.
    request.reference=scalar(h);request.output_offset=scalar(0.0);
    const auto tolerated=output_selector.solve(request);
    require(tolerated.complete() && tolerated.target && tolerated.target->output(0)==h &&
                tolerated.output_error==1.0,
            "Physical output error is retained before rounding a large returned output");
    // Here the rounded output equals the requested/upper-bound value 1,
    // but its exact excess is twice the explicitly requested absolute tolerance.
    QuadraticProgramOptions strict;
    strict.absolute_tolerance=0x1p-55;strict.relative_tolerance=0.0;
    const DiscreteStateSpace tied_plant{scalar(0.0),scalar(0.0),scalar(1.0),scalar(0x1p-54),1.0};
    const PreparedSteadyStateTarget tied_selector(tied_plant,one,fixed,{},strict);
    request.reference=one;
    const auto tied=tied_selector.solve(request);
    require(tied.status==NumericalStatus::tolerance_not_met && !tied.target &&
                tied.output_error==0x1p-54,
            "Rounded output tie cannot hide a true exact-reference violation beyond tolerance");

    // Conversely H*x + u - H=1 really does reproduce the fixed state 1.
    // Forming either I-A or the physical next state in binary64 loses the
    // identity/small input, but the original equation has zero defect.
    const DiscreteStateSpace balance_plant{scalar(h),scalar(1.0),scalar(1.0),scalar(0.0),1.0};
    const PreparedSteadyStateTarget balance_selector(balance_plant,one,fixed);
    request.state_offset=scalar(-h);request.output_offset=scalar(0.0);request.reference=one;
    const auto valid=balance_selector.solve(request);
    require(valid.complete() && valid.target && valid.equilibrium_residual==0.0 &&
                valid.target->state(0)==1.0 && valid.target->input(0)==1.0 && valid.target->output(0)==1.0,
            "Exact original physical balance must recover a feasible cancelling equilibrium");
    // Strictly triangular nilpotent A with fixed state x=[0,1,1,1].
    // The true first update is H+1-H=1, so that state's equilibrium
    // defect is one even though both rounded row evaluations give zero.
    Matrix a=Matrix::Zero(4,4);a.row(0)<<0.0,h,1.0,-h;
    Vector x=Vector::Ones(4);x(0)=0.0;
    fixed.state_lower=fixed.state_upper=x;
    const DiscreteStateSpace coupled{a,Matrix::Zero(4,1),Matrix::Zero(1,4),scalar(0.0),1.0};
    const PreparedSteadyStateTarget coupled_selector(coupled,one,fixed);
    request.reference=scalar(0.0);request.state_offset=x;
    const auto wrong_balance=coupled_selector.solve(request);
    require(wrong_balance.status==NumericalStatus::tolerance_not_met && !wrong_balance.target &&
                wrong_balance.equilibrium_residual==1.0 && wrong_balance.output_error==0.0,
            "Large cancelling balance terms must not certify a false physical equilibrium");
}

void test_no_target_on_failure() {
    auto model = thermal_model();
    auto options = accurate();
    options.max_iterations = 1;
    auto request = thermal_request(9.);
    request.mode = SteadyStateTargetMode::exact;
    const auto unresolved =
        PreparedSteadyStateTarget(model, scalar(1.), heater_bounds(), {}, options).solve(request);
    require(unresolved.status == NumericalStatus::max_iterations && !unresolved.target,
            "Exhaustion is neither a target nor an infeasibility certificate");
    model.A(0, 0) = 1.;
    model.B(0, 0) = 0.;
    const auto contradiction = PreparedSteadyStateTarget(model, scalar(1.)).solve(request);
    require(contradiction.status == NumericalStatus::infeasible && !contradiction.target,
            "Contradictory balance should be detected");
    request.reference = scalar(std::numeric_limits<double>::max());
    const auto overflow = PreparedSteadyStateTarget(thermal_model(), scalar(2.)).solve(request);
    require(overflow.status == NumericalStatus::numerical_failure && !overflow.target,
            "Nonfinite objective passed");
}

void test_autonomous_zero_input_target() {
    // Unique autonomous forced equilibrium: (1-.5)x=1, y=3x+.25.
    const DiscreteStateSpace stable{Matrix::Constant(1,1,.5),Matrix(1,0),
        Matrix::Constant(1,1,3.),Matrix(1,0),1.};
    const PreparedSteadyStateTarget stable_selector(stable,scalar(1.),{},{},accurate());
    SteadyStateTargetRequest request;request.reference=scalar(4.);
    request.state_offset=scalar(1.);request.output_offset=scalar(.25);
    auto fit=stable_selector.solve(request);
    require(fit.complete()&&fit.target&&fit.target->input.size()==0&&
        std::abs(fit.target->state(0)-2.)<1e-8&&std::abs(fit.target->output(0)-6.25)<1e-8&&
        fit.equilibrium_residual<1e-8&&std::abs(fit.output_error-2.25)<1e-8,
        "Autonomous unique equilibrium and nearest output residual");
    request.mode=SteadyStateTargetMode::exact;request.reference=scalar(6.25);
    fit=stable_selector.solve(request);
    require(fit.complete()&&fit.target&&fit.target->input.size()==0&&fit.output_error<1e-8,
        "Autonomous exact attainable reference");
    request.reference=scalar(4.);fit=stable_selector.solve(request);
    require((fit.status==NumericalStatus::infeasible||fit.status==NumericalStatus::max_iterations)&&!fit.target,"Autonomous exact incompatible reference has no verified target");
    request.mode=SteadyStateTargetMode::nearest;
    SteadyStateBounds impossible;impossible.state_upper=scalar(1.);
    fit=PreparedSteadyStateTarget(stable,scalar(1.),impossible,{},accurate()).solve(request);
    require((fit.status==NumericalStatus::infeasible||fit.status==NumericalStatus::max_iterations)&&!fit.target,"Autonomous equilibrium incompatible state bound has no verified target");
    impossible={};impossible.output_upper=scalar(6.);
    fit=PreparedSteadyStateTarget(stable,scalar(1.),impossible,{},accurate()).solve(request);
    require((fit.status==NumericalStatus::infeasible||fit.status==NumericalStatus::max_iterations)&&!fit.target,"Autonomous equilibrium incompatible output bound has no verified target");

    // Existing QP semantics distinguish an explicit output-box
    // contradiction from an unresolved general inconsistent solve.
    request.mode=SteadyStateTargetMode::exact;request.reference=scalar(7.);
    fit=PreparedSteadyStateTarget(stable,scalar(1.),impossible,{},accurate()).solve(request);
    require(fit.status==NumericalStatus::infeasible&&!fit.target,"Autonomous exact reference outside explicit output box is certified infeasible");
    auto short_budget=accurate();short_budget.max_iterations=1;
    request.mode=SteadyStateTargetMode::nearest;request.reference=scalar(4.);
    fit=PreparedSteadyStateTarget(stable,scalar(1.),{},{},short_budget).solve(request);
    require(fit.status==NumericalStatus::max_iterations&&!fit.target,"Autonomous small actual QP budget provides no target or infeasibility certificate");

    // Free equilibrium coordinate: x_1 can be selected subject to bounds,
    // x_2=2 is fixed by the offset. C=[1 1;0 2].
    DiscreteStateSpace mixed{Matrix::Zero(2,2),Matrix(2,0),Matrix(2,2),Matrix(2,0),1.};
    mixed.A.diagonal()<<1.,.5;mixed.C<<1.,1.,0.,2.;
    SteadyStateBounds box;box.state_lower.resize(2);box.state_upper.resize(2);
    box.state_lower<<-1.,-5.;box.state_upper<<1.,5.;
    const PreparedSteadyStateTarget mixed_selector(mixed,Vector::Ones(2),box,{},accurate());
    SteadyStateTargetRequest r;r.reference.resize(2);r.reference<<5.,4.;r.state_offset.resize(2);r.state_offset<<0.,1.;
    auto m=mixed_selector.solve(r);
    require(m.complete()&&m.target&&m.target->input.size()==0&&
        std::abs(m.target->state(0)-1.)<1e-8&&std::abs(m.target->state(1)-2.)<1e-8&&
        std::abs(m.target->output(0)-3.)<1e-8&&std::abs(m.target->output(1)-4.)<1e-8&&std::abs(m.output_error-2.)<1e-8,
        "Autonomous free-coordinate weighted nearest projection");
    r.mode=SteadyStateTargetMode::exact;r.reference(0)=3.;m=mixed_selector.solve(r);
    require(m.complete()&&m.target&&m.target->input.size()==0&&m.output_error<1e-8,"Autonomous exact bounded free equilibrium");
    r.reference(0)=5.;m=mixed_selector.solve(r);
    require((m.status==NumericalStatus::infeasible||m.status==NumericalStatus::max_iterations)&&!m.target,"Autonomous exact outside free equilibrium box has no verified target");
    r.mode=SteadyStateTargetMode::nearest;r.state_offset(0)=1.;m=mixed_selector.solve(r);
    require(m.status==NumericalStatus::infeasible&&!m.target,"Autonomous inconsistent zero balance row");

    // The feature does not reinterpret any nonempty input-specific
    // vectors as ignored data or weaken the required output dimension.
    require_invalid([&]{PreparedSteadyStateTarget bad(stable,scalar(1.),{},scalar(1.));});
    SteadyStateBounds wrong;wrong.input_lower=scalar(0.);
    require_invalid([&]{PreparedSteadyStateTarget bad(stable,scalar(1.),wrong);});
    wrong={};wrong.input_upper=scalar(1.);
    require_invalid([&]{PreparedSteadyStateTarget bad(stable,scalar(1.),wrong);});
    request.preferred_input=scalar(0.);require_invalid([&]{stable_selector.solve(request);});
    require_invalid([&]{PreparedSteadyStateTarget bad(stable,scalar(0.));});
    DiscreteStateSpace no_output{Matrix::Identity(1,1),Matrix(1,0),Matrix(0,1),Matrix(0,0),1.};
    require_invalid([&]{PreparedSteadyStateTarget bad(no_output,Vector{});});
}

void test_invalid_data() {
    const auto model = thermal_model();
    require_invalid([&] { PreparedSteadyStateTarget bad(model, scalar(-1.)); });
    require_invalid([&] { PreparedSteadyStateTarget bad(model, scalar(0.)); });
    require_invalid([&] { PreparedSteadyStateTarget bad(model, scalar(1.), {}, Vector::Ones(2)); });
    auto bounds = heater_bounds();
    bounds.input_upper = scalar(-1.);
    require_invalid([&] { PreparedSteadyStateTarget bad(model, scalar(1.), bounds); });
    bounds.input_upper = scalar(std::numeric_limits<double>::quiet_NaN());
    require_invalid([&] { PreparedSteadyStateTarget bad(model, scalar(1.), bounds); });
    const PreparedSteadyStateTarget selector(model, scalar(1.));
    auto request = thermal_request(1.);
    request.output_offset = Vector::Zero(2);
    require_invalid([&] { selector.solve(request); });
    request.output_offset = scalar(std::numeric_limits<double>::infinity());
    require_invalid([&] { selector.solve(request); });
    request = {};
    require_invalid([&] { selector.solve(request); });
}

} // namespace

int main() {
    test_scalar_projection_and_reuse();
    test_distinct_weights_and_modes();
    test_integrator_and_multiple_outputs();
    test_coupled_box_corner();
    test_gapped_bounds_and_exact_reuse();
    test_unbounded_input_step_budget();
    test_constrained_closed_loop();
    test_projected_input_balance_certificate();
    test_exact_physical_certification_after_cancellation();
    test_no_target_on_failure();
    test_invalid_data();
    test_autonomous_zero_input_target();
}

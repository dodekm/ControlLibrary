#include <control_library/explicit_linear_mpc.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace control_library;

namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void near(double a, double b, double tol, const char* message) {
    check(std::isfinite(a) && std::abs(a - b) <= tol, message);
}
DiscreteStateSpace scalar_model() {
    Matrix A(1, 1), B(1, 1), C(1, 1), D(1, 1);
    A << 1;
    B << 1;
    C << 1;
    D << 0;
    return {A, B, C, D, 0.1};
}
Matrix one(double x) {
    Matrix m(1, 1);
    m << x;
    return m;
}
Vector vec(double x) {
    Vector v(1);
    v << x;
    return v;
}

void test_weight_scale() {
    const Matrix unit = Matrix::Identity(2, 2);
    const DiscreteStateSpace model{unit, unit, unit, Matrix::Zero(2, 2), 0.1};
    for (double scale : {1e-200, 1.0, 1e200}) {
        Matrix Q = scale * unit;
        // A valid symmetric state cost must work in the same units.
        const LinearMpc valid(model, Q, unit, unit, 1, -Vector::Ones(2), Vector::Ones(2));
        check(valid.plan(Vector::Zero(2)).first_input().has_value(), "Scaled symmetric MPC cost");
        // Lower triangle alone looks positive definite, but the symmetric
        // part is indefinite. Horizon one isolates the initial state cost.
        Q(0, 1) = 4.0 * scale;
        bool rejected = false;
        try {
            const LinearMpc invalid(model, Q, unit, unit, 1, -Vector::Ones(2), Vector::Ones(2));
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "MPC must reject asymmetric weights independently of scale");
    }
}

void test_multistep_condensation() {
    const Matrix A = (Matrix(2, 2) << 0.9, 0.3, -0.1, 0.5).finished();
    const Matrix B = (Matrix(2, 2) << 0.4, -0.2, 0.1, 0.3).finished();
    const Matrix Q = (Matrix(2, 2) << 3.0, 0.8, 0.8, 1.0).finished();
    const Matrix R = (Matrix(2, 2) << 2.0, -0.2, -0.2, 1.0).finished();
    const Matrix Qf = (Matrix(2, 2) << 0.8, -0.1, -0.1, 1.7).finished();
    const DiscreteStateSpace model{A, B, Matrix::Identity(2, 2), Matrix::Zero(2, 2), 0.1};
    const Vector upper = Vector::Constant(2, std::numeric_limits<double>::infinity());
    const Vector x = (Vector(2) << 1.0, -0.3).finished();
    for (Eigen::Index horizon : {1, 2, 3, 7}) {
        const auto plan = ExplicitLinearMpc(model, Q, R, Qf, horizon, -upper, upper).plan(x);
        check(plan.complete(), "Unconstrained explicit MPC plan");
        // Independent adjoint check, not a comparison of two solvers using
        // the same condensed Hessian. R > 0 makes stationarity sufficient.
        Vector costate = Qf * plan.states.col(horizon);
        for (Eigen::Index k = horizon; k-- > 0;) {
            const Vector derivative = R * plan.inputs.col(k) + B.transpose() * costate;
            check(derivative.norm() < 1e-10, "Uncondensed input stationarity");
            costate = (Q * plan.states.col(k) + A.transpose() * costate).eval();
        }
    }
}

void test_physical_state_certificate() {
    // At horizon one the minimum-norm feasible command is -x/B when the
    // state must cross zero. A large input map must not turn a 0.05 physical
    // state error into an accepted small normalized QP constraint residual.
    const double inf = std::numeric_limits<double>::infinity();
    for (double gain : {1e6, 1e8, 1e10, 1e12}) {
        auto model = scalar_model();
        model.B(0, 0) = gain;
        for (double sign : {-1., 1.}) {
            const Vector lo = vec(sign < 0. ? 0. : -inf);
            const Vector hi = vec(sign > 0. ? 0. : inf);
            const ExplicitLinearMpc policy(model, one(0), one(1), one(0), 1,
                                             vec(-inf), vec(inf), lo, hi);
            const double x = sign * 0.05, reference = -x / gain;
            const auto plan = policy.plan(vec(x));
            check(plan.complete() && plan.command && plan.region_index,
                  "A valid alternate region should be selected, not discarded");
            near((*plan.command)(0) / reference, 1., 1e-8, "Analytical physical-bound command");
            near(plan.states(0, 1), 0., 1e-9, "Actual state respects the physical limit");
        }
    }

    auto model = scalar_model();
    model.B(0, 0) = 1e8;
    ParametricQuadraticProgramOptions budget;
    budget.max_active_sets = 1;
    const ExplicitLinearMpc partial(model, one(0), one(1), one(0), 1,
                                     vec(-inf), vec(inf), vec(-inf), vec(0.), budget);
    const auto rejected = partial.plan(vec(0.05));
    check(rejected.status == NumericalStatus::max_iterations && !rejected.command &&
              !rejected.region_index && rejected.states.size() == 0,
          "The search may not exceed its preparation budget or expose a bad command");

    model.B(0, 0) = 0.;
    const ExplicitLinearMpc impossible(model, one(0), one(1), one(0), 1,
                                        vec(-inf), vec(inf), vec(-inf), vec(0.));
    const auto infeasible = impossible.plan(vec(0.05));
    check(infeasible.status == NumericalStatus::infeasible && !infeasible.command,
          "An exactly infeasible unactuated constraint preserves its status");
}

void test_rounded_rollout_certificate() {
    // A^2 is exactly zero in real arithmetic. Sequential floating-point
    // propagation of a large state may therefore disagree with its condensed
    // map. Check against the same physical trajectory returned by an unbounded
    // controller, not against an input-map-scaled residual.
    const double inf = std::numeric_limits<double>::infinity();
    Matrix A(2, 2);
    A << 3., -9., 1., -3.;
    check((A * A).isZero(0.), "Nilpotent reference");
    const DiscreteStateSpace model{A, Matrix::Zero(2, 1), Matrix::Identity(2, 2),
                                   Matrix::Zero(2, 1), 1.};
    const Matrix zero = Matrix::Zero(2, 2);
    const Vector lower = (Vector(2) << 0., -inf).finished();
    const Vector upper = Vector::Constant(2, inf);
    const LinearMpc rollout(model, zero, one(1.), zero, 2, vec(-inf), vec(inf));
    const ExplicitLinearMpc policy(model, zero, one(1.), zero, 2,
                                     vec(-inf), vec(inf), lower, upper);
    for (int k : {0, 1, 7, 15, 16, 31}) {
        const Vector initial = (Vector(2) << 0x1p40 + k * 0x1p-12, 0.).finished();
        const auto unbounded = rollout.plan(initial);
        check(unbounded.first_input() && unbounded.inputs.isZero(0.), "Zero-cost rollout");
        const auto plan = policy.plan(initial);
        if (unbounded.states(0, 2) < -1e-9) {
            check(plan.status == NumericalStatus::tolerance_not_met && !plan.command &&
                      !plan.region_index && plan.inputs.size() == 0 && plan.states.size() == 0,
                  "No verified command when sequential rollout violates a bound");
        } else {
            check(plan.complete() && plan.command && plan.states(0, 2) >= -1e-9,
                  "A physically feasible rollout remains accepted");
        }
    }
}

void test_reportable_cost_after_overflow() {
    const Matrix unit = one(1.0);
    const Vector limit = vec(1.0);
    const auto report = [&](const Matrix& weight, const Vector& state) {
        const Eigen::Index n = state.size();
        const Matrix zero = Matrix::Zero(n, n);
        const DiscreteStateSpace model{zero, Matrix::Zero(n, 1), Matrix::Identity(n, n),
                                       Matrix::Zero(n, 1), 0.1};
        const LinearMpc online(model, weight, unit, zero, 1, -limit, limit);
        const ExplicitLinearMpc policy(model, weight, unit, zero, 1, -limit, limit);
        return std::make_pair(online.plan(state), policy.plan(state));
    };
    const auto check_cost = [&](const Matrix& weight, const Vector& state, double expected) {
        const auto [online, policy] = report(weight, state);
        const auto u = online.first_input();
        check(u && policy.command && (*u)(0) == 0.0 && (*policy.command)(0) == 0.0 &&
                  online.objective == expected && policy.objective == expected &&
                  online.states.col(1).isZero(0.0) && policy.states.col(1).isZero(0.0),
              "A recovered objective preserves the exact cost, plan and available commands");
    };
    check_cost(unit, vec(0x1p512), 0x1p1023);
    check_cost(one(std::numeric_limits<double>::denorm_min()), vec(0x1p600), 0x1p125);

    const Matrix rank_one = (Matrix(2, 2) << 4.0, -4.0, -4.0, 4.0).finished();
    check_cost(rank_one, Eigen::Vector2d(0x1p1023, 0x1p1023), 0.0);
    Matrix mixed = Matrix::Identity(3, 3);
    mixed.topLeftCorner<2, 2>() = rank_one;
    check_cost(mixed, Eigen::Vector3d(0x1p1023, 0x1p1023, 1.0), 0.5);
    const Matrix annihilated = 0x1p1023 * (Matrix(2, 2) << 1.5, 0.75, 0.75, 0.375).finished();
    check_cost(annihilated, Eigen::Vector2d(0.0, 3.0), 27.0 * 0x1p1019);

    const Matrix finite_rank_one = (Matrix(2, 2) << 1.0, -1.0, -1.0, 1.0).finished();
    check_cost(finite_rank_one,
               Eigen::Vector2d(0x1p530 * (1.0 + 3.0 * 0x1p-52), 0x1p530), 9.0 * 0x1p955);
    const Matrix near_null = (Matrix(3, 3) << 1.0, 3.0, 0.0, 3.0, 9.0, 0.0, 0.0, 0.0, 1.0).finished();
    check_cost(near_null, Eigen::Vector3d(3.0 * 0x1p50 + 1.0, -0x1p50, 1.0), 1.0);
    check_cost(finite_rank_one, Eigen::Vector2d(0x1p30, 0x1p30), 0.0);
    Matrix tolerated_negative = Matrix::Identity(3, 3);
    tolerated_negative(2, 2) = -0x1p-42;
    check_cost(tolerated_negative, Eigen::Vector3d(0x1p470, 1.0, 0x1p491), 0.5);

    Matrix halfway = Matrix::Identity(3, 3);
    halfway(1, 1) = 2.0;
    check_cost(halfway, Eigen::Vector3d(0x1p512, 0x1p485, 0.0), 0x1p1023);
    check_cost(halfway, Eigen::Vector3d(0x1p512, 0x1p485, 0x1p484),
               std::nextafter(0x1p1023, std::numeric_limits<double>::infinity()));

    const auto [online, policy] = report(unit, vec(0x1p513));
    check(online.status == NumericalStatus::numerical_failure &&
              policy.status == NumericalStatus::numerical_failure && !online.first_input() &&
              !policy.command && std::isinf(online.objective) && std::isinf(policy.objective),
          "A genuinely unrepresentable objective withholds both commands");
}
} // namespace

int main() {
    test_multistep_condensation();
    test_weight_scale();
    test_reportable_cost_after_overflow();
    test_physical_state_certificate();
    test_rounded_rollout_certificate();
    ExplicitLinearMpc explicit_mpc(scalar_model(), one(0), one(1), one(1), 1, vec(-0.5), vec(0.5));
    LinearMpc online_mpc(scalar_model(), one(0), one(1), one(1), 1, vec(-0.5), vec(0.5));
    check(explicit_mpc.preparation_status() == NumericalStatus::success &&
              !explicit_mpc.regions().empty(),
          "Offline explicit MPC prepared regions");
    for (double x : {-2.0, -0.75, -0.1, 0.0, 0.4, 1.5}) {
        const auto a = explicit_mpc.plan(vec(x));
        const auto b = online_mpc.plan(vec(x));
        check(a.complete() && a.command.has_value(), "Explicit plan returns verified command");
        const auto online_u = b.first_input();
        check(b.status == NumericalStatus::success && online_u.has_value(),
              "Online reference plan succeeds");
        near((*a.command)(0), (*online_u)(0), 2e-8, "Explicit and online MPC controls agree");
        near(a.objective, b.objective, 2e-8, "Explicit and online MPC costs agree");
        near(a.states(0, 1), b.states(0, 1), 2e-8, "Explicit and online predicted states agree");
    }

    // State constraint x[1] <= 0.25 is active at x[0]=1; optimum is u=-0.75.
    ExplicitLinearMpc state_limited(scalar_model(), one(0), one(1), one(1), 1, vec(-1), vec(1),
                                    vec(-0.25), vec(0.25));
    const auto constrained = state_limited.plan(vec(1));
    check(constrained.complete() && constrained.command.has_value(),
          "State-constrained plan succeeds");
    near((*constrained.command)(0), -0.75, 2e-8, "Hard predicted-state bound changes first move");
    near(constrained.states(0, 1), 0.25, 2e-8, "Predicted state lies on hard bound");
    return 0;
}

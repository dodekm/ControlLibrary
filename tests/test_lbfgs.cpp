#include <control_library/lbfgs.hpp>
#include <control_library/differentiation.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class F> void invalid(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid L-BFGS problem accepted");
}

void verify(const LbfgsResult& fit, const ObjectiveEvaluation& actual,
            const LbfgsOptions& options, std::size_t calls) {
    require(fit.complete() && fit.solution.allFinite() && fit.gradient.allFinite() &&
                fit.objective == actual.value && (fit.gradient - actual.gradient).norm() == 0. &&
                fit.gradient_norm == actual.gradient.cwiseAbs().maxCoeff() &&
                fit.gradient_norm <= options.gradient_tolerance && fit.evaluations == calls &&
                fit.evaluations <= options.maximum_evaluations &&
                fit.iterations <= options.maximum_iterations && fit.stored_pairs <= options.memory &&
                fit.accepted_pairs + fit.skipped_pairs == fit.iterations,
            "Result has actual accepted value/gradient, gradient certificate and bounded history");
}

void analytic_quadratic() {
    Matrix H(2, 2); H << 4., 1., 1., 3.;
    Vector target(2); target << 1.25, -.75;
    Vector initial(2); initial << -5., 7.;
    const auto objective = [&](const Vector& x) {
        const Vector d = x - target;
        const Vector g = H*d;
        return ObjectiveEvaluation{.5*d.dot(g), g};
    };
    LbfgsOptions options;
    std::size_t calls = 0;
    auto fit = solve_lbfgs([&](const Vector& x) { ++calls; return objective(x); }, initial, options);
    verify(fit, objective(fit.solution), options, calls);
    require((fit.solution-target).norm() < 1e-8 && fit.objective < 1e-15 && fit.iterations < 50,
            "Dense positive-definite quadratic agrees with analytical optimum");

    H.setZero(); H.diagonal() << std::scalbn(1., -30), std::scalbn(1., 30);
    target << 3., -4.; initial.setZero();
    options.gradient_tolerance = 1e-15;
    options.initial_inverse_hessian_diagonal = H.diagonal().cwiseInverse();
    calls = 0;
    fit = solve_lbfgs([&](const Vector& x) { ++calls; return objective(x); }, initial, options);
    verify(fit, objective(fit.solution), options, calls);
    require((fit.solution-target).isZero(0.) && fit.iterations == 1 && fit.evaluations == 2,
            "Diagonal inverse-Hessian seed solves the 2^60 condition-number problem without losing weak axis");
}

void nonlinear_and_high_dimensional() {
    Vector initial(2); initial << -1.2, 1.;
    const auto rosenbrock = [](const Vector& x) {
        const double a = 1. - x(0), b = x(1) - x(0)*x(0);
        Vector g(2); g << -2.*a - 400.*x(0)*b, 200.*b;
        return ObjectiveEvaluation{a*a + 100.*b*b, std::move(g)};
    };
    LbfgsOptions options;
    std::size_t calls = 0;
    auto fit = solve_lbfgs([&](const Vector& x) { ++calls; return rosenbrock(x); }, initial, options);
    verify(fit, rosenbrock(fit.solution), options, calls);
    require((fit.solution - Vector::Ones(2)).norm() < 1e-7 && fit.objective < 1e-15 &&
                fit.iterations < 150,
            "Rosenbrock curved valley solved with strong-Wolfe limited memory updates");

    constexpr Eigen::Index n = 4096;
    Vector weights(n), target(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        weights(i) = 1. + static_cast<double>(i % 41) * .2;
        target(i) = static_cast<double>((17*i) % 29 - 14) / 7.;
    }
    const auto high_dimensional = [&](const Vector& x) {
        const Vector d = x - target;
        const Vector g = weights.cwiseProduct(d);
        return ObjectiveEvaluation{.5*d.dot(g), g};
    };
    options.memory = 3;
    calls = 0;
    fit = solve_lbfgs([&](const Vector& x) { ++calls; return high_dimensional(x); },
                      Vector::Zero(n), options);
    verify(fit, high_dimensional(fit.solution), options, calls);
    require((fit.solution-target).cwiseAbs().maxCoeff() < 1e-8 && fit.stored_pairs <= 3 &&
                fit.accepted_pairs > 3 && fit.iterations < 100,
            "4096-dimensional analytical quadratic with fixed three-pair memory");
}

void domain_budgets_and_statuses() {
    Vector initial(1); initial(0) = 2.;
    std::size_t invalid_trials = 0, calls = 0;
    const auto domain = [&](const Vector& x) {
        ++calls;
        if (!(x(0) > 0.)) { ++invalid_trials; throw std::domain_error("positive domain"); }
        const double d = x(0) - .2;
        return ObjectiveEvaluation{d*d, Vector::Constant(1, 2.*d)};
    };
    LbfgsOptions options;
    options.initial_inverse_hessian_diagonal = Vector::Constant(1, 100.);
    auto fit = solve_lbfgs(domain, initial, options);
    const auto actual = domain(fit.solution);
    verify(fit, actual, options, calls - 1);
    require(invalid_trials > 0 && std::abs(fit.solution(0) - .2) < 1e-8,
            "Nonfinite/domain-error trials rejected before successful zoom");

    const auto quadratic = [](const Vector& x) { return ObjectiveEvaluation{x.squaredNorm(), 2.*x}; };
    options = {};
    options.maximum_evaluations = 1;
    fit = solve_lbfgs(quadratic, initial, options);
    require(fit.status == NumericalStatus::max_iterations && fit.iterations == 0 && fit.evaluations == 1,
            "Initial-point-only evaluation budget cannot assert convergence");
    fit = solve_lbfgs(quadratic, Vector::Zero(1), options);
    require(fit.complete() && fit.evaluations == 1 && fit.iterations == 0,
            "A true stationary initial point succeeds at the last available evaluation");
    options.maximum_evaluations = 2;
    options.maximum_iterations = 0;
    fit = solve_lbfgs(quadratic, initial, options);
    require(fit.status == NumericalStatus::max_iterations && fit.evaluations == 1,
            "Zero outer iterations check the initial point only");
    options = {};
    options.maximum_line_search_trials = 1;
    const auto linear = [](const Vector& x) { return ObjectiveEvaluation{x(0), Vector::Ones(1)}; };
    fit = solve_lbfgs(linear, initial, options);
    require(fit.status == NumericalStatus::tolerance_not_met && fit.iterations == 0 &&
                fit.evaluations == 2 && fit.solution(0) == 2.,
            "An Armijo trial alone is not accepted without strong Wolfe curvature");

    options = {};
    const auto nonfinite = [](const Vector& x) {
        return ObjectiveEvaluation{std::numeric_limits<double>::quiet_NaN(), Vector::Zero(x.size())};
    };
    fit = solve_lbfgs(nonfinite, initial, options);
    require(fit.status == NumericalStatus::numerical_failure && fit.evaluations == 1 &&
                std::isnan(fit.objective), "Invalid initial callback cannot report stationary success");
    const auto failed_domain = [](const Vector&) -> ObjectiveEvaluation { throw std::domain_error("bad"); };
    fit = solve_lbfgs(failed_domain, initial, options);
    require(fit.status == NumericalStatus::numerical_failure && fit.evaluations == 1,
            "Initial domain-error callback returns failure");
    invalid([&] { solve_lbfgs({}, initial); });
    invalid([&] { solve_lbfgs(quadratic, Vector()); });
    invalid([&] { solve_lbfgs([](const Vector&) { return ObjectiveEvaluation{1.,Vector::Zero(2)}; }, initial); });
    options.memory = 0;
    invalid([&] { solve_lbfgs(quadratic, initial, options); });
    options = {}; options.wolfe_coefficient = options.armijo_coefficient;
    invalid([&] { solve_lbfgs(quadratic, initial, options); });
    options = {}; options.initial_inverse_hessian_diagonal = Vector::Zero(1);
    invalid([&] { solve_lbfgs(quadratic, initial, options); });
    bool propagated = false;
    try { solve_lbfgs([](const Vector&) -> ObjectiveEvaluation { throw 29; }, initial); }
    catch (int value) { propagated = value == 29; }
    require(propagated, "Non-domain callback exceptions propagate");
}

void numerical_range_and_certification() {
    Vector initial = Vector::Zero(1);
    const auto rounded = [](const Vector& x) {
        const double d = x(0) - 1.;
        return ObjectiveEvaluation{1e20 + d*d, Vector::Constant(1, 2.*d)};
    };
    auto fit = solve_lbfgs(rounded, initial);
    require(!fit.complete() && fit.status == NumericalStatus::tolerance_not_met &&
                fit.iterations == 0 && fit.solution(0) == 0. && fit.gradient_norm == 2.,
            "Rounded equal objective cannot falsely pass negative Armijo decrease");

    const auto huge_linear = [](const Vector& x) {
        return ObjectiveEvaluation{1e308*x(0), Vector::Constant(1,1e308)};
    };
    fit = solve_lbfgs(huge_linear, initial);
    require(!fit.complete() && fit.status == NumericalStatus::tolerance_not_met &&
                fit.iterations == 0 && fit.gradient_norm == 1e308,
            "Overflowing directional products cannot satisfy a constant-slope Wolfe test");

    initial(0) = 1.;
    const double scale = std::scalbn(1., 650);
    const auto scaled = [=](const Vector& x) {
        return ObjectiveEvaluation{(0.5*scale*x(0))*x(0), Vector::Constant(1,scale*x(0))};
    };
    LbfgsOptions options;
    options.initial_inverse_hessian_diagonal = Vector::Constant(1, std::scalbn(1., -650));
    fit = solve_lbfgs(scaled, initial, options);
    require(fit.complete() && fit.solution(0) == 0. && fit.iterations == 1 && fit.accepted_pairs == 1,
            "Normalized curvature pair does not overflow y^T y for huge finite gradient changes");

    const double small = std::scalbn(1., -650);
    const auto tiny_scaled = [=](const Vector& x) {
        return ObjectiveEvaluation{(0.5*small*x(0))*x(0), Vector::Constant(1,small*x(0))};
    };
    options = {};
    options.gradient_tolerance = std::scalbn(1., -700);
    options.initial_inverse_hessian_diagonal = Vector::Constant(1, std::scalbn(1., 650));
    fit = solve_lbfgs(tiny_scaled, initial, options);
    require(fit.complete() && fit.solution(0) == 0. && fit.iterations == 1 && fit.accepted_pairs == 1,
            "Normalized curvature pair does not underflow y^T y for tiny gradients");

    // A curvature pair with an unrepresentable physical scale ratio is
    // rejected, but its independently certified accepted step is retained.
    const double subnormal_curvature = std::scalbn(1., -1070);
    initial(0) = std::scalbn(1., 100);
    const auto weak = [=](const Vector& x) {
        return ObjectiveEvaluation{(.5 * subnormal_curvature * x(0))*x(0),
                                   Vector::Constant(1, subnormal_curvature*x(0))};
    };
    options = {};
    options.gradient_tolerance = std::scalbn(1., -1000);
    options.initial_inverse_hessian_diagonal = Vector::Constant(1, std::scalbn(1., 1000));
    options.initial_step = std::scalbn(1., 70);
    fit = solve_lbfgs(weak, initial, options);
    require(fit.complete() && fit.solution(0) == 0. && fit.skipped_pairs == 1 &&
                fit.stored_pairs == 0 && fit.iterations == 1,
            "Unrepresentable curvature ratio is skipped without discarding a certified step");

    initial(0) = 2.; options = {};
    options.initial_inverse_hessian_diagonal = Vector::Constant(1, std::numeric_limits<double>::max());
    const auto ordinary = [](const Vector& x) { return ObjectiveEvaluation{.5*x.squaredNorm(), x}; };
    fit = solve_lbfgs(ordinary, initial, options);
    require(fit.complete() && fit.solution(0) == 0. && fit.history_resets >= 1,
            "Overflowing quasi-Newton direction resets and retries safely with steepest descent");

    // First-order success is not a minimum certificate: a stationary maximum
    // also satisfies the documented gradient-only stopping criterion.
    const auto maximum = [](const Vector& x) { return ObjectiveEvaluation{-x.squaredNorm(), -2.*x}; };
    fit = solve_lbfgs(maximum, Vector::Zero(1));
    require(fit.complete() && fit.gradient_norm == 0. && fit.iterations == 0,
            "Stationarity semantics are explicit and not a second-order guarantee");
}

void nonfinite_displacement_certification() {
    const double scale = 0x1p1023;
    const auto run = [=](Eigen::Index n, double k, double diagonal, double coefficient,
                         double offset, bool accept) {
        Vector signs(n), initial(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            signs(i) = i % 2 ? -1.0 : 1.0;
            initial(i) = signs(i) * scale;
        }
        // Smooth quadratic in scaled coordinates, with analytical optimum
        // -initial and represented initial gradient 2*k*sign/scale.
        std::vector<Vector> observed;
        const auto objective = [&](const Vector& x) {
            observed.push_back(x);
            Vector gradient(n);
            double value = offset;
            for (Eigen::Index i = 0; i < n; ++i) {
                const double z = std::scalbn(x(i), -1023) + signs(i);
                value += (0.5 * k * z) * z;
                gradient(i) = std::scalbn(k * z, -1023);
            }
            return ObjectiveEvaluation{value, gradient};
        };
        LbfgsOptions options;
        options.initial_inverse_hessian_diagonal = Vector::Constant(n, diagonal);
        options.initial_step = scale;
        options.gradient_tolerance = std::numeric_limits<double>::denorm_min();
        options.armijo_coefficient = coefficient;
        options.maximum_evaluations = 2;
        options.maximum_iterations = 1;
        options.maximum_line_search_trials = 1;
        const auto fit = solve_lbfgs(objective, initial, options);
        require(observed.size() == 2 && observed[0] == initial && observed[1] == -initial &&
                    fit.evaluations == 2,
                "The opposite finite optimum is evaluated with no extra callback");
        if (accept) {
            require(fit.complete() && fit.iterations == 1 && fit.solution == -initial &&
                        fit.objective == offset && fit.gradient.isZero(0.) &&
                        fit.gradient_norm == 0. && fit.skipped_pairs == 1 &&
                        fit.accepted_pairs == 0 && fit.stored_pairs == 0,
                    "Exact endpoint Armijo accepts finite optimum while discarding unrepresentable pair");
        } else {
            require(!fit.complete() && fit.status == NumericalStatus::max_iterations &&
                        fit.iterations == 0 && fit.solution == initial &&
                        fit.objective == offset + 2. * k * static_cast<double>(n) &&
                        fit.accepted_pairs == 0 && fit.skipped_pairs == 0,
                    "Exact endpoint Armijo still rejects insufficient or rounded-away decrease");
        }
    };
    run(1, 1., scale, 1e-4, 0., true); // g^T s = -4
    run(2, 1., scale, 1e-4, 0., true); // g^T s = -8
    run(1, 0x1p1022, 2., .25, 0., true); // g^T s = -2^1024; c*g^T s = -2^1022
    run(1, 1., scale, .75, 0., false); // decrease -2 is not at most -3
    run(1, 1., scale, 1e-4, 0x1p500, false); // rounded callback values coincide
}

void typed_trial_interoperability() {
    const auto value=[](const Vector& x) {
        const double d=x(0)-.2;
        return ObjectiveEvaluation{d*d,Vector::Constant(1,2.*d)};
    };
    const auto wrapped=[&](const Vector& x,int mode)->ObjectiveEvaluation {
        if(mode==2) {
            const auto j=evaluate_automatic_jacobian([](const ActiveVector& p) {
                ActiveVector y(1);
                if(p(0).value()<=0.)y(0)=p(0)*std::numeric_limits<double>::quiet_NaN();
                else y(0)=(p(0)-.2)*(p(0)-.2);
                return y;
            },x);
            return {j.value(0),j.jacobian.row(0).transpose()};
        }
        DifferentiableVectorMap map;
        map.value=[&](const Vector& p) {
            return Vector::Constant(1,p(0)>0.?value(p).value:std::numeric_limits<double>::quiet_NaN());
        };
        if(mode==0)map.jacobian=[&](const Vector& p){return Matrix::Constant(1,1,value(p).gradient(0));};
        DifferentiationOptions options;options.relative_step=.05;
        const auto j=evaluate_jacobian(map,x,options);
        return {j.value(0),j.jacobian.row(0).transpose()};
    };
    const auto equal=[](const LbfgsResult& a,const LbfgsResult& b) {
        return a.solution==b.solution&&a.gradient==b.gradient&&a.objective==b.objective&&
               a.gradient_norm==b.gradient_norm&&a.status==b.status&&a.iterations==b.iterations&&
               a.evaluations==b.evaluations&&a.stored_pairs==b.stored_pairs&&
               a.accepted_pairs==b.accepted_pairs&&a.skipped_pairs==b.skipped_pairs&&
               a.history_resets==b.history_resets;
    };
    const Vector initial=Vector::Constant(1,2.);
    // Actual analytic, finite-difference and automatic differentiation
    // wrappers signal nonfinite values in the forbidden half-line.
    for(int mode=0;mode<3;++mode)for(std::size_t budget:{1U,2U,3000U}) {
        LbfgsOptions options;options.initial_inverse_hessian_diagonal=Vector::Constant(1,100.);
        options.maximum_evaluations=budget;
        std::vector<double> raw_trace,typed_trace;
        std::size_t rejected=0;
        const auto raw=solve_lbfgs([&](const Vector& x) {
            raw_trace.push_back(x(0));
            try{return wrapped(x,mode);}catch(const NonfiniteEvaluation&){
                ++rejected;return ObjectiveEvaluation{std::numeric_limits<double>::quiet_NaN(),Vector::Zero(1)};
            }
        },initial,options);
        const auto typed=solve_lbfgs([&](const Vector& x){typed_trace.push_back(x(0));return wrapped(x,mode);},initial,options);
        require(equal(raw,typed)&&raw_trace==typed_trace&&typed.evaluations==typed_trace.size(),
                "Typed provisional evaluation preserves raw nonfinite callback chronology, budget and history");
        if(budget==2)require(rejected==1&&typed.status==NumericalStatus::max_iterations&&typed.iterations==0&&
                              typed.evaluations==2&&typed.solution==initial,"Failed typed trial consumes its final callback");
        if(budget==3000)require(rejected>0&&typed.complete()&&std::abs(typed.solution(0)-.2)<1e-8,
                                "Library differentiation wrappers allow recovery to analytic domain-valid optimum");
    }
    {
        LbfgsOptions options;options.initial_inverse_hessian_diagonal=Vector::Constant(1,100.);
        options.maximum_iterations=1;
        const auto r=solve_lbfgs([&](const Vector& x){return wrapped(x,0);},initial,options);
        const double g0=value(initial).gradient(0),p=-100.*g0;
        require(r.iterations==1&&r.solution(0)>0.&&
                    r.objective<=value(initial).value+options.armijo_coefficient*g0*(r.solution(0)-initial(0))&&
                    std::abs(r.gradient(0)*p)<=options.wolfe_coefficient*std::abs(g0*p),
                "First accepted step after typed trial still satisfies ordinary strong Wolfe");
    }
    {
        bool propagated=false;
        try{(void)solve_lbfgs([&](const Vector& x){return wrapped(x,0);},Vector::Constant(1,-1.));}
        catch(const NonfiniteEvaluation&){propagated=true;}
        require(propagated,"Initial typed nonfinite remains a strict callback exception");
    }
    for(int kind=0;kind<3;++kind) {
        LbfgsOptions options;options.initial_inverse_hessian_diagonal=Vector::Constant(1,100.);
        bool propagated=false;
        try{(void)solve_lbfgs([&](const Vector& x)->ObjectiveEvaluation {
            if(x(0)>0.)return value(x);
            if(kind==0)throw std::runtime_error("generic trial exception");
            if(kind==1)throw std::invalid_argument("generic invalid trial");
            return {0.,Vector::Zero(2)};
        },initial,options);}catch(const NonfiniteEvaluation&){}
        catch(const std::invalid_argument&){propagated=kind!=0;}
        catch(const std::runtime_error&){propagated=kind==0;}
        require(propagated,"Typed provisional catch cannot mask generic or malformed callback shape exceptions");
    }
}

void seeded_analytic_family() {
    for (int i = 0; i < 128; ++i) {
        const double a = .043 * (i + 1);
        Matrix rotation(2, 2); rotation << std::cos(a), -std::sin(a), std::sin(a), std::cos(a);
        Vector d(2); d << .3 + (i % 9) * .2, 1. + (i % 13) * .4;
        const Matrix H = rotation * d.asDiagonal() * rotation.transpose();
        Vector target(2); target << std::sin(3.*a), std::cos(2.*a);
        Vector initial(2); initial << 4.*std::cos(a), 5.*std::sin(a);
        std::size_t calls = 0;
        const auto objective = [&](const Vector& x) {
            ++calls;
            const Vector delta = x - target;
            const Vector g = H*delta;
            return ObjectiveEvaluation{.5*delta.dot(g), g};
        };
        LbfgsOptions options;
        options.memory = 1 + i % 4;
        const auto fit = solve_lbfgs(objective, initial, options);
        const auto actual = objective(fit.solution);
        verify(fit, actual, options, calls - 1);
        require((fit.solution - target).norm() < 4e-8 && fit.iterations < 100,
                "Mixed rotation and memory capacities converge to independently known optimum");
    }
}

} // namespace

int main() {
    analytic_quadratic();
    nonlinear_and_high_dimensional();
    domain_budgets_and_statuses();
    typed_trial_interoperability();
    numerical_range_and_certification();
    nonfinite_displacement_certification();
    seeded_analytic_family();
}

#include <control_library/scalar_root.hpp>

#include <algorithm>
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
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid scalar root problem accepted");
}

template <class F> void check_bracket(const ScalarRootResult& fit, F function) {
    require(fit.bracketed && fit.bracket_lower <= fit.estimate &&
                fit.estimate <= fit.bracket_upper &&
                fit.lower_residual == function(fit.bracket_lower) &&
                fit.upper_residual == function(fit.bracket_upper) &&
                fit.residual == function(fit.estimate),
            "Result has a finite sampled estimate and evaluated bracket endpoints");
    if (fit.bracket_lower == fit.bracket_upper) {
        require(fit.residual == 0., "Collapsed bracket contains an evaluated zero");
    } else {
        require(fit.lower_residual != 0. && fit.upper_residual != 0. &&
                    std::signbit(fit.lower_residual) != std::signbit(fit.upper_residual) &&
                    std::abs(fit.residual) == std::min(std::abs(fit.lower_residual),
                                                      std::abs(fit.upper_residual)),
                "Every retained nondegenerate bracket has opposite signs and a best endpoint");
    }
}

void analytic_roots() {
    ScalarRootOptions options;
    options.absolute_tolerance = 1e-12;
    options.relative_tolerance = 0.;
    const auto linear = solve_scalar_root_bracketed([](double x) { return x - 1.25; },
                                                    -2., 4., options);
    require(linear.complete() && linear.estimate == 1.25 && linear.residual == 0. &&
                linear.evaluations == 3 && linear.iterations == 1,
            "Secant solves a linear function in one trial");

    const auto square = [](double x) { return x * x - 2.; };
    const auto quadratic = solve_scalar_root_bracketed(square, 0., 2., options);
    check_bracket(quadratic, square);
    require(quadratic.complete() && std::abs(quadratic.estimate - std::sqrt(2.)) < 1e-12 &&
                quadratic.evaluations < 20,
            "Safeguarded interpolation accelerates square-root convergence");

    std::size_t calls = 0;
    const auto cosine = [](double x) { return std::cos(x) - x; };
    const auto transcendental = solve_scalar_root_bracketed([&](double x) {
        require(std::isfinite(x) && x >= 0. && x <= 1., "No callback outside the finite bracket");
        ++calls;
        return cosine(x);
    }, 0., 1., options);
    check_bracket(transcendental, cosine);
    require(transcendental.complete() &&
                std::abs(transcendental.estimate - 0.73908513321516064166) < 1e-12 &&
                transcendental.evaluations == calls && calls < 20,
            "Transcendental root and exact evaluation accounting");

    const auto exponential = [](double x) { return std::exp(x) - 7.; };
    const auto exp_root = solve_scalar_root_bracketed(exponential, -5., 20., options);
    check_bracket(exp_root, exponential);
    require(exp_root.complete() && std::abs(exp_root.estimate - std::log(7.)) < 1e-12,
            "Bisection safeguards avoid endpoint lock on asymmetrically scaled residuals");

    const double center = 0.123456789;
    const auto saturated = [=](double x) { return std::tanh(1000. * (x - center)); };
    const auto crossing = solve_scalar_root_bracketed(saturated, -3., 1., options);
    check_bracket(crossing, saturated);
    require(crossing.complete() && std::abs(crossing.estimate - center) <= options.absolute_tolerance,
            "Repeated function values and steep transitions do not break bracketing");
    const auto flat = [=](double x) { const double d = x - center; return d * d * d; };
    const auto cubic = solve_scalar_root_bracketed(flat, -1., 2., options);
    check_bracket(cubic, flat);
    require(cubic.complete() && cubic.bracket_lower <= center && center <= cubic.bracket_upper &&
                std::abs(cubic.estimate - center) <= options.absolute_tolerance,
            "Flat odd-multiplicity zero meets width rather than residual criterion");
}

void statuses_and_budget() {
    const auto left = solve_scalar_root_bracketed([](double x) { return x + 1.; }, -1., 4.);
    require(left.complete() && left.bracket_lower == -1. && left.bracket_upper == -1. &&
                left.evaluations == 1 && left.iterations == 0,
            "Endpoint zero needs no further samples");
    const auto right = solve_scalar_root_bracketed([](double x) { return 2. - x; }, -2., 2.);
    require(right.complete() && right.estimate == 2. && right.evaluations == 2,
            "Upper endpoint zero with decreasing function");
    const auto point = solve_scalar_root_bracketed([](double) { return -0.; }, 2., 2.);
    require(point.complete() && point.evaluations == 1 && point.estimate == 2., "Signed zero");
    const auto nonzero = solve_scalar_root_bracketed([](double) { return 1.; }, 2., 2.);
    require(nonzero.status == NumericalStatus::infeasible && !nonzero.bracketed &&
                nonzero.evaluations == 1 && nonzero.estimate == 2., "Fixed nonzero interval");

    ScalarRootOptions excessive_width;
    excessive_width.absolute_tolerance = 1e3;
    const auto unbracketed = solve_scalar_root_bracketed([](double x) { return x*x - 1.; },
                                                       -2., 2., excessive_width);
    require(unbracketed.status == NumericalStatus::infeasible && !unbracketed.bracketed &&
                unbracketed.evaluations == 2,
            "Width cannot imply success without a sign certificate, even if roots exist inside");

    ScalarRootOptions budget;
    budget.maximum_evaluations = 1;
    const auto linear = [](double x) { return x - 1.; };
    auto exhausted = solve_scalar_root_bracketed(linear, 0., 3., budget);
    require(exhausted.status == NumericalStatus::max_iterations && !exhausted.bracketed &&
                exhausted.evaluations == 1 && exhausted.estimate == 0.,
            "Partially sampled interval is not a certified bracket");
    budget.maximum_evaluations = 2;
    exhausted = solve_scalar_root_bracketed(linear, 0., 3., budget);
    check_bracket(exhausted, linear);
    require(exhausted.status == NumericalStatus::max_iterations && exhausted.evaluations == 2,
            "Budget exhaustion preserves the bracket");
    budget.maximum_evaluations = 3;
    exhausted = solve_scalar_root_bracketed(linear, 0., 3., budget);
    require(exhausted.complete() && exhausted.evaluations == 3, "Last available trial can succeed");
    const auto nonlinear = [](double x) { return x*x - 2.; };
    for (std::size_t n = 2; n < 8; ++n) {
        budget.maximum_evaluations = n;
        exhausted = solve_scalar_root_bracketed(nonlinear, 0., 2., budget);
        check_bracket(exhausted, nonlinear);
        require(exhausted.evaluations <= n && exhausted.iterations == exhausted.evaluations - 2 &&
                    exhausted.bracket_lower <= std::sqrt(2.) &&
                    std::sqrt(2.) <= exhausted.bracket_upper,
                "All intermediate budget-limited iterations preserve the analytical root");
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto invalid_left = solve_scalar_root_bracketed([=](double) { return nan; }, 0., 1.);
    require(invalid_left.status == NumericalStatus::numerical_failure &&
                !invalid_left.bracketed && std::isnan(invalid_left.estimate) &&
                invalid_left.evaluations == 1, "Nonfinite first sample");
    const auto invalid_right = solve_scalar_root_bracketed([=](double x) {
        return x == 0. ? -1. : nan;
    }, 0., 1.);
    require(invalid_right.status == NumericalStatus::numerical_failure &&
                !invalid_right.bracketed && invalid_right.estimate == 0. &&
                invalid_right.evaluations == 2, "Nonfinite upper sample retains finite lower sample");
    const auto broken = [=](double x) {
        return x == 0. ? -1. : (x == 1. ? 1. : nan);
    };
    const auto invalid_trial = solve_scalar_root_bracketed(broken, 0., 1.);
    check_bracket(invalid_trial, broken);
    require(invalid_trial.status == NumericalStatus::numerical_failure &&
                invalid_trial.evaluations == 3 && invalid_trial.iterations == 0,
            "Nonfinite interior sample does not overwrite the valid bracket");
    invalid([&] { solve_scalar_root_bracketed({}, 0., 1.); });
    invalid([&] { solve_scalar_root_bracketed(linear, 1., 0.); });
    invalid([&] { solve_scalar_root_bracketed(linear, -1., nan); });
    budget.maximum_evaluations = 0;
    invalid([&] { solve_scalar_root_bracketed(linear, 0., 2., budget); });
    budget.maximum_evaluations = 10;
    budget.absolute_tolerance = -1.;
    invalid([&] { solve_scalar_root_bracketed(linear, 0., 2., budget); });
    budget.absolute_tolerance = 0.;
    budget.relative_tolerance = 0.;
    invalid([&] { solve_scalar_root_bracketed(linear, 0., 2., budget); });
    bool propagated = false;
    try {
        solve_scalar_root_bracketed([](double) -> double { throw 17; }, 0., 2.);
    } catch (int value) {
        propagated = value == 17;
    }
    require(propagated, "Callback exceptions propagate");
}

void extremes_and_precision() {
    const double largest = std::numeric_limits<double>::max();
    const auto extreme = [=](double x) { return x / largest - 0.125; };
    ScalarRootOptions options;
    options.absolute_tolerance = 0.;
    options.relative_tolerance = 1e-14;
    const auto huge = solve_scalar_root_bracketed(extreme, -largest, largest, options);
    check_bracket(huge, extreme);
    require(huge.complete() && std::abs(huge.estimate / largest - 0.125) < 1e-14,
            "Finite bracket and interpolation even when its width overflows");

    options.maximum_evaluations = 2;
    options.relative_tolerance = 1.5;
    auto fit = solve_scalar_root_bracketed(extreme, -largest, largest, options);
    require(fit.status == NumericalStatus::max_iterations && fit.bracketed,
            "Both sides of the width check overflow but exact tolerance is smaller");
    options.relative_tolerance = 2.;
    fit = solve_scalar_root_bracketed(extreme, -largest, largest, options);
    require(fit.complete() && fit.evaluations == 2,
            "Both sides of the width check overflow but exact equality is allowed");

    const double small = std::numeric_limits<double>::denorm_min();
    const auto between = [=](double x) { return x == small ? -small : small; };
    options.maximum_evaluations = 128;
    options.relative_tolerance = 0.4;
    fit = solve_scalar_root_bracketed(between, small, 2. * small, options);
    require(fit.status == NumericalStatus::tolerance_not_met && fit.bracketed &&
                fit.evaluations == 2,
            "Subnormal residual signs detected and a rounded-up relative tolerance rejected");
    options.relative_tolerance = 0.5;
    fit = solve_scalar_root_bracketed(between, small, 2. * small, options);
    require(fit.complete() && fit.evaluations == 2, "Exactly one subnormal ulp width permitted");

    options.absolute_tolerance = small;
    options.relative_tolerance = 0.;
    const auto subnormal_linear = [=](double x) { return x - small; };
    fit = solve_scalar_root_bracketed(subnormal_linear, -4. * small, 5. * small, options);
    check_bracket(fit, subnormal_linear);
    require(fit.complete() && fit.bracket_lower <= small && fit.bracket_upper >= small,
            "No loss of sign in a subnormal interpolation range");

    const double neighbor = std::nextafter(1., 2.);
    const auto adjacent = [=](double x) { return x == 1. ? -1. : 1.; };
    options.absolute_tolerance = std::numeric_limits<double>::epsilon() / 4.;
    fit = solve_scalar_root_bracketed(adjacent, 1., neighbor, options);
    check_bracket(fit, adjacent);
    require(fit.status == NumericalStatus::tolerance_not_met && fit.evaluations == 2,
            "No repeated evaluation or false success on adjacent normal floats");

    const auto low_residual = [](double x) { return 1e-300 * (x - 0.3); };
    options.maximum_evaluations = 2;
    options.absolute_tolerance = 1e-9;
    fit = solve_scalar_root_bracketed(low_residual, 0., 1., options);
    require(fit.status == NumericalStatus::max_iterations && fit.bracketed,
            "Tiny residual magnitudes do not establish location tolerance");
}

void seeded_analytic_family() {
    // 512 independent scale/center combinations; all endpoints and centers
    // are exact represented doubles. A normalized cubic (and its cube in
    // every fourth case, for flat roots) is strictly monotone with a known
    // zero, even at very large/small units.
    for (int i = 0; i < 512; ++i) {
        const int exponent = (i * 193) % 1801 - 900;
        const double unit = std::scalbn(1., exponent);
        const double center = (static_cast<double>((71 * i) % 203) - 101.) / 64. * unit;
        const double a = center - (1. + (i % 7)) * 0.25 * unit;
        const double b = center + (1. + (i % 13)) * 0.25 * unit;
        const auto function = [=](double x) {
            require(a <= x && x <= b && std::isfinite(x), "Every trial remains inside initial bounds");
            const double d = (x - center) / unit;
            const double f = d * (1. + d*d);
            return i % 4 == 0 ? f*f*f : f;
        };
        ScalarRootOptions options;
        options.absolute_tolerance = unit * 1e-11;
        options.relative_tolerance = 0.;
        const auto fit = solve_scalar_root_bracketed(function, a, b, options);
        check_bracket(fit, function);
        require(fit.complete() && fit.bracket_lower <= center && center <= fit.bracket_upper &&
                    std::abs(fit.estimate - center) <= options.absolute_tolerance &&
                    fit.bracket_upper - fit.bracket_lower <= options.absolute_tolerance &&
                    fit.evaluations <= options.maximum_evaluations,
                "Mixed-scale monotone cubic family agrees with analytic roots and brackets");
    }
}

void absolute_width_shortcut(){
    // A continuous saturated ramp on a binary64 lattice has a root halfway
    // between adjacent coordinates. Every actual sample is +/-1, so the
    // secant is a midpoint and inverse quadratic interpolation is rejected.
    // The full expected callback trace follows exact integer bisection.
    for(int e:{-900,-700,-100,0,100,700,900})for(int k:{5,12,20}){
        const double a=std::scalbn(1.,e),ulp=std::scalbn(1.,e-52);
        const int span=1<<k;const double b=a+span*ulp;
        for(int index:{0,span/3,span-1})for(bool negative:{false,true})for(bool allow:{false,true}){
            const double sign=negative?-1.:1.;
            const double lower=negative?-b:a,upper=negative?-a:b;
            const auto f=[=](double x){
                const double coordinate=(sign*x-a)/ulp;
                return sign*std::clamp(2.*(coordinate-static_cast<double>(index)-.5),-1.,1.);
            };
            ScalarRootOptions o;o.absolute_tolerance=allow?ulp:.5*ulp;o.relative_tolerance=negative?-0.:0.;
            std::vector<double> samples,expected{lower,upper};int lo=0,hi=span;
            while(hi-lo>1){const int middle=(lo+hi)/2;expected.push_back(sign*(a+middle*ulp));
                if(middle<=index)lo=middle;else hi=middle;}
            const auto r=solve_scalar_root_bracketed([&](double x){samples.push_back(x);return f(x);},lower,upper,o);
            check_bracket(r,f);
            require(r.status==(allow?NumericalStatus::success:NumericalStatus::tolerance_not_met)&&
                    r.evaluations==static_cast<std::size_t>(k+2)&&r.iterations==static_cast<std::size_t>(k)&&
                    samples==expected&&r.bracket_upper-r.bracket_lower==ulp&&
                    r.bracket_lower==(negative?-(a+hi*ulp):a+lo*ulp)&&r.bracket_upper==(negative?-(a+lo*ulp):a+hi*ulp),
                    "Absolute-only shifted brackets preserve exact width, status and complete callback trace");
        }
        // Strict and equality controls at a nonzero normal large offset.
        const double w=span*ulp;
        for(bool negative:{false,true})for(int i=0;i<3;++i){
            const double lower=negative?-(a+w):a,upper=negative?-a:a+w;
            ScalarRootOptions o;o.maximum_evaluations=2;o.relative_tolerance=0.;
            o.absolute_tolerance=i==0?std::nextafter(w,0.):i==1?w:std::nextafter(w,std::numeric_limits<double>::infinity());
            const auto r=solve_scalar_root_bracketed([=](double x){return x==lower?-1.:1.;},lower,upper,o);
            require(r.status==(i==0?NumericalStatus::max_iterations:NumericalStatus::success)&&r.evaluations==2&&r.iterations==0,
                    "Absolute width strict neighbors and exact same-sign equality");
        }
    }
    // Normal width rounds to the represented tolerance from both sides.
    // These are not Sterbenz same-sign intervals, so exact signed replay
    // must still reject the hidden above-side width and admit below-side.
    for(bool neg:{false,true})for(bool above:{false,true}){
        const double a=neg?-1.:above?-0x1p-54:0x1p-54;
        const double b=neg?(above?0x1p-54:-0x1p-54):1.;
        ScalarRootOptions o;o.relative_tolerance=0.;o.absolute_tolerance=1.;o.maximum_evaluations=2;
        const auto r=solve_scalar_root_bracketed([=](double x){return x==a?-1.:1.;},a,b,o);
        require(r.status==(above?NumericalStatus::max_iterations:NumericalStatus::success)&&r.evaluations==2,
                "Rounded absolute width equality retains exact cross-origin and unequal-significand replay");
    }
}
void secant_fraction_range() {
    ScalarRootOptions options;
    options.absolute_tolerance = std::numeric_limits<double>::denorm_min();
    options.relative_tolerance = 0.;
    const auto run = [&](double lo, double hi, double root, std::size_t budget) {
        options.maximum_evaluations = budget;
        std::vector<double> samples;
        const auto fit = solve_scalar_root_bracketed([&](double x) {
            samples.push_back(x);
            return x - root;
        }, lo, hi, options);
        require(fit.complete() && fit.bracketed && fit.estimate == root &&
                    fit.residual == 0. && fit.bracket_lower == root &&
                    fit.bracket_upper == root && fit.lower_residual == 0. &&
                    fit.upper_residual == 0. && fit.evaluations == 3 &&
                    fit.iterations == 1 && samples.size() == 3 &&
                    samples[0] == lo && samples[1] == hi && samples[2] == root,
                "Tiny secant fractions retain physical displacement and sample the exact affine root");
    };
    run(0., 0x1p1000, 0x1p-1000, 128);
    run(-0x1p1000, 0., -0x1p-1000, 128);
    run(-0x1p-1000, 0x1p1000, 0., 128);
    run(-0x1p1000, 0x1p-1000, 0., 128);
    // The fractional weight is nonzero but severely quantized in the
    // subnormal range. Retaining its original mantissa reaches the root.
    run(0., 0x1p1000, 0x1.123456789abcp-60, 3);

    // Opposite maximal endpoints have an unrepresentable width. The
    // recovered small displacement is still below the coordinate ULP.
    // The existing nextafter safeguard must sample the adjacent root.
    const double top = std::numeric_limits<double>::max();
    const double adjacent = std::nextafter(top, 0.);
    const double tiny = std::numeric_limits<double>::denorm_min();
    options.maximum_evaluations = 3;
    const auto wide = solve_scalar_root_bracketed([=](double x) {
        return x >= adjacent ? ((x - adjacent) / (top - adjacent)) * tiny
                             : .5 * x - .5 * adjacent;
    }, -top, top, options);
    require(wide.complete() && wide.bracketed && wide.estimate == adjacent &&
                wide.residual == 0. && wide.evaluations == 3 &&
                wide.bracket_lower == adjacent && wide.bracket_upper == adjacent,
            "Unrepresentable width retains the adjacent-root safeguard");

    options.maximum_evaluations = 2;
    const auto budget = solve_scalar_root_bracketed(
        [](double x) { return x - 0x1p-1000; }, 0., 0x1p1000, options);
    require(!budget.complete() && budget.status == NumericalStatus::max_iterations &&
                budget.evaluations == 2 && budget.bracketed && budget.bracket_lower == 0. &&
                budget.bracket_upper == 0x1p1000 && budget.lower_residual < 0. &&
                budget.upper_residual > 0.,
            "Recovered secant proposal cannot bypass the callback evaluation budget");
}

} // namespace

int main() {
    secant_fraction_range();
    absolute_width_shortcut();
    analytic_roots();
    statuses_and_budget();
    extremes_and_precision();
    seeded_analytic_family();
}

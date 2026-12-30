#include <control_library/scalar_optimization.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename F> void invalid(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid scalar problem accepted");
}

void check_bracket(const ScalarMinimizationResult& fit, double expected, double width) {
    require(fit.complete() && fit.bracket_lower <= expected && expected <= fit.bracket_upper &&
                fit.bracket_lower <= fit.minimizer && fit.minimizer <= fit.bracket_upper &&
                fit.bracket_upper - fit.bracket_lower <= width &&
                std::abs(fit.minimizer - expected) <= width,
            "The minimizer and final bracket agree with the analytical reference");
}

void smooth_and_nonsmooth_objectives() {
    ScalarMinimizationOptions options;
    options.absolute_tolerance = 1e-9;
    options.relative_tolerance = 0.;
    std::size_t calls = 0;
    const auto quadratic = minimize_scalar_bounded([&](double x) {
        require(std::isfinite(x) && x >= -5. && x <= 9., "No evaluation outside the interval");
        ++calls;
        return (x - 2.) * (x - 2.);
    }, -5., 9., options);
    check_bracket(quadratic, 2., options.absolute_tolerance);
    require(quadratic.objective == 0. && quadratic.evaluations == calls &&
                calls < options.maximum_evaluations,
            "Parabolic minimum and objective-call accounting");

    const double center = 0.123456789;
    const auto kink = minimize_scalar_bounded([=](double x) {
        return std::abs(x - center);
    }, -2., 3., options);
    check_bracket(kink, center, options.absolute_tolerance);
    const auto quartic = minimize_scalar_bounded([=](double x) {
        const double d = x - center;
        return d * d * (1. + d * d);
    }, -1., 5., options);
    check_bracket(quartic, center, options.absolute_tolerance);

    // Scaling the cost cannot overflow interpolating products.
    const auto huge = minimize_scalar_bounded([=](double x) {
        return 1e300 * (x - center) * (x - center);
    }, -1., 1., options);
    check_bracket(huge, center, options.absolute_tolerance);
}

void endpoints_and_plateaus() {
    for (double slope : {-1., 1.}) {
        const double expected = slope > 0. ? -2. : 3.;
        const auto fit = minimize_scalar_bounded([=](double x) { return slope * x; }, -2., 3.);
        require(fit.complete() && fit.minimizer == expected && fit.objective == slope * expected &&
                    fit.bracket_lower <= expected && expected <= fit.bracket_upper,
                "The explicitly sampled endpoint optimum is exact");
    }
    const auto fixed = minimize_scalar_bounded([](double x) { return x * x; }, 2., 2.);
    require(fixed.complete() && fixed.minimizer == 2. && fixed.objective == 4. &&
                fixed.evaluations == 1 && fixed.iterations == 0,
            "A degenerate interval requires exactly one evaluation");
    const auto plateau = minimize_scalar_bounded([](double x) {
        if (x < -0.5) return -0.5 - x;
        if (x > 0.75) return x - 0.75;
        return 0.;
    }, -3., 4.);
    require(plateau.complete() && plateau.objective == 0. &&
                plateau.minimizer >= -0.5 && plateau.minimizer <= 0.75 &&
                plateau.bracket_lower <= plateau.minimizer && plateau.minimizer <= plateau.bracket_upper,
            "A flat minimum admits a deterministic sampled optimum");
}

void representability_and_range() {
    const double peak = std::numeric_limits<double>::max();
    ScalarMinimizationOptions options;
    options.absolute_tolerance = 0.;
    options.relative_tolerance = 1e-10;
    const double target = 0.125 * peak;
    const auto wide = minimize_scalar_bounded([=](double x) {
        require(std::isfinite(x), "Wide interval interpolation must remain finite");
        return std::abs(x / peak - target / peak);
    }, -peak, peak, options);
    require(wide.complete() && wide.bracket_lower <= target && target <= wide.bracket_upper &&
                std::abs(wide.minimizer / peak - target / peak) < 1e-10,
            "A bracket wider than DBL_MAX remains usable");
    const double high_target = .75 * peak;
    const auto high = minimize_scalar_bounded([=](double x) {
        return std::abs(x / peak - high_target / peak);
    }, .5 * peak, peak, options);
    require(high.complete() && high.bracket_lower <= high_target && high_target <= high.bracket_upper &&
                std::abs(high.minimizer / peak - .75) < 1e-10,
            "A same-sign interval near DBL_MAX");

    const double tiny = std::numeric_limits<double>::denorm_min();
    options.relative_tolerance = 0.;
    options.absolute_tolerance = 2. * tiny;
    const double small_target = 32. * tiny;
    const auto small = minimize_scalar_bounded([=](double x) {
        return std::abs((x - small_target) / tiny);
    }, 16. * tiny, 64. * tiny, options);
    check_bracket(small, small_target, options.absolute_tolerance);

    options.absolute_tolerance = tiny;
    const double adjacent = std::nextafter(1., 2.);
    const auto exhausted = minimize_scalar_bounded([](double x) { return x; }, 1., adjacent, options);
    require(exhausted.status == NumericalStatus::tolerance_not_met && !exhausted.complete() &&
                exhausted.minimizer == 1. && exhausted.evaluations == 2,
            "Adjacent representable endpoints cannot meet an impossible width");
    options.absolute_tolerance = 0.;
    options.relative_tolerance = 0.75;
    const auto rounding = minimize_scalar_bounded([=](double x) { return x / tiny; },
                                                    tiny, 2. * tiny, options);
    // Exact tolerance here is 1.5*tiny, and width=tiny, so success is valid.
    require(rounding.complete(), "A representable-width bracket can satisfy a subnormal tolerance");
    options.relative_tolerance = 0.375;
    const auto below = minimize_scalar_bounded([=](double x) { return x / tiny; },
                                                 tiny, 2. * tiny, options);
    // 0.375*(2*tiny) = 0.75*tiny, rounds to tiny but is strictly smaller.
    require(below.status == NumericalStatus::tolerance_not_met && !below.complete(),
            "Rounded-up subnormal tolerance cannot falsely certify success");
}

void last_interior_endpoint_evidence() {
    const double inf = std::numeric_limits<double>::infinity();
    const double eta = std::numeric_limits<double>::denorm_min();
    const double peak = std::numeric_limits<double>::max();
    const std::vector<double> starts{1., -1., std::nextafter(1., 0.), std::nextafter(-1., -inf),
        -eta, 0., -2.*eta, std::nextafter(std::nextafter(peak, 0.), 0.), -peak};
    for (double a : starts) {
        const double x=std::nextafter(a,inf), b=std::nextafter(x,inf), left=x-a,right=b-x;
        for (int mode=0;mode<6;++mode) {
            // Increasing/decreasing, a left/right minimum plateau, all-flat,
            // and strictly better interior. The latter is ambiguous under
            // continuous strict unimodality even when x is the only interior
            // represented coordinate; it cannot safely discard either half.
            auto f=[&](double t){const double q=(t-a)/left,r=(t-x)/left;
                if(mode==0)return q;
                if(mode==1)return -q;
                if(mode==2)return std::max(0.,r);
                if(mode==3)return std::max(0.,-r);
                if(mode==4)return 0.;
                return std::abs(r);
            };
            const bool left_min=mode==0||mode==2, right_min=mode==1||mode==3;
            ScalarMinimizationOptions o;o.absolute_tolerance=left_min?left:(right_min?right:std::min(left,right));
            o.relative_tolerance=0.;o.maximum_evaluations=3;
            std::vector<double> calls;
            const auto fit=minimize_scalar_bounded([&](double t){calls.push_back(t);return f(t);},a,b,o);
            require(calls==std::vector<double>{a,b,x}&&fit.evaluations==3,"Final bracket uses only existing samples");
            if(mode==5){require(fit.status==NumericalStatus::tolerance_not_met&&fit.iterations==0&&fit.bracket_lower==a&&fit.bracket_upper==b&&fit.minimizer==x,
                    "Strictly better sole interior cannot certify a continuous half bracket");continue;}
            require(fit.complete()&&fit.iterations==1&&fit.bracket_upper-fit.bracket_lower<=o.absolute_tolerance&&
                fit.minimizer>=fit.bracket_lower&&fit.minimizer<=fit.bracket_upper&&fit.objective==f(fit.minimizer),
                "Sampled unimodal endpoint certifies adjacent half meeting existing width");
            require((left_min&&fit.bracket_lower==a&&fit.bracket_upper==x)||
                (right_min&&fit.bracket_lower==x&&fit.bracket_upper==b)||
                (mode==4&&((fit.bracket_lower==a&&fit.bracket_upper==x)||(fit.bracket_lower==x&&fit.bracket_upper==b))),
                "Retained half contains a minimum under strict unimodality including equality");
        }
        // A tolerance strictly below either possible half must remain
        // incomplete and preserve all previous bracket/callback fields.
        for(double direction:{-1.,1.}){
            ScalarMinimizationOptions o;o.relative_tolerance=0.;o.maximum_evaluations=3;
            o.absolute_tolerance=std::nextafter(std::min(left,right),0.);
            if(o.absolute_tolerance==0.)o.relative_tolerance=.125;
            std::vector<double> calls;
            const auto fit=minimize_scalar_bounded([&](double t){calls.push_back(t);return direction*((t-a)/left);},a,b,o);
            require(fit.status==NumericalStatus::tolerance_not_met&&fit.iterations==0&&fit.evaluations==3&&
                fit.bracket_lower==a&&fit.bracket_upper==b&&calls==std::vector<double>{a,b,x},
                "True smaller tolerance does not fabricate success or a new update");
        }
        ScalarMinimizationOptions o;o.maximum_evaluations=2;o.relative_tolerance=0.;o.absolute_tolerance=left;
        const auto fit=minimize_scalar_bounded([&](double t){return (t-a)/left;},a,b,o);
        require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==2&&fit.iterations==0&&fit.bracket_lower==a&&fit.bracket_upper==b,
                "Unsampled interior cannot be used to certify a half");
    }
    const double a=1., x=std::nextafter(a,inf),b=std::nextafter(x,inf);
    ScalarMinimizationOptions o;o.relative_tolerance=x-a;o.absolute_tolerance=0.;o.maximum_evaluations=3;
    const auto fit=minimize_scalar_bounded([](double t){return t;},a,b,o);
    require(fit.complete()&&fit.evaluations==3&&fit.iterations==1&&fit.bracket_lower==a&&fit.bracket_upper==x&&fit.minimizer==a,
        "Relative-only exact width check on retained half");
}

void asymmetric_family() {
    // Deterministic strictly unimodal functions with asymmetric powers and
    // dissimilar interval margins exercise bracket containment.
    ScalarMinimizationOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 0.;
    for (int i = 0; i < 512; ++i) {
        const double center = ((37 * i) % 2001 - 1000) / 100.;
        const double left = (17 + (13 * i) % 997) / 10.;
        const double right = (11 + (59 * i) % 983) / 10.;
        const double lo = center - left, hi = center + right;
        const double left_weight = 0.125 + ((47 * i) % 101) / 17.;
        const double right_weight = 0.125 + ((73 * i) % 97) / 13.;
        const int power = 1 + i % 4;
        const auto fit = minimize_scalar_bounded([=](double x) {
            return (x < center ? left_weight : right_weight) *
                   std::pow(std::abs(x - center), power);
        }, lo, hi, options);
        check_bracket(fit, center, options.absolute_tolerance);
        require(fit.evaluations <= options.maximum_evaluations, "Evaluation budget");
    }
}

void budgets_and_invalid_evaluations() {
    const auto objective = [](double x) { return x * x; };
    for (std::size_t budget : {1U, 2U, 3U, 4U, 5U}) {
        ScalarMinimizationOptions options;
        options.maximum_evaluations = budget;
        const auto fit = minimize_scalar_bounded(objective, -2., 3., options);
        require(fit.status == NumericalStatus::max_iterations && fit.evaluations == budget &&
                    std::isfinite(fit.minimizer) && std::isfinite(fit.objective),
                "A strict evaluation budget returns the best finite sample without success");
    }
    const auto first = minimize_scalar_bounded([](double) {
        return std::numeric_limits<double>::infinity();
    }, -1., 1.);
    require(first.status == NumericalStatus::numerical_failure && first.evaluations == 1 &&
                std::isnan(first.minimizer),
            "No fabricated candidate after a nonfinite first objective");
    const auto later = minimize_scalar_bounded([](double x) {
        return x == -1. || x == 1. ? x * x : std::numeric_limits<double>::quiet_NaN();
    }, -1., 1.);
    require(later.status == NumericalStatus::numerical_failure && later.evaluations == 3 &&
                later.minimizer == -1. && later.objective == 1.,
            "A nonfinite trial retains the finite endpoint sample");

    bool propagated = false;
    try {
        minimize_scalar_bounded([](double) -> double {
            throw std::runtime_error("Objective exception");
        }, -1., 1.);
    } catch (const std::runtime_error&) {
        propagated = true;
    }
    require(propagated, "An exception from the objective propagates to the caller");

    invalid([&] { minimize_scalar_bounded({}, -1., 1.); });
    invalid([&] { minimize_scalar_bounded(objective, 1., -1.); });
    invalid([&] { minimize_scalar_bounded(objective, -1., std::numeric_limits<double>::infinity()); });
    ScalarMinimizationOptions options;
    options.absolute_tolerance = -1.;
    invalid([&] { minimize_scalar_bounded(objective, -1., 1., options); });
    options = {};
    options.absolute_tolerance = options.relative_tolerance = 0.;
    invalid([&] { minimize_scalar_bounded(objective, -1., 1., options); });
    options = {};
    options.maximum_evaluations = 0;
    invalid([&] { minimize_scalar_bounded(objective, -1., 1., options); });
}

} // namespace

int main() {
    smooth_and_nonsmooth_objectives();
    endpoints_and_plateaus();
    representability_and_range();
    last_interior_endpoint_evidence();
    asymmetric_family();
    budgets_and_invalid_evaluations();
}

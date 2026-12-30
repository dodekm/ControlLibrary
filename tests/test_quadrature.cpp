#include <control_library/quadrature.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

void test_vector_polynomials_and_orientation() {
    Eigen::Index calls = 0;
    const QuadratureIntegrand f = [&](double t) {
        ++calls;
        return (Vector(4) << 1., t, t * t, std::pow(t, 12.)).finished();
    };
    QuadratureOptions options;
    options.absolute_tolerance = 1e-11;
    options.relative_tolerance = 1e-11;
    const auto result = integrate_gauss_kronrod(f, -1., 1., 4, options);
    check(result.complete() && result.has_estimate && result.intervals == 1 &&
              result.evaluations == 15 && calls == 15,
          "Embedded rule shares exactly fifteen vector callback evaluations");
    const Vector exact = (Vector(4) << 2., 0., 2. / 3., 2. / 13.).finished();
    check((result.integral - exact).stableNorm() < 5e-15, "Gauss-class polynomial reference");
    check((result.estimated_absolute_error.array() >= 0.).all(), "Absolute errors are nonnegative");
    calls = 0;
    const auto reversed = integrate_gauss_kronrod(f, 1., -1., 4, options);
    check(reversed.complete() && reversed.integral == -result.integral &&
              reversed.estimated_absolute_error == result.estimated_absolute_error && calls == 15,
          "Reverse bounds negate only the integral");
    calls = 0;
    const auto zero = integrate_gauss_kronrod(f, .5, .5, 4, options);
    check(zero.complete() && zero.has_estimate && zero.integral.isZero(0.) &&
              zero.estimated_absolute_error.isZero(0.) && zero.intervals == 0 && calls == 0,
          "Zero-width integration uses no callback");
    const auto high_degree = integrate_gauss_kronrod(
        [](double t) { return std::pow(t, 20.); }, 0., 1., options);
    check(high_degree.complete() && high_degree.intervals > 1, "Embedded Gauss error requests refinement");
    near(high_degree.integral(0), 1. / 21., 3e-13, "Kronrod polynomial accuracy after refinement");
}

void test_singular_oscillatory_and_disparate_components() {
    QuadratureOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-9;
    const auto smooth = integrate_gauss_kronrod(
        [](double t) { return std::exp(t); }, 0., 1., options);
    check(smooth.complete(), "Exponential quadrature converges");
    near(smooth.integral(0), std::expm1(1.), 2e-13, "Exponential independent antiderivative");
    const auto oscillatory = integrate_gauss_kronrod(
        [](double t) { return std::sin(50. * t); }, 0., 1., options);
    check(oscillatory.complete() && oscillatory.intervals > 1, "Oscillatory quadrature refines");
    near(oscillatory.integral(0), (1. - std::cos(50.)) / 50., 5e-12, "Oscillatory exact reference");
    const auto singular = integrate_gauss_kronrod([](double t) {
        check(t > 0. && t < 1., "Endpoint-singular integrand is sampled strictly inside bounds");
        return 1. / std::sqrt(t);
    }, 0., 1., options);
    check(singular.complete() && singular.intervals > 3, "Integrable endpoint singularity refines");
    near(singular.integral(0), 2., 3e-9, "Endpoint singular integral independent antiderivative");

    options.absolute_tolerance = 1e-110;
    options.relative_tolerance = 1e-8;
    Eigen::Index callbacks = 0;
    const QuadratureIntegrand disparate = [&](double t) {
        ++callbacks;
        return (Vector(3) << std::exp(t), 1e-100 * std::sin(37. * t), 1e100).finished();
    };
    const auto mixed = integrate_gauss_kronrod(disparate, 0., 1., 3, options);
    check(mixed.complete() && mixed.intervals > 1 && callbacks == mixed.evaluations,
          "Vector quadrature refines tiny unresolved channels beside a huge resolved one");
    near(mixed.integral(0), std::expm1(1.), 1e-10, "Mixed-scale ordinary channel");
    near(mixed.integral(1) / 1e-100, (1. - std::cos(37.)) / 37., 2e-10,
         "Mixed-scale tiny channel relative accuracy");
    near(mixed.integral(2) / 1e100, 1., 2e-15, "Mixed-scale huge channel accuracy");
    check(mixed.estimated_absolute_error(1) <= options.absolute_tolerance +
              options.relative_tolerance * std::abs(mixed.integral(1)),
          "Successful vector quadrature meets each component estimate scale");
}

void test_panel_component_cache_order() {
    // A prescribed complete partition avoids component-dependent adaptive
    // choices. Reordering constant/varying channels must leave every
    // individual estimate/error and exact shared callback sequence intact.
    QuadratureOptions o;o.absolute_tolerance=1e-8;o.relative_tolerance=1e-8;
    o.breakpoints={.25,-.25,.25};o.maximum_evaluations=45;
    std::vector<double> first,second,scalar_trace;
    const auto f=[&](double t){first.push_back(t);return (Vector(4)<<1.,t*t+t,0x1p-600*t,0x1p600).finished();};
    const auto g=[&](double t){second.push_back(t);return (Vector(4)<<t*t+t,0x1p600,1.,0x1p-600*t).finished();};
    const auto a=integrate_gauss_kronrod(QuadratureIntegrand{f},-1.,1.,4,o);
    const auto b=integrate_gauss_kronrod(QuadratureIntegrand{g},-1.,1.,4,o);
    const auto c=integrate_gauss_kronrod([&](double t){scalar_trace.push_back(t);return t*t+t;},-1.,1.,o);
    check(a.complete()&&b.complete()&&c.complete()&&a.intervals==3&&a.evaluations==45&&
          b.evaluations==45&&c.evaluations==45&&first==second&&first==scalar_trace,
          "Cache order keeps callback history and prescribed partition");
    const int permutation[]{1,3,0,2};
    for(int j=0;j<4;++j)
        check(b.integral(j)==a.integral(permutation[j])&&
              b.estimated_absolute_error(j)==a.estimated_absolute_error(permutation[j]),
              "Mixed cache order preserves every channel estimate and error");
    check(c.integral(0)==a.integral(1)&&c.estimated_absolute_error(0)==a.estimated_absolute_error(1),
          "Normalized node cache preserves scalar and vector reduction");
}

void test_breakpoints_and_limits() {
    QuadratureOptions options;
    options.breakpoints = {.75, .25, .75};
    options.absolute_tolerance = 1e-12;
    options.relative_tolerance = 0.;
    const ScalarQuadratureIntegrand jump = [](double t) { return t < .25 ? 2. : t < .75 ? -3. : 4.; };
    const auto split = integrate_gauss_kronrod(jump, 0., 1., options);
    check(split.complete() && split.intervals == 3 && split.evaluations == 45,
          "Unsorted duplicate breakpoints create the exact initial partition");
    near(split.integral(0), 0., 2e-15, "Piecewise constant exact discontinuous integral");
    const auto reverse = integrate_gauss_kronrod(jump, 1., 0., options);
    check(reverse.complete() && reverse.integral == -split.integral && reverse.evaluations == 45,
          "Reverse interval accepts the same sorted breakpoints");

    // A unit-area narrow continuous pulse can evade all initial nodes.
    // Assert the result only with known breakpoints, not the unsegmented miss.
    constexpr double center = 3. / 32.;
    constexpr double halfwidth = 1. / 1024.;
    options.breakpoints = {center - halfwidth, center, center + halfwidth};
    const auto pulse = integrate_gauss_kronrod([](double t) {
        const double height = std::max(0., 1. - std::abs(t - center) / halfwidth) / halfwidth;
        return (Vector(2) << 1., height).finished();
    }, 0., 1., 2, options);
    check(pulse.complete() && pulse.has_estimate, "Known feature breakpoints resolve a narrow pulse");
    near(pulse.integral(0), 1., 1e-12, "Constant channel beside pulse");
    near(pulse.integral(1), 1., 1e-12, "Exact triangle area with known breakpoints");

    Eigen::Index calls = 0;
    const ScalarQuadratureIntegrand counted = [&](double t) { ++calls; return std::sin(50. * t); };
    options.breakpoints = {-.1};
    check(!integrate_gauss_kronrod(counted, 0., 1., options).has_estimate && calls == 0,
          "Out-of-range breakpoint fails before invoking the callback");
    options.breakpoints.clear();
    options.maximum_evaluations = 14;
    const auto no_budget = integrate_gauss_kronrod(counted, 0., 1., options);
    check(no_budget.status == NumericalStatus::max_iterations && !no_budget.has_estimate && calls == 0,
          "Initial budget never begins an incomplete panel");
    options.maximum_evaluations = 15;
    const auto initial = integrate_gauss_kronrod(counted, 0., 1., options);
    check(initial.status == NumericalStatus::max_iterations && initial.has_estimate &&
              initial.intervals == 1 && initial.evaluations == 15 && calls == 15,
          "Evaluation budget returns complete initial partition estimate");
    options.maximum_evaluations = 44;
    calls = 0;
    const auto cannot_split = integrate_gauss_kronrod(counted, 0., 1., options);
    check(cannot_split.status == NumericalStatus::max_iterations && calls == 15 &&
              cannot_split.integral == initial.integral,
          "Remaining 29 evaluations do not begin an incomplete pair of children");
    options.maximum_evaluations = 100000;
    options.maximum_intervals = 1;
    calls = 0;
    const auto too_few_intervals = integrate_gauss_kronrod(counted, 0., 1., options);
    check(too_few_intervals.status == NumericalStatus::max_iterations && calls == 15 &&
              too_few_intervals.integral == initial.integral,
          "Partition limit retains previous estimate");

    options.maximum_intervals = 4096;
    calls = 0;
    const ScalarQuadratureIntegrand fails_during_split = [&](double t) {
        if (++calls == 20) throw std::runtime_error("intentional callback failure");
        return std::sin(50. * t);
    };
    const auto failed = integrate_gauss_kronrod(fails_during_split, 0., 1., options);
    check(failed.status == NumericalStatus::numerical_failure && failed.has_estimate &&
              failed.evaluations == 20 && calls == 20 && failed.intervals == 1 &&
              failed.integral == initial.integral &&
              failed.estimated_absolute_error == initial.estimated_absolute_error,
          "Failed child callback rolls back the incomplete subdivision");

    const auto malformed = integrate_gauss_kronrod(
        [](double) { return Vector::Zero(2); }, 0., 1., 1, options);
    check(malformed.status == NumericalStatus::numerical_failure && !malformed.has_estimate &&
              malformed.evaluations == 1, "Wrong vector dimension is diagnosed");
    const auto nonfinite = integrate_gauss_kronrod(
        [](double) { return std::numeric_limits<double>::quiet_NaN(); }, 0., 1., options);
    check(nonfinite.status == NumericalStatus::numerical_failure && !nonfinite.has_estimate &&
              nonfinite.evaluations == 1, "Nonfinite scalar callback is diagnosed");

    options.absolute_tolerance = 1e-30;
    const auto roundoff = integrate_gauss_kronrod([](double) { return 1.; }, 0., 1., options);
    check(roundoff.status == NumericalStatus::tolerance_not_met && roundoff.has_estimate &&
              roundoff.evaluations == 15 && roundoff.integral(0) == 1.,
          "Constant integral does not waste budget chasing a sub-roundoff tolerance");
}

void test_extreme_range() {
    const double limit = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    QuadratureOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-9;
    const auto wide = integrate_gauss_kronrod([=](double t) {
        check(std::isfinite(t) && -limit < t && t < limit, "Wide panel coordinates stay inside finite interval");
        return 1. / limit;
    }, -limit, limit, options);
    check(wide.complete(), "Overflowing interval width with tiny integrand");
    near(wide.integral(0), 2., 2e-15, "Binary-scaled wide interval integral");
    options.absolute_tolerance = 1e-20;
    const auto short_interval = integrate_gauss_kronrod([=](double t) {
        check(t == tiny, "Narrow panel samples the only representable interior coordinate");
        return 0x1p1020;
    }, 0., 2. * tiny, options);
    check(short_interval.complete() && short_interval.integral(0) == 0x1p-53,
          "Binary-scaled subnormal interval with huge integrand");
    const auto adjacent = integrate_gauss_kronrod([](double) { return 1.; }, 0., tiny, options);
    check(adjacent.status == NumericalStatus::tolerance_not_met && !adjacent.has_estimate &&
              adjacent.evaluations == 0,
          "No representable interior coordinate is diagnosed without sampling an endpoint");

    // The pair of rule abscissae must be exact opposites on a symmetric
    // wide interval, rather than a pair of separately rounded fractions.
    options.absolute_tolerance = 1e287;
    options.relative_tolerance = 0.;
    const auto odd = integrate_gauss_kronrod([](double t) { return t; }, -1e150, 1e150, options);
    check(odd.complete() && odd.integral(0) == 0. && odd.evaluations == 15,
          "Symmetric wide odd integral cancels exactly");

    // Both large constant subintegrals and their aggregate roundoff floor
    // are represented in binary-scaled units. The middle contribution must
    // not vanish when signed high-magnitude terms cancel in the partition.
    options.breakpoints = {-1., 1.};
    options.absolute_tolerance = 1e300;
    options.relative_tolerance = 0.;
    const auto cancellation = integrate_gauss_kronrod([=](double t) {
        return t < -1. ? -limit : t > 1. ? limit : 1.;
    }, -3., 3., options);
    check(cancellation.complete() && cancellation.intervals == 3 &&
              cancellation.integral(0) == 2. && std::isfinite(cancellation.estimated_absolute_error(0)),
          "Wide cancelling subintegrals retain independently representable middle contribution");
    options.breakpoints.clear();
    const auto overflow = integrate_gauss_kronrod([=](double) { return limit; }, 0., 2., options);
    check(overflow.status == NumericalStatus::numerical_failure && overflow.has_estimate &&
              std::isinf(overflow.integral(0)), "Unrepresentable integral is explicitly diagnosed");
}
void partition_three_magnitude_cancellation() {
    const double high = 0x1p1000, medium = 0x1p500;
    const auto run = [](const std::vector<double>& values, double width, bool reverse,
                        double absolute, double relative, double expected,
                        NumericalStatus expected_status) {
        QuadratureOptions options;
        options.absolute_tolerance = absolute;
        options.relative_tolerance = relative;
        options.maximum_evaluations = static_cast<Eigen::Index>(15 * values.size());
        options.maximum_intervals = static_cast<Eigen::Index>(values.size());
        for (std::size_t i = 1; i < values.size(); ++i)
            options.breakpoints.push_back(width * static_cast<double>(i));
        Eigen::Index callbacks = 0;
        const double end = width * static_cast<double>(values.size());
        const auto result = integrate_gauss_kronrod(QuadratureIntegrand{[&](double t) {
            ++callbacks;
            Vector y(2);
            y << values.at(static_cast<std::size_t>(t / width)), 2.0;
            return y;
        }}, reverse ? end : 0.0, reverse ? 0.0 : end, 2, options);
        check(result.has_estimate && result.status == expected_status &&
                  result.integral(0) == expected &&
                  result.integral(1) == (reverse ? -2.0 * end : 2.0 * end) &&
                  result.estimated_absolute_error(0) >= 0.0 &&
                  result.evaluations == callbacks &&
                  callbacks == options.maximum_evaluations &&
                  result.intervals == options.maximum_intervals,
              "Exact final partition replay preserves represented physical leaves and work diagnostics");
    };
    run({high, medium, 1.0, -high, -medium}, 1.0, false, 0x1p990, 0.0, 1.0,
        NumericalStatus::success);
    run({high, medium, 1.0, -high, -medium}, 1.0, true, 0x1p990, 0.0, -1.0,
        NumericalStatus::success);
    run({high, medium, 1.0, -high, -medium}, 1.0, false, 1e-10, 0.0, 1.0,
        NumericalStatus::tolerance_not_met);
    const double tiny = std::numeric_limits<double>::denorm_min();
    run({high, medium, tiny, -high, -medium}, 1.0, false, 0x1p990, 0.0, tiny,
        NumericalStatus::success);
    run({0x1p1023, medium, 1.0, -0x1p1023, -medium}, 2.0, false, 0x1p1000, 0.0, 2.0,
        NumericalStatus::success);
    // Losing the +1 panel in the left subtree falsely leaves -1 in the
    // aggregate. A huge relative tolerance can certify that wrong magnitude;
    // restoring zero must leave the absolute error target honestly unmet.
    run({high, medium, 1.0, -high, -medium, -1.0, 0.0, 0.0, 0.0, 0.0},
        1.0, false, 1e-10, 0x1p970, 0.0, NumericalStatus::tolerance_not_met);

    // Another component forces a real refinement, while the first is a
    // severely cancelled sum of constant panels. If the second child fails,
    // the replay must use the previous complete partition without callbacks.
    const std::vector<double> values{high, medium, 1.0, -high, -medium};
    QuadratureOptions options;
    options.breakpoints = {1.0, 2.0, 3.0, 4.0};
    options.absolute_tolerance = 0x1p990;
    options.relative_tolerance = 0.0;
    options.maximum_evaluations = 255;
    options.maximum_intervals = 11;
    Eigen::Index calls = 0;
    const auto callback = [&](double t) {
        ++calls;
        Vector y(2);
        y << values.at(static_cast<std::size_t>(t)),
            (t < .25 ? high : t < 1.0 ? -high : 0.0);
        return y;
    };
    const auto refined = integrate_gauss_kronrod(QuadratureIntegrand{callback}, 0.0, 5.0, 2, options);
    check(refined.complete() && refined.integral(0) == 1.0 &&
              refined.integral(1) == -high * .5 && refined.intervals > 5 &&
              refined.evaluations == calls && calls == 75 + 30 * (refined.intervals - 5),
          "Final exact replay traverses only the current refined partition");
    calls = 0;
    const auto failed = integrate_gauss_kronrod(QuadratureIntegrand{[&](double t) {
        if (calls == 90) {
            ++calls;
            throw std::runtime_error("intentional second-child callback failure");
        }
        return callback(t);
    }}, 0.0, 5.0, 2, options);
    check(failed.status == NumericalStatus::numerical_failure && failed.has_estimate &&
              failed.integral(0) == 1.0 && failed.intervals == 5 &&
              failed.evaluations == 91 && calls == 91,
          "Replay retains the last complete partition after a failed second child");
}

void represented_normal_tolerance_boundary() {
    const double eps=std::numeric_limits<double>::epsilon();
    const double floor=50.*eps;
    for(double value:{1.,2.,.125,1.5,1.28,0x1.2aeef76552b04p+0})for(bool reverse:{false,true}) {
        const double error=floor*value;
        const double lower=std::nextafter(error,0.),gap=error-lower;
        for(double portion:{.25,.75,1.,1.25}) {
            QuadratureOptions options;options.absolute_tolerance=lower;
            options.relative_tolerance=portion*gap/value;
            options.maximum_evaluations=15;options.maximum_intervals=1;
            int calls=0;
            const auto r=integrate_gauss_kronrod([&](double){++calls;return value;},
                                                 reverse?1.:0.,reverse?0.:1.,options);
            // Difference error-lower is exact by Sterbenz; the signed FMA
            // checks the original represented tolerance product independently.
            const bool met=std::fma(options.relative_tolerance,value,-gap)>=0.;
            check(r.status==(met?NumericalStatus::success:NumericalStatus::tolerance_not_met)&&
                      r.has_estimate&&r.evaluations==15&&calls==15&&r.intervals==1&&
                      r.integral(0)==(reverse?-value:value)&&r.estimated_absolute_error(0)==error,
                  "Normal represented tolerance alias cannot falsely certify success");
        }
        QuadratureOptions exact;exact.absolute_tolerance=error;exact.relative_tolerance=0.;
        const auto tie=integrate_gauss_kronrod([=](double){return value;},0.,1.,exact);
        check(tie.complete()&&tie.evaluations==15&&tie.estimated_absolute_error(0)==error,
              "A true exact tolerance equality remains acceptable");
    }
    {
        QuadratureOptions options;options.absolute_tolerance=std::nextafter(floor,0.);
        options.relative_tolerance=.75*(floor-options.absolute_tolerance);
        int calls=0;
        const auto r=integrate_gauss_kronrod([&](double){++calls;return (Vector(2)<<.5,1.).finished();},
                                             0.,1.,2,options);
        check(r.status==NumericalStatus::tolerance_not_met&&r.has_estimate&&r.evaluations==15&&calls==15&&
                  r.integral(0)==.5&&r.integral(1)==1.,"Componentwise tolerance is not a rounded aggregate");
    }
    {
        // Unlike a constant floor, this initial embedded-rule error can be
        // reduced by refinement. A tiny exact miss must reach the usual
        // work budget or commit a real two-child split, not change history.
        const auto function=[](double t){return std::exp(15.*t);};
        QuadratureOptions loose;loose.absolute_tolerance=1e10;loose.relative_tolerance=0.;loose.maximum_evaluations=15;
        std::vector<double> first;
        const auto coarse=integrate_gauss_kronrod([&](double t){first.push_back(t);return function(t);},0.,1.,loose);
        check(coarse.complete()&&coarse.evaluations==15&&coarse.intervals==1,"Coarse nonconstant witness");
        QuadratureOptions precise;const double err=coarse.estimated_absolute_error(0);
        precise.absolute_tolerance=std::nextafter(err,0.);
        const double gap=err-precise.absolute_tolerance;
        precise.relative_tolerance=.75*gap/std::abs(coarse.integral(0));
        check(std::fma(precise.relative_tolerance,std::abs(coarse.integral(0)),-gap)<0.,"Nonconstant precise miss");
        precise.maximum_evaluations=15;
        std::vector<double> capped_calls;
        const auto capped=integrate_gauss_kronrod([&](double t){capped_calls.push_back(t);return function(t);},0.,1.,precise);
        check(capped.status==NumericalStatus::max_iterations&&capped.has_estimate&&capped.evaluations==15&&
                  capped.intervals==1&&capped_calls==first&&capped.integral==coarse.integral&&
                  capped.estimated_absolute_error==coarse.estimated_absolute_error,"Exact miss respects work cap and last partition");
        precise.maximum_evaluations=45;
        std::vector<double> refined_calls;
        const auto refined=integrate_gauss_kronrod([&](double t){refined_calls.push_back(t);return function(t);},0.,1.,precise);
        check(refined.complete()&&refined.evaluations==45&&refined.intervals==2&&refined_calls.size()==45&&
                  std::equal(first.begin(),first.end(),refined_calls.begin())&&
                  refined.estimated_absolute_error(0)<err,"Exact miss permits one ordinary committed refinement without callback replay");
        near(refined.integral(0),std::expm1(15.)/15.,1e-8,"Independent analytic smooth integral after refinement");
    }
}

} // namespace

int main() {
    represented_normal_tolerance_boundary();
    partition_three_magnitude_cancellation();
    test_vector_polynomials_and_orientation();
    test_singular_oscillatory_and_disparate_components();
    test_panel_component_cache_order();
    test_breakpoints_and_limits();
    test_extreme_range();
}

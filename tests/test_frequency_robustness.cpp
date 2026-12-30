#include <control_library/frequency_robustness.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
constexpr double pi = 3.14159265358979323846;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

template <class Function> void rejects(Function call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid_argument");
}

ComplexMatrix scalar(Complex value) {
    ComplexMatrix result(1, 1);
    result(0, 0) = value;
    return result;
}

void continuous() {
    ContinuousStateSpace loop{Matrix::Constant(1, 1, -1), Matrix::Ones(1, 1),
                              Matrix::Constant(1, 1, 2), Matrix::Zero(1, 1)};
    Vector grid(4);
    grid << 0, 0.5, 2, 10;
    const auto result = analyze_frequency_robustness(loop, grid);
    for (Eigen::Index k = 0; k < grid.size(); ++k) {
        const double w = grid(k);
        const auto& p = result.points[static_cast<std::size_t>(k)];
        near(p.return_difference_min, std::sqrt((9 + w * w) / (1 + w * w)), 2e-14,
             "Continuous return difference");
        near(p.sensitivity_max, std::sqrt((1 + w * w) / (9 + w * w)), 2e-14,
             "Continuous sensitivity");
        near(p.complementary_sensitivity_max, 2 / std::sqrt(9 + w * w), 2e-14,
             "Continuous complementary sensitivity");
    }
    check(result.gain_crossovers.size() == 1 && result.phase_crossovers.empty(),
          "One gain crossing and no phase crossing");
    near(result.peak_sensitivity, std::sqrt(101.0 / 109), 2e-14, "Sampled peak");
    near(result.peak_complementary_sensitivity, 2.0 / 3, 2e-14, "Sampled T peak");
}

void discrete() {
    DiscreteStateSpace loop{Matrix::Constant(1, 1, 0.5), Matrix::Ones(1, 1),
                            Matrix::Ones(1, 1), Matrix::Zero(1, 1), 0.2};
    Vector grid(3);
    grid << 0, pi / 0.4, pi / 0.2;
    const auto result = analyze_frequency_robustness(loop, grid);
    for (Eigen::Index k = 0; k < grid.size(); ++k) {
        const Complex z = std::polar(1.0, grid(k) * loop.sample_time);
        const Complex l = 1.0 / (z - 0.5);
        const auto& p = result.points[static_cast<std::size_t>(k)];
        near(p.sensitivity_max, std::abs(1.0 / (1.0 + l)), 2e-14, "Discrete sensitivity");
        near(p.complementary_sensitivity_max, std::abs(l / (1.0 + l)), 2e-14,
             "Discrete complementary sensitivity");
    }
    // A one-sample delay has a real, negative response at Nyquist. A residual
    // sin(pi) incorrectly hides the phase crossover and can mask a pole at -1.
    DiscreteStateSpace delay{Matrix::Zero(1, 1), Matrix::Ones(1, 1),
                             Matrix::Constant(1, 1, 2), Matrix::Zero(1, 1), 0.3};
    const double nyquist = pi / delay.sample_time;
    Vector endpoints(2);
    endpoints << nyquist / 2, nyquist;
    const auto delayed = analyze_frequency_robustness(delay, endpoints);
    check(delayed.phase_crossovers.size() == 1, "Missing Nyquist phase crossover");
    near(delayed.phase_crossovers[0].angular_frequency, nyquist, 0, "Crossover at Nyquist");
    near(delayed.phase_crossovers[0].margin, 0.5, 0, "Nyquist gain margin");
    delay.A(0, 0) = -1;
    for (double w : {nyquist, -nyquist}) {
        for (bool batch : {false, true}) {
            bool pole = false;
            try {
                if (batch)
                    (void)frequency_response(delay, Vector::Constant(1, w));
                else
                    (void)frequency_response(delay, w);
            } catch (const std::runtime_error&) {
                pole = true;
            }
            check(pole, "Discrete pole must be singular at either signed Nyquist endpoint");
        }
        check(frequency_response(delay, std::nextafter(w, 0.0)).allFinite(),
              "Do not snap the frequency neighboring Nyquist to the pole");
    }
    grid(2) += 0.01;
    rejects([&] { analyze_frequency_robustness(loop, grid); });
}

void mimo() {
    Vector grid(1);
    grid << 1;
    ComplexMatrix l = ComplexMatrix::Zero(2, 2);
    for (double a : {1.0, 10.0, 100.0}) {
        l(0, 1) = a;
        const auto result = analyze_frequency_robustness(grid, {l});
        const auto& p = result.points.front();
        const double largest = (std::sqrt(a * a + 4) + a) / 2;
        near(p.return_difference_min, 1 / largest, 1e-12, "Non-normal minimum");
        near(p.sensitivity_max, largest, 1e-10, "Non-normal sensitivity");
        near(p.complementary_sensitivity_max, a, 1e-12, "Non-normal complementary sensitivity");
        check(result.gain_crossovers.empty() && result.phase_crossovers.empty(),
              "MIMO has no scalar margins");
    }
    ComplexMatrix singular_loop = ComplexMatrix::Zero(2, 2);
    singular_loop(1, 1) = -1;
    const auto singular = analyze_frequency_robustness(grid, {singular_loop});
    check(singular.points[0].singular && std::isinf(singular.peak_sensitivity),
          "Rank-deficient MIMO return difference");
    // A unitary change of channel coordinates preserves singular values.
    ComplexMatrix u(2, 2);
    u << 1, Complex(0, 1), Complex(0, 1), 1;
    u /= std::sqrt(2.0);
    const ComplexMatrix rotated = u * l * u.adjoint();
    const auto r = analyze_frequency_robustness(grid, {rotated});
    near(r.peak_complementary_sensitivity, 100, 1e-10, "Unitary coordinate invariance");
}

void crossings_and_singular() {
    Vector grid(2);
    grid << 1, 3;
    const auto result = analyze_frequency_robustness(
        grid, {scalar(std::polar(2.0, -5 * pi / 6)), scalar(std::polar(0.5, -7 * pi / 6))});
    check(result.gain_crossovers.size() == 1 && result.phase_crossovers.size() == 1,
          "Interpolated crossings");
    near(result.gain_crossovers[0].angular_frequency, 7.0 / 3, 1e-14, "Gain crossover");
    near(result.gain_crossovers[0].margin, -pi / 18, 1e-14, "Phase margin");
    near(result.phase_crossovers[0].angular_frequency, 2, 1e-14, "Phase crossover");
    near(result.phase_crossovers[0].margin, 0.8, 1e-14, "Gain margin factor");
    const auto singular = analyze_frequency_robustness(grid, {scalar(-1), scalar(0)});
    check(singular.points[0].singular && std::isinf(singular.peak_sensitivity) &&
              std::isinf(singular.peak_complementary_sensitivity),
          "Singular return difference is explicit");
    near(singular.minimum_return_difference, 0, 0, "Zero return difference");
    const auto flat = analyze_frequency_robustness(grid, {scalar(1), scalar(1)});
    check(flat.gain_crossovers.empty() && flat.phase_crossovers.empty(), "Flat level is ambiguous");
    const auto no_crossing = analyze_frequency_robustness(grid, {scalar(0.1), scalar(0.2)});
    check(no_crossing.gain_crossovers.empty() && no_crossing.phase_crossovers.empty(),
          "No crossover on sampled grid");
    Vector longer_grid(5);
    longer_grid << 0, 1, 2, 3, 4;
    const auto multiple = analyze_frequency_robustness(
        longer_grid, {scalar(0.5), scalar(2), scalar(1), scalar(0.5), scalar(2)});
    check(multiple.gain_crossovers.size() == 3, "Multiple crossings and exact sample");
    near(multiple.gain_crossovers[1].angular_frequency, 2, 0, "Exact crossover is unique");
    const auto near_singular = analyze_frequency_robustness(grid, {scalar(-1 + 1e-12), scalar(0)}, 1e-10);
    check(near_singular.points[0].singular, "User rank tolerance");
}

void exact_real_scalar_threshold() {
    const Vector grid=Vector::Ones(1);
    const auto at=[&](double l,double t){return analyze_frequency_robustness(grid,{scalar(l)},t).points.front();};
    // The exact relative difference is 1/3, strictly above its rounded
    // binary64 value. Changing the tolerance by one ULP reverses the test.
    const double third=1./3.;
    const auto half=at(-.5,third);
    check(!half.singular,"Finite scalar inverse when exact relative difference exceeds rounded tolerance");
    near(half.sensitivity_max,2.,0.,"Exact real-scalar sensitivity");
    near(half.complementary_sensitivity_max,1.,0.,"Exact real-scalar complementary sensitivity");
    check(at(-.5,std::nextafter(third,1.)).singular,"One-ULP larger tolerance is strictly above the true ratio");
    const auto quarter=at(-.25,.6);
    check(!quarter.singular,"Exact 3/5 is strictly above rounded binary64 0.6");
    near(quarter.sensitivity_max,4./3.,0.,"Quarter-loop sensitivity");
    // The denominator 2-2^-53 rounds to two, but the original inequality
    // is strictly resolved, not equality at the rounded quotient.
    const auto nearly=at(std::nextafter(-1.,0.),0x1p-54);
    check(!nearly.singular,"Do not lose a near-unit real loop ratio to rounded denominator");
    near(nearly.sensitivity_max,0x1p53,0.,"Exact near-unit scalar sensitivity");
    near(nearly.complementary_sensitivity_max,0x1p53-1.,0.,"Exact near-unit complementary sensitivity");
    check(at(-3.,.5).singular,"True equality remains singular");
    check(!at(-3.,std::nextafter(.5,0.)).singular,"Strictly smaller represented threshold remains resolved");
    check(at(-1.,0.).singular&&at(-1.,1.).singular,"True singularity remains explicit");
    for(double gain:{0.,.5,1.,0x1p900,std::numeric_limits<double>::max()}){
        check(at(gain,1.).singular&&!at(gain,std::nextafter(1.,0.)).singular,
              "Nonnegative real loop ratio is exactly one across units");
    }
}

void phase_crossing_resolution() {
    Vector grid(2);
    grid << 1.0, 3.0;
    for (double q : {0x1p-30, 0x1p-60, 0x1p-1000,
                     std::numeric_limits<double>::denorm_min()}) {
        for (double sign : {-1.0, 1.0}) {
            // Angles relative to -1 are exactly opposite: atan(q/2) and
            // -atan(q/2). At the smallest q the angles themselves underflow
            // but their interpolation fraction is 1/2.
            const auto across = analyze_frequency_robustness(
                grid, {scalar(Complex(-2.0, sign * q)),
                       scalar(Complex(-4.0, -sign * 2.0 * q))});
            check(across.phase_crossovers.size() == 1, "Tiny signed phase crossing is preserved");
            near(across.phase_crossovers[0].angular_frequency, 2.0, 0.0,
                 "Symmetric negative-axis interpolation fraction");
            near(across.phase_crossovers[0].margin, 1.0 / 3.0, 1e-15,
                 "Gain margin at the tiny-angle crossing");
            const auto same_side = analyze_frequency_robustness(
                grid, {scalar(Complex(-2.0, sign * q)), scalar(Complex(-4.0, sign * q))});
            check(same_side.phase_crossovers.empty(), "No snapping near the negative axis");
            const auto positive_axis = analyze_frequency_robustness(
                grid, {scalar(Complex(2.0, sign * q)), scalar(Complex(4.0, -sign * q))});
            check(positive_axis.phase_crossovers.empty(), "Positive-axis wrap is not a phase crossing");
            if (q <= 0x1p-60) {
                // |(-1, q)| is strictly above one for any represented
                // q!=0, even when hypot rounds to exactly one. The true
                // near-endpoint bracket still preserves the tiny margin.
                const auto not_unity = analyze_frequency_robustness(
                    Vector::Constant(1, 1.0), {scalar(Complex(-1.0, sign * q))});
                check(not_unity.gain_crossovers.empty(), "Rounded unity is not exact unity");
                const auto unity = analyze_frequency_robustness(
                    grid, {scalar(Complex(std::nextafter(-1.,0.), sign*q)),
                           scalar(Complex(-1.,sign*q))});
                check(unity.gain_crossovers.size() == 1, "True near-unit magnitude bracket");
                near(unity.gain_crossovers[0].margin, -sign * q, 0.0,
                     "Preserve the represented signed phase margin at a real gain crossing");
            }
        }
    }
}

void strict_phase_endpoint_resolution() {
    Vector grid(2);grid<<1.,3.;
    const double eta=std::numeric_limits<double>::denorm_min();
    for(double sign:{-1.,1.}) {
        // The samples have strictly opposite angles (both normal for
        // q=2^-60). The fraction rounds to one or sufficiently near zero
        // in reverse, including subnormal angles. The represented
        // endpoint is not an actual negative-real-axis sample.
        for(double q:{0x1p-60,0x1p-1000,eta}) {
            const Complex a(-2.,sign),b(-4.,-sign*q);
            auto forward=analyze_frequency_robustness(grid,{scalar(a),scalar(b)});
            auto reverse=analyze_frequency_robustness(grid,{scalar(b),scalar(a)});
            check(forward.phase_crossovers.size()==1&&reverse.phase_crossovers.size()==1&&
                  forward.gain_crossovers.empty()&&reverse.gain_crossovers.empty(),
                  "Strict phase crossing survives a rounded interpolation endpoint");
            near(forward.phase_crossovers[0].angular_frequency,3.,0.,"Represented right endpoint crossing");
            near(reverse.phase_crossovers[0].angular_frequency,1.,0.,"Represented left endpoint crossing");
            near(forward.phase_crossovers[0].margin,.25,0.,"Right-anchor gain margin");
            near(reverse.phase_crossovers[0].margin,.25,0.,"Left-anchor gain margin");
        }
        // Independent high-precision atan(1/2) reference: with the first
        // angle atan(eta/4), the fraction is subnormal (or the computed one
        // is zero), but applying it to 2^900 yields a normal frequency.
        Vector wide(2);wide<<0.,0x1p900;
        const auto subnormal=analyze_frequency_robustness(wide,{scalar(Complex(-4.,sign*eta)),scalar(Complex(-2.,-sign))});
        check(subnormal.phase_crossovers.size()==1,"Scaled subnormal phase fraction keeps wide frequency");
        near(subnormal.phase_crossovers[0].angular_frequency/0x1.14125d3f2e9a7p-175,1.,4e-15,"High precision subnormal phase bracket frequency");
        near(subnormal.phase_crossovers[0].margin,.25,0.,"Subnormal phase bracket margin");
        // A nonzero already represented subnormal fraction loses relative
        // precision on a wide interval unless scaled before materialization.
        const auto rounded=analyze_frequency_robustness(wide,{scalar(Complex(-2.,sign*0x1p-1050)),scalar(Complex(-2.,-sign))});
        check(rounded.phase_crossovers.size()==1,"Nonzero subnormal fraction preserved");
        near(rounded.phase_crossovers[0].angular_frequency/0x1.14125d3f2e9a7p-150,1.,4e-15,"No subnormal fraction double rounding before frequency multiplication");
        const auto tiny=analyze_frequency_robustness(wide,{scalar(Complex(-0x1p800,sign*eta)),scalar(Complex(-2.,-sign))});
        check(tiny.phase_crossovers.size()==1,"Unrepresentable phase fraction keeps finite crossing frequency");
        near(tiny.phase_crossovers[0].angular_frequency/0x1.14125d3f2e9a7p-973,1.,4.e-15,"High precision extremely tiny bracket frequency");
        near(tiny.phase_crossovers[0].margin/0x1p-800,1.,4.e-15,"Extremely tiny phase bracket gain margin");
        const auto below=analyze_frequency_robustness(wide,{scalar(Complex(-0x1p1020,sign*eta)),scalar(Complex(-2.,-sign))});
        check(below.phase_crossovers.size()==1&&below.phase_crossovers[0].angular_frequency==0.,
              "Strict crossing can itself round to zero frequency");
        near(below.phase_crossovers[0].margin/0x1p-1020,1.,4.e-15,"Rounded-zero frequency still has finite margin");
        Vector grid3(3);grid3<<0.,1.,2.;
        const auto dedup=analyze_frequency_robustness(grid3,{scalar(Complex(-2.,sign)),scalar(Complex(-4.,-sign*eta)),scalar(Complex(-2.,sign))});
        check(dedup.phase_crossovers.size()==1&&dedup.phase_crossovers[0].angular_frequency==1.,
              "Two strict adjacent crossings rounding to the same sample remain deduplicated");
        near(dedup.phase_crossovers[0].margin,.25,0.,"Deduplicated first crossing margin");
        const auto same=analyze_frequency_robustness(grid,{scalar(Complex(-2.,sign)),scalar(Complex(-4.,sign*eta))});
        check(same.phase_crossovers.empty(),"No false same-side near-endpoint crossover");
    }
}

void gain_crossing_resolution() {
    Vector grid3(3);grid3<<1.,2.,3.;
    const auto phantom=analyze_frequency_robustness(
        grid3,{scalar(2.),scalar(Complex(1.,0x1p-28)),scalar(2.)});
    check(phantom.gain_crossovers.empty(),"All exact magnitudes above one have no unity crossing");
    Vector grid(2);grid<<1.,3.;
    const double x=std::nextafter(1.,0.), y=0x1p-26;
    // |x|=1-2^-53, |1+i*y|=sqrt(1+2^-52);
    // the true magnitude interpolation fraction rounds to 1/2.
    const auto bracket=analyze_frequency_robustness(
        grid,{scalar(x),scalar(Complex(1.,y))});
    check(bracket.gain_crossovers.size()==1,"True gain bracket despite rounded endpoint");
    near(bracket.gain_crossovers[0].angular_frequency,2.,4e-15,
         "Use the actual sub-ULP magnitude gap at a rounded unity sample");
    // The following two represented squared magnitudes are strictly on
    // opposite sides of one, although both hypot calls round to one.
    // Exact dyadic squares and high-precision roots give frequency 2.5.
    const auto hidden=analyze_frequency_robustness(
        grid,{scalar(Complex(x,std::nextafter(y,0.))),scalar(Complex(x,y))});
    check(hidden.gain_crossovers.size()==1,"Rounded flat run can hide a true isolated gain crossing");
    near(hidden.gain_crossovers[0].angular_frequency,2.5,4e-15,
         "Interpolated frequency uses both tiny signed magnitude gaps");
    // A nonzero gap farther from unity still loses relative precision if
    // obtained by subtracting one from a rounded hypot. Independent
    // 160-digit roots give this interpolation frequency on [0,1].
    Vector unit_grid(2);unit_grid<<0.,1.;
    const auto moderate=analyze_frequency_robustness(
        unit_grid,{scalar(Complex(1.,0x1p-10)),scalar(.5)});
    check(moderate.gain_crossovers.size()==1,"Moderately near-unit complex gain bracket");
    near(moderate.gain_crossovers[0].angular_frequency/9.536731795392822e-07,1.,1e-14,
         "Recover relative precision of a nonzero cancelled magnitude gap");
    const auto exact_flat=analyze_frequency_robustness(
        grid,{scalar(1.),scalar(Complex(0.,1.))});
    check(exact_flat.gain_crossovers.empty(),"True unit-magnitude interval remains ambiguous");
    // The magnitude gap of 1+i*2^-600 is approximately 2^-1201.
    // Across a 2^1023-wide frequency interval against 0.5, t≈2^-1200
    // underflows physically but the interpolated frequency rounds 2^-177.
    Vector wide_grid(2);wide_grid<<0.,0x1p1023;
    const auto wide=analyze_frequency_robustness(
        wide_grid,{scalar(Complex(1.,0x1p-600)),scalar(.5)});
    check(wide.gain_crossovers.size()==1,"Tiny physical fraction retains a representable crossing");
    near(wide.gain_crossovers[0].angular_frequency/0x1p-177,1.,2e-15,
         "Scale interpolation before the fraction can underflow");
    // Even exact axial magnitudes have this fraction-range issue:
    // t=(2^-53)/(2^1023-(1-2^-53)) rounds to zero.
    const auto axial_wide=analyze_frequency_robustness(
        wide_grid,{scalar(x),scalar(0x1p1023)});
    check(axial_wide.gain_crossovers.size()==1,"Wide real magnitude bracket");
    near(axial_wide.gain_crossovers[0].angular_frequency/0x1p-53,1.,2e-15,
         "An underflowing real interpolation fraction also retains its physical frequency");
}

void scaled_mimo_robustness() {
    // All requested singular values and peak gains are finite, although the
    // Frobenius magnitude of L is not representable even for two channels.
    const Vector grid = Vector::Constant(1, 1.0);
    for (int n : {2, 4, 8}) {
        const double magnitude = 1.6e308;
        const ComplexMatrix l = magnitude * ComplexMatrix::Identity(n, n);
        for (double tolerance : {0.0, -1.0, 0.9 / std::sqrt(n)}) {
            const auto point = analyze_frequency_robustness(grid, {l}, tolerance).points.front();
            check(!point.singular, "Finite singular values survive an overflowing Frobenius norm");
            near(point.return_difference_min / magnitude, 1.0, 1e-14, "Minimum return difference");
            near(point.return_difference_max / magnitude, 1.0, 1e-14, "Maximum return difference");
            near(point.sensitivity_max / (1.0 / magnitude), 1.0, 1e-14, "Subnormal sensitivity");
            near(point.complementary_sensitivity_max, 1.0, 1e-14, "Finite complementary sensitivity");
        }
        check(analyze_frequency_robustness(grid, {l}, 1.1 / std::sqrt(n)).points.front().singular,
              "Scaled return difference retains the original relative singularity criterion");
    }
    const Complex value(1.1e308, -1.1e308);
    const double magnitude = std::abs(value);
    const ComplexMatrix l = value * ComplexMatrix::Identity(2, 2);
    const auto point = analyze_frequency_robustness(grid, {l}).points.front();
    check(!point.singular, "Scale both real and imaginary loop components");
    near(point.return_difference_max / magnitude, 1.0, 1e-14, "Complex scaled singular value");
    near(point.sensitivity_max / (1.0 / magnitude), 1.0, 1e-14, "Complex scaled sensitivity");
    bool overflow = false;
    try {
        const ComplexMatrix unrepresentable =
            Complex(1.7e308, 1.7e308) * ComplexMatrix::Identity(2, 2);
        (void)analyze_frequency_robustness(grid, {unrepresentable});
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "A genuinely unrepresentable singular value still fails");
}

void independent_extreme_mimo_channels() {
    const Vector grid=Vector::Constant(1,1.0);
    ComplexMatrix l=ComplexMatrix::Zero(2,2);
    l(0,0)=0x1p1023;
    l(1,1)=std::nextafter(-1.0,0.0);
    auto verify_real=[&](const ComplexMatrix& loop) {
        const auto result=analyze_frequency_robustness(grid,{loop},0.0);
        const auto& p=result.points.front();
        check(!p.singular,"Finite independent weak return difference is not a true singularity");
        near(p.return_difference_min,0x1p-53,0.,"Representable weak diagonal return difference");
        near(p.return_difference_max,0x1p1023,0.,"Representable largest diagonal return difference");
        near(p.sensitivity_max,0x1p53,0.,"Exact sensitivity of weak independent channel");
        near(p.complementary_sensitivity_max,0x1p53-1.,0.,"Exact complementary sensitivity of weak independent channel");
        check(result.peak_sensitivity==p.sensitivity_max&&result.peak_complementary_sensitivity==p.complementary_sensitivity_max&&
              result.minimum_return_difference==p.return_difference_min&&result.gain_crossovers.empty()&&result.phase_crossovers.empty(),
              "MIMO aggregate peaks and margin convention");
        for (double tolerance : {std::numeric_limits<double>::denorm_min(),1e-12,-1.0}) {
            const auto limited=analyze_frequency_robustness(grid,{loop},tolerance).points.front();
            check(limited.singular&&limited.return_difference_min==0x1p-53&&std::isinf(limited.sensitivity_max),
                  "Original positive relative rank criterion remains active");
        }
    };
    verify_real(l);
    verify_real(ComplexMatrix(l.colwise().reverse().rowwise().reverse()));

    // Both complex components and return difference span exponents beyond
    // the range of a single normalized binary64 matrix, yet requested physical
    // singular values and peak gains are finite.
    ComplexMatrix complex=ComplexMatrix::Zero(2,2);
    complex(0,0)=Complex(0x1p1022,0x1p1022);
    complex(1,1)=Complex(-1.,0x1p-1000);
    const auto cp=analyze_frequency_robustness(grid,{complex},0.0).points.front();
    check(!cp.singular,"Complex diagonal weak direction retains nonzero imaginary part");
    near(cp.return_difference_min,0x1p-1000,0.,"Tiny complex return difference");
    near(cp.return_difference_max/(std::sqrt(2.)*0x1p1022),1.,1e-15,"Largest finite complex magnitude");
    near(cp.sensitivity_max,0x1p1000,0.,"Large but representable complex sensitivity");
    near(cp.complementary_sensitivity_max,0x1p1000,0.,"Large but representable complex complementary sensitivity");

    ComplexMatrix frobenius=ComplexMatrix::Zero(4,4);
    for (Eigen::Index i=0;i<3;++i) frobenius(i,i)=1.2e308;
    frobenius(3,3)=std::nextafter(-1.,0.);
    const auto fp=analyze_frequency_robustness(grid,{frobenius},0.0).points.front();
    check(!fp.singular,"Overflowing Frobenius scale cannot erase a physical diagonal singular value");
    near(fp.return_difference_min,0x1p-53,0.,"Weak direction with overflowing total norm");
    near(fp.return_difference_max,1.2e308,0.,"Strong direction with overflowing total norm");
    near(fp.sensitivity_max,0x1p53,0.,"Scaled independent-channel peak sensitivity");

    l(1,1)=-1.;
    const auto singular=analyze_frequency_robustness(grid,{l},0.).points.front();
    check(singular.singular&&singular.return_difference_min==0.&&std::isinf(singular.sensitivity_max)&&
          std::isinf(singular.complementary_sensitivity_max),"Exact singular diagonal remains singular");
    l(1,1)=Complex(-1.,std::numeric_limits<double>::denorm_min());
    bool overflow=false;
    try{(void)analyze_frequency_robustness(grid,{l},0.0);}catch(const std::overflow_error&){overflow=true;}
    check(overflow,"Genuinely unrepresentable inverse sensitivity is not returned as finite");

    // Nonzero off-diagonal coupling, however small, remains a general MIMO
    // problem. A tolerance-based diagonal shortcut would erase this gain.
    ComplexMatrix coupled=ComplexMatrix::Zero(2,2);
    coupled(0,1)=0x1p-300;
    const auto tiny=analyze_frequency_robustness(grid,{coupled},0.0).points.front();
    check(!tiny.singular&&tiny.complementary_sensitivity_max>0.,"Do not classify tiny nonzero off-diagonal coupling as diagonal");
    near(tiny.complementary_sensitivity_max/0x1p-300,1.,1e-14,"Tiny nonnormal complementary sensitivity");

    // Keep dense scaled SVD coverage even though the existing independent
    // channel Frobenius tests now take the exact diagonal path.
    coupled(0,1)=coupled(1,0)=1.6e308;
    const auto dense=analyze_frequency_robustness(grid,{coupled},0.0).points.front();
    check(!dense.singular,"Dense non-diagonal finite singular values survive overflowing total norm");
    near(dense.return_difference_min/1.6e308,1.,1e-14,"Dense return-difference minimum");
    near(dense.return_difference_max/1.6e308,1.,1e-14,"Dense return-difference maximum");
    near(dense.sensitivity_max/(1./1.6e308),1.,1e-14,"Dense scaled sensitivity");
    near(dense.complementary_sensitivity_max,1.,1e-14,"Dense scaled complementary sensitivity");
}

void validation() {
    Vector grid(2);
    grid << 1, 1;
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1), scalar(2)}); });
    grid(1) = 2;
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1)}); });
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1), ComplexMatrix::Zero(2, 2)}); });
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1), scalar(2)},
                                               std::numeric_limits<double>::quiet_NaN()); });
    rejects([&] { analyze_frequency_robustness(grid, {scalar(1), scalar(Complex(
        std::numeric_limits<double>::infinity(), 0))}); });
}

void all_frequency_certificates() {
    const Matrix unit = Matrix::Ones(1, 1);
    const Matrix zero = Matrix::Zero(1, 1);
    const ContinuousStateSpace continuous_loop{-unit, unit, 2.0 * unit, zero};
    // S=(s+1)/(s+3) has norm 1. T=2/(s+3) has norm 2/3.
    const auto additive = certify_loop_robustness(continuous_loop, unit, 1.5);
    check(additive.complete() && additive.minimum_scaled_eigenvalue > 0.0 &&
              additive.perturbation_radius <= 2.0 / 3.0 && additive.perturbation_radius > 0.66,
          "Continuous storage certifies a nonzero additive loop radius");
    const auto multiplicative = certify_loop_robustness(
        continuous_loop, unit, 0.8, LoopPerturbation::output_multiplicative);
    check(multiplicative.complete() && multiplicative.perturbation_radius > 1.24 &&
              !certify_loop_robustness(continuous_loop, unit, 0.6,
                                      LoopPerturbation::output_multiplicative).complete(),
          "Continuous output-multiplicative certificate uses complementary sensitivity");
    check(!certify_loop_robustness(continuous_loop, unit, 0.9).complete(),
          "A requested bound below the true continuous sensitivity is rejected");

    const DiscreteStateSpace discrete_loop{0.6 * unit, unit, 0.2 * unit, zero, 0.1};
    // S=(z-0.6)/(z-0.4) peaks at z=-1. T peaks at z=1.
    const auto discrete_certificate = certify_loop_robustness(discrete_loop, 0.3 * unit, 1.3);
    check(discrete_certificate.complete() && discrete_certificate.perturbation_radius > 0.76 &&
              !certify_loop_robustness(discrete_loop, 0.3 * unit, 1.1).complete(),
          "Discrete storage uses the one-sample dissipation with the Nyquist endpoint");
    check(certify_loop_robustness(discrete_loop, 0.15 * unit, 0.52,
                                 LoopPerturbation::output_multiplicative).complete(),
          "Discrete complementary sensitivity has a certified multiplier radius");

    const ContinuousStateSpace hidden_unstable{unit, zero, zero, zero};
    check(!certify_loop_robustness(hidden_unstable, unit, 2.0).complete(),
          "A small sampled response cannot mask an unstable realized state");
    const ContinuousStateSpace ill_posed{-unit, unit, unit, -unit};
    check(certify_loop_robustness(ill_posed, unit, 2.0).perturbation_radius == 0.0,
          "Singular direct return difference gives no certificate");
    rejects([&] { certify_loop_robustness(continuous_loop, Matrix::Identity(2, 2), 1.5); });
}

void cancellation_safe_certificates() {
    const Matrix unit = Matrix::Ones(1,1), zero = Matrix::Zero(1,1);
    const double a = 0x1p60, g = 0x1p62;
    const double bad_b = a + 0x1p31, bad_c = 1.0 - 0x1p-29;
    const double good_b = a + 0x1p29, good_c = 1.0 - 0x1p-31;
    // Exact products (H+u)(H-u)=H^2-u^2, H=2^30.
    // These are poles 4 (unstable) and 1/4 (stable), respectively;
    // rounded multiplication/subtraction makes them both look like zero.
    const DiscreteStateSpace unstable{a*unit,bad_b*unit,bad_c*unit,zero,0.1};
    const DiscreteStateSpace stable{a*unit,good_b*unit,good_c*unit,zero,0.1};
    const ContinuousStateSpace continuous{-a*unit,-bad_b*unit,bad_c*unit,zero};
    // J=3, so the exact solved output is bad_c/3, a non-dyadic rational.
    // The true nominal discrete pole is again 4.
    const DiscreteStateSpace unresolved{a*unit,(3.0*bad_b)*unit,bad_c*unit,2.0*unit,0.1};
    const double tiny = std::numeric_limits<double>::denorm_min();
    const DiscreteStateSpace underflow{zero,tiny*unit,0.5*unit,zero,0.1};
    const DiscreteStateSpace exact_zero{0.5*unit,unit,0.5*unit,zero,0.1};
    const DiscreteStateSpace negligible{0.5*unit,0x1p-600*unit,0x1p-600*unit,zero,0.1};
    Matrix A = Matrix::Zero(2,2), B = A, C = A, D = A;
    A.diagonal() << a, 0.6;
    B.diagonal() << bad_b, 1.0;
    C.diagonal() << bad_c, 0.2;
    const DiscreteStateSpace mimo_unstable{A,B,C,D,0.1};
    A << a,8.0,0.0,0.5;
    B << good_b,8.0,0.0,1.0;
    C << good_c,0.0,0.0,1.0;
    // Exact closed dynamics diag(1/4,-1/2), including an exactly cancelled
    // genuine off-diagonal feedback product.
    const DiscreteStateSpace mimo_stable{A,B,C,D,0.1};
    // Power-of-two direct return difference and exact inverse solve:
    // J=2, B*J^-1=bad_b, C unchanged, exact pole still 4.
    const DiscreteStateSpace exact_direct{a*unit,(2.0*bad_b)*unit,bad_c*unit,unit,0.1};
    for (auto channel : {LoopPerturbation::additive, LoopPerturbation::output_multiplicative}) {
        const auto bad = certify_loop_robustness(unstable,2.0*unit,g,channel);
        check(!bad.complete() && bad.perturbation_radius == 0.0 &&
              bad.status == NumericalStatus::tolerance_not_met && bad.minimum_scaled_eigenvalue < 0.0,
              "Exact represented feedback pole 4 cannot receive a robustness certificate");
        const auto good = certify_loop_robustness(stable,2.0*unit,g,channel);
        check(good.complete() && good.perturbation_radius > 0.0 &&
              good.minimum_scaled_eigenvalue > 0.0,
              "Exact represented stable pole 1/4 retains a strict certificate");
        check(certify_loop_robustness(continuous,2.0*unit,g,channel).complete(),
              "Continuous exact represented stable pole -4 retains a strict certificate");
        const auto uncertain = certify_loop_robustness(unresolved,2.0*unit,g,channel);
        check(!uncertain.complete() && uncertain.perturbation_radius == 0.0 &&
              uncertain.status == NumericalStatus::numerical_failure,
              "Severe feedback cancellation with nonexact return-difference solve is unresolved");
        const auto smaller = certify_loop_robustness(underflow,2.0*unit,4.0,channel);
        check(!smaller.complete() && smaller.perturbation_radius == 0.0 &&
              smaller.status == NumericalStatus::numerical_failure,
              "Do not replace an unrepresentably small corrected pole by zero");
        check(certify_loop_robustness(exact_zero,unit,2.0,channel).complete(),
              "Ordinary exact zero nominal pole retains a strict certificate");
        check(certify_loop_robustness(negligible,unit,2.0,channel).complete(),
              "Negligible underflowing feedback on a normal pole is not severe cancellation");
        check(certify_loop_robustness(mimo_stable,2.0*Matrix::Identity(2,2),g,channel).complete(),
              "Exact represented stable multivariable realization remains certified");
        const auto coupled = certify_loop_robustness(mimo_unstable,2.0*Matrix::Identity(2,2),g,channel);
        check(!coupled.complete() && coupled.perturbation_radius == 0.0,
              "A hidden unstable pole in a second channel cannot be certified");
        const auto direct = certify_loop_robustness(exact_direct,2.0*unit,g,channel);
        check(!direct.complete() && direct.perturbation_radius == 0.0,
              "Power-of-two nonzero direct return difference cannot hide pole 4");
    }
}

} // namespace

int main() {
    continuous();
    discrete();
    mimo();
    crossings_and_singular();
    exact_real_scalar_threshold();
    phase_crossing_resolution();
    strict_phase_endpoint_resolution();
    gain_crossing_resolution();
    scaled_mimo_robustness();
    independent_extreme_mimo_channels();
    validation();
    all_frequency_certificates();
    cancellation_safe_certificates();
}


#include <control_library/nelder_mead.hpp>

#include <algorithm>
#include <cfenv>
#include <cstring>
#include <iostream>
#include <utility>
#include <vector>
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

template <typename F> void invalid(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid Nelder-Mead problem accepted");
}

void check_convergence(const NelderMeadResult& result, const NelderMeadOptions& options) {
    require(result.complete() && result.solution.allFinite() &&
                std::isfinite(result.objective) &&
                result.simplex_diameter <= options.simplex_tolerance &&
                result.objective_spread <= options.objective_tolerance &&
                result.evaluations <= options.maximum_evaluations,
            "Both simplex and objective spread must meet their stopping tolerances");
}

void smooth_and_nonsmooth() {
    const Vector optimum = (Vector(2) << 1.25, -2.5).finished();
    const Matrix H = (Matrix(2, 2) << 4., 1., 1., 2.).finished();
    NelderMeadOptions options;
    options.initial_steps = (Vector(2) << 1., .5).finished();
    options.simplex_tolerance = 1e-9;
    options.objective_tolerance = 1e-14;
    std::size_t calls = 0;
    const auto quadratic = solve_nelder_mead([&](const Vector& x) {
        ++calls;
        const Vector d = x - optimum;
        return .5 * d.dot(H * d);
    }, (Vector(2) << 4., 3.).finished(), options);
    check_convergence(quadratic, options);
    require((quadratic.solution - optimum).norm() < 1e-7 &&
                quadratic.objective < 1e-14 && calls == quadratic.evaluations,
            "Coupled positive-definite quadratic: analytical minimum and call count");

    options.initial_steps = Vector{};
    const auto rosenbrock = solve_nelder_mead([](const Vector& x) {
        const double a = 1. - x(0), b = x(1) - x(0) * x(0);
        return a * a + 100. * b * b;
    }, (Vector(2) << -1.2, 1.).finished(), options);
    check_convergence(rosenbrock, options);
    require((rosenbrock.solution - Vector::Ones(2)).norm() < 1e-7 &&
                rosenbrock.objective < 1e-14,
            "Rosenbrock valley converges to the analytical minimum");

    options.objective_tolerance = 1e-9;
    const Vector corner = (Vector(2) << .25, -.5).finished();
    const auto nonsmooth = solve_nelder_mead([=](const Vector& x) {
        return std::abs(x(0) - corner(0)) + 2. * std::abs(x(1) - corner(1));
    }, (Vector(2) << 0., 0.).finished(), options);
    check_convergence(nonsmooth, options);
    require((nonsmooth.solution - corner).norm() < 1e-7,
            "A nondifferentiable weighted absolute-value objective");
}

void normalization_and_representability() {
    NelderMeadOptions options;
    const Vector initial = (Vector(2) << 1e6, 0.).finished();
    const Vector steps = (Vector(2) << 64., 1e-10).finished();
    const Vector reference = (Vector(2) << 4., -10.).finished();
    const Vector target = initial + steps.cwiseProduct(reference);
    options.initial_steps = steps;
    options.simplex_tolerance = 1e-8;
    options.objective_tolerance = 1e-14;
    const auto fit = solve_nelder_mead([=](const Vector& x) {
        return (x - target).cwiseQuotient(steps).squaredNorm();
    }, initial, options);
    check_convergence(fit, options);
    require((fit.solution - target).cwiseQuotient(steps).norm() < 1e-7,
            "User coordinate steps normalize very different parameter units");

    const double peak = std::numeric_limits<double>::max();
    options.initial_steps = Vector::Constant(1, .25 * peak);
    options.objective_tolerance = 1e-10;
    const auto high = solve_nelder_mead([=](const Vector& x) {
        require(x.allFinite(), "The callback is never evaluated at an infinite coordinate");
        const double d = x(0) / peak - .75;
        return d * d;
    }, Vector::Constant(1, peak), options);
    check_convergence(high, options);
    require(std::abs(high.solution(0) / peak - .75) < 1e-8,
            "An overflowing positive initial step can use the negative orientation");

    options.initial_steps = Vector::Constant(1, 1e-300);
    const auto granularity = solve_nelder_mead([](const Vector&) { return 1.; },
                                                Vector::Constant(1, 1e100), options);
    require(granularity.status == NumericalStatus::tolerance_not_met &&
                granularity.evaluations == 1 && granularity.solution(0) == 1e100,
            "A physically unrepresentable initial simplex step cannot certify convergence");
}

void scaled_quadratic_family() {
    // Positive diagonal plus a rank-one term gives independently known
    // strictly convex minima in two to four dimensions.
    for (int k = 0; k < 64; ++k) {
        const Eigen::Index n = 2 + k % 3;
        Vector initial(n), steps(n), reference(n), q(n);
        Matrix H = Matrix::Zero(n, n);
        for (Eigen::Index i = 0; i < n; ++i) {
            steps(i) = std::pow(10., -8. + 16. * i / (n - 1));
            const int j = static_cast<int>(i);
            initial(i) = steps(i) * (((37 * k + 17 * j) % 97 - 48) / 24.);
            reference(i) = ((29 * k + 53 * j) % 101 - 50) / 25.;
            q(i) = ((13 * k + 47 * j) % 83 - 41) / 20.;
            H(i, i) = 1. + ((17 * k + 31 * j) % 97) / 10.;
        }
        H.noalias() += q * q.transpose();
        const Vector target = initial + steps.cwiseProduct(reference);
        NelderMeadOptions options;
        options.initial_steps = steps;
        options.simplex_tolerance = 1e-8;
        options.objective_tolerance = 1e-12;
        const auto fit = solve_nelder_mead([&](const Vector& x) {
            const Vector d = (x - target).cwiseQuotient(steps);
            return .5 * d.dot(H * d);
        }, initial, options);
        check_convergence(fit, options);
        require((fit.solution - target).cwiseQuotient(steps).norm() < 1e-6,
                "Mixed-scale strictly convex family against analytical minimizers");
    }
}

void flat_and_budgets() {
    NelderMeadOptions options;
    options.initial_steps = Vector::Ones(2);
    const auto flat = solve_nelder_mead([](const Vector&) { return 3.; }, Vector::Zero(2), options);
    check_convergence(flat, options);
    require(flat.objective == 3. && flat.objective_spread == 0. && flat.iterations > 0,
            "A flat objective terminates only after simplex contraction");

    for (std::size_t budget : {1U, 2U, 3U, 4U, 5U, 6U}) {
        options.maximum_evaluations = budget;
        std::size_t calls = 0;
        const auto limited = solve_nelder_mead([&](const Vector&) { ++calls; return 3.; },
                                                Vector::Zero(2), options);
        require(limited.status == NumericalStatus::max_iterations && !limited.complete() &&
                    limited.objective == 3. && limited.evaluations == budget && calls == budget,
                "The budget applies even to a partial initial simplex or shrink");
        if (budget < 3) {
            require(std::isinf(limited.simplex_diameter) && std::isinf(limited.objective_spread),
                    "A partial initial simplex has no fabricated diameter");
        } else {
            require(limited.iterations == 0 && limited.simplex_diameter == 1.,
                    "An incomplete shrink retains the last complete simplex diagnostics");
        }
    }

    options.initial_steps = Vector::Ones(1);
    options.maximum_evaluations = 3;
    const auto reflected = solve_nelder_mead([](const Vector& x) {
        const double d = x(0) - 10.;
        return d * d;
    }, Vector::Zero(1), options);
    require(reflected.status == NumericalStatus::max_iterations && reflected.evaluations == 3 &&
                reflected.iterations == 1 && reflected.solution(0) == 2.,
            "A finite improving reflection remains available when expansion is out of budget");
}

void invalid_trials_and_geometry() {
    NelderMeadOptions options;
    options.initial_steps = Vector::Ones(1);
    options.simplex_tolerance = 1e-9;
    std::size_t rejected = 0;
    const auto recovered = solve_nelder_mead([&](const Vector& x) {
        if (x(0) < 0. || x(0) > 1.) {
            ++rejected;
            return std::numeric_limits<double>::infinity();
        }
        const double d = x(0) - .25;
        return d * d;
    }, Vector::Zero(1), options);
    check_convergence(recovered, options);
    require(rejected > 0 && std::abs(recovered.solution(0) - .25) < 1e-8,
            "A nonfinite reflection does not prevent finite contraction to the optimum");

    const auto invalid_vertex = solve_nelder_mead([](const Vector& x) {
        return x(0) == 0. ? 0. : std::numeric_limits<double>::quiet_NaN();
    }, Vector::Zero(1), options);
    require(invalid_vertex.status == NumericalStatus::numerical_failure &&
                invalid_vertex.evaluations == 3 && invalid_vertex.solution(0) == 0. &&
                std::isinf(invalid_vertex.simplex_diameter) && invalid_vertex.iterations == 0,
            "Neither finite-domain orientation defines a complete simplex");
    const auto no_sample = solve_nelder_mead([](const Vector&) {
        return std::numeric_limits<double>::infinity();
    }, Vector::Zero(1), options);
    require(no_sample.status == NumericalStatus::numerical_failure &&
                no_sample.solution.size() == 0 && no_sample.evaluations == 1,
            "An invalid initial objective returns no fabricated finite sample");

    const auto objective = [](const Vector& x) { return x.squaredNorm(); };
    invalid([&] { solve_nelder_mead({}, Vector::Ones(1)); });
    invalid([&] { solve_nelder_mead(objective, {}); });
    invalid([&] { solve_nelder_mead(objective, Vector::Constant(1, std::nan(""))); });
    invalid([&] { solve_nelder_mead(objective, Vector::Ones(2), options); });
    options.initial_steps(0) = 0.;
    invalid([&] { solve_nelder_mead(objective, Vector::Ones(1), options); });
    options = {};
    options.simplex_tolerance = 0.;
    invalid([&] { solve_nelder_mead(objective, Vector::Ones(1), options); });
    options = {};
    options.objective_tolerance = -1.;
    invalid([&] { solve_nelder_mead(objective, Vector::Ones(1), options); });
    options = {};
    options.maximum_evaluations = 0;
    invalid([&] { solve_nelder_mead(objective, Vector::Ones(1), options); });

    bool propagated = false;
    try {
        solve_nelder_mead([](const Vector&) -> double {
            throw std::runtime_error("Objective exception");
        }, Vector::Zero(1));
    } catch (const std::runtime_error&) {
        propagated = true;
    }
    require(propagated, "Callback exceptions propagate");
}


void opposite_initial_vertex_in_finite_domain() {
    // At x=.99, the default .05 step crosses the upper domain bound.
    // The sign-reflected objective gives a valid independent reference
    // simplex with the same physical orientation, without the failed call.
    for (int mode = 0; mode < 5; ++mode) {
        const Eigen::Index n = mode < 3 ? 1 : 2;
        Vector initial = Vector::Constant(n, 0.99);
        Vector target = Vector::Zero(n);
        Vector sign = Vector::Constant(n, -1.0);
        if (mode == 3) {
            initial(1) = .01;
            target(1) = .4;
            sign(1) = 1.;
        }
        if (mode == 4) target(1) = .1;
        const auto objective = [&](const Vector& x) {
            if (x(0) >= 1. || (mode == 4 && x(1) >= 1.) || (mode == 3 && x(1) <= 0.))
                return std::numeric_limits<double>::quiet_NaN();
            if (mode == 0) {
                const double r = std::log(1. - x(0));
                return r * r;
            }
            if (mode == 1) {
                const double r = std::sqrt(1. - x(0)) - 1.;
                return r * r;
            }
            if (mode == 2) return x(0) * x(0);
            const double a = std::log(1. - x(0));
            const double b = mode == 3 ? std::log(x(1) / .4)
                                       : std::log((1. - x(1)) / .9);
            return a * a + b * b;
        };
        std::vector<Vector> actual_trace, reference_trace;
        const auto actual = solve_nelder_mead([&](const Vector& x) {
            actual_trace.push_back(x);
            return objective(x);
        }, initial);
        const auto reference = solve_nelder_mead([&](const Vector& reflected) {
            const Vector x = sign.cwiseProduct(reflected);
            reference_trace.push_back(x);
            return objective(x);
        }, sign.cwiseProduct(initial));
        const auto additional = mode == 4 ? 2U : 1U;
        require(actual.complete() && reference.complete() &&
                    actual.solution == sign.cwiseProduct(reference.solution) &&
                    (actual.solution - target).lpNorm<Eigen::Infinity>() < 1e-7 &&
                    actual.objective == reference.objective &&
                    actual.simplex_diameter == reference.simplex_diameter &&
                    actual.objective_spread == reference.objective_spread &&
                    actual.iterations == reference.iterations &&
                    actual.evaluations == reference.evaluations + additional &&
                    actual_trace.size() == reference_trace.size() + additional &&
                    actual_trace[1](0) >= 1.,
                "Opposite finite vertex must recover the mirrored simplex without extra solver work");
        actual_trace.erase(actual_trace.begin() + 1);
        if (mode == 4) {
            require(actual_trace[2](1) >= 1., "Second invalid positive orientation must be sampled first");
            actual_trace.erase(actual_trace.begin() + 2);
        }
        for (std::size_t k = 0; k < actual_trace.size(); ++k)
            require(actual_trace[k] == reference_trace[k],
                    "Every subsequent physical callback must match the mirrored reference");

        for (std::size_t budget : {2U, 3U}) {
            NelderMeadOptions options;
            options.maximum_evaluations = budget;
            std::vector<Vector> trace;
            const auto limited = solve_nelder_mead([&](const Vector& x) {
                trace.push_back(x);
                return objective(x);
            }, initial, options);
            require(limited.status == NumericalStatus::max_iterations &&
                        limited.iterations == 0 && limited.evaluations == budget &&
                        trace.size() == budget && trace[1](0) >= 1.,
                    "Invalid initial orientation consumes exactly one budgeted call");
            if (budget == 2) {
                require(limited.solution == initial && std::isinf(limited.simplex_diameter),
                        "Budget exhausted before trying opposite coordinate keeps no fabricated simplex");
            } else {
                require(trace[2](0) < 1. && limited.solution == trace[2] &&
                            (n == 1 ? std::isfinite(limited.simplex_diameter)
                                    : std::isinf(limited.simplex_diameter)),
                        "Budgeted opposite sample is retained; only a complete simplex has a diameter");
            }
        }
    }

    // One ULP inward from -1 is representable, but the same step outward
    // rounds back to the initial point. Do not reevaluate it.
    NelderMeadOptions options;
    options.initial_steps = Vector::Constant(1, 0x1p-53);
    std::vector<double> trace;
    const auto no_opposite = solve_nelder_mead([&](const Vector& x) {
        trace.push_back(x(0));
        return x(0) == -1. ? 0. : std::numeric_limits<double>::quiet_NaN();
    }, Vector::Constant(1, -1.), options);
    require(no_opposite.status == NumericalStatus::numerical_failure &&
                no_opposite.evaluations == 2 && no_opposite.solution(0) == -1. &&
                std::isinf(no_opposite.simplex_diameter) &&
                trace[0] == -1. && trace[1] == std::nextafter(-1., 0.),
            "An unrepresentable opposite orientation cannot become a duplicate callback");
}

// Exact inequalities for represented objective values, independently of
// the solver's rounded diagnostic: with h=t/2, -h and adjacent values
// below/equal/above h give spreads below/equal/above t exactly. The same
// sign reflection and endpoint permutation preserve the absolute spread.
struct SpreadBoundary {
    double a, b, tolerance;
    bool within;
};

bool same_double_bits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

void add_symmetric_boundaries(std::vector<SpreadBoundary>& cases, double tolerance) {
    const double h = .5 * tolerance;
    cases.push_back({-h, std::nextafter(h, 0.), tolerance, true});
    cases.push_back({-h, h, tolerance, true});
    cases.push_back({-h, std::nextafter(h, std::numeric_limits<double>::infinity()),
                     tolerance, false});
}

struct RoundingRestore {
    int mode{std::fegetround()};
    ~RoundingRestore() { std::fesetround(mode); }
};

void check_initial_spread_boundary(const SpreadBoundary& c, int mode, int sign,
                                   bool permuted, bool geometry_ok, std::size_t budget,
                                   double blocked_geometry) {
    const double f0 = sign * (permuted ? c.b : c.a);
    const double f1 = sign * (permuted ? c.a : c.b);
    const bool swapped = f1 < f0;
    const double best = swapped ? f1 : f0;
    const double worst = swapped ? f0 : f1;
    const double best_point = swapped ? 1. : 0.;
    const bool accepted = geometry_ok && c.within;
    NelderMeadOptions options;
    options.initial_steps = Vector::Ones(1);
    options.simplex_tolerance = geometry_ok ? 1. : blocked_geometry;
    options.objective_tolerance = c.tolerance;
    options.maximum_evaluations = budget;
    std::vector<std::pair<double, double>> trace;
    const auto fit = solve_nelder_mead([&](const Vector& x) {
        const double point = x(0);
        const double value = point == 0. ? f0 : point == 1. ? f1 : worst;
        trace.emplace_back(point, value);
        return value;
    }, Vector::Zero(1), options);
    require(std::fegetround() == mode, "Spread comparison preserves ambient rounding mode");
    require(fit.complete() == accepted &&
                fit.status == (accepted ? NumericalStatus::success : NumericalStatus::max_iterations),
            "Exact represented objective-spread boundary with independent geometry and budget");
    const std::size_t expected_calls = accepted ? 2 : budget;
    require(fit.evaluations == expected_calls && trace.size() == expected_calls &&
                fit.iterations == 0 && fit.solution.size() == 1 &&
                fit.solution(0) == best_point && same_double_bits(fit.objective, best) &&
                fit.simplex_diameter == 1.,
            "Initial simplex best sample, unchanged iteration count, and budgeted callback work");
    require(trace[0].first == 0. && same_double_bits(trace[0].second, f0) &&
                trace[1].first == 1. && same_double_bits(trace[1].second, f1),
            "Initial objective callback values retain exact chronological represented endpoints");
    if (expected_calls == 3) {
        require(trace[2].first == (swapped ? 2. : -1.) && same_double_bits(trace[2].second, worst),
                "A failed local predicate permits exactly the next required reflection");
    }
    // Force the displayed diagnostic reference to perform an actual
    // subtraction in the ambient mode, including zeros and overflow.
    volatile double vb = best, vw = worst;
    const double displayed = vw - vb;
    require(same_double_bits(fit.objective_spread, displayed),
            "The objective spread diagnostic stays the rounded physical subtraction");
}

void test_completed_simplex_spread_boundary(const SpreadBoundary& c, int mode,
                                           bool geometry_ok, std::size_t budget) {
    // The complete initial simplex has values 2t and -t/2 at x=0,1.
    // Reflection x=2 and accepted outside contraction x=1.5 both yield
    // c.b; only the completed contraction has physical spread c.b-c.a.
    // The reflected/contracted values are exact represented callback
    // constants, and the normalized geometric coordinates are dyadic.
    NelderMeadOptions options;
    options.initial_steps = Vector::Ones(1);
    options.simplex_tolerance = geometry_ok ? .5 : std::nextafter(.5, 0.);
    options.objective_tolerance = c.tolerance;
    options.maximum_evaluations = budget;
    const bool accepted = geometry_ok && c.within;
    const double initial_high = 2. * c.tolerance;
    std::vector<double> trace;
    const auto fit = solve_nelder_mead([&](const Vector& x) {
        trace.push_back(x(0));
        if (x(0) == 1.) return c.a;
        if (x(0) == 2. || x(0) == 1.5) return c.b;
        return initial_high;
    }, Vector::Zero(1), options);
    const std::size_t expected_calls = accepted ? 4 : budget;
    require(std::fegetround() == mode && fit.complete() == accepted &&
                fit.status == (accepted ? NumericalStatus::success : NumericalStatus::max_iterations),
            "Exact objective-spread boundary is tested again after committing a complete contraction");
    require(fit.evaluations == expected_calls && trace.size() == expected_calls &&
                fit.iterations == 1 && fit.solution.size() == 1 && fit.solution(0) == 1. &&
                same_double_bits(fit.objective, c.a) && fit.simplex_diameter == .5 &&
                trace[0] == 0. && trace[1] == 1. && trace[2] == 2. && trace[3] == 1.5,
            "Outside contraction chronology, committed simplex geometry and retained best sample");
    if (expected_calls == 5) {
        require(trace[4] == .5, "Rejected spread/geometry allows the next reflection after contraction");
    }
    volatile double vb = c.a, vw = c.b;
    const double displayed = vw - vb;
    require(same_double_bits(fit.objective_spread, displayed),
            "Completed contraction retains its rounded objective-spread diagnostic");
}

void test_two_dimensional_spread_boundary(const SpreadBoundary& c, int mode,
                                         bool geometry_ok, std::size_t budget) {
    // Initial vertices (0,0),(1,0),(0,1) have ordered values a,0,b.
    // A nonaccepted initial stopping predicate reflects the worst to
    // (1,-1), with larger finite objective, consuming one more call.
    NelderMeadOptions options;
    options.initial_steps = Vector::Ones(2);
    options.simplex_tolerance = geometry_ok ? 1. : std::nextafter(1., 0.);
    options.objective_tolerance = c.tolerance;
    options.maximum_evaluations = budget;
    const bool accepted = geometry_ok && c.within;
    const double high = 2. * c.tolerance;
    std::vector<Vector> trace;
    const auto fit = solve_nelder_mead([&](const Vector& x) {
        trace.push_back(x);
        if (x(0) == 0. && x(1) == 0.) return c.a;
        if (x(0) == 1. && x(1) == 0.) return 0.;
        if (x(0) == 0. && x(1) == 1.) return c.b;
        return high;
    }, Vector::Zero(2), options);
    const std::size_t expected_calls = accepted ? 3 : budget;
    require(std::fegetround() == mode && fit.complete() == accepted &&
                fit.status == (accepted ? NumericalStatus::success : NumericalStatus::max_iterations),
            "Exact local spread/geometry test is independent of simplex dimension");
    require(fit.evaluations == expected_calls && trace.size() == expected_calls &&
                fit.iterations == 0 && fit.solution.size() == 2 && fit.solution.isZero(0.) &&
                same_double_bits(fit.objective, c.a) && fit.simplex_diameter == 1. &&
                trace[0](0) == 0. && trace[0](1) == 0. &&
                trace[1](0) == 1. && trace[1](1) == 0. &&
                trace[2](0) == 0. && trace[2](1) == 1.,
            "Two-dimensional initial simplex callback order and last complete simplex diagnostics");
    if (expected_calls == 4) {
        require(trace[3](0) == 1. && trace[3](1) == -1.,
                "The budget permits precisely the next two-dimensional reflection");
    }
    volatile double vb = c.a, vw = c.b;
    const double displayed = vw - vb;
    require(same_double_bits(fit.objective_spread, displayed),
            "Two-dimensional displayed objective spread is still rounded in the ambient mode");
}

void exact_objective_spread_boundaries() {
    RoundingRestore restore;
    require(std::fesetround(FE_TONEAREST) == 0, "Nearest mode for represented fixture construction");
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double huge = std::numeric_limits<double>::max();
    const double blocked_geometry = std::nextafter(1., 0.);
    std::vector<SpreadBoundary> initial, contracted;
    for (int exponent : {-900, -100, 0, 80, 900}) {
        add_symmetric_boundaries(initial, std::scalbn(1., exponent));
    }
    // These are exact subnormal multiples; no tolerance rounding oracle.
    initial.push_back({-tiny, 0., 2. * tiny, true});
    initial.push_back({-tiny, tiny, 2. * tiny, true});
    initial.push_back({-tiny, 2. * tiny, 2. * tiny, false});
    add_symmetric_boundaries(initial, huge);
    initial.push_back({-huge, tiny, huge, false});  // exact DBL_MAX + tiny
    initial.push_back({-huge, huge, huge, false});  // exact 2*DBL_MAX
    add_symmetric_boundaries(initial, 1e-10);
    // 1-2^-54 > represented predecessor of 1, which equals 1-2^-53.
    initial.push_back({0x1p-54, 1., std::nextafter(1., 0.), false});
    initial.push_back({-0., 0., 0., true});
    for (int exponent : {-500, 0, 500}) {
        add_symmetric_boundaries(contracted, std::scalbn(1., exponent));
    }
    require(initial.size() == 28 && contracted.size() == 9, "Frozen exact boundary fixture inventory");
    std::size_t cases = 0, modes = 0;
    for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        // Platforms may not provide every directed mode. Check every one
        // that is actually available and report the exercised count.
        if (std::fesetround(mode) != 0) continue;
        ++modes;
        for (const auto& c : initial) {
            for (int sign : {-1, 1}) {
                for (bool permuted : {false, true}) {
                    for (bool geometry_ok : {false, true}) {
                        for (std::size_t budget : {2U, 3U}) {
                            check_initial_spread_boundary(c, mode, sign, permuted,
                                                          geometry_ok, budget, blocked_geometry);
                            ++cases;
                        }
                    }
                }
            }
        }
        for (const auto& c : contracted) {
            for (bool geometry_ok : {false, true}) {
                for (std::size_t budget : {4U, 5U}) {
                    test_completed_simplex_spread_boundary(c, mode, geometry_ok, budget);
                    ++cases;
                }
                for (std::size_t budget : {3U, 4U}) {
                    test_two_dimensional_spread_boundary(c, mode, geometry_ok, budget);
                    ++cases;
                }
            }
        }
    }
    require(modes > 0 && cases == modes * (28U * 16U + 9U * 8U),
            "Every supported rounding mode exercises every exact boundary fixture");
    std::cout << "Represented objective-spread regression cases=" << cases
              << " modes=" << modes << '\n';
}

// Public represented-coordinate stopping fixtures. The finite objective table
// is deterministic as a function of its point; callback trace is separate.
struct GeometryPoint {
    double x[3];
    double f;
};

bool geometry_point_equal(const Vector& x, const GeometryPoint& p) {
    return x.size() == 3 && same_double_bits(x(0), p.x[0]) &&
        same_double_bits(x(1), p.x[1]) && same_double_bits(x(2), p.x[2]);
}

void check_geometry_alias_table(const GeometryPoint* points, std::size_t count,
                                double displayed_radius, double spread) {
    // Each fixture's independently established exact radius lies strictly
    // between displayed_radius and its next representable number. All
    // earlier objective spreads exceed even the adjacent upper threshold.
    for (const double geometry_limit : {std::nextafter(displayed_radius, 0.),
                                         displayed_radius,
                                         std::nextafter(displayed_radius, std::numeric_limits<double>::infinity())}) {
        for (const double objective_limit : {std::nextafter(spread, 0.), spread,
                                              std::nextafter(spread, std::numeric_limits<double>::infinity())}) {
            NelderMeadOptions options;
            options.initial_steps = Vector::Ones(3);
            options.simplex_tolerance = geometry_limit;
            options.objective_tolerance = objective_limit;
            options.maximum_evaluations = count;
            std::vector<std::size_t> trace;
            const auto result = solve_nelder_mead([&](const Vector& x) {
                for (std::size_t i = 0; i < count; ++i) {
                    if (geometry_point_equal(x, points[i])) {
                        trace.push_back(i);
                        return points[i].f;
                    }
                }
                trace.push_back(count);
                return 9999.; // deterministic and finite off-table objective
            }, Vector::Zero(3), options);

            require(trace.size() == count, "Exact geometry fixture callback count");
            for (std::size_t i = 0; i < count; ++i)
                require(trace[i] == i, "Exact represented geometry fixture chronology");
            require(result.evaluations == count && result.iterations == 2 &&
                    geometry_point_equal(result.solution, points[count - 1]) &&
                    result.objective == points[count - 1].f &&
                    same_double_bits(result.simplex_diameter, displayed_radius) &&
                    same_double_bits(result.objective_spread, spread) &&
                    std::fegetround() == FE_TONEAREST,
                    "Retain rounded geometry, objective and best sample diagnostics");
            const bool met = geometry_limit > displayed_radius && objective_limit >= spread;
            require(result.complete() == met &&
                    result.status == (met ? NumericalStatus::success : NumericalStatus::max_iterations),
                    "Exact represented simplex radius, not rounded alias, determines success");
        }
    }
}

void exact_simplex_geometry_boundaries() {
    RoundingRestore restore;
    require(std::fesetround(FE_TONEAREST) == 0,
            "Nearest mode for the exact represented three-dimensional geometry fixtures");

    // Final exact distance from best z=-0x1.5555555555556p+0 to
    // previous reflection z=0x1.5555555555555p-1 is 2+2^-53, not 2.
    // The objective-worst vertex has smaller geometric distance.
    constexpr GeometryPoint reflection_expansion[] = {
        {{0., 0., 0.}, 348.},
        {{1., 0., 0.}, 139.},
        {{0., 1., 0.}, 462.},
        {{0., 0., 1.}, 453.},
        {{0x1.5555555555555p-1, -1., 0x1.5555555555555p-1}, 280.},
        {{0x1.1c71c71c71c72p+0, -0x1.5555555555555p-1, -0x1.1c71c71c71c72p-1}, 103.},
        {{0x1.aaaaaaaaaaaabp+0, -1., -0x1.5555555555556p+0}, 42.}
    };
    check_geometry_alias_table(reflection_expansion, 7, 2., 306.);

    // In sorted final simplex [25,70,199,301], the first tied displayed
    // maximum is exact (e2 z=0). The next vertex x coordinate exceeds the
    // same represented radius by 2^-55; the third tie is also exact.
    // Checking only the first rounded argmax would still falsely succeed.
    constexpr GeometryPoint tied_contractions[] = {
        {{0., 0., 0.}, 748.},
        {{1., 0., 0.}, 499.},
        {{0., 1., 0.}, 70.},
        {{0., 0., 1.}, 301.},
        {{0x1.5555555555555p-1, 0x1.5555555555555p-1, 0x1.5555555555555p-1}, 976.},
        {{0x1.5555555555555p-3, 0x1.5555555555555p-3, 0x1.5555555555555p-3}, 199.},
        {{-0x1.c71c71c71c71cp-1, 0x1.8e38e38e38e38p-1, 0x1.8e38e38e38e38p-1}, 370.},
        {{-0x1.aaaaaaaaaaaaap-2, 0x1.2aaaaaaaaaaaap-1, 0x1.2aaaaaaaaaaaap-1}, 25.}
    };
    check_geometry_alias_table(tied_contractions, 8, 0x1.2aaaaaaaaaaaap-1, 276.);

    // Inclusive true equality and its adjacent tolerances after a completed
    // one-dimensional outside contraction. Both nonzero scaled coordinates
    // have exact difference .5. Mirror the simplex via the existing failed
    // positive initial orientation, and exercise every supported FE mode.
    std::size_t supported = 0, contractions = 0;
    for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode) != 0) continue;
        ++supported;
        for (const double sign : {-1., 1.}) {
            for (const double tolerance : {std::nextafter(.5, 0.), .5,
                                            std::nextafter(.5, 1.)}) {
                NelderMeadOptions options;
                options.initial_steps = Vector::Ones(1);
                options.simplex_tolerance = tolerance;
                options.objective_tolerance = 4.;
                options.maximum_evaluations = sign > 0. ? 4 : 5;
                std::vector<double> trace;
                const auto result = solve_nelder_mead([&](const Vector& x) {
                    const double v = x(0);
                    trace.push_back(v);
                    if (v == 0.) return 10.;
                    if (sign < 0. && v == 1.) return std::numeric_limits<double>::quiet_NaN();
                    if (v == sign) return 0.;
                    if (v == 2. * sign) return 5.;
                    if (v == 1.5 * sign) return 4.;
                    return 9999.;
                }, Vector::Zero(1), options);
                const std::vector<double> expected = sign > 0.
                    ? std::vector<double>{0., 1., 2., 1.5}
                    : std::vector<double>{0., 1., -1., -2., -1.5};
                const bool met = tolerance >= .5;
                require(trace == expected && result.evaluations == expected.size() &&
                        result.iterations == 1 && result.solution(0) == sign &&
                        result.objective == 0. && result.simplex_diameter == .5 &&
                        result.objective_spread == 4. && std::fegetround() == mode,
                        "Exact equality contraction preserves chronology and diagnostics");
                require(result.complete() == met &&
                        result.status == (met ? NumericalStatus::success : NumericalStatus::max_iterations),
                        "Inclusive exact radius and adjacent tolerances under supported rounding modes");
                ++contractions;
            }
        }
    }
    require(supported > 0 && contractions == supported * 6,
            "Every supported FE mode exercises all exact radius equality controls");
    std::cout << "Represented simplex geometry boundary regression cases="
              << 18 + contractions << " modes=" << supported << '\n';
}


} // namespace

int main() {
    smooth_and_nonsmooth();
    normalization_and_representability();
    scaled_quadratic_family();
    flat_and_budgets();
    opposite_initial_vertex_in_finite_domain();
    invalid_trials_and_geometry();
    exact_objective_spread_boundaries();
    exact_simplex_geometry_boundaries();
}

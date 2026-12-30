#include <control_library/trust_region.hpp>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cfenv>
#include <iostream>
#include <cmath>
#include <limits>
#include <stdexcept>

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
    throw std::runtime_error("Invalid trust-region problem accepted");
}

void verify(const TrustRegionResult& fit, const Matrix& H, const Vector& g, double r,
            double tolerance = 2e-9) {
    require(fit.complete() && fit.step.allFinite() && fit.step.size() == g.size() &&
                std::isfinite(fit.multiplier) && fit.multiplier >= 0. &&
                fit.relative_stationarity <= 1e-10 && fit.relative_psd_violation <= 1e-10 &&
                fit.relative_complementarity <= 1e-10,
            "Result reports a feasible KKT certificate");
    // Independent ordinary-scale physical KKT oracle.
    const Matrix shifted = H + fit.multiplier * Matrix::Identity(H.rows(), H.cols());
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(shifted, Eigen::EigenvaluesOnly);
    require(eigen.info() == Eigen::Success &&
                eigen.eigenvalues().minCoeff() >= -tolerance * std::max(1., H.norm()) &&
                (shifted * fit.step + g).norm() <= tolerance * std::max(1., g.norm()) &&
                std::abs(fit.multiplier * (r - fit.step.norm())) <=
                    tolerance * std::max(1., fit.multiplier * r),
            "Independent physical KKT stationarity, PSD and complementarity");
    long double norm_squared = 0.;
    for (Eigen::Index i = 0; i < fit.step.size(); ++i) {
        const long double coordinate = fit.step(i);
        norm_squared += coordinate * coordinate;
    }
    const long double rr = r;
    require(norm_squared <= rr * rr + 2. * std::numeric_limits<long double>::epsilon() * rr * rr,
            "Represented physical step is feasible without relaxing the radius");
}

void convex_and_linear() {
    Matrix H = Matrix::Zero(2, 2); H.diagonal() << 2., 4.;
    Vector g(2); g << -1., 2.;
    const auto interior = solve_trust_region_quadratic(H, g, 2.);
    verify(interior, H, g, 2.);
    Vector expected(2); expected << .5, -.5;
    require((interior.step - expected).norm() < 1e-13 && interior.multiplier == 0. &&
                interior.iterations == 0,
            "Unconstrained positive-definite minimizer inside sphere");

    H.diagonal() << 1e20, 1.; g << -1e20, -1.;
    const auto weak_axis = solve_trust_region_quadratic(H, g, 2.);
    require(weak_axis.complete() && (weak_axis.step - Vector::Ones(2)).norm() < 1e-12 &&
                weak_axis.multiplier == 0.,
            "Diagonal eigensystem preserves the weak but identifiable direction");

    H = 2. * Matrix::Identity(2, 2);
    g << -6., 8.;
    const auto boundary = solve_trust_region_quadratic(H, g, 2.);
    verify(boundary, H, g, 2.);
    expected << 1.2, -1.6;
    require((boundary.step - expected).norm() < 1e-10 && std::abs(boundary.multiplier - 3.) < 1e-10,
            "Convex quadratic boundary solution and analytical multiplier");

    H.setZero(); g << 3., 4.;
    const auto linear = solve_trust_region_quadratic(H, g, 2.);
    verify(linear, H, g, 2.);
    require((linear.step + 2. * g / 5.).norm() < 1e-12 && std::abs(linear.multiplier - 2.5) < 1e-12,
            "Linear objective minimizes in direction opposite gradient");
    g.setZero();
    const auto flat = solve_trust_region_quadratic(H, g, 2.);
    verify(flat, H, g, 2.);
    require(flat.step.isZero(0.) && flat.multiplier == 0. && flat.iterations == 0,
            "Zero quadratic returns minimum-norm optimum");
}

void singular_and_indefinite() {
    Matrix H = Matrix::Zero(2, 2);
    H.diagonal() << 0., 2.;
    Vector g(2); g << 0., -1.;
    auto fit = solve_trust_region_quadratic(H, g, 1.);
    verify(fit, H, g, 1.);
    require(fit.step(0) == 0. && std::abs(fit.step(1) - .5) < 1e-13 && fit.multiplier == 0.,
            "PSD singular quadratic without nullspace gradient has an interior optimum");

    // A weak but nonzero linear term in the nullspace must not be discarded
    // based on the much stronger Hessian direction or on a small residual.
    H.diagonal() << 1e20, 0.; g << 0., -1.;
    fit = solve_trust_region_quadratic(H, g, 1.);
    verify(fit, H, g, 1.);
    require(fit.step(0) == 0. && fit.step(1) > 1. - 1e-12 &&
                std::abs(fit.multiplier - 1.) < 1e-12,
            "Weak nullspace gradient gives an active boundary, not a false interior success");

    H.diagonal() << -2., 3.; g << 0., -1.;
    fit = solve_trust_region_quadratic(H, g, 1.);
    verify(fit, H, g, 1.);
    require(fit.hard_case && std::abs(fit.multiplier - 2.) < 1e-13 &&
                std::abs(fit.step(1) - .2) < 1e-13 &&
                std::abs(std::abs(fit.step(0)) - std::sqrt(.96)) < 1e-12 && fit.iterations == 0,
            "Indefinite hard case completes sphere in minimum eigenspace");
    const double optimum = -1.1;
    require(std::abs(.5 * fit.step.dot(H * fit.step) + g.dot(fit.step) - optimum) < 1e-12,
            "Hard-case closed-form optimal objective");

    // With a nonzero component of gradient in the minimum eigenspace, the
    // secular increment may be hundreds of orders smaller than the floor.
    g(0) = 1e-250;
    fit = solve_trust_region_quadratic(H, g, 1.);
    verify(fit, H, g, 1.);
    require(!fit.hard_case && fit.step(0) < -.97 &&
                std::abs(fit.step(1) - .2) < 1e-11 &&
                std::abs(fit.multiplier - 2.) < 1e-12,
            "Tiny regular increment retained without rounding into a singular hard case");

    H << 0., -2., -2., 0.; g.setZero();
    fit = solve_trust_region_quadratic(H, g, 3.);
    verify(fit, H, g, 3.);
    require(fit.hard_case && std::abs(fit.step(0) - fit.step(1)) < 1e-12 &&
                std::abs(fit.multiplier - 2.) < 1e-12 &&
                std::abs(fit.step.norm() - 3.) < 1e-12,
            "Dense rotated indefinite pure quadratic uses true minimum eigendirection");

    Matrix repeated = Matrix::Zero(3, 3);
    repeated.diagonal() << -2., -2., 3.;
    Vector linear(3); linear << 0., 0., -1.;
    fit = solve_trust_region_quadratic(repeated, linear, 2.);
    verify(fit, repeated, linear, 2.);
    require(fit.hard_case && std::abs(fit.step(2) - .2) < 1e-12 &&
                std::abs(fit.step.head(2).norm() - std::sqrt(3.96)) < 1e-12,
            "Repeated minimum eigenvalues admit an optimal sphere component");
}

void extreme_units_and_failures() {
    Matrix H(1, 1); H(0,0) = 1e200;
    Vector g(1); g(0) = 1e300;
    auto fit = solve_trust_region_quadratic(H, g, 1e150);
    require(fit.complete() && fit.multiplier == 0. &&
                std::abs(fit.step(0) / -1e100 - 1.) < 1e-12,
            "Radius times Hessian can overflow physically without losing scaled interior solution");
    H(0,0) = -1e-200; g(0) = 0.;
    fit = solve_trust_region_quadratic(H, g, 1e-150);
    require(fit.complete() && fit.hard_case && std::abs(fit.step(0) / 1e-150 - 1.) < 1e-13 &&
                std::abs(fit.multiplier / 1e-200 - 1.) < 1e-13,
            "Physical quadratic product underflows but scaled boundary and multiplier are correct");

    H(0,0) = 0.; g(0) = std::numeric_limits<double>::max();
    fit = solve_trust_region_quadratic(H, g, .5);
    require(!fit.complete() && fit.status == NumericalStatus::numerical_failure &&
                fit.step.allFinite() && std::abs(fit.step(0)) <= .5,
            "Unrepresentable physical multiplier is not certified as successful");
    const double tiny = std::numeric_limits<double>::denorm_min();
    Matrix H2 = Matrix::Zero(2, 2); Vector g2 = -Vector::Ones(2);
    fit = solve_trust_region_quadratic(H2, g2, tiny);
    require(!fit.complete() && fit.step.allFinite() &&
                ((fit.step(0) == 0. && std::abs(fit.step(1)) <= tiny) ||
                 (fit.step(1) == 0. && std::abs(fit.step(0)) <= tiny)),
            "Subnormal physical radius never exposes an infeasible represented step");
    H2.diagonal() << 1e300, 1e-300; g2 << 0., -1e-300;
    fit = solve_trust_region_quadratic(H2, g2, 1.);
    require(fit.status == NumericalStatus::numerical_failure && !fit.complete(),
            "Lost nonzero normalized coefficients cannot silently yield false success");

    H2.diagonal() << 2., 6.; g2 << -4., -8.;
    TrustRegionOptions limited;
    limited.maximum_iterations = 1;
    fit = solve_trust_region_quadratic(H2, g2, .5, limited);
    require(fit.status == NumericalStatus::max_iterations && fit.iterations == 1 &&
                fit.step.norm() <= .5,
            "Secular trial budget returns feasible but uncertified approximation");
    invalid([&] { solve_trust_region_quadratic(H2, g2, 0.); });
    invalid([&] { solve_trust_region_quadratic(H2, g2, std::numeric_limits<double>::infinity()); });
    invalid([&] { solve_trust_region_quadratic(H, g2, .5); });
    H2(0,1) = .1;
    invalid([&] { solve_trust_region_quadratic(H2, g2, .5); });
    H2(0,1) = 0.; limited.maximum_iterations = 0;
    invalid([&] { solve_trust_region_quadratic(H2, g2, .5, limited); });
    limited.maximum_iterations = 10; limited.relative_boundary_tolerance = -1.;
    invalid([&] { solve_trust_region_quadratic(H2, g2, .5, limited); });
}

void seeded_analytic_kkt_family() {
    // Construct unique known global optima by choosing a strictly positive
    // shifted Hessian, an active sphere step, and g=-(H+lambda I)*p.
    // Includes dense rotations, indefinite H, and anisotropic diagonal axes.
    std::size_t trials = 0;
    for (int i = 0; i < 192; ++i) {
        const double angle = .015 * (i + 1);
        Matrix rotation(2,2);
        rotation << std::cos(angle), -std::sin(angle), std::sin(angle), std::cos(angle);
        Vector d(2); d << (i % 3 == 0 ? -1.5 : .25) - .01 * (i % 5), 2. + .1 * (i % 9);
        Matrix H = rotation * d.asDiagonal() * rotation.transpose();
        H = .5 * (H + H.transpose()).eval();
        const double radius = .25 + .125 * (i % 11);
        const double lambda = std::max(0., -d.minCoeff()) + .3 + .08 * (i % 7);
        Vector p(2); p << std::cos(angle * 2.7), std::sin(angle * 2.7);
        p *= radius;
        const Vector g = -(H + lambda * Matrix::Identity(2, 2)) * p;
        const auto fit = solve_trust_region_quadratic(H, g, radius);
        verify(fit, H, g, radius);
        trials += fit.iterations;
        require((fit.step - p).norm() < 2e-9 * radius &&
                    std::abs(fit.multiplier - lambda) < 2e-9,
                "Dense unique analytical KKT family agrees with known step and multiplier");
    }
    require(trials < 20 * 192, "Safeguarded Newton substantially accelerates the secular family");
}


void exact_represented_symmetry_boundary() {
    struct Restore { int mode{std::fegetround()}; ~Restore(){std::fesetround(mode);} } restore;
    struct Case { double h,a,b,tolerance; bool invalid; };
    // Independent exact dyadic-rational comparison of |a-b| and tolerance*h,
    // including the default tolerance, zero, true equality and adjacent ties.
    const Case cases[] = {
        // default-fa
        {0x1.028f5c28f5c29p+0, 0x1.0000000000000p-10, 0x1.000000047128bp-10, 0x1.19799812dea11p-40, true},
        {0x1.028f5c28f5c29p+0, 0x1.0000000000000p-10, 0x1.000000047128bp-10, 0x1.1979988df0cacp-40, true},
        {0x1.028f5c28f5c29p+0, 0x1.0000000000000p-10, 0x1.000000047128bp-10, 0x1.1979988df0cabp-40, true},
        {0x1.028f5c28f5c29p+0, 0x1.0000000000000p-10, 0x1.000000047128bp-10, 0x1.1979988df0cadp-40, false},
        {0x1.028f5c28f5c29p+0, 0x1.0000000000000p-10, 0x1.000000047128bp-10, 0x1.19799812dea10p-40, true},
        {0x1.028f5c28f5c29p+0, 0x1.0000000000000p-10, 0x1.000000047128bp-10, 0x1.19799812dea12p-40, true},
        // default-fr
        {0x1.028f5c28f5c29p+0, 0x1.0400000000000p-4, 0x1.0400000011c4ap-4, 0x1.19799812dea11p-40, false},
        {0x1.028f5c28f5c29p+0, 0x1.0400000000000p-4, 0x1.0400000011c4ap-4, 0x1.19796cfd7720fp-40, true},
        {0x1.028f5c28f5c29p+0, 0x1.0400000000000p-4, 0x1.0400000011c4ap-4, 0x1.19796cfd7720ep-40, true},
        {0x1.028f5c28f5c29p+0, 0x1.0400000000000p-4, 0x1.0400000011c4ap-4, 0x1.19796cfd77210p-40, false},
        {0x1.028f5c28f5c29p+0, 0x1.0400000000000p-4, 0x1.0400000011c4ap-4, 0x1.19799812dea10p-40, false},
        {0x1.028f5c28f5c29p+0, 0x1.0400000000000p-4, 0x1.0400000011c4ap-4, 0x1.19799812dea12p-40, false},
        // zero
        {0x1.8000000000000p+0, 0x1.c000000000000p-8, 0x1.c000000000001p-8, 0x0.0p+0, true},
        {0x1.8000000000000p+0, 0x1.c000000000000p-8, 0x1.c000000000001p-8, 0x1.5555555555555p-61, true},
        {0x1.8000000000000p+0, 0x1.c000000000000p-8, 0x1.c000000000001p-8, 0x1.5555555555554p-61, true},
        {0x1.8000000000000p+0, 0x1.c000000000000p-8, 0x1.c000000000001p-8, 0x1.5555555555556p-61, false},
        // true-tie-fr
        {0x1.199999999999ap+0, 0x1.1a00000000000p-3, 0x1.19ccccccccccdp-2, 0x1.0000000000000p-3, false},
        {0x1.199999999999ap+0, 0x1.1a00000000000p-3, 0x1.19ccccccccccdp-2, 0x1.fffffffffffffp-4, true},
        {0x1.199999999999ap+0, 0x1.1a00000000000p-3, 0x1.19ccccccccccdp-2, 0x1.0000000000001p-3, false},
        // opposite-sign-tie
        {0x1.8000000000000p+0, -0x1.0000000000000p-4, 0x1.0000000000000p-3, 0x1.0000000000000p-3, false},
        {0x1.8000000000000p+0, -0x1.0000000000000p-4, 0x1.0000000000000p-3, 0x1.fffffffffffffp-4, true},
        {0x1.8000000000000p+0, -0x1.0000000000000p-4, 0x1.0000000000000p-3, 0x1.0000000000001p-3, false},
    };
    // Exact dyadic-product refinement boundary controls. Expected values
    // are independently precomputed integer/dyadic comparisons; includes
    // both power-factor choices, opposite signs, carry, and range fallback.
    const Case dyadic_cases[] = {
        // n32 dyadic equal cutoff
        {0x1.0000000000000p+1, 0x1.0000000000000p-10, 0x1.003ffffffffffp-10, 0x1.0000000000000p-21, false},
        {0x1.0000000000000p+1, 0x1.0000000000000p-10, 0x1.0040000000000p-10, 0x1.0000000000000p-21, false},
        {0x1.0000000000000p+1, 0x1.0000000000000p-10, 0x1.0040000000001p-10, 0x1.0000000000000p-21, true},
        // opposite signs exact normal sum
        {0x1.8000000000000p+0, -0x1.0000000000000p-4, 0x1.fffffffffffffp-4, 0x1.0000000000000p-3, false},
        {0x1.8000000000000p+0, -0x1.0000000000000p-4, 0x1.0000000000000p-3, 0x1.0000000000000p-3, false},
        {0x1.8000000000000p+0, -0x1.0000000000000p-4, 0x1.0000000000001p-3, 0x1.0000000000000p-3, true},
        // same signs exact physical difference
        {0x1.8000000000000p+0, 0x1.0000000000000p-2, 0x1.bffffffffffffp-2, 0x1.0000000000000p-3, false},
        {0x1.8000000000000p+0, 0x1.0000000000000p-2, 0x1.c000000000000p-2, 0x1.0000000000000p-3, false},
        {0x1.8000000000000p+0, 0x1.0000000000000p-2, 0x1.c000000000001p-2, 0x1.0000000000000p-3, true},
        // minimum admitted normal product
        {0x1.0000000000000p+0, 0x0.0p+0, 0x1.fffffffffffffp-1022, 0x1.0000000000000p-1021, false},
        {0x1.0000000000000p+0, 0x0.0p+0, 0x1.0000000000000p-1021, 0x1.0000000000000p-1021, false},
        {0x1.0000000000000p+0, 0x0.0p+0, 0x1.0000000000001p-1021, 0x1.0000000000000p-1021, true},
        // below admitted product uses original Sum
        {0x1.0000000000000p+0, 0x0.0p+0, 0x0.fffffffffffffp-1022, 0x1.0000000000000p-1022, false},
        {0x1.0000000000000p+0, 0x0.0p+0, 0x1.0000000000000p-1022, 0x1.0000000000000p-1022, false},
        {0x1.0000000000000p+0, 0x0.0p+0, 0x1.0000000000001p-1022, 0x1.0000000000000p-1022, true},
        // subnormal product uses original Sum
        {0x1.0000000000000p+0, 0x0.0p+0, 0x0.0p+0, 0x0.0000000000001p-1022, false},
        {0x1.0000000000000p+0, 0x0.0p+0, 0x0.0000000000001p-1022, 0x0.0000000000001p-1022, false},
        {0x1.0000000000000p+0, 0x0.0p+0, 0x0.0000000000002p-1022, 0x0.0000000000001p-1022, true},
        // two subnormal-scale terms
        {0x1.0000000000000p-1021, 0x0.0p+0, 0x0.fffffffffffffp-1022, 0x1.0000000000000p-1, false},
        {0x1.0000000000000p-1021, 0x0.0p+0, 0x1.0000000000000p-1022, 0x1.0000000000000p-1, false},
        {0x1.0000000000000p-1021, 0x0.0p+0, 0x1.0000000000001p-1022, 0x1.0000000000000p-1, true},
        // max finite opposite sum
        {0x1.fffffffffffffp+1023, -0x1.fffffffffffffp+1021, 0x1.ffffffffffffep+1021, 0x1.0000000000000p-1, false},
        {0x1.fffffffffffffp+1023, -0x1.fffffffffffffp+1021, 0x1.fffffffffffffp+1021, 0x1.0000000000000p-1, false},
        {0x1.fffffffffffffp+1023, -0x1.fffffffffffffp+1021, 0x1.0000000000000p+1022, 0x1.0000000000000p-1, true},
        // max finite same-sign difference
        {0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1023, 0x1.ffffffffffffep+1022, 0x1.0000000000000p-1, true},
        {0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1022, 0x1.0000000000000p-1, false},
        {0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1023, 0x1.0000000000000p+1023, 0x1.0000000000000p-1, false},
        // power-of-two scale with nonpower tolerance
        {0x1.0000000000000p+1023, 0x0.0p+0, 0x1.ffffffffffffep+1022, 0x1.fffffffffffffp-1, false},
        {0x1.0000000000000p+1023, 0x0.0p+0, 0x1.fffffffffffffp+1022, 0x1.fffffffffffffp-1, false},
        {0x1.0000000000000p+1023, 0x0.0p+0, 0x1.0000000000000p+1023, 0x1.fffffffffffffp-1, true},
        // large scale times tiny normal tolerance
        {0x1.fffffffffffffp+1023, 0x0.0p+0, 0x1.ffffffffffffep+1, 0x1.0000000000000p-1022, false},
        {0x1.fffffffffffffp+1023, 0x0.0p+0, 0x1.fffffffffffffp+1, 0x1.0000000000000p-1022, false},
        {0x1.fffffffffffffp+1023, 0x0.0p+0, 0x1.0000000000000p+2, 0x1.0000000000000p-1022, true},
        // normal carry in same-sign gap
        {0x1.0000000000000p+0, 0x1.0000000000000p-1, 0x1.ffffffffffffep-2, 0x1.0000000000000p-54, true},
        {0x1.0000000000000p+0, 0x1.0000000000000p-1, 0x1.fffffffffffffp-2, 0x1.0000000000000p-54, false},
        {0x1.0000000000000p+0, 0x1.0000000000000p-1, 0x1.0000000000000p-1, 0x1.0000000000000p-54, false},
    };
    const double infinity=std::numeric_limits<double>::infinity();
    const double tiny=std::numeric_limits<double>::denorm_min(), huge=std::numeric_limits<double>::max();
    std::size_t count=0;
    const auto run=[&](double h,double a,double b,double tolerance,bool reject,bool permute,bool pd,bool moving){
        Matrix H(2,2);H<<h,a,b,.5*h;Vector g=Vector::Zero(2);
        if(moving)g<<-.125*h,.0625*h;
        if(permute){H.reverseInPlace();g.reverseInPlace();}
        TrustRegionOptions o;o.symmetry_tolerance=tolerance;
        TrustRegionResult fit;bool caught=false;
        const int mode=std::fegetround();
        try{fit=solve_trust_region_quadratic(H,g,1.,o);}catch(const std::invalid_argument&){caught=true;}
        require(std::fegetround()==mode,"Symmetry validation must not change rounding mode");
        require(caught==reject,"Exact represented Hessian symmetry tolerance (inclusive tie)");
        if(!reject&&pd){
            require(fit.complete()&&fit.iterations==0&&fit.multiplier==0.&&fit.step.size()==2&&fit.step.allFinite(),
                    "Accepted PD symmetry cases retain their ordinary interior solver");
            if(!moving)require(fit.step.isZero(0.)&&fit.relative_stationarity==0.&&fit.relative_psd_violation==0.&&
                fit.relative_complementarity==0.,"Zero-gradient PD solution and diagnostics unchanged");
            else {
                // Independent direct 2x2 inverse of the symmetric part, on
                // these ordinary, well-conditioned moving fixtures only.
                const long double aa=H(0,0),bb=H(1,1),c=(static_cast<long double>(H(0,1))+H(1,0))/2;
                const long double det=aa*bb-c*c;
                const long double x=(-bb*g(0)+c*g(1))/det,y=(c*g(0)-aa*g(1))/det;
                require(std::abs(fit.step(0)-x)<1e-10&&std::abs(fit.step(1)-y)<1e-10&&fit.relative_radius<1.,
                    "Accepted approximately symmetric moving case matches independent solution");
            }
        }
        ++count;
    };
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
        if(std::fesetround(mode)!=0)continue;
        for(const auto& f:cases)for(int e:{-900,0,900})for(int sign:{-1,1})for(bool permute:{false,true})
            run(std::scalbn(f.h,e),sign*std::scalbn(f.a,e),sign*std::scalbn(f.b,e),f.tolerance,f.invalid,permute,true,false);
        for(const auto& f:dyadic_cases)for(int sign:{-1,1})for(bool permute:{false,true})
            run(f.h,sign*f.a,sign*f.b,f.tolerance,f.invalid,permute,false,false);
        for(bool permute:{false,true})for(int sign:{-1,1}){
            run(1.5,sign*.125,sign*.125,0.,false,permute,true,false);
            run(1.5,sign*0.,-sign*0.,0.,false,permute,true,false);
            run(1.5,sign*.125,sign*.125,1e-12,false,permute,true,true);
            run(1.5,sign*.125,sign*.1875,.125,false,permute,true,true);
            run(huge,sign*tiny,0.,0.,true,permute,false,false);
            run(huge,sign*tiny,0.,tiny,false,permute,false,false);
            run(4*tiny,sign*tiny,sign*2*tiny,std::nextafter(.25,0.),true,permute,true,false);
            run(4*tiny,sign*tiny,sign*2*tiny,.25,false,permute,true,false);
            run(4*tiny,sign*tiny,sign*2*tiny,std::nextafter(.25,infinity),false,permute,true,false);
            run(huge,sign*huge,-sign*huge,.5,true,permute,false,false);
        }
    }
    std::cout<<"Exact represented Hessian symmetry cases="<<count<<'\n';
}

} // namespace

int main() {
    convex_and_linear();
    singular_and_indefinite();
    extreme_units_and_failures();
    seeded_analytic_kkt_family();
    exact_represented_symmetry_boundary();
}

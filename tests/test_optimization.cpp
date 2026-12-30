#include <control_library/mpc.hpp>
#include <control_library/optimization.hpp>
#include <control_library/differentiation.hpp>
#include <control_library/simulation.hpp>

#include "../src/least_squares_detail.hpp"

#include <Eigen/Cholesky>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(message) + " (value " + std::to_string(actual) + ")");
    }
}

Vector one(double value) {
    return Vector::Constant(1, value);
}

void test_batch_and_recursive_least_squares() {
    Matrix rank_deficient(3, 2);
    rank_deficient << 1, 1, 2, 2, 3, 3;
    Vector observations(3);
    observations << 2, 4, 6;
    auto fit = solve_least_squares(rank_deficient, observations);
    require(fit.rank == 1, "Least-squares rank");
    require(fit.solution.isApprox(Vector::Ones(2), 1e-13), "Minimum-norm solution");
    near(fit.residual_norm, 0, 1e-13, "Least-squares residual");

    Vector weights(3);
    weights << 1, 1, 0;
    observations(2) = 900;
    fit = solve_weighted_least_squares(rank_deficient, observations, weights);
    require(fit.solution.isApprox(Vector::Ones(2), 1e-13), "Zero-weight outlier altered fit");

    constexpr double forgetting = 0.8;
    Vector initial(2);
    initial << -0.5, 0.25;
    RecursiveLeastSquares estimator(initial, Matrix::Identity(2, 2), forgetting);
    Matrix information = Matrix::Identity(2, 2);
    Vector rhs = initial;
    for (int k = 0; k < 10; ++k) {
        const double feature = 0.25 * k - 1;
        const double measurement = 1.5 - 2 * feature;
        Vector regressor(2);
        regressor << 1, feature;
        require(estimator.update(regressor, measurement) == NumericalStatus::success, "RLS update");
        information = forgetting * information + regressor * regressor.transpose();
        rhs = forgetting * rhs + measurement * regressor;
        const auto batch = information.llt();
        require(estimator.parameters().isApprox(batch.solve(rhs), 1e-12),
                "RLS must match the weighted batch reference at every step");
        require((information * estimator.covariance()).isApprox(Matrix::Identity(2, 2), 1e-12),
                "RLS covariance inverse");
    }
    const Vector saved_parameters = estimator.parameters();
    const Matrix saved_covariance = estimator.covariance();
    require(estimator.update(Vector::Constant(2, 1e308), 1.0) == NumericalStatus::numerical_failure,
            "RLS overflow must be reported");
    require(estimator.parameters() == saved_parameters &&
                estimator.covariance() == saved_covariance,
            "Failed RLS update changed the estimate");
}

void test_plain_scalar_physical_residual() {
    // The returned scalar is exactly 2^30-1. Its product with 2^30+1
    // is 2^60-1, which separately rounds to the represented observation.
    // The true residual is one in the original row's physical units.
    for(const int exponent:{-500,0,500})for(const double sign:{-1.,1.}) {
        const Matrix design=Matrix::Constant(1,1,std::scalbn(sign*(0x1p30+1.),exponent));
        const Vector observations=Vector::Constant(1,std::scalbn(0x1p60,exponent));
        const auto plain=solve_least_squares(design,observations);
        const auto weighted=solve_weighted_least_squares(design,observations,Vector::Ones(1));
        require(plain.rank==1&&plain.solution(0)==sign*(0x1p30-1.)&&
                    plain.residual_norm==std::scalbn(1.,exponent)&&
                    weighted.solution(0)==plain.solution(0)&&weighted.residual_norm==plain.residual_norm,
                "Plain scalar LS must report physical residual hidden by separately rounded product");
    }
    // Ordinary exact, zero-rank and very small explicitly normalized designs.
    const auto exact=solve_least_squares(Matrix::Constant(1,1,2.),one(6.));
    const auto zero=solve_least_squares(Matrix::Zero(1,1),one(-3.));
    const auto tiny=solve_least_squares(Matrix::Constant(1,1,0x1p-1070),one(0x1p-1070),0.);
    require(exact.rank==1&&exact.solution(0)==3.&&exact.residual_norm==0.&&
                zero.rank==0&&zero.solution(0)==0.&&zero.residual_norm==3.&&
                tiny.rank==1&&tiny.solution(0)==1.&&tiny.residual_norm==0.,
            "Scalar residual diagnostic preserves exact, rank-zero and normalized solutions");
    const double limit=std::numeric_limits<double>::max();
    const Matrix high=Matrix::Constant(1,1,std::nextafter(limit,0.));
    const auto high_fit=solve_least_squares(high,one(limit));
    require(high_fit.rank==1&&high_fit.residual_norm==std::abs(std::fma(high(0,0),high_fit.solution(0),-limit))&&
                std::isfinite(high_fit.residual_norm),
            "Finite large scalar residual must retain fused cancellation");
    // With a few ULPs below DBL_MAX the scalar reciprocal rounds to a
    // subnormal and Eigen's inverse-times-observation yields a finite
    // coefficient whose separately rounded product overflows. Preserve
    // this actual SVD coefficient and report the finite fused residual.
    double a=limit;
    for(int i=1;i<=5;++i){
        a=std::nextafter(a,0.);
        if(i<3)continue;
        for(double sx:{-1.,1.})for(double sy:{-1.,1.})for(double cutoff:{-1.,0.,.5}){
            const Matrix x=Matrix::Constant(1,1,sx*a);
            const Vector y=one(sy*limit);
            const double expected_coefficient=sx*sy*0x1.0000000000003p+0;
            const double expected_residual=std::abs(std::fma(x(0,0),expected_coefficient,-y(0)));
            require(!std::isfinite(x(0,0)*expected_coefficient)&&std::isfinite(expected_residual),
                    "Scalar residual fixture has an overflowing isolated product");
            const auto plain=solve_least_squares(x,y,cutoff);
            const auto weighted=solve_weighted_least_squares(x,y,Vector::Ones(1),cutoff);
            require(plain.rank==1&&plain.solution(0)==expected_coefficient&&plain.residual_norm==expected_residual&&
                    weighted.rank==1&&weighted.solution(0)==expected_coefficient&&weighted.residual_norm==expected_residual,
                    "Scalar precheck retains finite fused residual and original SVD coefficient");
        }
    }
    bool rejected=false;
    try{(void)solve_weighted_least_squares(Matrix::Zero(1,1),one(limit),one(4.));}
    catch(const std::runtime_error&){rejected=true;}
    require(rejected,"True weighted scalar norm overflow still fails");
    rejected=false;
    try{(void)solve_least_squares(Matrix::Zero(2,1),Vector::Constant(2,limit));}
    catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Unrepresentable multi-row norm still fails");
}

void test_tall_least_squares_cutoff_and_minimum_norm() {
    Matrix design = Matrix::Zero(8, 2);
    design(0, 0) = 4.0;
    design(1, 1) = 2.0;
    Vector observations = Vector::Zero(8);
    observations(0) = observations(1) = 4.0;
    observations(7) = 3.0;
    const auto at_cutoff = solve_least_squares(design, observations, 0.5);
    const auto below_cutoff = solve_least_squares(design, observations, std::nextafter(0.5, 1.0));
    require(at_cutoff.rank == 2 && at_cutoff.solution.isApprox(Eigen::Vector2d(1.0, 2.0), 1e-14),
            "Retain the singular value at the relative threshold");
    require(below_cutoff.rank == 1 && below_cutoff.solution.isApprox(Eigen::Vector2d(1.0, 0.0), 1e-14),
            "Discard the singular value below the relative threshold");
    near(at_cutoff.residual_norm, 3.0, 1e-14, "Residual at the singular threshold");
    near(below_cutoff.residual_norm, 5.0, 1e-14, "Residual after dropping a singular direction");

    design = Matrix::Zero(12, 3);
    design(0, 0) = design(0, 1) = 1.0;
    design(1, 2) = 8.0;
    observations = Vector::Zero(12);
    observations(0) = 2.0;
    observations(1) = 8.0;
    const auto minimum_norm = solve_least_squares(design, observations);
    require(minimum_norm.rank == 2 && minimum_norm.solution.isApprox(Vector::Ones(3), 1e-14),
            "Pivoted least squares restores the coefficient order and minimum norm");
}

void test_tall_constant_observation_invariance() {
    // The strictly zero rows add constants to the least-squares objective.
    // The two excited columns remain independent and define the rank cutoff.
    Matrix design = Matrix::Zero(8, 2);
    design(1, 0) = 4.0;
    design(2, 1) = 2.0;
    Vector observations = Vector::Zero(8);
    observations(0) = 0x1p60;
    observations(1) = observations(2) = 4.0;
    const auto full = solve_least_squares(design, observations, 0.5);
    require(full.rank == 2 && full.solution.isApprox(Eigen::Vector2d(1.0, 2.0), 1e-14) &&
                full.residual_norm == observations(0),
            "An irrelevant observation must not corrupt a retained singular direction");
    const auto truncated =
        solve_least_squares(design, observations, std::nextafter(0.5, 1.0));
    require(truncated.rank == 1 && truncated.solution.isApprox(Eigen::Vector2d(1.0, 0.0), 1e-14) &&
                truncated.residual_norm == observations(0),
            "An irrelevant observation must not change the rank cutoff");

    // Weighted noise-only row retains its weighted residual; a zero-weight
    // row is completely suppressed even when its original data are large.
    Vector weights = Vector::Ones(8);
    weights(0) = 4.0;
    weights(3) = 0.0;
    design.row(3).setConstant(0x1p500);
    observations(3) = 0x1p1000;
    const auto weighted = solve_weighted_least_squares(design, observations, weights, 0.5);
    require(weighted.rank == 2 &&
                weighted.solution.isApprox(Eigen::Vector2d(1.0, 2.0), 1e-14) &&
                weighted.residual_norm == 2.0 * observations(0),
            "Weighted constant-loss rows must not corrupt the fit or residual");
    observations(0) = 3.0;
    const auto small_residual = solve_weighted_least_squares(design, observations, weights, 0.5);
    near(small_residual.residual_norm, 6.0, 1e-14,
         "Original constant residual remains after the projection");

    // Exercise the normalized recovery path: one weighted design entry is
    // below the double range, but the rescaled rank and solution are resolved.
    Matrix tiny = Matrix::Zero(8, 1);
    observations.setZero();
    weights.setOnes();
    tiny(1, 0) = observations(1) = 0x1p-800;
    observations(0) = 0x1p-200;
    weights(0) = 0x1p-400;
    weights(1) = 0x1p-800;
    const auto tiny_weighted = solve_weighted_least_squares(tiny, observations, weights, 0.0);
    require(tiny_weighted.rank == 1 && tiny_weighted.solution(0) == 1.0 &&
                tiny_weighted.residual_norm == 0x1p-400,
            "The projection must retain weighted underflow recovery");
    tiny(1, 0) = observations(1) = 0x1p-1070;
    const auto tiny_plain = solve_least_squares(tiny, observations, 0.0);
    require(tiny_plain.rank == 1 && tiny_plain.solution(0) == 1.0 &&
                tiny_plain.residual_norm == observations(0),
            "The projection must retain a subnormal design at an explicit cutoff");

    design.setZero();
    observations.setZero();
    observations(0) = 3.0;
    const auto no_directions = solve_least_squares(design, observations);
    require(no_directions.rank == 0 && no_directions.solution.size() == 2 &&
                no_directions.solution.isZero(0.0) && no_directions.residual_norm == 3.0,
            "A zero design still returns an empty identifiable subspace");
}

void test_weighted_least_squares_range() {
    Matrix design(3, 1);
    Vector observations(3), weights(3);
    design << 0x1p700, 0.0, std::numeric_limits<double>::max();
    observations << 0x1p700, 0x1p300, std::numeric_limits<double>::max();
    weights << 0x1p700, 0x1p200, 0.0;
    const auto fit = solve_weighted_least_squares(design, observations, weights);
    require(fit.rank == 1 && fit.solution(0) == 1.0 && fit.residual_norm == 0x1p400,
            "Weighted least squares preserves the solution and physical residual after scaling");
}

void test_physical_weighted_residual_norm() {
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double max = std::numeric_limits<double>::max();
    {
        Matrix x = Matrix::Zero(5,1);
        x(0,0) = 1.;
        Vector y = Vector::Constant(5,tiny), w = Vector::Constant(5,.25);
        y(0) = w(0) = 1.;
        for (double cutoff : {-1.,0.}) {
            const auto f = solve_weighted_least_squares(x,y,w,cutoff);
            require(f.rank == 1 && f.solution(0) == 1. && f.residual_norm == tiny,
                    "Four half-denormal weighted residuals have a nonzero norm");
        }
        x.conservativeResize(3,1);
        y.conservativeResize(3); w.conservativeResize(3);
        w(2) = .0625;
        auto f = solve_weighted_least_squares(x,y,w);
        require(f.rank == 1 && f.solution(0) == 1. && f.residual_norm == tiny,
                "Unequal subrounding weighted residuals have a representable norm");
        w(1) = .0625;
        f = solve_weighted_least_squares(x,y,w);
        require(f.rank == 1 && f.solution(0) == 1. && f.residual_norm == 0.,
                "Two quarter-denormal weighted residuals correctly round to zero");
    }
    {
        Matrix x(2,1); x << 0x1p-1000,tiny;
        Vector y(2), w(2); y << 1.,0.; w << 1.,.25;
        auto f = solve_weighted_least_squares(x,y,w);
        require(f.rank == 1 && f.solution(0) == 0x1p1000 && f.residual_norm == 0x1p-75,
                "A rounded-away weighted entry is amplified by its large returned coefficient");
        x(0,0) = 1.; y(0) = .5; w(1) = 0x1p1022;
        f = solve_weighted_least_squares(x,y,w);
        require(f.rank == 1 && f.solution(0) == .5 && f.residual_norm == 0x1p-564,
                "An unweighted product below binary64 range has a representable weighted norm");
    }
    {
        Matrix x = Matrix::Zero(4,3);
        x.topRows(3).diagonal().setConstant(0x1p63);
        x.row(3) << 0x1p600,0x1p543,-0x1p600;
        Vector y = Vector::Constant(4,0x1p563), w = Vector::Ones(4);
        y(3) = 0.; w(3) = tiny;
        const auto f = solve_weighted_least_squares(x,y,w);
        double reference = 0.;
        for (int i = 0; i < 3; ++i)
            reference = std::hypot(reference,std::scalbn(0x1p500-f.solution(i),63));
        reference = std::hypot(reference,
            std::scalbn(f.solution(0)-f.solution(2),63)+std::scalbn(f.solution(1),6));
        require(f.rank == 3 && reference > 0. &&
                std::abs(f.residual_norm/reference-1.) < 2e-14,
                "An unweighted overflowing product must not corrupt a finite weighted norm");
    }
    {
        Matrix x = Matrix::Zero(4,3);
        x.topRows(3).setIdentity();
        x.row(3) << 0x1p60,1.,-0x1p60;
        Vector y = Vector::Ones(4), w = Vector::Ones(4);
        y(3) = 0.; w(3) = 0x1p-120;
        for (double cutoff : {-1.,0.}) {
            const auto f = solve_weighted_least_squares(x,y,w,cutoff);
            double reference = 0.;
            for (int i = 0; i < 3; ++i) reference = std::hypot(reference,1.-f.solution(i));
            // Binary power scaling and Sterbenz subtraction give the physical
            // last residual independently of the order of the design dot.
            reference = std::hypot(reference,
                std::scalbn(-(std::scalbn(f.solution(0)-f.solution(2),60)+f.solution(1)),-60));
            require(f.rank == 3 && reference > 0. &&
                    std::abs(f.residual_norm/reference-1.) < 2e-14,
                    "Weighted residual norm uses the returned physical coefficients");
        }
    }
    {
        auto f = solve_weighted_least_squares(Matrix::Constant(1,1,0x1p-1070),
                                               one(0x1p-1070),one(1.));
        require(f.rank == 0 && f.solution(0) == 0. && f.residual_norm == 0x1p-1070,
                "Default Eigen rank floor at a subnormal design is unchanged");
        Matrix x = Matrix::Zero(2,1);
        x(0,0) = 1.;
        Vector y(2), w(2);
        y << 1.,max; w << 1.,0.;
        f = solve_weighted_least_squares(x,y,w);
        require(f.rank == 1 && f.solution(0) == 1. && f.residual_norm == 0.,
                "A zero weight fully suppresses an enormous raw observation");
        x.setZero(); y.setConstant(max); w.setOnes();
        bool rejected = false;
        try { (void)solve_weighted_least_squares(x,y,w); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected,"A genuinely unrepresentable weighted norm must still fail");
    }
}

void test_explicit_rank_cutoff_at_small_scales() {
    const auto plain = solve_least_squares(Matrix::Constant(1, 1, 0x1p-1070), one(0x1p-1070), 0.0);
    require(plain.rank == 1 && plain.solution(0) == 1.0 && plain.residual_norm == 0.0,
            "An explicit cutoff retains a nonzero subnormal scalar design");

    Matrix design(2, 1);
    Vector observations(2), weights(2);
    design << 0x1p-800, 0.0;
    observations << 0x1p-800, 0x1p-200;
    weights << 0x1p-800, 0x1p-400;
    const auto weighted = solve_weighted_least_squares(design, observations, weights, 0.0);
    require(weighted.rank == 1 && weighted.solution(0) == 1.0 && weighted.residual_norm == 0x1p-400,
            "Keep a weighted row below the double range and report the physical residual");
}

void test_nonlinear_extreme_jacobian_and_gradient() {
    constexpr double derivative = 0x1p600;
    for (double target : {0x1p600, 0x1p420}) {
        const LeastSquaresProblem problem{
            [target, derivative](const Vector& x) { return one(derivative * x(0) - target); },
            [derivative](const Vector&) { return Matrix::Constant(1, 1, derivative); }};
        const auto result = solve_nonlinear_least_squares(problem, one(0.0));
        require(result.status == NumericalStatus::success && result.solution(0) == target / derivative &&
                    result.residual_norm == 0.0,
                "A finite large Jacobian must produce a step even when gradient or QR would overflow");
    }

    const LeastSquaresProblem tiny{
        [](const Vector& x) -> Vector { return Vector::Constant(4, 0x1p-540 * x(0) - 0x1p-535); },
        [](const Vector&) -> Matrix { return Matrix::Constant(4, 1, 0x1p-540); }};
    NonlinearLeastSquaresOptions options;
    options.max_iterations = 1;
    options.gradient_tolerance = options.initial_damping = std::numeric_limits<double>::denorm_min();
    const auto limited = solve_nonlinear_least_squares(tiny, one(0.0), options);
    require(limited.status == NumericalStatus::max_iterations && limited.iterations == 1,
            "The collective subnormal gradient exceeds the physical stopping tolerance");
    near(limited.solution(0), 32.0 / 17.0, 1e-14, "The scaled damped step preserves physical damping");

    const LeastSquaresProblem constant_row{
        [](const Vector& x) -> Vector {
            return Eigen::Vector3d(0x1p449 * (x(0) - 1.0), 0x1p-700 * x(0), 0x1p600);
        },
        [](const Vector&) -> Matrix { return Eigen::Vector3d(0x1p449, 0x1p-700, 0.0); }};
    const auto offset = solve_nonlinear_least_squares(constant_row, one(0.0));
    require(offset.status == NumericalStatus::success && offset.solution(0) == 1.0 &&
                offset.residual_norm == 0x1p600,
            "An extreme constant residual does not determine the QR scaling");
}

void test_nonlinear_gradient_cancellation() {
    constexpr double scale = 0x1p600;
    const double upper = std::nextafter(scale, 2.0 * scale);
    const double lower = scale - 0x1p548;
    NonlinearLeastSquaresOptions options;
    options.max_iterations = 1;

    // At zero the two products cancel to -2^1096 in exact arithmetic.
    // Rounding each product before subtraction makes that gradient disappear.
    const LeastSquaresProblem near_cancellation{
        [upper, lower, scale](const Vector& x) -> Vector {
            return Eigen::Vector2d(lower + upper * x(0), scale * (x(0) - 1.0));
        },
        [upper, scale](const Vector&) -> Matrix { return Eigen::Vector2d(upper, scale); }};
    const auto near_zero = solve_nonlinear_least_squares(near_cancellation, one(0.0), options);
    require(near_zero.status != NumericalStatus::success || near_zero.iterations != 0,
            "Cancellation of overflowing products cannot certify convergence at a nonstationary point");
    const LeastSquaresProblem finite_products{
        [near_cancellation](const Vector& x) -> Vector {
            return 0x1p-90 * near_cancellation.residual(x);
        },
        [near_cancellation](const Vector& x) -> Matrix {
            return 0x1p-90 * near_cancellation.jacobian(x);
        }};
    const auto finite = solve_nonlinear_least_squares(finite_products, one(0.0), options);
    require(finite.status != NumericalStatus::success || finite.iterations != 0,
            "Cancellation of large finite products cannot hide a nonzero gradient");

    // Both the Jacobian and residual norm are below the ordinary range limits,
    // but rounding the individual products loses the exact gradient -2^792.
    const LeastSquaresProblem ordinary_products{
        [near_cancellation](const Vector& x) -> Vector {
            return 0x1p-152 * near_cancellation.residual(x);
        },
        [near_cancellation](const Vector& x) -> Matrix {
            return 0x1p-152 * near_cancellation.jacobian(x);
        }};
    const auto ordinary = solve_nonlinear_least_squares(ordinary_products, one(0.0), options);
    require(ordinary.status != NumericalStatus::success || ordinary.iterations != 0,
            "The ordinary gradient convergence guard cannot accept cancelled finite products");

    const LeastSquaresProblem exact_cancellation{
        [scale](const Vector& x) -> Vector {
            return Eigen::Vector2d(scale * (x(0) + 1.0), scale * (x(0) - 1.0));
        },
        [scale](const Vector&) -> Matrix { return Eigen::Vector2d(scale, scale); }};
    const auto exact_zero = solve_nonlinear_least_squares(exact_cancellation, one(0.0), options);
    require(exact_zero.status == NumericalStatus::success && exact_zero.iterations == 0 &&
                exact_zero.solution(0) == 0.0,
            "Exact cancellation of overflowing products satisfies the gradient tolerance");
}

void test_nonlinear_gradient_comparison_boundary() {
    constexpr double upper = 1.0 + 0x1p-52;
    constexpr double lower = 1.0 - 0x1p-52;
    const LeastSquaresProblem problem{
        [upper, lower](const Vector& x) -> Vector {
            return Eigen::Vector2d(lower + upper * x(0), x(0) - 1.0);
        },
        [upper](const Vector&) -> Matrix { return Eigen::Vector2d(upper, 1.0); }};
    NonlinearLeastSquaresOptions options;
    options.max_iterations = 1;
    // At zero, the exact gradient is (1+2^-52)(1-2^-52)-1 = -2^-104.
    options.gradient_tolerance = 0x1p-104;
    const auto at_threshold = solve_nonlinear_least_squares(problem, one(0.0), options);
    require(at_threshold.status == NumericalStatus::success && at_threshold.iterations == 0 &&
                at_threshold.solution(0) == 0.0,
            "Convergence includes equality at the exact physical gradient tolerance");

    options.gradient_tolerance = std::nextafter(options.gradient_tolerance, 0.0);
    const auto below_threshold = solve_nonlinear_least_squares(problem, one(0.0), options);
    require(below_threshold.status != NumericalStatus::success || below_threshold.iterations != 0,
            "The immediately smaller tolerance cannot accept the initial gradient");
}

void test_nonlinear_gradient_mixed_exponents() {
    constexpr double scale = 0x1p600;
    const LeastSquaresProblem problem{
        [scale](const Vector& x) -> Vector {
            return Eigen::Vector3d(scale * (x(0) + 1.0), scale * (x(0) - 1.0), x(0) + 1.0);
        },
        [scale](const Vector&) -> Matrix { return Eigen::Vector3d(scale, scale, 1.0); }};
    NonlinearLeastSquaresOptions options;
    options.max_iterations = 1;
    // The leading products cancel exactly. The remaining gradient is one,
    // which underflows in the scale used to combine the leading products.
    const auto result = solve_nonlinear_least_squares(problem, one(0.0), options);
    require(result.status != NumericalStatus::success || result.iterations != 0,
            "A contribution lost in the common scale cannot certify initial convergence");
    if (result.status == NumericalStatus::numerical_failure) {
        require(result.iterations == 0 && result.solution(0) == 0.0 &&
                    std::isfinite(result.residual_norm),
                "Unresolved gradient arithmetic leaves the last finite iterate available");
    }
}

void test_wide_damped_step_against_batch_reference() {
    Matrix jacobian = Matrix::Zero(3, 12);
    jacobian.row(0) = Eigen::RowVectorXd::LinSpaced(12, -0.5, 1.0);
    jacobian.row(2) = 2. * jacobian.row(0);
    const Eigen::Vector3d target(1.0, 1e15, 2.1);
    const LeastSquaresProblem problem{
        [jacobian, target](const Vector& x) -> Vector { return jacobian * x - target; },
        [jacobian](const Vector&) { return jacobian; }};
    NonlinearLeastSquaresOptions options;
    options.max_iterations = 1;
    options.initial_damping = 0.4;
    const auto fit = solve_nonlinear_least_squares(problem, Vector::Zero(12), options);

    // Independent full-space positive-definite solve. The second row is a
    // constant residual and the two informative rows are rank deficient.
    const Matrix normal =
        jacobian.transpose() * jacobian + 0.4 * Matrix::Identity(12, 12);
    const Vector expected = normal.llt().solve(jacobian.transpose() * target);
    const Vector reduced = detail::wide_damped_step(jacobian, -target, 0.4, std::sqrt(0.4));
    require(reduced.size() == 12 && reduced.isApprox(expected, 1e-12),
            "The reduced QR accepts the reference step");
    require(detail::wide_damped_step(jacobian, -target, 1e-40, 1e-20).size() == 0,
            "Damping below the relative resolution guard requests the original solver");
    require(fit.status == NumericalStatus::max_iterations && fit.iterations == 1 &&
                fit.solution.isApprox(expected, 1e-12),
            "Wide damped step matches its independently solved regularized system");
}

void test_nonlinear_fit() {
    const auto residual = [](const Vector& parameters) {
        Vector result(6);
        for (Eigen::Index k = 0; k < result.size(); ++k) {
            const double t = static_cast<double>(k);
            result(k) = parameters(0) * std::exp(parameters(1) * t) - 2 * std::exp(-0.4 * t);
        }
        return result;
    };
    const auto jacobian = [](const Vector& parameters) {
        Matrix result(6, 2);
        for (Eigen::Index k = 0; k < result.rows(); ++k) {
            const double t = static_cast<double>(k);
            result(k, 0) = std::exp(parameters(1) * t);
            result(k, 1) = t * parameters(0) * result(k, 0);
        }
        return result;
    };
    for (bool analytical : {false, true}) {
        LeastSquaresProblem problem{residual, {}};
        if (analytical) {
            problem.jacobian = jacobian;
        }
        Vector guess(2);
        guess << 1.1, -0.05;
        const auto fit = solve_nonlinear_least_squares(problem, guess);
        require(fit.status == NumericalStatus::success, "Nonlinear fit did not converge");
        near(fit.solution(0), 2, 1e-8, "Amplitude fit");
        near(fit.solution(1), -0.4, 1e-8, "Decay fit");
        near(fit.residual_norm, 0, 1e-8, "Exponential fit residual");
        NonlinearLeastSquaresOptions limit;
        limit.max_iterations = 1;
        require(solve_nonlinear_least_squares(problem, guess, limit).status ==
                    NumericalStatus::max_iterations,
                "Nonlinear iteration limit");
    }
}

void test_nonlinear_reduction() {
    // The first row is independent of the estimate. Its squared magnitude
    // must not erase the decrease in the only informative residual.
    for (bool analytical : {false, true}) {
        LeastSquaresProblem problem{
            [](const Vector& x) -> Vector { return Eigen::Vector2d(1e9, x(0) - 2.); }, {}};
        if (analytical) {
            problem.jacobian = [](const Vector&) -> Matrix { return Eigen::Vector2d(0., 1.); };
        }
        const auto fit = solve_nonlinear_least_squares(problem, one(0));
        require(fit.status == NumericalStatus::success, "Unchanged residual masked progress");
        near(fit.solution(0), 2., 1e-8, "Offset-invariant nonlinear fit");
        near(fit.residual_norm, 1e9, 1e-6, "All residuals remain in the reported norm");
    }

    int jacobians = 0;
    const LeastSquaresProblem nonlinear{
        [](const Vector& x) { return one(x(0) * x(0) - 1.); },
        [&](const Vector& x) {
            ++jacobians;
            return Matrix::Constant(1, 1, 2. * x(0));
        }};
    const auto fit = solve_nonlinear_least_squares(nonlinear, one(0.01));
    require(fit.status == NumericalStatus::success && jacobians < fit.iterations,
            "Damping retries should reuse the current Jacobian");
    near(fit.solution(0), 1., 1e-8, "Nonlinear fit after rejected steps");
}

void test_nonlinear_finite_difference_range() {
    // All callback values and the exact derivative are finite, but the
    // difference of the two opposite-sign trial residuals exceeds double.
    NonlinearLeastSquaresOptions options;
    options.difference_step = 1.5;
    constexpr double derivative = 0x1p1023;
    const LeastSquaresProblem overflow_difference{
        [](const Vector& x) { return one(derivative * (x(0) - 0.125)); }, {}};
    const auto extreme = solve_nonlinear_least_squares(overflow_difference, one(0.0), options);
    require(extreme.status == NumericalStatus::success && extreme.solution(0) == 0.125 &&
                extreme.residual_norm == 0.0,
            "Finite but individually huge trial residuals must retain a representable derivative");

    // The requested increment rounds away at the starting point. The
    // neighboring finite representable coordinates are valid probes instead.
    options.difference_step = 0x1p-60;
    const LeastSquaresProblem sub_ulp{
        [](const Vector& x) { return one(x(0) - 0.5); }, {}};
    const auto resolved = solve_nonlinear_least_squares(sub_ulp, one(1.0), options);
    require(resolved.status == NumericalStatus::success,
            "Rounded-away perturbations must not prevent a representable derivative");
    near(resolved.solution(0), 0.5, 1e-8, "Analytic solution of the sub-ULP linear residual");

    // The width itself can overflow when the probes remain finite.
    options.difference_step = 1.1e308;
    const LeastSquaresProblem wide_interval{
        [](const Vector& x) { return one(0.5 * x(0) - 0.125); }, {}};
    const auto wide = solve_nonlinear_least_squares(wide_interval, one(0.0), options);
    require(wide.status == NumericalStatus::success,
            "An overflowed width must not erase a valid finite derivative");
    near(wide.solution(0), 0.25, 5e-8, "Analytic solution with a representable half-width");

    // Invalid probe endpoints remain different from oversized trial widths.
    int calls = 0;
    const LeastSquaresProblem counted{
        [&](const Vector& x) {
            ++calls;
            require(x.allFinite(), "The callback cannot be called at nonfinite coordinates");
            return one(x(0) - 0.25);
        }, {}};
    const auto invalid = solve_nonlinear_least_squares(counted, one(2.0), options);
    require(invalid.status == NumericalStatus::numerical_failure &&
                invalid.solution(0) == 2.0 && invalid.iterations == 0 && calls == 1,
            "An invalid endpoint preserves the last iterate without invoking nonfinite probes");
}

void test_nonlinear_nonuniform_nominal_residual() {
    NonlinearLeastSquaresOptions options;
    options.difference_step = 0x1p-60;
    for (double center : {1.0, -1.0}) {
        for (bool nonstationary : {false, true}) {
            // Exactly at the binade boundary, the two rounded displacements
            // have magnitudes 2^-53 and 2^-52. In the first problem a plain
            // secant invents a gradient at the minimum. In the second the
            // endpoint residuals are equal, hiding the true gradient.
            const double slope = nonstationary ? -std::copysign(0x1p53, center) : 0.0;
            std::vector<double> calls;
            LeastSquaresProblem problem{
                [&](const Vector& x) {
                    calls.push_back(x(0));
                    const double z = x(0) - center;
                    return one(1.0 + slope * z + 0x1p106 * z * z);
                }, {}};
            const auto numerical = solve_nonlinear_least_squares(problem, one(center), options);
            const auto numerical_calls = calls;
            calls.clear();
            problem.jacobian = [&](const Vector& x) {
                return Matrix::Constant(1, 1, slope + 0x1p107 * (x(0) - center));
            };
            const auto analytic = solve_nonlinear_least_squares(problem, one(center), options);
            const auto expected = nonstationary ? NumericalStatus::tolerance_not_met
                                                : NumericalStatus::success;
            require(analytic.status == expected && numerical.status == expected &&
                        numerical.iterations == analytic.iterations &&
                        numerical.solution == analytic.solution &&
                        numerical.residual_norm == analytic.residual_norm,
                    "Asymmetric finite differences preserve true least-squares stationarity");
            require(numerical_calls.size() == calls.size() + 2 &&
                        numerical_calls[0] == center &&
                        numerical_calls[1] == std::nextafter(center, -std::numeric_limits<double>::infinity()) &&
                        numerical_calls[2] == std::nextafter(center, std::numeric_limits<double>::infinity()),
                    "Nonuniform least-squares differentiation reuses the accepted residual");
            for (std::size_t i = 1; i < calls.size(); ++i)
                require(numerical_calls[i + 2] == calls[i],
                        "Analytic and numerical least-squares trials visit the same physical point");
        }

        // Starting one representable step inward reaches the minimum after
        // one accepted update. The new nominal residual must be the accepted
        // candidate, not the initial residual or a rejected trial.
        const double initial = std::nextafter(center, 0.0);
        std::vector<double> calls;
        LeastSquaresProblem problem{
            [&](const Vector& x) {
                calls.push_back(x(0));
                const double z = x(0) - center;
                return one(1.0 + 0x1p106 * z * z);
            }, {}};
        const auto numerical = solve_nonlinear_least_squares(problem, one(initial), options);
        const auto numerical_calls = calls;
        calls.clear();
        problem.jacobian = [&](const Vector& x) {
            return Matrix::Constant(1, 1, 0x1p107 * (x(0) - center));
        };
        const auto analytic = solve_nonlinear_least_squares(problem, one(initial), options);
        require(numerical.status == NumericalStatus::success && analytic.status == numerical.status &&
                    numerical.iterations == 1 && analytic.iterations == 1 &&
                    numerical.solution == one(center) && numerical.solution == analytic.solution &&
                    numerical.residual_norm == 1.0 && numerical.residual_norm == analytic.residual_norm,
                "Accepted least-squares residual updates the nominal derivative value");
        require(calls == std::vector<double>{initial, center} && numerical_calls.size() == 6 &&
                    numerical_calls[0] == initial &&
                    numerical_calls[1] == std::nextafter(initial, -std::numeric_limits<double>::infinity()) &&
                    numerical_calls[2] == std::nextafter(initial, std::numeric_limits<double>::infinity()) &&
                    numerical_calls[3] == center &&
                    numerical_calls[4] == std::nextafter(center, -std::numeric_limits<double>::infinity()) &&
                    numerical_calls[5] == std::nextafter(center, std::numeric_limits<double>::infinity()),
                "Accepted-point update requires no duplicate nominal residual call");
    }
}

void test_box_quadratic() {
    Matrix hessian(2, 2);
    hessian << 2, 1, 1, 2;
    Vector linear(2);
    linear << 0.5, -1;
    BoxQuadraticSolver prepared(hessian, Vector::Zero(2), Vector::Ones(2));
    const auto fit = prepared.solve(linear);
    require(fit.status == NumericalStatus::success, "Coupled box quadratic status");
    near(fit.solution(0), 0, 1e-12, "Active bound");
    near(fit.solution(1), 0.5, 1e-8, "Free variable");
    near(fit.objective, -0.25, 1e-12, "Coupled objective");
    const Vector gradient = hessian * fit.solution + linear;
    near(gradient(0), 1, 2e-8, "Active multiplier");
    near(gradient(1), 0, 1e-8, "Free KKT residual");
    const auto second = prepared.solve(-linear, fit.solution);
    require(second.status == NumericalStatus::success, "Reused quadratic data");
    near(second.solution(0), 0.25, 1e-8, "Reversed linear term");
    near(second.solution(1), 0, 1e-12, "Reversed active bound");

    BoxQuadraticOptions limit;
    limit.max_iterations = 1;
    limit.gradient_tolerance = 1e-14;
    const auto incomplete = prepared.solve(linear, Vector::Ones(2), limit);
    require(incomplete.status == NumericalStatus::max_iterations && incomplete.solution.allFinite(),
            "Returned finite candidate needs separate limit status");
    const double inf = std::numeric_limits<double>::infinity();
    const auto unbounded =
        solve_box_quadratic({Matrix::Identity(1, 1), one(-3), one(-inf), one(inf)});
    near(unbounded.solution(0), 3, 1e-12, "Infinite bounds");
    const auto fixed = solve_box_quadratic({Matrix::Identity(1, 1), one(-3), one(2), one(2)});
    require(fixed.status == NumericalStatus::success, "Fixed decision");
    near(fixed.solution(0), 2, 1e-12, "Fixed bound");
    bool rejected = false;
    try {
        solve_box_quadratic({-Matrix::Identity(1, 1), one(-3), one(0), one(10)});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Indefinite Hessian must be rejected");
}

void test_exact_separable_box_quadratic() {
    // All four variables are independent, with eight orders of curvature
    // spread. The optimum is the clipped per-coordinate minimizer.
    Matrix H = Matrix::Zero(4, 4);
    H.diagonal() << 1e8, 1., .25, 4.;
    const double inf = std::numeric_limits<double>::infinity();
    const Vector lower = (Vector(4) << -inf, -4., -2., 1.).finished();
    const Vector upper = (Vector(4) << inf, 3., 5., 1.).finished();
    const BoxQuadraticSolver box(H, lower, upper);
    BoxQuadraticOptions options;
    options.max_iterations = 1;
    options.gradient_tolerance = 1e-10;
    Vector warm;
    for (double strength : {1., -2., .5}) {
        const Vector g = strength * (Vector(4) << -1e8, -2., 1., -12.).finished();
        const Vector reference = (-g.cwiseQuotient(H.diagonal())).cwiseMax(lower).cwiseMin(upper);
        const auto fit = box.solve(g, warm, options);
        require(fit.status == NumericalStatus::success && fit.iterations == 1 &&
                    (fit.solution - reference).lpNorm<Eigen::Infinity>() < 1e-12 &&
                    fit.projected_gradient_norm <= options.gradient_tolerance,
                "Separable box minimization must not stall on disparate curvature");
        const auto exact_warm = box.solve(g, fit.solution, options);
        require(exact_warm.status == NumericalStatus::success && exact_warm.iterations == 0,
                "The usual initial optimality check still accepts a warm optimum");
        warm = fit.solution;
    }

    // A diagonal spectrum needs no normalization that can erase the weak
    // eigenvalue before validating positive definiteness.
    Matrix extreme = Matrix::Zero(2, 2);
    extreme.diagonal() << 1e200, 1e-200;
    const auto wide = BoxQuadraticSolver(extreme, Vector::Constant(2, -inf),
                                         Vector::Constant(2, inf))
                          .solve((Vector(2) << -1e200, -1.).finished(), {}, options);
    require(wide.status == NumericalStatus::success && wide.iterations == 1 &&
                std::abs(wide.solution(0) - 1.) < 1e-12 &&
                std::abs(wide.solution(1) / 1e200 - 1.) < 1e-12 &&
                wide.projected_gradient_norm <= options.gradient_tolerance,
            "The diagonal spectrum must preserve positive mixed-range eigenvalues");

    // A very small nonzero coupling cannot be treated as separable. For this
    // 2-D spectrum the inverse step is half the trace, regardless of coupling.
    Matrix coupled(2, 2);
    coupled << 1e8, 1e-6, 1e-6, 1.;
    const Vector g = (Vector(2) << -1e8, -2.).finished();
    const auto fit = BoxQuadraticSolver(coupled, Vector::Constant(2, -inf),
                                        Vector::Constant(2, inf)).solve(g, {}, options);
    require(fit.status == NumericalStatus::max_iterations && fit.iterations == 1 &&
                (fit.solution + g / (0.5 * coupled.trace())).lpNorm<Eigen::Infinity>() < 1e-12,
            "The coupled projected-gradient update must retain its original semantics");
}

void test_condensed_mpc() {
    const Matrix unit = Matrix::Ones(1, 1);
    const DiscreteStateSpace integrator{unit, unit, unit, Matrix::Zero(1, 1), 0.1};
    const LinearMpc controller(integrator, unit, unit, unit, 2, one(-0.5), one(0.5));
    const auto plan = controller.plan(one(2));
    require(plan.status == NumericalStatus::success && plan.first_input().has_value(), "MPC solve");
    near((*plan.first_input())(0), -0.5, 1e-12, "First constrained command");
    near(plan.inputs(0, 1), -0.5, 1e-12, "Second constrained command");
    near(plan.states(0, 1), 1.5, 1e-12, "Intermediate state");
    near(plan.states(0, 2), 1.0, 1e-12, "Terminal state");
    near(plan.objective, 31.0 / 8, 1e-12, "Stage and terminal objective");

    const auto near_reference = controller.plan(one(0.2));
    require(near_reference.status == NumericalStatus::success, "Unconstrained interior plan");
    near(near_reference.inputs(0, 0), -0.12, 2e-8, "Interior optimal first action");
    near(near_reference.inputs(0, 1), -0.04, 2e-8, "Interior optimal second action");

    BoxQuadraticOptions truncated;
    truncated.max_iterations = 1;
    const auto limited = controller.plan(one(0.2), {}, truncated);
    require(limited.status == NumericalStatus::max_iterations && limited.inputs.allFinite() &&
                !limited.first_input(),
            "Limited MPC candidate must not authorize an actuator command");

    const LinearMpc single(integrator, unit, unit, unit, 1, one(-0.5), one(0.5));
    const auto one_step = single.plan(one(0.2));
    near(one_step.inputs(0, 0), -0.1, 1e-12, "Horizon-one control");
    near(one_step.states(0, 1), 0.1, 1e-12, "Horizon-one terminal state");
}

void test_scaled_regression_edges() {
    RecursiveLeastSquares estimator(one(0), Matrix::Ones(1, 1));
    require(estimator.update(one(1e8), 1e8) == NumericalStatus::success, "Scaled RLS update");
    near(estimator.covariance()(0, 0), 1e-16, 1e-29,
         "Small posterior covariance must survive cancellation");
    require(estimator.update(one(1e8), 2e8) == NumericalStatus::success,
            "Second scaled RLS update");
    near(estimator.parameters()(0), 1.5, 1e-12, "Scaled RLS batch mean");
    near(estimator.covariance()(0, 0), 5e-17, 1e-29, "Scaled two-observation covariance");

    const LeastSquaresProblem problem{[](const Vector& x) { return one(1e4 * (x(0) - 1)); },
                                      [](const Vector&) { return Matrix::Constant(1, 1, 1e4); }};
    const auto fit = solve_nonlinear_least_squares(problem, one(1 + 1e-11));
    require(fit.status == NumericalStatus::success && fit.iterations == 1,
            "A small improving step can reach a stationary point");
    near(fit.solution(0), 1, 1e-15, "Scaled nonlinear least-squares solution");
}

void test_rls_overflow_recovery() {
    Matrix covariance = Matrix::Zero(2, 2);
    covariance.diagonal() << 4., 2.;
    RecursiveLeastSquares estimator(Eigen::Vector2d(0., -0.5), covariance);
    // The unscaled innovation variance rounds to 2^1024, although the
    // posterior variance is representable as the smallest normal double.
    constexpr double feature = 0x1p511;
    const Eigen::Vector2d regressor(feature, 0.);
    require(estimator.update(regressor, feature) == NumericalStatus::success,
            "Rescaled RLS must recover a representable posterior");
    near(estimator.parameters()(0), 1., 1e-14, "Rescaled RLS posterior mean");
    near(estimator.covariance()(0, 0) / 0x1p-1022, 1., 1e-14, "Rescaled RLS posterior variance");
    require(estimator.parameters()(1) == -0.5 && estimator.covariance()(1, 1) == 2. &&
                estimator.covariance()(0, 1) == 0. && estimator.covariance()(1, 0) == 0.,
            "An unobserved, independent RLS coordinate must be unchanged");

    require(estimator.update(regressor, 2. * feature) == NumericalStatus::success,
            "The recovered RLS posterior must accept another observation");
    near(estimator.parameters()(0), 1.5, 1e-14, "Two-observation RLS mean");
    near(estimator.covariance()(0, 0) / 0x1p-1023, 1., 1e-14, "RLS subnormal posterior variance");
}


void test_independent_rls_information_update() {
    const auto relative = [](double actual,double expected,const char* message) {
        require(std::isfinite(actual) && std::abs(actual/expected-1.0)<2e-14,message);
    };
    const auto verify = [&](double theta,double p,double discount,double h,double y,
                            double expected_theta,double expected_p) {
        RecursiveLeastSquares estimator(one(theta),Matrix::Constant(1,1,p),discount);
        require(estimator.update(one(h),y)==NumericalStatus::success,"Independent RLS update");
        relative(estimator.parameters()(0),expected_theta,"Information-form scalar parameter");
        relative(estimator.covariance()(0,0),expected_p,"Information-form scalar covariance");
    };
    // The usual theta+K(y-h*theta) loses a small informative observation when
    // the large prior cancels. Avoid the cancellation entirely in information form.
    verify(0x1p60,0x1p100,1.,1.,1.,1.+0x1p-40,1.);
    // The former rank-one covariance expression produced ~2e28 instead of 25.
    verify(0.,0x1p200,1.,.2,1.,5.,25.);
    // Inflating p/discount is not required: the observed posterior is finite.
    verify(0.,0x1p1023,.25,1.,1.,1.,1.);
    verify(0.,0x1p100,0x1p-1023,0x1p-400,0x1p-400,1.,0x1p800);
    // An exact signed numerator retains a small difference of opposing terms.
    verify(0x1p120+0x1p68,0x1p100,1.,1.,-0x1p20,0x1p-32,1.);
    verify(0.,0x1p-1000,1.,-0x1p-1000,0x1p1000,-0x1p-1000,0x1p-1000);
    const double tiny=std::numeric_limits<double>::denorm_min();
    verify(0.,tiny,1.,1.,0x1p500,0x1p-574,tiny);

    Matrix P=Matrix::Identity(3,3);P(0,0)=0x1p60;P(1,2)=.75;P(2,1)=-.75;
    bool invalid=false;
    try { RecursiveLeastSquares estimator(Vector::Zero(3),P); }
    catch(const std::invalid_argument&) { invalid=true; }
    require(invalid,"A large unrelated variance cannot hide asymmetric covariance");

    // A valid correlation across vastly different parameter units remains valid.
    P=(Matrix(2,2)<<0x1p800,.25,.25,0x1p-800).finished();
    RecursiveLeastSquares scaled(Vector::Zero(2),P);
    require(scaled.covariance()==P,"Valid mixed-unit covariance retained exactly");
    P=tiny*(Matrix(2,2)<<3.,1.,1.,5.).finished();
    RecursiveLeastSquares zero(Vector::Ones(2),P,.5);
    require(zero.covariance()==P,"Constructor preserves subnormal covariance bits");
    require(zero.update(Vector::Zero(2),std::numeric_limits<double>::max())==NumericalStatus::success &&
            zero.covariance()==2.*P && zero.parameters().isOnes(0.),
            "Zero-feature observation discounts uncertainty without disturbing the estimate");

    // Nonzero features and off-diagonal covariance are never approximated away.
    P=Matrix::Identity(2,2);P(1,1)=0x1p700;
    RecursiveLeastSquares coupled(Vector::Zero(2),P);
    require(coupled.update((Vector(2)<<1.,0x1p-350).finished(),1.)==NumericalStatus::success,
            "Tiny nonzero regressor retains coupled update");
    relative(coupled.parameters()(0),1./3.,"Coupled first gain");
    relative(coupled.parameters()(1),0x1p350/3.,"Tiny feature can have a large physical-unit gain");
    P=(Matrix(2,2)<<2.,.5,.5,1.).finished();
    RecursiveLeastSquares correlated(Vector::Zero(2),P);
    require(correlated.update((Vector(2)<<1.,0.).finished(),1.)==NumericalStatus::success,
            "One feature with correlated covariance remains coupled");
    relative(correlated.parameters()(1),1./6.,"Cross-covariance transfers the measured information");

    // A nonrepresentable posterior (including an unobserved, discounted
    // channel) must leave every parameter and covariance entry unchanged.
    RecursiveLeastSquares unrepresentable(one(0.),Matrix::Ones(1,1));
    require(unrepresentable.update(one(0x1p600),0.)==NumericalStatus::numerical_failure &&
            unrepresentable.parameters()(0)==0. && unrepresentable.covariance()(0,0)==1.,
            "Unrepresentable positive posterior rejected transactionally");
    P=Matrix::Identity(2,2);P(1,1)=0x1p1023;
    RecursiveLeastSquares transaction(Vector::Zero(2),P,.25);
    require(transaction.update((Vector(2)<<1.,0.).finished(),1.)==NumericalStatus::numerical_failure &&
            transaction.covariance()==P && transaction.parameters().isZero(0.),
            "Unobserved channel discount overflow retains the entire prior");

    // Ordinary independent observations at different times agree with an
    // explicit weighted information matrix, including forgetting on every
    // unobserved coordinate and negative features.
    const double discount=.8;
    P=(Vector(3)<<1.,2.,.5).finished().asDiagonal();
    const Vector initial=(Vector(3)<<.4,-.5,.2).finished();
    RecursiveLeastSquares ordinary(initial,P,discount);
    Matrix info = P.diagonal().cwiseInverse().asDiagonal();
    Vector rhs=info*initial;
    for(int k=0;k<18;++k) {
        Vector feature=Vector::Zero(3);feature(k%3)=(k%2==0?1.:-1.)*(.75+.01*k);
        const double y=.25*k-1.;
        require(ordinary.update(feature,y)==NumericalStatus::success,"Ordinary independent RLS");
        info=discount*info+feature*feature.transpose();rhs=discount*rhs+feature*y;
        const Eigen::LLT<Matrix> factor(info);
        require(ordinary.parameters().isApprox(factor.solve(rhs),2e-14) &&
                ordinary.covariance().isApprox(factor.solve(Matrix::Identity(3,3)),2e-14) &&
                ordinary.covariance().isDiagonal(0.),"Independent weighted batch equivalence");
    }
}

void test_rls_initial_covariance_validation() {
    Matrix covariance = Matrix::Identity(3, 3);
    covariance(0, 0) = 1e20;
    covariance(1, 2) = 3.;
    // The lower triangle alone is positive definite, but the symmetrized
    // small block has a negative eigenvalue.
    bool rejected = false;
    try {
        RecursiveLeastSquares estimator(Vector::Zero(3), covariance);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "RLS must validate the covariance it actually stores");
}

void test_mimo_trajectory_layout() {
    Matrix A(2, 2);
    A << 0, 1, 1, 0;
    const Matrix unit = Matrix::Identity(2, 2);
    const DiscreteStateSpace model{A, unit, unit, Matrix::Zero(2, 2), 0.1};
    Vector lower(2);
    Vector upper(2);
    Vector initial(2);
    lower << -1, -0.5;
    upper << 1, 0.75;
    initial << 2, 1;
    const LinearMpc controller(model, unit, unit, unit, 2, lower, upper);
    const auto plan = controller.plan(initial);
    require(plan.status == NumericalStatus::success, "Coupled MIMO MPC solve");
    Matrix expected_inputs(2, 2);
    expected_inputs << -0.6, -0.75, -0.5, -0.2;
    Matrix expected_trajectory(2, 3);
    expected_trajectory << 2, 0.4, 0.75, 1, 1.5, 0.2;
    require(plan.inputs.isApprox(expected_inputs, 2e-8), "Input channels and time order");
    require(plan.states.isApprox(expected_trajectory, 2e-8), "Coupled MIMO state prediction");
    near(plan.objective, 369.0 / 80, 1e-12, "MIMO objective");

    const Vector second_gradient = plan.inputs.col(1) + plan.states.col(2);
    const Vector first_gradient =
        plan.inputs.col(0) + plan.states.col(1) + A.transpose() * plan.states.col(2);
    require(second_gradient.norm() < 2e-8, "Interior second-stage stationarity");
    near(first_gradient(0), 0, 2e-8, "Interior first-channel stationarity");
    near(first_gradient(1), 1.75, 2e-8, "Strict active lower bound");
}

void test_sampling_and_discretization() {
    Matrix A(2, 2);
    A << 0, 1, 9.81, 0;
    Matrix B(2, 1);
    B << 0, 1;
    const ContinuousStateSpace linear{A, B, Matrix::Zero(1, 2), Matrix::Zero(1, 1)};
    const auto sampled = discretize_zoh(linear, 0.02);
    const double root_g = std::sqrt(9.81);
    const double z = root_g * 0.02;
    near(sampled.A(0, 0), std::cosh(z), 1e-13, "Pendulum ZOH diagonal");
    near(sampled.A(0, 1), std::sinh(z) / root_g, 1e-13, "Pendulum ZOH angle sensitivity");
    near(sampled.A(1, 0), root_g * std::sinh(z), 1e-13, "Pendulum ZOH gravity sign");
    near(sampled.B(0, 0), (std::cosh(z) - 1) / 9.81, 1e-13, "Pendulum ZOH angle input");
    near(sampled.B(1, 0), std::sinh(z) / root_g, 1e-13, "Pendulum ZOH torque input");
    Vector start(2);
    start << 0.05, 0;
    const Vector propagated = step(sampled, start, one(-0.1));
    near(propagated(0), 0.050078125542, 1e-11, "Pendulum fixture position");
    near(propagated(1), 0.007815108742, 1e-11, "Pendulum fixture speed");

    const NonlinearContinuousSystem plant{
        1, 1, 1, [](const Vector&, const Vector& input) { return input; },
        [](const Vector& state, const Vector& input) { return Vector(state + 2 * input); }};
    std::string sequence;
    std::size_t prediction_count = 0;
    const SampledEstimator estimator{
        [&](const Vector& measurement, const Vector& previous) {
            near(previous(0), sequence.empty() ? -1 : 2, 1e-12, "Held input at measurement");
            sequence += "correct ";
            return measurement;
        },
        [&](const Vector& actual) {
            near(actual(0), prediction_count == 0 ? 2 : -3, 1e-12, "Actual input fed to estimator");
            ++prediction_count;
            sequence += "predict ";
        }};
    const SampledControl controller = [&](double time, const Vector& estimate) {
        near(estimate(0), time == 0 ? -0.75 : 5.45, 1e-12, "Controller uses measured estimate");
        sequence += "control ";
        return one(time == 0 ? 2 : -3);
    };
    const auto trace = simulate_sampled(
        plant, one(1), 0.1, 2, controller, estimator, [](std::size_t) { return one(0.25); },
        one(-1));
    require(sequence == "correct control predict correct control predict ",
            "Measurement, control, and prediction chronology");
    near(trace.samples.at(1).state(0), 1.2, 1e-12, "Physical state on second sample");
    near(trace.samples.at(1).time, 0.1, 1e-12, "Sample time");
    near(trace.final_state(0), 0.9, 1e-12, "Held-input trajectory");
    near(trace.final_time, 0.2, 1e-12, "Terminal timestamp");
    const auto empty = simulate_sampled(plant, one(1), 0.1, 0, controller, estimator);
    require(empty.samples.empty() && empty.final_state == one(1) && empty.final_time == 0,
            "Zero-sample trajectory");
}


void test_typed_nonfinite_trial_interoperability() {
    // Smooth positive-domain residuals with known interior roots. An
    // undamped-sized first Newton proposal lies outside their domain.
    for (bool sqrt_map : {false, true}) {
        const double target = sqrt_map ? 0.25 : 0.1;
        for (int helper = 0; helper < 3; ++helper) {
            for (bool analytic : {false, true}) {
                for (bool budget : {false, true}) {
                    std::vector<double> traces[2];
                    int invalid[2]{};
                    NonlinearLeastSquaresResult results[2];
                    for (int adapter = 0; adapter < 2; ++adapter) {
                        DifferentiableVectorMap map;
                        const auto value = [&](const Vector& x) -> Vector {
                            Vector r(2);
                            r << (sqrt_map ? std::sqrt(x(0)) - 0.5
                                           : std::log(x(0) / target)), 0.02;
                            return r;
                        };
                        const auto jac = [&](const Vector& x) -> Matrix {
                            Matrix J(2, 1);
                            J << (sqrt_map ? 0.5 / std::sqrt(x(0)) : 1.0 / x(0)), 0.0;
                            return J;
                        };
                        map.value = value;
                        if (helper == 0) map.jacobian = jac;
                        if (helper == 2) map.value_and_jacobian = [&](const Vector& x) {
                            return ValueJacobian{value(x), jac(x)};
                        };
                        LeastSquaresProblem problem;
                        problem.residual = [&](const Vector& x) -> Vector {
                            traces[adapter].push_back(0.0);
                            traces[adapter].push_back(x(0));
                            try {
                                return evaluate_jacobian(map, x).value;
                            } catch (const NonfiniteEvaluation&) {
                                ++invalid[adapter];
                                if (adapter == 1) throw;
                                return Vector::Constant(2, std::numeric_limits<double>::quiet_NaN());
                            }
                        };
                        if (analytic) problem.jacobian = [&](const Vector& x) -> Matrix {
                            traces[adapter].push_back(1.0);
                            traces[adapter].push_back(x(0));
                            return jac(x);
                        };
                        NonlinearLeastSquaresOptions options;
                        if (budget) options.max_iterations = 1;
                        results[adapter] = solve_nonlinear_least_squares(problem, Vector::Constant(1, 2.0), options);
                    }
                    const auto& a = results[0];
                    const auto& b = results[1];
                    require(invalid[0] > 0 && invalid[0] == invalid[1] &&
                            traces[0] == traces[1] && a.status == b.status &&
                            a.iterations == b.iterations && a.solution == b.solution &&
                            a.residual_norm == b.residual_norm,
                            "Typed nonfinite trial must match explicit NaN rejection and retain trace");
                    require(budget ? (b.status == NumericalStatus::max_iterations &&
                                      b.iterations == 1 && b.solution(0) == 2.0 && invalid[1] == 1)
                                   : (b.status == NumericalStatus::success &&
                                      std::abs(b.solution(0) - target) < 1e-7),
                            "Domain-limited least-squares recovery or trial budget failed");
                }
            }
        }
    }

    // Only the typed exception from an actual trial is recoverable.
    for (int mode = 0; mode < 7; ++mode) {
        LeastSquaresProblem problem;
        int calls = 0;
        problem.residual = [&](const Vector& x) -> Vector {
            ++calls;
            if (mode == 0 || (mode == 6 && calls > 1)) {
                DifferentiableVectorMap map;
                map.value = [](const Vector& z) { return Vector::Constant(1, std::log(z(0))); };
                map.jacobian = [](const Vector& z) { return Matrix::Constant(1, 1, 1.0 / z(0)); };
                return evaluate_jacobian(map, Vector::Constant(1, -1.0)).value;
            }
            if (calls > 1) {
                if (mode == 1) {
                    DifferentiableVectorMap map;
                    map.value = [](const Vector&) { return Vector::Ones(1); };
                    map.jacobian = [](const Vector&) { return Matrix::Ones(2, 1); };
                    return evaluate_jacobian(map, x).value;
                }
                if (mode == 2) throw std::invalid_argument("unrelated exception");
                if (mode == 3) throw std::domain_error("user domain exception");
                if (mode == 4) throw 17;
                if (mode == 5) return Vector::Ones(2);
            }
            return Vector::Constant(1, x(0) - 2.0);
        };
        if (mode != 6) problem.jacobian = [](const Vector&) { return Matrix::Ones(1, 1); };
        bool propagated = false;
        try {
            (void)solve_nonlinear_least_squares(problem, Vector::Ones(1));
        } catch (const NonfiniteEvaluation&) {
            propagated = mode == 0 || mode == 6;
        } catch (const std::invalid_argument&) {
            propagated = mode == 1 || mode == 2 || mode == 5;
        } catch (const std::domain_error&) {
            propagated = mode == 3;
        } catch (int value) {
            propagated = mode == 4 && value == 17;
        }
        require(propagated && calls == (mode == 0 ? 1 : 2),
                "Nontrial or unrelated callback exceptions must propagate unchanged");
    }
}

} // namespace

// A portable sign check for these normal-range two-coordinate fixtures.
// Products' FMA residuals are representable; the equal-magnitude leading
// products cancel exactly by Sterbenz, preserving the determinant sign.
bool rls_fixture_psd(const Matrix& q) {
    if(q(0,0)<0.||q(1,1)<0.)return false;
    const double ac=q(0,0)*q(1,1),bb=q(0,1)*q(0,1);
    const double tail=std::fma(q(0,0),q(1,1),-ac)-std::fma(q(0,1),q(0,1),-bb);
    return (ac-bb)+tail>=0.;
}

void test_rls_two_dimensional_psd_replay() {
    Matrix p(2,2);
    p<<0x1.1e946706433b2p-1,0x1.0f16085a59a66p0,
       0x1.0f16085a59a66p0,0x1.006e19b7c08a6p1;
    Vector h(2);h<<-0x1.037756d12ff5ap4,-0x1.0019cdf7f27e6p4;
    RecursiveLeastSquares estimator(Vector::Zero(2),p);
    if(estimator.update(h,0.)!=NumericalStatus::success)throw std::runtime_error("Recoverable 2D posterior rejected");
    // Independently computed exact rational represented-input posterior,
    // rounded once per entry. The old coupled update reports success with
    // a strictly negative represented determinant for this regular-scale case.
    Matrix exact(2,2);
    exact<<0x1.e493d16599c62p-12,0x1.ca611601114b5p-11,
           0x1.ca611601114b5p-11,0x1.b198f24829607p-10;
    // If a platform's ordinary expression already produces a valid PSD
    // rounding, it need not replay or become bit-identical to the exact
    // reference. On the reproduced RED the replay is exact bit-for-bit.
    if(!rls_fixture_psd(estimator.covariance())||!estimator.covariance().isApprox(exact,2e-12)||
       !estimator.parameters().isZero(0.))
        throw std::runtime_error("Recoverable 2D posterior must be PSD and match reference");
    const Matrix recovered=estimator.covariance();
    if(estimator.update(Eigen::Vector2d(0.,0.),100.)!=NumericalStatus::success||estimator.covariance()!=recovered)
        throw std::runtime_error("Recovered covariance survives subsequent zero-information update");
    // Exact posterior is positive, but the independently rounded three
    // covariance coefficients are indefinite. Do not silently floor it.
    p<<0x1.37e9c233089fap-1,0x1.a0f2f8e7618fep-2,
       0x1.a0f2f8e7618fep-2,0x1.d0a665800f76cp-1;
    h<<-0x1.2be6ddb2a2d5fp+29,0x1.5380fdbe84266p+29;
    Vector theta=Eigen::Vector2d(1.,-1.);
    RecursiveLeastSquares unrepresentable(theta,p);
    const auto status=unrepresentable.update(h,1.);
    if(status==NumericalStatus::success) {
        // A platform may happen to produce a PSD ordinary approximation;
        // only an actually indefinite stored result must be refused.
        if(!rls_fixture_psd(unrepresentable.covariance()))
            throw std::runtime_error("Indefinite 2D covariance cannot be committed");
    } else if(status!=NumericalStatus::numerical_failure||unrepresentable.covariance()!=p||
              unrepresentable.parameters()!=theta) {
        throw std::runtime_error("Indefinite rounded exact 2D covariance must fail transactionally");
    }
    // A genuinely semidefinite rounded posterior is not indefinite and
    // continues to be accepted, including a subsequent zero-information row.
    const double corr=0x1.ffffffffffffep-1;
    p<<1.,corr,corr,1.;h<<1e8,-1e8;
    RecursiveLeastSquares semidefinite(Vector::Zero(2),p);
    if(semidefinite.update(h,0.)!=NumericalStatus::success)
        throw std::runtime_error("Valid rounded rank-one posterior rejected");
    const Matrix rank_one=semidefinite.covariance();
    if(!rls_fixture_psd(rank_one)||!rank_one.isApprox(Matrix::Constant(2,2,0x1.fffffffffffffp-1),2e-15)||
       semidefinite.update(Vector::Zero(2),5.)!=NumericalStatus::success||semidefinite.covariance()!=rank_one)
        throw std::runtime_error("Rounded PSD rank-one contract changed");
    // Even a zero-design discount can round an almost collinear covariance
    // to an indefinite matrix; its individually rounded P/lambda is invalid.
    p<<0x1.7a5a57772350ap+0,0x1.2da0ff27e6f34p+0,
       0x1.2da0ff27e6f34p+0,0x1.e0ed36bc2f8b4p-1;
    RecursiveLeastSquares zero_discount(theta,p,0x1.9cd1ca186091dp-1);
    if(zero_discount.update(Vector::Zero(2),1.)!=NumericalStatus::numerical_failure||
       zero_discount.covariance()!=p||zero_discount.parameters()!=theta)
        throw std::runtime_error("Indefinite rounded 2D zero-design discount must fail transactionally");
}

void test_rls_coupled_innovation_cancellation() {
    // All values are finite and the regressors/covariance are ordinary;
    // a rounded dot reduction can erase the small modeled response.
    const Vector h=Vector::Ones(4);
    for(int exponent:{10,27,53}) {
        const double H=std::scalbn(1.,exponent),small=std::scalbn(1.,exponent-53);
        Vector theta(4);theta<<H,-H,small,0.;
        for(double error:{0.,1.}){
            RecursiveLeastSquares r(theta,Matrix::Identity(4,4));
            require(r.update(h,small*(1.+error))==NumericalStatus::success,
                    "Finite coupled RLS innovation replay");
            const Vector expected=theta+Vector::Constant(4,.2*small*error);
            require(r.parameters()==expected,"Coupled RLS retains the actual represented innovation");
            require(r.covariance().isApprox(Matrix::Identity(4,4)-Matrix::Constant(4,4,.2),2e-15),
                    "Exact parameter replay does not change coupled covariance update");
        }
    }
    // A unit-scale rounded product, rather than disparate input magnitudes,
    // can hide a nonzero residual and a correlated small parameter update.
    Matrix P(2,2);P<<1.,.5,.5,1.;
    for(double sign:{1.,-1.}){
        const double t=0x1p-27;
        Vector theta(2),feature(2);theta<<1.-t,0.;feature<<sign*(1.+t),0.;
        RecursiveLeastSquares r(theta,P);
        require(r.update(feature,sign)==NumericalStatus::success&&r.parameters()(1)==0x1p-56,
                "Unit-scale product tail reaches correlated parameter");
    }
    // A finite true innovation can also have an unrepresentable
    // low tail which matters after applying the existing represented gain.
    {
        const double g=1./7.;
        Vector theta(6);theta<<0x1p20,-0x1p20,-0x1p-54,0.,-g,g;
        RecursiveLeastSquares r(theta,Matrix::Identity(6,6));
        require(r.update(Vector::Ones(6),1.)==NumericalStatus::success&&
                r.parameters()(4)==std::scalbn(g,-54),
                "Finite innovation tail survives cancellation of represented gain and prior");
    }
    {
        const double h=0x1p-600;
        Vector theta(2);theta<<h,0.;
        RecursiveLeastSquares r(theta,Matrix::Identity(2,2)*0x1p1000);
        require(r.update(Vector::Constant(2,h),0.)==NumericalStatus::success&&
                r.parameters()(1)==-0x1p-800,
                "Unrounded subnormal predictor product amplified by representable gain");
    }
    // A genuinely unrepresentable updated coordinate must not commit any
    // parameter or covariance state even in the guarded state path.
    const double maximum=std::numeric_limits<double>::max();
    Vector theta(2);theta<<maximum,-maximum;
    RecursiveLeastSquares overflow(theta,Matrix::Identity(2,2));
    require(overflow.update(Vector::Ones(2),maximum)==NumericalStatus::numerical_failure&&
            overflow.parameters()==theta&&overflow.covariance()==Matrix::Identity(2,2),
            "True unrepresentable coupled correction fails transactionally");
    // The unrounded innovation may exceed the finite range while the actual
    // represented-gain update is finite after cancellation.
    theta.setConstant(maximum);
    RecursiveLeastSquares recover(theta,Matrix::Identity(2,2));
    require(recover.update(Vector::Ones(2),-maximum)==NumericalStatus::success&&
            recover.parameters()(0)==std::scalbn(maximum,-54)&&recover.parameters()(1)==recover.parameters()(0),
            "Coupled replay permits finite complete state despite overflowing innovation");
}

int main() {
    test_rls_two_dimensional_psd_replay();
    test_rls_coupled_innovation_cancellation();
    test_batch_and_recursive_least_squares();
    test_plain_scalar_physical_residual();
    test_tall_least_squares_cutoff_and_minimum_norm();
    test_tall_constant_observation_invariance();
    test_weighted_least_squares_range();
    test_physical_weighted_residual_norm();
    test_explicit_rank_cutoff_at_small_scales();
    test_nonlinear_extreme_jacobian_and_gradient();
    test_nonlinear_gradient_cancellation();
    test_nonlinear_gradient_comparison_boundary();
    test_nonlinear_gradient_mixed_exponents();
    test_wide_damped_step_against_batch_reference();
    test_nonlinear_fit();
    test_nonlinear_reduction();
    test_nonlinear_finite_difference_range();
    test_nonlinear_nonuniform_nominal_residual();
    test_typed_nonfinite_trial_interoperability();
    test_box_quadratic();
    test_exact_separable_box_quadratic();
    test_condensed_mpc();
    test_scaled_regression_edges();
    test_rls_overflow_recovery();
    test_independent_rls_information_update();
    test_rls_initial_covariance_validation();
    test_mimo_trajectory_layout();
    test_sampling_and_discretization();
}

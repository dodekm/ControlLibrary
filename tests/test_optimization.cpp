#include <control_library/mpc.hpp>
#include <control_library/optimization.hpp>
#include <control_library/simulation.hpp>

#include "../src/least_squares_detail.hpp"

#include <Eigen/Cholesky>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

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

    NonlinearLeastSquaresOptions options;
    options.difference_step = 1.1e308;
    const LeastSquaresProblem linear{[](const Vector& x) { return one(0.5 * x(0) - 1.); }, {}};
    const auto invalid = solve_nonlinear_least_squares(linear, one(0), options);
    require(invalid.status == NumericalStatus::numerical_failure,
            "An infinite difference width must not produce a zero gradient");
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

} // namespace

int main() {
    test_batch_and_recursive_least_squares();
    test_tall_least_squares_cutoff_and_minimum_norm();
    test_weighted_least_squares_range();
    test_explicit_rank_cutoff_at_small_scales();
    test_nonlinear_extreme_jacobian_and_gradient();
    test_nonlinear_gradient_cancellation();
    test_nonlinear_gradient_comparison_boundary();
    test_nonlinear_gradient_mixed_exponents();
    test_wide_damped_step_against_batch_reference();
    test_nonlinear_fit();
    test_nonlinear_reduction();
    test_box_quadratic();
    test_condensed_mpc();
    test_scaled_regression_edges();
    test_rls_overflow_recovery();
    test_rls_initial_covariance_validation();
    test_mimo_trajectory_layout();
    test_sampling_and_discretization();
}

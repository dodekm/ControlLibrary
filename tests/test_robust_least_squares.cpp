#include <control_library/robust_least_squares.hpp>
#include <control_library/differentiation.hpp>
#include <control_library/ode.hpp>

#include <Eigen/Cholesky>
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

void wide_huber_fit() {
    Matrix design = Matrix::Zero(2, 12);
    design.row(0).head(6).setOnes();
    design.row(1).tail(6).setOnes();
    const Eigen::Vector2d observations(3., -6.);
    const LeastSquaresProblem problem{
        [design, observations](const Vector& x) -> Vector { return design * x - observations; },
        [design](const Vector&) { return design; }};
    RobustLeastSquaresOptions options;
    options.loss = RobustLoss::huber;
    options.huber_delta = 0.3;
    options.estimate_residual_variance = false;
    const auto fit = robust_nonlinear_least_squares(problem, Vector::Zero(12), options);
    Vector expected(12);
    expected.head(6).setConstant(0.5);
    expected.tail(6).setConstant(-1.0);
    require(fit.status == NumericalStatus::success && fit.rank == 2 &&
                fit.solution.isApprox(expected, 1e-8) && fit.objective < 1e-15,
            "Wide Huber solve reaches the symmetric solution and preserves rank diagnostics");
}

void outlier_case() {
    Vector y(6);
    y << 1, 3, 5, 7, 9, 100;
    const LeastSquaresProblem problem{
        [y](const Vector& x) { return (Vector::Constant(6, x(0)) - y).eval(); },
        [](const Vector&) { return Matrix::Ones(6, 1); }};
    const Vector initial = Vector::Zero(1);
    const auto ls = robust_nonlinear_least_squares(problem, initial);
    RobustLeastSquaresOptions options;
    options.loss = RobustLoss::huber;
    options.huber_delta = 3;
    const auto fit = robust_nonlinear_least_squares(problem, initial, options);
    require(ls.status == NumericalStatus::success && fit.status == NumericalStatus::success,
            "Squared and robust means must converge");
    require(std::abs(ls.solution(0) - 125.0 / 6) < 1e-7, "Squared-loss mean");
    require(std::abs(fit.solution(0) - 6) < 1e-7, "Clipped-gradient robust root");
}

void unchanged_residual() {
    // At default gradient tolerance, the old global residual norm hid the
    // nonzero derivative of x-2 behind this exactly inactive observation.
    // Test both losses, analytical and numerical Jacobians, and both row orders.
    for (auto loss : {RobustLoss::squared, RobustLoss::huber}) {
        for (double offset : {1e9, 1e20, 1e150}) {
            for (bool analytical : {false, true}) {
                for (bool reverse : {false, true}) {
                    LeastSquaresProblem problem;
                    problem.residual = [offset, reverse](const Vector& x) -> Vector {
                        return reverse ? Eigen::Vector2d(x(0) - 2.0, offset)
                                       : Eigen::Vector2d(offset, x(0) - 2.0);
                    };
                    if (analytical)
                        problem.jacobian = [reverse](const Vector&) -> Matrix {
                            return reverse ? Eigen::Vector2d(1.0, 0.0)
                                           : Eigen::Vector2d(0.0, 1.0);
                        };
                    RobustLeastSquaresOptions options;
                    options.loss = loss;
                    const auto fit =
                        robust_nonlinear_least_squares(problem, Vector::Zero(1), options);
                    require(fit.status == NumericalStatus::success && fit.iterations > 0 &&
                                std::abs(fit.solution(0) - 2.0) < 1e-8 &&
                                fit.gradient_norm <= options.solver.gradient_tolerance,
                            "Exactly inactive residual must not mask fitted gradient at default tolerance");
                    const double expected = loss == RobustLoss::squared
                                                ? 0.5 * offset * offset
                                                : options.huber_delta *
                                                      (offset - 0.5 * options.huber_delta);
                    require(std::abs(fit.objective - expected) <= 1e-14 * expected,
                            "Report original objective including the unchanged residual");
                }
            }
        }
    }

    // Multiple parameters, with a wholly inactive row and an ordinary,
    // identified active block. The correction must not change its solution.
    const LeastSquaresProblem multiple{
        [](const Vector& x) -> Vector {
            return Eigen::Vector3d(1e130, x(0) - 1.0, 2.0 * x(1) + 3.0);
        },
        [](const Vector&) -> Matrix {
            Matrix j = Matrix::Zero(3, 2);
            j(1, 0) = 1.0;
            j(2, 1) = 2.0;
            return j;
        }};
    const auto fit = robust_nonlinear_least_squares(multiple, Vector::Zero(2));
    require(fit.status == NumericalStatus::success && fit.iterations > 0 &&
                (fit.solution - Eigen::Vector2d(1.0, -1.5)).norm() < 1e-8 &&
                fit.rank == 2,
            "Inactive row does not distort active multivariable convergence");
}

void overflowing_raw_gradient() {
    constexpr double derivative = 0x1p600;
    constexpr double target = 0x1p450;
    constexpr double delta = 0x1p451;
    const LeastSquaresProblem scalar{
        [derivative, target](const Vector& x) -> Vector {
            return Vector::Constant(1, derivative * x(0) - target);
        },
        [derivative](const Vector&) -> Matrix { return Matrix::Constant(1, 1, derivative); }};
    const LeastSquaresProblem mixed_huber{
        [derivative, target, delta](const Vector& x) -> Vector {
            const double fitted = derivative * x(0) - target;
            return Eigen::Vector3d(fitted, fitted + 3.0 * delta, fitted - 3.0 * delta);
        },
        [derivative](const Vector&) -> Matrix { return Matrix::Constant(3, 1, derivative); }};

    for (const auto loss : {RobustLoss::squared, RobustLoss::huber}) {
        RobustLeastSquaresOptions options;
        options.loss = loss;
        options.huber_delta = delta;
        const auto& problem = loss == RobustLoss::squared ? scalar : mixed_huber;
        const auto fit = robust_nonlinear_least_squares(problem, Vector::Zero(1), options);
        require(fit.status == NumericalStatus::success && fit.iterations > 0 &&
                    std::abs(std::ldexp(fit.solution(0), 150) - 1.0) < 1e-7 &&
                    fit.gradient_norm <= options.solver.gradient_tolerance,
                "Column and residual scaling recover a fit whose raw gradient overflows");
        if (loss == RobustLoss::squared) {
            require(fit.objective <= 0x1p899 * 1e-15,
                    "The squared-loss fit lowers the physical objective");
        } else {
            const double expected = 5.0 * delta * delta;
            require(std::abs(fit.objective / expected - 1.0) < 1e-14,
                    "The clipped Huber pair leaves the expected finite physical loss");
            const Vector optimum = Vector::Constant(1, 0x1p-150);
            const auto stationary = robust_nonlinear_least_squares(problem, optimum, options);
            require(stationary.status == NumericalStatus::success && stationary.iterations == 0 &&
                        stationary.solution(0) == optimum(0) &&
                        stationary.objective == expected &&
                        stationary.gradient_norm <= options.solver.gradient_tolerance,
                    "An exact stationary Huber pair can have opposing overflowing raw products");
        }
    }

    const Vector too_large = Vector::Constant(1, 0x1p-87);
    const auto rejected = robust_nonlinear_least_squares(scalar, too_large);
    require(rejected.status == NumericalStatus::numerical_failure && rejected.iterations == 0 &&
                rejected.solution(0) == too_large(0) && std::isinf(rejected.objective),
            "An unrepresentable physical loss preserves the initial point on failure");
}

void representable_half_squared_loss() {
    const LeastSquaresProblem constant{
        [](const Vector&) { return Vector::Constant(1, 0x1p512); },
        [](const Vector&) { return Matrix::Zero(1, 1); }};
    const auto fit = robust_nonlinear_least_squares(constant, Vector::Zero(1));
    require(fit.status == NumericalStatus::success && fit.iterations == 0 &&
                fit.solution.isZero(0.0) && fit.objective == 0x1p1023,
            "A squared norm can overflow before halving even when the loss is representable");
}

void overflowing_column_norm() {
    constexpr double entry = 0x1p1023;
    constexpr double expected = -0x1p-1023;
    const LeastSquaresProblem scalar{
        [entry](const Vector& x) -> Vector { return Vector::Constant(4, 1.0 + entry * x(0)); },
        [entry](const Vector&) -> Matrix { return Matrix::Constant(4, 1, entry); }};
    RobustLeastSquaresOptions options;
    options.solver.gradient_tolerance = 1e-16;
    options.estimate_residual_variance = false;
    const auto fit = robust_nonlinear_least_squares(scalar, Vector::Zero(1), options);
    require(fit.status == NumericalStatus::success && fit.iterations > 0 &&
                fit.solution(0) == expected && fit.objective == 0.0 &&
                fit.gradient_norm == 0.0,
            "An overflowing weighted column norm still admits the exact subnormal solution");
    require(fit.rank == 1 && fit.condition_estimate == 1.0 &&
                fit.parameter_covariance(0, 0) == 0.0 && fit.standard_errors(0) == 0x1p-1024,
            "Normalizing the SVD preserves rank and a subnormal standard error");

    const LeastSquaresProblem with_zero_column{
        scalar.residual,
        [entry](const Vector&) -> Matrix {
            Matrix jacobian = Matrix::Zero(4, 2);
            jacobian.col(0).setConstant(entry);
            return jacobian;
        }};
    const Vector initial = (Vector(2) << expected, 3.0).finished();
    const auto stationary = robust_nonlinear_least_squares(with_zero_column, initial, options);
    require(stationary.status == NumericalStatus::success && stationary.iterations == 0 &&
                stationary.solution == initial && stationary.rank == 1 &&
                stationary.standard_errors(0) == 0x1p-1024 &&
                std::isinf(stationary.standard_errors(1)),
            "A zero column remains unidentifiable without hiding the scaled column");

    const double other_entry = 0x1p1021;
    Matrix design = Matrix::Constant(4, 2, entry);
    design.col(1) << other_entry, -other_entry, other_entry, -other_entry;
    const LeastSquaresProblem coupled{
        [design](const Vector& x) -> Vector { return (Vector::Ones(4) + design * x).eval(); },
        [design](const Vector&) { return design; }};
    const auto orthogonal =
        robust_nonlinear_least_squares(coupled, (Vector(2) << expected, 0.0).finished(), options);
    require(orthogonal.status == NumericalStatus::success && orthogonal.iterations == 0 &&
                orthogonal.rank == 2 && std::abs(orthogonal.condition_estimate - 4.0) < 1e-12 &&
                std::abs(std::ldexp(orthogonal.standard_errors(0), 1024) - 1.0) < 1e-12 &&
                std::abs(std::ldexp(orthogonal.standard_errors(1), 1022) - 1.0) < 1e-12,
            "Rank, condition and errors use original weighted columns rather than equilibrated ones");
}

void huber_weight_below_ratio_range() {
    constexpr double scale = 0x1p1023;
    const LeastSquaresProblem scalar{
        [scale](const Vector& x) -> Vector { return Vector::Constant(1, scale * (x(0) + 1.0)); },
        [scale](const Vector&) -> Matrix { return Matrix::Constant(1, 1, scale); }};
    RobustLeastSquaresOptions options;
    options.loss = RobustLoss::huber;
    options.huber_delta = std::numeric_limits<double>::denorm_min();
    options.estimate_residual_variance = false;
    const auto fit = robust_nonlinear_least_squares(scalar, Vector::Zero(1), options);
    require(fit.status == NumericalStatus::success && fit.iterations > 0 && fit.rank == 1 &&
                fit.solution(0) == -1.0 && fit.objective == 0.0 && fit.gradient_norm == 0.0,
            "The square root of an underflowing Huber ratio still preserves the informative row");
}

void huber_reduction_below_value_range() {
    constexpr double derivative = 0x1p1023;
    for (double offset : {-1.0, 1.0}) {
        const LeastSquaresProblem scalar{
            [derivative, offset](const Vector& x) -> Vector {
                return Vector::Constant(1, offset + derivative * x(0));
            },
            [derivative](const Vector&) -> Matrix { return Matrix::Constant(1, 1, derivative); }};
        RobustLeastSquaresOptions options;
        options.loss = RobustLoss::huber;
        options.huber_delta = std::numeric_limits<double>::denorm_min();
        const auto result = robust_nonlinear_least_squares(scalar, Vector::Zero(1), options);
        require(result.status == NumericalStatus::success && result.iterations > 1 &&
                    result.rank == 1 && result.solution(0) == -offset * 0x1p-1023 &&
                    result.objective == 0.0 && result.gradient_norm == 0.0,
                "A positive Huber reduction smaller than binary64's range still advances the fit");
    }
}

void rank_and_parameter_units() {
    Matrix design(3, 2);
    design << 1e-6, 0, 0, 1e6, 1e-6, 1e6;
    const Vector expected = (Vector(2) << 2e6, -3e-6).finished();
    const Vector response = design * expected;
    const LeastSquaresProblem problem{
        [&](const Vector& x) { return (design * x - response).eval(); },
        [&](const Vector&) { return design; }};
    RobustLeastSquaresOptions options;
    options.estimate_residual_variance = false;
    options.parameter_scale = (Vector(2) << 1e6, 1e-6).finished();
    const auto fit = robust_nonlinear_least_squares(problem, Vector::Zero(2), options);
    require(fit.status == NumericalStatus::success && fit.rank == 2, "Rank-aware scaled fit");
    require((fit.solution.cwiseQuotient(expected) - Vector::Ones(2)).norm() < 1e-8,
            "Physical parameter estimate");
    require(std::abs(fit.parameter_covariance(0, 0) / 1e12 - 2.0 / 3) < 1e-10,
            "Covariance returns to physical units");
    require(std::abs(fit.parameter_covariance(1, 1) / 1e-12 - 2.0 / 3) < 1e-10,
            "Second variance returns to physical units");

    const LeastSquaresProblem deficient{
        [](const Vector& x) { return Vector::Constant(2, x.sum() - 3); },
        [](const Vector&) { return Matrix::Ones(2, 2); }};
    const auto ambiguous = robust_nonlinear_least_squares(deficient, Vector::Zero(2));
    require(ambiguous.status == NumericalStatus::success && ambiguous.rank == 1,
            "Identifiable sum with two unidentifiable parameters");
    require(std::isinf(ambiguous.standard_errors(0)) && std::isinf(ambiguous.standard_errors(1)),
            "Nullspace uncertainty");

    options.solver.gradient_tolerance = 1e-14;
    options.solver.step_tolerance = 10;
    options.solver.max_iterations = 1;
    const auto partial = robust_nonlinear_least_squares(problem, Vector::Zero(2), options);
    require(partial.status == NumericalStatus::max_iterations && partial.gradient_norm > 1e-14,
            "Small step cannot hide a nonstationary solution");
}

void invariant_scale_and_physical_nullspace() {
    const LeastSquaresProblem scalar{[](const Vector& x) { return Vector::Constant(1, x(0) - 1); },
                                     [](const Vector&) { return Matrix::Ones(1, 1); }};
    for (bool residual_scale : {false, true}) {
        RobustLeastSquaresOptions options;
        if (residual_scale) {
            options.scale = Vector::Constant(1, 1e6);
        } else {
            options.parameter_scale = Vector::Constant(1, 1e-12);
        }
        const auto fit = robust_nonlinear_least_squares(scalar, Vector::Zero(1), options);
        require(fit.status == NumericalStatus::success && std::abs(fit.solution(0) - 1) < 1e-8,
                "Units must not manufacture a stationary initial point");
    }
    const LeastSquaresProblem sum{[](const Vector& x) { return Vector::Constant(1, x.sum()); },
                                  [](const Vector&) { return Matrix::Ones(1, 2); }};
    RobustLeastSquaresOptions options;
    options.parameter_scale = (Vector(2) << 1, 1e12).finished();
    options.estimate_residual_variance = false;
    const auto fit = robust_nonlinear_least_squares(sum, Vector::Zero(2), options);
    require(fit.rank == 1 && std::isinf(fit.standard_errors(0)) &&
                std::isinf(fit.standard_errors(1)),
            "Uncertainty must use the nullspace in physical coordinates");
}

void consistent_scaled_physical_parameters() {
    struct ScaleCase {
        double initial;
        double scale;
        double sensitivity;
        bool analytic_only;
    };
    // These coordinates do not round-trip exactly through x/scale and scale*z.
    // Include ordinary rounding, underflow of the scaled coordinate, and
    // overflow of the reconstructed physical product despite a finite z.
    const std::vector<ScaleCase> cases{
        {0.1, 2.9, 1e16, false},
        {-0.1, 2.9, 1e16, false},
        {std::numeric_limits<double>::denorm_min(), 2.0, 1.0, false},
        {std::numeric_limits<double>::min(), 0x1p100, 1.0, false},
        {std::numeric_limits<double>::max(), 3.0, 0x1p-1023, true},
        {-std::numeric_limits<double>::max(), 1.3, 0x1p-1023, true}};
    for (const auto& test : cases) {
        for (bool analytical : {true, false}) {
            if (test.analytic_only && !analytical) {
                continue; // An upper probe at max() need not be representable.
            }
            std::vector<double> residual_points, jacobian_points;
            LeastSquaresProblem problem{
                [&](const Vector& x) -> Vector {
                    residual_points.push_back(x(0));
                    return Vector::Constant(1, test.sensitivity * (x(0) - test.initial));
                }, {}};
            if (analytical) {
                problem.jacobian = [&](const Vector& x) -> Matrix {
                    jacobian_points.push_back(x(0));
                    return Matrix::Constant(1, 1, test.sensitivity);
                };
            }
            RobustLeastSquaresOptions options;
            options.parameter_scale = Vector::Constant(1, test.scale);
            options.estimate_residual_variance = false;
            const auto result =
                robust_nonlinear_least_squares(problem, Vector::Constant(1, test.initial),
                                              options);
            require(result.status == NumericalStatus::success && result.iterations == 0 &&
                        result.solution(0) == test.initial && result.objective == 0.0 &&
                        result.gradient_norm == 0.0,
                    "An exact physical optimum survives scaled-coordinate roundoff");
            require(residual_points.front() == test.initial,
                    "The initial residual must be evaluated at the supplied physical point");
            if (analytical) {
                require(jacobian_points == std::vector<double>{test.initial},
                        "The analytical Jacobian uses the same physical point as the residual");
            } else {
                const double z = test.initial / test.scale;
                const double offset = test.scale * z == test.initial
                                          ? 0.0 : std::fma(-test.scale, z, test.initial);
                const double step = options.solver.difference_step * std::max(1.0, std::abs(z));
                double left = z - step, right = z + step;
                if (left == z)
                    left = std::nextafter(z, -std::numeric_limits<double>::infinity());
                if (right == z)
                    right = std::nextafter(z, std::numeric_limits<double>::infinity());
                const auto physical = [&](double q) {
                    return offset == 0.0 ? test.scale * q : std::fma(test.scale, q, offset);
                };
                require(residual_points == std::vector<double>{test.initial, physical(left), physical(right)},
                        "The numerical Jacobian reuses the initial physical value and exact probe mapping");
            }
        }
    }

    // After an accepted step, recompute the loss independently at the reported
    // physical point, including when terminating before convergence.
    for (bool analytical : {true, false}) {
        std::vector<double> residual_points, jacobian_points;
        const auto residual = [](double x) { return 16.0 * (x - 0.4); };
        LeastSquaresProblem problem{
            [&](const Vector& x) -> Vector {
                residual_points.push_back(x(0));
                return Vector::Constant(1, residual(x(0)));
            }, {}};
        if (analytical) {
            problem.jacobian = [&](const Vector& x) -> Matrix {
                jacobian_points.push_back(x(0));
                return Matrix::Constant(1, 1, 16.0);
            };
        }
        RobustLeastSquaresOptions options;
        options.parameter_scale = Vector::Constant(1, 2.9);
        options.solver.max_iterations = 1;
        const auto partial = robust_nonlinear_least_squares(problem, Vector::Constant(1, 0.1),
                                                             options);
        const double r = residual(partial.solution(0));
        require(partial.status == NumericalStatus::max_iterations && partial.iterations == 1 &&
                    partial.solution(0) != 0.1 && partial.objective == 0.5 * (r * r) &&
                    partial.objective < 0.5 * std::pow(residual(0.1), 2),
                "The reported loss and physical accepted iterate are consistent");
        for (double point : jacobian_points) {
            require(std::find(residual_points.begin(), residual_points.end(), point) !=
                        residual_points.end(),
                    "Each analytical Jacobian uses a point where its residual was evaluated");
        }

        options.solver.max_iterations = 150;
        const auto complete = robust_nonlinear_least_squares(problem, Vector::Constant(1, 0.1),
                                                              options);
        require(complete.status == NumericalStatus::success &&
                    std::abs(complete.solution(0) - 0.4) < 1e-8,
                "The corrected affine coordinates retain the known nonstationary linear fit");
    }
}

void rejected_trial_reuses_robust_linearization() {
    const auto residual = [](double x) { return x * x - 1.0; };
    for (auto loss : {RobustLoss::squared, RobustLoss::huber}) {
        for (bool analytical : {true, false}) {
            int residual_calls = 0;
            std::vector<double> jacobian_points;
            LeastSquaresProblem problem{
                [&](const Vector& x) -> Vector {
                    ++residual_calls;
                    return Vector::Constant(1, residual(x(0)));
                }, {}};
            if (analytical) {
                problem.jacobian = [&](const Vector& x) -> Matrix {
                    jacobian_points.push_back(x(0));
                    return Matrix::Constant(1, 1, 2.0 * x(0));
                };
            }
            RobustLeastSquaresOptions options;
            options.loss = loss;
            options.huber_delta = 0.1;
            options.estimate_residual_variance = false;
            const auto expected_loss = [&](double x) {
                const double r = std::abs(residual(x));
                return loss == RobustLoss::huber && r > options.huber_delta
                           ? options.huber_delta * (r - 0.5 * options.huber_delta)
                           : 0.5 * r * r;
            };
            const auto check_uncertainty = [&](const RobustLeastSquaresResult& result) {
                const double x = result.solution(0);
                const double r = std::abs(residual(x));
                const double weight = loss == RobustLoss::huber && r > options.huber_delta
                                          ? std::sqrt(options.huber_delta / r)
                                          : 1.0;
                const double expected_error = 1.0 / (2.0 * std::abs(x) * weight);
                require(result.rank == 1 && result.standard_errors.size() == 1 &&
                            std::abs(result.standard_errors(0) / expected_error - 1.0) < 1e-8 &&
                            std::abs(result.parameter_covariance(0, 0) /
                                         (expected_error * expected_error) - 1.0) < 2e-8,
                        "Uncertainty uses derivatives and robust weights at the returned point");
                require(std::abs(result.objective - expected_loss(x)) < 1e-14,
                        "The reported objective belongs to the last accepted point");
            };

            // Starting very close to the zero slope generates a huge rejected
            // trial. At the one-attempt limit the accepted point is unchanged.
            options.solver.max_iterations = 1;
            const auto rejected =
                robust_nonlinear_least_squares(problem, Vector::Constant(1, 0.01), options);
            require(rejected.status == NumericalStatus::max_iterations && rejected.iterations == 1 &&
                        rejected.solution(0) == 0.01 &&
                        std::abs(rejected.gradient_norm - 1.0) < 1e-14,
                    "A rejected trial retains the original point and attempt budget");
            check_uncertainty(rejected);
            require(analytical ? (residual_calls == 2 && jacobian_points == std::vector<double>{0.01})
                               : residual_calls == 4,
                    "A rejected trial reuses the nominal residual and does not repeat the physical linearization");

            // In contrast, an accepted trial (and potentially changed Huber
            // weights) must invalidate the cache before final diagnostics.
            residual_calls = 0;
            jacobian_points.clear();
            const auto accepted =
                robust_nonlinear_least_squares(problem, Vector::Constant(1, 0.8), options);
            require(accepted.status == NumericalStatus::max_iterations && accepted.iterations == 1 &&
                        accepted.solution(0) != 0.8 && accepted.objective < expected_loss(0.8),
                    "An accepted trial preserves the original one-attempt budget");
            check_uncertainty(accepted);
            require(analytical ? (residual_calls == 2 && jacobian_points.size() == 2 &&
                                   jacobian_points.back() == accepted.solution(0))
                               : residual_calls == 6,
                    "An accepted iteration refreshes its final Jacobian without a duplicate residual");

            // The complete solve includes multiple damping retries and
            // accepted steps. Keep the final point, rank and loss accurate.
            residual_calls = 0;
            jacobian_points.clear();
            options.solver.max_iterations = 150;
            const auto fit =
                robust_nonlinear_least_squares(problem, Vector::Constant(1, 0.01), options);
            require(fit.status == NumericalStatus::success && fit.iterations > 1 &&
                        std::abs(fit.solution(0) - 1.0) < 1e-8 && fit.objective < 1e-15,
                    "Caching rejected nonlinear trials preserves the converged root");
            check_uncertainty(fit);
            if (analytical) {
                require(jacobian_points.back() == fit.solution(0) &&
                            jacobian_points.size() < static_cast<std::size_t>(fit.iterations + 1) &&
                            residual_calls == fit.iterations + 1,
                        "Analytic linearizations are reduced without changing attempted trials");
                for (std::size_t k = 1; k < jacobian_points.size(); ++k) {
                    require(jacobian_points[k] != jacobian_points[k - 1],
                            "Repeated rejected evaluations need no duplicate Jacobian");
                }
            } else {
                // Initial residual, one trial residual per attempt, and two
                // probes for each one-dimensional central Jacobian. Every
                // accepted nominal residual is already available.
                const int derivative_calls = residual_calls - 1 - fit.iterations;
                require(derivative_calls > 0 && derivative_calls % 2 == 0 &&
                            derivative_calls / 2 < fit.iterations + 1,
                        "Numerical linearizations are reduced on rejected trials");
            }
        }
    }
}

void cached_numerical_residual_paths() {
    // Unequal rounded probes require the actual nominal residual to recover
    // this exact quadratic extremum. It must not be evaluated again or lost
    // when the optimizer has already accepted the point.
    for (double center : {1.0, -1.0}) {
        for (auto loss : {RobustLoss::squared, RobustLoss::huber}) {
            std::vector<double> points;
            const LeastSquaresProblem problem{
                [&](const Vector& x) {
                    points.push_back(x(0));
                    const double z = x(0) - center;
                    return Vector::Constant(1, 1.0 + 0x1p106 * z * z);
                }, {}};
            RobustLeastSquaresOptions options;
            options.loss = loss;
            options.huber_delta = 0.1;
            options.estimate_residual_variance = false;
            options.solver.difference_step = 0x1p-60;
            const auto result = robust_nonlinear_least_squares(problem, Vector::Constant(1, center), options);
            require(result.status == NumericalStatus::success && result.iterations == 0 &&
                        result.solution(0) == center && result.gradient_norm == 0.0 && result.rank == 0 &&
                        result.parameter_covariance(0, 0) == 0.0 && std::isinf(result.standard_errors(0)),
                    "Cached nominal residual retains the guarded exact asymmetric quadratic derivative");
            require(points == std::vector<double>{center,
                        std::nextafter(center, -std::numeric_limits<double>::infinity()),
                        std::nextafter(center, std::numeric_limits<double>::infinity())},
                    "Robust numerical Jacobian requires only the actual two probes at the accepted point");
        }
    }

    // A real dynamic residual requires integration for each physical
    // parameter. Its closed-form planted trajectory provides an independent
    // reference, while the callback trace proves that cached accepted points
    // remain the physical points used by the numerical Jacobian.
    TimedOdeOptions ode;
    ode.absolute_tolerance = 1e-12;
    ode.relative_tolerance = 1e-11;
    ode.initial_step = ode.maximum_step = 0.03125;
    ode.minimum_step = 0.0;
    for (int k = 1; k < 16; ++k)
        ode.requested_times.push_back(k * 0.125);
    std::vector<double> points;
    LeastSquaresProblem problem{
        [&](const Vector& x) {
            points.push_back(x(0));
            const double parameter = x(0);
            const TimedRhs decay = [parameter](double, const Vector& y) -> Vector {
                return -parameter * y;
            };
            const auto result = integrate_dormand_prince(decay, Vector::Ones(1), 0.0, 2.0, ode);
            require(result.complete(), "Dynamic residual integration must complete");
            Vector residual(16);
            for (int k = 1; k <= 16; ++k) {
                const double t = k * 0.125;
                const auto found = std::find(result.times.begin(), result.times.end(), t);
                require(found != result.times.end(), "Dynamic residual preserves requested samples");
                residual(k - 1) = result.states[found - result.times.begin()](0) - std::exp(-0.7 * t);
            }
            return residual;
        }, {}};
    RobustLeastSquaresOptions options;
    options.loss = RobustLoss::huber;
    options.huber_delta = 0.1;
    options.parameter_scale = Vector::Constant(1, 2.9);
    options.estimate_residual_variance = false;
    const auto numerical = robust_nonlinear_least_squares(problem, Vector::Constant(1, 0.4), options);
    const auto numerical_points = points;
    points.clear();
    problem.jacobian = [](const Vector& x) {
        Matrix jacobian(16, 1);
        for (int k = 1; k <= 16; ++k) {
            const double t = k * 0.125;
            jacobian(k - 1, 0) = -t * std::exp(-x(0) * t);
        }
        return jacobian;
    };
    const auto analytic = robust_nonlinear_least_squares(problem, Vector::Constant(1, 0.4), options);
    double information = 0.0;
    for (int k = 1; k <= 16; ++k) {
        const double t = k * 0.125;
        information += std::pow(t * std::exp(-0.7 * t), 2);
    }
    require(numerical.status == NumericalStatus::success && analytic.status == NumericalStatus::success &&
                numerical.rank == 1 && analytic.rank == 1 && std::abs(numerical.solution(0) - 0.7) < 1e-8 &&
                std::abs(numerical.solution(0) - analytic.solution(0)) < 1e-8 &&
                numerical.objective < 1e-15 && analytic.objective < 1e-15 &&
                std::abs(numerical.parameter_covariance(0, 0) * information - 1.0) < 1e-7 &&
                std::abs(numerical.standard_errors(0) / analytic.standard_errors(0) - 1.0) < 1e-7,
            "Numerical and analytic dynamic residual fit agree in physical solution and uncertainty");
    require(numerical_points.size() == 3 * static_cast<std::size_t>(numerical.iterations + 1) &&
                points.size() == static_cast<std::size_t>(analytic.iterations + 1) &&
                numerical_points.front() == 0.4 && numerical_points[numerical_points.size() - 3] == numerical.solution(0),
            "Dynamic numerical fit needs one accepted value and two probes per linearization, not a second integration");
    for (std::size_t i = 0; i < numerical_points.size(); i += 3)
        require(numerical_points[i + 1] < numerical_points[i] && numerical_points[i + 2] > numerical_points[i],
                "Dynamic finite differences retain the physical accepted point and probe order");
}

void scaled_huber_jacobian_paths() {
    constexpr Eigen::Index parameters = 3;
    constexpr Eigen::Index rows = 15;
    Matrix design = Matrix::Zero(rows, parameters);
    Vector targets(rows);
    Vector residual_scales(rows);
    const Vector parameter_scales = (Vector(parameters) << 0.1, 1.0, 10.0).finished();
    const Vector expected = (Vector(parameters) << 2.0, -3.0, 0.4).finished();
    Eigen::Index row = 0;
    double expected_objective = 0.0;
    for (Eigen::Index parameter = 0; parameter < parameters; ++parameter) {
        const double coefficient = 1.0 / parameter_scales(parameter);
        const double prediction = coefficient * expected(parameter);
        for (Eigen::Index pair = 0; pair < 2; ++pair) {
            const double noise = pair == 0 ? 0.01 : 0.02;
            const double scale = pair == 0 ? 0.5 + 0.2 * parameter : 1.5 + 0.3 * parameter;
            const double normalized_noise = noise / scale;
            for (double sign : {-1.0, 1.0}) {
                design(row, parameter) = coefficient;
                targets(row) = prediction + sign * noise;
                residual_scales(row) = scale;
                ++row;
            }
            expected_objective += normalized_noise * normalized_noise;
        }
    }
    const double outlier_values[] = {2.0, 3.0, 4.0};
    const double outlier_scales[] = {1.2, 0.8, 1.5};
    for (Eigen::Index outlier = 0; outlier < parameters; ++outlier) {
        targets(row) = -outlier_values[outlier];
        residual_scales(row) = outlier_scales[outlier];
        const double magnitude = outlier_values[outlier] / outlier_scales[outlier];
        expected_objective += 0.1 * (magnitude - 0.05);
        ++row;
    }
    require(row == rows, "Scaled robust least-squares fixture dimensions");

    const LeastSquaresProblem analytic{
        [design, targets](const Vector& x) { return (design * x - targets).eval(); },
        [design](const Vector&) { return design; }};
    const LeastSquaresProblem numerical{
        [design, targets](const Vector& x) { return (design * x - targets).eval(); }, {}};
    RobustLeastSquaresOptions scaled_options;
    scaled_options.loss = RobustLoss::huber;
    scaled_options.huber_delta = 0.1;
    scaled_options.parameter_scale = parameter_scales;
    scaled_options.scale = residual_scales;
    scaled_options.estimate_residual_variance = false;
    const Vector initial = expected + 0.2 * parameter_scales;
    const auto scaled = robust_nonlinear_least_squares(analytic, initial, scaled_options);

    RobustLeastSquaresOptions covariance_options = scaled_options;
    covariance_options.scale.resize(0);
    covariance_options.covariance = residual_scales.array().square().matrix().asDiagonal();
    const auto covariance = robust_nonlinear_least_squares(analytic, initial, covariance_options);

    RobustLeastSquaresOptions finite_difference_options = scaled_options;
    finite_difference_options.solver.gradient_tolerance = 1e-10;
    const auto finite_difference =
        robust_nonlinear_least_squares(numerical, initial, finite_difference_options);

    for (const auto* fit : {&scaled, &covariance}) {
        require(fit->status == NumericalStatus::success && fit->rank == parameters,
                "Scaled Huber fit must converge with full rank");
        require((fit->solution - expected).stableNorm() < 2e-8,
                "Scaled Huber solution must match the planted parameters");
        require(std::abs(fit->objective - expected_objective) < 2e-10,
                "Scaled Huber objective must match the independent reference");
        require(fit->parameter_covariance.allFinite() &&
                    (fit->parameter_covariance - fit->parameter_covariance.transpose()).norm() <
                        1e-12,
                "Scaled Huber covariance must be finite and symmetric");
    }
    require((scaled.solution - covariance.solution).norm() < 2e-10 &&
                std::abs(scaled.objective - covariance.objective) < 2e-12,
            "Diagonal covariance and residual scales must produce equivalent fits");
    require(finite_difference.status == NumericalStatus::success &&
                (finite_difference.solution - expected).stableNorm() < 2e-6 &&
                std::abs(finite_difference.objective - expected_objective) < 2e-8,
            "Finite-difference and analytic scaled Huber fits must agree");
}

void correlated_covariance_whitening() {
    constexpr Eigen::Index rows = 8;
    constexpr Eigen::Index parameters = 2;
    Matrix design(rows, parameters);
    design << 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0, -1.0, 2.0, 0.5, 1.5, -0.5, -2.0,
        3.0, 0.5;
    const Vector planted = (Vector(parameters) << 1.25, -0.75).finished();
    Vector observations = design * planted;
    observations += (Vector(rows) << 0.01, -0.02, 0.015, 0.005, -0.012, 0.02, -0.01, 0.007)
                        .finished();

    Matrix lower = Matrix::Zero(rows, rows);
    for (Eigen::Index i = 0; i < rows; ++i) {
        lower(i, i) = 0.8 + 0.1 * static_cast<double>(i);
        if (i > 0) {
            lower(i, i - 1) = 0.12;
        }
        if (i > 1) {
            lower(i, i - 2) = -0.04;
        }
    }
    const Matrix covariance = lower * lower.transpose();
    const Eigen::LLT<Matrix> reference_factor(covariance);
    require(reference_factor.info() == Eigen::Success,
            "Reference covariance must be positive definite");
    const Matrix whitened_design = reference_factor.matrixL().solve(design);
    const Vector whitened_observations = reference_factor.matrixL().solve(observations);
    const Matrix normal = whitened_design.transpose() * whitened_design;
    const Vector expected =
        normal.ldlt().solve(whitened_design.transpose() * whitened_observations);
    const Vector expected_residual = whitened_design * expected - whitened_observations;
    const double expected_objective = 0.5 * expected_residual.squaredNorm();

    const LeastSquaresProblem problem{
        [design, observations](const Vector& x) { return (design * x - observations).eval(); },
        [design](const Vector&) { return design; }};
    RobustLeastSquaresOptions options;
    options.covariance = covariance;
    options.parameter_scale = (Vector(parameters) << 0.1, 10.0).finished();
    options.estimate_residual_variance = false;
    const auto fit = robust_nonlinear_least_squares(problem, Vector::Zero(parameters), options);
    require(fit.status == NumericalStatus::success && fit.rank == parameters,
            "Correlated GLS whitening must converge with full rank");
    require((fit.solution - expected).stableNorm() < 2e-9,
            "Correlated GLS result must match independently whitened normal equations");
    require(std::abs(fit.objective - expected_objective) < 2e-12,
            "Correlated GLS objective must match independent whitening");
    LeastSquaresProblem numerical_problem = problem;
    numerical_problem.jacobian = {};
    const auto numerical_fit = robust_nonlinear_least_squares(numerical_problem, Vector::Zero(parameters), options);
    require(numerical_fit.status == NumericalStatus::success && numerical_fit.rank == parameters &&
                (numerical_fit.solution - expected).stableNorm() < 2e-8 &&
                std::abs(numerical_fit.objective - expected_objective) < 2e-12 &&
                numerical_fit.parameter_covariance.isApprox(fit.parameter_covariance, 1e-8) &&
                numerical_fit.standard_errors.isApprox(fit.standard_errors, 1e-8),
            "Cached numerical whitening retains the independently computed GLS result and covariance");
}

void extreme_whitening_scales() {
    // Reciprocals of a legal subnormal positive standard deviation can
    // overflow even when every actual whitened datum is ordinary.
    constexpr double sigma = 0x1p-1024;
    for (bool analytical : {false, true}) {
        for (auto loss : {RobustLoss::squared, RobustLoss::huber}) {
            LeastSquaresProblem problem;
            problem.residual = [sigma](const Vector& x) -> Vector {
                return Vector::Constant(1, sigma * (x(0) - 2.0));
            };
            if (analytical)
                problem.jacobian = [sigma](const Vector&) -> Matrix {
                    return Matrix::Constant(1, 1, sigma);
                };
            RobustLeastSquaresOptions options;
            options.scale = Vector::Constant(1, sigma);
            options.loss = loss;
            options.estimate_residual_variance = false;
            const auto fit = robust_nonlinear_least_squares(problem, Vector::Zero(1), options);
            require(fit.status == NumericalStatus::success && fit.iterations > 0 &&
                        std::abs(fit.solution(0) - 2.0) < 1e-8 && fit.rank == 1 &&
                        std::abs(fit.standard_errors(0) - 1.0) < 2e-7,
                    "Representable observation whitening with subnormal positive sigma");
        }
    }

    struct Case {
        int derivative_exp, sigma_exp, scale_exp, target_exp;
        int expected_parameter_exp;
    };
    // These have respectively overflowing intermediate whitened J,
    // underflowing intermediate whitened J, overflowing combined multiplier,
    // and underflowing combined multiplier. The actual optimizer-coordinate
    // analytical Jacobian and physical optimum are finite in every case.
    for (const Case c : {Case{550, -500, -500, 0, -550},
                         Case{-600, 600, 1000, 400, 1000},
                         Case{-600, -600, 600, -100, 500},
                         Case{600, 600, -600, 400, -200}}) {
        const double derivative = std::ldexp(1.0, c.derivative_exp);
        const double target = std::ldexp(1.0, c.target_exp);
        const LeastSquaresProblem problem{
            [derivative, target](const Vector& x) -> Vector {
                return Vector::Constant(1, derivative * x(0) - target);
            },
            [derivative](const Vector&) -> Matrix { return Matrix::Constant(1, 1, derivative); }};
        RobustLeastSquaresOptions options;
        options.scale = Vector::Constant(1, std::ldexp(1.0, c.sigma_exp));
        options.parameter_scale = Vector::Constant(1, std::ldexp(1.0, c.scale_exp));
        options.estimate_residual_variance = false;
        const auto fit = robust_nonlinear_least_squares(problem, Vector::Zero(1), options);
        require(fit.status == NumericalStatus::success && fit.iterations > 0 && fit.rank == 1 &&
                    std::abs(std::ldexp(fit.solution(0), -c.expected_parameter_exp) - 1.0) < 2e-8,
                "Combined analytical row-column scaling preserves representable exact solution");
        if (c.derivative_exp == 550)
            require(fit.standard_errors(0) == 0x1p-1050,
                    "Physical standard error remains representable despite overflowing whitened derivative");
        if (c.derivative_exp == -600 && c.sigma_exp == -600)
            require(std::abs(fit.standard_errors(0) - 1.0) < 1e-13,
                    "Restored covariance from overflowing combined multiplier");
    }
}

void mixed_covariance_units() {
    constexpr double large = 0x1p300, small = 0x1p-300;
    const LeastSquaresProblem problem{
        [large, small](const Vector& x) -> Vector {
            return Eigen::Vector3d(large * (x(0) - 1.0), small * (x(0) - 2.0),
                                   small * (x(0) - 4.0));
        },
        [large, small](const Vector&) -> Matrix { return Eigen::Vector3d(large, small, small); }};
    RobustLeastSquaresOptions options;
    options.estimate_residual_variance = false;
    options.covariance = Eigen::Vector3d(large * large, small * small, small * small).asDiagonal();
    options.covariance(1, 2) = options.covariance(2, 1) = 0.5 * small * small;
    const double center = 15.0 / 7.0;
    const double a = center - 2.0, b = center - 4.0;
    const double objective = 0.5 * ((center - 1.0) * (center - 1.0) +
                                    (a * a - a * b + b * b) / 0.75);
    for (bool analytical : {false, true}) {
        LeastSquaresProblem selected = problem;
        if (!analytical)
            selected.jacobian = {};
        const auto fit = robust_nonlinear_least_squares(selected, Vector::Zero(1), options);
        require(fit.status == NumericalStatus::success && fit.rank == 1 &&
                    std::abs(fit.solution(0) - center) < 1e-8 &&
                    std::abs(fit.objective - objective) < 1e-12 &&
                    std::abs(fit.parameter_covariance(0, 0) - 3.0 / 7.0) < 2e-8,
                "Mixed physical covariance scales match analytic correlated GLS");
    }

    for (bool upper : {false, true}) {
        RobustLeastSquaresOptions invalid = options;
        if (upper)
            invalid.covariance(1, 2) = 0.0;
        else
            invalid.covariance(2, 1) = 0.0;
        bool rejected = false;
        try {
            (void)robust_nonlinear_least_squares(problem, Vector::Zero(1), invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Huge independent channel must not hide small-channel covariance asymmetry");
    }

    // Diagonal covariance at the smallest positive binary64 variance.
    const double variance = std::numeric_limits<double>::denorm_min();
    const double deviation = std::sqrt(variance);
    const LeastSquaresProblem minimal{
        [deviation](const Vector& x) -> Vector {
            return Vector::Constant(1, deviation * (x(0) - 2.0));
        },
        [deviation](const Vector&) -> Matrix { return Matrix::Constant(1, 1, deviation); }};
    options.covariance = Matrix::Constant(1, 1, variance);
    const auto fit = robust_nonlinear_least_squares(minimal, Vector::Zero(1), options);
    require(fit.status == NumericalStatus::success && std::abs(fit.solution(0)-2.0) < 1e-8 &&
                fit.rank == 1 && std::abs(fit.standard_errors(0)-1.0) < 1e-13,
            "Minimum positive physical covariance factors in correlation units");
}

void residual_variance_range() {
    constexpr double tiny = 0x1p-538;
    constexpr double big = 0x1p511;
    const double minsub = std::numeric_limits<double>::denorm_min();
    const auto fit = [](const Matrix& jacobian, const Vector& offset, bool estimate = true) {
        int residual_calls = 0, jacobian_calls = 0;
        const LeastSquaresProblem problem{
            [&](const Vector& x) -> Vector {
                ++residual_calls;
                return jacobian * x + offset;
            },
            [&](const Vector&) -> Matrix {
                ++jacobian_calls;
                return jacobian;
            }};
        RobustLeastSquaresOptions options;
        options.estimate_residual_variance = estimate;
        const auto result =
            robust_nonlinear_least_squares(problem, Vector::Zero(jacobian.cols()), options);
        require(result.status == NumericalStatus::success && result.iterations == 0 &&
                    result.rank == jacobian.cols() && result.solution.isZero(0.0) &&
                    residual_calls == 1 && jacobian_calls == 1 &&
                    std::isfinite(result.objective) && result.gradient_norm < 1e-10,
                "Uncertainty range recovery leaves the stationary solver result unchanged");
        return result;
    };
    for (double sign : {1.0, -1.0}) {
        // Five constant residuals: energy is 5*2^1022 (overflows binary64),
        // but the half-squared objective and variance with 5 DOF are finite.
        Matrix jacobian = Matrix::Zero(6, 1);
        jacobian(0, 0) = 1.0;
        Vector offset = Vector::Zero(6);
        offset.tail(5).setConstant(sign * big);
        const auto overflow = fit(jacobian, offset);
        require(overflow.residual_variance == 0x1p1022 &&
                    overflow.parameter_covariance(0, 0) == 0x1p1022 &&
                    overflow.standard_errors(0) == big,
                "Finite DOF quotient must survive overflowing raw residual energy");
        const auto known = fit(jacobian, offset, false);
        require(known.residual_variance == 1.0 && known.parameter_covariance(0, 0) == 1.0 &&
                    known.standard_errors(0) == 1.0,
                "Known unit residual variance remains independent of residual energy");
        jacobian(0, 0) = 0x1p-100;
        const auto covariance_overflow = fit(jacobian, offset);
        require(covariance_overflow.residual_variance == 0x1p1022 &&
                    covariance_overflow.parameter_covariance.array().isNaN().all() &&
                    covariance_overflow.standard_errors(0) == 0x1p611,
                "Representable standard error is retained when physical covariance overflows");

        // Two orthogonal columns, J^T J=diag(2,6), and r orthogonal to
        // both. Energy=3*2^-1076 and DOF=1. Variance rounds to minsub;
        // the independent exact standard errors are sqrt(3/2)*tiny and
        // sqrt(1/2)*tiny, not square roots of the rounded variance.
        jacobian.resize(3, 2);
        jacobian.col(0) << 1.0, -1.0, 0.0;
        jacobian.col(1) << 1.0, 1.0, -2.0;
        const auto subnormal = fit(jacobian, Vector::Constant(3, sign * tiny));
        const double se0 = std::sqrt(1.5) * tiny;
        const double se1 = std::sqrt(0.5) * tiny;
        require(subnormal.residual_variance == minsub &&
                    subnormal.parameter_covariance.isZero(0.0) &&
                    std::abs(subnormal.standard_errors(0) / se0 - 1.0) < 2e-15 &&
                    std::abs(subnormal.standard_errors(1) / se1 - 1.0) < 2e-15,
                "Aggregate tiny residual energy and the independently representable SEs");

        // Exact variance=2^-1076 rounds to zero, its square root does not.
        jacobian = Matrix::Zero(2, 1);
        jacobian(0, 0) = 1.0;
        offset = (Vector(2) << 0.0, sign * tiny).finished();
        const auto rounded_zero = fit(jacobian, offset);
        require(rounded_zero.residual_variance == 0.0 &&
                    rounded_zero.parameter_covariance(0, 0) == 0.0 &&
                    rounded_zero.standard_errors(0) == tiny,
                "A rounded zero variance does not imply zero standard error");

        // Same overflowing energy as above, but only one DOF: here the
        // variance itself is out of range, not just its intermediate.
        jacobian = Matrix::Zero(5, 4);
        jacobian.topRows(4).setIdentity();
        jacobian.bottomRows(1).setConstant(-1.0);
        const auto unrepresentable = fit(jacobian, Vector::Constant(5, sign * big));
        require(std::isinf(unrepresentable.residual_variance) &&
                    unrepresentable.parameter_covariance.array().isNaN().all() &&
                    unrepresentable.standard_errors.array().isInf().all(),
                "Genuinely unrepresentable variance remains unavailable");
        const auto undefined = fit(Matrix::Ones(1, 1), Vector::Zero(1));
        require(std::isnan(undefined.residual_variance) &&
                    undefined.parameter_covariance.array().isNaN().all() &&
                    undefined.standard_errors.array().isInf().all(),
                "Insufficient degrees of freedom still mean undefined variance");

        jacobian = Matrix::Zero(2, 1);
        jacobian(0, 0) = 1.0;
        offset(1) = sign * 2.0;
        const auto ordinary = fit(jacobian, offset);
        require(ordinary.residual_variance == 4.0 &&
                    ordinary.parameter_covariance(0, 0) == 4.0 &&
                    ordinary.standard_errors(0) == 2.0,
                "Ordinary variance calculation is unchanged");
        offset(1) = 0x1p-511;
        const auto normal_boundary = fit(jacobian, offset);
        require(normal_boundary.residual_variance == 0x1p-1022 &&
                    normal_boundary.parameter_covariance(0, 0) == 0x1p-1022 &&
                    normal_boundary.standard_errors(0) == 0x1p-511,
                "Smallest normal residual variance retains its ordinary path");
    }
}

void physical_uncertainty_factor_range() {
    const auto fit = [](const Matrix& jacobian, const Vector& offset, const Vector& scales) {
        int residual_calls = 0, jacobian_calls = 0;
        const LeastSquaresProblem problem{
            [&](const Vector& x) -> Vector {
                ++residual_calls;
                return jacobian * x + offset;
            },
            [&](const Vector&) -> Matrix {
                ++jacobian_calls;
                return jacobian;
            }};
        RobustLeastSquaresOptions options;
        options.parameter_scale = scales;
        const auto result =
            robust_nonlinear_least_squares(problem, Vector::Zero(jacobian.cols()), options);
        require(result.status == NumericalStatus::success && result.iterations == 0 &&
                    result.rank == 1 && result.solution.isZero(0.0) &&
                    residual_calls == 1 && jacobian_calls == 1 &&
                    std::isfinite(result.objective) && result.gradient_norm < 1e-10,
                "Physical uncertainty range recovery leaves solver and rank unchanged");
        return result;
    };
    for (double sign : {1.0, -1.0}) {
        // With one fitted and one constant residual, the physical standard
        // error is |r|/|J| regardless of the optimizer coordinate scale.
        const auto scalar_check = [&](double derivative, double scale, double residual,
                                      double expected_se, double expected_covariance) {
            const Matrix J = (Matrix(2, 1) << derivative, 0.0).finished();
            const Vector offset = (Vector(2) << 0.0, sign * residual).finished();
            const auto result = fit(J, offset, Vector::Constant(1, scale));
            const bool covariance_correct = std::isnan(expected_covariance)
                                                ? std::isnan(result.parameter_covariance(0, 0))
                                                : result.parameter_covariance(0, 0) ==
                                                      expected_covariance;
            require(result.standard_errors(0) == expected_se && covariance_correct,
                    "Physical covariance factor must survive an exceptional intermediate ratio");
        };
        // Ratio SD/singular=2^1100 overflows; multiplying by scale restores
        // a finite standard error and covariance.
        scalar_check(0x1p-300, 0x1p-700, 0x1p100, 0x1p400, 0x1p800);
        // Ratio 2^-1100 rounds zero, although the physical factor is normal.
        scalar_check(0x1p-200, 0x1p600, 0x1p-700, 0x1p-500, 0x1p-1000);
        // Ratio 3*2^-1076 rounds upward to minsub, a 4/3 error before scaling.
        scalar_check(0x1p-224, 0x1p600, 3.0 * 0x1p-700, 3.0 * 0x1p-476,
                     9.0 * 0x1p-952);
        // Genuine unrepresentability remains unavailable; a finite SE can
        // still be retained when only its physical variance is out of range.
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        scalar_check(0x1p-1000, 0x1p10, 0x1p100, inf, nan);
        scalar_check(0x1p-500, 0x1p-500, 0x1p100, 0x1p600, nan);
        // Ordinary, already-normalized large singular value, and zero-error
        // controls remain unchanged.
        scalar_check(0x1p3, 0x1p5, 0x1p4, 2.0, 4.0);
        scalar_check(0x1p100, 0x1p600, 0x1p100, 1.0, 1.0);
        scalar_check(0x1p-600, 0x1p700, 0.0, 0.0, 0.0);

        // A rank-one weighted Jacobian in optimizer coordinates:
        // [2^-300, 2^-200] with remaining row zero. Its retained singular
        // vector is proportional to [2^-100,1]. Multiplying the first
        // coefficient by its 2^-1000 scale rounds it to zero before a
        // normal 2^700 ratio, but the physical factor is [2^-400,2^400]
        // within binary64 precision. Check the mapped identified-subspace
        // pseudoinverse covariance without changing rank/nullspace policy.
        Matrix J = Matrix::Zero(2, 2);
        J.row(0) << 0x1p700, 0x1p100;
        const Vector offset = (Vector(2) << 0.0, sign * 0x1p500).finished();
        const Vector scales = (Vector(2) << 0x1p-1000, 0x1p-300).finished();
        const auto rank_one = fit(J, offset, scales);
        require(std::abs(rank_one.parameter_covariance(0, 0) / 0x1p-800 - 1.0) < 2e-15 &&
                    std::abs(rank_one.parameter_covariance(1, 1) / 0x1p800 - 1.0) < 2e-15 &&
                    std::abs(rank_one.parameter_covariance(0, 1) - 1.0) < 2e-15 &&
                    rank_one.parameter_covariance(0, 1) == rank_one.parameter_covariance(1, 0),
                "Physical identified-subspace covariance retains tiny mapped basis components");
    }
}


void test_typed_nonfinite_trial_interoperability() {
    // Smooth positive-domain residuals with known interior roots. An
    // undamped-sized first Newton proposal lies outside their domain.
    for (bool sqrt_map : {false, true}) {
        const double target = sqrt_map ? 0.25 : 0.1;
        for (int helper = 0; helper < 3; ++helper) {
            for (bool analytic : {false, true}) {
                for (bool budget : {false, true}) {
                    for (auto loss : {RobustLoss::squared, RobustLoss::huber}) {
                        std::vector<double> traces[2];
                        int invalid[2]{};
                        RobustLeastSquaresResult results[2];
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
                            RobustLeastSquaresOptions options;
                            options.loss = loss;
                            if (budget) options.solver.max_iterations = 1;
                            results[adapter] = robust_nonlinear_least_squares(problem, Vector::Constant(1, 2.0), options);
                        }
                        const auto& a = results[0];
                        const auto& b = results[1];
                        require(invalid[0] > 0 && invalid[0] == invalid[1] &&
                                traces[0] == traces[1] && a.status == b.status &&
                                a.iterations == b.iterations && a.solution == b.solution &&
                                a.objective == b.objective && a.gradient_norm == b.gradient_norm &&
                                a.rank == b.rank && a.condition_estimate == b.condition_estimate &&
                                a.residual_variance == b.residual_variance &&
                                a.parameter_covariance == b.parameter_covariance &&
                                a.standard_errors == b.standard_errors,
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
            (void)robust_nonlinear_least_squares(problem, Vector::Ones(1));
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

int main() {
    wide_huber_fit();
    outlier_case();
    unchanged_residual();
    overflowing_raw_gradient();
    representable_half_squared_loss();
    overflowing_column_norm();
    huber_weight_below_ratio_range();
    huber_reduction_below_value_range();
    rank_and_parameter_units();
    invariant_scale_and_physical_nullspace();
    consistent_scaled_physical_parameters();
    rejected_trial_reuses_robust_linearization();
    test_typed_nonfinite_trial_interoperability();
    cached_numerical_residual_paths();
    scaled_huber_jacobian_paths();
    correlated_covariance_whitening();
    extreme_whitening_scales();
    mixed_covariance_units();
    residual_variance_range();
    physical_uncertainty_factor_range();
}

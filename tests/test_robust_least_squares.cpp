#include <control_library/robust_least_squares.hpp>

#include <Eigen/Cholesky>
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
    const LeastSquaresProblem problem{
        [](const Vector& x) -> Vector { return Eigen::Vector2d(1e9, x(0) - 2.); },
        [](const Vector&) -> Matrix { return Eigen::Vector2d(0., 1.); }};
    for (auto loss : {RobustLoss::squared, RobustLoss::huber}) {
        RobustLeastSquaresOptions options;
        options.loss = loss;
        // Stationarity is relative to the initial weighted norm.
        options.solver.gradient_tolerance = 1e-18;
        const auto fit = robust_nonlinear_least_squares(problem, Vector::Zero(1), options);
        require(fit.status == NumericalStatus::success && std::abs(fit.solution(0) - 2.) < 1e-9,
                "A constant residual must not mask a reduction in a fitted observation");
        const double expected = loss == RobustLoss::squared
                                    ? 5e17
                                    : options.huber_delta * (1e9 - 0.5 * options.huber_delta);
        require(std::abs(fit.objective - expected) <= 1e-14 * expected,
                "Report the original objective including the unchanged residual");
    }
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
    scaled_huber_jacobian_paths();
    correlated_covariance_whitening();
}

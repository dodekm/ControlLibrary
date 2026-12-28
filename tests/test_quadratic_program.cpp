#include <control_library/quadratic_program.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Function> void require_invalid(Function function, const char* message) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_mixed_constraints_and_reuse() {
    Matrix P = Matrix::Zero(4, 4);
    P.diagonal() << 2.0, 3.0, 4.0, 0.0;
    Matrix A(5, 4);
    A << 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1;
    Vector x(4);
    x << 1.0, -2.0, 3.0, 4.0;
    Vector y(5);
    y << -3.0, 2.0, -1.0, 0.0, 0.0;
    const Vector q = -P * x - A.transpose() * y;
    Vector lower(5), upper(5);
    lower << 5, -infinity, 4, 0, -infinity;
    upper << 5, 1, infinity, 4, infinity;
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-10;
    const PreparedQuadraticProgram qp(P, A, options);
    const auto first = qp.solve(q, lower, upper);
    require(first.status == NumericalStatus::success, "Mixed QP must converge");
    require((first.primal - x).norm() < 1e-8, "Mixed QP primal optimum");
    require((first.multipliers - y).norm() < 1e-8, "Mixed QP multiplier signs and values");
    require(first.primal_residual < 1e-8 && first.dual_residual < 1e-8, "Mixed QP diagnostics");

    // Keep P and A fixed, move the optimum, and turn the lower row into an upper row.
    x << 2.0, -4.0, 1.0, 3.0;
    y << 1.0, 0.0, 2.0, 0.0, 0.0;
    lower(2) = -infinity;
    upper(2) = 3.0;
    const Vector new_q = -P * x - A.transpose() * y;
    const auto second = qp.solve(new_q, lower, upper, first.primal);
    require(second.status == NumericalStatus::success, "Reused QP must converge");
    require((second.primal - x).norm() < 1e-8, "Reused QP primal optimum");
    require((second.multipliers - y).norm() < 1e-8, "Reused QP multiplier signs and values");
    const auto repeated = qp.solve(q, (Vector(5) << 5, -infinity, 4, 0, -infinity).finished(),
                                   (Vector(5) << 5, 1, infinity, 4, infinity).finished());
    require(repeated.status == first.status && repeated.primal == first.primal,
            "Prepared solve must not retain an earlier iterate");
}

void test_scaled_redundant_equalities() {
    Matrix A(3, 2);
    A << 1e6, 1e6, 1, 1, 1e-4, -1e-4;
    const Matrix P = Matrix::Identity(2, 2);
    Vector x(2);
    x << 3.0, -1.0;
    const Vector rhs = A * x;
    const PreparedQuadraticProgram qp(P, A);
    const auto result = qp.solve(Vector::Zero(2), rhs, rhs);
    require(result.status == NumericalStatus::success, "Redundant equality QP must converge");
    require((result.primal - x).norm() < 1e-7, "Scaled equality QP primal optimum");
    require((P * result.primal + A.transpose() * result.multipliers).norm() < 1e-6,
            "Scaled equality QP stationarity");
}

void test_dense_active_null_space_polish() {
    Matrix basis = Matrix::Ones(1, 1);
    for (Eigen::Index width = 1; width < 8; width *= 2) {
        Matrix expanded(2 * width, 2 * width);
        expanded.topLeftCorner(width, width) = basis;
        expanded.topRightCorner(width, width) = basis;
        expanded.bottomLeftCorner(width, width) = basis;
        expanded.bottomRightCorner(width, width) = -basis;
        basis.swap(expanded);
    }
    const Vector expected = Vector::LinSpaced(8, -0.5, 0.375);
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-10;
    for (Eigen::Index count : {6, 8}) {
        Matrix A(count, 8);
        for (Eigen::Index i = 0; i < count; ++i) {
            A.row(i) = (0.25 + 0.125 * i) *
                       (basis.row(i) + (0.0625 * (i + 1)) * basis.row((i + 1) % count));
        }
        const auto free_vectors = basis.bottomRows(8 - count);
        const Matrix P = 0.25 * free_vectors.transpose() * free_vectors;
        const Vector row = A * expected;
        Vector lower = row, upper = row, y(count);
        for (Eigen::Index i = 0; i < count; ++i) {
            if (i % 3 == 0) {
                upper(i) += 2.0;
                y(i) = -0.36;
            } else if (i % 3 == 1) {
                lower(i) -= 2.0;
                y(i) = 0.58;
            } else {
                y(i) = -0.41;
            }
        }
        const Vector q = -P * expected - A.transpose() * y;
        const PreparedQuadraticProgram qp(P, A, options);
        const auto result = qp.solve(q, lower, upper);
        require(result.status == NumericalStatus::success, "Dense active PSD problem converges");
        require((result.primal - expected).stableNorm() < 1e-8, "Dense active PSD primal optimum");
        require((result.multipliers - y).stableNorm() < 1e-8, "Dense active signed multipliers");
        require((A * result.primal - row).lpNorm<Eigen::Infinity>() < 1e-8 &&
                    (P * result.primal + q + A.transpose() * result.multipliers).lpNorm<Eigen::Infinity>() < 1e-8,
                "Dense active original-coordinate KKT residuals");

        if (count < 8) {
            Matrix dependent(count + 1, 8);
            dependent.topRows(count) = A;
            dependent.bottomRows(1) = 2.0 * A.topRows(1);
            const Vector rhs = dependent * expected;
            const PreparedQuadraticProgram redundant(P, dependent, options);
            const auto checked = redundant.solve(q, rhs, rhs);
            require(checked.status == NumericalStatus::success &&
                        (checked.primal - expected).stableNorm() < 1e-8,
                    "Dependent dense active rows preserve the unique primal solution");
            require((P * checked.primal + q + dependent.transpose() * checked.multipliers)
                            .lpNorm<Eigen::Infinity>() < 1e-8,
                    "Dependent rows return valid stationarity with nonunique multipliers");
        }
    }
}

void test_linear_program_and_inconsistent_rows() {
    const Matrix P = Matrix::Zero(1, 1);
    const Matrix A = Matrix::Ones(2, 1);
    const Vector q = Vector::Ones(1);
    Vector lower(2), upper(2);
    lower << 1.0, -infinity;
    upper << infinity, 2.0;
    QuadraticProgramOptions options;
    options.max_iterations = 250;
    const PreparedQuadraticProgram qp(P, A, options);
    const auto linear = qp.solve(q, lower, upper);
    require(linear.status == NumericalStatus::success, "A bounded linear program must converge");
    require(std::abs(linear.primal(0) - 1.0) < 1e-8 &&
                std::abs(linear.multipliers(0) + 1.0) < 1e-8 && linear.multipliers(1) == 0.0,
            "Linear program lower bound and inactive upper bound");

    upper(1) = 0.0;
    const auto inconsistent = qp.solve(q, lower, upper);
    require(inconsistent.status == NumericalStatus::max_iterations &&
                inconsistent.primal_residual >= 0.5,
            "Inconsistent parallel rows must retain a positive primal residual");
}

void test_unconstrained_and_failure_status() {
    const Matrix P = 2.0 * Matrix::Identity(2, 2);
    const Vector q = Vector::Constant(2, -6.0);
    const PreparedQuadraticProgram qp(P, Matrix(0, 2));
    const auto result = qp.solve(q, Vector{}, Vector{});
    require(result.status == NumericalStatus::success, "Unconstrained QP must converge");
    require((result.primal - Vector::Constant(2, 3.0)).norm() < 1e-5,
            "Unconstrained QP primal optimum");
    require(result.primal_residual == 0.0 && result.multipliers.size() == 0,
            "Unconstrained QP constraint diagnostics");
    const auto warm = qp.solve(q, Vector{}, Vector{}, Vector::Constant(2, 3.0));
    require(warm.status == NumericalStatus::success && warm.iterations == 0,
            "An optimal warm start passes the initial KKT check");

    QuadraticProgramOptions options;
    options.max_iterations = 1;
    const PreparedQuadraticProgram short_solve(P, Matrix(0, 2), options);
    const auto limited = short_solve.solve(q, Vector{}, Vector{});
    require(limited.status == NumericalStatus::max_iterations && limited.iterations == 1,
            "QP iteration limit");
    require(limited.primal.allFinite() && limited.dual_residual > 0.0,
            "Limited solve retains finite diagnostics");

    const PreparedQuadraticProgram infeasible(P, Matrix::Zero(1, 2));
    const auto impossible = infeasible.solve(q, Vector::Ones(1), Vector::Ones(1));
    require(impossible.status == NumericalStatus::infeasible && impossible.primal_residual >= 1.0,
            "Contradictory zero row must report infeasibility");

    const PreparedQuadraticProgram overflow(P, Matrix(0, 2));
    const auto failed = overflow.solve(q, Vector{}, Vector{}, Vector::Constant(2, 1e308));
    require(failed.status == NumericalStatus::numerical_failure,
            "Overflowed stationarity calculation must report numerical failure");
}

void test_outward_bound_scaling_overflow() {
    const PreparedQuadraticProgram qp(Matrix::Ones(1, 1), Matrix::Constant(1, 1, 1e-8));
    const double largest = std::numeric_limits<double>::max();
    const Vector zero = Vector::Zero(1);
    const auto scalar = [](double value) { return Vector::Constant(1, value); };

    for (double sign : {-1.0, 1.0}) {
        const Vector lower = scalar(sign < 0.0 ? -largest : 0.0);
        const Vector upper = scalar(sign > 0.0 ? largest : 0.0);
        const auto initial = qp.solve(zero, lower, upper);
        require(initial.status == NumericalStatus::success && initial.iterations == 0 &&
                    initial.primal.isZero(0.0) && initial.multipliers.isZero(0.0) &&
                    initial.primal_residual == 0.0 && initial.dual_residual == 0.0,
                "An outward bound overflow must preserve the exact zero solution");
        const auto interior = qp.solve(scalar(-sign), lower, upper);
        require(interior.status == NumericalStatus::success &&
                    std::abs(interior.primal(0) - sign) < 1e-8 &&
                    interior.multipliers.isZero(0.0) && interior.primal_residual < 1e-14 &&
                    interior.dual_residual < 1e-8,
                "An outward bound overflow must preserve the interior optimum");
    }

    const Vector warm = scalar(0.5);
    const auto unavailable = qp.solve(zero, scalar(largest), scalar(infinity), warm);
    require(unavailable.status == NumericalStatus::numerical_failure &&
                unavailable.iterations == 0 && unavailable.primal(0) == warm(0),
            "An inward bound overflow must preserve the failure and initial candidate");
}

void test_mixed_scale_hessian_validation() {
    // All two-variable principal submatrices are PSD, but along (0,1,1,1)
    // the cost decreases from 0 to -0.75. The large first weight is unrelated.
    Matrix P = Matrix::Identity(4, 4);
    P(0, 0) = 1e16;
    P.bottomRightCorner(3, 3).setConstant(-0.75);
    P.diagonal().tail(3).setOnes();
    const Matrix A = 100.0 * Matrix::Identity(4, 4);
    require_invalid([&] { PreparedQuadraticProgram qp(P, A); },
                    "Reject hidden negative curvature in a smaller block");

    P.bottomRightCorner(3, 3).setIdentity();
    P(1, 1) = -1.0;
    require_invalid([&] { PreparedQuadraticProgram qp(P, A); },
                    "Reject a negative diagonal regardless of scale");
    P(1, 1) = 0.0;
    P(1, 2) = P(2, 1) = -1.0;
    require_invalid([&] { PreparedQuadraticProgram qp(P, A); },
                    "Reject a nonzero row with a zero diagonal");
    P(1, 1) = 1.0;
    P(2, 1) = -0.5;
    require_invalid([&] { PreparedQuadraticProgram qp(P, A); },
                    "Reject asymmetric terms in the smaller block");

    // A scaled rank-deficient Gram matrix remains admissible.
    P(2, 1) = P(1, 2);
    P(3, 3) = 0.0;
    const PreparedQuadraticProgram qp(P, A);
    const auto optimum = qp.solve(Vector::Zero(4), Vector::Constant(4, -100.0),
                                  Vector::Constant(4, 100.0));
    require(optimum.status == NumericalStatus::success && optimum.primal.isZero(),
            "Accept singular PSD blocks and a zero row");
}

void test_hessian_curvature_near_roundoff() {
    // The small block has an eigenvalue of 1 + 2*c along (1,1,1).
    // Its diagonal and pairwise minors stay positive on both sides of zero.
    const double epsilon = std::numeric_limits<double>::epsilon();
    Matrix P = Matrix::Identity(4, 4);
    P(0, 0) = 0x1p60;
    const Matrix A = Matrix::Identity(4, 4);
    const Vector zero = Vector::Zero(4);
    const auto set_block = [&](double c) {
        P.bottomRightCorner(3, 3).setConstant(c);
        P.diagonal().tail(3).setOnes();
    };

    // A roundoff-sized negative eigenvalue is accepted by the normalized
    // spectral tolerance. The equality-constrained optimum is exactly zero.
    for (double c : {-0.5 + 4 * epsilon, -0.5, -0.5 - 4 * epsilon}) {
        set_block(c);
        const auto result = PreparedQuadraticProgram(P, A).solve(zero, zero, zero);
        require(result.status == NumericalStatus::success && result.primal.isZero() &&
                    result.primal_residual == 0.0 && result.dual_residual == 0.0,
                "Preserve the Hessian tolerance at the boundary of positive semidefiniteness");
    }

    set_block(-0.5 - 64 * epsilon);
    require_invalid([&] { PreparedQuadraticProgram qp(P, A); },
                    "Reject negative curvature beyond the normalized spectral tolerance");
}

void test_invalid_inputs() {
    Matrix P = Matrix::Identity(2, 2);
    Matrix A = Matrix::Identity(2, 2);
    P(0, 1) = 0.1;
    require_invalid([&] { PreparedQuadraticProgram qp(P, A); }, "Reject asymmetric Hessian");
    P(0, 1) = 0.0;
    P(1, 1) = -1.0;
    require_invalid([&] { PreparedQuadraticProgram qp(P, A); }, "Reject negative curvature");
    P(1, 1) = 1.0;
    QuadraticProgramOptions invalid_options;
    invalid_options.rho = 0.0;
    require_invalid([&] { PreparedQuadraticProgram qp(P, A, invalid_options); },
                    "Reject zero ADMM penalty");
    const PreparedQuadraticProgram qp(P, A);
    const Vector zero = Vector::Zero(2);
    const Vector ones = Vector::Ones(2);
    require_invalid([&] { qp.solve(zero, ones, zero); }, "Reject reversed bounds");
    require_invalid([&] { qp.solve(zero, Vector::Constant(2, infinity), ones); },
                    "Reject positive infinite lower bound");
    require_invalid([&] { qp.solve(zero, zero, Vector::Constant(2, -infinity)); },
                    "Reject negative infinite upper bound");
    require_invalid([&] { qp.solve(zero, zero, ones, Vector::Zero(1)); },
                    "Reject incorrect warm-start size");
}

} // namespace

int main() try {
    test_mixed_constraints_and_reuse();
    test_scaled_redundant_equalities();
    test_dense_active_null_space_polish();
    test_linear_program_and_inconsistent_rows();
    test_unconstrained_and_failure_status();
    test_outward_bound_scaling_overflow();
    test_mixed_scale_hessian_validation();
    test_hessian_curvature_near_roundoff();
    test_invalid_inputs();
} catch (const std::exception& error) {
    std::cerr << "Quadratic program test failure: " << error.what() << '\n';
    return 1;
}

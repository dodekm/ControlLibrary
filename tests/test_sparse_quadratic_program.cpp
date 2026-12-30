#include <control_library/sparse_quadratic_program.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

using Sparse = Eigen::SparseMatrix<double>;
constexpr double inf = std::numeric_limits<double>::infinity();

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename F> void invalid(F function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid sparse QP input accepted");
}

QuadraticProgramOptions accurate() {
    QuadraticProgramOptions options;
    options.rho = 1.0;
    options.absolute_tolerance = 1e-10;
    options.relative_tolerance = 1e-10;
    return options;
}

void test_bounds_and_reuse() {
    Sparse P(4, 4), A(4, 4);
    P.setIdentity();
    A.setIdentity();
    const PreparedSparseQuadraticProgram qp(P, A, accurate());
    P.setZero();
    A.setZero();
    Vector q(4), lower(4), upper(4), x(4), y(4);
    q << -5, 6, 3, 0.25;
    lower << -inf, -2, 1, -inf;
    upper << 2, inf, 1, inf;
    x << 2, -2, 1, -0.25;
    y << 3, -4, -4, 0;
    const auto cold = qp.solve(q, lower, upper);
    require(cold.status == NumericalStatus::success && cold.iterations > 0, "Bounded solve");
    require((cold.primal - x).norm() < 1e-8 && (cold.multipliers - y).norm() < 1e-8,
            "Analytical primal and signed dual");
    const auto copy = qp;
    const auto warm = copy.solve(q, lower, upper, x, y);
    require(warm.status == NumericalStatus::success && warm.iterations == 0, "Exact warm start");
    // A stationary warm start with a nonzero dual inside the box is not optimal.
    upper[0] = 3;
    const auto moved = qp.solve(q, lower, upper, x, y);
    require(moved.status == NumericalStatus::success && moved.iterations > 0 &&
                std::abs(moved.primal[0] - 3) < 1e-8,
            "Check normal cone at warm start");
    lower.setConstant(-inf);
    upper.setConstant(inf);
    q *= 0.25;
    const auto free = qp.solve(q, lower, upper, cold.primal, cold.multipliers);
    require(free.status == NumericalStatus::success && (free.primal + q).norm() < 1e-8 &&
                free.multipliers.isZero(0),
            "Discard dual signs made impossible by changed bounds");
}

void test_coupled_against_dense_and_exact_kkt() {
    // Construct optimal points independently by prescribing a KKT pair.
    for (int n : {3, 7, 17}) {
        Matrix P = 3 * Matrix::Identity(n, n);
        P.diagonal(1).setConstant(-0.75);
        P.diagonal(-1).setConstant(-0.75);
        Matrix A = Matrix::Identity(n, n);
        A.diagonal(1).setConstant(0.35);
        const PreparedSparseQuadraticProgram sparse(P.sparseView(), A.sparseView(), accurate());
        const PreparedQuadraticProgram dense(P, A, accurate());
        for (int k = 0; k < 5; ++k) {
            Vector x(n), y(n);
            for (int i = 0; i < n; ++i) {
                x[i] = std::sin(i + k);
                y[i] = (i + k) % 4 == 3 ? 0 : (i % 2 == 0 ? 1.5 : -1.5);
            }
            const Vector q = -P * x - A.transpose() * y;
            const Vector z = A * x;
            Vector lower = z, upper = z;
            for (int i = 0; i < n; ++i) {
                if (y[i] >= 0 && i != k) {
                    lower[i] -= 2;
                }
                if (y[i] <= 0 && i != k) {
                    upper[i] += 2;
                }
            }
            const auto actual = sparse.solve(q, lower, upper);
            const auto reference = dense.solve(q, lower, upper);
            require(actual.status == NumericalStatus::success &&
                        reference.status == NumericalStatus::success,
                    "Sparse and dense convergence");
            require((actual.primal - x).norm() < 1e-8 &&
                        (actual.multipliers - y).norm() < 1e-8 &&
                        (actual.primal - reference.primal).norm() < 1e-8,
                    "Sparse vs analytical KKT and dense primal");
            const Vector gradient = P * actual.primal + q + A.transpose() * actual.multipliers;
            require(actual.primal_residual < 1e-8 && actual.dual_residual < 1e-8 &&
                        std::abs(gradient.cwiseAbs().maxCoeff() - actual.dual_residual) < 1e-12,
                    "Unscaled residuals");
        }
    }
}

void test_scaling_and_status() {
    Matrix P = Matrix::Identity(2, 2);
    P(0, 0) = 1e12;
    const Sparse A = Matrix::Identity(2, 2).sparseView();
    Vector q(2), x(2), y(2);
    q << -1e12, 4;
    x << 1, -1;
    y << 0, -3;
    const auto qp = PreparedSparseQuadraticProgram(P.sparseView(), A, accurate());
    const auto solved = qp.solve(q, Vector::Constant(2, -1), Vector::Constant(2, inf));
    require(solved.status == NumericalStatus::success && (solved.primal - x).norm() < 1e-8 &&
                (solved.multipliers - y).norm() < 1e-8,
            "A large component cannot hide another stationarity error");
    const PreparedSparseQuadraticProgram unconstrained(P.sparseView(), Sparse(0, 2), accurate());
    const auto free = unconstrained.solve(q, {}, {});
    require(free.status == NumericalStatus::success && free.multipliers.size() == 0 &&
                free.primal_residual == 0 && std::abs(free.primal[1] + 4) < 1e-8,
            "Unconstrained sparse QP");
    const PreparedSparseQuadraticProgram zero(A, Sparse(1, 2));
    require(zero.solve(q, Vector::Ones(1), Vector::Constant(1, inf)).status ==
                NumericalStatus::infeasible,
            "Impossible zero row");
    auto options = accurate();
    options.max_iterations = 3;
    const Sparse duplicate = Matrix::Ones(2, 1).sparseView();
    const PreparedSparseQuadraticProgram conflict(Matrix::Identity(1, 1).sparseView(), duplicate,
                                                  options);
    const Vector contradict = Vector::LinSpaced(2, 0, 1);
    const auto stopped = conflict.solve(Vector::Zero(1), contradict, contradict);
    require(stopped.status == NumericalStatus::max_iterations && stopped.iterations == 3 &&
                stopped.primal_residual >= 0.5,
            "Do not fabricate an infeasibility certificate");
    options.rho = std::numeric_limits<double>::max();
    const PreparedSparseQuadraticProgram overflow(Matrix::Identity(1, 1).sparseView(), duplicate,
                                                  options);
    require(overflow.solve(Vector::Ones(1), contradict, contradict).status ==
                NumericalStatus::numerical_failure,
            "Nonfinite normal system");
}

void test_mixed_scale_constraint_residuals() {
    // The planted primal/dual pair is the reference. A dense QP solve with the
    // same absolute tolerance can accept zero in the very small-curvature first
    // coordinate, so its returned iterate is not a suitable forward-error oracle.
    Matrix dense_p = Matrix::Zero(3, 3);
    dense_p.diagonal() << 1e-12, 1.0, 1e12;
    Matrix dense_a(3, 3);
    dense_a << 1e-8, 1e4, 0.0, 1e12, 0.0, 1e-8, 0.0, 1.0, 1e8;
    Sparse p = dense_p.sparseView();
    Sparse a = dense_a.sparseView();
    Vector expected_primal(3), expected_dual(3);
    expected_primal << 1.0, 1e-4, 1e-12;
    expected_dual << 0.0, 0.0, 0.5;
    const Vector q = -dense_p * expected_primal - dense_a.transpose() * expected_dual;
    const Vector constrained_value = dense_a * expected_primal;
    Vector lower(3), upper(3);
    lower << -inf, -inf, constrained_value[2];
    upper << inf, inf, constrained_value[2];

    const PreparedSparseQuadraticProgram sparse(p, a, accurate());
    const auto result = sparse.solve(q, lower, upper);
    require(result.status == NumericalStatus::success &&
                (result.primal - expected_primal).norm() < 2e-7 &&
                (result.multipliers - expected_dual).norm() < 2e-7,
            "Mixed-scale sparse QP matches its planted KKT solution");
    require(result.primal_residual < 1e-10 && result.dual_residual < 1e-8,
            "Mixed-scale sparse QP preserves original-coordinate residual diagnostics");
    const Vector actual_constraint = dense_a * result.primal;
    require(std::abs(actual_constraint[2] - constrained_value[2]) < 1e-10,
            "Mixed-scale sparse QP satisfies the original-coordinate equality");
    const Vector hessian_term = dense_p * result.primal;
    const Vector constraint_term = dense_a.transpose() * result.multipliers;
    const Vector gradient = hessian_term + q + constraint_term;
    for (Eigen::Index i = 0; i < gradient.size(); ++i) {
        const double scale =
            std::max({std::abs(hessian_term[i]), std::abs(q[i]), std::abs(constraint_term[i])});
        require(std::abs(gradient[i]) <= 1e-10 + 1e-10 * scale,
                "Mixed-scale sparse QP satisfies original-coordinate stationarity");
    }
}

void test_active_set_correction_after_bound_changes() {
    constexpr Eigen::Index n = 24;
    Matrix hessian = 1.8 * Matrix::Identity(n, n);
    hessian.diagonal(1).setConstant(-0.2);
    hessian.diagonal(-1).setConstant(-0.2);
    Matrix constraints = Matrix::Identity(n, n);
    constraints.diagonal(1).setConstant(0.18);
    auto options = accurate();
    options.rho = 0.16;
    options.max_iterations = 26;
    const PreparedSparseQuadraticProgram qp(hessian.sparseView(), constraints.sparseView(), options);
    Vector warm_primal, warm_dual;
    for (Eigen::Index k = 0; k < 3; ++k) {
        const Vector primal = Vector::LinSpaced(n, -0.3 + 0.02 * k, 0.35);
        const Vector value = constraints * primal;
        Vector lower = value.array() - 0.25;
        Vector upper = value.array() + 0.25;
        Vector dual = Vector::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            switch ((i + k) % 4) {
            case 0:
                upper[i] = value[i];
                dual[i] = 0.4;
                break;
            case 1:
                lower[i] = value[i];
                dual[i] = -0.35;
                break;
            case 2:
                lower[i] = upper[i] = value[i];
                dual[i] = -0.2;
                break;
            default:
                lower[i] = -inf;
                upper[i] = inf;
            }
        }
        const Vector objective = -hessian * primal - constraints.transpose() * dual;
        const auto result = qp.solve(objective, lower, upper, warm_primal, warm_dual);
        const Vector stationarity = hessian * result.primal + objective +
                                    constraints.transpose() * result.multipliers;
        require(result.status == NumericalStatus::success && result.iterations == 25 &&
                    (result.primal - primal).lpNorm<Eigen::Infinity>() < 1e-9 &&
                    (result.multipliers - dual).lpNorm<Eigen::Infinity>() < 1e-9 &&
                    stationarity.lpNorm<Eigen::Infinity>() < 1e-9 &&
                    result.primal_residual < 1e-9,
                "Active sparse correction must recover the KKT pair after bound changes");
        warm_primal = result.primal;
        warm_dual = result.multipliers;
    }
}

void test_dependent_active_rows_preserve_status() {
    constexpr Eigen::Index n = 16;
    const Sparse hessian = Matrix::Identity(n, n).sparseView();
    Sparse duplicate(2, n);
    duplicate.insert(0, 0) = 1.0;
    duplicate.insert(1, 0) = 2.0;
    auto options = accurate();
    options.rho = 0.1;
    options.max_iterations = 60;
    const PreparedSparseQuadraticProgram qp(hessian, duplicate, options);
    const Vector q = Vector::Zero(n);
    const Vector consistent = (Vector(2) << 1.0, 2.0).finished();
    const auto valid = qp.solve(q, consistent, consistent);
    require(valid.status == NumericalStatus::success &&
                std::abs(valid.primal[0] - 1.0) < 1e-9 &&
                (duplicate * valid.primal - consistent).lpNorm<Eigen::Infinity>() < 1e-9 &&
                (valid.primal + duplicate.transpose() * valid.multipliers)
                        .lpNorm<Eigen::Infinity>() < 1e-9,
            "Dependent consistent active rows retain a valid primal and stationarity");

    const Vector contradictory = (Vector(2) << 1.0, 2.2).finished();
    const auto invalid_result = qp.solve(q, contradictory, contradictory);
    require(invalid_result.status == NumericalStatus::max_iterations &&
                invalid_result.iterations == options.max_iterations &&
                invalid_result.primal.allFinite() && invalid_result.multipliers.allFinite() &&
                invalid_result.primal_residual >= 0.05,
            "A singular failed correction must retain the ADMM iterate and budget status");
}

void test_ill_conditioned_unconstrained_factor_reuse() {
    // H = D R D, R has eigenvalue delta along [1,-1]. Positive-definite
    // but poorly conditioned correlated costs can stall the proximal iteration.
    const double delta = std::ldexp(1.0, -32);
    Matrix H(2, 2);
    H << 64., 2. * (1. - delta), 2. * (1. - delta), 0.0625;
    const PreparedSparseQuadraticProgram qp(H.sparseView(), Sparse(0, 2));
    Vector warm;
    for (double strength : {1., 0.5, -2.}) {
        const Vector q = (Vector(2) << -8. * strength, 0.25 * strength).finished();
        const Vector reference =
            (Vector(2) << strength / (8. * delta), -4. * strength / delta).finished();
        const auto result = qp.solve(q, {}, {}, warm);
        require(result.status == NumericalStatus::success && result.iterations == 0 &&
                    result.multipliers.size() == 0 && result.primal_residual == 0.,
                "Unconstrained positive-definite QP needs no splitting iteration");
        require(((result.primal - reference).array().abs() / reference.array().abs()).maxCoeff() < 1e-7 &&
                    (H * result.primal + q).lpNorm<Eigen::Infinity>() <= 1e-5,
                "Repeated scaled solves must recover the analytic weak-direction minimizer");
        warm = result.primal;
    }
}

void test_uncertified_unconstrained_candidate() {
    Matrix H(2, 2);
    H << 3., 1., 1., 2.;
    const Vector q = (Vector(2) << 0.1, 0.123).finished();
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-30;
    options.relative_tolerance = 0.;
    options.max_iterations = 1;
    const auto result = PreparedSparseQuadraticProgram(H.sparseView(), Sparse(0, 2), options)
                            .solve(q, {}, {});
    // A platform that represents the residual exactly may accept at step zero.
    // Otherwise an inaccurate direct estimate must not bypass the fallback budget.
    require((result.status == NumericalStatus::success &&
             result.dual_residual <= options.absolute_tolerance) ||
                (result.status == NumericalStatus::max_iterations && result.iterations == 1 &&
                 result.dual_residual > options.absolute_tolerance),
            "Only certified direct candidates may bypass the proximal fallback");
}

void test_rejection() {
    const Sparse I = Matrix::Identity(3, 3).sparseView();
    Matrix P = Matrix::Identity(3, 3);
    P(0, 0) = 1e20;
    P(1, 2) = P(2, 1) = 1.001;
    invalid([&] { PreparedSparseQuadraticProgram qp(P.sparseView(), I); });
    P(1, 2) = P(2, 1) = 1; // Singular, despite positive diagonal.
    invalid([&] { PreparedSparseQuadraticProgram qp(P.sparseView(), I); });
    P(1, 2) = 0;
    invalid([&] { PreparedSparseQuadraticProgram qp(P.sparseView(), I); });
    invalid([&] { PreparedSparseQuadraticProgram qp(I, Sparse(2, 1)); });
    Sparse bad = I;
    bad.coeffRef(2, 1) = inf;
    invalid([&] { PreparedSparseQuadraticProgram qp(I, bad); });
    auto options = accurate();
    options.sigma = 0;
    invalid([&] { PreparedSparseQuadraticProgram qp(I, I, options); });
    const PreparedSparseQuadraticProgram qp(I, I);
    const Vector u = Vector::Ones(3), z = Vector::Zero(3);
    invalid([&] { qp.solve(u, u, z); });
    invalid([&] { qp.solve(u, z, Vector::Constant(3, -inf)); });
    invalid([&] { qp.solve(u, z, u, {}, Vector::Zero(2)); });
    invalid([&] { qp.solve(u, z, u, Vector::Constant(3, inf)); });
    invalid([&] { qp.solve(Vector::Constant(3, std::numeric_limits<double>::quiet_NaN()), z, u); });
}

} // namespace

int main() {
    test_bounds_and_reuse();
    test_coupled_against_dense_and_exact_kkt();
    test_scaling_and_status();
    test_mixed_scale_constraint_residuals();
    test_active_set_correction_after_bound_changes();
    test_dependent_active_rows_preserve_status();
    test_ill_conditioned_unconstrained_factor_reuse();
    test_uncertified_unconstrained_candidate();
    test_rejection();
}

#include <control_library/semidefinite_program.hpp>

#include <Eigen/LU>

#include <cmath>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void near(double value, double expected, double tolerance, const char* message) {
    check(std::isfinite(value) && std::abs(value - expected) <= tolerance, message);
}

SemidefiniteBlock mixed_scale_disk_block(double scale, double mix) {
    constexpr Eigen::Index n = 8;
    Matrix transform = Matrix::Identity(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        transform(i, (i + 2) % n) = mix;
    }
    const auto congruence = [&](const Matrix& matrix) -> Matrix {
        const Matrix dense = scale * (transform.transpose() * matrix * transform);
        return dense.selfadjointView<Eigen::Lower>();
    };
    SemidefiniteBlock block{congruence(Matrix::Identity(n, n)), {}};
    for (Eigen::Index i = 0; i < n; i += 2) {
        Matrix diagonal = Matrix::Zero(n, n), cross = diagonal;
        diagonal(i, i) = 1.0;
        diagonal(i + 1, i + 1) = -1.0;
        cross(i, i + 1) = cross(i + 1, i) = 1.0;
        block.coefficients.push_back(congruence(diagonal));
        block.coefficients.push_back(congruence(cross));
    }
    return block;
}

void test_mixed_scale_packed_gram() {
    const SemidefiniteProgram problem{
        (Vector(8) << 0.45, 0.6, -0.5, 0.4, 0.7, -0.25, -0.18, -0.6).finished(),
        {mixed_scale_disk_block(std::ldexp(1.0, -300), 0.125),
         mixed_scale_disk_block(std::ldexp(1.0, 300), -0.25)}};
    const Vector initial = Vector::LinSpaced(8, -0.13, 0.15);
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-5;
    const auto result = solve_semidefinite_program(problem, initial, options);
    check(result.complete() && result.minimum_eigenvalue > 0.0 &&
              result.barrier_gap_bound <= options.duality_gap_tolerance,
          "Mixed-scale disk SDP reaches the interior central path");
    const double t = 16.0 / result.barrier_gap_bound;
    for (Eigen::Index i = 0; i < 8; i += 2) {
        // Two congruent blocks give a barrier of -2 log(1 - ||x||^2) per disk.
        // The disk's central point is in the direction opposite to its cost.
        const Eigen::Vector2d cost = problem.objective.segment<2>(i);
        const Eigen::Vector2d expected = -t * cost / (2.0 + std::hypot(2.0, t * cost.norm()));
        check((result.solution.segment<2>(i) - expected).norm() < 2e-8,
              "Packed Gram matches the analytic mixed-scale disk solution");
    }
}

void test_tolerated_asymmetry_uses_trace_derivatives() {
    const double scale = std::ldexp(1.0, -300);
    SemidefiniteProgram problem{Vector::LinSpaced(8, -0.2, 0.25),
                                {mixed_scale_disk_block(scale, 0.125)}};
    // At this block scale the existing absolute symmetry tolerance admits
    // meaningful skew. The historical trace formula uses the raw coefficient.
    auto& block = problem.blocks.front();
    block.coefficients[1](0, 1) += 0.25 * scale;
    const Vector initial = Vector::LinSpaced(8, -0.13, 0.15);
    Matrix slack = block.constant / scale;
    for (Eigen::Index i = 0; i < initial.size(); ++i) {
        slack += initial(i) * (block.coefficients[i] / scale);
    }
    const Matrix lower_slack = slack.selfadjointView<Eigen::Lower>();
    const Eigen::FullPivLU<Matrix> factor(lower_slack);
    SemidefiniteProgramOptions options;
    options.initial_barrier_parameter = 0.4;
    options.max_newton_iterations = 1;
    Vector gradient = options.initial_barrier_parameter * problem.objective;
    Matrix hessian(8, 8);
    std::vector<Matrix> products;
    for (Eigen::Index j = 0; j < initial.size(); ++j) {
        products.emplace_back(factor.solve(block.coefficients[j] / scale));
        gradient(j) -= products.back().trace();
    }
    for (Eigen::Index j = 0; j < initial.size(); ++j) {
        for (Eigen::Index k = 0; k < initial.size(); ++k) {
            hessian(j, k) = (products[j] * products[k]).trace();
        }
    }
    const Vector expected = initial - hessian.fullPivLu().solve(gradient);
    const auto result = solve_semidefinite_program(problem, initial, options);
    check(result.status == NumericalStatus::max_iterations && result.iterations == 1 &&
              (result.solution - expected).norm() < 1e-13,
          "An admitted asymmetric coefficient retains the original trace-based Newton step");
}
} // namespace

int main() {
    test_mixed_scale_packed_gram();
    test_tolerated_asymmetry_uses_trace_derivatives();
    // min x subject to x >= 0 and 1-x >= 0, with exact optimum 0.
    SemidefiniteProgram scalar;
    scalar.objective = Vector::Ones(1);
    SemidefiniteBlock lower{Matrix::Zero(1, 1), {Matrix::Ones(1, 1)}};
    SemidefiniteBlock upper{Matrix::Ones(1, 1), {-Matrix::Ones(1, 1)}};
    scalar.blocks = {lower, upper};
    Vector initial(1);
    initial << 0.5;
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-7;
    const auto scalar_result = solve_semidefinite_program(scalar, initial, options);
    check(scalar_result.complete(), "Scalar interval SDP convergence");
    check(scalar_result.minimum_eigenvalue > 0.0,
          "Returned scalar candidate remains strictly feasible");
    check(scalar_result.barrier_gap_bound <= options.duality_gap_tolerance,
          "Requested theoretical barrier gap reached");
    check(scalar_result.solution(0) >= 0.0 && scalar_result.solution(0) < 2e-6,
          "Scalar objective close to exact optimum");

    // A budget stop returns the accepted update, not the previous iterate.
    SemidefiniteProgramOptions limited;
    limited.max_newton_iterations = 1;
    const auto stopped = solve_semidefinite_program(scalar, initial, limited);
    check(stopped.status == NumericalStatus::max_iterations && stopped.iterations == 1,
          "The final diagnostic must not use another Newton step");
    const double x = stopped.solution(0);
    near(x, 0.375, 1e-14, "One exact Newton update");
    const double gradient = 1.0 - 1.0 / x + 1.0 / (1.0 - x);
    const double root_hessian = std::hypot(1.0 / x, 1.0 / (1.0 - x));
    near(stopped.centrality_residual, std::abs(gradient) / root_hessian, 1e-13,
         "Final Newton decrement must match the returned point");

    // A failed second barrier stage must not report the initial objective,
    // a default-zero margin, or the previous stage's centrality.
    SemidefiniteProgramOptions extreme;
    extreme.barrier_growth = 1e308;
    const auto failed = solve_semidefinite_program(scalar, initial, extreme);
    check(failed.status == NumericalStatus::numerical_failure && failed.solution(0) < 0.5,
          "Arithmetic failure after a successful barrier stage");
    near(failed.objective, failed.solution(0), 1e-14, "Failure objective matches the candidate");
    near(failed.minimum_eigenvalue, failed.solution(0), 1e-14,
         "Failure margin matches the candidate");
    check(std::isinf(failed.centrality_residual) && std::isinf(failed.barrier_gap_bound),
          "Unavailable diagnostics must not imply convergence");

    // min x subject to [[x,1],[1,x]] >= 0, whose exact optimum is 1.
    SemidefiniteProgram rotated;
    rotated.objective = Vector::Ones(1);
    Matrix constant(2, 2);
    constant << 0, 1, 1, 0;
    rotated.blocks = {{constant, {Matrix::Identity(2, 2)}}};
    Vector x0(1);
    x0 << 2.0;
    options.duality_gap_tolerance = 1e-6;
    const auto rotated_result = solve_semidefinite_program(rotated, x0, options);
    check(rotated_result.complete(), "Coupled 2x2 LMI convergence");
    check(rotated_result.minimum_eigenvalue > 0.0, "2x2 candidate is feasible");
    near(rotated_result.solution(0), 1.0, 2e-5, "2x2 LMI optimum");

    // An equality represented as x=0 has no strict interior; strict-start solver must reject it.
    SemidefiniteProgram equality;
    equality.objective = Vector::Zero(1);
    Matrix negative = Matrix::Constant(1, 1, -1.0);
    equality.blocks = {{Matrix::Zero(1, 1), {Matrix::Ones(1, 1)}},
                       {Matrix::Zero(1, 1), {negative}}};
    bool rejected = false;
    Vector impossible(1);
    impossible << 0.0;
    try {
        (void)solve_semidefinite_program(equality, impossible);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Equality-only constraint rejected without strict feasible start");

    // Distinct decision variables with identical LMI coefficients have a singular barrier
    // Hessian. The factorization fast path must retain the SVD singularity check.
    SemidefiniteProgram rank_deficient;
    rank_deficient.objective = Vector::Ones(2);
    rank_deficient.blocks = {{Matrix::Ones(1, 1), {Matrix::Ones(1, 1), Matrix::Ones(1, 1)}}};
    const auto singular = solve_semidefinite_program(rank_deficient, Vector::Zero(2));
    check(singular.status == NumericalStatus::numerical_failure &&
              singular.message == "Scaled barrier Hessian is numerically singular",
          "Singular barrier Hessians must be rejected after the factorization fast path");
}

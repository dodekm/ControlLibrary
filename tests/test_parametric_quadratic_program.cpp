#include <control_library/parametric_quadratic_program.hpp>
#include <control_library/quadratic_program.hpp>

#include <algorithm>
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

template <typename Function> void require_invalid(Function function, const char* message) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

ParametricQuadraticProgram parameterized_interval() {
    ParametricQuadraticProgram problem;
    problem.H = Matrix::Ones(1, 1);
    problem.g = Vector::Zero(1);
    problem.G = (Matrix(1, 2) << -1.0, 0.0).finished();
    problem.A = (Matrix(2, 1) << -1.0, 1.0).finished();
    problem.b = Vector::Ones(2);
    problem.B = (Matrix(2, 2) << 0.0, 0.0, 0.0, 1.0).finished();
    return problem;
}

void test_piecewise_affine_interval() {
    const auto problem = parameterized_interval();
    const ExplicitParametricQuadraticProgram policy(problem);
    require(policy.preparation_status() == NumericalStatus::success &&
                policy.active_sets_examined() == 3 && policy.regions().size() == 3,
            "The interval has a free, lower bound and upper bound region");
    for (double width_parameter : {-2.0, -0.5, 0.0, 1.5}) {
        for (double target : {-3.0, -1.0, 0.0, 0.5, 1.0, 2.5, 4.0}) {
            const Vector parameter = (Vector(2) << target, width_parameter).finished();
            const auto evaluation = policy.evaluate(parameter);
            const double upper = 1.0 + width_parameter;
            const double expected = std::clamp(target, -1.0, upper);
            require(evaluation.status == NumericalStatus::success && evaluation.region_index,
                    "Feasible interval parameter must select a region");
            require(std::abs(evaluation.primal(0) - expected) < 1e-12,
                    "Interval optimum is the clipped target");
            require(std::abs(evaluation.multipliers(0) - std::max(0.0, -1.0 - target)) < 1e-12 &&
                        std::abs(evaluation.multipliers(1) - std::max(0.0, target - upper)) < 1e-12,
                    "Interval multipliers follow the active limits");
            const auto& region = policy.regions()[*evaluation.region_index];
            require((region.parameter_matrix * parameter - region.parameter_upper).maxCoeff() <
                            1e-12 &&
                        (region.primal_offset + region.primal_gain * parameter - evaluation.primal)
                                .norm() < 1e-12,
                    "Exposed halfspaces and affine law match the evaluation");
        }
    }
    const Vector impossible = (Vector(2) << 0.0, -2.5).finished();
    const auto infeasible = policy.evaluate(impossible);
    require(infeasible.status == NumericalStatus::infeasible && !infeasible.region_index,
            "Complete enumeration detects an empty interval");
}

void test_coupled_problem_against_online_qp() {
    const Matrix H = (Matrix(2, 2) << 4.0, 1.5, 1.5, 2.0).finished();
    const Vector g = (Vector(2) << -0.5, 0.25).finished();
    const Matrix G = (Matrix(2, 2) << -4.0, 0.0, 0.0, -3.0).finished();
    const Matrix A = (Matrix(4, 2) << 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0).finished();
    const Vector b = (Vector(4) << 1.0, 1.0, 1.0, 0.25).finished();
    Matrix B = Matrix::Zero(4, 2);
    B(3, 1) = 0.2;
    const ExplicitParametricQuadraticProgram policy({H, g, G, A, b, B});
    require(policy.preparation_status() == NumericalStatus::success &&
                policy.active_sets_examined() == 11,
            "Exhaustion counts independent and dependent candidates");
    QuadraticProgramOptions options;
    options.absolute_tolerance = 1e-11;
    options.relative_tolerance = 1e-11;
    const PreparedQuadraticProgram direct(H, A, options);
    const PreparedParametricQuadraticProgram online({H, g, G, A, b, B}, options);
    const Vector lower = Vector::Constant(4, -std::numeric_limits<double>::infinity());
    bool found_vertex = false;
    for (int i = -4; i <= 4; ++i) {
        for (int j = -4; j <= 4; ++j) {
            const Vector parameter = (Vector(2) << i * 0.5, j * 0.5).finished();
            const auto explicit_result = policy.evaluate(parameter);
            const Vector q = g + G * parameter;
            const Vector upper = b + B * parameter;
            const auto online_result = direct.solve(q, lower, upper);
            const auto mapped = online.solve(parameter);
            require(explicit_result.status == NumericalStatus::success &&
                        online_result.status == NumericalStatus::success &&
                        mapped.status == NumericalStatus::success,
                    "The three QP solve paths must succeed across the parameter grid");
            require((explicit_result.primal - online_result.primal).norm() < 1e-8,
                    "Explicit and online optima must agree");
            require(mapped.iterations == online_result.iterations &&
                        (mapped.primal - online_result.primal).norm() < 1e-12 &&
                        (mapped.multipliers - online_result.multipliers).norm() < 1e-12 &&
                        std::abs(mapped.primal_residual - online_result.primal_residual) < 1e-12 &&
                        std::abs(mapped.dual_residual - online_result.dual_residual) < 1e-12,
                    "Online parameter mapping must reproduce the direct prepared solve");
            require((H * explicit_result.primal + q + A.transpose() * explicit_result.multipliers)
                            .norm() < 1e-11,
                    "Explicit optimum must satisfy stationarity");
            found_vertex |=
                policy.regions()[*explicit_result.region_index].active_constraints.size() == 2;
        }
    }
    require(found_vertex, "The coupled example must exercise a rank-two active set");
}

void test_prepared_online_interval() {
    const PreparedParametricQuadraticProgram online(parameterized_interval());
    for (double width_parameter : {-0.75, 0.0, 1.5}) {
        const double upper = 1.0 + width_parameter;
        Vector warm;
        for (double target : {-3.0, 0.0, 4.0, 0.5}) {
            const Vector parameter = (Vector(2) << target, width_parameter).finished();
            const auto result = online.solve(parameter, warm);
            require(result.status == NumericalStatus::success &&
                        std::abs(result.primal(0) - std::clamp(target, -1.0, upper)) < 1e-9 &&
                        std::abs(result.multipliers(0) - std::max(0.0, -1.0 - target)) < 1e-9 &&
                        std::abs(result.multipliers(1) - std::max(0.0, target - upper)) < 1e-9,
                    "Upper-row multipliers are nonnegative on either side of the physical interval");
            warm = result.primal;
        }
    }

    // At an interior optimizer the initial zero multiplier already satisfies KKT.
    const Vector parameter = (Vector(2) << 0.25, 0.5).finished();
    const auto warm = online.solve(parameter, Vector::Constant(1, 0.25));
    require(warm.status == NumericalStatus::success && warm.iterations == 0 &&
                warm.primal(0) == 0.25 && warm.multipliers.isZero(0.0),
            "An exact interior warm start needs no iterations");
    const auto cold = online.solve(parameter);
    require(cold.status == NumericalStatus::success && cold.iterations > 0,
            "The prepared solver does not carry an earlier warm start into a later call");
}

void test_prepared_online_without_parameters_or_constraints() {
    const PreparedParametricQuadraticProgram static_box(
        {Matrix::Ones(1, 1), Vector::Constant(1, -3.0), Matrix(1, 0), Matrix::Ones(1, 1),
         Vector::Ones(1), Matrix(1, 0)});
    const auto bound = static_box.solve(Vector{});
    require(bound.status == NumericalStatus::success && std::abs(bound.primal(0) - 1.0) < 1e-9 &&
                std::abs(bound.multipliers(0) - 2.0) < 1e-9,
            "An empty parameter preserves the constant QP and upper bound");

    const PreparedParametricQuadraticProgram unconstrained(
        {2.0 * Matrix::Identity(2, 2), (Vector(2) << -2.0, 4.0).finished(),
         (Matrix(2, 1) << 1.0, -2.0).finished(), Matrix(0, 2), Vector{}, Matrix(0, 1)});
    const auto free = unconstrained.solve(Vector::Constant(1, 3.0));
    require(free.status == NumericalStatus::success &&
                (free.primal - Eigen::Vector2d(-0.5, 1.0)).norm() < 1e-9 &&
                free.multipliers.size() == 0 && free.primal_residual == 0.0,
            "The unconstrained solve uses only the affine objective");
}

void test_prepared_online_statuses() {
    QuadraticProgramOptions options;
    options.max_iterations = 1;
    const PreparedParametricQuadraticProgram limited(parameterized_interval(), options);
    const auto exhausted = limited.solve((Vector(2) << 0.25, 0.0).finished());
    require(exhausted.status == NumericalStatus::max_iterations && exhausted.iterations == 1 &&
                std::isfinite(exhausted.primal_residual) && std::isfinite(exhausted.dual_residual),
            "Exhaustion returns the available iterate and finite residuals");
    const auto conflicting = limited.solve((Vector(2) << 0.0, -3.0).finished());
    require(conflicting.status == NumericalStatus::max_iterations,
            "Budget exhaustion on conflicting nonzero rows supplies no infeasibility certificate");

    const PreparedParametricQuadraticProgram zero_row(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 1), Matrix::Zero(1, 1),
         Vector::Zero(1), Matrix::Ones(1, 1)});
    const auto infeasible = zero_row.solve(Vector::Constant(1, -1.0));
    require(infeasible.status == NumericalStatus::infeasible && infeasible.iterations == 0 &&
                infeasible.primal_residual == 1.0,
            "A negative bound on a zero row certifies infeasibility");
    require(zero_row.solve(Vector::Ones(1)).status == NumericalStatus::success,
            "A subsequent query can make the same zero row feasible");
}

void test_prepared_online_invalid_and_overflow() {
    const double infinity = std::numeric_limits<double>::infinity();
    auto invalid = parameterized_interval();
    invalid.B.resize(2, 1);
    require_invalid([&] { (void)PreparedParametricQuadraticProgram(invalid); },
                    "Mismatched affine parameter dimensions must be rejected");
    invalid = parameterized_interval();
    invalid.H.setZero();
    require_invalid([&] { (void)PreparedParametricQuadraticProgram(invalid); },
                    "The parametric solver requires a strictly positive Hessian");
    invalid = parameterized_interval();
    invalid.b(0) = infinity;
    require_invalid([&] { (void)PreparedParametricQuadraticProgram(invalid); },
                    "Nonfinite fixed coefficients must be rejected");
    QuadraticProgramOptions invalid_options;
    invalid_options.rho = 0.0;
    require_invalid(
        [&] { (void)PreparedParametricQuadraticProgram(parameterized_interval(), invalid_options); },
        "Invalid splitting options must be rejected");

    auto problem = parameterized_interval();
    problem.G(0, 0) = std::numeric_limits<double>::max();
    problem.B(1, 1) = -std::numeric_limits<double>::max();
    const PreparedParametricQuadraticProgram online(std::move(problem));
    const Vector warm = Vector::Constant(1, 0.125);
    for (const Vector& query : {(Vector(2) << 2.0, 0.0).finished(),
                                (Vector(2) << 0.0, 2.0).finished()}) {
        const auto failed = online.solve(query, warm);
        require(failed.status == NumericalStatus::numerical_failure &&
                    failed.iterations == 0 && failed.primal(0) == warm(0) &&
                    failed.multipliers.size() == 2 && failed.multipliers.isZero(0.0) &&
                    failed.primal_residual == infinity && failed.dual_residual == infinity,
                "A finite parameter that overflows affine data returns failure diagnostics");
    }
    require(online.solve(Vector::Zero(2)).status == NumericalStatus::success,
            "A failed query leaves the prepared problem usable");
    require_invalid([&] { (void)online.solve(Vector::Zero(1)); }, "Wrong parameter size must throw");
    require_invalid([&] { (void)online.solve(Vector::Constant(2, infinity)); },
                    "Nonfinite parameter data must throw");
    require_invalid([&] { (void)online.solve(Vector::Zero(2), Vector::Zero(2)); },
                    "Wrong warm-start size must throw");
    require_invalid([&] { (void)online.solve(Vector::Zero(2), Vector::Constant(1, infinity)); },
                    "Nonfinite warm-start data must throw");
}

void test_prepared_online_affine_recovery() {
    // The product alone rounds to one, but the exact affine bound is negative.
    const PreparedParametricQuadraticProgram scalar_cancellation(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 1), Matrix::Zero(1, 1),
         Vector::Constant(1, -1.0), Matrix::Constant(1, 1, 1.0 + 0x1p-52)});
    const auto infeasible = scalar_cancellation.solve(Vector::Constant(1, 1.0 - 0x1p-52));
    require(infeasible.status == NumericalStatus::infeasible && infeasible.iterations == 0 &&
                infeasible.primal_residual == 0x1p-104,
            "Fused scalar cancellation must keep the negative zero-row bound");

    // The product is outside binary64, while the exact affine bound is 2^971.
    const PreparedParametricQuadraticProgram scalar_overflow(
        {Matrix::Ones(1, 1), Vector::Constant(1, -2.0), Matrix::Zero(1, 1), Matrix::Ones(1, 1),
         Vector::Constant(1, -std::numeric_limits<double>::max()),
         Matrix::Constant(1, 1, 2.0)});
    const auto finite_bound = scalar_overflow.solve(Vector::Constant(1, 0x1p1023));
    require(finite_bound.status == NumericalStatus::success &&
                std::abs(finite_bound.primal(0) - 2.0) < 1e-10 &&
                finite_bound.multipliers.isZero(0.0) && finite_bound.primal_residual == 0.0,
            "A representable affine bound remains usable after product overflow");

    const PreparedParametricQuadraticProgram offset_cancellation(
        {Matrix::Ones(1, 1), Vector::Constant(1, -0x1p800),
         (Matrix(1, 2) << 0x1p800, 1.0).finished(), Matrix(0, 1), Vector{}, Matrix(0, 2)});
    const auto retained = offset_cancellation.solve(Vector::Ones(2), Vector::Constant(1, -1.0));
    require(retained.status == NumericalStatus::success && retained.iterations == 0 &&
                retained.primal(0) == -1.0 && retained.dual_residual == 0.0,
            "The small objective coefficient must survive large offset cancellation");

    const Matrix opposing = (Matrix(1, 2) << 2.0, -2.0).finished();
    const Vector extreme = Vector::Constant(2, 0x1p1023);
    const PreparedParametricQuadraticProgram objective_overflow(
        {Matrix::Ones(1, 1), Vector::Ones(1), opposing, Matrix(0, 1), Vector{}, Matrix(0, 2)});
    const auto cancelled_objective =
        objective_overflow.solve(extreme, Vector::Constant(1, -1.0));
    require(cancelled_objective.status == NumericalStatus::success &&
                cancelled_objective.iterations == 0 && cancelled_objective.primal(0) == -1.0 &&
                cancelled_objective.dual_residual == 0.0,
            "Opposite overflowing products leave the exact finite objective offset");

    const PreparedParametricQuadraticProgram bound_overflow(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 2), Matrix::Zero(1, 1),
         Vector::Constant(1, -1.0), opposing});
    const auto cancelled_bound = bound_overflow.solve(extreme);
    require(cancelled_bound.status == NumericalStatus::infeasible &&
                cancelled_bound.primal_residual == 1.0,
            "Opposite overflowing products leave the exact negative bound");
}

void test_prepared_online_dot_cancellation() {
    constexpr double u = 0x1p-52;
    const Matrix split = (Matrix(1, 2) << 1.0 + u, -1.0).finished();
    const Vector query = (Vector(2) << 1.0 - u, 1.0).finished();
    const PreparedParametricQuadraticProgram zero_normal(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 2), Matrix::Zero(1, 1),
         Vector::Zero(1), split});
    const auto infeasible = zero_normal.solve(query);
    require(infeasible.status == NumericalStatus::infeasible && infeasible.iterations == 0 &&
                infeasible.primal_residual == 0x1p-104,
            "Cancellation inside the dot product preserves a negative zero-normal bound");
    require(zero_normal.solve(-query).status == NumericalStatus::success &&
                zero_normal.solve(Vector::Zero(2)).status == NumericalStatus::success,
            "Positive and exact-zero bounds remain feasible");

    const Matrix amplified = 0x1p106 * split;
    const PreparedParametricQuadraticProgram constrained(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 2), Matrix::Ones(1, 1),
         Vector::Zero(1), amplified});
    const auto active = constrained.solve(query);
    require(active.status == NumericalStatus::success && std::abs(active.primal(0) + 4.0) < 1e-8 &&
                std::abs(active.multipliers(0) - 4.0) < 1e-8 && active.primal_residual < 1e-8 &&
                active.dual_residual < 1e-8,
            "An internally cancelling bound changes the primal and dual solution");

    const PreparedParametricQuadraticProgram unconstrained(
        {Matrix::Ones(1, 1), Vector::Zero(1), amplified, Matrix(0, 1), Vector{}, Matrix(0, 2)});
    const auto optimum = unconstrained.solve(query, Vector::Constant(1, 4.0));
    require(optimum.status == NumericalStatus::success && optimum.iterations == 0 &&
                optimum.primal(0) == 4.0 && optimum.dual_residual == 0.0,
            "Internal cancellation in the linear objective preserves the exact stationary point");

    constexpr double subnormal_relative_step = 0x1p-51;
    const PreparedParametricQuadraticProgram large_gain(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 2), Matrix::Zero(1, 1),
         Vector::Zero(1), (Matrix(1, 2) << 0x1p1022 * (1.0 + subnormal_relative_step), -0x1p1022)
                              .finished()});
    const auto small_parameter = large_gain.solve(
        (Vector(2) << 0x1p-1023 * (1.0 - subnormal_relative_step), 0x1p-1023).finished());
    require(small_parameter.status == NumericalStatus::infeasible &&
                small_parameter.primal_residual == 0x1p-103,
            "An underflowing screening scale must not obscure cancellation with a large gain");

    const PreparedParametricQuadraticProgram separated_scales(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 5), Matrix::Zero(1, 1),
         Vector::Zero(1), (Matrix(1, 5) << 0x1p800, 0x1p50, -0x1p-500, -0x1p800, -0x1p50)
                              .finished()});
    const auto remainder = separated_scales.solve(
        (Vector(5) << 0x1p400, 0x1p50, 0x1p-500, 0x1p400, 0x1p50).finished());
    require(remainder.status == NumericalStatus::infeasible &&
                remainder.primal_residual == 0x1p-1000,
            "Exactly cancelling larger exponent bands leave the small bound unchanged");

    const PreparedParametricQuadraticProgram small_gain(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 1), Matrix::Zero(1, 1),
         Vector::Zero(1), Matrix::Constant(1, 1, 0x1p-537)});
    const Vector warm = Vector::Constant(1, 0.125);
    const auto below_range = small_gain.solve(Vector::Constant(1, -0x1p-538), warm);
    require(below_range.status == NumericalStatus::numerical_failure &&
                below_range.iterations == 0 && below_range.primal(0) == warm(0) &&
                std::isinf(below_range.primal_residual) && std::isinf(below_range.dual_residual),
            "An unrepresentable negative bound cannot certify feasibility");
    require(small_gain.solve(Vector::Zero(1), warm).status == NumericalStatus::success,
            "A below-range query leaves the prepared problem usable");
}

void test_prepared_online_strict_positive_definiteness() {
    // Both leading principal minors are one, while the first row is not dominant.
    ParametricQuadraticProgram problem{
        (Matrix(2, 2) << 1.0, 2.0, 2.0, 5.0).finished(), Eigen::Vector2d(1.0, 3.0),
        Matrix(2, 0), Matrix(0, 2), Vector{}, Matrix(0, 0)};
    const PreparedParametricQuadraticProgram online(problem);
    const Eigen::Vector2d exact(1.0, -1.0);
    const auto result = online.solve(Vector{}, exact);
    require(result.status == NumericalStatus::success && result.iterations == 0 &&
                (result.primal - exact).norm() < 1e-14 && result.dual_residual < 1e-13,
            "A strictly positive definite non-dominant Hessian prepares and solves");

    problem.H(1, 1) = 1.0;
    require_invalid([&] { (void)PreparedParametricQuadraticProgram(problem); },
                    "Positive diagonal entries alone do not certify convexity");
}

void test_degenerate_rows_and_coverage_status() {
    const Matrix H = Matrix::Identity(2, 2);
    const Matrix A = (Matrix(3, 2) << 1.0, 0.0, 2.0, 0.0, -1.0, 0.0).finished();
    const Matrix B = (Matrix(3, 1) << 1.0, 2.0, -1.0).finished();
    const ExplicitParametricQuadraticProgram redundant(
        {H, Vector::Zero(2), Matrix::Zero(2, 1), A, Vector::Zero(3), B});
    require(redundant.preparation_status() == NumericalStatus::success &&
                redundant.active_sets_examined() == 7 && redundant.regions().size() == 4,
            "Exact dependent rows must not create active sets or obscure coverage");
    for (double theta : {-2.0, 0.0, 2.0}) {
        const auto result = redundant.evaluate(Vector::Constant(1, theta));
        require(result.status == NumericalStatus::success &&
                    std::abs(result.primal(0) - theta) < 1e-12 &&
                    std::abs(result.primal(1)) < 1e-12,
                "Opposite and redundant rows still impose the equality");
    }

    ParametricQuadraticProgramOptions options;
    options.max_active_sets = 1;
    const ExplicitParametricQuadraticProgram truncated(parameterized_interval(), options);
    require(truncated.preparation_status() == NumericalStatus::max_iterations &&
                truncated.active_sets_examined() == 1,
            "One candidate budget truncates enumeration");
    require(truncated.evaluate(Vector::Zero(2)).status == NumericalStatus::success,
            "A stored region remains valid after truncation");
    const Vector outside = (Vector(2) << 2.0, 0.0).finished();
    require(truncated.evaluate(outside).status == NumericalStatus::max_iterations,
            "An absent region after truncation leaves feasibility unresolved");
    options.max_active_sets = 3;
    require(ExplicitParametricQuadraticProgram(parameterized_interval(), options)
                    .preparation_status() == NumericalStatus::success,
            "A budget equal to the full count completes enumeration");

    const Matrix narrow = (Matrix(2, 2) << 1.0, 0.0, 1.0, 1e-4).finished();
    const Vector g = -narrow.transpose() * Vector::Ones(2);
    options.max_active_sets = 10;
    options.rank_tolerance = 1e-3;
    options.feasibility_tolerance = 1e-12;
    const ExplicitParametricQuadraticProgram uncertain(
        {H, g, Matrix::Zero(2, 0), narrow, Vector::Zero(2), Matrix::Zero(2, 0)}, options);
    require(uncertain.preparation_status() == NumericalStatus::tolerance_not_met &&
                uncertain.evaluate(Vector{}).status == NumericalStatus::tolerance_not_met,
            "A rank-sensitive missing region must leave feasibility unresolved");
}

void test_zero_constraints_and_invalid_data() {
    const ExplicitParametricQuadraticProgram free({Matrix::Constant(1, 1, 2.0),
                                                   Vector::Constant(1, -3.0), Matrix(1, 0),
                                                   Matrix(0, 1), Vector{}, Matrix(0, 0)});
    const auto result = free.evaluate(Vector{});
    require(result.status == NumericalStatus::success && std::abs(result.primal(0) - 1.5) < 1e-12 &&
                result.multipliers.size() == 0,
            "An unconstrained fixed quadratic uses the empty active set");
    require_invalid([&] { free.evaluate(Vector::Zero(1)); }, "Parameter size must match");
    auto invalid = parameterized_interval();
    invalid.H.setZero();
    require_invalid([&] { ExplicitParametricQuadraticProgram policy(invalid); },
                    "Semidefinite Hessian must be rejected");
    ParametricQuadraticProgramOptions options;
    options.max_active_sets = 0;
    require_invalid(
        [&] { ExplicitParametricQuadraticProgram policy(parameterized_interval(), options); },
        "Zero active set budget must be rejected");
}

void test_constraint_and_objective_scaling() {
    auto scaled = parameterized_interval();
    scaled.H *= 1e-14;
    scaled.G *= 1e-14;
    scaled.A.row(1) *= 1e-16;
    scaled.b(1) *= 1e-16;
    scaled.B.row(1) *= 1e-16;
    const ExplicitParametricQuadraticProgram policy(scaled);
    Vector parameter(2);
    parameter << 2.0, 0.0;
    const auto on_bound = policy.evaluate(parameter);
    require(on_bound.status == NumericalStatus::success &&
                std::abs(on_bound.primal(0) - 1.0) < 1e-12 &&
                std::abs(on_bound.multipliers(1) - 100.0) < 1e-10,
            "Changing positive objective and constraint units preserves the primal law");
}

void test_heterogeneous_curvature_dual_certificate() {
    // The true solution is independent in the two coordinates. A large
    // curvature in x0 must not enable an incorrect active bound in x1.
    for (double stiffness : {1e8, 1e10, 1e12, 1e14}) {
        Matrix H = Matrix::Identity(2, 2);
        H(0, 0) = stiffness;
        for (double row_scale : {0.01, 1., 100.}) {
            Matrix A = (Matrix(3, 2) << -1., 0., 0., -row_scale, 0., row_scale).finished();
            Vector b(3);
            b << -1., 0., row_scale;
            for (Eigen::Index p : {0, 1, 2}) {
                Matrix G = Matrix::Zero(2, p);
                if (p) G(1, 0) = -1.;
                if (p == 2) G(1, 1) = -.5;
                const Vector g = (Vector(2) << 0., p ? 0. : -2.).finished();
                const ExplicitParametricQuadraticProgram policy(
                    {H, g, G, A, b, Matrix::Zero(3, p)});
                require(policy.preparation_status() == NumericalStatus::success,
                        "Mixed-scale box preparation");
                for (double requested : {-2., 0., .25, 1., 2.}) {
                    if (p == 0 && requested != 2.) continue;
                    Vector parameter = Vector::Zero(p);
                    if (p) parameter(0) = requested;
                    if (p == 2) {
                        parameter(0) -= .5;
                        parameter(1) = 1.;
                    }
                    const auto result = policy.evaluate(parameter);
                    require(result.status == NumericalStatus::success &&
                                result.region_index.has_value(),
                            "Heterogeneous box optimum must be verified");
                    const double x1 = std::clamp(requested, 0., 1.);
                    const Vector reference = (Vector(2) << 1., x1).finished();
                    Vector dual_reference(3);
                    dual_reference << stiffness, std::max(0., -requested) / row_scale,
                                      std::max(0., requested - 1.) / row_scale;
                    require((result.primal - reference).lpNorm<Eigen::Infinity>() < 1e-8 &&
                                (result.multipliers.array() >= 0.).all() &&
                                std::abs(result.multipliers(0) / stiffness - 1.) < 1e-8 &&
                                ((result.multipliers - dual_reference).tail(2) * row_scale)
                                        .lpNorm<Eigen::Infinity>() < 1e-8,
                            "Large unrelated curvature must not hide an incorrect active bound");
                }
            }
        }
    }
}

void test_empty_scalar_region() {
    const Matrix upper_rows = Matrix::Ones(2, 1);
    const Vector bounds = Eigen::Vector2d(1., 2.);
    const ExplicitParametricQuadraticProgram policy({Matrix::Ones(1, 1), Vector::Zero(1),
                                                     -Matrix::Ones(1, 1), upper_rows, bounds,
                                                     Matrix::Zero(2, 1)});
    require(policy.active_sets_examined() == 3 && policy.regions().size() == 2,
            "The inactive loose upper bound cannot generate a nonempty interval");
    for (double theta : {-2., std::nextafter(1., 0.), 1., std::nextafter(1., 2.), 3.}) {
        const auto result = policy.evaluate(Vector::Constant(1, theta));
        require(result.status == NumericalStatus::success &&
                    std::abs(result.primal(0) - std::min(theta, 1.)) < 1e-12,
                "Scalar interval screening retains shared boundaries and unbounded regions");
    }
}

void test_repeated_box_projection_across_every_region() {
    constexpr Eigen::Index variables = 4;
    const Matrix identity = Matrix::Identity(variables, variables);
    Matrix constraints(2 * variables, variables);
    constraints.topRows(variables) = -identity;
    constraints.bottomRows(variables) = identity;
    const ExplicitParametricQuadraticProgram policy(
        {identity, Vector::Zero(variables), -identity, constraints,
         Vector::Ones(2 * variables), Matrix::Zero(2 * variables, variables)});
    require(policy.preparation_status() == NumericalStatus::success &&
                policy.regions().size() == 81,
            "The four-variable box policy must cover all 3^n active states");

    for (int encoded = 0; encoded < 81; ++encoded) {
        int state = encoded;
        Vector parameter(variables);
        Vector expected_multipliers = Vector::Zero(2 * variables);
        for (Eigen::Index coordinate = 0; coordinate < variables; ++coordinate) {
            const int active_state = state % 3;
            state /= 3;
            parameter(coordinate) = active_state == 0 ? -2.0 : (active_state == 1 ? 0.25 : 2.0);
            if (active_state == 0) {
                expected_multipliers(coordinate) = 1.0;
            } else if (active_state == 2) {
                expected_multipliers(variables + coordinate) = 1.0;
            }
        }
        const auto result = policy.evaluate(parameter);
        const Vector expected = parameter.cwiseMax(-1.0).cwiseMin(1.0);
        require(result.status == NumericalStatus::success && result.region_index &&
                    (result.primal - expected).stableNorm() < 1e-12 &&
                    (result.multipliers - expected_multipliers).stableNorm() < 1e-12,
                "Repeated region evaluation must return the exact box projection and multipliers");
    }

    const Vector boundary = (Vector(4) << 2.0, std::nextafter(1.0, 2.0), -1.0, 0.25).finished();
    const auto on_face = policy.evaluate(boundary);
    require(on_face.status == NumericalStatus::success && on_face.region_index &&
                policy.regions()[*on_face.region_index].active_constraints ==
                    std::vector<Eigen::Index>{4},
            "A large region search retains the first verified law next to a shared boundary");
}

void test_shared_boundary_order() {
    const Matrix identity = Matrix::Identity(2, 2);
    Matrix constraints(4, 2);
    constraints.topRows(2) = identity;
    constraints.bottomRows(2) = -identity;
    const ExplicitParametricQuadraticProgram policy(
        {identity, Vector::Zero(2), -identity, constraints, Vector::Ones(4), Matrix::Zero(4, 2)});
    require(policy.preparation_status() == NumericalStatus::success,
            "The box policy must prepare successfully");

    const auto check = [&](const Vector& parameter, const std::vector<Eigen::Index>& active,
                           const Vector& multipliers) {
        const auto result = policy.evaluate(parameter);
        require(result.status == NumericalStatus::success && result.region_index,
                "A shared box boundary must be covered");
        require(policy.regions()[*result.region_index].active_constraints == active,
                "The first qualifying active set must win at a shared boundary");
        require((result.primal - Vector::Ones(2)).norm() < 1e-12 &&
                    (result.multipliers - multipliers).norm() < 1e-12,
                "Boundary projection and multipliers must match the exact solution");
    };
    check((Vector(2) << 1., 1.).finished(), {}, Vector::Zero(4));
    check((Vector(2) << 2., 1.).finished(), {0}, (Vector(4) << 1., 0., 0., 0.).finished());
    check((Vector(2) << 2., 2.).finished(), {0, 1}, (Vector(4) << 1., 1., 0., 0.).finished());
}

void test_explicit_cancelling_zero_constraint() {
    constexpr double u = 0x1p-52;
    const Matrix split = 0x1p106 * (Matrix(1, 2) << 1.0 + u, -1.0).finished();
    const Vector query = (Vector(2) << 1.0 - u, 1.0).finished();
    const Vector shared = (Vector(2) << 1.0, 1.0 + u).finished();
    for (double scale : {0x1p-100, 1.0, 0x1p100}) {
        const ExplicitParametricQuadraticProgram policy(
            {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 2), Matrix::Zero(1, 1),
             Vector::Zero(1), scale * split});
        const auto infeasible = policy.evaluate(query);
        require(infeasible.status == NumericalStatus::infeasible && !infeasible.region_index &&
                    infeasible.primal.size() == 0 && infeasible.multipliers.size() == 0,
                "A negative bound on a zero normal certifies infeasibility in any units");
        for (const Vector& feasible : {(-query).eval(), shared}) {
            const auto optimum = policy.evaluate(feasible);
            require(optimum.status == NumericalStatus::success && optimum.region_index == 0 &&
                        optimum.primal(0) == 0.0 && optimum.multipliers(0) == 0.0,
                    "Positive and exact-zero bounds keep the first verified law");
        }
    }
}

void test_explicit_recovered_active_sets() {
    constexpr double u = 0x1p-52;
    const Matrix split = 0x1p106 * (Matrix(1, 2) << 1.0 + u, -1.0).finished();
    const Vector query = (Vector(2) << 1.0 - u, 1.0).finished();
    const ExplicitParametricQuadraticProgram bound(
        {Matrix::Ones(1, 1), Vector::Zero(1), Matrix::Zero(1, 2), Matrix::Ones(1, 1),
         Vector::Zero(1), split});
    const auto active = bound.evaluate(query);
    require(active.status == NumericalStatus::success && active.region_index == 1 &&
                active.primal(0) == -4.0 && active.multipliers(0) == 4.0,
            "The exact affine bound selects the active law and its multiplier");
    const auto inactive = bound.evaluate(-query);
    require(inactive.status == NumericalStatus::success && inactive.region_index == 0 &&
                inactive.primal(0) == 0.0 && inactive.multipliers(0) == 0.0,
            "The positive control selects the free law");

    Matrix G = Matrix::Zero(2, 2);
    G.row(0) = split;
    const ExplicitParametricQuadraticProgram coupled(
        {(Matrix(2, 2) << 2.0, 1.0, 1.0, 2.0).finished(), Eigen::Vector2d(0.0, -1.0), G,
         (Matrix(1, 2) << 1.0, 0.0).finished(), Vector::Ones(1), Matrix::Zero(1, 2)});
    const auto constrained = coupled.evaluate(query);
    require(constrained.status == NumericalStatus::success && constrained.region_index == 1 &&
                (constrained.primal - Eigen::Vector2d(1.0, 0.0)).norm() < 1e-13 &&
                std::abs(constrained.multipliers(0) - 2.0) < 1e-13,
            "A recovered objective can change the active set inferred from rounded halfspaces");

    const ExplicitParametricQuadraticProgram tied(
        {Matrix::Ones(1, 1), Vector::Zero(1), -split, Matrix::Ones(1, 1), Vector::Zero(1), split});
    const auto boundary = tied.evaluate(query);
    require(boundary.status == NumericalStatus::success && boundary.region_index == 0 &&
                boundary.primal(0) == -4.0 && boundary.multipliers(0) == 0.0,
            "Reconstructed laws retain enumeration order at an exact tie");

    const ExplicitParametricQuadraticProgram finite_after_overflow(
        {Matrix::Ones(1, 1), Vector::Zero(1), (Matrix(1, 3) << 0x1p800, 1.0, -0x1p800).finished(),
         Matrix(0, 1), Vector{}, Matrix(0, 3)});
    const auto recovered = finite_after_overflow.evaluate(
        (Vector(3) << 0x1p400, 1.0, 0x1p400).finished());
    require(recovered.status == NumericalStatus::success && recovered.region_index == 0 &&
                recovered.primal(0) == -1.0,
            "Overflowing affine products may cancel to a finite explicit optimum");
}

void test_region_overflow_precedence() {
    // The impossible zero row rejects the free region, but the second row's
    // parameter dot product overflows. Preserve the numerical failure status.
    const ExplicitParametricQuadraticProgram policy(
        {Matrix::Constant(1, 1, 0.25), Vector::Zero(1),
         (Matrix(1, 2) << -0.5, -0.5).finished(), (Matrix(2, 1) << 0., 1.).finished(),
         (Vector(2) << -1., 0.).finished(), Matrix::Zero(2, 2)});
    require(policy.preparation_status() == NumericalStatus::success,
            "The overflow fixture must prepare successfully");
    const auto result = policy.evaluate(Vector::Constant(2, std::ldexp(1., 1023)));
    require(result.status == NumericalStatus::numerical_failure && !result.region_index,
            "An overflowing region dot must retain numerical failure when no region qualifies");

    const ExplicitParametricQuadraticProgram recovered_but_infeasible(
        {Matrix::Constant(1, 1, 0.25), Vector::Constant(1, -0x1p1023), Matrix::Ones(1, 2),
         (Matrix(2, 1) << 1.0, -1.0).finished(), (Vector(2) << 0.0, -1.0).finished(),
         Matrix::Zero(2, 2)});
    const auto unresolved = recovered_but_infeasible.evaluate((Vector(2) << 0x1p1023, 1.0).finished());
    require(unresolved.status == NumericalStatus::numerical_failure && !unresolved.region_index,
            "Unsuccessful recovery retains overflow diagnostics from stored regions");
}

void test_large_region_search_failure_status() {
    constexpr Eigen::Index n = 4;
    const Matrix identity = Matrix::Identity(n, n);
    ParametricQuadraticProgram box{identity, Vector::Zero(n), -identity, Matrix::Zero(2 * n + 1, n),
                                    Vector::Ones(2 * n + 1), Matrix::Zero(2 * n + 1, n)};
    box.A.topRows(n) = identity;
    box.A.middleRows(n, n) = -identity;
    box.B(2 * n, 0) = 1.0;
    ParametricQuadraticProgramOptions options;
    options.max_active_sets = 40;
    const ExplicitParametricQuadraticProgram partial(box, options);
    require(partial.preparation_status() == NumericalStatus::max_iterations &&
                partial.regions().size() >= 16,
            "The budget-limited box should prepare enough regions to screen queries");
    const auto missed = partial.evaluate((Vector(n) << -2.0, 0.0, 0.0, 0.0).finished());
    require(missed.status == NumericalStatus::max_iterations && !missed.region_index,
            "Rejecting every prepared region preserves incomplete preparation status");

    box.H = 0.25 * identity;
    box.G = -0.5 * identity;
    box.b(2 * n) = -1.0;
    box.B.setZero();
    box.A.conservativeResize(2 * n + 2, n);
    box.A.bottomRows(1).setOnes();
    box.b.conservativeResize(2 * n + 2);
    box.b(2 * n + 1) = 1.0;
    box.B.conservativeResize(2 * n + 2, n);
    box.B.bottomRows(1).setZero();
    const ExplicitParametricQuadraticProgram overflowing(box);
    require(overflowing.regions().size() >= 16, "The overflow fixture supports a screened search");
    const auto failed = overflowing.evaluate(Vector::Constant(n, 0x1p1022));
    require(failed.status == NumericalStatus::numerical_failure && !failed.region_index,
            "Axis rejection must preserve a later overflow in a dense region row");

    ParametricQuadraticProgram free_coordinate{
        identity, Vector::Zero(n), Matrix::Zero(n, 2), Matrix::Zero(7, n), Vector::Ones(7),
        Matrix::Zero(7, 2)};
    free_coordinate.G(0, 0) = 0x1p800;
    free_coordinate.A.topRows(3).rightCols(3).setIdentity();
    free_coordinate.A.middleRows(3, 3).rightCols(3) = -Matrix::Identity(3, 3);
    free_coordinate.B(6, 1) = 1.0;
    const ExplicitParametricQuadraticProgram shared_rejection(free_coordinate);
    require(shared_rejection.preparation_status() == NumericalStatus::success &&
                shared_rejection.regions().size() == 27,
            "The free-coordinate fixture must enable a shared axis screen");
    require(shared_rejection.evaluate((Vector(2) << 1.0, -2.0).finished()).status ==
                NumericalStatus::infeasible,
            "A finite negative parameter-only bound rules out the query");
    require(shared_rejection.evaluate((Vector(2) << 0x1p400, -2.0).finished()).status ==
                NumericalStatus::numerical_failure,
            "Early screening must allow diagnosis of overflow outside the region halfspaces");
}

} // namespace

int main() {
    test_piecewise_affine_interval();
    test_coupled_problem_against_online_qp();
    test_prepared_online_interval();
    test_prepared_online_without_parameters_or_constraints();
    test_prepared_online_statuses();
    test_prepared_online_invalid_and_overflow();
    test_prepared_online_affine_recovery();
    test_prepared_online_dot_cancellation();
    test_prepared_online_strict_positive_definiteness();
    test_degenerate_rows_and_coverage_status();
    test_zero_constraints_and_invalid_data();
    test_constraint_and_objective_scaling();
    test_heterogeneous_curvature_dual_certificate();
    test_empty_scalar_region();
    test_repeated_box_projection_across_every_region();
    test_shared_boundary_order();
    test_explicit_cancelling_zero_constraint();
    test_explicit_recovered_active_sets();
    test_region_overflow_precedence();
    test_large_region_search_failure_status();
}

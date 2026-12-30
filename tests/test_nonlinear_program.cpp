#include <control_library/nonlinear_program.hpp>

#include "../src/nonlinear_program_internal.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void nonlinear_equality() {
    NonlinearProgram program;
    program.objective = [](const Vector& x) -> ObjectiveEvaluation {
        const Eigen::Vector2d error = x - Eigen::Vector2d(0.75, 0.);
        return {error.squaredNorm(), 2. * error};
    };
    program.constraints = [](const Vector& x) -> ValueJacobian {
        Matrix jacobian(1, 2);
        jacobian << -2. * x(0), 1.;
        return {Vector::Constant(1, x(1) - x(0) * x(0)), jacobian};
    };
    program.lower_constraints = program.upper_constraints = Vector::Zero(1);
    program.lower_variables = Eigen::Vector2d(0.1, 0.);
    program.upper_variables = Eigen::Vector2d(2.0, 3.);
    const auto fit = solve_nonlinear_program(program, Eigen::Vector2d(0.9, 0.1));
    if (!fit.complete()) {
        throw std::runtime_error(fit.message);
    }
    check(fit.solution.isApprox(Eigen::Vector2d(0.5, 0.25), 5e-5),
          "Closest feasible point on the parabola");
    check(fit.feasibility_residual <= 1e-6 && fit.stationarity_residual <= 1e-5,
          "Nonlinear equality KKT residuals");
    check(std::abs(fit.constraint_multipliers(0) + 0.5) <= 5e-5, "Signed equality multiplier");
}

void nonfinite_stationarity_cannot_certify_convergence() {
    // At the initial point the equality Jacobian is a permutation of I,
    // giving the SQP step xi=1, xj=0 and duals (2,2). At that accepted
    // point the Jacobian column j is (M, sign*M). For sign=-1 these
    // products cancel exactly even when multiplying them separately
    // overflows, and the remaining stationarity component is cross-2.
    for (bool sparse : {false, true}) {
        for (Eigen::Index i : {0, 1}) {
            const Eigen::Index j = 1 - i;
            const auto fit = [&](double M, double sign, double cross) {
                NonlinearProgram problem;
                problem.objective = [=](const Vector& x) -> ObjectiveEvaluation {
                    Vector g(2);
                    g(i) = x(i) + cross * x(j) - 3.;
                    g(j) = 5. * x(j) + cross * x(i) - 2.;
                    const double value = .5 * x(i) * x(i) + 2.5 * x(j) * x(j) +
                                         cross * x(i) * x(j) - 3. * x(i) - 2. * x(j);
                    return {value, g};
                };
                problem.constraints = [=](const Vector& x) -> ValueJacobian {
                    Vector values(2);
                    values << x(i) - 1. + (M * x(i)) * x(j),
                              (1. - x(i) + sign * M * x(i)) * x(j);
                    Matrix J(2, 2);
                    J(0, i) = 1. + M * x(j);
                    J(0, j) = M * x(i);
                    J(1, i) = (-1. + sign * M) * x(j);
                    J(1, j) = 1. - x(i) + sign * M * x(i);
                    return {values, J};
                };
                problem.lower_constraints = problem.upper_constraints = Vector::Zero(2);
                NonlinearProgramOptions options;
                options.maximum_iterations = 1;
                if (sparse) {
                    const detail::SparseConstraintCallback callback = [&](const Vector& x) {
                        auto evaluation = problem.constraints(x);
                        detail::SparseConstraintJacobian jacobian = evaluation.jacobian.sparseView();
                        return detail::SparseConstraintEvaluation{std::move(evaluation.value),
                                                                  std::move(jacobian)};
                    };
                    return detail::solve_nonlinear_program_with_hint(
                        problem, Vector::Zero(2), options, nullptr, nullptr, nullptr, &callback);
                }
                return solve_nonlinear_program(problem, Vector::Zero(2), options);
            };
            for (double M : {1e307, 1e308}) {
                const auto defective = fit(M, -1., -.5);
                check(defective.status == NumericalStatus::max_iterations && !defective.complete() &&
                          defective.iterations == 1 && defective.feasibility_residual == 0. &&
                          defective.solution(i) == 1. && defective.solution(j) == 0. &&
                          (defective.constraint_multipliers - Vector::Constant(2, 2.)).norm() < 1e-12 &&
                          defective.stationarity_residual == 2.5,
                      "Overflowing opposite dual products cannot hide a nonzero KKT component");
                const auto stationary = fit(M, -1., 2.);
                check(stationary.complete() && stationary.iterations == 1 &&
                          stationary.feasibility_residual == 0. &&
                          stationary.stationarity_residual == 0.,
                      "Exact cancellation recovers the valid KKT certificate");
            }

            const auto unrepresentable = fit(1e308, 1., -.5);
            check(unrepresentable.status == NumericalStatus::numerical_failure &&
                      !unrepresentable.complete() && std::isinf(unrepresentable.stationarity_residual),
                  "A genuinely overflowing stationarity norm must not certify convergence");
        }
    }
}

void nonlinear_inequality() {
    NonlinearProgram program;
    program.objective = [](const Vector& x) -> ObjectiveEvaluation {
        const Eigen::Vector2d error = x - Eigen::Vector2d(2., 0.);
        return {0.5 * error.squaredNorm(), error};
    };
    program.constraints = [](const Vector& x) -> ValueJacobian {
        return {Vector::Constant(1, x.squaredNorm()), 2. * x.transpose()};
    };
    program.upper_constraints = Vector::Ones(1);
    const auto fit = solve_nonlinear_program(program, Eigen::Vector2d(1.7, -0.5));
    if (!fit.complete()) {
        throw std::runtime_error(fit.message);
    }
    check(fit.solution.isApprox(Eigen::Vector2d(1., 0.), 5e-5), "Projection onto the unit disk");
    check(fit.complementarity_residual < 1e-5 &&
              std::abs(fit.constraint_multipliers(0) - 0.5) < 5e-5,
          "Active upper multiplier and complementarity");

    NonlinearProgramOptions opts;
    opts.maximum_iterations = 0;
    const auto stopped = solve_nonlinear_program(program, Eigen::Vector2d(2., 0.), opts);
    check(stopped.status == NumericalStatus::max_iterations && stopped.feasibility_residual == 3.,
          "Iteration budget preserves a diagnostic candidate");
    program.lower_constraints = Vector::Constant(1, 2.);
    bool rejected = false;
    try {
        solve_nonlinear_program(program, Eigen::Vector2d::Zero());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Inverted constraint bounds must be rejected");
}

void mixed_active_and_unbounded_rows() {
    const double inf = std::numeric_limits<double>::infinity();
    const Eigen::Vector4d target(2., -2., 3., 4.);
    Matrix jacobian(4, 4);
    jacobian << 1., 1., 0., 0.,
                1., 0., 0., 0.,
                0., 1., 1., 0.,
                0., 1., 0., 0.;
    NonlinearProgram problem;
    problem.objective = [target](const Vector& x) -> ObjectiveEvaluation {
        const Vector error = x - target;
        return {0.5 * error.squaredNorm(), error};
    };
    problem.constraints = [jacobian](const Vector& x) -> ValueJacobian {
        return {jacobian * x, jacobian};
    };
    problem.lower_constraints = Eigen::Vector4d(-inf, -inf, -inf, 0.);
    problem.upper_constraints = Eigen::Vector4d(inf, 1., inf, inf);
    problem.upper_variables = Eigen::Vector4d(inf, inf, 1., inf);

    const auto fit = solve_nonlinear_program(problem, Vector::Zero(4));
    check(fit.complete() && fit.solution.isApprox(Eigen::Vector4d(1., 0., 1., 4.), 1e-6) &&
              std::abs(fit.objective - 4.5) < 1e-6,
          "Mixed rows reach the analytical constrained minimum");
    check(fit.constraint_multipliers.isApprox(Eigen::Vector4d(0., 1., 0., -2.), 1e-6) &&
              fit.variable_multipliers.isApprox(Eigen::Vector4d(0., 0., 2., 0.), 1e-6),
          "Signed multipliers retain original constraint and variable order");
    check(fit.constraint_multipliers(0) == 0. && fit.constraint_multipliers(2) == 0. &&
              fit.variable_multipliers(3) == 0. && fit.feasibility_residual < 1e-7 &&
              fit.stationarity_residual < 1e-6 && fit.complementarity_residual < 1e-7,
          "Omitted rows have zero multipliers and the original KKT residuals are small");
}

void exact_qp_fallback_preserves_short_budget() {
    NonlinearProgram problem;
    problem.objective = [](const Vector& x) -> ObjectiveEvaluation {
        const Vector error = x - Eigen::Vector2d(0., 1.);
        return {0.5 * error.squaredNorm(), error};
    };
    problem.constraints = [](const Vector& x) -> ValueJacobian {
        return {Eigen::Vector2d(x(0), 0.), (Matrix(2, 2) << 1., 0., 0., 0.).finished()};
    };
    // Keep an inequality so the test exercises the splitting solver.
    problem.lower_constraints = Eigen::Vector2d(0., -std::numeric_limits<double>::infinity());
    problem.upper_constraints = Eigen::Vector2d(0., 2.);
    const Vector initial = Vector::Zero(2);
    NonlinearProgramOptions options;
    options.quadratic_program.max_iterations = 1;
    // The full ADMM system has a free identity row on x(1). Choose rho so
    // the first relaxed update of that coordinate is 1.6 / 1.6 = 1.
    // Without that row it is approximately 1.6 and fails stationarity.
    options.quadratic_program.rho = 0.6 - options.quadratic_program.sigma;
    const auto recovered = solve_nonlinear_program(problem, initial, options);
    check(recovered.complete() && recovered.solution.isApprox(Eigen::Vector2d(0., 1.), 1e-10),
          "The full exact QP recovers when the compact QP exhausts its budget");

    options.quadratic_program.rho = 0.1;
    const auto stopped = solve_nonlinear_program(problem, initial, options);
    check(stopped.status == NumericalStatus::tolerance_not_met && stopped.solution.isZero(0.) &&
              stopped.iterations == 0 && stopped.constraint_multipliers.isZero(0.) &&
              stopped.variable_multipliers.isZero(0.),
          "QP budget exhaustion keeps the initial candidate and its multipliers");
}

void direct_equality_qp_with_fixing() {
    const double inf = std::numeric_limits<double>::infinity();
    for (double scale : {0x1p-30, 1., 0x1p30}) {
        NonlinearProgram problem;
        problem.objective = [](const Vector& x) -> ObjectiveEvaluation {
            const Vector error = x + Eigen::Vector3d(1., 2., 3.);
            return {0.5 * error.squaredNorm(), error};
        };
        problem.constraints = [scale](const Vector& x) -> ValueJacobian {
            Matrix jacobian(2, 3);
            jacobian << 0., 1., 0., scale, scale, 0.;
            return {Eigen::Vector2d(x(1), scale * (x(0) + x(1))), jacobian};
        };
        problem.lower_constraints = Eigen::Vector2d(-inf, scale);
        problem.upper_constraints = Eigen::Vector2d(inf, scale);
        problem.lower_variables = Eigen::Vector3d(-inf, -inf, 0.);
        problem.upper_variables = Eigen::Vector3d(inf, inf, 0.);
        NonlinearProgramOptions options;
        options.quadratic_program.max_iterations = 1;
        const auto fit = solve_nonlinear_program(problem, Vector::Zero(3), options);
        check(fit.complete() && fit.iterations == 1 &&
                  fit.solution.isApprox(Eigen::Vector3d(1., 0., 0.), 1e-12),
              "Direct equality step reaches the analytical optimum with a fixed variable");
        check(fit.constraint_multipliers(0) == 0. &&
                  std::abs(scale * fit.constraint_multipliers(1) + 2.) < 1e-12 &&
                  fit.variable_multipliers.isApprox(Eigen::Vector3d(0., 0., -3.), 1e-12) &&
                  fit.stationarity_residual < 1e-12 && fit.feasibility_residual < 1e-6,
              "Direct solve restores signed equality multipliers to their original units");

        options.quadratic_program.rho = 0.;
        bool rejected = false;
        try {
            (void)solve_nonlinear_program(problem, Vector::Zero(3), options);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "Direct equality path preserves invalid QP option checks");
    }
}

void dependent_equality_rows() {
    NonlinearProgram problem;
    problem.objective = [](const Vector& x) -> ObjectiveEvaluation {
        return {0.5 * x.squaredNorm(), x};
    };
    problem.constraints = [](const Vector& x) -> ValueJacobian {
        Matrix rows(2, 2);
        rows << 1., 1., 2., 2.;
        return {rows * x, rows};
    };
    problem.lower_constraints = problem.upper_constraints = Eigen::Vector2d(1., 2.);
    const auto fit = solve_nonlinear_program(problem, Vector::Zero(2));
    check(fit.complete() && fit.solution.isApprox(Eigen::Vector2d(0.5, 0.5), 1e-7) &&
              std::abs(fit.constraint_multipliers(0) + 2. * fit.constraint_multipliers(1) + 0.5) <
                  1e-6 && fit.feasibility_residual < 1e-7,
          "Dependent equalities fall back and satisfy the original KKT equations");
}

void elastic_step_after_inconsistent_linearization() {
    const double inf = std::numeric_limits<double>::infinity();
    NonlinearProgram problem;
    problem.objective = [](const Vector& x) -> ObjectiveEvaluation {
        const double error = x(0) - 1.;
        return {0.5 * error * error, Vector::Constant(1, error)};
    };
    problem.constraints = [](const Vector& x) -> ValueJacobian {
        const double y = x(0);
        return {Eigen::Vector2d(y, y * y), Eigen::Vector2d(1., 2. * y)};
    };
    problem.lower_constraints = Eigen::Vector2d(-inf, 1.);
    problem.upper_constraints = Eigen::Vector2d(inf, 1.);
    NonlinearProgramOptions options;
    options.maximum_iterations = 1;
    const auto fit = solve_nonlinear_program(problem, Vector::Zero(1), options);
    check(fit.iterations == 1 && std::abs(fit.solution(0) - 1.) < 1e-6 &&
              fit.feasibility_residual < 1e-6 && fit.constraint_multipliers(0) == 0.,
          "The elastic step recovers when the linearized equality is inconsistent");
}

void ill_scaled_unconstrained_quadratic() {
    Matrix hessian = Matrix::Zero(2, 2);
    hessian.diagonal() << 1e-3, 1e3;
    const Vector target = (Vector(2) << 2.0, -0.5).finished();

    NonlinearProgram problem;
    problem.objective = [hessian, target](const Vector& x) -> ObjectiveEvaluation {
        const Vector error = x - target;
        return {0.5 * error.dot(hessian * error), hessian * error};
    };
    // This callback returns a value but has no finite lower or upper limit.
    // It must not turn the unconstrained SQP subproblem into a constrained one.
    problem.constraints = [](const Vector& x) -> ValueJacobian {
        return {Vector::Constant(1, x.sum()), Matrix::Ones(1, x.size())};
    };
    NonlinearProgramOptions options;
    options.optimality_tolerance = 1e-8;
    const Vector initial = (Vector(2) << -1.0, 3.0).finished();
    const auto fit = solve_nonlinear_program(problem, initial, options);
    check(fit.complete(), "Ill-scaled unconstrained quadratic completes");
    check((fit.solution - target).norm() < 2e-6,
          "Unconstrained SQP quadratic agrees with its analytical minimizer");
    check(fit.feasibility_residual == 0.0 && fit.stationarity_residual < 1e-8 &&
              fit.complementarity_residual == 0.0,
          "Unconstrained SQP diagnostics retain feasible KKT residuals");
    check(fit.constraint_multipliers.size() == 1 && fit.constraint_multipliers(0) == 0.0 &&
              fit.variable_multipliers.isZero(0.0),
          "Unbounded rows have zero multipliers in the unconstrained SQP path");
}

void coupled_box_constrained_quadratic() {
    Matrix hessian(2, 2);
    hessian << 2.0, 1.0, 1.0, 2.0;
    const Vector target = (Vector(2) << 2.0, -1.0).finished();
    NonlinearProgram problem;
    problem.objective = [hessian, target](const Vector& x) -> ObjectiveEvaluation {
        const Vector error = x - target;
        return {0.5 * error.dot(hessian * error), hessian * error};
    };
    problem.lower_variables = (Vector(2) << -std::numeric_limits<double>::infinity(), 0.0).finished();
    problem.upper_variables = (Vector(2) << 1.0, std::numeric_limits<double>::infinity()).finished();
    const Vector expected = (Vector(2) << 1.0, 0.0).finished();

    const auto fit = solve_nonlinear_program(problem, (Vector(2) << 0.0, 1.0).finished());
    check(fit.complete(), "Coupled box-constrained quadratic completes");
    check((fit.solution - expected).norm() < 1e-6,
          "Coupled box-constrained quadratic reaches its analytical corner");
    check(std::abs(fit.objective - 1.0) < 1e-6 && fit.constraint_multipliers.size() == 0 &&
              (fit.variable_multipliers - (Vector(2) << 1.0, -1.0).finished()).norm() < 2e-6,
          "Coupled box QP objective and signed bound multipliers agree with KKT equations");
    check(fit.feasibility_residual == 0.0 && fit.stationarity_residual < 1e-6 &&
              fit.complementarity_residual < 1e-6,
          "Coupled box QP meets feasibility, stationarity, and complementarity tolerances");

    problem.lower_variables(0) = problem.upper_variables(0) = 1.0;
    const auto fixed = solve_nonlinear_program(problem, (Vector(2) << -1.0, 1.0).finished());
    check(fixed.complete() && (fixed.solution - expected).norm() < 1e-6,
          "Fixed variables remain feasible in the box-constrained fast path");
    check(fixed.stationarity_residual < 1e-6 && fixed.complementarity_residual < 1e-6,
          "Fixed-bound multipliers preserve the constrained KKT diagnostics");
}

void accepted_box_point_uses_actual_gradient_at_iteration_limit() {
    // The QP curvature starts at identity; the true Hessian is 2. Thus
    // the one-step corner QP multiplier is +/-3 whereas the actual KKT
    // multiplier at the accepted point is +/-2. No second update is needed.
    for (double sign : {-1., 1.}) {
        NonlinearProgram p;
        Eigen::Index calls = 0;
        p.objective = [&](const Vector& x) -> ObjectiveEvaluation {
            ++calls;
            const double error = x(0) - 2. * sign;
            return {error * error, Vector::Constant(1, 2. * error)};
        };
        p.lower_variables = Vector::Constant(1, std::min(0., sign));
        p.upper_variables = Vector::Constant(1, std::max(0., sign));
        NonlinearProgramOptions o;
        o.maximum_iterations = 0;
        const auto initial = solve_nonlinear_program(p, Vector::Constant(1, 2. * sign), o);
        check(initial.complete() && initial.solution(0) == sign &&
                  initial.variable_multipliers(0) == 2. * sign && initial.objective == 1. &&
                  initial.stationarity_residual == 0. && initial.feasibility_residual == 0. &&
                  initial.complementarity_residual == 0. && initial.iterations == 0 &&
                  initial.function_evaluations == 1 && calls == 1,
              "Zero-update check certifies the projected active-bound optimum with its true gradient");
        calls = 0;
        const auto wrong = solve_nonlinear_program(p, Vector::Zero(1), o);
        check(!wrong.complete() && wrong.status == NumericalStatus::max_iterations &&
                  wrong.solution(0) == 0. && wrong.stationarity_residual == 4. && calls == 1,
              "An active bound with the wrong gradient sign does not certify stationarity");
        calls = 0;
        o.maximum_iterations = 1;
        const auto last = solve_nonlinear_program(p, Vector::Zero(1), o);
        check(last.complete() && last.solution(0) == sign && last.objective == 1. &&
                  last.variable_multipliers(0) == 2. * sign && last.stationarity_residual == 0. &&
                  last.feasibility_residual == 0. && last.complementarity_residual == 0. &&
                  last.iterations == 1 && last.function_evaluations == 2 && calls == 2,
              "The final allowed accepted bound uses the actual KKT multiplier without another QP");
    }

    const double inf = std::numeric_limits<double>::infinity();
    NonlinearProgram mixed;
    const Vector point = (Vector(5) << 1., -1., 0.5, 0., 4.).finished();
    const Vector target = (Vector(5) << 2., -2., 2.5, 0., 4.).finished();
    mixed.lower_variables = (Vector(5) << -inf, -1., .5, -1., -inf).finished();
    mixed.upper_variables = (Vector(5) << 1., inf, .5, 1., inf).finished();
    mixed.objective = [target](const Vector& x) -> ObjectiveEvaluation {
        const Vector e = x - target;
        return {e.squaredNorm(), 2. * e};
    };
    NonlinearProgramOptions o;
    o.maximum_iterations = 0;
    const auto at = solve_nonlinear_program(mixed, point, o);
    check(at.complete() && at.iterations == 0 && at.function_evaluations == 1 &&
              (at.variable_multipliers - (Vector(5) << 2., -2., 4., 0., 0.).finished()).norm() == 0. &&
              at.stationarity_residual == 0. && at.feasibility_residual == 0. &&
              at.complementarity_residual == 0.,
          "Lower, upper, fixed, interior and unbounded coordinates use their exact box KKT cone");
    Vector nonstationary = point;
    nonstationary(3) = 0.25;
    const auto fail = solve_nonlinear_program(mixed, nonstationary, o);
    check(fail.status == NumericalStatus::max_iterations && !fail.complete() &&
              fail.iterations == 0 && fail.function_evaluations == 1 &&
              fail.stationarity_residual > o.optimality_tolerance,
          "Free nonstationary components prevent a mixed-bound KKT certificate");
    mixed.constraints = [](const Vector& x) -> ValueJacobian {
        Matrix jacobian = Matrix::Zero(1, 5);
        jacobian(0, 4) = 1.;
        return {Vector::Constant(1, x(4)), std::move(jacobian)};
    };
    mixed.lower_constraints = mixed.upper_constraints = Vector::Zero(1);
    const auto constrained = solve_nonlinear_program(mixed, point, o);
    check(constrained.status == NumericalStatus::max_iterations && !constrained.complete() &&
              constrained.feasibility_residual == 4. && constrained.iterations == 0 &&
              constrained.function_evaluations == 1,
          "A nonlinear constraint row retains the original constrained diagnostics");
}

void box_quadratic_matches_enumerated_kkt_reference() {
    Matrix hessian(3, 3);
    hessian << 4.0, 1.0, -0.5, 1.0, 2.0, 0.4, -0.5, 0.4, 3.0;
    const Vector target = (Vector(3) << 1.5, -1.2, 0.8).finished();
    const Vector lower = (Vector(3) << -0.2, -0.5, -1.0).finished();
    const Vector upper = (Vector(3) << 0.8, 0.4, 0.6).finished();
    const Vector linear = -hessian * target;

    Vector reference;
    bool found_kkt_point = false;
    Eigen::Index reference_active_bounds = 0;
    for (int encoded_active_set = 0; encoded_active_set < 27 && !found_kkt_point;
         ++encoded_active_set) {
        int code = encoded_active_set;
        std::vector<int> sides(3);
        std::vector<Eigen::Index> free_indices;
        Vector candidate(3);
        for (Eigen::Index index = 0; index < 3; ++index) {
            sides[static_cast<std::size_t>(index)] = code % 3;
            code /= 3;
            if (sides[static_cast<std::size_t>(index)] == 0) {
                free_indices.push_back(index);
            } else if (sides[static_cast<std::size_t>(index)] == 1) {
                candidate(index) = lower(index);
            } else {
                candidate(index) = upper(index);
            }
        }

        if (!free_indices.empty()) {
            const Eigen::Index free_count = static_cast<Eigen::Index>(free_indices.size());
            Matrix free_hessian(free_count, free_count);
            Vector free_right_hand_side(free_count);
            for (Eigen::Index row = 0; row < free_count; ++row) {
                const Eigen::Index source_row = free_indices[static_cast<std::size_t>(row)];
                free_right_hand_side(row) = -linear(source_row);
                for (Eigen::Index column = 0; column < 3; ++column) {
                    if (sides[static_cast<std::size_t>(column)] != 0)
                        free_right_hand_side(row) -= hessian(source_row, column) * candidate(column);
                }
                for (Eigen::Index column = 0; column < free_count; ++column)
                    free_hessian(row, column) =
                        hessian(source_row, free_indices[static_cast<std::size_t>(column)]);
            }
            const Vector free_solution = free_hessian.ldlt().solve(free_right_hand_side);
            for (Eigen::Index row = 0; row < free_count; ++row)
                candidate(free_indices[static_cast<std::size_t>(row)]) = free_solution(row);
        }

        if (!candidate.allFinite())
            continue;
        const Vector gradient = hessian * candidate + linear;
        bool satisfies_kkt = true;
        for (Eigen::Index index = 0; index < 3; ++index) {
            const int side = sides[static_cast<std::size_t>(index)];
            if (side == 0)
                satisfies_kkt = satisfies_kkt && candidate(index) >= lower(index) - 1e-10 &&
                                candidate(index) <= upper(index) + 1e-10 &&
                                std::abs(gradient(index)) < 1e-10;
            else if (side == 1)
                satisfies_kkt = satisfies_kkt && gradient(index) >= -1e-10;
            else
                satisfies_kkt = satisfies_kkt && gradient(index) <= 1e-10;
        }
        if (satisfies_kkt) {
            reference = candidate;
            reference_active_bounds = static_cast<Eigen::Index>(
                std::count_if(sides.begin(), sides.end(), [](int side) { return side != 0; }));
            found_kkt_point = true;
        }
    }
    check(found_kkt_point && reference_active_bounds == 2,
          "Exhaustive enumeration finds the expected two-active-bound KKT solution");

    NonlinearProgram problem;
    problem.objective = [hessian, target](const Vector& x) -> ObjectiveEvaluation {
        const Vector error = x - target;
        return {0.5 * error.dot(hessian * error), hessian * error};
    };
    problem.lower_variables = lower;
    problem.upper_variables = upper;
    const auto fit = solve_nonlinear_program(problem, Vector::Zero(3));
    check(fit.complete() && (fit.solution - reference).norm() < 2e-6,
          "Bound-only SQP direction matches an exhaustive KKT reference");
    check(fit.feasibility_residual < 1e-10 && fit.stationarity_residual < 1e-6 &&
              fit.complementarity_residual < 1e-6,
          "Bound-only SQP diagnostics meet feasibility and KKT tolerances");
    for (Eigen::Index index = 0; index < 3; ++index) {
        if (std::abs(reference(index) - lower(index)) < 1e-8)
            check(fit.variable_multipliers(index) <= 1e-6,
                  "Lower-bound multiplier has the documented nonpositive sign");
        else if (std::abs(reference(index) - upper(index)) < 1e-8)
            check(fit.variable_multipliers(index) >= -1e-6,
                  "Upper-bound multiplier has the documented nonnegative sign");
        else
            check(std::abs(fit.variable_multipliers(index)) < 1e-6,
                  "Free variable has a zero bound multiplier");
    }
}

void badly_scaled_box_quadratic() {
    Matrix hessian = Matrix::Zero(2, 2);
    hessian.diagonal() << 1e-6, 1e6;
    const Vector target = (Vector(2) << 2.0, -1e-3).finished();
    NonlinearProgram problem;
    problem.objective = [hessian, target](const Vector& x) -> ObjectiveEvaluation {
        const Vector error = x - target;
        return {0.5 * error.dot(hessian * error), hessian * error};
    };
    problem.lower_variables = (Vector(2) << -std::numeric_limits<double>::infinity(), 0.0).finished();
    problem.upper_variables = (Vector(2) << 1.0, std::numeric_limits<double>::infinity()).finished();
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-9;
    options.optimality_tolerance = 1e-8;
    options.maximum_iterations = 500;
    const auto fit = solve_nonlinear_program(
        problem, (Vector(2) << 0.99, 1e-5).finished(), options);
    check(fit.complete(), "Badly scaled bound-constrained quadratic completes");
    check((fit.solution - (Vector(2) << 1.0, 0.0).finished()).norm() < 2e-5,
          "Badly scaled box QP retains the analytical active-bound solution");
    check(fit.feasibility_residual <= options.feasibility_tolerance &&
              fit.stationarity_residual <= options.optimality_tolerance &&
              fit.complementarity_residual <= options.optimality_tolerance,
          "Badly scaled box QP returns scaled KKT diagnostics within options");
    check(fit.variable_multipliers(0) >= 0.0 && fit.variable_multipliers(1) <= 0.0,
          "Badly scaled box QP preserves upper/lower multiplier signs");
}

void ill_conditioned_unconstrained_quadratic() {
    Matrix hessian = Matrix::Zero(2, 2);
    hessian.diagonal() << 1e-6, 1e6;
    const Vector target = (Vector(2) << 1.0, 1e-3).finished();
    NonlinearProgram problem;
    problem.objective = [hessian, target](const Vector& x) -> ObjectiveEvaluation {
        const Vector error = x - target;
        return {0.5 * error.dot(hessian * error), hessian * error};
    };
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-8;
    options.maximum_iterations = 500;
    const auto fit = solve_nonlinear_program(problem, Vector::Zero(2), options);
    check(fit.complete(), "Ill-conditioned unconstrained quadratic reports success");
    check((fit.solution - target).norm() < 1e-3,
          "Ill-conditioned unconstrained quadratic retains forward accuracy separately from residual");
    check(fit.stationarity_residual <= options.optimality_tolerance,
          "Ill-conditioned unconstrained quadratic meets the requested stationarity tolerance");
}

void predicted_active_side_fallback() {
    static constexpr Eigen::Index n = 16;
    const auto constraints = [](const Vector& x) {
        ValueJacobian out{Vector(n), Matrix::Zero(n, n)};
        out.value.head(n - 2) = x.head(n - 2);
        out.jacobian.topLeftCorner(n - 2, n - 2).setIdentity();
        out.value(n - 2) = x(n - 2) + 0.1 * x(0) + 0.05 * x(n - 1) * x(n - 1);
        out.value(n - 1) = x(n - 1) + 0.08 * x(1) + 0.06 * x(0) * x(0);
        out.jacobian(n - 2, n - 2) = 1.0;
        out.jacobian(n - 2, 0) = 0.1;
        out.jacobian(n - 2, n - 1) = 0.1 * x(n - 1);
        out.jacobian(n - 1, n - 1) = 1.0;
        out.jacobian(n - 1, 1) = 0.08;
        out.jacobian(n - 1, 0) = 0.12 * x(0);
        return out;
    };
    Vector dual = Vector::Zero(n);
    dual(n - 2) = 0.4;
    dual(n - 1) = -0.3;
    NonlinearProgram problem;
    problem.constraints = constraints;
    problem.objective = [constraints, dual](const Vector& x) {
        const auto evaluated = constraints(x);
        return ObjectiveEvaluation{0.5 * x.squaredNorm() - dual.dot(evaluated.value),
                                   x - evaluated.jacobian.transpose() * dual};
    };
    problem.lower_constraints = Vector::Zero(n);
    problem.upper_constraints = Vector::Zero(n);
    problem.lower_constraints(n - 2) = -0.5;
    problem.upper_constraints(n - 1) = 0.5;
    Vector initial = Vector::Zero(n);
    // The lower contact at the start has the opposite sign from the
    // unique multiplier of this row at the solution.
    initial(n - 2) = -0.5;
    const auto result = solve_nonlinear_program(problem, initial);
    check(result.complete() && result.solution.stableNorm() < 2e-6,
          "A rejected lower-contact prediction falls back and reaches the upper side");
    check((result.constraint_multipliers - dual).stableNorm() < 2e-6 &&
              result.feasibility_residual < 1e-7 && result.stationarity_residual < 1e-6,
          "The predicted active set still requires signed original-coordinate KKT checks");
}

void dense_box_free_coordinates() {
    constexpr Eigen::Index n = 24;
    const Matrix hessian = Vector::LinSpaced(n, 0.8, 2.4).asDiagonal().toDenseMatrix() +
                           (0.32 / n) * Matrix::Ones(n, n);
    Vector expected = Vector::LinSpaced(n, -0.05, 0.05), dual = Vector::Zero(n);
    for (Eigen::Index i = 0; i < 18; ++i) {
        expected(i) = i % 2 == 0 ? 0.3 : -0.3;
        dual(i) = i % 2 == 0 ? 0.6 : -0.52;
    }
    const Vector gradient = -hessian * expected - dual;
    NonlinearProgram problem;
    problem.lower_variables = Vector::Constant(n, -0.3);
    problem.upper_variables = Vector::Constant(n, 0.3);
    problem.objective = [hessian, gradient](const Vector& x) {
        const Vector hx = hessian * x;
        return ObjectiveEvaluation{0.5 * x.dot(hx) + gradient.dot(x), hx + gradient};
    };
    NonlinearProgramOptions options;
    options.feasibility_tolerance = 1e-8;
    options.optimality_tolerance = 1e-7;
    const auto fit = solve_nonlinear_program(problem, Vector::Zero(n), options);
    check(fit.complete() && (fit.solution - expected).stableNorm() < 2e-6,
          "Dense box SQP recovers the planted free and active coordinates");
    check((fit.variable_multipliers - dual).stableNorm() < 2e-6,
          "Free principal solve preserves signed bound multipliers");
}

} // namespace

int main() try {
    nonlinear_equality();
    nonlinear_inequality();
    nonfinite_stationarity_cannot_certify_convergence();
    mixed_active_and_unbounded_rows();
    exact_qp_fallback_preserves_short_budget();
    direct_equality_qp_with_fixing();
    dependent_equality_rows();
    elastic_step_after_inconsistent_linearization();
    ill_scaled_unconstrained_quadratic();
    coupled_box_constrained_quadratic();
    accepted_box_point_uses_actual_gradient_at_iteration_limit();
    box_quadratic_matches_enumerated_kkt_reference();
    badly_scaled_box_quadratic();
    ill_conditioned_unconstrained_quadratic();
    predicted_active_side_fallback();
    dense_box_free_coordinates();
} catch (const std::exception& error) {
    std::cerr << "Nonlinear program test failure: " << error.what() << '\n';
    return 1;
}

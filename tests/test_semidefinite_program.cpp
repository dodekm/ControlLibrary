#include <control_library/semidefinite_program.hpp>

#include <Eigen/LU>

#include <cmath>
#include <limits>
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

void exact_affine_interior() {
    const auto scalar=[](double v) { return Matrix::Constant(1,1,v); };
    const double d=0x1p-56,t=0x1p30;
    SemidefiniteProgramOptions options;
    options.initial_barrier_parameter=t;
    options.max_newton_iterations=1;
    options.max_outer_iterations=1;
    SemidefiniteProgram infeasible;
    infeasible.objective.resize(3);
    infeasible.objective<<(0x1p57+0x1p53)/t,(-0x1p57+0x1p53)/t,0x1p58/t;
    infeasible.blocks={{scalar(-d),{scalar(1.),scalar(-1.),scalar(1.)}},
                       {scalar(-std::nextafter(1.,0.)),{scalar(1.),scalar(0.),scalar(0.)}},
                       {scalar(-std::nextafter(1.,0.)),{scalar(0.),scalar(1.),scalar(0.)}},
                       {scalar(0.),{scalar(0.),scalar(0.),scalar(1.)}}};
    Vector x(3);x<<1.,1.,d/2.;
    const auto rejects=[&](const SemidefiniteProgram& p,const Vector& q) {
        try {(void)solve_semidefinite_program(p,q,options);}
        catch(const std::invalid_argument&) {return true;}
        return false;
    };
    // True first slack is -2^-57, despite the positive rounded ordered
    // sum; the old barrier even reported centered success with gap 2^-28.
    check(rejects(infeasible,x),"An exactly negative affine slack is not a strict SDP initial point");
    x(2)=d;
    check(rejects(infeasible,x),"An exactly zero affine slack is not a strict SDP initial point");
    // A dense block must not hide a negative diagonal behind a normal scale.
    auto matrix_infeasible=infeasible;
    auto& block=matrix_infeasible.blocks.front();
    block.constant=Matrix::Zero(2,2);block.constant.diagonal()<<-d,1.;
    for(Eigen::Index j=0;j<3;++j) {
        const double v=infeasible.blocks.front().coefficients[static_cast<std::size_t>(j)](0,0);
        block.coefficients[static_cast<std::size_t>(j)]=Matrix::Zero(2,2);
        block.coefficients[static_cast<std::size_t>(j)](0,0)=v;
    }
    x(2)=d/2.;
    check(rejects(matrix_infeasible,x),"A large unrelated diagonal cannot hide an exactly negative affine cell");

    // A genuinely symmetric off-diagonal cancellation can also hide a
    // negative eigenvalue with both diagonals strictly positive.
    SemidefiniteProgram off_diagonal;
    off_diagonal.objective=Vector::Zero(2);
    Matrix C=Matrix::Zero(2,2),A=Matrix::Zero(2,2);
    C.diagonal().setConstant(d);C(0,1)=C(1,0)=2.*d;A(0,1)=A(1,0)=1.;
    off_diagonal.blocks={{C,{A,-A}}};
    check(rejects(off_diagonal,Vector::Ones(2)),
          "Exact symmetric off-diagonal replay rejects eigenvalues -delta and 3*delta");
    off_diagonal.blocks.front().constant(0,1)=off_diagonal.blocks.front().constant(1,0)=d/2.;
    const auto off_ok=solve_semidefinite_program(off_diagonal,Vector::Ones(2),options);
    check(off_ok.solution==Vector::Ones(2)&&off_ok.minimum_eigenvalue>0.&&
          std::abs(off_ok.minimum_eigenvalue-d/2.)<=d*1e-14,
          "Positive exact symmetric counterpart retains its physical eigenvalue margin");

    // True first slack +2^-56 was rounded to zero before cancellation.
    // The objective makes the exact barrier gradient zero at (1,1), with
    // two independent strictly positive constraints ensuring a full Hessian.
    SemidefiniteProgram positive;
    positive.objective.resize(2);
    positive.objective<<(0x1p56+0x1p53)/t,(-0x1p56+0x1p53)/t;
    positive.blocks={{scalar(d),{scalar(1.),scalar(-1.)}},
                     {scalar(-std::nextafter(1.,0.)),{scalar(1.),scalar(0.)}},
                     {scalar(-std::nextafter(1.,0.)),{scalar(0.),scalar(1.)}}};
    const Vector initial=Vector::Ones(2);
    const auto fit=solve_semidefinite_program(positive,initial,options);
    check(fit.complete()&&fit.solution==initial&&fit.minimum_eigenvalue==d&&
          fit.centrality_residual==0.&&fit.barrier_gap_bound==3./t,
          "Exact positive affine slack retains the centered strict solution and margin");

    // Individual affine products overflow but the exact block is 1.
    // The subsequent huge barrier derivatives may fail; the represented
    // interior point and final physical slack must not be discarded.
    const double max=std::numeric_limits<double>::max();
    SemidefiniteProgram wide{Vector::Zero(2),{{scalar(1.),{scalar(max),scalar(-max)}}}};
    const auto range=solve_semidefinite_program(wide,Vector::Constant(2,2.),options);
    check(!range.complete()&&range.status==NumericalStatus::numerical_failure&&
          range.minimum_eigenvalue==1.,
          "Finite exact affine cancellation survives overflowing products before derivative failure");
    SemidefiniteProgram overflow{Vector::Zero(1),{{scalar(0.),{scalar(max)}}}};
    check(rejects(overflow,Vector::Constant(1,2.)),"Unrepresentable true affine overflow cannot certify the interior");
    const double tiny=std::numeric_limits<double>::denorm_min();
    SemidefiniteProgram unrepresentable{Vector::Zero(1),{{scalar(0.),{scalar(.5)}}}};
    check(rejects(unrepresentable,Vector::Constant(1,tiny)),
          "Unrepresentable physical half-subnormal slack is unresolved, not a strict zero");
    SemidefiniteProgram representable{Vector::Zero(1),{{scalar(0.),{scalar(1.)}}}};
    const auto tiny_fit=solve_semidefinite_program(representable,Vector::Constant(1,tiny),options);
    check(!tiny_fit.complete()&&tiny_fit.minimum_eigenvalue==tiny,
          "Exactly represented positive subnormal slack survives the affine check");
}

} // namespace

int main() {
    exact_affine_interior();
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

    // For min x on x>0 the Newton update is x(2-t*x). With one
    // update, the dimensionless centering error shrinks from 2^-9 to 2^-18.
    SemidefiniteProgram positive{Vector::Ones(1), {lower}};
    SemidefiniteProgramOptions last_step;
    last_step.initial_barrier_parameter = 0x1p24;
    last_step.max_newton_iterations = 1;
    last_step.max_outer_iterations = 1;
    const auto at_limit = solve_semidefinite_program(
        positive, Vector::Constant(1, (1.0 - 0x1p-9) / last_step.initial_barrier_parameter),
        last_step);
    check(at_limit.complete() && at_limit.iterations == 1,
          "Centering on the final allowed update must count as convergence");
    near(at_limit.solution(0), (1.0 - 0x1p-18) / last_step.initial_barrier_parameter, 1e-20,
         "Do not take another step at the budget boundary");
    near(at_limit.centrality_residual, 0x1p-18, 1e-14,
         "Final-point decrement from the one-dimensional analytic formula");
    near(at_limit.barrier_gap_bound, 0x1p-24, 1e-20, "Centered final gap");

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

    // det((10,7)*(10,7)') = 0 exactly. An LLT of the scaled constant
    // may nevertheless return a tiny positive second pivot from roundoff.
    for (const int exponent : {-200, 0, 200}) {
        const double unit = std::ldexp(1.0, exponent);
        Matrix boundary(2, 2);
        boundary << 100.0, 70.0, 70.0, 49.0;
        SemidefiniteProgram p{Vector::Ones(1),
                              {lower, {unit * boundary, {Matrix::Zero(2, 2)}}}};
        const Vector start = Vector::Constant(1, 0x1p-24);
        SemidefiniteProgramOptions strict;
        strict.initial_barrier_parameter = 0x1p26;
        bool rejected_boundary = false;
        try {
            (void)solve_semidefinite_program(p, start, strict);
        } catch (const std::invalid_argument&) {
            rejected_boundary = true;
        }
        check(rejected_boundary, "Numerically unresolved rank-one constant is not strict");
        p.blocks.back().constant(1, 1) += unit * 1e-6;
        check(solve_semidefinite_program(p, start, strict).complete(),
              "Nearby positive definite constant is admitted at every tested unit scale");
    }
    // A large condition number due only to diagonal units is not a boundary.
    Matrix diagonal_units = Matrix::Zero(2, 2);
    diagonal_units.diagonal() << 0x1p-400, 0x1p400;
    SemidefiniteProgram units{Vector::Ones(1),
                              {lower, {diagonal_units, {Matrix::Zero(2, 2)}}}};
    check(solve_semidefinite_program(units, Vector::Ones(1)).complete(),
          "Strict diagonal blocks must not be rejected by an absolute pivot floor");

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

#include <control_library/krylov.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

using Breakdown = ConjugateGradientBreakdown;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class Call>
void expect_invalid(Call call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid_argument");
}

void identity(const Vector& x, Vector& y) {
    y = x;
}

void analytic_system() {
    Matrix a(2, 2);
    a << 4, 1, 1, 3;
    const auto apply = [&](const Vector& x, Vector& y) { y.noalias() = a * x; };
    const Vector b = Eigen::Vector2d(1, 2);
    const auto solved = conjugate_gradient(apply, b);
    require(solved.complete() && solved.iterations == 2 &&
                solved.breakdown == Breakdown::none && solved.operator_applications == 4 &&
                solved.preconditioner_applications == 0,
            "Two steps plus initial and final products");
    require((solved.solution - Eigen::Vector2d(1., 7.) / 11.).norm() < 1e-14 &&
                solved.residual_norm < 1e-14,
            "Analytical SPD solution");

    ConjugateGradientOptions options;
    options.maximum_iterations = 1;
    const auto partial = conjugate_gradient(apply, b, options);
    require(partial.status == NumericalStatus::max_iterations && !partial.complete() &&
                partial.iterations == 1 && partial.operator_applications == 3 &&
                (partial.solution - 0.25 * b).norm() == 0 &&
                std::abs(partial.residual_norm - std::sqrt(5.) / 4) < 1e-15,
            "Limited result retains the first iterate with a verified residual");

    options.maximum_iterations = 0;
    require(conjugate_gradient(apply, b, options).status == NumericalStatus::max_iterations,
            "Zero budget only checks the initial guess");
    options.initial_guess = Eigen::Vector2d(2, -1);
    options.inverse_preconditioner = [](const Vector&, Vector&) { throw 1; };
    const auto warm = conjugate_gradient(apply, Eigen::Vector2d(7, -1), options);
    require(warm.complete() && warm.iterations == 0 && warm.residual_norm == 0 &&
                warm.operator_applications == 1 && warm.preconditioner_applications == 0,
            "Exact warm start");
}

void scale_and_stopping() {
    const Vector zero = Vector::Zero(2);
    require(conjugate_gradient(identity, zero).complete(), "Zero right-hand side");
    ConjugateGradientOptions options;
    options.initial_guess = Eigen::Vector2d(0, 0.5);
    options.absolute_tolerance = 0.5;
    require(conjugate_gradient(identity, zero, options).iterations == 0, "Absolute bound");
    options.relative_tolerance = 0.5;
    options.initial_guess = Eigen::Vector2d(0, 0.25);
    const auto bound = conjugate_gradient(identity, Eigen::Vector2d(0, 1), options);
    require(bound.complete() && bound.iterations == 1, "Use max, not sum, of both bounds");

    // In double precision, 1 - 2^60 rounds to -2^60. The first recursive
    // residual is zero, but the first iterate is zero rather than one.
    options = {};
    options.initial_guess = Vector::Constant(1, std::ldexp(1., 60));
    options.maximum_iterations = 1;
    const auto missed = conjugate_gradient(identity, Vector::Ones(1), options);
    require(!missed.complete() && missed.status == NumericalStatus::max_iterations &&
                missed.residual_norm == 1 && missed.solution[0] == 0,
            "Never certify a false zero from recurrence");
    options.maximum_iterations = 2;
    const auto recovered = conjugate_gradient(identity, Vector::Ones(1), options);
    require(recovered.complete() && recovered.iterations == 2 && recovered.residual_restarts == 1 &&
                recovered.operator_applications == 5 && recovered.solution[0] == 1,
            "Restart with b-A*x after loss of residual accuracy");
    options.inverse_preconditioner = identity;
    const auto preconditioned_restart = conjugate_gradient(identity, Vector::Ones(1), options);
    require(preconditioned_restart.complete() && preconditioned_restart.iterations == 2 &&
                preconditioned_restart.residual_restarts == 1 &&
                preconditioned_restart.operator_applications == 5 &&
                preconditioned_restart.preconditioner_applications == 2 &&
                preconditioned_restart.solution[0] == 1.0,
            "Restart with the newly preconditioned true residual");

    for (double scale : {1e-210, 1e-100, 1e100, 1e210}) {
        const Vector b = scale * Eigen::Vector2d(1, -2);
        const auto result = conjugate_gradient(identity, b);
        require(result.complete() && result.iterations == 1 &&
                    (result.solution - b).stableNorm() == 0,
                "Representable ratio with out-of-range squared norm");
    }

    ConjugateGradientOptions no_updates;
    no_updates.maximum_iterations = 0;
    const Vector subnormal_squares = Vector::Constant(1024, 1e-155);
    const auto measured = conjugate_gradient(identity, subnormal_squares, no_updates);
    const double expected_norm = std::sqrt(static_cast<double>(subnormal_squares.size())) * 1e-155;
    require(measured.status == NumericalStatus::max_iterations &&
                std::abs(measured.residual_norm - expected_norm) <= 2e-14 * expected_norm,
            "Sum-of-squares fast path must defer when small components accumulate subnormal squares");
}

void implicit_system() {
    // A = D * tridiag(-1,4,-1) * D, so the diagonally scaled operator
    // has spectrum in [1/2, 3/2]. Build b independently from x_i = 1 / D_i.
    constexpr Eigen::Index n = 1024;
    Vector d(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        d[i] = 1. + (i % 16);
    }
    Vector b = 2 * d;
    b[0] = 3 * d[0];
    b[n - 1] = 3 * d[n - 1];
    Eigen::Index calls = 0;
    const auto stencil = [&](const Vector& x, Vector& y) {
        ++calls;
        y = 4 * d.array().square() * x.array();
        for (Eigen::Index i = 1; i < n; ++i) {
            const double weight = d[i - 1] * d[i];
            y[i - 1] -= weight * x[i];
            y[i] -= weight * x[i - 1];
        }
    };
    ConjugateGradientOptions options;
    options.maximum_iterations = 30;
    options.relative_tolerance = 1e-11;
    const auto plain = conjugate_gradient(stencil, b, options);
    require(plain.status == NumericalStatus::max_iterations && plain.operator_applications == calls,
            "Unscaled problem does not converge on this budget");
    calls = 0;
    options.inverse_preconditioner = [&](const Vector& x, Vector& y) {
        y = x.array() / (4 * d.array().square());
    };
    const auto scaled = conjugate_gradient(stencil, b, options);
    require(scaled.complete() && scaled.operator_applications == calls &&
                scaled.preconditioner_applications == scaled.iterations &&
                scaled.residual_norm <= options.relative_tolerance * b.norm() &&
                (scaled.solution - d.cwiseInverse()).norm() < 1e-8,
            "Matrix-free Jacobi PCG reaches the manufactured solution on the same budget");
}

void scaled_update_ranges() {
    ConjugateGradientOptions options;
    options.maximum_iterations = 1;
    options.relative_tolerance = 0.0;
    options.absolute_tolerance = 0.0;
    const auto exact_solution = [&](const KrylovOperator& apply, const Vector& b,
                                    const Vector& expected, Eigen::Index iterations,
                                    Eigen::Index preconditioner_calls) {
        const auto result = conjugate_gradient(apply, b, options);
        Vector image(b.size());
        apply(expected, image);
        require(image == b && result.complete() && result.solution == expected &&
                    result.residual_norm == 0.0 && result.iterations == iterations &&
                    result.operator_applications == iterations + 2 &&
                    result.preconditioner_applications == preconditioner_calls,
                "Scaled recurrence must reach the exact verified iterate");
    };

    // Both SPD eigenvalues are positive; the first step length is 2^1025.
    const auto coupled = [](const Vector& x, Vector& y) {
        y << 0x1p-1024 * x(0) + 0x1p-1025 * x(1),
             0x1p-1025 * x(0) + 0x1p-1024 * x(1);
    };
    exact_solution(coupled, Eigen::Vector2d(0x1p-2, -0x1p-2),
                   Eigen::Vector2d(0x1p1023, -0x1p1023), 1, 0);

    // A scaled preconditioner gives a first step length of 2^-1200.
    const auto large_scale = [](const Vector& x, Vector& y) { y = 0x1p600 * x; };
    options.inverse_preconditioner = large_scale;
    exact_solution(large_scale, Vector::Constant(1, 0x1p-200),
                   Vector::Constant(1, 0x1p-800), 1, 1);
    options.inverse_preconditioner = {};

    // The correction 2^1024 is outside the range, but its sum with x0 is 2^1023.
    options.initial_guess = Vector::Constant(1, -0x1p1023);
    exact_solution([](const Vector& x, Vector& y) { y = 0x1p-1024 * x; },
                   Vector::Constant(1, 0.5), Vector::Constant(1, 0x1p1023), 1, 0);
    // The same affine cancellation can occur when alpha itself is representable.
    exact_solution([](const Vector& x, Vector& y) { y = 0x1p-1023 * x; },
                   Vector::Ones(1), Vector::Constant(1, 0x1p1023), 1, 0);

    options.initial_guess.resize(0);
    options.maximum_iterations = 2;
    // The first step length is finite, but beta on the second step is 2^1026.
    const auto directional_range = [](const Vector& x, Vector& y) {
        y << 0x1p-1023 * x(0) + 0x1p-510 * x(1), 0x1p-510 * x(0) + 16.0 * x(1);
    };
    exact_solution(directional_range, Eigen::Vector2d(0x1p-49, 0.0),
                   Eigen::Vector2d(0x1p975, -0x1p461), 2, 0);

    // Both the iterate and recursive residual encounter overflowing products
    // before cancellation. Verify the recovered candidate with a fresh image.
    constexpr double scale = 0x1p1022;
    const auto cancellation = [](const Vector& x, Vector& y) {
        y << x(0) - x(1), -x(0) + 2.0 * x(1);
    };
    options.maximum_iterations = 1;
    options.initial_guess = Eigen::Vector2d(-3.0 * scale, -scale);
    const Vector b = Eigen::Vector2d(scale, 2.0 * scale);
    const auto recovered = conjugate_gradient(cancellation, b, options);
    require(recovered.status == NumericalStatus::max_iterations && recovered.iterations == 1 &&
                recovered.operator_applications == 3 &&
                recovered.solution == Eigen::Vector2d(3.0 * scale, scale) &&
                std::abs(recovered.residual_norm / scale - std::sqrt(10.0)) < 2e-15,
            "Verify the true residual after cancellation overflows a recursive product");

    int calls = 0;
    const auto failed = conjugate_gradient([&](const Vector& x, Vector& y) {
        if (++calls == 3)
            throw std::runtime_error("Unavailable during verification");
        cancellation(x, y);
    }, b, options);
    require(failed.breakdown == Breakdown::operator_failure && failed.iterations == 0 &&
                failed.operator_applications == 3 && failed.solution == options.initial_guess,
            "A failed recovery product retains the previous accepted iterate");
}

void scaled_tolerance_range() {
    const double limit = std::numeric_limits<double>::max();
    const Vector b = Vector::Constant(2, limit);
    ConjugateGradientOptions options;
    options.maximum_iterations = 0;
    options.initial_guess = b;
    for (double relative : {0.0, 0.5}) {
        options.relative_tolerance = relative;
        const auto warm = conjugate_gradient(identity, b, options);
        require(warm.complete() && warm.iterations == 0 && warm.residual_norm == 0.0 &&
                    warm.operator_applications == 1 && warm.solution == b,
                "Check an exact warm start when the RHS norm exceeds the range");
    }

    options.initial_guess(1) = 0.0;
    const auto capped = conjugate_gradient(identity, b, options);
    require(capped.status == NumericalStatus::max_iterations &&
                std::abs(capped.residual_norm / limit - 1.0) <= 2e-15 &&
                capped.operator_applications == 1,
            "The finite half-norm tolerance does not accept a residual equal to DBL_MAX");
    options.relative_tolerance = 1.0;
    const auto overflow = conjugate_gradient(identity, b, options);
    require(overflow.breakdown == Breakdown::arithmetic_failure && overflow.operator_applications == 0,
            "A tolerance outside the floating-point range remains unrepresentable");
}

void condensed_horizon() {
    const auto hessian = [](const Vector& u, Vector& y) {
        double state = 0;
        for (Eigen::Index k = 0; k < u.size(); ++k) {
            state = 0.5 * state + u[k];
            y[k] = state;
        }
        double adjoint = 0;
        for (Eigen::Index k = u.size(); k-- > 0;) {
            adjoint = y[k] + 0.5 * adjoint;
            y[k] = u[k] + adjoint;
        }
    };
    // For T_ij = (1/2)^(i-j) below and on the diagonal, compute
    // b = (I + T^T T) * ones by summing the geometric series.
    constexpr int n = 64;
    Vector b(n);
    for (int j = 0; j < n; ++j) {
        const double tail = std::ldexp(1., j - n);
        b[j] = 1 + 2 * (2 * (1 - tail) - std::ldexp(1., -j - 1) * (1 - tail * tail) / 0.75);
    }
    const auto result = conjugate_gradient(hessian, b);
    require(result.complete() && (result.solution - Vector::Ones(n)).norm() < 5e-7,
            "Implicit regularized horizon Hessian against explicit geometric sums");
}

void breakdowns() {
    const Vector b = Eigen::Vector2d(1., 0.);
    for (double pivot : {-1., 0.}) {
        const auto bad = [=](const Vector& x, Vector& y) { y << pivot * x[0], x[1]; };
        const auto failed = conjugate_gradient(bad, b);
        require(!failed.complete() && failed.breakdown == Breakdown::nonpositive_curvature &&
                    failed.iterations == 0 && failed.residual_norm == 1,
                "Detect zero and negative directional curvature");
        ConjugateGradientOptions options;
        options.inverse_preconditioner = bad;
        const auto rejected = conjugate_gradient(identity, b, options);
        require(!rejected.complete() && rejected.breakdown == Breakdown::nonpositive_preconditioner,
                "Reject a zero or negative preconditioned product");
    }

    const KrylovOperator broken[] = {
        [](const Vector&, Vector&) { throw std::runtime_error("Unavailable"); },
        [](const Vector&, Vector& y) { y = Vector::Zero(1); },
        [](const Vector&, Vector& y) { y[0] = 0; },
        [](const Vector&, Vector& y) { y.setConstant(std::numeric_limits<double>::infinity()); }};
    for (const auto& callback : broken) {
        const auto failed = conjugate_gradient(callback, b);
        require(failed.status == NumericalStatus::numerical_failure &&
                    failed.breakdown == Breakdown::operator_failure &&
                    std::isnan(failed.residual_norm),
                "Explicit operator failure without a fabricated residual");
        ConjugateGradientOptions options;
        options.inverse_preconditioner = callback;
        const auto rejected = conjugate_gradient(identity, b, options);
        require(!rejected.complete() && rejected.breakdown == Breakdown::preconditioner_failure,
                "Explicit inverse preconditioner failure");
    }

    int calls = 0;
    const auto lost = conjugate_gradient([&](const Vector& x, Vector& y) {
        if (++calls != 3) {
            y = x;
        }
    }, b);
    require(lost.breakdown == Breakdown::operator_failure && lost.iterations == 1 &&
                std::isnan(lost.residual_norm) && lost.operator_applications == 3,
            "A failed final product cannot certify convergence with stale data");

    const auto overflow = conjugate_gradient([](const Vector& x, Vector& y) { y = 0.25 * x; },
                                             Vector::Constant(1, 1e308));
    require(overflow.breakdown == Breakdown::arithmetic_failure && overflow.iterations == 0 &&
                overflow.solution[0] == 0, "Preserve the previous iterate on overflow");
}

void validation() {
    const Vector b = Vector::Ones(2);
    expect_invalid([&] { conjugate_gradient({}, b); });
    expect_invalid([&] { conjugate_gradient(identity, {}); });
    expect_invalid([] { conjugate_gradient(identity, Vector::Constant(1, std::nan(""))); });
    ConjugateGradientOptions options;
    const auto solve = [&] { conjugate_gradient(identity, b, options); };
    options.initial_guess = Vector::Zero(1);
    expect_invalid(solve);
    options.initial_guess = Vector::Constant(2, std::nan(""));
    expect_invalid(solve);
    options = {};
    options.maximum_iterations = -1;
    expect_invalid(solve);
    for (double invalid : {-1., std::nan(""), std::numeric_limits<double>::infinity()}) {
        options = {};
        options.relative_tolerance = invalid;
        expect_invalid(solve);
        options = {};
        options.absolute_tolerance = invalid;
        expect_invalid(solve);
    }
}

} // namespace

int main() {
    analytic_system();
    scale_and_stopping();
    implicit_system();
    scaled_update_ranges();
    scaled_tolerance_range();
    condensed_horizon();
    breakdowns();
    validation();
}

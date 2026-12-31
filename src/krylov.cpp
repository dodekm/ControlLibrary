#include <control_library/krylov.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace control_library {
namespace {

using Breakdown = ConjugateGradientBreakdown;

double stable_norm(const Vector& value) {
    const double squared_norm = value.squaredNorm();
    // Keep a vectorized sum of squares only when the total is large enough that
    // all subnormal squared terms together are below its rounding precision.
    const double subnormal_error_bound =
        static_cast<double>(value.size()) * std::numeric_limits<double>::min() /
        std::numeric_limits<double>::epsilon();
    if (std::isfinite(squared_norm) && squared_norm > subnormal_error_bound) {
        return std::sqrt(squared_norm);
    }
    return value.stableNorm();
}

double relative_tolerance_bound(double relative_tolerance, const Vector& right_hand_side,
                                bool& subnormal_rhs) {
    if (relative_tolerance == 0.0)
        return 0.0;
    const double norm = stable_norm(right_hand_side);
    if (std::isfinite(norm)) {
        subnormal_rhs = norm != 0.0 && norm <= std::numeric_limits<double>::min();
        return relative_tolerance * norm;
    }

    // The full norm can overflow even though the requested fraction is finite.
    const double scale = right_hand_side.cwiseAbs().maxCoeff();
    int scale_exponent, tolerance_exponent;
    const double scale_fraction = std::frexp(scale, &scale_exponent);
    const double tolerance_fraction = std::frexp(relative_tolerance, &tolerance_exponent);
    const double fraction = scale_fraction * tolerance_fraction * (right_hand_side / scale).norm();
    return std::scalbn(fraction, scale_exponent + tolerance_exponent);
}

// Near underflow, a rounded norm and a rounded tolerance can be identical
// even when the underlying residual is too large. Retain exponent-separated
// magnitudes for the stopping comparison; the diagnostic remains binary64.
struct ScaledMagnitude {
    double fraction;
    int exponent;
};

ScaledMagnitude magnitude(double value, int exponent = 0) {
    int adjustment = 0;
    const double fraction = std::frexp(value, &adjustment);
    return {fraction, exponent + adjustment};
}

ScaledMagnitude scaled_vector_norm(const Vector& value) {
    const double scale = value.cwiseAbs().maxCoeff();
    if (scale == 0.0)
        return {0.0, 0};
    const auto units = magnitude(scale);
    // Divide each component by the scale, not by multiplying with its
    // reciprocal (which is unrepresentable for sufficiently small scales).
    const double norm = value.unaryExpr([scale](double x) { return x / scale; }).norm();
    return magnitude(units.fraction * norm, units.exponent);
}

ScaledMagnitude multiply(ScaledMagnitude a, ScaledMagnitude b) {
    return magnitude(a.fraction * b.fraction, a.exponent + b.exponent);
}

bool magnitude_leq(ScaledMagnitude a, ScaledMagnitude b) {
    if (a.fraction == 0.0)
        return true;
    if (b.fraction == 0.0)
        return false;
    return a.exponent == b.exponent ? a.fraction <= b.fraction : a.exponent < b.exponent;
}

// A displayed norm tie can hide a nonzero squared residual tail even when
// the tolerance is ordinary normal. Refuse only a proven violation of BOTH
// requested bounds: the exact represented residual exceeds the absolute
// tolerance, and the relative tolerance times the RHS L1 norm (an upper
// bound on its L2 norm) does not exceed that absolute tolerance.
// This narrow cold path is not a general interval-certified norm test.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool absolute_tie_definitely_outside(const Vector& residual, const Vector& rhs,
                                     double absolute_tolerance, double relative_tolerance) {
    using Sum = detail::QuadraticCostAccumulator;
    const auto absolute = Sum::split(absolute_tolerance);
    {
        Sum squares;
        for (Eigen::Index i = 0; i < residual.size(); ++i) {
            if (residual[i] != 0.) {
                const auto term = Sum::split(residual[i]);
                squares.add(term, term, 1., false);
            }
        }
        squares.add(absolute, absolute, -1., false);
        if (squares.finish_scaled().fraction <= 0.) return false;
    }
    if (relative_tolerance == 0.) return true;
    Sum bound;
    const auto relative = Sum::split(relative_tolerance);
    for (Eigen::Index i = 0; i < rhs.size(); ++i) {
        if (rhs[i] != 0.)
            bound.add(relative, Sum::split(std::abs(rhs[i])), 1., false);
    }
    bound.add(absolute, Sum::split(1.), -1., false);
    return bound.finish_scaled().fraction <= 0.;
}

bool apply_checked(const KrylovOperator& op, const Vector& input, Vector& output,
                   Eigen::Index& applications) {
    ++applications;
    output.setConstant(std::numeric_limits<double>::quiet_NaN());
    try {
        op(input, output);
    } catch (...) {
        return false;
    }
    return output.size() == input.size() && output.allFinite();
}

// PCG uses inner products only in ratios. If a product overflows or underflows,
// align the terms by exponent so that a representable ratio is still usable.
struct ScaledProduct {
    double value;
    int exponent;
};

ScaledProduct inner_product(const Vector& a, const Vector& b) {
    const double raw = a.dot(b);
    if (std::isnormal(raw) && raw > 0.0) {
        return {raw, 0};
    }
    // Before reporting nonpositive curvature or preconditioning, recover the
    // exact signed product sum. Rescaling alone can lose a small positive tail
    // between large cancelling terms. The scaled result also preserves
    // products and sums outside the ordinary double range for PCG's ratios.
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        if (a[i] != 0. && b[i] != 0.) {
            sum.add(Sum::split(a[i]), Sum::split(b[i]), 1., false);
        }
    }
    const auto exact = sum.finish_scaled();
    return {exact.fraction, exact.exponent};
}

ScaledProduct scaled_ratio(ScaledProduct a, ScaledProduct b) {
    int ea, eb;
    const double fraction = std::frexp(a.value, &ea) / std::frexp(b.value, &eb);
    return {fraction, (a.exponent + ea) - (b.exponent + eb)};
}

double ratio(ScaledProduct a, ScaledProduct b) {
    if (a.exponent == b.exponent)
        return a.value / b.value;
    const auto scaled = scaled_ratio(a, b);
    return std::ldexp(scaled.value, scaled.exponent);
}

double scaled_affine(ScaledProduct coefficient, double value, double base) {
    if (value == 0.0)
        return base;
    int value_exponent;
    const double value_fraction = std::frexp(value, &value_exponent);
    const int product_exponent = coefficient.exponent + value_exponent;
    if (base == 0.0)
        return std::scalbn(coefficient.value * value_fraction, product_exponent);

    // Align before adding. The product alone can exceed the range even when
    // the complete affine update is finite after cancellation.
    int base_exponent;
    const double base_fraction = std::frexp(base, &base_exponent);
    const int exponent = std::max(base_exponent, product_exponent);
    const double sum = std::fma(std::scalbn(coefficient.value, product_exponent - exponent),
                                value_fraction, std::scalbn(base_fraction, base_exponent - exponent));
    return std::scalbn(sum, exponent);
}

} // namespace

ConjugateGradientResult conjugate_gradient(const KrylovOperator& apply_operator,
                                           const Vector& right_hand_side,
                                           const ConjugateGradientOptions& options) {
    const Eigen::Index n = right_hand_side.size();
    if (!apply_operator || n == 0 || !right_hand_side.allFinite() ||
        (options.initial_guess.size() != 0 && options.initial_guess.size() != n) ||
        !options.initial_guess.allFinite()) {
        throw std::invalid_argument("Invalid linear operator, right-hand side or initial guess");
    }
    // The operator counter includes the initial residual and at most two products per step.
    if (options.maximum_iterations < 0 ||
        options.maximum_iterations > (std::numeric_limits<Eigen::Index>::max() - 1) / 2 ||
        !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance < 0 ||
        !std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0) {
        throw std::invalid_argument("Invalid conjugate gradient tolerances or iteration budget");
    }

    ConjugateGradientResult result;
    result.solution = options.initial_guess.size() ? options.initial_guess : Vector::Zero(n);
    bool subnormal_rhs = false;
    const double relative_bound =
        relative_tolerance_bound(options.relative_tolerance, right_hand_side, subnormal_rhs);
    if (!std::isfinite(relative_bound)) {
        result.breakdown = Breakdown::arithmetic_failure;
        return result;
    }
    const double tolerance = std::max(options.absolute_tolerance, relative_bound);
    Vector residual(n), direction(n), image(n), work(n);
    // A subnormal RHS norm also needs the scaled test when a large relative
    // tolerance subsequently brings the bound back into the normal range.
    // If even the rounded bound is zero, every nonzero represented residual
    // exceeds the exact bound too; the existing zero test suffices.
    const bool scaled_stopping = tolerance > 0.0 &&
        (subnormal_rhs || tolerance <= std::numeric_limits<double>::min());
    ScaledMagnitude scaled_threshold{0.0, 0};
    if (scaled_stopping) {
        scaled_threshold = magnitude(options.absolute_tolerance);
        if (options.relative_tolerance != 0.0) {
            const auto relative = multiply(scaled_vector_norm(right_hand_side),
                                           magnitude(options.relative_tolerance));
            if (magnitude_leq(scaled_threshold, relative))
                scaled_threshold = relative;
        }
    }
    const auto meets_tolerance = [&](double norm) {
        return scaled_stopping ? magnitude_leq(scaled_vector_norm(residual), scaled_threshold)
                               : norm <= tolerance;
    };
    // Keep the recursive trigger unchanged. Only a fresh residual can
    // authorize convergence, so resolve the proven cold absolute-bound tie
    // after that refresh, not during the approximate recursive gate.
    const auto verified_meets_tolerance = [&](double norm) {
        if (!meets_tolerance(norm)) return false;
        if (norm == tolerance && tolerance > 0.0 &&
            tolerance == options.absolute_tolerance &&
            absolute_tie_definitely_outside(residual, right_hand_side,
                options.absolute_tolerance, options.relative_tolerance))
            return false;
        return true;
    };
    auto refresh_residual = [&](const Vector& iterate) {
        if (!apply_checked(apply_operator, iterate, image, result.operator_applications)) {
            result.breakdown = Breakdown::operator_failure;
            return false;
        }
        residual = right_hand_side - image;
        const double norm = stable_norm(residual);
        if (!std::isfinite(norm)) {
            result.breakdown = Breakdown::arithmetic_failure;
            return false;
        }
        result.residual_norm = norm;
        return true;
    };
    if (!refresh_residual(result.solution)) {
        return result;
    }

    const auto& precondition = options.inverse_preconditioner;
    ScaledProduct previous{0, 0};
    bool restart = true;
    bool converged = verified_meets_tolerance(result.residual_norm);
    while (result.iterations < options.maximum_iterations && !converged) {
        if (precondition &&
            !apply_checked(precondition, residual, work, result.preconditioner_applications)) {
            result.breakdown = Breakdown::preconditioner_failure;
            return result;
        }
        const Vector& z = precondition ? work : residual;
        const auto rho = inner_product(residual, z);
        if (!(rho.value > 0)) {
            result.breakdown = Breakdown::nonpositive_preconditioner;
            return result;
        }
        if (restart) {
            if (precondition)
                direction.swap(work);
            else
                direction = residual;
        } else {
            const double beta = ratio(rho, previous);
            if (std::isnormal(beta)) {
                direction = z + beta * direction;
            } else {
                const auto scaled = scaled_ratio(rho, previous);
                for (Eigen::Index i = 0; i < n; ++i)
                    direction[i] = scaled_affine(scaled, direction[i], z[i]);
            }
            if (!direction.allFinite()) {
                result.breakdown = Breakdown::arithmetic_failure;
                return result;
            }
        }
        previous = rho;
        if (!apply_checked(apply_operator, direction, image, result.operator_applications)) {
            result.breakdown = Breakdown::operator_failure;
            return result;
        }
        const auto curvature = inner_product(direction, image);
        if (!(curvature.value > 0)) {
            result.breakdown = Breakdown::nonpositive_curvature;
            return result;
        }
        const double alpha = ratio(rho, curvature);

        // Reuse the preconditioner buffer. Do not expose a nonfinite candidate.
        const bool normal_step = std::isnormal(alpha);
        if (normal_step) {
            work = result.solution + alpha * direction;
            residual -= alpha * image;
        } else {
            const auto scaled = scaled_ratio(rho, curvature);
            for (Eigen::Index i = 0; i < n; ++i) {
                work[i] = scaled_affine(scaled, direction[i], result.solution[i]);
                residual[i] = scaled_affine(scaled, -image[i], residual[i]);
            }
        }
        const double estimate = stable_norm(residual);
        bool finite_iterate = work.allFinite();
        if (!finite_iterate && normal_step) {
            for (Eigen::Index i = 0; i < n; ++i) {
                if (!std::isfinite(work[i]))
                    work[i] = std::fma(alpha, direction[i], result.solution[i]);
            }
            finite_iterate = work.allFinite();
        }
        if (!finite_iterate) {
            result.breakdown = Breakdown::arithmetic_failure;
            return result;
        }
        if (!std::isfinite(estimate)) {
            // A recursive product can overflow before cancelling with the
            // old residual. Verify the finite candidate before committing it.
            if (!refresh_residual(work))
                return result;
            result.solution.swap(work);
            ++result.iterations;
            converged = verified_meets_tolerance(result.residual_norm);
            restart = true;
            if (!converged && result.iterations < options.maximum_iterations)
                ++result.residual_restarts;
            continue;
        }
        result.solution.swap(work);
        ++result.iterations;
        result.residual_norm = std::numeric_limits<double>::quiet_NaN();
        // Do not accept the recurrence alone. A failed check starts a new
        // Krylov sequence with the recomputed residual and the remaining budget.
        restart = meets_tolerance(estimate) || result.iterations == options.maximum_iterations;
        if (restart) {
            if (!refresh_residual(result.solution)) {
                return result;
            }
            converged = verified_meets_tolerance(result.residual_norm);
            if (!converged && result.iterations < options.maximum_iterations) {
                ++result.residual_restarts;
            }
        }
    }
    result.status = converged ? NumericalStatus::success : NumericalStatus::max_iterations;
    return result;
}

} // namespace control_library

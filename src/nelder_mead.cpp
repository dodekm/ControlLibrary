#include <control_library/nelder_mead.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

struct Vertex {
    Vector scaled;
    double value{};
};

enum class TrialStatus { evaluated, invalid, budget };
struct Trial {
    TrialStatus status;
    std::optional<Vertex> vertex;
};

// a + t*(b-a), including reflection/extrapolation. Try the ordinary FMA
// first, then align binary exponents when an intermediate overflows.
double affine_coordinate(double a, double b, double t) {
    const double difference = b - a;
    if (std::isfinite(difference)) {
        const double value = std::fma(t, difference, a);
        if (std::isfinite(value)) {
            return value;
        }
    }
    const double scale = std::max(std::abs(a), std::abs(b));
    if (scale == 0.) {
        return 0.;
    }
    const int exponent = std::ilogb(scale);
    const double sa = std::scalbn(a, -exponent), sb = std::scalbn(b, -exponent);
    return std::scalbn(std::fma(t, sb - sa, sa), exponent);
}

Vector affine(const Vector& center, const Vector& other, double factor) {
    Vector value(center.size());
    for (Eigen::Index j = 0; j < value.size(); ++j) {
        value(j) = affine_coordinate(center(j), other(j), factor);
    }
    return value;
}

void record_simplex(std::vector<Vertex>& simplex, NelderMeadResult& result) {
    std::stable_sort(simplex.begin(), simplex.end(),
                     [](const Vertex& a, const Vertex& b) { return a.value < b.value; });
    const auto& best = simplex.front();
    result.simplex_diameter = 0.;
    for (const auto& vertex : simplex) {
        result.simplex_diameter = std::max(
            result.simplex_diameter,
            (vertex.scaled - best.scaled).lpNorm<Eigen::Infinity>());
    }
    result.objective_spread = simplex.back().value - best.value;
}


// A correctly rounded subtraction can alias the tolerance only at a
// displayed equality. Retain the rounded diagnostic but resolve the
// exact represented objective-spread comparison at that boundary, even
// when the physical difference exceeds DBL_MAX or hides a tiny tail.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool exact_objective_spread_within(double best, double worst, double tolerance) {
    if (best == worst) return true;
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    const auto one = Sum::split(1.);
    sum.add(Sum::split(worst), one, 1., false);
    sum.add(Sum::split(best), one, -1., false);
    sum.add(Sum::split(tolerance), one, -1., false);
    return sum.finish_scaled().fraction <= 0.;
}

// Only the rounded global-radius equality path can alias the represented
// coordinate tolerance. Several coordinates may share that rounded maximum
// even when their exact differences lie on different sides of the bound.
// Resolve every such tie against the best vertex, not the objective-worst
// vertex or an arbitrary first rounded argmax. Keep the rounded diagnostic.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool exact_simplex_radius_within(const std::vector<Vertex>& simplex, double tolerance) {
    const auto& best = simplex.front().scaled;
    for (const auto& vertex : simplex) {
        for (Eigen::Index j = 0; j < best.size(); ++j) {
            const double a = vertex.scaled(j), b = best(j);
            // The exact objective-spread helper is also the signed binary
            // predicate for the difference between two represented coordinates.
            if (std::abs(a - b) >= tolerance &&
                !exact_objective_spread_within(std::min(a, b), std::max(a, b), tolerance))
                return false;
        }
    }
    return true;
}

} // namespace

NelderMeadResult solve_nelder_mead(const std::function<double(const Vector&)>& objective,
                                  const Vector& initial, const NelderMeadOptions& options) {
    const Eigen::Index n = initial.size();
    if (!objective || n == 0 || !initial.allFinite() ||
        n == std::numeric_limits<Eigen::Index>::max() ||
        n > std::numeric_limits<Eigen::Index>::max() / (n + 1) ||
        (options.initial_steps.size() != 0 && options.initial_steps.size() != n) ||
        !options.initial_steps.allFinite() || (options.initial_steps.array() <= 0.).any() ||
        !std::isfinite(options.simplex_tolerance) || options.simplex_tolerance <= 0. ||
        !std::isfinite(options.objective_tolerance) || options.objective_tolerance < 0. ||
        options.maximum_evaluations == 0) {
        throw std::invalid_argument("Invalid Nelder-Mead optimization problem or options");
    }
    const Vector steps = options.initial_steps.size() == 0
        ? (0.05 * initial.cwiseAbs().cwiseMax(1.)).eval() : options.initial_steps;
    NelderMeadResult result;
    std::vector<Vertex> simplex;
    simplex.reserve(std::min(static_cast<std::size_t>(n + 1), options.maximum_evaluations));

    const auto evaluate = [&](Vector scaled) -> Trial {
        if (result.evaluations == options.maximum_evaluations) {
            return {TrialStatus::budget, std::nullopt};
        }
        if (!scaled.allFinite()) {
            return {TrialStatus::invalid, std::nullopt};
        }
        Vector point(n);
        for (Eigen::Index j = 0; j < n; ++j) {
            point(j) = std::fma(steps(j), scaled(j), initial(j));
        }
        if (!point.allFinite()) {
            return {TrialStatus::invalid, std::nullopt};
        }
        ++result.evaluations;
        const double value = objective(point);
        if (!std::isfinite(value)) {
            return {TrialStatus::invalid, std::nullopt};
        }
        if (value < result.objective) {
            result.solution = std::move(point);
            result.objective = value;
        }
        return {TrialStatus::evaluated, Vertex{std::move(scaled), value}};
    };

    auto start = evaluate(Vector::Zero(n));
    if (!start.vertex) {
        return result;
    }
    simplex.push_back(std::move(*start.vertex));
    for (Eigen::Index i = 0; i < n; ++i) {
        if (result.evaluations == options.maximum_evaluations) {
            result.status = NumericalStatus::max_iterations;
            return result;
        }
        Vector scaled = Vector::Zero(n);
        scaled(i) = 1.;
        const auto distinct = [&] {
            const double point = std::fma(steps(i), scaled(i), initial(i));
            return std::isfinite(point) && point != initial(i);
        };
        const bool positive_orientation = distinct();
        if (!positive_orientation) {
            scaled(i) = -1.;
            if (!distinct()) {
                result.status = NumericalStatus::tolerance_not_met;
                return result;
            }
        }
        auto vertex = evaluate(std::move(scaled));
        if (vertex.status == TrialStatus::invalid && positive_orientation) {
            // A valid starting point can lie next to the boundary of the
            // callback's finite domain. The opposite coordinate direction
            // defines an equally independent simplex vertex. Try it once,
            // only if distinct and representable, within the same budget.
            const double opposite = std::fma(steps(i), -1., initial(i));
            if (std::isfinite(opposite) && opposite != initial(i)) {
                Vector reversed = Vector::Zero(n);
                reversed(i) = -1.;
                vertex = evaluate(std::move(reversed));
            }
        }
        if (!vertex.vertex) {
            result.status = vertex.status == TrialStatus::budget
                ? NumericalStatus::max_iterations : NumericalStatus::numerical_failure;
            return result;
        }
        simplex.push_back(std::move(*vertex.vertex));
    }

    for (;;) {
        record_simplex(simplex, result);
        if (result.simplex_diameter <= options.simplex_tolerance &&
            result.objective_spread <= options.objective_tolerance &&
            (result.objective_spread != options.objective_tolerance ||
             exact_objective_spread_within(simplex.front().value, simplex.back().value,
                                           options.objective_tolerance)) &&
            (result.simplex_diameter != options.simplex_tolerance ||
             exact_simplex_radius_within(simplex, options.simplex_tolerance))) {
            result.status = NumericalStatus::success;
            return result;
        }
        if (result.evaluations == options.maximum_evaluations) {
            result.status = NumericalStatus::max_iterations;
            return result;
        }

        // Divide each term before summation so a large but finite centroid
        // does not overflow merely because it has many vertices.
        Vector centroid = Vector::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            centroid += simplex[static_cast<std::size_t>(i)].scaled / static_cast<double>(n);
        }
        if (!centroid.allFinite()) {
            return result;
        }

        auto& worst = simplex.back();
        const double second_worst = simplex[static_cast<std::size_t>(n - 1)].value;
        const double best_value = simplex.front().value;
        auto reflected = evaluate(affine(centroid, worst.scaled, -1.));
        if (reflected.status == TrialStatus::budget) {
            result.status = NumericalStatus::max_iterations;
            return result;
        }

        if (reflected.vertex && reflected.vertex->value < best_value) {
            auto expanded = evaluate(affine(centroid, worst.scaled, -2.));
            // Reflection is already a finite improvement, including when
            // the evaluation budget prevents trying expansion.
            if (expanded.vertex && expanded.vertex->value < reflected.vertex->value) {
                worst = std::move(*expanded.vertex);
            } else {
                worst = std::move(*reflected.vertex);
            }
            ++result.iterations;
            continue;
        }
        if (reflected.vertex && reflected.vertex->value < second_worst) {
            worst = std::move(*reflected.vertex);
            ++result.iterations;
            continue;
        }

        const bool outside = reflected.vertex && reflected.vertex->value < worst.value;
        auto contracted = outside
            ? evaluate(affine(centroid, reflected.vertex->scaled, 0.5))
            : evaluate(affine(centroid, worst.scaled, 0.5));
        if (contracted.status == TrialStatus::budget) {
            result.status = NumericalStatus::max_iterations;
            return result;
        }
        if (contracted.vertex &&
            (outside ? contracted.vertex->value <= reflected.vertex->value
                     : contracted.vertex->value < worst.value)) {
            worst = std::move(*contracted.vertex);
            ++result.iterations;
            continue;
        }

        // Commit a shrink only when all replacement vertices are finite.
        // Partial work still contributes to the best sampled point.
        std::vector<Vertex> shrunk;
        shrunk.reserve(static_cast<std::size_t>(n));
        bool shortened = false;
        for (Eigen::Index i = 1; i <= n; ++i) {
            const auto& current = simplex[static_cast<std::size_t>(i)].scaled;
            Vector scaled = affine(simplex.front().scaled, current, 0.5);
            shortened |= (scaled.array() != current.array()).any();
            auto replacement = evaluate(std::move(scaled));
            if (!replacement.vertex) {
                result.status = replacement.status == TrialStatus::budget
                    ? NumericalStatus::max_iterations : NumericalStatus::numerical_failure;
                return result;
            }
            shrunk.push_back(std::move(*replacement.vertex));
        }
        if (!shortened) {
            result.status = NumericalStatus::tolerance_not_met;
            return result;
        }
        for (Eigen::Index i = 1; i <= n; ++i) {
            simplex[static_cast<std::size_t>(i)] = std::move(shrunk[static_cast<std::size_t>(i - 1)]);
        }
        ++result.iterations;
    }
}

} // namespace control_library

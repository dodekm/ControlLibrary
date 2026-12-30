#pragma once

#include <control_library/types.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library::detail {

struct CentralDifferenceInterval {
    double lower;
    double upper;
    double width;
    bool half_width;
};

inline CentralDifferenceInterval central_difference_interval(double center, double step) {
    double lower = center - step;
    double upper = center + step;
    if (lower == center)
        lower = std::nextafter(center, -std::numeric_limits<double>::infinity());
    if (upper == center)
        upper = std::nextafter(center, std::numeric_limits<double>::infinity());
    if (!std::isfinite(lower) || !std::isfinite(upper) || !(upper > lower))
        throw std::invalid_argument("Unrepresentable finite-difference interval");

    const double width = upper - lower;
    if (std::isfinite(width))
        return {lower, upper, width, false};

    // Both endpoints are valid. Scale before subtraction to represent the width.
    return {lower, upper, 0.5 * upper - 0.5 * lower, true};
}

inline void difference_column(Eigen::Ref<Vector> column, const Vector& upper, const Vector& lower,
                              double width) {
    column = (upper - lower) / width;
    if (width <= 1.0 || column.allFinite())
        return;

    // The callback values are finite. Retry only subtractions that overflowed
    // before applying a width large enough to reduce the quotient.
    for (Eigen::Index row = 0; row < column.size(); ++row) {
        if (!std::isfinite(column(row)) && std::isinf(upper(row) - lower(row)))
            column(row) = (0.5 * upper(row) - 0.5 * lower(row)) / (0.5 * width);
    }
}

inline void difference_column(Eigen::Ref<Vector> column, const Vector& upper, const Vector& lower,
                              const CentralDifferenceInterval& interval) {
    if (interval.half_width)
        column = (0.5 * upper - 0.5 * lower) / interval.width;
    else
        difference_column(column, upper, lower, interval.width);
}

// A conservative local rounding envelope for a correctly rounded sample or
// arithmetic result. This is not a bound on errors inside a user callback.
inline double difference_roundoff(double value) {
    return std::numeric_limits<double>::epsilon() * std::abs(value) +
           std::numeric_limits<double>::denorm_min();
}

struct OneSidedDifference {
    double slope;
    double roundoff;
};

inline OneSidedDifference one_sided_difference(double upper, double lower, double spacing) {
    const double delta = upper - lower;
    double slope;
    double subtraction_roundoff;
    if (std::isfinite(delta)) {
        slope = delta / spacing;
        subtraction_roundoff = difference_roundoff(delta);
    } else if (spacing > 1.0) {
        // Both sample values are finite and their unscaled difference overflowed.
        const double half_delta = 0.5 * upper - 0.5 * lower;
        slope = half_delta / (0.5 * spacing);
        subtraction_roundoff = 2.0 * difference_roundoff(half_delta);
    } else {
        return {delta, std::numeric_limits<double>::infinity()};
    }
    const double sample_roundoff = difference_roundoff(upper) + difference_roundoff(lower);
    return {slope, (sample_roundoff + subtraction_roundoff) / spacing +
                       difference_roundoff(slope)};
}

// Compensate one rounded product before the fused addition. In a true
// quadratic extremum the cross-products can cancel exactly even when the
// ratio of the two rounded probe distances is not representable.
inline double weighted_difference(double a, double forward, double b, double backward) {
    const double product = b * backward;
    const double error = std::fma(b, backward, -product);
    return std::fma(a, forward, product) + error;
}

// Rounded probes may straddle a representability boundary with unequal
// distances from the nominal coordinate. The ordinary secant then estimates
// the derivative at a shifted midpoint. Reuse an available nominal value to
// form the derivative of the local three-point quadratic, without changing
// the probes or adding callback evaluations. Preserve the ordinary secant
// when curvature is not distinguishable from local sample rounding or when
// the one-sided slopes/interval cannot safely support the correction.
inline void difference_column_at_center(Eigen::Ref<Vector> column, const Vector& upper,
                                        const Vector& lower, const Vector& nominal,
                                        double center,
                                        const CentralDifferenceInterval& interval) {
    difference_column(column, upper, lower, interval);
    if (interval.half_width)
        return;
    const double a = center - interval.lower;
    const double b = interval.upper - center;
    if (!(a > 0.0 && b > 0.0) || a == b || !std::isfinite(a) || !std::isfinite(b))
        return;

    // Power-of-two scaling preserves the actual distances without rounding
    // their ratio; each weight is less than one, avoiding product overflow.
    int exponent = 0;
    std::frexp(std::max(a, b), &exponent);
    const double weight_a = std::scalbn(a, -exponent);
    const double weight_b = std::scalbn(b, -exponent);
    if (!(weight_a > 0.0 && weight_b > 0.0))
        return;
    const double denominator = weight_a + weight_b;
    for (Eigen::Index row = 0; row < column.size(); ++row) {
        if (!std::isfinite(column(row)))
            continue;
        const auto forward = one_sided_difference(upper(row), nominal(row), b);
        const auto backward = one_sided_difference(nominal(row), lower(row), a);
        if (!std::isfinite(forward.slope) || !std::isfinite(backward.slope))
            continue;
        // Compare half the slope difference to avoid intermediate overflow.
        // Require more than twice the combined rounding envelope; in a local
        // quadratic this avoids acting on a curvature correction whose
        // estimated magnitude could be mostly sample quantization.
        const double half_curvature = std::abs(0.5 * forward.slope - 0.5 * backward.slope);
        const double half_roundoff = 0.5 * forward.roundoff + 0.5 * backward.roundoff;
        if (!(0.5 * half_curvature > half_roundoff))
            continue;

        // (a * forward + b * backward)/(a+b), with a compensated
        // cross-product sum. A second exact binary scaling handles overflow
        // of a representable convex combination's unnormalized numerator.
        const double weighted = weighted_difference(weight_a, forward.slope,
                                                     weight_b, backward.slope);
        const double corrected = std::isfinite(weighted)
                                     ? weighted / denominator
                                     : weighted_difference(0.5 * weight_a, forward.slope,
                                                           0.5 * weight_b, backward.slope) /
                                           (0.5 * denominator);
        if (std::isfinite(corrected))
            column(row) = corrected;
    }
}

} // namespace control_library::detail

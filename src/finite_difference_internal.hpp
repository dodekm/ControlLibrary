#pragma once

#include <control_library/types.hpp>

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

} // namespace control_library::detail

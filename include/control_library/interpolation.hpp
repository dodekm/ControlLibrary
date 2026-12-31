/// @file
/// @brief Shape-preserving interpolation of nonuniform sampled data.
/// @ingroup cl_simulation
#pragma once

#include <control_library/types.hpp>

#include <utility>
#include <vector>

namespace control_library {

/** @brief Local, shape-preserving piecewise cubic Hermite interpolation (PCHIP).
 *
 * Each sample column is interpolated independently. The interpolant is C1,
 * monotone on each interval, and does not overshoot its two sample values.
 * It is intended for data interpolation, not smoothing or extrapolation.
 *
 * Construction takes O(knots * channels) work. Each query finds its interval
 * in O(log(knots)) time and evaluates all channels in O(channels) work.
 * Batch queries reuse a neighboring interval for locally ordered samples,
 * or an immediately repeated coordinate, without requiring sorted input.
 */
class PchipInterpolator {
  public:
    /// @param knots At least two finite strictly increasing coordinates.
    /// @param samples Finite matrix, one row per knot and one column per channel.
    /// @throws std::invalid_argument If the input dimensions, order or values are invalid.
    PchipInterpolator(Vector knots, Matrix samples);

    /// @return Borrow the original, strictly increasing sample coordinates.
    const Vector& knots() const noexcept { return knots_; }
    /// @return Number of independent sample channels.
    Eigen::Index channels() const noexcept { return samples_.cols(); }

    /// @brief Evaluate all channels at a finite coordinate in the closed knot interval.
    /// @param coordinate Finite physical query within the closed knot interval.
    /// @return Interpolated values, one per independent sample channel.
    /// @throws std::invalid_argument If the coordinate is not finite.
    /// @throws std::out_of_range If the coordinate lies outside the closed knot interval.
    Vector evaluate(double coordinate) const;
    /// @brief Evaluate the continuous first derivative in coordinate units.
    /// @param coordinate Finite physical query within the closed knot interval.
    /// @return Interpolated first derivatives, one per independent sample channel.
    /// @throws std::invalid_argument If the coordinate is not finite.
    /// @throws std::out_of_range If the coordinate lies outside the closed knot interval.
    /// @throws std::overflow_error If a derivative is outside binary64 range.
    Vector derivative(double coordinate) const;
    /// @brief Evaluate a batch, retaining input order and repeated query coordinates.
    /// @param coordinates Finite physical queries within the closed knot interval; may be empty or unsorted.
    /// @return One row per query and one column per channel, even for an empty batch.
    Matrix evaluate(const Vector& coordinates) const;
    /// @brief Evaluate derivatives for a batch; same shape and checks as evaluate.
    /// @param coordinates Finite physical queries within the closed knot interval; may be empty or unsorted.
    /// @return One row of derivatives per query and one column per channel, even for an empty batch.
    Matrix derivative(const Vector& coordinates) const;

  private:
    // Mantissa and binary exponent allow unrepresentable intermediate widths
    // and secant slopes without preventing a representable interpolation.
    using Scaled = std::pair<double, int>;
    struct Location {
        Eigen::Index interval;
        Scaled parameter;
        Scaled centered;
        bool reverse;
        Eigen::Index exact_knot;
        double coordinate;
    };
    Location locate(double coordinate) const;
    Location locate(double coordinate, Eigen::Index hint) const;
    double evaluate_channel(const Location& location, Eigen::Index column, bool derivative) const;
    Vector evaluate_impl(double coordinate, bool derivative) const;
    Matrix evaluate_impl(const Vector& coordinates, bool derivative) const;

    Vector knots_;
    Matrix samples_;
    std::vector<Scaled> widths_;
    std::vector<Scaled> secants_;
    std::vector<Scaled> slopes_;
};

} // namespace control_library

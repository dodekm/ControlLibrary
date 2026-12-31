/// @file
/// @brief Bounded piecewise-linear scheduled affine state feedback.
/// @ingroup cl_control
#pragma once

#include <control_library/types.hpp>
#include <vector>

namespace control_library {

/// Explicit treatment of a finite parameter outside the closed knot interval.
/// No extrapolation is supplied.
enum class ScheduleBoundary { reject, clamp };

/// Piecewise-linear schedule value. The affine feedback convention is u=bias-K*x.
struct ScheduledFeedbackPoint {
    Matrix K; ///< m-by-n gain in common physical state/input coordinates.
    Vector bias; ///< m-vector, zero when offsets were omitted.
    double parameter_used{0.}; ///< Original parameter or clamped endpoint.
    Eigen::Index lower_knot{0}; ///< Lower bracketing knot index; equal to upper_knot for exact or clamped knot.
    Eigen::Index upper_knot{0}; ///< Upper bracketing knot index; equal to lower_knot for exact or clamped knot.
    bool clamped{false}; ///< Whether an out-of-interval coordinate was clamped to an endpoint.
};

/// Immutable one-dimensional bounded gain table. Construct from successful
/// local feedback designs (for example care()/dlqr()) or supplied gains.
/// All gains must use the same physical state/input coordinates and sign
/// convention. No interpolation of independently transformed coordinates.
/// Piecewise-linear coefficient interpolation is continuous inside the knot
/// interval, but neither stabilizing local designs nor a bounded coefficient
/// interpolation certify frozen-parameter or time-varying closed-loop stability.
/// No stability, tracking feedforward, saturation, or scheduling-rate claim.
/// Nearest/gradual IEC 559 binary64 arithmetic is required. Queries perform
/// O(log(knots)+m*n) work; control() avoids allocating the interpolated gain.
class ScheduledStateFeedback {
  public:
    /// Accept at least one finite, strictly increasing knot, one finite m-by-n
    /// gain per knot (m,n>0), and optionally one finite m-vector bias per knot.
    /// Empty bias vector list selects zero biases. A single knot is constant
    /// only at that coordinate, unless endpoint clamp is explicitly selected.
    /// Throws std::invalid_argument for shape, order or domain errors; unsupported
    /// detected arithmetic throws std::runtime_error.
    /// @param knots Finite strictly increasing table coordinates, in schedule order.
    /// @param gains One finite m-by-n gain in common physical coordinates per knot.
    /// @param biases Optional finite m-vector affine bias per knot; empty means zero bias.
    ScheduledStateFeedback(Vector knots, std::vector<Matrix> gains, std::vector<Vector> biases = {});

    /// @return Borrow the ordered schedule coordinates.
    const Vector& knots() const noexcept { return knots_; }
    /// @return Physical state dimension (gain column count), or zero if the gain list is empty.
    Eigen::Index state_dimension() const noexcept { return gains_.empty()?0:gains_.front().cols(); }
    /// @return Physical input dimension (gain row count), or zero if the gain list is empty.
    Eigen::Index input_dimension() const noexcept { return gains_.empty()?0:gains_.front().rows(); }
    /// @return Whether explicit biases were supplied (irrespective of their values).
    bool has_bias() const noexcept { return !biases_.empty(); }

    /// Interpolate coefficientwise in the closed interval. At exact knots,
    /// return the supplied represented entries. Each interior coefficient lies
    /// within its two endpoint values; final rounding is not all-range exact.
    /// Nonfinite coordinate or invalid policy throws std::invalid_argument.
    /// Default rejection outside the interval throws std::out_of_range;
    /// explicit clamp returns the endpoint and sets clamped=true.
    /// @param parameter Finite schedule coordinate to evaluate.
    /// @param boundary Policy for finite coordinates outside the knot interval.
    /// @return Represented scheduled gain, bias, coordinate and bracketing indices.
    ScheduledFeedbackPoint evaluate(double parameter, ScheduleBoundary boundary = ScheduleBoundary::reject) const;

    /// Compute u=bias-K*x using the same represented scheduled coefficients
    /// as evaluate() and exact signed represented product sums per row, with
    /// one final nearest rounding. Throws std::overflow_error for a nonfinite
    /// rounded control; this does not assert exact-real output representability
    /// or certify control accuracy relative to the ideal unrounded interpolation.
    /// The table has no mutable state and a failed query changes nothing.
    /// @param parameter Finite schedule coordinate for gain and bias interpolation.
    /// @param state Finite physical state vector with state_dimension() entries.
    /// @param boundary Policy for finite coordinates outside the knot interval.
    /// @return Represented affine control vector in common physical input coordinates.
    Vector control(double parameter, const Vector& state,
                   ScheduleBoundary boundary = ScheduleBoundary::reject) const;

  private:
    struct ScaledWidth { double fraction; int exponent; double ordinary; };
    struct Location {
        Eigen::Index lower,upper;
        double parameter,weight;
        bool clamped,reverse,ordinary;
    };
    Location locate(double parameter, ScheduleBoundary boundary) const;
    double interpolate(const Location& location, double left, double right) const;
    Vector knots_;
    std::vector<Matrix> gains_;
    std::vector<Vector> biases_;
    std::vector<ScaledWidth> widths_;
};

} // namespace control_library

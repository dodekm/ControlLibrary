#include <control_library/interpolation.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace control_library {
namespace {
using Scaled = std::pair<double, int>;

Scaled normalized(double fraction, int exponent) {
    if (fraction == 0.)
        return {fraction, 0};
    int shift;
    const double mantissa = std::frexp(fraction, &shift);
    return {mantissa, exponent + shift};
}
Scaled scaled(double value) { return normalized(value, 0); }
Scaled negate(Scaled value) { return {-value.first, value.second}; }
Scaled add(Scaled a, Scaled b) {
    if (a.first == 0.)
        return b;
    if (b.first == 0.)
        return a;
    if (a.second < b.second)
        std::swap(a, b);
    return normalized(a.first + std::scalbn(b.first, b.second - a.second), a.second);
}
Scaled subtract(Scaled a, Scaled b) { return add(a, negate(b)); }
// Retain the rounding residual of a two-term sum when a subsequent
// subtraction can expose it (notably a wide interval's midpoint).
struct SumExpansion {
    Scaled high;
    Scaled low;
};
SumExpansion sum_expansion(Scaled a, Scaled b) {
    if (a.first == 0.)
        return {b, scaled(0.)};
    if (b.first == 0.)
        return {a, scaled(0.)};
    if (a.second < b.second)
        std::swap(a, b);
    if (a.second - b.second > 54)
        return {a, b};
    const double shifted = std::scalbn(b.first, b.second - a.second);
    const double sum = a.first + shifted;
    const double virtual_b = sum - a.first;
    const double error = (a.first - (sum - virtual_b)) + (shifted - virtual_b);
    return {normalized(sum, a.second), normalized(error, a.second)};
}

Scaled difference(double a, double b) {
    // Ordinary representable differences are faster and precisely rounded.
    const double d = a - b;
    // Directed overflow may round to a finite +/-DBL_MAX. Recover the
    // exponent-separated difference at that boundary, just as for infinity.
    if (std::isfinite(d) && (std::abs(d) != std::numeric_limits<double>::max() ||
                            a == 0. || b == 0. || std::signbit(a) == std::signbit(b)))
        return scaled(d);
    return subtract(scaled(a), scaled(b));
}
Scaled multiply(Scaled a, Scaled b) {
    return normalized(a.first * b.first, a.second + b.second);
}
Scaled multiply(Scaled a, double b) { return multiply(a, scaled(b)); }
Scaled divide(Scaled a, Scaled b) {
    return normalized(a.first / b.first, a.second - b.second);
}
Scaled magnitude(Scaled x) { return {std::abs(x.first), x.second}; }
int sign(Scaled x) { return (x.first > 0.) - (x.first < 0.); }
bool less_magnitude(Scaled a, Scaled b) {
    if (a.first == 0. || b.first == 0.)
        return a.first == 0. && b.first != 0.;
    return a.second != b.second ? a.second < b.second : std::abs(a.first) < std::abs(b.first);
}
double as_double(Scaled x) { return std::scalbn(x.first, x.second); }
double derivative_value(Scaled value) {
    const double result = as_double(value);
    if (!std::isfinite(result))
        throw std::overflow_error("PCHIP derivative is outside binary64 range");
    return result;
}

// A two-knot interpolant has the exact mathematical derivative
// (y1-y0)/(x1-x0), with x1>x0. Near the upper binary64 boundary compare
// the original signed products, rather than a rounded secant or a
// saturating floating conversion. The accumulator returns the exact sign
// of |y1-y0| - DBL_MAX*(x1-x0), including subnormal residuals.
double two_knot_directed_derivative(Scaled value, double x0, double x1,
                                    double y0, double y1) {
    const int mode = std::fegetround();
    if (mode != FE_DOWNWARD && mode != FE_UPWARD && mode != FE_TOWARDZERO)
        return derivative_value(value); // preserve nearest/unknown-mode semantics
    using Sum = detail::QuadraticCostAccumulator;
    const double limit = std::numeric_limits<double>::max();
    const double orientation = y1 >= y0 ? 1. : -1.;
    Sum boundary;
    const auto term = [&](double v, double w) {
        if (v != 0.) boundary.add(Sum::split(v), Sum::split(w), 1., false);
    };
    term(y1, orientation); term(y0, -orientation);
    term(x1, -limit); term(x0, limit);
    const double residual_sign = boundary.finish_scaled().fraction;
    if (residual_sign > 0.)
        throw std::overflow_error("PCHIP derivative is outside binary64 range");
    // Exact equality must return the actual signed maximum. If an earlier
    // rounding of the representable quotient crossed the range boundary,
    // retain a finite bounded approximation instead of falsely throwing.
    if (residual_sign == 0. || value.second > std::numeric_limits<double>::max_exponent)
        return std::copysign(limit, orientation);
    return derivative_value(value);
}

// The weighted harmonic mean is formed relative to the smaller secant.
// This prevents a reciprocal or unscaled secant from overflowing.
Scaled interior_slope(Scaled left, Scaled right, Scaled hleft, Scaled hright) {
    if (sign(left) == 0 || sign(left) != sign(right))
        return scaled(0.);
    // Compute both weights symmetrically. In particular a reflected grid
    // must not acquire a different derivative by rounding 1 - theta.
    const Scaled wleft = add(hleft, multiply(hright, 2.));
    const Scaled wright = add(hright, multiply(hleft, 2.));
    const Scaled total = add(wleft, wright);
    const Scaled theta_left = divide(wleft, total);
    const Scaled theta_right = divide(wright, total);
    if (less_magnitude(left, right)) {
        const Scaled ratio = divide(left, right);
        return divide(left, add(theta_left, multiply(ratio, theta_right)));
    }
    const Scaled ratio = divide(right, left);
    return divide(right, add(theta_right, multiply(ratio, theta_left)));
}

std::pair<double,double> exact_difference(double a,double b);

// Near cancellation on an exactly equally spaced physical endpoint grid,
// the one-sided rule is (4*y1-3*y0-y2)/(2*h) with reflected sign at a
// descending coordinate endpoint. Do not recover from rounded secants,
// which can discard the small numerator before the sign/clipping decision.
std::optional<Scaled> equal_width_endpoint(double x0,double x1,double x2,
                                           double y0,double y1,double y2,Scaled h) {
    using Sum=detail::QuadraticCostAccumulator;
    const double width=as_double(h),orientation=x1>x0?1.:-1.;
    if(!std::isfinite(width)||width<=0.)return std::nullopt;
    const auto term=[](Sum& sum,double value,double weight){
        if(value!=0.)sum.add(Sum::split(value),Sum::split(weight),1.,false);
    };
    // Error-free differences certify exact equal representable widths cheaply
    // in the bounded range where all their intermediate sums stay finite.
    // Keep the original signed-sum certificate for larger coordinates.
    if(std::max({std::abs(x0),std::abs(x1),std::abs(x2)})<=0x1p1022) {
        const auto a=exact_difference(x1,x0),b=exact_difference(x2,x1);
        if(a.second!=0.||b.second!=0.||a.first!=b.first||std::abs(a.first)!=width)return std::nullopt;
    } else {
        Sum equal;
        term(equal,x0,1.);term(equal,x1,-2.);term(equal,x2,1.);
        if(equal.finish_scaled().fraction!=0.)return std::nullopt;
        Sum represented_width;
        term(represented_width,x1,orientation);term(represented_width,x0,-orientation);term(represented_width,width,-1.);
        if(represented_width.finish_scaled().fraction!=0.)return std::nullopt;
    }
    Sum numerator;
    term(numerator,y1,4.*orientation);term(numerator,y0,-3.*orientation);term(numerator,y2,-orientation);
    const auto exact=numerator.finish_scaled();
    return divide({exact.fraction,exact.exponent},multiply(h,2.));
}

// Only replay unequal endpoint intervals whose physical differences are
// exactly the represented positive widths. This avoids applying the formula
// to rounded coordinate differences (including nonfinite physical widths).
bool exact_physical_width(double a,double b,Scaled h) {
    const double width=as_double(h),orientation=b>a?1.:-1.;
    if(!std::isfinite(width)||width<=0.||scaled(width)!=h)return false;
    // A zero knot needs only an exact magnitude comparison. For all
    // other endpoints use the original signed sum, including tiny tails
    // in the difference, without any error-free-transform rounding premise.
    if(a==0.)return std::abs(b)==width;
    if(b==0.)return std::abs(a)==width;
    using Sum=detail::QuadraticCostAccumulator;
    Sum check;
    const auto term=[&](double value,double weight){
        if(value!=0.)check.add(Sum::split(value),Sum::split(weight),1.,false);
    };
    term(b,orientation);term(a,-orientation);term(width,-1.);
    return check.finish_scaled().fraction==0.;
}

std::optional<Scaled> recover_endpoint(double x0,double x1,double x2,
                                       double y0,double y1,double y2,Scaled h,Scaled k) {
    // Keep the existing equal-width signed-sum recovery intact.
    if(h==k)return equal_width_endpoint(x0,x1,x2,y0,y1,y2,h);
    if(!exact_physical_width(x0,x1,h)||!exact_physical_width(x1,x2,k))return std::nullopt;
    // In unequal units the one-sided derivative numerator is
    // k(2h+k)(y1-y0)-h^2(y2-y1), and denominator h*k*(h+k).
    // Accumulate the original represented triple products, including
    // reflection, before rounding. Repeating the h*k terms avoids forming
    // a doubled factor that may overflow. Keep the denominator scaled.
    using Sum=detail::QuadraticCostAccumulator;
    const double orientation=x1>x0?1.:-1.;
    const auto a=Sum::split(as_double(h)),b=Sum::split(as_double(k));
    Sum numerator;
    const auto term=[&](const Sum::Factor& u,const Sum::Factor& v,double value,double sign){
        if(value!=0.)numerator.add(u,v,sign*orientation*value,false);
    };
    for(int repeat=0;repeat<2;++repeat) {
        term(a,b,y1,1.);term(a,b,y0,-1.);
    }
    term(b,b,y1,1.);term(b,b,y0,-1.);
    term(a,a,y1,1.);term(a,a,y2,-1.);
    const auto exact=numerator.finish_scaled();
    return divide({exact.fraction,exact.exponent},multiply(multiply(h,k),add(h,k)));
}

Scaled clipped_endpoint(Scaled slope,Scaled adjacent,Scaled next) {
    if (sign(slope) != sign(adjacent))
        return scaled(0.);
    const Scaled limit = multiply(adjacent, 3.);
    if (sign(adjacent) != sign(next) && less_magnitude(limit, slope))
        slope = limit;
    return slope;
}

Scaled endpoint_slope(Scaled adjacent, Scaled next, Scaled h, Scaled next_h,bool& recover) {
    recover=false;
    if (sign(adjacent) == 0)
        return scaled(0.);
    const Scaled fraction = divide(h, add(h, next_h));
    const Scaled leading=multiply(adjacent,add(scaled(1.),fraction));
    const Scaled slope = subtract(leading,multiply(next,fraction));
    // 64 epsilon is an exact power of two: adjust the stored exponent,
    // not the mantissa. Load original samples/knots only on this cold path.
    if(sign(adjacent)==sign(next)) {
        const Scaled cutoff{std::abs(leading.first),leading.second-(std::numeric_limits<double>::digits-7)};
        recover=less_magnitude(magnitude(slope),cutoff);
    }
    return clipped_endpoint(slope,adjacent,next);
}

Scaled normalized_slope(Scaled slope, Scaled secant) {
    if (sign(slope) == 0)
        return scaled(0.);
    const Scaled ratio = divide(slope, secant);
    // The local slope rule is in the monotonicity square [0,3]^2.
    // Guard its boundaries against the final rounding of the ratios.
    if (sign(ratio) < 0)
        return scaled(0.);
    return less_magnitude(scaled(3.), ratio) ? scaled(3.) : ratio;
}

bool ordinary_fraction(Scaled x) {
    // Below 2^-160, products of normalized factors may exhaust the
    // subnormal range before a physically large ordinate restores scale.
    return x.first == 0. || x.second > -160;
}

double bounded_result(double value, double a, double b) {
    return std::clamp(value, std::min(a, b), std::max(a, b));
}

// H(s) is represented by cubic Bernstein coefficients 0, alpha/3,
// 1-beta/3, 1. All contributions are nonnegative on a monotone interval.
Scaled shape(Scaled s, Scaled alpha, Scaled beta) {
    const Scaled r = subtract(scaled(1.), s);
    const Scaled s2 = multiply(s, s);
    const Scaled r2 = multiply(r, r);
    return add(add(multiply(multiply(alpha, r2), s),
                   multiply(multiply(subtract(scaled(3.), beta), r), s2)),
               multiply(s, s2));
}

// The derivative is affine in alpha and beta. Bilinear interpolation of
// its four corner polynomials produces a nonnegative expression without
// cancellation even at a flat point of an otherwise monotone interval.
Scaled shape_derivative(Scaled s, Scaled middle, Scaled alpha, Scaled beta) {
    const Scaled r = subtract(scaled(1.), s);
    const Scaled u = divide(alpha, scaled(3.));
    const Scaled v = divide(beta, scaled(3.));
    const Scaled un = subtract(scaled(1.), u);
    const Scaled vn = subtract(scaled(1.), v);
    const Scaled c00 = multiply(multiply(un, vn), multiply(multiply(s, r), 6.));
    const Scaled c10 = multiply(multiply(u, vn), multiply(multiply(r, r), 3.));
    const Scaled c01 = multiply(multiply(un, v), multiply(multiply(s, s), 3.));
    const Scaled c11 = multiply(multiply(u, v), multiply(multiply(middle, middle), 3.));
    return add(add(c00, c10), add(c01, c11));
}

// Fixed-size nonoverlapping floating expansion for four exact products.
// In the guarded ordinary range below, both an exact product and every
// error-free transformation are representable without underflow/overflow.
// Its rounded sum matches the wide integer accumulator's scaled significand.
class AffineNumeratorExpansion {
  public:
    void add_product(double a, double b) {
        if (a == 0. || b == 0.)
            return;
        const double product = a*b;
        add(std::fma(a, b, -product));
        add(product);
    }

    double rounded() const {
        if (size_ == 0)
            return 0.;
        auto i = size_;
        double high = terms_[--i], low = 0.;
        while (i != 0) {
            const double last = high;
            const double next = terms_[--i];
            high = last + next;
            low = next - (high - last);
            if (low != 0.)
                break;
        }
        // At an exact halfway rounding, a remaining nonzero term with
        // the residual's sign resolves the tie. Expansion terms are
        // nonoverlapping, so the next smaller term fixes that direction.
        if (i != 0 && ((low > 0. && terms_[i-1] > 0.) ||
                       (low < 0. && terms_[i-1] < 0.))) {
            const double twice = 2.*low;
            const double adjusted = high + twice;
            if (adjusted - high == twice)
                high = adjusted;
        }
        return high;
    }

  private:
    void add(double value) {
        if (value == 0.)
            return;
        std::size_t written = 0;
        for (std::size_t i = 0; i < size_; ++i) {
            double next = terms_[i];
            if (std::abs(value) < std::abs(next))
                std::swap(value, next);
            const double sum = value + next;
            const double error = next - (sum - value);
            if (error != 0.)
                terms_[written++] = error;
            value = sum;
        }
        if (value != 0.)
            terms_[written++] = value;
        size_ = written;
    }

    std::array<double, 8> terms_{};
    std::size_t size_{};
};

std::pair<double,double> exact_difference(double a, double b) {
    const double high = a-b;
    const double virtual_b = high-a;
    return {high, (a-(high-virtual_b))+(-b-virtual_b)};
}

bool ordinary_affine_operand(double value) {
    // All nonzero operands have binary quantum >= 2^-308, so any
    // exact product, difference and partial sum is a multiple of
    // 2^-616. Their absolute magnitudes are bounded far below 2^1024.
    const double a = std::abs(value);
    return a == 0. || (a >= 0x1p-256 && a <= 0x1p256);
}

double regular_affine_numerator(double x0, double x1, double q, double y0, double y1) {
    const auto left = exact_difference(x1,q);
    const auto right = exact_difference(q,x0);
    AffineNumeratorExpansion expansion;
    expansion.add_product(left.first,y0);
    expansion.add_product(left.second,y0);
    expansion.add_product(right.first,y1);
    expansion.add_product(right.second,y1);
    return expansion.rounded();
}

// For an affine segment, a rounded barycentric parameter can erase all
// leading digits of a small result, even well away from its midpoint.
// Form the signed numerator with the original represented coordinates:
// ((x1-q)*y0 + (q-x0)*y1)/(x1-x0).
// The four-product sum is exact before extracting its scaled significand;
// retaining its exponent also avoids overflow of the individual products.
double cancelling_affine_value(double x0, double x1, double q,
                               double y0, double y1, Scaled width) {
    if (ordinary_affine_operand(x0) && ordinary_affine_operand(x1) &&
        ordinary_affine_operand(q) && ordinary_affine_operand(y0) &&
        ordinary_affine_operand(y1)) {
        // The entire numerator/width quotient is normal (or exact zero)
        // in this guarded box. Ordinary division is therefore equivalent
        // to dividing normalized binary significands and restoring scale.
        return regular_affine_numerator(x0,x1,q,y0,y1)/(x1-x0);
    }

    using Accumulator = detail::QuadraticCostAccumulator;
    const auto left = Accumulator::split(y0);
    const auto right = Accumulator::split(y1);
    const auto query = Accumulator::split(q);
    Accumulator numerator;
    numerator.add(Accumulator::split(x1), left, 1., false);
    numerator.add(query, left, -1., false);
    numerator.add(query, right, 1., false);
    numerator.add(Accumulator::split(x0), right, -1., false);
    const auto exact = numerator.finish_scaled();
    return as_double(divide({exact.fraction, exact.exponent}, width));
}

// For opposite-sign ordinates near the interval midpoint, evaluating
// a+delta*H(s) can discard a small residual when both normalized distances
// round to one half. Evaluate the same Hermite polynomial centered at 1/2.
Scaled centered_value(double a, double b, Scaled centered, Scaled alpha, Scaled beta) {
    const Scaled delta = difference(b, a);
    const Scaled sum = add(alpha, beta);
    const Scaled difference_ab = subtract(alpha, beta);
    const auto midpoint_sum = sum_expansion(scaled(a), scaled(b));
    const Scaled center = add(multiply(midpoint_sum.high, .5),
                              multiply(multiply(delta, difference_ab), .125));
    const Scaled linear = subtract(scaled(1.5), multiply(sum, .25));
    const Scaled quadratic = multiply(difference_ab, -.5);
    const Scaled cubic = subtract(sum, scaled(2.));
    const Scaled departure = multiply(centered,
        add(linear, multiply(centered, add(quadratic, multiply(centered, cubic)))));
    return add(add(center, multiply(delta, departure)), multiply(midpoint_sum.low, .5));
}

std::size_t offset(Eigen::Index row, Eigen::Index column, Eigen::Index rows) {
    return static_cast<std::size_t>(column) * static_cast<std::size_t>(rows) +
           static_cast<std::size_t>(row);
}
} // namespace

PchipInterpolator::PchipInterpolator(Vector knots, Matrix samples)
    : knots_(std::move(knots)), samples_(std::move(samples)) {
    const Eigen::Index n = knots_.size();
    if (n < 2 || samples_.rows() != n || samples_.cols() == 0 ||
        !knots_.allFinite() || !samples_.allFinite())
        throw std::invalid_argument("Invalid PCHIP knot or sample data");
    widths_.reserve(static_cast<std::size_t>(n - 1));
    for (Eigen::Index i = 0; i + 1 < n; ++i) {
        if (!(knots_(i + 1) > knots_(i)))
            throw std::invalid_argument("PCHIP knots must be strictly increasing");
        widths_.push_back(difference(knots_(i + 1), knots_(i)));
    }
    secants_.resize(static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(channels()));
    slopes_.resize(static_cast<std::size_t>(samples_.size()));
    for (Eigen::Index j = 0; j < channels(); ++j) {
        auto secant = [&](Eigen::Index i) -> Scaled& { return secants_[offset(i, j, n - 1)]; };
        auto slope = [&](Eigen::Index i) -> Scaled& { return slopes_[offset(i, j, n)]; };
        for (Eigen::Index i = 0; i + 1 < n; ++i)
            secant(i) = divide(difference(samples_(i + 1, j), samples_(i, j)), widths_[i]);
        if (n == 2) {
            slope(0) = slope(1) = secant(0);
            continue;
        }
        bool recover=false;
        slope(0) = endpoint_slope(secant(0),secant(1),widths_[0],widths_[1],recover);
        if(recover)if(const auto exact=recover_endpoint(knots_(0),knots_(1),knots_(2),
                                        samples_(0,j),samples_(1,j),samples_(2,j),widths_[0],widths_[1]))
            slope(0)=clipped_endpoint(*exact,secant(0),secant(1));
        for (Eigen::Index i = 1; i + 1 < n; ++i)
            slope(i) = interior_slope(secant(i - 1), secant(i), widths_[i - 1], widths_[i]);
        slope(n - 1) = endpoint_slope(secant(n-2),secant(n-3),widths_[n-2],widths_[n-3],recover);
        if(recover)if(const auto exact=recover_endpoint(knots_(n-1),knots_(n-2),knots_(n-3),
                  samples_(n-1,j),samples_(n-2,j),samples_(n-3,j),widths_[n-2],widths_[n-3]))
            slope(n-1)=clipped_endpoint(*exact,secant(n-2),secant(n-3));
    }
}

PchipInterpolator::Location PchipInterpolator::locate(double coordinate) const {
    return locate(coordinate, -1);
}

PchipInterpolator::Location PchipInterpolator::locate(double coordinate, Eigen::Index hint) const {
    if (!std::isfinite(coordinate))
        throw std::invalid_argument("Nonfinite PCHIP query coordinate");
    const Eigen::Index n = knots_.size();
    if (n < 2 || samples_.rows() != n)
        throw std::invalid_argument("PCHIP interpolator has no sample grid");
    if (coordinate < knots_(0) || coordinate > knots_(n - 1))
        throw std::out_of_range("PCHIP query outside knot interval");
    const double* first = knots_.data();
    // For batch queries try the previous interval and its two neighbors.
    // Strict coordinate comparisons reconstruct exactly the lower_bound
    // index, including either endpoint. Arbitrary query order is allowed.
    const double* at = nullptr;
    if (hint >= 0 && hint < n - 1) {
        if (coordinate >= first[hint]) {
            if (coordinate <= first[hint + 1])
                at = first + hint + (coordinate > first[hint]);
            else if (hint < n - 2 && coordinate <= first[hint + 2])
                at = first + hint + 2;
        } else if (hint > 0 && coordinate >= first[hint - 1]) {
            at = first + hint - (coordinate == first[hint - 1]);
        }
    }
    if (at == nullptr) at = std::lower_bound(first, first + n, coordinate);
    const Eigen::Index right = static_cast<Eigen::Index>(at - first);
    if (at != first + n && *at == coordinate)
        return {std::min(right, n - 2), scaled(0.), scaled(0.), false, right, coordinate};
    const Eigen::Index i = right - 1;
    const Scaled from_left = difference(coordinate, knots_(i));
    const Scaled from_right = difference(knots_(i + 1), coordinate);
    const bool reverse = less_magnitude(from_right, from_left);
    // Form 2*q - (x0+x1) before dividing by 2*h. Subtracting two
    // rounded relative distances, or computing s - 0.5, loses small
    // but physically meaningful departures from a wide midpoint.
    const auto midpoint_sum = sum_expansion(scaled(knots_(i)), scaled(knots_(i + 1)));
    const Scaled doubled_offset = subtract(subtract(multiply(scaled(coordinate), 2.),
                                                     midpoint_sum.high), midpoint_sum.low);
    Scaled centered = divide(doubled_offset, multiply(widths_[i], 2.));
    if (reverse)
        centered = negate(centered);
    return {i, divide(reverse ? from_right : from_left, widths_[i]), centered, reverse, -1, coordinate};
}

double PchipInterpolator::evaluate_channel(const Location& location, Eigen::Index column,
                                            bool derivative) const {
    const Eigen::Index n = knots_.size();
    if (location.exact_knot >= 0) {
        const Eigen::Index k = location.exact_knot;
        if (!derivative) return samples_(k, column);
        const Scaled slope = slopes_[offset(k, column, n)];
        if (n == 2 && slope.second >= std::numeric_limits<double>::max_exponent)
            return two_knot_directed_derivative(slope, knots_(0), knots_(1), samples_(0, column), samples_(1, column));
        return derivative_value(slope);
    }
    const Eigen::Index i = location.interval;
    const Scaled secant = secants_[offset(i, column, n - 1)];
    const Eigen::Index begin = location.reverse ? i + 1 : i;
    const Eigen::Index end = location.reverse ? i : i + 1;
    const double a = samples_(begin, column), b = samples_(end, column);
    if (secant.first == 0.)
        return derivative ? 0. : a;
    const Scaled left_slope = slopes_[offset(begin, column, n)];
    const Scaled right_slope = slopes_[offset(end, column, n)];
    const Scaled s = location.parameter;
    if (left_slope == secant && right_slope == secant) {
        if (derivative) {
            if (n == 2 && secant.second >= std::numeric_limits<double>::max_exponent)
                return two_knot_directed_derivative(secant, knots_(0), knots_(1), samples_(0, column), samples_(1, column));
            return derivative_value(secant);
        }
        // A whole sign-crossing affine interval uses one arithmetic rule.
        // Query-local switching near cancellation can cause a small loss of
        // monotonicity at the switch between adjacent binary64 coordinates.
        if (std::signbit(a) != std::signbit(b) && a != 0. && b != 0.)
            return bounded_result(cancelling_affine_value(knots_(i), knots_(i + 1),
                location.coordinate, samples_(i, column), samples_(i + 1, column),
                widths_[i]), a, b);
        return bounded_result(as_double(add(scaled(a), multiply(difference(b, a), s))), a, b);
    }
    const Scaled centered = location.centered;
    const Scaled middle = magnitude(multiply(centered, 2.));
    const bool centered_path = !derivative && ((a < 0. && b > 0.) || (a > 0. && b < 0.)) &&
                               less_magnitude(centered, scaled(.125));
    const Scaled alpha = normalized_slope(left_slope, secant);
    const Scaled beta = normalized_slope(right_slope, secant);
    if (centered_path)
        return bounded_result(as_double(centered_value(a, b, centered, alpha, beta)), a, b);
    if (ordinary_fraction(s) && ordinary_fraction(alpha) && ordinary_fraction(beta)) {
        const double t = as_double(s), r = 1. - t;
        const double al = as_double(alpha), be = as_double(beta);
        if (!derivative) {
            const double delta = b - a;
            if (std::isfinite(delta) && std::abs(delta) >= std::numeric_limits<double>::min()) {
                const double h = std::clamp(al * r * r * t + (3. - be) * r * t * t + t * t * t, 0., 1.);
                return bounded_result(a + delta * h, a, b);
            }
        } else {
            const double d = as_double(secant);
            if (std::isfinite(d) && std::abs(d) >= std::numeric_limits<double>::min() &&
                ordinary_fraction(middle)) {
                const double u = al / 3., v = be / 3., m = as_double(middle);
                const double h = (1. - u) * (1. - v) * (6. * t * r) +
                                 u * (1. - v) * (3. * r * r) +
                                 (1. - u) * v * (3. * t * t) + u * v * (3. * m * m);
                const double value = d * h;
                if (std::isfinite(value))
                    return value;
            }
        }
    }
    if (derivative)
        return derivative_value(multiply(secant, shape_derivative(s, middle, alpha, beta)));
    return bounded_result(as_double(add(scaled(a), multiply(difference(b, a), shape(s, alpha, beta)))),
                          a, b);
}

Vector PchipInterpolator::evaluate_impl(double coordinate, bool derivative) const {
    const Location location = locate(coordinate);
    Vector result(channels());
    for (Eigen::Index j = 0; j < channels(); ++j)
        result(j) = evaluate_channel(location, j, derivative);
    return result;
}
Matrix PchipInterpolator::evaluate_impl(const Vector& coordinates, bool derivative) const {
    Matrix result(coordinates.size(), channels());
    Eigen::Index hint = -1;
    bool nearby = false;
    double previous = std::numeric_limits<double>::quiet_NaN();
    for (Eigen::Index i = 0; i < coordinates.size(); ++i) {
        const double coordinate = coordinates(i);
        // Reuse a completed row only for the same represented coordinate.
        // In particular do not conflate +0 and -0, and do not bypass the
        // first query's validation or derivative overflow check.
        if (i > 0 && coordinate == previous &&
            (coordinate != 0. || std::signbit(coordinate) == std::signbit(previous))) {
            result.row(i) = result.row(i - 1);
            continue;
        }
        // After a nonlocal jump, skip speculative interval reads on the
        // next distinct query. Resume hints as soon as consecutive located
        // intervals become neighbors again. The lookup is still exact.
        const Location location = locate(coordinate, nearby ? hint : -1);
        nearby = hint >= 0 && std::abs(location.interval - hint) <= 1;
        hint = location.interval;
        previous = coordinate;
        for (Eigen::Index j = 0; j < channels(); ++j)
            result(i, j) = evaluate_channel(location, j, derivative);
    }
    return result;
}
Vector PchipInterpolator::evaluate(double coordinate) const { return evaluate_impl(coordinate, false); }
Vector PchipInterpolator::derivative(double coordinate) const { return evaluate_impl(coordinate, true); }
Matrix PchipInterpolator::evaluate(const Vector& coordinates) const { return evaluate_impl(coordinates, false); }
Matrix PchipInterpolator::derivative(const Vector& coordinates) const { return evaluate_impl(coordinates, true); }

} // namespace control_library

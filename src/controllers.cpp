#include <control_library/controllers.hpp>

#include "controllability_internal.hpp"
#include "pole_balancing.hpp"
#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
void require_finite(double value, const char* name) {
    if (!std::isfinite(value))
        throw std::invalid_argument(std::string(name) + " must be finite");
}
void validate_realization(const Matrix& A, const Matrix& B) {
    if (A.rows() == 0 || A.rows() != A.cols() || B.rows() != A.rows() || B.cols() != 1)
        throw std::invalid_argument(
            "pole placement requires square A and matching single-column B");
    if (!A.allFinite() || !B.allFinite())
        throw std::invalid_argument("A and B must be finite");
}
// Form a real monic polynomial from exact conjugate pairs, not by cancelling
// large imaginary parts of expanded complex coefficients. The legacy checks
// below still govern approximate conjugacy; their tolerance is unchanged.
std::optional<std::vector<double>> exact_real_characteristic(const ComplexVector& poles) {
    struct Factor {
        double linear, constant;
        bool quadratic;
    };
    const Eigen::Index n = poles.size();
    std::vector<Factor> factors;
    factors.reserve(static_cast<std::size_t>(n));
    std::vector<bool> used(static_cast<std::size_t>(n), false);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (used[i])
            continue;
        if (poles[i].imag() == 0.0) {
            factors.push_back({-poles[i].real(), 0.0, false});
            used[i] = true;
            continue;
        }
        Eigen::Index partner = i + 1;
        while (partner < n && (used[partner] || poles[partner] != std::conj(poles[i])))
            ++partner;
        if (partner == n)
            return std::nullopt;
        const double real = poles[i].real(), imag = poles[i].imag();
        factors.push_back({-2.0 * real, real * real + imag * imag, true});
        used[i] = used[partner] = true;
    }
    // A fixed factor order removes another source of order-dependent rounding.
    std::sort(factors.begin(), factors.end(), [](const Factor& a, const Factor& b) {
        if (a.quadratic != b.quadratic)
            return a.quadratic < b.quadratic;
        if (a.linear != b.linear)
            return a.linear < b.linear;
        return a.constant < b.constant;
    });
    std::vector<double> coefficients(static_cast<std::size_t>(n + 1), 0.0);
    coefficients[0] = 1.0;
    Eigen::Index count = 1;
    for (const Factor& f : factors) {
        const bool pair = f.quadratic;
        for (Eigen::Index j = count + static_cast<Eigen::Index>(pair); j > 0; --j) {
            coefficients[j] = std::fma(f.linear, coefficients[j - 1], coefficients[j]);
            if (pair && j >= 2)
                coefficients[j] = std::fma(f.constant, coefficients[j - 2], coefficients[j]);
        }
        count += pair ? 2 : 1;
    }
    return coefficients;
}

double saturate(double value, double lower, double upper) {
    return std::min(upper, std::max(lower, value));
}

double sliding_switch(double surface, double boundary_layer) {
    if (boundary_layer == 0.0)
        return surface > 0.0 ? 1.0 : surface < 0.0 ? -1.0 : 0.0;
    return saturate(surface / boundary_layer, -1.0, 1.0);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
SlidingModeResult repair_sliding_range(const SlidingModeOptions& options, double error,
                                       double error_velocity, double ar, double switching_term,
                                       SlidingModeResult result) {
    if (!std::isfinite(result.surface) && std::isfinite(error) &&
        std::isfinite(error_velocity)) {
        result.surface = std::fma(options.surface_rate, error, error_velocity);
        if (std::isfinite(result.surface)) {
            switching_term = options.reaching_gain *
                             sliding_switch(result.surface, options.boundary_layer);
            result.control = ar - options.surface_rate * error_velocity - switching_term;
        }
    }
    if (!std::isfinite(result.control) && std::isfinite(error_velocity)) {
        const double fused = std::fma(-options.surface_rate, error_velocity, ar) - switching_term;
        if (std::isfinite(fused)) {
            result.control = fused;
        } else {
            const double remainder = ar - switching_term;
            if (std::isfinite(remainder)) {
                const double regrouped = std::fma(-options.surface_rate, error_velocity, remainder);
                if (std::isfinite(regrouped))
                    result.control = regrouped;
            }
        }
    }
    return result;
}

double filtered_measurement_difference(double measurement, double previous, double difference,
                                      double sample_time, double filter_time) {
    const double interval = sample_time + filter_time;
    if (std::isfinite(difference) && std::isfinite(interval))
        return difference / interval;

    // Rescale before subtracting opposite measurements or adding the periods.
    const double numerator = std::isfinite(difference) ? 0.5 * difference
                                                     : 0.5 * measurement - 0.5 * previous;
    return numerator / (0.5 * sample_time + 0.5 * filter_time);
}
// The ordinary update retains its vector-free arithmetic. Exceptional
// dyadic sums are accumulated without rounding individual products first.
// This also handles cancellation of terms individually outside binary64.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double exact_pid_integral(double integral, double sample, double previous_error,
                          double error) {
    using Accumulator = detail::QuadraticCostAccumulator;
    Accumulator total;
    const auto period = Accumulator::split(sample);
    total.add(period, Accumulator::split(error), 1.0, true);
    total.add(period, Accumulator::split(previous_error), 1.0, true);
    total.add(Accumulator::split(integral), Accumulator::split(1.0), 1.0, false);
    return total.finish();
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double exact_pid_command(const PidOptions& options, double error, double integral,
                         double derivative) {
    using Accumulator = detail::QuadraticCostAccumulator;
    Accumulator total;
    total.add(Accumulator::split(options.kp), Accumulator::split(error), 1.0, false);
    total.add(Accumulator::split(options.ki), Accumulator::split(integral), 1.0, false);
    total.add(Accumulator::split(-options.kd), Accumulator::split(derivative), 1.0, false);
    return total.finish();
}

bool small_pid_product(double coefficient, double value) {
    return coefficient != 0.0 && value != 0.0 &&
           std::abs(coefficient * value) < std::numeric_limits<double>::min();
}

bool exceptional_pid_increment(double half_period, double error_sum, double increment) {
    return half_period < std::numeric_limits<double>::min() || !std::isfinite(increment) ||
           (std::abs(increment) < std::numeric_limits<double>::min() && error_sum != 0.0);
}

bool exceptional_pid_command(const PidOptions& options, double error, double integral,
                             double derivative, double command) {
    return !std::isfinite(command) ||
           (std::abs(command) < std::numeric_limits<double>::min() &&
            (small_pid_product(options.kp, error) || small_pid_product(options.ki, integral) ||
             small_pid_product(options.kd, derivative)));
}

struct PidRangeUpdate { double integral, unsaturated; };

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
PidRangeUpdate repair_pid_update(const PidOptions& options, double integral,
                                  double previous_error, double error, double derivative,
                                  bool saturated_high, bool saturated_low) {
    if (!std::isfinite(error))
        throw std::overflow_error("PID error exceeds numerical range");
    if (!std::isfinite(derivative))
        throw std::overflow_error("PID derivative state exceeds numerical range");
    const double half_period = 0.5 * options.sample_time;
    const double error_sum = error + previous_error;
    const double increment = half_period * error_sum;
    const bool exceptional = exceptional_pid_increment(half_period, error_sum, increment);
    // Positive period means the exact proposed increment has the sign of
    // the error sum even when its magnitude alone is outside double range.
    const double signed_increment = exceptional ? error_sum : increment;
    const double direction = options.ki < 0.0 ? -signed_increment : signed_increment;
    const bool winds_further = options.ki != 0.0 &&
                               ((saturated_high && direction > 0.0) ||
                                (saturated_low && direction < 0.0));
    if (!winds_further) {
        double next = integral + increment;
        if (exceptional || !std::isfinite(next))
            next = exact_pid_integral(integral, options.sample_time, previous_error, error);
        if (!std::isfinite(next))
            throw std::overflow_error("PID integral state exceeds numerical range");
        integral = next;
    }
    double unsaturated = options.kp * error + options.ki * integral - options.kd * derivative;
    if (exceptional_pid_command(options, error, integral, derivative, unsaturated))
        unsaturated = exact_pid_command(options, error, integral, derivative);
    if (!std::isfinite(saturate(unsaturated, options.minimum_output, options.maximum_output)))
        throw std::overflow_error("PID limited command exceeds numerical range");
    return {integral, unsaturated};
}

} // namespace

PolePlacementResult pole_place_siso(const Matrix& A, const Matrix& B, const ComplexVector& desired,
                                    double rel_tol) {
    validate_realization(A, B);
    const Eigen::Index n = A.rows();
    if (desired.size() != n || !desired.allFinite())
        throw std::invalid_argument("desired_poles must contain n finite values");
    if (std::isnan(rel_tol) || rel_tol == std::numeric_limits<double>::infinity())
        throw std::invalid_argument(
            "relative rank tolerance must be finite or negative for default");

    PolePlacementResult out;
    const Matrix ctrb = detail::build_controllability_matrix<1>(A, B);
    Eigen::JacobiSVD<Matrix> svd(ctrb);
    const Vector singular = svd.singularValues();
    const double smax = singular.size() ? singular[0] : 0.0;
    const double tolerance = rel_tol < 0.0 ? std::numeric_limits<double>::epsilon() *
                                                 std::max(ctrb.rows(), ctrb.cols()) * smax
                                           : rel_tol * smax;
    for (Eigen::Index i = 0; i < singular.size(); ++i)
        if (singular[i] > tolerance)
            ++out.controllability_rank;
    out.controllability_condition = singular.size() && singular[singular.size() - 1] > 0.0
                                        ? smax / singular[singular.size() - 1]
                                        : std::numeric_limits<double>::infinity();
    if (out.controllability_rank != n) {
        out.status = NumericalStatus::infeasible;
        out.message = "realization is not numerically controllable at the requested rank tolerance";
        return out;
    }

    std::vector<double> coefficients;
    if (auto exact = exact_real_characteristic(desired)) {
        coefficients = std::move(*exact);
    } else {
        double pole_scale = 1.0;
        for (Eigen::Index i = 0; i < n; ++i)
            pole_scale = std::max(pole_scale, std::abs(desired[i]));
        const double conjugacy_tolerance = 1e-10 * pole_scale;
        for (Eigen::Index i = 0; i < n; ++i) {
            double nearest = std::numeric_limits<double>::infinity();
            for (Eigen::Index j = 0; j < n; ++j)
                nearest = std::min(nearest, std::abs(desired[j] - std::conj(desired[i])));
            if (nearest > conjugacy_tolerance)
                throw std::invalid_argument("desired poles must be closed under complex conjugation");
        }

        // Preserve the legacy approximate-conjugacy polynomial check.
        std::vector<Complex> complex_coefficients(static_cast<size_t>(n + 1), Complex(0.0, 0.0));
        complex_coefficients[0] = Complex(1.0, 0.0);
        Eigen::Index coefficient_count = 1;
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = coefficient_count; j > 0; --j)
                complex_coefficients[static_cast<size_t>(j)] -=
                    desired[i] * complex_coefficients[static_cast<size_t>(j - 1)];
            ++coefficient_count;
        }
        for (const Complex c : complex_coefficients)
            if (std::abs(c.imag()) > conjugacy_tolerance)
                throw std::invalid_argument(
                    "desired poles do not define a real characteristic polynomial");

        coefficients.reserve(complex_coefficients.size());
        for (const Complex c : complex_coefficients)
            coefficients.push_back(c.real());
    }
    if (!std::all_of(coefficients.begin(), coefficients.end(),
                     [](double value) { return std::isfinite(value); })) {
        out.message = "Desired characteristic polynomial exceeds the numerical range";
        return out;
    }

    Matrix phi = coefficients[0] * Matrix::Identity(n, n);
    Matrix horner_workspace(n, n);
    for (Eigen::Index i = 1; i <= n; ++i) {
        horner_workspace.noalias() = phi * A;
        horner_workspace.diagonal().array() += coefficients[static_cast<size_t>(i)];
        phi.swap(horner_workspace);
    }
    // Ackermann: K=e_n' C^-1 phi(A), computed through a transposed solve.
    Vector selector = Vector::Zero(n);
    selector[n - 1] = 1.0;
    Eigen::FullPivLU<Matrix> lu(ctrb.transpose());
    if (rel_tol >= 0.0)
        lu.setThreshold(rel_tol);
    if (!lu.isInvertible()) {
        out.status = NumericalStatus::numerical_failure;
        out.message = "controllability solve failed at the requested rank tolerance";
        return out;
    }
    const Vector dual = lu.solve(selector);
    out.K = (phi.transpose() * dual).transpose();
    if (!out.K.allFinite()) {
        out.status = NumericalStatus::numerical_failure;
        out.message = "Ackermann solve returned non-finite gains";
        return out;
    }
    Matrix closed_loop = A - B * out.K;
    if (!closed_loop.allFinite()) {
        out.message = "Closed-loop state matrix is non-finite";
        return out;
    }
    Eigen::EigenSolver<Matrix> eig(detail::balanced_pole_matrix(closed_loop), false);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
        out.status = NumericalStatus::numerical_failure;
        out.message = "closed-loop eigenvalue computation failed";
        return out;
    }
    out.poles = eig.eigenvalues();
    // Hausdorff matching in one dimension, sufficient as a diagnostic for this
    // small SISO assignment (not a proof of eigenvalue conditioning).
    for (Eigen::Index i = 0; i < n; ++i) {
        double nearest = std::numeric_limits<double>::infinity();
        for (Eigen::Index j = 0; j < n; ++j)
            nearest = std::min(nearest, std::abs(out.poles[j] - desired[i]));
        out.pole_error = std::max(out.pole_error, nearest);
    }
    out.status = NumericalStatus::success;
    out.message = "Ackermann gain computed; inspect conditioning and pole error for the requested "
                  "realization";
    return out;
}

SampledPid::SampledPid(PidOptions options) : options_(options) {
    require_finite(options.kp, "kp");
    require_finite(options.ki, "ki");
    require_finite(options.kd, "kd");
    if (!(options.sample_time > 0.0) || !std::isfinite(options.sample_time) ||
        options.derivative_filter_time_constant < 0.0 ||
        !std::isfinite(options.derivative_filter_time_constant) ||
        std::isnan(options.minimum_output) || std::isnan(options.maximum_output) ||
        !(options.minimum_output < options.maximum_output))
        throw std::invalid_argument("invalid sampled PID timing, filter, or output limits");

    const double tau = options.derivative_filter_time_constant;
    const double interval = tau + options.sample_time;
    if (std::isfinite(interval)) {
        derivative_decay_ = tau / interval;
        derivative_input_weight_ = options.sample_time / interval;
    } else {
        const double scale = std::max(tau, options.sample_time);
        const double filter = tau / scale;
        const double sample = options.sample_time / scale;
        derivative_decay_ = filter / (filter + sample);
        derivative_input_weight_ = sample / (filter + sample);
    }
}

double SampledPid::step(double setpoint, double measurement) {
    require_finite(setpoint, "setpoint");
    require_finite(measurement, "measurement");
    const double error = setpoint - measurement;

    // Seed uninitialized history locally. Do not advance any memory until
    // the complete sample, including the limited command, is representable.
    const double previous_measurement = initialized_ ? previous_measurement_ : measurement;
    const double previous_error = initialized_ ? previous_error_ : error;
    const double Ts = options_.sample_time;
    const double difference = measurement - previous_measurement;
    double derivative_input = derivative_input_weight_ * (difference / Ts);
    if (!std::isfinite(derivative_input) ||
        derivative_input_weight_ < std::numeric_limits<double>::min())
        derivative_input = filtered_measurement_difference(
            measurement, previous_measurement, difference, Ts,
            options_.derivative_filter_time_constant);
    const double filtered_derivative = derivative_decay_ * derivative_ + derivative_input;
    const double half_period = 0.5 * Ts;
    const double error_sum = error + previous_error;
    const double increment = half_period * error_sum;
    // Ordinary conditional integration and command evaluation stay in the
    // original order. Classify exceptional products on this local update.
    const double direction = options_.ki < 0.0 ? -increment : increment;
    const bool winds_further = options_.ki != 0.0 &&
                               ((saturated_high_ && direction > 0.0) ||
                                (saturated_low_ && direction < 0.0));
    double integral = winds_further ? integral_ : integral_ + increment;
    double unsaturated = options_.kp * error + options_.ki * integral -
                         options_.kd * filtered_derivative;
    // With finite gains, a finite unsaturated command also implies all
    // three stored operands are finite: even zero times infinity is NaN.
    // The range path independently checks state values before committing.
    if (exceptional_pid_command(options_, error, integral, filtered_derivative, unsaturated) ||
        exceptional_pid_increment(half_period, error_sum, increment)) {
        const auto repaired = repair_pid_update(options_, integral_, previous_error, error,
                                               filtered_derivative, saturated_high_, saturated_low_);
        integral = repaired.integral;
        unsaturated = repaired.unsaturated;
    }
    const double command = saturate(unsaturated, options_.minimum_output, options_.maximum_output);
    // A genuinely out-of-range unsaturated command may still be clamped to
    // a finite limit; retain its saturation direction for antiwindup.
    integral_ = integral;
    derivative_ = filtered_derivative;
    saturated_high_ = unsaturated > options_.maximum_output;
    saturated_low_ = unsaturated < options_.minimum_output;
    previous_measurement_ = measurement;
    previous_error_ = error;
    initialized_ = true;
    return command;
}

void SampledPid::reset(double integral_state, double measurement) {
    require_finite(integral_state, "integral_state");
    require_finite(measurement, "measurement");
    integral_ = integral_state;
    previous_measurement_ = measurement;
    previous_error_ = 0.0;
    derivative_ = 0.0;
    initialized_ = false;
    saturated_high_ = false;
    saturated_low_ = false;
}

FirstOrderMrac::FirstOrderMrac(MracOptions options)
    : options_(options), feedback_parameter_(options.initial_feedback_parameter),
      feedforward_parameter_(options.initial_feedforward_parameter) {
    if (!(options.reference_pole < 0.0) || !std::isfinite(options.reference_pole) ||
        !std::isfinite(options.reference_input_gain) ||
        (options.control_direction != 1.0 && options.control_direction != -1.0) ||
        options.feedback_adaptation_rate < 0.0 ||
        !std::isfinite(options.feedback_adaptation_rate) ||
        options.feedforward_adaptation_rate < 0.0 ||
        !std::isfinite(options.feedforward_adaptation_rate) || !(options.sample_time > 0.0) ||
        !std::isfinite(options.sample_time) || !std::isfinite(options.initial_feedback_parameter) ||
        !std::isfinite(options.initial_feedforward_parameter))
        throw std::invalid_argument("invalid first-order MRAC parameters");

    const double pole_step = options.reference_pole * options.sample_time;
    reference_decay_ = std::exp(pole_step);
    // At a zero or subnormal product, the integral rounds to the sample time.
    const double input_integral = std::abs(pole_step) < std::numeric_limits<double>::min()
                                      ? options.sample_time
                                      : std::expm1(pole_step) / options.reference_pole;
    reference_input_weight_ = options.reference_input_gain * input_integral;
    if (options.reference_input_gain != 0.0 &&
        (!std::isfinite(reference_input_weight_) ||
         std::abs(reference_input_weight_) < std::numeric_limits<double>::min())) {
        // Keep the exponent separate when combining the constants would
        // lose range before multiplying by the held reference input.
        int gain_exponent, integral_exponent;
        reference_input_weight_ = std::frexp(options.reference_input_gain, &gain_exponent) *
                                  std::frexp(input_integral, &integral_exponent);
        reference_input_exponent_ = gain_exponent + integral_exponent;
    }
}

MracStepResult FirstOrderMrac::step(double x, double r) {
    require_finite(x, "plant_state");
    require_finite(r, "reference_input");
    const double xm = reference_state_;
    const double error = x - xm;
    const double theta_x = feedback_parameter_;
    const double theta_r = feedforward_parameter_;
    const double u = theta_x * x + theta_r * r;
    // Lyapunov-gradient laws for e=x-x_m and b of known sign:
    // theta_dot = -gamma*sign(b)*e*[x,r]. Forward Euler is the stated
    // sampled approximation; tracking guarantees are continuous-time only.
    feedback_parameter_ -= options_.sample_time * options_.feedback_adaptation_rate *
                           options_.control_direction * error * x;
    feedforward_parameter_ -= options_.sample_time * options_.feedforward_adaptation_rate *
                              options_.control_direction * error * r;
    if (reference_input_exponent_ == 0) {
        reference_state_ = reference_decay_ * xm + reference_input_weight_ * r;
    } else {
        int input_exponent;
        const double input_fraction = std::frexp(r, &input_exponent);
        const double forcing = std::ldexp(reference_input_weight_ * input_fraction,
                                          reference_input_exponent_ + input_exponent);
        reference_state_ = reference_decay_ * xm + forcing;
    }
    return MracStepResult{u, error, xm, theta_x, theta_r};
}

void FirstOrderMrac::reset(double reference_state, double theta_x, double theta_r) {
    require_finite(reference_state, "reference_state");
    require_finite(theta_x, "feedback_parameter");
    require_finite(theta_r, "feedforward_parameter");
    reference_state_ = reference_state;
    feedback_parameter_ = theta_x;
    feedforward_parameter_ = theta_r;
}

SlidingModeResult first_order_sliding_mode(const SlidingModeOptions& options, double x, double v,
                                           double xr, double vr, double ar) {
    require_finite(options.surface_rate, "surface_rate");
    require_finite(options.reaching_gain, "reaching_gain");
    require_finite(options.boundary_layer, "boundary_layer");
    require_finite(x, "position");
    require_finite(v, "velocity");
    require_finite(xr, "reference_position");
    require_finite(vr, "reference_velocity");
    require_finite(ar, "reference_acceleration");
    if (!(options.surface_rate > 0.0) || !(options.reaching_gain > 0.0) ||
        options.boundary_layer < 0.0)
        throw std::invalid_argument(
            "sliding surface rate and reaching gain must be positive; boundary layer nonnegative");
    const double error = x - xr;
    const double error_velocity = v - vr;
    const double surface = error_velocity + options.surface_rate * error;
    const double switching = sliding_switch(surface, options.boundary_layer);
    const double switching_term = options.reaching_gain * switching;
    const double u = ar - options.surface_rate * error_velocity - switching_term;
    if (!std::isfinite(surface) || !std::isfinite(u))
        return repair_sliding_range(options, error, error_velocity, ar, switching_term, {u, surface});
    return SlidingModeResult{u, surface};
}

} // namespace control_library

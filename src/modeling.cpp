#include <control_library/modeling.hpp>

#include "finite_difference_internal.hpp"
#include <unsupported/Eigen/MatrixFunctions>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::invalid_argument(message);
}
void finite(const Vector& v, const char* message) {
    if (!v.allFinite())
        throw std::invalid_argument(message);
}
void finite(const Matrix& m, const char* message) {
    if (!m.allFinite())
        throw std::invalid_argument(message);
}
void check_vector(const Vector& v, Eigen::Index n, const char* name) {
    if (v.size() != n)
        throw std::invalid_argument(std::string(name) + " has wrong dimension");
    finite(v, "callback returned non-finite values");
}
Vector eval_f(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u) {
    Vector v = s.f(x, u);
    check_vector(v, s.state_dimension, "f(x,u)");
    return v;
}
Vector eval_h(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u) {
    if (s.output_dimension == 0)
        return Vector(0);
    Vector v = s.h(x, u);
    check_vector(v, s.output_dimension, "h(x,u)");
    return v;
}
Vector eval_g(const NonlinearDiscreteSystem& s, const Vector& x, const Vector& u) {
    Vector v = s.g(x, u);
    check_vector(v, s.state_dimension, "g(x,u)");
    return v;
}
Vector k4(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u, double h) {
    const Vector k1 = eval_f(s, x, u);
    Vector intermediate = x;
    intermediate.noalias() = x + 0.5 * h * k1;
    const Vector k2 = eval_f(s, intermediate, u);
    intermediate.noalias() = x + 0.5 * h * k2;
    const Vector k3 = eval_f(s, intermediate, u);
    intermediate.noalias() = x + h * k3;
    const Vector k4v = eval_f(s, intermediate, u);
    return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4v);
}
// These systems are autonomous. Measure elapsed time from zero: advancing
// absolute time directly may absorb or quantize steps at a large time origin.
struct IntegrationClock {
    double start;
    double finish;
    double span = std::abs(finish - start);
    double direction = finish > start ? 1.0 : -1.0;
    double elapsed = 0.0;

    double remaining() const {
        return span - elapsed;
    }
    bool can_advance(double step, ODEIntegrationResult& r) const {
        if (std::isfinite(span) && elapsed + step > elapsed)
            return true;
        r.status = NumericalStatus::numerical_failure;
        r.message = "Integration time cannot advance representably";
        return false;
    }
    void accept(double step, ODEIntegrationResult& r) {
        elapsed = step == remaining() ? span : elapsed + step;
        r.reached_time = elapsed == span ? finish : start + direction * elapsed;
        ++r.accepted_steps;
    }
};

template <typename Model>
void validate_state_space(const Model& m) {
    require(m.A.rows() > 0 && m.A.rows() == m.A.cols(), "A must be nonempty and square");
    require(m.B.rows() == m.A.rows() && m.C.cols() == m.A.cols(),
            "state-space dimensions are inconsistent");
    require(m.D.rows() == m.C.rows() && m.D.cols() == m.B.cols(), "D dimensions are inconsistent");
    finite(m.A, "A contains non-finite values");
    finite(m.B, "B contains non-finite values");
    finite(m.C, "C contains non-finite values");
    finite(m.D, "D contains non-finite values");
}
} // namespace

void validate(const ContinuousStateSpace& m) {
    validate_state_space(m);
}
void validate(const DiscreteStateSpace& m) {
    validate_state_space(m);
    require(std::isfinite(m.sample_time) && m.sample_time > 0.0,
            "sample_time must be finite and positive");
}
void NonlinearContinuousSystem::validate() const {
    require(state_dimension > 0 && input_dimension >= 0 && output_dimension >= 0,
            "invalid nonlinear system dimensions");
    require(static_cast<bool>(f), "continuous system requires f");
    require(output_dimension == 0 || static_cast<bool>(h), "nonzero output dimension requires h");
}
void NonlinearDiscreteSystem::validate() const {
    require(state_dimension > 0 && input_dimension >= 0 && output_dimension >= 0,
            "invalid nonlinear system dimensions");
    require(std::isfinite(sample_time) && sample_time > 0.0,
            "sample_time must be finite and positive");
    require(static_cast<bool>(g), "discrete system requires g");
    require(output_dimension == 0 || static_cast<bool>(h), "nonzero output dimension requires h");
}
Vector step(const NonlinearDiscreteSystem& s, const Vector& x, const Vector& u) {
    s.validate();
    check_vector(x, s.state_dimension, "state");
    check_vector(u, s.input_dimension, "input");
    return eval_g(s, x, u);
}
Vector output(const NonlinearDiscreteSystem& s, const Vector& x, const Vector& u) {
    s.validate();
    check_vector(x, s.state_dimension, "state");
    check_vector(u, s.input_dimension, "input");
    if (s.output_dimension == 0)
        return Vector(0);
    Vector y = s.h(x, u);
    check_vector(y, s.output_dimension, "h(x,u)");
    return y;
}

Linearization linearize(const NonlinearContinuousSystem& s, const OperatingPoint& p, double eps) {
    s.validate();
    require(std::isfinite(eps) && eps > 0.0, "finite_difference_step must be finite and positive");
    check_vector(p.state, s.state_dimension, "operating state");
    check_vector(p.input, s.input_dimension, "operating input");
    Linearization out;
    out.model.A.resize(s.state_dimension, s.state_dimension);
    out.model.B.resize(s.state_dimension, s.input_dimension);
    out.model.C.resize(s.output_dimension, s.state_dimension);
    out.model.D.resize(s.output_dimension, s.input_dimension);
    out.state_drift = eval_f(s, p.state, p.input);
    out.output_offset = eval_h(s, p.state, p.input);
    if (p.output.size() != 0) {
        check_vector(p.output, s.output_dimension, "operating output");
        out.output_offset = p.output;
    }
    const auto differentiate = [&](Vector& argument, const Vector& state, const Vector& input,
                                   Matrix& dynamics, Matrix& measurement) {
        for (Eigen::Index j = 0; j < argument.size(); ++j) {
            const double nominal = argument(j);
            const auto interval =
                detail::central_difference_interval(nominal, eps * std::max(1.0, std::abs(nominal)));
            argument(j) = interval.upper;
            const Vector f_plus = eval_f(s, state, input);
            argument(j) = interval.lower;
            const Vector f_minus = eval_f(s, state, input);
            argument(j) = nominal;
            detail::difference_column(dynamics.col(j), f_plus, f_minus, interval);
            if (s.output_dimension) {
                argument(j) = interval.upper;
                const Vector h_plus = eval_h(s, state, input);
                argument(j) = interval.lower;
                const Vector h_minus = eval_h(s, state, input);
                argument(j) = nominal;
                detail::difference_column(measurement.col(j), h_plus, h_minus, interval);
            }
        }
    };
    Vector perturbed_state = p.state;
    differentiate(perturbed_state, perturbed_state, p.input, out.model.A, out.model.C);
    Vector perturbed_input = p.input;
    differentiate(perturbed_input, p.state, perturbed_input, out.model.B, out.model.D);
    validate(out.model);
    return out;
}

Vector rk4_step(const NonlinearContinuousSystem& s, const Vector& x, const Vector& u, double h) {
    s.validate();
    check_vector(x, s.state_dimension, "state");
    check_vector(u, s.input_dimension, "input");
    require(std::isfinite(h), "time_step must be finite");
    Vector y = k4(s, x, u, h);
    finite(y, "RK4 produced non-finite state");
    return y;
}
ODEIntegrationResult integrate_rk4(const NonlinearContinuousSystem& s, const Vector& x0,
                                   const Vector& u, double t0, double tf, double h) {
    s.validate();
    check_vector(x0, s.state_dimension, "initial_state");
    check_vector(u, s.input_dimension, "input");
    require(std::isfinite(t0) && std::isfinite(tf) && std::isfinite(h) && h > 0,
            "times must be finite and step_size positive");
    ODEIntegrationResult r;
    r.state = x0;
    r.reached_time = t0;
    if (tf == t0)
        return r;
    IntegrationClock clock{t0, tf};
    if (clock.span - h == clock.span) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "RK4 step too small to resolve the requested interval";
        return r;
    }
    while (clock.remaining() > 0.0) {
        const double step = std::min(h, clock.remaining());
        if (!clock.can_advance(step, r))
            return r;
        Vector next = k4(s, r.state, u, clock.direction * step);
        if (!next.allFinite()) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "RK4 produced non-finite state";
            return r;
        }
        r.state.swap(next);
        clock.accept(step, r);
    }
    return r;
}

ODEIntegrationResult integrate_adaptive_rk(const NonlinearContinuousSystem& s, const Vector& x0,
                                           const Vector& u, double t0, double tf,
                                           const ODEIntegrationOptions& o) {
    s.validate();
    check_vector(x0, s.state_dimension, "initial_state");
    check_vector(u, s.input_dimension, "input");
    require(std::isfinite(t0) && std::isfinite(tf), "integration times must be finite");
    require(std::isfinite(o.absolute_tolerance) && o.absolute_tolerance > 0 &&
                std::isfinite(o.relative_tolerance) && o.relative_tolerance >= 0,
            "invalid error tolerances");
    require(std::isfinite(o.minimum_step) && o.minimum_step > 0 && std::isfinite(o.initial_step) &&
                o.initial_step >= 0,
            "invalid step bounds");
    require(std::isfinite(o.maximum_step) &&
                (o.maximum_step == 0 || o.maximum_step >= o.minimum_step) && o.maximum_steps > 0,
            "invalid integration limits");
    ODEIntegrationResult r;
    r.state = x0;
    r.reached_time = t0;
    if (tf == t0)
        return r;
    IntegrationClock clock{t0, tf};
    double h = o.initial_step > 0 ? o.initial_step : clock.span / 100.0;
    if (o.maximum_step > 0)
        h = std::min(h, o.maximum_step);
    h = std::max(h, o.minimum_step);
    for (Eigen::Index it = 0; it < o.maximum_steps && clock.remaining() > 0; ++it) {
        h = std::min(h, clock.remaining());
        if (!clock.can_advance(h, r))
            return r;
        const double hs = clock.direction * h;
        const Vector k1 = eval_f(s, r.state, u);
        const Vector k2 = eval_f(s, r.state + hs * (1.0 / 4) * k1, u);
        const Vector k3 = eval_f(s, r.state + hs * ((3.0 / 32) * k1 + (9.0 / 32) * k2), u);
        const Vector k4v = eval_f(
            s, r.state + hs * ((1932.0 / 2197) * k1 - (7200.0 / 2197) * k2 + (7296.0 / 2197) * k3),
            u);
        const Vector k5 = eval_f(s,
                                 r.state + hs * ((439.0 / 216) * k1 - 8 * k2 + (3680.0 / 513) * k3 -
                                                 (845.0 / 4104) * k4v),
                                 u);
        const Vector k6 = eval_f(s,
                                 r.state + hs * (-(8.0 / 27) * k1 + 2 * k2 - (3544.0 / 2565) * k3 +
                                                 (1859.0 / 4104) * k4v - (11.0 / 40) * k5),
                                 u);
        const Vector y4 = r.state + hs * ((25.0 / 216) * k1 + (1408.0 / 2565) * k3 +
                                          (2197.0 / 4104) * k4v - (1.0 / 5) * k5);
        const Vector y5 =
            r.state + hs * ((16.0 / 135) * k1 + (6656.0 / 12825) * k3 + (28561.0 / 56430) * k4v -
                            (9.0 / 50) * k5 + (2.0 / 55) * k6);
        const double err = (y5 - y4).stableNorm();
        const double scale = o.absolute_tolerance +
                             o.relative_tolerance * std::max(r.state.stableNorm(), y5.stableNorm());
        const double ratio = scale > 0 ? err / scale : std::numeric_limits<double>::infinity();
        if (!std::isfinite(ratio) || !std::isfinite(scale) || !y5.allFinite()) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "adaptive RK generated non-finite values";
            return r;
        }
        if (ratio <= 1.0) {
            r.state = y5;
            clock.accept(h, r);
        } else
            ++r.rejected_steps;
        const double factor = ratio == 0 ? 5.0 : std::clamp(0.9 * std::pow(ratio, -0.2), 0.1, 5.0);
        double next = h * factor;
        if (o.maximum_step > 0)
            next = std::min(next, o.maximum_step);
        if (next < o.minimum_step && clock.remaining() > 0) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "required step fell below minimum_step";
            return r;
        }
        h = std::max(next, o.minimum_step);
    }
    if (clock.remaining() > 0) {
        r.status = NumericalStatus::max_iterations;
        r.message = "maximum_steps exhausted";
    }
    return r;
}

DiscreteStateSpace discretize_zoh(const ContinuousStateSpace& m, double ts) {
    validate(m);
    require(std::isfinite(ts) && ts > 0, "sample_time must be finite and positive");
    const Eigen::Index n = m.A.rows(), q = m.B.cols();
    Matrix aug = Matrix::Zero(n + q, n + q);
    aug.topLeftCorner(n, n) = m.A;
    aug.topRightCorner(n, q) = m.B;
    const Matrix e = (aug * ts).exp();
    DiscreteStateSpace d;
    d.A = e.topLeftCorner(n, n);
    d.B = e.topRightCorner(n, q);
    d.C = m.C;
    d.D = m.D;
    d.sample_time = ts;
    validate(d);
    return d;
}
Vector step(const DiscreteStateSpace& m, const Vector& x, const Vector& u) {
    validate(m);
    check_vector(x, m.A.cols(), "state");
    check_vector(u, m.B.cols(), "input");
    Vector y = m.A * x + m.B * u;
    finite(y, "discrete step produced non-finite values");
    return y;
}
} // namespace control_library

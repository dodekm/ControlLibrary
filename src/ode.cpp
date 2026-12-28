#include <control_library/ode.hpp>

#include "finite_difference_internal.hpp"
#include "ode_internal.hpp"
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace control_library {
namespace {
bool finite(const Vector& x) {
    return x.allFinite();
}
Vector eval_rhs(const TimedRhs& f, double t, const Vector& x) {
    Vector y = f(t, x);
    if (y.size() != x.size() || !finite(y))
        throw std::runtime_error("RHS returned wrong-sized or non-finite value");
    return y;
}
Vector eval(const TimedRhs& f, double t, const Vector& x) {
    if (!std::isfinite(t) || !finite(x))
        throw std::runtime_error("Non-finite ODE stage");
    return eval_rhs(f, t, x);
}

bool difference_jacobian(const TimedRhs& f, double t, const Vector& state, const Vector& base_rhs,
                         Vector& positive, Vector& negative, Matrix& jacobian) {
    const double scale = std::sqrt(std::numeric_limits<double>::epsilon());
    positive = state;
    negative = state;
    for (Eigen::Index col = 0; col < state.size(); ++col) {
        const double center = state(col);
        const double offset = scale * std::max(1.0, std::abs(center));
        positive(col) = center + offset;
        negative(col) = center - offset;
        // The base evaluation already checked the time and unchanged entries.
        // At the range limit, the inward displacement still gives a derivative.
        if (!std::isfinite(positive(col))) {
            detail::difference_column(jacobian.col(col), base_rhs, eval_rhs(f, t, negative),
                                      center - negative(col));
        } else if (!std::isfinite(negative(col))) {
            detail::difference_column(jacobian.col(col), eval_rhs(f, t, positive), base_rhs,
                                      positive(col) - center);
        } else {
            detail::difference_column(jacobian.col(col), eval_rhs(f, t, positive),
                                      eval_rhs(f, t, negative), 2 * offset);
        }
        positive(col) = center;
        negative(col) = center;
    }
    return jacobian.allFinite();
}

Vector dense(const Vector& x0, const Vector& x1, const Vector& f0, const Vector& f1, double h,
             double q) {
    const double q2 = q * q, q3 = q2 * q;
    return (2 * q3 - 3 * q2 + 1) * x0 + (-2 * q3 + 3 * q2) * x1 + (q3 - 2 * q2 + q) * h * f0 +
           (q3 - q2) * h * f1;
}
double normerr(const Vector& e, const Vector& a, const Vector& b, const TimedOdeOptions& o) {
    Vector s = (o.absolute_tolerance * Vector::Ones(a.size()) +
                o.relative_tolerance * a.cwiseAbs().cwiseMax(b.cwiseAbs()))
                   .eval();
    if (!s.allFinite() || !e.allFinite())
        throw std::runtime_error("Non-finite ODE error or scale");
    return (e.cwiseQuotient(s)).norm() / std::sqrt(double(a.size()));
}
void setup(TimedOdeResult& r, const Vector& x, double t, bool record_history = true) {
    r.state = x;
    r.reached_time = t;
    if (record_history) {
        r.times.push_back(t);
        r.states.push_back(x);
    }
}
std::vector<double> initial_events(const TimedOdeOptions& o, double t, const Vector& x) {
    std::vector<double> values;
    values.reserve(o.events.size());
    for (const auto& event : o.events) {
        if (!event.value)
            throw std::runtime_error("Empty event callback");
        const double value = event.value(t, x);
        if (!std::isfinite(value))
            throw std::runtime_error("Non-finite event value");
        values.push_back(value);
    }
    return values;
}

struct Root {
    double q, time;
    Eigen::Index index;
    Vector state;
    bool terminal;
};
std::vector<Root> locate(const TimedOdeOptions& o, std::vector<double>& g, double dir, double t,
                         double end, double h, const Vector& x, const Vector& y,
                         const Vector& f0, const Vector& f1) {
    std::vector<Root> roots;
    const auto at = [&](double q) {
        return q == 1.0 ? end : std::clamp(t + q * h, std::min(t, end), std::max(t, end));
    };
    for (size_t j = 0; j < o.events.size(); ++j) {
        const auto& ev = o.events[j];
        if (!ev.value)
            throw std::runtime_error("Empty event callback");
        double gn = ev.value(end, y);
        if (!std::isfinite(gn))
            throw std::runtime_error("Non-finite event value");
        bool cross = (g[j] != 0 && (gn == 0 || std::signbit(g[j]) != std::signbit(gn)));
        bool sense = ev.direction == ODEEventDirection::any ||
                     (ev.direction == ODEEventDirection::rising && dir * (gn - g[j]) > 0) ||
                     (ev.direction == ODEEventDirection::falling && dir * (gn - g[j]) < 0);
        if (cross && sense) {
            if (gn == 0) {
                roots.push_back({1.0, end, Eigen::Index(j), y, ev.terminal});
                g[j] = gn;
                continue;
            }
            double a = 0, b = 1;
            for (int z = 0; z < 60; ++z) {
                double q = (a + b) / 2;
                Vector xx = dense(x, y, f0, f1, h, q);
                double v = ev.value(at(q), xx);
                if (!std::isfinite(v))
                    throw std::runtime_error("Non-finite event value during localization");
                if (v == 0) {
                    a = b = q;
                    break;
                }
                if (std::signbit(v) == std::signbit(g[j]))
                    a = q;
                else
                    b = q;
            }
            double q = (a + b) / 2;
            roots.push_back({q, at(q), Eigen::Index(j), dense(x, y, f0, f1, h, q), ev.terminal});
        }
        g[j] = gn;
    }
    std::sort(roots.begin(), roots.end(), [](const Root& a, const Root& b) {
        return std::tie(a.q, a.index) < std::tie(b.q, b.index);
    });
    return roots;
}
// Localize before committing: a failing callback leaves the last accepted
// state, sample history and accepted-step count in agreement.
bool accept_step(TimedOdeResult& r, const TimedOdeOptions& o, std::vector<double>& g, double end,
                 Vector& y, const Vector& f0, const Vector& f1, bool record_history = true) {
    const double h = end - r.reached_time;
    const auto roots =
        locate(o, g, h > 0 ? 1.0 : -1.0, r.reached_time, end, h, r.state, y, f0, f1);
    const Root* stop = nullptr;
    for (const auto& root : roots) {
        if (record_history) {
            r.events.push_back({root.index, root.time, root.state});
        }
        if (root.terminal) {
            stop = &root;
            break;
        }
    }
    ++r.accepted_steps;
    r.reached_time = stop ? stop->time : end;
    if (stop) {
        r.state = stop->state;
    } else {
        r.state.swap(y);
    }
    if (record_history) {
        r.times.push_back(r.reached_time);
        r.states.push_back(r.state);
    }
    return stop != nullptr;
}

bool valid_options(const TimedOdeOptions& o) {
    return std::isfinite(o.absolute_tolerance) && o.absolute_tolerance > 0 &&
           std::isfinite(o.relative_tolerance) && o.relative_tolerance >= 0 &&
           std::isfinite(o.initial_step) && o.initial_step >= 0 &&
           std::isfinite(o.minimum_step) && o.minimum_step >= 0 &&
           std::isfinite(o.maximum_step) && o.maximum_step >= 0 && o.maximum_steps > 0;
}

// Sort once, then consume targets only as the accepted time advances. Rejected
// steps retry the same target, including when integrating in reverse.
class TimeGrid {
    const double direction, final_time;
    std::vector<double> samples;
    std::size_t next{0};

  public:
    TimeGrid(double t0, double tf, const TimedOdeOptions& o)
        : direction(tf >= t0 ? 1.0 : -1.0), final_time(tf) {
        samples.reserve(o.requested_times.size());
        for (double t : o.requested_times)
            if (std::isfinite(t) && direction * (t - t0) > 0 && direction * (tf - t) > 0)
                samples.push_back(t);
        const auto before = [this](double a, double b) { return direction > 0 ? a < b : a > b; };
        if (!std::is_sorted(samples.begin(), samples.end(), before))
            std::sort(samples.begin(), samples.end(), before);
    }

    bool select_step(const TimedOdeOptions& o, TimedOdeResult& r, double& h, double& end) {
        const double t = r.reached_time;
        while (next < samples.size() && direction * (samples[next] - t) <= 0)
            ++next;
        const double target = next < samples.size() ? samples[next] : final_time;
        const double gap = std::abs(target - t);
        double length = std::min(std::abs(h), gap);
        if (o.maximum_step > 0)
            length = std::min(length, o.maximum_step);
        if (length < o.minimum_step) {
            r.status = NumericalStatus::tolerance_not_met;
            r.message = "Minimum step reached";
            return false;
        }
        // Keep the intended endpoint: t + (target - t) need not equal target.
        end = length == gap ? target : t + direction * length;
        if (end == t && length > 0)
            end = std::nextafter(t, target);
        // A rounded sum can leave a one-ULP tail below the minimum step.
        if (direction * (end - target) > 0 ||
            (std::abs(target - end) < o.minimum_step && std::nextafter(end, target) == target))
            end = target;
        h = end - t;
        if (!std::isfinite(h) || direction * h <= 0) {
            r.status = NumericalStatus::numerical_failure;
            r.message = "Time cannot advance representably";
            return false;
        }
        return true;
    }
};

class ImplicitNewtonFactorization {
    Matrix factored_matrix;
    Vector row_sums;
    Eigen::PartialPivLU<Matrix> partial;
    Eigen::FullPivLU<Matrix> complete;
    bool use_partial{false};

    bool factor_completely(const Matrix& matrix) {
        use_partial = false;
        complete.compute(matrix);
        return complete.rank() == matrix.rows();
    }

    bool well_conditioned(const Matrix& matrix) {
        row_sums = matrix.cwiseAbs().rowwise().sum();
        const double norm = row_sums.maxCoeff();
        // A strictly row-diagonally-dominant matrix has inverse infinity
        // norm bounded by the reciprocal of its smallest row margin.
        const auto diagonal = matrix.diagonal().cwiseAbs().array();
        const double margin = (diagonal - (row_sums.array() - diagonal)).minCoeff();
        return norm >= std::sqrt(std::numeric_limits<double>::min()) &&
               norm <= std::sqrt(std::numeric_limits<double>::max()) &&
               margin > std::sqrt(std::numeric_limits<double>::epsilon()) * norm;
    }

  public:
    bool prepare(Matrix& matrix) {
        // Compare assembled coefficients, including both the actual rounded
        // step length and the current Jacobian, before reusing a factorization.
        if (factored_matrix.size() && (matrix.array() == factored_matrix.array()).all()) {
            return true;
        }
        if (!matrix.allFinite()) {
            return false;
        }
        use_partial = well_conditioned(matrix);
        if (use_partial) {
            partial.compute(matrix);
            use_partial = partial.matrixLU().allFinite() &&
                          (partial.matrixLU().diagonal().array() != 0.0).all();
        }
        if (!use_partial && !factor_completely(matrix)) {
            return false;
        }
        factored_matrix.swap(matrix);
        return true;
    }

    bool solve(const Vector& residual, Vector& correction) {
        if (use_partial) {
            correction = partial.solve(-residual);
            if (correction.allFinite()) {
                return true;
            }
            if (!factor_completely(factored_matrix)) {
                return false;
            }
        }
        correction = complete.solve(-residual);
        return correction.allFinite();
    }
};
} // namespace

static TimedOdeResult integrate_dormand_prince_impl(const TimedRhs& f, const Vector& x0,
                                                   double t0, double tf, const TimedOdeOptions& o,
                                                   bool record_history) {
    TimedOdeResult r;
    setup(r, x0, t0, record_history);
    if (!f || x0.size() == 0 || !finite(x0) || !std::isfinite(t0) || !std::isfinite(tf) ||
        !valid_options(o)) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "Invalid ODE inputs or tolerances";
        return r;
    }
    const double dir = tf >= t0 ? 1 : -1;
    double h = dir * (o.initial_step > 0 ? o.initial_step
                                         : std::max(std::abs(tf - t0) / 100, o.minimum_step));
    TimeGrid grid(t0, tf, o);
    try {
        auto g = initial_events(o, t0, x0);
        Vector stage_state(x0.size());
        Vector k1, k2, k3, k4, k5, k6, k7;
        Vector y(x0.size()), error(x0.size());
        bool have_first_stage = false;
        for (Eigen::Index n = 0; n < o.maximum_steps && dir * (tf - r.reached_time) > 0;) {
            double t = r.reached_time;
            double end;
            if (!grid.select_step(o, r, h, end))
                return r;
            const Vector& x = r.state;
            if (!have_first_stage) {
                k1 = eval(f, t, x);
                have_first_stage = true;
            }
            // Form the scalar weights before applying them to stage derivatives.
            stage_state.noalias() = x + h * ((1. / 5.) * k1);
            k2 = eval(f, t + h / 5, stage_state);
            stage_state.noalias() = x + h * ((3. / 40.) * k1 + (9. / 40.) * k2);
            k3 = eval(f, t + (3. / 10.) * h, stage_state);
            stage_state.noalias() =
                x + h * ((44. / 45.) * k1 - (56. / 15.) * k2 + (32. / 9.) * k3);
            k4 = eval(f, t + (4. / 5.) * h, stage_state);
            stage_state.noalias() =
                x + h * ((19372. / 6561.) * k1 - (25360. / 2187.) * k2 +
                         (64448. / 6561.) * k3 - (212. / 729.) * k4);
            k5 = eval(f, t + (8. / 9.) * h, stage_state);
            stage_state.noalias() =
                x + h * ((9017. / 3168.) * k1 - (355. / 33.) * k2 + (46732. / 5247.) * k3 +
                         (49. / 176.) * k4 - (5103. / 18656.) * k5);
            k6 = eval(f, end, stage_state);
            y.noalias() = x + h * ((35. / 384.) * k1 + (500. / 1113.) * k3 +
                                  (125. / 192.) * k4 - (2187. / 6784.) * k5 +
                                  (11. / 84.) * k6);
            k7 = eval(f, end, y);

            // Subtract the tableau weights before applying them so the
            // estimate keeps differences smaller than the endpoint spacing.
            // The weights sum to zero, so subtracting k7 cancels a constant RHS.
            constexpr double e1 = 71. / 57600., e3 = -71. / 16695., e4 = 71. / 1920.,
                             e5 = -17253. / 339200., e6 = 22. / 525., e7 = -1. / 40.;
            error.noalias() = h * (e1 * (k1 - k7) + e3 * (k3 - k7) + e4 * (k4 - k7) +
                                   e5 * (k5 - k7) + e6 * (k6 - k7));
            if (!error.allFinite()) {
                // Opposite-sign derivatives can overflow before weighting.
                error.noalias() = h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7);
            }
            double err = normerr(error, x, y, o);
            if (err <= 1) {
                if (accept_step(r, o, g, end, y, k1, k7, record_history))
                    return r;
                // Dormand-Prince is FSAL: the final stage is the derivative at
                // the accepted state and can start the next step. A rejected
                // trial leaves k1 valid because its time and state did not move.
                k1.swap(k7);
            } else
                ++r.rejected_steps;
            double fac = err == 0 ? 5 : std::clamp(.9 * std::pow(err, -.2), .2, 5.);
            h *= fac;
            ++n;
        }
        if (dir * (tf - r.reached_time) > 0) {
            r.status = NumericalStatus::max_iterations;
            r.message = "Maximum step count reached";
        }
    } catch (const std::exception& e) {
        r.status = NumericalStatus::numerical_failure;
        r.message = e.what();
    } catch (...) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "ODE callback failed";
    }
    return r;
}

TimedOdeResult integrate_dormand_prince(const TimedRhs& f, const Vector& x0, double t0, double tf,
                                       const TimedOdeOptions& o) {
    return integrate_dormand_prince_impl(f, x0, t0, tf, o, true);
}

TimedOdeResult detail::integrate_dormand_prince_endpoint(const TimedRhs& f, const Vector& x0,
                                                        double t0, double tf,
                                                        const TimedOdeOptions& o) {
    return integrate_dormand_prince_impl(f, x0, t0, tf, o, false);
}

TimedOdeResult integrate_implicit_euler(const TimedRhs& f, const TimedJacobian& jac,
                                        const Vector& x0, double t0, double tf,
                                        const TimedOdeOptions& o) {
    TimedOdeResult r;
    r.state = x0;
    r.reached_time = t0;
    if (!f || x0.size() == 0 || !finite(x0) || !std::isfinite(t0) || !std::isfinite(tf) ||
        !valid_options(o) || o.maximum_newton_iterations <= 0) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "Invalid ODE inputs or tolerances";
        return r;
    }
    setup(r, x0, t0);
    const Eigen::Index dimension = x0.size();
    Vector residual(dimension), residual_scale(dimension), correction(dimension);
    Vector positive(dimension), negative(dimension);
    Matrix state_jacobian(dimension, dimension), newton_matrix(dimension, dimension);
    ImplicitNewtonFactorization factorization;
    Vector rhs_at_end;
    // Newton solve backward Euler, with central-difference Jacobian fallback.
    auto step = [&](double end, double h, const Vector& x, Vector& y) -> bool {
        y = x;
        for (Eigen::Index it = 0; it < o.maximum_newton_iterations; ++it) {
            ++r.newton_iterations;
            rhs_at_end = eval(f, end, y);
            residual = y - x - h * rhs_at_end;
            residual_scale.setConstant(o.absolute_tolerance);
            residual_scale +=
                o.relative_tolerance * x.cwiseAbs().cwiseMax(y.cwiseAbs());
            if (!residual.allFinite() || !residual_scale.allFinite())
                return false;
            // Accepting the unchanged initial guess for every small step can
            // erase an entire nonzero trajectory even when step doubling agrees.
            if ((it > 0 || residual.isZero(0.0)) &&
                (residual.cwiseAbs().cwiseQuotient(residual_scale)).maxCoeff() <= 1)
                return true;
            Matrix analytic_jacobian;
            const Matrix* jacobian_matrix = nullptr;
            if (jac) {
                analytic_jacobian = jac(end, y);
                if (analytic_jacobian.rows() != dimension || analytic_jacobian.cols() != dimension ||
                    !analytic_jacobian.allFinite())
                    return false;
                jacobian_matrix = &analytic_jacobian;
            } else {
                if (!difference_jacobian(f, end, y, rhs_at_end, positive, negative, state_jacobian))
                    return false;
                jacobian_matrix = &state_jacobian;
            }
            newton_matrix = Matrix::Identity(dimension, dimension) - h * (*jacobian_matrix);
            if (!factorization.prepare(newton_matrix) || !factorization.solve(residual, correction))
                return false;
            y += correction;
        }
        rhs_at_end = eval(f, end, y);
        residual = y - x - h * rhs_at_end;
        residual_scale.setConstant(o.absolute_tolerance);
        residual_scale += o.relative_tolerance * x.cwiseAbs().cwiseMax(y.cwiseAbs());
        return residual.allFinite() && residual_scale.allFinite() &&
               (residual.cwiseAbs().cwiseQuotient(residual_scale)).maxCoeff() <= 1;
    };
    double dir = tf >= t0 ? 1 : -1,
           h = dir * (o.initial_step > 0 ? o.initial_step
                                         : std::max(std::abs(tf - t0) / 100, o.minimum_step));
    TimeGrid grid(t0, tf, o);
    try {
        auto g = initial_events(o, t0, x0);
        Vector f0;
        Vector full(dimension), half(dimension), tmp(dimension);
        for (Eigen::Index n = 0; n < o.maximum_steps && dir * (tf - r.reached_time) > 0; ++n) {
            double t = r.reached_time;
            double end;
            if (!grid.select_step(o, r, h, end))
                return r;
            const Vector& x = r.state;
            if (!f0.size())
                f0 = eval(f, t, x);
            if (!step(end, h, x, full)) {
                r.status = NumericalStatus::numerical_failure;
                r.message = "Implicit Newton iteration failed";
                return r;
            }
            double mid = t + h / 2, er = 0.;
            if (mid == t || mid == end) {
                half = full;
            } else {
                double h1 = mid - t, h2 = end - mid;
                if (!step(mid, h1, x, tmp) || !step(end, h2, tmp, half)) {
                    r.status = NumericalStatus::numerical_failure;
                    r.message = "Implicit Newton iteration failed";
                    return r;
                }
                er = normerr(half - full, x, half, o);
            }
            if (er <= 1) {
                if (accept_step(r, o, g, end, half, f0, rhs_at_end))
                    return r;
                f0.swap(rhs_at_end);
            } else
                ++r.rejected_steps;
            h *= er == 0 ? 2 : std::clamp(.9 * std::pow(er, -.5), .2, 2.);
            if (dir * (tf - r.reached_time) > 0 && std::abs(h) < o.minimum_step) {
                r.status = NumericalStatus::tolerance_not_met;
                r.message = "Minimum step reached";
                return r;
            }
        }
    } catch (const std::exception& e) {
        r.status = NumericalStatus::numerical_failure;
        r.message = e.what();
    } catch (...) {
        r.status = NumericalStatus::numerical_failure;
        r.message = "ODE callback failed";
    }
    if (dir * (tf - r.reached_time) > 0 && r.status == NumericalStatus::success) {
        r.status = NumericalStatus::max_iterations;
        r.message = "Maximum step count reached";
    }
    return r;
}
} // namespace control_library
